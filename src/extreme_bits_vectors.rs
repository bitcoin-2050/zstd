// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Vectors of the sequence reading at its extremes: the cases that `facebook/zstd#4418`
//! read wrong and `#4509` reverted ("in extreme cases the existing implementation could
//! lead to data corruption", discussion `r2387029914` of `#4418`). #4418 reloaded its
//! 64-bit bit container only after a match length's extra bits, so a sequence with no
//! match-length extra bit, a literals length of 16 extra bits and an offset of 26 read
//! 42 extra bits and 26 state bits (9 + 9 + 8, the largest tables, every state at its
//! longest transition) from a container that holds 57 after a reload: 68 bits.
//!
//! Our decoder reads a sequence and its next states after one refill only when they need at
//! most 57 bits (`SequenceRows::bits_needed`), and in three refilled groups otherwise. These
//! frames put a sequence on each side of that limit and at the cases of the discussion; they
//! are built here, committed in `tests/vectors/crafted/` (the build is checked against the
//! files), and decoded against the plain execution of their sequences. The C library decodes
//! them too.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "test code: a failure is the test failure, with its location"
)]

use crate::bits::BitstreamError;
use crate::decode::{DecodeError, Decoder, FRAME_MAGIC_NUMBER};
use crate::fse::FseDecodeTable;
use crate::limits::{DecoderLimits, REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES};
use crate::sequences::{
    LITERALS_LENGTH_CODES, MATCH_LENGTH_CODES, SequenceTables, SequencesError, read_section_head,
};
use crate::sequences_encode::{
    EncodedSequence, SequenceTablesState, SequencesWorkspace, write_sequences_section,
};

/// Window descriptor of a 128 MiB window: exponent 27 - 10, no mantissa (RFC 8878,
/// 3.1.1.1.2), the largest window the decoder accepts by default.
const WINDOW_OF_128_MIBIBYTES: u8 = (27 - 10) << 3;
/// Frame header descriptor: no content size, no checksum, no dictionary, windowed.
const WINDOWED_DESCRIPTOR: u8 = 0;
/// The largest block (RFC 8878, 3.1.1.2.3: `Block_Maximum_Size`).
const BLOCK_MAXIMUM_BYTES: usize = 128 << 10;
const LAST_BLOCK: u32 = 1;
const RLE_BLOCK_TYPE: u32 = 1 << 1;
const COMPRESSED_BLOCK_TYPE: u32 = 2 << 1;
const BLOCK_SIZE_SHIFT: u32 = 3;
/// `Literals_Block_Type` 1 (RLE) with `Size_Format` 3: a 3-byte header, 20 bits of size.
const RLE_LITERALS_THREE_BYTE_HEADER: u32 = 1 | (3 << 2);
const LITERALS_SIZE_SHIFT: u32 = 4;
/// The byte every literal of the vectors repeats.
const LITERAL_BYTE: u8 = 0x5A;
/// `Offset_Value` of a new offset: the offset plus 3 (RFC 8878, 3.1.1.5).
const NEW_OFFSET_BIAS: u32 = 3;
/// Bits a refilled container can give before the next refill (`bits.rs`).
const BITS_AFTER_REFILL: u32 = 57;
/// Sequences before and after the extreme one: enough to give the three tables their
/// largest accuracy, the extreme sequence's three codes appearing once.
const LEADING_SEQUENCES: usize = 1_600;
const TRAILING_SEQUENCES: usize = 8;

/// One vector: its file, and the extreme sequence it carries. Its offset has
/// `offset_bits` extra bits; the builder picks it so that the match starts 17 bytes before
/// the boundary of two history blocks of different bytes, so that an offset read wrong
/// by any amount changes the output.
#[derive(Debug, Clone, Copy)]
struct ExtremeCase {
    file_name: &'static str,
    literals_length: u32,
    match_length: u32,
    offset_bits: u32,
}

/// The four cases, each with 26 offset bits and 26 state bits (9 + 9 + 8): #4418's
/// corruption case (16 literals-length bits, no match-length bit: 68 bits), its mirror
/// (the 16 bits on the match length), and the two sequences on each side of our
/// one-refill limit (57 and 58 bits).
const EXTREME_CASES: [ExtremeCase; 4] = [
    ExtremeCase {
        file_name: "ll16-of26-ml0.zst",
        literals_length: 65_536 + 4_321,
        match_length: 34,
        offset_bits: 26,
    },
    ExtremeCase {
        file_name: "ml16-of26-ll0.zst",
        literals_length: 0,
        match_length: 65_539 + 1_234,
        offset_bits: 26,
    },
    ExtremeCase {
        file_name: "bits-57-one-refill.zst",
        literals_length: 0,
        match_length: 99 + 7,
        offset_bits: 26,
    },
    ExtremeCase {
        file_name: "bits-58-three-refills.zst",
        literals_length: 17,
        match_length: 99 + 7,
        offset_bits: 26,
    },
];

/// How far before a block boundary the extreme match starts.
const BYTES_BEFORE_BOUNDARY: usize = 17;

/// A frame and what it was built from.
struct BuiltVector {
    frame: Vec<u8>,
    history: Vec<u8>,
    sequences: Vec<(u32, u32, u32)>,
    sequences_section: Vec<u8>,
}

fn block_header(block_type: u32, is_last: bool, size: usize) -> [u8; 3] {
    let last_bit = if is_last { LAST_BLOCK } else { 0 };
    let value = last_bit | block_type | (u32::try_from(size).unwrap() << BLOCK_SIZE_SHIFT);
    let [low, middle, high, _] = value.to_le_bytes();
    [low, middle, high]
}

/// The filler sequences: literals lengths 1 to 8, match lengths 3 to 10, offsets 16 to
/// 200, none of the extreme sequence's codes.
fn filler(index: usize) -> (u32, u32, u32) {
    let step = u32::try_from(index).unwrap();
    (1 + step % 8, 3 + (step * 5) % 8, 16 + (step * 37) % 185)
}

/// Enough history before the block for any offset of `offset_bits` extra bits: RLE
/// blocks of 128 KiB, two more than the largest such offset needs.
fn history_blocks(case: ExtremeCase) -> usize {
    let largest_offset = (1_usize << (case.offset_bits + 1)) - 1;
    largest_offset.div_ceil(BLOCK_MAXIMUM_BYTES).min(
        // The window is 128 MiB: no more history than it shows.
        (1 << 27) / BLOCK_MAXIMUM_BYTES,
    ) + 2
}

/// The offset of the extreme sequence: an offset value of `offset_bits` extra bits
/// whose match starts `BYTES_BEFORE_BOUNDARY` bytes before a block boundary.
fn straddling_offset(case: ExtremeCase, match_start: usize) -> u32 {
    let smallest_offset = (1_usize << case.offset_bits) - usize::try_from(NEW_OFFSET_BIAS).unwrap();
    let farthest_source = match_start - smallest_offset - BLOCK_MAXIMUM_BYTES;
    let boundary = farthest_source / BLOCK_MAXIMUM_BYTES * BLOCK_MAXIMUM_BYTES;
    u32::try_from(match_start - (boundary - BYTES_BEFORE_BOUNDARY)).unwrap()
}

fn build(case: ExtremeCase) -> BuiltVector {
    let mut frame = FRAME_MAGIC_NUMBER.to_le_bytes().to_vec();
    frame.extend([WINDOWED_DESCRIPTOR, WINDOW_OF_128_MIBIBYTES]);
    let mut history = Vec::new();
    for block_index in 0..history_blocks(case) {
        let byte = u8::try_from(block_index % 251).unwrap() + 1;
        frame.extend(block_header(RLE_BLOCK_TYPE, false, BLOCK_MAXIMUM_BYTES));
        frame.push(byte);
        history.resize(history.len() + BLOCK_MAXIMUM_BYTES, byte);
    }
    let mut sequences: Vec<(u32, u32, u32)> = (0..LEADING_SEQUENCES).map(filler).collect();
    let leading_bytes: usize = sequences
        .iter()
        .map(|(literals_length, match_length, _)| {
            usize::try_from(literals_length + match_length).unwrap()
        })
        .sum();
    let match_start =
        history.len() + leading_bytes + usize::try_from(case.literals_length).unwrap();
    let extreme_offset = straddling_offset(case, match_start);
    sequences.push((case.literals_length, case.match_length, extreme_offset));
    sequences.extend((LEADING_SEQUENCES..LEADING_SEQUENCES + TRAILING_SEQUENCES).map(filler));
    let literal_count: u32 = sequences.iter().map(|sequence| sequence.0).sum();
    let mut content = (RLE_LITERALS_THREE_BYTE_HEADER | (literal_count << LITERALS_SIZE_SHIFT))
        .to_le_bytes()[..3]
        .to_vec();
    content.push(LITERAL_BYTE);
    let encoded: Vec<EncodedSequence> = sequences
        .iter()
        .map(|(literals_length, match_length, offset)| EncodedSequence {
            literals_length: *literals_length,
            match_length: *match_length,
            offset_value: offset + NEW_OFFSET_BIAS,
        })
        .collect();
    let section_start = content.len();
    write_sequences_section(
        &encoded,
        &SequenceTablesState::default(),
        &mut SequencesWorkspace::default(),
        &mut content,
    );
    let sequences_section = content[section_start..].to_vec();
    frame.extend(block_header(COMPRESSED_BLOCK_TYPE, true, content.len()));
    frame.extend(content);
    BuiltVector {
        frame,
        history,
        sequences,
        sequences_section,
    }
}

/// The output of the vector, executed byte by byte from the history.
fn plain_execution(vector: &BuiltVector) -> Vec<u8> {
    let mut output = vector.history.clone();
    for (literals_length, match_length, offset) in &vector.sequences {
        output.resize(
            output.len() + usize::try_from(*literals_length).unwrap(),
            LITERAL_BYTE,
        );
        let distance = usize::try_from(*offset).unwrap();
        for _ in 0..*match_length {
            output.push(output[output.len() - distance]);
        }
    }
    output
}

fn committed(case: ExtremeCase) -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/vectors/crafted")
        .join(case.file_name);
    std::fs::read(path).unwrap()
}

fn decode(frame: &[u8]) -> Result<Vec<u8>, DecodeError> {
    let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, 1 << 28);
    let mut output = Vec::new();
    Decoder::new(limits).decompress_into(frame, None, &mut output)?;
    Ok(output)
}

/// The bits the extreme sequence reads with its next states: its three extra-bit fields
/// and the transitions of the states that decode its codes (each code appears once, so
/// each has one state).
fn extreme_bits(vector: &BuiltVector) -> u32 {
    let mut tables = SequenceTables::default();
    read_section_head(&vector.sequences_section, BLOCK_MAXIMUM_BYTES, &mut tables).unwrap();
    let state_bits = |table: Option<&FseDecodeTable>, code: u8| -> u32 {
        let entries = table.unwrap().entries();
        let states: Vec<_> = entries
            .iter()
            .filter(|entry| entry.symbol == code)
            .collect();
        assert_eq!(states.len(), 1, "code {code}");
        u32::from(states[0].bit_count)
    };
    let (literals_length, match_length, offset) = vector.sequences[LEADING_SEQUENCES];
    let (literals_code, literals_bits) = length_code(&LITERALS_LENGTH_CODES, literals_length);
    let (match_code, match_bits) = length_code(&MATCH_LENGTH_CODES, match_length);
    let offset_code = u8::try_from((offset + NEW_OFFSET_BIAS).ilog2()).unwrap();
    let extra_bits = u32::from(literals_bits) + u32::from(match_bits) + u32::from(offset_code);
    extra_bits
        + state_bits(tables.literals_lengths.as_ref(), literals_code)
        + state_bits(tables.match_lengths.as_ref(), match_code)
        + state_bits(tables.offsets.as_ref(), offset_code)
}

/// The code of a length and its extra bits: the last code whose baseline is at most the
/// length (RFC 8878, 3.1.1.3.2.1.1).
fn length_code(codes: &[(u32, u8)], length: u32) -> (u8, u8) {
    let code = codes
        .iter()
        .rposition(|(baseline, _)| *baseline <= length)
        .unwrap();
    (u8::try_from(code).unwrap(), codes[code].1)
}

#[test]
fn passing_every_extreme_vector_decodes_to_its_plain_execution() {
    for case in EXTREME_CASES {
        let vector = build(case);
        let decoded = decode(&committed(case)).unwrap();
        assert!(decoded == plain_execution(&vector), "{}", case.file_name);
    }
}

#[test]
fn breaking_an_extreme_vector_cut_in_its_bitstream_is_refused_exactly() {
    for case in EXTREME_CASES {
        let mut frame = committed(case);
        // The last byte of the frame is the bitstream's first byte read: its end mark.
        let last = frame.len() - 1;
        frame[last] = 0;
        let refusal = decode(&frame);
        let expected =
            DecodeError::Sequences(SequencesError::Bitstream(BitstreamError::MissingEndMark));
        assert_eq!(refusal, Err(expected), "{}", case.file_name);
    }
}

#[test]
fn neutral_a_reused_decoder_decodes_every_vector_as_a_fresh_one() {
    let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, 1 << 28);
    let mut reused = Decoder::new(limits);
    for case in EXTREME_CASES {
        let frame = committed(case);
        let mut output = Vec::new();
        reused.decompress_into(&frame, None, &mut output).unwrap();
        assert!(output == decode(&frame).unwrap(), "{}", case.file_name);
    }
}

#[test]
fn inverse_every_vector_is_rebuilt_byte_for_byte() {
    for case in EXTREME_CASES {
        assert!(build(case).frame == committed(case), "{}", case.file_name);
    }
}

#[test]
fn derived_the_vectors_sit_where_they_claim_against_the_refill_limit() {
    let mut bits = Vec::new();
    for case in EXTREME_CASES {
        let vector = build(case);
        let (_, _, offset) = vector.sequences[LEADING_SEQUENCES];
        assert_eq!((offset + NEW_OFFSET_BIAS).ilog2(), case.offset_bits);
        bits.push(extreme_bits(&vector));
    }
    // #4418's case and its mirror: 42 extra bits and 26 state bits.
    assert_eq!(bits[0], 42 + 26);
    assert_eq!(bits[1], 42 + 26);
    assert_eq!(bits[2], BITS_AFTER_REFILL);
    assert_eq!(bits[3], BITS_AFTER_REFILL + 1);
}

#[test]
fn derived_every_extreme_match_starts_just_before_a_history_block_boundary() {
    for case in EXTREME_CASES {
        let vector = build(case);
        let output = plain_execution(&vector);
        let (literals_length, match_length, offset) = vector.sequences[LEADING_SEQUENCES];
        let leading_bytes: usize = vector.sequences[..LEADING_SEQUENCES]
            .iter()
            .map(|(literals, matched, _)| usize::try_from(literals + matched).unwrap())
            .sum();
        let match_start =
            vector.history.len() + leading_bytes + usize::try_from(literals_length).unwrap();
        let source = match_start - usize::try_from(offset).unwrap();
        assert_eq!((source + BYTES_BEFORE_BOUNDARY) % BLOCK_MAXIMUM_BYTES, 0);
        let copied = &output[match_start..match_start + usize::try_from(match_length).unwrap()];
        assert_ne!(
            copied[BYTES_BEFORE_BOUNDARY - 1],
            copied[BYTES_BEFORE_BOUNDARY]
        );
    }
}
