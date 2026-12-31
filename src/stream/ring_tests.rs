// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The reader's ring after it wraps: the window's older bytes lie apart from the block's
//! output, and a match may reach into them, or start there and continue at the newer segment's
//! start. Every frame here is read through both adapters and compared with `decompress`,
//! refusals included.
//!
//! The frames have the smallest window, 1 KiB, so that the ring (the window and two
//! blocks' room of 1 KiB and 64 bytes) wraps after three raw blocks of 1 KiB: the
//! compressed block after them is written from the ring's start, with the last 1 KiB of
//! the frame as the older segment.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]

use std::io::{Read, Write};

use crate::decode::{DecodeError, FRAME_MAGIC_NUMBER, decompress};
use crate::dictionary::Dictionary;
use crate::execute::ExecutionError;
use crate::parameters::DecompressionParameters;
use crate::sequences_encode::{
    EncodedSequence, SequenceTablesState, SequencesWorkspace, write_sequences_section,
};
use crate::stream::{read, refusal_of, write};

/// `Window_Descriptor` 0: a window of 1 KiB, the smallest (RFC 8878, 3.1.1.1.2).
const ONE_KIBIBYTE_WINDOW: u8 = 0;
const WINDOW_BYTES: usize = 1 << 10;
/// No content size, no checksum, no dictionary identifier, not single segment: a
/// window descriptor follows (RFC 8878, 3.1.1.1.1).
const WINDOWED_DESCRIPTOR: u8 = 0;
/// Raw blocks of a window each: the ring wraps before the block after the third.
const RAW_BLOCKS_BEFORE_THE_WRAP: usize = 3;
const BYTES_BEFORE_THE_WRAP: usize = RAW_BLOCKS_BEFORE_THE_WRAP * WINDOW_BYTES;
/// Block header fields (RFC 8878, 3.1.1.2): last-block bit, type, size from bit 3.
const LAST_BLOCK: u32 = 1;
const RAW_BLOCK_TYPE: u32 = 0;
const COMPRESSED_BLOCK_TYPE: u32 = 2 << 1;
const BLOCK_SIZE_SHIFT: u32 = 3;
/// A raw literals header on 3 bytes: `Size_Format` 11, the count on 20 bits from bit 4
/// (RFC 8878, 3.1.1.3.1.1).
const RAW_LITERALS_THREE_BYTE_HEADER: u32 = 0b1100;
const LITERALS_COUNT_SHIFT: u32 = 4;
/// An `Offset_Value` is the offset plus 3 (RFC 8878, 3.1.1.4).
const NEW_OFFSET_BIAS: u32 = 3;
/// A prime below 256, so that the pseudo-random bytes do not repeat within a window.
const BYTE_PATTERN_MODULUS: usize = 251;

/// A sequence of `literal_count` literals then a match of `match_length` bytes at
/// `offset` bytes back.
#[derive(Debug, Clone, Copy)]
struct Step {
    literal_count: u32,
    match_length: u32,
    offset: u32,
}

const fn step(literal_count: u32, match_length: u32, offset: u32) -> Step {
    Step {
        literal_count,
        match_length,
        offset,
    }
}

fn block_header(block_type: u32, is_last: bool, size: usize) -> [u8; 3] {
    let last_bit = if is_last { LAST_BLOCK } else { 0 };
    let value = last_bit | block_type | (u32::try_from(size).unwrap() << BLOCK_SIZE_SHIFT);
    let [low, middle, high, _] = value.to_le_bytes();
    [low, middle, high]
}

/// Bytes that do not repeat within a window, different for each `seed`.
fn varied_bytes(byte_count: usize, seed: usize) -> Vec<u8> {
    (0..byte_count)
        .map(|index| u8::try_from((index * 7 + seed * 13) % BYTE_PATTERN_MODULUS).unwrap())
        .collect()
}

/// A compressed block of raw literals and the steps' sequences.
fn compressed_block(literals: &[u8], steps: &[Step]) -> Vec<u8> {
    let header = (u32::try_from(literals.len()).unwrap() << LITERALS_COUNT_SHIFT)
        | RAW_LITERALS_THREE_BYTE_HEADER;
    let mut content = header.to_le_bytes()[..3].to_vec();
    content.extend_from_slice(literals);
    let sequences: Vec<EncodedSequence> = steps
        .iter()
        .map(|each| EncodedSequence {
            literals_length: each.literal_count,
            match_length: each.match_length,
            offset_value: each.offset + NEW_OFFSET_BIAS,
        })
        .collect();
    write_sequences_section(
        &sequences,
        &SequenceTablesState::default(),
        &mut SequencesWorkspace::default(),
        &mut content,
    );
    let mut block = block_header(COMPRESSED_BLOCK_TYPE, true, content.len()).to_vec();
    block.extend(content);
    block
}

/// A frame of a 1 KiB window: three raw blocks of varied bytes, then the last block,
/// compressed, of `literals` and `steps`.
fn frame_after_the_wrap(literals: &[u8], steps: &[Step]) -> Vec<u8> {
    let mut frame = FRAME_MAGIC_NUMBER.to_le_bytes().to_vec();
    frame.extend([WINDOWED_DESCRIPTOR, ONE_KIBIBYTE_WINDOW]);
    for block in 0..RAW_BLOCKS_BEFORE_THE_WRAP {
        frame.extend(block_header(RAW_BLOCK_TYPE, false, WINDOW_BYTES));
        frame.extend(varied_bytes(WINDOW_BYTES, block));
    }
    frame.extend(compressed_block(literals, steps));
    frame
}

/// A frame of a 1 KiB window made of `block_count` raw blocks of `fill_byte`.
fn raw_frame(fill_byte: u8, block_count: usize) -> Vec<u8> {
    let mut frame = FRAME_MAGIC_NUMBER.to_le_bytes().to_vec();
    frame.extend([WINDOWED_DESCRIPTOR, ONE_KIBIBYTE_WINDOW]);
    for block in 0..block_count {
        let is_last = block + 1 == block_count;
        frame.extend(block_header(RAW_BLOCK_TYPE, is_last, WINDOW_BYTES));
        frame.extend(std::iter::repeat_n(fill_byte, WINDOW_BYTES));
    }
    frame
}

/// The frame's bytes, each sequence executed one byte at a time.
fn expected_output(literals: &[u8], steps: &[Step]) -> Vec<u8> {
    let mut output = Vec::new();
    for block in 0..RAW_BLOCKS_BEFORE_THE_WRAP {
        output.extend(varied_bytes(WINDOW_BYTES, block));
    }
    let mut next_literal = 0;
    for each in steps {
        let run_end = next_literal + usize::try_from(each.literal_count).unwrap();
        output.extend_from_slice(&literals[next_literal..run_end]);
        next_literal = run_end;
        let offset = usize::try_from(each.offset).unwrap();
        for _ in 0..each.match_length {
            output.push(output[output.len() - offset]);
        }
    }
    output.extend_from_slice(&literals[next_literal..]);
    output
}

fn read_through_the_ring(
    frame: &[u8],
    dictionary: Option<&Dictionary>,
) -> Result<Vec<u8>, DecodeError> {
    let parameters = DecompressionParameters::default();
    let mut decoder = read::Decoder::with_parameters(frame, &parameters, dictionary);
    let mut output = Vec::new();
    match decoder.read_to_end(&mut output) {
        Ok(_) => Ok(output),
        Err(error) => Err(*refusal_of(&error).unwrap()),
    }
}

fn write_through_the_ring(
    frame: &[u8],
    dictionary: Option<&Dictionary>,
) -> Result<Vec<u8>, DecodeError> {
    let parameters = DecompressionParameters::default();
    let mut decoder = write::Decoder::with_parameters(Vec::new(), &parameters, dictionary);
    let written = decoder.write_all(frame).and_then(|()| decoder.finish());
    match written {
        Ok(output) => Ok(output),
        Err(error) => Err(*refusal_of(&error).unwrap()),
    }
}

/// `decompress`'s result, after checking that both adapters give it.
fn one_shot_result_also_streamed(
    frame: &[u8],
    dictionary: Option<&Dictionary>,
) -> Result<Vec<u8>, DecodeError> {
    let one_shot = decompress(
        frame,
        &DecompressionParameters::default().limits(),
        dictionary,
    );
    assert_eq!(read_through_the_ring(frame, dictionary), one_shot, "read");
    assert_eq!(
        write_through_the_ring(frame, dictionary),
        one_shot,
        "written"
    );
    one_shot
}

#[test]
fn passing_matches_into_the_older_segment_and_across_it_read_as_one_shot() {
    let literals = varied_bytes(40, 9);
    // Positions in the newer segment: 2 then 32, 37 then 137, 140 then 160, 180.
    let steps = [
        step(2, 30, 8),
        step(5, 100, 70),
        step(3, 20, 1_024),
        step(10, 40, 600),
    ];
    let frame = frame_after_the_wrap(&literals, &steps);
    let output = one_shot_result_also_streamed(&frame, None).unwrap();
    assert_eq!(output, expected_output(&literals, &steps));
}

/// A match past the window, though no further back than the older segment and what the
/// block already wrote, is refused: the older segment is the window's, never a
/// dictionary reachable past it.
#[test]
fn breaking_an_offset_just_past_the_window_after_the_wrap_is_refused_as_one_shot_refuses_it() {
    let literals = varied_bytes(100, 3);
    let offset = 1_074;
    let frame = frame_after_the_wrap(&literals, &[step(100, 4, offset)]);
    let expected = DecodeError::Execution(ExecutionError::OffsetBeyondWindow {
        offset,
        window_size_bytes: 1_024,
    });
    assert_eq!(one_shot_result_also_streamed(&frame, None), Err(expected));
}

/// A dictionary longer than the window, given to a frame that has wrapped the ring: an
/// offset into its content is refused as dropped, one past it as beyond the history,
/// with the whole frame's counts and the dictionary's length (not the older segment's).
#[test]
fn breaking_a_dictionary_offset_after_the_wrap_is_refused_with_the_frames_counts() {
    const DICTIONARY_BYTES: usize = 2_000;
    let dictionary = Dictionary::raw_content(&varied_bytes(DICTIONARY_BYTES, 7));
    let literals = varied_bytes(10, 5);
    let decoded_bytes = BYTES_BEFORE_THE_WRAP + literals.len();
    let into_dictionary = u32::try_from(decoded_bytes + 1_500).unwrap();
    let dropped_frame = frame_after_the_wrap(&literals, &[step(10, 4, into_dictionary)]);
    let dropped = DecodeError::Execution(ExecutionError::DictionaryDropped {
        offset: into_dictionary,
        decoded_bytes,
        window_size_bytes: 1_024,
    });
    assert_eq!(
        one_shot_result_also_streamed(&dropped_frame, Some(&dictionary)),
        Err(dropped)
    );
    let past_dictionary = u32::try_from(decoded_bytes + 2_500).unwrap();
    let beyond_frame = frame_after_the_wrap(&literals, &[step(10, 4, past_dictionary)]);
    let beyond = DecodeError::Execution(ExecutionError::OffsetBeyondHistory {
        offset: past_dictionary,
        available_bytes: decoded_bytes + DICTIONARY_BYTES,
    });
    assert_eq!(
        one_shot_result_also_streamed(&beyond_frame, Some(&dictionary)),
        Err(beyond)
    );
}

/// A dictionary given to a frame that no longer reaches it changes nothing of the bytes
/// read after the wrap.
#[test]
fn neutral_a_dictionary_changes_nothing_once_the_ring_has_wrapped() {
    let dictionary = Dictionary::raw_content(&varied_bytes(2_000, 7));
    let literals = varied_bytes(40, 9);
    let steps = [step(2, 30, 8), step(5, 100, 70), step(3, 20, 1_024)];
    let frame = frame_after_the_wrap(&literals, &steps);
    let without = one_shot_result_also_streamed(&frame, None).unwrap();
    let with = one_shot_result_also_streamed(&frame, Some(&dictionary)).unwrap();
    assert_eq!(with, without);
}

/// Every distance into the older segment, at both edges of the wide copies, from the
/// newer segment's first positions: the bytes copied are read back where they were.
#[test]
fn inverse_every_distance_into_the_older_segment_reads_back_the_bytes_copied() {
    let literals = varied_bytes(64, 11);
    for offset in [1, 15, 16, 31, 32, 33, 63, 64, 65, 500, 1_023, 1_024] {
        for literal_count in [0, 1, 15, 16, 40] {
            for match_length in [3, 16, 33, 200] {
                let steps = [step(literal_count, match_length, offset)];
                let frame = frame_after_the_wrap(&literals, &steps);
                let label = format!("offset {offset}, {literal_count} literals, {match_length}");
                let output = one_shot_result_also_streamed(&frame, None);
                assert_eq!(output, Ok(expected_output(&literals, &steps)), "{label}");
            }
        }
    }
}

/// Matches into the older segment sit among matches within the newer one, in blocks of
/// many sequences: the fast path's loop stops at each and resumes, and the block reads
/// as one-shot.
#[test]
fn derived_many_sequences_mixing_both_segments_read_as_one_shot() {
    // 315 literals and 354 match bytes: within the block maximum of the 1 KiB window.
    let literals = varied_bytes(400, 13);
    let mut steps = Vec::new();
    for index in 0..40_u32 {
        let reaches_older = index % 3 == 0;
        let offset = if reaches_older {
            1_000 - index
        } else {
            20 + index
        };
        steps.push(step(5 + index % 7, 3 + index % 13, offset));
    }
    let frame = frame_after_the_wrap(&literals, &steps);
    let output = one_shot_result_also_streamed(&frame, None).unwrap();
    assert_eq!(output, expected_output(&literals, &steps));
}

/// The ring's areas are not zero-filled: a frame read after another finds that frame's bytes in
/// the ring. The block decoder writes every byte of its area before it reads it, so the bytes
/// left there change nothing: the stream reads as one-shot, where the vector's areas are
/// zero-filled.
#[test]
fn neutral_bytes_left_in_the_ring_by_an_earlier_frame_change_nothing() {
    const LEFT_BYTE: u8 = 0xEE;
    const RAW_BLOCKS_LEFT: usize = 4;
    let literals = varied_bytes(40, 9);
    let steps = [
        step(2, 30, 8),
        step(5, 100, 70),
        step(3, 20, 1_024),
        step(10, 40, 600),
    ];
    let mut stream = raw_frame(LEFT_BYTE, RAW_BLOCKS_LEFT);
    stream.extend(frame_after_the_wrap(&literals, &steps));
    let mut expected = vec![LEFT_BYTE; RAW_BLOCKS_LEFT * WINDOW_BYTES];
    expected.extend(expected_output(&literals, &steps));
    assert_eq!(one_shot_result_also_streamed(&stream, None), Ok(expected));
}
