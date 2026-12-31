// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! XXH64, FSE, Huffman and the repeat offsets, against the examples and tables of the
//! specification (RFC 8878, sections 3.1.1.5, 4.1 and 4.2; doc at `zstd@5a241e6`).

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

use super::appendix_a::{
    APPENDIX_A_LITERALS_LENGTHS, APPENDIX_A_MATCH_LENGTHS, APPENDIX_A_OFFSETS,
};
use bitcoin2050_zstd::decode::{DecodeError, decompress};
use bitcoin2050_zstd::error::BitstreamError;
use bitcoin2050_zstd::fse::{
    FseAlphabet, FseDecodeTable, FseError, predefined_table, read_distribution,
};
use bitcoin2050_zstd::huffman::{
    HuffmanDecodeTable, HuffmanError, TreeSource, decode_stream, read_tree,
};
use bitcoin2050_zstd::limits::{DecoderLimits, REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES};
use bitcoin2050_zstd::literals::LiteralsError;
use bitcoin2050_zstd::sequences::{INITIAL_REPEAT_OFFSETS, SequencesError, resolve_offset};
use bitcoin2050_zstd::xxhash64::xxh64;

/// One row of Appendix A: symbol, number of bits, base.
type AppendixRow = (u8, u8, u16);

/// Weights of the specification's example: A=4, B=3, C=2, D=0, E=1,
/// and F deduced (1). The symbols are the bytes 'A' to 'F'; every byte before 'A' is
/// written with weight 0.
fn example_weights() -> Vec<u8> {
    let mut weights = vec![0_u8; usize::from(b'A')];
    weights.extend_from_slice(&[4, 3, 2, 0, 1]);
    weights
}

#[test]
fn passing_xxh64_of_the_empty_input_is_the_published_value() {
    // The XXH64 of zero bytes with seed 0, as `xxhsum -H64` prints it.
    assert_eq!(xxh64(b"", 0), 0xEF46_DB37_51D8_E999);
}

#[test]
fn passing_the_specification_huffman_example_decodes_abef_with_erratum_8668() {
    let table =
        HuffmanDecodeTable::from_written_weights(&example_weights(), TreeSource::Frame).unwrap();
    assert_eq!(table.code_bits(), 4);
    // The document prints "00010000 00001101" for "ABEF", but its own
    // codes give E = 0000 and F = 0001: RFC 8878 erratum 8668 (reported 03/12/2025)
    // corrects the stream to "00000001 00001101", first byte 0x01.
    let mut output = [0_u8; 4];
    decode_stream(&table, &[0x01, 0x0D], &mut output).unwrap();
    assert_eq!(&output, b"ABEF");
}

#[test]
fn passing_the_uncorrected_example_stream_decodes_abfe_as_the_codes_say() {
    let table =
        HuffmanDecodeTable::from_written_weights(&example_weights(), TreeSource::Frame).unwrap();
    let mut output = [0_u8; 4];
    decode_stream(&table, &[0x10, 0x0D], &mut output).unwrap();
    assert_eq!(&output, b"ABFE");
}

#[test]
fn passing_the_repeat_offsets_follow_the_specification_table() {
    // Doc l. 980-991, with the RFC erratum on 3.1.1.5 (the next-to-last row's
    // offset_value is 3). Rows: offset_value, literals_length, then the three offsets.
    let rows: [(u32, u32, [u32; 3]); 9] = [
        (1114, 11, [1111, 1, 4]),
        (1, 22, [1111, 1, 4]),
        (2225, 22, [2222, 1111, 1]),
        (1114, 111, [1111, 2222, 1111]),
        (3336, 33, [3333, 1111, 2222]),
        (2, 22, [1111, 3333, 2222]),
        (3, 33, [2222, 1111, 3333]),
        (3, 0, [2221, 2222, 1111]),
        (1, 0, [2222, 2221, 1111]),
    ];
    let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
    for (offset_value, literals_length, expected) in rows {
        let offset = resolve_offset(offset_value, literals_length, &mut repeat_offsets).unwrap();
        assert_eq!(
            repeat_offsets, expected,
            "after offset_value {offset_value}"
        );
        assert_eq!(offset, expected[0]);
    }
}

#[test]
fn breaking_an_fse_accuracy_above_the_alphabet_maximum_is_refused() {
    // Low four bits 5: accuracy 10, above 9 for literals lengths.
    assert_eq!(
        read_distribution(&[0x05, 0xFF], FseAlphabet::LiteralsLengths),
        Err(FseError::AccuracyLogTooLarge {
            accuracy_log: 10,
            largest: 9
        })
    );
}

#[test]
fn breaking_a_stream_ending_with_a_zero_byte_or_empty_is_refused() {
    let table =
        HuffmanDecodeTable::from_written_weights(&example_weights(), TreeSource::Frame).unwrap();
    let mut output = [0_u8; 1];
    assert_eq!(
        decode_stream(&table, &[0x10, 0x00], &mut output),
        Err(HuffmanError::Stream(BitstreamError::MissingEndMark))
    );
    assert_eq!(
        decode_stream(&table, &[], &mut output),
        Err(HuffmanError::Stream(BitstreamError::Empty))
    );
}

#[test]
fn breaking_a_huffman_stream_asked_for_one_symbol_too_many_is_refused() {
    let table =
        HuffmanDecodeTable::from_written_weights(&example_weights(), TreeSource::Frame).unwrap();
    let mut output = [0_u8; 5];
    assert_eq!(
        decode_stream(&table, &[0x10, 0x0D], &mut output),
        Err(HuffmanError::StreamNotExactlyConsumed)
    );
}

#[test]
fn breaking_invalid_weights_are_refused_with_their_reason() {
    let cases: [(&[u8], HuffmanError); 4] = [
        (&[0, 0], HuffmanError::AllWeightsZero),
        (&[3, 1], HuffmanError::IncompleteTree),
        (&[2], HuffmanError::MissingWeightOne),
        (
            &[11, 11],
            HuffmanError::CodeTooLong {
                code_bits: 12,
                largest: 11,
            },
        ),
    ];
    for (weights, expected) in cases {
        assert_eq!(
            HuffmanDecodeTable::from_written_weights(weights, TreeSource::Frame),
            Err(expected),
            "{weights:?}"
        );
    }
}

#[test]
fn breaking_a_repeat_offset_resolving_to_zero_is_refused() {
    let mut repeat_offsets = [1, 4, 8];
    assert_eq!(
        resolve_offset(3, 0, &mut repeat_offsets),
        Err(SequencesError::ZeroOffset)
    );
}

#[test]
fn neutral_a_repeat_of_the_first_offset_with_literals_changes_nothing() {
    let mut repeat_offsets = [7, 9, 11];
    assert_eq!(resolve_offset(1, 5, &mut repeat_offsets), Ok(7));
    assert_eq!(repeat_offsets, [7, 9, 11]);
}

#[test]
fn neutral_an_rle_table_reads_no_bit() {
    let table = FseDecodeTable::single_symbol(17);
    assert_eq!(table.accuracy_log(), 0);
    assert_eq!(table.entries().len(), 1);
    assert_eq!(table.entries()[0].bit_count, 0);
    assert_eq!(table.entries()[0].symbol, 17);
}

#[test]
fn inverse_a_repeat_of_the_second_offset_twice_restores_the_order() {
    let mut repeat_offsets = [100, 200, 300];
    assert_eq!(resolve_offset(2, 1, &mut repeat_offsets), Ok(200));
    assert_eq!(repeat_offsets, [200, 100, 300]);
    assert_eq!(resolve_offset(2, 1, &mut repeat_offsets), Ok(100));
    assert_eq!(repeat_offsets, [100, 200, 300]);
}

#[test]
fn derived_predefined_tables_equal_appendix_a_of_the_specification() {
    let cases: [(FseAlphabet, &[AppendixRow]); 3] = [
        (FseAlphabet::LiteralsLengths, &APPENDIX_A_LITERALS_LENGTHS),
        (FseAlphabet::MatchLengths, &APPENDIX_A_MATCH_LENGTHS),
        (FseAlphabet::Offsets, &APPENDIX_A_OFFSETS),
    ];
    for (alphabet, appendix_rows) in cases {
        let table = predefined_table(alphabet);
        assert_eq!(table.entries().len(), appendix_rows.len(), "{alphabet:?}");
        for (state, (entry, (symbol, bit_count, baseline))) in
            table.entries().iter().zip(appendix_rows).enumerate()
        {
            assert_eq!(
                (entry.symbol, entry.bit_count, entry.baseline),
                (*symbol, *bit_count, *baseline),
                "{alphabet:?} state {state}"
            );
        }
    }
}

#[test]
fn derived_every_state_of_a_table_reaches_only_states_of_the_table() {
    for alphabet in [
        FseAlphabet::LiteralsLengths,
        FseAlphabet::MatchLengths,
        FseAlphabet::Offsets,
    ] {
        let table = predefined_table(alphabet);
        let table_size = table.entries().len();
        for entry in table.entries() {
            let highest_next_state = usize::from(entry.baseline) + (1 << entry.bit_count) - 1;
            assert!(highest_next_state < table_size, "{alphabet:?}: {entry:?}");
        }
    }
}

/// Output limit of the frames below: far above what they regenerate.
const FRAME_OUTPUT_LIMIT_BYTES: u64 = 1 << 20;

fn decode_frame(frame: &[u8]) -> Result<Vec<u8>, DecodeError> {
    let limits = DecoderLimits::new(
        REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES,
        FRAME_OUTPUT_LIMIT_BYTES,
    );
    decompress(frame, &limits, None)
}

/// A frame of one compressed block (1 KiB window) whose literals section is compressed in
/// four streams: 8 literals, a tree of two symbols written directly (header `0x80`, one
/// weight of 1, the second deduced), then `streams` (jump table and streams), then a
/// sequences section of no sequence.
fn four_stream_literals_frame(streams: &[u8]) -> Vec<u8> {
    const TREE: [u8; 2] = [0x80, 0x10];
    const LITERALS_COUNT: u32 = 8;
    // `Literals_Block_Type` 2 (compressed), `Size_Format` 1 (four streams, sizes on
    // 10 bits each): the header is three bytes.
    const COMPRESSED_LITERALS_FOUR_STREAMS: u32 = 0b0110;
    let compressed_size = u32::try_from(TREE.len() + streams.len()).unwrap();
    let header = COMPRESSED_LITERALS_FOUR_STREAMS | (LITERALS_COUNT << 4) | (compressed_size << 14);
    let [header_low, header_middle, header_high, _] = header.to_le_bytes();
    let mut content = vec![header_low, header_middle, header_high];
    content.extend_from_slice(&TREE);
    content.extend_from_slice(streams);
    // `Number_of_Sequences` 0: the block is its literals.
    content.push(0);
    let block_size = u32::try_from(content.len()).unwrap();
    // Last block (bit 0), `Compressed_Block` (2, bits 1-2), size from bit 3.
    let block_header = (block_size << 3) | (2 << 1) | 1;
    let [block_low, block_middle, block_high, _] = block_header.to_le_bytes();
    // Magic number, a descriptor with no flag, a window descriptor of 1 KiB.
    let mut frame = vec![0x28, 0xB5, 0x2F, 0xFD, 0x00, 0x00];
    frame.extend_from_slice(&[block_low, block_middle, block_high]);
    frame.extend_from_slice(&content);
    frame
}

/// The jump table names first three streams of 1 byte each, and only 3 bytes follow it: nothing
/// is left for the fourth stream.
#[test]
fn breaking_a_jump_table_that_leaves_nothing_to_the_fourth_stream_is_refused() {
    let jump_table_and_streams = [0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0xFF, 0xFF, 0xFF];

    let refusal = decode_frame(&four_stream_literals_frame(&jump_table_and_streams));

    assert_eq!(
        refusal,
        Err(DecodeError::Literals(LiteralsError::BadJumpTable))
    );
}

/// Four streams need a jump table of 6 bytes; 5 are refused.
#[test]
fn breaking_four_streams_without_a_whole_jump_table_are_refused() {
    let short_jump_table = [0x01, 0x00, 0x01, 0x00, 0x01];

    let refusal = decode_frame(&four_stream_literals_frame(&short_jump_table));

    assert_eq!(
        refusal,
        Err(DecodeError::Literals(LiteralsError::BadJumpTable))
    );
}

/// A header byte below 128 announces that many bytes of FSE-compressed weights; 16 announced and none given is a description longer than its input.
#[test]
fn breaking_a_tree_description_longer_than_its_input_is_refused() {
    let announcing_sixteen_bytes = [0x10];

    let refusal = read_tree(&announcing_sixteen_bytes, TreeSource::Frame);

    assert_eq!(
        refusal.map(|(_, description_bytes)| description_bytes),
        Err(HuffmanError::TruncatedDescription {
            needed_bytes: 17,
            available_bytes: 1
        })
    );
}

/// Weights written directly, two of them in one byte (header `0x81`), with the byte missing.
#[test]
fn breaking_direct_weights_cut_before_their_byte_are_refused() {
    let two_weights_announced = [0x81];

    let refusal = read_tree(&two_weights_announced, TreeSource::Frame);

    assert_eq!(
        refusal.map(|(_, description_bytes)| description_bytes),
        Err(HuffmanError::TruncatedDescription {
            needed_bytes: 2,
            available_bytes: 1
        })
    );
}

/// The frame of the jump table tests with a jump table that leaves a stream to the fourth
/// one: the tree and the streams are read, so the refusals above are the jump table's.
#[test]
fn neutral_a_jump_table_that_fits_its_streams_reaches_the_streams() {
    let jump_table_and_streams = [0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0xFF, 0xFF, 0xFF, 0xFF];

    let decoded = decode_frame(&four_stream_literals_frame(&jump_table_and_streams));

    assert!(
        !matches!(
            decoded,
            Err(DecodeError::Literals(LiteralsError::BadJumpTable))
        ),
        "{decoded:?}"
    );
}
