// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The example frames of the reference's notes on decoders, `facebook/zstd@5a241e6
//! doc/decompressor_errata.md` and `doc/decompressor_permissive.md` (hexadecimal frames
//! quoted from those documents, which permit copying with their notice).
//!
//! The permissive list is the closed list of frames that zstd 1.5.7 accepts while the
//! specification declares them corrupt: each one is refused here with its exact error. The
//! errata are valid frames that old decoders refused.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

use bitcoin2050_zstd::decode::{DecodeError, decompress};
use bitcoin2050_zstd::dictionary::Dictionary;
use bitcoin2050_zstd::error::BitstreamError;
use bitcoin2050_zstd::execute::ExecutionError;
use bitcoin2050_zstd::fse::FseError;
use bitcoin2050_zstd::huffman::HuffmanError;
use bitcoin2050_zstd::limits::{DecoderLimits, REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES};
use bitcoin2050_zstd::literals::LiteralsError;
use bitcoin2050_zstd::sequences::SequencesError;

fn bytes_of(hexadecimal: &str) -> Vec<u8> {
    let digits: Vec<u8> = hexadecimal.bytes().filter(u8::is_ascii_hexdigit).collect();
    digits
        .chunks(2)
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect()
}

fn decode(hexadecimal: &str) -> Result<Vec<u8>, DecodeError> {
    let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, 1 << 20);
    decompress(&bytes_of(hexadecimal), &limits, None)
}

fn huffman_error(error: HuffmanError) -> DecodeError {
    DecodeError::Literals(LiteralsError::Huffman(error))
}

#[test]
fn passing_errata_a_first_rle_block_of_128_kib_then_another_decodes() {
    let output = decode("28b5 2ffd a001 0002 0002 0010 000b 0000 00").unwrap();
    assert_eq!(output.len(), 131_073);
    assert!(output.iter().all(|byte| *byte == output[0]));
}

#[test]
fn passing_errata_a_tiny_last_fse_table_decodes_as_the_reference_does() {
    // Output of zstd 1.5.7 on this frame (`zstd -d`), 39 bytes.
    let expected =
        bytes_of("f3f3f3f3f3f1f1f1f1f1f0f0f0f0f0ecececececebebebebebc6c6c6c6c5c7f09d43000000e0e0");
    assert_eq!(
        decode(
            "28b5 2ffd 2027 c500 0080 f3f1 f0ec ebc6 c5c7 f09d 4300 0000 e0e0 0658 0100 603e 52"
        )
        .unwrap(),
        expected
    );
}

#[test]
fn passing_errata_a_raw_content_dictionary_of_one_byte_is_used() {
    let dictionary = Dictionary::parse(&bytes_of("63")).unwrap();
    let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, 1 << 20);
    let frame = bytes_of("28b5 2ffd 2006 3500 0000 0100 0c0e 08");
    assert_eq!(
        decompress(&frame, &limits, Some(&dictionary)).unwrap(),
        b"cccccc"
    );
}

#[test]
fn passing_errata_a_sequence_count_of_zero_on_two_bytes_ends_the_section() {
    // `doc/decompressor_errata.md`, "No sequence using the 2-bytes format": decoders up to
    // 1.5.5 refused it. Built here: window 1 KiB, one compressed block of 6 bytes with
    // raw literals "abc" and the count 0 written `0x80 0x00`.
    assert_eq!(
        decode("28b5 2ffd 0000 3500 0018 6162 6380 00").unwrap(),
        b"abc"
    );
}

#[test]
fn breaking_errata_a_two_byte_compressed_block_in_a_window_of_zero_is_refused_as_the_reference_does()
 {
    // The errata's example predates the rule that `Block_Maximum_Size` bounds the
    // content too (doc 0.4.5); zstd 1.5.7 refuses it as well.
    assert_eq!(
        decode("28b5 2ffd 2000 1500 0000 00"),
        Err(DecodeError::BlockTooLarge {
            block_size_bytes: 2,
            block_maximum_bytes: 0
        })
    );
}

#[test]
fn breaking_permissive_huffman_weight_tables_naming_symbols_above_11_are_refused() {
    let expected = Err(huffman_error(HuffmanError::WeightsTable(
        FseError::SymbolOutOfRange {
            symbol: 12,
            largest: 11,
        },
    )));
    assert_eq!(
        decode("28b5 2ffd 0000 6d00 0042 4002 0610 f0fb 0142 0400 1000"),
        expected
    );
    assert_eq!(
        decode("28b5 2ffd 0000 6d00 0042 4002 0610 f0fb 5f42 0400 1000"),
        expected
    );
}

#[test]
fn breaking_permissive_fse_descriptions_that_run_past_their_input_are_refused() {
    assert_eq!(
        decode("28b5 2ffd 0000 2000 0061 6263 6475 0000 0001 9480 4444 4444 4444 4400 152a"),
        Err(DecodeError::Sequences(SequencesError::Table(
            FseError::Bitstream(BitstreamError::ForwardOverrun {
                needed_bits: 89,
                available_bits: 88
            })
        )))
    );
    assert_eq!(
        decode("28b5 2ffd 0000 7d00 0012 c002 0911 3004 3801 27f0 02d6 0300"),
        Err(huffman_error(HuffmanError::WeightsTable(
            FseError::Bitstream(BitstreamError::ForwardOverrun {
                needed_bits: 74,
                available_bits: 72
            })
        )))
    );
}

#[test]
fn breaking_permissive_the_two_reserved_content_sizes_are_refused() {
    assert_eq!(
        decode("28b5 2ffd c000 ffff ffff ffff ffff 1900 0041 4243"),
        Err(DecodeError::ReservedContentSize {
            content_size: u64::MAX
        })
    );
    assert_eq!(
        decode("28b5 2ffd c000 feff ffff ffff ffff 1900 0041 4243"),
        Err(DecodeError::ReservedContentSize {
            content_size: u64::MAX - 1
        })
    );
}

#[test]
fn breaking_permissive_an_fse_table_with_a_single_symbol_is_refused() {
    assert_eq!(
        decode("28b5 2ffd 0000 2000 0061 6263 6445 0000 0001 94f0 0302 0080"),
        Err(DecodeError::Sequences(SequencesError::Table(
            FseError::SingleSymbol { symbol: 0 }
        )))
    );
}

#[test]
fn breaking_permissive_an_rle_block_in_a_window_of_zero_is_refused() {
    assert_eq!(
        decode("28b5 2ffd 2000 0300 0061"),
        Err(DecodeError::BlockTooLarge {
            block_size_bytes: 1,
            block_maximum_bytes: 0
        })
    );
}

#[test]
fn breaking_permissive_a_huffman_stream_not_exactly_consumed_is_refused() {
    let frame = "28b5 2ffd 0000 bd01 0006 d40c 8121 0a00 0b00 0b00 ffff ffff ffff ffff ff01 ffff ffff ffff ffff ffff 01ff ffff ffff ffff ffff ff01 ffff ffff ffff ffff ffff 0100";
    assert_eq!(
        decode(frame),
        Err(huffman_error(HuffmanError::StreamNotExactlyConsumed))
    );
}

#[test]
fn breaking_permissive_huffman_codes_of_12_bits_in_a_frame_are_refused() {
    assert_eq!(
        decode("28b5 2ffd 0000 6500 0042 0002 8bcb a987 6543 211f 00"),
        Err(huffman_error(HuffmanError::WeightTooLarge {
            symbol: 0,
            weight: 12
        }))
    );
}

#[test]
fn breaking_permissive_a_match_into_a_formatted_dictionary_header_is_refused() {
    let dictionary = Dictionary::parse(&bytes_of(
        "37a4 30ec 0100 0000 8010 103f 103f 103f 0400 0000 0400 0000 0400 0000 4141 4141 4141 4141 4141 4141 4141 4141",
    ))
    .unwrap();
    let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, 1 << 20);
    let frame = bytes_of("28b5 2ffd 0300 0100 0000 3d00 0000 0154 0005 012f");
    assert_eq!(
        decompress(&frame, &limits, Some(&dictionary)),
        Err(DecodeError::Execution(
            ExecutionError::OffsetBeyondHistory {
                offset: 44,
                available_bytes: 16
            }
        ))
    );
}

#[test]
fn breaking_permissive_truncated_huffman_initial_states_are_refused() {
    assert_eq!(
        decode("28b5 2ffd 0000 5500 0072 8001 0420 7e1f 02aa 00"),
        Err(huffman_error(HuffmanError::TruncatedInitialStates))
    );
}

#[test]
fn breaking_permissive_a_repeat_offset_of_zero_is_refused() {
    assert_eq!(
        decode("28b5 2ffd 0000 4500 0008 0002 002f 430b ae"),
        Err(DecodeError::Sequences(SequencesError::ZeroOffset))
    );
}

#[test]
fn breaking_fuzz_found_a_compressed_block_of_size_zero_is_refused() {
    // Found by fuzzing: zstd 1.5.7 decodes it as empty, the reference at 5a241e6 refuses it
    // ("Only raw blocks can have an empty payload").
    assert_eq!(
        decode("28b5 2ffd 0030 0500 00"),
        Err(DecodeError::EmptyCompressedBlock)
    );
}

#[test]
fn breaking_fuzz_found_a_frame_ending_with_an_empty_block_still_checks_its_content_size() {
    // Found by fuzzing: one byte regenerated for 655 361 announced. zstd 1.5.7 skips the size
    // check when the last block is empty; the reference at 5a241e6 performs it ("An empty last
    // block ends the frame here, so the content size check ... must be performed at this point
    // as well", lib/decompress/zstd_decompress.c).
    assert_eq!(
        decode("28b5 2ffd 8452 0100 0a00 0800 0013 0000 0000 0000 0100 0098 0a9f 3b"),
        Err(DecodeError::ContentSizeMismatch {
            announced_bytes: 655_361,
            regenerated_bytes: 1
        })
    );
}

#[test]
fn neutral_a_dictionary_with_a_12_bit_huffman_table_is_accepted_where_a_frame_is_not() {
    // Code lengths 1 to 12, and a second code of 12 bits: weights 12 down to 1, then
    // the deduced last weight 1. Refused in a frame, accepted in a dictionary.
    use bitcoin2050_zstd::huffman::{HuffmanDecodeTable, TreeSource};
    let weights = [12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1];
    assert_eq!(
        HuffmanDecodeTable::from_written_weights(&weights, TreeSource::Frame),
        Err(HuffmanError::WeightTooLarge {
            symbol: 0,
            weight: 12
        })
    );
    let table = HuffmanDecodeTable::from_written_weights(&weights, TreeSource::Dictionary).unwrap();
    assert_eq!(table.code_bits(), 12);
}

/// "Non-zeroes reserved bits" (last version affected: v1.5.5), the eleventh case of the
/// document, which gives no example frame: raw literals `abcd`, one sequence, and a modes byte
/// of `0x01`, whose reserved low bits "must be all-zeroes" (`zstd_compression_format.md` l.
/// 674-679).
#[test]
fn breaking_permissive_a_sequences_modes_byte_with_reserved_bits_set_is_refused() {
    for either_bit_or_both in [
        "28b5 2ffd 0000 3d00 0020 6162 6364 0101",
        "28b5 2ffd 0000 3d00 0020 6162 6364 0102",
        "28b5 2ffd 0000 3d00 0020 6162 6364 0103",
    ] {
        assert_eq!(
            decode(either_bit_or_both),
            Err(DecodeError::Sequences(SequencesError::ReservedModeBits)),
            "{either_bit_or_both}"
        );
    }
}

/// The document lists eleven cases: ten with an example frame, and the reserved bits without one.
#[test]
fn derived_every_case_of_the_permissive_document_has_its_test() {
    let source = include_str!("reference_examples.rs");
    let permissive_tests = source
        .lines()
        .filter(|line| line.starts_with("fn breaking_permissive_"))
        .count();
    assert_eq!(permissive_tests, 11);
}
