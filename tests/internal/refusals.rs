// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Each refusal of the decoder with its exact error, and the list of all of them.
//!
//! The frames are built by hand from RFC 8878; the dictionary is the example of zstd's
//! `doc/decompressor_permissive.md` ("Matches into a formatted dictionary header"), with one field
//! changed per test.

use std::fs;
use std::path::{Path, PathBuf};

use bitcoin2050_zstd::decode::{DecodeError, FRAME_MAGIC_NUMBER, decompress};
use bitcoin2050_zstd::dictionary::{Dictionary, DictionaryError};
use bitcoin2050_zstd::fse::FseAlphabet;
use bitcoin2050_zstd::huffman::{HuffmanDecodeTable, HuffmanError, TreeSource};
use bitcoin2050_zstd::limits::{DecoderLimits, REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES};
use bitcoin2050_zstd::literals::LiteralsError;
use bitcoin2050_zstd::sequences::SequencesError;

use super::support::sources::code_of;

/// Output limit of these tests: far above every frame they build.
const TEST_OUTPUT_LIMIT_BYTES: u64 = 1 << 20;
/// `Frame_Header_Descriptor` with every flag clear: a window descriptor follows, no
/// content size, no dictionary identifier, no checksum.
const PLAIN_FRAME_HEADER_DESCRIPTOR: u8 = 0x00;
/// `Window_Descriptor` 0: a window of 1 KiB, so `Block_Maximum_Size` is 1 024 bytes.
const ONE_KIBIBYTE_WINDOW_DESCRIPTOR: u8 = 0x00;
const ONE_KIBIBYTE_BLOCK_MAXIMUM_BYTES: usize = 1_024;
const COMPRESSED_BLOCK_TYPE: u32 = 2;
const RESERVED_BLOCK_TYPE: u32 = 3;
/// Bit 3 of `Frame_Header_Descriptor` is reserved.
const RESERVED_BIT_FRAME_HEADER_DESCRIPTOR: u8 = 0x08;

/// The example dictionary of the permissive document: magic number, identifier 1, a
/// Huffman tree, three FSE tables, the repeat offsets 4, 4, 4, then 16 bytes of content.
const EXAMPLE_DICTIONARY_HEAD: &str = "37a4 30ec 0100 0000 8010 103f 103f 103f";
const EXAMPLE_DICTIONARY_CONTENT: &str = "4141 4141 4141 4141 4141 4141 4141 4141";
const EXAMPLE_DICTIONARY_CONTENT_BYTES: usize = 16;

fn bytes_of(hexadecimal: &str) -> Vec<u8> {
    let digits: Vec<u8> = hexadecimal.bytes().filter(u8::is_ascii_hexdigit).collect();
    digits
        .chunks(2)
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect()
}

fn block_header(block_type: u32, block_size: usize, is_last: bool) -> [u8; 3] {
    let value = (u32::try_from(block_size).unwrap() << 3) | (block_type << 1) | u32::from(is_last);
    let [low, middle, high, _] = value.to_le_bytes();
    [low, middle, high]
}

/// A frame with a 1 KiB window and a single block, the last one.
fn one_block_frame(block_type: u32, content: &[u8]) -> Vec<u8> {
    let mut frame = FRAME_MAGIC_NUMBER.to_le_bytes().to_vec();
    frame.push(PLAIN_FRAME_HEADER_DESCRIPTOR);
    frame.push(ONE_KIBIBYTE_WINDOW_DESCRIPTOR);
    frame.extend(block_header(block_type, content.len(), true));
    frame.extend_from_slice(content);
    frame
}

fn decode(frame: &[u8]) -> Result<Vec<u8>, DecodeError> {
    let limits = DecoderLimits::new(
        REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES,
        TEST_OUTPUT_LIMIT_BYTES,
    );
    decompress(frame, &limits, None)
}

/// The example dictionary with its three repeat offsets replaced.
fn example_dictionary_with_repeat_offsets(repeat_offsets_hexadecimal: &str) -> Vec<u8> {
    let text = format!(
        "{EXAMPLE_DICTIONARY_HEAD} {repeat_offsets_hexadecimal} {EXAMPLE_DICTIONARY_CONTENT}"
    );
    bytes_of(&text)
}

/// The block of the permissive document's "single symbol" example, rewritten with RLE
/// tables: raw literals `abcd`, one sequence (literals length 4, offset code 2, match
/// length 3), then the given one-byte bitstream.
fn abcd_block_with_bitstream(bitstream_byte: u8) -> Vec<u8> {
    // Literals: raw, 4 bytes, `Size_Format` 00 (one header byte, size << 3).
    let mut content = vec![0x20, b'a', b'b', b'c', b'd'];
    // One sequence; modes byte: all three tables in RLE mode.
    content.extend([0x01, 0x54]);
    // RLE symbols: literals length code 4, offset code 2, match length code 0.
    content.extend([0x04, 0x02, 0x00]);
    content.push(bitstream_byte);
    content
}

fn crate_directory() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn files_in(directory: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = fs::read_dir(directory)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    files.sort();
    files
}

/// Every refusal the decoder can reach, as `(error type, variant)`. Unreachable variants are
/// left out and reported apart: `SequencesError::CodeOutOfRange`,
/// `LiteralsError::TreeLongerThanSection`.
const REACHABLE_REFUSALS: [(&str, &str); 46] = [
    ("DecodeError", "UnknownMagicNumber"),
    ("DecodeError", "ReservedBitSet"),
    ("DecodeError", "ReservedContentSize"),
    ("DecodeError", "DictionaryRequired"),
    ("DecodeError", "DictionaryMismatch"),
    ("DecodeError", "ReservedBlockType"),
    ("DecodeError", "BlockTooLarge"),
    ("DecodeError", "EmptyCompressedBlock"),
    ("DecodeError", "ContentSizeMismatch"),
    ("DecodeError", "ChecksumMismatch"),
    ("LiteralsError", "TooManyLiterals"),
    ("LiteralsError", "TooFewLiteralsForFourStreams"),
    ("LiteralsError", "MissingPreviousTree"),
    ("LiteralsError", "BadJumpTable"),
    ("SequencesError", "BytesAfterZeroSequences"),
    ("SequencesError", "TooManySequences"),
    ("SequencesError", "ReservedModeBits"),
    ("SequencesError", "RleSymbolOutOfRange"),
    ("SequencesError", "MissingRepeatTable"),
    ("SequencesError", "BitstreamNotExactlyConsumed"),
    ("SequencesError", "ZeroOffset"),
    ("ExecutionError", "LiteralsOverrun"),
    ("ExecutionError", "BlockTooLarge"),
    ("ExecutionError", "OffsetBeyondWindow"),
    ("ExecutionError", "DictionaryDropped"),
    ("ExecutionError", "OffsetBeyondHistory"),
    ("HuffmanError", "TruncatedDescription"),
    ("HuffmanError", "TruncatedInitialStates"),
    ("HuffmanError", "TooManyWeights"),
    ("HuffmanError", "WeightTooLarge"),
    ("HuffmanError", "AllWeightsZero"),
    ("HuffmanError", "CodeTooLong"),
    ("HuffmanError", "IncompleteTree"),
    ("HuffmanError", "MissingWeightOne"),
    ("HuffmanError", "StreamNotExactlyConsumed"),
    ("FseError", "AccuracyLogTooLarge"),
    ("FseError", "SymbolOutOfRange"),
    ("FseError", "SingleSymbol"),
    ("DictionaryError", "ZeroId"),
    ("DictionaryError", "TruncatedRepeatOffsets"),
    ("DictionaryError", "BadRepeatOffset"),
    ("BitstreamError", "Empty"),
    ("BitstreamError", "MissingEndMark"),
    ("BitstreamError", "ForwardOverrun"),
    ("LimitExceeded", "Window"),
    ("LimitExceeded", "Output"),
];

/// Two different frames: otherwise level 22 would be read by no test.
#[test]
fn derived_the_level_22_vector_is_not_a_copy_of_the_level_19_vector() {
    let vectors = crate_directory().join("tests/vectors");
    let level_19 = fs::read(vectors.join("records-40k.l19.zst")).unwrap();
    let level_22 = fs::read(vectors.join("records-40k.l22.zst")).unwrap();
    assert!(
        level_19 != level_22,
        "the level 22 vector is the level 19 frame"
    );
}

/// Every refusal the decoder can return is checked, with its exact variant, by a test.
#[test]
fn derived_every_reachable_refusal_of_the_decoder_is_checked_by_a_test() {
    let mut test_sources = String::new();
    for path in files_in(&crate_directory().join("tests/internal")) {
        if path.extension().is_some_and(|extension| extension == "rs") {
            // A comment that names an error checks nothing.
            test_sources.push_str(&code_of(&fs::read_to_string(&path).unwrap()));
        }
    }
    let mut unchecked = Vec::new();
    for (error_type, variant) in REACHABLE_REFUSALS {
        let qualified_name = format!("{error_type}::{variant}");
        if !test_sources.contains(&qualified_name) {
            unchecked.push(qualified_name);
        }
    }
    assert!(unchecked.is_empty(), "no test checks {unchecked:?}");
}

#[test]
fn breaking_block_type_three_is_refused() {
    assert_eq!(
        decode(&one_block_frame(RESERVED_BLOCK_TYPE, &[])),
        Err(DecodeError::ReservedBlockType)
    );
}

#[test]
fn breaking_a_frame_header_with_its_reserved_bit_set_is_refused() {
    let mut frame = FRAME_MAGIC_NUMBER.to_le_bytes().to_vec();
    frame.push(RESERVED_BIT_FRAME_HEADER_DESCRIPTOR);
    frame.push(ONE_KIBIBYTE_WINDOW_DESCRIPTOR);
    assert_eq!(decode(&frame), Err(DecodeError::ReservedBitSet));
}

#[test]
fn breaking_an_unknown_magic_number_is_refused_with_its_value() {
    assert_eq!(
        decode(&[0x00, 0x01, 0x02, 0x03]),
        Err(DecodeError::UnknownMagicNumber {
            magic_number: 0x0302_0100
        })
    );
}

#[test]
fn breaking_raw_literals_above_the_block_maximum_are_refused_before_they_are_copied() {
    // Raw literals, `Size_Format` 01 (12-bit size on 2 bytes): 1 025 literals in a frame
    // whose blocks hold 1 024 bytes.
    let content = [0x14, 0x40];
    assert_eq!(
        decode(&one_block_frame(COMPRESSED_BLOCK_TYPE, &content)),
        Err(DecodeError::Literals(LiteralsError::TooManyLiterals {
            literal_count: 1_025,
            block_maximum_bytes: ONE_KIBIBYTE_BLOCK_MAXIMUM_BYTES
        }))
    );
}

#[test]
fn breaking_four_streams_for_five_literals_are_refused() {
    // Compressed literals, `Size_Format` 01 (four streams), 5 literals.
    let content = [0x56, 0x00, 0x00];
    assert_eq!(
        decode(&one_block_frame(COMPRESSED_BLOCK_TYPE, &content)),
        Err(DecodeError::Literals(
            LiteralsError::TooFewLiteralsForFourStreams { literal_count: 5 }
        ))
    );
}

#[test]
fn breaking_treeless_literals_in_the_first_block_without_a_dictionary_are_refused() {
    // Treeless literals, one stream, 1 literal, 1 byte of stream.
    let content = [0x13, 0x40, 0x00, 0x01];
    assert_eq!(
        decode(&one_block_frame(COMPRESSED_BLOCK_TYPE, &content)),
        Err(DecodeError::Literals(LiteralsError::MissingPreviousTree))
    );
}

#[test]
fn breaking_repeat_mode_in_the_first_block_without_a_dictionary_is_refused() {
    // No literals, one sequence, the three tables in `Repeat_Mode`.
    let content = [0x00, 0x01, 0xFC];
    assert_eq!(
        decode(&one_block_frame(COMPRESSED_BLOCK_TYPE, &content)),
        Err(DecodeError::Sequences(SequencesError::MissingRepeatTable {
            alphabet: FseAlphabet::LiteralsLengths
        }))
    );
}

#[test]
fn breaking_an_rle_literals_length_symbol_beyond_35_is_refused() {
    // No literals, one sequence, literals lengths in RLE mode with symbol 36.
    let content = [0x00, 0x01, 0x40, 36];
    assert_eq!(
        decode(&one_block_frame(COMPRESSED_BLOCK_TYPE, &content)),
        Err(DecodeError::Sequences(
            SequencesError::RleSymbolOutOfRange {
                alphabet: FseAlphabet::LiteralsLengths,
                symbol: 36
            }
        ))
    );
}

#[test]
fn breaking_a_sequences_bitstream_with_bits_left_over_is_refused() {
    // End mark at bit 4: four bits below it, the sequence reads two.
    let content = abcd_block_with_bitstream(0x10);
    assert_eq!(
        decode(&one_block_frame(COMPRESSED_BLOCK_TYPE, &content)),
        Err(DecodeError::Sequences(
            SequencesError::BitstreamNotExactlyConsumed
        ))
    );
}

#[test]
fn neutral_the_same_block_with_its_bitstream_exactly_consumed_decodes() {
    // End mark at bit 2: the two bits below it are the offset's extra bits (offset 1).
    let content = abcd_block_with_bitstream(0x04);
    assert_eq!(
        decode(&one_block_frame(COMPRESSED_BLOCK_TYPE, &content)),
        Ok(b"abcdddd".to_vec())
    );
}

#[test]
fn breaking_a_dictionary_repeat_offset_of_zero_is_refused() {
    let bytes = example_dictionary_with_repeat_offsets("0000 0000 0400 0000 0400 0000");
    assert_eq!(
        Dictionary::parse(&bytes),
        Err(DictionaryError::BadRepeatOffset {
            offset: 0,
            content_bytes: EXAMPLE_DICTIONARY_CONTENT_BYTES
        })
    );
}

#[test]
fn breaking_a_dictionary_repeat_offset_past_its_content_is_refused() {
    let bytes = example_dictionary_with_repeat_offsets("0400 0000 1100 0000 0400 0000");
    assert_eq!(
        Dictionary::parse(&bytes),
        Err(DictionaryError::BadRepeatOffset {
            offset: 17,
            content_bytes: EXAMPLE_DICTIONARY_CONTENT_BYTES
        })
    );
}

#[test]
fn neutral_a_dictionary_repeat_offset_equal_to_its_content_is_accepted() {
    let bytes = example_dictionary_with_repeat_offsets("1000 0000 1000 0000 1000 0000");
    let dictionary = Dictionary::parse(&bytes).unwrap();
    assert_eq!(dictionary.repeat_offsets(), [16, 16, 16]);
}

#[test]
fn breaking_a_dictionary_cut_inside_its_repeat_offsets_is_refused() {
    let bytes = bytes_of(&format!(
        "{EXAMPLE_DICTIONARY_HEAD} 0400 0000 0400 0000 0400 00"
    ));
    assert_eq!(
        Dictionary::parse(&bytes),
        Err(DictionaryError::TruncatedRepeatOffsets)
    );
}

#[test]
fn breaking_a_formatted_dictionary_with_identifier_zero_is_refused() {
    let bytes =
        bytes_of("37a4 30ec 0000 0000 8010 103f 103f 103f 0400 0000 0400 0000 0400 0000 4141 4141");
    assert_eq!(Dictionary::parse(&bytes), Err(DictionaryError::ZeroId));
}

#[test]
fn breaking_256_written_huffman_weights_are_refused() {
    let weights = [1_u8; 256];
    assert_eq!(
        HuffmanDecodeTable::from_written_weights(&weights, TreeSource::Frame),
        Err(HuffmanError::TooManyWeights)
    );
}
