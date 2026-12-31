// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Compression with a dictionary: every level, with formatted and raw-content dictionaries,
//! read back by our decoder; the header names the dictionary on the fewest bytes, or not at all
//! when asked; an empty dictionary writes the frame of no dictionary.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

use std::num::NonZeroU32;

use super::support::inputs::input_named;
use bitcoin2050_zstd::decode::{DecodeError, decompress, read_frame_header};
use bitcoin2050_zstd::dictionary::Dictionary;
use bitcoin2050_zstd::dictionary_encode::{
    DictionaryIdOption, EncoderDictionary, compress_with_dictionary,
};
use bitcoin2050_zstd::dictionary_format::{
    DictionaryTables, EntropyCounts, TableCoverage, write_formatted_dictionary,
};
use bitcoin2050_zstd::encode::{
    ChecksumOption, CompressionLevel, Compressor, EncoderOptions, compress,
};
use bitcoin2050_zstd::history_index::histories_indexed;
use bitcoin2050_zstd::limits::{DecoderLimits, REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES};
use bitcoin2050_zstd::sequences::INITIAL_REPEAT_OFFSETS;

const TEST_OUTPUT_LIMIT_BYTES: u64 = 1 << 26;
/// A frame starts with its 4-byte magic number (RFC 8878, 3.1.1).
const MAGIC_NUMBER_BYTES: usize = 4;
const RECORDS_DICTIONARY: &[u8] = include_bytes!("../vectors/records.dict");
const RAW_DICTIONARY: &[u8] = include_bytes!("../vectors/raw-content.dict");
/// A frame of one match and a few literals: its header, its checksum, one block.
const MOST_BYTES_OF_ONE_MATCH: usize = 48;
/// Levels from the negative ones to 22: each strategy of the encoder.
const LEVELS: [i32; 10] = [-5, -1, 1, 2, 3, 4, 7, 12, 17, 22];

fn options(level: i32) -> EncoderOptions {
    EncoderOptions::new(CompressionLevel::new(level).unwrap())
        .with_checksum(ChecksumOption::Included)
}

fn limits() -> DecoderLimits {
    DecoderLimits::new(
        REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES,
        TEST_OUTPUT_LIMIT_BYTES,
    )
}

/// Small records of one kind, as a dictionary serves.
fn small_records() -> Vec<Vec<u8>> {
    let records = input_named("records-40k").unwrap();
    records.chunks(700).map(<[u8]>::to_vec).collect()
}

fn round_trip(input: &[u8], level: i32, dictionary_bytes: &[u8]) {
    let prepared = EncoderDictionary::parse(dictionary_bytes).unwrap();
    let frame = compress_with_dictionary(input, &options(level), &prepared);
    let parsed = Dictionary::parse(dictionary_bytes).unwrap();
    let decoded = decompress(&frame, &limits(), Some(&parsed))
        .unwrap_or_else(|error| panic!("level {level}, {} bytes: {error:?}", input.len()));
    assert!(
        decoded == input,
        "level {level}, {} bytes differ",
        input.len()
    );
}

#[test]
fn passing_every_level_round_trips_with_formatted_and_raw_dictionaries() {
    let inputs = [
        input_named("records-40k").unwrap(),
        input_named("text-150k").unwrap(),
        input_named("mixed-80k").unwrap(),
        b"short".to_vec(),
        Vec::new(),
    ];
    for level in LEVELS {
        for input in &inputs {
            round_trip(input, level, RECORDS_DICTIONARY);
            round_trip(input, level, RAW_DICTIONARY);
        }
    }
}

#[test]
fn passing_a_dictionary_makes_small_records_smaller() {
    let prepared = EncoderDictionary::parse(RECORDS_DICTIONARY).unwrap();
    let mut without_bytes = 0;
    let mut with_bytes = 0;
    for record in small_records() {
        without_bytes += compress(&record, &options(3)).len();
        with_bytes += compress_with_dictionary(&record, &options(3), &prepared).len();
    }
    // At least a quarter smaller (first run, before any commit: 10 169 bytes with, 14 933
    // without, -32 %; the first guess, half, was not a measure).
    assert!(
        with_bytes * 4 < without_bytes * 3,
        "{with_bytes} with, {without_bytes} without"
    );
}

/// A message that repeats the dictionary is found there wherever the copy lies, its middle as
/// well as its ends: no level writes more than one match and a few literals.
#[test]
fn passing_a_message_from_the_middle_of_the_dictionary_is_one_match() {
    let content = input_named("records-40k").unwrap();
    let prepared = EncoderDictionary::parse(&content).unwrap();
    for level in 1..=22 {
        for start in [0, 9_000, 20_000, content.len() - 700] {
            let message = &content[start..start + 700];
            let frame = compress_with_dictionary(message, &options(level), &prepared);
            assert!(
                frame.len() <= MOST_BYTES_OF_ONE_MATCH,
                "level {level}, from byte {start}: {} bytes",
                frame.len()
            );
        }
    }
}

#[test]
fn breaking_a_frame_without_its_dictionary_or_with_another_is_refused() {
    let prepared = EncoderDictionary::parse(RECORDS_DICTIONARY).unwrap();
    let identifier = prepared.identifier();
    let frame = compress_with_dictionary(&small_records()[3], &options(3), &prepared);
    assert_eq!(
        decompress(&frame, &limits(), None),
        Err(DecodeError::DictionaryRequired {
            dictionary_id: identifier
        })
    );
    let raw = Dictionary::parse(RAW_DICTIONARY).unwrap();
    assert_eq!(
        decompress(&frame, &limits(), Some(&raw)),
        Err(DecodeError::DictionaryMismatch {
            frame_dictionary_id: identifier,
            given_dictionary_id: 0,
        })
    );
}

#[test]
fn neutral_an_empty_dictionary_writes_the_frame_of_no_dictionary() {
    let empty = EncoderDictionary::new(&Dictionary::raw_content(b""));
    for level in LEVELS {
        for name in ["records-40k", "mixed-80k", "empty"] {
            let input = input_named(name).unwrap();
            assert!(
                compress_with_dictionary(&input, &options(level), &empty)
                    == compress(&input, &options(level)),
                "{name} at level {level}"
            );
        }
    }
}

#[test]
fn inverse_a_frame_naming_no_dictionary_decodes_with_the_one_it_used() {
    let prepared = EncoderDictionary::parse(RECORDS_DICTIONARY)
        .unwrap()
        .naming_in_frames(DictionaryIdOption::Omitted);
    let record = &small_records()[5];
    let frame = compress_with_dictionary(record, &options(3), &prepared);
    let header = read_frame_header(&frame[MAGIC_NUMBER_BYTES..]).unwrap();
    assert_eq!(header.dictionary_id, None);
    let parsed = Dictionary::parse(RECORDS_DICTIONARY).unwrap();
    assert_eq!(
        decompress(&frame, &limits(), Some(&parsed)).unwrap(),
        *record
    );
}

/// The frame made from the index kept by the message before is the one made by indexing the
/// dictionary again, whatever the bytes the message puts after the dictionary's.
#[test]
fn neutral_a_frame_from_the_kept_index_is_the_frame_indexed_again() {
    let records = input_named("records-40k").unwrap();
    let contents = [
        records.clone(),
        b"said again, ".repeat(400),
        vec![0; 3_000],
        b"short".to_vec(),
    ];
    for level in LEVELS {
        for content in &contents {
            let shared = EncoderDictionary::parse(content).unwrap();
            let last_bytes = &content[content.len().saturating_sub(700)..];
            let messages = [
                records[9_000..9_600].to_vec(),
                last_bytes.repeat(2),
                Vec::new(),
                vec![0; 900],
            ];
            for message in &messages {
                let alone = EncoderDictionary::parse(content).unwrap();
                assert!(
                    compress_with_dictionary(message, &options(level), &shared)
                        == compress_with_dictionary(message, &options(level), &alone),
                    "level {level}, {} bytes after {}",
                    message.len(),
                    content.len()
                );
            }
        }
    }
}

/// A compressor keeps its tables from one frame to the next: what a frame with another dictionary,
/// or with none, left there changes nothing of the next one.
#[test]
fn inverse_a_compressor_that_changes_dictionary_writes_the_same_frames() {
    let records = input_named("records-40k").unwrap();
    let dictionaries = vec![
        EncoderDictionary::parse(&records).unwrap(),
        EncoderDictionary::parse(&b"said again, ".repeat(400)).unwrap(),
        EncoderDictionary::new(&Dictionary::raw_content(b"")),
    ];
    let message = &records[9_000..12_000];
    for level in 1..=22 {
        let mut reused = Compressor::new(options(level));
        for dictionary in dictionaries.iter().chain(&dictionaries) {
            let mut frame = Vec::new();
            reused.compress_with_dictionary_into(message, dictionary, &mut frame);
            assert!(
                frame == compress_with_dictionary(message, &options(level), dictionary),
                "level {level}, dictionary {}",
                dictionary.identifier()
            );
        }
    }
}

/// Ten messages of one level, compressed one call at a time: the dictionary's content is indexed
/// for the first, and what was indexed serves the nine others.
#[test]
fn derived_a_prepared_dictionary_is_indexed_once() {
    let content = input_named("records-40k").unwrap();
    for level in [-1, 1, 3, 7, 9, 13, 16, 19] {
        let prepared = EncoderDictionary::parse(&content).unwrap();
        let indexed_before = histories_indexed::count();
        for record in small_records().iter().take(10) {
            drop(compress_with_dictionary(record, &options(level), &prepared));
        }
        let indexed_count = histories_indexed::count() - indexed_before;
        assert_eq!(indexed_count, 1, "level {level}");
    }
}

/// A formatted dictionary of `identifier` around `content`, its tables flat.
fn dictionary_named(identifier: u32, content: &[u8]) -> Vec<u8> {
    let mut counts = EntropyCounts::default();
    counts.literals.fill(1);
    counts.literals_lengths.fill(1);
    counts.match_lengths.fill(1);
    counts.offsets.fill(1);
    let tables = DictionaryTables::from_counts(&counts, TableCoverage::EverySymbol).unwrap();
    let identifier = NonZeroU32::new(identifier).unwrap();
    write_formatted_dictionary(identifier, &tables, INITIAL_REPEAT_OFFSETS, content).unwrap()
}

#[test]
fn derived_the_header_names_the_identifier_on_the_fewest_bytes() {
    let content = input_named("records-40k").unwrap()[..4096].to_vec();
    let record = &small_records()[2];
    let plain_header_bytes = {
        let frame = compress(record, &options(3));
        let header = read_frame_header(&frame[MAGIC_NUMBER_BYTES..]).unwrap();
        header.header_bytes
    };
    for (identifier, field_bytes) in [
        (7, 1),
        (255, 1),
        (256, 2),
        (65_535, 2),
        (65_536, 4),
        (u32::MAX, 4),
    ] {
        let bytes = dictionary_named(identifier, &content);
        let prepared = EncoderDictionary::parse(&bytes).unwrap();
        let frame = compress_with_dictionary(record, &options(3), &prepared);
        let header = read_frame_header(&frame[MAGIC_NUMBER_BYTES..]).unwrap();
        assert_eq!(header.dictionary_id, Some(identifier));
        assert_eq!(
            header.header_bytes,
            plain_header_bytes + field_bytes,
            "identifier {identifier}"
        );
        let parsed = Dictionary::parse(&bytes).unwrap();
        assert_eq!(
            decompress(&frame, &limits(), Some(&parsed)).unwrap(),
            *record
        );
    }
}

/// Sizes around those where a message is searched, or its sections written, another way.
const MESSAGE_SIZES: [usize; 13] = [
    0, 1, 7, 8, 9, 60, 300, 1_000, 4_000, 16_384, 32_768, 32_769, 40_000,
];

/// A message like the records the dictionary holds, but for a few bytes in each.
fn message_of(byte_count: usize) -> Vec<u8> {
    let records = input_named("records-40k").unwrap();
    let mut message: Vec<u8> = records.iter().rev().take(byte_count).copied().collect();
    message.reverse();
    for byte in message.iter_mut().step_by(97) {
        *byte ^= 0x15;
    }
    message
}

fn every_level() -> impl Iterator<Item = i32> {
    [-100, -7, -6, -3, -2, -1].into_iter().chain(1..=22)
}

/// One compressor for all the messages of a level: each frame is read back to the message.
#[test]
fn passing_messages_of_every_size_are_read_back_at_every_level() {
    for dictionary_bytes in [RECORDS_DICTIONARY, RAW_DICTIONARY] {
        let prepared = EncoderDictionary::parse(dictionary_bytes).unwrap();
        let parsed = Dictionary::parse(dictionary_bytes).unwrap();
        for level in every_level() {
            let mut compressor = Compressor::new(options(level));
            let mut frame = Vec::new();
            for byte_count in MESSAGE_SIZES {
                let message = message_of(byte_count);
                compressor.compress_with_dictionary_into(&message, &prepared, &mut frame);
                let read_back = decompress(&frame, &limits(), Some(&parsed)).unwrap();
                assert!(read_back == message, "level {level}, {byte_count} bytes");
            }
        }
    }
}

/// What a compressor keeps from one message to the next, the content of the dictionary, its tables and
/// those of the message, shows in no frame, whatever the messages and the dictionaries before.
#[test]
fn neutral_the_messages_before_change_nothing_of_a_frame() {
    let dictionaries = [
        EncoderDictionary::parse(RECORDS_DICTIONARY).unwrap(),
        EncoderDictionary::parse(&input_named("text-1k").unwrap()).unwrap(),
    ];
    let messages = [
        1_000, 300, 40_000, 20, 4_000, 4_000, 32_768, 0, 1_000, 6_000,
    ]
    .map(message_of);
    for level in every_level() {
        let mut kept = Compressor::new(options(level));
        for (index, message) in messages.iter().enumerate() {
            // Two messages in a row, then one, after the same dictionary.
            let dictionary = &dictionaries[usize::from(index % 3 == 2)];
            let mut frame = Vec::new();
            kept.compress_with_dictionary_into(message, dictionary, &mut frame);
            let alone = compress_with_dictionary(message, &options(level), &dictionary.clone());
            assert!(frame == alone, "level {level}, message {index}");
        }
    }
}

/// A frame of several blocks: the tables of one are not taken for the next as a dictionary's are.
#[test]
fn neutral_an_empty_dictionary_changes_nothing_of_the_blocks_after_the_first() {
    let empty = EncoderDictionary::new(&Dictionary::raw_content(b""));
    let input = input_named("records-40k").unwrap().repeat(9);
    for level in every_level() {
        let frame = compress_with_dictionary(&input, &options(level), &empty);
        assert!(frame == compress(&input, &options(level)), "level {level}");
    }
}

/// A header names the dictionary on these bytes at most.
const IDENTIFIER_BYTES: usize = 4;

/// Bytes the dictionary has nowhere: no match reaches it, and none of its tables codes them well.
#[test]
fn breaking_a_message_unlike_the_dictionary_grows_by_no_more_than_its_headers() {
    let prepared = EncoderDictionary::parse(RECORDS_DICTIONARY).unwrap();
    let noise = input_named("random-20k").unwrap();
    for level in every_level() {
        for byte_count in [30, 64, 65, 300, 2_000] {
            let message = &noise[..byte_count];
            let frame = compress_with_dictionary(message, &options(level), &prepared);
            let alone = compress(message, &options(level));
            assert!(
                frame.len() <= alone.len() + IDENTIFIER_BYTES,
                "level {level}, {byte_count} bytes: {} and {}",
                frame.len(),
                alone.len()
            );
        }
    }
}

/// From level 14 on, the literals a message codes with its dictionary's tree are one stream, which
/// spares the 6 bytes that say where the four of the lower levels end. A message without a dictionary
/// keeps four.
#[test]
fn derived_the_high_levels_code_the_literals_of_a_message_in_one_stream() {
    /// The first byte of a literals section: its type on two bits, how its sizes are written on two.
    const TREELESS_IN_ONE_STREAM: u8 = 0b0011;
    const TREELESS_IN_FOUR_STREAMS: u8 = 0b0111;
    const TYPE_AND_SIZE_FORMAT: u8 = 0b1111;
    const BLOCK_HEADER_BYTES: usize = 3;
    let dictionary = EncoderDictionary::parse(RECORDS_DICTIONARY).unwrap();
    let records = input_named("records-40k").unwrap();
    let message = &records[20_000..21_000];
    let first_byte_of = |frame: &[u8]| {
        let header = read_frame_header(&frame[MAGIC_NUMBER_BYTES..]).unwrap();
        let section = MAGIC_NUMBER_BYTES + header.header_bytes + BLOCK_HEADER_BYTES;
        frame[section] & TYPE_AND_SIZE_FORMAT
    };
    for level in 1..=22 {
        let frame = compress_with_dictionary(message, &options(level), &dictionary);
        let expected = if level >= 14 {
            TREELESS_IN_ONE_STREAM
        } else {
            TREELESS_IN_FOUR_STREAMS
        };
        assert_eq!(first_byte_of(&frame), expected, "level {level}");
        let alone = compress(message, &options(level));
        assert_ne!(first_byte_of(&alone), TREELESS_IN_ONE_STREAM);
    }
}
