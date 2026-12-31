// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Frames exchanged with the C library, in both directions: in one call, as streams, and with
//! dictionaries.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]

mod support;

use std::io::{Read, Write};

use bitcoin2050_zstd::dictionary::{TrainingMethod, TrainingOptions, TrainingSamples};
use bitcoin2050_zstd::error::{BitstreamError, HuffmanError, LiteralsError};
use bitcoin2050_zstd::stream::{decode_all, read, write};
use bitcoin2050_zstd::{
    ChecksumOption, CompressionLevel, Compressor, DecodeError, DecoderLimits, Dictionary,
    EncoderDictionary, EncoderOptions, REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, compress,
    compress_with_dictionary, decompress, train_dictionary,
};
use support::inputs::{SeededBytes, input_named};
use zstd::zstd_safe::zstd_sys::ZSTD_ErrorCode;

const INPUTS: [&str; 8] = [
    "empty",
    "one-byte",
    "text-1k",
    "text-block-plus-one",
    "random-20k",
    "runs-300k",
    "records-40k",
    "mixed-80k",
];
const LEVELS: [i32; 27] = [
    -100, -20, -5, -2, -1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
    21, 22,
];
const LARGEST_INPUT_BYTES: usize = 300_000;
/// A write of a size that shares nothing with the sizes of the format.
const UNEVEN_WRITE_BYTES: usize = 1_777;
/// Records are cut into messages of this size to train a dictionary.
const MESSAGE_BYTES: usize = 200;

fn options(level: i32, checksum: ChecksumOption) -> EncoderOptions {
    EncoderOptions::new(CompressionLevel::new(level).unwrap()).with_checksum(checksum)
}

fn limits() -> DecoderLimits {
    DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, 1 << 20)
}

fn messages() -> Vec<Vec<u8>> {
    let records = input_named("records-40k").unwrap();
    records.chunks(MESSAGE_BYTES).map(<[u8]>::to_vec).collect()
}

fn dictionary_we_train() -> Vec<u8> {
    let messages = messages();
    let samples: Vec<&[u8]> = messages.iter().map(Vec::as_slice).collect();
    let samples = TrainingSamples::new(&samples).unwrap();
    let mut training_options = TrainingOptions::new();
    training_options.dictionary_bytes = 4_096;
    train_dictionary(&samples, TrainingMethod::fast_cover(), training_options)
        .unwrap()
        .bytes
}

#[test]
fn passing_the_c_library_reads_our_frames_at_every_level() {
    for name in INPUTS {
        let content = input_named(name).unwrap();
        for level in LEVELS {
            for checksum in [ChecksumOption::Omitted, ChecksumOption::Included] {
                let frame = compress(&content, &options(level, checksum));
                let read_back = zstd::bulk::decompress(&frame, LARGEST_INPUT_BYTES).unwrap();
                assert!(read_back == content, "{name} at level {level}");
            }
        }
    }
}

/// One wrong byte in the content's checksum: both sides refuse, and we say what was found.
#[test]
fn breaking_a_frame_with_a_wrong_checksum_is_refused_by_both() {
    let content = input_named("text-1k").unwrap();
    let mut frame = compress(&content, &options(3, ChecksumOption::Included));
    *frame.last_mut().unwrap() ^= 1;

    let refusal = decompress(&frame, &limits(), None).unwrap_err();

    assert!(matches!(refusal, DecodeError::ChecksumMismatch { .. }));
    let mut read_back = vec![0_u8; content.len()];
    let c_refusal = zstd::zstd_safe::decompress(&mut read_back[..], &frame).unwrap_err();
    // The library returns its error codes negated.
    let error_code = c_refusal.wrapping_neg();
    assert_eq!(
        error_code,
        ZSTD_ErrorCode::ZSTD_error_checksum_wrong as usize
    );
}

/// Without a checksum, a damaged frame may still open, with another content: the C library then
/// gives the same one.
#[test]
fn derived_a_damaged_frame_that_opens_gives_the_content_the_c_library_gives() {
    let content = input_named("text-1k").unwrap();
    let mut opened_count = 0;
    for level in [1, 3, 9, 19] {
        let frame = compress(&content, &options(level, ChecksumOption::Omitted));
        for position in 0..frame.len() {
            let mut damaged = frame.clone();
            damaged[position] ^= 1 << (position % 8);
            let Ok(ours) = decompress(&damaged, &limits(), None) else {
                continue;
            };
            let theirs = zstd::bulk::decompress(&damaged, LARGEST_INPUT_BYTES).unwrap();
            assert!(ours == theirs, "byte {position} at level {level}");
            opened_count += 1;
        }
    }
    assert!(opened_count > 100, "{opened_count} frames opened");
}

/// However the content is cut into writes, the C library's stream reads one same frame.
#[test]
fn neutral_the_size_of_the_writes_does_not_change_what_the_c_library_reads() {
    let content = input_named("mixed-80k").unwrap();
    let mut encoder = write::Encoder::new(Vec::new(), CompressionLevel::DEFAULT);
    for piece in content.chunks(UNEVEN_WRITE_BYTES) {
        encoder.write_all(piece).unwrap();
    }
    let frame = encoder.finish().unwrap();

    assert_eq!(
        frame,
        compress(&content, &options(3, ChecksumOption::Included))
    );
    assert!(zstd::stream::decode_all(frame.as_slice()).unwrap() == content);
}

#[test]
fn inverse_we_read_the_frames_of_the_c_library_at_every_level() {
    for name in INPUTS {
        let content = input_named(name).unwrap();
        for level in LEVELS {
            let frame = zstd::bulk::compress(&content, level).unwrap();
            let read_back = decompress(&frame, &limits(), None).unwrap();
            assert!(read_back == content, "{name} at level {level}");

            let streamed_frame = zstd::stream::encode_all(content.as_slice(), level).unwrap();
            let mut streamed_back = Vec::new();
            read::Decoder::new(streamed_frame.as_slice())
                .read_to_end(&mut streamed_back)
                .unwrap();
            assert!(streamed_back == content, "{name} streamed at level {level}");
        }
    }
}

#[test]
fn passing_the_c_library_reads_what_we_compress_with_a_dictionary() {
    let trained = dictionary_we_train();
    let dictionary = EncoderDictionary::parse(&trained).unwrap();
    let mut decompressor = zstd::bulk::Decompressor::with_dictionary(&trained).unwrap();
    for message in messages() {
        for level in LEVELS {
            let frame = compress_with_dictionary(
                &message,
                &options(level, ChecksumOption::Included),
                &dictionary,
            );
            let read_back = decompressor.decompress(&frame, MESSAGE_BYTES).unwrap();
            assert_eq!(read_back, message, "level {level}");
        }
    }
}

/// One compressor for the messages of a level, of 30 bytes to 40 KB, with a dictionary of each side.
#[test]
fn passing_the_c_library_reads_the_messages_of_one_compressor() {
    const MOST_MESSAGE_BYTES: usize = 40_000;
    let records = input_named("records-40k").unwrap();
    let by_the_c_library = zstd::dict::from_samples(&messages(), 4_096).unwrap();
    for trained in [by_the_c_library, dictionary_we_train()] {
        let dictionary = EncoderDictionary::parse(&trained).unwrap();
        let mut decompressor = zstd::bulk::Decompressor::with_dictionary(&trained).unwrap();
        for level in [-100, -7, -1].into_iter().chain(1..=22) {
            let options = options(level, ChecksumOption::Included);
            let mut compressor = Compressor::new(options);
            let mut frame = Vec::new();
            for byte_count in [30, 300, 1_000, 5_000, 300, 33_000, MOST_MESSAGE_BYTES] {
                let message = &records[records.len() - byte_count..];
                compressor.compress_with_dictionary_into(message, &dictionary, &mut frame);
                let read_back = decompressor.decompress(&frame, MOST_MESSAGE_BYTES).unwrap();
                assert!(read_back == message, "level {level}, {byte_count} bytes");
            }
        }
    }
}

#[test]
fn inverse_we_read_what_the_c_library_compresses_with_its_dictionary_and_with_ours() {
    let trained_by_the_c_library = zstd::dict::from_samples(&messages(), 4_096).unwrap();
    for trained in [trained_by_the_c_library, dictionary_we_train()] {
        let dictionary = Dictionary::parse(&trained).unwrap();
        for level in [1, 3, 9, 19] {
            let mut compressor = zstd::bulk::Compressor::with_dictionary(level, &trained).unwrap();
            for message in messages() {
                let frame = compressor.compress(&message).unwrap();
                let read_back = decompress(&frame, &limits(), Some(&dictionary)).unwrap();
                assert_eq!(read_back, message, "level {level}");
            }
        }
    }
}

/// A dictionary is worth its cost: the same messages take less room with it, on both sides.
#[test]
fn derived_a_dictionary_makes_small_messages_smaller() {
    let dictionary = EncoderDictionary::parse(&dictionary_we_train()).unwrap();
    let options = options(3, ChecksumOption::Omitted);
    let mut bytes_without = 0;
    let mut bytes_with = 0;
    for message in messages() {
        bytes_without += compress(&message, &options).len();
        bytes_with += compress_with_dictionary(&message, &options, &dictionary).len();
    }
    assert!(bytes_with < bytes_without, "{bytes_with} {bytes_without}");
}

/// From level 11 on, a message after a dictionary is searched in less time than the C library takes, and
/// stays within three hundredths of its size, on messages the dictionary was not made from.
#[test]
fn derived_messages_after_a_dictionary_stay_near_the_size_the_c_library_gives_them() {
    let records = input_named("records-40k").unwrap();
    let (seen, unseen) = records.split_at(records.len() / 2);
    let samples: Vec<&[u8]> = seen.chunks(MESSAGE_BYTES).collect();
    let trained = zstd::dict::from_samples(&samples, 4_096).unwrap();
    let dictionary = EncoderDictionary::parse(&trained).unwrap();
    for level in 13..=22 {
        let mut c_compressor = zstd::bulk::Compressor::with_dictionary(level, &trained).unwrap();
        let options = options(level, ChecksumOption::Omitted);
        for message_bytes in [300, 1_000, 4_000] {
            let mut by_the_c_library = 0;
            let mut ours = 0;
            for message in unseen.chunks(message_bytes) {
                by_the_c_library += c_compressor.compress(message).unwrap().len();
                ours += compress_with_dictionary(message, &options, &dictionary).len();
            }
            assert!(
                ours * 100 <= by_the_c_library * 103,
                "level {level}, {message_bytes} bytes: {ours} for {by_the_c_library}"
            );
        }
    }
}

/// Noise of 17 MiB, then each part of its beginning once, in three pieces at the same distance: the matches come from out of
/// the caches, and a block often starts with the offsets that the one before it left.
#[test]
fn inverse_matches_more_than_sixteen_mebibytes_back_are_read_as_the_c_library_wrote_them() {
    const HISTORY_BYTES: usize = 17 << 20;
    /// Long enough for the C library to find each, which looks one position in a hundred up.
    const PIECE_BYTES: usize = 600;
    const PART_COUNT: usize = 1_500;
    const PART_BYTES: usize = 3 * (PIECE_BYTES + 1);
    let mut content = Vec::with_capacity(HISTORY_BYTES + PART_COUNT * (PART_BYTES + 7));
    SeededBytes::new(1).fill(&mut content, HISTORY_BYTES);
    let mut draws = SeededBytes::new(2);
    for part in 0..PART_COUNT {
        // A few bytes are left out: no part goes on where the one before it ended.
        let start = part * (PART_BYTES + 7);
        for piece in 0..3 {
            let piece_start = start + piece * (PIECE_BYTES + 1);
            content.extend_from_within(piece_start..piece_start + PIECE_BYTES);
            content.push(draws.next_byte());
        }
        SeededBytes::new(part as u64).fill(&mut content, part % 7);
    }
    let mut encoder = zstd::stream::write::Encoder::new(Vec::new(), 5).unwrap();
    encoder.window_log(25).unwrap();
    encoder.long_distance_matching(true).unwrap();
    encoder.write_all(&content).unwrap();
    let frame = encoder.finish().unwrap();
    let written_bytes = frame.len() - HISTORY_BYTES;
    assert!(
        written_bytes < PART_COUNT * PART_BYTES / 2,
        "{written_bytes}: the far matches were not found"
    );

    assert!(decompress(&frame, &DecoderLimits::for_output(1 << 26), None).unwrap() == content);
    assert!(decode_all(frame.as_slice()).unwrap() == content);
}

/// Every bit of small frames of the C library changed in turn: what it refuses is refused. The two reserved bits of the
/// modes of the tables are among them (RFC 8878, 3.1.1.3.2.1), and no other test changes the higher one.
#[test]
fn breaking_every_bit_that_the_c_library_refuses_is_refused() {
    let mut refused = 0;
    for level in [1, 3, 9, 19] {
        for word in ["height", "hash", "previous"] {
            let content: Vec<u8> = (0..40_u32)
                .flat_map(|index| format!("{word} {} {index}, ", index.pow(3)).into_bytes())
                .collect();
            let mut compressor = zstd::bulk::Compressor::new(level).unwrap();
            compressor.include_checksum(false).unwrap();
            let sound = compressor.compress(&content).unwrap();
            for bit in 0..8 * sound.len() {
                let mut frame = sound.clone();
                frame[bit / 8] ^= 1 << (bit % 8);
                let theirs = zstd::stream::decode_all(&frame[..]);
                let ours = decompress(&frame, &limits(), None);
                let place = format!("level {level}, {word}, bit {bit}");
                match (ours, theirs) {
                    (Ok(ours), Ok(theirs)) => assert!(ours == theirs, "{place}"),
                    (Ok(_), Err(refusal)) => panic!("{place}: {refusal}"),
                    (Err(_), Err(_)) => refused += 1,
                    // Two damages of a stream of codes that the C library's fastest readers forgive, and
                    // RFC 8878, 4.2.2 does not: a last code that starts before the stream
                    // (`HUF_decodeLastSymbolX2`), and a last byte of zero, which holds no end mark
                    // (`HUF_initFastDStream`).
                    (Err(refusal), Ok(_)) => assert!(
                        matches!(
                            refusal,
                            DecodeError::Literals(LiteralsError::Huffman(
                                HuffmanError::StreamNotExactlyConsumed
                                    | HuffmanError::Stream(BitstreamError::MissingEndMark)
                            ))
                        ),
                        "{place}: {refusal:?}"
                    ),
                }
            }
        }
    }
    assert!(refused > 1_000, "{refused}");
}
