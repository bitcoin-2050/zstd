// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Streams compressed with a dictionary: each frame is the one that `compress_with_dictionary`
//! writes, whatever the sizes of the writes, and the C library reads it back.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

mod support;

use std::io::{Read, Write};

use bitcoin2050_zstd::parameters::{
    CompressionParameter, CompressionParameters, DecompressionParameters, ParameterError,
};
use bitcoin2050_zstd::stream::{PledgeError, pledge_refusal_of, raw, read, refusal_of, write};
use bitcoin2050_zstd::{
    CompressionLevel, Compressor, ContentSizeOption, DecodeError, Dictionary, EncoderDictionary,
    decompress,
};
use support::flushed::flushed_case;
use support::inputs::SeededBytes;
use support::vectors::read_vector;

/// One level of each way to search, and the two lowest and highest.
const LEVELS: [i32; 9] = [-5, 1, 3, 5, 7, 9, 13, 19, 22];
/// One byte, an odd size, a block and one byte, everything at once.
const WRITE_SIZES: [usize; 4] = [1, 977, 131_073, usize::MAX];
const FORMATTED_DICTIONARY: &str = "records.dict";
const RAW_DICTIONARY: &str = "raw-content.dict";
/// Windows that a stream leaves behind within a test's time: one that holds the dictionary, and one
/// that is smaller than it.
const SMALL_WINDOW_LOGS: [u32; 2] = [17, 12];

fn at_level(level_value: i32) -> CompressionParameters {
    CompressionParameters::new(CompressionLevel::new(level_value).unwrap())
}

/// Records like those the dictionary was trained on, each a little different.
fn records(seed: u64, byte_count: usize) -> Vec<u8> {
    let sample = read_vector(FORMATTED_DICTIONARY);
    let mut generator = SeededBytes::new(seed);
    let mut content = Vec::with_capacity(byte_count + 256);
    while content.len() < byte_count {
        let start = generator.below_usize(sample.len() - 200);
        let length = 20 + generator.below_usize(180);
        content.extend_from_slice(&sample[start..start + length]);
        generator.fill(&mut content, 6);
    }
    content.truncate(byte_count);
    content
}

fn one_shot(
    content: &[u8],
    parameters: &CompressionParameters,
    dictionary: &EncoderDictionary,
) -> Vec<u8> {
    let mut frame = Vec::new();
    Compressor::with_parameters(parameters)
        .compress_with_dictionary_into(content, dictionary, &mut frame);
    frame
}

fn written(
    content: &[u8],
    write_bytes: usize,
    parameters: &CompressionParameters,
    dictionary: &EncoderDictionary,
) -> Vec<u8> {
    let mut encoder = write::Encoder::with_dictionary(Vec::new(), parameters, dictionary);
    for piece in content.chunks(write_bytes) {
        encoder.write_all(piece).unwrap();
    }
    encoder.finish().unwrap()
}

fn read_by_the_c_library(frame: &[u8], dictionary_bytes: &[u8]) -> Vec<u8> {
    let mut content = Vec::new();
    zstd::stream::read::Decoder::with_dictionary(frame, dictionary_bytes)
        .unwrap()
        .read_to_end(&mut content)
        .unwrap();
    content
}

#[test]
fn passing_a_short_stream_is_the_one_shot_frame_at_every_level() {
    for file_name in [FORMATTED_DICTIONARY, RAW_DICTIONARY] {
        let dictionary = EncoderDictionary::parse(&read_vector(file_name)).unwrap();
        for level_value in LEVELS {
            let parameters = at_level(level_value);
            for byte_count in [0, 1, 100, 40_000] {
                let content = records(7, byte_count);
                let expected = one_shot(&content, &parameters, &dictionary);
                for write_bytes in WRITE_SIZES {
                    let streamed = written(&content, write_bytes, &parameters, &dictionary);
                    assert!(
                        streamed == expected,
                        "{file_name}, level {level_value}, {byte_count} bytes by {write_bytes}"
                    );
                }
            }
        }
    }
}

/// The messages a dictionary serves: their stream, which waits for its end to be written, is the frame of
/// one call too.
#[test]
fn inverse_a_message_by_pieces_is_the_one_shot_frame_at_the_levels_that_keep_tables() {
    let dictionary = EncoderDictionary::parse(&read_vector(FORMATTED_DICTIONARY)).unwrap();
    for level_value in [-7, -1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10] {
        let parameters = at_level(level_value);
        for byte_count in [300, 3_000, 32_768, 32_769] {
            let content = records(23, byte_count);
            let expected = one_shot(&content, &parameters, &dictionary);
            let streamed = written(&content, 977, &parameters, &dictionary);
            assert!(
                streamed == expected,
                "level {level_value}, {byte_count} bytes"
            );
        }
    }
}

/// Records between runs of one byte, a run first: a block of one byte repeated is written in a way
/// of its own, but for the first block of a frame.
fn records_between_runs(seed: u64, byte_count: usize) -> Vec<u8> {
    const RUN_BYTES: usize = 140_000;
    const RECORDS_BYTES: usize = 20_000;
    let mut content = Vec::with_capacity(byte_count + RUN_BYTES + RECORDS_BYTES);
    while content.len() < byte_count {
        content.resize(content.len() + RUN_BYTES, 0);
        content.extend(records(seed, RECORDS_BYTES));
    }
    content.truncate(byte_count);
    content
}

/// The dictionary leaves with the window. The frame is the one-shot frame, its size omitted: the
/// stream did not know it when it started.
#[test]
fn passing_a_stream_past_its_window_is_the_one_shot_frame_with_its_size_omitted() {
    for window_log in SMALL_WINDOW_LOGS {
        for level_value in [1, 3, 5, 7] {
            let content_of = |byte_count| records_between_runs(11, byte_count);
            assert_a_long_stream_is_the_one_shot_frame(level_value, window_log, content_of);
        }
    }
}

/// The dictionary's tables tell the prices of the first block at the levels that weigh every match, in a stream
/// as in one call. These levels are slow: there is next to nothing between the two ends.
#[test]
fn passing_a_long_stream_is_the_one_shot_frame_at_the_strong_levels_too() {
    const RECORDS_BYTES: usize = 150_000;
    let [window_log, _] = SMALL_WINDOW_LOGS;
    for level_value in 8..=22 {
        assert_a_long_stream_is_the_one_shot_frame(level_value, window_log, |byte_count| {
            let mut content = records(11, RECORDS_BYTES);
            content.resize(byte_count - RECORDS_BYTES, 0);
            content.extend(records(12, RECORDS_BYTES));
            content
        });
    }
}

/// `content_of` gives a content of as many bytes as it is asked for.
fn assert_a_long_stream_is_the_one_shot_frame(
    level_value: i32,
    window_log: u32,
    content_of: impl Fn(usize) -> Vec<u8>,
) {
    let dictionary_bytes = read_vector(FORMATTED_DICTIONARY);
    let dictionary = EncoderDictionary::parse(&dictionary_bytes).unwrap();
    let mut parameters = at_level(level_value);
    parameters
        .set(CompressionParameter::WindowLog(Some(window_log)))
        .unwrap();
    let mut size_omitted = parameters;
    size_omitted
        .set(CompressionParameter::ContentSize(
            ContentSizeOption::Omitted,
        ))
        .unwrap();
    let held_bytes =
        write::Encoder::with_dictionary(Vec::new(), &parameters, &dictionary).input_buffer_bytes();
    let content = content_of(held_bytes + 700_000);

    let streamed = written(&content, 50_000, &parameters, &dictionary);

    assert!(
        streamed == one_shot(&content, &size_omitted, &dictionary),
        "level {level_value}, window 2^{window_log}"
    );
    assert!(
        read_by_the_c_library(&streamed, &dictionary_bytes) == content,
        "level {level_value}, window 2^{window_log}"
    );
}

/// A promise says that the content fits the window: the whole dictionary then serves to its end,
/// whatever was flushed.
#[test]
fn passing_a_promised_stream_reaches_the_whole_dictionary_after_a_flush() {
    let mut generator = SeededBytes::new(41);
    let mut dictionary_bytes = Vec::new();
    generator.fill(&mut dictionary_bytes, 6_000);
    let dictionary = EncoderDictionary::parse(&dictionary_bytes).unwrap();
    let mut new_bytes = Vec::new();
    generator.fill(&mut new_bytes, 3_000);
    let mut encoder = write::Encoder::with_dictionary(Vec::new(), &at_level(1), &dictionary);
    encoder.set_pledged_source_size(Some(4_000)).unwrap();

    encoder.write_all(&new_bytes).unwrap();
    encoder.flush().unwrap();
    encoder.write_all(&dictionary_bytes[..1_000]).unwrap();
    let frame = encoder.finish().unwrap();

    assert!(frame.len() < 3_100, "{} bytes", frame.len());
    let content = [&new_bytes, &dictionary_bytes[..1_000]].concat();
    assert!(read_by_the_c_library(&frame, &dictionary_bytes) == content);
}

/// Windows of 1 to 4 KiB, a dictionary as large or larger, a flush after each write: the content
/// slides out of the finder again and again, its first bytes being the dictionary's. One stream in
/// two promises its size: its frame then reaches the whole dictionary to its end.
#[test]
fn passing_flushed_streams_in_the_smallest_windows_read_back() {
    let mut generator = SeededBytes::new(29);
    for seed in 0..400 {
        let case = flushed_case(seed);
        // What a frame searches first is in its dictionary: its own beginning, after other bytes.
        let mut dictionary_bytes = b"raw".to_vec();
        let other_bytes = generator.below_usize(5_000);
        generator.fill(&mut dictionary_bytes, other_bytes);
        dictionary_bytes.extend_from_slice(&case.input[..case.input.len() / 2]);
        let dictionary = EncoderDictionary::parse(&dictionary_bytes).unwrap();
        let mut encoder =
            write::Encoder::with_dictionary(Vec::new(), &case.parameters, &dictionary);
        if seed % 2 == 1 {
            let promised_bytes = u64::try_from(case.input.len()).unwrap();
            encoder
                .set_pledged_source_size(Some(promised_bytes))
                .unwrap();
        }
        for piece in case.input.chunks(case.write_bytes) {
            encoder.write_all(piece).unwrap();
            encoder.flush().unwrap();
        }
        let frame = encoder.finish().unwrap();

        let read_dictionary = Dictionary::parse(&dictionary_bytes).unwrap();
        let limits = DecompressionParameters::default().limits();
        let ours = decompress(&frame, &limits, Some(&read_dictionary));
        assert_eq!(ours.as_deref(), Ok(&case.input[..]), "{}", case.name);
        assert!(
            read_by_the_c_library(&frame, &dictionary_bytes) == case.input,
            "{}",
            case.name
        );
    }
}

#[test]
fn breaking_a_stream_is_not_read_without_its_dictionary() {
    let dictionary = EncoderDictionary::parse(&read_vector(FORMATTED_DICTIONARY)).unwrap();
    let frame = written(&records(3, 5_000), 977, &at_level(3), &dictionary);

    let refused = read::Decoder::new(&frame[..])
        .read_to_end(&mut Vec::new())
        .unwrap_err();

    let missing = DecodeError::DictionaryRequired {
        dictionary_id: dictionary.identifier(),
    };
    assert_eq!(refusal_of(&refused), Some(&missing));
}

/// The dictionary counts for nothing in the size promised.
#[test]
fn breaking_a_promise_is_judged_without_the_bytes_of_the_dictionary() {
    let dictionary = EncoderDictionary::parse(&read_vector(FORMATTED_DICTIONARY)).unwrap();
    let mut encoder = write::Encoder::with_dictionary(Vec::new(), &at_level(3), &dictionary);
    encoder.set_pledged_source_size(Some(10)).unwrap();
    encoder.write_all(b"nine byte").unwrap();
    assert_eq!(
        encoder.set_pledged_source_size(None),
        Err(ParameterError::FrameInProgress)
    );

    let refused = encoder.finish().unwrap_err();

    let not_reached = PledgeError::NotReached {
        pledged_bytes: 10,
        given_bytes: 9,
    };
    assert_eq!(pledge_refusal_of(&refused), Some(&not_reached));
}

/// Nothing of the first message is left in the second, and a flush before the first byte writes
/// nothing.
#[test]
fn neutral_each_frame_of_one_encoder_starts_from_the_dictionary_alone() {
    let dictionary = EncoderDictionary::parse(&read_vector(FORMATTED_DICTIONARY)).unwrap();
    for level_value in [1, 5, 19] {
        let parameters = at_level(level_value);
        let mut encoder = raw::Encoder::with_dictionary(&parameters, &dictionary);
        for seed in 0..3 {
            let content = records(seed, 3_000);
            let mut frame = vec![0; 8_000];
            assert_eq!(encoder.flush(&mut frame).unwrap().bytes_written, 0);
            let taken = encoder.run(&content, &mut frame).unwrap();
            assert_eq!((taken.bytes_read, taken.bytes_written), (content.len(), 0));
            let ended = encoder.finish(&mut frame).unwrap();
            frame.truncate(ended.bytes_written);
            assert!(
                frame == one_shot(&content, &parameters, &dictionary),
                "level {level_value}, message {seed}"
            );
        }
    }
}

#[test]
fn inverse_a_stream_read_gives_the_frame_of_a_stream_written() {
    let dictionary_bytes = read_vector(FORMATTED_DICTIONARY);
    let dictionary = EncoderDictionary::parse(&dictionary_bytes).unwrap();
    let read_dictionary = Dictionary::parse(&dictionary_bytes).unwrap();
    let content = records(5, 200_000);
    for level_value in LEVELS {
        let parameters = at_level(level_value);
        let mut frame = Vec::new();
        read::Encoder::with_dictionary(&content[..], &parameters, &dictionary)
            .read_to_end(&mut frame)
            .unwrap();
        assert!(frame == written(&content, 4_096, &parameters, &dictionary));

        let mut read_back = Vec::new();
        read::Decoder::with_dictionary(&frame[..], &read_dictionary)
            .read_to_end(&mut read_back)
            .unwrap();
        assert!(read_back == content, "level {level_value}");
    }
}

/// The dictionary is held beside the input, and nothing else grows with it.
#[test]
fn derived_the_memory_of_a_stream_is_the_same_but_for_the_dictionary() {
    let dictionary = EncoderDictionary::parse(&read_vector(FORMATTED_DICTIONARY)).unwrap();
    let mut parameters = at_level(1);
    parameters
        .set(CompressionParameter::WindowLog(Some(SMALL_WINDOW_LOGS[0])))
        .unwrap();
    let mut alone = write::Encoder::with_parameters(Vec::new(), &parameters);
    let mut with_dictionary = write::Encoder::with_dictionary(Vec::new(), &parameters, &dictionary);
    assert_eq!(
        with_dictionary.input_buffer_bytes(),
        alone.input_buffer_bytes()
    );
    let content = records(17, 3_000_000);
    let mut largest_bytes = (0, 0);
    for piece in content.chunks(30_000) {
        alone.write_all(piece).unwrap();
        with_dictionary.write_all(piece).unwrap();
        largest_bytes.0 = largest_bytes.0.max(alone.buffer_capacity_bytes());
        largest_bytes.1 = largest_bytes.1.max(with_dictionary.buffer_capacity_bytes());
    }
    let added_bytes = largest_bytes.1.saturating_sub(largest_bytes.0);
    assert!(
        added_bytes <= 2 * dictionary.content().len(),
        "{added_bytes} bytes more"
    );
}
