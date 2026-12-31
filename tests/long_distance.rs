// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Repeats found far behind ([`CompressionParameter::LongDistance`]), written in one call, as a
//! stream and by several threads; and the window of their frames, which a reader refuses past its
//! limit.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

mod support;

use std::io::{Read, Write};
use std::num::NonZeroUsize;

use bitcoin2050_zstd::dictionary::EncoderDictionary;
use bitcoin2050_zstd::error::LimitExceeded;
use bitcoin2050_zstd::frame_info::compress_bound;
use bitcoin2050_zstd::parameters::{
    CompressionStrategy, DEFAULT_LONG_DISTANCE_WINDOW_LOG, LARGEST_LONG_DISTANCE_WINDOW_LOG,
    ParameterError, SMALLEST_LONG_DISTANCE_WINDOW_LOG, compress_with_parameters,
};
use bitcoin2050_zstd::stream::{read, refusal_of, write};
use bitcoin2050_zstd::{
    CompressionLevel, CompressionParameter, CompressionParameters, Compressor, ContentSizeOption,
    DecodeError, DecoderLimits, DecompressionParameter, Dictionary, decompress,
};
use support::headers::header_of;
use support::inputs::SeededBytes;
use support::streams::{Flushing, write_through_encoder};

const MEBIBYTE: usize = 1 << 20;
/// Random bytes, that no level makes smaller, said at both ends of [`far_repeat`].
const REPEATED_BYTES: usize = 200_000;
/// The jobs of level 1.
const JOB_BYTES: usize = 2 * MEBIBYTE;

fn long_distance(level: i32, window_log: u32) -> CompressionParameters {
    let mut parameters = CompressionParameters::new(CompressionLevel::new(level).unwrap());
    parameters
        .set(CompressionParameter::LongDistance(Some(window_log)))
        .unwrap();
    parameters
}

fn with_threads(parameters: &CompressionParameters, threads: usize) -> CompressionParameters {
    let mut shared = *parameters;
    let threads = CompressionParameter::Threads(NonZeroUsize::new(threads));
    shared.set(threads).unwrap();
    shared
}

fn without_content_size(parameters: &CompressionParameters) -> CompressionParameters {
    let mut omitted = *parameters;
    let option = CompressionParameter::ContentSize(ContentSizeOption::Omitted);
    omitted.set(option).unwrap();
    omitted
}

fn random(seed: u64, byte_count: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(byte_count);
    SeededBytes::new(seed).fill(&mut bytes, byte_count);
    bytes
}

/// Random bytes, `gap_bytes` of numbered lines, then the same random bytes.
fn far_repeat(seed: u64, gap_bytes: usize) -> Vec<u8> {
    let repeated = random(seed, REPEATED_BYTES);
    let mut content = repeated.clone();
    let mut line_number = 0;
    while content.len() < REPEATED_BYTES + gap_bytes {
        let line = format!("line {line_number}, ");
        content.extend_from_slice(line.repeat(50).as_bytes());
        line_number += 1;
    }
    content.truncate(REPEATED_BYTES + gap_bytes);
    content.extend_from_slice(&repeated);
    content
}

fn assert_both_libraries_read(frame: &[u8], content: &[u8]) {
    let limits = DecoderLimits::for_output(1 << 28);
    assert!(decompress(frame, &limits, None).unwrap() == content);
    assert!(zstd::bulk::decompress(frame, content.len()).unwrap() == content);
}

/// The window of the fast levels ends far before the first copy: only the far matches find it.
#[test]
fn passing_a_repeat_past_the_window_of_the_level_is_found() {
    let content = far_repeat(1, 3 * MEBIBYTE);
    for level in [-3, 1, 2, 3, 5] {
        let near = CompressionParameters::new(CompressionLevel::new(level).unwrap());
        let near_frame = compress_with_parameters(&content, &near);
        let far_frame = compress_with_parameters(&content, &long_distance(level, 27));
        assert!(near_frame.len() > 2 * REPEATED_BYTES, "level {level}");
        assert!(
            far_frame.len() < near_frame.len() - REPEATED_BYTES * 9 / 10,
            "level {level}: {} then {}",
            near_frame.len(),
            far_frame.len()
        );
        assert_both_libraries_read(&far_frame, &content);
    }
}

/// Every level, and the one strategy no level uses, takes the far matches in its own way.
#[test]
fn passing_every_level_and_strategy_is_read_by_both_libraries() {
    let mut content = far_repeat(2, 60_000);
    content.extend_from_within(REPEATED_BYTES - 70_000..REPEATED_BYTES + 30_000);
    content.push(b'!');
    let mut settings: Vec<_> = (-2..=22)
        .filter(|level| *level != 0)
        .map(|level| long_distance(level, 20))
        .collect();
    let mut lazy_tree = long_distance(13, 20);
    let strategy = Some(CompressionStrategy::BinaryTreeLazyTwo);
    lazy_tree
        .set(CompressionParameter::Strategy(strategy))
        .unwrap();
    settings.push(lazy_tree);
    for parameters in settings {
        let frame = compress_with_parameters(&content, &parameters);
        assert!(frame.len() < REPEATED_BYTES * 11 / 10, "{parameters:?}");
        assert_both_libraries_read(&frame, &content);
    }
}

#[test]
fn breaking_a_window_outside_the_range_is_refused_and_nothing_changes() {
    let mut parameters = long_distance(3, DEFAULT_LONG_DISTANCE_WINDOW_LOG);
    for window_log in [0, 19, 32, u32::MAX] {
        assert_eq!(
            parameters.set(CompressionParameter::LongDistance(Some(window_log))),
            Err(ParameterError::WindowLogOutOfRange {
                window_log,
                smallest: 20,
                largest: 31,
            })
        );
        assert_eq!(parameters.long_distance(), Some(27));
    }
    for window_log in [
        SMALLEST_LONG_DISTANCE_WINDOW_LOG,
        LARGEST_LONG_DISTANCE_WINDOW_LOG,
    ] {
        let accepted = CompressionParameter::LongDistance(Some(window_log));
        parameters.set(accepted).unwrap();
        assert_eq!(parameters.long_distance(), Some(window_log));
    }
}

/// A frame of unknown size announces the window asked for. Past `2^27` bytes, readers left at
/// their defaults refuse it before they take any memory, ours with both sizes, and read it when
/// they are told to.
#[test]
fn breaking_a_reader_refuses_a_window_past_its_limit() {
    let content = b"a frame small enough to be read whole, a window too large to be".repeat(3);
    let window_size_bytes = 1 << 28;
    let mut encoder = write::Encoder::with_parameters(Vec::new(), &long_distance(1, 28));
    encoder.write_all(&content).unwrap();
    encoder.flush().unwrap();
    let frame = encoder.finish().unwrap();
    assert_eq!(header_of(&frame).window_size_bytes, window_size_bytes);

    let refusal = DecodeError::Limit(LimitExceeded::Window {
        window_size_bytes,
        limit_bytes: 1 << 27,
    });
    let default_limits = DecoderLimits::for_output(1 << 20);
    assert_eq!(decompress(&frame, &default_limits, None), Err(refusal));
    let mut reader = read::Decoder::new(frame.as_slice());
    let stream_refusal = reader.read(&mut [0; 100]).unwrap_err();
    assert_eq!(refusal_of(&stream_refusal), Some(&refusal));
    assert!(reader.buffer_capacity_bytes() < MEBIBYTE);
    let mut c_reader = zstd::stream::read::Decoder::new(frame.as_slice()).unwrap();
    let c_refusal = c_reader.read(&mut [0; 100]).unwrap_err();
    assert_eq!(
        c_refusal.to_string(),
        "Frame requires too much memory for decoding"
    );

    let told_limits = DecoderLimits::new(window_size_bytes, 1 << 20);
    let given_back = decompress(&frame, &told_limits, None);
    assert_eq!(given_back.as_ref(), Ok(&content));
    let mut told_reader = read::Decoder::new(frame.as_slice());
    told_reader
        .set_parameter(DecompressionParameter::WindowLogMax(28))
        .unwrap();
    let mut streamed = Vec::new();
    told_reader.read_to_end(&mut streamed).unwrap();
    assert_eq!(streamed, content);
}

/// A repeat farther than the window asked for stays unfound, and the frame is still right.
#[test]
fn breaking_a_repeat_past_the_window_asked_for_is_not_used() {
    let content = far_repeat(3, MEBIBYTE);
    let within = compress_with_parameters(&content, &long_distance(1, 21));
    let past = compress_with_parameters(&content, &long_distance(1, 20));
    assert!(within.len() < past.len() - REPEATED_BYTES * 9 / 10);
    assert_eq!(header_of(&past).window_size_bytes, 1 << 20);
    assert_both_libraries_read(&past, &content);
}

/// One thread, several or none asked for, in one call or as a stream of a promised size: the same
/// bytes. A stream of unknown size that is longer than its window is the frame without its size.
#[test]
fn neutral_the_threads_and_the_calls_change_no_byte() {
    let mut content = far_repeat(4, 2 * JOB_BYTES);
    content.extend_from_within(100_000..JOB_BYTES);
    let pledged_bytes = u64::try_from(content.len()).unwrap();
    for (window_log, pledge) in [(24, Some(pledged_bytes)), (22, None)] {
        let parameters = long_distance(1, window_log);
        let expected = compress_with_parameters(&content, &parameters);
        let expected_stream = match pledge {
            Some(_) => expected.clone(),
            None => compress_with_parameters(&content, &without_content_size(&parameters)),
        };
        for threads in [0, 1, 3, 8] {
            let shared = with_threads(&parameters, threads);
            assert!(compress_with_parameters(&content, &shared) == expected);
            for write_bytes in [90_001, usize::MAX] {
                let (streamed, _) =
                    write_through_encoder(&content, write_bytes, &shared, pledge, Flushing::Never);
                assert!(
                    streamed == expected_stream,
                    "{window_log}, {threads} threads"
                );
            }
        }
    }
}

/// Without the parameter nothing changes, and a content that repeats nothing far away loses next
/// to nothing with it.
#[test]
fn neutral_far_matches_cost_nothing_where_there_are_none() {
    let mut parameters = long_distance(3, 27);
    parameters
        .set(CompressionParameter::LongDistance(None))
        .unwrap();
    let default_level = CompressionParameters::new(CompressionLevel::DEFAULT);
    assert_eq!(parameters, default_level);
    let lines: Vec<u8> = (0..60_000)
        .flat_map(|line: u32| format!("{line}:{}\n", line.wrapping_mul(2_654_435_761)).into_bytes())
        .collect();
    for level in [1, 3, 9, 13] {
        let near = CompressionParameters::new(CompressionLevel::new(level).unwrap());
        let near_bytes = compress_with_parameters(&lines, &near).len();
        let far_bytes = compress_with_parameters(&lines, &long_distance(level, 27)).len();
        assert!(far_bytes <= near_bytes + near_bytes / 200, "level {level}");
    }
}

/// Contents from nothing to a few bytes past a block, and those beside the cut of a job.
#[test]
fn inverse_every_size_comes_back() {
    let content = far_repeat(5, JOB_BYTES);
    let parameters = long_distance(1, 22);
    let small = [0, 1, 63, 64, 65, 511, 512, 519, 131_071, 131_072, 131_073];
    let beside_a_cut = [JOB_BYTES - 1, JOB_BYTES, JOB_BYTES + 1, content.len()];
    for byte_count in small.into_iter().chain(beside_a_cut) {
        let content = &content[..byte_count];
        let frame = compress_with_parameters(content, &parameters);
        assert_both_libraries_read(&frame, content);
        let (streamed, _) =
            write_through_encoder(content, 65_537, &parameters, None, Flushing::Never);
        assert_both_libraries_read(&streamed, content);
    }
}

/// Flushes cut the jobs short: far matches are found across them all the same.
#[test]
fn inverse_flushes_and_a_dictionary_keep_far_matches_right() {
    let content = far_repeat(6, MEBIBYTE);
    let dictionary_bytes = &content[..20_000];
    let prepared = EncoderDictionary::parse(dictionary_bytes).unwrap();
    let parameters = with_threads(&long_distance(1, 22), 2);
    let mut encoder = write::Encoder::with_dictionary(Vec::new(), &parameters, &prepared);
    for piece in content.chunks(77_777) {
        encoder.write_all(piece).unwrap();
        encoder.flush().unwrap();
    }
    let frame = encoder.finish().unwrap();
    assert!(frame.len() < REPEATED_BYTES * 3 / 2, "{}", frame.len());
    let limits = DecoderLimits::for_output(1 << 24);
    let dictionary = Dictionary::parse(dictionary_bytes).unwrap();
    let given_back = decompress(&frame, &limits, Some(&dictionary)).unwrap();
    assert!(given_back == content);

    let mut in_one_call = Vec::new();
    Compressor::with_parameters(&parameters).compress_with_dictionary_into(
        &content,
        &prepared,
        &mut in_one_call,
    );
    let mut c_reader = zstd::bulk::Decompressor::with_dictionary(dictionary_bytes).unwrap();
    assert!(c_reader.decompress(&in_one_call, content.len()).unwrap() == content);
}

/// A stream holds its window, by whole contents of jobs with the next one and a spare, the jobs of
/// one thread as without far matches (`tests/threads.rs`), and a table: no more for a stream twice
/// as long.
#[test]
fn derived_the_memory_of_a_stream_is_its_window_and_its_jobs() {
    let window_bytes = 16 * MEBIBYTE;
    let parameters = with_threads(&long_distance(1, 24), 1);
    let kept_bytes = window_bytes + 3 * JOB_BYTES;
    let input_bytes = 3 * (JOB_BYTES + JOB_BYTES / 8);
    let output_bytes = 3 * compress_bound(JOB_BYTES);
    let table_bytes = window_bytes / 8;
    let most_bytes = kept_bytes + input_bytes + output_bytes + table_bytes;
    let content = far_repeat(7, 16 * JOB_BYTES);
    for job_count in [12, 16] {
        let content = &content[..job_count * JOB_BYTES];
        let (_, largest_buffer_bytes) =
            write_through_encoder(content, 300_000, &parameters, None, Flushing::Never);
        // More than the jobs alone could hold.
        assert!(largest_buffer_bytes > window_bytes + JOB_BYTES);
        assert!(window_bytes + JOB_BYTES > input_bytes + output_bytes);
        assert!(
            largest_buffer_bytes <= most_bytes,
            "{job_count} jobs: {largest_buffer_bytes} above {most_bytes}"
        );
    }
}

/// What follows a far match often repeats its end: pieces of its last 700 bytes, too short to be
/// found far behind, are found near it by the tables of every fast level.
#[test]
fn derived_the_end_of_a_far_match_serves_the_matches_after_it() {
    const PIECES: usize = 20;
    const PIECE_BYTES: usize = 30;
    // No job holds both copies: the first one is out of reach of its tables.
    let far = far_repeat(8, 5 * MEBIBYTE);
    let separators = random(9, PIECES * 10);
    let mut content = far.clone();
    for (index, separator) in separators.chunks(10).enumerate() {
        let piece_start = far.len() - 700 + index * PIECE_BYTES;
        content.extend_from_slice(separator);
        content.extend_from_slice(&far[piece_start..piece_start + PIECE_BYTES]);
    }
    for level in [-3, 1, 2, 3, 4] {
        let parameters = long_distance(level, 27);
        let far_alone = compress_with_parameters(&far, &parameters);
        let with_pieces = compress_with_parameters(&content, &parameters);
        let added_bytes = with_pieces.len() - far_alone.len();
        assert!(
            added_bytes < separators.len() + PIECES * PIECE_BYTES / 2,
            "level {level}: {added_bytes} bytes for {PIECES} pieces"
        );
        assert_both_libraries_read(&with_pieces, &content);
    }
}

/// The last bytes of each far repeat come again just after it, too few for another far match: they are taken from the
/// end of that repeat, which the search of the fast levels never went through.
#[test]
fn derived_what_follows_a_far_repeat_finds_its_end() {
    const REPEAT_COUNT: usize = 200;
    const REPEAT_BYTES: usize = 5_000;
    const ENDING_BYTES: usize = 40;
    const BETWEEN_BYTES: usize = 100;
    /// Far under the 40 bytes of the ending, which a frame that missed it would hold as they are.
    const LARGEST_COST_BYTES: usize = 24;
    let history = random(41, 4 * MEBIBYTE);
    let others = random(42, REPEAT_COUNT * BETWEEN_BYTES);
    let mut content = history.clone();
    for (index, between) in others.chunks(BETWEEN_BYTES).enumerate() {
        // From the last to the first: one repeat never goes on where the one before it ended.
        let start = (REPEAT_COUNT - 1 - index) * REPEAT_BYTES;
        let repeat = &history[start..start + REPEAT_BYTES];
        content.extend_from_slice(repeat);
        content.extend_from_slice(between);
        content.extend_from_slice(&repeat[REPEAT_BYTES - ENDING_BYTES..]);
    }
    let incompressible_bytes = history.len() + others.len();
    for level in [1, 3] {
        let frame = compress_with_parameters(&content, &long_distance(level, 27));

        assert_both_libraries_read(&frame, &content);
        let cost_bytes = (frame.len() - incompressible_bytes) / REPEAT_COUNT;
        assert!(
            cost_bytes < LARGEST_COST_BYTES,
            "level {level}: {cost_bytes}"
        );
    }
}
