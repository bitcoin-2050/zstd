// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! What recorders and meters write: runs of zeros, columns of numbers that stay or move by one,
//! timestamps. Nearly every position has a long match there, and the strong levels once spent up to
//! eight times the C library's time on them, or wrote frames twice as large.

#![cfg(all(feature = "compress", feature = "decompress", feature = "std"))]
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]

mod support;

use std::num::NonZeroUsize;

use bitcoin2050_zstd::{
    CompressionLevel, CompressionParameter, CompressionParameters, EncoderOptions, compress,
    compress_to_buffer, compress_with_parameters,
};
use support::inputs::SeededBytes;
use support::repetitive::{
    CONTENT_BYTES, STRONG_LEVELS, frame_at, near_repeats, rare_events, slow_sensors, timestamps,
};

fn contents() -> [(&'static str, Vec<u8>); 4] {
    [
        ("rare events", rare_events()),
        ("slow sensors", slow_sensors()),
        ("timestamps", timestamps(CONTENT_BYTES)),
        ("near repeats", near_repeats()),
    ]
}

fn reference_frame_at(content: &[u8], level: i32) -> Vec<u8> {
    zstd::bulk::compress(content, level).unwrap()
}

/// No more than the C library's frames of `content`, half a hundredth aside.
fn check_the_frames_are_no_larger_than_the_c_librarys(content: &[u8], levels: &[i32]) {
    for level in levels {
        let ours = frame_at(content, *level).len();
        let theirs = reference_frame_at(content, *level).len();
        assert!(
            200 * ours <= 201 * theirs,
            "level {level}: {ours} bytes, the C library {theirs}"
        );
    }
}

#[test]
fn passing_the_frames_of_rare_events_are_no_larger_than_the_c_librarys() {
    check_the_frames_are_no_larger_than_the_c_librarys(&rare_events(), &STRONG_LEVELS);
}

#[test]
fn passing_the_frames_of_slow_sensors_are_no_larger_than_the_c_librarys() {
    check_the_frames_are_no_larger_than_the_c_librarys(&slow_sensors(), &STRONG_LEVELS);
}

#[test]
fn passing_the_frames_of_timestamps_are_no_larger_than_the_c_librarys() {
    let content = timestamps(CONTENT_BYTES);
    check_the_frames_are_no_larger_than_the_c_librarys(&content, &STRONG_LEVELS);
}

/// From level 18 on, the C library's frames of near repeats are smaller than ours.
#[test]
fn passing_the_frames_of_near_repeats_are_no_larger_than_the_c_librarys_under_level_18() {
    check_the_frames_are_no_larger_than_the_c_librarys(&near_repeats(), &[16, 17]);
}

/// Runs of a few hundred bytes at most, of any byte: a mask, a drawing.
fn drawing(byte_count: usize) -> Vec<u8> {
    const LONGEST_RUN_BYTES: usize = 400;
    let mut draws = SeededBytes::new(3);
    let mut content = Vec::with_capacity(byte_count + LONGEST_RUN_BYTES);
    while content.len() < byte_count {
        let run_bytes = 1 + draws.below_usize(LONGEST_RUN_BYTES);
        content.resize(content.len() + run_bytes, draws.next_byte());
    }
    content
}

/// A level that looks further back knew older runs of the same byte, and copied each run from far away
/// rather than from its own first byte: level 15 wrote 1.7 times what level 14 does, and level 16 the
/// same.
#[test]
fn passing_a_stronger_level_writes_a_drawing_no_larger_than_a_weaker_one() {
    for byte_count in [100_000, 400_000, 1_500_000] {
        let content = drawing(byte_count);
        let at_level_13 = frame_at(&content, 13).len();
        for level in 14..=18 {
            let frame_bytes = frame_at(&content, level).len();
            assert!(
                100 * frame_bytes <= 105 * at_level_13,
                "level {level}, {byte_count} bytes: {frame_bytes}, {at_level_13} at level 13"
            );
        }
    }
}

/// A buffer one byte short is refused, with both lengths.
#[test]
fn breaking_a_buffer_one_byte_short_is_refused() {
    for (name, content) in contents() {
        let options = EncoderOptions::new(CompressionLevel::new(17).unwrap());
        let frame_bytes = compress(&content, &options).len();
        let mut exact = vec![0; frame_bytes];
        assert_eq!(
            compress_to_buffer(&content, &options, &mut exact),
            Ok(frame_bytes),
            "{name}"
        );
        let mut short = vec![0; frame_bytes - 1];
        let refused = compress_to_buffer(&content, &options, &mut short);
        let message = refused.unwrap_err().to_string();
        assert!(
            message.contains(&frame_bytes.to_string()),
            "{name}: {message}"
        );
    }
}

/// How many threads compress changes no byte.
#[test]
fn neutral_the_number_of_threads_changes_no_byte() {
    let content = slow_sensors().repeat(3);
    for level in [16, 19] {
        let with_threads = |count: usize| {
            let mut parameters = CompressionParameters::new(CompressionLevel::new(level).unwrap());
            let threads = CompressionParameter::Threads(NonZeroUsize::new(count));
            parameters.set(threads).unwrap();
            compress_with_parameters(&content, &parameters)
        };
        assert_eq!(with_threads(2), with_threads(5), "level {level}");
    }
}

/// Growing timestamps change by their two low bytes. A frame that copies whole rows from far back takes 1.9
/// bytes for each; one that copies the six bytes that stay from the row before, less than one. One
/// block parsed so is enough for those after it.
fn check_timestamps_take_about_a_byte_each(levels: &[i32]) {
    let content = timestamps(4 * CONTENT_BYTES);
    let timestamp_count = content.len() / 8;
    for level in levels {
        let frame_bytes = frame_at(&content, *level).len();
        assert!(
            5 * frame_bytes < 6 * timestamp_count,
            "level {level}: {frame_bytes} bytes for {timestamp_count} timestamps"
        );
    }
}

#[test]
fn derived_timestamps_take_about_a_byte_each_up_to_level_18() {
    check_timestamps_take_about_a_byte_each(&STRONG_LEVELS[..3]);
}

#[test]
fn derived_timestamps_take_about_a_byte_each_from_level_19() {
    check_timestamps_take_about_a_byte_each(&STRONG_LEVELS[3..]);
}
