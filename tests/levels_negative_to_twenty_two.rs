// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The levels of the levels 4-22 work: the negative levels (zstd's `--fast=N`), level 0, and
//! levels 4 to 22 with the reference's parameters per level and input size, through the public
//! API.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

mod support;

use bitcoin2050_zstd::{
    ChecksumOption, CompressionLevel, DecoderLimits, EncoderOptions, LARGEST_LEVEL,
    REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, SMALLEST_LEVEL, compress, decompress,
};
use support::headers::header_of;
use support::inputs::SeededBytes;

/// The window of the fast and negative levels on a large input (`zstd --fast=N
/// --show-default-cparams`: `windowLog 19`).
const FAST_WINDOW_BYTES: u64 = 1 << 19;
/// Negative levels across their range, `--fast=1` to the reference's weakest.
const NEGATIVE_LEVELS: [i32; 5] = [-1, -2, -5, -100, SMALLEST_LEVEL];

fn options(level: i32) -> EncoderOptions {
    EncoderOptions::new(CompressionLevel::new(level).unwrap())
        .with_checksum(ChecksumOption::Included)
}

fn limits() -> DecoderLimits {
    DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, 1 << 28)
}

/// Words of a small vocabulary with numbers between them: matches of every length.
fn text(byte_count: usize, seed: u64) -> Vec<u8> {
    let words: [&[u8]; 8] = [
        b"level ", b"window ", b"frame ", b"block ", b"match ", b"row ", b"tree ", b"fast ",
    ];
    let mut generator = SeededBytes::new(seed);
    let mut bytes = Vec::with_capacity(byte_count + 16);
    while bytes.len() < byte_count {
        bytes.extend_from_slice(words[generator.below_usize(words.len())]);
        if generator.below(4) == 0 {
            let number = generator.below(10_000);
            bytes.extend_from_slice(number.to_string().as_bytes());
        }
    }
    bytes.truncate(byte_count);
    bytes
}

/// Negative levels down to `--fast=100` still find matches in text; the weakest,
/// whose searches start 131 072 positions apart, may store it (its literals are raw, as
/// the reference's): every frame decodes back.
#[test]
fn passing_negative_levels_compress_and_decode_back() {
    let input = text(300_000, 1);
    for level in NEGATIVE_LEVELS {
        let frame = compress(&input, &options(level));
        if level >= -100 {
            assert!(frame.len() < input.len(), "level {level}");
        }
        assert_eq!(
            decompress(&frame, &limits(), None).unwrap(),
            input,
            "level {level}"
        );
    }
}

/// An input with nothing to match is stored whatever the level: the frame is the
/// input, the headers and the checksum.
#[test]
fn breaking_an_incompressible_input_is_stored_at_every_new_level() {
    let mut generator = SeededBytes::new(2);
    let mut input = Vec::new();
    generator.fill(&mut input, 200_000);
    for level in NEGATIVE_LEVELS.into_iter().chain([0, 4, 9, 13, 16, 19, 22]) {
        let frame = compress(&input, &options(level));
        let overhead = frame.len() - input.len();
        assert!(
            overhead < 32,
            "level {level}: {overhead} bytes over the input"
        );
        assert_eq!(
            decompress(&frame, &limits(), None).unwrap(),
            input,
            "level {level}"
        );
    }
}

/// The negative levels keep the fast levels' window: only the search changes.
#[test]
fn neutral_negative_levels_keep_the_fast_window() {
    let input = text(2 * 1024 * 1024, 3);
    for level in NEGATIVE_LEVELS.into_iter().chain([1]) {
        let frame = compress(&input, &options(level));
        let header = header_of(&frame);
        assert_eq!(header.window_size_bytes, FAST_WINDOW_BYTES, "level {level}");
    }
}

/// Every level of the reference's range, from a few negative ones to 22, writes frames
/// our decoder reads back, on text and on a mixed input.
#[test]
fn inverse_every_level_from_negative_to_twenty_two_decodes_back() {
    let mut mixed = text(150_000, 4);
    let mut generator = SeededBytes::new(5);
    generator.fill(&mut mixed, 40_000);
    mixed.extend(text(150_000, 4));
    for input in [text(180_000, 6), mixed] {
        for level in (-3..=LARGEST_LEVEL).chain([-1_000]) {
            let frame = compress(&input, &options(level));
            assert_eq!(
                decompress(&frame, &limits(), None).unwrap(),
                input,
                "level {level}"
            );
        }
    }
}

/// A negative level samples fewer positions than level 1 (its searches start further
/// apart, with a smaller table): its frames are never smaller; and the weaker the
/// negative level, the larger the frame here.
#[test]
fn derived_negative_levels_trade_size_for_speed_in_order() {
    let input = text(1_000_000, 7);
    let level_one_bytes = compress(&input, &options(1)).len();
    let mut previous_bytes = level_one_bytes;
    for level in [-1, -5, -100] {
        let frame_bytes = compress(&input, &options(level)).len();
        assert!(
            frame_bytes >= previous_bytes,
            "level {level}: {frame_bytes} < {previous_bytes}"
        );
        previous_bytes = frame_bytes;
    }
}

/// Lines that differ by a number: long copies of far lines take half the room of short copies of near
/// ones, which the prices of a first block found dear, and those of every block after it with them.
#[test]
fn derived_the_smallest_levels_are_the_smallest_on_numbered_lines() {
    let lines: Vec<String> = (0..20_000)
        .map(|number| format!("line {number} of the log\n"))
        .collect();
    let log = lines.concat();
    let size_at = |level: i32| compress(log.as_bytes(), &options(level)).len();
    let sizes = [1, 17, 18, 19, 22].map(size_at);
    let [fastest, seventeenth, smallest @ ..] = sizes;
    assert!(seventeenth < fastest, "{sizes:?}");
    for size in smallest {
        assert!(size * 100 <= seventeenth * 101, "{sizes:?}");
    }
}
