// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! One compressor for several contents: each frame is the one a new compressor writes, whatever
//! was compressed before, and decodes to its content.
//!
//! The tables of small frames stay filled from one frame to the next. The first byte chooses the
//! level, the second whether the contents come back until the tables have started again. The rest
//! is cut into contents: a byte for the length of a part, one for how many times it is repeated,
//! then the part.

#![no_main]

use bitcoin2050_zstd::{
    CompressionLevel, Compressor, DecoderLimits, EncoderOptions, LARGEST_LEVEL,
    REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, decompress,
};
use libfuzzer_sys::fuzz_target;

/// Past the largest window whose tables stay filled, so that the others are used in between.
const LARGEST_CONTENT_BYTES: usize = 40_000;
/// The tables of small frames are emptied after fewer bytes.
const BYTES_OF_EVERY_PLACE: usize = 4 << 20;
/// The strong levels take too long to fill as many.
const STRONGEST_LEVEL_THAT_COMES_BACK: i32 = 6;

fuzz_target!(|data: &[u8]| {
    let Some((&[level_choice, comes_back], parts)) = data.split_first_chunk() else {
        return;
    };
    let level_value = i32::from(level_choice) % LARGEST_LEVEL + 1;
    let Ok(level) = CompressionLevel::new(level_value) else {
        return;
    };
    let contents = contents_of(parts);
    let content_bytes: usize = contents.iter().map(Vec::len).sum();
    let fills_every_place =
        comes_back % 8 == 0 && content_bytes > 0 && level_value <= STRONGEST_LEVEL_THAT_COMES_BACK;
    let rounds = if fills_every_place {
        BYTES_OF_EVERY_PLACE / content_bytes.max(1_000) + 1
    } else {
        1
    };

    let options = EncoderOptions::new(level);
    let expected: Vec<Vec<u8>> = contents
        .iter()
        .map(|content| bitcoin2050_zstd::compress(content, &options))
        .collect();
    let mut kept = Compressor::new(options);
    let mut frame = Vec::new();
    for _ in 0..rounds {
        for (content, expected_frame) in contents.iter().zip(&expected) {
            kept.compress_into(content, &mut frame);
            assert!(frame == *expected_frame, "another frame at {level:?}");
        }
    }
    let limits = DecoderLimits::new(
        REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES,
        LARGEST_CONTENT_BYTES as u64,
    );
    for (content, expected_frame) in contents.iter().zip(&expected) {
        let decompressed = decompress(expected_frame, &limits, None);
        assert_eq!(decompressed.as_ref(), Ok(content));
    }
});

/// The contents that `parts` describe, each repetition of a part followed by its number.
fn contents_of(mut parts: &[u8]) -> Vec<Vec<u8>> {
    let mut contents = Vec::new();
    while let Some((&[length, repetitions], rest)) = parts.split_first_chunk() {
        let (part, after) = rest.split_at(usize::from(length).min(rest.len()));
        let mut content = Vec::new();
        for repetition in 0..=repetitions {
            content.extend_from_slice(part);
            content.push(repetition);
        }
        content.truncate(LARGEST_CONTENT_BYTES);
        contents.push(content);
        parts = after;
    }
    contents
}
