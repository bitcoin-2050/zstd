// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Compressing into the caller's buffer (`compress_to_buffer`): the shape of the `zstd` crate's
//! `bulk::compress_to_buffer` and the contract of libzstd's `ZSTD_compress2(dst, dstCapacity)`,
//! refusal `dstSize_tooSmall` included.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

mod support;

use bitcoin2050_zstd::frame_info::compress_bound;
use bitcoin2050_zstd::parameters::SMALLEST_WINDOW_LOG;
use bitcoin2050_zstd::{
    BufferTooSmall, ChecksumOption, CompressionLevel, CompressionParameter, CompressionParameters,
    Compressor, DecompressionParameters, EncoderOptions, LARGEST_LEVEL, compress,
    compress_to_buffer, decompress_to_buffer,
};
use support::inputs::SeededBytes;

/// The bytes the buffer holds before compressing: any byte the compressor leaves is seen.
const FILL_BYTE: u8 = 0xA5;

fn options(level_value: i32) -> EncoderOptions {
    EncoderOptions::new(CompressionLevel::new(level_value).unwrap())
        .with_checksum(ChecksumOption::Included)
}

/// Words of a small vocabulary with random bytes between them.
fn mixed_content(seed: u64, byte_count: usize) -> Vec<u8> {
    let words: [&[u8]; 4] = [b"block ", b"frame ", b"window ", b"match "];
    let mut generator = SeededBytes::new(seed);
    let mut content = Vec::with_capacity(byte_count);
    while content.len() < byte_count {
        content.extend_from_slice(words[generator.below_usize(words.len())]);
        content.push(generator.next_byte());
    }
    content.truncate(byte_count);
    content
}

/// A buffer of exactly the frame's length receives `compress`'s frame, its length
/// returned, at levels of each family.
#[test]
fn passing_a_buffer_of_the_frames_length_receives_compress_frame() {
    let content = mixed_content(1, 200_000);
    for level_value in [-1, 1, 3, 9, 19] {
        let expected = compress(&content, &options(level_value));
        let mut buffer = vec![FILL_BYTE; expected.len()];
        let written = compress_to_buffer(&content, &options(level_value), &mut buffer);
        assert_eq!(written, Ok(expected.len()), "level {level_value}");
        assert!(buffer == expected, "level {level_value}");
    }
}

/// A buffer one byte short is refused with both lengths, and nothing is written to it.
#[test]
fn breaking_a_buffer_one_byte_short_is_refused_with_both_lengths_and_left_untouched() {
    let content = mixed_content(2, 100_000);
    let frame_bytes = compress(&content, &options(3)).len();
    let mut buffer = vec![FILL_BYTE; frame_bytes - 1];
    let refused = compress_to_buffer(&content, &options(3), &mut buffer);
    assert_eq!(
        refused,
        Err(BufferTooSmall {
            capacity_bytes: frame_bytes - 1,
            frame_bytes,
        })
    );
    assert!(
        buffer.iter().all(|byte| *byte == FILL_BYTE),
        "a byte was written"
    );
    assert_eq!(
        refused.unwrap_err().to_string(),
        format!(
            "a frame of {frame_bytes} bytes does not fit a buffer of {} bytes",
            frame_bytes - 1
        )
    );
}

/// The bytes after the frame stay as they were, and a compressor reused from a larger
/// input to a smaller one writes the smaller one's frame only.
#[test]
fn neutral_the_bytes_after_the_frame_and_an_earlier_input_change_nothing() {
    let large = mixed_content(3, 300_000);
    let small = mixed_content(4, 20_000);
    let mut compressor = Compressor::new(options(1));
    let mut buffer = vec![FILL_BYTE; compress_bound(large.len())];
    compressor.compress_to_buffer(&large, &mut buffer).unwrap();
    buffer.fill(FILL_BYTE);
    let written = compressor.compress_to_buffer(&small, &mut buffer).unwrap();
    assert!(buffer[..written] == compress(&small, &options(1)));
    assert!(buffer[written..].iter().all(|byte| *byte == FILL_BYTE));
}

/// The other direction into a buffer: a frame compressed into the caller's buffer and
/// decoded into another gives the input back.
#[test]
fn inverse_compressed_into_a_buffer_then_decoded_into_a_buffer_comes_back() {
    let content = mixed_content(5, 150_000);
    let mut frame_buffer = vec![FILL_BYTE; compress_bound(content.len())];
    let frame_bytes = compress_to_buffer(&content, &options(9), &mut frame_buffer).unwrap();
    let mut output = vec![FILL_BYTE; content.len()];
    let limits = DecompressionParameters::default().limits();
    let decoded_bytes =
        decompress_to_buffer(&frame_buffer[..frame_bytes], &limits, None, &mut output).unwrap();
    assert_eq!(decoded_bytes, content.len());
    assert!(output == content);
}

/// A buffer of `compress_bound` bytes always holds the frame: incompressible bytes, the
/// worst case, at every level, and an empty input.
#[test]
fn derived_a_buffer_of_compress_bound_bytes_always_holds_the_frame() {
    let mut generator = SeededBytes::new(6);
    let mut incompressible = Vec::new();
    generator.fill(&mut incompressible, 70_000);
    for level_value in 1..=LARGEST_LEVEL {
        let mut buffer = vec![FILL_BYTE; compress_bound(incompressible.len())];
        let written = compress_to_buffer(&incompressible, &options(level_value), &mut buffer);
        assert!(written.is_ok(), "level {level_value}: {written:?}");
    }
    // The smallest windows cut the content into the smallest blocks, each with its header.
    for window_log in [SMALLEST_WINDOW_LOG, SMALLEST_WINDOW_LOG + 1, 12] {
        for level_value in 1..=LARGEST_LEVEL {
            let mut parameters =
                CompressionParameters::new(CompressionLevel::new(level_value).unwrap());
            parameters
                .set(CompressionParameter::WindowLog(Some(window_log)))
                .unwrap();
            let mut compressor = Compressor::with_parameters(&parameters);
            let mut buffer = vec![FILL_BYTE; compress_bound(incompressible.len())];
            let written = compressor.compress_to_buffer(&incompressible, &mut buffer);
            assert!(
                written.is_ok(),
                "level {level_value}, window {window_log}: {written:?}"
            );
        }
    }
    let mut empty_buffer = vec![FILL_BYTE; compress_bound(0)];
    let written = compress_to_buffer(&[], &options(3), &mut empty_buffer).unwrap();
    assert!(empty_buffer[..written] == compress(&[], &options(3)));
}
