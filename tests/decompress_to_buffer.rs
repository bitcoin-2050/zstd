// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Decoding into a caller's initialised buffer (`Decoder::decompress_to_buffer`, libzstd's
//! `ZSTD_decompressDCtx(dst, dstCapacity)`): the same output as the vector path, written
//! with no zero-fill ahead of the block decoder, and a buffer too small refused with the
//! exact size the input asks for, never written partially in silence.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

mod support;

use bitcoin2050_zstd::error::LimitExceeded;
use bitcoin2050_zstd::parameters::{
    CompressionParameter, CompressionParameters, compress_with_parameters,
};
use bitcoin2050_zstd::{
    ChecksumOption, CompressionLevel, ContentSizeOption, DecodeError, Decoder, DecoderLimits,
    EncoderOptions, REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, compress, decompress,
    decompress_to_buffer,
};
use support::inputs::SeededBytes;
use support::vectors::{load_dictionary, manifest, read_vector};

/// What a buffer holds before the call: a pattern no output of the tests has.
const FILL_BYTE: u8 = 0xC7;

fn generous_limits() -> DecoderLimits {
    DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, 1 << 30)
}

fn options(level: u8) -> EncoderOptions {
    EncoderOptions::new(CompressionLevel::new(i32::from(level)).unwrap())
        .with_checksum(ChecksumOption::Included)
}

/// Text that compresses, from `seed`.
fn seeded_text(seed: u64, byte_count: usize) -> Vec<u8> {
    let words: [&[u8]; 6] = [
        b"block ", b"chain ", b"zstd ", b"frame ", b"window ", b"match ",
    ];
    let mut generator = SeededBytes::new(seed);
    let mut text = Vec::with_capacity(byte_count);
    while text.len() < byte_count {
        text.extend_from_slice(words[generator.below_usize(words.len())]);
    }
    text.truncate(byte_count);
    text
}

/// A frame of `content` that does not announce its size.
fn frame_without_size(content: &[u8], level: u8) -> Vec<u8> {
    let mut parameters = CompressionParameters::from(options(level));
    parameters
        .set(CompressionParameter::ContentSize(
            ContentSizeOption::Omitted,
        ))
        .unwrap();
    compress_with_parameters(content, &parameters)
}

fn decode_into(frame: &[u8], buffer: &mut [u8]) -> Result<usize, DecodeError> {
    decompress_to_buffer(frame, &generous_limits(), None, buffer)
}

#[test]
fn passing_every_reference_vector_decodes_into_a_buffer_as_into_a_vector() {
    let mut decoder = Decoder::new(generous_limits());
    for entry in manifest() {
        let frame = read_vector(&entry.vector);
        let dictionary = entry.dictionary.as_deref().map(load_dictionary);
        let expected = decompress(&frame, &generous_limits(), dictionary.as_ref()).unwrap();
        for extra_bytes in [0, 1, 4096] {
            let mut buffer = vec![FILL_BYTE; expected.len() + extra_bytes];
            let written = decoder
                .decompress_to_buffer(&frame, dictionary.as_ref(), &mut buffer)
                .unwrap();
            assert_eq!(written, expected.len(), "{}", entry.vector);
            assert!(buffer[..written] == expected[..], "{}", entry.vector);
        }
    }
}

#[test]
fn breaking_a_buffer_one_byte_short_of_an_announced_frame_is_refused_before_any_write() {
    let content = seeded_text(3, 300_000);
    let frame = compress(&content, &options(3));
    let mut buffer = vec![FILL_BYTE; content.len() - 1];
    let refusal = decode_into(&frame, &mut buffer);
    assert_eq!(
        refusal,
        Err(DecodeError::DestinationTooSmall {
            capacity_bytes: content.len() - 1,
            needed_bytes: u64::try_from(content.len()).unwrap(),
        })
    );
    assert!(
        buffer.iter().all(|byte| *byte == FILL_BYTE),
        "a byte was written"
    );
}

#[test]
fn breaking_a_buffer_too_small_for_an_unannounced_frame_is_refused_at_the_block_that_does_not_fit()
{
    let content = seeded_text(4, 400_000);
    let frame = frame_without_size(&content, 1);
    let capacity = 200_000;
    let mut buffer = vec![FILL_BYTE; capacity];
    let refusal = decode_into(&frame, &mut buffer);
    let Err(DecodeError::DestinationTooSmall {
        capacity_bytes,
        needed_bytes,
    }) = refusal
    else {
        unreachable!("{refusal:?}");
    };
    assert_eq!(capacity_bytes, capacity);
    assert!(needed_bytes > u64::try_from(capacity).unwrap());
    // The blocks before the one that does not fit are written, and are the content's.
    let block_maximum = 1 << 17;
    let written_before = usize::try_from(needed_bytes).unwrap() - block_maximum;
    assert!(buffer[..written_before] == content[..written_before]);
}

#[test]
fn neutral_what_the_buffer_held_before_does_not_change_the_output() {
    for (seed, level) in [(5, 1), (6, 3), (7, 19)] {
        let content = seeded_text(seed, 250_000);
        let frame = compress(&content, &options(level));
        let mut zeroed = vec![0; content.len() + 64];
        let mut patterned = vec![FILL_BYTE; content.len() + 64];
        let written_zeroed = decode_into(&frame, &mut zeroed).unwrap();
        let written_patterned = decode_into(&frame, &mut patterned).unwrap();
        assert_eq!(written_zeroed, written_patterned);
        assert!(zeroed[..written_zeroed] == patterned[..written_patterned]);
        assert!(zeroed[..written_zeroed] == content[..], "level {level}");
    }
}

#[test]
fn inverse_content_compressed_then_decoded_into_a_buffer_comes_back() {
    let mut decoder = Decoder::new(generous_limits());
    let mut buffer = vec![FILL_BYTE; 1 << 20];
    for seed in 0..8 {
        let content = seeded_text(seed, 10_000 + usize::try_from(seed).unwrap() * 90_000);
        for frame in [
            compress(&content, &options(1)),
            frame_without_size(&content, 3),
        ] {
            let written = decoder
                .decompress_to_buffer(&frame, None, &mut buffer)
                .unwrap();
            assert!(buffer[..written] == content[..], "seed {seed}");
        }
    }
}

#[test]
fn derived_the_decoders_own_output_limit_still_refuses_first_when_smaller() {
    let content = seeded_text(8, 100_000);
    let frame = compress(&content, &options(1));
    let small_limit = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, 50_000);
    let mut buffer = vec![FILL_BYTE; content.len()];
    let refusal = decompress_to_buffer(&frame, &small_limit, None, &mut buffer);
    assert_eq!(
        refusal,
        Err(DecodeError::Limit(LimitExceeded::Output {
            requested_bytes: u64::try_from(content.len()).unwrap(),
            limit_bytes: 50_000,
        }))
    );
}
