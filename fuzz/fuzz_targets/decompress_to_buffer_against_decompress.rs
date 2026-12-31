// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Decoding into the caller's buffer (`decompress_to_buffer`; the class of the reference's
//! `decompress_dstSize_tooSmall` target on OSS-Fuzz) against `decompress`, at any capacity: the
//! same bytes when they fit, else the exact refusal.
//!
//! The input is the fuzzer's bytes as they are, or one of our frames of them (level,
//! checksum and content size chosen by the first bytes), optionally damaged; the buffer's
//! capacity comes from two bytes, its bytes from a fill the decoder must overwrite.
//! Properties:
//!
//! - an output of `decompress` that fits the buffer is written there whole, its length
//!   returned (an exact capacity included);
//! - an output that does not fit is refused by `DestinationTooSmall`, with the buffer's
//!   capacity and a need above it;
//! - an input `decompress` refuses is refused with the same error, or with
//!   `DestinationTooSmall` when the output passes the buffer before the refusal.

#![no_main]
#![allow(
    clippy::panic,
    reason = "a fuzz target reports a broken property by panicking: libFuzzer keeps the input"
)]

use bitcoin2050_zstd::parameters::{
    CompressionParameter, CompressionParameters, compress_with_parameters,
};
use bitcoin2050_zstd::{
    ChecksumOption, CompressionLevel, ContentSizeOption, DecodeError, DecoderLimits, LARGEST_LEVEL,
    decompress, decompress_to_buffer,
};
use libfuzzer_sys::fuzz_target;

/// The decoder's limits: the reference's default window, and an output limit above
/// every capacity tried, so that the buffer is what refuses.
const WINDOW_LIMIT_BYTES: u64 = 1 << 27;
const OUTPUT_LIMIT_BYTES: u64 = 1 << 24;
/// The bytes the buffer holds before decoding: any byte the decoder leaves is seen.
const FILL_BYTE: u8 = 0xA5;

/// The bits of the first byte that choose how the input is built.
const BUILD_OUR_FRAME: u8 = 1;
const WITH_CHECKSUM: u8 = 1 << 1;
const WITHOUT_CONTENT_SIZE: u8 = 1 << 2;
const FLIP_A_BYTE: u8 = 1 << 3;

fuzz_target!(|data: &[u8]| {
    let Some((&[mode, level_byte, capacity_high, capacity_low], content)) =
        data.split_first_chunk::<4>()
    else {
        return;
    };
    let capacity_bytes = usize::from(u16::from_be_bytes([capacity_high, capacity_low]));
    let input = if mode & BUILD_OUR_FRAME == 0 {
        data.to_vec()
    } else {
        built_frame(content, mode, level_byte, capacity_bytes)
    };
    let limits = DecoderLimits::new(WINDOW_LIMIT_BYTES, OUTPUT_LIMIT_BYTES);
    let expected = decompress(&input, &limits, None);
    let mut buffer = vec![FILL_BYTE; capacity_bytes];
    let written = decompress_to_buffer(&input, &limits, None, &mut buffer);
    match expected {
        Ok(output) => check_decoded(&output, &buffer, written),
        Err(refusal) => check_refused(refusal, capacity_bytes, written),
    }
});

/// One of our frames of `content`, a byte flipped at a place chosen by `place` when the
/// mode asks.
fn built_frame(content: &[u8], mode: u8, level_byte: u8, place: usize) -> Vec<u8> {
    let level_value = 1 + i32::from(level_byte) % LARGEST_LEVEL;
    let Ok(level) = CompressionLevel::new(level_value) else {
        return Vec::new();
    };
    let mut parameters = CompressionParameters::new(level);
    let checksum = if mode & WITH_CHECKSUM == 0 {
        ChecksumOption::Omitted
    } else {
        ChecksumOption::Included
    };
    let content_size = if mode & WITHOUT_CONTENT_SIZE == 0 {
        ContentSizeOption::Included
    } else {
        ContentSizeOption::Omitted
    };
    let settings = [
        CompressionParameter::Checksum(checksum),
        CompressionParameter::ContentSize(content_size),
    ];
    for setting in settings {
        if let Err(refusal) = parameters.set(setting) {
            panic!("a valid parameter was refused: {refusal}");
        }
    }
    let mut frame = compress_with_parameters(content, &parameters);
    if mode & FLIP_A_BYTE != 0 && !frame.is_empty() {
        let position = place % frame.len();
        if let Some(byte) = frame.get_mut(position) {
            *byte ^= 0x5A;
        }
    }
    frame
}

/// An output that fits is in the buffer, its length returned; one that does not is
/// refused with the capacity and a need above it.
fn check_decoded(output: &[u8], buffer: &[u8], written: Result<usize, DecodeError>) {
    let capacity_bytes = buffer.len();
    if output.len() <= capacity_bytes {
        assert_eq!(
            written,
            Ok(output.len()),
            "an output that fits was not written"
        );
        assert!(
            buffer.get(..output.len()) == Some(output),
            "the buffer's bytes differ from decompress's"
        );
        return;
    }
    check_destination_too_small(capacity_bytes, written);
}

/// A refused input is refused the same way, or as a buffer too small.
fn check_refused(refusal: DecodeError, capacity_bytes: usize, written: Result<usize, DecodeError>) {
    match written {
        Err(DecodeError::DestinationTooSmall { .. }) => {
            check_destination_too_small(capacity_bytes, written);
        }
        Err(other) => assert_eq!(other, refusal, "a refusal differs from decompress's"),
        Ok(written_bytes) => {
            panic!("{written_bytes} bytes written for an input decompress refuses: {refusal:?}")
        }
    }
}

/// `DestinationTooSmall` with the buffer's capacity and a need above it.
fn check_destination_too_small(capacity_bytes: usize, written: Result<usize, DecodeError>) {
    let Err(DecodeError::DestinationTooSmall {
        capacity_bytes: refused_capacity,
        needed_bytes,
    }) = written
    else {
        panic!("a buffer of {capacity_bytes} bytes too small, refused as {written:?}");
    };
    assert_eq!(
        refused_capacity, capacity_bytes,
        "the refusal names another capacity"
    );
    let capacity_wide = u64::try_from(capacity_bytes).unwrap_or(u64::MAX);
    assert!(
        needed_bytes > capacity_wide,
        "a need of {needed_bytes} bytes fits the capacity of {capacity_bytes}"
    );
}
