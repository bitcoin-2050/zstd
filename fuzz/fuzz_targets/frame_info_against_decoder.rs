// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The frame information functions (`frame_info`; the class of the reference's
//! `zstd_frame_info` target on OSS-Fuzz) against the decoder, on any input: they never panic,
//! and they agree with what decoding finds.
//!
//! The input is the fuzzer's bytes as they are, or a stream built from them: one of our
//! frames (level, checksum and content size chosen by the first bytes), optionally
//! followed by a skippable frame, then optionally damaged (a byte flipped, or the stream
//! cut). Properties:
//!
//! - an input the decoder reads whole is walked frame by frame by `decompressed_size`,
//!   whose announced total, when known, is the decoder's output length;
//! - an input whose frame structure `decompressed_size` refuses is refused by the
//!   decoder too (the structure is what both read first);
//! - the first frame's announced content size, when its bytes decode alone, is their
//!   output length;
//! - a skippable frame read whole is the frame `write_skippable_frame` writes for its
//!   variant and data, and spans `frame_compressed_size` bytes;
//! - `frame_head` sees a skippable frame only where `is_skippable_frame` does.

#![no_main]
#![allow(
    clippy::panic,
    reason = "a fuzz target reports a broken property by panicking: libFuzzer keeps the input"
)]

use bitcoin2050_zstd::frame_info::{
    ContentSize, FrameHead, FrameInfoError, SkippableVariant, decompressed_size,
    frame_compressed_size, frame_content_size, frame_head, is_skippable_frame,
    read_skippable_frame, write_skippable_frame,
};
use bitcoin2050_zstd::parameters::{
    CompressionParameter, CompressionParameters, compress_with_parameters,
};
use bitcoin2050_zstd::{
    ChecksumOption, CompressionLevel, ContentSizeOption, DecoderLimits, LARGEST_LEVEL, decompress,
};
use libfuzzer_sys::fuzz_target;

/// The decoder's limits: the reference's default window, and an output limit that keeps
/// a frame announcing gigabytes from being decoded.
const WINDOW_LIMIT_BYTES: u64 = 1 << 27;
const OUTPUT_LIMIT_BYTES: u64 = 1 << 24;

/// The bits of the first byte that choose how the stream is built.
const BUILD_OUR_FRAME: u8 = 1;
const WITH_CHECKSUM: u8 = 1 << 1;
const WITHOUT_CONTENT_SIZE: u8 = 1 << 2;
const WITH_SKIPPABLE_FRAME: u8 = 1 << 3;
const FLIP_A_BYTE: u8 = 1 << 4;
const CUT_THE_STREAM: u8 = 1 << 5;

fuzz_target!(|data: &[u8]| {
    let Some((&[mode, level_byte, place_high, place_low], content)) = data.split_first_chunk::<4>()
    else {
        return;
    };
    let place = usize::from(u16::from_be_bytes([place_high, place_low]));
    let input = if mode & BUILD_OUR_FRAME == 0 {
        data.to_vec()
    } else {
        damaged(built_stream(content, mode, level_byte), mode, place)
    };
    let limits = DecoderLimits::new(WINDOW_LIMIT_BYTES, OUTPUT_LIMIT_BYTES);
    check_whole_input(&input, &limits);
    check_first_frame(&input, &limits);
    check_skippable_frame(&input);
});

/// One of our frames of `content`, and a skippable frame after it when the mode asks.
fn built_stream(content: &[u8], mode: u8, level_byte: u8) -> Vec<u8> {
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
    let mut stream = compress_with_parameters(content, &parameters);
    if mode & WITH_SKIPPABLE_FRAME != 0 {
        let variant = SkippableVariant::new(level_byte % 16);
        let user_data = content.get(..content.len() / 2).unwrap_or_default();
        match variant.map(|variant| write_skippable_frame(variant, user_data)) {
            Ok(Ok(frame)) => stream.extend_from_slice(&frame),
            Ok(Err(refusal)) => panic!("a small skippable frame was refused: {refusal}"),
            Err(refusal) => panic!("a variant below 16 was refused: {refusal}"),
        }
    }
    stream
}

/// `stream` with a byte flipped at `place`, or cut there, when the mode asks.
fn damaged(mut stream: Vec<u8>, mode: u8, place: usize) -> Vec<u8> {
    if stream.is_empty() {
        return stream;
    }
    let position = place % stream.len();
    if mode & FLIP_A_BYTE != 0
        && let Some(byte) = stream.get_mut(position)
    {
        *byte ^= 0x5A;
    }
    if mode & CUT_THE_STREAM != 0 {
        stream.truncate(position);
    }
    stream
}

/// The whole input: decoded whole, it is walked whole with the decoder's length; its
/// structure refused, the decoder refuses it too.
fn check_whole_input(input: &[u8], limits: &DecoderLimits) {
    let decoded = decompress(input, limits, None);
    let announced = decompressed_size(input);
    match (&decoded, announced) {
        (Ok(output), Ok(ContentSize::Known(total_bytes))) => {
            let output_bytes = u64::try_from(output.len()).unwrap_or(u64::MAX);
            assert_eq!(
                total_bytes, output_bytes,
                "announced total differs from the output"
            );
        }
        (Ok(_), Ok(ContentSize::Unknown)) | (Err(_), _) => {}
        (Ok(_), Err(refusal)) => {
            panic!("an input the decoder reads is refused by the frame walk: {refusal:?}");
        }
    }
    if let Err(FrameInfoError::Frame(refusal)) = announced {
        assert!(
            decoded.is_err(),
            "the frame walk refuses a structure the decoder reads: {refusal:?}"
        );
    }
}

/// The first frame: decoded alone, its announced content size is its output length.
fn check_first_frame(input: &[u8], limits: &DecoderLimits) {
    let Ok(frame_bytes) = frame_compressed_size(input) else {
        return;
    };
    let Some(frame) = input.get(..frame_bytes) else {
        panic!("frame size {frame_bytes} past an input of {}", input.len());
    };
    let Ok(output) = decompress(frame, limits, None) else {
        return;
    };
    match frame_content_size(input) {
        Ok(ContentSize::Known(content_bytes)) => {
            let output_bytes = u64::try_from(output.len()).unwrap_or(u64::MAX);
            assert_eq!(
                content_bytes, output_bytes,
                "announced size differs from the output"
            );
        }
        Ok(ContentSize::Unknown) => {}
        Err(refusal) => panic!("a decodable frame's head is refused: {refusal:?}"),
    }
}

/// A skippable frame read whole is written back as it is, and its head is seen only
/// where its magic number is.
fn check_skippable_frame(input: &[u8]) {
    let head = frame_head(input);
    if let Ok(FrameHead::Skippable { .. }) = head {
        assert!(
            is_skippable_frame(input),
            "a skippable head without its magic number"
        );
    }
    let Ok(skippable) = read_skippable_frame(input) else {
        return;
    };
    let rewritten = match write_skippable_frame(skippable.variant, skippable.user_data) {
        Ok(rewritten) => rewritten,
        Err(refusal) => panic!("a skippable frame read whole cannot be written: {refusal}"),
    };
    assert_eq!(
        input.get(..rewritten.len()),
        Some(rewritten.as_slice()),
        "the skippable frame written back differs"
    );
    assert_eq!(
        frame_compressed_size(input).ok(),
        Some(rewritten.len()),
        "a skippable frame's size differs from its bytes"
    );
}
