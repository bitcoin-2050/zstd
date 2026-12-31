// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The streaming adapters over slices, `stream::raw`, against the one-shot path, on any input
//! cut into any slices:
//!
//! - the raw decoder gives the bytes of `decompress` on the input taken as frames, and
//!   where `decompress` refuses, the same refusal;
//! - the raw encoder writes the one-shot frame of the input (the input of a case always
//!   fits the encoder's buffer), which the raw decoder reads back to the input.
//!
//! The first four bytes choose the input slices' size, the output slices' size, the
//! level and the checksum; the rest is the input.

#![no_main]
#![allow(
    clippy::panic,
    reason = "a fuzz target reports a broken property by panicking: libFuzzer keeps the input"
)]

use bitcoin2050_zstd::parameters::{
    CompressionParameter, CompressionParameters, DecompressionParameter, DecompressionParameters,
    compress_with_parameters,
};
use bitcoin2050_zstd::stream::raw::{Completion, Decoder, Encoder};
use bitcoin2050_zstd::stream::refusal_of;
use bitcoin2050_zstd::{ChecksumOption, CompressionLevel, DecodeError, LARGEST_LEVEL, decompress};
use libfuzzer_sys::fuzz_target;

/// The output limit of both decoders: a case whose frames announce more is refused alike,
/// so that a few bytes of RLE blocks cannot make a case run for minutes in one-byte
/// slices.
const OUTPUT_LIMIT_BYTES: u64 = 1 << 22;

/// The slice sizes a case chooses among: one byte, a few, odd sizes, a block and more.
const SLICE_SIZES: [usize; 8] = [1, 2, 7, 64, 1_000, 4_093, 131_072, 1 << 20];

/// The raw decoder's output and refusal on one input.
#[derive(Debug, PartialEq, Eq)]
struct Reading {
    output: Vec<u8>,
    refusal: Option<DecodeError>,
}

fuzz_target!(|data: &[u8]| {
    let Some((&[input_choice, output_choice, level_byte, checksum_byte], content)) =
        data.split_first_chunk::<4>()
    else {
        return;
    };
    let input_bytes = slice_size(input_choice);
    let output_bytes = slice_size(output_choice);
    let decoding = decoding_parameters();
    let decompressed = decompress(content, &decoding.limits(), None);
    let expected = match decompressed {
        Ok(output) => Reading {
            output,
            refusal: None,
        },
        Err(refusal) => Reading {
            output: Vec::new(),
            refusal: Some(refusal),
        },
    };
    let reading = raw_decoded(content, &decoding, input_bytes, output_bytes);
    assert_eq!(reading.refusal, expected.refusal, "refusal differs");
    if expected.refusal.is_none() {
        assert!(
            reading.output == expected.output,
            "output differs from decompress's"
        );
    }
    let parameters = parameters_of(level_byte, checksum_byte);
    let frame = raw_encoded(content, &parameters, input_bytes, output_bytes);
    let one_shot = compress_with_parameters(content, &parameters);
    assert!(
        frame == one_shot,
        "the raw encoder's frame differs from the one-shot frame"
    );
    let read_back = raw_decoded(&frame, &decoding, input_bytes, output_bytes);
    assert_eq!(read_back.refusal, None, "our frame is refused");
    assert!(
        read_back.output == content,
        "our frame reads back to other bytes"
    );
});

/// The reference's default window limit, and [`OUTPUT_LIMIT_BYTES`].
fn decoding_parameters() -> DecompressionParameters {
    let mut parameters = DecompressionParameters::default();
    let limit = DecompressionParameter::MaxOutputBytes(Some(OUTPUT_LIMIT_BYTES));
    if let Err(refusal) = parameters.set(limit) {
        panic!("an output limit was refused: {refusal}");
    }
    parameters
}

fn slice_size(choice: u8) -> usize {
    let index = usize::from(choice) % SLICE_SIZES.len();
    SLICE_SIZES.get(index).copied().unwrap_or(1)
}

fn parameters_of(level_byte: u8, checksum_byte: u8) -> CompressionParameters {
    let level_value = 1 + i32::from(level_byte) % LARGEST_LEVEL;
    let Ok(level) = CompressionLevel::new(level_value) else {
        panic!("level {level_value} refused");
    };
    let mut parameters = CompressionParameters::new(level);
    let checksum = if checksum_byte.is_multiple_of(2) {
        ChecksumOption::Omitted
    } else {
        ChecksumOption::Included
    };
    if let Err(refusal) = parameters.set(CompressionParameter::Checksum(checksum)) {
        panic!("a checksum option was refused: {refusal}");
    }
    parameters
}

/// The frame of `content` through the raw encoder, in slices of the sizes given.
fn raw_encoded(
    content: &[u8],
    parameters: &CompressionParameters,
    input_bytes: usize,
    output_bytes: usize,
) -> Vec<u8> {
    let mut encoder = Encoder::with_parameters(parameters);
    let mut slice = vec![0; output_bytes];
    let mut frame = Vec::new();
    for piece in content.chunks(input_bytes) {
        let mut given = piece;
        while !given.is_empty() {
            let status = match encoder.run(given, &mut slice) {
                Ok(status) => status,
                Err(error) => panic!("the raw encoder failed: {error}"),
            };
            frame.extend_from_slice(slice.get(..status.bytes_written).unwrap_or_default());
            given = given.get(status.bytes_read..).unwrap_or_default();
        }
    }
    loop {
        let ended = match encoder.finish(&mut slice) {
            Ok(ended) => ended,
            Err(error) => panic!("the raw encoder failed to end its frame: {error}"),
        };
        frame.extend_from_slice(slice.get(..ended.bytes_written).unwrap_or_default());
        if ended.completion == Completion::Complete {
            return frame;
        }
    }
}

/// The bytes of `frames` through the raw decoder, in slices of the sizes given, and its
/// refusal if any.
fn raw_decoded(
    frames: &[u8],
    parameters: &DecompressionParameters,
    input_bytes: usize,
    output_bytes: usize,
) -> Reading {
    let mut decoder = Decoder::with_parameters(parameters, None);
    let mut slice = vec![0; output_bytes];
    let mut output = Vec::new();
    for piece in frames.chunks(input_bytes) {
        let mut given = piece;
        loop {
            let status = match decoder.run(given, &mut slice) {
                Ok(status) => status,
                Err(error) => return refused(output, &error),
            };
            output.extend_from_slice(slice.get(..status.bytes_written).unwrap_or_default());
            given = given.get(status.bytes_read..).unwrap_or_default();
            if given.is_empty() && status.bytes_written < slice.len() {
                break;
            }
        }
    }
    loop {
        let ended = match decoder.finish(&mut slice) {
            Ok(ended) => ended,
            Err(error) => return refused(output, &error),
        };
        output.extend_from_slice(slice.get(..ended.bytes_written).unwrap_or_default());
        if ended.completion == Completion::Complete {
            return Reading {
                output,
                refusal: None,
            };
        }
    }
}

fn refused(output: Vec<u8>, error: &std::io::Error) -> Reading {
    let Some(refusal) = refusal_of(error) else {
        panic!("the raw decoder failed without a refusal: {error}");
    };
    Reading {
        output,
        refusal: Some(*refusal),
    }
}
