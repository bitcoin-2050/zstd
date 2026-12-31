// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The public interface, used only through its public paths, and the list of its modules: a
//! module made public changes this test.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

use std::io::{Read, Write};

use bitcoin2050_zstd::dictionary::Dictionary as ModuleDictionary;
use bitcoin2050_zstd::frame_info::{ContentSize, frame_content_size};
use bitcoin2050_zstd::stream::{read, write};
use bitcoin2050_zstd::{
    ChecksumOption, CompressionLevel, CompressionParameter, CompressionParameters, Compressor,
    DecodeError, Decoder, DecoderLimits, DecompressionParameters, Dictionary, EncoderOptions,
    LevelOutOfRange, REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, compress, compress_with_parameters,
    decompress, decompress_to_buffer,
};

/// The public modules; the root re-exports what most callers need.
const PUBLIC_MODULES: [&str; 6] = [
    "dictionary",
    "error",
    "frame_info",
    "parameters",
    "seekable",
    "stream",
];

fn library_source() -> String {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/src/lib.rs");
    std::fs::read_to_string(path).unwrap()
}

/// Each `pub mod` of the crate root.
fn public_modules() -> Vec<String> {
    library_source()
        .lines()
        .filter_map(|line| line.strip_prefix("pub mod "))
        .map(|name| name.trim_end_matches(';').to_owned())
        .collect()
}

#[test]
fn passing_the_stable_root_compresses_and_decompresses() {
    let content = b"the stable surface, one shot and streamed ".repeat(1_000);
    let options = EncoderOptions::new(CompressionLevel::new(3).unwrap())
        .with_checksum(ChecksumOption::Included);
    let frame = compress(&content, &options);
    let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, 1 << 20);
    assert_eq!(decompress(&frame, &limits, None).unwrap(), content);
    assert_eq!(
        frame_content_size(&frame),
        Ok(ContentSize::Known(u64::try_from(content.len()).unwrap()))
    );
}

#[test]
fn breaking_a_level_outside_the_range_is_refused_through_the_root() {
    assert_eq!(
        CompressionLevel::new(23),
        Err(LevelOutOfRange { level: 23 })
    );
    let limits = DecompressionParameters::default().limits();
    assert_eq!(decompress(&[], &limits, None), Err(DecodeError::NoFrame));
}

/// Decoding into the caller's buffer through the root gives the bytes `decompress` gives and
/// their count, by the free function and by a `Decoder`.
#[test]
fn passing_decompress_to_buffer_at_the_root_writes_decompress_bytes() {
    let content = b"into the caller's own buffer ".repeat(2_000);
    let options = EncoderOptions::new(CompressionLevel::new(1).unwrap())
        .with_checksum(ChecksumOption::Included);
    let frame = compress(&content, &options);
    let limits = DecompressionParameters::default().limits();
    let mut buffer = vec![0_u8; content.len() + 64];
    let written = decompress_to_buffer(&frame, &limits, None, &mut buffer).unwrap();
    assert_eq!(
        &buffer[..written],
        decompress(&frame, &limits, None).unwrap()
    );
    let mut decoder = Decoder::new(limits);
    let written_again = decoder
        .decompress_to_buffer(&frame, None, &mut buffer)
        .unwrap();
    assert_eq!(&buffer[..written_again], content.as_slice());
}

/// A buffer one byte short of a frame that announces its size is refused through the
/// root, with both lengths, before anything is written.
#[test]
fn breaking_a_buffer_too_short_is_refused_through_the_root_with_both_lengths() {
    const UNTOUCHED_BYTE: u8 = 0xA5;
    let content = b"one byte too many ".repeat(500);
    let options = EncoderOptions::new(CompressionLevel::new(3).unwrap());
    let frame = compress(&content, &options);
    let limits = DecompressionParameters::default().limits();
    let mut buffer = vec![UNTOUCHED_BYTE; content.len() - 1];
    let refusal = decompress_to_buffer(&frame, &limits, None, &mut buffer);
    let expected = DecodeError::DestinationTooSmall {
        capacity_bytes: content.len() - 1,
        needed_bytes: u64::try_from(content.len()).unwrap(),
    };
    assert_eq!(refusal, Err(expected));
    assert!(buffer.iter().all(|byte| *byte == UNTOUCHED_BYTE));
}

/// The root's items are the modules' items, not copies: a value of one is a value of the
/// other.
#[test]
fn neutral_the_root_and_the_modules_name_the_same_items() {
    let from_root: Dictionary = Dictionary::raw_content(b"the same items");
    let from_module: ModuleDictionary = from_root.clone();
    assert_eq!(from_module, from_root);
    let parameters = CompressionParameters::from(EncoderOptions::default());
    let content = vec![7_u8; 10_000];
    let mut frame = Vec::new();
    Compressor::with_parameters(&parameters).compress_into(&content, &mut frame);
    assert_eq!(frame, compress_with_parameters(&content, &parameters));
}

#[test]
fn inverse_the_stable_stream_adapters_round_trip() {
    let content = b"streamed through the stable surface ".repeat(5_000);
    let mut parameters = CompressionParameters::new(CompressionLevel::new(1).unwrap());
    parameters
        .set(CompressionParameter::Checksum(ChecksumOption::Included))
        .unwrap();
    let mut encoder = write::Encoder::with_parameters(Vec::new(), &parameters);
    encoder.write_all(&content).unwrap();
    let frame = encoder.finish().unwrap();
    let mut decoded = Vec::new();
    read::Decoder::new(frame.as_slice())
        .read_to_end(&mut decoded)
        .unwrap();
    assert_eq!(decoded, content);
}

#[test]
fn derived_the_public_modules_are_the_ones_listed() {
    assert_eq!(public_modules(), PUBLIC_MODULES);
}
