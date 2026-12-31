// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! A frame made without choosing anything ends with a checksum, so that a damage never passes
//! for the content. Left out, a damage may go unseen, and the README says so.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]

mod support;

use std::io::{Read, Write};

use bitcoin2050_zstd::parameters::{CompressionParameters, compress_with_parameters};
use bitcoin2050_zstd::stream::{copy_encode, encode_all, raw, read, write};
use bitcoin2050_zstd::{
    ChecksumOption, CompressionLevel, DecodeError, DecoderLimits, Dictionary, EncoderDictionary,
    EncoderOptions, compress, compress_to_buffer, compress_with_dictionary, decompress,
};
use support::headers::header_of;

const LEVEL: CompressionLevel = CompressionLevel::DEFAULT;
const BITS_PER_BYTE: u32 = 8;
const CHECKSUM_BYTES: usize = 4;
const MAGIC_NUMBER_BYTES: usize = 4;
const OUTPUT_LIMIT_BYTES: u64 = 1 << 20;

/// Lines of a log: a frame with matches and literals, of about 1 KiB.
fn log_lines() -> Vec<u8> {
    let mut lines = Vec::new();
    for line_number in 0..150_u32 {
        let checksum = line_number.wrapping_mul(2_654_435_761);
        writeln!(
            lines,
            "line {line_number} of the log: block {checksum:08x} accepted"
        )
        .unwrap();
    }
    lines
}

fn limits() -> DecoderLimits {
    DecoderLimits::for_output(OUTPUT_LIMIT_BYTES)
}

/// What came of decompressing a frame with one bit changed.
#[derive(Debug, Default)]
struct Damages {
    refused: usize,
    /// Frames that still gave the content compressed.
    harmless: usize,
    /// Frames that gave another content, without an error.
    unseen: usize,
}

/// Changes each bit of `frame` in turn, and decompresses it.
fn damages_of(frame: &[u8], content: &[u8]) -> Damages {
    let mut damages = Damages::default();
    let mut changed_frame = frame.to_vec();
    for position in 0..frame.len() {
        for bit in 0..BITS_PER_BYTE {
            changed_frame[position] ^= 1 << bit;
            match decompress(&changed_frame, &limits(), None) {
                Err(_) => damages.refused += 1,
                Ok(output) if output == content => damages.harmless += 1,
                Ok(_) => damages.unseen += 1,
            }
            changed_frame[position] ^= 1 << bit;
        }
    }
    damages
}

fn read_encoder_frame(content: &[u8]) -> Vec<u8> {
    let mut frame = Vec::new();
    read::Encoder::new(content, LEVEL)
        .read_to_end(&mut frame)
        .unwrap();
    frame
}

fn write_encoder_frame(content: &[u8]) -> Vec<u8> {
    let mut encoder = write::Encoder::new(Vec::new(), LEVEL);
    encoder.write_all(content).unwrap();
    encoder.finish().unwrap()
}

fn raw_encoder_frame(content: &[u8]) -> Vec<u8> {
    let mut frame = vec![0; content.len() + 1_024];
    let mut encoder = raw::Encoder::new(LEVEL);
    let status = encoder.run(content, &mut frame).unwrap();
    assert_eq!(status.bytes_read, content.len());
    let end = encoder.finish(&mut frame[status.bytes_written..]).unwrap();
    frame.truncate(status.bytes_written + end.bytes_written);
    frame
}

fn buffer_frame(content: &[u8]) -> Vec<u8> {
    let mut frame = vec![0; content.len() + 1_024];
    let written = compress_to_buffer(content, &EncoderOptions::default(), &mut frame).unwrap();
    frame.truncate(written);
    frame
}

fn copied_frame(content: &[u8]) -> Vec<u8> {
    let mut frame = Vec::new();
    copy_encode(content, &mut frame, LEVEL).unwrap();
    frame
}

#[test]
fn passing_every_way_to_compress_writes_a_checksum_unless_told() {
    let content = log_lines();
    let dictionary = EncoderDictionary::new(&Dictionary::raw_content(&content[..500]));
    let options = EncoderOptions::default();
    let frames = [
        ("compress", compress(&content, &options)),
        (
            "compress at a level",
            compress(&content, &EncoderOptions::new(LEVEL)),
        ),
        ("compress_to_buffer", buffer_frame(&content)),
        (
            "compress_with_dictionary",
            compress_with_dictionary(&content, &options, &dictionary),
        ),
        (
            "compress_with_parameters",
            compress_with_parameters(&content, &CompressionParameters::new(LEVEL)),
        ),
        (
            "the parameters for Bitcoin blocks",
            compress_with_parameters(&content, &CompressionParameters::for_bitcoin_blocks()),
        ),
        ("encode_all", encode_all(content.as_slice(), LEVEL).unwrap()),
        ("copy_encode", copied_frame(&content)),
        ("read::Encoder", read_encoder_frame(&content)),
        ("write::Encoder", write_encoder_frame(&content)),
        ("raw::Encoder", raw_encoder_frame(&content)),
    ];
    for (name, frame) in frames {
        assert!(header_of(&frame).has_checksum, "{name}");
    }
}

/// Whatever bit is changed, the frame is refused or gives the content compressed, never another
/// one. A few bits have no effect: the format ignores one of the header, a larger window changes
/// nothing, and another distance may lead to the same bytes.
#[test]
fn breaking_one_bit_changed_anywhere_never_gives_another_content() {
    let content = log_lines();
    let frame = compress(&content, &EncoderOptions::default());

    let damages = damages_of(&frame, &content);

    assert_eq!(damages.unseen, 0, "{damages:?}");
    assert!(damages.refused > 100 * damages.harmless, "{damages:?}");
}

/// Left out on purpose, the checksum is the only difference: the flag and the last 4 bytes.
#[test]
fn neutral_the_checksum_left_out_changes_nothing_else() {
    let content = log_lines();
    let options = EncoderOptions::default();
    let mut frame = compress(&content, &options);
    let without = compress(&content, &options.with_checksum(ChecksumOption::Omitted));

    assert!(!header_of(&without).has_checksum);
    frame.truncate(frame.len() - CHECKSUM_BYTES);
    let differing_positions: Vec<usize> = (0..without.len())
        .filter(|position| frame[*position] != without[*position])
        .collect();
    assert_eq!(frame.len(), without.len());
    assert_eq!(differing_positions, [MAGIC_NUMBER_BYTES]);
}

/// The C library checks the checksum we write, and refuses the content that does not match it.
#[test]
fn inverse_the_c_library_checks_the_checksum_written_by_default() {
    let content = log_lines();
    let mut frame = encode_all(content.as_slice(), LEVEL).unwrap();
    assert_eq!(zstd::stream::decode_all(frame.as_slice()).unwrap(), content);

    let last_position = frame.len() - 1;
    frame[last_position] ^= 1;

    let refusal = zstd::stream::decode_all(frame.as_slice()).unwrap_err();
    assert!(refusal.to_string().contains("checksum"), "{refusal}");
    assert!(matches!(
        decompress(&frame, &limits(), None),
        Err(DecodeError::ChecksumMismatch { .. })
    ));
}

/// Why the checksum is there by default, and why the README warns of the frames without one.
#[test]
fn derived_without_the_checksum_some_damages_go_unseen() {
    let content = log_lines();
    let options = EncoderOptions::default().with_checksum(ChecksumOption::Omitted);

    let damages = damages_of(&compress(&content, &options), &content);

    assert!(damages.unseen > 0, "{damages:?}");
    let readme = include_str!("../README.md");
    assert!(readme.contains("may open without an error"));
}
