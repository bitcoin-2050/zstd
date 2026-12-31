// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! What older decoders refuse (`zstd@5a241e6 doc/decompressor_errata.md`), each rule with a content that would
//! break it: a first block of one repeated byte, a compressed block without a sequence, and a table that nearly
//! ends its block.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

mod support;

use std::io::Write;
use std::num::NonZeroUsize;

use bitcoin2050_zstd::stream::write::Encoder;
use bitcoin2050_zstd::{
    ChecksumOption, CompressionLevel, CompressionParameter, CompressionParameters, EncoderOptions,
    compress, compress_with_parameters,
};
use support::inputs::SeededBytes;

const RLE_BLOCK_TYPE: u32 = 1;
const COMPRESSED_BLOCK_TYPE: u32 = 2;

/// The type of each block and its content, the frame's header read by hand (RFC 8878, 3.1.1).
fn blocks_of(frame: &[u8]) -> Vec<(u32, &[u8])> {
    let descriptor = frame[4];
    let is_single_segment = descriptor & (1 << 5) != 0;
    let size_field_bytes = match descriptor >> 6 {
        0 => usize::from(is_single_segment),
        flag => 1 << flag,
    };
    let mut position = 5 + usize::from(!is_single_segment) + size_field_bytes;
    let mut blocks = Vec::new();
    loop {
        let [low, middle, high] = [0, 1, 2].map(|index| u32::from(frame[position + index]));
        let header = low | middle << 8 | high << 16;
        let block_type = (header >> 1) & 3;
        let size = if block_type == RLE_BLOCK_TYPE {
            1
        } else {
            (header >> 3) as usize
        };
        position += 3;
        blocks.push((block_type, &frame[position..position + size]));
        position += size;
        if header & 1 != 0 {
            return blocks;
        }
    }
}

/// Old decoders refuse a frame whose first block is one repeated byte, when others follow it.
#[test]
fn derived_a_first_block_of_one_byte_is_never_a_run_when_others_follow() {
    let mut content = vec![0; 300_000];
    content.extend_from_slice(b"and something else at the end");
    for level in [-5, 1, 2, 3, 5, 7, 9, 13, 19, 22] {
        let level = CompressionLevel::new(level).unwrap();
        let options = EncoderOptions::new(level).with_checksum(ChecksumOption::Omitted);
        let whole = compress(&content, &options);
        let mut encoder = Encoder::new(Vec::new(), level);
        encoder.write_all(&content[..500]).unwrap();
        encoder.flush().unwrap();
        encoder.write_all(&content[500..]).unwrap();
        let streamed = encoder.finish().unwrap();
        for frame in [whole, streamed] {
            let blocks = blocks_of(&frame);
            assert!(blocks.len() > 2, "{level:?}");
            assert_ne!(blocks[0].0, RLE_BLOCK_TYPE, "{level:?}");
            // The rule is for the first alone: the zeros after it are a run.
            assert_eq!(blocks[1].0, RLE_BLOCK_TYPE, "{level:?}");
        }
    }
}

/// The first block of a job is not the first of the frame: zeros that threads share are runs there too.
#[test]
fn neutral_the_first_block_of_a_job_may_be_a_run() {
    let mut parameters = CompressionParameters::new(CompressionLevel::new(1).unwrap());
    for setting in [
        CompressionParameter::Threads(NonZeroUsize::new(2)),
        CompressionParameter::Checksum(ChecksumOption::Omitted),
    ] {
        parameters.set(setting).unwrap();
    }
    // Three jobs of two mebibytes.
    let frame = compress_with_parameters(&vec![0; 6 << 20], &parameters);
    let block_types: Vec<u32> = blocks_of(&frame).iter().map(|(kind, _)| *kind).collect();
    assert_ne!(block_types[0], RLE_BLOCK_TYPE);
    assert_eq!(block_types[1..], [RLE_BLOCK_TYPE; 47]);
}

/// Old decoders refuse a count of zero sequences on two bytes. Letters drawn among twenty have a tree, and no copy.
#[test]
fn derived_a_block_without_a_sequence_ends_with_one_zero() {
    let mut draws = SeededBytes::new(1);
    let mut without_a_sequence = 0;
    for byte_count in 200..260 {
        let letters: Vec<u8> = (0..byte_count)
            .map(|_| b'a' + u8::try_from(draws.below(20)).unwrap())
            .collect();
        for level in [1, 3, 9, 19] {
            let level = CompressionLevel::new(level).unwrap();
            let options = EncoderOptions::new(level).with_checksum(ChecksumOption::Omitted);
            let frame = compress(&letters, &options);
            for (block_type, content) in blocks_of(&frame) {
                if block_type == COMPRESSED_BLOCK_TYPE && content.last() == Some(&0) {
                    without_a_sequence += 1;
                    assert_ne!(content[content.len() - 2], 0x80, "{level:?}");
                    let opened = zstd::bulk::decompress(&frame, byte_count).unwrap();
                    assert_eq!(opened, letters);
                }
            }
        }
    }
    assert!(without_a_sequence > 50, "{without_a_sequence}");
}

/// The distance back of every match below.
const PERIOD: usize = 64;

/// Appends a byte that is not the one a period before, then `length` bytes that are.
fn push_literal_and_match(content: &mut Vec<u8>, length: usize) {
    content.push(content[content.len() - PERIOD] ^ 0x55);
    for _ in 0..length {
        content.push(content[content.len() - PERIOD]);
    }
}

/// Twelve matches of three bytes and one of four, each after one literal: their lengths take a table of two bytes and a
/// stream of one, which would start three bytes before the end of the block. Decoders up to 1.3.4 refuse four at least.
#[test]
fn inverse_a_section_written_again_without_its_table_is_opened_by_the_c_library() {
    let mut random = SeededBytes::new(19);
    let mut content = Vec::new();
    random.fill(&mut content, PERIOD);
    content.extend_from_within(..);
    let first_block_bytes = content.len();
    for _ in 0..12 {
        push_literal_and_match(&mut content, 3);
    }
    push_literal_and_match(&mut content, 4);
    push_literal_and_match(&mut content, 0);
    random.fill(&mut content, 12);

    for level in 13..=22 {
        let mut parameters = CompressionParameters::new(CompressionLevel::new(level).unwrap());
        parameters
            .set(CompressionParameter::Checksum(ChecksumOption::Omitted))
            .unwrap();
        let mut encoder = Encoder::with_parameters(Vec::new(), &parameters);
        encoder.write_all(&content[..first_block_bytes]).unwrap();
        encoder.flush().unwrap();
        encoder.write_all(&content[first_block_bytes..]).unwrap();
        let frame = encoder.finish().unwrap();
        assert_eq!(
            zstd::decode_all(&frame[..]).unwrap(),
            content,
            "level {level}"
        );

        let blocks = blocks_of(&frame);
        let (_, block) = blocks
            .iter()
            .rfind(|(block_type, _)| *block_type == COMPRESSED_BLOCK_TYPE)
            .unwrap();
        // Raw literals, their length on the five high bits of one byte (RFC 8878, 3.1.1.3.1.1).
        assert_eq!(block[0] & 0b111, 0, "level {level}");
        let sequences_start = 1 + usize::from(block[0] >> 3);
        let [sequence_count, modes] = [0, 1].map(|index| block[sequences_start + index]);
        assert_eq!(sequence_count, 13, "level {level}");
        assert_ne!(
            (modes >> 2) & 0b11,
            2,
            "level {level}: a table that nearly ends its block"
        );
    }
}
