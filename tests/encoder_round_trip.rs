// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Our encoder: every frame it writes decodes to its input, at every level; the frames follow
//! the compatibility rules of `zstd@5a241e6 doc/decompressor_errata.md`.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

mod support;

use std::io::Write;

use bitcoin2050_zstd::frame_info::FRAME_MAGIC_NUMBER;
use bitcoin2050_zstd::stream::{decode_all, write};
use bitcoin2050_zstd::{
    ChecksumOption, CompressionLevel, DecoderLimits, EncoderOptions, LARGEST_LEVEL,
    LevelOutOfRange, REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, compress, decompress,
};
use support::inputs::{INPUT_NAMES, SeededBytes, input_named};

const TEST_OUTPUT_LIMIT_BYTES: u64 = 1 << 24;
const RLE_BLOCK_TYPE: u8 = 1;
const COMPRESSED_BLOCK_TYPE: u8 = 2;

fn options(level: i32, checksum: ChecksumOption) -> EncoderOptions {
    EncoderOptions::new(CompressionLevel::new(level).unwrap()).with_checksum(checksum)
}

fn round_trip(input: &[u8], level: i32) -> Vec<u8> {
    let frame = compress(input, &options(level, ChecksumOption::Included));
    let limits = DecoderLimits::new(
        REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES,
        TEST_OUTPUT_LIMIT_BYTES,
    );
    decompress(&frame, &limits, None).unwrap()
}

/// A block of a frame: type, size field, content size in the frame.
struct BlockInfo {
    block_type: u8,
    content_bytes: usize,
    regenerated_or_size: usize,
    second_to_last_content_byte: Option<u8>,
    last_content_byte: Option<u8>,
}

/// Walks the blocks of one of our frames (header layout of `encode::write_frame_header`).
fn blocks_of(frame: &[u8]) -> Vec<BlockInfo> {
    assert_eq!(
        u32::from_le_bytes(frame[..4].try_into().unwrap()),
        FRAME_MAGIC_NUMBER
    );
    let descriptor = frame[4];
    let is_single_segment = descriptor & (1 << 5) != 0;
    let content_size_bytes = match descriptor >> 6 {
        0 => usize::from(is_single_segment),
        1 => 2,
        2 => 4,
        _ => 8,
    };
    let mut position = 5 + usize::from(!is_single_segment) + content_size_bytes;
    let mut blocks = Vec::new();
    loop {
        let header =
            u32::from_le_bytes([frame[position], frame[position + 1], frame[position + 2], 0]);
        let block_type = u8::try_from((header >> 1) & 3).unwrap();
        let size = (header >> 3) as usize;
        let content_bytes = if block_type == RLE_BLOCK_TYPE {
            1
        } else {
            size
        };
        let content = &frame[position + 3..position + 3 + content_bytes];
        blocks.push(BlockInfo {
            block_type,
            content_bytes,
            regenerated_or_size: size,
            second_to_last_content_byte: content.len().checked_sub(2).map(|index| content[index]),
            last_content_byte: content.last().copied(),
        });
        position += 3 + content_bytes;
        if header & 1 != 0 {
            return blocks;
        }
    }
}

#[test]
fn passing_every_seeded_input_round_trips_at_every_level() {
    for level in 1..=LARGEST_LEVEL {
        for name in INPUT_NAMES {
            let input = input_named(name).unwrap();
            assert!(
                round_trip(&input, level) == input,
                "{name} at level {level}"
            );
        }
    }
}

#[test]
fn passing_random_inputs_of_every_size_round_trip() {
    let mut generator = SeededBytes::new(24);
    for size in [
        0, 1, 2, 3, 7, 8, 9, 31, 32, 33, 255, 256, 257, 1023, 4096, 65_535, 131_071, 131_072,
        131_073, 300_001,
    ] {
        let mut input = Vec::new();
        // Half random, half repeated, so that every block type and match kind appears.
        generator.fill(&mut input, size / 2);
        let repeated: Vec<u8> = input
            .iter()
            .copied()
            .cycle()
            .take(size - size / 2)
            .collect();
        input.extend(repeated);
        for level in [1, 3, 9, 16, 19] {
            assert!(
                round_trip(&input, level) == input,
                "size {size} at level {level}"
            );
        }
    }
}

/// The levels just outside the reference's range, -131072 to 22, are refused.
#[test]
fn breaking_levels_outside_the_references_range_are_refused() {
    assert_eq!(
        CompressionLevel::new(23),
        Err(LevelOutOfRange { level: 23 })
    );
    assert_eq!(
        CompressionLevel::new(-131_073),
        Err(LevelOutOfRange { level: -131_073 })
    );
    assert_eq!(
        CompressionLevel::new(i32::MAX),
        Err(LevelOutOfRange { level: i32::MAX })
    );
}

#[test]
fn neutral_the_checksum_option_changes_only_the_flag_and_the_last_four_bytes() {
    let input = input_named("text-150k").unwrap();
    let with_checksum = compress(&input, &options(3, ChecksumOption::Included));
    let without_checksum = compress(&input, &options(3, ChecksumOption::Omitted));
    assert_eq!(with_checksum.len(), without_checksum.len() + 4);
    assert_eq!(with_checksum[4] & !(1 << 2), without_checksum[4]);
    assert_eq!(
        with_checksum[5..with_checksum.len() - 4],
        without_checksum[5..]
    );
}

#[test]
fn inverse_compressing_the_decoded_output_again_gives_the_same_frame() {
    for name in ["records-40k", "mixed-80k", "runs-300k"] {
        let input = input_named(name).unwrap();
        for level in [1, 3, 19] {
            let frame = compress(&input, &options(level, ChecksumOption::Included));
            let limits = DecoderLimits::new(
                REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES,
                TEST_OUTPUT_LIMIT_BYTES,
            );
            let decoded = decompress(&frame, &limits, None).unwrap();
            let frame_again = compress(&decoded, &options(level, ChecksumOption::Included));
            assert!(frame == frame_again, "{name} at level {level}");
        }
    }
}

#[test]
fn derived_frames_follow_the_errata_rules_for_old_decoders() {
    for name in INPUT_NAMES {
        let input = input_named(name).unwrap();
        for level in [1, 3, 19] {
            let blocks = blocks_of(&compress(&input, &options(level, ChecksumOption::Omitted)));
            if blocks.len() > 1 {
                assert_ne!(
                    blocks[0].block_type, RLE_BLOCK_TYPE,
                    "{name}: first block RLE"
                );
            }
            for block in &blocks {
                if block.block_type != COMPRESSED_BLOCK_TYPE {
                    continue;
                }
                assert!(block.content_bytes > 0, "{name}: empty compressed block");
                assert!(
                    block.content_bytes < 131_072,
                    "{name}: compressed block of 128 KiB"
                );
                assert_eq!(block.regenerated_or_size, block.content_bytes);
                // A compressed block ends with a non-zero byte: a stream's end mark, or
                // a sequence count of zero on one byte, after which it must be the last
                // byte; never the two-byte form of zero (`0x80 0x00`).
                let ends_with_zero_count = block.last_content_byte == Some(0);
                if ends_with_zero_count {
                    assert_ne!(
                        block.second_to_last_content_byte,
                        Some(0x80),
                        "{name}: two-byte zero count"
                    );
                }
            }
        }
    }
}

#[test]
fn derived_the_frame_announces_its_content_size_as_a_single_segment() {
    let input = input_named("text-1k").unwrap();
    let frame = compress(&input, &options(3, ChecksumOption::Omitted));
    let descriptor = frame[4];
    assert_eq!(descriptor & (1 << 5), 1 << 5, "single segment");
    // 1 000 bytes: the 2-byte field, which stores the size minus 256.
    assert_eq!(descriptor >> 6, 1);
    assert_eq!(u16::from_le_bytes([frame[5], frame[6]]), 1_000 - 256);
}

#[test]
fn derived_higher_levels_never_lose_ground_on_repetitive_text() {
    let input = input_named("text-150k").unwrap();
    let size_at = |level: i32| compress(&input, &options(level, ChecksumOption::Omitted)).len();
    assert!(size_at(19) <= size_at(9), "level 19 above level 9");
    assert!(size_at(9) <= size_at(3), "level 9 above level 3");
    assert!(size_at(3) <= size_at(1), "level 3 above level 1");
}

/// Four bytes repeat the offset before the last, and the rest of the block is noise: at a negative level it is no smaller,
/// and goes as it is. The decoder has then followed no offset, and the next block repeats the last one.
#[test]
fn inverse_a_block_of_noise_at_a_negative_level_leaves_the_offsets_as_they_were() {
    let noise = |seed: u64, byte_count: usize| {
        let mut bytes = Vec::new();
        SeededBytes::new(seed).fill(&mut bytes, byte_count);
        bytes
    };
    for level in [-1, -3, -7] {
        let mut content = noise(1, 2_000);
        content.extend_from_within(100..200);
        content.extend(noise(2, 7));
        content.extend_from_within(500..600);
        let (last, before_last) = (2_107 - 500, 2_000 - 100);
        let first_end = content.len();
        content.extend_from_within(first_end - before_last..first_end - before_last + 4);
        content.extend(noise(3, 5_000));
        let second_end = content.len();
        content.extend(noise(4, 10));
        let start = content.len() - last;
        content.extend_from_within(start..start + 300);

        let level = CompressionLevel::new(level).unwrap();
        let mut encoder = write::Encoder::new(Vec::new(), level);
        encoder.write_all(&content[..first_end]).unwrap();
        encoder.flush().unwrap();
        encoder.write_all(&content[first_end..second_end]).unwrap();
        encoder.flush().unwrap();
        encoder.write_all(&content[second_end..]).unwrap();
        let frame = encoder.finish().unwrap();

        let theirs = zstd::stream::decode_all(frame.as_slice());
        assert!(theirs.is_ok_and(|opened| opened == content), "{level:?}");
        assert!(decode_all(frame.as_slice()).unwrap() == content);
    }
}
