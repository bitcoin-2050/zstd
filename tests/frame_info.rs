// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Frame information read without decoding, and skippable frames written and read
//! (`frame_info`): the reference's `ZSTD_getFrameHeader`, `ZSTD_getFrameContentSize`,
//! `ZSTD_findFrameCompressedSize`, `ZSTD_findDecompressedSize`, `ZSTD_writeSkippableFrame`,
//! `ZSTD_readSkippableFrame` and `ZSTD_compressBound`.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

mod support;

use bitcoin2050_zstd::error::Section;
use bitcoin2050_zstd::frame_info::{
    ContentSize, FrameHead, FrameInfoError, SkippableVariant, SkippableVariantOutOfRange,
    compress_bound, decompressed_size, frame_compressed_size, frame_content_size, frame_head,
    is_skippable_frame, read_skippable_frame, write_skippable_frame,
};
use bitcoin2050_zstd::parameters::DecompressionParameters;
use bitcoin2050_zstd::{
    ChecksumOption, CompressionLevel, DecodeError, EncoderOptions, compress, decompress,
};
use support::inputs::SeededBytes;
use support::vectors::{manifest, read_vector};

/// The first variant and the first skippable magic number (RFC 8878, 3.1.2).
const SKIPPABLE_MAGIC_NUMBER_BASE: u32 = 0x184D_2A50;
/// A frame's magic number (RFC 8878, 3.1.1).
const FRAME_MAGIC_NUMBER: u32 = 0xFD2F_B528;

fn options(level: u8, checksum: ChecksumOption) -> EncoderOptions {
    EncoderOptions::new(CompressionLevel::new(i32::from(level)).unwrap()).with_checksum(checksum)
}

fn variant(value: u8) -> SkippableVariant {
    SkippableVariant::new(value).unwrap()
}

fn seeded_random(seed: u64, byte_count: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(byte_count);
    SeededBytes::new(seed).fill(&mut bytes, byte_count);
    bytes
}

/// Bytes whose kind changes every few kilobytes: text, random, runs, so that the block
/// splitter cuts blocks as often as it can.
fn changing_content(byte_count: usize) -> Vec<u8> {
    let mut content = Vec::with_capacity(byte_count);
    let mut generator = SeededBytes::new(7);
    let mut part = 0_u64;
    while content.len() < byte_count {
        match part % 3 {
            0 => content.extend(b"frame window block match ".repeat(200)),
            1 => generator.fill(&mut content, 8_192),
            _ => content.resize(content.len() + 9_000, u8::try_from(part % 256).unwrap()),
        }
        part += 1;
    }
    content.truncate(byte_count);
    content
}

#[test]
fn passing_every_reference_vector_gives_its_sizes_without_being_decoded() {
    for entry in manifest() {
        let frames = read_vector(&entry.vector);
        let mut walked_bytes = 0;
        while walked_bytes < frames.len() {
            walked_bytes += frame_compressed_size(&frames[walked_bytes..]).unwrap();
        }
        assert_eq!(walked_bytes, frames.len(), "{}", entry.vector);
        match decompressed_size(&frames).unwrap() {
            ContentSize::Known(content_bytes) => {
                assert_eq!(content_bytes, u64::try_from(entry.original.len()).unwrap());
            }
            ContentSize::Unknown => {
                // Only `zstd` reading its standard input leaves the size out.
                let reads_standard_input = entry.command.contains('<');
                assert!(reads_standard_input, "{}: {}", entry.vector, entry.command);
            }
        }
    }
}

#[test]
fn passing_the_head_of_our_frame_is_its_header() {
    let content = seeded_random(1, 300_000);
    let frame = compress(&content, &options(3, ChecksumOption::Included));
    let FrameHead::Zstandard(header) = frame_head(&frame).unwrap() else {
        panic!("a Zstandard frame");
    };
    assert_eq!(header.content_size, Some(300_000));
    assert!(header.has_checksum);
    assert_eq!(frame_content_size(&frame), Ok(ContentSize::Known(300_000)));
    assert_eq!(frame_compressed_size(&frame), Ok(frame.len()));
}

/// Every cut of a frame is refused by the walk exactly as the decoder refuses it.
#[test]
fn breaking_every_cut_of_a_frame_is_refused_as_the_decoder_refuses_it() {
    let limits = DecompressionParameters::default().limits();
    for vector in [
        "text-150k.l3.zst",
        "skippable.zst",
        "runs-300k.l19.zst",
        "one-byte.l1.zst",
    ] {
        let frame = read_vector(vector);
        let first_frame_bytes = frame_compressed_size(&frame).unwrap();
        for cut_bytes in 0..first_frame_bytes {
            let cut = &frame[..cut_bytes];
            let walked = frame_compressed_size(cut).unwrap_err();
            let decoded = decompress(cut, &limits, None).unwrap_err();
            let expected = if cut_bytes == 0 {
                DecodeError::Truncated {
                    section: Section::MagicNumber,
                    needed_bytes: 4,
                    available_bytes: 0,
                }
            } else {
                decoded
            };
            assert_eq!(walked, expected, "{vector} cut at {cut_bytes}");
        }
    }
}

#[test]
fn breaking_reserved_and_unknown_structures_are_refused_with_their_values() {
    let mut frame = compress(b"some content", &options(1, ChecksumOption::Omitted));
    let block_header_position = frame.len() - 3 - 12;
    frame[block_header_position] |= 0b110;
    assert_eq!(
        frame_compressed_size(&frame),
        Err(DecodeError::ReservedBlockType)
    );
    let unknown = 0x1234_5678_u32.to_le_bytes();
    assert_eq!(
        frame_head(&unknown),
        Err(DecodeError::UnknownMagicNumber {
            magic_number: 0x1234_5678
        })
    );
    assert!(!is_skippable_frame(&unknown));
    assert_eq!(
        read_skippable_frame(&frame),
        Err(FrameInfoError::NotSkippable {
            magic_number: FRAME_MAGIC_NUMBER
        })
    );
    assert_eq!(
        SkippableVariant::new(16),
        Err(SkippableVariantOutOfRange { variant: 16 })
    );
    assert_eq!(
        decompressed_size(&[]),
        Err(FrameInfoError::Frame(DecodeError::NoFrame))
    );
}

/// A frame of one block over a window of 1 KiB: the walk refuses it as the decoder does, without reading
/// what the block holds.
#[test]
fn breaking_a_block_no_decoder_takes_is_refused_by_the_walk_too() {
    let frame_of_block = |block_header: [u8; 3]| {
        let mut frame = FRAME_MAGIC_NUMBER.to_le_bytes().to_vec();
        let (no_content_size, one_kib_window) = (0, 0);
        frame.extend([no_content_size, one_kib_window]);
        frame.extend(block_header);
        frame.resize(frame.len() + 1_025, 0);
        frame
    };
    // The last block, raw, of 1,025 bytes; then the last block, compressed, of none.
    let too_large = frame_of_block([0b0000_1001, 0b0010_0000, 0]);
    let empty = frame_of_block([0b0000_0101, 0, 0]);
    let cases = [
        (
            too_large,
            DecodeError::BlockTooLarge {
                block_size_bytes: 1_025,
                block_maximum_bytes: 1_024,
            },
        ),
        (empty, DecodeError::EmptyCompressedBlock),
    ];
    let limits = DecompressionParameters::default().limits();
    for (frame, refusal) in cases {
        assert_eq!(decompress(&frame, &limits, None), Err(refusal));
        assert_eq!(frame_compressed_size(&frame), Err(refusal));
    }
}

#[test]
fn breaking_content_sizes_past_64_bits_are_refused_as_an_overflow() {
    // Two frame headers announcing 2^63 bytes each, with one empty raw block each: their
    // sizes are read without decoding them.
    let mut frame = FRAME_MAGIC_NUMBER.to_le_bytes().to_vec();
    let eight_byte_content_size_descriptor = 0b1100_0000;
    let one_kib_window = 0;
    frame.extend([eight_byte_content_size_descriptor, one_kib_window]);
    frame.extend((1_u64 << 63).to_le_bytes());
    frame.extend([0b001, 0, 0]);
    let mut two_frames = frame.clone();
    two_frames.extend_from_slice(&frame);
    assert_eq!(decompressed_size(&frame), Ok(ContentSize::Known(1 << 63)));
    assert_eq!(
        decompressed_size(&two_frames),
        Err(FrameInfoError::TotalOverflow { frames_counted: 1 })
    );
}

#[test]
fn neutral_skippable_frames_and_the_checksum_change_no_size() {
    let content = seeded_random(2, 50_000);
    let with_checksum = compress(&content, &options(3, ChecksumOption::Included));
    let without_checksum = compress(&content, &options(3, ChecksumOption::Omitted));
    assert_eq!(
        frame_content_size(&with_checksum),
        frame_content_size(&without_checksum)
    );
    let mut surrounded = write_skippable_frame(variant(0), b"before").unwrap();
    surrounded.extend_from_slice(&with_checksum);
    surrounded.extend(write_skippable_frame(variant(15), &seeded_random(3, 70_000)).unwrap());
    assert_eq!(
        decompressed_size(&surrounded),
        Ok(ContentSize::Known(50_000))
    );
    assert_eq!(frame_content_size(&surrounded), Ok(ContentSize::Known(0)));
}

#[test]
fn inverse_a_skippable_frame_written_is_read_back_and_skipped_by_the_decoder() {
    for (value, user_data) in [(0, &b""[..]), (7, &b"metadata"[..]), (15, &[0xFF; 300][..])] {
        let frame = write_skippable_frame(variant(value), user_data).unwrap();
        assert!(is_skippable_frame(&frame));
        let read = read_skippable_frame(&frame).unwrap();
        assert_eq!(read.variant, variant(value));
        assert_eq!(read.user_data, user_data);
        assert_eq!(
            u32::from_le_bytes(frame[..4].try_into().unwrap()),
            SKIPPABLE_MAGIC_NUMBER_BASE + u32::from(value)
        );
        assert_eq!(frame_compressed_size(&frame), Ok(8 + user_data.len()));
        let limits = DecompressionParameters::default().limits();
        assert_eq!(decompress(&frame, &limits, None), Ok(Vec::new()));
    }
}

/// The bound holds for our encoder at every level, on the inputs that cost it the most
/// (random bytes, written raw; content that changes every few kilobytes, cut into the
/// most blocks), at the sizes around a block and a splitter chunk.
#[test]
fn derived_our_frames_never_pass_the_compress_bound() {
    let sizes = [
        0, 1, 255, 8_191, 8_192, 8_193, 131_071, 131_072, 131_073, 400_000,
    ];
    let largest = sizes[sizes.len() - 1];
    let random = seeded_random(4, largest);
    let changing = changing_content(largest);
    for level in 1..=19 {
        for size in sizes {
            for content in [&random[..size], &changing[..size]] {
                let frame = compress(content, &options(level, ChecksumOption::Included));
                assert!(
                    frame.len() <= compress_bound(size),
                    "level {level}, {size} bytes: {} above {}",
                    frame.len(),
                    compress_bound(size)
                );
            }
        }
    }
    for size in [0, 1, 1_000, 1 << 20] {
        assert!(compress_bound(size + 1) >= compress_bound(size));
    }
}
