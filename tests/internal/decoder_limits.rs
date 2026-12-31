// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Memory is bounded before allocation: the window and announced sizes are checked against the
//! caller's limits, a decompression bomb is refused with a typed error, and the output never
//! holds more than the limit.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

use bitcoin2050_zstd::decode::{DecodeError, Decoder, FRAME_MAGIC_NUMBER, decompress};
use bitcoin2050_zstd::limits::{
    DecoderLimits, LimitExceeded, REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES,
};
use bitcoin2050_zstd::sequences::SequencesError;
use bitcoin2050_zstd::stream::{decode_all, refusal_of};
use bitcoin2050_zstd::window::{LARGEST_BLOCK_SIZE_BYTES, LARGEST_WINDOW_BYTES};

const ONE_MEBIBYTE: u64 = 1 << 20;
/// Exponent 7 in the window descriptor: `1 << (10 + 7)` = 128 KiB.
const WINDOW_DESCRIPTOR_128_KIB: u8 = 7 << 3;
/// The frame header descriptor whose `Frame_Content_Size` takes 8 bytes.
const CONTENT_SIZE_ON_EIGHT_BYTES: u8 = 3 << 6;
const RLE_BLOCK_TYPE: u32 = 1;
const RAW_BLOCK_TYPE: u32 = 0;
const COMPRESSED_BLOCK_TYPE: u32 = 2;

fn block_header(block_type: u32, block_size: usize, is_last: bool) -> [u8; 3] {
    let value = (u32::try_from(block_size).unwrap() << 3) | (block_type << 1) | u32::from(is_last);
    let [low, middle, high, _] = value.to_le_bytes();
    [low, middle, high]
}

/// A frame of `block_count` RLE blocks of 128 KiB each: 4 bytes per 128 KiB of output.
fn run_length_bomb(block_count: usize) -> Vec<u8> {
    let mut frame = FRAME_MAGIC_NUMBER.to_le_bytes().to_vec();
    frame.push(0x00);
    frame.push(WINDOW_DESCRIPTOR_128_KIB);
    for block_index in 0..block_count {
        let is_last = block_index + 1 == block_count;
        frame.extend(block_header(RLE_BLOCK_TYPE, 131_072, is_last));
        frame.push(0xAA);
    }
    frame
}

#[test]
fn passing_a_frame_within_its_limits_decodes() {
    let frame = run_length_bomb(3);
    let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, ONE_MEBIBYTE);
    let output = decompress(&frame, &limits, None).unwrap();
    assert_eq!(output, vec![0xAA; 3 * 131_072]);
}

#[test]
fn breaking_a_run_length_bomb_is_refused_at_the_output_limit() {
    let frame = run_length_bomb(100);
    assert!(
        frame.len() < 500,
        "{} input bytes ask for 12.5 MiB",
        frame.len()
    );
    let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, ONE_MEBIBYTE);
    assert_eq!(
        decompress(&frame, &limits, None),
        Err(DecodeError::Limit(LimitExceeded::Output {
            requested_bytes: ONE_MEBIBYTE + LARGEST_BLOCK_SIZE_BYTES,
            limit_bytes: ONE_MEBIBYTE
        }))
    );
}

#[test]
fn breaking_an_announced_content_size_above_the_limit_is_refused_before_any_block() {
    let mut frame = FRAME_MAGIC_NUMBER.to_le_bytes().to_vec();
    // Content size on 8 bytes, with a window descriptor.
    frame.push(0b1100_0000);
    frame.push(WINDOW_DESCRIPTOR_128_KIB);
    frame.extend((1_u64 << 40).to_le_bytes());
    let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, ONE_MEBIBYTE);
    assert_eq!(
        decompress(&frame, &limits, None),
        Err(DecodeError::Limit(LimitExceeded::Output {
            requested_bytes: 1 << 40,
            limit_bytes: ONE_MEBIBYTE
        }))
    );
}

/// A frame that announces `announced_bytes`, then holds the last block given, of `block_type`.
fn frame_announcing(announced_bytes: u64, block_type: u32, block_size: usize) -> Vec<u8> {
    let mut frame = FRAME_MAGIC_NUMBER.to_le_bytes().to_vec();
    frame.push(CONTENT_SIZE_ON_EIGHT_BYTES);
    frame.push(WINDOW_DESCRIPTOR_128_KIB);
    frame.extend_from_slice(&announced_bytes.to_le_bytes());
    frame.extend_from_slice(&block_header(block_type, block_size, true));
    frame.push(0x5A);
    frame
}

/// Sizes that no machine holds: an exbibyte, and the largest the format does not reserve.
const SIZES_NO_MACHINE_HOLDS: [u64; 2] = [1 << 60, u64::MAX - 2];

/// Without a limit on the output, the size a stranger announces is no reason to reserve it: a
/// failed reservation ends the program.
#[test]
fn breaking_an_announced_size_no_machine_holds_is_refused_without_reserving_it() {
    let without_output_limit = DecoderLimits::for_output(u64::MAX);
    for announced_bytes in SIZES_NO_MACHINE_HOLDS {
        let frame = frame_announcing(announced_bytes, RAW_BLOCK_TYPE, 1);
        assert_eq!(
            decompress(&frame, &without_output_limit, None),
            Err(DecodeError::ContentSizeMismatch {
                announced_bytes,
                regenerated_bytes: 1,
            })
        );
    }
}

#[test]
fn inverse_the_streaming_reader_refuses_the_same_sizes_with_the_same_error() {
    for announced_bytes in SIZES_NO_MACHINE_HOLDS {
        let frame = frame_announcing(announced_bytes, RAW_BLOCK_TYPE, 1);
        let error = decode_all(frame.as_slice()).unwrap_err();
        assert_eq!(
            refusal_of(&error),
            Some(&DecodeError::ContentSizeMismatch {
                announced_bytes,
                regenerated_bytes: 1,
            })
        );
    }
}

/// What is reserved follows the bytes received, not the size announced.
#[test]
fn derived_the_room_reserved_follows_the_bytes_received() {
    let one_tebibyte = 1 << 40;
    let frame = frame_announcing(one_tebibyte, RAW_BLOCK_TYPE, 1);
    let bytes_of_the_smallest_filled_block = 4;
    let largest_block_count = frame.len() / bytes_of_the_smallest_filled_block;
    let mut output = Vec::new();

    let refusal = Decoder::new(DecoderLimits::for_output(u64::MAX)).decompress_into(
        &frame,
        None,
        &mut output,
    );

    assert_eq!(
        refusal,
        Err(DecodeError::ContentSizeMismatch {
            announced_bytes: one_tebibyte,
            regenerated_bytes: 1,
        })
    );
    let reserved_bytes = u64::try_from(output.capacity()).unwrap();
    let largest_room_bytes = u64::try_from(largest_block_count).unwrap() * LARGEST_BLOCK_SIZE_BYTES;
    assert!(
        reserved_bytes <= largest_room_bytes,
        "{reserved_bytes} bytes reserved"
    );
}

/// Four bytes may give 128 KiB, and no more: a frame that does so has its whole room at once.
#[test]
fn neutral_the_block_that_gives_the_most_for_its_bytes_has_its_room_at_once() {
    let without_output_limit = DecoderLimits::for_output(u64::MAX);
    let block_size = usize::try_from(LARGEST_BLOCK_SIZE_BYTES).unwrap();
    let frame = frame_announcing(LARGEST_BLOCK_SIZE_BYTES, RLE_BLOCK_TYPE, block_size);

    let output = decompress(&frame, &without_output_limit, None).unwrap();

    assert_eq!(output, vec![0x5A; block_size]);
    assert_eq!(output.capacity(), block_size);
}

#[test]
fn breaking_the_largest_window_is_refused_before_any_block() {
    let mut frame = FRAME_MAGIC_NUMBER.to_le_bytes().to_vec();
    frame.extend([0x00, 0xFF]);
    let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, ONE_MEBIBYTE);
    assert_eq!(
        decompress(&frame, &limits, None),
        Err(DecodeError::Limit(LimitExceeded::Window {
            window_size_bytes: LARGEST_WINDOW_BYTES,
            limit_bytes: REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES
        }))
    );
}

#[test]
fn breaking_a_sequence_count_no_block_can_hold_is_refused_before_allocation() {
    let mut frame = FRAME_MAGIC_NUMBER.to_le_bytes().to_vec();
    frame.extend([0x00, WINDOW_DESCRIPTOR_128_KIB]);
    // Raw literals of size 0, then 0xFFFF + 0x7F00 = 98 047 sequences.
    let content = [0x00, 0xFF, 0xFF, 0xFF];
    frame.extend(block_header(COMPRESSED_BLOCK_TYPE, content.len(), true));
    frame.extend(content);
    let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, ONE_MEBIBYTE);
    assert_eq!(
        decompress(&frame, &limits, None),
        Err(DecodeError::Sequences(SequencesError::TooManySequences {
            sequence_count: 98_047,
            largest: 43_690
        }))
    );
}

#[test]
fn neutral_the_same_bomb_decodes_fully_under_a_limit_that_holds_it() {
    let frame = run_length_bomb(100);
    let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, 100 * 131_072);
    let output = decompress(&frame, &limits, None).unwrap();
    assert_eq!(output.len(), 100 * 131_072);
}

#[test]
fn inverse_a_frame_announcing_its_size_reserves_exactly_that_size() {
    let content = b"exactly announced";
    let mut frame = FRAME_MAGIC_NUMBER.to_le_bytes().to_vec();
    // Single segment, content size on 1 byte.
    frame.push(0b0010_0000);
    frame.push(u8::try_from(content.len()).unwrap());
    frame.extend(block_header(RAW_BLOCK_TYPE, content.len(), true));
    frame.extend(content);
    let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, ONE_MEBIBYTE);
    let output = decompress(&frame, &limits, None).unwrap();
    assert_eq!(output, content);
    assert_eq!(output.capacity(), content.len());
}

#[test]
fn derived_the_output_never_holds_more_than_the_limit() {
    for block_count in [1, 7, 8, 13, 40] {
        let frame = run_length_bomb(block_count);
        let exact_limit = u64::try_from(block_count * 131_072).unwrap();
        for limit in [exact_limit, exact_limit + 1, exact_limit + 100_000] {
            let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, limit);
            let output = decompress(&frame, &limits, None).unwrap();
            let capacity = u64::try_from(output.capacity()).unwrap();
            assert!(
                capacity <= limit,
                "{block_count} blocks: capacity {capacity} above limit {limit}"
            );
        }
    }
}

/// A frame with a 1 KiB window (block maximum 1 024, so at most 341 sequences) and one
/// compressed block holding `content`.
fn one_kibibyte_frame(content: &[u8]) -> Vec<u8> {
    let mut frame = FRAME_MAGIC_NUMBER.to_le_bytes().to_vec();
    frame.extend([0x00, 0x00]);
    frame.extend(block_header(COMPRESSED_BLOCK_TYPE, content.len(), true));
    frame.extend(content);
    frame
}

#[test]
fn breaking_one_sequence_more_than_a_block_holds_is_refused_and_the_maximum_is_not() {
    let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, ONE_MEBIBYTE);
    // Raw literals of size 0, then 342 sequences (two-byte count 0x81 0x56): refused.
    let too_many = one_kibibyte_frame(&[0x00, 0x81, 0x56]);
    assert_eq!(
        decompress(&too_many, &limits, None),
        Err(DecodeError::Sequences(SequencesError::TooManySequences {
            sequence_count: 342,
            largest: 341
        }))
    );
    // 341 sequences pass the bound; the section then lacks its modes byte.
    let at_maximum = one_kibibyte_frame(&[0x00, 0x81, 0x55]);
    assert_eq!(
        decompress(&at_maximum, &limits, None),
        Err(DecodeError::Sequences(SequencesError::Truncated))
    );
}

#[test]
fn breaking_bytes_after_a_sequence_count_of_zero_are_refused() {
    let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, ONE_MEBIBYTE);
    let frame = one_kibibyte_frame(&[0x00, 0x00, 0x2A]);
    assert_eq!(
        decompress(&frame, &limits, None),
        Err(DecodeError::Sequences(
            SequencesError::BytesAfterZeroSequences
        ))
    );
}

#[test]
fn derived_decoder_errors_name_their_values_in_their_message() {
    let sequences_message = SequencesError::TooManySequences {
        sequence_count: 342,
        largest: 341,
    }
    .to_string();
    assert!(sequences_message.contains("342") && sequences_message.contains("341"));
    let limit_message = DecodeError::Limit(LimitExceeded::Output {
        requested_bytes: 1_179_648,
        limit_bytes: 1_048_576,
    })
    .to_string();
    assert!(limit_message.contains("1179648") && limit_message.contains("1048576"));
    let zero_message = SequencesError::BytesAfterZeroSequences.to_string();
    assert!(zero_message.contains("zero"));
}

/// Frames that each announce their size make the output grow geometrically, as blocks do,
/// instead of by the exact size of each frame: the capacity is never the bare length after many
/// small frames.
#[test]
fn derived_many_frames_announcing_their_size_grow_the_output_geometrically() {
    const FRAME_COUNT: usize = 1_000;
    let content = [0x5A_u8];
    let mut one_frame = FRAME_MAGIC_NUMBER.to_le_bytes().to_vec();
    // Single segment, content size on 1 byte.
    one_frame.push(0b0010_0000);
    one_frame.push(1);
    one_frame.extend(block_header(RAW_BLOCK_TYPE, content.len(), true));
    one_frame.extend(content);
    let frames = one_frame.repeat(FRAME_COUNT);
    let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, ONE_MEBIBYTE);

    let output = decompress(&frames, &limits, None).unwrap();

    assert_eq!(output.len(), FRAME_COUNT);
    assert!(output.capacity() > output.len(), "{}", output.capacity());
    assert!(output.capacity() < 2 * FRAME_COUNT, "{}", output.capacity());
}
