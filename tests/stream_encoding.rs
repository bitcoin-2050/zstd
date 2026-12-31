// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The streaming encoders, `write::Encoder` and `read::Encoder`: the frame of everything
//! written is the one-shot frame of it, byte for byte, whatever the sizes of the writes, in a
//! memory bounded by the window; and the compression parameters.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

mod support;

use std::io::{self, Read, Write};

use bitcoin2050_zstd::error::Section;
use bitcoin2050_zstd::frame_info::frame_compressed_size;
use bitcoin2050_zstd::parameters::{
    BITCOIN_BLOCKS_HASH_LOG, BITCOIN_BLOCKS_MIN_MATCH, CompressionParameter, CompressionParameters,
    CompressionStrategy, DecompressionParameters, LARGEST_CHAIN_LOG, LARGEST_HASH_LOG,
    LARGEST_MIN_MATCH, LARGEST_SEARCH_LOG, LARGEST_STRATEGY_VALUE, LARGEST_TARGET_LENGTH,
    LARGEST_WRITTEN_WINDOW_LOG, ParameterError, SMALLEST_CHAIN_LOG, SMALLEST_HASH_LOG,
    SMALLEST_MIN_MATCH, SMALLEST_SEARCH_LOG, SMALLEST_STRATEGY_VALUE, SMALLEST_TARGET_LENGTH,
    SMALLEST_WINDOW_LOG, compress_with_parameters,
};
use bitcoin2050_zstd::stream::{
    PledgeError, copy_encode, decode_all, encode_all, pledge_refusal_of, read, write,
};
use bitcoin2050_zstd::{
    ChecksumOption, CompressionLevel, ContentSizeOption, DecodeError, decompress,
};
use support::headers::header_of;
use support::inputs::SeededBytes;
use support::streams::{
    Flushing, LyingSource, Pieces, read_through_encoder, read_through_stream, write_through_encoder,
};

const ONE_MEBIBYTE: usize = 1 << 20;
/// The window of our levels 1 and 2 (`encode.rs`, `window_log`).
const LEVEL_ONE_WINDOW_BYTES: usize = 1 << 19;
/// Windows dropped by one slide of the writer at level 1 (`encode.rs`,
/// `FAST_SLIDE_STEP_WINDOWS`; a unit test there pins the value this file relies on).
const LEVEL_ONE_SLIDE_STEP_WINDOWS: usize = 4;
/// The largest block (RFC 8878, 3.1.1.2).
const LARGEST_BLOCK_BYTES: usize = 128 * 1024;
/// The sizes of writes every equivalence test tries: one byte, odd sizes, a block and
/// one byte, everything at once.
const WRITE_SIZES: [usize; 5] = [1, 7, 4_096, 131_073, usize::MAX];

fn level(value: i32) -> CompressionLevel {
    CompressionLevel::new(value).unwrap()
}

fn parameters(level_value: i32) -> CompressionParameters {
    let mut parameters = CompressionParameters::new(level(level_value));
    parameters
        .set(CompressionParameter::Checksum(ChecksumOption::Included))
        .unwrap();
    parameters
}

fn without_content_size(parameters: &CompressionParameters) -> CompressionParameters {
    let mut omitted = *parameters;
    omitted
        .set(CompressionParameter::ContentSize(
            ContentSizeOption::Omitted,
        ))
        .unwrap();
    omitted
}

/// Text, random bytes and runs mixed: every block kind and every strategy's paths.
fn mixed_content(seed: u64, byte_count: usize) -> Vec<u8> {
    let words: [&[u8]; 8] = [
        b"block ", b"chain ", b"zstd ", b"frame ", b"window ", b"match ", b"stream ", b"slide ",
    ];
    let mut generator = SeededBytes::new(seed);
    let mut content = Vec::with_capacity(byte_count);
    while content.len() < byte_count {
        match generator.below(10) {
            0 => generator.fill(&mut content, 3_000),
            1 => content.resize(content.len() + 2_000, generator.next_byte()),
            _ => {
                for _ in 0..400 {
                    content.extend_from_slice(words[generator.below_usize(words.len())]);
                }
            }
        }
    }
    content.truncate(byte_count);
    content
}

fn decoded(frame: &[u8]) -> Vec<u8> {
    decompress(frame, &DecompressionParameters::default().limits(), None).unwrap()
}

/// Every level, at every size of writes: an input that fits the encoder's buffer is
/// compressed at the end, its size known, exactly as `compress` does it.
#[test]
fn passing_a_stream_that_fits_its_buffer_is_the_one_shot_frame_at_every_level() {
    for level_value in 1..=22 {
        let byte_count = if level_value <= 9 { 300_000 } else { 60_000 };
        let content = mixed_content(u64::try_from(level_value).unwrap(), byte_count);
        let parameters = parameters(level_value);
        let one_shot = compress_with_parameters(&content, &parameters);
        for write_bytes in WRITE_SIZES {
            let (streamed, _) =
                write_through_encoder(&content, write_bytes, &parameters, None, Flushing::Never);
            assert!(
                streamed == one_shot,
                "level {level_value}, writes of {write_bytes}"
            );
        }
    }
}

/// A stream longer than the buffer starts its frame before its end: the frame is the
/// one-shot frame with the content size omitted, at every size of writes. At the fast
/// levels, slides of the hash tables; at level 5, of the hash chains. Each stream is
/// twice the writer's input buffer and a mebibyte, so that it slides at least twice
/// whatever the slide step; level 3 has a window of 2^19 bytes, which keeps its buffer
/// of five windows (2^21 bytes each by default) within a test's time.
#[test]
fn passing_a_long_stream_is_the_one_shot_frame_with_its_size_omitted() {
    const LEVEL_THREE_TEST_WINDOW_LOG: u32 = 19;
    let mut level_three = parameters(3);
    level_three
        .set(CompressionParameter::WindowLog(Some(
            LEVEL_THREE_TEST_WINDOW_LOG,
        )))
        .unwrap();
    for (level_value, parameters) in [(1, parameters(1)), (3, level_three), (5, parameters(5))] {
        let input_buffer_bytes =
            write::Encoder::with_parameters(Vec::new(), &parameters).input_buffer_bytes();
        let byte_count = 2 * input_buffer_bytes + ONE_MEBIBYTE;
        let content = mixed_content(11, byte_count);
        let one_shot = compress_with_parameters(&content, &without_content_size(&parameters));
        let write_sizes: &[usize] = if level_value == 1 {
            &WRITE_SIZES
        } else {
            &[131_073, usize::MAX]
        };
        for write_bytes in write_sizes {
            let (streamed, _) =
                write_through_encoder(&content, *write_bytes, &parameters, None, Flushing::Never);
            assert!(
                streamed == one_shot,
                "level {level_value}, writes of {write_bytes}"
            );
        }
        let header = header_of(&one_shot);
        assert_eq!(header.content_size, None);
    }
}

/// A promised size is written in the header of a frame started before its end, and
/// the frame is then exactly `compress`'s.
#[test]
fn passing_a_promised_size_gives_the_one_shot_frame_with_its_size() {
    let content = mixed_content(12, 3 * ONE_MEBIBYTE);
    let parameters = parameters(1);
    let pledged_bytes = Some(u64::try_from(content.len()).unwrap());
    let (streamed, _) = write_through_encoder(
        &content,
        65_536,
        &parameters,
        pledged_bytes,
        Flushing::Never,
    );
    assert!(streamed == compress_with_parameters(&content, &parameters));
}

#[test]
fn passing_the_reading_encoder_and_the_helpers_give_the_writers_frame() {
    let content = mixed_content(13, 2 * ONE_MEBIBYTE);
    let parameters = CompressionParameters::new(level(3));
    let (written, _) = write_through_encoder(&content, 10_000, &parameters, None, Flushing::Never);
    let pieces = Pieces {
        source_bytes: 3_333,
        call_bytes: 999,
    };
    assert!(read_through_encoder(&content, pieces, &parameters) == written);
    assert!(encode_all(content.as_slice(), level(3)).unwrap() == written);
    let mut copied = Vec::new();
    copy_encode(content.as_slice(), &mut copied, level(3)).unwrap();
    assert!(copied == written);
}

#[test]
fn breaking_a_promise_passed_is_refused_at_the_write_that_passes_it() {
    let mut encoder = write::Encoder::new(Vec::new(), level(1));
    encoder.set_pledged_source_size(Some(10)).unwrap();
    encoder.write_all(b"0123456").unwrap();
    let refused = encoder.write(b"7890").unwrap_err();
    assert_eq!(
        pledge_refusal_of(&refused),
        Some(&PledgeError::Exceeded {
            pledged_bytes: 10,
            given_bytes: 11,
        })
    );
    assert_eq!(refused.kind(), io::ErrorKind::InvalidInput);
}

#[test]
fn breaking_a_promise_not_reached_is_refused_at_the_end() {
    let mut encoder = write::Encoder::new(Vec::new(), level(1));
    encoder.set_pledged_source_size(Some(10)).unwrap();
    encoder.write_all(b"0123").unwrap();
    let refused = encoder.finish().unwrap_err();
    assert_eq!(
        pledge_refusal_of(&refused),
        Some(&PledgeError::NotReached {
            pledged_bytes: 10,
            given_bytes: 4,
        })
    );
}

#[test]
fn breaking_parameters_out_of_range_are_refused_with_their_values() {
    let mut parameters = CompressionParameters::new(level(3));
    let cases = [
        (
            CompressionParameter::MinMatch(Some(SMALLEST_MIN_MATCH - 1)),
            ParameterError::MinMatchOutOfRange {
                min_match: 2,
                smallest: 3,
                largest: 7,
            },
        ),
        (
            CompressionParameter::MinMatch(Some(LARGEST_MIN_MATCH + 1)),
            ParameterError::MinMatchOutOfRange {
                min_match: 8,
                smallest: 3,
                largest: 7,
            },
        ),
        (
            CompressionParameter::HashLog(Some(SMALLEST_HASH_LOG - 1)),
            ParameterError::HashLogOutOfRange {
                hash_log: 5,
                smallest: 6,
                largest: 30,
            },
        ),
        (
            CompressionParameter::HashLog(Some(LARGEST_HASH_LOG + 1)),
            ParameterError::HashLogOutOfRange {
                hash_log: 31,
                smallest: 6,
                largest: 30,
            },
        ),
        (
            CompressionParameter::WindowLog(Some(SMALLEST_WINDOW_LOG - 1)),
            ParameterError::WindowLogOutOfRange {
                window_log: 9,
                smallest: 10,
                largest: 27,
            },
        ),
        (
            CompressionParameter::WindowLog(Some(LARGEST_WRITTEN_WINDOW_LOG + 1)),
            ParameterError::WindowLogOutOfRange {
                window_log: 28,
                smallest: 10,
                largest: 27,
            },
        ),
    ];
    for (parameter, expected) in cases {
        assert_eq!(parameters.set(parameter), Err(expected), "{parameter:?}");
    }
    assert_eq!(parameters, CompressionParameters::new(level(3)));
}

#[test]
fn breaking_parameters_set_during_a_frame_are_refused_until_its_end() {
    let mut encoder = write::Encoder::new(Vec::new(), level(1));
    encoder.write_all(b"started").unwrap();
    let level_change = CompressionParameter::Level(level(19));
    assert_eq!(
        encoder.set_parameter(level_change),
        Err(ParameterError::FrameInProgress)
    );
    assert_eq!(
        encoder.set_pledged_source_size(Some(7)),
        Err(ParameterError::FrameInProgress)
    );
    let frame = encoder.finish().unwrap();
    assert_eq!(decoded(&frame), b"started");
}

/// The size of the writes changes nothing, on a stream long enough for many slides.
#[test]
fn neutral_the_sizes_of_the_writes_change_no_byte_of_a_long_frame() {
    let content = mixed_content(14, 4 * ONE_MEBIBYTE);
    let parameters = parameters(1);
    let (whole, _) =
        write_through_encoder(&content, usize::MAX, &parameters, None, Flushing::Never);
    for write_bytes in [1, 1_000, 65_537] {
        let (pieces, _) =
            write_through_encoder(&content, write_bytes, &parameters, None, Flushing::Never);
        assert!(pieces == whole, "writes of {write_bytes}");
    }
}

/// The level's own window given explicitly changes nothing (`encode.rs`, `window_log`). Those of its search are
/// in [`neutral_the_levels_own_search_values_set_explicitly_change_nothing`].
#[test]
fn neutral_the_levels_own_window_set_explicitly_changes_nothing() {
    for (level_value, window_log) in [(1, 19), (3, 21), (9, 22)] {
        // The window, and a little more.
        let content = mixed_content(15, (1 << window_log) + 200_000);
        let plain = parameters(level_value);
        let mut explicit = plain;
        explicit
            .set(CompressionParameter::WindowLog(Some(window_log)))
            .unwrap();
        let frame = compress_with_parameters(&content, &plain);
        assert!(
            compress_with_parameters(&content, &explicit) == frame,
            "level {level_value}"
        );
        // Half the window is not the level's own, and the frame says so.
        explicit
            .set(CompressionParameter::WindowLog(Some(window_log - 1)))
            .unwrap();
        assert!(
            compress_with_parameters(&content, &explicit) != frame,
            "level {level_value}"
        );
    }
}

/// `flush` makes everything written decodable: after each flush, the bytes written so
/// far read back, through the streaming reader, to everything written so far (the frame
/// not ended, the reader then refuses its truncation).
#[test]
fn inverse_after_each_flush_the_frame_so_far_decodes_to_the_input_so_far() {
    let content = mixed_content(16, 600_000);
    for level_value in [1, 3, 7, 16] {
        let mut encoder = write::Encoder::with_parameters(Vec::new(), &parameters(level_value));
        let mut written = 0;
        for piece in content.chunks(70_001) {
            encoder.write_all(piece).unwrap();
            encoder.flush().unwrap();
            written += piece.len();
            let pieces = Pieces {
                source_bytes: 4_096,
                call_bytes: 4_096,
            };
            let defaults = DecompressionParameters::default();
            let read = read_through_stream(encoder.get_ref(), pieces, &defaults, None);
            assert!(read.output == content[..written], "level {level_value}");
            assert!(
                matches!(
                    read.refusal,
                    Some(DecodeError::Truncated {
                        section: Section::BlockHeader,
                        ..
                    })
                ),
                "{:?}",
                read.refusal
            );
        }
        let frame = encoder.finish().unwrap();
        assert!(decoded(&frame) == content, "level {level_value}");
    }
}

/// Frames written with every parameter read back to their input.
#[test]
fn inverse_frames_with_every_parameter_decode_to_their_input() {
    let content = mixed_content(17, 400_000);
    for level_value in [1, 3, 5, 12, 19] {
        for (hash_log, min_match, window_log) in [(14, 6, 17), (6, 3, 10), (20, 7, 27)] {
            let mut parameters = parameters(level_value);
            parameters
                .set(CompressionParameter::HashLog(Some(hash_log)))
                .unwrap();
            parameters
                .set(CompressionParameter::MinMatch(Some(min_match)))
                .unwrap();
            parameters
                .set(CompressionParameter::WindowLog(Some(window_log)))
                .unwrap();
            let (streamed, _) =
                write_through_encoder(&content, 100_000, &parameters, None, Flushing::Never);
            assert!(
                decoded(&streamed) == content,
                "level {level_value}, {hash_log} {min_match} {window_log}"
            );
        }
    }
}

/// The encoder's buffers depend on the window only: a stream four times longer holds no
/// more, and never more than the window, a slide, a batch of output and a few blocks.
#[test]
fn derived_the_encoders_buffers_are_bounded_by_the_window_and_not_by_the_stream() {
    let parameters = parameters(1);
    let mut largest_by_length = Vec::new();
    for byte_count in [3 * ONE_MEBIBYTE, 12 * ONE_MEBIBYTE] {
        let content = mixed_content(18, byte_count);
        let (frame, largest_buffer_bytes) =
            write_through_encoder(&content, 65_536, &parameters, None, Flushing::Never);
        assert!(decoded(&frame) == content);
        // The input: the window, a slide of four windows at the fast levels
        // (`FAST_SLIDE_STEP_WINDOWS`), a block; the output: a batch of up to four windows
        // of blocks. Before the four-window slide the bound was three windows.
        let bound_bytes = (1 + 2 * LEVEL_ONE_SLIDE_STEP_WINDOWS) * LEVEL_ONE_WINDOW_BYTES
            + 8 * LARGEST_BLOCK_BYTES;
        assert!(
            largest_buffer_bytes <= bound_bytes,
            "{largest_buffer_bytes} bytes held for a window of {LEVEL_ONE_WINDOW_BYTES}"
        );
        largest_by_length.push(largest_buffer_bytes);
    }
    assert_eq!(largest_by_length[0], largest_by_length[1]);
}

/// A window set below 128 KiB makes the frame's `Block_Maximum_Size` the window (RFC
/// 8878, 3.1.1.2): every block of such a frame fits it, as the walk of the frame checks
/// block by block. Found by `inverse_frames_with_every_parameter_decode_to_their_input`:
/// blocks of 128 KiB were written under a window of 1 KiB, a frame every decoder refuses.
#[test]
fn derived_every_block_fits_the_frames_block_maximum_under_a_small_window() {
    let content = mixed_content(19, 300_000);
    for level_value in [1, 3, 9] {
        for window_log in [10, 12, 16, 17] {
            let mut parameters = parameters(level_value);
            parameters
                .set(CompressionParameter::WindowLog(Some(window_log)))
                .unwrap();
            let (streamed, _) =
                write_through_encoder(&content, 50_000, &parameters, None, Flushing::Never);
            let one_shot = compress_with_parameters(&content, &parameters);
            for frame in [&streamed, &one_shot] {
                assert_eq!(
                    frame_compressed_size(frame),
                    Ok(frame.len()),
                    "level {level_value}, window 2^{window_log}"
                );
                assert!(decoded(frame) == content);
            }
        }
    }
}

/// The parameters for Bitcoin blocks are level 1 with a key of 6 bytes and `2^14` buckets, one
/// shot and streamed; level 1 as it is writes other frames.
#[test]
fn derived_the_parameters_for_bitcoin_blocks_are_level_one_with_two_values_set() {
    let content = mixed_content(20, 700_000);
    let parameters = CompressionParameters::for_bitcoin_blocks();
    assert_eq!(parameters.level(), CompressionLevel::FASTEST);
    assert_eq!(parameters.min_match(), Some(BITCOIN_BLOCKS_MIN_MATCH));
    assert_eq!(parameters.hash_log(), Some(BITCOIN_BLOCKS_HASH_LOG));
    let frame = compress_with_parameters(&content, &parameters);
    let (streamed, _) = write_through_encoder(&content, 4_096, &parameters, None, Flushing::Never);
    assert!(streamed == frame);
    let level_one = compress_with_parameters(&content, &CompressionParameters::new(level(1)));
    assert!(level_one != frame);
}

/// Tokens of 6 bytes from a vocabulary, each followed by one random byte: repeats of 6
/// and 7 bytes, almost none of 8, so that the double fast levels find their matches in
/// the short table (5-byte keys) and not in the long one (8-byte keys).
fn short_token_content(seed: u64, byte_count: usize) -> Vec<u8> {
    const VOCABULARY_TOKENS: usize = 4_000;
    const TOKEN_BYTES: usize = 6;
    let mut generator = SeededBytes::new(seed);
    let mut vocabulary = Vec::with_capacity(VOCABULARY_TOKENS * TOKEN_BYTES);
    generator.fill(&mut vocabulary, VOCABULARY_TOKENS * TOKEN_BYTES);
    let mut content = Vec::with_capacity(byte_count);
    while content.len() < byte_count {
        let token_start = generator.below_usize(VOCABULARY_TOKENS) * TOKEN_BYTES;
        content.extend_from_slice(&vocabulary[token_start..token_start + TOKEN_BYTES]);
        content.push(generator.next_byte());
    }
    content.truncate(byte_count);
    content
}

/// `level` with one search parameter set.
fn parameters_with(level_value: i32, parameter: CompressionParameter) -> CompressionParameters {
    let mut parameters = parameters(level_value);
    parameters.set(parameter).unwrap();
    parameters
}

/// `ZSTD_c_chainLog`, `ZSTD_c_searchLog` and `ZSTD_c_targetLength` outside libzstd's
/// ranges are refused with the value and the range; nothing changes.
#[test]
fn breaking_search_parameters_out_of_range_are_refused_with_their_values() {
    let mut parameters = CompressionParameters::new(level(9));
    let chain = |chain_log| ParameterError::ChainLogOutOfRange {
        chain_log,
        smallest: 6,
        largest: 30,
    };
    let search = |search_log| ParameterError::SearchLogOutOfRange {
        search_log,
        smallest: 1,
        largest: 30,
    };
    let target = |target_length| ParameterError::TargetLengthOutOfRange {
        target_length,
        smallest: 1,
        largest: 131_072,
    };
    let cases = [
        (
            CompressionParameter::ChainLog(Some(SMALLEST_CHAIN_LOG - 1)),
            chain(5),
        ),
        (
            CompressionParameter::ChainLog(Some(LARGEST_CHAIN_LOG + 1)),
            chain(31),
        ),
        (
            CompressionParameter::SearchLog(Some(SMALLEST_SEARCH_LOG - 1)),
            search(0),
        ),
        (
            CompressionParameter::SearchLog(Some(LARGEST_SEARCH_LOG + 1)),
            search(31),
        ),
        (
            CompressionParameter::TargetLength(Some(SMALLEST_TARGET_LENGTH - 1)),
            target(0),
        ),
        (
            CompressionParameter::TargetLength(Some(LARGEST_TARGET_LENGTH + 1)),
            target(131_073),
        ),
    ];
    for (parameter, expected) in cases {
        assert_eq!(parameters.set(parameter), Err(expected), "{parameter:?}");
    }
    assert_eq!(parameters, CompressionParameters::new(level(9)));
}

/// Each search parameter changes the frame where its strategy uses it, as the
/// reference's: `searchLog` at a lazy level, `chainLog` as a tree level's binary tree and
/// as the double fast levels' short table, `targetLength` at an optimal level and as the
/// fast levels' sampling distance. Every frame reads back to its input.
#[test]
fn passing_each_search_parameter_changes_the_frame_where_its_strategy_uses_it() {
    let content = mixed_content(21, 300_000);
    let short_tokens = short_token_content(24, 300_000);
    let cases = [
        (9, CompressionParameter::SearchLog(Some(1)), &content),
        (13, CompressionParameter::ChainLog(Some(12)), &content),
        (3, CompressionParameter::ChainLog(Some(10)), &short_tokens),
        (19, CompressionParameter::TargetLength(Some(8)), &content),
        (1, CompressionParameter::TargetLength(Some(8)), &content),
    ];
    for (level_value, parameter, case_content) in cases {
        let plain = compress_with_parameters(case_content, &parameters(level_value));
        let set = compress_with_parameters(case_content, &parameters_with(level_value, parameter));
        assert!(set != plain, "level {level_value}, {parameter:?}");
        assert!(
            decoded(&set) == *case_content,
            "level {level_value}, {parameter:?}"
        );
    }
}

/// The longest target asks for the most thorough search: a repeat of 1,500 bytes is taken,
/// whether it is longer or shorter than the target.
#[test]
fn breaking_a_target_longer_than_the_priced_lengths_still_takes_the_long_match() {
    let half = incompressible_content(27, 1_500);
    let content = [half.as_slice(), &half].concat();
    for target_length in [1_024, 1_025, 2_000, LARGEST_TARGET_LENGTH] {
        let target = CompressionParameter::TargetLength(Some(target_length));
        let frame = compress_with_parameters(&content, &parameters_with(19, target));
        assert!(
            frame.len() < 1_600,
            "target {target_length}: {} bytes",
            frame.len()
        );
        assert!(decoded(&frame) == content);
    }
}

/// The level's own search values, set explicitly, change nothing: the rows of levels 13
/// and 19 for inputs above 256 KiB (`zstd@5a241e6 lib/compress/clevels.h`, chain, hash,
/// search and target), and level 1's first step, one position (`targetLength` 1 samples
/// as 0 does in the reference's `fast`). The tables set above what the input's window
/// needs are used at its size, as the level's own.
#[test]
fn neutral_the_levels_own_search_values_set_explicitly_change_nothing() {
    let content = mixed_content(25, 300_000);
    let cases: [(i32, &[CompressionParameter]); 3] = [
        (
            13,
            &[
                CompressionParameter::ChainLog(Some(22)),
                CompressionParameter::HashLog(Some(22)),
                CompressionParameter::SearchLog(Some(4)),
                CompressionParameter::TargetLength(Some(32)),
            ],
        ),
        (
            19,
            &[
                CompressionParameter::ChainLog(Some(24)),
                CompressionParameter::HashLog(Some(22)),
                CompressionParameter::SearchLog(Some(7)),
                CompressionParameter::TargetLength(Some(256)),
            ],
        ),
        (1, &[CompressionParameter::TargetLength(Some(1))]),
    ];
    for (level_value, own_values) in cases {
        let mut explicit = parameters(level_value);
        for own_value in own_values {
            explicit.set(*own_value).unwrap();
        }
        let plain = compress_with_parameters(&content, &parameters(level_value));
        let set = compress_with_parameters(&content, &explicit);
        assert!(set == plain, "level {level_value}");
    }
}

/// A search parameter that a strategy does not use changes nothing, as in the
/// reference: neither `chainLog` nor `searchLog` at the fast levels, neither
/// `searchLog` nor `targetLength` at the double fast levels, neither `chainLog` nor
/// `targetLength` at the lazy levels, which search rows of the hash table (the
/// reference's row-based match finder, its default for these strategies).
#[test]
fn neutral_search_parameters_a_strategy_does_not_use_change_nothing() {
    let content = mixed_content(22, 200_000);
    let cases = [
        (1, CompressionParameter::ChainLog(Some(12))),
        (1, CompressionParameter::SearchLog(Some(3))),
        (3, CompressionParameter::SearchLog(Some(3))),
        (3, CompressionParameter::TargetLength(Some(8))),
        (9, CompressionParameter::TargetLength(Some(64))),
        (9, CompressionParameter::ChainLog(Some(12))),
    ];
    for (level_value, parameter) in cases {
        let plain = compress_with_parameters(&content, &parameters(level_value));
        let set = compress_with_parameters(&content, &parameters_with(level_value, parameter));
        assert!(set == plain, "level {level_value}, {parameter:?}");
    }
}

/// A stream written with search parameters, long enough to slide, is the one-shot frame
/// of the same parameters with its size omitted: the writer's slides follow the tree the
/// caller set (a tree log above the window is used at twice the window's size).
#[test]
fn inverse_streams_with_search_parameters_are_their_one_shot_frames() {
    const TEST_WINDOW_LOG: u32 = 18;
    let cases = [
        (13, CompressionParameter::ChainLog(Some(24))),
        (13, CompressionParameter::SearchLog(Some(2))),
        (1, CompressionParameter::TargetLength(Some(3))),
    ];
    for (level_value, parameter) in cases {
        let mut parameters = parameters_with(level_value, parameter);
        parameters
            .set(CompressionParameter::WindowLog(Some(TEST_WINDOW_LOG)))
            .unwrap();
        let input_buffer_bytes =
            write::Encoder::with_parameters(Vec::new(), &parameters).input_buffer_bytes();
        let content = mixed_content(23, 2 * input_buffer_bytes + ONE_MEBIBYTE);
        let one_shot = compress_with_parameters(&content, &without_content_size(&parameters));
        let (streamed, _) =
            write_through_encoder(&content, 131_073, &parameters, None, Flushing::Never);
        assert!(streamed == one_shot, "level {level_value}, {parameter:?}");
    }
}

/// The writer's output budget, one largest block (`encode.rs`,
/// `STREAM_OUTPUT_BUDGET_BYTES`): a call writes no block once this many compressed bytes
/// are pending.
const OUTPUT_BUDGET_BYTES: usize = LARGEST_BLOCK_BYTES;

/// Random bytes: every block is raw, the output as large as the input, so that a batch
/// of blocks is cut by the output budget as often as it can be.
fn incompressible_content(seed: u64, byte_count: usize) -> Vec<u8> {
    let mut generator = SeededBytes::new(seed);
    let mut content = Vec::with_capacity(byte_count);
    generator.fill(&mut content, byte_count);
    content
}

/// A stream long enough to slide at least twice past the writer's buffer at `level`.
fn long_incompressible_stream(seed: u64, parameters: &CompressionParameters) -> Vec<u8> {
    let input_buffer_bytes =
        write::Encoder::with_parameters(Vec::new(), parameters).input_buffer_bytes();
    incompressible_content(seed, 2 * input_buffer_bytes + ONE_MEBIBYTE)
}

/// A flush of a full buffer ends every block written so far, the blocks handed out a
/// budget at a time: the frame so far reads back to everything written.
#[test]
fn passing_a_flush_of_a_full_buffer_makes_everything_written_decodable() {
    let parameters = parameters(1);
    let content = long_incompressible_stream(26, &parameters);
    let mut encoder = write::Encoder::with_parameters(Vec::new(), &parameters);
    encoder.write_all(&content).unwrap();
    encoder.flush().unwrap();
    let pieces = Pieces {
        source_bytes: 65_536,
        call_bytes: 65_536,
    };
    let read = read_through_stream(
        encoder.get_ref(),
        pieces,
        &DecompressionParameters::default(),
        None,
    );
    assert!(read.output == content);
}

/// A destination that refuses a write while the blocks of a full buffer go out gives
/// its error back to the caller, kind and message, rather than a frame silently cut.
#[test]
fn breaking_a_destination_failing_while_a_batch_goes_out_gives_its_error_back() {
    struct FailingAfter {
        accepted_bytes: usize,
        limit_bytes: usize,
    }
    impl Write for FailingAfter {
        fn write(&mut self, data: &[u8]) -> io::Result<usize> {
            if self.accepted_bytes >= self.limit_bytes {
                return Err(io::Error::new(
                    io::ErrorKind::StorageFull,
                    "destination full",
                ));
            }
            self.accepted_bytes += data.len();
            Ok(data.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let parameters = parameters(1);
    let content = long_incompressible_stream(27, &parameters);
    let destination = FailingAfter {
        accepted_bytes: 0,
        limit_bytes: 3 * OUTPUT_BUDGET_BYTES,
    };
    let mut encoder = write::Encoder::with_parameters(destination, &parameters);
    let refusal = encoder.write_all(&content).unwrap_err();
    assert_eq!(refusal.kind(), io::ErrorKind::StorageFull);
    assert_eq!(refusal.to_string(), "destination full");
}

/// The output budget changes no byte of the frame: long incompressible streams, whose
/// batches it cuts again and again, are the one-shot frames with their size omitted, at
/// level 1 (a slide of four windows) and level 3 (a slide of one).
#[test]
fn neutral_batches_cut_by_the_output_budget_change_no_byte_of_the_frame() {
    for level_value in [1, 3] {
        let parameters = parameters(level_value);
        let content = long_incompressible_stream(28, &parameters);
        let one_shot = compress_with_parameters(&content, &without_content_size(&parameters));
        let (streamed, _) =
            write_through_encoder(&content, 131_073, &parameters, None, Flushing::Never);
        assert!(streamed == one_shot, "level {level_value}");
    }
}

/// The reading encoder, the other surface of the writer: its frame of a long stream,
/// whose last blocks and checksum come out a budget at a time across small reads, is the
/// writer's frame, and reads back to the stream.
#[test]
fn inverse_the_reading_encoder_ends_a_long_frame_a_budget_at_a_time() {
    let parameters = parameters(1);
    let content = long_incompressible_stream(29, &parameters);
    let (written, _) = write_through_encoder(&content, 65_536, &parameters, None, Flushing::Never);
    let pieces = Pieces {
        source_bytes: 50_000,
        call_bytes: 4_096,
    };
    let read = read_through_encoder(&content, pieces, &parameters);
    assert!(read == written);
    assert!(decoded(&read) == content);
}

/// The compressed bytes the writer holds stay within its output budget whatever the
/// batch: the blocks of a full buffer, and those a flush ends, go out a budget at a time.
/// The output then holds at most the budget, one raw block and its header, in a vector
/// that grows by doubling: four budgets. Before, a batch of four windows at level 1 held
/// the whole batch's output, 2 MiB of raw blocks here.
#[test]
fn derived_the_output_held_stays_within_the_budget_whatever_the_batch() {
    const DOUBLED_OUTPUT_BOUND_BYTES: usize = 4 * OUTPUT_BUDGET_BYTES;
    let parameters = parameters(1);
    let content = long_incompressible_stream(30, &parameters);
    let mut encoder = write::Encoder::with_parameters(Vec::new(), &parameters);
    let input_buffer_bytes = encoder.input_buffer_bytes();
    let mut largest_held_bytes = 0;
    for piece in content.chunks(131_072) {
        encoder.write_all(piece).unwrap();
        largest_held_bytes = largest_held_bytes.max(encoder.buffer_capacity_bytes());
    }
    encoder.flush().unwrap();
    largest_held_bytes = largest_held_bytes.max(encoder.buffer_capacity_bytes());
    let bound_bytes = input_buffer_bytes + DOUBLED_OUTPUT_BOUND_BYTES;
    assert!(
        largest_held_bytes <= bound_bytes,
        "{largest_held_bytes} bytes held, input buffer {input_buffer_bytes}"
    );
    assert!(decoded(&encoder.finish().unwrap()) == content);
}

/// Every strategy, from the fastest.
const EVERY_STRATEGY: [CompressionStrategy; 9] = [
    CompressionStrategy::Fast,
    CompressionStrategy::DoubleFast,
    CompressionStrategy::Greedy,
    CompressionStrategy::Lazy,
    CompressionStrategy::LazyTwo,
    CompressionStrategy::BinaryTreeLazyTwo,
    CompressionStrategy::BinaryTreeOptimal,
    CompressionStrategy::BinaryTreeUltra,
    CompressionStrategy::BinaryTreeUltraTwo,
];

/// The engine a strategy runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EngineFamily {
    FastTables,
    DoubleFastTables,
    Search,
}

fn engine_family(strategy: CompressionStrategy) -> EngineFamily {
    match strategy {
        CompressionStrategy::Fast => EngineFamily::FastTables,
        CompressionStrategy::DoubleFast => EngineFamily::DoubleFastTables,
        CompressionStrategy::Greedy
        | CompressionStrategy::Lazy
        | CompressionStrategy::LazyTwo
        | CompressionStrategy::BinaryTreeLazyTwo
        | CompressionStrategy::BinaryTreeOptimal
        | CompressionStrategy::BinaryTreeUltra
        | CompressionStrategy::BinaryTreeUltraTwo => EngineFamily::Search,
    }
}

/// The levels' own strategies for inputs above 256 KiB (`zstd@5a241e6
/// lib/compress/clevels.h`).
fn levels_own_strategy(level_value: i32) -> CompressionStrategy {
    match level_value {
        ..=2 => CompressionStrategy::Fast,
        3 | 4 => CompressionStrategy::DoubleFast,
        5 => CompressionStrategy::Greedy,
        6 | 7 => CompressionStrategy::Lazy,
        8..=12 => CompressionStrategy::LazyTwo,
        13..=15 => CompressionStrategy::BinaryTreeLazyTwo,
        16 | 17 => CompressionStrategy::BinaryTreeOptimal,
        18 => CompressionStrategy::BinaryTreeUltra,
        _ => CompressionStrategy::BinaryTreeUltraTwo,
    }
}

/// Every strategy at levels of each family reads back to its input, and a strategy of
/// another engine than the level's changes the frame.
#[test]
fn passing_every_strategy_at_every_family_of_level_reads_back() {
    let content = mixed_content(31, 300_000);
    for level_value in [1, 3, 9, 19] {
        let plain = compress_with_parameters(&content, &parameters(level_value));
        for strategy in EVERY_STRATEGY {
            let parameter = CompressionParameter::Strategy(Some(strategy));
            let set = compress_with_parameters(&content, &parameters_with(level_value, parameter));
            assert!(
                decoded(&set) == content,
                "level {level_value}, {strategy:?}"
            );
            let own_family = engine_family(levels_own_strategy(level_value));
            if engine_family(strategy) != own_family {
                assert!(set != plain, "level {level_value}, {strategy:?}");
            }
        }
    }
}

/// The reference's strategy values outside 1 to 9 are refused with the value and the
/// range.
#[test]
fn breaking_strategy_values_outside_the_references_range_are_refused_with_the_value() {
    for value in [0, 10, u32::MAX] {
        assert_eq!(
            CompressionStrategy::from_reference_value(value),
            Err(ParameterError::StrategyOutOfRange {
                value,
                smallest: SMALLEST_STRATEGY_VALUE,
                largest: LARGEST_STRATEGY_VALUE,
            })
        );
    }
}

/// A level's own strategy, set explicitly, changes nothing: levels 1, 3, 5, 9, 13, 16
/// and 19 on an input above 256 KiB.
#[test]
fn neutral_the_levels_own_strategy_set_explicitly_changes_nothing() {
    let content = mixed_content(32, 300_000);
    for level_value in [1, 3, 5, 9, 13, 16, 19] {
        let own = CompressionParameter::Strategy(Some(levels_own_strategy(level_value)));
        let plain = compress_with_parameters(&content, &parameters(level_value));
        let set = compress_with_parameters(&content, &parameters_with(level_value, own));
        assert!(set == plain, "level {level_value}");
    }
}

/// A stream written with a strategy set, long enough to slide, is the one-shot frame
/// with its size omitted: a tree's slides at level 1, the fast tables' at level 19 (four
/// windows a slide), the double fast tables' at level 9.
#[test]
fn inverse_streams_with_a_strategy_set_are_their_one_shot_frames() {
    const TEST_WINDOW_LOG: u32 = 18;
    let cases = [
        (1, CompressionStrategy::BinaryTreeOptimal),
        (19, CompressionStrategy::Fast),
        (9, CompressionStrategy::DoubleFast),
    ];
    for (level_value, strategy) in cases {
        let mut parameters =
            parameters_with(level_value, CompressionParameter::Strategy(Some(strategy)));
        parameters
            .set(CompressionParameter::WindowLog(Some(TEST_WINDOW_LOG)))
            .unwrap();
        let input_buffer_bytes =
            write::Encoder::with_parameters(Vec::new(), &parameters).input_buffer_bytes();
        let content = mixed_content(33, 2 * input_buffer_bytes + ONE_MEBIBYTE);
        let one_shot = compress_with_parameters(&content, &without_content_size(&parameters));
        let (streamed, _) =
            write_through_encoder(&content, 131_073, &parameters, None, Flushing::Never);
        assert!(streamed == one_shot, "level {level_value}, {strategy:?}");
    }
}

/// The reference's values are the strategies' order, `ZSTD_fast` 1 to `ZSTD_btultra2`
/// 9, both ways; a strategy set is read back from the parameters.
#[test]
fn derived_strategy_values_are_the_references_both_ways() {
    for (index, strategy) in EVERY_STRATEGY.into_iter().enumerate() {
        let value = u32::try_from(index).unwrap() + SMALLEST_STRATEGY_VALUE;
        assert_eq!(strategy.reference_value(), value);
        assert_eq!(
            CompressionStrategy::from_reference_value(value),
            Ok(strategy)
        );
        let parameters = parameters_with(9, CompressionParameter::Strategy(Some(strategy)));
        assert_eq!(parameters.strategy(), Some(strategy));
    }
    assert_eq!(LARGEST_STRATEGY_VALUE, 9);
}

/// A connection that never blocks: it takes a few bytes, then nothing, again and again.
#[derive(Debug, Default)]
struct FullAtTimes {
    taken: Vec<u8>,
    is_full: bool,
}

impl Write for FullAtTimes {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        self.is_full = !self.is_full;
        if self.is_full {
            return Err(io::ErrorKind::WouldBlock.into());
        }
        let count = data.len().min(1_000);
        self.taken.extend_from_slice(&data[..count]);
        Ok(count)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// A destination that is full at the last moment lost the end of the frame, and the encoder with it. The end
/// is taken up where it stopped, and written once.
#[test]
fn passing_an_end_that_fails_is_taken_up_again() {
    let mut random = SeededBytes::new(7);
    let content: Vec<u8> = (0..300_000).map(|_| random.next_byte()).collect();
    let mut encoder = write::Encoder::new(FullAtTimes::default(), level(3));
    let mut left = content.as_slice();
    while !left.is_empty() {
        // An error says that nothing was taken: the same bytes are given again.
        if let Ok(count) = encoder.write(left) {
            left = &left[count..];
        }
    }
    let mut refused = 0;
    let destination = loop {
        match encoder.try_finish() {
            Ok(destination) => break destination,
            Err(stopped) => {
                let (unfinished, error) = *stopped;
                assert_eq!(error.kind(), io::ErrorKind::WouldBlock);
                encoder = unfinished;
                refused += 1;
            }
        }
    };
    assert!(refused > 10, "{refused}");
    assert!(decode_all(destination.taken.as_slice()).unwrap() == content);
    assert!(destination.taken == encode_all(content.as_slice(), level(3)).unwrap());
}

/// Whoever writes a function that returns `io::Result` needs no conversion.
#[test]
fn derived_the_errors_of_the_crate_become_io_errors() {
    fn wrong_level() -> io::Result<CompressionLevel> {
        Ok(CompressionLevel::new(40)?)
    }
    fn wrong_parameter() -> io::Result<()> {
        parameters(3).set(CompressionParameter::WindowLog(Some(99)))?;
        Ok(())
    }
    fn wrong_frame() -> io::Result<Vec<u8>> {
        let limits = DecompressionParameters::default().limits();
        Ok(decompress(b"not a frame", &limits, None)?)
    }
    let level = wrong_level().unwrap_err();
    assert_eq!(level.kind(), io::ErrorKind::InvalidInput);
    assert_eq!(
        level.to_string(),
        CompressionLevel::new(40).unwrap_err().to_string()
    );
    assert_eq!(
        wrong_parameter().unwrap_err().kind(),
        io::ErrorKind::InvalidInput
    );
    assert_eq!(
        wrong_frame().unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
}

/// A block is cut with the bytes after it in sight, or its last match may differ: writes that end just where a block does
/// give the frame of a single write, at every level.
#[test]
fn neutral_writes_that_end_with_a_block_change_no_byte_at_any_level() {
    let content = mixed_content(1, 2 * LARGEST_BLOCK_BYTES + 1_000);
    let mut others = Vec::new();
    for level_value in (-5..=22).filter(|value| *value != 0) {
        let parameters = parameters(level_value);
        let frame_of_writes = |write_bytes: usize| {
            let mut encoder = write::Encoder::with_parameters(Vec::new(), &parameters);
            for piece in content.chunks(write_bytes) {
                encoder.write_all(piece).unwrap();
            }
            encoder.finish().unwrap()
        };
        if frame_of_writes(LARGEST_BLOCK_BYTES) != frame_of_writes(usize::MAX) {
            others.push(level_value);
        }
    }
    assert_eq!(others, []);
}

/// A source at fault says that it gave one byte more than there was room for. The encoder waited for that byte
/// without end.
#[test]
fn breaking_a_source_that_gives_more_than_there_is_room_for_is_refused() {
    let mut encoder = read::Encoder::new(LyingSource, level(3));
    let error = encoder.read(&mut [0; 100]).unwrap_err();
    assert!(error.to_string().contains("with room for"), "{error}");
}
