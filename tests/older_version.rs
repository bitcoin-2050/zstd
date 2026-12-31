// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! A content compressed against an older version of it: what is new goes into the frame, and the C library opens it.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

mod support;

use std::io::{Read, Write};
use std::num::NonZeroUsize;

use bitcoin2050_zstd::error::ExecutionError;
use bitcoin2050_zstd::{
    CompressionLevel, CompressionParameter, CompressionParameters, DecodeError, DecoderLimits,
    compress_against, compress_with_parameters, decompress_against,
};
use support::inputs::SeededBytes;

const LEVELS: [i32; 4] = [1, 3, 9, 19];
/// Several windows of level 1, and more than one job.
const VERSION_BYTES: usize = 5 << 20;
/// What comes and goes from one version to the next.
const CHANGED_BYTES: usize = 1_000;

fn limits() -> DecoderLimits {
    DecoderLimits::for_output(1 << 30)
}

fn parameters(level: i32) -> CompressionParameters {
    CompressionParameters::new(CompressionLevel::new(level).unwrap())
}

fn random(seed: u64, byte_count: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(byte_count);
    SeededBytes::new(seed).fill(&mut bytes, byte_count);
    bytes
}

/// An older version that repeats nothing of itself, and a newer one: its halves in the other order, so that every byte
/// is far from its copy, and something new between them.
fn two_versions() -> (Vec<u8>, Vec<u8>) {
    let older = random(1, VERSION_BYTES);
    let (first_half, second_half) = older.split_at(VERSION_BYTES / 2);
    let newer = [second_half, &random(2, CHANGED_BYTES), first_half].concat();
    (older, newer)
}

#[test]
fn passing_the_frame_holds_little_more_than_what_is_new() {
    let (older, newer) = two_versions();
    for level in LEVELS {
        let patch = compress_against(&newer, &older, &parameters(level));
        assert!(
            patch.len() < 2 * CHANGED_BYTES,
            "level {level}: {}",
            patch.len()
        );
        assert!(decompress_against(&patch, &older, &limits()).unwrap() == newer);
    }
}

#[test]
fn breaking_without_the_older_version_or_with_another_the_frame_is_refused() {
    let (older, newer) = two_versions();
    let patch = compress_against(&newer, &older, &parameters(1));
    // The first copy is of the older version: it starts before the first byte there is (RFC 8878, 3.1.1.4).
    let by_the_c_library = zstd::stream::decode_all(patch.as_slice()).unwrap_err();
    assert_eq!(by_the_c_library.to_string(), "Data corruption detected");
    let without = decompress_against(&patch, &[], &limits());
    assert!(
        matches!(
            without,
            Err(DecodeError::Execution(
                ExecutionError::OffsetBeyondHistory { .. }
            ))
        ),
        "{without:?}"
    );
    let another = decompress_against(&patch, &random(3, VERSION_BYTES), &limits());
    assert!(matches!(another, Err(DecodeError::ChecksumMismatch { .. })));
}

/// Nothing to look back at changes nothing: the frame is that of the content with its far matches, in the window asked for.
#[test]
fn neutral_an_empty_older_version_gives_the_frame_of_the_content() {
    let (_, newer) = two_versions();
    let twice = [newer.as_slice(), newer.as_slice()].concat();
    for level in [1, 3] {
        for window_log in [20, 24] {
            let mut far = parameters(level);
            let window = CompressionParameter::LongDistance(Some(window_log));
            far.set(window).unwrap();
            let alone = compress_with_parameters(&twice, &far);
            assert!(
                compress_against(&twice, &[], &far) == alone,
                "level {level}, window {window_log}"
            );
        }
    }
}

#[test]
fn inverse_every_pair_of_versions_comes_back() {
    let (older, newer) = two_versions();
    let cases: [(&[u8], &[u8]); 6] = [
        (&[], &older),
        (&older, &older),
        (&older[..10], &older),
        (&newer, &older[..10]),
        (&newer[..300_000], &older),
        (&[], &[]),
    ];
    for (content, before) in cases {
        for level in LEVELS {
            let patch = compress_against(content, before, &parameters(level));
            let opened = decompress_against(&patch, before, &limits()).unwrap();
            assert!(opened == content, "level {level}, {} bytes", content.len());
        }
    }
}

/// `ZSTD_DCtx_refPrefix` opens our frames, and we open those of `ZSTD_CCtx_refPrefix`.
#[test]
fn inverse_the_c_library_and_this_crate_open_each_others_frames() {
    let (older, newer) = two_versions();
    let patch = compress_against(&newer, &older, &parameters(3));
    let mut opened = Vec::new();
    zstd::stream::read::Decoder::with_ref_prefix(patch.as_slice(), &older)
        .unwrap()
        .read_to_end(&mut opened)
        .unwrap();
    assert!(opened == newer);

    let mut encoder = zstd::stream::write::Encoder::with_ref_prefix(Vec::new(), 3, &older).unwrap();
    encoder.window_log(23).unwrap();
    encoder.long_distance_matching(true).unwrap();
    encoder.write_all(&newer).unwrap();
    let their_patch = encoder.finish().unwrap();
    assert!(decompress_against(&their_patch, &older, &limits()).unwrap() == newer);
}

#[test]
fn derived_the_frame_is_the_same_whatever_the_number_of_threads() {
    let (older, newer) = two_versions();
    let mut threaded = parameters(1);
    let expected = compress_against(&newer, &older, &threaded);
    for threads in [1, 3] {
        let count = CompressionParameter::Threads(NonZeroUsize::new(threads));
        threaded.set(count).unwrap();
        let patch = compress_against(&newer, &older, &threaded);
        assert!(patch == expected, "{threads} threads");
    }
}
