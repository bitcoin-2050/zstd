// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! A frame cut into jobs, shared by threads, with far matches or without, on contents that repeat
//! themselves near and far. The stream of a promised size is the frame of one call, whatever the
//! number of threads; flushed anywhere, it decodes to the content; and the reference program reads
//! it (`ZSTD_REFERENCE`, by default `zstd`, an external process).
//!
//! The first four bytes choose the level, the threads, the window of the far matches, the flushes
//! and how large the content is. The rest writes the content, three bytes at a time: some of its
//! own bytes, a run, or a copy of what is already written.

#![no_main]
#![allow(
    clippy::panic,
    reason = "a fuzz target reports a broken property by panicking: libFuzzer keeps the input"
)]

use std::io::Write;
use std::num::NonZeroUsize;

use bitcoin2050_zstd::stream::write;
use bitcoin2050_zstd::{
    CompressionLevel, CompressionParameter, CompressionParameters, DecoderLimits,
    compress_with_parameters, decompress,
};
use bitcoin2050_zstd_fuzz::reference_decoded;
use libfuzzer_sys::fuzz_target;

/// The fast levels cut their jobs every two mebibytes: a large content has two.
const LARGE_CONTENT_BYTES: usize = 5 << 19;
/// Flushes cut a small one into as many.
const SMALL_CONTENT_BYTES: usize = 100_000;
/// The strong levels take seconds on a large content.
const STRONGEST_LEVEL_OF_LARGE_CONTENTS: i32 = 6;
const MOST_THREADS: u8 = 5;

fuzz_target!(|data: &[u8]| {
    let Some((&[level_choice, shape, flushes, unit], instructions)) = data.split_first_chunk()
    else {
        return;
    };
    let is_large = shape & 0x80 != 0;
    let level = i32::from(level_choice % 26) - 3;
    let (level, content_bytes) = if is_large {
        let level = level.min(STRONGEST_LEVEL_OF_LARGE_CONTENTS);
        (level, LARGE_CONTENT_BYTES)
    } else {
        (level, SMALL_CONTENT_BYTES)
    };
    let content = content_of(instructions, usize::from(unit) + 1, content_bytes);
    let threads = usize::from(shape % MOST_THREADS);
    let long_distance = match (shape >> 3) % 4 {
        0 => None,
        window_choice => Some(19 + u32::from(window_choice)),
    };
    let parameters = parameters_of(level, threads, long_distance);

    let frame = compress_with_parameters(&content, &parameters);
    check(&frame, &content);
    let unflushed = stream_of(&content, &parameters, usize::MAX);
    assert!(
        unflushed == frame,
        "the stream is not the frame of one call"
    );
    let alone = parameters_of(level, usize::from(threads > 0), long_distance);
    let by_one_thread = compress_with_parameters(&content, &alone);
    assert!(by_one_thread == frame, "the frame follows the threads");
    if flushes > 0 {
        let flushed_bytes = content.len().div_ceil(usize::from(flushes)).max(1);
        check(&stream_of(&content, &parameters, flushed_bytes), &content);
    }
});

/// The content that `instructions` write, `unit` times larger than their bytes say, held to
/// `most_bytes`.
fn content_of(instructions: &[u8], unit: usize, most_bytes: usize) -> Vec<u8> {
    let mut content = Vec::new();
    let mut left = instructions;
    while let Some((&[kind, first, second], rest)) = left.split_first_chunk() {
        left = rest;
        let length = (usize::from(first) + 1) * unit * 16;
        if content.len() + length > most_bytes {
            break;
        }
        match kind % 3 {
            0 => {
                let own_bytes = rest.get(..usize::from(first)).unwrap_or(rest);
                content.extend_from_slice(own_bytes);
            }
            1 => content.resize(content.len() + length, second),
            _ => {
                let distance = usize::from(kind) * usize::from(second) * unit + 1;
                let start = content.len().saturating_sub(distance);
                let end = content.len().min(start + length);
                content.extend_from_within(start..end);
            }
        }
    }
    content
}

fn parameters_of(level: i32, threads: usize, long_distance: Option<u32>) -> CompressionParameters {
    let Ok(level) = CompressionLevel::new(level) else {
        panic!("level {level} refused");
    };
    let mut parameters = CompressionParameters::new(level);
    let threads = CompressionParameter::Threads(NonZeroUsize::new(threads));
    let long_distance = CompressionParameter::LongDistance(long_distance);
    let are_set = parameters.set(threads).is_ok() && parameters.set(long_distance).is_ok();
    assert!(are_set, "the target's own parameters are refused");
    parameters
}

/// The stream of `content`, its size promised, flushed every `flushed_bytes`.
fn stream_of(content: &[u8], parameters: &CompressionParameters, flushed_bytes: usize) -> Vec<u8> {
    let mut encoder = write::Encoder::with_parameters(Vec::new(), parameters);
    let content_bytes = u64::try_from(content.len()).unwrap_or(u64::MAX);
    let promised = encoder.set_pledged_source_size(Some(content_bytes));
    assert!(promised.is_ok(), "a promise refused before the frame");
    for piece in content.chunks(flushed_bytes) {
        let written = encoder.write_all(piece);
        assert!(written.is_ok(), "{written:?}");
        if flushed_bytes != usize::MAX {
            let flushed = encoder.flush();
            assert!(flushed.is_ok(), "{flushed:?}");
        }
    }
    match encoder.finish() {
        Ok(frame) => frame,
        Err(error) => panic!("finish refused: {error}"),
    }
}

fn check(frame: &[u8], content: &[u8]) {
    let limits = DecoderLimits::for_output(1 << 24);
    let given_back = decompress(frame, &limits, None);
    assert!(
        given_back.as_deref() == Ok(content),
        "our decoder gives something else: {:?}",
        given_back.map(|bytes| bytes.len())
    );
    let by_the_reference = reference_decoded(frame);
    assert!(
        by_the_reference.as_deref() == Some(content),
        "the reference gives something else"
    );
}
