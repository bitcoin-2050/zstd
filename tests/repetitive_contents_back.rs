// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The contents that recorders and meters write come back from the frames of the strong levels. In a file of its
//! own, each content in a test of its own: together they would take minutes on a slow processor.

#![cfg(all(feature = "compress", feature = "decompress", feature = "std"))]
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]

mod support;

use std::io::Write;

use bitcoin2050_zstd::stream::write::Encoder;
use bitcoin2050_zstd::{CompressionLevel, DecoderLimits, decompress};
use support::repetitive::{
    CONTENT_BYTES, STRONG_LEVELS, frame_at, near_repeats, rare_events, slow_sensors, timestamps,
};

/// Both decoders give `content` back, whether it was compressed whole or written in pieces that cut
/// its runs anywhere.
fn check_every_frame_of(content: &[u8]) {
    let limits = DecoderLimits::new(1 << 27, 1 << 27);
    for level in STRONG_LEVELS {
        let mut encoder = Encoder::new(Vec::new(), CompressionLevel::new(level).unwrap());
        for piece in content.chunks(70_001) {
            encoder.write_all(piece).unwrap();
            encoder.flush().unwrap();
        }
        let streamed = encoder.finish().unwrap();
        for frame in [frame_at(content, level), streamed] {
            let ours = decompress(&frame, &limits, None).unwrap();
            assert!(ours == content, "level {level}");
            let theirs = zstd::bulk::decompress(&frame, content.len()).unwrap();
            assert!(theirs == content, "level {level}, the C library");
        }
    }
}

#[test]
fn inverse_rare_events_come_back_from_every_frame() {
    check_every_frame_of(&rare_events());
}

#[test]
fn inverse_slow_sensors_come_back_from_every_frame() {
    check_every_frame_of(&slow_sensors());
}

#[test]
fn inverse_timestamps_come_back_from_every_frame() {
    check_every_frame_of(&timestamps(CONTENT_BYTES));
}

#[test]
fn inverse_near_repeats_come_back_from_every_frame() {
    check_every_frame_of(&near_repeats());
}
