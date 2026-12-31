// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The header of a frame, for the tests that check what is written there.

use bitcoin2050_zstd::frame_info::{FrameHead, FrameHeader, frame_head};

/// The header of the Zstandard frame that starts `frames`.
pub(crate) fn header_of(frames: &[u8]) -> FrameHeader {
    let FrameHead::Zstandard(header) = frame_head(frames).unwrap() else {
        unreachable!("a skippable frame where a Zstandard frame was written");
    };
    header
}
