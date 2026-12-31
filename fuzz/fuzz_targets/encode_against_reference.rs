// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Our encoder's frames decoded by the reference zstd program: the reference must accept every
//! frame and give back the input. The program runs as an external process (`ZSTD_REFERENCE`, by
//! default `zstd`), never linked. The first byte chooses the level and the checksum; the rest
//! is the input.

#![no_main]
#![allow(
    clippy::panic,
    reason = "a fuzz target reports a broken property by panicking: libFuzzer keeps the input"
)]

use bitcoin2050_zstd::{ChecksumOption, CompressionLevel, EncoderOptions, LARGEST_LEVEL, compress};
use bitcoin2050_zstd_fuzz::reference_decoded;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Some((&settings, input)) = data.split_first() else {
        return;
    };
    let Ok(level) = CompressionLevel::new(i32::from(settings) % LARGEST_LEVEL + 1) else {
        return;
    };
    let checksum = if settings & 0x80 == 0 {
        ChecksumOption::Included
    } else {
        ChecksumOption::Omitted
    };
    let frame = compress(input, &EncoderOptions::new(level).with_checksum(checksum));
    let decoded = reference_decoded(&frame);
    assert!(
        decoded.as_deref() == Some(input),
        "the reference refuses or changes our frame at {level:?}"
    );
});
