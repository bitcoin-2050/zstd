// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The fast levels with given parameters, since the look one position on depends on the level
//! and its key, on arbitrary bytes: each frame decoded by our decoder and by the reference zstd
//! program (`ZSTD_REFERENCE`, by default `zstd`, an external process) gives the input back.
//!
//! The first byte chooses the level, from `--fast=7` to 4, and the checksum; the second,
//! `minMatch` (the level's own, or 4 to 7) and `hashLog` (the level's own, or 10 to 17);
//! the rest is the input.

#![no_main]
#![allow(
    clippy::panic,
    reason = "a fuzz target reports a broken property by panicking: libFuzzer keeps the input"
)]

use bitcoin2050_zstd::{
    ChecksumOption, CompressionLevel, CompressionParameter, CompressionParameters, DecoderLimits,
    REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, compress_with_parameters, decompress,
};
use bitcoin2050_zstd_fuzz::reference_decoded;
use libfuzzer_sys::fuzz_target;

/// The levels tried: `--fast=7` (-7) to 4, the fast finders' range.
const SMALLEST_TRIED_LEVEL: i32 = -7;
const TRIED_LEVEL_COUNT: i32 = 12;
/// `minMatch` values tried when given: 4 to 7 (`SMALLEST_TRIED_MIN_MATCH` plus 0 to 3).
const SMALLEST_TRIED_MIN_MATCH: u32 = 4;
const TRIED_MIN_MATCH_COUNT: u32 = 4;
/// `hashLog` values tried when given: 10 to 17.
const SMALLEST_TRIED_HASH_LOG: u32 = 10;
const TRIED_HASH_LOG_COUNT: u32 = 8;

fuzz_target!(|data: &[u8]| {
    let Some((&[level_byte, parameter_byte], input)) = data.split_first_chunk::<2>() else {
        return;
    };
    let Some(parameters) = parameters_from(level_byte, parameter_byte) else {
        return;
    };
    let frame = compress_with_parameters(input, &parameters);
    let output_limit = u64::try_from(input.len()).unwrap_or(u64::MAX);
    let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, output_limit);
    let ours = decompress(&frame, &limits, None);
    assert!(
        ours.as_deref() == Ok(input),
        "our decoder refuses or changes our frame with {parameters:?}"
    );
    let reference = reference_decoded(&frame);
    assert!(
        reference.as_deref() == Some(input),
        "the reference refuses or changes our frame with {parameters:?}"
    );
});

/// The parameters the two first bytes choose; `None` if the library refuses them.
fn parameters_from(level_byte: u8, parameter_byte: u8) -> Option<CompressionParameters> {
    let level_number = SMALLEST_TRIED_LEVEL + i32::from(level_byte & 0x7F) % TRIED_LEVEL_COUNT;
    let level = CompressionLevel::new(level_number).ok()?;
    let mut parameters = CompressionParameters::new(level);
    let checksum = if level_byte & 0x80 == 0 {
        ChecksumOption::Omitted
    } else {
        ChecksumOption::Included
    };
    parameters
        .set(CompressionParameter::Checksum(checksum))
        .ok()?;
    let min_match_choice = u32::from(parameter_byte & 0x0F);
    if min_match_choice < TRIED_MIN_MATCH_COUNT {
        let min_match = SMALLEST_TRIED_MIN_MATCH + min_match_choice;
        parameters
            .set(CompressionParameter::MinMatch(Some(min_match)))
            .ok()?;
    }
    let hash_log_choice = u32::from(parameter_byte >> 4);
    if hash_log_choice < TRIED_HASH_LOG_COUNT {
        let hash_log = SMALLEST_TRIED_HASH_LOG + hash_log_choice;
        parameters
            .set(CompressionParameter::HashLog(Some(hash_log)))
            .ok()?;
    }
    Some(parameters)
}
