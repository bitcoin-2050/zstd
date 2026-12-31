// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Our encoder then our decoder on arbitrary bytes: the frame always decodes to the input. The
//! first byte chooses the level (1 to 22, the levels above 19 since the levels 4-22 encoder)
//! and the checksum; the rest is the input.

#![no_main]

use bitcoin2050_zstd::{
    ChecksumOption, CompressionLevel, DecoderLimits, EncoderOptions, LARGEST_LEVEL,
    REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, compress, decompress,
};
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
    let output_limit = u64::try_from(input.len()).unwrap_or(u64::MAX);
    let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, output_limit);
    let decoded = decompress(&frame, &limits, None);
    assert!(
        decoded.as_deref() == Ok(input),
        "round trip failed at {level:?}: {decoded:?}"
    );
});
