// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! A hostile dictionary given to the encoder: the class `dictionary_loader` of libzstd's
//! OSS-Fuzz targets.
//!
//! The first byte chooses the level and whether the header names the dictionary; the
//! rest is the dictionary, formatted or raw content, whatever it holds: a literals table
//! of 12-bit codes, partial or single-symbol tables, repeat offsets at the content's
//! size. The input compressed with it is the dictionary's own bytes followed by a fixed
//! text, so that matches reach into its content. Property: the frame always decodes to
//! the input with the same dictionary; a dictionary the parser refuses is not used.

#![no_main]

use bitcoin2050_zstd_fuzz::dictionaries::{checked_round_trip, settings_of_byte};
use libfuzzer_sys::fuzz_target;

/// Bytes after the dictionary's own in the compressed input.
const FIXED_TEXT: &[u8] = b"the dictionary loader compresses its own bytes, then this text";

fuzz_target!(|data: &[u8]| {
    let Some((settings, dictionary_bytes)) = data.split_first() else {
        return;
    };
    let (level, naming) = settings_of_byte(*settings);
    let mut input = dictionary_bytes.to_vec();
    input.extend_from_slice(FIXED_TEXT);
    let compressed = checked_round_trip(&input, level, dictionary_bytes, naming);
    drop(compressed);
});
