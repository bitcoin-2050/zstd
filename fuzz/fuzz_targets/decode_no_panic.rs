// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Our decoder on arbitrary bytes: it never panics, and it never holds more output than its
//! limit. The first byte chooses no dictionary, or a dictionary made from the next bytes
//! (formatted or raw, whatever they are); the rest is the input. Run with `-malloc_limit_mb` at
//! the limit's order of size: any larger allocation is a failure of the "limit before
//! allocation" rule.

#![no_main]

use bitcoin2050_zstd::{
    DecoderLimits, Dictionary, REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, decompress,
};
use libfuzzer_sys::fuzz_target;

/// Output limit of the target: 4 MiB, far above what a fuzz input of a few kilobytes
/// regenerates except through a decompression bomb, which must be refused.
const OUTPUT_LIMIT_BYTES: u64 = 4 << 20;
/// A dictionary takes at most this many bytes of the input.
const LARGEST_DICTIONARY_BYTES: usize = 2048;

fuzz_target!(|data: &[u8]| {
    let Some((&mode, rest)) = data.split_first() else {
        return;
    };
    let (dictionary, frames) = split_dictionary(mode, rest);
    let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, OUTPUT_LIMIT_BYTES);
    if let Ok(output) = decompress(frames, &limits, dictionary.as_ref()) {
        let capacity_bytes = u64::try_from(output.capacity()).unwrap_or(u64::MAX);
        assert!(
            capacity_bytes <= OUTPUT_LIMIT_BYTES,
            "output holds {capacity_bytes} bytes"
        );
    }
});

/// Odd modes take a dictionary from the input: its length on the next byte (times 8).
fn split_dictionary(mode: u8, rest: &[u8]) -> (Option<Dictionary>, &[u8]) {
    if mode.is_multiple_of(2) {
        return (None, rest);
    }
    let Some((&length_byte, after_length)) = rest.split_first() else {
        return (None, rest);
    };
    let dictionary_length = (usize::from(length_byte) * 8).min(LARGEST_DICTIONARY_BYTES);
    let Some((dictionary_bytes, frames)) = after_length.split_at_checked(dictionary_length) else {
        return (None, after_length);
    };
    // A refused dictionary is a normal outcome of arbitrary bytes: the frame is then
    // decoded without one, which also exercises `DictionaryRequired`.
    (Dictionary::parse(dictionary_bytes).ok(), frames)
}
