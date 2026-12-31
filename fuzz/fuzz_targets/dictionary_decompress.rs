// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Decompression with a dictionary on hostile frames and dictionaries: the class
//! `dictionary_decompress` of libzstd's OSS-Fuzz targets. Without a reference process, so that
//! it runs fast; `decode_against_reference_with_dictionary` compares with the reference.
//!
//! The first byte chooses the dictionary: none, one of the four committed ones (formatted
//! by zstd 1.5.7's trainer, raw content, and our two written ones, with a full and a
//! partial literals table), or one taken from the input (two bytes of length, then that
//! many bytes, parsed whatever they are). The rest is the frames. Properties:
//! - no panic, in the parsing of the dictionary or in the decoding;
//! - the exact refusal: when the first frame names a dictionary and passes the limits,
//!   decoding without one is `DictionaryRequired` with its identifier, and with another
//!   is `DictionaryMismatch` with both identifiers;
//! - a raw-content dictionary changes nothing for frames that decode without it (it
//!   only adds history before the frame, which such frames never reach).

#![no_main]
#![allow(
    clippy::panic,
    reason = "a fuzz target reports a broken property by panicking: libFuzzer keeps the input"
)]

use bitcoin2050_zstd::frame_info::{FrameHead, frame_head};
use bitcoin2050_zstd::{DecodeError, DecoderLimits, Dictionary, decompress};
use libfuzzer_sys::fuzz_target;

/// Output per input: 1 MiB, and the same window.
const OUTPUT_LIMIT_BYTES: u64 = 1 << 20;
const WINDOW_LIMIT_BYTES: u64 = 1 << 20;
/// The committed dictionaries.
const COMMITTED_DICTIONARIES: [&[u8]; 4] = [
    include_bytes!("../../tests/vectors/records.dict"),
    include_bytes!("../../tests/vectors/raw-content.dict"),
    include_bytes!("../../tests/vectors/dictionaries/every-symbol.dict"),
    include_bytes!("../../tests/vectors/dictionaries/partial-literals.dict"),
];
/// Choices of the first byte: no dictionary, a committed one, one from the input.
const NO_DICTIONARY_CHOICE: u8 = 0;
const INPUT_DICTIONARY_CHOICE: u8 = 5;
const CHOICE_COUNT: u8 = 6;
/// A dictionary taken from the input has at most this many bytes.
const LARGEST_INPUT_DICTIONARY_BYTES: usize = 8 * 1024;
/// Bytes of the length of a dictionary taken from the input.
const DICTIONARY_LENGTH_BYTES: usize = 2;

fuzz_target!(|data: &[u8]| {
    let Some((choice, rest)) = data.split_first() else {
        return;
    };
    let Some((dictionary_bytes, frames)) = choose_dictionary(*choice % CHOICE_COUNT, rest) else {
        return;
    };
    let limits = DecoderLimits::new(WINDOW_LIMIT_BYTES, OUTPUT_LIMIT_BYTES);
    let dictionary = match dictionary_bytes.map(Dictionary::parse) {
        None => None,
        Some(Ok(parsed)) => Some(parsed),
        Some(Err(_)) => return,
    };
    let with_dictionary = decompress(frames, &limits, dictionary.as_ref());
    let without_dictionary = decompress(frames, &limits, None);
    if let Some(expected) = expected_refusal(frames, &limits, dictionary.as_ref()) {
        assert!(
            with_dictionary == Err(expected),
            "expected {expected:?}, got {with_dictionary:?}"
        );
    }
    let is_raw_content = dictionary
        .as_ref()
        .is_some_and(|given| given.identifier() == 0);
    if is_raw_content && let Ok(plain_output) = without_dictionary {
        assert!(
            with_dictionary == Ok(plain_output),
            "a raw-content dictionary changed a frame that decodes without it"
        );
    }
});

/// The dictionary chosen and the frames after it.
fn choose_dictionary(choice: u8, rest: &[u8]) -> Option<(Option<&[u8]>, &[u8])> {
    if choice == NO_DICTIONARY_CHOICE {
        return Some((None, rest));
    }
    if choice == INPUT_DICTIONARY_CHOICE {
        let (length_bytes, after_length) = rest.split_first_chunk::<DICTIONARY_LENGTH_BYTES>()?;
        let length =
            usize::from(u16::from_le_bytes(*length_bytes)).min(LARGEST_INPUT_DICTIONARY_BYTES);
        let (dictionary, frames) = after_length.split_at_checked(length)?;
        return Some((Some(dictionary), frames));
    }
    let committed = COMMITTED_DICTIONARIES.get(usize::from(choice - 1))?;
    Some((Some(committed), rest))
}

/// The refusal the first frame must give when it names a dictionary that is missing or
/// another, and passes the limits checked before the dictionary is chosen.
fn expected_refusal(
    frames: &[u8],
    limits: &DecoderLimits,
    dictionary: Option<&Dictionary>,
) -> Option<DecodeError> {
    let Ok(FrameHead::Zstandard(header)) = frame_head(frames) else {
        return None;
    };
    let named = header.dictionary_id?;
    let is_within_window = header.window_size_bytes <= limits.max_window_bytes();
    let is_within_output = header
        .content_size
        .is_none_or(|content| content <= limits.max_output_bytes());
    if !is_within_window || !is_within_output {
        return None;
    }
    match dictionary {
        None => Some(DecodeError::DictionaryRequired {
            dictionary_id: named,
        }),
        Some(given) if given.identifier() != named => Some(DecodeError::DictionaryMismatch {
            frame_dictionary_id: named,
            given_dictionary_id: given.identifier(),
        }),
        Some(_) => None,
    }
}
