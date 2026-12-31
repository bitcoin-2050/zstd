// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Our decoder against the reference zstd program, **with a dictionary**: the paths a
//! dictionary opens are compared while fuzzing, not only by the vectors and `decodecorpus`: a
//! formatted dictionary's entropy tables and repeat offsets, the rule that drops the dictionary
//! after `Window_Size` bytes, its header left out of the history, and the dictionary chosen
//! when the frame names none.
//!
//! The first byte chooses the dictionary:
//! - even: the committed `tests/vectors/records.dict` (formatted, trained by zstd 1.5.7);
//! - odd: the next two bytes give a length (little-endian, at most 8 KiB), and that many
//!   bytes are the dictionary, formatted or raw, whatever they are (the seeds are
//!   `decodecorpus` frames with their dictionaries).
//!
//! The rest is the input. Both decoders get the same dictionary: the reference program (path in
//! `ZSTD_REFERENCE`, by default `zstd`) runs `zstd -d -D <file>`, and a dictionary from the
//! input is written to a file of this process first. A dictionary we refuse is not compared:
//! its parsing is fuzzed by `decode_no_panic`, and one refusal is a known, admitted difference
//! (a formatted dictionary of identifier 0). The verdicts must agree as in
//! `decode_against_reference`, and a window refusal is excused only when the input confirms its
//! values.

#![no_main]
#![allow(
    clippy::panic,
    reason = "a fuzz target reports a broken property by panicking: libFuzzer keeps the input"
)]

use std::path::PathBuf;

use bitcoin2050_zstd::error::LimitExceeded;
use bitcoin2050_zstd::{
    DecodeError, DecoderLimits, Dictionary, REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, decompress,
};
use bitcoin2050_zstd_fuzz::{
    DictionaryUse, ReferenceVerdict, is_confirmed_window_rule, is_known_huffman_permissiveness,
    is_refused_by_strict_reference, reference_program, run_reference,
};
use libfuzzer_sys::fuzz_target;

/// Output compared per input: 4 MiB, as `decode_against_reference`.
const OUTPUT_LIMIT_BYTES: u64 = 4 << 20;
/// The committed formatted dictionary, and where the reference program reads it.
const RECORDS_DICTIONARY: &[u8] = include_bytes!("../../tests/vectors/records.dict");
const RECORDS_DICTIONARY_PATH: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/vectors/records.dict");
/// A dictionary taken from the input has at most this many bytes.
const LARGEST_INPUT_DICTIONARY_BYTES: usize = 8 * 1024;
/// Bytes of the length of a dictionary taken from the input.
const DICTIONARY_LENGTH_BYTES: usize = 2;

/// The dictionary of one input: its bytes, and the file the reference reads them from.
struct ChosenDictionary<'input> {
    bytes: &'input [u8],
    path: PathBuf,
}

fuzz_target!(|data: &[u8]| {
    let Some((chosen, frames)) = choose_dictionary(data) else {
        return;
    };
    let Ok(dictionary) = Dictionary::parse(chosen.bytes) else {
        return;
    };
    if frames.is_empty() {
        return;
    }
    let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, OUTPUT_LIMIT_BYTES);
    let ours = decompress(frames, &limits, Some(&dictionary));
    if let Err(DecodeError::Limit(LimitExceeded::Output { .. })) = ours {
        return;
    }
    let Some(dictionary_path) = chosen.path.to_str() else {
        panic!(
            "the dictionary's path is not UTF-8: {}",
            chosen.path.display()
        );
    };
    let dictionary_arguments = ["-D", dictionary_path];
    let reference = run_reference(
        &reference_program(),
        &dictionary_arguments,
        frames,
        OUTPUT_LIMIT_BYTES,
    );
    match (ours, reference) {
        (Ok(our_output), ReferenceVerdict::Accepted(reference_output)) => {
            assert!(our_output == reference_output, "outputs differ");
        }
        (Ok(_), ReferenceVerdict::AcceptedBeyondLimit) => {
            panic!("we stopped below the limit, the reference went past it");
        }
        (Ok(_), ReferenceVerdict::Refused) => {
            panic!("we accept a frame the reference refuses");
        }
        (Err(error), ReferenceVerdict::Accepted(_) | ReferenceVerdict::AcceptedBeyondLimit) => {
            let is_explained = is_known_huffman_permissiveness(&error)
                || is_confirmed_window_rule(&error, frames, DictionaryUse::With)
                || is_refused_by_strict_reference(
                    &dictionary_arguments,
                    frames,
                    OUTPUT_LIMIT_BYTES,
                );
            assert!(
                is_explained,
                "the reference accepts, we refuse with {error:?}"
            );
        }
        (Err(_), ReferenceVerdict::Refused) => {}
    }
});

/// The dictionary the first byte chooses, and the frames after it; `None` when the input
/// is too short to hold what it announces.
fn choose_dictionary(data: &[u8]) -> Option<(ChosenDictionary<'_>, &[u8])> {
    let (&choice, rest) = data.split_first()?;
    if choice.is_multiple_of(2) {
        let committed = ChosenDictionary {
            bytes: RECORDS_DICTIONARY,
            path: PathBuf::from(RECORDS_DICTIONARY_PATH),
        };
        return Some((committed, rest));
    }
    let (length_bytes, after_length) = rest.split_first_chunk::<DICTIONARY_LENGTH_BYTES>()?;
    let announced_length = usize::from(u16::from_le_bytes(*length_bytes));
    let dictionary_length = announced_length.min(LARGEST_INPUT_DICTIONARY_BYTES);
    let (dictionary_bytes, frames) = after_length.split_at_checked(dictionary_length)?;
    let path = write_dictionary_file(dictionary_bytes);
    let from_input = ChosenDictionary {
        bytes: dictionary_bytes,
        path,
    };
    Some((from_input, frames))
}

/// Writes a dictionary taken from the input to this process's own file, which the
/// reference program reads.
fn write_dictionary_file(dictionary_bytes: &[u8]) -> PathBuf {
    let file_name = format!("bitcoin2050-zstd-dictionary-{}.bin", std::process::id());
    let path = std::env::temp_dir().join(file_name);
    if let Err(error) = std::fs::write(&path, dictionary_bytes) {
        panic!("cannot write the dictionary for the reference: {error}");
    }
    path
}
