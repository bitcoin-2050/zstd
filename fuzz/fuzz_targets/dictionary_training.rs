// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Dictionary training on hostile samples: the bugs zstd v1.6.0 fixed in its trainer were reads
//! past small training sets (facebook/zstd#4690, #4710, #4922) and a result that depended on
//! memory addresses (#4765).
//!
//! The first bytes choose the parameters: the method (COVER or fastCOVER), the segment size, the
//! d-mer size, fastCOVER's counter log and sampling, and the size of the dictionary; the rest is
//! the samples, each a length byte then that many bytes. Properties:
//! - no panic, and a refusal is one of the typed refusals a parameter or a set this small
//!   explains;
//! - the dictionary is never longer than asked, and parses;
//! - every byte of its content comes from the samples (the content is made of segments of the
//!   training bytes);
//! - the same samples at another address give the same dictionary.

#![no_main]
#![allow(
    clippy::panic,
    reason = "a fuzz target reports a broken property by panicking: libFuzzer keeps the input"
)]

use bitcoin2050_zstd::Dictionary;
use bitcoin2050_zstd::dictionary::{
    FastCoverCounting, SearchParameters, TrainingError, TrainingMethod, TrainingOptions,
    TrainingSamples, train_dictionary,
};
use libfuzzer_sys::fuzz_target;

/// Bytes of parameters before the samples.
const PARAMETER_BYTES: usize = 7;
/// The values a byte takes.
const BYTE_VALUES: usize = 256;

/// The parameters an input chooses.
#[derive(Debug, Clone, Copy)]
struct Choice {
    is_fast_cover: bool,
    segment_bytes: u32,
    dmer_bytes: u32,
    counting: FastCoverCounting,
    dictionary_bytes: usize,
}

fuzz_target!(|data: &[u8]| {
    let Some((parameters, sample_bytes)) = data.split_first_chunk::<PARAMETER_BYTES>() else {
        return;
    };
    let choice = choose(*parameters);
    let samples = split_samples(sample_bytes);
    let Ok(training) = TrainingSamples::new(&samples) else {
        assert!(samples.is_empty(), "a small sample list is refused");
        return;
    };
    let first = select(&training, choice);
    let moved: Vec<Vec<u8>> = samples.iter().map(|sample| sample.to_vec()).collect();
    let moved_slices: Vec<&[u8]> = moved.iter().map(Vec::as_slice).collect();
    let second_training = TrainingSamples::new(&moved_slices);
    let second = second_training.map(|moved_training| select(&moved_training, choice));
    assert!(
        Ok(first.clone()) == second,
        "the dictionary depends on the samples' addresses"
    );
    match first {
        Ok(dictionary) => check_dictionary(&dictionary, &samples, choice),
        Err(
            TrainingError::NoDmer { .. }
            | TrainingError::ParameterOutOfRange { .. }
            | TrainingError::DictionaryTooSmall { .. }
            | TrainingError::ContentTooShort { .. }
            | TrainingError::Format(_),
        ) => {}
        Err(error) => panic!("unexpected refusal {error:?}"),
    }
});

fn choose(parameters: [u8; PARAMETER_BYTES]) -> Choice {
    let [
        method,
        segment_low,
        segment_high,
        dmer,
        frequency_log,
        acceleration,
        dictionary_size,
    ] = parameters;
    let counting = FastCoverCounting {
        frequency_log: u32::from(frequency_log % 34),
        acceleration: u32::from(acceleration % 12),
    };
    Choice {
        is_fast_cover: method % 2 == 1,
        segment_bytes: u32::from(u16::from_le_bytes([segment_low, segment_high])),
        // 4 to 19: out-of-range values are part of what is fuzzed.
        dmer_bytes: u32::from(dmer % 16) + 4,
        counting,
        dictionary_bytes: usize::from(dictionary_size) * 64,
    }
}

/// Each sample is a length byte then that many bytes (fewer at the end of the input).
fn split_samples(mut bytes: &[u8]) -> Vec<&[u8]> {
    let mut samples = Vec::new();
    while let Some((length, rest)) = bytes.split_first() {
        let length = usize::from(*length).min(rest.len());
        let (sample, after) = rest.split_at(length);
        samples.push(sample);
        bytes = after;
    }
    samples
}

fn select(training: &TrainingSamples, choice: Choice) -> Result<Vec<u8>, TrainingError> {
    let search = SearchParameters {
        segment_bytes: Some(choice.segment_bytes),
        dmer_bytes: Some(choice.dmer_bytes),
        ..SearchParameters::default()
    };
    let method = if choice.is_fast_cover {
        TrainingMethod::FastCover {
            search,
            counting: choice.counting,
        }
    } else {
        TrainingMethod::Cover(search)
    };
    let mut options = TrainingOptions::new();
    options.dictionary_bytes = choice.dictionary_bytes;
    train_dictionary(training, method, options).map(|trained| trained.bytes)
}

fn check_dictionary(bytes: &[u8], samples: &[&[u8]], choice: Choice) {
    assert!(
        bytes.len() <= choice.dictionary_bytes,
        "a dictionary of {} bytes for {} asked",
        bytes.len(),
        choice.dictionary_bytes
    );
    let Ok(dictionary) = Dictionary::parse(bytes) else {
        panic!("a trained dictionary does not parse");
    };
    let mut is_in_samples = [false; BYTE_VALUES];
    for sample in samples {
        for byte in *sample {
            if let Some(seen) = is_in_samples.get_mut(usize::from(*byte)) {
                *seen = true;
            }
        }
    }
    for byte in dictionary.content() {
        let is_known = is_in_samples
            .get(usize::from(*byte))
            .copied()
            .unwrap_or(false);
        assert!(is_known, "content byte {byte} is in no sample");
    }
}
