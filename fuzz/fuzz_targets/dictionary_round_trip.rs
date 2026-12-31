// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Compression with a formatted dictionary, then our decoder: the class `dictionary_round_trip`
//! of libzstd's OSS-Fuzz targets.
//!
//! The first byte chooses the level and whether the header names the dictionary; the
//! second the dictionary: one of the three committed formatted ones, or one trained here on
//! a prefix of the input (two bytes of length, then that many bytes), its tables covering
//! every symbol or only those counted. The rest is the input. Property: the frame always decodes to the input.

#![no_main]

use std::num::NonZeroU32;

use bitcoin2050_zstd::dictionary::{
    SearchParameters, TableCoverage, TrainingMethod, TrainingOptions, TrainingSamples,
    train_dictionary,
};
use bitcoin2050_zstd_fuzz::dictionaries::{
    COMMITTED_FORMATTED_DICTIONARIES, checked_round_trip, settings_of_byte,
};
use libfuzzer_sys::fuzz_target;

/// Choices of the second byte: the committed dictionaries, then one trained on a
/// prefix with each coverage.
const TRAINED_EVERY_SYMBOL_CHOICE: u8 = 3;
const CHOICE_COUNT: u8 = 5;
/// A content taken from the input has at most this many bytes.
const LARGEST_CONTENT_BYTES: usize = 16 * 1024;
const CONTENT_LENGTH_BYTES: usize = 2;
/// How a dictionary is trained here.
const SAMPLE_BYTES: usize = 64;
const SEGMENT_BYTES: u32 = 50;
const DMER_BYTES: u32 = 6;
/// The identifier of a dictionary trained here.
const TRAINED_IDENTIFIER: NonZeroU32 = NonZeroU32::new(50_001).unwrap();

fuzz_target!(|data: &[u8]| {
    let Some((&[settings, choice], rest)) = data.split_first_chunk::<2>() else {
        return;
    };
    let (level, naming) = settings_of_byte(settings);
    let choice = choice % CHOICE_COUNT;
    let Some((dictionary, input)) = choose_dictionary(choice, rest) else {
        return;
    };
    let compressed = checked_round_trip(input, level, &dictionary, naming);
    drop(compressed);
});

/// The dictionary chosen, and the input after it.
fn choose_dictionary(choice: u8, rest: &[u8]) -> Option<(Vec<u8>, &[u8])> {
    if let Some(committed) = COMMITTED_FORMATTED_DICTIONARIES.get(usize::from(choice)) {
        return Some((committed.to_vec(), rest));
    }
    let coverage = if choice == TRAINED_EVERY_SYMBOL_CHOICE {
        TableCoverage::EverySymbol
    } else {
        TableCoverage::CountedSymbols
    };
    let (length_bytes, after_length) = rest.split_first_chunk::<CONTENT_LENGTH_BYTES>()?;
    let length = usize::from(u16::from_le_bytes(*length_bytes)).min(LARGEST_CONTENT_BYTES);
    let (content, input) = after_length.split_at_checked(length)?;
    Some((trained_dictionary(content, coverage)?, input))
}

/// A dictionary trained on `content` cut into samples, its tables covering every symbol or those
/// counted only; none when the training refuses it (too few bytes, or no byte twice).
fn trained_dictionary(content: &[u8], coverage: TableCoverage) -> Option<Vec<u8>> {
    let samples: Vec<&[u8]> = content.chunks(SAMPLE_BYTES).collect();
    let search = SearchParameters {
        segment_bytes: Some(SEGMENT_BYTES),
        dmer_bytes: Some(DMER_BYTES),
        ..SearchParameters::default()
    };
    let mut options = TrainingOptions::new();
    options.coverage = coverage;
    options.dictionary_id = Some(TRAINED_IDENTIFIER);
    let samples = TrainingSamples::new(&samples).ok()?;
    let trained = train_dictionary(&samples, TrainingMethod::Cover(search), options).ok()?;
    Some(trained.bytes)
}
