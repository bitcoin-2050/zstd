// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Frames zstd 1.6.0 writes with dictionaries we write, read back by our decoder: one
//! dictionary with a literals table of every byte, one with a partial table, which zstd accepts
//! since v1.5.6 ("accept dictionaries with partial literal tables", facebook/zstd#3731). The
//! files and their manifest are in `tests/vectors/dictionaries/`; the inputs are regenerated
//! from their seeds.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

use std::fs;
use std::num::NonZeroU32;
use std::path::PathBuf;

use super::support::inputs::input_named;
use bitcoin2050_zstd::decode::{DecodeError, decompress, read_frame_header};
use bitcoin2050_zstd::dictionary::Dictionary;
use bitcoin2050_zstd::dictionary_format::{
    DictionaryTables, EntropyCounts, TableCoverage, write_formatted_dictionary,
};
use bitcoin2050_zstd::limits::{DecoderLimits, REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES};
use bitcoin2050_zstd::sequences::INITIAL_REPEAT_OFFSETS;

const TEST_OUTPUT_LIMIT_BYTES: u64 = 1 << 24;
/// A frame starts with its 4-byte magic number (RFC 8878, 3.1.1).
const MAGIC_NUMBER_BYTES: usize = 4;
/// Two dictionaries, two inputs, three levels.
const VECTOR_COUNT: usize = 12;
/// The identifiers `make-dictionary-vectors.sh` gives the two dictionaries.
const EVERY_SYMBOL_IDENTIFIER: u32 = 40_001;
const PARTIAL_LITERALS_IDENTIFIER: u32 = 40_002;

/// One line of the dictionary vectors' manifest.
struct DictionaryVector {
    vector: String,
    original: Vec<u8>,
    dictionary: String,
}

fn directory() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/vectors/dictionaries")
}

fn read_file(name: &str) -> Vec<u8> {
    fs::read(directory().join(name)).unwrap()
}

fn vectors() -> Vec<DictionaryVector> {
    let text = fs::read_to_string(directory().join("manifest.tsv")).unwrap();
    let mut entries = Vec::new();
    for line in text.lines().skip(1) {
        let fields: Vec<&str> = line.split('\t').collect();
        entries.push(DictionaryVector {
            vector: fields[0].to_owned(),
            original: input_named(fields[1]).unwrap(),
            dictionary: fields[2].to_owned(),
        });
    }
    entries
}

fn limits() -> DecoderLimits {
    DecoderLimits::new(
        REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES,
        TEST_OUTPUT_LIMIT_BYTES,
    )
}

fn dictionary(name: &str) -> Dictionary {
    Dictionary::parse(&read_file(name)).unwrap()
}

#[test]
fn passing_every_frame_with_a_partial_or_full_literals_table_decodes_to_its_original() {
    let entries = vectors();
    assert_eq!(entries.len(), VECTOR_COUNT);
    for entry in &entries {
        let decoded = decompress(
            &read_file(&entry.vector),
            &limits(),
            Some(&dictionary(&entry.dictionary)),
        )
        .unwrap_or_else(|error| panic!("{}: {error:?}", entry.vector));
        assert!(decoded == entry.original, "{} differs", entry.vector);
    }
}

#[test]
fn breaking_a_frame_given_the_other_dictionary_or_none_is_refused() {
    let frame = read_file("text-150k.l3.partial-literals.zst");
    let other = dictionary("every-symbol.dict");
    assert_eq!(
        decompress(&frame, &limits(), Some(&other)),
        Err(DecodeError::DictionaryMismatch {
            frame_dictionary_id: PARTIAL_LITERALS_IDENTIFIER,
            given_dictionary_id: EVERY_SYMBOL_IDENTIFIER,
        })
    );
    assert_eq!(
        decompress(&frame, &limits(), None),
        Err(DecodeError::DictionaryRequired {
            dictionary_id: PARTIAL_LITERALS_IDENTIFIER
        })
    );
}

#[test]
fn neutral_the_literals_table_changes_nothing_but_the_frames() {
    let every = dictionary("every-symbol.dict");
    let partial = dictionary("partial-literals.dict");
    assert_eq!(every.content(), partial.content());
    assert_eq!(every.content(), input_named("text-1k").unwrap().as_slice());
    assert_eq!(every.repeat_offsets(), partial.repeat_offsets());
    for input in ["text-150k", "records-40k"] {
        for level in [1, 3, 19] {
            let with_every = decompress(
                &read_file(&format!("{input}.l{level}.every-symbol.zst")),
                &limits(),
                Some(&every),
            )
            .unwrap();
            let with_partial = decompress(
                &read_file(&format!("{input}.l{level}.partial-literals.zst")),
                &limits(),
                Some(&partial),
            )
            .unwrap();
            assert!(with_every == with_partial, "{input} level {level}");
        }
    }
}

/// The counts `dictionary_tool format` builds a dictionary from: the content's bytes as
/// literals, flat sequence codes.
fn format_counts(content: &[u8]) -> EntropyCounts {
    let mut counts = EntropyCounts::default();
    for byte in content {
        counts.literals[usize::from(*byte)] += 1;
    }
    counts.literals_lengths.fill(1);
    counts.match_lengths.fill(1);
    counts.offsets.fill(1);
    counts
}

#[test]
fn inverse_each_committed_dictionary_is_rewritten_from_its_parsed_content() {
    let cases = [
        (
            "every-symbol.dict",
            TableCoverage::EverySymbol,
            EVERY_SYMBOL_IDENTIFIER,
        ),
        (
            "partial-literals.dict",
            TableCoverage::CountedSymbols,
            PARTIAL_LITERALS_IDENTIFIER,
        ),
    ];
    for (name, coverage, identifier) in cases {
        let committed = read_file(name);
        let parsed = Dictionary::parse(&committed).unwrap();
        let tables =
            DictionaryTables::from_counts(&format_counts(parsed.content()), coverage).unwrap();
        let rewritten = write_formatted_dictionary(
            NonZeroU32::new(identifier).unwrap(),
            &tables,
            INITIAL_REPEAT_OFFSETS,
            parsed.content(),
        )
        .unwrap();
        assert!(
            rewritten == committed,
            "{name} is not rewritten byte for byte"
        );
    }
}

#[test]
fn derived_every_frame_names_its_dictionary_in_its_header() {
    for entry in vectors() {
        let frame = read_file(&entry.vector);
        let header = read_frame_header(&frame[MAGIC_NUMBER_BYTES..]).unwrap();
        let expected = match entry.dictionary.as_str() {
            "every-symbol.dict" => EVERY_SYMBOL_IDENTIFIER,
            _ => PARTIAL_LITERALS_IDENTIFIER,
        };
        assert_eq!(header.dictionary_id, Some(expected), "{}", entry.vector);
    }
}
