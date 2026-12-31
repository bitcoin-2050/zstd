// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Frames written by the reference zstd program, decoded by ours byte for byte. The frames and
//! their manifest are committed in `tests/vectors/`; the inputs are regenerated from their
//! seeds.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

use std::fs;

use super::support::inputs::{INPUT_NAMES, input_named};
use super::support::vectors::{
    ManifestEntry, load_dictionary, manifest, read_vector, vectors_directory,
};
use bitcoin2050_zstd::decode::{DecodeError, Section, content_checksum, decompress};
use bitcoin2050_zstd::limits::{
    DecoderLimits, LimitExceeded, REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES,
};
use bitcoin2050_zstd::xxhash64::xxh64;

const TEST_OUTPUT_LIMIT_BYTES: u64 = 1 << 24;
/// Vectors in the manifest, and the distinct frames among them: the empty, one-byte and random
/// inputs give the same frame at every level (raw blocks).
const MANIFEST_VECTOR_COUNT: usize = 51;
const DISTINCT_FRAME_COUNT: usize = 42;

fn reference_limits() -> DecoderLimits {
    DecoderLimits::new(
        REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES,
        TEST_OUTPUT_LIMIT_BYTES,
    )
}

fn decode_entry(entry: &ManifestEntry) -> Result<Vec<u8>, DecodeError> {
    let dictionary = entry.dictionary.as_deref().map(load_dictionary);
    decompress(
        &read_vector(&entry.vector),
        &reference_limits(),
        dictionary.as_ref(),
    )
}

#[test]
fn passing_every_reference_vector_decodes_to_its_original() {
    let entries = manifest();
    assert!(entries.len() >= 50, "{} vectors", entries.len());
    for entry in &entries {
        let decoded =
            decode_entry(entry).unwrap_or_else(|error| panic!("{}: {error:?}", entry.vector));
        assert!(
            decoded == entry.original,
            "{} ({}) differs",
            entry.vector,
            entry.command
        );
    }
}

#[test]
fn passing_each_kind_of_frame_of_the_reference_has_a_vector() {
    let commands: Vec<String> = manifest().into_iter().map(|entry| entry.command).collect();
    for option in [
        "-1 ",
        "-3 ",
        "-9 ",
        "-19 ",
        "--ultra -22",
        "--long=27",
        "--no-check",
        "-D ",
        "--no-dictID",
    ] {
        assert!(
            commands.iter().any(|command| command.contains(option)),
            "no vector with {option}"
        );
    }
}

#[test]
fn breaking_a_dictionary_frame_without_its_dictionary_is_refused_with_the_frame_id() {
    let frame = read_vector("records-40k.l3-dict.zst");
    let dictionary = load_dictionary("records.dict");
    let error = decompress(&frame, &reference_limits(), None).unwrap_err();
    assert_eq!(
        error,
        DecodeError::DictionaryRequired {
            dictionary_id: dictionary.identifier()
        }
    );
}

#[test]
fn breaking_a_dictionary_frame_with_another_dictionary_is_refused() {
    let frame = read_vector("records-40k.l3-dict.zst");
    let expected_identifier = load_dictionary("records.dict").identifier();
    let raw_content = load_dictionary("raw-content.dict");
    let error = decompress(&frame, &reference_limits(), Some(&raw_content)).unwrap_err();
    assert_eq!(
        error,
        DecodeError::DictionaryMismatch {
            frame_dictionary_id: expected_identifier,
            given_dictionary_id: 0
        }
    );
}

#[test]
fn breaking_a_flipped_checksum_byte_is_refused_with_both_checksums() {
    let mut frame = read_vector("text-1k.l3.zst");
    let last_index = frame.len() - 1;
    frame[last_index] ^= 0x01;
    let stored = u32::from_le_bytes(frame[last_index - 3..].try_into().unwrap());
    let computed = content_checksum(&input_named("text-1k").unwrap());
    let error = decompress(&frame, &reference_limits(), None).unwrap_err();
    assert_eq!(error, DecodeError::ChecksumMismatch { stored, computed });
}

#[test]
fn breaking_every_truncation_of_a_frame_is_refused_as_truncated() {
    let frame = read_vector("text-1k.l19.zst");
    assert_eq!(
        decompress(&[], &reference_limits(), None),
        Err(DecodeError::NoFrame)
    );
    for kept_bytes in 1..frame.len() {
        let error = decompress(&frame[..kept_bytes], &reference_limits(), None).unwrap_err();
        let is_truncation = matches!(error, DecodeError::Truncated { available_bytes, .. } if available_bytes < frame.len());
        assert!(is_truncation, "cut to {kept_bytes} bytes: {error:?}");
    }
    let error = decompress(&frame[..frame.len() - 2], &reference_limits(), None).unwrap_err();
    assert_eq!(
        error,
        DecodeError::Truncated {
            section: Section::Checksum,
            needed_bytes: 4,
            available_bytes: 2
        }
    );
}

#[test]
fn breaking_a_long_window_frame_is_refused_below_its_window() {
    let frame = read_vector("text-150k.l19-long27-stdin.zst");
    let limits = DecoderLimits::new(1 << 26, TEST_OUTPUT_LIMIT_BYTES);
    let error = decompress(&frame, &limits, None).unwrap_err();
    assert_eq!(
        error,
        DecodeError::Limit(LimitExceeded::Window {
            window_size_bytes: 1 << 27,
            limit_bytes: 1 << 26
        })
    );
}

#[test]
fn neutral_the_checksum_option_does_not_change_the_output() {
    let limits = reference_limits();
    let with_checksum = decompress(&read_vector("text-150k.l3.zst"), &limits, None).unwrap();
    let without_checksum =
        decompress(&read_vector("text-150k.l3-no-check.zst"), &limits, None).unwrap();
    assert_eq!(with_checksum, without_checksum);
}

#[test]
fn neutral_skippable_frames_add_nothing_to_the_output() {
    let limits = reference_limits();
    let plain = decompress(&read_vector("text-1k.l3.zst"), &limits, None).unwrap();
    let surrounded = decompress(&read_vector("skippable.zst"), &limits, None).unwrap();
    assert_eq!(plain, surrounded);
}

#[test]
fn neutral_a_frame_without_dictionary_id_decodes_like_one_with_it() {
    let limits = reference_limits();
    let dictionary = load_dictionary("records.dict");
    let named = decompress(
        &read_vector("records-40k.l3-dict.zst"),
        &limits,
        Some(&dictionary),
    )
    .unwrap();
    let unnamed = decompress(
        &read_vector("records-40k.l3-dict-no-id.zst"),
        &limits,
        Some(&dictionary),
    )
    .unwrap();
    assert_eq!(named, unnamed);
}

#[test]
fn inverse_concatenated_frames_decode_to_the_concatenated_outputs() {
    let limits = reference_limits();
    let first = decompress(&read_vector("text-1k.l3.zst"), &limits, None).unwrap();
    let second = decompress(&read_vector("random-20k.l1.zst"), &limits, None).unwrap();
    let both = decompress(&read_vector("concatenated.zst"), &limits, None).unwrap();
    assert_eq!(both, [first, second].concat());
}

#[test]
fn derived_the_manifest_lists_every_frame_of_the_directory_and_only_them() {
    let mut listed: Vec<String> = manifest().into_iter().map(|entry| entry.vector).collect();
    let mut present: Vec<String> = fs::read_dir(vectors_directory())
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "zst"))
        .map(|path| path.file_name().unwrap().to_str().unwrap().to_owned())
        .collect();
    listed.sort();
    present.sort();
    assert_eq!(listed, present);
}

#[test]
fn derived_the_regenerated_inputs_match_the_ones_the_frames_were_made_from() {
    let readme = fs::read_to_string(vectors_directory().join("README.md")).unwrap();
    for name in INPUT_NAMES {
        let input = input_named(name).unwrap();
        let line = format!("{name}\t{}\t{:016x}", input.len(), xxh64(&input, 0));
        assert!(readme.contains(&line), "input {name} changed: {line}");
    }
    assert!(readme.contains("v1.5.7"));
    assert!(readme.contains("aff8169fb421bb925fb16c44a7e0143fa2c7a941dc45cce76b15062a2ce54917"));
}

#[test]
fn derived_our_xxh64_gives_the_checksum_the_reference_wrote_in_every_frame() {
    for entry in manifest() {
        let frame = read_vector(&entry.vector);
        let is_single_checked_frame = !entry.command.contains("--no-check")
            && !entry.vector.starts_with("concatenated")
            && !entry.vector.starts_with("skippable");
        if !is_single_checked_frame {
            continue;
        }
        let stored = u32::from_le_bytes(frame[frame.len() - 4..].try_into().unwrap());
        assert_eq!(
            stored,
            content_checksum(&entry.original),
            "{}",
            entry.vector
        );
    }
}

/// The manifest holds 51 vectors, 42 of them distinct frames, the level 22 ones included.
#[test]
fn derived_the_manifest_holds_51_vectors_of_42_distinct_frames() {
    let entries = manifest();
    let mut distinct_frames = std::collections::HashSet::new();
    for entry in &entries {
        distinct_frames.insert(read_vector(&entry.vector));
    }

    assert_eq!(entries.len(), MANIFEST_VECTOR_COUNT);
    assert_eq!(distinct_frames.len(), DISTINCT_FRAME_COUNT);
}

/// The level 22 vector of an input past level 19's 8 MiB window decodes to its original. It is
/// the only vector whose blocks level 22 parses otherwise than level 19 (65 868 bytes, against
/// 131 396 for `-19`, observed with zstd 1.5.7).
#[test]
fn passing_a_level_22_frame_with_a_match_past_level_19_window_decodes() {
    let original = input_named("far-repeat-8m").unwrap();

    let decoded = decompress(
        &read_vector("far-repeat-8m.l22.zst"),
        &reference_limits(),
        None,
    );

    assert!(decoded.unwrap() == original);
}
