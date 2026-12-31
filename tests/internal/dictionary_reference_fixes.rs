// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The dictionary fixes of the reference's release notes, each made a test that this crate must
//! pass. The v1.5.6 partial literal tables are in `dictionary_vectors.rs`.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

use std::num::NonZeroU32;

use super::support::inputs::input_named;
use bitcoin2050_zstd::decode::{DecodeError, decompress};
use bitcoin2050_zstd::dictionary::{Dictionary, DictionaryError, estimated_parsed_bytes};
use bitcoin2050_zstd::dictionary_encode::{EncoderDictionary, compress_with_dictionary};
use bitcoin2050_zstd::dictionary_format::{
    DictionaryTables, EntropyCounts, TableCoverage, write_formatted_dictionary,
};
use bitcoin2050_zstd::dictionary_search::{
    SearchParameters, TrainingMethod, TrainingOptions, train_dictionary,
};
use bitcoin2050_zstd::dictionary_set::{DictionarySet, DictionarySetError, decompress_with_set};
use bitcoin2050_zstd::dictionary_training::{
    FastCoverCounting, TrainingError, TrainingSamples, cover_content, fast_cover_content,
};
use bitcoin2050_zstd::encode::{
    ChecksumOption, CompressionLevel, Compressor, EncoderOptions, compress,
};
use bitcoin2050_zstd::limits::{DecoderLimits, REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES};
use bitcoin2050_zstd::parameters::{CompressionParameter, CompressionParameters};

const RECORDS_DICTIONARY: &[u8] = include_bytes!("../vectors/records.dict");
const PARTIAL_LITERALS_DICTIONARY: &[u8] =
    include_bytes!("../vectors/dictionaries/partial-literals.dict");
const TEST_OUTPUT_LIMIT_BYTES: u64 = 1 << 26;
/// The window of the frames of the #4915 tests: 2^17 bytes, far below the dictionary.
const SMALL_WINDOW_LOG: u32 = 17;
/// A frame starts with its 4-byte magic number, a formatted dictionary with its own and
/// its 4-byte identifier (RFC 8878, 3.1.1 and 5).
const DICTIONARY_HEADER_BYTES: usize = 8;
const FAST_COVER_COUNTING: FastCoverCounting = FastCoverCounting {
    frequency_log: 20,
    acceleration: 1,
};

/// Samples sharing a template, as many small files of one kind.
fn templated_samples(count: usize) -> Vec<Vec<u8>> {
    (0..count)
        .map(|index| {
            format!(
                "{{\"block\":{index},\"miner\":\"pool-{}\",\"fees\":[1,2,3]}}",
                index % 7
            )
            .into_bytes()
        })
        .collect()
}

/// Fix #4912 (creating a dictionary, or estimating its size, refuses a size that overflows): the
/// estimate of a parsed dictionary's memory refuses a size whose sum
/// does not fit, instead of wrapping.
#[test]
fn breaking_a_dictionary_size_whose_memory_overflows_is_refused() {
    assert_eq!(
        estimated_parsed_bytes(usize::MAX),
        Err(DictionaryError::SizeOverflow {
            dictionary_bytes: usize::MAX
        })
    );
    let fixed_bytes = estimated_parsed_bytes(0).unwrap();
    assert_eq!(
        estimated_parsed_bytes(usize::MAX - fixed_bytes),
        Ok(usize::MAX)
    );
    assert_eq!(
        estimated_parsed_bytes(usize::MAX - fixed_bytes + 1),
        Err(DictionaryError::SizeOverflow {
            dictionary_bytes: usize::MAX - fixed_bytes + 1
        })
    );
}

/// Fix #4912, the other side: a real dictionary's estimate holds its content and grows
/// with its size, byte for byte.
#[test]
fn passing_the_estimate_of_a_real_dictionary_holds_its_content() {
    let dictionary = Dictionary::parse(RECORDS_DICTIONARY).unwrap();
    let estimate = estimated_parsed_bytes(RECORDS_DICTIONARY.len()).unwrap();
    assert!(estimate >= dictionary.content().len());
    assert_eq!(
        estimated_parsed_bytes(RECORDS_DICTIONARY.len() + 1).unwrap(),
        estimate + 1
    );
}

/// Fix #4710 ("Fix out-of-bounds read in FASTCOVER on small training samples": every
/// sample shorter than the d-mer): both builders refuse with the typed error, for every
/// d-mer size they accept.
#[test]
fn breaking_samples_all_shorter_than_a_dmer_are_refused_by_both_builders() {
    let short: Vec<&[u8]> = vec![b"tiny", b"", b"seven b", b"12345"];
    let training = TrainingSamples::new(&short).unwrap();
    for dmer_bytes in [8, 12, 16] {
        assert_eq!(
            cover_content(&training, 64, dmer_bytes, 1024),
            Err(TrainingError::NoDmer {
                dmer_bytes,
                longest_sample_bytes: 7
            })
        );
    }
    assert_eq!(
        fast_cover_content(&training, 64, 8, FAST_COVER_COUNTING, 1024),
        Err(TrainingError::NoDmer {
            dmer_bytes: 8,
            longest_sample_bytes: 7
        })
    );
}

/// Fix #4690 ("`size_t` underflow in `COVER_ctx_init` for small training sets"): a set with a
/// single d-mer, the smallest that is not refused, gives a content of that d-mer only.
#[test]
fn neutral_a_set_of_one_dmer_gives_that_dmer_and_nothing_past_it() {
    let one_dmer: Vec<&[u8]> = vec![b"abcdef", b"ab"];
    let training = TrainingSamples::new(&one_dmer).unwrap();
    assert_eq!(cover_content(&training, 50, 6, 1024).unwrap(), b"abcdef");
    assert_eq!(
        fast_cover_content(&training, 50, 6, FAST_COVER_COUNTING, 1024).unwrap(),
        b"abcdef"
    );
}

/// Fix #4765 ("COVER results no longer depend on memory addresses"): the same samples
/// at other addresses, in other allocations, give the same content.
#[test]
fn derived_the_content_does_not_depend_on_where_the_samples_are() {
    let samples = templated_samples(400);
    let slices: Vec<&[u8]> = samples.iter().map(Vec::as_slice).collect();
    let first = TrainingSamples::new(&slices).unwrap();
    let mut moved: Vec<Vec<u8>> = Vec::new();
    for sample in &samples {
        let mut padded = vec![0_u8; 3];
        padded.extend_from_slice(sample);
        moved.push(padded);
    }
    let moved_slices: Vec<&[u8]> = moved.iter().map(|sample| &sample[3..]).collect();
    let second = TrainingSamples::new(&moved_slices).unwrap();
    assert_eq!(
        cover_content(&first, 120, 8, 4096).unwrap(),
        cover_content(&second, 120, 8, 4096).unwrap()
    );
    assert_eq!(
        fast_cover_content(&first, 120, 8, FAST_COVER_COUNTING, 4096).unwrap(),
        fast_cover_content(&second, 120, 8, FAST_COVER_COUNTING, 4096).unwrap()
    );
}

/// Fix #4765, the inverse: samples given in another order make another training set,
/// and the content of each order is still the same from one run to the next.
#[test]
fn inverse_reordered_samples_are_trained_on_deterministically_too() {
    let mut samples = templated_samples(300);
    samples.reverse();
    let slices: Vec<&[u8]> = samples.iter().map(Vec::as_slice).collect();
    let training = TrainingSamples::new(&slices).unwrap();
    let first_run = cover_content(&training, 100, 6, 2048).unwrap();
    let second_run = cover_content(&training, 100, 6, 2048).unwrap();
    assert_eq!(first_run, second_run);
    assert_ne!(first_run.len(), 0);
}

fn compressor(level: i32, window_log: Option<u32>) -> Compressor {
    let mut parameters = CompressionParameters::new(CompressionLevel::new(level).unwrap());
    parameters
        .set(CompressionParameter::WindowLog(window_log))
        .unwrap();
    Compressor::with_parameters(&parameters)
}

fn limits() -> DecoderLimits {
    DecoderLimits::new(
        REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES,
        TEST_OUTPUT_LIMIT_BYTES,
    )
}

/// A formatted dictionary around `content` whose tables code every symbol, with
/// `repeat_offsets`.
fn formatted(content: &[u8], repeat_offsets: [u32; 3], coverage: TableCoverage) -> Vec<u8> {
    let mut counts = EntropyCounts::default();
    for byte in content {
        counts.literals[usize::from(*byte)] += 1;
    }
    counts.literals_lengths[..6].copy_from_slice(&[60, 40, 30, 20, 10, 5]);
    counts.match_lengths[..6].copy_from_slice(&[60, 40, 30, 20, 10, 5]);
    counts.offsets[..4].copy_from_slice(&[60, 40, 30, 20]);
    let tables = DictionaryTables::from_counts(&counts, coverage).unwrap();
    let identifier = NonZeroU32::new(70_000).unwrap();
    write_formatted_dictionary(identifier, &tables, repeat_offsets, content).unwrap()
}

fn round_trip(compressor: &mut Compressor, input: &[u8], dictionary_bytes: &[u8]) -> Vec<u8> {
    let prepared = EncoderDictionary::parse(dictionary_bytes).unwrap();
    let mut frame = Vec::new();
    compressor.compress_with_dictionary_into(input, &prepared, &mut frame);
    let parsed = Dictionary::parse(dictionary_bytes).unwrap();
    let decoded = decompress(&frame, &limits(), Some(&parsed))
        .unwrap_or_else(|error| panic!("{} bytes: {error:?}", input.len()));
    assert!(decoded == input, "{} bytes differ", input.len());
    frame
}

/// Fix #4915 ("wild reads when compressing with large dictionaries whose repcodes point
/// into discarded content"): a dictionary of 300 KiB whose repeat offsets reach its first
/// bytes, a window of 128 KiB, and inputs of 1 MiB that repeat the dictionary's content:
/// once the frame has decoded a window, the dictionary is gone, and no repeat offset may
/// point into it. Our decoder refuses such an offset (`DictionaryDropped`): every frame
/// must decode, at every strategy.
#[test]
fn breaking_repeat_offsets_into_a_dropped_dictionary_are_never_written() {
    let records = input_named("records-40k").unwrap();
    let content: Vec<u8> = records.iter().copied().cycle().take(300 * 1024).collect();
    let content_bytes = u32::try_from(content.len()).unwrap();
    let dictionary = formatted(
        &content,
        [content_bytes, content_bytes - 1, 200_000],
        TableCoverage::EverySymbol,
    );
    let input: Vec<u8> = records.iter().copied().cycle().take(1 << 20).collect();
    for level in [-3, 1, 3, 4, 7, 12, 16, 19, 22] {
        round_trip(
            &mut compressor(level, Some(SMALL_WINDOW_LOG)),
            &input,
            &dictionary,
        );
    }
}

/// Fix #4915, the other side: within the window the dictionary's far repeat offsets are
/// valid, and a frame that fits its window may use them.
#[test]
fn passing_repeat_offsets_far_into_the_dictionary_serve_a_frame_within_its_window() {
    let records = input_named("records-40k").unwrap();
    let content: Vec<u8> = records.iter().copied().cycle().take(300 * 1024).collect();
    let content_bytes = u32::try_from(content.len()).unwrap();
    let dictionary = formatted(
        &content,
        [content_bytes, content_bytes - 1, 200_000],
        TableCoverage::EverySymbol,
    );
    let input = &records[..20_000];
    for level in [1, 3, 9, 19] {
        round_trip(&mut compressor(level, None), input, &dictionary);
    }
}

/// Fix #4978 ("high compression levels read uninitialized statistics with some
/// dictionaries"): the optimal levels with dictionaries whose tables code only some
/// symbols (a partial literals table; sequence tables of a few codes) write frames that
/// decode, and the same frame from one run to the next.
#[test]
fn neutral_high_levels_with_partial_tables_write_the_same_frame_every_time() {
    let text = input_named("text-150k").unwrap();
    let partial_sequences = formatted(&text[..8_000], [1, 4, 8], TableCoverage::CountedSymbols);
    let inputs = [
        text[20_000..60_000].to_vec(),
        input_named("records-40k").unwrap(),
        input_named("mixed-80k").unwrap(),
    ];
    for level in 16..=22 {
        for dictionary in [PARTIAL_LITERALS_DICTIONARY, partial_sequences.as_slice()] {
            for input in &inputs {
                let first = round_trip(&mut compressor(level, None), input, dictionary);
                let second = round_trip(&mut compressor(level, None), input, dictionary);
                assert!(first == second, "level {level}: two different frames");
            }
        }
    }
}

/// Fix #4991 ("prepared dictionary decompression now rejects matches into formatted
/// dictionary headers"), our encoder's side: an input made of the dictionary's own
/// header and tables compresses with offsets into the content only, so the frame decodes
/// with a dictionary whose history excludes them.
#[test]
fn inverse_a_formatted_dictionarys_header_is_never_history() {
    let dictionary = Dictionary::parse(RECORDS_DICTIONARY).unwrap();
    let header_and_tables_bytes = RECORDS_DICTIONARY.len() - dictionary.content().len();
    let header_and_tables = &RECORDS_DICTIONARY[..header_and_tables_bytes];
    assert!(header_and_tables.len() > DICTIONARY_HEADER_BYTES);
    let mut input = header_and_tables.repeat(3);
    input.extend_from_slice(&dictionary.content()[..1_000]);
    for level in [1, 3, 9, 19] {
        round_trip(&mut compressor(level, None), &input, RECORDS_DICTIONARY);
    }
}

/// A formatted dictionary of `identifier` around a slice of `input_name`'s bytes.
fn named_dictionary(identifier: u32, input_name: &str) -> Vec<u8> {
    let content = input_named(input_name).unwrap()[..6_000].to_vec();
    let mut counts = EntropyCounts::default();
    for byte in &content {
        counts.literals[usize::from(*byte)] += 1;
    }
    counts.literals_lengths.fill(1);
    counts.match_lengths.fill(1);
    counts.offsets.fill(1);
    let tables = DictionaryTables::from_counts(&counts, TableCoverage::EverySymbol).unwrap();
    let identifier = NonZeroU32::new(identifier).unwrap();
    write_formatted_dictionary(identifier, &tables, [1, 4, 8], &content).unwrap()
}

fn level_three() -> EncoderOptions {
    EncoderOptions::new(CompressionLevel::new(3).unwrap()).with_checksum(ChecksumOption::Included)
}

/// Identifiers equal in their low 16 bits, then in their low 24, as a hash table indexed
/// by low bits would collide on.
const COLLIDING_IDENTIFIERS: [u32; 3] = [1, 1 + (1 << 16), 1 + (1 << 24)];

/// Fix #4731 ("out-of-bounds read and write in the `DDict` hash table when using
/// `ZSTD_d_refMultipleDDicts`"): frames with three dictionaries whose identifiers collide
/// in their low bits, a frame without dictionary and a skippable frame, one after the
/// other, decode each with its own.
#[test]
fn passing_frames_with_several_dictionaries_decode_each_with_its_own() {
    let inputs = ["records-40k", "text-150k", "mixed-80k"];
    let mut dictionaries = Vec::new();
    let mut frames = Vec::new();
    let mut expected = Vec::new();
    for (identifier, input_name) in COLLIDING_IDENTIFIERS.into_iter().zip(inputs) {
        let bytes = named_dictionary(identifier, input_name);
        let input = &input_named(input_name).unwrap()[10_000..30_000];
        let prepared = EncoderDictionary::parse(&bytes).unwrap();
        frames.extend(compress_with_dictionary(input, &level_three(), &prepared));
        expected.extend_from_slice(input);
        dictionaries.push(Dictionary::parse(&bytes).unwrap());
    }
    let plain = input_named("text-1k").unwrap();
    frames.extend(compress(&plain, &level_three()));
    expected.extend_from_slice(&plain);
    // A skippable frame: magic 0x184D2A50, a 4-byte size, then the skipped bytes.
    frames.extend_from_slice(&[0x50, 0x2A, 0x4D, 0x18, 3, 0, 0, 0, 1, 2, 3]);
    dictionaries.reverse();
    let set = DictionarySet::new(dictionaries).unwrap();
    assert_eq!(
        decompress_with_set(&frames, &limits(), &set).unwrap(),
        expected
    );
}

/// Fix #4929 (v1.6.0: "a missing nonzero ID returns `ZSTD_error_dictionary_wrong`
/// instead of falling back to the current dictionary"): a frame naming an identifier the
/// set lacks is refused with it, even when the set holds one dictionary; a set of two
/// dictionaries with one identifier, or of a raw-content one, is refused.
#[test]
fn breaking_a_frame_naming_a_dictionary_the_set_lacks_is_refused_without_fall_back() {
    let held = named_dictionary(COLLIDING_IDENTIFIERS[0], "records-40k");
    let missing = named_dictionary(COLLIDING_IDENTIFIERS[1], "records-40k");
    let input = &input_named("records-40k").unwrap()[..5_000];
    let frame = compress_with_dictionary(
        input,
        &level_three(),
        &EncoderDictionary::parse(&missing).unwrap(),
    );
    let set = DictionarySet::new(vec![Dictionary::parse(&held).unwrap()]).unwrap();
    assert_eq!(
        decompress_with_set(&frame, &limits(), &set),
        Err(DecodeError::DictionaryRequired {
            dictionary_id: COLLIDING_IDENTIFIERS[1]
        })
    );
    let twice = vec![
        Dictionary::parse(&held).unwrap(),
        Dictionary::parse(&held).unwrap(),
    ];
    assert_eq!(
        DictionarySet::new(twice),
        Err(DictionarySetError::DuplicateIdentifier {
            identifier: COLLIDING_IDENTIFIERS[0]
        })
    );
    let with_raw = vec![
        Dictionary::parse(&held).unwrap(),
        Dictionary::raw_content(b"raw content bytes"),
    ];
    assert_eq!(
        DictionarySet::new(with_raw),
        Err(DictionarySetError::RawContent { index: 1 })
    );
}

/// Fix #4731, the neutral side: a set of one dictionary decodes as that dictionary given
/// alone.
#[test]
fn neutral_a_set_of_one_decodes_as_its_dictionary_alone() {
    let bytes = named_dictionary(70_001, "text-150k");
    let input = &input_named("text-150k").unwrap()[40_000..90_000];
    let frame = compress_with_dictionary(
        input,
        &level_three(),
        &EncoderDictionary::parse(&bytes).unwrap(),
    );
    let dictionary = Dictionary::parse(&bytes).unwrap();
    let alone = decompress(&frame, &limits(), Some(&dictionary)).unwrap();
    let set = DictionarySet::new(vec![dictionary]).unwrap();
    assert_eq!(decompress_with_set(&frame, &limits(), &set).unwrap(), alone);
}

/// Fix #4731, at scale: a thousand identifiers equal in their low 16 bits are each found,
/// and identifiers between them are not.
#[test]
fn derived_a_thousand_colliding_identifiers_are_each_found_and_no_other() {
    let template = named_dictionary(1, "records-40k");
    let mut dictionaries = Vec::new();
    for index in (1..=1_000_u32).rev() {
        let mut bytes = template.clone();
        let identifier = index << 16 | 7;
        bytes[4..8].copy_from_slice(&identifier.to_le_bytes());
        dictionaries.push(Dictionary::parse(&bytes).unwrap());
    }
    let set = DictionarySet::new(dictionaries).unwrap();
    assert_eq!(set.len(), 1_000);
    let identifiers: Vec<u32> = set.identifiers().collect();
    assert!(identifiers.is_sorted());
    for index in 1..=1_000_u32 {
        assert_eq!(
            set.get(index << 16 | 7).unwrap().identifier(),
            index << 16 | 7
        );
        assert!(set.get(index << 16 | 8).is_none());
    }
    assert!(set.get(u32::MAX).is_none());
}

/// COVER with shrinking, `k` 64 and `d` 8, judged on every sample.
fn shrinking_cover(regression_percent: u32) -> TrainingMethod {
    TrainingMethod::Cover(SearchParameters {
        segment_bytes: Some(64),
        dmer_bytes: Some(8),
        steps: 1,
        split_percent: 100,
        shrink_regression_percent: Some(regression_percent),
    })
}

/// Fix #4922 ("out-of-bounds read in `COVER_selectDict` shrink loop", reproduced there with
/// 240 bytes of content): a content shorter than the shrinking's first size (256 bytes)
/// is kept whole, and the dictionary is valid.
#[test]
fn breaking_shrinking_a_content_shorter_than_its_first_size_keeps_it_whole() {
    let samples = templated_samples(40);
    let slices: Vec<&[u8]> = samples.iter().map(Vec::as_slice).collect();
    let training = TrainingSamples::new(&slices).unwrap();
    // Header and tables take about 127 bytes here: the content is then about 240 bytes.
    let options = TrainingOptions {
        dictionary_bytes: 367,
        ..TrainingOptions::new()
    };
    let shrunk = train_dictionary(&training, shrinking_cover(1), options).unwrap();
    let whole = train_dictionary(
        &training,
        TrainingMethod::Cover(SearchParameters {
            shrink_regression_percent: None,
            segment_bytes: Some(64),
            dmer_bytes: Some(8),
            steps: 1,
            split_percent: 100,
        }),
        options,
    )
    .unwrap();
    let content_bytes = Dictionary::parse(&whole.bytes).unwrap().content().len();
    assert!(content_bytes < 256, "{content_bytes}");
    assert_eq!(shrunk.bytes, whole.bytes);
}

/// Fix #4922, the other side: on a content larger than its first size, shrinking returns
/// a dictionary no larger than the whole one, which still compresses the samples.
#[test]
fn passing_shrinking_returns_a_dictionary_no_larger_that_still_compresses() {
    let samples = templated_samples(600);
    let slices: Vec<&[u8]> = samples.iter().map(Vec::as_slice).collect();
    let training = TrainingSamples::new(&slices).unwrap();
    let options = TrainingOptions {
        dictionary_bytes: 8_192,
        ..TrainingOptions::new()
    };
    let shrunk = train_dictionary(&training, shrinking_cover(5), options).unwrap();
    let whole = train_dictionary(
        &training,
        TrainingMethod::Cover(SearchParameters {
            shrink_regression_percent: None,
            segment_bytes: Some(64),
            dmer_bytes: Some(8),
            steps: 1,
            split_percent: 100,
        }),
        options,
    )
    .unwrap();
    assert!(shrunk.bytes.len() <= whole.bytes.len());
    let prepared = EncoderDictionary::parse(&shrunk.bytes).unwrap();
    let sample = &samples[17];
    let with_dictionary = compress_with_dictionary(sample, &level_three(), &prepared);
    assert!(with_dictionary.len() < compress(sample, &level_three()).len());
}
