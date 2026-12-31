// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The parameter search of dictionary training, as the zstd manual describes it
//! (`zstd.1` v1.6.0, "DICTIONARY BUILDER"): when `d` is not given, 6 and 8 are tried;
//! when `k` is not given, `steps` sizes from 50 to 2000; each candidate dictionary is
//! built on the training part of the samples (`split` percent of them) and judged by the
//! compressed size of the rest, or of all when `split` is 100. The best candidate's
//! parameters then build the dictionary from every sample.
//!
//! The candidates are judged by as many threads as asked, each taking the next candidate
//! in turn, and their results are kept by candidate index: the chosen dictionary is the
//! one of smallest judged size, the first in candidate order on a tie, whatever the
//! number of threads and the order they finish in.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::num::{NonZeroU32, NonZeroUsize};

use crate::dictionary::Dictionary;
use crate::dictionary_encode::EncoderDictionary;
use crate::dictionary_format::{
    DictionaryFormatError, DictionaryTables, EntropyCounts, TableCoverage, content_identifier,
    formatted_overhead_bytes, write_formatted_dictionary,
};
use crate::dictionary_training::DEFAULT_DICTIONARY_BYTES;
use crate::dictionary_training::{
    DmerIndex, FastCoverCounting, TrainingError, TrainingParameter, TrainingSamples,
};
use crate::encode::{ChecksumOption, CompressionLevel, Compressor, EncoderOptions};
use crate::sequences::INITIAL_REPEAT_OFFSETS;
#[cfg(feature = "std")]
use crate::shared::Lock;

/// The segment sizes tried when `k` is not given: "in the range [50, 2000]" (`zstd.1`
/// v1.6.0, `--train-cover`).
const SMALLEST_SEARCHED_SEGMENT_BYTES: u32 = 50;
const LARGEST_SEARCHED_SEGMENT_BYTES: u32 = 2000;
/// The d-mer sizes tried when `d` is not given: "it tries d = 6 and d = 8".
const SEARCHED_DMER_BYTES: [u32; 2] = [6, 8];
/// The shortest content a formatted dictionary may have here: its repeat offsets start
/// at 1, 4 and 8 and must not pass the content (doc, "Dictionary Format"); a raw-content
/// dictionary must have 8 bytes too.
pub(crate) const SMALLEST_CONTENT_BYTES: usize = 8;
/// The first truncated size the shrinking tries, doubled until the regression is
/// accepted: a dictionary smaller than this saves less than it costs to load and name.
const SMALLEST_SHRUNK_CONTENT_BYTES: usize = 256;
/// Percentages are of 100.
const PERCENT: u64 = 100;

/// What judges a candidate dictionary: the dictionary compressor.
pub(crate) trait SampleCompressor: Sync {
    /// What compressing each sample alone with `content` as a raw-content dictionary
    /// uses: the counts a formatted dictionary's tables are built from.
    fn entropy_counts(&self, content: &[u8], samples: &TrainingSamples) -> EntropyCounts;

    /// The bytes of the samples compressed one by one with the formatted `dictionary`.
    fn compressed_bytes(&self, dictionary: &[u8], samples: &TrainingSamples) -> u64;
}

/// How the content of a dictionary is chosen, and the parameters of the choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainingMethod {
    /// COVER (`zstd --train-cover`): every d-mer told apart.
    Cover(SearchParameters),
    /// fastCOVER (`zstd --train-fastcover`, and `zstd --train`): d-mers hashed.
    FastCover {
        /// The search.
        search: SearchParameters,
        /// The counting.
        counting: FastCoverCounting,
    },
}

/// The search of a method's parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchParameters {
    /// `k`, or `None` to try `steps` sizes from 50 to 2000.
    pub segment_bytes: Option<u32>,
    /// `d`, or `None` to try 6 and 8.
    pub dmer_bytes: Option<u32>,
    /// How many segment sizes are tried when `k` is not given (at least 1).
    pub steps: u32,
    /// The percentage of the samples trained on (1 to 100); the others judge. At 100,
    /// every sample both trains and judges.
    pub split_percent: u32,
    /// COVER's shrinking: the smallest truncation of the dictionary whose judged size is
    /// at most this many percent above the whole dictionary's. `None` keeps it whole.
    pub shrink_regression_percent: Option<u32>,
}

/// Every segment and d-mer size of `zstd --train-cover`: `d` 6 and 8, 40 values of `k`, every
/// sample trained on and judged, nothing shrunk.
impl Default for SearchParameters {
    fn default() -> SearchParameters {
        SearchParameters {
            segment_bytes: None,
            dmer_bytes: None,
            steps: 40,
            split_percent: 100,
            shrink_regression_percent: None,
        }
    }
}

impl TrainingMethod {
    /// `zstd --train`: fastCOVER with `d` = 8 and 4 steps (`zstd.1` v1.6.0: "Default
    /// --train is equivalent to --train-fastcover=d=8,steps=4"), `split` 75, `f` 20 and
    /// `accel` 1 (the `--train-fastcover` defaults).
    #[must_use]
    pub fn fast_cover() -> TrainingMethod {
        TrainingMethod::FastCover {
            search: SearchParameters {
                segment_bytes: None,
                dmer_bytes: Some(8),
                steps: 4,
                split_percent: 75,
                shrink_regression_percent: None,
            },
            counting: FastCoverCounting::default(),
        }
    }

    /// `zstd --train-cover`: `d` 6 and 8, 40 steps, `split` 100, no shrinking (`zstd.1`
    /// v1.6.0).
    #[must_use]
    pub fn cover() -> TrainingMethod {
        TrainingMethod::Cover(SearchParameters::default())
    }

    fn search(&self) -> SearchParameters {
        match self {
            TrainingMethod::Cover(search) | TrainingMethod::FastCover { search, .. } => *search,
        }
    }

    /// The builder's index of `samples` for d-mers of `dmer_bytes`.
    fn index<'samples>(
        &self,
        samples: &'samples TrainingSamples,
        dmer_bytes: u32,
    ) -> Result<DmerIndex<'samples>, TrainingError> {
        match self {
            TrainingMethod::Cover(_) => DmerIndex::exact(samples, dmer_bytes),
            TrainingMethod::FastCover { counting, .. } => {
                DmerIndex::hashed(samples, dmer_bytes, *counting)
            }
        }
    }
}

/// What every candidate dictionary is made with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrainingOptions {
    /// The most bytes the dictionary takes, header and tables included (`--maxdict`).
    pub dictionary_bytes: usize,
    /// The identifier written; `None` derives it from the content.
    pub dictionary_id: Option<NonZeroU32>,
    /// Which symbols the entropy tables give a code.
    pub coverage: TableCoverage,
    /// How many threads judge the candidates. Without the feature `std`, the calling one judges them all.
    pub threads: NonZeroUsize,
    /// The level the samples are compressed at to build the tables and judge the
    /// candidates (`zstd --train -#`: "statistics more tuned for selected compression
    /// level").
    pub level: CompressionLevel,
}

impl TrainingOptions {
    /// `zstd --train`'s: a dictionary of 112 640 bytes at most, its identifier from its
    /// content, tables covering every symbol, one thread, statistics of level 3.
    #[must_use]
    pub fn new() -> TrainingOptions {
        TrainingOptions {
            dictionary_bytes: DEFAULT_DICTIONARY_BYTES,
            dictionary_id: None,
            coverage: TableCoverage::EverySymbol,
            threads: NonZeroUsize::MIN,
            level: CompressionLevel::DEFAULT,
        }
    }
}

impl Default for TrainingOptions {
    fn default() -> TrainingOptions {
        TrainingOptions::new()
    }
}

/// Trains a dictionary on `samples` with `method` (`zstd --train`,
/// `--train-cover`, `--train-fastcover`; the C library's
/// `ZDICT_optimizeTrainFromBuffer_cover` and `_fastCover`): the candidates are judged by
/// our encoder at `options.level`, compressing each judging sample alone with the
/// candidate dictionary.
///
/// # Errors
///
/// Any [`TrainingError`]: a parameter out of range, samples without a d-mer, a size too
/// small for the header and tables.
pub fn train_dictionary(
    samples: &TrainingSamples,
    method: TrainingMethod,
    options: TrainingOptions,
) -> Result<TrainedDictionary, TrainingError> {
    let judge = EncoderJudge {
        encoder_options: EncoderOptions {
            level: options.level,
            checksum: ChecksumOption::Omitted,
        },
    };
    train(samples, method, options, &judge)
}

/// The judge of candidates: our encoder, each sample compressed alone with the
/// candidate, without checksum (4 bytes a sample that every candidate pays alike).
struct EncoderJudge {
    encoder_options: EncoderOptions,
}

impl SampleCompressor for EncoderJudge {
    fn entropy_counts(&self, content: &[u8], samples: &TrainingSamples) -> EntropyCounts {
        let dictionary = EncoderDictionary::new(&Dictionary::raw_content(content));
        let mut compressor = Compressor::new(self.encoder_options);
        let mut frame = Vec::new();
        let mut counts = Box::new(EntropyCounts::default());
        for index in 0..samples.sample_count() {
            let sample = samples.sample(index).unwrap_or_default();
            counts = compressor.compress_counting_into(sample, &dictionary, &mut frame, counts);
        }
        *counts
    }

    fn compressed_bytes(&self, dictionary: &[u8], samples: &TrainingSamples) -> u64 {
        // A candidate this search wrote always parses; one that did not would be the
        // worst, never chosen.
        let Ok(prepared) = EncoderDictionary::parse(dictionary) else {
            return u64::MAX;
        };
        let mut compressor = Compressor::new(self.encoder_options);
        let mut frame = Vec::new();
        let mut total_bytes: u64 = 0;
        for index in 0..samples.sample_count() {
            let sample = samples.sample(index).unwrap_or_default();
            compressor.compress_with_dictionary_into(sample, &prepared, &mut frame);
            let frame_bytes = u64::try_from(frame.len()).unwrap_or(u64::MAX);
            total_bytes = total_bytes.saturating_add(frame_bytes);
        }
        total_bytes
    }
}

/// A trained dictionary, and the parameters that made it.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct TrainedDictionary {
    /// The formatted dictionary.
    pub bytes: Vec<u8>,
    /// The `k` chosen.
    pub segment_bytes: u32,
    /// The `d` chosen.
    pub dmer_bytes: u32,
    /// What the judging samples compressed to with the chosen candidate.
    pub judged_bytes: u64,
}

/// One `(d, k)` pair to try.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Candidate {
    dmer_bytes: u32,
    segment_bytes: u32,
}

/// A judged candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Judgement {
    candidate: Candidate,
    judged_bytes: u64,
}

/// Trains a dictionary on `samples` with `method`, judged by `compressor`.
fn train(
    samples: &TrainingSamples,
    method: TrainingMethod,
    options: TrainingOptions,
    compressor: &impl SampleCompressor,
) -> Result<TrainedDictionary, TrainingError> {
    let search = method.search();
    let candidates = candidates(search)?;
    let (training_part, judging_part) = split_samples(samples, search.split_percent)?;
    let parts = SearchParts {
        method,
        options,
        training: &training_part,
        judging: judging_part.as_ref().unwrap_or(&training_part),
    };
    let best = parts.best_candidate(&candidates, compressor)?;
    let whole = SearchParts {
        training: samples,
        judging: judging_part.as_ref().unwrap_or(samples),
        ..parts
    };
    let index = method.index(samples, best.candidate.dmer_bytes)?;
    let content = index.content(best.candidate.segment_bytes, options.dictionary_bytes)?;
    let bytes = match search.shrink_regression_percent {
        Some(regression_percent) => whole.shrunk(&content, regression_percent, compressor)?,
        None => finalize(content, samples, options, compressor)?,
    };
    Ok(TrainedDictionary {
        bytes,
        segment_bytes: best.candidate.segment_bytes,
        dmer_bytes: best.candidate.dmer_bytes,
        judged_bytes: best.judged_bytes,
    })
}

/// The `(d, k)` pairs a search tries, `d` first.
fn candidates(search: SearchParameters) -> Result<Vec<Candidate>, TrainingError> {
    let dmer_sizes = match search.dmer_bytes {
        Some(dmer_bytes) => vec![dmer_bytes],
        None => SEARCHED_DMER_BYTES.to_vec(),
    };
    let segment_sizes = match search.segment_bytes {
        Some(segment_bytes) => vec![segment_bytes],
        None => searched_segment_sizes(search.steps)?,
    };
    let mut candidates = Vec::with_capacity(dmer_sizes.len() * segment_sizes.len());
    for dmer_bytes in &dmer_sizes {
        for segment_bytes in &segment_sizes {
            candidates.push(Candidate {
                dmer_bytes: *dmer_bytes,
                segment_bytes: *segment_bytes,
            });
        }
    }
    Ok(candidates)
}

/// `steps` sizes spread evenly from 50 to 2000, both ends included from two steps up.
fn searched_segment_sizes(steps: u32) -> Result<Vec<u32>, TrainingError> {
    let span = LARGEST_SEARCHED_SEGMENT_BYTES - SMALLEST_SEARCHED_SEGMENT_BYTES;
    if steps == 0 || steps > span {
        return Err(TrainingError::ParameterOutOfRange {
            parameter: TrainingParameter::Steps,
            value: steps,
            smallest: 1,
            largest: span,
        });
    }
    let intervals = (steps - 1).max(1);
    let sizes = (0..steps)
        .map(|step| SMALLEST_SEARCHED_SEGMENT_BYTES + span * step / intervals)
        .collect();
    Ok(sizes)
}

/// The training part and, below 100 %, the judging part: the samples are spread between
/// the two evenly by index, the judging ones `100 - split_percent` in each hundred.
fn split_samples(
    samples: &TrainingSamples,
    split_percent: u32,
) -> Result<(TrainingSamples, Option<TrainingSamples>), TrainingError> {
    if split_percent == 0 || u64::from(split_percent) > PERCENT {
        return Err(TrainingError::ParameterOutOfRange {
            parameter: TrainingParameter::SplitPercent,
            value: split_percent,
            smallest: 1,
            largest: 100,
        });
    }
    if u64::from(split_percent) == PERCENT {
        return Ok((samples.clone(), None));
    }
    let judging_per_hundred = PERCENT - u64::from(split_percent);
    let mut training = Vec::new();
    let mut judging = Vec::new();
    for index in 0..samples.sample_count() {
        let position = u64::try_from(index).unwrap_or(u64::MAX);
        let judged_before = position * judging_per_hundred / PERCENT;
        let judged_through = (position + 1) * judging_per_hundred / PERCENT;
        let sample = samples.sample(index).unwrap_or_default();
        if judged_through > judged_before {
            judging.push(sample);
        } else {
            training.push(sample);
        }
    }
    if training.is_empty() || judging.is_empty() {
        return Ok((samples.clone(), None));
    }
    Ok((
        TrainingSamples::new(&training)?,
        Some(TrainingSamples::new(&judging)?),
    ))
}

/// The samples and settings of one search.
#[derive(Clone, Copy)]
struct SearchParts<'parts> {
    method: TrainingMethod,
    options: TrainingOptions,
    training: &'parts TrainingSamples,
    judging: &'parts TrainingSamples,
}

impl SearchParts<'_> {
    /// Judges every candidate, `options.threads` at a time; the smallest judged size
    /// wins, the first candidate on a tie. When none can be built, the first candidate's
    /// error.
    fn best_candidate(
        &self,
        candidates: &[Candidate],
        compressor: &impl SampleCompressor,
    ) -> Result<Judgement, TrainingError> {
        let results = self.judge_all(candidates, compressor);
        let mut best: Option<Judgement> = None;
        let mut first_error = None;
        for result in results {
            match result {
                Ok(judgement) => {
                    let is_better =
                        best.is_none_or(|kept| judgement.judged_bytes < kept.judged_bytes);
                    if is_better {
                        best = Some(judgement);
                    }
                }
                Err(error) => {
                    first_error.get_or_insert(error);
                }
            }
        }
        best.ok_or(first_error.unwrap_or(TrainingError::NoSamples))
    }

    /// Each candidate's result, at its index.
    #[cfg(not(feature = "std"))]
    fn judge_all(
        &self,
        candidates: &[Candidate],
        compressor: &impl SampleCompressor,
    ) -> Vec<Result<Judgement, TrainingError>> {
        let judge = |candidate: &Candidate| self.judge(*candidate, compressor);
        candidates.iter().map(judge).collect()
    }

    /// Each candidate's result, at its index.
    #[cfg(feature = "std")]
    fn judge_all(
        &self,
        candidates: &[Candidate],
        compressor: &impl SampleCompressor,
    ) -> Vec<Result<Judgement, TrainingError>> {
        use core::sync::atomic::{AtomicUsize, Ordering};

        let next_candidate = AtomicUsize::new(0);
        let results = Lock::new(vec![Err(TrainingError::NoSamples); candidates.len()]);
        let thread_count = self.options.threads.get().min(candidates.len().max(1));
        let judge_in_turn = || {
            loop {
                let index = next_candidate.fetch_add(1, Ordering::Relaxed);
                let Some(candidate) = candidates.get(index) else {
                    break;
                };
                let result = self.judge(*candidate, compressor);
                if let Some(slot) = results.hold().get_mut(index) {
                    *slot = result;
                }
            }
        };
        std::thread::scope(|scope| {
            for _ in 1..thread_count {
                // Where no thread can be started, as in a web page, this one judges them all.
                let helper = std::thread::Builder::new().spawn_scoped(scope, judge_in_turn);
                if helper.is_err() {
                    break;
                }
            }
            judge_in_turn();
        });
        core::mem::take(&mut *results.hold())
    }

    /// Builds the candidate's dictionary on the training part and compresses the judging
    /// part with it.
    fn judge(
        &self,
        candidate: Candidate,
        compressor: &impl SampleCompressor,
    ) -> Result<Judgement, TrainingError> {
        let index = self.method.index(self.training, candidate.dmer_bytes)?;
        let content = index.content(candidate.segment_bytes, self.options.dictionary_bytes)?;
        let dictionary = finalize(content, self.training, self.options, compressor)?;
        Ok(Judgement {
            candidate,
            judged_bytes: compressor.compressed_bytes(&dictionary, self.judging),
        })
    }

    /// COVER's shrinking: the shortest end of `content` (doubling from
    /// [`SMALLEST_SHRUNK_CONTENT_BYTES`]) whose dictionary compresses the judging samples
    /// to at most `regression_percent` above the whole content's.
    fn shrunk(
        &self,
        content: &[u8],
        regression_percent: u32,
        compressor: &impl SampleCompressor,
    ) -> Result<Vec<u8>, TrainingError> {
        let whole = finalize(content.to_vec(), self.training, self.options, compressor)?;
        let whole_bytes = compressor.compressed_bytes(&whole, self.judging);
        let accepted_bytes =
            whole_bytes.saturating_mul(PERCENT + u64::from(regression_percent)) / PERCENT;
        // The truncations are of the content the whole dictionary keeps, once cut to hold its
        // header and tables: shrinking the selected content instead gave, below the first size,
        // a dictionary as large as the whole with other tables.
        let kept_content = finalized_content(&whole);
        let mut kept_bytes = SMALLEST_SHRUNK_CONTENT_BYTES;
        while kept_bytes < kept_content.len() {
            let tail_start = kept_content.len() - kept_bytes;
            let tail = kept_content.get(tail_start..).unwrap_or_default().to_vec();
            let shrunk = finalize(tail, self.training, self.options, compressor)?;
            if compressor.compressed_bytes(&shrunk, self.judging) <= accepted_bytes {
                return Ok(shrunk);
            }
            kept_bytes = kept_bytes.saturating_mul(2);
        }
        Ok(whole)
    }
}

/// The content of a dictionary this search wrote (it always parses; were it not to, the
/// empty content would leave nothing to shrink).
fn finalized_content(dictionary: &[u8]) -> Vec<u8> {
    Dictionary::parse(dictionary).map_or_else(|_| Vec::new(), |parsed| parsed.content().to_vec())
}

/// The formatted dictionary of `content`: tables from what compressing the training
/// samples with it uses, the content cut from its front so that the whole holds in
/// `options.dictionary_bytes`.
pub(crate) fn finalize(
    mut content: Vec<u8>,
    samples: &TrainingSamples,
    options: TrainingOptions,
    compressor: &impl SampleCompressor,
) -> Result<Vec<u8>, TrainingError> {
    let counts = compressor.entropy_counts(&content, samples);
    let tables =
        DictionaryTables::from_counts(&counts, options.coverage).map_err(TrainingError::Format)?;
    let overhead_bytes = formatted_overhead_bytes(&tables);
    let needed_bytes = overhead_bytes + SMALLEST_CONTENT_BYTES;
    if options.dictionary_bytes < needed_bytes {
        return Err(TrainingError::DictionaryTooSmall {
            requested_bytes: options.dictionary_bytes,
            needed_bytes,
        });
    }
    let content_room_bytes = options.dictionary_bytes - overhead_bytes;
    let excess_bytes = content.len().saturating_sub(content_room_bytes);
    content.drain(..excess_bytes);
    if content.len() < SMALLEST_CONTENT_BYTES {
        return Err(TrainingError::ContentTooShort {
            content_bytes: content.len(),
        });
    }
    let identifier = options
        .dictionary_id
        .unwrap_or_else(|| content_identifier(&content));
    write_formatted_dictionary(identifier, &tables, INITIAL_REPEAT_OFFSETS, &content)
        .map_err(|error: DictionaryFormatError| TrainingError::Format(error))
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use super::{
        SampleCompressor, SearchParameters, TrainingMethod, TrainingOptions, candidates,
        searched_segment_sizes, split_samples, train,
    };
    use crate::dictionary::Dictionary;
    use crate::dictionary_format::{EntropyCounts, TableCoverage};
    use crate::dictionary_training::{
        FastCoverCounting, TrainingError, TrainingParameter, TrainingSamples,
    };

    /// A stand-in judge: a sample costs its bytes not found in the dictionary's content
    /// as 8-byte words, and the counts say every symbol is used.
    struct WordJudge;

    impl SampleCompressor for WordJudge {
        fn entropy_counts(&self, content: &[u8], _: &TrainingSamples) -> EntropyCounts {
            let mut counts = EntropyCounts::default();
            for byte in content {
                counts.literals[usize::from(*byte)] += 1;
            }
            counts.literals[0] += 1;
            counts.literals[1] += 1;
            counts.literals_lengths.fill(1);
            counts.match_lengths.fill(1);
            counts.offsets.fill(1);
            counts
        }

        fn compressed_bytes(&self, dictionary: &[u8], samples: &TrainingSamples) -> u64 {
            let content = Dictionary::parse(dictionary).unwrap();
            let mut cost = 0;
            for index in 0..samples.sample_count() {
                for word in samples.sample(index).unwrap().chunks(8) {
                    let is_known = content
                        .content()
                        .windows(word.len())
                        .any(|window| window == word);
                    cost += if is_known { 1 } else { 8 };
                }
            }
            cost
        }
    }

    fn records(count: usize) -> Vec<Vec<u8>> {
        (0..count)
            .map(|index| {
                format!("{{\"id\":{index},\"state\":\"confirmed\",\"fee_rate\":12}}").into_bytes()
            })
            .collect()
    }

    fn options(threads: usize) -> TrainingOptions {
        TrainingOptions {
            dictionary_bytes: 2048,
            dictionary_id: None,
            coverage: TableCoverage::EverySymbol,
            threads: NonZeroUsize::new(threads).unwrap(),
            level: crate::encode::CompressionLevel::DEFAULT,
        }
    }

    fn search(steps: u32, split_percent: u32) -> SearchParameters {
        SearchParameters {
            segment_bytes: None,
            dmer_bytes: None,
            steps,
            split_percent,
            shrink_regression_percent: None,
        }
    }

    #[test]
    fn passing_the_trained_dictionary_parses_and_fits_its_size() {
        let samples = records(300);
        let slices: Vec<&[u8]> = samples.iter().map(Vec::as_slice).collect();
        let training = TrainingSamples::new(&slices).unwrap();
        let trained = train(
            &training,
            TrainingMethod::Cover(search(5, 80)),
            options(2),
            &WordJudge,
        )
        .unwrap();
        assert!(trained.bytes.len() <= 2048);
        let dictionary = Dictionary::parse(&trained.bytes).unwrap();
        assert!(String::from_utf8_lossy(dictionary.content()).contains("\"state\":\"confirmed\""));
    }

    #[test]
    fn breaking_a_split_that_trains_on_nothing_or_on_more_than_all_is_refused() {
        let samples = records(50);
        let slices: Vec<&[u8]> = samples.iter().map(Vec::as_slice).collect();
        let training = TrainingSamples::new(&slices).unwrap();
        for split_percent in [0, 101] {
            let method = TrainingMethod::Cover(search(2, split_percent));
            assert_eq!(
                train(&training, method, options(1), &WordJudge).err(),
                Some(TrainingError::ParameterOutOfRange {
                    parameter: TrainingParameter::SplitPercent,
                    value: split_percent,
                    smallest: 1,
                    largest: 100,
                })
            );
        }
    }

    /// A dictionary holds eight bytes at least: samples that share fewer make none.
    #[test]
    fn breaking_samples_with_too_little_in_common_make_no_dictionary() {
        let training = TrainingSamples::new(&[b"abcdef", b"abcdef"]).unwrap();
        let one_size = SearchParameters {
            segment_bytes: Some(6),
            dmer_bytes: Some(6),
            ..search(1, 100)
        };
        assert_eq!(
            train(
                &training,
                TrainingMethod::Cover(one_size),
                options(1),
                &WordJudge
            )
            .err(),
            Some(TrainingError::ContentTooShort { content_bytes: 6 })
        );
    }

    #[test]
    fn breaking_a_size_too_small_for_header_and_tables_is_refused() {
        let samples = records(50);
        let slices: Vec<&[u8]> = samples.iter().map(Vec::as_slice).collect();
        let training = TrainingSamples::new(&slices).unwrap();
        let tiny = TrainingOptions {
            dictionary_bytes: 64,
            ..options(1)
        };
        let result = train(
            &training,
            TrainingMethod::Cover(search(2, 100)),
            tiny,
            &WordJudge,
        );
        assert!(
            matches!(
                result,
                Err(TrainingError::DictionaryTooSmall {
                    requested_bytes: 64,
                    ..
                })
            ),
            "{result:?}"
        );
        assert_eq!(
            searched_segment_sizes(0),
            Err(TrainingError::ParameterOutOfRange {
                parameter: TrainingParameter::Steps,
                value: 0,
                smallest: 1,
                largest: 1950,
            })
        );
    }

    #[test]
    fn neutral_the_thread_count_never_changes_the_dictionary() {
        let samples = records(400);
        let slices: Vec<&[u8]> = samples.iter().map(Vec::as_slice).collect();
        let training = TrainingSamples::new(&slices).unwrap();
        let method = TrainingMethod::FastCover {
            search: search(6, 75),
            counting: FastCoverCounting {
                frequency_log: 16,
                acceleration: 2,
            },
        };
        let one = train(&training, method, options(1), &WordJudge).unwrap();
        let four = train(&training, method, options(4), &WordJudge).unwrap();
        assert_eq!(one, four);
    }

    #[test]
    fn inverse_split_samples_go_to_exactly_one_part() {
        let samples = records(20);
        let slices: Vec<&[u8]> = samples.iter().map(Vec::as_slice).collect();
        let training = TrainingSamples::new(&slices).unwrap();
        let (trained_on, judged_on) = split_samples(&training, 75).unwrap();
        let judged_on = judged_on.unwrap();
        assert_eq!(trained_on.sample_count(), 15);
        assert_eq!(judged_on.sample_count(), 5);
        assert_eq!(
            trained_on.bytes().len() + judged_on.bytes().len(),
            training.bytes().len()
        );
        let (all, none) = split_samples(&training, 100).unwrap();
        assert_eq!(all, training);
        assert!(none.is_none());
    }

    #[test]
    fn derived_the_search_follows_the_manuals_ranges() {
        assert_eq!(searched_segment_sizes(1).unwrap(), vec![50]);
        assert_eq!(
            searched_segment_sizes(4).unwrap(),
            vec![50, 700, 1350, 2000]
        );
        let cover = candidates(search(40, 100)).unwrap();
        assert_eq!(cover.len(), 80);
        assert_eq!(cover.first().unwrap().dmer_bytes, 6);
        assert_eq!(cover.last().unwrap().dmer_bytes, 8);
        let TrainingMethod::FastCover { search, counting } = TrainingMethod::fast_cover() else {
            panic!("the default is fastCOVER");
        };
        assert_eq!(
            (search.dmer_bytes, search.steps, search.split_percent),
            (Some(8), 4, 75)
        );
        assert_eq!((counting.frequency_log, counting.acceleration), (20, 1));
    }
}
