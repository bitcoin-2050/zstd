// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Dictionary training (`zstd --train`): from samples of the data to compress, the content
//! a dictionary should hold.
//!
//! The content is chosen by the covering algorithm of Liao, Petri, Moffat and Wirth, "Effective
//! Construction of Relative Lempel-Ziv Dictionaries" (WWW 2016, section 3, Algorithm 4): the
//! samples are cut into epochs, each epoch gives the segment whose distinct d-mers have the
//! highest total frequency, and the d-mers of a chosen segment are then covered (their
//! frequency set to zero). zstd names it `cover`, and `fastcover` when the frequencies are
//! counted in a hashed table (`zstd.1` v1.6.0, "DICTIONARY BUILDER"). Written clean-room from
//! those two texts: no code of zstd is read or copied (dictionary entries).
//!
//! Every result depends only on the samples and the parameters: ties are broken by
//! position, never by an address, and nothing depends on the order threads finish in
//! (zstd v1.6.0 fixed its COVER on this point, facebook/zstd#4765).

use alloc::vec::Vec;
use core::fmt;

use crate::dictionary_format::DictionaryFormatError;

use crate::dictionary_dmers::{
    DmerStarts, ExactDmers, Frequencies, HashedDmers, sample_frequencies,
};
use crate::dictionary_segments::{SegmentParameters, select_content};

/// The part of a sample used for training, from its start: the zstd manual's (`zstd.1`
/// v1.6.0, `--train`: "only the first 128 KiB of these samples will be used").
pub(crate) const LARGEST_SAMPLE_PREFIX_BYTES: usize = 128 * 1024;

/// The most sample bytes a training set holds: the zstd manual's default and largest
/// `--memory` for training (`zstd.1` v1.6.0: "the default (2 GB) is also the maximum").
/// Under 2^32, so that a position in the set fits a `u32`.
pub(crate) const LARGEST_TRAINING_SET_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// The dictionary size `zstd --train` aims at by default (`zstd.1` v1.6.0, `--maxdict`:
/// "default: 112640 bytes").
pub(crate) const DEFAULT_DICTIONARY_BYTES: usize = 112_640;

/// The d-mer sizes the COVER builder accepts: the zstd manual advises 6 to 8,
/// "occasionally up to 16" (`zstd.1` v1.6.0, `--train-cover`). Below 6, a d-mer is
/// shorter than what an offset into a dictionary of usual size costs to write.
pub(crate) const COVER_DMER_BYTES: core::ops::RangeInclusive<u32> = 6..=16;

/// The samples a dictionary is trained on, concatenated, each cut to its first
/// 128 KiB.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrainingSamples {
    bytes: Vec<u8>,
    /// Where each sample ends in `bytes` (exclusive), in order; empty samples are kept,
    /// so that a sample's index stays its index in the caller's list.
    sample_ends: Vec<usize>,
}

/// Why a dictionary cannot be trained.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainingError {
    /// No sample was given.
    NoSamples,
    /// The samples, each cut to its first 128 KiB, hold more than the training limit.
    TrainingSetTooLarge {
        /// The bytes the samples would hold.
        sample_bytes: u64,
        /// The largest training set, 2 GiB.
        limit_bytes: u64,
    },
    /// A parameter is outside the values its builder accepts.
    ParameterOutOfRange {
        /// Which parameter.
        parameter: TrainingParameter,
        /// The value given.
        value: u32,
        /// The smallest value accepted.
        smallest: u32,
        /// The largest value accepted.
        largest: u32,
    },
    /// The samples hold no d-mer: each is shorter than `dmer_bytes` (facebook/zstd#4710
    /// read past its sample buffer in this case; #4690 underflowed on a training part too
    /// small).
    NoDmer {
        /// The d-mer size.
        dmer_bytes: u32,
        /// The longest sample's training prefix.
        longest_sample_bytes: usize,
    },
    /// The dictionary size asked for cannot hold the header, the entropy tables, the
    /// repeat offsets and the shortest content.
    DictionaryTooSmall {
        /// The size asked for.
        requested_bytes: usize,
        /// The smallest size that holds them.
        needed_bytes: usize,
    },
    /// The content selected is shorter than a formatted dictionary's shortest
    /// (`dictionary_search::SMALLEST_CONTENT_BYTES`).
    ContentTooShort {
        /// The content's size.
        content_bytes: usize,
    },
    /// The dictionary's tables or repeat offsets cannot be written.
    Format(DictionaryFormatError),
}

/// The training parameters a [`TrainingError::ParameterOutOfRange`] can name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainingParameter {
    /// `k`, the bytes of a segment.
    SegmentBytes,
    /// `d`, the bytes of a d-mer.
    DmerBytes,
    /// `f`, the log of the number of fastCOVER's frequency counters.
    FrequencyLog,
    /// `accel`, fastCOVER's sampling of the d-mers it counts.
    Acceleration,
    /// `steps`, the segment sizes tried.
    Steps,
    /// `split`, the percentage of samples trained on.
    SplitPercent,
}

impl fmt::Display for TrainingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TrainingError::NoSamples => write!(formatter, "no training sample"),
            TrainingError::TrainingSetTooLarge {
                sample_bytes,
                limit_bytes,
            } => write!(
                formatter,
                "training samples hold {sample_bytes} bytes, above the limit of {limit_bytes}"
            ),
            TrainingError::ParameterOutOfRange {
                parameter,
                value,
                smallest,
                largest,
            } => write!(
                formatter,
                "training parameter {parameter:?} is {value}, outside {smallest} to {largest}"
            ),
            TrainingError::NoDmer {
                dmer_bytes,
                longest_sample_bytes,
            } => write!(
                formatter,
                "the samples are too short to learn from: the longest has {longest_sample_bytes} bytes, and {dmer_bytes} are the least"
            ),
            TrainingError::DictionaryTooSmall {
                requested_bytes,
                needed_bytes,
            } => write!(
                formatter,
                "a dictionary of {requested_bytes} bytes cannot hold its header and tables: {needed_bytes} needed"
            ),
            TrainingError::ContentTooShort { content_bytes } => write!(
                formatter,
                "the selected content has {content_bytes} bytes, too short for a dictionary"
            ),
            TrainingError::Format(error) => write!(formatter, "dictionary format: {error}"),
        }
    }
}

impl core::error::Error for TrainingError {}

impl TrainingSamples {
    /// The samples `samples`, each cut to its first 128 KiB.
    ///
    /// # Errors
    ///
    /// [`TrainingError::NoSamples`] for an empty list;
    /// [`TrainingError::TrainingSetTooLarge`] past 2 GiB, checked
    /// before anything is allocated.
    pub fn new(samples: &[&[u8]]) -> Result<TrainingSamples, TrainingError> {
        if samples.is_empty() {
            return Err(TrainingError::NoSamples);
        }
        let total_bytes = training_prefix_bytes(samples);
        if total_bytes > LARGEST_TRAINING_SET_BYTES {
            return Err(TrainingError::TrainingSetTooLarge {
                sample_bytes: u64::try_from(total_bytes).unwrap_or(u64::MAX),
                limit_bytes: u64::try_from(LARGEST_TRAINING_SET_BYTES).unwrap_or(u64::MAX),
            });
        }
        let mut bytes = Vec::with_capacity(total_bytes);
        let mut sample_ends = Vec::with_capacity(samples.len());
        for sample in samples {
            let prefix = sample.get(..LARGEST_SAMPLE_PREFIX_BYTES).unwrap_or(sample);
            bytes.extend_from_slice(prefix);
            sample_ends.push(bytes.len());
        }
        Ok(TrainingSamples { bytes, sample_ends })
    }

    /// The samples' training prefixes, concatenated.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// How many samples the set holds, empty ones included.
    #[must_use]
    pub fn sample_count(&self) -> usize {
        self.sample_ends.len()
    }

    /// The training prefix of sample `index`, if there is one.
    #[must_use]
    pub fn sample(&self, index: usize) -> Option<&[u8]> {
        let end = *self.sample_ends.get(index)?;
        let start = match index.checked_sub(1) {
            Some(previous) => *self.sample_ends.get(previous)?,
            None => 0,
        };
        self.bytes.get(start..end)
    }

    /// The longest sample's training prefix, in bytes.
    #[must_use]
    pub fn longest_sample_bytes(&self) -> usize {
        let mut longest_bytes = 0;
        let mut start = 0;
        for end in &self.sample_ends {
            longest_bytes = longest_bytes.max(end - start);
            start = *end;
        }
        longest_bytes
    }

    /// Where each sample ends in [`TrainingSamples::bytes`].
    pub(crate) fn sample_ends(&self) -> &[usize] {
        &self.sample_ends
    }
}

/// The bytes the samples' training prefixes hold, saturating (the limit refuses a
/// saturated sum).
fn training_prefix_bytes(samples: &[&[u8]]) -> usize {
    let mut total_bytes: usize = 0;
    for sample in samples {
        let prefix_bytes = sample.len().min(LARGEST_SAMPLE_PREFIX_BYTES);
        total_bytes = total_bytes.saturating_add(prefix_bytes);
    }
    total_bytes
}

/// The content COVER selects from `samples` for segments of `segment_bytes` and d-mers of
/// `dmer_bytes`, at most `content_bytes` long: the most valuable segments last, nearest
/// to the data a frame will compress, where offsets are shortest. The d-mers are told
/// apart exactly.
///
/// # Errors
///
/// [`TrainingError::ParameterOutOfRange`] for a d-mer outside [`COVER_DMER_BYTES`] or a
/// segment shorter than its d-mer; [`TrainingError::NoDmer`] when every sample is
/// shorter than a d-mer.
#[cfg(test)]
pub(crate) fn cover_content(
    samples: &TrainingSamples,
    segment_bytes: u32,
    dmer_bytes: u32,
    content_bytes: usize,
) -> Result<Vec<u8>, TrainingError> {
    let index = DmerIndex::exact(samples, dmer_bytes)?;
    index.content(segment_bytes, content_bytes)
}

/// The fastCOVER sampling of the counted d-mers: 1 to 10 (`zstd.1` v1.6.0,
/// `--train-fastcover`: "Requires that 0 < accel <= 10").
pub(crate) const FAST_COVER_ACCELERATION: core::ops::RangeInclusive<u32> = 1..=10;
/// The fastCOVER d-mer sizes (`zstd.1` v1.6.0: "Requires that d = 6 or d = 8").
pub(crate) const FAST_COVER_DMER_BYTES: [u32; 2] = [6, 8];
/// The fastCOVER frequency table logs (`zstd.1` v1.6.0: "Requires that 0 < f < 32").
pub(crate) const FAST_COVER_FREQUENCY_LOG: core::ops::RangeInclusive<u32> = 1..=31;

/// What fastCOVER is given beyond the segment and the d-mer: its frequency table and its
/// sampling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FastCoverCounting {
    /// `f`: the d-mers are hashed into `2^f` counters; two d-mers in one counter count
    /// as one (`zstd.1` v1.6.0, `--train-fastcover`).
    pub frequency_log: u32,
    /// `accel`: one d-mer occurrence in `accel` is counted, chosen by a hash of its
    /// position, as the frequencies are estimated from a sample in Liao et al. (section 3,
    /// "Reservoir Sampling"). 1 counts every occurrence.
    pub acceleration: u32,
}

/// The defaults of `zstd --train-fastcover`: `f` 20 and `accel` 1.
impl Default for FastCoverCounting {
    fn default() -> FastCoverCounting {
        FastCoverCounting {
            frequency_log: 20,
            acceleration: 1,
        }
    }
}

/// The content fastCOVER selects: as [`cover_content`], with the d-mers' frequencies
/// counted in `2^frequency_log` hashed counters from one occurrence in `acceleration`.
///
/// # Errors
///
/// [`TrainingError::ParameterOutOfRange`] for a d-mer other than 6 or 8, a frequency log
/// outside 1 to 31, an acceleration outside 1 to 10, or a segment shorter than its d-mer;
/// [`TrainingError::NoDmer`] when every sample is shorter than a d-mer.
#[cfg(test)]
pub(crate) fn fast_cover_content(
    samples: &TrainingSamples,
    segment_bytes: u32,
    dmer_bytes: u32,
    counting: FastCoverCounting,
    content_bytes: usize,
) -> Result<Vec<u8>, TrainingError> {
    let index = DmerIndex::hashed(samples, dmer_bytes, counting)?;
    index.content(segment_bytes, content_bytes)
}

/// The d-mers of a training set and their frequencies, counted once and shared by every
/// segment size tried.
#[derive(Debug, Clone)]
pub(crate) struct DmerIndex<'samples> {
    bytes: &'samples [u8],
    dmer_bytes: u32,
    keys: IndexKeys<'samples>,
    frequencies: Frequencies,
}

/// How the index tells d-mers apart.
#[derive(Debug, Clone)]
enum IndexKeys<'samples> {
    /// COVER: every distinct d-mer.
    Exact(ExactDmers),
    /// fastCOVER: hashed counters.
    Hashed(HashedDmers<'samples>),
}

impl<'samples> DmerIndex<'samples> {
    /// COVER's index of `samples` for d-mers of `dmer_bytes`.
    pub(crate) fn exact(
        samples: &'samples TrainingSamples,
        dmer_bytes: u32,
    ) -> Result<DmerIndex<'samples>, TrainingError> {
        check_range(TrainingParameter::DmerBytes, dmer_bytes, COVER_DMER_BYTES)?;
        let starts = dmer_starts(samples, dmer_bytes)?;
        let dmer_size = usize::try_from(dmer_bytes).unwrap_or(usize::MAX);
        let dmers = ExactDmers::number(samples.bytes(), &starts, dmer_size);
        let frequencies = sample_frequencies(&dmers, samples.sample_ends(), 1);
        Ok(DmerIndex {
            bytes: samples.bytes(),
            dmer_bytes,
            keys: IndexKeys::Exact(dmers),
            frequencies,
        })
    }

    /// fastCOVER's index of `samples` for d-mers of `dmer_bytes`, counted as `counting`
    /// says.
    pub(crate) fn hashed(
        samples: &'samples TrainingSamples,
        dmer_bytes: u32,
        counting: FastCoverCounting,
    ) -> Result<DmerIndex<'samples>, TrainingError> {
        check_fast_cover_dmer(dmer_bytes)?;
        check_range(
            TrainingParameter::FrequencyLog,
            counting.frequency_log,
            FAST_COVER_FREQUENCY_LOG,
        )?;
        check_range(
            TrainingParameter::Acceleration,
            counting.acceleration,
            FAST_COVER_ACCELERATION,
        )?;
        let starts = dmer_starts(samples, dmer_bytes)?;
        let dmer_size = usize::try_from(dmer_bytes).unwrap_or(usize::MAX);
        let counter_log = counter_log_for(counting.frequency_log, starts.count());
        let dmers = HashedDmers::new(samples.bytes(), starts, dmer_size, counter_log);
        let frequencies = sample_frequencies(&dmers, samples.sample_ends(), counting.acceleration);
        Ok(DmerIndex {
            bytes: samples.bytes(),
            dmer_bytes,
            keys: IndexKeys::Hashed(dmers),
            frequencies,
        })
    }

    /// How many counters the frequencies have.
    #[cfg(test)]
    fn key_count(&self) -> usize {
        self.frequencies.len()
    }

    /// The content selected for segments of `segment_bytes`, at most `content_bytes`
    /// long; the index's frequencies are left as they were.
    pub(crate) fn content(
        &self,
        segment_bytes: u32,
        content_bytes: usize,
    ) -> Result<Vec<u8>, TrainingError> {
        check_range(
            TrainingParameter::SegmentBytes,
            segment_bytes,
            self.dmer_bytes..=u32::MAX,
        )?;
        let parameters = SegmentParameters {
            segment_bytes: usize::try_from(segment_bytes).unwrap_or(usize::MAX),
            dmer_bytes: usize::try_from(self.dmer_bytes).unwrap_or(usize::MAX),
            content_bytes,
        };
        let mut frequencies = self.frequencies.clone();
        let content = match &self.keys {
            IndexKeys::Exact(dmers) => {
                select_content(self.bytes, dmers, &mut frequencies, parameters)
            }
            IndexKeys::Hashed(dmers) => {
                select_content(self.bytes, dmers, &mut frequencies, parameters)
            }
        };
        Ok(content)
    }
}

/// The log of the counters fastCOVER allocates: `frequency_log`, but no more than twice as many
/// counters as there are d-mers, since the others would stay empty. A small set with a large
/// `f` asked for 2^27 counters and their window counts, 1 GiB for five d-mers.
fn counter_log_for(frequency_log: u32, dmer_count: usize) -> u32 {
    let data_log = usize::BITS - dmer_count.leading_zeros() + 1;
    frequency_log.min(data_log)
}

fn check_fast_cover_dmer(dmer_bytes: u32) -> Result<(), TrainingError> {
    if FAST_COVER_DMER_BYTES.contains(&dmer_bytes) {
        return Ok(());
    }
    let [smallest, largest] = FAST_COVER_DMER_BYTES;
    Err(TrainingError::ParameterOutOfRange {
        parameter: TrainingParameter::DmerBytes,
        value: dmer_bytes,
        smallest,
        largest,
    })
}

fn check_range(
    parameter: TrainingParameter,
    value: u32,
    accepted: core::ops::RangeInclusive<u32>,
) -> Result<(), TrainingError> {
    if accepted.contains(&value) {
        return Ok(());
    }
    Err(TrainingError::ParameterOutOfRange {
        parameter,
        value,
        smallest: *accepted.start(),
        largest: *accepted.end(),
    })
}

/// Where the samples' d-mers start, refusing a set where there is none.
fn dmer_starts(samples: &TrainingSamples, dmer_bytes: u32) -> Result<DmerStarts, TrainingError> {
    let dmer_size = usize::try_from(dmer_bytes).unwrap_or(usize::MAX);
    let starts = DmerStarts::new(samples.bytes().len(), samples.sample_ends(), dmer_size);
    if starts.count() == 0 {
        return Err(TrainingError::NoDmer {
            dmer_bytes,
            longest_sample_bytes: samples.longest_sample_bytes(),
        });
    }
    Ok(starts)
}

#[cfg(test)]
mod tests {
    use super::{
        DmerIndex, FastCoverCounting, LARGEST_SAMPLE_PREFIX_BYTES, LARGEST_TRAINING_SET_BYTES,
        TrainingError, TrainingParameter, TrainingSamples, counter_log_for, cover_content,
        fast_cover_content,
    };

    /// Records sharing a template, as small files of one kind share their structure.
    fn templated_samples(count: usize) -> Vec<Vec<u8>> {
        let mut samples = Vec::new();
        for index in 0..count {
            let record = format!(
                "{{\"kind\":\"transaction\",\"version\":2,\"index\":{index},\"inputs\":[{{\"sequence\":4294967293}}],\"locktime\":0}}"
            );
            samples.push(record.into_bytes());
        }
        samples
    }

    fn as_slices(samples: &[Vec<u8>]) -> Vec<&[u8]> {
        samples.iter().map(Vec::as_slice).collect()
    }

    #[test]
    fn passing_cover_keeps_the_template_shared_by_every_sample() {
        let samples = templated_samples(200);
        let training = TrainingSamples::new(&as_slices(&samples)).unwrap();
        let content = cover_content(&training, 64, 8, 1024).unwrap();
        let text = String::from_utf8_lossy(&content);
        assert!(
            text.contains("\"inputs\":[{\"sequence\":4294967293}]"),
            "{text}"
        );
        assert!(content.len() <= 1024);
    }

    #[test]
    fn breaking_samples_shorter_than_a_dmer_are_refused_by_both_builders() {
        let samples: Vec<&[u8]> = vec![b"abcde", b"xyz", b""];
        let training = TrainingSamples::new(&samples).unwrap();
        let expected = TrainingError::NoDmer {
            dmer_bytes: 6,
            longest_sample_bytes: 5,
        };
        assert_eq!(cover_content(&training, 50, 6, 4096), Err(expected));
        let counting = FastCoverCounting {
            frequency_log: 20,
            acceleration: 1,
        };
        assert_eq!(
            fast_cover_content(&training, 50, 6, counting, 4096),
            Err(expected)
        );
    }

    /// Two gibibytes and one sample more, told from the sizes: one sample is lent again and again, and
    /// nothing is copied.
    #[test]
    fn breaking_a_training_set_above_its_limit_is_refused_before_it_is_copied() {
        let sample = vec![0; LARGEST_SAMPLE_PREFIX_BYTES];
        let one_too_many = LARGEST_TRAINING_SET_BYTES / LARGEST_SAMPLE_PREFIX_BYTES + 1;
        let samples = vec![sample.as_slice(); one_too_many];
        assert_eq!(
            TrainingSamples::new(&samples),
            Err(TrainingError::TrainingSetTooLarge {
                sample_bytes: (2 << 30) + (128 << 10),
                limit_bytes: 2 << 30,
            })
        );
    }

    #[test]
    fn breaking_an_empty_sample_list_and_out_of_range_parameters_are_refused() {
        assert_eq!(TrainingSamples::new(&[]), Err(TrainingError::NoSamples));
        let samples = templated_samples(10);
        let training = TrainingSamples::new(&as_slices(&samples)).unwrap();
        assert_eq!(
            cover_content(&training, 50, 5, 1024),
            Err(TrainingError::ParameterOutOfRange {
                parameter: TrainingParameter::DmerBytes,
                value: 5,
                smallest: 6,
                largest: 16,
            })
        );
        assert_eq!(
            cover_content(&training, 7, 8, 1024),
            Err(TrainingError::ParameterOutOfRange {
                parameter: TrainingParameter::SegmentBytes,
                value: 7,
                smallest: 8,
                largest: u32::MAX,
            })
        );
        let counting = FastCoverCounting {
            frequency_log: 20,
            acceleration: 11,
        };
        assert_eq!(
            fast_cover_content(&training, 50, 8, counting, 1024),
            Err(TrainingError::ParameterOutOfRange {
                parameter: TrainingParameter::Acceleration,
                value: 11,
                smallest: 1,
                largest: 10,
            })
        );
    }

    /// The fuzzing input that asked for 1 GiB: `f` 27 on ten bytes of samples.
    #[test]
    fn breaking_a_large_frequency_log_on_a_tiny_set_allocates_for_its_dmers_only() {
        let samples: Vec<&[u8]> = vec![b"`", b"J", b"JJJ", b"", b"J", b"JJJ"];
        let training = TrainingSamples::new(&samples).unwrap();
        let counting = FastCoverCounting {
            frequency_log: 27,
            acceleration: 5,
        };
        assert_eq!(
            fast_cover_content(&training, 54_603, 6, counting, 576),
            Err(TrainingError::NoDmer {
                dmer_bytes: 6,
                longest_sample_bytes: 3
            })
        );
        let longer: Vec<&[u8]> = vec![b"JJJJJJJJJJJJ"];
        let longer_training = TrainingSamples::new(&longer).unwrap();
        let index = DmerIndex::hashed(&longer_training, 6, counting).unwrap();
        // Seven d-mers: at most 2^(3 + 1) counters, not 2^27.
        assert!(index.key_count() <= 16, "{}", index.key_count());
        assert_eq!(counter_log_for(20, 10_000_000), 20);
    }

    #[test]
    fn neutral_bytes_past_a_samples_first_128_kib_change_nothing() {
        let mut long_sample = vec![b'a'; LARGEST_SAMPLE_PREFIX_BYTES];
        let cut = TrainingSamples::new(&[long_sample.as_slice()]).unwrap();
        long_sample.extend_from_slice(b"bytes that training never sees");
        let whole = TrainingSamples::new(&[long_sample.as_slice()]).unwrap();
        assert_eq!(cut, whole);
    }

    #[test]
    fn inverse_each_sample_is_read_back_from_the_concatenation() {
        let samples: Vec<&[u8]> = vec![b"first", b"", b"third sample"];
        let training = TrainingSamples::new(&samples).unwrap();
        for (index, sample) in samples.iter().enumerate() {
            assert_eq!(training.sample(index), Some(*sample));
        }
        assert_eq!(training.sample(samples.len()), None);
        assert_eq!(training.bytes(), b"firstthird sample");
    }

    #[test]
    fn derived_the_content_depends_only_on_the_samples_and_parameters() {
        let samples = templated_samples(300);
        let first = TrainingSamples::new(&as_slices(&samples)).unwrap();
        let copied: Vec<Vec<u8>> = samples.clone();
        let second = TrainingSamples::new(&as_slices(&copied)).unwrap();
        let counting = FastCoverCounting {
            frequency_log: 16,
            acceleration: 3,
        };
        assert_eq!(
            cover_content(&first, 100, 6, 2048).unwrap(),
            cover_content(&second, 100, 6, 2048).unwrap()
        );
        assert_eq!(
            fast_cover_content(&first, 100, 8, counting, 2048).unwrap(),
            fast_cover_content(&second, 100, 8, counting, 2048).unwrap()
        );
    }
}
