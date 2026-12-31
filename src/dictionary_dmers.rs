// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The d-mers of a training set and their frequencies, the two ways the zstd manual's
//! builders count them (`zstd.1` v1.6.0, "DICTIONARY BUILDER"): COVER tells every d-mer
//! apart, fastCOVER hashes them into `2^f` counters, "considered as the same subsegment"
//! when two share one.
//!
//! A d-mer exists at every position where it lies inside one sample: one that would run from a
//! sample into the next is no data anyone compresses. Its frequency is the number of samples
//! that hold it, not the number of its occurrences: a dictionary serves what is common to many
//! inputs, and what repeats inside one input its frame finds without a dictionary. Our choice,
//! measured: on the small-file corpus, the COVER content judged by the C library at level 3 is
//! 0.8 % smaller with it than with occurrences (Liao et al. count occurrences, the zstd manual
//! says "frequencies").

use alloc::vec;
use alloc::vec::Vec;

/// The key a position without a d-mer has in [`ExactDmers`].
const NO_KEY: u32 = u32::MAX;
/// No sample yet holds a key (sample indexes are below 2^31: a sample holds a byte at
/// least, or is empty and never looked at).
const NO_SAMPLE: u32 = u32::MAX;
/// Bits in a word of [`DmerStarts`].
const BITS_PER_WORD: usize = u64::BITS as usize;
/// The longest d-mer read as one value (`dictionary_training::COVER_DMER_BYTES`).
const LARGEST_DMER_BYTES: usize = 16;
/// The bytes a fastCOVER d-mer is read from: one word, of which 6 or 8 bytes are kept.
const HASHED_WORD_BYTES: usize = 8;
/// Knuth's multiplicative hashing constant for 64-bit words, `2^64 / phi` rounded to odd
/// (The Art of Computer Programming, vol. 3, section 6.4): the top bits of the product
/// mix every byte of the d-mer.
const MULTIPLICATIVE_HASH: u64 = 0x9E37_79B9_7F4A_7C15;

/// The frequencies of the d-mers, indexed by key.
pub(crate) type Frequencies = Vec<u32>;

/// Where a d-mer starts: every position at least `dmer_bytes` before the end of its
/// sample.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DmerStarts {
    words: Vec<u64>,
    count: usize,
}

impl DmerStarts {
    /// The d-mer starts of `total_bytes` of samples ending at `sample_ends`.
    pub(crate) fn new(total_bytes: usize, sample_ends: &[usize], dmer_bytes: usize) -> DmerStarts {
        let mut starts = DmerStarts {
            words: vec![0; total_bytes.div_ceil(BITS_PER_WORD)],
            count: 0,
        };
        let mut sample_start = 0;
        for sample_end in sample_ends {
            let first_after_starts = sample_end.saturating_sub(dmer_bytes.saturating_sub(1));
            for position in sample_start..first_after_starts {
                starts.insert(position);
            }
            sample_start = *sample_end;
        }
        starts
    }

    fn insert(&mut self, position: usize) {
        if let Some(word) = self.words.get_mut(position / BITS_PER_WORD) {
            *word |= 1 << (position % BITS_PER_WORD);
            self.count += 1;
        }
    }

    /// Whether a d-mer starts at `position`.
    pub(crate) fn contains(&self, position: usize) -> bool {
        let Some(word) = self.words.get(position / BITS_PER_WORD) else {
            return false;
        };
        word & (1 << (position % BITS_PER_WORD)) != 0
    }

    /// How many d-mers the samples hold.
    pub(crate) fn count(&self) -> usize {
        self.count
    }

    /// The d-mer starts, in increasing order.
    pub(crate) fn positions(&self) -> impl Iterator<Item = usize> + '_ {
        let bit_count = self.words.len() * BITS_PER_WORD;
        (0..bit_count).filter(|position| self.contains(*position))
    }
}

/// How a segment search finds the counter of the d-mer at a position.
pub(crate) trait DmerKeys {
    /// The index in the frequencies of the d-mer starting at `position`, if one does.
    fn key_at(&self, position: usize) -> Option<usize>;

    /// How many counters the frequencies have.
    fn key_count(&self) -> usize;
}

/// COVER's d-mers: each distinct d-mer has its own key, numbered in the order of the
/// d-mers' values, so that the keys depend on the bytes only.
#[derive(Debug, Clone)]
pub(crate) struct ExactDmers {
    keys: Vec<u32>,
    key_count: usize,
}

impl ExactDmers {
    /// The keys of the d-mers of `bytes` starting at `starts`. The positions are sorted by
    /// their d-mer's value; equal values form one key.
    pub(crate) fn number(bytes: &[u8], starts: &DmerStarts, dmer_bytes: usize) -> ExactDmers {
        // A training set holds less than 2^32 bytes (`LARGEST_TRAINING_SET_BYTES`).
        let mut positions: Vec<u32> = starts
            .positions()
            .filter_map(|position| u32::try_from(position).ok())
            .collect();
        positions
            .sort_unstable_by_key(|position| dmer_value(bytes, widened(*position), dmer_bytes));
        let mut keys = vec![NO_KEY; bytes.len()];
        let mut key_count: u32 = 0;
        let mut previous_value = None;
        for position in positions {
            let value = dmer_value(bytes, widened(position), dmer_bytes);
            if previous_value != Some(value) {
                key_count += 1;
                previous_value = Some(value);
            }
            if let Some(slot) = keys.get_mut(widened(position)) {
                *slot = key_count - 1;
            }
        }
        let key_count = usize::try_from(key_count).unwrap_or(usize::MAX);
        ExactDmers { keys, key_count }
    }
}

fn widened(position: u32) -> usize {
    usize::try_from(position).unwrap_or(usize::MAX)
}

impl DmerKeys for ExactDmers {
    fn key_at(&self, position: usize) -> Option<usize> {
        let key = *self.keys.get(position)?;
        if key == NO_KEY {
            return None;
        }
        usize::try_from(key).ok()
    }

    fn key_count(&self) -> usize {
        self.key_count
    }
}

/// The d-mer at `position` as one number, its bytes in order (big-endian), so that equal
/// d-mers have equal values and distinct ones distinct values.
fn dmer_value(bytes: &[u8], position: usize, dmer_bytes: usize) -> u128 {
    let mut word = [0_u8; LARGEST_DMER_BYTES];
    let dmer = bytes
        .get(position..position.saturating_add(dmer_bytes))
        .unwrap_or_default();
    if let Some(destination) = word.get_mut(..dmer.len()) {
        destination.copy_from_slice(dmer);
    }
    u128::from_be_bytes(word)
}

/// fastCOVER's d-mers: a d-mer's key is the top `frequency_log` bits of its hash.
#[derive(Debug, Clone)]
pub(crate) struct HashedDmers<'samples> {
    bytes: &'samples [u8],
    starts: DmerStarts,
    kept_bits_mask: u64,
    frequency_log: u32,
}

impl<'samples> HashedDmers<'samples> {
    /// The d-mers of `bytes` at `starts`, of 6 or 8 bytes, hashed into
    /// `2^frequency_log` counters (`frequency_log` 1 to 31).
    pub(crate) fn new(
        bytes: &'samples [u8],
        starts: DmerStarts,
        dmer_bytes: usize,
        frequency_log: u32,
    ) -> HashedDmers<'samples> {
        let kept_bits = u32::try_from(dmer_bytes * 8).unwrap_or(u64::BITS);
        let kept_bits_mask = u64::MAX.checked_shr(u64::BITS - kept_bits).unwrap_or(0);
        HashedDmers {
            bytes,
            starts,
            kept_bits_mask,
            frequency_log,
        }
    }

    fn hash_at(&self, position: usize) -> usize {
        let mut word = [0_u8; HASHED_WORD_BYTES];
        let available = self.bytes.get(position..).unwrap_or_default();
        let copied_bytes = available.len().min(HASHED_WORD_BYTES);
        if let (Some(destination), Some(source)) =
            (word.get_mut(..copied_bytes), available.get(..copied_bytes))
        {
            destination.copy_from_slice(source);
        }
        let dmer = u64::from_le_bytes(word) & self.kept_bits_mask;
        let hash = dmer.wrapping_mul(MULTIPLICATIVE_HASH) >> (u64::BITS - self.frequency_log);
        usize::try_from(hash).unwrap_or(0)
    }
}

impl DmerKeys for HashedDmers<'_> {
    fn key_at(&self, position: usize) -> Option<usize> {
        if !self.starts.contains(position) {
            return None;
        }
        Some(self.hash_at(position))
    }

    fn key_count(&self) -> usize {
        1 << self.frequency_log
    }
}

/// The frequency of each key: how many samples (ending at `sample_ends`) hold it, from
/// one occurrence in `acceleration` (1 looks at every one).
pub(crate) fn sample_frequencies(
    dmers: &impl DmerKeys,
    sample_ends: &[usize],
    acceleration: u32,
) -> Frequencies {
    let mut frequencies = vec![0_u32; dmers.key_count()];
    let mut last_holder = vec![NO_SAMPLE; dmers.key_count()];
    let mut sample_start = 0;
    for (sample_index, sample_end) in sample_ends.iter().enumerate() {
        let holder = u32::try_from(sample_index).unwrap_or(NO_SAMPLE);
        for position in sample_start..*sample_end {
            if !is_sampled(position, acceleration) {
                continue;
            }
            let Some(key) = dmers.key_at(position) else {
                continue;
            };
            let (Some(last), Some(frequency)) =
                (last_holder.get_mut(key), frequencies.get_mut(key))
            else {
                continue;
            };
            if *last != holder {
                *last = holder;
                *frequency = frequency.saturating_add(1);
            }
        }
        sample_start = *sample_end;
    }
    frequencies
}

/// Whether the occurrence at `position` is counted under `acceleration`: a fixed hash of
/// the position, so that periodic data is sampled evenly and the choice never depends on
/// anything but the position.
fn is_sampled(position: usize, acceleration: u32) -> bool {
    if acceleration <= 1 {
        return true;
    }
    let mixed = split_mix(u64::try_from(position).unwrap_or(u64::MAX));
    mixed.is_multiple_of(u64::from(acceleration))
}

/// The finalizer of `SplitMix64` (Steele, Lea and Flood, "Fast Splittable Pseudorandom
/// Number Generators", OOPSLA 2014): a fixed bijection of 64-bit words whose outputs look
/// independent for consecutive inputs.
pub(crate) fn split_mix(value: u64) -> u64 {
    let mut mixed = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    mixed ^ (mixed >> 31)
}

#[cfg(test)]
mod tests {
    use super::{DmerKeys, DmerStarts, ExactDmers, HashedDmers, is_sampled, sample_frequencies};

    #[test]
    fn passing_equal_dmers_share_a_key() {
        let bytes = b"abcdefXabcdefYabcdef";
        let starts = DmerStarts::new(bytes.len(), &[bytes.len()], 6);
        let dmers = ExactDmers::number(bytes, &starts, 6);
        let first = dmers.key_at(0).unwrap();
        assert_eq!(dmers.key_at(7), Some(first));
        assert_eq!(dmers.key_at(14), Some(first));
        assert_ne!(dmers.key_at(1), Some(first));
    }

    #[test]
    fn passing_a_dmer_counts_once_per_sample_holding_it() {
        let bytes = b"abcdefabcdefabcdefXXzzzzzz";
        let sample_ends = [12, 20, 26];
        let starts = DmerStarts::new(bytes.len(), &sample_ends, 6);
        let dmers = ExactDmers::number(bytes, &starts, 6);
        let frequencies = sample_frequencies(&dmers, &sample_ends, 1);
        assert_eq!(frequencies[dmers.key_at(0).unwrap()], 2);
        assert_eq!(frequencies[dmers.key_at(20).unwrap()], 1);
    }

    #[test]
    fn breaking_no_dmer_runs_from_one_sample_into_the_next() {
        let bytes = b"abcdefghij";
        let starts = DmerStarts::new(bytes.len(), &[4, 10], 3);
        let expected_starts = [0, 1, 4, 5, 6, 7];
        let found: Vec<usize> = starts.positions().collect();
        assert_eq!(found, expected_starts);
        assert_eq!(starts.count(), expected_starts.len());
        let dmers = ExactDmers::number(bytes, &starts, 3);
        assert_eq!(dmers.key_at(2), None);
        assert_eq!(dmers.key_at(3), None);
        assert_eq!(dmers.key_at(8), None);
    }

    #[test]
    fn neutral_acceleration_one_looks_at_every_occurrence() {
        let bytes = b"0123456789abcdef0123456789abcdef";
        let sample_ends = [16, 32];
        let starts = DmerStarts::new(bytes.len(), &sample_ends, 8);
        let dmers = HashedDmers::new(bytes, starts.clone(), 8, 12);
        let frequencies = sample_frequencies(&dmers, &sample_ends, 1);
        // Both samples hold the same nine d-mers.
        assert_eq!(
            frequencies
                .iter()
                .filter(|frequency| **frequency == 2)
                .count(),
            9
        );
        assert!((0..bytes.len()).all(|position| is_sampled(position, 1)));
    }

    #[test]
    fn inverse_a_six_byte_dmer_ignores_the_two_bytes_after_it() {
        let bytes = b"abcdef12abcdef34";
        let starts = DmerStarts::new(bytes.len(), &[bytes.len()], 6);
        let dmers = HashedDmers::new(bytes, starts.clone(), 6, 20);
        assert_eq!(dmers.key_at(0), dmers.key_at(8));
        let eight_byte = HashedDmers::new(bytes, starts, 8, 20);
        assert_ne!(eight_byte.key_at(0), eight_byte.key_at(8));
    }

    #[test]
    fn derived_keys_depend_on_the_dmer_values_only() {
        let bytes = b"zzzzzzaaaaaazzzzzzaaaaaa";
        let starts = DmerStarts::new(bytes.len(), &[bytes.len()], 6);
        let dmers = ExactDmers::number(bytes, &starts, 6);
        // "aaaaaa" sorts before "zzzzzz": the keys are numbered in the values' order.
        let all_a = dmers.key_at(6).unwrap();
        let all_z = dmers.key_at(0).unwrap();
        assert!(all_a < all_z);
        let frequencies = sample_frequencies(&dmers, &[bytes.len()], 1);
        assert_eq!(frequencies.len(), dmers.key_count());
        let sampled = (0..10_000)
            .filter(|position| is_sampled(*position, 4))
            .count();
        assert!((2_000..3_000).contains(&sampled), "{sampled}");
    }
}
