// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! How far two places of the input agree, for the fast searches.
//!
//! What follows a match waits for its length, and its length for the bytes it copies. The counts
//! here are cut where the processor guesses well: sixteen bytes at once, which hold most matches,
//! then a word at a time; backwards, a byte at a time, since the first one mostly differs.
//! Counting backwards by words, or finding short lengths without a branch, made the search wait
//! for every length: 2 to 4 % more cycles at level 3.

/// Bytes read at once to place or compare a position.
pub(crate) const WORD_BYTES: usize = 8;
/// Bytes of two words at adjacent positions.
pub(crate) const TWO_WORDS_BYTES: usize = WORD_BYTES + 1;
/// Bytes compared at once at the start of a match.
const PAIR_BYTES: usize = 16;

/// No slice has a byte past this position: it takes nothing from those that have one.
const LARGEST_POSITION: usize = usize::MAX >> 1;

/// The bytes at `position`; `None` past the last whole chunk. The mask shows that the chunk's end does not
/// wrap: one comparison is left for each chunk, where the search made two.
#[expect(
    clippy::inline_always,
    reason = "inlined into the search, whose registers it shares"
)]
#[inline(always)]
fn chunk_at<const SIZE: usize>(bytes: &[u8], position: usize) -> Option<&[u8; SIZE]> {
    let start = position & LARGEST_POSITION;
    bytes.get(start..start + SIZE)?.first_chunk::<SIZE>()
}

/// The eight bytes at `position`, little-endian; `None` past the last whole word.
#[expect(
    clippy::inline_always,
    reason = "inlined into the search, whose registers it shares"
)]
#[inline(always)]
pub(crate) fn word_at(bytes: &[u8], position: usize) -> Option<u64> {
    let word = chunk_at::<WORD_BYTES>(bytes, position)?;
    Some(u64::from_le_bytes(*word))
}

/// The words at `position` and at the position after it: nine bytes, one test of the end.
#[expect(
    clippy::inline_always,
    reason = "inlined into the search, whose registers it shares"
)]
#[inline(always)]
pub(crate) fn two_words_at(bytes: &[u8], position: usize) -> Option<[u64; 2]> {
    let nine_bytes = chunk_at::<TWO_WORDS_BYTES>(bytes, position)?;
    Some([word_at(nine_bytes, 0)?, word_at(nine_bytes, 1)?])
}

/// The four bytes at `position`, little-endian.
#[expect(
    clippy::inline_always,
    reason = "inlined into the search, whose registers it shares"
)]
#[inline(always)]
pub(crate) fn half_word_at(bytes: &[u8], position: usize) -> Option<u32> {
    let half_word = chunk_at::<4>(bytes, position)?;
    Some(u32::from_le_bytes(*half_word))
}

/// The sixteen bytes at `position`, little-endian.
#[expect(
    clippy::inline_always,
    reason = "inlined into the search, whose registers it shares"
)]
#[inline(always)]
pub(crate) fn pair_at(bytes: &[u8], position: usize) -> Option<u128> {
    let pair = chunk_at::<PAIR_BYTES>(bytes, position)?;
    Some(u128::from_le_bytes(*pair))
}

/// How many of the first bytes of a word read are 0, `difference` being what two words differ by.
#[expect(
    clippy::inline_always,
    reason = "inlined into the search, whose registers it shares"
)]
#[inline(always)]
pub(crate) fn equal_bytes_of(difference: u64) -> usize {
    usize::try_from(difference.trailing_zeros() / u8::BITS).unwrap_or(0)
}

/// How many bytes agree from `earlier` and from `position` on, up to the end of `readable`.
#[expect(
    clippy::inline_always,
    reason = "inlined into the search, whose registers it shares"
)]
#[inline(always)]
pub(crate) fn equal_bytes(readable: &[u8], earlier: usize, position: usize) -> usize {
    let mut known_bytes = 0;
    let first_pairs = (pair_at(readable, position), pair_at(readable, earlier));
    if let (Some(ahead_pair), Some(behind_pair)) = first_pairs {
        let difference = ahead_pair ^ behind_pair;
        if difference != 0 {
            return usize::try_from(difference.trailing_zeros() / u8::BITS).unwrap_or(0);
        }
        known_bytes = PAIR_BYTES;
    }
    let ahead = readable.get(position..).unwrap_or_default();
    let behind = readable.get(earlier..).unwrap_or_default();
    let Some(behind) = behind.get(..ahead.len()) else {
        return 0;
    };
    equal_bytes_after(ahead, behind, known_bytes)
}

/// How many bytes of two runs of the same length agree, `known_bytes` being known to.
#[expect(
    clippy::inline_always,
    reason = "inlined into the search, whose registers it shares"
)]
#[inline(always)]
fn equal_bytes_after(ahead: &[u8], behind: &[u8], known_bytes: usize) -> usize {
    let mut length = known_bytes;
    while let (Some(ahead_word), Some(behind_word)) =
        (word_at(ahead, length), word_at(behind, length))
    {
        let difference = ahead_word ^ behind_word;
        if difference != 0 {
            return length + equal_bytes_of(difference);
        }
        length += WORD_BYTES;
    }
    while length < ahead.len() && ahead.get(length) == behind.get(length) {
        length += 1;
    }
    length
}

/// How many bytes agree just before `earlier` and `position`, no further back than `anchor`.
#[expect(
    clippy::inline_always,
    reason = "inlined into the search, whose registers it shares"
)]
#[inline(always)]
pub(crate) fn equal_bytes_before(
    readable: &[u8],
    earlier: usize,
    position: usize,
    anchor: usize,
) -> usize {
    let most = (position - anchor).min(earlier);
    let mut length = 0;
    while length < most && readable.get(earlier - length - 1) == readable.get(position - length - 1)
    {
        length += 1;
    }
    length
}

/// [`equal_bytes_before`], the last word before both places compared at once and the count cut to
/// the bytes allowed: up to eight bytes back, nothing is asked that depends on them.
#[expect(
    clippy::inline_always,
    reason = "inlined into the search, whose registers it shares"
)]
#[inline(always)]
pub(crate) fn equal_bytes_before_by_word(
    readable: &[u8],
    earlier: usize,
    position: usize,
    anchor: usize,
) -> usize {
    let most = position - anchor;
    if let Some(difference) = difference_before(readable, earlier, position) {
        let equal_bits = difference.leading_zeros();
        let equal = usize::try_from(equal_bits / u8::BITS).unwrap_or(0);
        if equal < WORD_BYTES || most <= WORD_BYTES {
            return equal.min(most);
        }
    }
    equal_bytes_before(readable, earlier, position, anchor)
}

/// What the words that end just before two places differ by; `None` within a word of the start.
#[expect(
    clippy::inline_always,
    reason = "inlined into the search, whose registers it shares"
)]
#[inline(always)]
fn difference_before(readable: &[u8], earlier: usize, position: usize) -> Option<u64> {
    let earlier_word = word_at(readable, earlier.checked_sub(WORD_BYTES)?)?;
    let position_word = word_at(readable, position.checked_sub(WORD_BYTES)?)?;
    Some(earlier_word ^ position_word)
}

#[cfg(test)]
mod tests {
    use super::{
        equal_bytes, equal_bytes_before, equal_bytes_before_by_word, equal_bytes_of, half_word_at,
        pair_at, two_words_at, word_at,
    };

    /// Two runs of `run_bytes` equal bytes, the second at `run_bytes + 1`, each after a byte of its
    /// own and before another.
    fn two_runs(run_bytes: usize) -> Vec<u8> {
        let run = (0..run_bytes).map(|index| u8::try_from(index % 200).unwrap_or(0));
        let mut bytes = vec![250];
        bytes.extend(run.clone());
        bytes.push(251);
        bytes.extend(run);
        bytes.push(252);
        bytes
    }

    #[test]
    fn passing_runs_of_every_length_are_counted_to_their_last_byte() {
        for run_bytes in 0..100 {
            let bytes = two_runs(run_bytes);
            assert_eq!(equal_bytes(&bytes, 1, run_bytes + 2), run_bytes);
            let after_first = 1 + run_bytes;
            let after_second = 2 * run_bytes + 2;
            let count = equal_bytes_before(&bytes, after_first, after_second, 0);
            assert_eq!(count, run_bytes);
        }
    }

    #[test]
    fn breaking_places_past_the_end_agree_on_nothing() {
        let bytes = [7; 20];
        assert_eq!(equal_bytes(&bytes, 0, 20), 0);
        assert_eq!(equal_bytes(&bytes, 0, 21), 0);
        assert_eq!(equal_bytes(&bytes, 5, 0), 0);
        assert_eq!(word_at(&bytes, 13), None);
        assert_eq!(half_word_at(&bytes, 17), None);
        assert_eq!(pair_at(&bytes, 5), None);
        assert_eq!(two_words_at(&bytes, 12), None);
        assert!(two_words_at(&bytes, 11).is_some());
    }

    #[test]
    fn neutral_what_surrounds_the_runs_changes_no_count() {
        for run_bytes in [0, 15, 16, 17, 40] {
            let mut bytes = two_runs(run_bytes);
            let end = bytes.len();
            bytes.extend([9; 50]);
            assert_eq!(
                equal_bytes(&bytes, 1, run_bytes + 2),
                equal_bytes(bytes.get(..end).unwrap_or_default(), 1, run_bytes + 2),
            );
        }
    }

    #[test]
    fn inverse_the_counts_both_ways_from_inside_a_run_make_the_run() {
        let bytes = two_runs(60);
        for inside in 0..=60 {
            let before = equal_bytes_before(&bytes, 1 + inside, 62 + inside, 0);
            let from_there = equal_bytes(&bytes, 1 + inside, 62 + inside);
            assert_eq!(before + from_there, 60, "from byte {inside}");
        }
    }

    /// Both counts before two places, at every distance from the start and from the anchor.
    #[test]
    fn neutral_the_count_by_word_is_the_count_by_bytes() {
        for run_bytes in 0..30 {
            let bytes = two_runs(run_bytes);
            for inside in 0..=run_bytes {
                let (earlier, position) = (1 + inside, run_bytes + 2 + inside);
                for anchor in 0..=position {
                    assert_eq!(
                        equal_bytes_before_by_word(&bytes, earlier, position, anchor),
                        equal_bytes_before(&bytes, earlier, position, anchor),
                        "{inside} of {run_bytes}, from {anchor}"
                    );
                }
            }
        }
    }

    #[test]
    fn derived_a_count_stops_at_the_end_and_at_the_anchor() {
        let bytes = [7; 90];
        for position in 1..90 {
            assert_eq!(equal_bytes(&bytes, 0, position), 90 - position);
            assert_eq!(
                equal_bytes_before(&bytes, 40, 89, position),
                (89 - position).min(40)
            );
        }
        for differing_byte in 0..8 {
            let difference = 1_u64 << (8 * differing_byte + 3);
            assert_eq!(equal_bytes_of(difference), differing_byte);
        }
    }
}
