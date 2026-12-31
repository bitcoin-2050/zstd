// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! What the match finders share.
//!
//! Shared by every strategy: a match found (its length and distance back), a block's parse, the
//! common length of two positions, the code an offset is written with, resolved by the
//! decoder's own rule (`sequences::resolve_offset`) so that the encoder and the decoder always
//! agree on the repeat offsets, and the slide of stored positions for the streaming writer. The
//! strategies above the fast ones search through [`LongestMatchSearch`]: rows of recent
//! positions (`row_match_finder`) or a binary tree of suffixes (`binary_tree`). The hash chains
//! that served the lazy levels until the rows came were removed with them.

use alloc::vec::Vec;

use crate::block_literals::BlockLiterals;
use crate::sequences_encode::EncodedSequence;

/// Positions with no earlier position of the same hash.
pub(crate) const NO_POSITION: u32 = u32::MAX;
/// The finders read positions one word at a time.
pub(crate) const BYTES_PER_WORD: usize = 8;

/// A match: its length and its distance back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FoundMatch {
    pub(crate) length: u32,
    pub(crate) offset: u32,
}

/// What a block produced: its sequences and the literals they copy, in order.
#[derive(Debug, Default)]
pub(crate) struct BlockParse {
    pub(crate) sequences: Vec<EncodedSequence>,
    pub(crate) literals: BlockLiterals,
}

impl BlockParse {
    /// Empties the parse for the next block, keeping its capacity.
    pub(crate) fn clear(&mut self) {
        self.sequences.clear();
        self.literals.clear();
    }
}

/// Why a slide of a finder's positions was refused (the streaming writer slides its input
/// buffer and rebases the finders' tables, so that every decision is the one-shot one).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlideError {
    /// The amount is not a multiple of the ring's positions: every ring index would
    /// change, and the ring would no longer be the one-shot one.
    NotRingAligned {
        removed_bytes: usize,
        ring_positions: usize,
    },
    /// More bytes removed than positions indexed: the next position would be negative.
    PastIndexedPositions {
        removed_bytes: usize,
        next_to_insert: usize,
    },
}

/// Checks that `removed_bytes` keeps a ring of `ring_positions` in place and leaves the
/// next position to index at or after the buffer's new start.
pub(crate) fn check_slide(
    removed_bytes: usize,
    ring_positions: usize,
    next_to_insert: usize,
) -> Result<(), SlideError> {
    if !removed_bytes.is_multiple_of(ring_positions.max(1)) {
        return Err(SlideError::NotRingAligned {
            removed_bytes,
            ring_positions,
        });
    }
    if removed_bytes > next_to_insert {
        return Err(SlideError::PastIndexedPositions {
            removed_bytes,
            next_to_insert,
        });
    }
    Ok(())
}

/// Moves every stored position `removed_bytes` down; those before the buffer's new start
/// become [`NO_POSITION`] (they were farther than any window: a search would have refused
/// them for their distance, as it refuses an empty slot).
pub(crate) fn slide_positions(positions: &mut [u32], removed_bytes: usize) {
    let Ok(removed) = u32::try_from(removed_bytes) else {
        positions.fill(NO_POSITION);
        return;
    };
    for stored in positions {
        let is_kept = *stored != NO_POSITION && *stored >= removed;
        *stored = if is_kept {
            *stored - removed
        } else {
            NO_POSITION
        };
    }
}

/// A structure that indexes the positions of one input and finds, at a position, the
/// longest match with an earlier one.
pub(crate) trait LongestMatchSearch {
    /// Indexes every position before `end` not yet indexed, without searching.
    fn insert_up_to(&mut self, end: usize);

    /// The longest match at `position` (the positions before it indexed first), at least
    /// the structure's shortest match and at most `longest_allowed` long.
    fn best_match(&mut self, position: usize, longest_allowed: usize) -> Option<FoundMatch>;

    /// The same, when only a match of at least `shortest_wanted` bytes is of use: a structure
    /// may skip the candidates that cannot reach it. The longest match is the same when it
    /// reaches it, but for a search that stops at its sufficient length: a shorter candidate no
    /// longer stops it before a longer one (on Silesia's `xml`, a 745-byte match found where a
    /// 445-byte one, already beaten by a repeat match, stopped the search).
    fn best_match_at_least(
        &mut self,
        position: usize,
        longest_allowed: usize,
        shortest_wanted: usize,
    ) -> Option<FoundMatch> {
        let found = self.best_match(position, longest_allowed)?;
        if (found.length as usize) < shortest_wanted {
            return None;
        }
        Some(found)
    }
}

/// Positions inside a run that a structure passed over: each byte of a run is the one `period` before.
/// What it found where the run ends says what follows it, for all of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PassedRun {
    /// The first position passed over.
    pub(crate) first: usize,
    /// The first position after them, inserted as any other.
    pub(crate) tail_start: usize,
    /// Where the run ends, or the block.
    pub(crate) end: usize,
    pub(crate) period: usize,
}

/// A structure that gives every match of use at a position, for a parse that weighs them
/// all: each longer than the one before, one per offset code at most.
pub(crate) trait MatchCollector {
    /// Inserts the positions before `position` not yet inserted, then `position`, and
    /// appends its matches to `found`, none longer than `longest_allowed`. Returns the
    /// longest's length, 0 without a match.
    fn collect_matches(
        &mut self,
        position: usize,
        longest_allowed: usize,
        found: &mut Vec<FoundMatch>,
    ) -> usize;

    /// The first position from `position` on, before `end`, that may have a match; those
    /// passed over are inserted, or left out for good. `last_matched` is the last position
    /// that had one: a structure may pass over more positions at a time far from it.
    fn pass_unmatched(&mut self, position: usize, end: usize, last_matched: usize) -> usize;

    /// Leaves out for good the positions before `position` not yet inserted, but for a few: a
    /// far match covers them, and a structure whose insertions cost as much as its searches is
    /// spared them.
    fn leave_out_before(&mut self, position: usize);

    /// The run around `position`, if it was passed over: it is not searched, and has the matches of
    /// the run. None from a structure that passes over nothing.
    fn passed_run(&self, _position: usize) -> Option<PassedRun> {
        None
    }

    /// Whether the copy `offset` bytes back from `position` holds one byte before it too.
    fn holds_one_byte_before(&self, _position: usize, _offset: u32) -> bool {
        false
    }

    /// Whether each match is to be extended back over the positions before it: where the structure left
    /// positions out, the first ones of a copy may find nothing that the next ones do.
    fn is_to_extend_back(&self) -> bool {
        false
    }
}

/// The offset code of a new offset: the highest bit of its offset value, the offset
/// plus 3 (RFC 8878, 3.1.1.3.2.1.1).
#[inline]
pub(crate) fn offset_code(offset: u32) -> u32 {
    offset.saturating_add(3).ilog2()
}

/// Common length of the bytes of `input` at `earlier` and `position`, at most `longest`: eight
/// bytes compared at a time, the first difference found by its lowest set bit. Both runs are
/// cut to the length compared first, then walked as arrays of eight bytes (one bounds test per
/// match instead of two per word).
#[inline]
pub(crate) fn common_length(
    input: &[u8],
    earlier: usize,
    position: usize,
    longest: usize,
) -> usize {
    let earlier_bytes = input.get(earlier..).unwrap_or_default();
    let position_bytes = input.get(position..).unwrap_or_default();
    let compared = longest.min(earlier_bytes.len()).min(position_bytes.len());
    let earlier_bytes = earlier_bytes.get(..compared).unwrap_or_default();
    let position_bytes = position_bytes.get(..compared).unwrap_or_default();
    let (earlier_words, earlier_tail) = earlier_bytes.as_chunks::<BYTES_PER_WORD>();
    let (position_words, position_tail) = position_bytes.as_chunks::<BYTES_PER_WORD>();
    for (word_index, (earlier_word, position_word)) in
        earlier_words.iter().zip(position_words).enumerate()
    {
        let difference = u64::from_le_bytes(*earlier_word) ^ u64::from_le_bytes(*position_word);
        if difference != 0 {
            let equal_bytes = usize::try_from(difference.trailing_zeros() / u8::BITS).unwrap_or(0);
            return word_index * BYTES_PER_WORD + equal_bytes;
        }
    }
    let mut length = earlier_words.len() * BYTES_PER_WORD;
    for (earlier_byte, position_byte) in earlier_tail.iter().zip(position_tail) {
        if earlier_byte != position_byte {
            return length;
        }
        length += 1;
    }
    length
}

/// The eight bytes at `position`, little-endian; `None` when the input ends before.
#[inline]
pub(crate) fn word_at(input: &[u8], position: usize) -> Option<u64> {
    let bytes = input.get(position..)?.first_chunk::<BYTES_PER_WORD>()?;
    Some(u64::from_le_bytes(*bytes))
}

/// The four bytes at `position`, little-endian; `None` when the input ends before.
#[inline]
pub(crate) fn four_bytes_at(input: &[u8], position: usize) -> Option<u32> {
    let bytes = input.get(position..)?.first_chunk::<4>()?;
    Some(u32::from_le_bytes(*bytes))
}

/// The start and length of `found`, a match at `start`, extended back over the equal bytes
/// before it, no further than `earliest`: a search finds a match at the first position its
/// hash catches, which can be a few bytes into it (the "catch-up" of LZ77 parsers that hash
/// several bytes, such as LZ4HC's).
#[inline]
pub(crate) fn extended_back(
    input: &[u8],
    start: usize,
    found: FoundMatch,
    earliest: usize,
) -> (usize, u32) {
    let offset = found.offset as usize;
    let mut extended_start = start;
    let mut length = found.length;
    while extended_start > earliest && extended_start > offset {
        let before = extended_start - 1;
        let earlier_byte = input.get(before - offset);
        if earlier_byte.is_none() || earlier_byte != input.get(before) {
            break;
        }
        extended_start = before;
        length += 1;
    }
    (extended_start, length)
}

/// Whether the first `N` bytes at `earlier` and `position` are equal (`false` when either
/// has fewer): a cheap test that turns most candidates away before a full measure.
#[inline]
pub(crate) fn shares_first_bytes<const N: usize>(
    input: &[u8],
    earlier: usize,
    position: usize,
) -> bool {
    let earlier_bytes = input.get(earlier..).and_then(<[u8]>::first_chunk::<N>);
    let position_bytes = input.get(position..).and_then(<[u8]>::first_chunk::<N>);
    earlier_bytes.is_some() && earlier_bytes == position_bytes
}

/// The `offset_value` that writes `offset` after `literals_length` literals: a repeat
/// code (1 to 3) when the offset is one the decoder can repeat there (RFC 8878,
/// 3.1.1.5: with literals, the three repeat offsets; without, the second, the third and
/// the first minus one), else the offset plus 3.
#[inline]
pub(crate) fn offset_value_for(
    offset: u32,
    literals_length: u32,
    repeat_offsets: &[u32; 3],
) -> u32 {
    let [first, second, third] = *repeat_offsets;
    let usable = if literals_length > 0 {
        [first, second, third]
    } else {
        [second, third, first.saturating_sub(1)]
    };
    for (repeat_code, repeat_offset) in (1..).zip(usable) {
        if repeat_offset == offset {
            return repeat_code;
        }
    }
    offset.saturating_add(3)
}

/// The match length measured on arrays of eight bytes.
#[cfg(test)]
#[allow(
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod common_length_tests {
    use super::common_length;

    fn patterned(length: usize) -> Vec<u8> {
        (0..length)
            .map(|index| u8::try_from((index % 9) ^ (index / 61 % 4)).unwrap_or(0))
            .collect()
    }

    fn by_bytes(input: &[u8], earlier: usize, position: usize, longest: usize) -> usize {
        let mut length = 0;
        while length < longest
            && position + length < input.len()
            && earlier + length < input.len()
            && input[earlier + length] == input[position + length]
        {
            length += 1;
        }
        length
    }

    #[test]
    fn passing_equal_runs_are_measured_up_to_the_longest_length() {
        let input = vec![7_u8; 500];
        assert_eq!(common_length(&input, 10, 100, 77), 77);
        assert_eq!(common_length(&input, 10, 100, 400), 400);
    }

    #[test]
    fn breaking_positions_past_the_input_measure_nothing_and_never_panic() {
        let input = vec![7_u8; 50];
        assert_eq!(common_length(&input, 60, 10, 20), 0);
        assert_eq!(common_length(&input, 10, 60, 20), 0);
        assert_eq!(common_length(&input, 0, 40, 1_000), 10);
    }

    #[test]
    fn neutral_the_measure_is_the_byte_by_byte_rule() {
        let input = patterned(3_000);
        for position in (0..2_900).step_by(7) {
            for earlier in [0_usize, 9, 18, 61, 244, 549, 1_000] {
                for longest in [0_usize, 3, 8, 9, 31, 500] {
                    assert_eq!(
                        common_length(&input, earlier, position, longest),
                        by_bytes(&input, earlier, position, longest),
                        "{earlier} {position} {longest}"
                    );
                }
            }
        }
    }

    #[test]
    fn inverse_the_measure_is_the_same_from_either_side() {
        let input = patterned(2_000);
        for position in (0..1_900).step_by(11) {
            for earlier in [0_usize, 18, 244, 1_000] {
                assert_eq!(
                    common_length(&input, earlier, position, 300),
                    common_length(&input, position, earlier, 300)
                );
            }
        }
    }

    #[test]
    fn derived_the_measure_never_passes_the_longest_length_or_the_input() {
        let input = vec![1_u8; 300];
        for position in 0..300 {
            for longest in [0_usize, 5, 64, 1_000] {
                let length = common_length(&input, 0, position, longest);
                assert!(length <= longest && position + length <= input.len());
            }
        }
    }
}

/// The slide helpers every structure uses for the streaming writer.
#[cfg(test)]
mod slide_helper_tests {
    use super::{NO_POSITION, SlideError, check_slide, slide_positions};

    #[test]
    fn passing_positions_before_the_new_start_are_emptied_and_the_others_moved() {
        let mut positions = [0, 100, 4_095, 4_096, 9_000, NO_POSITION];
        slide_positions(&mut positions, 4_096);
        assert_eq!(
            positions,
            [NO_POSITION, NO_POSITION, NO_POSITION, 0, 4_904, NO_POSITION]
        );
    }

    #[test]
    fn breaking_a_slide_off_the_ring_or_past_the_indexed_positions_is_refused() {
        assert_eq!(
            check_slide(4_097, 4_096, 10_000),
            Err(SlideError::NotRingAligned {
                removed_bytes: 4_097,
                ring_positions: 4_096,
            })
        );
        assert_eq!(
            check_slide(12_288, 4_096, 10_000),
            Err(SlideError::PastIndexedPositions {
                removed_bytes: 12_288,
                next_to_insert: 10_000,
            })
        );
    }

    #[test]
    fn neutral_a_slide_of_nothing_keeps_every_position() {
        let original = [0, 7, 4_096, NO_POSITION];
        let mut positions = original;
        slide_positions(&mut positions, 0);
        assert_eq!(positions, original);
        assert_eq!(check_slide(0, 4_096, 0), Ok(()));
    }

    /// Two slides make one of their sum.
    #[test]
    fn inverse_two_slides_are_one_of_their_sum() {
        let original = [5, 4_100, 8_200, 20_000, NO_POSITION];
        let mut twice = original;
        slide_positions(&mut twice, 4_096);
        slide_positions(&mut twice, 8_192);
        let mut once = original;
        slide_positions(&mut once, 12_288);
        assert_eq!(twice, once);
    }

    /// An amount past every position empties them all, even one that does not fit the
    /// positions' type.
    #[test]
    fn derived_an_amount_past_every_position_empties_them_all() {
        let mut positions = [0, 1, u32::MAX - 1];
        slide_positions(&mut positions, usize::MAX);
        assert_eq!(positions, [NO_POSITION; 3]);
    }
}
