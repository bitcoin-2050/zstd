// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The direct table of three-byte matches, beside a finder that hashes more bytes: the
//! latest position of each three bytes, the only one near enough to be of use. A three-byte
//! match far back costs more bits than its literals.
//!
//! The binary trees of levels 18 to 22 have one, and the rows of the middle input sizes. The idea is the
//! small direct table of the LZMA SDK's `bt4` and `hc4` match finders, as its documentation
//! describes them (Igor Pavlov).

use alloc::vec::Vec;
use core::ops::Range;

use crate::match_finder::{
    FoundMatch, MatchCollector, NO_POSITION, common_length, slide_positions, word_at,
};
use crate::row_match_finder::{NOTHING, RowSearch};

/// The shortest match the table gives.
pub(crate) const SHORT_MATCH_BYTES: usize = 3;
const SHORT_MATCH_BITS: u32 = 3 * u8::BITS;
/// Buckets of the table at most, the latest position of each.
const MOST_SHORT_BUCKETS: usize = 1 << 16;
/// A 3-byte match farther than this costs more bits than its three literals would on
/// almost any data (an offset of 2^18 alone takes 18 extra bits): the table is not read past
/// it.
const SHORT_MATCH_REACH_BYTES: usize = 1 << 18;
/// A 64-bit odd multiplier with well-mixed bits (the 64-bit golden ratio), for hashing.
const HASH_MULTIPLIER: u64 = 0x9E37_79B9_7F4A_7C15;
/// Past `2^10` positions without a match, one position in two is looked at, past twice that
/// one in three, and so on (`RowSearch::pass_unmatched`).
const UNMATCHED_SKIP_STRENGTH: u32 = 10;

/// One look in the table.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ShortSearch<'input> {
    pub(crate) input: &'input [u8],
    pub(crate) position: usize,
    pub(crate) window_bytes: usize,
    pub(crate) longest_allowed: usize,
    /// A match this long is the other structure's to find, in the bucket of its first bytes:
    /// no more bytes are compared.
    pub(crate) too_long: usize,
}

/// Buckets of the table for a window: twice its positions, so that a frame of a few
/// kilobytes does not empty 256 KB for its few thousand positions; always a power of two.
pub(crate) fn short_buckets(window_bytes: usize) -> usize {
    let twice = window_bytes.min(MOST_SHORT_BUCKETS) * 2;
    twice.next_power_of_two().min(MOST_SHORT_BUCKETS)
}

/// Makes the search's position the latest of its three bytes in `heads`, and returns its
/// match with the one that was; of length 0 without one.
#[inline]
pub(crate) fn nearest_short_match(heads: &mut [u32], search: ShortSearch<'_>) -> FoundMatch {
    let ShortSearch {
        input, position, ..
    } = search;
    let Some(word) = word_at(input, position) else {
        return NOTHING;
    };
    let earlier = replace_head(heads, word, position);
    if earlier >= position || position - earlier > reach(search.window_bytes) {
        return NOTHING;
    }
    let compared = search.longest_allowed.min(search.too_long);
    let length = common_length(input, earlier, position, compared);
    if length < SHORT_MATCH_BYTES || length >= search.too_long {
        return NOTHING;
    }
    FoundMatch {
        length: u32::try_from(length).unwrap_or(u32::MAX),
        offset: u32::try_from(position - earlier).unwrap_or(u32::MAX),
    }
}

/// Makes `position`, whose first bytes are `word`'s, the latest of its three bytes; returns
/// the one before.
#[inline]
pub(crate) fn replace_head(heads: &mut [u32], word: u64, position: usize) -> usize {
    let head = heads.get_mut(bucket_of(word, heads.len()));
    let latest = u32::try_from(position).unwrap_or(NO_POSITION);
    head.map_or(NO_POSITION, |head| core::mem::replace(head, latest)) as usize
}

/// The bucket of `word`'s first three bytes in a table of `bucket_count`, a power of two.
#[inline]
fn bucket_of(word: u64, bucket_count: usize) -> usize {
    let mixed = (word << (u64::BITS - SHORT_MATCH_BITS)).wrapping_mul(HASH_MULTIPLIER);
    let index_bits = bucket_count.trailing_zeros();
    usize::try_from(mixed >> ((u64::BITS - index_bits) % u64::BITS)).unwrap_or(0)
}

#[inline]
fn reach(window_bytes: usize) -> usize {
    window_bytes.min(SHORT_MATCH_REACH_BYTES)
}

/// The table kept beside rows from frame to frame by a compressor, so that it is allocated
/// once; empty when the level asks for no short match.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct ShortMatchTable {
    heads: Vec<u32>,
}

impl ShortMatchTable {
    /// The table for a new frame, emptied.
    pub(crate) fn emptied(mut self, window_bytes: usize) -> ShortMatchTable {
        self.heads.clear();
        self.heads.resize(short_buckets(window_bytes), NO_POSITION);
        self
    }

    /// The table slid with the rows beside it, or a new one if it was not used.
    pub(crate) fn resumed(self, window_bytes: usize) -> ShortMatchTable {
        if self.heads.len() == short_buckets(window_bytes) {
            return self;
        }
        self.emptied(window_bytes)
    }

    /// Takes the content of `other`, keeping its own allocation.
    pub(crate) fn copy_from(&mut self, other: &ShortMatchTable) {
        self.heads.clone_from(&other.heads);
    }

    /// Makes each of `positions` in turn the latest of its three bytes, but for those too near
    /// the input's end to be read.
    pub(crate) fn insert_each(&mut self, input: &[u8], positions: Range<usize>) {
        for position in positions {
            let Some(word) = word_at(input, position) else {
                break;
            };
            replace_head(&mut self.heads, word, position);
        }
    }

    /// Makes the buckets of `positions` of `input` as they are in `kept`, copied from these before any of
    /// the positions was inserted.
    pub(crate) fn put_back(
        &mut self,
        kept: &ShortMatchTable,
        input: &[u8],
        positions: Range<usize>,
    ) {
        for position in positions {
            let Some(word) = word_at(input, position) else {
                break;
            };
            let bucket = bucket_of(word, self.heads.len());
            if let (Some(head), Some(kept_head)) =
                (self.heads.get_mut(bucket), kept.heads.get(bucket))
            {
                *head = *kept_head;
            }
        }
    }

    /// Moves every position `removed_bytes` down.
    pub(crate) fn slide(&mut self, removed_bytes: usize) {
        slide_positions(&mut self.heads, removed_bytes);
    }

    /// Whether `position`, whose first bytes are `word`'s, has a short match.
    #[inline]
    fn may_match(&self, input: &[u8], word: u64, position: usize, window_bytes: usize) -> bool {
        let bucket = bucket_of(word, self.heads.len());
        let head = self.heads.get(bucket).copied();
        let earlier = head.unwrap_or(NO_POSITION) as usize;
        let distance = position.wrapping_sub(earlier);
        let is_near = distance <= reach(window_bytes);
        let earlier_word = word_at(input, earlier).unwrap_or(!word);
        let is_shared = (earlier_word ^ word).trailing_zeros() >= SHORT_MATCH_BITS;
        is_near && is_shared
    }
}

/// Rows and the direct table, read together: the short match first, then the rows' longer
/// ones.
pub(crate) struct RowsAndShortMatches<'finder, 'rows, const TAG_BYTES: usize, const WIDTH: usize> {
    pub(crate) rows: &'finder mut RowSearch<'rows, TAG_BYTES, WIDTH>,
    pub(crate) short_matches: &'finder mut ShortMatchTable,
}

impl<const TAG_BYTES: usize, const WIDTH: usize> MatchCollector
    for RowsAndShortMatches<'_, '_, TAG_BYTES, WIDTH>
{
    #[inline]
    fn collect_matches(
        &mut self,
        position: usize,
        longest_allowed: usize,
        found: &mut Vec<FoundMatch>,
    ) -> usize {
        let search = ShortSearch {
            input: self.rows.input(),
            position,
            window_bytes: self.rows.window_bytes(),
            longest_allowed,
            too_long: self.rows.shortest_match(),
        };
        let short = nearest_short_match(&mut self.short_matches.heads, search);
        if short.length > 0 {
            found.push(short);
        }
        let longest = self.rows.collect_matches(position, longest_allowed, found);
        longest.max(short.length as usize)
    }

    /// The positions whose row holds no entry of their tag, and whose three bytes have no
    /// near copy.
    #[inline(never)]
    fn pass_unmatched(&mut self, position: usize, end: usize, last_matched: usize) -> usize {
        self.rows.insert_before(position);
        let input = self.rows.input();
        let window_bytes = self.rows.window_bytes();
        let mut position = position;
        while position < end {
            let Some(word) = word_at(input, position) else {
                break;
            };
            let slot = self.rows.slot_of(word);
            let has_short_match = self
                .short_matches
                .may_match(input, word, position, window_bytes);
            if has_short_match || self.rows.may_match(slot) {
                break;
            }
            self.rows.touch_ahead(position);
            self.rows.insert(position, slot);
            replace_head(&mut self.short_matches.heads, word, position);
            position += 1 + ((position - last_matched) >> UNMATCHED_SKIP_STRENGTH);
        }
        let position = position.min(end);
        self.rows.go_on_from(position);
        position
    }

    fn leave_out_before(&mut self, position: usize) {
        self.rows.leave_out_before(position);
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod tests {
    use super::{
        MOST_SHORT_BUCKETS, RowsAndShortMatches, SHORT_MATCH_REACH_BYTES, ShortMatchTable,
        ShortSearch, nearest_short_match,
    };
    use crate::match_finder::{FoundMatch, MatchCollector, NO_POSITION, offset_code};
    use crate::row_match_finder::{NOTHING, RowParameters, RowTables, Rows, with_width};

    const WINDOW_BYTES: usize = 1 << 16;
    const SHORTEST_IN_ROWS: usize = 5;

    /// `SplitMix64`'s output function (Steele, Lea, Flood, OOPSLA 2014): well-mixed words.
    fn split_mix(index: u64) -> u64 {
        let mut mixed = index.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^ (mixed >> 31)
    }

    /// Short words in a drawn order, a drawn byte between two: matches of 3 bytes and more.
    fn short_words(byte_count: usize) -> Vec<u8> {
        let words: [&[u8]; 6] = [b"abc", b"defg", b"hij", b"klmnop", b"qrs", b"tuvwxyz"];
        let mut bytes = Vec::with_capacity(byte_count + 16);
        let mut index = 0;
        while bytes.len() < byte_count {
            let draw = split_mix(index);
            bytes.extend_from_slice(words[usize::try_from(draw % 6).unwrap()]);
            bytes.push(draw.to_le_bytes()[7]);
            index += 1;
        }
        bytes.truncate(byte_count);
        bytes
    }

    fn rows_over(input: &[u8]) -> Rows<'_> {
        let parameters = RowParameters {
            hash_log: 14,
            search_attempts: 32,
            min_match: SHORTEST_IN_ROWS,
            sufficient_length: 300,
            window_bytes: WINDOW_BYTES,
            inserted_at_each_end: crate::row_match_finder::INSERTED_AT_EACH_END,
        };
        Rows::with_tables(input, parameters, RowTables::default())
    }

    /// What both structures give at every position not passed over, `None` where they pass.
    fn collected(input: &[u8]) -> Vec<Option<Vec<FoundMatch>>> {
        let mut rows = rows_over(input);
        let mut table = ShortMatchTable::default().emptied(WINDOW_BYTES);
        let mut by_position = vec![None; input.len()];
        with_width!(&mut rows, finder => finder.with_search(|search| {
            let mut both = RowsAndShortMatches {
                rows: search,
                short_matches: &mut table,
            };
            let mut position = 0;
            while position < input.len() {
                position = both.pass_unmatched(position, input.len(), position);
                if position == input.len() {
                    break;
                }
                let mut found = Vec::new();
                let allowed = (input.len() - position).min(100);
                let longest = both.collect_matches(position, allowed, &mut found);
                assert_eq!(found.last().map_or(0, |last| last.length as usize), longest);
                by_position[position] = Some(found);
                position += 1;
            }
        }));
        by_position
    }

    fn search_at(input: &[u8], position: usize) -> ShortSearch<'_> {
        ShortSearch {
            input,
            position,
            window_bytes: usize::MAX,
            longest_allowed: 100,
            too_long: SHORTEST_IN_ROWS,
        }
    }

    /// Three bytes, then a longer match farther back: both are given, the short one first.
    #[test]
    fn passing_a_short_match_comes_before_the_rows_longer_one() {
        let mut input = b"ABCDEFGH".to_vec();
        input.extend(1..=60_u8);
        input.extend_from_slice(b"ABC-");
        let position = input.len();
        input.extend_from_slice(b"ABCDEFGH........");
        let expected = vec![
            FoundMatch {
                length: 3,
                offset: 4,
            },
            FoundMatch {
                length: 8,
                offset: u32::try_from(position).unwrap(),
            },
        ];
        assert_eq!(collected(&input)[position], Some(expected));
    }

    /// No match two bytes long, past the reach, as long as the rows' own, or without eight
    /// bytes to read.
    #[test]
    fn breaking_matches_the_table_is_not_for_are_not_given() {
        let nearest_at_second_copy = |first: &[u8], gap: usize, second: &[u8]| {
            let mut input = first.to_vec();
            input.resize(first.len() + gap, b'.');
            let position = input.len();
            input.extend_from_slice(second);
            let mut heads = vec![NO_POSITION; MOST_SHORT_BUCKETS];
            nearest_short_match(&mut heads, search_at(&input, 0));
            nearest_short_match(&mut heads, search_at(&input, position))
        };
        let near = nearest_at_second_copy(b"abcd1234", 0, b"abcz5678");
        assert_eq!((near.length, near.offset), (3, 8));
        let two_bytes = nearest_at_second_copy(b"abcd1234", 0, b"abzz5678");
        assert_eq!(two_bytes, NOTHING);
        let five_bytes = nearest_at_second_copy(b"abcde234", 0, b"abcde678");
        assert_eq!(five_bytes, NOTHING);
        let at_the_reach = SHORT_MATCH_REACH_BYTES - 8;
        let far = nearest_at_second_copy(b"abcd1234", at_the_reach, b"abcz5678");
        assert_eq!(far.length, 3);
        let too_far = nearest_at_second_copy(b"abcd1234", at_the_reach + 1, b"abcz5678");
        assert_eq!(too_far, NOTHING);
        let cut_short = nearest_at_second_copy(b"abcd1234", 0, b"abcz567");
        assert_eq!(cut_short, NOTHING);
    }

    /// Without a match of three or four bytes, both together give what the rows give alone.
    #[test]
    fn neutral_the_rows_matches_are_theirs_whatever_the_table_adds() {
        let input = short_words(30_000);
        let mut rows = rows_over(&input);
        let mut checked = 0;
        with_width!(&mut rows, finder => finder.with_search(|alone| {
            for (position, both) in collected(&input).into_iter().enumerate() {
                let mut found = Vec::new();
                let allowed = (input.len() - position).min(100);
                alone.collect_matches(position, allowed, &mut found);
                let Some(both) = both else {
                    assert_eq!(found, Vec::new(), "position {position}");
                    continue;
                };
                let is_rows = |each: &FoundMatch| each.length as usize >= SHORTEST_IN_ROWS;
                let of_rows: Vec<FoundMatch> = both.into_iter().filter(is_rows).collect();
                assert_eq!(of_rows, found, "position {position}");
                checked += found.len();
            }
        }));
        assert!(checked > 10_000, "{checked}");
    }

    /// Slid, the table gives at every later position the match it gave before.
    #[test]
    fn inverse_a_slid_table_gives_the_same_matches() {
        const REMOVED_BYTES: usize = 9_000;
        let input = short_words(20_000);
        let mut table = ShortMatchTable::default().emptied(WINDOW_BYTES);
        for position in 0..12_000 {
            nearest_short_match(&mut table.heads, search_at(&input, position));
        }
        let mut slid = table.clone();
        slid.slide(REMOVED_BYTES);
        let mut slid = slid.resumed(WINDOW_BYTES);
        let rest = &input[REMOVED_BYTES..];
        for position in 12_000..19_000 {
            let expected = nearest_short_match(&mut table.heads, search_at(&input, position));
            let after = search_at(rest, position - REMOVED_BYTES);
            let found = nearest_short_match(&mut slid.heads, after);
            let is_kept = position - expected.offset as usize >= REMOVED_BYTES;
            assert_eq!(
                found,
                if is_kept { expected } else { NOTHING },
                "{position}"
            );
        }
    }

    /// Whatever the input, the matches given are real, longer and longer, and of offset
    /// codes that never fall; a position passed over has no copy of its three bytes near.
    #[test]
    fn derived_matches_are_real_and_grow_and_no_short_one_is_passed_over() {
        let input = short_words(20_000);
        let by_position = collected(&input);
        let mut heads = vec![NO_POSITION; MOST_SHORT_BUCKETS];
        for (position, found) in by_position.iter().enumerate() {
            let nearest = nearest_short_match(&mut heads, search_at(&input, position));
            let Some(found) = found else {
                assert_eq!(nearest, NOTHING, "position {position} passed over");
                continue;
            };
            for each in found {
                let (length, offset) = (each.length as usize, each.offset as usize);
                let earlier = &input[position - offset..position - offset + length];
                assert_eq!(earlier, &input[position..position + length]);
            }
            for pair in found.windows(2) {
                assert!(pair[1].length > pair[0].length, "position {position}");
                assert!(offset_code(pair[1].offset) >= offset_code(pair[0].offset));
            }
        }
    }
}
