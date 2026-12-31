// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Greedy and lazy parsing over rows of recent positions (`greedy`, `lazy`, `lazy2`).
//!
//! The parse of `lazy_parser`, with the same worth of a match, written for what rows can do
//! that a tree of suffixes cannot:
//!
//! - **the run of positions where nothing matches is one tight loop** ([`RowSearch::pass_dull_positions`]):
//!   two positions in three of a Bitcoin block, whose hashes, keys and signatures repeat
//!   nothing;
//! - **the look ahead is one search through the end of the match in hand** instead of one
//!   search per position ahead ([`RowParse::better_through_the_end`]). A match that starts a
//!   position or two further on is worth more only if it ends further too: it must then share
//!   the bytes around that end, whose row holds their earlier copies. LZ4HC looks for a "wider"
//!   match from near the end of the one in hand (Yann Collet, "LZ4 HC", its documented parser:
//!   the idea); its use in a lazy parse and its bounds are this crate's own. Level 9 on the
//!   Silesia corpus: a third fewer searches, the same size.

use crate::fast_match_finder::append_literals_wide;
use crate::lazy_parser::{
    LAZY_PENALTY_QUARTER_BYTES, LazyParameters, match_gain, repeat_match,
    shortest_new_match_beating, usable_repeat_offsets,
};
use crate::match_finder::{BlockParse, FoundMatch, extended_back, word_at};
use crate::row_match_finder::{CandidateSearch, DullRun, RowSearch, RowSlot};
use crate::sequences::resolve_offset;
use crate::sequences_encode::EncodedSequence;

/// A search needs eight readable bytes at its position.
const BYTES_PER_WORD: usize = 8;
/// The search through an end reads the row of the bytes that start this far before it: of
/// the five hashed, three belong to the match in hand and two are past it. One past it
/// finds a little more on Bitcoin blocks (0.02 %) and less on the Silesia corpus (0.03 %).
const HASHED_BEFORE_THE_END: usize = 3;

/// How a block is parsed over rows (set by the level).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RowParseParameters {
    /// What every lazy parse has: its depth is how far after a match the look through its
    /// end may start.
    pub(crate) lazy: LazyParameters,
    /// After a match no longer than this, when nothing better goes through its end, the next
    /// position is searched on its own: 0 never does.
    pub(crate) longest_searched_after: u32,
}

/// A match of a block: where it starts, how long, and the value that writes its offset
/// after the literals before it (RFC 8878, 3.1.1.5: 1 to 3 for a repeat offset, else the
/// offset plus 3). It fits two registers, and its worth needs nothing else.
#[derive(Debug, Clone, Copy)]
struct RowMatch {
    start: usize,
    length: u32,
    offset_value: u32,
}

impl RowMatch {
    #[inline]
    fn gain(self) -> i64 {
        match_gain(self.length as usize, self.offset_value)
    }

    #[inline]
    fn end(self) -> usize {
        self.start + self.length as usize
    }

    /// Whether this match, which starts further on, is worth more than `chosen`, counting a
    /// literal's penalty per position deferred.
    #[inline]
    fn is_worth_more_than(self, chosen: RowMatch) -> bool {
        let deferred = i64::try_from(self.start - chosen.start).unwrap_or(i64::MAX);
        self.gain() > chosen.gain() + LAZY_PENALTY_QUARTER_BYTES * deferred
    }
}

/// The value that writes `offset` where `usable` are the usable repeat offsets, in the order
/// of their codes.
#[inline]
fn value_of_offset(offset: u32, usable: [u32; 3]) -> u32 {
    let [first, second, third] = usable;
    if offset == first {
        return 1;
    }
    if offset == second {
        return 2;
    }
    if offset == third {
        return 3;
    }
    offset.saturating_add(3)
}

/// The offset that `offset_value` writes ([`value_of_offset`] undone).
#[inline]
fn offset_of_value(offset_value: u32, usable: [u32; 3]) -> u32 {
    let [first, second, third] = usable;
    match offset_value {
        1 => first,
        2 => second,
        3 => third,
        new_offset => new_offset.saturating_sub(3),
    }
}

/// The part of a block after the last sequence written.
#[derive(Debug, Clone, Copy)]
struct Unwritten {
    /// Where its literals start.
    anchor: usize,
    /// The repeat offsets the decoder holds there.
    repeat_offsets: [u32; 3],
}

impl Unwritten {
    /// The repeat offsets usable by a match at `start`.
    #[inline]
    fn usable_offsets(&self, start: usize) -> [u32; 3] {
        usable_repeat_offsets(start - self.anchor, &self.repeat_offsets)
    }
}

/// One block's parse over rows.
pub(crate) struct RowParse<'parse, 'rows, const TAG_BYTES: usize, const WIDTH: usize> {
    pub(crate) search: &'parse mut RowSearch<'rows, TAG_BYTES, WIDTH>,
    pub(crate) input: &'parse [u8],
    pub(crate) parameters: RowParseParameters,
    pub(crate) block_start: usize,
    pub(crate) block_end: usize,
}

impl<const TAG_BYTES: usize, const WIDTH: usize> RowParse<'_, '_, TAG_BYTES, WIDTH> {
    /// Parses the block into `parse` (emptied first), updating the repeat offsets as the
    /// decoder will.
    pub(crate) fn parse_into(&mut self, repeat_offsets: &mut [u32; 3], parse: &mut BlockParse) {
        parse.clear();
        self.search.insert_before(self.block_start);
        let mut unwritten = Unwritten {
            anchor: self.block_start,
            repeat_offsets: *repeat_offsets,
        };
        while let Some(first) = self.first_match(unwritten) {
            let chosen = self.lazy_choice(first, unwritten);
            let caught_up = self.caught_up(chosen, unwritten);
            unwritten = self.write(caught_up, unwritten, parse);
        }
        let tail = self.input.get(unwritten.anchor..self.block_end);
        parse.literals.extend_from_slice(tail.unwrap_or_default());
        self.search.insert_before(self.block_end);
        *repeat_offsets = unwritten.repeat_offsets;
    }

    /// The best match at the first position that has one; every position up to it is
    /// inserted, but for those stepped over in a long run of literals (mostly
    /// incompressible bytes, which later positions will not repeat).
    #[inline]
    fn first_match(&mut self, unwritten: Unwritten) -> Option<RowMatch> {
        let last_match_start = self.block_end.saturating_sub(BYTES_PER_WORD);
        let mut position = unwritten.anchor;
        while position < last_match_start {
            let slot = self.search.slot_of(word_at(self.input, position)?);
            self.search.touch_ahead(position);
            let best = self.best_match(position, slot, unwritten.usable_offsets(position));
            self.search.insert(position, slot);
            self.search.go_on_from(position + 1);
            if best.length > 0 {
                return Some(best);
            }
            position = self.search.pass_dull_positions(DullRun {
                position: position + 1,
                end: last_match_start,
                anchor: unwritten.anchor,
                repeat_offsets: unwritten.repeat_offsets,
                skip_strength: self.parameters.lazy.skip_strength,
            });
        }
        None
    }

    /// The best of the repeat matches and the row's longest match at `position`, of length
    /// 0 if there is none.
    #[inline]
    fn best_match(&self, position: usize, slot: RowSlot, usable_offsets: [u32; 3]) -> RowMatch {
        let repeat = self.repeat_match(position, usable_offsets);
        if !self.search.may_match(slot) {
            return repeat;
        }
        let repeat_gain = (repeat.length > 0).then(|| repeat.gain());
        let search = CandidateSearch {
            start: position,
            row_distance: 0,
            longest_allowed: self.block_end - position,
            shortest_wanted: shortest_new_match_beating(repeat_gain),
        };
        let found = self.search.longest_match(slot, search);
        if found.length == 0 {
            return repeat;
        }
        let longest = RowMatch {
            start: position,
            length: found.length,
            offset_value: value_of_offset(found.offset, usable_offsets),
        };
        if Some(longest.gain()) > repeat_gain {
            return longest;
        }
        repeat
    }

    /// The longest repeat match at `position`, of length 0 if there is none.
    #[inline]
    fn repeat_match(&self, position: usize, usable_offsets: [u32; 3]) -> RowMatch {
        let longest_allowed = self.block_end - position;
        let candidate = repeat_match(
            self.input,
            position,
            longest_allowed,
            usable_offsets,
            &self.parameters.lazy,
        );
        let (length, offset_value) = candidate.map_or((0, 1), |repeat| {
            let length = u32::try_from(repeat.length).unwrap_or(u32::MAX);
            (length, repeat.offset_value)
        });
        RowMatch {
            start: position,
            length,
            offset_value,
        }
    }

    /// Lazy evaluation: moves to a match at one of the next `lazy_depth` positions while one
    /// is worth more, counting a literal's penalty per position deferred.
    #[inline]
    fn lazy_choice(&self, first: RowMatch, unwritten: Unwritten) -> RowMatch {
        let mut chosen = first;
        while (chosen.length as usize) < self.parameters.lazy.sufficient_length {
            let ahead = self
                .better_repeat_ahead(chosen, unwritten)
                .or_else(|| self.better_through_the_end(chosen, unwritten))
                .or_else(|| self.better_next_match(chosen, unwritten));
            let Some(better) = ahead else {
                break;
            };
            chosen = better;
        }
        chosen
    }

    /// The first repeat match of the next `lazy_depth` positions worth more than `chosen`.
    #[inline]
    fn better_repeat_ahead(&self, chosen: RowMatch, unwritten: Unwritten) -> Option<RowMatch> {
        let last_start = chosen.start + usize::from(self.parameters.lazy.lazy_depth);
        for start in chosen.start + 1..=last_start.min(self.block_end) {
            let repeat = self.repeat_match(start, unwritten.repeat_offsets);
            if repeat.length > 0 && repeat.is_worth_more_than(chosen) {
                return Some(repeat);
            }
        }
        None
    }

    /// One search for a match worth more than `chosen` that starts at most `lazy_depth`
    /// positions after it and ends past it: the earlier copies of the bytes around
    /// `chosen`'s end, measured from the last of those positions, then extended back
    /// towards the first. Without the bound on the start, a match far into `chosen` won
    /// over it for literals that `chosen` covers (`samba` of the Silesia corpus 2 % larger).
    #[inline]
    fn better_through_the_end(&self, chosen: RowMatch, unwritten: Unwritten) -> Option<RowMatch> {
        let lazy_depth = usize::from(self.parameters.lazy.lazy_depth);
        if lazy_depth == 0 {
            return None;
        }
        let first_start = chosen.start + 1;
        let through = first_start.max(chosen.end().saturating_sub(HASHED_BEFORE_THE_END));
        if through + BYTES_PER_WORD >= self.block_end {
            return None;
        }
        let slot = self.search.slot_of(word_at(self.input, through)?);
        if !self.search.may_match(slot) {
            return None;
        }
        let last_start = through.min(chosen.start + lazy_depth);
        let search = CandidateSearch {
            start: last_start,
            row_distance: through - last_start,
            longest_allowed: self.block_end - last_start,
            shortest_wanted: shortest_new_match_beating(Some(chosen.gain())),
        };
        let found = self.search.longest_match(slot, search);
        if found.length == 0 {
            return None;
        }
        let (start, length) = extended_back(self.input, last_start, found, first_start);
        let ahead = RowMatch {
            start,
            length,
            offset_value: value_of_offset(found.offset, unwritten.repeat_offsets),
        };
        ahead.is_worth_more_than(chosen).then_some(ahead)
    }

    /// The longest match at the next position, if it is worth more than `chosen`, a short
    /// match: it finds what the look through the end misses, the matches that end no further
    /// but much closer, and those that the row of the end no longer holds. Short matches give
    /// most of it (level 10 on the Silesia corpus: 0.25 % of the 0.34 % of size, for 7 % of
    /// cycles instead of 18 %).
    #[inline]
    fn better_next_match(&self, chosen: RowMatch, unwritten: Unwritten) -> Option<RowMatch> {
        let start = chosen.start + 1;
        let is_short = chosen.length <= self.parameters.longest_searched_after;
        if !is_short || start + BYTES_PER_WORD >= self.block_end {
            return None;
        }
        let slot = self.search.slot_of(word_at(self.input, start)?);
        if !self.search.may_match(slot) {
            return None;
        }
        let gain_to_beat = chosen.gain() + LAZY_PENALTY_QUARTER_BYTES;
        let search = CandidateSearch {
            start,
            row_distance: 0,
            longest_allowed: self.block_end - start,
            shortest_wanted: shortest_new_match_beating(Some(gain_to_beat)),
        };
        let found = self.search.longest_match(slot, search);
        if found.length == 0 {
            return None;
        }
        let next = RowMatch {
            start,
            length: found.length,
            offset_value: value_of_offset(found.offset, unwritten.repeat_offsets),
        };
        next.is_worth_more_than(chosen).then_some(next)
    }

    /// `chosen` extended back over the literals before it that repeat too, its offset
    /// written as the decoder will read it after the shorter run.
    #[inline]
    fn caught_up(&self, chosen: RowMatch, unwritten: Unwritten) -> RowMatch {
        let usable_offsets = unwritten.usable_offsets(chosen.start);
        let found = FoundMatch {
            length: chosen.length,
            offset: offset_of_value(chosen.offset_value, usable_offsets),
        };
        let (start, length) = extended_back(self.input, chosen.start, found, unwritten.anchor);
        if start == chosen.start {
            return chosen;
        }
        RowMatch {
            start,
            length,
            offset_value: value_of_offset(found.offset, unwritten.usable_offsets(start)),
        }
    }

    /// Writes the literals before `row_match` and its sequence, and inserts its positions;
    /// returns what comes after.
    #[inline]
    fn write(
        &mut self,
        row_match: RowMatch,
        unwritten: Unwritten,
        parse: &mut BlockParse,
    ) -> Unwritten {
        let literals = self.input.get(unwritten.anchor..row_match.start);
        let literals = literals.unwrap_or_default();
        append_literals_wide(
            parse.literals.as_vec(),
            self.input,
            unwritten.anchor,
            literals,
        );
        let literals_length = u32::try_from(literals.len()).unwrap_or(u32::MAX);
        let mut repeat_offsets = unwritten.repeat_offsets;
        // The decoder's own rule moves the repeat offsets: the value was chosen so that it
        // resolves to the match's offset, never to a refusal.
        let resolved = resolve_offset(row_match.offset_value, literals_length, &mut repeat_offsets);
        debug_assert!(resolved.is_ok(), "{resolved:?}");
        parse.sequences.push(EncodedSequence {
            literals_length,
            match_length: row_match.length,
            offset_value: row_match.offset_value,
        });
        let end = row_match.end();
        self.search.insert_before(end);
        Unwritten {
            anchor: end,
            repeat_offsets,
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod tests {
    use super::{RowParse, RowParseParameters, offset_of_value, value_of_offset};
    use crate::lazy_parser::LazyParameters;
    use crate::match_finder::BlockParse;
    use crate::row_match_finder::{RowParameters, RowTables, Rows, with_width};
    use crate::sequences::{INITIAL_REPEAT_OFFSETS, resolve_offset};

    const WINDOW_BYTES: usize = 1 << 16;

    fn row_parameters(search_attempts: u32) -> RowParameters {
        RowParameters {
            hash_log: 14,
            search_attempts,
            min_match: 5,
            sufficient_length: 256,
            window_bytes: WINDOW_BYTES,
            inserted_at_each_end: crate::row_match_finder::INSERTED_AT_EACH_END,
        }
    }

    fn lazy_depth(depth: u8) -> RowParseParameters {
        RowParseParameters {
            lazy: LazyParameters {
                lazy_depth: depth,
                sufficient_length: 256,
                min_repeat_match: 4,
                repeat_offsets_tried: 3,
                window_bytes: WINDOW_BYTES,
                skip_strength: Some(8),
            },
            longest_searched_after: 0,
        }
    }

    /// Parses `input` in blocks of `block_bytes`, on rows kept from block to block.
    fn parse_blocks(
        input: &[u8],
        rows: &mut Rows<'_>,
        parameters: RowParseParameters,
        block_bytes: usize,
    ) -> Vec<BlockParse> {
        let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
        let mut block_parses = Vec::new();
        for block_start in (0..input.len()).step_by(block_bytes) {
            let mut parse = BlockParse::default();
            with_width!(&mut *rows, finder => finder.with_search(|search| {
                RowParse {
                    search,
                    input,
                    parameters,
                    block_start,
                    block_end: (block_start + block_bytes).min(input.len()),
                }
                .parse_into(&mut repeat_offsets, &mut parse);
            }));
            block_parses.push(parse);
        }
        block_parses
    }

    fn parse(input: &[u8], parameters: RowParseParameters) -> BlockParse {
        let mut rows = Rows::with_tables(input, row_parameters(16), RowTables::default());
        parse_blocks(input, &mut rows, parameters, input.len().max(1)).remove(0)
    }

    /// Replays block parses as the decoder would.
    fn replay(block_parses: &[BlockParse]) -> Vec<u8> {
        let mut output: Vec<u8> = Vec::new();
        let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
        for parse in block_parses {
            let mut literals = parse.literals.iter().copied();
            for sequence in &parse.sequences {
                output.extend(literals.by_ref().take(sequence.literals_length as usize));
                let offset = resolve_offset(
                    sequence.offset_value,
                    sequence.literals_length,
                    &mut repeat_offsets,
                )
                .unwrap() as usize;
                for _ in 0..sequence.match_length {
                    output.push(output[output.len() - offset]);
                }
            }
            output.extend(literals);
        }
        output
    }

    /// Where each match of a parse starts, and its length.
    fn match_spans(parse: &BlockParse) -> Vec<(usize, u32)> {
        let mut position = 0;
        let mut spans = Vec::new();
        for sequence in &parse.sequences {
            position += sequence.literals_length as usize;
            spans.push((position, sequence.match_length));
            position += sequence.match_length as usize;
        }
        spans
    }

    /// `SplitMix64`'s output function (Steele, Lea, Flood, OOPSLA 2014): well-mixed words.
    fn split_mix(index: u64) -> u64 {
        let mut mixed = index.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^ (mixed >> 31)
    }

    fn random_bytes(length: usize, seed: u64) -> Vec<u8> {
        (0..length)
            .map(|index| {
                split_mix(seed.wrapping_mul(1_000_003).wrapping_add(index as u64)).to_le_bytes()[0]
            })
            .collect()
    }

    /// Records with fields that repeat, numbers that do not, and random runs.
    fn mixed(length: usize) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(length + 512);
        let mut index = 0;
        while bytes.len() < length {
            let draw = split_mix(index);
            bytes.extend_from_slice(format!("<out n={} script=", draw % 7).as_bytes());
            bytes.extend_from_slice(&(draw % 1_000).to_le_bytes());
            if draw.is_multiple_of(11) {
                let run = usize::try_from(draw % 700).unwrap();
                bytes.extend(random_bytes(run, draw));
            }
            index += 1;
        }
        bytes.truncate(length);
        bytes
    }

    /// `abcdefg` matches seven bytes; from its second byte, eleven match elsewhere: the
    /// look through the end finds them, a greedy parse does not.
    #[test]
    fn passing_a_longer_match_one_position_on_is_found_through_the_end() {
        let mut input = b"abcdefg#0123456789#bcdefghijklm#9876543210#".to_vec();
        let start = input.len();
        input.extend_from_slice(b"abcdefghijklm~~~~~~~~");
        let greedy = parse(&input, lazy_depth(0));
        assert!(match_spans(&greedy).contains(&(start, 7)));
        let lazy = parse(&input, lazy_depth(2));
        assert!(match_spans(&lazy).contains(&(start + 1, 12)));
        assert_eq!(replay(&[lazy]), input);
    }

    #[test]
    fn breaking_bytes_that_repeat_nothing_are_all_literals() {
        let input = random_bytes(5_000, 3);
        let parsed = parse(&input, lazy_depth(2));
        assert_eq!(parsed.sequences.len(), 0);
        assert_eq!(parsed.literals, input);
        let too_short = parse(b"aaaaaaa", lazy_depth(2));
        assert_eq!(too_short.sequences.len(), 0);
    }

    /// The rows given back by a frame serve the next one as new rows would.
    #[test]
    fn neutral_rows_kept_from_another_frame_change_no_sequence() {
        let first = mixed(60_000);
        let second = mixed(40_000);
        let parameters = lazy_depth(2);
        let mut used = Rows::with_tables(&first, row_parameters(16), RowTables::default());
        parse_blocks(&first, &mut used, parameters, 1 << 15);
        let mut kept = Rows::with_tables(&second, row_parameters(16), used.into_tables());
        let mut fresh = Rows::with_tables(&second, row_parameters(16), RowTables::default());
        let from_kept = parse_blocks(&second, &mut kept, parameters, 1 << 15);
        let from_fresh = parse_blocks(&second, &mut fresh, parameters, 1 << 15);
        for (kept_parse, fresh_parse) in from_kept.iter().zip(&from_fresh) {
            assert_eq!(kept_parse.sequences, fresh_parse.sequences);
            assert_eq!(kept_parse.literals, fresh_parse.literals);
        }
    }

    /// Blocks of any size, rows of every width, every depth: the decoder's replay gives the
    /// input back, across the long runs stepped over and the long matches half inserted.
    #[test]
    fn inverse_every_parse_replays_to_its_input() {
        let mut input = mixed(30_000);
        input.extend(std::iter::repeat_n(b'z', 5_000));
        input.extend(random_bytes(9_000, 5));
        input.extend_from_within(2_000..12_000);
        for search_attempts in [1, 4, 16, 32, 64] {
            for depth in [0, 1, 2] {
                for block_bytes in [777, 1 << 14, 1 << 17] {
                    let mut parameters = lazy_depth(depth);
                    parameters.longest_searched_after = u32::from(depth) * 8;
                    let mut rows = Rows::with_tables(
                        &input,
                        row_parameters(search_attempts),
                        RowTables::default(),
                    );
                    let parses = parse_blocks(&input, &mut rows, parameters, block_bytes);
                    assert_eq!(
                        replay(&parses),
                        input,
                        "{search_attempts} {depth} {block_bytes}"
                    );
                }
            }
        }
    }

    #[test]
    fn inverse_an_offsets_value_gives_the_offset_back() {
        for usable in [[1, 4, 8], [5, 5, 9], [7, 3, 0]] {
            for offset in 1..200 {
                let offset_value = value_of_offset(offset, usable);
                assert_eq!(offset_of_value(offset_value, usable), offset);
                assert_eq!(offset_value <= 3, usable.contains(&offset));
            }
        }
    }

    /// Looking ahead never writes more: on records, each depth covers at least as many
    /// bytes with matches as the greedy parse, in no more sequences per byte.
    #[test]
    fn derived_looking_ahead_covers_more_bytes_per_sequence() {
        let input = mixed(200_000);
        let bytes_per_sequence = |depth| {
            let parsed = parse(&input, lazy_depth(depth));
            let matched: usize = parsed
                .sequences
                .iter()
                .map(|sequence| sequence.match_length as usize)
                .sum();
            assert_eq!(matched + parsed.literals.len(), input.len());
            matched / parsed.sequences.len()
        };
        assert!(bytes_per_sequence(2) >= bytes_per_sequence(0));
    }
}
