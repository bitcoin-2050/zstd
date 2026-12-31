// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Greedy and lazy parsing (`greedy`, `lazy`, `lazy2`, `btlazy2`), over any structure
//! that finds the longest match at a position.
//!
//! The technique is the classic one of LZ77 compressors since `gzip` (its documentation,
//! `algorithm.doc`, "lazy evaluation of matches"), and the C library names its
//! strategies after it (`zstd@5a241e6 lib/zstd.h`, `ZSTD_strategy`): at each position
//! the three repeat offsets are tried, then the structure's longest match; greedy
//! parsing takes the best at once, lazy parsing first looks one position ahead (two for
//! `lazy2`) and moves there while the match there is worth more than the one in hand,
//! counting the literal it costs. A match's worth is its length minus the bits of its
//! offset (a repeat code costs a few bits, a new offset about its logarithm). The values
//! of the weights are this encoder's own. Over rows, `row_parser` parses with the same
//! weights and a cheaper look ahead.

use crate::match_finder::{
    BlockParse, FoundMatch, LongestMatchSearch, common_length, four_bytes_at, offset_value_for,
};
use crate::sequences::resolve_offset;
use crate::sequences_encode::EncodedSequence;

/// A search needs eight readable bytes at its position.
const BYTES_PER_WORD: usize = 8;
/// Repeat matches are first compared on this many bytes: no shorter one is taken.
const REPEAT_PROBE_BYTES: usize = 4;
/// The fewest bits a new offset costs in [`Candidate::gain`]: its `offset_value` is the
/// offset plus 3, at least 4 (RFC 8878, 3.1.1.3.2.1.1).
const SMALLEST_NEW_OFFSET_BITS: i64 = 2;
/// A repeat code costs a few bits where a new offset costs its logarithm: a repeat match
/// is preferred to a new one unless the new one is this much longer (in quarter bytes).
const REPEAT_BONUS_QUARTER_BYTES: i64 = 6;
/// The gain a match at the next position must add to replace the current one, per
/// position deferred (one more literal).
pub(crate) const LAZY_PENALTY_QUARTER_BYTES: i64 = 4;

/// How a block is parsed (set by the level).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LazyParameters {
    /// Positions tried after a match before keeping it: 0 (greedy), 1 or 2.
    pub(crate) lazy_depth: u8,
    /// A match this long is taken at once.
    pub(crate) sufficient_length: usize,
    /// Shortest repeat match, four bytes at least (the bytes a repeat is probed on).
    pub(crate) min_repeat_match: usize,
    /// How many of the three repeat offsets are tried at each position (1 to 3).
    pub(crate) repeat_offsets_tried: usize,
    /// Largest distance back.
    pub(crate) window_bytes: usize,
    /// After `2^strength` literals without a match, the search skips one position more
    /// per step; `None` searches every position.
    pub(crate) skip_strength: Option<u32>,
}

/// A candidate match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Candidate {
    pub(crate) length: usize,
    pub(crate) offset: usize,
    /// The `offset_value` it would be written with (1 to 3 for a repeat).
    pub(crate) offset_value: u32,
}

impl Candidate {
    /// What the match is worth ([`match_gain`]).
    fn gain(&self) -> i64 {
        match_gain(self.length, self.offset_value)
    }
}

/// What a match of `length` bytes written with `offset_value` is worth: the bytes it saves,
/// in quarter bytes, minus the bits of its offset.
#[inline]
pub(crate) fn match_gain(length: usize, offset_value: u32) -> i64 {
    let length_quarters = i64::try_from(length).unwrap_or(0) * 4;
    let offset_cost = i64::from(offset_value.max(1).ilog2());
    let repeat_bonus = if offset_value <= 3 {
        REPEAT_BONUS_QUARTER_BYTES
    } else {
        0
    };
    length_quarters - offset_cost + repeat_bonus
}

/// A match chosen at a position.
#[derive(Debug, Clone, Copy)]
struct ChosenMatch {
    start: usize,
    candidate: Candidate,
}

/// One block's lazy parse.
pub(crate) struct LazyParse<'parse, Search: LongestMatchSearch> {
    pub(crate) search: &'parse mut Search,
    pub(crate) input: &'parse [u8],
    pub(crate) parameters: LazyParameters,
    pub(crate) block_start: usize,
    pub(crate) block_end: usize,
}

impl<Search: LongestMatchSearch> LazyParse<'_, Search> {
    /// Parses the block into `parse` (emptied first), updating the repeat offsets as the
    /// decoder will.
    pub(crate) fn parse_into(&mut self, repeat_offsets: &mut [u32; 3], parse: &mut BlockParse) {
        parse.clear();
        let mut anchor = self.block_start;
        let mut position = self.block_start;
        let last_match_start = self.block_end.saturating_sub(BYTES_PER_WORD);
        while position < last_match_start {
            let literals_length = position - anchor;
            let Some(found) = self.best_candidate(position, literals_length, repeat_offsets, None)
            else {
                // Long runs without a match are mostly incompressible bytes: the search
                // may step faster through them.
                let skip = self
                    .parameters
                    .skip_strength
                    .map_or(0, |strength| (position - anchor) >> strength);
                position += 1 + skip;
                continue;
            };
            let chosen = self.lazy_choice(position, found, anchor, repeat_offsets);
            let chosen = self.caught_up(chosen, anchor, repeat_offsets);
            self.emit(parse, anchor, chosen, repeat_offsets);
            position = chosen.start + chosen.candidate.length;
            anchor = position;
        }
        let tail = self.input.get(anchor..self.block_end).unwrap_or_default();
        parse.literals.extend_from_slice(tail);
        self.search.insert_up_to(self.block_end);
    }

    /// Lazy evaluation: moves to a position ahead while one of the next `lazy_depth`
    /// positions offers a match worth more, counting one literal's penalty per position
    /// deferred; `lazy2` looks two positions ahead even when the first is not better (as
    /// the C library's `lazy2` is described: a search "two positions ahead").
    fn lazy_choice(
        &mut self,
        position: usize,
        found: Candidate,
        anchor: usize,
        repeat_offsets: &[u32; 3],
    ) -> ChosenMatch {
        let mut chosen = ChosenMatch {
            start: position,
            candidate: found,
        };
        while chosen.candidate.length < self.parameters.sufficient_length {
            let Some(better) = self.better_ahead(chosen, anchor, repeat_offsets) else {
                break;
            };
            chosen = better;
        }
        chosen
    }

    /// The first of the next `lazy_depth` positions whose best match is worth more than
    /// `chosen`'s, plus a literal's penalty per position deferred.
    fn better_ahead(
        &mut self,
        chosen: ChosenMatch,
        anchor: usize,
        repeat_offsets: &[u32; 3],
    ) -> Option<ChosenMatch> {
        for ahead in 1..=usize::from(self.parameters.lazy_depth) {
            let next_position = chosen.start + ahead;
            if next_position + BYTES_PER_WORD >= self.block_end {
                return None;
            }
            let literals_length = next_position - anchor;
            let penalty = LAZY_PENALTY_QUARTER_BYTES * i64::try_from(ahead).unwrap_or(i64::MAX);
            let gain_to_beat = chosen.candidate.gain() + penalty;
            let Some(next) = self.best_candidate(
                next_position,
                literals_length,
                repeat_offsets,
                Some(gain_to_beat),
            ) else {
                continue;
            };
            if next.gain() > gain_to_beat {
                return Some(ChosenMatch {
                    start: next_position,
                    candidate: next,
                });
            }
        }
        None
    }

    /// The chosen match extended backwards over the literals before it while their bytes
    /// repeat too: a search finds a match at the first position its hash catches, which
    /// can be a few bytes into it (the "catch-up" of LZ77 parsers that hash several
    /// bytes, such as LZ4HC's). Its offset is written with the repeat code the decoder
    /// will read after the shorter literal run.
    fn caught_up(
        &self,
        chosen: ChosenMatch,
        anchor: usize,
        repeat_offsets: &[u32; 3],
    ) -> ChosenMatch {
        let ChosenMatch {
            mut start,
            mut candidate,
        } = chosen;
        let offset = candidate.offset;
        while start > anchor && start > offset {
            let earlier_byte = self.input.get(start - 1 - offset);
            if earlier_byte.is_none() || earlier_byte != self.input.get(start - 1) {
                break;
            }
            start -= 1;
            candidate.length += 1;
        }
        if start == chosen.start {
            return chosen;
        }
        let literals_length = u32::try_from(start - anchor).unwrap_or(u32::MAX);
        let offset_u32 = u32::try_from(offset).unwrap_or(u32::MAX);
        candidate.offset_value = offset_value_for(offset_u32, literals_length, repeat_offsets);
        ChosenMatch { start, candidate }
    }

    fn emit(
        &mut self,
        parse: &mut BlockParse,
        anchor: usize,
        chosen_match: ChosenMatch,
        repeat_offsets: &mut [u32; 3],
    ) {
        let ChosenMatch {
            start: match_start,
            candidate: chosen,
        } = chosen_match;
        let literals = self.input.get(anchor..match_start).unwrap_or_default();
        parse.literals.extend_from_slice(literals);
        let literals_length = u32::try_from(literals.len()).unwrap_or(u32::MAX);
        // The decoder's own rule updates the repeat offsets; the parse chose the value so
        // that it resolves to the intended offset.
        let resolved = resolve_offset(chosen.offset_value, literals_length, repeat_offsets);
        debug_assert_eq!(resolved, Ok(u32::try_from(chosen.offset).unwrap_or(0)));
        parse.sequences.push(EncodedSequence {
            literals_length,
            match_length: u32::try_from(chosen.length).unwrap_or(u32::MAX),
            offset_value: chosen.offset_value,
        });
        self.search.insert_up_to(match_start + chosen.length);
    }

    /// The best of the repeat matches and the structure's longest match at `position`.
    fn best_candidate(
        &mut self,
        position: usize,
        literals_length: usize,
        repeat_offsets: &[u32; 3],
        gain_to_beat: Option<i64>,
    ) -> Option<Candidate> {
        let longest_allowed = self.block_end - position;
        let repeat = self.best_repeat(position, longest_allowed, literals_length, repeat_offsets);
        let repeat_gain = repeat.map(|candidate| candidate.gain());
        let shortest_wanted = shortest_new_match_beating(gain_to_beat.max(repeat_gain));
        let Some(found) =
            self.search
                .best_match_at_least(position, longest_allowed, shortest_wanted)
        else {
            return repeat;
        };
        let new_match = new_match_candidate(found, literals_length, repeat_offsets);
        let is_better = repeat.is_none_or(|current| new_match.gain() > current.gain());
        if is_better {
            return Some(new_match);
        }
        repeat
    }

    /// The longest match with a repeat offset, if any.
    fn best_repeat(
        &self,
        position: usize,
        longest_allowed: usize,
        literals_length: usize,
        repeat_offsets: &[u32; 3],
    ) -> Option<Candidate> {
        let offsets = usable_repeat_offsets(literals_length, repeat_offsets);
        repeat_match(
            self.input,
            position,
            longest_allowed,
            offsets,
            &self.parameters,
        )
    }
}

/// The longest repeat match at `position` among the usable `offsets`, if any.
#[inline]
pub(crate) fn repeat_match(
    input: &[u8],
    position: usize,
    longest_allowed: usize,
    offsets: [u32; 3],
    parameters: &LazyParameters,
) -> Option<Candidate> {
    let probe = four_bytes_at(input, position)?;
    if !repeats_any(input, position, probe, offsets) {
        return None;
    }
    longest_repeat(input, position, longest_allowed, offsets, parameters)
}

/// The repeat offsets usable after `literals_length` literals (RFC 8878, 3.1.1.5), in the
/// order of their codes: with literals, the three offsets; without, the second, the third,
/// and the first minus one.
#[inline]
pub(crate) fn usable_repeat_offsets(literals_length: usize, repeat_offsets: &[u32; 3]) -> [u32; 3] {
    let [first, second, third] = *repeat_offsets;
    if literals_length > 0 {
        return [first, second, third];
    }
    [second, third, first.saturating_sub(1)]
}

/// Whether the four bytes `probe` at `position` are also at one of the `offsets` back: one
/// branch for the three, most positions repeating none of them.
#[inline]
pub(crate) fn repeats_any(input: &[u8], position: usize, probe: u32, offsets: [u32; 3]) -> bool {
    let mut is_any_shared = false;
    for offset in offsets {
        // An offset past the input's start wraps to a position past its end.
        let earlier = position.wrapping_sub(offset as usize);
        is_any_shared |= four_bytes_at(input, earlier) == Some(probe);
    }
    is_any_shared
}

/// The longest repeat match at `position` among the usable `offsets`, the cheapest code of
/// equal ones. A function of its own, out of the parses: its registers are not taken from
/// the positions, the most, that repeat nothing.
#[inline(never)]
fn longest_repeat(
    input: &[u8],
    position: usize,
    longest_allowed: usize,
    offsets: [u32; 3],
    parameters: &LazyParameters,
) -> Option<Candidate> {
    let shortest = parameters.min_repeat_match.max(REPEAT_PROBE_BYTES);
    let mut best: Option<Candidate> = None;
    let tried = offsets.iter().take(parameters.repeat_offsets_tried);
    for (offset_value, offset) in (1..).zip(tried) {
        let offset_bytes = *offset as usize;
        let is_within_reach = offset_bytes <= position && offset_bytes <= parameters.window_bytes;
        if offset_bytes == 0 || !is_within_reach {
            continue;
        }
        let length = common_length(input, position - offset_bytes, position, longest_allowed);
        if length < shortest {
            continue;
        }
        if best.is_none_or(|current| length > current.length) {
            best = Some(Candidate {
                length,
                offset: offset_bytes,
                offset_value,
            });
        }
    }
    best
}

/// The shortest new match whose gain can pass `gain`: a new offset costs at least
/// [`SMALLEST_NEW_OFFSET_BITS`] (its `offset_value` is at least 4), so a match of
/// `length` bytes is worth at most `4 * length - 2`. A new match whose offset is a
/// repeat offset is found by the repeat search as well, with the same length.
#[inline]
pub(crate) fn shortest_new_match_beating(gain: Option<i64>) -> usize {
    let Some(gain) = gain else {
        return 0;
    };
    let quarters_needed = gain + SMALLEST_NEW_OFFSET_BITS;
    let shortest = quarters_needed.div_euclid(4) + 1;
    usize::try_from(shortest).unwrap_or(0)
}

/// A match of the search, written with a repeat code when its offset is one the decoder
/// can repeat there.
fn new_match_candidate(
    found: FoundMatch,
    literals_length: usize,
    repeat_offsets: &[u32; 3],
) -> Candidate {
    let literals = u32::try_from(literals_length).unwrap_or(u32::MAX);
    Candidate {
        length: found.length as usize,
        offset: found.offset as usize,
        offset_value: offset_value_for(found.offset, literals, repeat_offsets),
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod tests {
    use super::{LazyParameters, LazyParse};
    use crate::match_finder::BlockParse;
    use crate::row_match_finder::{RowParameters, RowTables, Rows};
    use crate::sequences::{INITIAL_REPEAT_OFFSETS, resolve_offset};

    fn rows(input: &[u8]) -> Rows<'_> {
        let parameters = RowParameters {
            hash_log: 14,
            search_attempts: 16,
            min_match: 4,
            sufficient_length: 256,
            window_bytes: 1 << 16,
            inserted_at_each_end: crate::row_match_finder::INSERTED_AT_EACH_END,
        };
        Rows::with_tables(input, parameters, RowTables::default())
    }

    fn lazy(lazy_depth: u8) -> LazyParameters {
        LazyParameters {
            lazy_depth,
            sufficient_length: 256,
            min_repeat_match: 4,
            repeat_offsets_tried: 3,
            window_bytes: 1 << 16,
            skip_strength: None,
        }
    }

    /// `SplitMix64`'s output function (Steele, Lea, Flood, OOPSLA 2014): well-mixed words.
    fn split_mix(index: u64) -> u64 {
        let mut mixed = index.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^ (mixed >> 31)
    }

    /// Words of a small vocabulary, picked by a seeded sequence: many short matches.
    fn text(length: usize) -> Vec<u8> {
        let words: [&[u8]; 6] = [b"lazy ", b"greedy ", b"parse ", b"of ", b"matches ", b"a "];
        let mut bytes = Vec::new();
        let mut index = 0;
        while bytes.len() < length {
            let word_index = usize::try_from(split_mix(index) % 6).unwrap();
            bytes.extend_from_slice(words[word_index]);
            index += 1;
        }
        bytes.truncate(length);
        bytes
    }

    fn parse(input: &[u8], lazy_depth: u8) -> BlockParse {
        let mut search = rows(input);
        let mut parse = BlockParse::default();
        let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
        LazyParse {
            search: &mut search,
            input,
            parameters: lazy(lazy_depth),
            block_start: 0,
            block_end: input.len(),
        }
        .parse_into(&mut repeat_offsets, &mut parse);
        parse
    }

    /// Replays a parse as the decoder would.
    fn replay(parse: &BlockParse) -> Vec<u8> {
        let mut output = Vec::new();
        let mut literals = parse.literals.iter().copied();
        let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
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
        output
    }

    #[test]
    fn passing_every_depth_parses_a_text_that_replays_exactly() {
        let input = text(20_000);
        for lazy_depth in [0, 1, 2] {
            let parsed = parse(&input, lazy_depth);
            assert!(parsed.sequences.len() > 100, "depth {lazy_depth}");
            assert_eq!(replay(&parsed), input, "depth {lazy_depth}");
        }
    }

    #[test]
    fn breaking_an_input_without_repeats_is_all_literals() {
        let input: Vec<u8> = (0..=255_u8).collect();
        let parsed = parse(&input, 2);
        assert_eq!(parsed.sequences.len(), 0);
        assert_eq!(parsed.literals, input);
    }

    /// A window wider than the input changes nothing: every earlier position is already
    /// within reach.
    #[test]
    fn neutral_a_window_wider_than_the_input_changes_nothing() {
        let input = text(30_000);
        let parse_with_window = |window_bytes: usize| {
            let mut search = rows(&input);
            let mut parse = BlockParse::default();
            let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
            let mut parameters = lazy(2);
            parameters.window_bytes = window_bytes;
            LazyParse {
                search: &mut search,
                input: &input,
                parameters,
                block_start: 0,
                block_end: input.len(),
            }
            .parse_into(&mut repeat_offsets, &mut parse);
            (parse.sequences, parse.literals)
        };
        assert_eq!(parse_with_window(1 << 16), parse_with_window(1 << 24));
    }

    #[test]
    fn inverse_a_parse_replays_to_its_input_at_every_depth_on_mixed_bytes() {
        let mut input = text(10_000);
        input.extend((0..3_000_u32).map(|index| u8::try_from(index * 37 % 251).unwrap()));
        input.extend(text(10_000));
        for lazy_depth in [0, 1, 2] {
            assert_eq!(replay(&parse(&input, lazy_depth)), input);
        }
    }

    #[test]
    fn derived_literals_and_matches_add_up_to_the_block() {
        let input = text(15_000);
        let parsed = parse(&input, 1);
        let matched: usize = parsed
            .sequences
            .iter()
            .map(|sequence| sequence.match_length as usize)
            .sum();
        assert_eq!(matched + parsed.literals.len(), input.len());
    }
}

/// The pruned row search against the unpruned one, for the lazy parse.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod pruning_tests {
    use super::{LazyParameters, LazyParse};
    use crate::match_finder::{BlockParse, FoundMatch, LongestMatchSearch};
    use crate::row_match_finder::{RowParameters, RowTables, Rows};
    use crate::sequences::INITIAL_REPEAT_OFFSETS;

    /// Rows that ignore the shortest length wanted: the trait's plain filter.
    struct Unpruned<'input>(Rows<'input>);

    impl LongestMatchSearch for Unpruned<'_> {
        fn insert_up_to(&mut self, end: usize) {
            self.0.insert_up_to(end);
        }

        fn best_match(&mut self, position: usize, longest_allowed: usize) -> Option<FoundMatch> {
            self.0.best_match(position, longest_allowed)
        }
    }

    fn row_parameters() -> RowParameters {
        RowParameters {
            hash_log: 12,
            search_attempts: 16,
            min_match: 5,
            sufficient_length: 256,
            window_bytes: 1 << 16,
            inserted_at_each_end: crate::row_match_finder::INSERTED_AT_EACH_END,
        }
    }

    fn lazy(lazy_depth: u8) -> LazyParameters {
        LazyParameters {
            lazy_depth,
            sufficient_length: 256,
            min_repeat_match: 4,
            repeat_offsets_tried: 3,
            window_bytes: 1 << 16,
            skip_strength: None,
        }
    }

    fn parse_with(search: &mut impl LongestMatchSearch, input: &[u8], depth: u8) -> BlockParse {
        let mut parse = BlockParse::default();
        let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
        LazyParse {
            search,
            input,
            parameters: lazy(depth),
            block_start: 0,
            block_end: input.len(),
        }
        .parse_into(&mut repeat_offsets, &mut parse);
        parse
    }

    /// English-like words: many short matches at many distances.
    fn words(length: usize) -> Vec<u8> {
        let vocabulary: [&[u8]; 12] = [
            b"the ", b"and ", b"of ", b"that ", b"with ", b"which ", b"there ", b"their ",
            b"then ", b"them ", b"other ", b"these ",
        ];
        let mut bytes = Vec::new();
        let mut state: u64 = 12_345;
        while bytes.len() < length {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let index = usize::try_from(state >> 60).unwrap() % vocabulary.len();
            bytes.extend_from_slice(vocabulary[index]);
        }
        bytes.truncate(length);
        bytes
    }

    /// Pruning by the gain to beat changes no sequence on text whose matches stay under
    /// the sufficient length (where pruning can only let a search go on to a longer
    /// match: `LongestMatchSearch::best_match_at_least`).
    #[test]
    fn neutral_pruning_by_the_gain_to_beat_changes_no_sequence() {
        let input = words(60_000);
        for depth in [0, 1, 2] {
            let mut pruned = Rows::with_tables(&input, row_parameters(), RowTables::default());
            let mut unpruned = Unpruned(Rows::with_tables(
                &input,
                row_parameters(),
                RowTables::default(),
            ));
            let with_pruning = parse_with(&mut pruned, &input, depth);
            let without = parse_with(&mut unpruned, &input, depth);
            let first_difference = with_pruning
                .sequences
                .iter()
                .zip(&without.sequences)
                .position(|(one, other)| one != other);
            assert_eq!(first_difference, None, "depth {depth}");
            assert_eq!(
                with_pruning.sequences.len(),
                without.sequences.len(),
                "depth {depth}"
            );
        }
    }
}
