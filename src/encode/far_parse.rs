// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Blocks parsed around the far matches of their job (`long_distance`).
//!
//! The parses that take each match as they find it are run between the far matches, which are
//! written whole. Those that weigh every match by its price are given the far ones among theirs
//! (`strategy_parser`).

use alloc::vec::Vec;
use core::ops::Range;

use super::{BlockEncoder, Finder};
use crate::long_distance::FarMatch;
use crate::match_finder::{BlockParse, offset_value_for};
use crate::sequences::resolve_offset;
use crate::sequences_encode::EncodedSequence;

/// A far match cut by the end of a block is written from this length on; what is shorter is left
/// to the parse of the block.
const SHORTEST_PIECE_BYTES: usize = 16;
/// The last bytes of a far match that the tables of the fast levels index: what follows it often
/// goes on repeating what is near them.
const INDEXED_END_BYTES: usize = 1 << 10;
/// One position in two of them: at levels 1 and 3, 5 % faster than all, for frames the same size or
/// 0.1 % larger.
const INDEXED_END_STEP: usize = 2;

/// The far matches of a job, by their places in its buffer.
#[derive(Debug, Default)]
pub(super) struct FarMatches {
    matches: Vec<FarMatch>,
    /// The first one that ends after the blocks parsed.
    next: usize,
}

impl FarMatches {
    /// The far matches of a job whose content starts at `content_start` of its buffer.
    pub(super) fn of_job(found: &[FarMatch], content_start: usize) -> FarMatches {
        let in_buffer = found.iter().map(|far_match| FarMatch {
            start: far_match.start + content_start,
            ..*far_match
        });
        FarMatches {
            matches: in_buffer.collect(),
            next: 0,
        }
    }

    /// Whether one far match holds the whole of `block`: the next one that ends after its start.
    pub(super) fn covers(&self, block: Range<usize>) -> bool {
        let next = self.matches.get(self.next);
        next.is_some_and(|far_match| far_match.start <= block.start && far_match.end() >= block.end)
    }

    /// The pieces of the far matches inside `block`, long enough to be written.
    fn pieces_in(&mut self, block: &Range<usize>) -> Vec<FarMatch> {
        let mut pieces = Vec::new();
        while let Some(far_match) = self.matches.get(self.next) {
            if far_match.start >= block.end {
                break;
            }
            let start = far_match.start.max(block.start);
            let end = far_match.end().min(block.end);
            let length = end.saturating_sub(start);
            if length >= SHORTEST_PIECE_BYTES {
                pieces.push(FarMatch {
                    start,
                    length,
                    offset: far_match.offset,
                });
            }
            if far_match.end() > block.end {
                break;
            }
            self.next += 1;
        }
        pieces
    }
}

impl BlockEncoder<'_> {
    /// Parses the block from `start` to `end`, the far matches in it written where they are, or
    /// weighed with the others.
    pub(super) fn parse_with_far_matches(&mut self, start: usize, end: usize) {
        let pieces = self.far_matches.pieces_in(&(start..end));
        if let [piece] = pieces.as_slice()
            && piece.length == end - start
        {
            self.write_covered_block(*piece);
            return;
        }
        if self.far_matches.next > 0 || !pieces.is_empty() {
            self.leave_out_before(start);
        }
        if let Finder::Strategies(parser) = &mut self.finder
            && parser.weighs_every_match()
        {
            parser.set_far_matches(pieces);
            self.parse_block(start, end);
            return;
        }
        if pieces.is_empty() {
            self.parse_block(start, end);
            return;
        }
        self.parse_between(&pieces, start..end);
    }

    /// Writes a block that one far match covers: there is nothing to search, and nothing to learn
    /// for the prices of the next blocks.
    fn write_covered_block(&mut self, piece: FarMatch) {
        let mut parse = core::mem::take(&mut self.buffers.parse);
        parse.clear();
        self.write_far_match(piece, 0, &mut parse);
        self.buffers.parse = parse;
    }

    /// Parses what `pieces` leave of `block`, and writes them between.
    fn parse_between(&mut self, pieces: &[FarMatch], block: Range<usize>) {
        let mut whole = core::mem::take(&mut self.buffers.whole_parse);
        whole.clear();
        let mut position = block.start;
        for piece in pieces {
            let literal_count = self.parse_part(position, piece.start, &mut whole);
            self.write_far_match(*piece, literal_count, &mut whole);
            position = piece.end();
            self.leave_out_before(position);
            let indexed_start = position.saturating_sub(INDEXED_END_BYTES);
            self.index_end(piece.start.max(indexed_start)..position);
        }
        self.parse_part(position, block.end, &mut whole);
        self.buffers.whole_parse = core::mem::replace(&mut self.buffers.parse, whole);
    }

    /// Indexes the end of a far match in the tables of the fast levels: the others are told of
    /// every position by their own searches.
    fn index_end(&mut self, end_positions: Range<usize>) {
        match &mut self.finder {
            Finder::HashTables(finder) => {
                finder.index_each(end_positions.step_by(INDEXED_END_STEP));
            }
            Finder::Tables(finder) => finder.index_every(INDEXED_END_STEP, end_positions),
            Finder::Strategies(_) => {}
        }
    }

    /// Leaves the far matches before `position` out of a structure that takes every position in.
    fn leave_out_before(&mut self, position: usize) {
        if let Finder::Strategies(parser) = &mut self.finder {
            parser.leave_out_before(position);
        }
    }

    /// Parses a part of a block and appends it to `whole`; returns how many literals follow its
    /// last sequence.
    fn parse_part(&mut self, start: usize, end: usize, whole: &mut BlockParse) -> u32 {
        if start == end {
            return 0;
        }
        self.parse_block(start, end);
        let part = &self.buffers.parse;
        whole.sequences.extend_from_slice(&part.sequences);
        whole.literals.extend_from_slice(&part.literals);
        let written_with_sequences: u32 = part
            .sequences
            .iter()
            .map(|sequence| sequence.literals_length)
            .sum();
        let literal_count = u32::try_from(part.literals.len()).unwrap_or(u32::MAX);
        literal_count.saturating_sub(written_with_sequences)
    }

    /// Appends the sequence of a far match that follows `literals_length` literals.
    fn write_far_match(
        &mut self,
        far_match: FarMatch,
        literals_length: u32,
        whole: &mut BlockParse,
    ) {
        let repeat_offsets = &mut self.state.repeat_offsets;
        let offset_value = offset_value_for(far_match.offset, literals_length, repeat_offsets);
        let resolved = resolve_offset(offset_value, literals_length, repeat_offsets);
        debug_assert_eq!(resolved, Ok(far_match.offset));
        whole.sequences.push(EncodedSequence {
            literals_length,
            match_length: u32::try_from(far_match.length).unwrap_or(u32::MAX),
            offset_value,
        });
    }
}
