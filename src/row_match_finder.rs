// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The row-based match finder of the lazy strategies (`greedy`, `lazy`, `lazy2`: levels 7
//! to 12 on large inputs).
//!
//! Sources of the idea: the C library's release notes, `zstd@5a241e6 CHANGELOG` 1.5.0
//! ("Significant speed improvements for middle compression levels", #2494, a row-based match
//! finder) and 1.5.1 ("new row64 mode, used notably in level 12"); the documentation of
//! `ZSTD_c_useRowMatchFinder` (`lib/zstd.h`, lines 2464-2474: it serves the greedy, lazy and
//! lazy2 strategies); the public description of the design in that pull request: a hash table
//! cut into rows of recent positions, each with a one-byte tag taken from its hash, whose tags
//! are compared all at once so that only the candidates with the position's tag are read, and
//! each row brought into the cache a few positions before it is searched. `zstd@916e8e7
//! lib/compress/zstd_lazy.c` (`ZSTD_RowFindBestMatch`, `ZSTD_row_prefetch`) has the C library's
//! own. The word-wide comparison of tags is the classic "has zero byte" bit trick (Alan
//! Mycroft's, as collected in Sean Eron Anderson's "Bit Twiddling Hacks", exact form). The
//! code, the layout of a row and the search through a match's end are this project's own.
//!
//! What this design does differently, each chosen by measure:
//!
//! - **a row fills whole cache lines**: its tags, the entry of its latest position and its
//!   positions sit together, 12, 24 or 48 of them in 64, 128 or 256 aligned bytes. The
//!   reference keeps 16, 32 or 64 entries, their tags in another table: two places in
//!   memory per search. Three quarters of the entries, one cache miss instead of two;
//! - **a row is brought into the cache by writing to it**: a spare byte of the row of the
//!   position [`TOUCHED_AHEAD`] further on is written. Safe Rust has no stable prefetch,
//!   and a load holds back every instruction behind it until its line arrives; a store does
//!   not. It costs what the C library's prefetch does (measured against `prfm`: same
//!   cycles);
//! - **candidates that must reach a given byte are taken from the row of that byte**
//!   ([`CandidateSearch::row_distance`]).

use core::ops::Range;

use crate::lazy_parser::repeats_any;
use crate::match_finder::{
    FoundMatch, LongestMatchSearch, MatchCollector, NO_POSITION, SlideError, check_slide,
    common_length, four_bytes_at, offset_code, slide_positions, word_at,
};

/// A 64-bit odd multiplier with well-mixed bits (the 64-bit golden ratio), for hashing.
const HASH_MULTIPLIER: u64 = 0x9E37_79B9_7F4A_7C15;
const BYTES_PER_WORD: usize = 8;
/// Bits of a tag: one byte per entry.
const TAG_BITS: u32 = 8;
/// The level's search attempts, as a power of two, are held within these bounds: they pick
/// the width of the rows.
const SMALLEST_ATTEMPTS_LOG: u32 = 4;
const LARGEST_ATTEMPTS_LOG: u32 = 6;
/// From this many attempts on, a whole row is searched: rows are at least that wide.
const WHOLE_ROW_ATTEMPTS: u32 = 8;
/// The shortest and longest hashed matches (the C library documents 4 as the effective
/// shortest match of its strategies below `btopt`, 6 as the longest above `fast`:
/// `lib/zstd.h`, `ZSTD_c_minMatch`).
const SMALLEST_HASHED_BYTES: usize = 4;
const LARGEST_HASHED_BYTES: usize = 6;
/// Each byte's low seven bits: the "has zero byte" mask.
const LOW_SEVEN_BITS: u64 = 0x7F7F_7F7F_7F7F_7F7F;
/// Gathers the high bit of each byte of a word into the top byte (bit `8k + 7` to bit
/// `56 + k`): the multiplier's terms land on distinct bits, so no carry mixes them.
const HIGH_BITS_GATHER: u64 = 0x0102_0408_1020_4080;
const BYTE_BROADCAST: u64 = 0x0101_0101_0101_0101;
const HIGH_BITS: u64 = 0x8080_8080_8080_8080;
/// A position's row is written to this many positions before its search: far enough for the
/// line to arrive, near enough for it to stay (the C library looks as far ahead).
const TOUCHED_AHEAD: usize = 8;
/// Of the positions of a long match, only these many of the first and of the last are inserted
/// ([`RowParameters::inserted_at_each_end`]): the ones between are found through their
/// neighbours. On the Silesia corpus at level 9, inserting them all wrote 0.02 % less.
pub(crate) const INSERTED_AT_EACH_END: usize = 32;
/// A candidate is first compared on the four bytes that end just past the best length so
/// far: one that differs there cannot be longer.
const FILTER_BYTES: usize = 4;

/// A parse that weighs every match looks at each position; past `2^8` positions without a
/// match it looks at one in two, past twice that at one in three, and so on, as the lazy
/// parse does (`strategy_parser`, `LAZY_SKIP_STRENGTH`).
const UNMATCHED_SKIP_STRENGTH: u32 = 10;

/// How the rows search (set by the level).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RowParameters {
    /// Bits of the table's nominal entries: `2^hash_log` over the rows' nominal width (16,
    /// 32 or 64 entries, of which a row holds three quarters) is the number of rows.
    pub(crate) hash_log: u32,
    /// The search effort (`2^search_log`): it picks the width of the rows and, under
    /// [`WHOLE_ROW_ATTEMPTS`], how many of a row's entries are searched.
    pub(crate) search_attempts: u32,
    /// The shortest match returned; also the bytes hashed (4 to 6).
    pub(crate) min_match: usize,
    /// A match this long ends the search.
    pub(crate) sufficient_length: usize,
    /// Largest distance back.
    pub(crate) window_bytes: usize,
    /// How many positions at each end of a long match are inserted.
    pub(crate) inserted_at_each_end: usize,
}

impl RowParameters {
    /// The nominal width of a row, as a power of two: the search attempts held between 16
    /// and 64.
    fn width_log(&self) -> u32 {
        let attempts_log = self.search_attempts.max(1).ilog2();
        attempts_log.clamp(SMALLEST_ATTEMPTS_LOG, LARGEST_ATTEMPTS_LOG)
    }

    /// Rows of the table, as a power of two.
    fn rows_log(&self) -> u32 {
        self.hash_log.saturating_sub(self.width_log())
    }

    /// The entries of a row searched, one bit per age: all of them at 8 attempts and more
    /// (the width follows the attempts), 6, 3 and 1 of the latest at 4, 2 and 1.
    fn searched_entries(&self) -> u64 {
        if self.search_attempts >= WHOLE_ROW_ATTEMPTS {
            return u64::MAX;
        }
        let searched = (self.search_attempts * 3 / 2).max(1);
        (1 << searched) - 1
    }

    fn hashed_bytes(&self) -> usize {
        self.min_match
            .clamp(SMALLEST_HASHED_BYTES, LARGEST_HASHED_BYTES)
    }
}

/// One row: the tags of its `WIDTH` latest positions, then the positions, in whole cache
/// lines. The bytes of `tags` past the first `WIDTH` hold the entry of the latest position
/// ([`Row::latest`]) and a byte written only to bring the row into the cache.
#[derive(Debug, Clone, Copy)]
#[repr(C, align(64))]
pub(crate) struct Row<const TAG_BYTES: usize, const WIDTH: usize> {
    tags: [u8; TAG_BYTES],
    positions: [u32; WIDTH],
}

pub(crate) type RowOfTwelve = Row<16, 12>;
pub(crate) type RowOfTwentyFour = Row<32, 24>;
pub(crate) type RowOfFortyEight = Row<64, 48>;

impl<const TAG_BYTES: usize, const WIDTH: usize> Row<TAG_BYTES, WIDTH> {
    const EMPTY: Self = Row {
        tags: [0; TAG_BYTES],
        positions: [NO_POSITION; WIDTH],
    };
    /// One bit per entry.
    const ENTRY_BITS: u64 = (1 << WIDTH) - 1;
    /// Where `tags` holds the entry of the latest position, and its spare byte.
    const LATEST_BYTE: usize = WIDTH;
    const SPARE_BYTE: usize = WIDTH + 1;

    /// The entry of the row's latest position; older ones follow it, around the row.
    #[inline]
    fn latest(&self) -> usize {
        self.tags
            .get(Self::LATEST_BYTE)
            .copied()
            .map_or(0, usize::from)
    }

    /// Makes `position` the row's latest, in place of its oldest.
    #[inline]
    fn insert(&mut self, position: u32, tag: u8) {
        // Entry 0 wraps to a large number, which the bound turns into the last entry.
        let entry = self.latest().wrapping_sub(1).min(WIDTH - 1);
        let [entry_byte, ..] = entry.to_le_bytes();
        if let (Some(stored), Some(stored_tag)) =
            (self.positions.get_mut(entry), self.tags.get_mut(entry))
        {
            *stored = position;
            *stored_tag = tag;
        }
        if let Some(latest) = self.tags.get_mut(Self::LATEST_BYTE) {
            *latest = entry_byte;
        }
    }

    /// Writes the spare byte: the row is brought into the cache, no entry of it changes.
    #[inline]
    fn touch(&mut self, written: u8) {
        if let Some(spare) = self.tags.get_mut(Self::SPARE_BYTE) {
            *spare = written;
        }
    }

    /// The entries whose tag is `tag`, one bit per entry, the latest entry at bit 0 and
    /// older ones above.
    #[inline]
    fn matching_entries(&self, tag: u8, high_bits_gather: u64) -> u64 {
        let (words, _) = self.tags.as_chunks::<BYTES_PER_WORD>();
        let mut matching = 0_u64;
        for (word_index, word) in words.iter().enumerate() {
            let equal_bytes = equal_byte_mask(u64::from_le_bytes(*word), tag, high_bits_gather);
            matching |= equal_bytes << (word_index * BYTES_PER_WORD);
        }
        rotate_within::<WIDTH>(matching & Self::ENTRY_BITS, self.latest())
    }

    /// Whether an entry may have the tag `tag`: always true when one has, rarely true when
    /// none has. The inexact form of the "has zero byte" trick: a byte of 1 just above a
    /// zero byte passes for zero, and only then, so a row without the tag is never taken
    /// for one with it. It costs half of [`Row::matching_entries`].
    #[inline]
    fn may_have(&self, tag: u8) -> bool {
        let broadcast = u64::from(tag) * BYTE_BROADCAST;
        let (words, _) = self.tags.as_chunks::<BYTES_PER_WORD>();
        let mut zero_bytes = 0_u64;
        for (word_index, word) in words.iter().enumerate() {
            let entries_in_word = WIDTH
                .saturating_sub(word_index * BYTES_PER_WORD)
                .min(BYTES_PER_WORD);
            if entries_in_word == 0 {
                break;
            }
            let entry_high_bits =
                HIGH_BITS >> (u8::BITS as usize * (BYTES_PER_WORD - entries_in_word));
            let difference = u64::from_le_bytes(*word) ^ broadcast;
            zero_bytes |= difference.wrapping_sub(BYTE_BROADCAST) & !difference & entry_high_bits;
        }
        zero_bytes != 0
    }

    /// The position `age` entries older than the latest.
    #[inline]
    fn position_of_age(&self, latest: usize, age: u32) -> u32 {
        let entry = latest + age as usize;
        let within = if entry >= WIDTH { entry - WIDTH } else { entry };
        self.positions.get(within).copied().unwrap_or(NO_POSITION)
    }
}

/// The tables of the rows, kept from frame to frame by a compressor so that they are
/// allocated once. A frame uses the rows of its level's width.
#[derive(Debug, Default, Clone)]
pub(crate) struct RowTables {
    twelve: Vec<RowOfTwelve>,
    twenty_four: Vec<RowOfTwentyFour>,
    forty_eight: Vec<RowOfFortyEight>,
}

impl RowTables {
    /// Takes the content of `other`, keeping its own allocations.
    pub(crate) fn copy_from(&mut self, other: &RowTables) {
        self.twelve.clone_from(&other.twelve);
        self.twenty_four.clone_from(&other.twenty_four);
        self.forty_eight.clone_from(&other.forty_eight);
    }

    /// Whether every row holds the same positions as in `other`: all but the byte written to bring it
    /// into the cache.
    #[cfg(test)]
    pub(crate) fn has_the_entries_of(&self, other: &RowTables) -> bool {
        fn are_same<const TAG_BYTES: usize, const WIDTH: usize>(
            rows: &[Row<TAG_BYTES, WIDTH>],
            others: &[Row<TAG_BYTES, WIDTH>],
        ) -> bool {
            let has_same_entries =
                |(row, other): (&Row<TAG_BYTES, WIDTH>, &Row<TAG_BYTES, WIDTH>)| {
                    row.positions == other.positions
                        && row.tags.get(..=WIDTH) == other.tags.get(..=WIDTH)
                };
            rows.len() == others.len() && rows.iter().zip(others).all(has_same_entries)
        }
        are_same(&self.twelve, &other.twelve)
            && are_same(&self.twenty_four, &other.twenty_four)
            && are_same(&self.forty_eight, &other.forty_eight)
    }
}

/// A position's row and tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RowSlot {
    row: usize,
    tag: u8,
}

/// Rows of `WIDTH` positions over one frame's input; each row width is compiled apart, its
/// loops of a known length (the C library compiles its row search per width and match length
/// too, `zstd@5a241e6 CHANGELOG` 1.5.4, #3295).
pub(crate) struct RowMatchFinder<'input, const TAG_BYTES: usize, const WIDTH: usize> {
    input: &'input [u8],
    parameters: RowParameters,
    rows: Vec<Row<TAG_BYTES, WIDTH>>,
    next_to_insert: usize,
}

impl<'input, const TAG_BYTES: usize, const WIDTH: usize> RowMatchFinder<'input, TAG_BYTES, WIDTH> {
    /// Rows for one frame over `rows`, emptied and sized for it.
    fn emptied(
        input: &'input [u8],
        parameters: RowParameters,
        mut rows: Vec<Row<TAG_BYTES, WIDTH>>,
    ) -> Self {
        rows.clear();
        rows.resize(1 << parameters.rows_log(), Row::EMPTY);
        RowMatchFinder {
            input,
            parameters,
            rows,
            next_to_insert: 0,
        }
    }

    /// Rows over a new buffer, keeping `rows` already slid to it, with `next_to_insert` the
    /// first position not yet inserted. Rows that are not as many as the parameters ask (not
    /// slid from these) are emptied and sized as new.
    fn resumed(
        input: &'input [u8],
        parameters: RowParameters,
        rows: Vec<Row<TAG_BYTES, WIDTH>>,
        next_to_insert: usize,
    ) -> Self {
        if rows.len() != 1 << parameters.rows_log() {
            return Self::emptied(input, parameters, rows);
        }
        RowMatchFinder {
            input,
            parameters,
            rows,
            next_to_insert,
        }
    }

    /// Moves every inserted position `removed_bytes` down, the buffer having dropped its first
    /// `removed_bytes` bytes. A row keeps its entries where they are, so any amount keeps the
    /// table in place: rows have no ring of positions.
    ///
    /// # Errors
    ///
    /// [`SlideError::PastIndexedPositions`] when the amount passes the positions
    /// inserted; nothing is changed then.
    fn slide(&mut self, removed_bytes: usize) -> Result<(), SlideError> {
        const NO_RING: usize = 1;
        check_slide(removed_bytes, NO_RING, self.next_to_insert)?;
        for row in &mut self.rows {
            slide_positions(&mut row.positions, removed_bytes);
        }
        self.next_to_insert -= removed_bytes;
        Ok(())
    }

    fn put_back(&mut self, kept: &[Row<TAG_BYTES, WIDTH>], positions: Range<usize>) {
        let search = RowSearch::over(self);
        for position in positions {
            let Some(word) = word_at(search.input, position) else {
                break;
            };
            let slot = search.slot_of(word);
            if let (Some(row), Some(kept_row)) = (search.rows.get_mut(slot.row), kept.get(slot.row))
            {
                *row = *kept_row;
            }
        }
    }

    /// Runs `work` on the rows' search state held in local values, and keeps what it
    /// inserted. A block is parsed in one such run: read through the finder itself, every
    /// field would go back to memory at each position.
    #[inline]
    pub(crate) fn with_search<Outcome>(
        &mut self,
        work: impl FnOnce(&mut RowSearch<'_, TAG_BYTES, WIDTH>) -> Outcome,
    ) -> Outcome {
        let mut search = RowSearch::over(self);
        let outcome = work(&mut search);
        let next_to_insert = search.next_to_insert;
        self.next_to_insert = next_to_insert;
        outcome
    }
}

/// The state of the searches of one block: what a [`RowMatchFinder`] holds, in values the
/// compiler keeps in registers.
pub(crate) struct RowSearch<'rows, const TAG_BYTES: usize, const WIDTH: usize> {
    input: &'rows [u8],
    rows: &'rows mut [Row<TAG_BYTES, WIDTH>],
    /// Shifts the bytes past the hashed ones out of a word.
    key_shift: u32,
    /// Leaves the row and tag bits of a mixed key.
    hash_shift: u32,
    /// The two multipliers, opaque to the compiler: known, it builds each again from four
    /// instructions wherever it is used, inside the loops too.
    hash_multiplier: u64,
    high_bits_gather: u64,
    window_bytes: usize,
    min_match: usize,
    /// The entries searched, by age: the row's latest ones.
    searched_entries: u64,
    sufficient_length: usize,
    inserted_at_each_end: usize,
    next_to_insert: usize,
}

/// A run of positions to look through for the next one worth a search.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DullRun {
    /// The first position to look at.
    pub(crate) position: usize,
    /// The run ends before this position.
    pub(crate) end: usize,
    /// The start of the literals not yet written: the further it is, the longer the steps.
    pub(crate) anchor: usize,
    pub(crate) repeat_offsets: [u32; 3],
    /// After `2^strength` literals the run steps over one position more at a time; `None`
    /// looks at every position.
    pub(crate) skip_strength: Option<u32>,
}

/// One search among the candidates of a row: where the match would start, how far past it
/// the row's own positions are, and the lengths of use.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CandidateSearch {
    /// Where the match starts.
    pub(crate) start: usize,
    /// The row searched is the one of the bytes this far past `start`: it holds the earlier
    /// copies of those very bytes, what a match from `start` that covers them must share.
    pub(crate) row_distance: usize,
    pub(crate) longest_allowed: usize,
    pub(crate) shortest_wanted: usize,
}

/// No match, as the searches return it: a [`FoundMatch`] fits one register, an `Option` of
/// one goes through memory.
pub(crate) const NOTHING: FoundMatch = FoundMatch {
    length: 0,
    offset: 0,
};

impl<'rows, const TAG_BYTES: usize, const WIDTH: usize> RowSearch<'rows, TAG_BYTES, WIDTH> {
    fn over(finder: &'rows mut RowMatchFinder<'_, TAG_BYTES, WIDTH>) -> Self {
        let parameters = finder.parameters;
        let hashed_bits = 8 * u32::try_from(parameters.hashed_bytes()).unwrap_or(0);
        RowSearch {
            input: finder.input,
            rows: &mut finder.rows,
            key_shift: u64::BITS - hashed_bits,
            hash_shift: u64::BITS - parameters.rows_log() - TAG_BITS,
            hash_multiplier: core::hint::black_box(HASH_MULTIPLIER),
            high_bits_gather: core::hint::black_box(HIGH_BITS_GATHER),
            window_bytes: parameters.window_bytes,
            min_match: parameters.min_match,
            searched_entries: parameters.searched_entries(),
            sufficient_length: parameters.sufficient_length,
            inserted_at_each_end: parameters.inserted_at_each_end,
            next_to_insert: finder.next_to_insert,
        }
    }

    #[inline]
    pub(crate) fn input(&self) -> &'rows [u8] {
        self.input
    }

    #[inline]
    pub(crate) fn window_bytes(&self) -> usize {
        self.window_bytes
    }

    /// The shortest match the rows give.
    #[inline]
    pub(crate) fn shortest_match(&self) -> usize {
        self.min_match
    }

    /// The row and tag of the hashed bytes that `word` starts with.
    #[inline]
    pub(crate) fn slot_of(&self, word: u64) -> RowSlot {
        let key = word << (self.key_shift % u64::BITS);
        let hash = key.wrapping_mul(self.hash_multiplier) >> (self.hash_shift % u64::BITS);
        let [tag, ..] = hash.to_le_bytes();
        RowSlot {
            row: usize::try_from(hash >> TAG_BITS).unwrap_or(usize::MAX),
            tag,
        }
    }

    /// Writes to the row of the position [`TOUCHED_AHEAD`] after `position`, so that its
    /// lines are in the cache when it is searched.
    #[inline]
    pub(crate) fn touch_ahead(&mut self, position: usize) {
        self.touch(position + TOUCHED_AHEAD);
    }

    #[inline]
    fn touch(&mut self, position: usize) {
        let Some(word) = word_at(self.input, position) else {
            return;
        };
        let slot = self.slot_of(word);
        if let Some(row) = self.rows.get_mut(slot.row) {
            row.touch(slot.tag);
        }
    }

    /// Inserts the positions before `end` not yet inserted, but for the middle of a long
    /// match, and touches the rows of the positions after them, the next ones searched.
    #[inline(never)]
    fn insert_range(&mut self, end: usize) {
        let start = self.next_to_insert;
        if end - start <= 2 * self.inserted_at_each_end {
            self.insert_each(start, end);
        } else {
            self.insert_each(start, start + self.inserted_at_each_end);
            self.insert_each(end - self.inserted_at_each_end, end);
        }
        for position in end..end + TOUCHED_AHEAD {
            self.touch(position);
        }
    }

    /// Inserts the positions of `start..end` that have eight readable bytes: the ones left
    /// at the input's end are the next to insert, for a buffer that completes them.
    #[inline]
    fn insert_each(&mut self, start: usize, end: usize) {
        let hashable_end = self.input.len().saturating_sub(BYTES_PER_WORD - 1).min(end);
        let bytes = self.input.get(start..).unwrap_or_default();
        let count = hashable_end.saturating_sub(start);
        let windows = bytes.windows(BYTES_PER_WORD).take(count);
        for (distance, window) in windows.enumerate() {
            let Some(word) = window.first_chunk::<BYTES_PER_WORD>() else {
                break;
            };
            let slot = self.slot_of(u64::from_le_bytes(*word));
            self.insert(start + distance, slot);
        }
        self.next_to_insert = start + count;
    }

    /// Steps over the positions of `run` where nothing can match, inserting them: no entry
    /// of their row has their tag, and no repeat offset holds. Returns the first position
    /// that may match, not inserted, or one at or past the run's end. The loop calls
    /// nothing, so that all it needs stays in registers.
    #[inline(never)]
    pub(crate) fn pass_dull_positions(&mut self, run: DullRun) -> usize {
        let DullRun {
            mut position,
            end,
            anchor,
            repeat_offsets,
            skip_strength,
        } = run;
        while position < end {
            let Some(word) = word_at(self.input, position) else {
                break;
            };
            let slot = self.slot_of(word);
            let is_repeated =
                repeats_any(self.input, position, first_four_bytes(word), repeat_offsets);
            if is_repeated | self.may_match(slot) {
                break;
            }
            self.touch_ahead(position);
            self.insert(position, slot);
            let skipped = skip_strength.map_or(0, |strength| (position - anchor) >> strength);
            position += 1 + skipped;
        }
        self.next_to_insert = position.min(end);
        position
    }

    /// Inserts `position`, whose slot is `slot`, without a word about the next one to
    /// insert: the caller goes on from there ([`RowSearch::go_on_from`]).
    #[inline]
    pub(crate) fn insert(&mut self, position: usize, slot: RowSlot) {
        if let Some(row) = self.rows.get_mut(slot.row) {
            row.insert(u32::try_from(position).unwrap_or(NO_POSITION), slot.tag);
        }
    }

    /// The next position to insert is `position`: the ones before are inserted, or left out
    /// for good.
    #[inline]
    pub(crate) fn go_on_from(&mut self, position: usize) {
        self.next_to_insert = position;
    }

    /// Inserts every position before `end` not yet inserted.
    #[inline]
    pub(crate) fn insert_before(&mut self, end: usize) {
        if self.next_to_insert < end {
            self.insert_range(end);
        }
    }

    /// Inserts every position before `end` not yet inserted, the middle of the range as well: a
    /// history no block was parsed from has no neighbour to find it through.
    #[inline(never)]
    fn insert_whole_before(&mut self, end: usize) {
        if self.next_to_insert < end {
            self.insert_each(self.next_to_insert, end);
        }
    }

    /// The longest match at `position`, inserting it and the positions before it.
    fn search_and_insert(
        &mut self,
        position: usize,
        longest_allowed: usize,
        shortest_wanted: usize,
    ) -> Option<FoundMatch> {
        self.insert_before(position);
        if position < self.next_to_insert {
            return None;
        }
        let slot = self.slot_of(word_at(self.input, position)?);
        let search = CandidateSearch {
            start: position,
            row_distance: 0,
            longest_allowed,
            shortest_wanted,
        };
        let found = self.longest_match(slot, search);
        self.insert(position, slot);
        self.go_on_from(position + 1);
        (found.length > 0).then_some(found)
    }

    /// Whether the slot's row may hold an earlier copy of the slot's bytes.
    #[inline]
    pub(crate) fn may_match(&self, slot: RowSlot) -> bool {
        self.rows
            .get(slot.row)
            .is_some_and(|row| row.may_have(slot.tag))
    }

    /// The longest match among the entries of the slot's row with its tag, the latest first,
    /// within the window and at least as long as wanted; [`NOTHING`] if none.
    #[inline(never)]
    pub(crate) fn longest_match(&self, slot: RowSlot, search: CandidateSearch) -> FoundMatch {
        let CandidateSearch {
            start,
            row_distance,
            longest_allowed,
            shortest_wanted,
        } = search;
        let (Some(row), Some(start_word)) = (self.rows.get(slot.row), word_at(self.input, start))
        else {
            return NOTHING;
        };
        let shortest_wanted = shortest_wanted.max(row_distance + self.min_match);
        if shortest_wanted > longest_allowed {
            return NOTHING;
        }
        let lowest = start.saturating_sub(self.window_bytes);
        let reach = start - lowest;
        let stopping_length = self.sufficient_length.min(longest_allowed);
        let latest = row.latest();
        let mut remaining =
            row.matching_entries(slot.tag, self.high_bits_gather) & self.searched_entries;
        let mut best = NOTHING;
        // A longer match must share the four bytes this far into it. At first: the last ones
        // wanted, or, when the row already answers for those (it was found by them), the
        // first ones.
        let mut filter_start = shortest_wanted - FILTER_BYTES;
        if row_distance > 0 {
            filter_start = 0;
        }
        let mut filter = four_bytes_at(self.input, start + filter_start);
        let mut longest = shortest_wanted - 1;
        while remaining != 0 {
            let stored = row.position_of_age(latest, remaining.trailing_zeros()) as usize;
            remaining &= remaining - 1;
            let earlier = stored.wrapping_sub(row_distance);
            // Entries are older and older: past the window, or empty, the rest are too.
            if earlier.wrapping_sub(lowest) >= reach {
                break;
            }
            if four_bytes_at(self.input, earlier + filter_start) != filter {
                continue;
            }
            let length = shared_length(self.input, earlier, start, start_word, longest_allowed);
            if length <= longest {
                continue;
            }
            longest = length;
            best = FoundMatch {
                length: u32::try_from(length).unwrap_or(u32::MAX),
                offset: u32::try_from(start - earlier).unwrap_or(u32::MAX),
            };
            if length >= stopping_length {
                break;
            }
            filter_start = length + 1 - FILTER_BYTES;
            filter = four_bytes_at(self.input, start + filter_start);
        }
        best
    }
}

impl<const TAG_BYTES: usize, const WIDTH: usize> MatchCollector
    for RowSearch<'_, TAG_BYTES, WIDTH>
{
    #[inline]
    fn collect_matches(
        &mut self,
        position: usize,
        longest_allowed: usize,
        found: &mut Vec<FoundMatch>,
    ) -> usize {
        self.insert_before(position);
        let Some(word) = word_at(self.input, position) else {
            return 0;
        };
        let slot = self.slot_of(word);
        self.touch_ahead(position);
        let longest = self.collect_from_row(slot, position, longest_allowed, found);
        self.insert(position, slot);
        self.go_on_from(position + 1);
        longest
    }

    /// The positions whose row holds no entry of their tag. The loop calls nothing, so that
    /// all it needs stays in registers.
    #[inline(never)]
    fn pass_unmatched(&mut self, position: usize, end: usize, last_matched: usize) -> usize {
        self.insert_before(position);
        let mut position = position;
        while position < end {
            let Some(word) = word_at(self.input, position) else {
                break;
            };
            let slot = self.slot_of(word);
            if self.may_match(slot) {
                break;
            }
            self.touch_ahead(position);
            self.insert(position, slot);
            position += 1 + ((position - last_matched) >> UNMATCHED_SKIP_STRENGTH);
        }
        let position = position.min(end);
        self.next_to_insert = position;
        position
    }

    /// The rows insert only the ends of a long range anyway.
    fn leave_out_before(&mut self, _position: usize) {}
}

impl<const TAG_BYTES: usize, const WIDTH: usize> RowSearch<'_, TAG_BYTES, WIDTH> {
    /// The matches of `start` among the entries of its row with its tag, the latest first:
    /// each kept is longer than the one before, and takes its place when their offsets have
    /// the same code (a farther offset of the same code costs the same bits). Returns the
    /// longest's length, 0 without a match.
    #[inline(never)]
    fn collect_from_row(
        &self,
        slot: RowSlot,
        start: usize,
        longest_allowed: usize,
        found: &mut Vec<FoundMatch>,
    ) -> usize {
        let (Some(row), Some(start_word)) = (self.rows.get(slot.row), word_at(self.input, start))
        else {
            return 0;
        };
        if longest_allowed < self.min_match {
            return 0;
        }
        let lowest = start.saturating_sub(self.window_bytes);
        let reach = start - lowest;
        let latest = row.latest();
        let mut remaining =
            row.matching_entries(slot.tag, self.high_bits_gather) & self.searched_entries;
        let mut last_code = 0;
        let mut longest = 0;
        let mut filter_start = self.min_match - FILTER_BYTES;
        let mut filter = four_bytes_at(self.input, start + filter_start);
        while remaining != 0 {
            let earlier = row.position_of_age(latest, remaining.trailing_zeros()) as usize;
            remaining &= remaining - 1;
            // Entries are older and older: past the window, or empty, the rest are too.
            if earlier.wrapping_sub(lowest) >= reach {
                break;
            }
            if four_bytes_at(self.input, earlier + filter_start) != filter {
                continue;
            }
            let length = shared_length(self.input, earlier, start, start_word, longest_allowed);
            if length <= longest || length < self.min_match {
                continue;
            }
            longest = length;
            let longer = FoundMatch {
                length: u32::try_from(length).unwrap_or(u32::MAX),
                offset: u32::try_from(start - earlier).unwrap_or(u32::MAX),
            };
            let code = offset_code(longer.offset);
            // Codes start at 1 for an offset of its own: 0 is no match kept yet.
            match found.last_mut() {
                Some(last) if code == last_code => *last = longer,
                _ => found.push(longer),
            }
            last_code = code;
            if length >= longest_allowed {
                break;
            }
            filter_start = length + 1 - FILTER_BYTES;
            filter = four_bytes_at(self.input, start + filter_start);
        }
        longest
    }
}

/// The first four bytes of a little-endian word.
#[inline]
fn first_four_bytes(word: u64) -> u32 {
    let [first, second, third, fourth, ..] = word.to_le_bytes();
    u32::from_le_bytes([first, second, third, fourth])
}

/// The common length of the bytes at `earlier` and `start`, whose first word is
/// `start_word`, at most `longest`. Most matches end within the first word.
#[inline]
fn shared_length(
    input: &[u8],
    earlier: usize,
    start: usize,
    start_word: u64,
    longest: usize,
) -> usize {
    let Some(earlier_word) = word_at(input, earlier) else {
        return 0;
    };
    let difference = earlier_word ^ start_word;
    if difference != 0 {
        let equal_bytes = (difference.trailing_zeros() / u8::BITS) as usize;
        return equal_bytes.min(longest);
    }
    if longest <= BYTES_PER_WORD {
        return longest;
    }
    let (earlier_rest, start_rest) = (earlier + BYTES_PER_WORD, start + BYTES_PER_WORD);
    BYTES_PER_WORD + length_past_first_word(input, earlier_rest, start_rest, longest)
}

/// Kept out of the candidate loop, whose registers it would take.
#[inline(never)]
fn length_past_first_word(
    input: &[u8],
    earlier: usize,
    start: usize,
    longest_from_match_start: usize,
) -> usize {
    let longest = longest_from_match_start - BYTES_PER_WORD;
    common_length(input, earlier, start, longest)
}

/// One bit per byte of `word` equal to `tag`: bit `k` for byte `k`. Exact: a byte is
/// zero after the XOR exactly when its low seven bits and its high bit are clear.
#[inline]
fn equal_byte_mask(word: u64, tag: u8, high_bits_gather: u64) -> u64 {
    let difference = word ^ (u64::from(tag) * BYTE_BROADCAST);
    let low_bits_set = (difference & LOW_SEVEN_BITS).wrapping_add(LOW_SEVEN_BITS);
    let zero_bytes_high_bit = !(low_bits_set | difference | LOW_SEVEN_BITS);
    (zero_bytes_high_bit >> 7).wrapping_mul(high_bits_gather) >> 56
}

/// `mask`, `WIDTH` bits wide, rotated right by `amount` (below `WIDTH`): the entry at
/// `amount` becomes bit 0.
#[inline]
fn rotate_within<const WIDTH: usize>(mask: u64, amount: usize) -> u64 {
    let kept = (1_u64 << WIDTH) - 1;
    let wrapped = mask << ((WIDTH - amount.min(WIDTH)) % 64);
    ((mask >> (amount % 64)) | wrapped) & kept
}

/// The row width a level's search attempts call for, each compiled apart.
pub(crate) enum Rows<'input> {
    /// Rows of 12 positions, one cache line.
    Twelve(RowMatchFinder<'input, 16, 12>),
    /// Rows of 24 positions, two cache lines.
    TwentyFour(RowMatchFinder<'input, 32, 24>),
    /// Rows of 48 positions, four cache lines.
    FortyEight(RowMatchFinder<'input, 64, 48>),
}

/// `$work` on the finder of the frame's width, bound to `$finder`: the branch is the same
/// for the whole frame.
macro_rules! with_width {
    ($rows:expr, $finder:ident => $work:expr) => {
        match $rows {
            Rows::Twelve($finder) => $work,
            Rows::TwentyFour($finder) => $work,
            Rows::FortyEight($finder) => $work,
        }
    };
}
use alloc::vec::Vec;
pub(crate) use with_width;

impl<'input> Rows<'input> {
    /// Rows for one frame over `tables`, emptied and sized for it.
    pub(crate) fn with_tables(
        input: &'input [u8],
        parameters: RowParameters,
        tables: RowTables,
    ) -> Rows<'input> {
        match parameters.width_log() {
            ..=4 => Rows::Twelve(RowMatchFinder::emptied(input, parameters, tables.twelve)),
            5 => Rows::TwentyFour(RowMatchFinder::emptied(
                input,
                parameters,
                tables.twenty_four,
            )),
            _ => Rows::FortyEight(RowMatchFinder::emptied(
                input,
                parameters,
                tables.forty_eight,
            )),
        }
    }

    /// Rows over a new buffer, keeping slid tables, with `next_to_insert` the first position
    /// not yet inserted. Tables that do not have the parameters' sizes are emptied and sized as
    /// new.
    pub(crate) fn resume(
        input: &'input [u8],
        parameters: RowParameters,
        tables: RowTables,
        next_to_insert: usize,
    ) -> Rows<'input> {
        match parameters.width_log() {
            ..=4 => Rows::Twelve(RowMatchFinder::resumed(
                input,
                parameters,
                tables.twelve,
                next_to_insert,
            )),
            5 => Rows::TwentyFour(RowMatchFinder::resumed(
                input,
                parameters,
                tables.twenty_four,
                next_to_insert,
            )),
            _ => Rows::FortyEight(RowMatchFinder::resumed(
                input,
                parameters,
                tables.forty_eight,
                next_to_insert,
            )),
        }
    }

    /// Inserts every position of a history before `end`, the ones between its two ends as well.
    pub(crate) fn insert_history_before(&mut self, end: usize) {
        with_width!(self, finder => finder.with_search(|search| search.insert_whole_before(end)));
    }

    /// How many rows there are.
    pub(crate) fn row_count(&self) -> usize {
        with_width!(self, finder => finder.rows.len())
    }

    /// Makes the rows of `positions` as they are in `kept`, copied from these before any of the
    /// positions was inserted.
    pub(crate) fn put_back(&mut self, kept: &RowTables, positions: Range<usize>) {
        match self {
            Rows::Twelve(finder) => finder.put_back(&kept.twelve, positions),
            Rows::TwentyFour(finder) => finder.put_back(&kept.twenty_four, positions),
            Rows::FortyEight(finder) => finder.put_back(&kept.forty_eight, positions),
        }
    }

    /// A copy of its tables.
    pub(crate) fn copied_tables(&self) -> RowTables {
        let mut tables = RowTables::default();
        match self {
            Rows::Twelve(finder) => tables.twelve.clone_from(&finder.rows),
            Rows::TwentyFour(finder) => tables.twenty_four.clone_from(&finder.rows),
            Rows::FortyEight(finder) => tables.forty_eight.clone_from(&finder.rows),
        }
        tables
    }

    /// Gives the tables back for the next frame.
    pub(crate) fn into_tables(self) -> RowTables {
        let mut tables = RowTables::default();
        match self {
            Rows::Twelve(finder) => tables.twelve = finder.rows,
            Rows::TwentyFour(finder) => tables.twenty_four = finder.rows,
            Rows::FortyEight(finder) => tables.forty_eight = finder.rows,
        }
        tables
    }

    /// Moves every inserted position down: see [`RowMatchFinder::slide`].
    ///
    /// # Errors
    ///
    /// [`SlideError::PastIndexedPositions`] when the amount passes the positions
    /// inserted; nothing is changed then.
    pub(crate) fn slide(&mut self, removed_bytes: usize) -> Result<(), SlideError> {
        with_width!(self, finder => finder.slide(removed_bytes))
    }

    /// The first position not yet inserted.
    pub(crate) fn next_to_insert(&self) -> usize {
        with_width!(self, finder => finder.next_to_insert)
    }
}

/// One call at a time, for the callers outside a block's parse (`row_parser`) and for a
/// parse of any structure (`lazy_parser`).
impl LongestMatchSearch for Rows<'_> {
    fn insert_up_to(&mut self, end: usize) {
        with_width!(self, finder => finder.with_search(|search| search.insert_before(end)));
    }

    fn best_match(&mut self, position: usize, longest_allowed: usize) -> Option<FoundMatch> {
        self.best_match_at_least(position, longest_allowed, 0)
    }

    fn best_match_at_least(
        &mut self,
        position: usize,
        longest_allowed: usize,
        shortest_wanted: usize,
    ) -> Option<FoundMatch> {
        with_width!(self, finder => finder.with_search(|search| {
            search.search_and_insert(position, longest_allowed, shortest_wanted)
        }))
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
        HIGH_BITS_GATHER, Row, RowOfFortyEight, RowOfTwelve, RowOfTwentyFour, RowParameters,
        RowTables, Rows, equal_byte_mask, rotate_within,
    };
    use crate::match_finder::{FoundMatch, LongestMatchSearch, NO_POSITION, SlideError};

    const WINDOW_BYTES: usize = 4_096;

    fn parameters(search_attempts: u32) -> RowParameters {
        RowParameters {
            hash_log: 12,
            search_attempts,
            min_match: 4,
            sufficient_length: 300,
            window_bytes: WINDOW_BYTES,
            inserted_at_each_end: crate::row_match_finder::INSERTED_AT_EACH_END,
        }
    }

    /// `SplitMix64`'s output function (Steele, Lea, Flood, OOPSLA 2014): well-mixed words.
    fn split_mix(index: u64) -> u64 {
        let mut mixed = index.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^ (mixed >> 31)
    }

    /// Lines of numbered records: matches at many distances.
    fn records(byte_count: usize) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(byte_count + 64);
        let mut index: u64 = 0;
        while bytes.len() < byte_count {
            let line = format!("item {} at {}; ", index * 7 % 89, index % 23);
            bytes.extend_from_slice(line.as_bytes());
            index += 1;
        }
        bytes.truncate(byte_count);
        bytes
    }

    fn is_real(input: &[u8], position: usize, found: FoundMatch) -> bool {
        let length = found.length as usize;
        let earlier = position - found.offset as usize;
        input[earlier..earlier + length] == input[position..position + length]
    }

    #[test]
    fn passing_a_repeated_line_matches_its_latest_copy() {
        let input = b"twenty-byte pattern.".repeat(10);
        let mut rows = Rows::with_tables(&input, parameters(16), RowTables::default());
        let found = rows.best_match(40, 100).unwrap();
        assert_eq!(found.offset, 20);
        assert_eq!(found.length, 100);
    }

    #[test]
    fn breaking_matches_past_the_window_or_shorter_than_four_bytes_are_not_returned() {
        let mut input = b"0123456789abcdef".to_vec();
        input.extend(std::iter::repeat_n(b'-', WINDOW_BYTES));
        input.extend_from_slice(b"0123456789abcdef!");
        let mut rows = Rows::with_tables(&input, parameters(16), RowTables::default());
        let far_copy = WINDOW_BYTES + 16;
        assert_eq!(rows.best_match(far_copy, 16), None);
        assert_eq!(rows.best_match(far_copy + 1, 3), None);
        let last = input.len() - 3;
        assert_eq!(rows.best_match(last, 3), None);
        assert_eq!(rows.next_to_insert(), input.len() - 7);
    }

    #[test]
    fn neutral_kept_tables_give_the_same_matches_as_new_ones() {
        let first = records(20_000);
        let second = records(15_000);
        let mut used = Rows::with_tables(&first, parameters(32), RowTables::default());
        used.insert_up_to(first.len());
        let mut kept = Rows::with_tables(&second, parameters(32), used.into_tables());
        let mut fresh = Rows::with_tables(&second, parameters(32), RowTables::default());
        for position in (0..second.len() - 64).step_by(5) {
            assert_eq!(
                kept.best_match(position, 64),
                fresh.best_match(position, 64)
            );
        }
    }

    /// Slid by any amount (rows have no ring), then resumed over the buffer that dropped those
    /// bytes, the rows find the one-shot matches.
    #[test]
    fn inverse_slid_then_resumed_rows_find_the_one_shot_matches() {
        let input = records(40_000);
        for removed in [1_000, 4_096, 7_777] {
            let mut one_shot = Rows::with_tables(&input, parameters(16), RowTables::default());
            let mut first = Rows::with_tables(&input, parameters(16), RowTables::default());
            one_shot.insert_up_to(12_000);
            first.insert_up_to(12_000);
            first.slide(removed).unwrap();
            let next_to_insert = first.next_to_insert();
            let mut resumed = Rows::resume(
                &input[removed..],
                parameters(16),
                first.into_tables(),
                next_to_insert,
            );
            for position in 12_000..39_000 {
                let expected = one_shot.best_match(position, 200);
                assert_eq!(
                    resumed.best_match(position - removed, 200),
                    expected,
                    "{position}"
                );
            }
        }
    }

    #[test]
    fn inverse_a_slide_past_the_inserted_positions_is_refused() {
        let input = records(10_000);
        let mut rows = Rows::with_tables(&input, parameters(16), RowTables::default());
        rows.insert_up_to(5_000);
        assert_eq!(
            rows.slide(6_000),
            Err(SlideError::PastIndexedPositions {
                removed_bytes: 6_000,
                next_to_insert: 5_000,
            })
        );
        rows.slide(5_000).unwrap();
        let tables = rows.into_tables();
        let mut stored = tables.twelve.iter().flat_map(|row| row.positions);
        assert!(stored.all(|position| position == NO_POSITION));
    }

    /// A resume builds the rows over the slid tables as they are: the tables it gives
    /// back are the very allocations it was given (see the tree's test of the same name).
    #[test]
    fn derived_a_resume_keeps_every_table_allocation() {
        let input = records(30_000);
        let mut rows = Rows::with_tables(&input, parameters(16), RowTables::default());
        rows.insert_up_to(20_000);
        rows.slide(10_000).unwrap();
        let next_to_insert = rows.next_to_insert();
        let tables = rows.into_tables();
        let address = tables.twelve.as_ptr();
        let resumed = Rows::resume(&input[10_000..], parameters(16), tables, next_to_insert);
        let back = resumed.into_tables();
        assert_eq!(back.twelve.as_ptr(), address);
    }

    /// The word-wide tag comparison agrees with comparing each byte.
    #[test]
    fn derived_the_tag_mask_is_the_byte_by_byte_comparison() {
        for index in 0..20_000 {
            let mut word = split_mix(index);
            let tag = u8::try_from(split_mix(index + 1_000_000) % 256).unwrap();
            if index % 3 == 0 {
                let mut bytes = word.to_le_bytes();
                bytes[usize::try_from(index % 8).unwrap()] = tag;
                bytes[usize::try_from(index / 8 % 8).unwrap()] = tag;
                word = u64::from_le_bytes(bytes);
            }
            let mut expected = 0_u64;
            for (byte_index, byte) in word.to_le_bytes().iter().enumerate() {
                if *byte == tag {
                    expected |= 1 << byte_index;
                }
            }
            let mask = equal_byte_mask(word, tag, HIGH_BITS_GATHER);
            assert_eq!(mask, expected, "{word:x} {tag}");
        }
    }

    fn assert_rotation_gives_ages<const WIDTH: usize>() {
        for amount in 0..WIDTH {
            let mask = split_mix(u64::try_from(amount + WIDTH).unwrap()) & u64::MAX >> (64 - WIDTH);
            let rotated = rotate_within::<WIDTH>(mask, amount);
            assert_eq!(rotated >> WIDTH, 0);
            for bit in 0..WIDTH {
                let source = (bit + amount) % WIDTH;
                assert_eq!((rotated >> bit) & 1, (mask >> source) & 1);
            }
        }
    }

    #[test]
    fn derived_rotation_within_a_row_moves_each_entry_to_its_age() {
        assert_rotation_gives_ages::<12>();
        assert_rotation_gives_ages::<24>();
        assert_rotation_gives_ages::<48>();
    }

    /// What the layout is for: a search or an insertion brings one row, so one, two or four
    /// aligned lines of 64 bytes, never a line shared with another row.
    #[test]
    fn derived_a_row_fills_whole_aligned_cache_lines() {
        assert_eq!(size_of::<RowOfTwelve>(), 64);
        assert_eq!(size_of::<RowOfTwentyFour>(), 128);
        assert_eq!(size_of::<RowOfFortyEight>(), 256);
        assert_eq!(align_of::<RowOfTwelve>(), 64);
        assert_eq!(align_of::<RowOfFortyEight>(), 64);
    }

    /// A row's entries, latest first, are the latest positions inserted with their tags.
    fn assert_row_keeps_the_latest<const TAG_BYTES: usize, const WIDTH: usize>() {
        let mut row = Row::<TAG_BYTES, WIDTH>::EMPTY;
        let tag_at = |position: u32| u8::try_from(split_mix(u64::from(position)) % 5).unwrap();
        for position in 0..200_u32 {
            row.insert(position, tag_at(position));
            for tag in 0..5 {
                let matching = row.matching_entries(tag, HIGH_BITS_GATHER);
                assert!(matching == 0 || row.may_have(tag), "{position} {tag}");
                for age in 0..u32::try_from(WIDTH).unwrap().min(position + 1) {
                    let is_marked = (matching >> age) & 1 == 1;
                    assert_eq!(is_marked, tag_at(position - age) == tag);
                    assert_eq!(row.position_of_age(row.latest(), age), position - age);
                }
            }
        }
    }

    #[test]
    fn passing_a_row_keeps_its_latest_positions_with_their_tags() {
        assert_row_keeps_the_latest::<16, 12>();
        assert_row_keeps_the_latest::<32, 24>();
        assert_row_keeps_the_latest::<64, 48>();
    }

    /// The byte written to bring a row into the cache is no entry of it.
    #[test]
    fn neutral_touching_a_row_changes_none_of_its_entries() {
        let mut row = RowOfTwelve::EMPTY;
        for position in 0..30 {
            row.insert(position, 7);
        }
        let mut touched = row;
        touched.touch(9);
        assert!(!touched.may_have(9));
        assert_eq!(touched.matching_entries(9, HIGH_BITS_GATHER), 0);
        assert_eq!(
            touched.matching_entries(7, HIGH_BITS_GATHER),
            row.matching_entries(7, HIGH_BITS_GATHER)
        );
        assert_eq!(touched.positions, row.positions);
    }

    /// Fewer attempts than a row's entries search its latest ones only.
    #[test]
    fn breaking_a_copy_older_than_the_entries_searched_is_not_returned() {
        let input = b"twenty-byte pattern.".repeat(10);
        let mut few = Rows::with_tables(&input, parameters(1), RowTables::default());
        few.insert_up_to(60);
        assert_eq!(few.best_match(60, 100).unwrap().offset, 20);
        let mut spaced = b"abcdefgh".to_vec();
        for filler in 0..4_u8 {
            spaced.extend_from_slice(b"abcde");
            spaced.extend(std::iter::repeat_n(filler, 5));
        }
        spaced.extend_from_slice(b"abcdefgh--------");
        let position = spaced.len() - 16;
        let searched = |attempts| {
            let mut rows = Rows::with_tables(&spaced, parameters(attempts), RowTables::default());
            rows.best_match(position, 8).unwrap().length
        };
        assert_eq!(searched(16), 8);
        assert_eq!(searched(2), 5);
    }

    /// Every match is real, within the window, at least 4 and at most the allowed bytes.
    #[test]
    fn derived_found_matches_are_real_and_within_bounds() {
        let input = records(30_000);
        let mut rows = Rows::with_tables(&input, parameters(64), RowTables::default());
        for position in 0..input.len() - 40 {
            let Some(found) = rows.best_match(position, 40) else {
                continue;
            };
            assert!(is_real(&input, position, found), "{position}");
            assert!((4..=40).contains(&found.length));
            assert!(found.offset as usize <= WINDOW_BYTES);
        }
    }
}

/// The rows as a price search reads them.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod collector_tests {
    use super::{RowParameters, RowTables, Rows, UNMATCHED_SKIP_STRENGTH};
    use crate::match_finder::{FoundMatch, LongestMatchSearch, MatchCollector, offset_code};

    const WINDOW_BYTES: usize = 4_096;
    const EVERY_WIDTH: [u32; 3] = [16, 32, 64];

    fn rows_over(input: &[u8], search_attempts: u32) -> Rows<'_> {
        let parameters = RowParameters {
            hash_log: 12,
            search_attempts,
            min_match: 5,
            sufficient_length: 300,
            window_bytes: WINDOW_BYTES,
            inserted_at_each_end: crate::row_match_finder::INSERTED_AT_EACH_END,
        };
        Rows::with_tables(input, parameters, RowTables::default())
    }

    /// `SplitMix64`'s output function (Steele, Lea, Flood, OOPSLA 2014): well-mixed words.
    fn split_mix(index: u64) -> u64 {
        let mut mixed = index.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^ (mixed >> 31)
    }

    /// Numbered records with random bytes between them.
    fn records_and_noise(byte_count: usize) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(byte_count + 64);
        let mut index: u64 = 0;
        while bytes.len() < byte_count {
            let draw = split_mix(index);
            let line = format!("output {} of transaction {}; ", index % 7, draw % 61);
            bytes.extend_from_slice(line.as_bytes());
            bytes.extend_from_slice(&draw.to_le_bytes());
            bytes.extend_from_slice(&split_mix(draw).to_le_bytes());
            index += 1;
        }
        bytes.truncate(byte_count);
        bytes
    }

    /// Every match collected at every position, and the longest's length each time.
    fn collected(input: &[u8], search_attempts: u32) -> Vec<(usize, Vec<FoundMatch>)> {
        let mut rows = rows_over(input, search_attempts);
        let mut by_position = Vec::new();
        with_width!(&mut rows, finder => finder.with_search(|search| {
            for position in 0..input.len() {
                let mut found = Vec::new();
                let allowed = (input.len() - position).min(200);
                let longest = search.collect_matches(position, allowed, &mut found);
                by_position.push((longest, found));
            }
        }));
        by_position
    }

    /// The nearest copy and a farther, longer one are both given, the shorter first.
    #[test]
    fn passing_a_nearer_shorter_match_comes_before_a_farther_longer_one() {
        let mut input = b"ABCDEFGHIJKL".to_vec();
        input.extend((0..200_u8).map(|index| index | 0x80));
        input.extend_from_slice(b"ABCDEF00");
        let position = input.len();
        input.extend_from_slice(b"ABCDEFGHIJKL....");
        for attempts in EVERY_WIDTH {
            let expected = vec![
                FoundMatch {
                    length: 6,
                    offset: 8,
                },
                FoundMatch {
                    length: 12,
                    offset: u32::try_from(position).unwrap(),
                },
            ];
            assert_eq!(collected(&input, attempts)[position], (12, expected));
        }
    }

    /// No match without eight readable bytes, past the window, or where fewer bytes are
    /// allowed than the shortest match has.
    #[test]
    fn breaking_positions_without_a_match_of_use_give_none() {
        let mut input = b"0123456789abcdef".to_vec();
        input.extend(std::iter::repeat_n(b'-', WINDOW_BYTES));
        input.extend_from_slice(b"0123456789abcdef");
        let by_position = collected(&input, 16);
        assert_eq!(by_position[WINDOW_BYTES + 16], (0, Vec::new()));
        assert_eq!(by_position[input.len() - 3], (0, Vec::new()));
        let repeated = b"0123456789".repeat(3);
        let mut rows = rows_over(&repeated, 16);
        with_width!(&mut rows, finder => finder.with_search(|search| {
            let mut found = Vec::new();
            assert_eq!(search.collect_matches(10, 4, &mut found), 0);
            assert_eq!(found, Vec::new());
        }));
    }

    /// A position passed over near the last match had no match to give: collecting there
    /// gives none.
    #[test]
    fn neutral_positions_passed_over_near_a_match_have_none() {
        let input = records_and_noise(20_000);
        for attempts in EVERY_WIDTH {
            let by_position = collected(&input, attempts);
            let mut rows = rows_over(&input, attempts);
            let mut passed_over = 0;
            with_width!(&mut rows, finder => finder.with_search(|search| {
                let mut position = 0;
                while position < input.len() {
                    let next = search.pass_unmatched(position, input.len(), position);
                    assert!(next - position < 1 << UNMATCHED_SKIP_STRENGTH);
                    let passed = by_position[position..next].iter();
                    let longest_passed = passed.map(|(longest, _)| *longest).max();
                    assert_eq!(longest_passed.unwrap_or(0), 0, "from {position} to {next}");
                    passed_over += next - position;
                    let mut found = Vec::new();
                    let allowed = (input.len() - next).min(200);
                    let longest = search.collect_matches(next, allowed, &mut found);
                    assert_eq!((longest, found), by_position[next], "position {next}");
                    position = next + 1;
                }
            }));
            assert!(passed_over > 3_000, "{passed_over}");
        }
    }

    /// Asked for every match or for the longest only, the rows give the same longest.
    #[test]
    fn inverse_the_longest_collected_is_the_longest_match() {
        let input = records_and_noise(20_000);
        for attempts in EVERY_WIDTH {
            let mut rows = rows_over(&input, attempts);
            for (position, (longest, found)) in collected(&input, attempts).iter().enumerate() {
                let allowed = (input.len() - position).min(200);
                let best = rows.best_match(position, allowed);
                assert_eq!(found.last().copied(), best, "position {position}");
                assert_eq!(best.map_or(0, |best| best.length as usize), *longest);
            }
        }
    }

    /// Whatever the input: matches are real, within the window, longer and longer, and of
    /// dearer and dearer offset codes. Far from the last match, the rows pass over several
    /// positions at a time, and never past the end.
    #[test]
    fn derived_collected_matches_are_real_and_grow_and_the_steps_stay_within_the_end() {
        let input = records_and_noise(20_000);
        for (position, (_, found)) in collected(&input, 64).iter().enumerate() {
            for each in found {
                let earlier = position - each.offset as usize;
                let length = each.length as usize;
                assert!(length >= 5 && each.offset as usize <= WINDOW_BYTES);
                assert_eq!(
                    input[earlier..earlier + length],
                    input[position..position + length]
                );
            }
            for pair in found.windows(2) {
                assert!(pair[1].length > pair[0].length);
                assert!(offset_code(pair[1].offset) > offset_code(pair[0].offset));
            }
        }
        let noise: Vec<u8> = (0..8_000)
            .flat_map(|index| split_mix(index).to_le_bytes())
            .collect();
        let mut rows = rows_over(&noise, 16);
        with_width!(&mut rows, finder => finder.with_search(|search| {
            for end in [1, 5_000, 63_990] {
                assert!(search.pass_unmatched(end - 1, end, 0) <= end);
            }
        }));
    }
}
