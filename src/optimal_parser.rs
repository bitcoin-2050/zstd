// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Optimal parsing for the high levels: a shortest-path search over the positions of a block,
//! where each step is a literal or a match and costs its estimated bits (prices in 1/256 of
//! a bit, as `cost` counts them).
//!
//! The technique is the classic one of LZ compressors that minimize a price (as LZMA's and
//! zstd's `btopt`): prices come from the statistics of the previous parse (literal bytes, and
//! the literals length, match length and offset codes), every position keeps the cheapest way
//! to reach it, with the repeat offsets and literal run of that way, and the cheapest path is
//! read back from the block's end.

use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

use crate::cost::{COST_UNITS_PER_BIT, cost_of_count, entropy_term};
use crate::fast_match_finder::append_literals_wide;
use crate::fse::{FseAlphabet, predefined_distribution};
use crate::huffman_encode::HuffmanEncodeTable;
use crate::match_finder::{
    BlockParse, FoundMatch, MatchCollector, PassedRun, common_length, four_bytes_at, offset_code,
    shares_first_bytes, word_at,
};
use crate::sequences::{
    LITERALS_LENGTH_CODES, MATCH_LENGTH_CODES, SMALLEST_MATCH_LENGTH, resolve_offset,
};
use crate::sequences_encode::{EncodedSequence, SequenceTablesState, StoredTable, sequence_codes};

const UNREACHED: u32 = u32::MAX;
const LITERAL_SYMBOLS: usize = 256;
const OFFSET_CODES: usize = 32;
/// The shortest code of a Huffman tree is one bit: a literal never takes less, however frequent.
const LEAST_LITERAL_PRICE: u32 = COST_UNITS_PER_BIT;
/// What a match costs a walk beside its offset's extra bits: its three codes, in bits. Between 4 and
/// 12, the frames change by a thousandth.
const WALKED_CODES_BITS: u32 = 8;

/// How many times each symbol was used, the basis of the prices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Statistics {
    literals: Vec<u32>,
    literals_length_codes: Vec<u32>,
    match_length_codes: Vec<u32>,
    offset_codes: Vec<u32>,
}

impl Statistics {
    /// Before any parse: the block's own bytes for the literals, and the predefined
    /// distributions for the codes.
    pub(crate) fn initial(block: &[u8]) -> Statistics {
        let mut literals = vec![0_u32; LITERAL_SYMBOLS];
        for byte in block {
            if let Some(count) = literals.get_mut(usize::from(*byte)) {
                *count += 1;
            }
        }
        Statistics {
            literals,
            literals_length_codes: predefined_counts(
                FseAlphabet::LiteralsLengths,
                LITERALS_LENGTH_CODES.len(),
            ),
            match_length_codes: predefined_counts(
                FseAlphabet::MatchLengths,
                MATCH_LENGTH_CODES.len(),
            ),
            offset_codes: predefined_counts(FseAlphabet::Offsets, OFFSET_CODES),
        }
    }

    /// Before any parse too, but where offsets just used come back and literals are few: sequences of one
    /// or two literals, then a copy as far back as the one before.
    pub(crate) fn near(block: &[u8]) -> Statistics {
        let favouring = |favoured: [u32; 2], code_count: usize| {
            let others = core::iter::repeat_n(1, code_count - favoured.len());
            favoured.into_iter().chain(others).collect()
        };
        Statistics {
            literals_length_codes: favouring([4, 2], LITERALS_LENGTH_CODES.len()),
            match_length_codes: vec![1; MATCH_LENGTH_CODES.len()],
            offset_codes: favouring([6, 3], OFFSET_CODES),
            ..Statistics::initial(block)
        }
    }

    /// What a plain walk over the gathered matches uses: at each position the longest match,
    /// unless the next position has a longer one still. It costs a small part of a pass and
    /// starts the prices much nearer the end than the block's bytes and the predefined
    /// distributions do (small inputs, level 16 in one pass: 1.8 % smaller).
    ///
    /// A match is counted only if it costs less than the literals it copies. In a text of few
    /// letters, such as hexadecimal, a short one costs more: counted all the same, those made the
    /// prices that made them look cheap, and the frames of such texts up to 18 % larger.
    pub(crate) fn from_walk(candidates: &CandidateStore, block: &[u8]) -> Statistics {
        let mut statistics = Statistics::empty();
        let mut run_start = 0;
        let mut position = 0;
        let mut last_offset = 0;
        let literal_price = average_literal_price(block);
        while position < block.len() {
            let here = candidates.longest_at(position);
            let is_longest =
                here.length > 0 && here.length + 1 >= candidates.longest_at(position + 1).length;
            let is_repeated = here.offset == last_offset;
            if !is_longest || !(is_repeated || costs_less_than_literals(here, literal_price)) {
                position += 1;
                continue;
            }
            let run = block.get(run_start..position).unwrap_or_default();
            let sequence = EncodedSequence {
                literals_length: u32::try_from(run.len()).unwrap_or(u32::MAX),
                match_length: here.length,
                offset_value: if is_repeated { 1 } else { here.offset + 3 },
            };
            statistics.add_parsed(&[sequence], run);
            last_offset = here.offset;
            position += here.length as usize;
            run_start = position;
        }
        statistics.add_parsed(&[], block.get(run_start..).unwrap_or_default());
        statistics
    }

    /// No symbol seen yet.
    fn empty() -> Statistics {
        Statistics {
            literals: vec![0; LITERAL_SYMBOLS],
            literals_length_codes: vec![0; LITERALS_LENGTH_CODES.len()],
            match_length_codes: vec![0; MATCH_LENGTH_CODES.len()],
            offset_codes: vec![0; OFFSET_CODES],
        }
    }

    /// Those of blocks the tables of a dictionary code best: a literal is as frequent as its code is
    /// short, and a code of a sequence as it has states. None if a table is missing, or has one symbol.
    pub(crate) fn of_tables(
        tree: &HuffmanEncodeTable,
        tables: &SequenceTablesState,
    ) -> Option<Statistics> {
        let counts_of = |table: &Option<StoredTable>, symbol_count: usize| {
            let states = table.as_ref()?.state_counts()?;
            Some(states.map(u32::from).take(symbol_count).collect())
        };
        Some(Statistics {
            literals: tree.code_frequencies().collect(),
            literals_length_codes: counts_of(
                &tables.literals_lengths,
                LITERALS_LENGTH_CODES.len(),
            )?,
            match_length_codes: counts_of(&tables.match_lengths, MATCH_LENGTH_CODES.len())?,
            offset_codes: counts_of(&tables.offsets, OFFSET_CODES)?,
        })
    }

    /// The symbols a parse used.
    pub(crate) fn from_parse(parse: &BlockParse) -> Statistics {
        let mut statistics = Statistics::empty();
        statistics.add_parsed(&parse.sequences, &parse.literals);
        statistics
    }

    /// What these symbols take in a block, in [`COST_UNITS_PER_BIT`]: each at its share of its kind, and
    /// the bits that follow the codes.
    pub(crate) fn coded_cost(&self) -> u64 {
        let literals_length_bits = LITERALS_LENGTH_CODES
            .iter()
            .map(|(_, bits)| u32::from(*bits));
        let match_length_bits = MATCH_LENGTH_CODES.iter().map(|(_, bits)| u32::from(*bits));
        literals_cost(&self.literals)
            + coded_symbols_cost(&self.literals_length_codes, literals_length_bits)
            + coded_symbols_cost(&self.match_length_codes, match_length_bits)
            + coded_symbols_cost(&self.offset_codes, 0..)
    }

    /// Adds the symbols of `sequences` and of the `literals` they copy.
    pub(crate) fn add_parsed(&mut self, sequences: &[EncodedSequence], literals: &[u8]) {
        for byte in literals {
            increment(&mut self.literals, usize::from(*byte));
        }
        for sequence in sequences {
            let (literals_length, offset, match_length) = sequence_codes(sequence);
            increment(
                &mut self.literals_length_codes,
                usize::from(literals_length),
            );
            increment(&mut self.match_length_codes, usize::from(match_length));
            increment(&mut self.offset_codes, usize::from(offset));
        }
    }

    /// Every count divided by `divisor`, rounded up so that a symbol seen stays possible:
    /// an earlier block's statistics, as a prior that the counts of the block being
    /// parsed soon outweigh.
    pub(crate) fn weakened(&self, divisor: u32) -> Statistics {
        let weaken = |counts: &[u32]| -> Vec<u32> {
            counts
                .iter()
                .map(|count| count.div_ceil(divisor.max(1)))
                .collect()
        };
        Statistics {
            literals: weaken(&self.literals),
            literals_length_codes: weaken(&self.literals_length_codes),
            match_length_codes: weaken(&self.match_length_codes),
            offset_codes: weaken(&self.offset_codes),
        }
    }
}

/// The entropy of the symbols counted, in [`COST_UNITS_PER_BIT`].
fn entropy_cost(counts: &[u32]) -> u64 {
    let total = counts.iter().sum();
    let counts_terms: u64 = counts.iter().map(|count| entropy_term(*count)).sum();
    entropy_term(total).saturating_sub(counts_terms)
}

/// What the literals counted take: their entropy, or one bit each where a byte is so frequent that its
/// entropy is less.
fn literals_cost(counts: &[u32]) -> u64 {
    let total: u64 = counts.iter().map(|count| u64::from(*count)).sum();
    entropy_cost(counts).max(total * u64::from(LEAST_LITERAL_PRICE))
}

/// The entropy of the codes counted, with the bits that follow each.
fn coded_symbols_cost(counts: &[u32], following_bits: impl Iterator<Item = u32>) -> u64 {
    let mut cost = entropy_cost(counts);
    for (count, bits) in counts.iter().zip(following_bits) {
        cost += u64::from(*count) * u64::from(bits * COST_UNITS_PER_BIT);
    }
    cost
}

/// What a byte of `block` costs as a literal on average, in [`COST_UNITS_PER_BIT`]: its entropy.
fn average_literal_price(block: &[u8]) -> u64 {
    let mut counts = [0_u32; LITERAL_SYMBOLS];
    for byte in block {
        increment(&mut counts, usize::from(*byte));
    }
    let total = u64::try_from(block.len()).unwrap_or(u64::MAX);
    entropy_cost(&counts) / total.max(1)
}

/// Whether a match with an offset of its own costs less than its bytes as literals.
fn costs_less_than_literals(found: FoundMatch, literal_price: u64) -> bool {
    let offset_bits = found.offset.max(1).ilog2();
    let match_price = (offset_bits + WALKED_CODES_BITS) * COST_UNITS_PER_BIT;
    u64::from(found.length) * literal_price > u64::from(match_price)
}

fn increment(counts: &mut [u32], index: usize) {
    if let Some(count) = counts.get_mut(index) {
        *count += 1;
    }
}

fn predefined_counts(alphabet: FseAlphabet, size: usize) -> Vec<u32> {
    let distribution = predefined_distribution(alphabet);
    let mut counts = vec![0_u32; size];
    for (count, probability) in counts.iter_mut().zip(distribution.probabilities()) {
        *count = u32::from(probability.unsigned_abs());
    }
    counts
}

fn code_index(value: u32, codes: &[(u32, u8)]) -> usize {
    codes
        .partition_point(|(baseline, _)| *baseline <= value)
        .saturating_sub(1)
}

/// Writes `-log2` of each symbol's frequency to `prices`, with one added to every count so
/// that an unseen symbol stays possible.
fn price_symbols(counts: &[u32], prices: &mut [u32]) {
    let total = counts.iter().map(|count| count + 1).sum();
    for (price, count) in prices.iter_mut().zip(counts) {
        *price = cost_of_count(count + 1, total);
    }
}

/// Match lengths whose price is looked up rather than computed from its code: every length
/// the search relaxes one by one. The levels' targets stop below it (999 at most), and a longer
/// one the caller sets is held to it: a longer match is taken whole.
pub(crate) const MOST_PRICED_LENGTHS: usize = 1024;
/// Literal runs whose price is looked up as they are; a longer one's by its logarithm: from
/// 64 literals on, a code covers the runs between two powers of two (RFC 8878,
/// 3.1.1.3.2.1.1).
const PRICED_RUNS: usize = 64;

/// The prices of one part of a block. Kept from part to part, so that nothing is allocated.
#[derive(Debug, Clone)]
pub(crate) struct Prices {
    literals: [u32; LITERAL_SYMBOLS],
    match_length_codes: [u32; MATCH_LENGTH_CODES.len()],
    literals_length_codes: [u32; LITERALS_LENGTH_CODES.len()],
    /// Price of each offset code with its extra bits.
    offset_codes: [u32; OFFSET_CODES],
    short_runs: [u32; PRICED_RUNS],
    /// By their logarithm.
    long_runs: [u32; u32::BITS as usize],
    /// Whether a sequence of one literal is coded in fewer bits than one without: only then is a match
    /// that literals beat looked at again. Looked at everywhere, it made other files 0.3 % larger
    /// (`osdb` of the Silesia corpus at level 19).
    is_one_literal_cheaper_than_none: bool,
    /// Price of each match length below the level's target, as a node's high half
    /// ([`price_above`]).
    match_lengths: Vec<u64>,
}

impl Default for Prices {
    fn default() -> Prices {
        Prices {
            literals: [0; LITERAL_SYMBOLS],
            match_length_codes: [0; MATCH_LENGTH_CODES.len()],
            literals_length_codes: [0; LITERALS_LENGTH_CODES.len()],
            offset_codes: [0; OFFSET_CODES],
            short_runs: [0; PRICED_RUNS],
            long_runs: [0; u32::BITS as usize],
            is_one_literal_cheaper_than_none: false,
            match_lengths: Vec::new(),
        }
    }
}

impl Prices {
    /// New prices with a table of every match length the search may relax one by one.
    #[cfg(test)]
    pub(crate) fn from_statistics(statistics: &Statistics) -> Prices {
        let mut prices = Prices::default();
        prices.refresh(statistics, MOST_PRICED_LENGTHS);
        prices
    }

    /// Prices by `statistics`, the match lengths below `nice_length` in their table.
    pub(crate) fn refresh(&mut self, statistics: &Statistics, nice_length: usize) {
        price_symbols(&statistics.literals, &mut self.literals);
        for price in &mut self.literals {
            *price = (*price).max(LEAST_LITERAL_PRICE);
        }
        price_symbols(
            &statistics.literals_length_codes,
            &mut self.literals_length_codes,
        );
        price_symbols(&statistics.match_length_codes, &mut self.match_length_codes);
        price_symbols(&statistics.offset_codes, &mut self.offset_codes);
        for (extra_bits, price) in (0..).zip(&mut self.offset_codes) {
            *price += extra_bits * COST_UNITS_PER_BIT;
        }
        let runs = length_prices(&LITERALS_LENGTH_CODES, &self.literals_length_codes);
        for (slot, price) in self.short_runs.iter_mut().zip(runs) {
            *slot = price;
        }
        self.is_one_literal_cheaper_than_none = self.literals_length(1) < self.literals_length(0);
        for (logarithm, price) in self.long_runs.iter_mut().enumerate() {
            *price = coded_price(
                1 << logarithm,
                &LITERALS_LENGTH_CODES,
                &self.literals_length_codes,
            );
        }
        // The shortest match has the first code: no shorter length is asked for.
        let too_short = core::iter::repeat_n(0, SMALLEST_MATCH_LENGTH);
        let lengths = length_prices(&MATCH_LENGTH_CODES, &self.match_length_codes);
        let priced = nice_length.min(MOST_PRICED_LENGTHS);
        self.match_lengths.clear();
        self.match_lengths
            .extend(too_short.chain(lengths).take(priced).map(price_above));
    }

    #[inline]
    fn literal(&self, byte: u8) -> u32 {
        self.literals
            .get(usize::from(byte))
            .copied()
            .unwrap_or(UNREACHED / 4)
    }

    #[inline]
    fn literals_length(&self, length: u32) -> u32 {
        match self.short_runs.get(length as usize) {
            Some(price) => *price,
            None => self
                .long_runs
                .get(length.max(1).ilog2() as usize)
                .copied()
                .unwrap_or(UNREACHED / 4),
        }
    }

    /// The price of one match length, whatever it is.
    #[inline]
    fn match_length(&self, length: u32) -> u64 {
        match self.match_lengths.get(length as usize) {
            Some(price) => *price,
            None => price_above(coded_price(
                length,
                &MATCH_LENGTH_CODES,
                &self.match_length_codes,
            )),
        }
    }

    #[inline]
    fn offset(&self, offset_value: u32) -> u32 {
        self.offset_codes
            .get(offset_value.max(1).ilog2() as usize)
            .copied()
            .unwrap_or(UNREACHED / 4)
    }
}

/// The prices of the lengths from the first code's on, in order: each code's price and extra
/// bits, once per length it covers.
fn length_prices<'codes>(
    codes: &'codes [(u32, u8)],
    code_prices: &'codes [u32],
) -> impl Iterator<Item = u32> + 'codes {
    codes
        .iter()
        .zip(code_prices)
        .flat_map(|((_, extra_bits), code_price)| {
            let price = code_price + u32::from(*extra_bits) * COST_UNITS_PER_BIT;
            core::iter::repeat_n(price, 1 << extra_bits)
        })
}

fn coded_price(value: u32, codes: &[(u32, u8)], code_prices: &[u32]) -> u32 {
    let index = code_index(value, codes);
    let extra_bits = codes.get(index).map_or(0, |(_, bits)| u32::from(*bits));
    let code_price = code_prices.get(index).copied().unwrap_or(UNREACHED / 4);
    code_price + extra_bits * COST_UNITS_PER_BIT
}

/// The finder's matches at every position of a block, gathered once and reused by every
/// pass of the search (they do not depend on prices). Kept from block to block, so that
/// its buffers are allocated once.
#[derive(Debug, Default, Clone)]
pub(crate) struct CandidateStore {
    starts: Vec<u32>,
    matches: Vec<FoundMatch>,
    /// The matches of a nice length, inside which none is gathered, each after the index in
    /// the block where it starts.
    long_matches: Vec<(usize, FoundMatch)>,
    /// Those of the position where a run passed over ends, while its inside is given them.
    tail_copies: Vec<TailCopy>,
}

/// A match found where a run passed over ends, and how many bytes before it the same copy holds.
#[derive(Debug, Clone, Copy)]
struct TailCopy {
    found: FoundMatch,
    held_before: usize,
}

impl TailCopy {
    /// The same copy `byte_count` bytes before the tail; none if it does not hold there.
    fn extended_back(&self, byte_count: usize) -> Option<FoundMatch> {
        if byte_count > self.held_before {
            return None;
        }
        let length = self.found.length as usize + byte_count;
        Some(found_match(length, self.found.offset as usize))
    }
}

const NO_MATCH: FoundMatch = FoundMatch {
    length: 0,
    offset: 0,
};

/// The same copy at the position before, if it holds there.
#[inline]
fn one_byte_longer(found: FoundMatch) -> FoundMatch {
    FoundMatch {
        length: found.length + 1,
        ..found
    }
}

/// Whether `found` is longer than `other`, or as long and with a cheaper offset.
#[inline]
fn is_better(found: FoundMatch, other: FoundMatch) -> bool {
    let is_as_long = found.length == other.length;
    found.length > other.length
        || (is_as_long && offset_code(found.offset) < offset_code(other.offset))
}

fn found_match(length: usize, offset: usize) -> FoundMatch {
    FoundMatch {
        length: u32::try_from(length).unwrap_or(u32::MAX),
        offset: u32::try_from(offset).unwrap_or(u32::MAX),
    }
}

/// A match is extended back over this many positions at most: more than there are between two inserted
/// inside a match taken whole.
const MOST_POSITIONS_BACK: usize = 16;

impl CandidateStore {
    /// Gathers the matches of `block_start..block_end`, replacing the previous block's.
    /// Inside a match of at least `nice_length` the search tries no match (see
    /// `shortest_paths`), so none is gathered there either; the finder still inserts those
    /// positions at the next search. A repeat match may lead the search there all the same: it
    /// goes on with the rest of that match ([`Self::rest_of_long_match`]).
    #[inline(never)]
    pub(crate) fn gather(
        &mut self,
        finder: &mut impl MatchCollector,
        block_start: usize,
        block_end: usize,
        nice_length: usize,
    ) {
        self.starts.clear();
        self.matches.clear();
        self.long_matches.clear();
        let mut position = block_start;
        let mut last_matched = block_start;
        let extends_back = finder.is_to_extend_back();
        // The last position that has a match, and its longest.
        let (mut last_position, mut last_found) = (usize::MAX, NO_MATCH);
        while position < block_end {
            let unmatched_end = finder.pass_unmatched(position, block_end, last_matched);
            self.start_positions(unmatched_end - position);
            position = unmatched_end;
            if position >= block_end {
                break;
            }
            self.start_positions(1);
            let longest_allowed = block_end - position;
            let longest = finder.collect_matches(position, longest_allowed, &mut self.matches);
            if longest > 0 {
                last_matched = position;
                if extends_back {
                    let found = self.matches.last().copied().unwrap_or(NO_MATCH);
                    let is_next = last_position.wrapping_add(1) == position;
                    let before = if is_next { last_found } else { NO_MATCH };
                    // Seldom true: most copies are those of the position before, one byte shorter.
                    if is_better(one_byte_longer(found), before)
                        && finder.holds_one_byte_before(position, found.offset)
                    {
                        self.extend_back(finder, block_start, position);
                    }
                    (last_position, last_found) = (position, found);
                }
            } else if let Some(run) = finder.passed_run(position) {
                last_matched = position;
                let rest_of_run = PassedRun {
                    first: position,
                    ..run
                };
                let block = block_start..block_end;
                self.starts.pop();
                position = self.gather_run(finder, rest_of_run, block, nice_length);
                continue;
            }
            if longest >= nice_length
                && let Some(found) = self.matches.last()
            {
                self.long_matches.push((position - block_start, *found));
            }
            position += 1;
            if longest >= nice_length {
                let inside = longest.saturating_sub(1);
                self.start_positions(inside);
                position += inside;
            }
        }
        self.start_positions(1);
    }

    /// Gives the longest match of `position`, the last one gathered, to the positions before it that the
    /// same copy holds too, one byte longer at each, as long as theirs are not as good.
    ///
    /// The positions inside a match taken whole are not all in the structure: the first ones of a later
    /// copy may find nothing there, or an older copy, where the next one finds it.
    fn extend_back(&mut self, finder: &impl MatchCollector, block_start: usize, position: usize) {
        let Some(mut longer) = self.matches.last().copied() else {
            return;
        };
        let lowest = self.lowest_to_extend_to(block_start, position);
        for after in (lowest + 1..=position).rev() {
            let index = after - 1 - block_start;
            longer.length += 1;
            if !is_better(longer, self.longest_at(index))
                || !finder.holds_one_byte_before(after, longer.offset)
            {
                return;
            }
            self.add_longest(index, longer);
        }
    }

    /// The first position that a match of `position` is extended back to, at most: none within a match
    /// taken whole.
    fn lowest_to_extend_to(&self, block_start: usize, position: usize) -> usize {
        let last_whole = self.long_matches.last();
        let whole_end = last_whole.map_or(0, |(start, whole)| start + whole.length as usize);
        let farthest = position.saturating_sub(MOST_POSITIONS_BACK);
        farthest.max(block_start + whole_end).min(position)
    }

    /// Adds `found`, better than the longest match at `index`: in place of it when the offset costs no
    /// more.
    fn add_longest(&mut self, index: usize, found: FoundMatch) {
        let last = self.matches_at(index).last().copied();
        let end = self.start_of(index + 1);
        let replaces =
            last.is_some_and(|last| offset_code(last.offset) >= offset_code(found.offset));
        if replaces {
            if let Some(replaced) = self.matches.get_mut(end - 1) {
                *replaced = found;
            }
            return;
        }
        self.matches.insert(end, found);
        for start in self.starts.iter_mut().skip(index + 1) {
            *start += 1;
        }
    }

    /// Gathers the matches of the positions of `run` up to its tail: the rest of the run
    /// itself, and those of the tail that hold back to each position. Returns the next position to
    /// gather, past a match taken whole if there is one.
    fn gather_run(
        &mut self,
        finder: &mut impl MatchCollector,
        run: PassedRun,
        block: Range<usize>,
        nice_length: usize,
    ) -> usize {
        let lowest = self.lowest_to_extend_to(block.start, run.first);
        self.find_tail_copies(finder, run, lowest, block.end);
        self.give_tail_copies_before(run.first, lowest, run.tail_start, block.start);
        for position in run.first..run.tail_start {
            self.start_positions(1);
            let to_tail = run.tail_start - position;
            let mut longest = found_match(run.end - position, run.period);
            self.matches.push(longest);
            for copy in &self.tail_copies {
                let extended = copy.extended_back(to_tail);
                if let Some(longer) = extended.filter(|longer| longer.length > longest.length) {
                    longest = longer;
                    self.matches.push(longest);
                }
            }
            let length = longest.length as usize;
            if length >= nice_length {
                self.long_matches.push((position - block.start, longest));
                self.start_positions(length - 1);
                return position + length;
            }
        }
        run.tail_start
    }

    /// Finds the copies of what follows `run`: the matches where its tail starts that go past its end.
    fn find_tail_copies(
        &mut self,
        finder: &mut impl MatchCollector,
        run: PassedRun,
        lowest: usize,
        block_end: usize,
    ) {
        self.tail_copies.clear();
        let gathered = self.matches.len();
        finder.collect_matches(
            run.tail_start,
            block_end - run.tail_start,
            &mut self.matches,
        );
        for found in self.matches.drain(gathered..) {
            if found.length as usize <= run.end - run.tail_start {
                continue;
            }
            let mut held_from = run.tail_start;
            while held_from > lowest && finder.holds_one_byte_before(held_from, found.offset) {
                held_from -= 1;
            }
            self.tail_copies.push(TailCopy {
                found,
                held_before: run.tail_start - held_from,
            });
        }
    }

    /// Gives the copies of a tail to the positions before `first`, the first of its run passed over, as
    /// long as one is better than theirs.
    fn give_tail_copies_before(
        &mut self,
        first: usize,
        lowest: usize,
        tail_start: usize,
        block_start: usize,
    ) {
        for position in (lowest..first).rev() {
            let mut is_given_one = false;
            for copy_index in 0..self.tail_copies.len() {
                let copy = self.tail_copies.get(copy_index);
                let extended = copy.and_then(|copy| copy.extended_back(tail_start - position));
                let index = position - block_start;
                let better = extended.filter(|longer| is_better(*longer, self.longest_at(index)));
                if let Some(better) = better {
                    self.add_longest(index, better);
                    is_given_one = true;
                }
            }
            if !is_given_one {
                return;
            }
        }
    }

    /// Starts the matches of the next `count` positions where the ones gathered end: all
    /// but the last have none.
    #[inline]
    fn start_positions(&mut self, count: usize) {
        let first_found = u32::try_from(self.matches.len()).unwrap_or(u32::MAX);
        self.starts.resize(self.starts.len() + count, first_found);
    }

    fn matches_at(&self, block_index: usize) -> &[FoundMatch] {
        let (start, end) = (self.start_of(block_index), self.start_of(block_index + 1));
        self.matches.get(start..end).unwrap_or_default()
    }

    /// Where the matches at `block_index` start, those gathered so far ending where the next ones will.
    #[inline]
    fn start_of(&self, block_index: usize) -> usize {
        let start = self.starts.get(block_index);
        start.map_or(self.matches.len(), |start| *start as usize)
    }

    /// What is left, at `block_index`, of the match of a nice length that covers it: a copy as
    /// far back, shorter by the bytes passed. `None` outside such a match.
    fn rest_of_long_match(&self, block_index: usize) -> Option<FoundMatch> {
        let started = self
            .long_matches
            .partition_point(|(start, _)| *start < block_index);
        let (start, long_match) = self.long_matches.get(started.checked_sub(1)?)?;
        let passed = u32::try_from(block_index - start).ok()?;
        let length = long_match.length.checked_sub(passed)?;
        Some(FoundMatch {
            length,
            ..*long_match
        })
    }

    /// The longest match that starts at `block_index`, of length 0 without one.
    #[inline]
    fn longest_at(&self, block_index: usize) -> FoundMatch {
        let longest = self.matches_at(block_index).last().copied();
        longest.unwrap_or(NO_MATCH)
    }

    /// How many positions from `block_index` on have no match, at most `longest`. The starts
    /// only grow: two equal ones, however far apart, have no match between them.
    #[inline]
    fn unmatched_from(&self, block_index: usize, longest: usize) -> usize {
        /// Positions passed over at a time.
        const STRIDE: usize = 8;
        let starts = self.starts.get(block_index..).unwrap_or_default();
        let here = starts.first();
        let mut count = 0;
        while count + STRIDE <= longest && starts.get(count + STRIDE) == here {
            count += STRIDE;
        }
        while count < longest && starts.get(count + 1) == here {
            count += 1;
        }
        count
    }
}

/// The cheapest way found to reach a position, in one word that compares as its price: the
/// price in the high half, the last [`Step`] in the low one. The cheaper of two ways is then
/// the smaller word, without a branch.
type Node = u64;
const UNREACHED_NODE: Node = Node::MAX;
/// The last step of a way, in 32 bits: after a literal, how many literals the way ends with,
/// so that the path is read back a run at a time; after a match, this bit and the index of
/// its [`MatchStep`]. At equal prices a literal wins over a match, then the match first tried.
const MATCH_STEP: u32 = 1 << 31;
/// The last step of a way that ends with one literal after a match, where the node before is reached
/// cheaper by literals alone: this bit and the index of the match's own step among those kept.
///
/// A node keeps its cheapest way, but how many literals a sequence has is priced too, and one may cost
/// less than none. The way that ends with this match can then be the cheaper one a literal further. The
/// C library looks one literal ahead for the same reason (`zstd@1.6.0 lib/compress/zstd_opt.c`,
/// `ZSTD_compressBlock_opt_generic`: "check next position, in case it would be cheaper").
const LITERAL_AFTER_BEATEN_MATCH: u32 = 1 << 30;
/// The two bits that tell the kinds of steps apart. A run of literals is shorter than a block (128 KiB).
const STEP_KIND: u32 = MATCH_STEP | LITERAL_AFTER_BEATEN_MATCH;

/// A price as a node's high half.
#[inline]
fn price_above(price: u32) -> u64 {
    u64::from(price) << u32::BITS
}

#[inline]
fn node_of(price: u32, step: u32) -> Node {
    price_above(price) | u64::from(step)
}

#[inline]
fn price_and_step(node: Node) -> (u32, u32) {
    let price = u32::try_from(node >> u32::BITS).unwrap_or(u32::MAX);
    let step = u32::try_from(node & u64::from(u32::MAX)).unwrap_or(u32::MAX);
    (price, step)
}

/// The index of a step's match; `None` after a literal.
#[inline]
fn match_index(step: u32) -> Option<usize> {
    (step & MATCH_STEP != 0).then_some((step & !MATCH_STEP) as usize)
}

/// A match tried from a node, whatever its length: the lengths are the nodes it reaches.
#[derive(Debug, Clone, Copy)]
struct MatchStep {
    /// The node it starts from, and the index of what the decoder holds there.
    from: u32,
    state_index: u32,
    offset_value: u32,
}

/// What the decoder holds at a node reached by its cheapest way.
#[derive(Debug, Clone, Copy)]
struct DecoderState {
    /// Literals since the last match.
    literal_run: u32,
    repeat_offsets: [u32; 3],
}

/// The buffers of the search, kept from part to part and from block to block.
#[derive(Debug, Default, Clone)]
pub(crate) struct PathWorkspace {
    nodes: Vec<Node>,
    /// Every match tried ([`MATCH_STEP`]).
    match_steps: Vec<MatchStep>,
    /// Of every node settled where a match was looked for.
    states: Vec<DecoderState>,
    /// The steps of the matches that one more literal made the cheapest way
    /// ([`LITERAL_AFTER_BEATEN_MATCH`]).
    beaten_steps: Vec<u32>,
    /// The matches of the path read back, last first.
    path: Vec<PathMatch>,
}

impl PathWorkspace {
    /// Forgets the last search: `first`, then `following_count` nodes that nothing reaches yet.
    fn start_from(&mut self, first: Node, following_count: usize) {
        self.nodes.clear();
        self.nodes.push(first);
        self.nodes.resize(1 + following_count, UNREACHED_NODE);
        self.match_steps.clear();
        self.states.clear();
        self.beaten_steps.clear();
    }

    /// Follows the cheapest path back from the last node: its matches, last first.
    fn follow_back(&mut self) {
        self.path.clear();
        let mut index = u32::try_from(self.nodes.len() - 1).unwrap_or(u32::MAX);
        while index > 0 {
            let mut step = self.step_at(index);
            if step & STEP_KIND == 0 {
                // The run may have started before this part: its first node is then the end.
                let run_start = index.saturating_sub(step.max(1));
                let first_step = self.step_at(run_start + 1);
                if first_step & STEP_KIND != LITERAL_AFTER_BEATEN_MATCH {
                    index = run_start;
                    continue;
                }
                index = run_start + 1;
                step = first_step;
            }
            let (taken_step, literals_after) = beaten_step(step, &self.beaten_steps);
            index -= literals_after;
            let match_step = match_index(taken_step).and_then(|taken| self.match_steps.get(taken));
            let Some(match_step) = match_step else {
                break;
            };
            self.path.push(PathMatch {
                start: match_step.from,
                end: index,
                offset_value: match_step.offset_value,
            });
            index = match_step.from;
        }
    }

    /// The last step of the cheapest way to a node.
    fn step_at(&self, index: u32) -> u32 {
        let node = self.nodes.get(index as usize).copied();
        price_and_step(node.unwrap_or(UNREACHED_NODE)).1
    }
}

/// A match of the cheapest path: the nodes it joins and the value that writes its offset.
#[derive(Debug, Clone, Copy)]
struct PathMatch {
    start: u32,
    end: u32,
    offset_value: u32,
}

/// One block's search.
pub(crate) struct OptimalSearch<'search> {
    pub(crate) input: &'search [u8],
    /// Largest distance back.
    pub(crate) window_bytes: usize,
    /// The shortest match the tree reports.
    pub(crate) min_match: usize,
    /// A match this long is taken whole, and no other match is tried within it. At most
    /// [`MOST_PRICED_LENGTHS`].
    pub(crate) nice_length: usize,
    /// Whether a match that literals beat is tried again with one literal after it
    /// ([`LITERAL_AFTER_BEATEN_MATCH`]).
    pub(crate) tries_beaten_matches: bool,
    /// Whether the block is made of runs ([`is_made_of_runs`]).
    pub(crate) is_made_of_runs: bool,
    pub(crate) candidates: &'search CandidateStore,
    pub(crate) prices: &'search Prices,
    pub(crate) block_start: usize,
    pub(crate) block_end: usize,
}

/// How far back a run of one byte copies itself.
const RUN_OFFSET: u32 = 1;
/// A block is made of runs when fewer than one byte in this many is unlike the one before it.
const BYTES_FOR_ONE_THAT_STARTS_A_RUN: usize = 16;

/// Whether `block` is made of runs of one byte, as a drawing or a mask is.
pub(crate) fn is_made_of_runs(block: &[u8]) -> bool {
    /// What one byte can count: the compiler then compares sixteen of them at once.
    const COUNTED_TOGETHER: usize = u8::MAX as usize;
    let too_many = block.len() / BYTES_FOR_ONE_THAT_STARTS_A_RUN;
    let after_first = block.get(1..).unwrap_or_default();
    let mut run_starts = 0;
    for (ones, nexts) in block
        .chunks(COUNTED_TOGETHER)
        .zip(after_first.chunks(COUNTED_TOGETHER))
    {
        let differences = ones
            .iter()
            .zip(nexts)
            .map(|(one, next)| u8::from(one != next));
        run_starts += usize::from(differences.sum::<u8>());
        if run_starts >= too_many {
            // Most blocks are told from their beginning.
            return false;
        }
    }
    run_starts < too_many
}

/// Where the search of a part of a block starts: its first position, the repeat offsets
/// the decoder holds there, and the start of the literals not yet written (the position
/// itself, or before it when a literal run crosses into the part).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SegmentStart {
    pub(crate) position: usize,
    pub(crate) repeat_offsets: [u32; 3],
    pub(crate) literal_start: usize,
}

impl SegmentStart {
    fn decoder_state(&self) -> DecoderState {
        let literal_run = self.position - self.literal_start;
        DecoderState {
            literal_run: u32::try_from(literal_run).unwrap_or(u32::MAX),
            repeat_offsets: self.repeat_offsets,
        }
    }
}

/// A node being settled: its index, its position in the input, its price, and what the
/// decoder holds there.
#[derive(Debug, Clone, Copy)]
struct Settled {
    index: usize,
    position: usize,
    price: u32,
    state: DecoderState,
    /// Where the state is kept for the matches that start here, once they are looked for.
    state_index: usize,
    /// Whether the search starts here, or goes on here after a match taken whole.
    is_after_a_jump: bool,
}

/// A match to relax: the value that writes its offset, and its lengths of use.
#[derive(Debug, Clone, Copy)]
struct MatchTrial {
    offset_value: u32,
    shortest: usize,
    longest: usize,
}

/// What the matches tried at a node make of the nodes after it.
#[derive(Debug, Clone, Copy)]
struct Tried {
    /// How far they lead to every node, but for the one taken whole, which leads to its end alone; 0 without
    /// any.
    reached: usize,
    /// How far no other match is tried: up to the end of the one taken whole.
    left_to_one_match: usize,
}

impl OptimalSearch<'_> {
    /// The cheapest parse from `start` over the part up to `commit_end`, its sequences and the
    /// literals they copy appended to `parse`; returns where the next part starts. The search
    /// looks a nice length past `commit_end`, and a match starting before it may extend the
    /// search to its end: the steps starting before `commit_end` are kept whole, so no match is
    /// cut at a part's end (cut, a long match had to go on after zero literals, where its
    /// offset is no repeat code: `xml` 14 to 16 % larger). The literals after the last sequence
    /// stay pending (`finish_block` writes the block's last ones).
    pub(crate) fn parse_segment(
        &self,
        start: SegmentStart,
        commit_end: usize,
        workspace: &mut PathWorkspace,
        parse: &mut BlockParse,
    ) -> SegmentStart {
        let range_end = commit_end
            .saturating_add(self.nice_length)
            .min(self.block_end);
        let commit_index = commit_end - start.position;
        if self.tries_beaten_matches && self.prices.is_one_literal_cheaper_than_none {
            self.shortest_paths::<true>(start, commit_index, range_end, workspace);
        } else {
            self.shortest_paths::<false>(start, commit_index, range_end, workspace);
        }
        self.read_back(start, commit_index, workspace, parse)
    }

    /// Writes the literals still pending at the block's end.
    pub(crate) fn finish_block(&self, end: SegmentStart, parse: &mut BlockParse) {
        let tail = self
            .input
            .get(end.literal_start..self.block_end)
            .unwrap_or_default();
        parse.literals.extend_from_slice(tail);
    }

    /// The node a part starts from: only the length of its literals so far is priced.
    fn first_node(&self, state: DecoderState) -> Node {
        let pending_run = state.literal_run;
        node_of(self.prices.literals_length(pending_run), pending_run)
    }

    /// Settles the nodes in order: a node's cheapest way is known once every node before
    /// it is settled, each having relaxed the literal and the matches that start there.
    #[inline(never)]
    fn shortest_paths<const TRIES_BEATEN_MATCHES: bool>(
        &self,
        start: SegmentStart,
        commit_index: usize,
        range_end: usize,
        workspace: &mut PathWorkspace,
    ) {
        let range_length = range_end.saturating_sub(start.position);
        let mut state = start.decoder_state();
        workspace.start_from(self.first_node(state), range_length);
        let PathWorkspace {
            nodes,
            match_steps,
            states,
            beaten_steps,
            ..
        } = workspace;
        let mut skip_matches_until = 0;
        // The last node a match reaches, but for the end of the one taken whole: past it, any other node's
        // only way comes from the one before.
        let mut last_reached = 0;
        // The match that literals beat at the node being settled.
        let mut beaten = UNREACHED_NODE;
        let mut index = 0;
        while index + 1 < nodes.len() {
            let node = nodes.get(index).copied().unwrap_or(UNREACHED_NODE);
            let (price, step) = price_and_step(node);
            if index > 0 {
                state = state_after(step, state, match_steps, states, beaten_steps);
            }
            let mut settled = Settled {
                index,
                position: start.position + index,
                price,
                state,
                state_index: 0,
                is_after_a_jump: index == skip_matches_until,
            };
            // Only literals lead here.
            if index >= last_reached && beaten == UNREACHED_NODE {
                if index < skip_matches_until {
                    if self.leads_nowhere(settled, nodes, skip_matches_until) {
                        index = skip_matches_until;
                        continue;
                    }
                } else if state.literal_run > 0 && !settled.is_after_a_jump {
                    settled = self.settle_literals(nodes, settled);
                    index = settled.index;
                    state = settled.state;
                    if index + 1 >= nodes.len() {
                        break;
                    }
                }
            }
            if TRIES_BEATEN_MATCHES {
                beaten = self.relax_literal_and_beaten(nodes, beaten_steps, settled, beaten);
            } else {
                self.relax_literal(nodes, settled);
            }
            if index >= skip_matches_until {
                settled.state_index = states.len();
                states.push(state);
                let may_extend = index < commit_index;
                let tried = self.relax_matches(nodes, match_steps, settled, may_extend);
                last_reached = last_reached.max(index + tried.reached);
                skip_matches_until = index + tried.left_to_one_match;
            }
            index += 1;
        }
    }

    /// Settles the nodes after `settled` that a literal alone reaches, up to the first where
    /// a match may start, or the last node; returns that one, settled. No match reaches past
    /// `settled`, which comes after a literal: the repeat offsets are the same all along.
    #[inline(never)]
    fn settle_literals(&self, nodes: &mut [Node], settled: Settled) -> Settled {
        let run_length = self.literals_from(settled, nodes.len() - 1 - settled.index);
        let run = settled.state.literal_run;
        let mut price_without_run = settled.price - self.prices.literals_length(run);
        let mut price = settled.price;
        let following = nodes.get_mut(settled.index + 1..).unwrap_or_default();
        let literals = self
            .input
            .get(settled.position..settled.position + run_length);
        let literals = literals.unwrap_or_default();
        for ((node, byte), run_after) in following.iter_mut().zip(literals).zip(run + 1..) {
            price_without_run += self.prices.literal(*byte);
            price = price_without_run + self.prices.literals_length(run_after);
            *node = node_of(price, run_after);
        }
        Settled {
            index: settled.index + run_length,
            position: settled.position + run_length,
            price,
            state: DecoderState {
                literal_run: run + u32::try_from(run_length).unwrap_or(u32::MAX),
                ..settled.state
            },
            ..settled
        }
    }

    /// How many positions from `settled` on have neither a match of the finder nor, after a
    /// literal, a repeat match: at most `longest`.
    #[inline]
    fn literals_from(&self, settled: Settled, longest: usize) -> usize {
        let block_index = settled.position - self.block_start;
        let mut run_length = self.candidates.unmatched_from(block_index, longest);
        for offset in usable_repeat_offsets(&settled.state) {
            // Before position `offset`, the offset is past the input's start.
            let first = settled.position.max(offset as usize);
            let before_first = first - settled.position;
            if before_first >= run_length {
                continue;
            }
            let here = self.input.get(first..).unwrap_or_default();
            let earlier = self.input.get(first - offset as usize..);
            let earlier = earlier.unwrap_or_default();
            let looked_at = run_length - before_first;
            run_length = before_first + first_shared_three_bytes(here, earlier, looked_at);
        }
        run_length
    }

    #[inline]
    fn relax_literal(&self, nodes: &mut [Node], settled: Settled) {
        let byte = self.input.get(settled.position).copied().unwrap_or(0);
        let run = settled.state.literal_run;
        let price = settled.price - self.prices.literals_length(run)
            + self.prices.literals_length(run + 1)
            + self.prices.literal(byte);
        if let Some(next) = nodes.get_mut(settled.index + 1) {
            *next = (*next).min(node_of(price, run + 1));
        }
    }

    /// Relaxes the literal at `settled` after its cheapest way, and after the match `beaten` there if there
    /// is one. Returns the match that this literal beats at the next node.
    #[inline]
    fn relax_literal_and_beaten(
        &self,
        nodes: &mut [Node],
        beaten_steps: &mut Vec<u32>,
        settled: Settled,
        beaten: Node,
    ) -> Node {
        // Every match that reaches the next node is tried by now: the shortest is three bytes long.
        let reached = nodes.get(settled.index + 1).copied();
        let reached = reached.unwrap_or(UNREACHED_NODE);
        self.relax_literal(nodes, settled);
        let Some(next) = nodes.get_mut(settled.index + 1) else {
            return UNREACHED_NODE;
        };
        if beaten != UNREACHED_NODE {
            let byte = self.input.get(settled.position).copied().unwrap_or(0);
            let (beaten_price, step) = price_and_step(beaten);
            let price = beaten_price - self.prices.literals_length(0)
                + self.prices.literals_length(1)
                + self.prices.literal(byte);
            let kept = u32::try_from(beaten_steps.len()).unwrap_or(0);
            let after_the_match = node_of(price, LITERAL_AFTER_BEATEN_MATCH | kept);
            if after_the_match < *next {
                beaten_steps.push(step);
                *next = after_the_match;
            }
        }
        if *next < reached {
            reached
        } else {
            UNREACHED_NODE
        }
    }

    /// Whether literals from `settled` on, inside a match taken whole, cost more than the way that already
    /// reaches its end, however few they are: the nodes in between then lead nowhere.
    #[inline]
    fn leads_nowhere(&self, settled: Settled, nodes: &[Node], match_end: usize) -> bool {
        let landing = nodes.get(match_end).copied().unwrap_or(UNREACHED_NODE);
        let (landing_price, _) = price_and_step(landing);
        // Without the price of the run's length, which may be less for a longer run.
        settled.price - self.prices.literals_length(settled.state.literal_run) > landing_price
    }

    /// Relaxes the repeat matches at every length, then the tree's matches each over the
    /// lengths it adds; returns what they reach. Before the part's end, a
    /// match may reach past the nodes: they are extended to its end; after it, matches are
    /// cut at the last node.
    #[expect(
        clippy::inline_always,
        reason = "most of the search's loop: out of line, a call for each position took 1 % of the time"
    )]
    #[inline(always)]
    fn relax_matches(
        &self,
        nodes: &mut Vec<Node>,
        match_steps: &mut Vec<MatchStep>,
        settled: Settled,
        may_extend: bool,
    ) -> Tried {
        let longest_allowed = if may_extend {
            self.block_end - settled.position
        } else {
            nodes.len() - 1 - settled.index
        };
        let usable = usable_repeat_offsets(&settled.state);
        // Each length is tried once, with the first offset that reaches it: the repeat ones
        // cost the least, then the finder's come from the cheapest to the dearest.
        let mut covered = SMALLEST_MATCH_LENGTH - 1;
        let mut covered_before = 0;
        if self.may_repeat(settled.position, usable) {
            for (offset_value, offset) in (1..).zip(usable) {
                let length = self.repeat_length(settled.position, offset, longest_allowed);
                if length > covered {
                    let trial = MatchTrial {
                        offset_value,
                        shortest: covered + 1,
                        longest: length,
                    };
                    self.relax_lengths(nodes, match_steps, settled, trial);
                    covered_before = covered;
                    covered = length;
                }
            }
        }
        let block_index = settled.position - self.block_start;
        let gathered = self.candidates.matches_at(block_index).iter().copied();
        for found in gathered.chain(self.rest_after_a_jump(settled)) {
            let length = (found.length as usize).min(longest_allowed);
            if length > covered {
                let trial = MatchTrial {
                    offset_value: offset_value_among(found.offset, usable),
                    shortest: self.min_match.max(covered + 1),
                    longest: length,
                };
                self.relax_lengths(nodes, match_steps, settled, trial);
                covered_before = covered;
                covered = length;
            }
        }
        if covered < SMALLEST_MATCH_LENGTH {
            covered = 0;
        }
        if covered < self.nice_length {
            return Tried {
                reached: covered,
                left_to_one_match: 0,
            };
        }
        if self.is_made_of_runs && self.a_run_goes_as_far_after_a_literal(settled, covered) {
            return Tried {
                reached: covered,
                left_to_one_match: 1,
            };
        }
        Tried {
            reached: covered_before,
            left_to_one_match: covered,
        }
    }

    /// The rest of the match of a nice length that covers `settled`, if the search comes there by
    /// a jump.
    ///
    /// The search jumps to the end of each match it takes whole, and a repeat match may end inside
    /// one the finder found, where none was gathered. Without this, it went on there with literals
    /// and short repeats up to that one's end: the frame of a log of 7 MB was 5 % larger at level
    /// 19, 11 % at level 18 and 12 % at levels 13 and 16.
    #[inline]
    fn rest_after_a_jump(&self, settled: Settled) -> Option<FoundMatch> {
        if !settled.is_after_a_jump {
            return None;
        }
        let block_index = settled.position - self.block_start;
        self.candidates.rest_of_long_match(block_index)
    }

    /// Whether one of the `usable` repeat offsets may give a match at `position`: one branch
    /// for the three, which most positions do not take.
    #[inline]
    fn may_repeat(&self, position: usize, usable: [u32; 3]) -> bool {
        /// Keeps the first three of four little-endian bytes.
        const THREE_BYTES: u32 = 0x00FF_FFFF;
        let Some(here) = four_bytes_at(self.input, position) else {
            // Too close to the input's end to tell.
            return true;
        };
        let mut is_any_shared = false;
        for offset in usable {
            // An offset past the input's start wraps to a position past its end.
            let earlier = four_bytes_at(self.input, position.wrapping_sub(offset as usize));
            is_any_shared |= earlier.is_some_and(|there| (there ^ here) & THREE_BYTES == 0);
        }
        is_any_shared
    }

    /// Whether the run that starts one literal after `settled`, its offset a repeat one, goes as far as a new
    /// match of `length` from `settled`: both ways are then weighed, where a match taken whole leaves no
    /// other.
    ///
    /// A finder that looks far enough back knows an older run of the same byte, whose offset costs more than
    /// the literal it saves.
    #[inline(never)]
    fn a_run_goes_as_far_after_a_literal(&self, settled: Settled, length: usize) -> bool {
        let position = settled.position + 1;
        let after_a_literal = DecoderState {
            literal_run: settled.state.literal_run + 1,
            ..settled.state
        };
        let long_enough = self.nice_length.min(length - 1);
        let is_a_long_run = usable_repeat_offsets(&after_a_literal).contains(&RUN_OFFSET)
            && self.repeat_length(position, RUN_OFFSET, long_enough) == long_enough;
        let is_repeated = |offset| self.repeat_length(settled.position, offset, length) == length;
        is_a_long_run
            && !usable_repeat_offsets(&settled.state)
                .into_iter()
                .any(is_repeated)
    }

    /// The length of the match at `position` with a repeat offset, 0 without one.
    #[inline(never)]
    fn repeat_length(&self, position: usize, offset: u32, longest_allowed: usize) -> usize {
        let offset = offset as usize;
        if offset == 0 || offset > position || offset > self.window_bytes {
            return 0;
        }
        let earlier = position - offset;
        if !shares_first_bytes::<SMALLEST_MATCH_LENGTH>(self.input, earlier, position) {
            return 0;
        }
        common_length(self.input, earlier, position, longest_allowed)
    }

    /// Relaxes a match at each of its lengths; one at least a nice length long is taken
    /// whole.
    #[inline]
    fn relax_lengths(
        &self,
        nodes: &mut Vec<Node>,
        match_steps: &mut Vec<MatchStep>,
        settled: Settled,
        trial: MatchTrial,
    ) {
        let MatchTrial {
            offset_value,
            shortest,
            longest,
        } = trial;
        if longest < shortest {
            return;
        }
        let step = MATCH_STEP | u32::try_from(match_steps.len()).unwrap_or(u32::MAX);
        match_steps.push(MatchStep {
            from: u32::try_from(settled.index).unwrap_or(u32::MAX),
            state_index: u32::try_from(settled.state_index).unwrap_or(u32::MAX),
            offset_value,
        });
        let price =
            settled.price + self.prices.offset(offset_value) + self.prices.literals_length(0);
        let base = node_of(price, step);
        let last = settled.index + longest;
        if last >= nodes.len() {
            nodes.resize(last + 1, UNREACHED_NODE);
        }
        if longest >= self.nice_length {
            let length = u32::try_from(longest).unwrap_or(u32::MAX);
            if let Some(node) = nodes.get_mut(last) {
                *node = (*node).min(base + self.prices.match_length(length));
            }
            return;
        }
        let reached = nodes.get_mut(settled.index + shortest..=last);
        let length_prices = self.prices.match_lengths.get(shortest..=longest);
        let (Some(reached), Some(length_prices)) = (reached, length_prices) else {
            return;
        };
        for (node, length_price) in reached.iter_mut().zip(length_prices) {
            *node = (*node).min(base + length_price);
        }
    }

    /// Follows the cheapest path back from the last node, then writes the matches that
    /// start before `commit_index`.
    fn read_back(
        &self,
        start: SegmentStart,
        commit_index: usize,
        workspace: &mut PathWorkspace,
        parse: &mut BlockParse,
    ) -> SegmentStart {
        workspace.follow_back();
        let path = &workspace.path;
        let mut repeat_offsets = start.repeat_offsets;
        let mut literal_start = start.literal_start;
        let mut committed_end = commit_index;
        for path_match in path.iter().rev() {
            let PathMatch {
                start: match_node,
                end: end_node,
                offset_value,
            } = *path_match;
            if match_node as usize >= commit_index {
                break;
            }
            let match_start = start.position + match_node as usize;
            let literals = self.input.get(literal_start..match_start);
            let literals = literals.unwrap_or_default();
            append_literals_wide(parse.literals.as_vec(), self.input, literal_start, literals);
            let literals_length = u32::try_from(literals.len()).unwrap_or(u32::MAX);
            // The path's own repeat offsets, so the values resolve as they were priced.
            if resolve_offset(offset_value, literals_length, &mut repeat_offsets).is_err() {
                break;
            }
            parse.sequences.push(EncodedSequence {
                literals_length,
                match_length: end_node - match_node,
                offset_value,
            });
            literal_start = start.position + end_node as usize;
            committed_end = committed_end.max(end_node as usize);
        }
        SegmentStart {
            position: start.position + committed_end,
            repeat_offsets,
            literal_start,
        }
    }
}

/// The first of the `longest` first positions where `here` and `earlier` share three bytes;
/// `longest` if there is none.
#[inline]
fn first_shared_three_bytes(here: &[u8], earlier: &[u8], longest: usize) -> usize {
    /// Positions a word of eight bytes answers for: three bytes from each are in it.
    const POSITIONS_PER_WORD: usize = 6;
    const THREE_BYTES_BITS: u32 = 3 * u8::BITS;
    const LOW_BITS: u64 = 0x0101_0101_0101_0101;
    const HIGH_BITS: u64 = 0x8080_8080_8080_8080;
    let mut count = 0;
    while count < longest {
        let (Some(here_word), Some(earlier_word)) = (word_at(here, count), word_at(earlier, count))
        else {
            // Too close to the input's end to tell.
            return count;
        };
        let difference = here_word ^ earlier_word;
        // Not zero when a byte is shared, and sometimes when none is.
        let may_share = difference.wrapping_sub(LOW_BITS) & !difference & HIGH_BITS;
        if may_share != 0 {
            for position in 0..POSITIONS_PER_WORD {
                let from_position = difference >> (u8::BITS as usize * position);
                if from_position.trailing_zeros() >= THREE_BYTES_BITS {
                    return (count + position).min(longest);
                }
            }
        }
        count += POSITIONS_PER_WORD;
    }
    longest
}

/// The step of the match that `step` goes on from by one literal, and that literal; `step` itself, and none
/// more, when it is no [`LITERAL_AFTER_BEATEN_MATCH`].
#[inline]
fn beaten_step(step: u32, beaten_steps: &[u32]) -> (u32, u32) {
    if step & STEP_KIND != LITERAL_AFTER_BEATEN_MATCH {
        return (step, 0);
    }
    let kept = beaten_steps.get((step & !STEP_KIND) as usize);
    (kept.copied().unwrap_or(1), 1)
}

/// What the decoder holds at a node whose cheapest way ends with `step`: a run of literals
/// one longer than at the node before (`before`), or no literal after the match's offset.
#[inline]
fn state_after(
    step: u32,
    before: DecoderState,
    match_steps: &[MatchStep],
    states: &[DecoderState],
    beaten_steps: &[u32],
) -> DecoderState {
    if step & STEP_KIND == 0 {
        return DecoderState {
            literal_run: step,
            ..before
        };
    }
    let (step, literal_run) = beaten_step(step, beaten_steps);
    let match_index = (step & !STEP_KIND) as usize;
    let match_step = match_steps.get(match_index);
    let from = match_step.and_then(|taken| states.get(taken.state_index as usize));
    let (Some(match_step), Some(from)) = (match_step, from) else {
        return before;
    };
    let mut repeat_offsets = from.repeat_offsets;
    // Only values that resolve are relaxed (`usable_repeat_offsets` gives no zero offset a
    // match, and a new offset always resolves).
    let resolved = resolve_offset(
        match_step.offset_value,
        from.literal_run,
        &mut repeat_offsets,
    );
    debug_assert!(resolved.is_ok(), "{resolved:?}");
    DecoderState {
        literal_run,
        repeat_offsets,
    }
}

/// The repeat offsets usable after a literal run (RFC 8878, 3.1.1.5).
#[inline]
fn usable_repeat_offsets(state: &DecoderState) -> [u32; 3] {
    let [first, second, third] = state.repeat_offsets;
    if state.literal_run > 0 {
        [first, second, third]
    } else {
        [second, third, first.saturating_sub(1)]
    }
}

/// The value an offset is written with where `usable` are the usable repeat offsets: its
/// repeat code if it is one.
#[inline]
fn offset_value_among(offset: u32, usable: [u32; 3]) -> u32 {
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
    offset + 3
}

/// What the tables of a dictionary tell of a first block.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod dictionary_statistics_tests {
    use super::{Prices, Statistics};
    use crate::dictionary::Dictionary;
    use crate::dictionary_encode::EncoderDictionary;
    use crate::fse::FseAlphabet;
    use crate::huffman_encode::HuffmanEncodeTable;
    use crate::sequences_encode::{SequenceTablesState, StoredTable, predefined_encode_table};

    /// `a` on one bit, `b` on two, `c` and `d` on three.
    fn tree() -> HuffmanEncodeTable {
        let mut lengths = [0; 256];
        lengths[usize::from(b'a')..=usize::from(b'd')].copy_from_slice(&[1, 2, 3, 3]);
        HuffmanEncodeTable::from_code_lengths(lengths).unwrap()
    }

    fn tables() -> SequenceTablesState {
        let predefined =
            |alphabet| Some(StoredTable::Predefined(predefined_encode_table(alphabet)));
        SequenceTablesState {
            literals_lengths: predefined(FseAlphabet::LiteralsLengths),
            offsets: predefined(FseAlphabet::Offsets),
            match_lengths: predefined(FseAlphabet::MatchLengths),
        }
    }

    #[test]
    fn passing_a_symbol_is_as_frequent_as_its_code_is_short() {
        let statistics = Statistics::of_tables(&tree(), &tables()).unwrap();
        let letters = usize::from(b'a')..=usize::from(b'e');
        assert_eq!(statistics.literals[letters], [1_024, 512, 256, 256, 0]);
        // The predefined table of literals lengths has 64 states, 4 of them for no literal.
        assert_eq!(statistics.literals_length_codes.iter().sum::<u32>(), 64);
        assert_eq!(statistics.literals_length_codes[0], 4);
    }

    #[test]
    fn breaking_a_missing_table_or_one_of_a_single_symbol_tells_nothing() {
        let missing = SequenceTablesState {
            offsets: None,
            ..tables()
        };
        assert_eq!(Statistics::of_tables(&tree(), &missing), None);
        let single = SequenceTablesState {
            match_lengths: Some(StoredTable::SingleSymbol(3)),
            ..tables()
        };
        assert_eq!(Statistics::of_tables(&tree(), &single), None);
    }

    /// Raw content has no table: its messages are priced as those of no dictionary.
    #[test]
    fn neutral_a_dictionary_of_raw_content_tells_nothing() {
        let raw = Dictionary::raw_content(b"some content of no format");
        let prepared = EncoderDictionary::new(&raw);
        assert_eq!(prepared.starting_statistics(), None);
    }

    #[test]
    fn inverse_a_formatted_dictionary_tells_what_its_tables_code() {
        let bytes = include_bytes!("../tests/vectors/records.dict");
        let prepared = EncoderDictionary::parse(bytes).unwrap();
        let statistics = prepared.starting_statistics().unwrap();
        assert!(statistics.literals.iter().sum::<u32>() > 1_000);
        assert_eq!(statistics.offset_codes.len(), 32);
        assert_eq!(statistics.match_length_codes.len(), 53);
        assert_eq!(statistics.literals_length_codes.len(), 36);
    }

    /// A shorter code gives a lower price, and a byte without a code the highest.
    #[test]
    fn derived_prices_follow_the_lengths_of_the_codes() {
        let statistics = Statistics::of_tables(&tree(), &tables()).unwrap();
        let mut prices = Box::<Prices>::default();
        prices.refresh(&statistics, 64);
        let price_of = |byte: u8| prices.literal(byte);
        assert!(price_of(b'a') < price_of(b'b'));
        assert!(price_of(b'b') < price_of(b'c'));
        assert_eq!(price_of(b'c'), price_of(b'd'));
        assert!(price_of(b'd') < price_of(b'e'));
    }
}

/// Statistics weakened into a prior for the next block.
#[cfg(test)]
mod statistics_tests {
    use super::{COST_UNITS_PER_BIT, Prices, Statistics};

    fn with_literal_counts(counts: &[u32]) -> Statistics {
        let mut literals = vec![0_u32; 256];
        for (slot, count) in literals.iter_mut().zip(counts) {
            *slot = *count;
        }
        Statistics {
            literals,
            literals_length_codes: vec![3, 0, 700],
            match_length_codes: vec![1, 129, 0],
            offset_codes: vec![0, 64, 65],
        }
    }

    #[test]
    fn passing_weakened_counts_are_divided_rounding_up() {
        let weakened = with_literal_counts(&[0, 1, 127, 128, 129, 1_000]).weakened(128);
        assert_eq!(
            weakened,
            Statistics {
                literals: with_literal_counts(&[0, 1, 1, 1, 2, 8]).literals,
                literals_length_codes: vec![1, 0, 6],
                match_length_codes: vec![1, 2, 0],
                offset_codes: vec![0, 1, 1],
            }
        );
    }

    /// Four bytes as frequent take 2 bits each; a code alone takes none, but for the bits after it.
    #[test]
    fn passing_the_cost_of_a_parse_counts_its_symbols_and_the_bits_after_them() {
        let mut statistics = Statistics::empty();
        statistics.literals[..4].fill(8);
        // Of one bit after the code (RFC 8878, 3.1.1.3.2.1.1).
        statistics.literals_length_codes[16] = 3;
        statistics.match_length_codes[32] = 1;
        // An offset code has as many bits after it as its value.
        statistics.offset_codes[5] = 2;
        statistics.offset_codes[6] = 2;
        let literal_bits = 32 * 2;
        let length_bits = 3 + 1;
        let offset_bits = 4 + 2 * 5 + 2 * 6;
        let expected = (literal_bits + length_bits + offset_bits) * u64::from(COST_UNITS_PER_BIT);
        assert_eq!(statistics.coded_cost(), expected);
        assert_eq!(Statistics::empty().coded_cost(), 0);
    }

    /// A byte that fills nearly all of a block has far less than one bit of entropy, and no Huffman code
    /// is so short. Priced by its entropy, a block of zeros and rare numbers was cheapest without a match:
    /// 17 KB, where its matches take 3.
    #[test]
    fn breaking_no_literal_costs_less_than_one_bit() {
        let mut statistics = Statistics::empty();
        statistics.literals[0] = 1_000_000;
        statistics.literals[1] = 1;
        let prices = Prices::from_statistics(&statistics);
        assert_eq!(prices.literal(0), COST_UNITS_PER_BIT);
        assert!(prices.literal(1) > 15 * COST_UNITS_PER_BIT);
        let one_bit_each = 1_000_001 * u64::from(COST_UNITS_PER_BIT);
        assert_eq!(statistics.coded_cost(), one_bit_each);
    }

    #[test]
    fn breaking_a_divisor_of_zero_is_held_to_one() {
        let statistics = with_literal_counts(&[5, 0, 9]);
        assert_eq!(statistics.weakened(0), statistics);
    }

    #[test]
    fn neutral_a_divisor_of_one_keeps_every_count() {
        let statistics = with_literal_counts(&[7, 0, 3, 1_000_000]);
        assert_eq!(statistics.weakened(1), statistics);
    }

    /// Rounding up twice is rounding up once by the product (nested ceilings).
    #[test]
    fn inverse_weakening_twice_is_weakening_by_the_product() {
        let statistics = with_literal_counts(&[0, 1, 2, 3, 127, 128, 129, 255, 256, 99_999]);
        assert_eq!(
            statistics.weakened(4).weakened(32),
            statistics.weakened(128)
        );
        assert_eq!(
            statistics.weakened(2).weakened(64),
            statistics.weakened(128)
        );
    }

    /// A symbol seen stays possible whatever the divisor; one never seen stays at zero.
    #[test]
    fn derived_a_seen_symbol_stays_possible() {
        let statistics = with_literal_counts(&[1, 0, 2, 1 << 20]);
        for divisor in [2, 128, 1 << 16, u32::MAX] {
            let weakened = statistics.weakened(divisor);
            for (before, after) in statistics.literals.iter().zip(&weakened.literals) {
                assert_eq!(*before > 0, *after > 0, "divisor {divisor}");
            }
        }
    }
}

/// The price search against the same search written plainly.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod path_tests {
    use super::{
        CandidateStore, DecoderState, MatchTrial, OptimalSearch, PathWorkspace, Prices,
        SegmentStart, Settled, Statistics, TailCopy, average_literal_price, code_index,
        coded_price, costs_less_than_literals, first_shared_three_bytes, found_match,
        is_made_of_runs, node_of, price_and_step, usable_repeat_offsets,
    };
    use crate::binary_tree::{BinaryTree, BinaryTreeParameters, BinaryTreeTables};
    use crate::match_finder::BlockParse;
    use crate::sequences::{
        INITIAL_REPEAT_OFFSETS, LITERALS_LENGTH_CODES, MATCH_LENGTH_CODES, SMALLEST_MATCH_LENGTH,
        resolve_offset,
    };
    use crate::sequences_encode::EncodedSequence;

    const WINDOW_BYTES: usize = 1 << 17;
    const NICE_LENGTH: usize = 48;
    /// The step of a way that ends with a literal, whatever their number: below every match's.
    const LITERAL_STEP: u32 = 0;

    /// `SplitMix64`'s output function (Steele, Lea, Flood, OOPSLA 2014): well-mixed words.
    fn split_mix(index: u64) -> u64 {
        let mut mixed = index.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^ (mixed >> 31)
    }

    /// Words, numbers, bytes drawn at random, runs and long copies: every kind of step.
    fn mixed_content(byte_count: usize, seed: u64) -> Vec<u8> {
        let words: [&[u8]; 5] = [b"price ", b"search ", b"of a ", b"path;\n", b"node "];
        let mut bytes = Vec::with_capacity(byte_count + 256);
        let mut index = 0;
        while bytes.len() < byte_count {
            let draw = split_mix(seed * 1_000_003 + index);
            match draw % 23 {
                0 => bytes.extend(std::iter::repeat_n(b'=', 70)),
                1 => bytes.extend_from_slice(&draw.to_le_bytes()),
                2 => bytes.extend_from_slice((draw % 9_973).to_string().as_bytes()),
                3 if bytes.len() > 400 => {
                    let copied = bytes[bytes.len() - 400..bytes.len() - 280].to_vec();
                    bytes.extend_from_slice(&copied);
                }
                _ => bytes.extend_from_slice(words[usize::try_from(draw % 5).unwrap()]),
            }
            index += 1;
        }
        bytes.truncate(byte_count);
        bytes
    }

    fn tree_over(input: &[u8], min_match: usize, search_depth: u32) -> BinaryTree<'_> {
        let parameters = BinaryTreeParameters {
            hash_log: 15,
            tree_log: 16,
            search_depth,
            min_match,
            stopping_length: 256,
            window_bytes: WINDOW_BYTES,
        };
        BinaryTree::with_tables(input, parameters, BinaryTreeTables::default())
    }

    /// The matches of the whole `input`, taken as one block.
    fn gathered(input: &[u8], min_match: usize) -> CandidateStore {
        let mut tree = tree_over(input, min_match, 32);
        let mut candidates = CandidateStore::default();
        candidates.gather(&mut tree, 0, input.len(), NICE_LENGTH);
        candidates
    }

    fn search_over<'search>(
        input: &'search [u8],
        min_match: usize,
        candidates: &'search CandidateStore,
        prices: &'search Prices,
    ) -> OptimalSearch<'search> {
        OptimalSearch {
            input,
            window_bytes: WINDOW_BYTES,
            min_match,
            nice_length: NICE_LENGTH,
            tries_beaten_matches: true,
            is_made_of_runs: true,
            candidates,
            prices,
            block_start: 0,
            block_end: input.len(),
        }
    }

    fn fast_parse(search: &OptimalSearch<'_>, workspace: &mut PathWorkspace) -> BlockParse {
        let start = SegmentStart {
            position: 0,
            repeat_offsets: INITIAL_REPEAT_OFFSETS,
            literal_start: 0,
        };
        let mut parse = BlockParse::default();
        let end = search.parse_segment(start, search.block_end, workspace, &mut parse);
        search.finish_block(end, &mut parse);
        parse
    }

    /// A node of the plain search: everything it needs, held in it.
    #[derive(Clone, Copy)]
    struct PlainNode {
        price: u32,
        /// Where the match that ends here starts, and its offset value; none after a literal.
        last_match: Option<(usize, u32)>,
        state: DecoderState,
        /// The match that ends here, where literals cost less.
        beaten: Option<BeatenMatch>,
        /// Whether the last step is a literal after the match beaten at the node before.
        follows_beaten: bool,
    }

    #[derive(Clone, Copy)]
    struct BeatenMatch {
        price: u32,
        last_match: (usize, u32),
        state: DecoderState,
    }

    fn plain_run_price(prices: &Prices, run: u32) -> u32 {
        coded_price(run, &LITERALS_LENGTH_CODES, &prices.literals_length_codes)
    }

    fn plain_length_price(prices: &Prices, length: usize) -> u32 {
        let length = u32::try_from(length).unwrap();
        coded_price(length, &MATCH_LENGTH_CODES, &prices.match_length_codes)
    }

    /// The length of the match `offset` bytes back, byte by byte.
    fn plain_match_length(input: &[u8], position: usize, offset: usize) -> usize {
        if offset == 0 || offset > position {
            return 0;
        }
        let earlier = &input[position - offset..];
        let pairs = input[position..].iter().zip(earlier);
        pairs.take_while(|(here, there)| here == there).count()
    }

    /// Every match to try at `position`: the repeat offsets', then the finder's, each over
    /// the lengths that the ones before do not reach.
    ///
    /// Where the search `lands` after a jump, the rest of the long match around it comes last.
    fn plain_trials(
        search: &OptimalSearch<'_>,
        position: usize,
        state: &DecoderState,
        lands: bool,
    ) -> Vec<MatchTrial> {
        let usable = usable_repeat_offsets(state);
        let repeats = (1..).zip(usable).map(|(offset_value, offset)| {
            let length = plain_match_length(search.input, position, offset as usize);
            (offset_value, SMALLEST_MATCH_LENGTH, length)
        });
        let rest = search.candidates.rest_of_long_match(position);
        let gathered = search.candidates.matches_at(position).iter().copied();
        let finders = gathered.chain(rest.filter(|_| lands)).map(|found| {
            let repeat_value = (1..)
                .zip(usable)
                .find(|(_, offset)| *offset == found.offset);
            let offset_value = repeat_value.map_or(found.offset + 3, |(value, _)| value);
            (offset_value, search.min_match, found.length as usize)
        });
        let mut trials = Vec::new();
        let mut covered = SMALLEST_MATCH_LENGTH - 1;
        for (offset_value, shortest, longest) in repeats.chain(finders) {
            if longest > covered {
                trials.push(MatchTrial {
                    offset_value,
                    shortest: shortest.max(covered + 1),
                    longest,
                });
                covered = longest;
            }
        }
        trials
    }

    /// Tries one match from the node at `index` at each of its lengths; a cheaper way
    /// already known, or as cheap, is kept.
    fn try_plainly(
        search: &OptimalSearch<'_>,
        nodes: &mut [Option<PlainNode>],
        index: usize,
        trial: MatchTrial,
    ) {
        let node = nodes[index].unwrap();
        let mut state = node.state;
        let run = state.literal_run;
        resolve_offset(trial.offset_value, run, &mut state.repeat_offsets).unwrap();
        state.literal_run = 0;
        let is_taken_whole = trial.longest >= NICE_LENGTH;
        let shortest = if is_taken_whole {
            trial.longest
        } else {
            trial.shortest
        };
        for length in shortest..=trial.longest {
            let price = node.price
                + search.prices.offset(trial.offset_value)
                + plain_run_price(search.prices, 0)
                + plain_length_price(search.prices, length);
            let reached = &mut nodes[index + length];
            if reached.is_none_or(|known| price < known.price) {
                *reached = Some(PlainNode {
                    price,
                    last_match: Some((index, trial.offset_value)),
                    state,
                    beaten: None,
                    follows_beaten: false,
                });
            }
        }
    }

    /// Tries one literal from the node at `index`; a match as cheap is not kept.
    ///
    /// Where one literal costs less than none, a match that literals beat is tried again with one after
    /// it.
    fn add_literal_plainly(
        search: &OptimalSearch<'_>,
        nodes: &mut [Option<PlainNode>],
        index: usize,
    ) {
        let node = nodes[index].unwrap();
        let after = |price: u32, state: DecoderState| {
            let run = state.literal_run;
            let price = price - plain_run_price(search.prices, run)
                + plain_run_price(search.prices, run + 1)
                + search.prices.literal(search.input[index]);
            PlainNode {
                price,
                last_match: None,
                state: DecoderState {
                    literal_run: run + 1,
                    ..state
                },
                beaten: None,
                follows_beaten: false,
            }
        };
        let reached = nodes[index + 1];
        let after_literals = after(node.price, node.state);
        let mut cheapest = match reached {
            Some(known) if known.price < after_literals.price => known,
            _ => after_literals,
        };
        if let Some(beaten) = node.beaten {
            let after_the_match = after(beaten.price, beaten.state);
            if after_the_match.price < cheapest.price {
                cheapest = PlainNode {
                    follows_beaten: true,
                    ..after_the_match
                };
            }
        }
        let one_is_cheaper = plain_run_price(search.prices, 1) < plain_run_price(search.prices, 0);
        if let (Some(known), None, true) = (reached, cheapest.last_match, one_is_cheaper) {
            cheapest.beaten = known.last_match.map(|last_match| BeatenMatch {
                price: known.price,
                last_match,
                state: known.state,
            });
        }
        nodes[index + 1] = Some(cheapest);
    }

    /// Whether the longest of `trials` has a new offset, and a run by a repeat offset goes as far one literal
    /// later, or for a nice length at least.
    fn has_another_way_plainly(
        search: &OptimalSearch<'_>,
        index: usize,
        state: &DecoderState,
        trials: &[MatchTrial],
    ) -> bool {
        let longest = trials.last().unwrap();
        let after_a_literal = DecoderState {
            literal_run: state.literal_run + 1,
            ..*state
        };
        let run_length = plain_match_length(search.input, index + 1, 1);
        search.is_made_of_runs
            && longest.offset_value > 3
            && usable_repeat_offsets(&after_a_literal).contains(&1)
            && run_length >= NICE_LENGTH.min(longest.longest - 1)
    }

    /// The search as its definition says it: no packed node, no table of prices, no probe.
    fn plain_parse(search: &OptimalSearch<'_>) -> BlockParse {
        let mut nodes: Vec<Option<PlainNode>> = vec![None; search.block_end + 1];
        nodes[0] = Some(PlainNode {
            price: plain_run_price(search.prices, 0),
            last_match: None,
            state: DecoderState {
                literal_run: 0,
                repeat_offsets: INITIAL_REPEAT_OFFSETS,
            },
            beaten: None,
            follows_beaten: false,
        });
        let mut skip_matches_until = 0;
        for index in 0..search.block_end {
            let node = nodes[index].unwrap();
            add_literal_plainly(search, &mut nodes, index);
            if index < skip_matches_until {
                continue;
            }
            let trials = plain_trials(search, index, &node.state, index == skip_matches_until);
            for trial in &trials {
                try_plainly(search, &mut nodes, index, *trial);
            }
            let longest = trials.iter().map(|trial| trial.longest).max().unwrap_or(0);
            if longest >= NICE_LENGTH {
                let has_another_way = has_another_way_plainly(search, index, &node.state, &trials);
                skip_matches_until = index + if has_another_way { 1 } else { longest };
            }
        }
        plain_read_back(search.input, &nodes)
    }

    fn plain_read_back(input: &[u8], nodes: &[Option<PlainNode>]) -> BlockParse {
        let mut matches = Vec::new();
        let mut index = nodes.len() - 1;
        while index > 0 {
            let node = nodes[index].unwrap();
            if node.follows_beaten {
                index -= 1;
            }
            let beaten = nodes[index].unwrap().beaten;
            let beaten = beaten.filter(|_| node.follows_beaten);
            match beaten.map(|beaten| beaten.last_match).or(node.last_match) {
                Some((start, offset_value)) => {
                    matches.push((start, index, offset_value));
                    index = start;
                }
                None => index -= 1,
            }
        }
        let mut parse = BlockParse::default();
        let mut literal_start = 0;
        for (start, end, offset_value) in matches.into_iter().rev() {
            parse
                .literals
                .extend_from_slice(&input[literal_start..start]);
            parse.sequences.push(EncodedSequence {
                literals_length: u32::try_from(start - literal_start).unwrap(),
                match_length: u32::try_from(end - start).unwrap(),
                offset_value,
            });
            literal_start = end;
        }
        parse.literals.extend_from_slice(&input[literal_start..]);
        parse
    }

    #[test]
    fn passing_the_fast_search_is_the_plain_search() {
        for (seed, min_match) in [(1, 3), (2, 3), (3, 4), (4, 4)] {
            let input = mixed_content(24_000, seed);
            let candidates = gathered(&input, min_match);
            // Priced from the bytes, then by the parse those prices give.
            let mut statistics = Statistics::initial(&input);
            for _ in 0..3 {
                let prices = Prices::from_statistics(&statistics);
                let search = search_over(&input, min_match, &candidates, &prices);
                let fast = fast_parse(&search, &mut PathWorkspace::default());
                let plain = plain_parse(&search);
                let sequence_count = fast.sequences.len();
                assert!(sequence_count > 300, "seed {seed}: {sequence_count}");
                assert_eq!(fast.sequences, plain.sequences, "seed {seed}");
                assert_eq!(fast.literals, plain.literals, "seed {seed}");
                statistics = Statistics::from_parse(&fast);
            }
        }
    }

    /// A byte drawn at random, then one of a few words: every sequence has one literal, and one costs less
    /// than none.
    fn words_after_one_byte(byte_count: usize) -> Vec<u8> {
        let words: Vec<[u8; 8]> = (0..24).map(|word| split_mix(word).to_le_bytes()).collect();
        let mut bytes = Vec::with_capacity(byte_count + 32);
        let mut index = 100;
        while bytes.len() < byte_count {
            let draw = split_mix(index);
            let [byte, word, length, ..] = draw.to_le_bytes();
            bytes.push(byte);
            for step in 0..=usize::from(length % 3) {
                bytes.extend_from_slice(&words[(usize::from(word) + step) % words.len()]);
            }
            index += 1;
        }
        bytes.truncate(byte_count);
        bytes
    }

    /// Literals beat a match at its end, and one more literal makes it the cheaper way again: the fast
    /// search takes it, as the plain one does.
    #[test]
    fn passing_one_literal_after_a_beaten_match_is_the_plain_search() {
        let input = words_after_one_byte(24_000);
        let candidates = gathered(&input, 3);
        let mut statistics = Statistics::initial(&input);
        let mut taken_again = 0;
        for _ in 0..4 {
            let prices = Prices::from_statistics(&statistics);
            let search = search_over(&input, 3, &candidates, &prices);
            let mut workspace = PathWorkspace::default();
            let fast = fast_parse(&search, &mut workspace);
            let plain = plain_parse(&search);
            assert_eq!(fast.sequences, plain.sequences);
            assert_eq!(fast.literals, plain.literals);
            taken_again += workspace.beaten_steps.len();
            statistics = Statistics::from_parse(&fast);
        }
        assert!(taken_again > 20, "{taken_again}");
    }

    /// Lines of counters: stretches of zeros and of one value, of any length, then a few letters.
    fn runs_and_letters(byte_count: usize, seed: u64) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(byte_count + 512);
        let mut index = 0;
        while bytes.len() < byte_count {
            let draw = split_mix(seed * 1_000_003 + index);
            let [length, value, letters, period, ..] = draw.to_le_bytes();
            let repeated = [0, value % 4, 0, 0];
            let period = [1, 2, 4][usize::from(period % 3)];
            let run = repeated[..period].iter().cycle();
            bytes.extend(run.take(usize::from(length)));
            bytes.extend_from_slice(&split_mix(u64::from(letters % 40)).to_le_bytes()[..5]);
            index += 1;
        }
        bytes.truncate(byte_count);
        bytes
    }

    /// Whatever was passed over and extended back, each match gathered copies the bytes that are there, and
    /// is longer than the one before it.
    #[test]
    fn derived_every_match_gathered_is_real() {
        for (seed, min_match) in [(1, 3), (2, 4), (3, 3), (4, 5)] {
            for input in [runs_and_letters(24_000, seed), mixed_content(24_000, seed)] {
                let candidates = gathered(&input, min_match);
                let mut match_count = 0;
                for position in 0..input.len() {
                    let mut longest = 0;
                    for found in candidates.matches_at(position) {
                        let (length, offset) = (found.length as usize, found.offset as usize);
                        assert!(length > longest, "seed {seed}, position {position}");
                        assert!(position + length <= input.len());
                        let real = plain_match_length(&input, position, offset);
                        assert!(
                            real >= length,
                            "seed {seed}, position {position}: {found:?}"
                        );
                        longest = length;
                        match_count += 1;
                    }
                }
                assert!(match_count > 1_000, "seed {seed}: {match_count}");
            }
        }
    }

    /// Two hundred zeros, then letters, twice, among other runs: inside the second run, each position has
    /// the copy that goes on with the letters, though none is searched.
    #[test]
    fn passing_positions_inside_a_run_have_the_copy_of_what_follows_it() {
        let run_then = |run: usize, word: &[u8]| [vec![0; run], word.to_vec()].concat();
        let word = b"after";
        let mut input = run_then(200, word);
        for other in 0..60 {
            input.extend(run_then(90 + other, &split_mix(other as u64).to_le_bytes()));
        }
        let second = input.len();
        input.extend(run_then(200, word));
        input.extend_from_slice(b"end.....");
        // Deep enough for its other matches not to be extended back.
        let mut tree = tree_over(&input, 3, 128);
        let mut candidates = CandidateStore::default();
        candidates.gather(&mut tree, 0, input.len(), 1_000);
        for inside in 0..190 {
            let longest = candidates.longest_at(second + inside);
            let expected = 200 - inside + word.len();
            assert_eq!(longest.length as usize, expected, "{inside} bytes inside");
            assert_eq!(longest.offset as usize, second, "{inside} bytes inside");
        }
    }

    /// No match is extended back into one taken whole, nor over more than sixteen positions.
    #[test]
    fn breaking_a_match_is_not_extended_back_without_end() {
        let mut candidates = CandidateStore::default();
        candidates.long_matches.push((10, found_match(50, 3)));
        assert_eq!(candidates.lowest_to_extend_to(1_000, 1_065), 1_060);
        assert_eq!(candidates.lowest_to_extend_to(1_000, 1_060), 1_060);
        assert_eq!(candidates.lowest_to_extend_to(1_000, 1_200), 1_184);
        let copy = TailCopy {
            found: found_match(20, 700),
            held_before: 5,
        };
        assert_eq!(copy.extended_back(5), Some(found_match(25, 700)));
        assert_eq!(copy.extended_back(6), None);
    }

    /// A finder that says nothing of what is before its matches has them as it gave them.
    #[test]
    fn neutral_only_a_finder_that_asks_for_it_has_its_matches_extended() {
        // Numbers in order, then any of them again. All start with the same zeros: their tree is a list, longer
        // than a walk, where the last digits, one position on, are found at once.
        let in_order = 0..500;
        let again = (0..500).map(|index| split_mix(index) % 500);
        let lines = in_order.chain(again).map(|number| format!("{number:07}\n"));
        let input = lines.collect::<String>().into_bytes();
        let changed_with = |insertion_stride| {
            let mut tree = tree_over(&input, 4, 32).inserting_one_in(insertion_stride);
            let mut candidates = CandidateStore::default();
            candidates.gather(&mut tree, 0, input.len(), NICE_LENGTH);
            let mut searched = tree_over(&input, 4, 32).inserting_one_in(insertion_stride);
            let mut changed = 0;
            for position in 0..input.len() - 8 {
                let gathered = candidates.longest_at(position);
                let mut alone = Vec::new();
                searched.collect_matches(position, input.len() - position, &mut alone);
                let is_gathered = gathered.length > 0;
                changed += usize::from(is_gathered && alone.last() != Some(&gathered));
            }
            changed
        };
        assert_eq!(changed_with(1), 0);
        assert!(changed_with(4) > 0);
    }

    /// Six hundred bytes, twice.
    fn one_long_copy() -> Vec<u8> {
        let half: Vec<u8> = (0..75)
            .flat_map(|index| split_mix(index).to_le_bytes())
            .collect();
        [half.as_slice(), half.as_slice()].concat()
    }

    #[test]
    fn passing_a_drawing_is_made_of_runs() {
        let drawing: Vec<u8> = (0..200).flat_map(|byte: u8| [byte; 20]).collect();
        assert!(is_made_of_runs(&drawing));
        assert!(is_made_of_runs(&vec![0; 100_000]));
    }

    /// One byte in sixteen that starts a run is one too many, wherever they are.
    #[test]
    fn breaking_a_block_of_short_runs_is_not_made_of_runs() {
        let runs_of = |length: usize| -> Vec<u8> {
            (0..8_000)
                .map(|index| u8::from(index / length % 2 == 1))
                .collect()
        };
        assert!(is_made_of_runs(&runs_of(17)));
        assert!(!is_made_of_runs(&runs_of(15)));
        assert!(!is_made_of_runs(b"twice two bytes of text"));
        let with_starts = |start_count: usize| -> Vec<u8> {
            let alternate = (0..start_count).map(|index| u8::from(index % 2 == 0));
            vec![0; 1_600 - start_count]
                .into_iter()
                .chain(alternate)
                .collect()
        };
        assert!(is_made_of_runs(&with_starts(99)));
        assert!(!is_made_of_runs(&with_starts(100)));
    }

    #[test]
    fn neutral_an_empty_block_and_one_of_a_byte_are_not_made_of_runs() {
        assert!(!is_made_of_runs(&[]));
        assert!(!is_made_of_runs(b"a"));
    }

    #[test]
    fn passing_the_rest_of_a_long_match_is_the_same_copy_shorter() {
        let candidates = gathered(&one_long_copy(), 4);
        for passed in [1, 50, 299] {
            let rest = candidates.rest_of_long_match(600 + usize::try_from(passed).unwrap());
            let rest = rest.unwrap();
            assert_eq!((rest.length, rest.offset), (600 - passed, 600), "{passed}");
        }
    }

    #[test]
    fn breaking_there_is_no_rest_outside_a_long_match() {
        let candidates = gathered(&one_long_copy(), 4);
        // Before it, where it starts and was gathered, and where nothing is left of it.
        assert_eq!(candidates.rest_of_long_match(599), None);
        assert_eq!(candidates.rest_of_long_match(600), None);
        assert_eq!(
            candidates
                .rest_of_long_match(1_200)
                .map_or(0, |rest| rest.length),
            0
        );
        assert_eq!(gathered(b"no copy", 4).rest_of_long_match(3), None);
    }

    /// A repeat match goes past the end of the one that the finder gave, a closer copy, and ends
    /// inside the next one: the search goes on with what is left of that one, and not with
    /// literals.
    #[test]
    fn derived_a_search_that_lands_inside_a_long_match_copies_its_rest() {
        let unique = |seed: u64, bytes: usize| -> Vec<u8> {
            let words = (0..).map(|index| split_mix(seed * 1_000 + index).to_le_bytes());
            words.flatten().take(bytes).collect()
        };
        let (text, follow_up) = (unique(1, 1_000), unique(2, 500));
        let input = [
            &text,
            b"1".as_slice(),
            &text[200..500],
            b"2",
            &text[400..],
            &follow_up,
            b"3",
            // The offset of the first copy, one byte apart, then the same offset again: 799 bytes,
            // where the closer copy gives 299.
            &text[100..200],
            b"4",
            &text[201..],
            &follow_up,
        ]
        .concat();
        let candidates = gathered(&input, 4);
        let prices = Prices::from_statistics(&Statistics::initial(&input));
        let search = search_over(&input, 4, &candidates, &prices);
        let parse = fast_parse(&search, &mut PathWorkspace::default());
        let written_once = text.len() + follow_up.len() + b"1234".len();
        assert_eq!(parse.literals.len(), written_once);
    }

    /// The walk takes the longest match of a position, or the next position's if it is longer
    /// still, and counts what it copies as literals.
    #[test]
    fn passing_the_walk_counts_its_literals_and_its_matches() {
        let mut input = b"0123456789ABCDEFGHIJ".to_vec();
        input.extend_from_slice(b"-0123456789ABCDEFGHIJ=.....");
        let candidates = gathered(&input, 4);
        let walked = Statistics::from_walk(&candidates, &input);
        let of_length = |length: u32| code_index(length, &MATCH_LENGTH_CODES);
        assert_eq!(walked.match_length_codes[of_length(20)], 1);
        assert_eq!(walked.literals[usize::from(b'0')], 1);
        assert_eq!(walked.literals[usize::from(b'J')], 1);
        // The offset 21 is a new one: value 24, of code 4.
        assert_eq!(walked.offset_codes[4], 1);
    }

    /// In hexadecimal, a letter costs four bits: a copy of five letters from far costs more.
    #[test]
    fn breaking_a_copy_dearer_than_its_letters_is_not_counted_by_the_walk() {
        let letters = |word: u64| format!("{word:016x}");
        let text: String = (0..2_000).map(|index| letters(split_mix(index))).collect();
        let candidates = gathered(text.as_bytes(), 3);
        let found = (0..text.len()).filter(|index| candidates.longest_at(*index).length > 0);
        assert!(
            found.count() > text.len() / 2,
            "short copies are everywhere"
        );
        let walked = Statistics::from_walk(&candidates, text.as_bytes());
        let taken: u32 = walked.offset_codes.iter().sum();
        assert!(
            taken < 1_000,
            "{taken} copies were counted in 32,000 letters"
        );
    }

    /// Every byte of the block is a literal or within a match, and every sequence has its
    /// three codes; without a match, the walk's literals are the block's bytes.
    #[test]
    fn derived_the_walk_covers_the_block_once() {
        let input = mixed_content(20_000, 12);
        let candidates = gathered(&input, 3);
        let walked = Statistics::from_walk(&candidates, &input);
        let sequences: u32 = walked.offset_codes.iter().sum();
        assert!(sequences > 500, "{sequences}");
        assert_eq!(walked.match_length_codes.iter().sum::<u32>(), sequences);
        assert_eq!(walked.literals_length_codes.iter().sum::<u32>(), sequences);
        let literals: u32 = walked.literals.iter().sum();
        let literal_price = average_literal_price(&input);
        let mut position = 0;
        let mut unmatched = 0;
        let mut last_offset = 0;
        while position < input.len() {
            let here = candidates.longest_at(position);
            let next = candidates.longest_at(position + 1).length;
            let is_cheap =
                here.offset == last_offset || costs_less_than_literals(here, literal_price);
            let is_taken = here.length > 0 && here.length + 1 >= next && is_cheap;
            unmatched += u32::from(!is_taken);
            position += if is_taken { here.length as usize } else { 1 };
            if is_taken {
                last_offset = here.offset;
            }
        }
        assert_eq!(literals, unmatched);
        let unrepeated: Vec<u8> = (0..=255).collect();
        let without_matches = Statistics::from_walk(&gathered(&unrepeated, 4), &unrepeated);
        assert_eq!(without_matches.literals, vec![1; 256]);
        assert_eq!(without_matches.offset_codes, vec![0; 32]);
    }

    /// The run of positions without a match, and the first one where three bytes repeat, are
    /// those of a walk one position at a time.
    #[test]
    fn neutral_the_runs_are_those_of_a_walk_one_position_at_a_time() {
        let input = mixed_content(6_000, 10);
        let candidates = gathered(&input, 4);
        for start in (0..input.len()).step_by(3) {
            let longest = (input.len() - start).min(90);
            let run = candidates.unmatched_from(start, longest);
            let has_match = |count: &usize| !candidates.matches_at(start + count).is_empty();
            assert_eq!(
                run,
                (0..longest).find(has_match).unwrap_or(longest),
                "{start}"
            );
            for offset in [1, 6, 120, 400] {
                if start < offset || input.len() - start < longest + 8 {
                    continue;
                }
                let (here, earlier) = (&input[start..], &input[start - offset..]);
                let is_shared =
                    |count: &usize| here[*count..*count + 3] == earlier[*count..*count + 3];
                let expected = (0..longest).find(is_shared).unwrap_or(longest);
                let found = first_shared_three_bytes(here, earlier, longest);
                assert_eq!(found, expected, "{start}, {offset} back");
            }
        }
    }

    /// The run of literals stops where the one-branch probe, asked position by position,
    /// first says yes: at a frame's start too, where an offset past the input's start comes
    /// within it a few bytes further (missed at first: `mr` of the Silesia corpus lost a
    /// match of its first block).
    #[test]
    fn neutral_a_run_of_literals_ends_where_the_probe_says() {
        // Three bytes repeated 8 back, too few for the finder.
        let mut input = b"0123456701298765".to_vec();
        input.extend(mixed_content(3_000, 11));
        let candidates = gathered(&input, 4);
        let prices = Prices::from_statistics(&Statistics::initial(&input));
        let search = search_over(&input, 4, &candidates, &prices);
        let mut runs_ended_by_a_repeat = 0;
        for repeat_offsets in [[1, 4, 8], [8, 700, 5], [120, 6, 2_000]] {
            // Near its end the probe has no four bytes to read, and says yes.
            for position in 0..input.len() - 70 {
                let longest = 60;
                let state = DecoderState {
                    literal_run: 1,
                    repeat_offsets,
                };
                let settled = Settled {
                    index: position,
                    position,
                    price: 0,
                    state,
                    state_index: 0,
                    is_after_a_jump: false,
                };
                let is_matched = |count: &usize| {
                    !candidates.matches_at(position + count).is_empty()
                        || search.may_repeat(position + count, repeat_offsets)
                };
                let expected = (0..longest).find(is_matched).unwrap_or(longest);
                let run_length = search.literals_from(settled, longest);
                assert_eq!(run_length, expected, "{position}, {repeat_offsets:?}");
                let end = position + run_length;
                let is_repeat = run_length < longest && candidates.matches_at(end).is_empty();
                runs_ended_by_a_repeat += usize::from(is_repeat);
            }
        }
        assert!(runs_ended_by_a_repeat > 20, "{runs_ended_by_a_repeat}");
    }

    /// No repeat match with an offset of zero, past the input's start or past the window.
    #[test]
    fn breaking_an_unusable_repeat_offset_gives_no_match() {
        let input = vec![b'r'; 300];
        let candidates = CandidateStore::default();
        let prices = Prices::from_statistics(&Statistics::initial(&input));
        let mut search = search_over(&input, 3, &candidates, &prices);
        search.window_bytes = 100;
        assert_eq!(search.repeat_length(200, 100, 50), 50);
        assert_eq!(search.repeat_length(200, 101, 50), 0);
        assert_eq!(search.repeat_length(200, 0, 50), 0);
        assert_eq!(search.repeat_length(20, 21, 50), 0);
    }

    #[test]
    fn neutral_a_kept_workspace_changes_no_parse() {
        let mut kept = PathWorkspace::default();
        for seed in 5..8 {
            let input = mixed_content(9_000, seed);
            let candidates = gathered(&input, 3);
            let prices = Prices::from_statistics(&Statistics::initial(&input));
            let search = search_over(&input, 3, &candidates, &prices);
            let with_kept = fast_parse(&search, &mut kept);
            let with_new = fast_parse(&search, &mut PathWorkspace::default());
            assert_eq!(with_kept.sequences, with_new.sequences, "seed {seed}");
            assert_eq!(with_kept.literals, with_new.literals, "seed {seed}");
        }
    }

    /// A node read back is what was packed, and nodes compare as their prices do; at equal
    /// prices the literal is the smaller.
    #[test]
    fn inverse_a_packed_node_reads_back_and_compares_as_its_price() {
        let prices = [0, 1, 255, 1 << 20, u32::MAX - 1];
        let steps = [LITERAL_STEP, 1, 77, u32::MAX];
        for price in prices {
            for step in steps {
                assert_eq!(price_and_step(node_of(price, step)), (price, step));
                assert!(node_of(price, step) < node_of(price + 1, LITERAL_STEP));
                assert!(node_of(price, LITERAL_STEP) <= node_of(price, step));
            }
        }
    }

    /// The tables give the price computed from the code, on both sides of their end; and
    /// wherever a repeat offset matches three bytes, the one-branch probe says so.
    #[test]
    fn derived_the_tables_and_the_probe_agree_with_their_definitions() {
        let input = mixed_content(12_000, 9);
        let candidates = gathered(&input, 3);
        let prices = Prices::from_statistics(&Statistics::initial(&input));
        for length in 3..3_000 {
            let (price, step) = price_and_step(prices.match_length(length));
            assert_eq!(price, plain_length_price(&prices, length as usize));
            assert_eq!(step, LITERAL_STEP);
            assert_eq!(
                prices.literals_length(length),
                plain_run_price(&prices, length)
            );
        }
        let search = search_over(&input, 3, &candidates, &prices);
        let usable = [6, 120, 400];
        let mut probes_that_say_no = 0;
        for position in 0..input.len() {
            let is_repeated = usable
                .iter()
                .any(|offset| plain_match_length(&input, position, *offset as usize) >= 3);
            let may_repeat = search.may_repeat(position, usable);
            assert!(may_repeat || !is_repeated, "position {position}");
            probes_that_say_no += usize::from(!may_repeat);
        }
        assert!(probes_that_say_no > 1_000, "{probes_that_say_no}");
    }
}
