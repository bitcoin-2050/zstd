// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Blocks cut after their parse, where the counts of what they hold say it pays.
//!
//! One block codes all its literals with one tree and its sequences with one set of
//! tables: a region of other statistics makes every symbol dearer. `block_splitter` cuts
//! on the bytes before anything is parsed; here the parse is known, and so is, within a few
//! percent, what each part would cost: the entropy of its literals and codes, and the
//! tables that describe it. The parse is taken in chunks of about [`CHUNK_BYTES`], and the
//! partition into runs of chunks of the smallest total cost is found exactly, by a shortest
//! path over the chunks' ends. Most blocks stay whole: a part is priced only when the least it
//! could cost ([`PartFloor`]) would still make a cheaper way.
//!
//! The C library cuts its blocks after the parse too (`ZSTD_c_splitAfterSequences`,
//! `zstd@916e8e7 lib/zstd.h`: "finds a more accurate split" from the sequences), by halves:
//! what it does is known from that documentation. The shortest path, its chunks and its costs
//! are this crate's own.

use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

use crate::cost::{COST_UNITS_PER_BIT, entropy_term};
use crate::literals_encode::count_bytes;
use crate::match_finder::BlockParse;
use crate::sequences_encode::{EncodedSequence, sequence_codes};

/// The parse is cut at the first sequence that ends at or past each multiple of this many
/// content bytes, unless finer cuts are asked for.
const CHUNK_BYTES: usize = 8 * 1024;
/// The finer chunks. Four times the parts to price, for 0.05 to 0.08 % of the Silesia corpus at
/// level 18: for the levels that spend much more on their search.
pub(crate) const FINE_CHUNK_BYTES: usize = 4 * 1024;
const LARGEST_BLOCK_BYTES: usize = 128 * 1024;
const LITERAL_SYMBOLS: usize = 256;
/// Codes of each sequence alphabet, rounded up to a power of two (RFC 8878, 3.1.1.3.2.1:
/// 36 literals length codes, 53 match length codes, 32 offset codes).
const CODE_SLOTS: usize = 64;
const SEQUENCE_ALPHABETS: usize = 3;
/// The literals', then those of the sequences.
const ALPHABETS: usize = 1 + SEQUENCE_ALPHABETS;
const SYMBOLS: usize = LITERAL_SYMBOLS + SEQUENCE_ALPHABETS * CODE_SLOTS;
/// Costs are counted as `cost` counts them.
const UNITS_PER_BIT: u64 = COST_UNITS_PER_BIT as u64;
const UNITS_PER_BYTE: u64 = 8 * UNITS_PER_BIT;
/// What a block costs before its tables: its header (3 bytes), its literals section's (3
/// to 5) and its sequences section's (3 to 4).
const BLOCK_HEADERS_BYTES: u64 = 10;
const BLOCK_HEADERS_UNITS: u64 = BLOCK_HEADERS_BYTES * UNITS_PER_BYTE;
/// A Huffman tree is described by about half a byte per symbol that has a code (RFC 8878,
/// 4.2.1), a sequence table by about five bits per code used (4.1.1).
const TREE_BITS_PER_SYMBOL: u64 = 4;
const TABLE_BITS_PER_CODE: u64 = 5;
/// Literals are coded only when that saves one part in this many, as the literals section's
/// writer asks at least.
const LITERALS_GAIN_DIVISOR: u64 = 256;
/// The logarithms of the costs are short by less than a bit in this many: on `n` symbols, by less
/// than `n / 128` units, for a chunk as for a part that holds it.
const LOGARITHM_PRECISION: u64 = 1 << 15;
const SYMBOLS_PER_ROUNDED_UNIT: u64 = LOGARITHM_PRECISION / UNITS_PER_BIT / 2;
/// How many times each symbol of a run of chunks occurs: literal bytes, then the codes of
/// each sequence alphabet.
type SymbolCounts = [u32; SYMBOLS];

/// Where a part of a block ends, counted from the block's start.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct PartEnd {
    /// Sequences up to the part's end.
    pub(crate) sequences: usize,
    /// Literals up to there.
    pub(crate) literals: usize,
    /// Bytes of content up to there.
    pub(crate) content: usize,
}

/// How finely a parse is cut into chunks before the cheapest parts are found.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ChunkSize {
    #[default]
    Usual,
    Fine,
}

impl ChunkSize {
    fn bytes(self) -> usize {
        match self {
            ChunkSize::Usual => CHUNK_BYTES,
            ChunkSize::Fine => FINE_CHUNK_BYTES,
        }
    }
}

/// The counts of a block's chunks, kept from block to block so that they are allocated
/// once.
#[derive(Debug, Default)]
pub(crate) struct PartitionWorkspace {
    /// Of the blocks to come.
    pub(crate) chunk_size: ChunkSize,
    /// The counts of everything before each chunk's end; the first are zeros.
    counts_before: Vec<SymbolCounts>,
    /// The chunks' ends; the first is the block's start.
    ends: Vec<PartEnd>,
    /// Where the counts of each alphabet end, once those of the symbols that the block does not have
    /// are left out.
    alphabet_ends: [usize; ALPHABETS],
}

impl PartitionWorkspace {
    /// The partition of the block of `parse`, `content_bytes` long, that costs the least:
    /// the ends of its parts, the last one the block's. A block that gains nothing is one
    /// part.
    pub(crate) fn cheapest_parts(
        &mut self,
        parse: &BlockParse,
        content_bytes: usize,
    ) -> Vec<PartEnd> {
        let block_end = PartEnd {
            sequences: parse.sequences.len(),
            literals: parse.literals.len(),
            content: content_bytes,
        };
        if content_bytes < 2 * self.chunk_size.bytes() || parse.sequences.len() < 2 {
            return vec![block_end];
        }
        self.count_chunks(parse, block_end);
        self.leave_out_absent_symbols();
        self.shortest_path()
    }

    /// Cuts the parse into chunks and counts the symbols before each chunk's end.
    fn count_chunks(&mut self, parse: &BlockParse, block_end: PartEnd) {
        self.ends.clear();
        self.ends.push(PartEnd::default());
        let mut running: SymbolCounts = [0; SYMBOLS];
        self.keep_counts(0, &running);
        let mut end = PartEnd::default();
        let chunk_bytes = self.chunk_size.bytes();
        let most_chunks = LARGEST_BLOCK_BYTES / chunk_bytes;
        let mut next_cut = chunk_bytes;
        // Those of a chunk are counted together: run by run, the processor guesses wrong the end of
        // nearly each.
        let mut counted_literals = 0;
        for sequence in &parse.sequences {
            count_codes(&mut running, sequence);
            end = PartEnd {
                sequences: end.sequences + 1,
                literals: end.literals + sequence.literals_length as usize,
                content: end.content
                    + sequence.literals_length as usize
                    + sequence.match_length as usize,
            };
            let is_last_chunk = self.ends.len() == most_chunks;
            if end.content >= next_cut && !is_last_chunk {
                count_literals(&mut running, parse, counted_literals..end.literals);
                counted_literals = end.literals;
                self.ends.push(end);
                self.keep_counts(self.ends.len() - 1, &running);
                next_cut = (end.content / chunk_bytes + 1) * chunk_bytes;
            }
        }
        // The literals after the last sequence belong to the last chunk.
        count_literals(&mut running, parse, counted_literals..block_end.literals);
        if self.ends.len() > 1 && end == self.ends.last().copied().unwrap_or_default() {
            self.ends.pop();
        }
        self.ends.push(block_end);
        self.keep_counts(self.ends.len() - 1, &running);
    }

    fn keep_counts(&mut self, index: usize, counts: &SymbolCounts) {
        match self.counts_before.get_mut(index) {
            Some(kept) => *kept = *counts,
            None => self.counts_before.push(*counts),
        }
    }

    /// Brings the counts of the symbols that the block has side by side, in every kept count: a
    /// block has about a third of them.
    fn leave_out_absent_symbols(&mut self) {
        let Some(whole) = self.counts_before.get(self.ends.len() - 1).copied() else {
            return;
        };
        let mut present = [0; SYMBOLS];
        let mut present_count = 0;
        let mut counted_symbols = whole.iter().enumerate();
        let alphabet_sizes = [LITERAL_SYMBOLS, CODE_SLOTS, CODE_SLOTS, CODE_SLOTS];
        for (alphabet_end, symbol_count) in self.alphabet_ends.iter_mut().zip(alphabet_sizes) {
            for (symbol, count) in counted_symbols.by_ref().take(symbol_count) {
                if let Some(place) = present.get_mut(present_count) {
                    *place = symbol;
                }
                present_count += usize::from(*count > 0);
            }
            *alphabet_end = present_count;
        }
        let present = present.get(..present_count).unwrap_or_default();
        for counts in self.counts_before.iter_mut().take(self.ends.len()) {
            for (place, symbol) in present.iter().enumerate() {
                // A symbol is never before its place: what it reads is not written over yet.
                let count = counts.get(*symbol).copied().unwrap_or(0);
                if let Some(slot) = counts.get_mut(place) {
                    *slot = count;
                }
            }
        }
    }

    /// The cheapest way from the block's start to its end, each step a part made of the
    /// chunks between two ends.
    fn shortest_path(&self) -> Vec<PartEnd> {
        let mut cheapest: Vec<(u64, usize)> = vec![(0, 0)];
        // For each start, what the part from there to the last end costs at least.
        let mut floors: Vec<PartFloor> = Vec::new();
        for end in 1..self.ends.len() {
            let last_chunk = self.part_symbols(end - 1, end);
            floors.push(PartFloor::default());
            let mut best = (u64::MAX, 0);
            let ways = cheapest.iter().zip(&mut floors).enumerate();
            for (start, ((cost_before, _), floor)) in ways {
                floor.add_chunk(&last_chunk);
                if cost_before + floor.cost() >= best.0 {
                    continue;
                }
                let symbols = if start + 1 == end {
                    last_chunk
                } else {
                    self.part_symbols(start, end)
                };
                *floor = PartFloor::of_part(&symbols);
                let cost = cost_before + symbols.cost();
                if cost < best.0 {
                    best = (cost, start);
                }
            }
            cheapest.push(best);
        }
        let mut parts = Vec::new();
        let mut end = self.ends.len() - 1;
        while end > 0 {
            parts.extend(self.ends.get(end));
            end = cheapest.get(end).map_or(0, |(_, start)| *start);
        }
        parts.reverse();
        parts
    }

    /// The symbols of the chunks from the `start`-th end to the `end`-th, alphabet by alphabet.
    fn part_symbols(&self, start: usize, end: usize) -> PartSymbols {
        let mut alphabets = [AlphabetCost::default(); ALPHABETS];
        if let (Some(before), Some(after)) =
            (self.counts_before.get(start), self.counts_before.get(end))
        {
            let mut alphabet_start = 0;
            for (alphabet, alphabet_end) in alphabets.iter_mut().zip(self.alphabet_ends) {
                let places = alphabet_start..alphabet_end;
                *alphabet = AlphabetCost::between(
                    before.get(places.clone()).unwrap_or_default(),
                    after.get(places).unwrap_or_default(),
                );
                alphabet_start = alphabet_end;
            }
        }
        let [literals, codes @ ..] = alphabets;
        PartSymbols { literals, codes }
    }
}

/// The least a part can cost, from what its chunks cost, or what the part cost before its last
/// chunk. The entropy of a whole is never under the sum of its parts', and a whole has all the
/// symbols of each.
#[derive(Debug, Default, Clone, Copy)]
struct PartFloor {
    raw_literals: u64,
    literals_entropy: u64,
    codes_entropy: u64,
    /// The descriptions of the tree and of the tables.
    tree: u64,
    code_tables: u64,
    /// The most that roundings may have added to these entropies, or taken from the part's.
    rounding: u64,
}

impl PartFloor {
    fn of_part(symbols: &PartSymbols) -> PartFloor {
        PartFloor {
            raw_literals: symbols.raw_literals(),
            literals_entropy: symbols.literals.entropy,
            codes_entropy: symbols.codes_entropy(),
            tree: symbols.tree(),
            code_tables: symbols.code_tables(),
            rounding: symbols.rounding(),
        }
    }

    /// The floor of the part made of this one and of the chunk of `symbols` after it.
    fn add_chunk(&mut self, symbols: &PartSymbols) {
        let chunk = PartFloor::of_part(symbols);
        *self = PartFloor {
            raw_literals: self.raw_literals + chunk.raw_literals,
            literals_entropy: self.literals_entropy + chunk.literals_entropy,
            codes_entropy: self.codes_entropy + chunk.codes_entropy,
            tree: self.tree.max(chunk.tree),
            code_tables: self.code_tables.max(chunk.code_tables),
            rounding: self.rounding + chunk.rounding,
        };
    }

    /// No more than [`PartSymbols::cost`] of the part.
    fn cost(&self) -> u64 {
        let coded_literals = self.literals_entropy + self.tree;
        let literals = self.raw_literals.min(coded_literals);
        let cost = BLOCK_HEADERS_UNITS + literals + self.codes_entropy + self.code_tables;
        cost.saturating_sub(self.rounding)
    }
}

/// The symbols of a part.
#[derive(Clone, Copy)]
struct PartSymbols {
    literals: AlphabetCost,
    codes: [AlphabetCost; SEQUENCE_ALPHABETS],
}

impl PartSymbols {
    /// What they cost as one block, the extra bits of their codes left out: every partition pays
    /// them alike.
    fn cost(&self) -> u64 {
        let raw_literals = self.raw_literals();
        let coded_literals = self.literals.entropy + self.tree();
        let most_when_coded = raw_literals - raw_literals / LITERALS_GAIN_DIVISOR;
        let literals = if coded_literals < most_when_coded {
            coded_literals
        } else {
            raw_literals
        };
        BLOCK_HEADERS_UNITS + literals + self.codes_entropy() + self.code_tables()
    }

    fn raw_literals(&self) -> u64 {
        self.literals.total * UNITS_PER_BYTE
    }

    /// The description of the literals' tree.
    fn tree(&self) -> u64 {
        self.literals.symbols_used * TREE_BITS_PER_SYMBOL * UNITS_PER_BIT
    }

    fn codes_entropy(&self) -> u64 {
        self.codes.iter().map(|alphabet| alphabet.entropy).sum()
    }

    /// The descriptions of the codes' tables.
    fn code_tables(&self) -> u64 {
        let codes_used = self.codes.iter().map(|alphabet| alphabet.symbols_used);
        codes_used.sum::<u64>() * TABLE_BITS_PER_CODE * UNITS_PER_BIT
    }

    /// A unit for each alphabet and each symbol used, and the logarithms' for each symbol.
    fn rounding(&self) -> u64 {
        let alphabets = self.codes.iter().chain([&self.literals]);
        let roundings = alphabets.map(|alphabet| {
            1 + alphabet.symbols_used + alphabet.total.div_ceil(SYMBOLS_PER_ROUNDED_UNIT)
        });
        roundings.sum()
    }
}

/// What the symbols of one alphabet cost in a part.
#[derive(Default, Clone, Copy)]
struct AlphabetCost {
    /// Symbols counted.
    total: u64,
    symbols_used: u64,
    /// Their entropy, in [`UNITS_PER_BIT`]: `n log2 n` minus the sum of `c log2 c`.
    entropy: u64,
}

impl AlphabetCost {
    fn between(counts_before: &[u32], counts_after: &[u32]) -> AlphabetCost {
        let mut total = 0_u32;
        let mut symbols_used = 0_u64;
        let mut terms_sum = 0_u64;
        for (before, after) in counts_before.iter().zip(counts_after) {
            let count = after - before;
            total += count;
            symbols_used += u64::from(count > 0);
            terms_sum += entropy_term(count);
        }
        AlphabetCost {
            total: u64::from(total),
            symbols_used,
            entropy: entropy_term(total).saturating_sub(terms_sum),
        }
    }
}

fn count_literals(counts: &mut SymbolCounts, parse: &BlockParse, literals: Range<usize>) {
    let literals = parse.literals.get(literals).unwrap_or_default();
    for (count, chunk_count) in counts.iter_mut().zip(count_bytes(literals)) {
        *count += chunk_count;
    }
}

fn count_codes(counts: &mut SymbolCounts, sequence: &EncodedSequence) {
    let (literals_length, offset, match_length) = sequence_codes(sequence);
    for (alphabet, code) in [literals_length, offset, match_length]
        .into_iter()
        .enumerate()
    {
        let slot = LITERAL_SYMBOLS + alphabet * CODE_SLOTS + usize::from(code);
        if let Some(count) = counts.get_mut(slot) {
            *count += 1;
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
    use super::{CHUNK_BYTES, ChunkSize, FINE_CHUNK_BYTES, PartEnd, PartFloor, PartitionWorkspace};

    const MOST_CHUNKS: usize = 16;
    use crate::match_finder::BlockParse;
    use crate::recent_offsets::on_32_bits;
    use crate::sequences_encode::EncodedSequence;

    const BLOCK_BYTES: usize = 128 * 1024;

    /// `SplitMix64`'s output function (Steele, Lea, Flood, OOPSLA 2014): well-mixed words.
    fn split_mix(index: u64) -> u64 {
        let mut mixed = index.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^ (mixed >> 31)
    }

    /// Adds sequences of `literals` literals drawn from `alphabet` and matches of
    /// `match_length`, until the parse covers `content_end` bytes.
    fn extend(
        parse: &mut BlockParse,
        content_end: usize,
        alphabet: &[u8],
        (literals, match_length): (u32, u32),
    ) {
        let mut content = content_of(parse);
        while content < content_end {
            for _ in 0..literals {
                let draw = split_mix(u64::try_from(parse.literals.len()).unwrap());
                let symbol = usize::try_from(draw % alphabet.len() as u64).unwrap();
                parse.literals.push(alphabet[symbol]);
            }
            parse.sequences.push(EncodedSequence {
                literals_length: literals,
                match_length,
                offset_value: 1_000,
            });
            content += (literals + match_length) as usize;
        }
    }

    /// The bytes a parse without tail literals covers.
    fn content_of(parse: &BlockParse) -> usize {
        let lengths = parse
            .sequences
            .iter()
            .map(|sequence| sequence.literals_length + sequence.match_length);
        lengths.sum::<u32>() as usize
    }

    fn parts(parse: &BlockParse) -> Vec<PartEnd> {
        PartitionWorkspace::default().cheapest_parts(parse, content_of(parse))
    }

    /// Two halves of other literals and lengths are two blocks, cut within a chunk of the
    /// change.
    #[test]
    fn passing_a_block_of_two_halves_is_cut_at_the_change() {
        let mut parse = BlockParse::default();
        extend(&mut parse, BLOCK_BYTES / 2, b"abcd", (20, 8));
        extend(&mut parse, BLOCK_BYTES, b"WXYZ0123", (9, 60));
        let ends = parts(&parse);
        assert_eq!(ends.len(), 2, "{ends:?}");
        let distance = ends[0].content.abs_diff(BLOCK_BYTES / 2);
        assert!(distance <= CHUNK_BYTES, "{ends:?}");
    }

    /// Too little to cut: a block under two chunks, or one sequence.
    #[test]
    fn breaking_a_block_too_small_to_cut_stays_whole() {
        let mut short = BlockParse::default();
        extend(&mut short, CHUNK_BYTES, b"ab", (5, 5));
        assert_eq!(parts(&short).len(), 1);
        let mut one_sequence = BlockParse::default();
        extend(&mut one_sequence, 1, b"ab", (5, 100_000));
        assert_eq!(parts(&one_sequence).len(), 1);
    }

    #[test]
    fn neutral_a_block_of_one_kind_stays_whole() {
        let mut parse = BlockParse::default();
        extend(&mut parse, BLOCK_BYTES, b"the same letters", (12, 12));
        assert_eq!(parts(&parse).len(), 1);
    }

    /// The parts of the plain rule, which prices every run of chunks.
    fn parts_priced_one_by_one(workspace: &PartitionWorkspace) -> Vec<PartEnd> {
        let mut cheapest = vec![(0_u64, 0_usize)];
        for end in 1..workspace.ends.len() {
            let costs = (0..end).map(|start| {
                let cost = cheapest[start].0 + workspace.part_symbols(start, end).cost();
                (cost, start)
            });
            cheapest.push(costs.min().unwrap());
        }
        let mut ends = Vec::new();
        let mut end = workspace.ends.len() - 1;
        while end > 0 {
            ends.push(workspace.ends[end]);
            end = cheapest[end].1;
        }
        ends.reverse();
        ends
    }

    /// Regions of drawn lengths and alphabets: the parts left unpriced would change nothing, and no
    /// run of chunks costs less than what its chunks tell.
    #[test]
    fn neutral_the_parts_left_unpriced_change_no_partition() {
        let alphabets: [&[u8]; 5] = [
            b"abcd",
            b"WXYZ0123",
            b"!?",
            b"the same letters",
            &std::array::from_fn::<u8, 256, _>(|byte| u8::try_from(byte).unwrap()),
        ];
        for seed in 0..60_u32 {
            let mut parse = BlockParse::default();
            let mut content_end = 0;
            let mut region = u64::from(seed) * 100;
            while content_end < BLOCK_BYTES {
                region += 1;
                let draw = usize::try_from(split_mix(region) >> 32).unwrap();
                content_end =
                    BLOCK_BYTES.min(content_end + 3_000 + draw % (seed as usize * 900 + 1));
                let lengths = (1 + on_32_bits(draw % 60), 4 + on_32_bits(draw % 47));
                extend(&mut parse, content_end, alphabets[draw % 5], lengths);
            }
            for chunk_size in [ChunkSize::Usual, ChunkSize::Fine] {
                let mut workspace = PartitionWorkspace {
                    chunk_size,
                    ..PartitionWorkspace::default()
                };
                let ends = workspace.cheapest_parts(&parse, content_of(&parse));
                assert_eq!(ends, parts_priced_one_by_one(&workspace), "seed {seed}");
                for start in 0..workspace.ends.len() - 1 {
                    let mut floor = PartFloor::default();
                    for end in start + 1..workspace.ends.len() {
                        floor.add_chunk(&workspace.part_symbols(end - 1, end));
                        let part = workspace.part_symbols(start, end);
                        assert!(floor.cost() <= part.cost(), "seed {seed}");
                        // Half the time, what the part costs is known.
                        if split_mix(region + end as u64).is_multiple_of(2) {
                            floor = PartFloor::of_part(&part);
                        }
                    }
                }
            }
        }
    }

    /// A symbol that the block does not have is in no count kept, and every other is in all.
    #[test]
    fn derived_the_counts_kept_are_those_of_the_symbols_present() {
        let mut parse = BlockParse::default();
        extend(&mut parse, BLOCK_BYTES / 2, b"abcd", (20, 8));
        extend(&mut parse, BLOCK_BYTES, b"cdef", (9, 60));
        let mut workspace = PartitionWorkspace::default();
        workspace.cheapest_parts(&parse, content_of(&parse));
        // Six letters, two lengths of literals, one offset, two lengths of matches.
        assert_eq!(workspace.alphabet_ends, [6, 8, 9, 11]);
        let whole = workspace.part_symbols(0, workspace.ends.len() - 1);
        assert_eq!(whole.literals.symbols_used, 6);
        assert_eq!(whole.literals.total, parse.literals.len() as u64);
        for alphabet in whole.codes {
            assert_eq!(alphabet.total, parse.sequences.len() as u64);
        }
    }

    /// A workspace kept from another block gives the partition a new one gives.
    #[test]
    fn neutral_a_kept_workspace_changes_no_partition() {
        let mut first = BlockParse::default();
        extend(&mut first, BLOCK_BYTES, b"0123456789", (3, 30));
        let mut second = BlockParse::default();
        extend(&mut second, BLOCK_BYTES / 3, b"abcd", (20, 8));
        extend(&mut second, BLOCK_BYTES / 2, b"WXYZ0123", (9, 60));
        let mut kept = PartitionWorkspace::default();
        kept.cheapest_parts(&first, content_of(&first));
        assert_eq!(
            kept.cheapest_parts(&second, content_of(&second)),
            parts(&second)
        );
    }

    /// The parts put end to end are the block: each ends after the one before, at the end
    /// of a sequence, and the last one takes the literals after the last sequence.
    #[test]
    fn inverse_the_parts_add_up_to_the_block() {
        let mut parse = BlockParse::default();
        extend(&mut parse, 30_000, b"abcd", (20, 8));
        extend(&mut parse, 70_000, b"WXYZ0123", (9, 60));
        extend(&mut parse, 120_000, b"!?", (300, 40));
        let content_bytes = content_of(&parse) + 500;
        parse.literals.extend(std::iter::repeat_n(b'z', 500));
        let ends = PartitionWorkspace::default().cheapest_parts(&parse, content_bytes);
        assert!(ends.len() > 1);
        let mut expected = PartEnd::default();
        for end in &ends[..ends.len() - 1] {
            for sequence in &parse.sequences[expected.sequences..end.sequences] {
                expected.literals += sequence.literals_length as usize;
                expected.content += (sequence.literals_length + sequence.match_length) as usize;
            }
            assert!(end.sequences > expected.sequences);
            expected.sequences = end.sequences;
            assert_eq!(*end, expected);
        }
        let last = ends[ends.len() - 1];
        assert_eq!(last.sequences, parse.sequences.len());
        assert_eq!(last.literals, parse.literals.len());
        assert_eq!(last.content, content_bytes);
    }

    /// Finer chunks find a short region of its own that the usual ones keep with its
    /// neighbours, and never ask for more parts than 32.
    #[test]
    fn derived_finer_chunks_cut_nearer_to_a_change() {
        let mut parse = BlockParse::default();
        let (start, end) = (9 * FINE_CHUNK_BYTES, 11 * FINE_CHUNK_BYTES);
        extend(&mut parse, start, b"abcd", (20, 8));
        extend(&mut parse, end, b"WXYZ0123", (90, 6));
        extend(&mut parse, BLOCK_BYTES, b"abcd", (20, 8));
        let cut_distance = |chunk_size| {
            let mut workspace = PartitionWorkspace {
                chunk_size,
                ..PartitionWorkspace::default()
            };
            let ends = workspace.cheapest_parts(&parse, content_of(&parse));
            assert!(ends.len() <= BLOCK_BYTES / FINE_CHUNK_BYTES);
            let distances = ends.iter().map(|part| part.content.abs_diff(start));
            distances.min().unwrap()
        };
        assert!(cut_distance(ChunkSize::Fine) < 200);
        assert!(cut_distance(ChunkSize::Usual) > 3_000);
    }

    /// However a block is made, it is never more parts than chunks, and a part is at least
    /// a chunk long but for the last.
    #[test]
    fn derived_no_part_is_shorter_than_a_chunk() {
        let mut parse = BlockParse::default();
        let alphabets: [&[u8]; 3] = [b"abcd", b"WXYZ0123", b"!?"];
        for region in 1..=16 {
            let alphabet = alphabets[region % 3];
            let match_length = u32::try_from(region % 5 * 20 + 4).unwrap();
            extend(
                &mut parse,
                region * CHUNK_BYTES,
                alphabet,
                (9, match_length),
            );
        }
        let ends = parts(&parse);
        assert!(ends.len() > 2 && ends.len() <= MOST_CHUNKS, "{ends:?}");
        for pair in ends.windows(2) {
            // A cut falls at the first sequence past its multiple of a chunk.
            let part_bytes = pair[1].content - pair[0].content;
            assert!(part_bytes + 100 >= CHUNK_BYTES, "{ends:?}");
        }
    }
}
