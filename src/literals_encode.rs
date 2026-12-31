// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Writing the literals section of a compressed block (RFC 8878, 3.1.1.3.1): raw, RLE,
//! Huffman with a new tree, or Huffman with the previous tree, whichever is smallest.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::ops::AddAssign;

use crate::bits::on_32_bits;
use crate::cost::{COST_UNITS_PER_BIT, entropy_term};
use crate::fse_encode::FseEncodeTable;
use crate::huffman_encode::{HuffmanEncodeTable, PresentSymbols, SYMBOL_COUNT};
use crate::kept_memory::KeptMemory;
use crate::literals::SMALLEST_FOUR_STREAM_LITERALS;
use crate::shared::Arc;

const RAW_LITERALS: u8 = 0;
const RLE_LITERALS: u8 = 1;
const COMPRESSED_LITERALS: u8 = 2;
const TREELESS_LITERALS: u8 = 3;
/// Below this many literals one stream is used: the jump table of four streams costs
/// six bytes, more than four streams gain on a short section.
const SMALLEST_FOUR_STREAM_SECTION: usize = 256;
/// Size fields of the compressed headers: 10, 14 or 18 bits.
const SHORT_SIZE_LIMIT: usize = 1 << 10;
const MEDIUM_SIZE_LIMIT: usize = 1 << 14;
/// Size fields of the raw and RLE headers: 5, 12 or 20 bits.
const ONE_BYTE_SIZE_LIMIT: usize = 1 << 5;
const TWO_BYTE_SIZE_LIMIT: usize = 1 << 12;
const STREAM_COUNT: usize = 4;
/// The jump table of four streams: the sizes of the first three, two bytes each.
const JUMP_TABLE_BYTES: usize = 6;
/// Huffman literals decode several times slower than raw ones, which are copied: they are kept
/// only when they save at least `1 / divisor` of the section (on block literals, near-random
/// bytes, the saving is often under 2 %).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HuffmanGainThreshold {
    pub(crate) divisor: usize,
}

/// What the section used, so that the frame can remember a new tree.
pub(crate) enum LiteralsChoice {
    /// Raw or RLE: the previous tree stays.
    Uncompressed,
    /// Huffman with the previous tree.
    PreviousTree,
    /// Huffman with this new tree, which becomes the previous one.
    NewTree(Arc<HuffmanEncodeTable>),
}

const UNITS_PER_BIT: u64 = COST_UNITS_PER_BIT as u64;
/// The Shannon bound is computed from logarithms rounded down, the counts' subtracted: it
/// may pass the entropy by a unit per symbol and one per 256 literals, three bits over a
/// whole block. A section is ruled out only when the bound passes the size asked for by
/// more than this.
const SHANNON_BOUND_MARGIN_UNITS: u64 = 4 * UNITS_PER_BIT;
/// Counting tables used in turn by the histogram: consecutive equal bytes then update
/// different tables, so no update waits for the one before.
const HISTOGRAM_TABLES: usize = 4;

/// What a new tree is built in, kept from block to block and from frame to frame.
#[derive(Debug, Default)]
pub(crate) struct LiteralsWorkspace {
    /// Apart, as the buffers of a block change hands with every frame.
    tree_workspace: Option<Box<TreeWorkspace>>,
    trees: KeptMemory<HuffmanEncodeTable>,
    /// The new tree's description, while the section is priced.
    description: Vec<u8>,
}

#[derive(Debug)]
struct TreeWorkspace {
    present: PresentSymbols,
    /// The table that codes the tree's weights.
    weights_table: FseEncodeTable,
}

impl Default for TreeWorkspace {
    fn default() -> TreeWorkspace {
        TreeWorkspace {
            present: PresentSymbols::default(),
            weights_table: FseEncodeTable::SINGLE_SYMBOL,
        }
    }
}

/// As [`append_literals_section`], in memory of its own.
#[cfg(test)]
pub(crate) fn write_literals_section(
    literals: &[u8],
    previous_tree: Option<&HuffmanEncodeTable>,
    gain_threshold: HuffmanGainThreshold,
    output: &mut Vec<u8>,
) -> LiteralsChoice {
    let mut workspace = LiteralsWorkspace::default();
    append_literals_section(
        literals,
        previous_tree,
        gain_threshold,
        &mut workspace,
        output,
    )
}

/// Appends the literals section of `literals` to `output`.
pub(crate) fn append_literals_section(
    literals: &[u8],
    previous_tree: Option<&HuffmanEncodeTable>,
    gain_threshold: HuffmanGainThreshold,
    workspace: &mut LiteralsWorkspace,
    output: &mut Vec<u8>,
) -> LiteralsChoice {
    let previous_tree = previous_tree.map(CodingTree::usual);
    let rules = SectionRules {
        gain_threshold,
        trees: TreesMade::Always,
    };
    append_section(literals, previous_tree, rules, workspace, output)
}

/// As [`append_literals_section`], where the time of a short section matters more than its last bytes: a
/// tree is made if a guess tells that it pays ([`HuffmanSection::promise_of`]).
pub(crate) fn append_literals_where_promising(
    literals: &[u8],
    previous_tree: Option<&HuffmanEncodeTable>,
    gain_threshold: HuffmanGainThreshold,
    workspace: &mut LiteralsWorkspace,
    output: &mut Vec<u8>,
) -> LiteralsChoice {
    let previous_tree = previous_tree.map(CodingTree::usual);
    let rules = SectionRules {
        gain_threshold,
        trees: TreesMade::WherePromising,
    };
    append_section(literals, previous_tree, rules, workspace, output)
}

/// As [`append_literals_section`] after a `known_tree`, but that one stream codes as many literals as its
/// header can count: 7 bytes fewer, for a message of 1,000 bytes that takes a tenth longer to read.
pub(crate) fn append_literals_in_fewest_streams(
    literals: &[u8],
    known_tree: Option<&HuffmanEncodeTable>,
    gain_threshold: HuffmanGainThreshold,
    workspace: &mut LiteralsWorkspace,
    output: &mut Vec<u8>,
) -> LiteralsChoice {
    let previous = known_tree.map(|tree| CodingTree {
        tree,
        smallest_four_streams: SHORT_SIZE_LIMIT,
    });
    let rules = SectionRules {
        gain_threshold,
        trees: TreesMade::Always,
    };
    append_section(literals, previous, rules, workspace, output)
}

/// A tree, and how many streams it codes literals in.
#[derive(Clone, Copy)]
struct CodingTree<'block> {
    tree: &'block HuffmanEncodeTable,
    /// Fewer literals than this are one stream.
    smallest_four_streams: usize,
}

impl CodingTree<'_> {
    /// A new tree, which codes in as many streams as the `previous` one.
    fn after<'tree>(
        previous: Option<CodingTree<'_>>,
        tree: &'tree HuffmanEncodeTable,
    ) -> CodingTree<'tree> {
        let smallest_four_streams = previous.map_or(SMALLEST_FOUR_STREAM_SECTION, |previous| {
            previous.smallest_four_streams
        });
        CodingTree {
            tree,
            smallest_four_streams,
        }
    }

    fn usual(tree: &HuffmanEncodeTable) -> CodingTree<'_> {
        CodingTree {
            tree,
            smallest_four_streams: SMALLEST_FOUR_STREAM_SECTION,
        }
    }
}

/// Which trees a section is priced with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TreesMade {
    /// A new one, always, and the previous one.
    Always,
    /// A new one if it promises to pay.
    WherePromising,
}

#[derive(Debug, Clone, Copy)]
struct SectionRules {
    gain_threshold: HuffmanGainThreshold,
    trees: TreesMade,
}

fn append_section(
    literals: &[u8],
    previous_tree: Option<CodingTree<'_>>,
    rules: SectionRules,
    workspace: &mut LiteralsWorkspace,
    output: &mut Vec<u8>,
) -> LiteralsChoice {
    let SectionRules {
        gain_threshold,
        trees,
    } = rules;
    if looks_incompressible(literals, gain_threshold) {
        write_uncompressed_header(RAW_LITERALS, literals.len(), output);
        output.extend_from_slice(literals);
        return LiteralsChoice::Uncompressed;
    }
    let counts = count_bytes(literals);
    let TreeWorkspace {
        present,
        weights_table: _,
    } = &mut **workspace.tree_workspace.get_or_insert_default();
    present.set_counts(&counts);
    if present.len() == 1 && literals.len() > 1 {
        write_uncompressed_header(RLE_LITERALS, literals.len(), output);
        output.push(literals.first().copied().unwrap_or(0));
        return LiteralsChoice::Uncompressed;
    }
    let largest_section = largest_section_worth_coding(literals.len(), gain_threshold);
    let entropy_units = present.entropy_units(literals.len());
    if present.len() < 2 || is_entropy_past(entropy_units, largest_section) {
        return write_raw_literals_section(literals, output);
    }
    let section = HuffmanSection {
        literals,
        previous_tree,
        largest_section,
    };
    let is_guessed = trees == TreesMade::WherePromising && literals.len() <= MOST_LITERALS_GUESSED;
    let promise = if is_guessed {
        section.promise_of(entropy_units, present)
    } else {
        TreePromise::ToBeMade
    };
    let choice = match promise {
        TreePromise::NonePays => None,
        TreePromise::PreviousIsCheapest(previous) => section
            .append_coded(TREELESS_LITERALS, &[], previous, output)
            .map(|()| LiteralsChoice::PreviousTree),
        TreePromise::ToBeMade => append_with_cheapest_tree(&section, workspace, output),
    };
    choice.unwrap_or_else(|| write_raw_literals_section(literals, output))
}

/// To make a tree and its description takes longer than all the rest of a message of 300 bytes. In a
/// section of at most this many literals, the description weighs enough for one in five trees to be made
/// for nothing, and its length is guessed first.
const MOST_LITERALS_GUESSED: usize = 4_096;

/// What a guess of the length of a new tree's description says of a section.
enum TreePromise<'block> {
    /// Neither a new tree nor the previous one would make the section small enough.
    NonePays,
    /// The previous tree codes the literals in fewer bytes than a new one with its description.
    PreviousIsCheapest(CodingTree<'block>),
    /// A new tree has to be made to know.
    ToBeMade,
}

/// About the bits of the description of a tree for these symbols: they were 76, then 1.2 for each symbol
/// present and 1.1 for each byte value up to the last, over the messages of 300 to 4,000 bytes of the
/// Silesia corpus. Of a hundred trees that would have served, one or two are not made, and their sections are
/// a few bytes longer.
fn expected_description_bits(present: &PresentSymbols) -> u64 {
    let symbols = u64::from(on_32_bits(present.len() + present.last_symbol()));
    80 + symbols + symbols / 8
}

/// So few literals do not pay for the description of a tree.
const MOST_LITERALS_WITHOUT_A_TREE: usize = 64;

/// As [`append_literals_section`], where the time of a short section matters more than its last bytes:
/// the `known_tree` codes it if it can. A tree of its own takes as long as all the rest of a short
/// message.
#[cfg(test)]
pub(crate) fn append_literals_with_known_tree(
    literals: &[u8],
    known_tree: Option<&HuffmanEncodeTable>,
    gain_threshold: HuffmanGainThreshold,
    workspace: &mut LiteralsWorkspace,
    output: &mut Vec<u8>,
) -> LiteralsChoice {
    let choice =
        known_tree.and_then(|tree| append_few_literals(literals, tree, gain_threshold, output));
    choice.unwrap_or_else(|| {
        append_literals_section(literals, known_tree, gain_threshold, workspace, output)
    })
}

/// The section of `literals` coded with the `known_tree`, if it pays, or raw, if they are too few for a
/// tree of their own; otherwise leaves `output` as it was.
pub(crate) fn append_few_literals(
    literals: &[u8],
    known_tree: &HuffmanEncodeTable,
    gain_threshold: HuffmanGainThreshold,
    output: &mut Vec<u8>,
) -> Option<LiteralsChoice> {
    if append_treeless_section(literals, known_tree, gain_threshold, output).is_some() {
        return Some(LiteralsChoice::PreviousTree);
    }
    let are_too_few = literals.len() <= MOST_LITERALS_WITHOUT_A_TREE;
    are_too_few.then(|| write_raw_literals_section(literals, output))
}

/// Appends the section of `literals` coded with `tree`; `None`, with `output` as it was, when one has
/// no code there or when it does not save enough.
fn append_treeless_section(
    literals: &[u8],
    tree: &HuffmanEncodeTable,
    gain_threshold: HuffmanGainThreshold,
    output: &mut Vec<u8>,
) -> Option<()> {
    let largest_section = largest_section_worth_coding(literals.len(), gain_threshold);
    let coded_bytes = tree.bits_of(literals)?.div_ceil(u64::from(u8::BITS));
    if literals.is_empty() || usize::try_from(coded_bytes).ok()? > largest_section {
        return None;
    }
    let section_start = output.len();
    append_huffman_section(
        TREELESS_LITERALS,
        &[],
        CodingTree::usual(tree),
        literals,
        output,
    )?;
    if output.len() - section_start > largest_section {
        output.truncate(section_start);
        return None;
    }
    Some(())
}

/// The largest section whose coding saves enough of `literal_count` raw literals.
fn largest_section_worth_coding(
    literal_count: usize,
    gain_threshold: HuffmanGainThreshold,
) -> usize {
    let raw_size = uncompressed_header_bytes(literal_count) + literal_count;
    let smallest_gain = raw_size / gain_threshold.divisor.max(1) + 1;
    raw_size.saturating_sub(smallest_gain)
}

/// Appends `literals` as a raw section: no histogram counted, no Huffman tree tried (the levels
/// whose literals are always raw).
pub(crate) fn write_raw_literals_section(literals: &[u8], output: &mut Vec<u8>) -> LiteralsChoice {
    write_uncompressed_header(RAW_LITERALS, literals.len(), output);
    output.extend_from_slice(literals);
    LiteralsChoice::Uncompressed
}

/// The bytes of a raw literals section of `literal_count` literals: its header and them.
pub(crate) fn raw_literals_section_bytes(literal_count: usize) -> usize {
    uncompressed_header_bytes(literal_count).saturating_add(literal_count)
}

/// A large section is first sampled: this many bytes at the start of every stride.
const SAMPLE_RUN_BYTES: usize = 128;
const SAMPLE_STRIDE_BYTES: usize = 2048;
/// Fewer literals are counted in one table: four take longer to empty and to add up than they save.
const SMALLEST_FOUR_TABLE_COUNT: usize = 128;
/// As many literals as a count of 16 bits holds.
const MOST_COUNTED_ON_16_BITS: usize = 0xFFFF;
/// Sections smaller than this are counted whole at once.
const SMALLEST_SAMPLED_SECTION: usize = 32 * 1024;
/// The sample's entropy must pass the threshold by one bit in this many bytes to rule the
/// section out: a sample of a few KiB underestimates a near-uniform source's
/// entropy by a few hundredths of a bit per byte, which only makes the test more
/// prudent.
const SAMPLED_BYTES_PER_MARGIN_BIT: u64 = 20;

/// Whether a large section looks incompressible from a sample of it, 128 bytes every 2 KiB
/// spread over the whole section: the sample's entropy already exceeds what a Huffman section
/// may spend per byte to save the threshold, by a margin. The C library samples its literals
/// when it suspects them incompressible (zstd 1.5.1 CHANGELOG, "faster compression speed on
/// incompressible data"), from their two ends; two ends miss a compressible middle, a sample
/// spread over the section does not. Unlike the bound over all the literals, this is a
/// heuristic.
fn looks_incompressible(literals: &[u8], gain_threshold: HuffmanGainThreshold) -> bool {
    if literals.len() < SMALLEST_SAMPLED_SECTION {
        return false;
    }
    // One set of counting tables for every run, summed once (each run's own tables, emptied and
    // summed, cost ten times the counting of its 128 bytes, a twentieth of level 1's time on
    // Bitcoin blocks).
    let mut counter = ByteCounter::new();
    let mut sample_bytes = 0_usize;
    for stride in literals.chunks(SAMPLE_STRIDE_BYTES) {
        let run = stride.get(..SAMPLE_RUN_BYTES).unwrap_or(stride);
        counter.add(run);
        sample_bytes += run.len();
    }
    let counts = counter.counts();
    let sample_units = u64::try_from(sample_bytes).unwrap_or(u64::MAX) * UNITS_PER_BIT;
    let raw_units = sample_units * u64::from(u8::BITS);
    let smallest_gain = raw_units / u64::try_from(gain_threshold.divisor.max(1)).unwrap_or(1);
    let margin = sample_units / SAMPLED_BYTES_PER_MARGIN_BIT;
    entropy_units(&counts, sample_bytes) >= raw_units - smallest_gain + margin
}

/// `sum(count * log2(total / count))`, in [`UNITS_PER_BIT`]: the fewest bits any prefix
/// code spends on these counts of `total` literals.
fn entropy_units(counts: &[u32; SYMBOL_COUNT], total: usize) -> u64 {
    let counts_terms: u64 = counts.iter().map(|count| entropy_term(*count)).sum();
    let total_term = entropy_term(u32::try_from(total).unwrap_or(u32::MAX));
    total_term.saturating_sub(counts_terms)
}

/// How often each byte value occurs in `literals`.
pub(crate) fn count_bytes(literals: &[u8]) -> [u32; SYMBOL_COUNT] {
    if literals.len() < SMALLEST_FOUR_TABLE_COUNT {
        let mut counts = [0_u32; SYMBOL_COUNT];
        for literal in literals {
            increment_count(&mut counts, *literal);
        }
        return counts;
    }
    if literals.len() <= MOST_COUNTED_ON_16_BITS {
        return count_on_16_bits(literals);
    }
    let mut counter = ByteCounter::new();
    counter.add(literals);
    counter.counts()
}

/// The counts of at most [`MOST_COUNTED_ON_16_BITS`] literals, as [`ByteCounter`] makes them: tables half
/// as large, emptied and added up in half the time.
fn count_on_16_bits(literals: &[u8]) -> [u32; SYMBOL_COUNT] {
    let mut tables = [[0_u16; SYMBOL_COUNT]; HISTOGRAM_TABLES];
    let [first, second, third, fourth] = &mut tables;
    let (words, remainder) = literals.as_chunks::<{ 2 * HISTOGRAM_TABLES }>();
    for word in words {
        // One load for eight literals: with one each, the loads were what the loop waited for.
        let mut left = u64::from_le_bytes(*word);
        for _ in 0..2 {
            for table in [&mut *first, &mut *second, &mut *third, &mut *fourth] {
                let [literal, ..] = left.to_le_bytes();
                increment_count(table, literal);
                left >>= u8::BITS;
            }
        }
    }
    for literal in remainder {
        increment_count(first, *literal);
    }
    core::array::from_fn(|symbol| {
        let count_in = |table: &[u16; SYMBOL_COUNT]| table.get(symbol).copied().unwrap_or(0);
        // No sum passes the number of literals.
        let count = count_in(first)
            .wrapping_add(count_in(second))
            .wrapping_add(count_in(third))
            .wrapping_add(count_in(fourth));
        u32::from(count)
    })
}

/// Byte counts kept in four tables in turn and summed at the end (Yann Collet, "Counting bytes
/// fast - little trick from FSE", fastcompression.blogspot.com, 2014: with one table, a run of
/// equal bytes makes each increment wait for the store of the one before).
struct ByteCounter {
    tables: [[u32; SYMBOL_COUNT]; HISTOGRAM_TABLES],
}

impl ByteCounter {
    fn new() -> ByteCounter {
        ByteCounter {
            tables: [[0; SYMBOL_COUNT]; HISTOGRAM_TABLES],
        }
    }

    /// Counts the bytes of `bytes`, four at a time in the four tables.
    fn add(&mut self, bytes: &[u8]) {
        let (quadruples, remainder) = bytes.as_chunks::<HISTOGRAM_TABLES>();
        for quadruple in quadruples {
            for (table, byte) in self.tables.iter_mut().zip(quadruple) {
                increment_count(table, *byte);
            }
        }
        let [first_table, ..] = &mut self.tables;
        for byte in remainder {
            increment_count(first_table, *byte);
        }
    }

    /// The count of each byte value over everything added.
    fn counts(&self) -> [u32; SYMBOL_COUNT] {
        let [first, second, third, fourth] = &self.tables;
        let mut counts = *first;
        for (index, count) in counts.iter_mut().enumerate() {
            for table in [second, third, fourth] {
                *count += table.get(index).copied().unwrap_or(0);
            }
        }
        counts
    }
}

#[inline]
fn increment_count<Count: AddAssign + From<bool>>(counts: &mut [Count; SYMBOL_COUNT], literal: u8) {
    if let Some(count) = counts.get_mut(usize::from(literal)) {
        *count += Count::from(true);
    }
}

/// Whether no prefix code can bring literals of that entropy under `largest_section` bytes: a prefix code
/// spends at least the entropy, `sum(count * log2(total / count))` bits (Shannon's source
/// coding theorem), whatever its tree, new or previous (the tree is then never built, and the
/// section is raw, as it would have been after building it).
fn is_entropy_past(entropy_units: u64, largest_section: usize) -> bool {
    let largest_units = bits_of_bytes(largest_section).saturating_mul(UNITS_PER_BIT);
    entropy_units > largest_units.saturating_add(SHANNON_BOUND_MARGIN_UNITS)
}

fn bits_of_bytes(bytes: usize) -> u64 {
    u64::try_from(bytes)
        .unwrap_or(u64::MAX)
        .saturating_mul(u64::from(u8::BITS))
}

/// [`is_entropy_past`] for `counts` of `total` literals.
#[cfg(test)]
fn shannon_bound_exceeds(
    counts: &[u32; SYMBOL_COUNT],
    total: usize,
    largest_section: usize,
) -> bool {
    let mut present = PresentSymbols::default();
    present.set_counts(counts);
    is_entropy_past(present.entropy_units(total), largest_section)
}

/// The literals of a block and what their Huffman section must beat.
struct HuffmanSection<'block> {
    literals: &'block [u8],
    previous_tree: Option<CodingTree<'block>>,
    largest_section: usize,
}

impl<'block> HuffmanSection<'block> {
    /// What to expect of trees for the literals, whose bytes are those `present`.
    fn promise_of(&self, entropy_units: u64, present: &PresentSymbols) -> TreePromise<'block> {
        let largest_bits = bits_of_bytes(self.largest_section);
        let new_bits = entropy_units / UNITS_PER_BIT + expected_description_bits(present);
        if let Some(previous) = self.previous_tree
            && let Some(previous_bits) = previous.tree.bits_of_present(present)
            && previous_bits <= new_bits
        {
            if previous_bits > largest_bits {
                return TreePromise::NonePays;
            }
            return TreePromise::PreviousIsCheapest(previous);
        }
        if new_bits > largest_bits {
            return TreePromise::NonePays;
        }
        TreePromise::ToBeMade
    }

    /// Appends the section coded so, if it is at most `largest_section` bytes; otherwise leaves
    /// `output` as it was.
    fn append_coded(
        &self,
        block_type: u8,
        description: &[u8],
        coding: CodingTree<'_>,
        output: &mut Vec<u8>,
    ) -> Option<()> {
        let section_start = output.len();
        append_huffman_section(block_type, description, coding, self.literals, output)?;
        if output.len() - section_start > self.largest_section {
            output.truncate(section_start);
            return None;
        }
        Some(())
    }
}

/// Appends the smaller of a section with a new tree and one with the previous tree
/// (when it codes every byte present), if it is at most `largest_section` bytes;
/// otherwise leaves `output` as it was. The bytes present are listed in the workspace.
fn append_with_cheapest_tree(
    section: &HuffmanSection<'_>,
    workspace: &mut LiteralsWorkspace,
    output: &mut Vec<u8>,
) -> Option<LiteralsChoice> {
    let LiteralsWorkspace {
        tree_workspace,
        trees,
        description,
    } = workspace;
    let TreeWorkspace {
        present,
        weights_table,
    } = &mut **tree_workspace.get_or_insert_default();
    let previous_tree = section.previous_tree;
    let blank = || HuffmanEncodeTable::EMPTY;
    let new_tree = trees.build(blank, |tree| tree.set_present(present));
    let has_description = new_tree.describe(weights_table, description);
    let new_estimate_bits = new_tree
        .bits_of_present(present)
        .filter(|_| has_description)
        .map(|bits| bits + bits_of_bytes(description.len()));
    let previous_estimate_bits =
        previous_tree.and_then(|previous| previous.tree.bits_of_present(present));
    // The streams are only written when the estimate (codes plus description, without
    // the few bytes of headers and end marks) can meet the size asked for.
    let best_estimate_bits = previous_estimate_bits
        .into_iter()
        .chain(new_estimate_bits)
        .min()?;
    if best_estimate_bits > bits_of_bytes(section.largest_section) {
        return None;
    }
    if previous_estimate_bits == Some(best_estimate_bits) {
        section.append_coded(TREELESS_LITERALS, &[], previous_tree?, output)?;
        return Some(LiteralsChoice::PreviousTree);
    }
    let coding = CodingTree::after(previous_tree, &new_tree);
    section.append_coded(COMPRESSED_LITERALS, description, coding, output)?;
    Some(LiteralsChoice::NewTree(new_tree))
}

/// What [`write_best_huffman_section`] codes.
#[cfg(test)]
struct Huffman<'block> {
    literals: &'block [u8],
    counts: &'block [u32; SYMBOL_COUNT],
    previous_tree: Option<CodingTree<'block>>,
    largest_section: usize,
}

/// [`append_with_cheapest_tree`] for literals just counted.
#[cfg(test)]
fn write_best_huffman_section(
    huffman: &Huffman<'_>,
    workspace: &mut LiteralsWorkspace,
    output: &mut Vec<u8>,
) -> Option<LiteralsChoice> {
    let tree_workspace = workspace.tree_workspace.get_or_insert_default();
    tree_workspace.present.set_counts(huffman.counts);
    let section = HuffmanSection {
        literals: huffman.literals,
        previous_tree: huffman.previous_tree,
        largest_section: huffman.largest_section,
    };
    append_with_cheapest_tree(&section, workspace, output)
}

/// Appends a Huffman literals section in place: its header (sized for a payload no
/// larger than the literals), the description, then the streams. `None`, with `output`
/// cut back, when the payload outgrew the literals: such a section never pays.
fn append_huffman_section(
    block_type: u8,
    description: &[u8],
    coding: CodingTree<'_>,
    literals: &[u8],
    output: &mut Vec<u8>,
) -> Option<()> {
    let CodingTree {
        tree,
        smallest_four_streams,
    } = coding;
    let is_four_streams =
        literals.len() >= smallest_four_streams.max(SMALLEST_FOUR_STREAM_LITERALS);
    let header_start = output.len();
    let header_bytes = compressed_header_bytes(is_four_streams, literals.len(), literals.len());
    output.resize(header_start + header_bytes, 0);
    output.extend_from_slice(description);
    if is_four_streams {
        append_four_streams(tree, literals, output);
    } else {
        tree.append_stream_of_a_block(literals, output);
    }
    let payload_bytes = output.len() - header_start - header_bytes;
    let sizes = SectionSizes {
        regenerated: literals.len(),
        compressed: payload_bytes,
    };
    let (header, written_header_bytes) = compressed_header(block_type, is_four_streams, sizes);
    let header_slot = output.get_mut(header_start..header_start + header_bytes);
    match (header_slot, header.get(..written_header_bytes)) {
        (Some(slot), Some(header_bytes_written)) if written_header_bytes == header_bytes => {
            slot.copy_from_slice(header_bytes_written);
            Some(())
        }
        _ => {
            output.truncate(header_start);
            None
        }
    }
}

/// Four streams of `(n + 3) / 4` literals (the last one the rest), behind a jump table of
/// the first three sizes, written in place.
fn append_four_streams(tree: &HuffmanEncodeTable, literals: &[u8], output: &mut Vec<u8>) {
    let segment_size = literals.len().div_ceil(STREAM_COUNT).max(1);
    let jump_table_start = output.len();
    output.resize(jump_table_start + JUMP_TABLE_BYTES, 0);
    let mut stream_sizes = [0_usize; STREAM_COUNT];
    let mut segments = literals.chunks(segment_size);
    for stream_size in &mut stream_sizes {
        let stream_start = output.len();
        // Fewer than four segments only for fewer literals than four streams need; the
        // caller sends at least `SMALLEST_FOUR_STREAM_LITERALS`, so this adds nothing then.
        tree.append_stream_of_a_block(segments.next().unwrap_or_default(), output);
        *stream_size = output.len() - stream_start;
    }
    let mut jump_table = [0_u8; JUMP_TABLE_BYTES];
    let (entries, _) = jump_table.as_chunks_mut::<2>();
    for (entry, stream_size) in entries.iter_mut().zip(stream_sizes) {
        let size = u16::try_from(stream_size).unwrap_or(u16::MAX);
        entry.copy_from_slice(&size.to_le_bytes());
    }
    if let Some(slot) = output.get_mut(jump_table_start..jump_table_start + JUMP_TABLE_BYTES) {
        slot.copy_from_slice(&jump_table);
    }
}

/// The header size of a compressed section: 3 bytes for one stream, then 3, 4 or 5 as
/// the larger of the two sizes needs 10, 14 or 18 bits.
fn compressed_header_bytes(
    is_four_streams: bool,
    regenerated_size: usize,
    compressed_size: usize,
) -> usize {
    let largest = regenerated_size.max(compressed_size);
    if !is_four_streams || largest < SHORT_SIZE_LIMIT {
        3
    } else if largest < MEDIUM_SIZE_LIMIT {
        4
    } else {
        5
    }
}

/// The two sizes a compressed literals header carries.
#[derive(Debug, Clone, Copy)]
struct SectionSizes {
    regenerated: usize,
    compressed: usize,
}

/// The header of a compressed section, and how many of its bytes are written.
fn compressed_header(
    block_type: u8,
    is_four_streams: bool,
    sizes: SectionSizes,
) -> ([u8; 8], usize) {
    let largest = sizes.regenerated.max(sizes.compressed);
    let (size_format, size_bits, header_bytes) = if !is_four_streams {
        (0_u64, 10, 3)
    } else if largest < SHORT_SIZE_LIMIT {
        (1, 10, 3)
    } else if largest < MEDIUM_SIZE_LIMIT {
        (2, 14, 4)
    } else {
        (3, 18, 5)
    };
    let value = u64::from(block_type)
        | (size_format << 2)
        | ((sizes.regenerated as u64) << 4)
        | ((sizes.compressed as u64) << (4 + size_bits));
    (value.to_le_bytes(), header_bytes)
}

fn uncompressed_header_bytes(regenerated_size: usize) -> usize {
    if regenerated_size < ONE_BYTE_SIZE_LIMIT {
        1
    } else if regenerated_size < TWO_BYTE_SIZE_LIMIT {
        2
    } else {
        3
    }
}

/// `Size_Format` 00 (5 bits in 1 byte), 01 (12 bits in 2) or 11 (20 bits in 3).
fn write_uncompressed_header(block_type: u8, regenerated_size: usize, output: &mut Vec<u8>) {
    let size = regenerated_size as u64;
    let (value, header_bytes) = match uncompressed_header_bytes(regenerated_size) {
        1 => (u64::from(block_type) | (size << 3), 1),
        2 => (u64::from(block_type) | (0b01 << 2) | (size << 4), 2),
        _ => (u64::from(block_type) | (0b11 << 2) | (size << 4), 3),
    };
    output.extend(value.to_le_bytes().into_iter().take(header_bytes));
}

/// The literals section: the four-table histogram, the Shannon bound that skips the tree, and
/// the section written in place.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod tests {
    use super::{
        COMPRESSED_LITERALS, Huffman, HuffmanEncodeTable, HuffmanGainThreshold, LiteralsChoice,
        LiteralsWorkspace, RAW_LITERALS, SYMBOL_COUNT, append_literals_section, count_bytes,
        shannon_bound_exceeds, uncompressed_header_bytes, write_best_huffman_section,
        write_literals_section,
    };
    use crate::literals::decode_literals_section;
    use crate::window::LARGEST_BLOCK_SIZE_BYTES;

    /// The threshold of the levels up to 15.
    const THRESHOLD: HuffmanGainThreshold = HuffmanGainThreshold { divisor: 64 };
    /// Section header's two low bits: the literals block type.
    const BLOCK_TYPE_MASK: u8 = 0b11;

    /// `SplitMix64`'s output function (Steele, Lea, Flood, OOPSLA 2014): well-mixed words.
    fn split_mix(index: u64) -> u64 {
        let mut mixed = index.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^ (mixed >> 31)
    }

    /// `length` bytes, each drawn from the low `bits` bits of a mixed word (8: random;
    /// fewer: skewed towards small values), every seventh one a zero.
    fn literals(length: usize, bits: u32, seed: u64) -> Vec<u8> {
        mixed_literals(length, bits, 7, seed)
    }

    /// `length` bytes from the low `bits` bits of mixed words, one in `zero_every` a zero
    /// (0: none), so that the entropy can sit just around the threshold.
    fn mixed_literals(length: usize, bits: u32, zero_every: usize, seed: u64) -> Vec<u8> {
        (0..length)
            .map(|index| {
                let word = split_mix(seed.wrapping_mul(1_000_003) + index as u64);
                if zero_every > 0 && index % zero_every == 0 {
                    0
                } else {
                    u8::try_from(word & ((1 << bits) - 1)).unwrap()
                }
            })
            .collect()
    }

    fn decoded(section: &[u8]) -> Vec<u8> {
        let block_maximum = usize::try_from(LARGEST_BLOCK_SIZE_BYTES).unwrap();
        let mut tree = None;
        let mut output = Vec::new();
        let used = decode_literals_section(section, block_maximum, &mut tree, &mut output).unwrap();
        assert_eq!(used, section.len());
        output
    }

    fn written(input: &[u8]) -> (Vec<u8>, LiteralsChoice) {
        let mut section = Vec::new();
        let choice = write_literals_section(input, None, THRESHOLD, &mut section);
        (section, choice)
    }

    #[test]
    fn passing_skewed_literals_take_a_huffman_section_that_decodes_back() {
        let input = literals(40_000, 4, 1);
        let (section, choice) = written(&input);
        assert_eq!(section[0] & BLOCK_TYPE_MASK, COMPRESSED_LITERALS);
        assert!(matches!(choice, LiteralsChoice::NewTree(_)));
        assert_eq!(decoded(&section), input);
    }

    #[test]
    fn breaking_near_random_literals_are_raw_without_any_tree() {
        let input = mixed_literals(40_000, 8, 0, 2);
        let counts = count_bytes(&input);
        let raw_size = uncompressed_header_bytes(input.len()) + input.len();
        let largest_section = raw_size - (raw_size / THRESHOLD.divisor + 1);
        assert!(shannon_bound_exceeds(&counts, input.len(), largest_section));
        let (section, choice) = written(&input);
        assert_eq!(section[0] & BLOCK_TYPE_MASK, RAW_LITERALS);
        assert!(matches!(choice, LiteralsChoice::Uncompressed));
        assert_eq!(section.len(), raw_size);
    }

    /// Wherever the bound rules a section out, building the tree and writing the
    /// streams would have refused it too: the bound changes no frame.
    #[test]
    fn neutral_the_bound_never_rules_out_a_section_the_tree_would_keep() {
        let mut ruled_out = 0;
        for seed in 0..60_u64 {
            for zero_every in [0, 20, 40, 80, 160] {
                let length = 2_000 + 997 * usize::try_from(seed).unwrap();
                let input = mixed_literals(length, 8, zero_every, seed);
                let counts = count_bytes(&input);
                let raw_size = uncompressed_header_bytes(input.len()) + input.len();
                let largest_section = raw_size - (raw_size / THRESHOLD.divisor + 1);
                if !shannon_bound_exceeds(&counts, input.len(), largest_section) {
                    continue;
                }
                ruled_out += 1;
                let huffman = Huffman {
                    literals: &input,
                    counts: &counts,
                    previous_tree: None,
                    largest_section,
                };
                let mut output = Vec::new();
                assert!(
                    write_best_huffman_section(
                        &huffman,
                        &mut LiteralsWorkspace::default(),
                        &mut output
                    )
                    .is_none()
                );
                assert_eq!(output.len(), 0);
            }
        }
        assert!(ruled_out > 100, "{ruled_out} cases ruled out");
    }

    #[test]
    fn inverse_every_section_decodes_back_to_its_literals() {
        for (length, bits) in [
            (1, 8),
            (31, 3),
            (300, 2),
            (1_023, 5),
            (1_024, 5),
            (16_383, 6),
            (16_384, 6),
            (100_000, 7),
            (131_072, 1),
        ] {
            let input = literals(length, bits, 3);
            let (section, _) = written(&input);
            assert_eq!(decoded(&section), input, "{length} literals of {bits} bits");
        }
    }

    /// A workspace kept from section to section writes what a new one does, whichever tree is held
    /// meanwhile.
    #[test]
    fn neutral_a_kept_workspace_writes_the_same_sections() {
        let mut workspace = LiteralsWorkspace::default();
        let mut held_trees = Vec::new();
        for (index, length) in [300, 2_000, 90, 7_000, 1_499, 1_500, 40_000]
            .into_iter()
            .enumerate()
        {
            let literals: Vec<u8> = (0..length)
                .map(|position| (split_mix(position) % (20 + 30 * index as u64)).to_le_bytes()[0])
                .collect();
            let (mut from_new, mut from_kept) = (Vec::new(), Vec::new());
            write_literals_section(&literals, None, THRESHOLD, &mut from_new);
            let choice =
                append_literals_section(&literals, None, THRESHOLD, &mut workspace, &mut from_kept);
            assert_eq!(from_new, from_kept, "{length} literals");
            if let LiteralsChoice::NewTree(tree) = choice
                && index % 2 == 0
            {
                held_trees.push((tree.clone(), HuffmanEncodeTable::clone(&tree)));
            }
        }
        for (held, as_it_was) in &held_trees {
            assert_eq!(**held, *as_it_was);
        }
    }

    #[test]
    fn derived_the_four_tables_count_every_byte_once() {
        for length in [0, 1, 2, 3, 4, 5, 7, 8, 9, 1_000, 4_099] {
            let input = literals(length, 8, 4);
            let mut expected = [0_u32; SYMBOL_COUNT];
            for byte in &input {
                expected[usize::from(*byte)] += 1;
            }
            assert_eq!(count_bytes(&input), expected, "{length} bytes");
        }
    }
}

/// Short sections and the tree the decoder has already.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod known_tree_tests {
    use super::{
        COMPRESSED_LITERALS, HuffmanEncodeTable, HuffmanGainThreshold, LiteralsChoice,
        LiteralsWorkspace, MOST_LITERALS_WITHOUT_A_TREE, RAW_LITERALS, SYMBOL_COUNT,
        TREELESS_LITERALS, append_literals_in_fewest_streams, append_literals_section,
        append_literals_with_known_tree, count_bytes,
    };
    use crate::huffman::{TreeSource, read_tree};
    use crate::literals::decode_literals_section;

    const THRESHOLD: HuffmanGainThreshold = HuffmanGainThreshold { divisor: 64 };
    const BLOCK_TYPE_MASK: u8 = 0b11;
    /// The sixteen letters `a` to `p` have codes of 4 bits.
    const LETTERS: u8 = 16;

    fn tree_of_letters() -> HuffmanEncodeTable {
        let mut lengths = [0; SYMBOL_COUNT];
        lengths[usize::from(b'a')..usize::from(b'a' + LETTERS)].fill(4);
        HuffmanEncodeTable::from_code_lengths(lengths).unwrap()
    }

    fn letters(count: usize) -> Vec<u8> {
        (0..count)
            .map(|index| b'a' + u8::try_from((index * 7) % usize::from(LETTERS)).unwrap())
            .collect()
    }

    fn section_of(literals: &[u8], tree: Option<&HuffmanEncodeTable>) -> (Vec<u8>, LiteralsChoice) {
        let mut section = Vec::new();
        let mut workspace = LiteralsWorkspace::default();
        let choice = append_literals_with_known_tree(
            literals,
            tree,
            THRESHOLD,
            &mut workspace,
            &mut section,
        );
        (section, choice)
    }

    #[test]
    fn passing_the_known_tree_codes_the_literals_it_can() {
        let tree = tree_of_letters();
        for count in [20, 64, 65, 300, 1_024] {
            let (section, choice) = section_of(&letters(count), Some(&tree));
            assert!(matches!(choice, LiteralsChoice::PreviousTree), "{count}");
            assert_eq!(section[0] & BLOCK_TYPE_MASK, TREELESS_LITERALS, "{count}");
            assert!(section.len() < count, "{count}");
        }
    }

    /// One literal has no code: so few are not worth a tree.
    #[test]
    fn breaking_few_literals_the_tree_cannot_code_are_raw() {
        let mut literals = letters(MOST_LITERALS_WITHOUT_A_TREE);
        literals[30] = b'?';
        let (section, choice) = section_of(&literals, Some(&tree_of_letters()));
        assert!(matches!(choice, LiteralsChoice::Uncompressed));
        assert_eq!(section[0] & BLOCK_TYPE_MASK, RAW_LITERALS);
        assert!(section.ends_with(&literals));
    }

    #[test]
    fn neutral_without_a_known_tree_the_section_is_the_usual_one() {
        for count in [0, 1, 40, 64, 300, 5_000] {
            let literals = letters(count);
            let mut usual = Vec::new();
            let mut workspace = LiteralsWorkspace::default();
            append_literals_section(&literals, None, THRESHOLD, &mut workspace, &mut usual);
            assert_eq!(section_of(&literals, None).0, usual, "{count}");
        }
    }

    /// One stream where its header can count the literals: four have a table of 6 bytes, and each of them
    /// ends on a byte of its own.
    #[test]
    fn derived_a_known_tree_may_code_short_literals_in_one_stream() {
        let tree = tree_of_letters();
        let description = tree.write_description().unwrap();
        let mut decode_table = Some(read_tree(&description, TreeSource::Frame).unwrap().0);
        let mut workspace = LiteralsWorkspace::default();
        for (count, bytes_saved) in [(255, 0), (256, 9), (300, 7), (1_023, 9), (1_024, 0)] {
            let literals = letters(count);
            let mut usual = Vec::new();
            let known = Some(&tree);
            append_literals_section(&literals, known, THRESHOLD, &mut workspace, &mut usual);
            let mut fewest = Vec::new();
            append_literals_in_fewest_streams(
                &literals,
                known,
                THRESHOLD,
                &mut workspace,
                &mut fewest,
            );
            assert_eq!(usual.len() - fewest.len(), bytes_saved, "{count}");
            let mut read_back = Vec::new();
            decode_literals_section(&fewest, 1 << 17, &mut decode_table, &mut read_back).unwrap();
            assert_eq!(read_back, literals, "{count}");
        }
    }

    /// So may the tree made for them, where the known one lacks a code.
    #[test]
    fn inverse_a_new_tree_after_a_known_one_codes_as_few_streams() {
        let tree = tree_of_letters();
        let mut workspace = LiteralsWorkspace::default();
        let mut literals = b"abc".repeat(200);
        literals[30] = b'?';
        let mut section_after = |known: Option<&HuffmanEncodeTable>| {
            let mut section = Vec::new();
            append_literals_in_fewest_streams(
                &literals,
                known,
                THRESHOLD,
                &mut workspace,
                &mut section,
            );
            section
        };
        let (one, four) = (section_after(Some(&tree)), section_after(None));
        assert_eq!(one[0] & BLOCK_TYPE_MASK, COMPRESSED_LITERALS);
        assert!(one.len() + 6 <= four.len(), "{} {}", one.len(), four.len());
        let mut read_back = Vec::new();
        decode_literals_section(&one, 1 << 17, &mut None, &mut read_back).unwrap();
        assert_eq!(read_back, literals);
    }

    /// What two ways of counting say of the same literals.
    #[test]
    fn inverse_the_bits_of_literals_are_those_of_their_counts() {
        let tree = tree_of_letters();
        let literals = letters(777);
        assert_eq!(tree.bits_of(&literals), Some(4 * 777));
        assert_eq!(tree.encoded_bits(&count_bytes(&literals)), 4 * 777);
        assert_eq!(tree.bits_of(b"abcz"), None);
        assert_eq!(tree.bits_of(b""), Some(0));
    }

    /// More literals are worth a tree of their own when the known one lacks a code.
    #[test]
    fn derived_more_literals_get_a_tree_of_their_own() {
        let mut literals = b"abc".repeat(200);
        literals[30] = b'?';
        let (section, choice) = section_of(&literals, Some(&tree_of_letters()));
        assert!(matches!(choice, LiteralsChoice::NewTree(_)));
        assert_eq!(section[0] & BLOCK_TYPE_MASK, COMPRESSED_LITERALS);
        let mut read_back = Vec::new();
        decode_literals_section(&section, 1 << 17, &mut None, &mut read_back).unwrap();
        assert_eq!(read_back, literals);
    }
}

/// The sampled pre-check of large literal sections.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod sampling_tests {
    use super::{
        COMPRESSED_LITERALS, HuffmanGainThreshold, LiteralsChoice, RAW_LITERALS,
        SMALLEST_SAMPLED_SECTION, count_bytes, looks_incompressible, shannon_bound_exceeds,
        uncompressed_header_bytes, write_literals_section,
    };
    use crate::literals::decode_literals_section;
    use crate::window::LARGEST_BLOCK_SIZE_BYTES;

    const THRESHOLD: HuffmanGainThreshold = HuffmanGainThreshold { divisor: 64 };
    const BLOCK_TYPE_MASK: u8 = 0b11;

    fn split_mix(index: u64) -> u64 {
        let mut mixed = index.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^ (mixed >> 31)
    }

    fn random(length: usize, seed: u64) -> Vec<u8> {
        (0..length)
            .map(|index| split_mix(seed * 1_000_003 + index as u64).to_le_bytes()[0])
            .collect()
    }

    /// Random bytes with one byte in `zero_every` a zero (0: none).
    fn mixed(length: usize, zero_every: usize, seed: u64) -> Vec<u8> {
        let mut bytes = random(length, seed);
        if zero_every > 0 {
            for byte in bytes.iter_mut().step_by(zero_every) {
                *byte = 0;
            }
        }
        bytes
    }

    fn written(literals: &[u8]) -> (Vec<u8>, LiteralsChoice) {
        let mut section = Vec::new();
        let choice = write_literals_section(literals, None, THRESHOLD, &mut section);
        (section, choice)
    }

    #[test]
    fn passing_large_random_literals_are_ruled_out_by_their_sample() {
        let literals = random(100_000, 1);
        assert!(looks_incompressible(&literals, THRESHOLD));
        let (section, choice) = written(&literals);
        assert_eq!(section[0] & BLOCK_TYPE_MASK, RAW_LITERALS);
        assert!(matches!(choice, LiteralsChoice::Uncompressed));
    }

    #[test]
    fn breaking_a_section_below_the_sampling_size_is_never_sampled() {
        let literals = random(SMALLEST_SAMPLED_SECTION - 1, 2);
        assert!(!looks_incompressible(&literals, THRESHOLD));
    }

    /// Random ends around a compressible middle: a sample from the two ends alone would
    /// rule the section out; one spread over it does not, and the Huffman section stays.
    #[test]
    fn neutral_a_compressible_middle_between_random_ends_is_kept() {
        let mut literals = random(16_384, 3);
        literals.extend((0..80_000_u32).map(|index| b'a' + u8::try_from(index % 7).unwrap()));
        literals.extend(random(16_384, 4));
        assert!(!looks_incompressible(&literals, THRESHOLD));
        let (section, _) = written(&literals);
        assert_eq!(section[0] & BLOCK_TYPE_MASK, COMPRESSED_LITERALS);
    }

    #[test]
    fn inverse_sections_ruled_out_by_their_sample_decode_back() {
        for seed in 0..5 {
            let literals = random(40_000 + 9_000 * usize::try_from(seed).unwrap(), seed);
            let (section, _) = written(&literals);
            let mut tree = None;
            let mut decoded = Vec::new();
            let block_maximum = usize::try_from(LARGEST_BLOCK_SIZE_BYTES).unwrap();
            decode_literals_section(&section, block_maximum, &mut tree, &mut decoded).unwrap();
            assert_eq!(decoded, literals);
        }
    }

    /// Wherever the sample rules a section out, the exact bound over all its bytes does
    /// too, on sections around the threshold: the heuristic never writes raw what
    /// Huffman would have saved.
    #[test]
    fn derived_the_sample_never_rules_out_what_the_whole_bound_keeps() {
        let mut ruled_out = 0;
        for seed in 0..40_u64 {
            for zero_every in [0, 20, 40, 60, 80, 160] {
                let literals = mixed(
                    33_000 + 1_500 * usize::try_from(seed).unwrap(),
                    zero_every,
                    seed,
                );
                if !looks_incompressible(&literals, THRESHOLD) {
                    continue;
                }
                ruled_out += 1;
                let raw_size = uncompressed_header_bytes(literals.len()) + literals.len();
                let largest_section = raw_size - (raw_size / 64 + 1);
                let counts = count_bytes(&literals);
                assert!(
                    shannon_bound_exceeds(&counts, literals.len(), largest_section),
                    "{seed} {zero_every}"
                );
            }
        }
        assert!(ruled_out > 60, "{ruled_out} sections ruled out");
    }
}

/// The raw sections of the levels whose literals are always raw.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod raw_only_tests {
    use super::{
        HuffmanGainThreshold, LiteralsChoice, RAW_LITERALS, raw_literals_section_bytes,
        write_literals_section, write_raw_literals_section,
    };
    use crate::literals::decode_literals_section;
    use crate::window::LARGEST_BLOCK_SIZE_BYTES;

    const THRESHOLD: HuffmanGainThreshold = HuffmanGainThreshold { divisor: 64 };
    const BLOCK_TYPE_MASK: u8 = 0b11;
    const COMPRESSED_LITERALS_TYPE: u8 = 2;
    /// Counts on each side of the raw header's size limits: 1 byte under 32 literals,
    /// 2 under 4 096, 3 above (RFC 8878, 3.1.1.3.1.1).
    fn counts() -> [usize; 8] {
        [0, 1, 31, 32, 4_095, 4_096, 70_000, largest_block_bytes()]
    }

    fn largest_block_bytes() -> usize {
        usize::try_from(LARGEST_BLOCK_SIZE_BYTES).unwrap()
    }

    /// Literals of eight byte values, which Huffman codes in 3 bits each.
    fn skewed(count: usize) -> Vec<u8> {
        (0..count)
            .map(|index| b"abcdefgh"[(index * 7 + index / 5) % 8])
            .collect()
    }

    fn random_bytes(count: usize) -> Vec<u8> {
        let mut state: u64 = 0x2545_F491_4F6C_DD1D;
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state.to_le_bytes()[0]
            })
            .collect()
    }

    #[test]
    fn passing_a_raw_section_holds_its_literals_after_the_header() {
        let literals = skewed(5_000);
        let mut section = Vec::new();
        let choice = write_raw_literals_section(&literals, &mut section);
        assert!(matches!(choice, LiteralsChoice::Uncompressed));
        assert_eq!(section[0] & BLOCK_TYPE_MASK, RAW_LITERALS);
        assert_eq!(&section[section.len() - literals.len()..], &literals[..]);
    }

    /// Literals Huffman would code are still written raw, and the previous tree stays.
    #[test]
    fn breaking_huffman_is_never_tried_on_a_raw_only_section() {
        let literals = skewed(20_000);
        let mut huffman_section = Vec::new();
        write_literals_section(&literals, None, THRESHOLD, &mut huffman_section);
        assert_eq!(
            huffman_section[0] & BLOCK_TYPE_MASK,
            COMPRESSED_LITERALS_TYPE
        );
        let mut raw_section = Vec::new();
        let choice = write_raw_literals_section(&literals, &mut raw_section);
        assert!(matches!(choice, LiteralsChoice::Uncompressed));
        assert_eq!(raw_section[0] & BLOCK_TYPE_MASK, RAW_LITERALS);
        assert_eq!(
            raw_section.len(),
            raw_literals_section_bytes(literals.len())
        );
    }

    /// Incompressible literals: the raw-only section is the one the Huffman levels write.
    #[test]
    fn neutral_a_raw_only_section_is_the_huffman_levels_raw_section() {
        for count in counts() {
            let literals = random_bytes(count);
            let mut huffman_levels = Vec::new();
            write_literals_section(&literals, None, THRESHOLD, &mut huffman_levels);
            let mut raw_only = Vec::new();
            write_raw_literals_section(&literals, &mut raw_only);
            assert_eq!(raw_only, huffman_levels, "{count} literals");
        }
    }

    #[test]
    fn inverse_a_raw_section_reads_back_at_every_header_size() {
        for count in counts() {
            let literals = skewed(count);
            let mut section = Vec::new();
            write_raw_literals_section(&literals, &mut section);
            let mut read = Vec::new();
            let used =
                decode_literals_section(&section, largest_block_bytes(), &mut None, &mut read)
                    .unwrap();
            assert_eq!(used, section.len(), "{count} literals");
            assert_eq!(read, literals, "{count} literals");
        }
    }

    /// The size the raw-block exit reckons is the size written.
    #[test]
    fn derived_the_reckoned_raw_section_size_is_the_written_size() {
        for count in counts() {
            let mut section = Vec::new();
            write_raw_literals_section(&skewed(count), &mut section);
            assert_eq!(raw_literals_section_bytes(count), section.len(), "{count}");
        }
    }
}

/// Byte counts kept across several additions (the sample's runs counted in one set of tables).
#[cfg(test)]
#[allow(
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod byte_counter_tests {
    use super::{ByteCounter, SAMPLE_RUN_BYTES, SAMPLE_STRIDE_BYTES, SYMBOL_COUNT, count_bytes};

    /// Bytes of a xorshift generator, skewed to the low values.
    fn skewed(length: usize, seed: u64) -> Vec<u8> {
        let mut state = seed | 1;
        (0..length)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state.to_le_bytes()[0] % 37
            })
            .collect()
    }

    /// Counts by the plainest rule: one increment per byte.
    fn counted_one_by_one(bytes: &[u8]) -> [u32; SYMBOL_COUNT] {
        let mut counts = [0_u32; SYMBOL_COUNT];
        for byte in bytes {
            counts[usize::from(*byte)] += 1;
        }
        counts
    }

    #[test]
    fn passing_runs_added_one_after_another_count_as_their_whole() {
        let bytes = skewed(10_000, 3);
        let mut counter = ByteCounter::new();
        for run in bytes.chunks(997) {
            counter.add(run);
        }
        assert_eq!(counter.counts(), counted_one_by_one(&bytes));
    }

    /// Runs of one to three bytes fill no group of four: each still counts.
    #[test]
    fn breaking_runs_shorter_than_a_group_are_still_counted() {
        let bytes = skewed(3_000, 4);
        for run_bytes in 1..=3 {
            let mut counter = ByteCounter::new();
            for run in bytes.chunks(run_bytes) {
                counter.add(run);
            }
            assert_eq!(counter.counts(), counted_one_by_one(&bytes), "{run_bytes}");
        }
    }

    #[test]
    fn neutral_an_empty_run_changes_no_count() {
        let bytes = skewed(1_000, 5);
        let mut counter = ByteCounter::new();
        counter.add(&bytes);
        let before = counter.counts();
        counter.add(&[]);
        assert_eq!(counter.counts(), before);
    }

    /// The counts sum back to the bytes added.
    #[test]
    fn inverse_the_counts_sum_to_the_bytes_added() {
        let bytes = skewed(4_099, 6);
        let mut counter = ByteCounter::new();
        counter.add(&bytes[..1_001]);
        counter.add(&bytes[1_001..]);
        let total: u32 = counter.counts().iter().sum();
        assert_eq!(total as usize, bytes.len());
    }

    /// The sample's counts are those of its runs put end to end, as before the runs
    /// shared their tables.
    #[test]
    fn derived_the_samples_counts_are_those_of_its_runs_end_to_end() {
        let literals = skewed(100_000, 7);
        let mut counter = ByteCounter::new();
        let mut runs_end_to_end = Vec::new();
        for stride in literals.chunks(SAMPLE_STRIDE_BYTES) {
            let run = stride.get(..SAMPLE_RUN_BYTES).unwrap_or(stride);
            counter.add(run);
            runs_end_to_end.extend_from_slice(run);
        }
        assert_eq!(counter.counts(), count_bytes(&runs_end_to_end));
    }
}

/// Trees made where a guess promises that they pay, against those made and weighed every time.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod promising_tree_tests {
    use super::{
        COMPRESSED_LITERALS, HuffmanEncodeTable, HuffmanGainThreshold, LiteralsChoice,
        LiteralsWorkspace, MOST_COUNTED_ON_16_BITS, MOST_LITERALS_GUESSED, RAW_LITERALS,
        SYMBOL_COUNT, TREELESS_LITERALS, append_literals_section, append_literals_where_promising,
        count_bytes,
    };
    use crate::huffman::{HuffmanDecodeTable, TreeSource, read_tree};
    use crate::literals::decode_literals_section;

    const THRESHOLD: HuffmanGainThreshold = HuffmanGainThreshold { divisor: 64 };
    const BLOCK_TYPE_MASK: u8 = 0b11;

    /// Bytes of a xorshift generator among `alphabet` values, the low ones more often the larger
    /// `skew` is.
    fn drawn(length: usize, alphabet: u64, skew: u32, seed: u64) -> Vec<u8> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) % alphabet
        };
        (0..length)
            .map(|_| {
                let lowest = (0..skew).map(|_| next()).min().unwrap();
                u8::try_from(lowest).unwrap()
            })
            .collect()
    }

    /// Sections from those that hardly shrink to those that shrink much.
    fn sections(lengths: &[usize]) -> Vec<Vec<u8>> {
        let mut sections = Vec::new();
        for (index, length) in lengths.iter().enumerate() {
            for alphabet in [3, 20, 60, 130, 256] {
                for skew in 1..=4 {
                    let seed = (index as u64 + 1) * 1_000 + alphabet + u64::from(skew);
                    sections.push(drawn(*length, alphabet, skew, seed));
                }
            }
        }
        sections
    }

    fn where_promising(
        literals: &[u8],
        previous: Option<&HuffmanEncodeTable>,
    ) -> (Vec<u8>, LiteralsChoice) {
        let mut section = Vec::new();
        let mut workspace = LiteralsWorkspace::default();
        let choice = append_literals_where_promising(
            literals,
            previous,
            THRESHOLD,
            &mut workspace,
            &mut section,
        );
        (section, choice)
    }

    fn always(literals: &[u8], previous: Option<&HuffmanEncodeTable>) -> Vec<u8> {
        let mut section = Vec::new();
        let mut workspace = LiteralsWorkspace::default();
        append_literals_section(literals, previous, THRESHOLD, &mut workspace, &mut section);
        section
    }

    fn decoded(section: &[u8], mut tree: Option<HuffmanDecodeTable>) -> Vec<u8> {
        let mut output = Vec::new();
        let used = decode_literals_section(section, 1 << 17, &mut tree, &mut output).unwrap();
        assert_eq!(used, section.len());
        output
    }

    /// The tree that `description` gives the decoder too.
    fn both_sides_of(table: &HuffmanEncodeTable) -> HuffmanDecodeTable {
        let description = table.write_description().unwrap();
        read_tree(&description, TreeSource::Frame).unwrap().0
    }

    #[test]
    fn passing_literals_that_shrink_have_the_section_of_every_tree() {
        for literals in [
            drawn(300, 12, 3, 1),
            drawn(1_000, 40, 4, 2),
            drawn(4_000, 60, 3, 3),
        ] {
            let (section, choice) = where_promising(&literals, None);
            assert!(matches!(choice, LiteralsChoice::NewTree(_)));
            assert_eq!(section[0] & BLOCK_TYPE_MASK, COMPRESSED_LITERALS);
            assert_eq!(section, always(&literals, None));
        }
    }

    /// The codes alone would make these small enough, but not with what describes them: they are raw, and
    /// no tree was made to know it.
    #[test]
    fn breaking_a_tree_that_its_description_outweighs_is_not_made() {
        let literals = drawn(200, 160, 1, 4);
        let mut section = Vec::new();
        let mut workspace = LiteralsWorkspace::default();
        let choice = append_literals_where_promising(
            &literals,
            None,
            THRESHOLD,
            &mut workspace,
            &mut section,
        );
        assert!(matches!(choice, LiteralsChoice::Uncompressed));
        assert_eq!(section[0] & BLOCK_TYPE_MASK, RAW_LITERALS);
        assert_eq!(workspace.description, []);
        append_literals_section(&literals, None, THRESHOLD, &mut workspace, &mut section);
        assert_ne!(workspace.description, []);
    }

    /// The previous tree codes them in less than a new one and its description: it does, and no other is
    /// made. A byte it cannot code takes a new tree.
    #[test]
    fn passing_a_previous_tree_that_costs_less_is_taken() {
        let literals = drawn(400, 30, 2, 5);
        let previous = HuffmanEncodeTable::from_counts(&count_bytes(&drawn(4_000, 30, 2, 6)));
        let (section, choice) = where_promising(&literals, Some(&previous));
        assert!(matches!(choice, LiteralsChoice::PreviousTree));
        assert_eq!(section[0] & BLOCK_TYPE_MASK, TREELESS_LITERALS);
        assert_eq!(decoded(&section, Some(both_sides_of(&previous))), literals);

        let with_another_byte = [&literals[..], &[200]].concat();
        let (_, other_choice) = where_promising(&with_another_byte, Some(&previous));
        assert!(matches!(other_choice, LiteralsChoice::NewTree(_)));
    }

    /// Codes of one length for all, where most literals are a few bytes: a new tree costs less, its
    /// description too, and the previous one is left.
    #[test]
    fn breaking_a_previous_tree_that_costs_more_is_left() {
        let literals = drawn(3_000, 32, 4, 7);
        let mut counts = [0; SYMBOL_COUNT];
        counts[..32].fill(5);
        let previous = HuffmanEncodeTable::from_counts(&counts);
        let (section, choice) = where_promising(&literals, Some(&previous));
        assert!(matches!(choice, LiteralsChoice::NewTree(_)));
        assert_eq!(section, always(&literals, Some(&previous)));
        assert_eq!(decoded(&section, Some(both_sides_of(&previous))), literals);
    }

    /// Random bytes, one in so many a zero: from those that no tree makes smaller to those that one does, a
    /// step of a few bytes at a time.
    fn around_the_threshold(length: usize) -> Vec<Vec<u8>> {
        (10..80)
            .map(|zero_every| {
                let mut literals = drawn(length, 256, 1, 90);
                literals
                    .iter_mut()
                    .step_by(zero_every)
                    .for_each(|literal| *literal = 0);
                literals
            })
            .collect()
    }

    /// Where a guess would sometimes be wrong, as it is for fewer literals.
    #[test]
    fn neutral_past_the_guessed_length_every_tree_is_weighed() {
        let mut all = sections(&[MOST_LITERALS_GUESSED + 1, 9_000]);
        for length in MOST_LITERALS_GUESSED + 1..MOST_LITERALS_GUESSED + 9 {
            all.extend(around_the_threshold(length));
        }
        for literals in all {
            assert_eq!(where_promising(&literals, None).0, always(&literals, None));
        }
        let mut wrong_guesses = 0;
        for length in MOST_LITERALS_GUESSED - 8..=MOST_LITERALS_GUESSED {
            for literals in around_the_threshold(length) {
                let guessed = where_promising(&literals, None).0;
                wrong_guesses += usize::from(guessed != always(&literals, None));
            }
        }
        assert!(wrong_guesses > 0);
    }

    #[test]
    fn inverse_every_section_is_read_back() {
        for literals in sections(&[1, 2, 40, 70, 300, 1_000, 4_096]) {
            let (section, _) = where_promising(&literals, None);
            assert_eq!(decoded(&section, None), literals);
        }
    }

    /// The guess is wrong now and then, never by much: all the sections together are less than a
    /// hundredth larger, and none by more than 40 bytes.
    #[test]
    fn derived_the_guess_costs_few_bytes() {
        let mut totals = (0, 0);
        for literals in sections(&[100, 200, 300, 500, 1_000, 2_000, 4_000]) {
            let guessed = where_promising(&literals, None).0.len();
            let weighed = always(&literals, None).len();
            assert!(
                (weighed..=weighed + 40).contains(&guessed),
                "{guessed} {weighed}"
            );
            totals = (totals.0 + guessed, totals.1 + weighed);
        }
        assert!(totals.0 * 100 <= totals.1 * 101, "{totals:?}");
    }

    /// One byte value alone, up to the last count that 16 bits hold and past it.
    #[test]
    fn derived_no_count_overflows_its_sixteen_bits() {
        for length in [
            MOST_COUNTED_ON_16_BITS,
            MOST_COUNTED_ON_16_BITS + 1,
            1 << 17,
        ] {
            let mut expected = [0_u32; SYMBOL_COUNT];
            expected[7] = u32::try_from(length).unwrap();
            assert_eq!(count_bytes(&vec![7; length]), expected);
        }
    }
}
