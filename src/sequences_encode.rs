// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Writing the sequences section of a compressed block (RFC 8878, 3.1.1.3.2): codes and
//! extra bits, a table mode per symbol type chosen by cost, and the interleaved FSE
//! bitstream written backward so that the decoder reads it forward.
//!
//! The codes are found and counted in one pass into buffers kept from block to block, a written
//! table's price comes from its distribution (the table itself is built only when it wins), and
//! the bitstream is appended to the block in place. An extra-bits field is the value itself,
//! masked: every baseline that has extra bits is a multiple of their range (match lengths
//! counted from 3), the property the C library's encoder relies on too (its match lengths are
//! stored minus 3, `zstd@5a241e6 doc/zstd_compression_format.md`, baselines l. 717-772).

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::bit_writer::{BITS_PER_FLUSHED_GROUP, BitRun, BitSink, BitWriter, SliceBitWriter};
use crate::bits::on_32_bits;
use crate::cost::{COST_UNITS_PER_BIT, cost_of_frequency, entropy_term};
use crate::fse::{
    FseAlphabet, NormalizedDistribution, PREDEFINED_LITERALS_LENGTHS,
    PREDEFINED_LITERALS_LENGTHS_ACCURACY_LOG, PREDEFINED_MATCH_LENGTHS,
    PREDEFINED_MATCH_LENGTHS_ACCURACY_LOG, PREDEFINED_OFFSETS, PREDEFINED_OFFSETS_ACCURACY_LOG,
};
use crate::fse_encode::{
    FseEncodeTable, FseState, append_distribution, cost_of_states, normalize_counts_into,
};
use crate::kept_memory::KeptMemory;
use crate::sequences::{LITERALS_LENGTH_CODES, MATCH_LENGTH_CODES};
use crate::shared::Arc;

const ONE_BYTE_COUNT_LIMIT: usize = 128;
const TWO_BYTE_COUNT_LIMIT: usize = 0x7F00;
const TWO_BYTE_COUNT_HIGH_OFFSET: usize = 0x80;
const THREE_BYTE_COUNT_MARKER: u8 = 0xFF;
/// Decoders up to zstd 1.3.4 refused a block whose last FSE-compressed table started
/// fewer than 4 bytes before the block's end (`doc/decompressor_errata.md`, "Tiny FSE
/// Table & Block"); such a block is written without compressed tables.
const SMALLEST_DISTANCE_FROM_LAST_TABLE_TO_END: usize = 4;
/// Codes of each symbol type: literals lengths 0 to 35, offsets 0 to 31, match lengths
/// 0 to 52.
const LITERALS_LENGTH_CODE_COUNT: usize = 36;
const OFFSET_CODE_COUNT: usize = 32;
const MATCH_LENGTH_CODE_COUNT: usize = 53;
/// A sequence takes about 4 bytes of bitstream on Bitcoin blocks: the growing writer's first
/// reserve.
const BITSTREAM_BYTES_PER_SEQUENCE: usize = 4;
/// A sequence takes at most 90 bits: three transitions of at most 9 bits (the largest
/// accuracy), literals and match length extra bits of at most 16 each, offset extra
/// bits of at most 31 (RFC 8878, 3.1.1.3.2.1).
const LARGEST_SEQUENCE_BYTES: usize = 12;
/// After the sequences: the three initial states (27 bits) and the end mark, at most 4
/// bytes, then the 8 bytes a flush stores.
const BITSTREAM_TAIL_BYTES: usize = 4 + 8;

/// One sequence as the encoder emits it: `offset_value` already uses the repeat codes
/// (1 to 3) or is the offset plus 3 (RFC 8878, 3.1.1.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct EncodedSequence {
    pub(crate) literals_length: u32,
    pub(crate) match_length: u32,
    pub(crate) offset_value: u32,
}

/// A symbol code with its extra bits.
#[cfg(test)]
#[derive(Debug, Clone, Copy, Default)]
struct CodedValue {
    code: u8,
    extra_bits: u8,
    extra_value: u32,
}

/// What the bitstream says of one sequence: its three codes, and their extra bits put together, the
/// literals length's first, then the match length's and the offset's: at most 63 of them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct SequenceCodes {
    extra_bits: u64,
    extra_bit_count: u8,
    literals_length: u8,
    match_length: u8,
    offset: u8,
}

/// How many sequences use each code, by symbol type.
pub(crate) struct CodeCounts {
    literals_lengths: [u32; LITERALS_LENGTH_CODE_COUNT],
    offsets: [u32; OFFSET_CODE_COUNT],
    match_lengths: [u32; MATCH_LENGTH_CODE_COUNT],
}

/// Buffers kept from block to block (and from frame to frame by a compressor): the
/// codes of the block's sequences, and those of each symbol type's written table.
#[derive(Debug, Default)]
pub(crate) struct SequencesWorkspace {
    codes: Vec<SequenceCodes>,
    literals_lengths: TableWorkspace,
    offsets: TableWorkspace,
    match_lengths: TableWorkspace,
    /// Where the bitstream is written, as long as the longest so far may be: the block then takes
    /// its bytes, and nothing is emptied for it.
    bitstream: Vec<u8>,
}

/// What a written table is built in.
#[derive(Debug, Default)]
struct TableWorkspace {
    /// The table's description, while it is priced.
    description: Vec<u8>,
    /// Apart, as the buffers of a block change hands with every frame.
    distribution: Option<Box<NormalizedDistribution>>,
    tables: KeptMemory<FseEncodeTable>,
}

/// A table a later block can repeat.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum StoredTable {
    /// One symbol, no bit (`RLE_Mode`).
    SingleSymbol(u8),
    /// The predefined table of the symbol type, built once (see [`predefined_encode_table`]).
    Predefined(&'static FseEncodeTable),
    /// A table written in a block (`FSE_Compressed_Mode`), shared: from its choice to the block
    /// that repeats it a table changes hands five times, and its 1.5 KiB were copied at each.
    Fse(Arc<FseEncodeTable>),
}

impl StoredTable {
    fn cost_of(&self, counts: &[u32]) -> Option<u64> {
        match self {
            StoredTable::SingleSymbol(symbol) => {
                let is_only_symbol = counts
                    .iter()
                    .enumerate()
                    .all(|(index, count)| *count == 0 || index == usize::from(*symbol));
                is_only_symbol.then_some(0)
            }
            StoredTable::Predefined(table) => fse_cost(table, counts),
            StoredTable::Fse(table) => fse_cost(table, counts),
        }
    }

    /// The states of each symbol, if there is more than one symbol.
    pub(crate) fn state_counts(&self) -> Option<impl Iterator<Item = u16>> {
        self.fse_table().map(FseEncodeTable::state_counts)
    }

    /// The FSE table, if the symbol type has one (not a single symbol).
    fn fse_table(&self) -> Option<&FseEncodeTable> {
        match self {
            StoredTable::Predefined(table) => Some(table),
            StoredTable::Fse(table) => Some(table),
            StoredTable::SingleSymbol(_) => None,
        }
    }
}

/// The encoding table of a symbol type's predefined distribution (RFC 8878, 3.1.1.3.2.2), a constant:
/// it prices every block, and never changes. The weights
/// alphabets have no predefined table: they are never asked for here, and share the literals
/// lengths table as `fse::predefined_distribution` does.
pub(crate) fn predefined_encode_table(alphabet: FseAlphabet) -> &'static FseEncodeTable {
    static LITERALS_LENGTHS: FseEncodeTable = FseEncodeTable::of_predefined(
        PREDEFINED_LITERALS_LENGTHS_ACCURACY_LOG,
        &PREDEFINED_LITERALS_LENGTHS,
    );
    static OFFSETS: FseEncodeTable =
        FseEncodeTable::of_predefined(PREDEFINED_OFFSETS_ACCURACY_LOG, &PREDEFINED_OFFSETS);
    static MATCH_LENGTHS: FseEncodeTable = FseEncodeTable::of_predefined(
        PREDEFINED_MATCH_LENGTHS_ACCURACY_LOG,
        &PREDEFINED_MATCH_LENGTHS,
    );
    match alphabet {
        FseAlphabet::Offsets => &OFFSETS,
        FseAlphabet::MatchLengths => &MATCH_LENGTHS,
        FseAlphabet::LiteralsLengths
        | FseAlphabet::HuffmanWeights
        | FseAlphabet::DictionaryHuffmanWeights => &LITERALS_LENGTHS,
    }
}

/// What each code costs in a predefined table, in [`COST_UNITS_PER_BIT`]: it prices every block.
struct PredefinedCosts([u32; CODE_SLOTS]);

/// The cost of a code the table does not have.
const NO_CODE: u32 = u32::MAX;

impl PredefinedCosts {
    #[expect(
        clippy::indexing_slicing,
        reason = "the compiler refuses an index past the table"
    )]
    const fn of_table(accuracy_log: u8, probabilities: &[i16]) -> PredefinedCosts {
        let state_count = (1_u32 << accuracy_log) as f64;
        let mut costs = [NO_CODE; CODE_SLOTS];
        let mut code = 0;
        while code < probabilities.len() {
            let states_of_code = probabilities[code].unsigned_abs();
            if states_of_code > 0 {
                costs[code] = cost_of_frequency(states_of_code as f64, state_count);
            }
            code += 1;
        }
        PredefinedCosts(costs)
    }

    fn of_alphabet(alphabet: FseAlphabet) -> &'static PredefinedCosts {
        static LITERALS_LENGTHS: PredefinedCosts = PredefinedCosts::of_table(
            PREDEFINED_LITERALS_LENGTHS_ACCURACY_LOG,
            &PREDEFINED_LITERALS_LENGTHS,
        );
        static OFFSETS: PredefinedCosts =
            PredefinedCosts::of_table(PREDEFINED_OFFSETS_ACCURACY_LOG, &PREDEFINED_OFFSETS);
        static MATCH_LENGTHS: PredefinedCosts = PredefinedCosts::of_table(
            PREDEFINED_MATCH_LENGTHS_ACCURACY_LOG,
            &PREDEFINED_MATCH_LENGTHS,
        );
        match alphabet {
            FseAlphabet::Offsets => &OFFSETS,
            FseAlphabet::MatchLengths => &MATCH_LENGTHS,
            FseAlphabet::LiteralsLengths
            | FseAlphabet::HuffmanWeights
            | FseAlphabet::DictionaryHuffmanWeights => &LITERALS_LENGTHS,
        }
    }

    /// The price of `counts`, one for each code; none when the table lacks one of them.
    fn cost_of(&self, counts: &[u32]) -> Option<u64> {
        let PredefinedCosts(costs) = self;
        let mut total = 0;
        let mut lacks_one = false;
        for (count, cost) in counts.iter().zip(costs) {
            lacks_one |= *count > 0 && *cost == NO_CODE;
            total += u64::from(*count) * u64::from(*cost);
        }
        (!lacks_one).then_some(total)
    }
}

/// The tables of the last block with sequences, by symbol type.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct SequenceTablesState {
    pub(crate) literals_lengths: Option<StoredTable>,
    pub(crate) offsets: Option<StoredTable>,
    pub(crate) match_lengths: Option<StoredTable>,
}

impl SequenceTablesState {
    fn predefined() -> SequenceTablesState {
        let table_of = |alphabet| Some(StoredTable::Predefined(predefined_encode_table(alphabet)));
        SequenceTablesState {
            literals_lengths: table_of(FseAlphabet::LiteralsLengths),
            offsets: table_of(FseAlphabet::Offsets),
            match_lengths: table_of(FseAlphabet::MatchLengths),
        }
    }

    /// Whether no block has left tables.
    fn is_empty(&self) -> bool {
        let tables = [&self.literals_lengths, &self.offsets, &self.match_lengths];
        tables.iter().all(|table| table.is_none())
    }

    /// Whether the three tables can code sequences of these codes.
    fn has_every_code_of(&self, codes: &[SequenceCodes]) -> bool {
        let tables = [&self.literals_lengths, &self.offsets, &self.match_lengths];
        let [Some(literals_lengths), Some(offsets), Some(match_lengths)] =
            tables.map(|stored| stored.as_ref().and_then(StoredTable::fse_table))
        else {
            return false;
        };
        codes.iter().all(|codes| {
            literals_lengths.has_symbol(codes.literals_length)
                && offsets.has_symbol(codes.offset)
                && match_lengths.has_symbol(codes.match_length)
        })
    }
}

/// Sequences too few to count their codes: a table the decoder has already is taken if it has them.
const MOST_SEQUENCES_NOT_COUNTED: usize = 32;
/// Fewer sequences hardly ever pay for the description of a table made for them.
const FEWEST_SEQUENCES_WITH_THEIR_TABLES: usize = 16;
/// With more, the time of a table is not felt.
const MOST_SEQUENCES_GUESSED: usize = 1_024;
/// The modes of a section whose three tables are the predefined ones (RFC 8878, 3.1.1.3.2.1).
const THREE_PREDEFINED_TABLES: u8 = 0;
/// The modes of a section whose three tables are those before (RFC 8878, 3.1.1.3.2.1).
const THREE_REPEATED_TABLES: u8 = 0b1111_1100;

/// The table mode chosen for one symbol type; a written table's description waits in
/// the workspace.
enum TableChoice {
    Predefined(&'static FseEncodeTable),
    Rle(u8),
    Compressed(StoredTable),
    Repeat,
}

impl TableChoice {
    fn mode_bits(&self) -> u8 {
        match self {
            TableChoice::Predefined(_) => 0,
            TableChoice::Rle(_) => 1,
            TableChoice::Compressed(_) => 2,
            TableChoice::Repeat => 3,
        }
    }
}

/// Appends the sequences section of `sequences` to `output` (which holds the block so
/// far) and returns the tables a next block can repeat.
#[cfg(test)]
pub(crate) fn write_sequences_section(
    sequences: &[EncodedSequence],
    previous: &SequenceTablesState,
    workspace: &mut SequencesWorkspace,
    output: &mut Vec<u8>,
) -> SequenceTablesState {
    let rules = TableRules {
        own: CompressedTables::Allowed,
        known: KnownTables::Weighed,
    };
    write_sequences_section_with(rules, sequences, previous, workspace, output)
        .unwrap_or_else(|| previous.clone())
}

/// Appends the sequences section of `sequences` to `output` (which holds the block so far), its tables
/// chosen by `rules`; returns those a next block can repeat, or none if they are still the `previous`.
pub(crate) fn write_sequences_section_with(
    rules: TableRules,
    sequences: &[EncodedSequence],
    previous: &SequenceTablesState,
    workspace: &mut SequencesWorkspace,
    output: &mut Vec<u8>,
) -> Option<SequenceTablesState> {
    write_sequence_count(sequences.len(), output);
    if sequences.is_empty() {
        return None;
    }
    if sequences.len() <= rules.known.most_sequences_not_counted()
        && write_with_known_tables(
            sequences,
            (previous, THREE_REPEATED_TABLES),
            workspace,
            output,
        )
    {
        return None;
    }
    let own = rules.own.for_count(sequences.len());
    let are_few = own == CompressedTables::Forbidden && rules.own != own;
    if are_few && previous.is_empty() && !have_a_code_in_common(sequences) {
        let predefined = SequenceTablesState::predefined();
        let known = (&predefined, THREE_PREDEFINED_TABLES);
        if write_with_known_tables(sequences, known, workspace, output) {
            return Some(predefined);
        }
    }
    let rules = TableRules { own, ..rules };
    let counts = code_sequences(sequences, &mut workspace.codes);
    let section_start = output.len();
    let block = BlockSequences {
        sequences,
        counts: &counts,
        previous,
    };
    let state = write_tables_and_stream(&block, rules, workspace, output);
    if let Some(table_start) = state.last_compressed_table_start
        && output.len() - table_start < SMALLEST_DISTANCE_FROM_LAST_TABLE_TO_END
    {
        output.truncate(section_start);
        let without_its_own = TableRules {
            own: CompressedTables::Forbidden,
            ..rules
        };
        return Some(write_tables_and_stream(&block, without_its_own, workspace, output).tables);
    }
    Some(state.tables)
}

/// Appends the `modes` and the stream of `sequences` with the `known` tables, which they stand for, if they
/// have every code; otherwise leaves `output` as it was and returns false.
fn write_with_known_tables(
    sequences: &[EncodedSequence],
    (known, modes): (&SequenceTablesState, u8),
    workspace: &mut SequencesWorkspace,
    output: &mut Vec<u8>,
) -> bool {
    let SequencesWorkspace {
        codes, bitstream, ..
    } = workspace;
    codes.clear();
    codes.extend(sequences.iter().map(codes_of));
    if !known.has_every_code_of(codes) {
        return false;
    }
    output.push(modes);
    write_bitstream(sequences, codes, known, bitstream, output);
    true
}

/// Whether the `sequences`, if there are several, all have the same code of one kind: a table of that symbol
/// alone then takes a byte, and they nothing.
fn have_a_code_in_common(sequences: &[EncodedSequence]) -> bool {
    let [first, others @ ..] = sequences else {
        return false;
    };
    if others.is_empty() {
        return false;
    }
    let first = codes_of(first);
    let mut same_literals_lengths = true;
    let mut same_match_lengths = true;
    let mut same_offsets = true;
    for codes in others.iter().map(codes_of) {
        same_literals_lengths &= codes.literals_length == first.literals_length;
        same_match_lengths &= codes.match_length == first.match_length;
        same_offsets &= codes.offset == first.offset;
    }
    same_literals_lengths || same_match_lengths || same_offsets
}

/// What a block's section is made from.
struct BlockSequences<'block> {
    sequences: &'block [EncodedSequence],
    counts: &'block CodeCounts,
    previous: &'block SequenceTablesState,
}

/// Whether a symbol type may use `FSE_Compressed_Mode`. Where it may not, it still does when no other
/// table has its codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CompressedTables {
    Allowed,
    /// As a guess tells, where the time of a short block matters more than its last bytes: a table and its
    /// description take a thousand cycles to make.
    WherePromising,
    Forbidden,
}

impl CompressedTables {
    /// The rule for a section of `sequence_count` sequences.
    fn for_count(self, sequence_count: usize) -> CompressedTables {
        match self {
            CompressedTables::Allowed | CompressedTables::Forbidden => self,
            CompressedTables::WherePromising => {
                if sequence_count < FEWEST_SEQUENCES_WITH_THEIR_TABLES {
                    CompressedTables::Forbidden
                } else if sequence_count <= MOST_SEQUENCES_GUESSED {
                    self
                } else {
                    CompressedTables::Allowed
                }
            }
        }
    }
}

/// Whether a table the decoder has already, of the block before or of a dictionary, is compared with the
/// others.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KnownTables {
    /// The cheapest is taken.
    Weighed,
    /// The cheapest is taken, and few literals coded with a known tree are one stream.
    WeighedToTheByte,
    /// It is taken for few symbols if it has the codes of all, and compared with the others for more.
    TakenForFew,
    /// It is taken if it has every code of the block, unless one made for the block would save much more
    /// than its description.
    Taken,
}

impl KnownTables {
    /// The most sequences that get them, if they can, without a look at the others.
    fn most_sequences_not_counted(self) -> usize {
        match self {
            KnownTables::Weighed | KnownTables::WeighedToTheByte => 0,
            KnownTables::TakenForFew => MOST_SEQUENCES_NOT_COUNTED,
            KnownTables::Taken => 2 * MOST_SEQUENCES_NOT_COUNTED,
        }
    }

    /// The most literals coded with a tree the decoder has already, if it can, without looking for
    /// another.
    pub(crate) fn most_literals(self) -> usize {
        match self {
            KnownTables::Weighed | KnownTables::WeighedToTheByte => 0,
            KnownTables::TakenForFew => 256,
            KnownTables::Taken => 1_024,
        }
    }
}

/// Which tables the sequences of a block may have.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TableRules {
    pub(crate) own: CompressedTables,
    pub(crate) known: KnownTables,
}

struct WrittenSection {
    tables: SequenceTablesState,
    last_compressed_table_start: Option<usize>,
}

fn write_tables_and_stream(
    block: &BlockSequences<'_>,
    rules: TableRules,
    workspace: &mut SequencesWorkspace,
    output: &mut Vec<u8>,
) -> WrittenSection {
    let BlockSequences {
        sequences,
        counts,
        previous,
    } = *block;
    let literals_choice = cheapest_table(
        &counts.literals_lengths,
        FseAlphabet::LiteralsLengths,
        previous.literals_lengths.as_ref(),
        rules,
        &mut workspace.literals_lengths,
    );
    let offset_choice = cheapest_table(
        &counts.offsets,
        FseAlphabet::Offsets,
        previous.offsets.as_ref(),
        rules,
        &mut workspace.offsets,
    );
    let match_choice = cheapest_table(
        &counts.match_lengths,
        FseAlphabet::MatchLengths,
        previous.match_lengths.as_ref(),
        rules,
        &mut workspace.match_lengths,
    );
    output.push(
        (literals_choice.mode_bits() << 6)
            | (offset_choice.mode_bits() << 4)
            | (match_choice.mode_bits() << 2),
    );
    let last_compressed_table_start = write_descriptions(
        [
            (&literals_choice, &workspace.literals_lengths.description),
            (&offset_choice, &workspace.offsets.description),
            (&match_choice, &workspace.match_lengths.description),
        ],
        output,
    );
    let tables = SequenceTablesState {
        literals_lengths: resolve_table(literals_choice, previous.literals_lengths.as_ref()),
        offsets: resolve_table(offset_choice, previous.offsets.as_ref()),
        match_lengths: resolve_table(match_choice, previous.match_lengths.as_ref()),
    };
    let SequencesWorkspace {
        codes, bitstream, ..
    } = workspace;
    write_bitstream(sequences, codes, &tables, bitstream, output);
    WrittenSection {
        tables,
        last_compressed_table_start,
    }
}

/// Writes each symbol type's table description in order; returns where the last
/// written FSE table starts.
fn write_descriptions(
    choices: [(&TableChoice, &Vec<u8>); 3],
    output: &mut Vec<u8>,
) -> Option<usize> {
    let mut last_compressed_table_start = None;
    for (choice, description) in choices {
        match choice {
            TableChoice::Rle(symbol) => output.push(*symbol),
            TableChoice::Compressed(_) => {
                last_compressed_table_start = Some(output.len());
                output.extend_from_slice(description);
            }
            TableChoice::Predefined(_) | TableChoice::Repeat => {}
        }
    }
    last_compressed_table_start
}

fn write_sequence_count(count: usize, output: &mut Vec<u8>) {
    if count < ONE_BYTE_COUNT_LIMIT {
        output.push(u8::try_from(count).unwrap_or(0));
    } else if count < TWO_BYTE_COUNT_LIMIT {
        let high = u8::try_from((count >> 8) + TWO_BYTE_COUNT_HIGH_OFFSET).unwrap_or(0);
        let [low, ..] = count.to_le_bytes();
        output.extend([high, low]);
    } else {
        let [low, high] = u16::try_from(count - TWO_BYTE_COUNT_LIMIT)
            .unwrap_or(u16::MAX)
            .to_le_bytes();
        output.extend([THREE_BYTE_COUNT_MARKER, low, high]);
    }
}

/// Literals lengths below 64 have their code in a table; from 64 on, code `19 + n`
/// starts at `2^n` (codes 25 to 35).
const LITERALS_LENGTH_TABLE_SIZE: usize = 64;
const LITERALS_LENGTH_POWER_CODE_OFFSET: u32 = 19;
/// Match lengths from 3 to 130 have their code in a table; from 131 on, code `36 + n`
/// starts at `2^n + 3` (codes 43 to 52).
const MATCH_LENGTH_TABLE_SIZE: usize = 128;
const MATCH_LENGTH_POWER_CODE_OFFSET: u32 = 36;
const SMALLEST_MATCH_LENGTH_VALUE: u32 = 3;

/// The codes of the small values, built at compile time from the specification's tables (a
/// lookup where a binary search cost about six unpredictable tests per value).
const LITERALS_LENGTH_CODE_TABLE: [u8; LITERALS_LENGTH_TABLE_SIZE] =
    small_value_codes(&LITERALS_LENGTH_CODES, 0);
const MATCH_LENGTH_CODE_TABLE: [u8; MATCH_LENGTH_TABLE_SIZE] =
    small_value_codes(&MATCH_LENGTH_CODES, SMALLEST_MATCH_LENGTH_VALUE);

/// For each value `smallest + index`, the last code whose baseline is not above it.
#[expect(
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    reason = "evaluated at compile time only: an index out of bounds or a code above 255 \
              would stop the build, and the tables have 36 and 53 codes"
)]
const fn small_value_codes<const SIZE: usize>(codes: &[(u32, u8)], smallest: u32) -> [u8; SIZE] {
    let mut table = [0_u8; SIZE];
    let mut index = 0;
    while index < SIZE {
        let value = smallest + index as u32;
        let mut code = 0;
        while code + 1 < codes.len() && codes[code + 1].0 <= value {
            code += 1;
        }
        table[index] = code as u8;
        index += 1;
    }
    table
}

/// Slots of a table of extra bits by code: the 53 match length codes rounded up to a power of
/// two, so that a code masked to it is always a slot.
const CODE_SLOTS: usize = 64;

/// Each code's extra bits, by code, built at compile time from the specification's
/// table; slots past its codes hold 0.
#[expect(
    clippy::indexing_slicing,
    reason = "evaluated at compile time only: an index out of bounds would stop the build"
)]
const fn extra_bits_by_code(codes: &[(u32, u8)]) -> [u8; CODE_SLOTS] {
    let mut extra_bits = [0_u8; CODE_SLOTS];
    let mut code = 0;
    while code < codes.len() {
        extra_bits[code] = codes[code].1;
        code += 1;
    }
    extra_bits
}

const LITERALS_LENGTH_EXTRA_BITS: [u8; CODE_SLOTS] = extra_bits_by_code(&LITERALS_LENGTH_CODES);
const MATCH_LENGTH_EXTRA_BITS: [u8; CODE_SLOTS] = extra_bits_by_code(&MATCH_LENGTH_CODES);

/// Where a length's code is found: the table of its small values, then the power of two.
struct LengthCodes {
    /// The specification's table, which the extra bits and the small values' codes are
    /// built from (read directly only by the tests' check of the codes).
    #[cfg(test)]
    codes: &'static [(u32, u8)],
    small_values: &'static [u8],
    extra_bits: &'static [u8; CODE_SLOTS],
    smallest: u32,
    power_code_offset: u32,
}

const LITERALS_LENGTHS: LengthCodes = LengthCodes {
    #[cfg(test)]
    codes: &LITERALS_LENGTH_CODES,
    small_values: &LITERALS_LENGTH_CODE_TABLE,
    extra_bits: &LITERALS_LENGTH_EXTRA_BITS,
    smallest: 0,
    power_code_offset: LITERALS_LENGTH_POWER_CODE_OFFSET,
};

const MATCH_LENGTHS: LengthCodes = LengthCodes {
    #[cfg(test)]
    codes: &MATCH_LENGTH_CODES,
    small_values: &MATCH_LENGTH_CODE_TABLE,
    extra_bits: &MATCH_LENGTH_EXTRA_BITS,
    smallest: SMALLEST_MATCH_LENGTH_VALUE,
    power_code_offset: MATCH_LENGTH_POWER_CODE_OFFSET,
};

/// The code of `value`: the last baseline not above it (RFC 8878, 3.1.1.3.2.1).
#[inline]
fn length_code(value: u32, lengths: &LengthCodes) -> u8 {
    let above_smallest = value.saturating_sub(lengths.smallest);
    let small_index = usize::try_from(above_smallest).unwrap_or(usize::MAX);
    let code = match lengths.small_values.get(small_index) {
        Some(small_code) => u32::from(*small_code),
        None => above_smallest.ilog2() + lengths.power_code_offset,
    };
    u8::try_from(code).unwrap_or(u8::MAX)
}

/// The extra bits of a code (0 for a code past the table, which no length reaches), read from a
/// slot the code is masked to: no bounds test.
#[inline]
fn extra_bits_of(code: u8, lengths: &LengthCodes) -> u32 {
    let slot = usize::from(code) & (CODE_SLOTS - 1);
    lengths
        .extra_bits
        .get(slot)
        .map_or(0, |extra_bits| u32::from(*extra_bits))
}

/// The code of `value` with its extra bits and their value, as the specification states
/// them (the check of the code tables).
#[cfg(test)]
fn code_of(value: u32, lengths: &LengthCodes) -> CodedValue {
    let code = u32::from(length_code(value, lengths));
    let code_index = usize::try_from(code).unwrap_or(usize::MAX);
    let (baseline, extra_bits) = lengths.codes.get(code_index).copied().unwrap_or((0, 0));
    CodedValue {
        code: u8::try_from(code).unwrap_or(u8::MAX),
        extra_bits,
        extra_value: value.saturating_sub(baseline),
    }
}

/// The literals length, offset and match length codes of `sequence` (RFC 8878, 3.1.1.3.2.1):
/// what a dictionary's statistics count (`dictionary_format`).
pub(crate) fn sequence_codes(sequence: &EncodedSequence) -> (u8, u8, u8) {
    let literals_length = length_code(sequence.literals_length, &LITERALS_LENGTHS);
    let offset = u8::try_from(sequence.offset_value.max(1).ilog2()).unwrap_or(u8::MAX);
    let match_length = length_code(sequence.match_length, &MATCH_LENGTHS);
    (literals_length, offset, match_length)
}

/// The code of a length, with how many extra bits it has.
#[derive(Clone, Copy)]
struct LengthCode {
    code: u8,
    extra_bit_count: u8,
}

/// The codes of the small lengths, by their value above the smallest.
const SMALL_LITERALS_LENGTHS: [LengthCode; LITERALS_LENGTH_CODE_TABLE.len()] =
    with_extra_bits(&LITERALS_LENGTH_CODE_TABLE, &LITERALS_LENGTH_EXTRA_BITS);
const SMALL_MATCH_LENGTHS: [LengthCode; MATCH_LENGTH_CODE_TABLE.len()] =
    with_extra_bits(&MATCH_LENGTH_CODE_TABLE, &MATCH_LENGTH_EXTRA_BITS);

/// Each code with its extra bits: one read gives both.
#[expect(
    clippy::indexing_slicing,
    reason = "evaluated by the compiler, which refuses an index past its table"
)]
const fn with_extra_bits<const SIZE: usize>(
    codes: &[u8; SIZE],
    extra_bits: &[u8; CODE_SLOTS],
) -> [LengthCode; SIZE] {
    let mut length_codes = [LengthCode {
        code: 0,
        extra_bit_count: 0,
    }; SIZE];
    let mut index = 0;
    while index < SIZE {
        let code = codes[index];
        length_codes[index] = LengthCode {
            code,
            extra_bit_count: extra_bits[code as usize],
        };
        index += 1;
    }
    length_codes
}

/// The code of a length `value` above the smallest: as [`length_code`], the extra bits with it.
#[inline]
fn length_code_with_extra_bits<const SIZE: usize>(
    value: u32,
    small_values: &[LengthCode; SIZE],
    power_code_offset: u32,
) -> LengthCode {
    let small_index = usize::try_from(value).unwrap_or(usize::MAX);
    if let Some(small) = small_values.get(small_index) {
        return *small;
    }
    // Past the small values, a code holds the lengths of one power of two.
    let power = value.ilog2();
    LengthCode {
        code: low_byte(power + power_code_offset),
        extra_bit_count: low_byte(power),
    }
}

/// `value` on one byte, which holds it: a code or a count of bits.
#[inline]
fn low_byte(value: u32) -> u8 {
    let [byte, ..] = value.to_le_bytes();
    byte
}

/// The codes and the extra bits of `sequence`.
#[inline]
fn codes_of(sequence: &EncodedSequence) -> SequenceCodes {
    let match_value = sequence
        .match_length
        .wrapping_sub(SMALLEST_MATCH_LENGTH_VALUE);
    let literals = length_code_with_extra_bits(
        sequence.literals_length,
        &SMALL_LITERALS_LENGTHS,
        LITERALS_LENGTH_POWER_CODE_OFFSET,
    );
    let match_length = length_code_with_extra_bits(
        match_value,
        &SMALL_MATCH_LENGTHS,
        MATCH_LENGTH_POWER_CODE_OFFSET,
    );
    // An offset value is never 0; the lowest bit does not change the highest.
    let offset_code = (sequence.offset_value | 1).ilog2();
    let extra = extra_run(sequence.literals_length, literals.extra_bit_count.into())
        .then(extra_run(match_value, match_length.extra_bit_count.into()))
        .then(extra_run(sequence.offset_value, offset_code));
    SequenceCodes {
        extra_bits: extra.bits,
        extra_bit_count: low_byte(extra.bit_count),
        literals_length: literals.code,
        match_length: match_length.code,
        offset: low_byte(offset_code),
    }
}

/// The extra bits of a value: its lowest (see the module's note).
#[inline]
fn extra_run(value: u32, extra_bit_count: u32) -> BitRun {
    BitRun::low_bits(u64::from(value), extra_bit_count)
}

/// Finds the codes of every sequence and counts them, in one pass. Two sequences in a row often
/// have a code in common, whose count the second would wait for: each of the two has its own
/// counts.
fn code_sequences(sequences: &[EncodedSequence], codes: &mut Vec<SequenceCodes>) -> CodeCounts {
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    if let Some(vectors) = crate::processor::vectors() {
        return (vectors.code_sequences)(sequences, codes);
    }
    code_sequences_anywhere(sequences, codes)
}

/// Finds and counts the codes of every sequence.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
pub(crate) type CodeSequences = fn(&[EncodedSequence], &mut Vec<SequenceCodes>) -> CodeCounts;

/// The same code for a processor that counts zeros and shifts in one instruction each.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
pub(crate) fn code_sequences_with_bmi2(
    sequences: &[EncodedSequence],
    codes: &mut Vec<SequenceCodes>,
) -> CodeCounts {
    code_sequences_anywhere(sequences, codes)
}

#[expect(
    clippy::inline_always,
    reason = "compiled once for each kind of processor"
)]
#[inline(always)]
fn code_sequences_anywhere(
    sequences: &[EncodedSequence],
    codes: &mut Vec<SequenceCodes>,
) -> CodeCounts {
    let mut even_counts = CodeSlots::default();
    let mut odd_counts = CodeSlots::default();
    codes.resize(sequences.len(), SequenceCodes::default());
    let (pairs, last) = sequences.as_chunks::<2>();
    let (pair_codes, last_codes) = codes.as_chunks_mut::<2>();
    for ([even, odd], [even_codes, odd_codes]) in pairs.iter().zip(pair_codes) {
        *even_codes = codes_of(even);
        *odd_codes = codes_of(odd);
        even_counts.add(even_codes);
        odd_counts.add(odd_codes);
    }
    for (sequence, sequence_codes) in last.iter().zip(last_codes) {
        *sequence_codes = codes_of(sequence);
        even_counts.add(sequence_codes);
    }
    even_counts.with(&odd_counts)
}

/// The counts of the codes, in slots a code is masked to: no bounds test.
#[derive(Default)]
struct CodeSlots {
    literals_lengths: CountSlots,
    offsets: CountSlots,
    match_lengths: CountSlots,
}

impl CodeSlots {
    #[inline]
    fn add(&mut self, codes: &SequenceCodes) {
        self.literals_lengths.add(codes.literals_length);
        self.offsets.add(codes.offset);
        self.match_lengths.add(codes.match_length);
    }

    fn with(&self, other: &CodeSlots) -> CodeCounts {
        CodeCounts {
            literals_lengths: self.literals_lengths.with(&other.literals_lengths),
            offsets: self.offsets.with(&other.offsets),
            match_lengths: self.match_lengths.with(&other.match_lengths),
        }
    }
}

struct CountSlots([u32; CODE_SLOTS]);

impl Default for CountSlots {
    fn default() -> CountSlots {
        CountSlots([0; CODE_SLOTS])
    }
}

impl CountSlots {
    #[inline]
    fn add(&mut self, code: u8) {
        let CountSlots(counts) = self;
        if let Some(count) = counts.get_mut(usize::from(code) & (CODE_SLOTS - 1)) {
            *count += 1;
        }
    }

    /// The counts of both for the first `CODES` codes, all that a sequence has.
    fn with<const CODES: usize>(&self, other: &CountSlots) -> [u32; CODES] {
        let (CountSlots(counts), CountSlots(other_counts)) = (self, other);
        let mut sums = [0; CODES];
        for (sum, (count, other_count)) in sums.iter_mut().zip(counts.iter().zip(other_counts)) {
            *sum = count + other_count;
        }
        sums
    }
}

fn fse_cost(table: &FseEncodeTable, counts: &[u32]) -> Option<u64> {
    table.cost_of_counts(counts)
}

/// The price of `counts` coded with `distribution`, without building its table: the
/// same price `fse_cost` gives the built table (`accuracy_log - log2(states)` per
/// symbol).
fn distribution_cost(distribution: &NormalizedDistribution, counts: &[u32]) -> Option<u64> {
    let state_counts = distribution
        .probabilities()
        .iter()
        .map(|probability| probability.unsigned_abs());
    cost_of_states(distribution.accuracy_log(), state_counts, counts)
}

/// The one symbol present, if exactly one is.
fn only_present_symbol(counts: &[u32]) -> Option<u8> {
    // Counted whole: the first two would be found by guesses.
    let present_count = counts.iter().filter(|count| **count > 0).count();
    if present_count != 1 {
        return None;
    }
    let only_symbol = counts.iter().position(|count| *count > 0)?;
    u8::try_from(only_symbol).ok()
}

/// As [`cheapest_table`], a written table in memory of its own.
#[cfg(test)]
fn choose_table(
    counts: &[u32],
    alphabet: FseAlphabet,
    previous: Option<&StoredTable>,
    compressed_tables: CompressedTables,
    description: &mut Vec<u8>,
) -> TableChoice {
    let mut workspace = TableWorkspace::default();
    let rules = TableRules {
        own: compressed_tables,
        known: KnownTables::Weighed,
    };
    let choice = cheapest_table(counts, alphabet, previous, rules, &mut workspace);
    *description = workspace.description;
    choice
}

/// The cheapest of the four modes, in bits (1/256) including the description; a written
/// table's description is left in the workspace.
fn cheapest_table(
    counts: &[u32],
    alphabet: FseAlphabet,
    previous: Option<&StoredTable>,
    rules: TableRules,
    workspace: &mut TableWorkspace,
) -> TableChoice {
    if let Some(symbol) = only_present_symbol(counts) {
        if previous == Some(&StoredTable::SingleSymbol(symbol)) {
            return TableChoice::Repeat;
        }
        return TableChoice::Rle(symbol);
    }
    if rules.known == KnownTables::Taken
        && let Some(known) = previous
        && is_near_the_best(known, counts)
    {
        return TableChoice::Repeat;
    }
    let predefined_table = predefined_encode_table(alphabet);
    let mut best = (
        PredefinedCosts::of_alphabet(alphabet)
            .cost_of(counts)
            .unwrap_or(u64::MAX),
        TableChoice::Predefined(predefined_table),
    );
    if let Some(repeat_cost) = previous.and_then(|table| table.cost_of(counts))
        && repeat_cost <= best.0
    {
        best = (repeat_cost, TableChoice::Repeat);
    }
    // The predefined table of offsets stops at code 28: past it, only a table of its own has them.
    let has_no_other_table = best.0 == u64::MAX;
    let trial = match rules.own {
        _ if has_no_other_table => TableTrial::Priced,
        CompressedTables::Forbidden => TableTrial::Skipped,
        CompressedTables::Allowed if compressed_cannot_win(counts, best.0) => TableTrial::Skipped,
        CompressedTables::Allowed => TableTrial::Priced,
        CompressedTables::WherePromising => {
            TableTrial::by_guess(guessed_cost_of_a_table(counts, alphabet), best.0)
        }
    };
    if trial == TableTrial::Skipped {
        return best.1;
    }
    let TableWorkspace {
        description,
        distribution,
        tables,
    } = workspace;
    let distribution = distribution.get_or_insert_default();
    normalize_counts_into(counts, alphabet.largest_accuracy_log(), distribution);
    description.clear();
    append_distribution(distribution, description);
    let is_cheapest = trial == TableTrial::Sure || {
        let byte_cost = u64::from(8 * COST_UNITS_PER_BIT);
        let description_cost = (description.len() as u64).saturating_mul(byte_cost);
        let symbol_cost = distribution_cost(distribution, counts).unwrap_or(u64::MAX);
        symbol_cost.saturating_add(description_cost) < best.0
    };
    if !is_cheapest {
        return best.1;
    }
    let blank = || FseEncodeTable::SINGLE_SYMBOL;
    let table = tables.build(blank, |table| table.set_distribution(distribution));
    TableChoice::Compressed(StoredTable::Fse(table))
}

/// Whether a table is made for a section, beside those the decoder has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TableTrial {
    Skipped,
    /// It is made, and taken if it is the cheapest.
    Priced,
    /// It is made and taken: to price it would only say what the guess says already.
    Sure,
}

impl TableTrial {
    /// More than nineteen guesses in twenty are wrong by.
    const SURE_SAVING_UNITS: u64 = 48 * COST_UNITS_PER_BIT as u64;

    /// What to do of a table whose cost is guessed, where another costs `best_cost`.
    fn by_guess(guessed_cost: Option<u64>, best_cost: u64) -> TableTrial {
        match guessed_cost {
            Some(guess) if guess.saturating_add(TableTrial::SURE_SAVING_UNITS) < best_cost => {
                TableTrial::Sure
            }
            Some(guess) if guess < best_cost => TableTrial::Priced,
            _ => TableTrial::Skipped,
        }
    }
}

/// A symbol takes about this much of a table's description.
const DESCRIBED_SYMBOL_BITS: u64 = 5;
/// A table made for the block must save this much more than its description: it takes 1 000 to 2 000
/// cycles, a tenth of the time of a message of 1 000 bytes, to spare it a byte in 200.
const SMALLEST_SAVING_BITS: u64 = 64;

/// Whether `known` has all the codes of `counts`, and a table made for them would save little over it.
fn is_near_the_best(known: &StoredTable, counts: &[u32]) -> bool {
    let Some(known_units) = known.cost_of(counts) else {
        return false;
    };
    let total: u32 = counts.iter().sum();
    let counts_terms: u64 = counts.iter().map(|count| entropy_term(*count)).sum();
    let entropy_units = entropy_term(total).saturating_sub(counts_terms);
    let present_symbols = counts.iter().filter(|count| **count > 0).count() as u64;
    let largest_excess_bits = present_symbols * DESCRIBED_SYMBOL_BITS + SMALLEST_SAVING_BITS;
    known_units <= entropy_units + largest_excess_bits * u64::from(COST_UNITS_PER_BIT)
}

/// About what `counts` cost with a table made for them and its description, and what it must save besides to
/// be worth its time.
fn guessed_cost_of_a_table(counts: &[u32], alphabet: FseAlphabet) -> Option<u64> {
    let last_symbol = counts.iter().rposition(|count| *count > 0)?;
    let present_symbols = counts.iter().filter(|count| **count > 0).count();
    let total: u32 = counts.iter().sum();
    let counts_terms: u64 = counts.iter().map(|count| entropy_term(*count)).sum();
    let entropy_units = entropy_term(total).saturating_sub(counts_terms);
    let shape = DescriptionShape::for_alphabet(alphabet);
    let description_units = shape.units(present_symbols, last_symbol);
    let units_worth_a_table = BITS_WORTH_A_TABLE * u64::from(COST_UNITS_PER_BIT);
    Some(entropy_units + description_units + units_worth_a_table)
}

/// Less than this is not worth the thousand cycles of a table.
const BITS_WORTH_A_TABLE: u64 = 16;

/// How long the descriptions of an alphabet's tables are, in sixteenths of a bit, for each symbol present
/// and for each value up to the last one: over the messages of 300 to 4,000 bytes of the Silesia corpus,
/// nineteen in twenty are within 17 bits of it.
#[derive(Debug, Clone, Copy)]
struct DescriptionShape {
    constant: i64,
    per_symbol: i64,
    per_value: i64,
}

impl DescriptionShape {
    const UNITS: i64 = COST_UNITS_PER_BIT as i64 / 16;

    fn for_alphabet(alphabet: FseAlphabet) -> DescriptionShape {
        match alphabet {
            FseAlphabet::Offsets => DescriptionShape {
                constant: -270,
                per_symbol: 44,
                per_value: 82,
            },
            FseAlphabet::MatchLengths => DescriptionShape {
                constant: 84,
                per_symbol: 70,
                per_value: 14,
            },
            FseAlphabet::LiteralsLengths
            | FseAlphabet::HuffmanWeights
            | FseAlphabet::DictionaryHuffmanWeights => DescriptionShape {
                constant: -127,
                per_symbol: 46,
                per_value: 36,
            },
        }
    }

    /// In [`COST_UNITS_PER_BIT`].
    fn units(self, present_symbols: usize, last_symbol: usize) -> u64 {
        let symbols = i64::from(on_32_bits(present_symbols));
        let values = i64::from(on_32_bits(last_symbol));
        let sixteenths = self.constant + symbols * self.per_symbol + values * self.per_value;
        u64::try_from(sixteenths * DescriptionShape::UNITS).unwrap_or(0)
    }
}

/// The smallest description of a written table, in bytes: its accuracy log and at least
/// one probability take at least a byte (RFC 8878, 4.1.1).
const SMALLEST_DESCRIPTION_BYTES: u64 = 1;
/// Subtracted from the entropy bound against the rounding of its logarithms: they may add
/// a unit per symbol of the alphabet (53 at most) and one per 256 sequences (43 690 at most
/// in a block).
const ENTROPY_BOUND_MARGIN_UNITS: f64 = 256.0;

/// Whether no written table can be priced under `best_cost`, so that the counts need not be
/// normalized nor a description written (small inputs: the normalization was a tenth of level
/// 3's time on frames of about 4 KB). A table prices each symbol `floor(256 * log2(table /
/// states))` units (`state_cost`): at least `256 * log2(1 / q) - 1` for the share `q` of its
/// states, and over the section, by Gibbs' inequality, at least the empirical entropy
/// `sum(count * log2(total / count))` in units, less a unit per symbol; its description takes
/// at least a byte. When the predefined or the previous table already costs no more than that
/// bound, the written table, which must cost strictly less to be chosen, cannot be: the choice
/// is the one the full pricing makes.
fn compressed_cannot_win(counts: &[u32], best_cost: u64) -> bool {
    if best_cost == u64::MAX {
        return false;
    }
    let Some(smallest_written_units) = smallest_written_table_units(counts) else {
        return false;
    };
    #[expect(
        clippy::cast_precision_loss,
        reason = "a cost below 2^52 units is exact in a f64; a larger one is never reached"
    )]
    let best_units = best_cost as f64;
    best_units <= smallest_written_units
}

/// The lower bound of [`compressed_cannot_win`] on a written table's price, in units;
/// `None` for an empty section.
fn smallest_written_table_units(counts: &[u32]) -> Option<f64> {
    let total: u64 = counts.iter().map(|count| u64::from(*count)).sum();
    if total == 0 {
        return None;
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "a block holds far fewer than 2^52 sequences: exact in a f64"
    )]
    let total_count = total as f64;
    let counts_terms: u64 = counts.iter().map(|count| entropy_term(*count)).sum();
    let total_term = entropy_term(u32::try_from(total).unwrap_or(u32::MAX));
    #[expect(
        clippy::cast_precision_loss,
        reason = "the entropy of a block's sequences, below 2^40 units, is exact in a f64"
    )]
    let entropy_units = total_term.saturating_sub(counts_terms) as f64;
    #[expect(
        clippy::cast_precision_loss,
        reason = "a few thousand units, exact in a f64"
    )]
    let description_units = (SMALLEST_DESCRIPTION_BYTES * 8 * u64::from(COST_UNITS_PER_BIT)) as f64;
    let symbols_units = entropy_units - total_count - ENTROPY_BOUND_MARGIN_UNITS;
    Some(symbols_units + description_units)
}

fn resolve_table(choice: TableChoice, previous: Option<&StoredTable>) -> Option<StoredTable> {
    match choice {
        TableChoice::Predefined(table) => Some(StoredTable::Predefined(table)),
        TableChoice::Compressed(table) => Some(table),
        TableChoice::Rle(symbol) => Some(StoredTable::SingleSymbol(symbol)),
        TableChoice::Repeat => previous.cloned(),
    }
}

/// The table of a single-symbol section, which writes no bit (see
/// [`FseEncodeTable::SINGLE_SYMBOL`]).
static SINGLE_SYMBOL_TABLE: FseEncodeTable = FseEncodeTable::SINGLE_SYMBOL;

/// One symbol type's FSE state through the bitstream. A single-symbol section walks the table
/// that writes no bit (the walker held an `Option`, tested three times a sequence).
struct StateWalker<'table> {
    table: &'table FseEncodeTable,
    state: FseState,
}

impl<'table> StateWalker<'table> {
    fn start(stored: Option<&'table StoredTable>, symbol: u8) -> StateWalker<'table> {
        let table = stored
            .and_then(StoredTable::fse_table)
            .unwrap_or(&SINGLE_SYMBOL_TABLE);
        StateWalker {
            table,
            state: table.initial_state(symbol),
        }
    }

    #[expect(
        clippy::inline_always,
        reason = "in the bitstream's loop, with the bit writer kept in registers"
    )]
    #[inline(always)]
    fn step(&mut self, symbol: u8) -> BitRun {
        let (bits, next) = self.table.step(self.state, symbol);
        self.state = next;
        bits
    }

    fn finish(&self, writer: &mut impl BitSink) {
        self.table.write_final_state(writer, self.state);
    }
}

/// The bitstream, appended to `output`, written from the last sequence to the first: each sequence's extra bits (literals, match, offset order, so the
/// decoder reads offset first), then the state transitions of the sequence before it
/// (offset, match, literals order), and finally the three initial states.
///
/// Written into `room`, made as long as the stream can be, by a writer that stays in registers;
/// the growing writer remains for the case the bound would be wrong, which `SliceBitWriter`
/// reports instead of losing bytes.
fn write_bitstream(
    sequences: &[EncodedSequence],
    codes: &[SequenceCodes],
    tables: &SequenceTablesState,
    room: &mut Vec<u8>,
    output: &mut Vec<u8>,
) {
    let largest_bytes = sequences
        .len()
        .saturating_mul(LARGEST_SEQUENCE_BYTES)
        .saturating_add(BITSTREAM_TAIL_BYTES);
    if room.len() < largest_bytes {
        room.resize(largest_bytes, 0);
    }
    let written_bytes = encode_in_room(sequences, codes, tables, room);
    if let Some(stream) = written_bytes.and_then(|stream_bytes| room.get(..stream_bytes)) {
        output.extend_from_slice(stream);
        return;
    }
    let capacity = sequences.len().saturating_mul(BITSTREAM_BYTES_PER_SEQUENCE);
    let mut growing_writer = BitWriter::appending_to(core::mem::take(output), capacity);
    encode_stream(sequences, codes, tables, &mut growing_writer);
    *output = growing_writer.finish_with_end_mark();
}

/// Writes the bitstream and its end mark in `room`; returns its bytes, `None` if it lacks room.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
pub(crate) type EncodeInRoom =
    fn(&[EncodedSequence], &[SequenceCodes], &SequenceTablesState, &mut [u8]) -> Option<usize>;

fn encode_in_room(
    sequences: &[EncodedSequence],
    codes: &[SequenceCodes],
    tables: &SequenceTablesState,
    room: &mut [u8],
) -> Option<usize> {
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    if let Some(vectors) = crate::processor::vectors() {
        return (vectors.encode_sequences)(sequences, codes, tables, room);
    }
    encode_in_room_anywhere(sequences, codes, tables, room)
}

/// The same code for a processor whose shifts take their count from any register.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
pub(crate) fn encode_in_room_with_bmi2(
    sequences: &[EncodedSequence],
    codes: &[SequenceCodes],
    tables: &SequenceTablesState,
    room: &mut [u8],
) -> Option<usize> {
    encode_in_room_anywhere(sequences, codes, tables, room)
}

#[expect(
    clippy::inline_always,
    reason = "compiled once for each kind of processor"
)]
#[inline(always)]
fn encode_in_room_anywhere(
    sequences: &[EncodedSequence],
    codes: &[SequenceCodes],
    tables: &SequenceTablesState,
    room: &mut [u8],
) -> Option<usize> {
    let mut writer = SliceBitWriter::new(room);
    encode_stream(sequences, codes, tables, &mut writer);
    writer.finish_with_end_mark()
}

/// The fields of the bitstream, without its end mark.
#[expect(
    clippy::inline_always,
    reason = "left out of line, the function made for BMI2 called the loop made for every \
              processor, and its shifts took three operations each"
)]
#[inline(always)]
fn encode_stream(
    sequences: &[EncodedSequence],
    codes: &[SequenceCodes],
    tables: &SequenceTablesState,
    writer: &mut impl BitSink,
) {
    let mut pairs = sequences.iter().zip(codes).rev();
    let Some((last, last_codes)) = pairs.next() else {
        return;
    };
    let mut walkers = SequenceWalkers::start(tables, *last_codes);
    // A sequence's transitions write at most the three tables' accuracies; its extra bits share
    // their flushed group when they fit the rest.
    let one_group_extra_bits =
        BITS_PER_FLUSHED_GROUP.saturating_sub(walkers.largest_transition_bits());
    write_extra_bits(writer, last, *last_codes, one_group_extra_bits);
    for (sequence, sequence_codes) in pairs {
        let transitions = walkers.step(*sequence_codes);
        let extra_bit_count = u32::from(sequence_codes.extra_bit_count);
        if transitions.bit_count + extra_bit_count > BITS_PER_FLUSHED_GROUP {
            writer.append(transitions);
            write_extra_bits(writer, sequence, *sequence_codes, one_group_extra_bits);
            continue;
        }
        // Nearly every sequence: one group for all it has to say.
        writer.append(transitions.then(BitRun {
            bits: sequence_codes.extra_bits,
            bit_count: extra_bit_count,
        }));
        writer.flush();
    }
    walkers.finish(writer);
}

/// The extra bits of a sequence, literals length then match length then offset: the
/// first closes the group of the transitions appended before it. Each field is the
/// value masked to its bits (see the module's note).
#[expect(
    clippy::inline_always,
    reason = "called twice, it stayed out of line, and the bit writer it takes by \
              reference then lived on the stack: every field went through memory \
             "
)]
#[inline(always)]
fn write_extra_bits(
    writer: &mut impl BitSink,
    sequence: &EncodedSequence,
    codes: SequenceCodes,
    one_group_extra_bits: u32,
) {
    let literals_length_bits = extra_bits_of(codes.literals_length, &LITERALS_LENGTHS);
    let match_length_bits = extra_bits_of(codes.match_length, &MATCH_LENGTHS);
    let offset_bits = u32::from(codes.offset);
    writer.append_bits(u64::from(sequence.literals_length), literals_length_bits);
    // Most sequences carry few extra bits: one flush for the whole sequence, as the C library
    // flushes; a second, after the literals length, when the three passes what the transitions
    // left of the group (the literals length bits, at most 16, always fit with them).
    let extra_bits = literals_length_bits + match_length_bits + offset_bits;
    if extra_bits > one_group_extra_bits {
        writer.flush();
    }
    let match_length_value = sequence
        .match_length
        .wrapping_sub(SMALLEST_MATCH_LENGTH_VALUE);
    writer.append_bits(u64::from(match_length_value), match_length_bits);
    writer.append_bits(u64::from(sequence.offset_value), offset_bits);
    writer.flush();
}

/// The three states through the bitstream.
struct SequenceWalkers<'tables> {
    literals_lengths: StateWalker<'tables>,
    offsets: StateWalker<'tables>,
    match_lengths: StateWalker<'tables>,
}

impl<'tables> SequenceWalkers<'tables> {
    /// The states of the last sequence, the first written.
    fn start(
        tables: &'tables SequenceTablesState,
        last: SequenceCodes,
    ) -> SequenceWalkers<'tables> {
        let literals_lengths = tables.literals_lengths.as_ref();
        let match_lengths = tables.match_lengths.as_ref();
        SequenceWalkers {
            literals_lengths: StateWalker::start(literals_lengths, last.literals_length),
            offsets: StateWalker::start(tables.offsets.as_ref(), last.offset),
            match_lengths: StateWalker::start(match_lengths, last.match_length),
        }
    }

    /// The most bits a step writes: the accuracies of the three tables.
    fn largest_transition_bits(&self) -> u32 {
        self.literals_lengths.table.accuracy_log()
            + self.offsets.table.accuracy_log()
            + self.match_lengths.table.accuracy_log()
    }

    /// Moves the states to those of `codes` and gives what that writes.
    #[expect(
        clippy::inline_always,
        reason = "in the bitstream's loop, with the bit writer kept in registers"
    )]
    #[inline(always)]
    fn step(&mut self, codes: SequenceCodes) -> BitRun {
        let offset_bits = self.offsets.step(codes.offset);
        let match_bits = self.match_lengths.step(codes.match_length);
        let literals_bits = self.literals_lengths.step(codes.literals_length);
        offset_bits.then(match_bits).then(literals_bits)
    }

    fn finish(&self, writer: &mut impl BitSink) {
        self.match_lengths.finish(writer);
        self.offsets.finish(writer);
        self.literals_lengths.finish(writer);
    }
}

/// The code tables against the specification's "last baseline not above" rule.
#[cfg(test)]
mod code_table_tests {
    use super::{LITERALS_LENGTHS, LengthCodes, MATCH_LENGTHS, code_of};
    use crate::sequences::{LITERALS_LENGTH_CODES, MATCH_LENGTH_CODES};

    /// The rule as the specification states it, by search.
    fn code_by_search(value: u32, codes: &[(u32, u8)]) -> usize {
        codes
            .partition_point(|(baseline, _)| *baseline <= value)
            .saturating_sub(1)
    }

    fn check_every_value(
        lengths: &LengthCodes,
        specification_codes: &[(u32, u8)],
        values: std::ops::RangeInclusive<u32>,
    ) {
        for value in values {
            let coded = code_of(value, lengths);
            let expected = code_by_search(value, specification_codes);
            assert_eq!(usize::from(coded.code), expected, "value {value}");
            let (baseline, extra_bits) = specification_codes[expected];
            assert_eq!(coded.extra_bits, extra_bits, "value {value}");
            assert_eq!(coded.extra_value, value - baseline, "value {value}");
        }
    }

    /// A literals length is at most 131 071: the literals before a match of a block of
    /// at most 128 KiB, and the largest value code 35 holds (`65 536 + 2^16 - 1`).
    #[test]
    fn passing_every_literals_length_of_a_block_has_the_specifications_code() {
        check_every_value(&LITERALS_LENGTHS, &LITERALS_LENGTH_CODES, 0..=131_071);
    }

    #[test]
    fn breaking_the_first_value_past_the_small_tables_takes_the_power_rule() {
        assert_eq!(code_of(64, &LITERALS_LENGTHS).code, 25);
        assert_eq!(code_of(63, &LITERALS_LENGTHS).code, 24);
        assert_eq!(code_of(131, &MATCH_LENGTHS).code, 43);
        assert_eq!(code_of(130, &MATCH_LENGTHS).code, 42);
    }

    #[test]
    fn neutral_the_extra_bits_always_hold_the_value_above_the_baseline() {
        for value in [0, 15, 16, 17, 1_000, 65_535, 65_536, 131_071] {
            let coded = code_of(value, &LITERALS_LENGTHS);
            let largest_extra = (1_u64 << coded.extra_bits) - 1;
            assert!(
                u64::from(coded.extra_value) <= largest_extra,
                "value {value}"
            );
        }
    }

    #[test]
    fn inverse_the_baseline_plus_the_extra_value_gives_the_length_back() {
        for value in 3..=131_074 {
            let coded = code_of(value, &MATCH_LENGTHS);
            let (baseline, _) = MATCH_LENGTH_CODES[usize::from(coded.code)];
            assert_eq!(baseline + coded.extra_value, value);
        }
    }

    #[test]
    fn derived_every_match_length_of_a_block_has_the_specifications_code() {
        check_every_value(&MATCH_LENGTHS, &MATCH_LENGTH_CODES, 3..=131_074);
    }
}

/// Shared by the tests of the sequences section: sequences with varied codes, and the
/// decoder's reading of a written section.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod test_support {
    use super::EncodedSequence;
    use crate::sequences::{
        INITIAL_REPEAT_OFFSETS, Sequence, SequenceTables, decode_sequences_section, resolve_offset,
    };
    use crate::window::LARGEST_BLOCK_SIZE_BYTES;

    /// `count` sequences whose lengths and offsets cycle through small and large codes,
    /// new offsets only (`offset_value` above 3).
    pub(super) fn varied_sequences(count: u32) -> Vec<EncodedSequence> {
        (0..count)
            .map(|index| EncodedSequence {
                literals_length: (index * 7) % 70,
                match_length: 3 + (index * 13) % 150,
                offset_value: 4 + (index * 977) % 60_000,
            })
            .collect()
    }

    /// The sequences the decoder reads from `section`, from fresh tables and offsets.
    pub(super) fn decoded(section: &[u8]) -> Vec<Sequence> {
        let block_maximum = usize::try_from(LARGEST_BLOCK_SIZE_BYTES).unwrap();
        let mut tables = SequenceTables::default();
        let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
        let mut sequences = Vec::new();
        decode_sequences_section(
            section,
            block_maximum,
            &mut tables,
            &mut repeat_offsets,
            &mut sequences,
        )
        .unwrap();
        sequences
    }

    /// What the decoder must read for `encoded`: the offsets resolved by its own rule.
    pub(super) fn expected(encoded: &[EncodedSequence]) -> Vec<Sequence> {
        let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
        encoded
            .iter()
            .map(|sequence| Sequence {
                literals_length: sequence.literals_length,
                match_length: sequence.match_length,
                offset: resolve_offset(
                    sequence.offset_value,
                    sequence.literals_length,
                    &mut repeat_offsets,
                )
                .unwrap(),
            })
            .collect()
    }
}

/// The predefined tables built once.
#[cfg(test)]
mod predefined_table_tests {
    use super::test_support::{decoded, expected, varied_sequences};
    use super::{
        PredefinedCosts, SequenceTablesState, SequencesWorkspace, StoredTable, fse_cost,
        predefined_encode_table, write_sequences_section,
    };
    use crate::fse::{FseAlphabet, predefined_distribution};
    use crate::fse_encode::FseEncodeTable;

    const SEQUENCE_ALPHABETS: [FseAlphabet; 3] = [
        FseAlphabet::LiteralsLengths,
        FseAlphabet::Offsets,
        FseAlphabet::MatchLengths,
    ];
    /// The predefined offsets table stops at code 28.
    const FIRST_OFFSET_CODE_PAST_THE_PREDEFINED_TABLE: u8 = 29;

    #[test]
    fn passing_each_predefined_table_is_the_table_of_its_distribution() {
        for alphabet in SEQUENCE_ALPHABETS {
            let built_here = FseEncodeTable::from_distribution(&predefined_distribution(alphabet));
            assert_eq!(
                *predefined_encode_table(alphabet),
                built_here,
                "{alphabet:?}"
            );
        }
    }

    #[test]
    fn breaking_an_offset_code_past_the_predefined_table_has_no_state_and_no_price() {
        let table = predefined_encode_table(FseAlphabet::Offsets);
        assert!(!table.has_symbol(FIRST_OFFSET_CODE_PAST_THE_PREDEFINED_TABLE));
        let mut counts = vec![0_u32; 32];
        counts[usize::from(FIRST_OFFSET_CODE_PAST_THE_PREDEFINED_TABLE)] = 1;
        counts[1] = 5;
        assert_eq!(fse_cost(table, &counts), None);
    }

    /// The costs made by the compiler are the table's own, and none where it has none.
    #[test]
    fn derived_the_costs_of_a_predefined_table_are_those_it_gives() {
        for alphabet in SEQUENCE_ALPHABETS {
            let table = predefined_encode_table(alphabet);
            let costs = PredefinedCosts::of_alphabet(alphabet);
            let code_count = usize::from(alphabet.largest_symbol()) + 1;
            let mut every_code = Vec::new();
            for code in 0..code_count {
                let mut counts = vec![0_u32; code_count];
                counts[code] = 3 + u32::try_from(code).unwrap();
                assert_eq!(
                    costs.cost_of(&counts),
                    fse_cost(table, &counts),
                    "{alphabet:?}"
                );
                every_code.push(counts[code]);
            }
            assert_eq!(costs.cost_of(&every_code), fse_cost(table, &every_code));
            let without_the_last = &every_code[..29];
            assert!(costs.cost_of(without_the_last).is_some());
            assert_eq!(
                costs.cost_of(without_the_last),
                fse_cost(table, without_the_last)
            );
        }
    }

    /// The previous block's predefined tables, repeated, give the same bitstream: only
    /// the mode byte says "repeat" instead of "predefined".
    #[test]
    fn neutral_repeating_the_predefined_tables_changes_only_the_mode_byte() {
        let sequences = varied_sequences(3);
        let mut fresh = Vec::new();
        write_sequences_section(
            &sequences,
            &SequenceTablesState::default(),
            &mut SequencesWorkspace::default(),
            &mut fresh,
        );
        let previous = SequenceTablesState {
            literals_lengths: Some(StoredTable::Predefined(predefined_encode_table(
                FseAlphabet::LiteralsLengths,
            ))),
            offsets: Some(StoredTable::Predefined(predefined_encode_table(
                FseAlphabet::Offsets,
            ))),
            match_lengths: Some(StoredTable::Predefined(predefined_encode_table(
                FseAlphabet::MatchLengths,
            ))),
        };
        let mut repeated = Vec::new();
        write_sequences_section(
            &sequences,
            &previous,
            &mut SequencesWorkspace::default(),
            &mut repeated,
        );
        assert_eq!(fresh[1], 0, "three predefined modes");
        assert_eq!(repeated[1], 0b1111_1100, "three repeat modes");
        assert_eq!(fresh[2..], repeated[2..]);
    }

    #[test]
    fn inverse_a_section_on_the_predefined_tables_decodes_to_its_sequences() {
        let sequences = varied_sequences(3);
        let mut section = Vec::new();
        let tables = write_sequences_section(
            &sequences,
            &SequenceTablesState::default(),
            &mut SequencesWorkspace::default(),
            &mut section,
        );
        assert!(matches!(tables.offsets, Some(StoredTable::Predefined(_))));
        assert_eq!(decoded(&section), expected(&sequences));
    }

    #[test]
    fn derived_each_predefined_table_is_built_once_and_kept() {
        for alphabet in SEQUENCE_ALPHABETS {
            let first = predefined_encode_table(alphabet);
            let second = predefined_encode_table(alphabet);
            assert!(std::ptr::eq(first, second), "{alphabet:?}");
        }
        let literals = predefined_encode_table(FseAlphabet::LiteralsLengths);
        let matches = predefined_encode_table(FseAlphabet::MatchLengths);
        assert!(!std::ptr::eq(literals, matches));
    }
}

/// Sections whose decoder has tables already.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod known_table_tests {
    use super::test_support::{decoded, expected, varied_sequences};
    use super::{
        CompressedTables, EncodedSequence, KnownTables, MOST_SEQUENCES_NOT_COUNTED,
        SequenceTablesState, SequencesWorkspace, StoredTable, THREE_REPEATED_TABLES, TableRules,
        write_sequences_section_with,
    };

    /// The bits of the offsets' mode (RFC 8878, 3.1.1.3.2.1).
    const OFFSETS_MODE: u8 = 0b0011_0000;

    fn section_with(
        known: KnownTables,
        sequences: &[EncodedSequence],
        previous: &SequenceTablesState,
    ) -> (Vec<u8>, Option<SequenceTablesState>) {
        let rules = TableRules {
            own: CompressedTables::Allowed,
            known,
        };
        let mut section = Vec::new();
        let mut workspace = SequencesWorkspace::default();
        let tables =
            write_sequences_section_with(rules, sequences, previous, &mut workspace, &mut section);
        (section, tables)
    }

    /// Tables that have the codes of [`varied_sequences`], as a dictionary would.
    fn known_tables() -> SequenceTablesState {
        let fresh = SequenceTablesState::default();
        let (_, tables) = section_with(KnownTables::Weighed, &varied_sequences(5_000), &fresh);
        tables.unwrap()
    }

    /// The modes follow the count, of one byte below 128 sequences.
    #[test]
    fn passing_few_sequences_take_the_known_tables() {
        let known = known_tables();
        for rule in [KnownTables::Taken, KnownTables::TakenForFew] {
            for count in [1, 2, 20, 32] {
                let (section, tables) = section_with(rule, &varied_sequences(count), &known);
                assert_eq!(section[1], THREE_REPEATED_TABLES, "{count} sequences");
                assert_eq!(tables, None, "{count} sequences");
            }
        }
    }

    /// The known offsets are all one: the others need a table of theirs.
    #[test]
    fn breaking_a_code_the_known_tables_lack_is_not_written_with_them() {
        let known = SequenceTablesState {
            offsets: Some(StoredTable::SingleSymbol(9)),
            ..known_tables()
        };
        for count in [2, 32, 33, 100] {
            let sequences = varied_sequences(count);
            let (section, tables) = section_with(KnownTables::Taken, &sequences, &known);
            assert_ne!(section[1] & OFFSETS_MODE, OFFSETS_MODE, "{count} sequences");
            assert_ne!(tables.unwrap().offsets, known.offsets, "{count} sequences");
        }
    }

    /// A frame without a dictionary has no table before its first block.
    #[test]
    fn neutral_without_known_tables_every_rule_writes_the_same_section() {
        let fresh = SequenceTablesState::default();
        for count in [0, 1, 32, 33, 400] {
            let sequences = varied_sequences(count);
            let (usual, _) = section_with(KnownTables::Weighed, &sequences, &fresh);
            for rule in [KnownTables::Taken, KnownTables::TakenForFew] {
                let (section, _) = section_with(rule, &sequences, &fresh);
                assert_eq!(section, usual, "{count} sequences");
            }
            if count > 0 {
                assert_eq!(decoded(&usual), expected(&sequences));
            }
        }
    }

    /// Past the few, one rule weighs as before.
    #[test]
    fn inverse_more_sequences_are_weighed_where_known_tables_are_for_few() {
        let known = known_tables();
        let one_more = u32::try_from(MOST_SEQUENCES_NOT_COUNTED).unwrap() + 1;
        for count in [one_more, 200, 2_000] {
            let sequences = varied_sequences(count);
            let (usual, _) = section_with(KnownTables::Weighed, &sequences, &known);
            let (section, _) = section_with(KnownTables::TakenForFew, &sequences, &known);
            assert_eq!(section, usual, "{count} sequences");
        }
    }

    /// Twice as many where the time of a message counts first: the next one is weighed.
    #[test]
    fn neutral_the_rule_for_speed_takes_them_for_twice_as_many() {
        assert_eq!(KnownTables::Weighed.most_sequences_not_counted(), 0);
        assert_eq!(
            KnownTables::WeighedToTheByte.most_sequences_not_counted(),
            0
        );
        let for_few = KnownTables::TakenForFew.most_sequences_not_counted();
        let for_speed = KnownTables::Taken.most_sequences_not_counted();
        assert_eq!((for_few, for_speed), (MOST_SEQUENCES_NOT_COUNTED, 64));
        // Tables that have every code, and code these badly.
        let known = known_tables();
        for (count, is_taken) in [(33, true), (64, true), (65, false)] {
            let of_one_kind = vec![
                EncodedSequence {
                    literals_length: 0,
                    match_length: 4,
                    offset_value: 300,
                };
                count
            ];
            let (section, tables) = section_with(KnownTables::Taken, &of_one_kind, &known);
            assert_eq!(tables.is_none(), is_taken, "{count} sequences");
            assert_eq!(section[1] == THREE_REPEATED_TABLES, is_taken);
        }
    }

    /// The sequences the known tables were made from keep them; as many of another kind, which these
    /// tables code badly, have their own.
    #[test]
    fn derived_known_tables_are_left_when_others_save_much_more() {
        let known = known_tables();
        let (usual_section, _) = section_with(KnownTables::Taken, &varied_sequences(100), &known);
        assert_eq!(usual_section[1], THREE_REPEATED_TABLES);
        let of_two_offsets: Vec<EncodedSequence> = varied_sequences(200)
            .into_iter()
            .zip([300, 40_000].into_iter().cycle())
            .map(|(sequence, offset_value)| EncodedSequence {
                offset_value,
                ..sequence
            })
            .collect();
        let (section, tables) = section_with(KnownTables::Taken, &of_two_offsets, &known);
        // The modes follow a count of two bytes.
        assert_eq!(section[2] & OFFSETS_MODE, 0b0010_0000);
        assert_ne!(tables.unwrap().offsets, known.offsets);
    }
}

/// Sections kept from describing tables of their own.
#[cfg(test)]
mod forbidden_table_tests {
    use super::test_support::{decoded, expected, varied_sequences};
    use super::{
        CompressedTables, EncodedSequence, KnownTables, SequenceTablesState, SequencesWorkspace,
        TableRules, write_sequences_section, write_sequences_section_with,
    };

    /// The second bit of each symbol type's mode is set for a written table and for a repeated one,
    /// the first for a single symbol and for a repeated table (RFC 8878, 3.1.1.3.2.1).
    const OFFSETS_MODE: u8 = 0b0011_0000;
    const WRITTEN_OFFSETS_TABLE: u8 = 0b0010_0000;
    const THREE_PREDEFINED_TABLES: u8 = 0;
    const THREE_REPEATED_TABLES: u8 = 0b1111_1100;
    /// Sequences enough for tables of their own to pay, whose count takes two bytes: the modes follow.
    const MANY: u32 = 3_000;
    const MODES: usize = 2;

    fn section_with(
        compressed_tables: CompressedTables,
        sequences: &[EncodedSequence],
        previous: &SequenceTablesState,
    ) -> (Vec<u8>, SequenceTablesState) {
        let mut section = Vec::new();
        let mut workspace = SequencesWorkspace::default();
        let rules = TableRules {
            own: compressed_tables,
            known: KnownTables::Weighed,
        };
        let tables =
            write_sequences_section_with(rules, sequences, previous, &mut workspace, &mut section);
        (section, tables.unwrap_or_else(|| previous.clone()))
    }

    #[test]
    fn passing_a_section_kept_from_its_own_tables_takes_the_predefined_ones() {
        let fresh = SequenceTablesState::default();
        let sequences = varied_sequences(MANY);
        let (section, _) = section_with(CompressedTables::Forbidden, &sequences, &fresh);
        assert_eq!(section[MODES], THREE_PREDEFINED_TABLES);
    }

    /// Offsets past half a gigabyte have a code the predefined table lacks.
    #[test]
    fn breaking_an_offset_no_predefined_table_has_still_gets_a_table() {
        let mut sequences = varied_sequences(3);
        sequences[1].offset_value = 1 << 29;
        let fresh = SequenceTablesState::default();
        let (section, _) = section_with(CompressedTables::Forbidden, &sequences, &fresh);
        assert_eq!(section[1] & OFFSETS_MODE, WRITTEN_OFFSETS_TABLE);
        assert_eq!(decoded(&section), expected(&sequences));
    }

    #[test]
    fn neutral_a_section_allowed_its_own_tables_is_the_usual_one() {
        let fresh = SequenceTablesState::default();
        let sequences = varied_sequences(MANY);
        let (section, _) = section_with(CompressedTables::Allowed, &sequences, &fresh);
        let mut usual = Vec::new();
        let mut workspace = SequencesWorkspace::default();
        write_sequences_section(&sequences, &fresh, &mut workspace, &mut usual);
        assert_eq!(section, usual);
        assert_ne!(section[MODES], THREE_PREDEFINED_TABLES);
    }

    #[test]
    fn inverse_a_section_without_its_own_tables_decodes_to_its_sequences() {
        let fresh = SequenceTablesState::default();
        for count in [1, 2, 60, MANY] {
            let sequences = varied_sequences(count);
            let (section, _) = section_with(CompressedTables::Forbidden, &sequences, &fresh);
            assert_eq!(decoded(&section), expected(&sequences), "{count} sequences");
        }
    }

    /// The tables of a dictionary, or of a block before, are not the block's own.
    #[test]
    fn derived_a_section_without_its_own_tables_repeats_those_before() {
        let fresh = SequenceTablesState::default();
        let sequences = varied_sequences(MANY);
        let (_, own) = section_with(CompressedTables::Allowed, &sequences, &fresh);
        let (section, kept) = section_with(CompressedTables::Forbidden, &sequences, &own);
        assert_eq!(section[MODES], THREE_REPEATED_TABLES);
        assert_eq!(kept, own);
    }
}

/// The sequences section's kept buffers, one-pass coding and masked extra bits.
#[cfg(test)]
mod workspace_tests {
    use super::test_support::{decoded, expected, varied_sequences};
    use super::{
        EncodedSequence, LITERALS_LENGTHS, LengthCodes, MATCH_LENGTHS, SMALLEST_MATCH_LENGTH_VALUE,
        SequenceTablesState, SequencesWorkspace, code_of, distribution_cost, fse_cost,
        write_sequences_section,
    };
    use crate::fse_encode::{FseEncodeTable, normalize_counts};
    use crate::sequences::{LITERALS_LENGTH_CODES, MATCH_LENGTH_CODES};

    /// The compressed-mode bits of each symbol type in a mode byte.
    const ALL_COMPRESSED_MODES: u8 = 0b1010_1000;

    fn written(sequences: &[EncodedSequence], workspace: &mut SequencesWorkspace) -> Vec<u8> {
        let mut section = Vec::new();
        write_sequences_section(
            sequences,
            &SequenceTablesState::default(),
            workspace,
            &mut section,
        );
        section
    }

    /// Other sequences than `varied_sequences`: short literals, long matches, near offsets.
    fn other_sequences(count: u32) -> Vec<EncodedSequence> {
        (0..count)
            .map(|index| EncodedSequence {
                literals_length: index % 5,
                match_length: 40 + (index * 31) % 900,
                offset_value: 1 + (index * 17) % 300,
            })
            .collect()
    }

    #[test]
    fn passing_a_large_block_on_written_tables_decodes_to_its_sequences() {
        let sequences = varied_sequences(3_000);
        let section = written(&sequences, &mut SequencesWorkspace::default());
        // The count takes two bytes; the mode byte follows.
        assert_eq!(section[2], ALL_COMPRESSED_MODES);
        assert_eq!(decoded(&section), expected(&sequences));
    }

    #[test]
    fn breaking_an_empty_block_writes_a_zero_count_and_keeps_the_previous_tables() {
        let mut workspace = SequencesWorkspace::default();
        let mut first = Vec::new();
        let previous = write_sequences_section(
            &varied_sequences(3_000),
            &SequenceTablesState::default(),
            &mut workspace,
            &mut first,
        );
        let mut empty = Vec::new();
        let kept = write_sequences_section(&[], &previous, &mut workspace, &mut empty);
        assert_eq!(empty, [0]);
        assert_eq!(kept, previous);
    }

    #[test]
    fn neutral_a_kept_workspace_writes_the_bytes_of_a_fresh_one() {
        let mut kept = SequencesWorkspace::default();
        written(&varied_sequences(3_000), &mut kept);
        let second = other_sequences(500);
        assert_eq!(
            written(&second, &mut kept),
            written(&second, &mut SequencesWorkspace::default())
        );
        assert_eq!(decoded(&written(&second, &mut kept)), expected(&second));
    }

    /// The value masked to its extra bits, as `write_extra_bits` writes it.
    fn masked(value: u32, lengths: &LengthCodes, counted_from: u32) -> u32 {
        let extra_bits = code_of(value, lengths).extra_bits;
        (value - counted_from) & ((1_u32 << extra_bits) - 1)
    }

    #[test]
    fn inverse_every_extra_bits_field_is_the_value_above_its_baseline() {
        for value in 0..=131_071 {
            let coded = code_of(value, &LITERALS_LENGTHS);
            assert_eq!(masked(value, &LITERALS_LENGTHS, 0), coded.extra_value);
        }
        for value in 3..=131_074 {
            let coded = code_of(value, &MATCH_LENGTHS);
            let counted_from = SMALLEST_MATCH_LENGTH_VALUE;
            assert_eq!(
                masked(value, &MATCH_LENGTHS, counted_from),
                coded.extra_value
            );
        }
    }

    #[test]
    fn derived_every_baseline_with_extra_bits_is_a_multiple_of_their_range() {
        for (baseline, extra_bits) in LITERALS_LENGTH_CODES {
            assert_eq!(
                baseline % (1 << extra_bits),
                0,
                "literals length {baseline}"
            );
        }
        for (baseline, extra_bits) in MATCH_LENGTH_CODES {
            let counted = baseline - SMALLEST_MATCH_LENGTH_VALUE;
            assert_eq!(counted % (1 << extra_bits), 0, "match length {baseline}");
        }
    }

    #[test]
    fn derived_a_distribution_is_priced_as_its_built_table() {
        for symbol_count in [2_u32, 9, 36, 53] {
            let counts: Vec<u32> = (0..symbol_count)
                .map(|symbol| 1 + (symbol * 7919) % 400)
                .collect();
            let distribution = normalize_counts(&counts, 9);
            let table = FseEncodeTable::from_distribution(&distribution);
            assert_eq!(
                distribution_cost(&distribution, &counts),
                fse_cost(&table, &counts)
            );
        }
    }
}

/// The sequences bitstream written into room sized to its bound.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod bounded_stream_tests {
    use super::test_support::{decoded, expected};
    use super::{
        BITSTREAM_TAIL_BYTES, EncodedSequence, LARGEST_SEQUENCE_BYTES, SequenceTablesState,
        SequencesWorkspace, code_sequences, encode_stream, write_sequences_section,
    };
    use crate::bit_writer::SliceBitWriter;

    /// Sequences whose fields all take their largest number of extra bits.
    fn largest_sequences(count: u32) -> Vec<EncodedSequence> {
        (0..count)
            .map(|index| EncodedSequence {
                literals_length: 131_071 - index % 2,
                match_length: 131_074 - index % 3,
                offset_value: (1 << 30) + index,
            })
            .collect()
    }

    #[test]
    fn derived_the_largest_sequences_fit_the_bound_of_the_sized_room() {
        let sequences = largest_sequences(200);
        let mut codes = Vec::new();
        code_sequences(&sequences, &mut codes);
        let mut workspace_output = Vec::new();
        let tables = write_sequences_section(
            &sequences,
            &SequenceTablesState::default(),
            &mut SequencesWorkspace::default(),
            &mut workspace_output,
        );
        let mut room = vec![0_u8; sequences.len() * LARGEST_SEQUENCE_BYTES + BITSTREAM_TAIL_BYTES];
        let mut writer = SliceBitWriter::new(&mut room);
        encode_stream(&sequences, &codes, &tables, &mut writer);
        assert!(writer.finish_with_end_mark().is_some());
        assert_eq!(decoded(&workspace_output), expected(&sequences));
    }
}

/// Sections whose symbol types have a single symbol, walked through the table that writes no
/// bit, and the extra bits read from masked slots.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod single_symbol_tests {
    use super::test_support::{decoded, expected};
    use super::{
        CODE_SLOTS, EncodedSequence, LITERALS_LENGTHS, MATCH_LENGTHS, SequenceTablesState,
        SequencesWorkspace, extra_bits_of, write_sequences_section,
    };
    use crate::sequences::{LITERALS_LENGTH_CODES, MATCH_LENGTH_CODES};

    /// The first byte after a sequence count below 128, which holds the three modes.
    const MODES_BYTE_INDEX: usize = 1;
    const SINGLE_SYMBOL_MODE: u8 = 1;

    fn section_of(sequences: &[EncodedSequence]) -> Vec<u8> {
        let mut section = Vec::new();
        write_sequences_section(
            sequences,
            &SequenceTablesState::default(),
            &mut SequencesWorkspace::default(),
            &mut section,
        );
        section
    }

    /// The literals length mode, then the offset's, then the match length's.
    fn modes(section: &[u8]) -> [u8; 3] {
        let modes_byte = section[MODES_BYTE_INDEX];
        [
            modes_byte >> 6,
            (modes_byte >> 4) & 0b11,
            (modes_byte >> 2) & 0b11,
        ]
    }

    #[test]
    fn passing_a_section_with_one_literals_length_decodes_back() {
        let sequences: Vec<EncodedSequence> = (0..100_u32)
            .map(|index| EncodedSequence {
                literals_length: 5,
                match_length: 3 + (index * 13) % 150,
                offset_value: 4 + (index * 977) % 60_000,
            })
            .collect();
        let section = section_of(&sequences);
        assert_eq!(modes(&section)[0], SINGLE_SYMBOL_MODE);
        assert_eq!(decoded(&section), expected(&sequences));
    }

    #[test]
    fn breaking_a_code_past_the_slots_reads_no_extra_bit_beyond_the_tables() {
        for code in 0..=u8::MAX {
            let slot_bits = extra_bits_of(code, &MATCH_LENGTHS);
            assert!(slot_bits <= 16, "code {code}");
        }
    }

    #[test]
    fn neutral_the_extra_bits_by_slot_are_the_specifications() {
        for (code, (_, extra_bits)) in LITERALS_LENGTH_CODES.iter().enumerate() {
            let code_byte = u8::try_from(code).unwrap();
            assert_eq!(
                extra_bits_of(code_byte, &LITERALS_LENGTHS),
                u32::from(*extra_bits)
            );
        }
        for (code, (_, extra_bits)) in MATCH_LENGTH_CODES.iter().enumerate() {
            let code_byte = u8::try_from(code).unwrap();
            assert_eq!(
                extra_bits_of(code_byte, &MATCH_LENGTHS),
                u32::from(*extra_bits)
            );
        }
    }

    /// Every symbol type single: no transition bit at all, and the decoder still reads
    /// each sequence back.
    #[test]
    fn inverse_a_section_of_three_single_symbols_decodes_back() {
        let sequences = vec![
            EncodedSequence {
                literals_length: 2,
                match_length: 4,
                offset_value: 1_000,
            };
            50
        ];
        let section = section_of(&sequences);
        assert_eq!(modes(&section), [SINGLE_SYMBOL_MODE; 3]);
        assert_eq!(decoded(&section), expected(&sequences));
    }

    #[test]
    fn derived_the_code_slots_are_a_power_of_two_covering_both_length_tables() {
        const { assert!(CODE_SLOTS.is_power_of_two()) };
        assert!(CODE_SLOTS >= LITERALS_LENGTH_CODES.len());
        assert!(CODE_SLOTS >= MATCH_LENGTH_CODES.len());
    }
}

/// One flush per sequence when its extra bits fit the group the transitions leave.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod one_flush_tests {
    use super::test_support::{decoded, expected, varied_sequences};
    use super::{
        EncodedSequence, LARGEST_SEQUENCE_BYTES, SequenceTablesState, SequencesWorkspace,
        code_sequences, write_extra_bits, write_sequences_section,
    };
    use crate::bit_writer::{BITS_PER_FLUSHED_GROUP, BitWriter};

    fn section_of(sequences: &[EncodedSequence]) -> Vec<u8> {
        let mut section = Vec::new();
        write_sequences_section(
            sequences,
            &SequenceTablesState::default(),
            &mut SequencesWorkspace::default(),
            &mut section,
        );
        section
    }

    /// The extra bits of `sequences`, written with a given room per group.
    fn extra_bits_stream(sequences: &[EncodedSequence], one_group_extra_bits: u32) -> Vec<u8> {
        let mut codes = Vec::new();
        code_sequences(sequences, &mut codes);
        let mut writer = BitWriter::with_capacity(64);
        for (sequence, sequence_codes) in sequences.iter().zip(&codes) {
            write_extra_bits(&mut writer, sequence, *sequence_codes, one_group_extra_bits);
        }
        writer.finish_with_end_mark()
    }

    /// The largest fields: literals and match lengths of 16 extra bits, an offset of 30.
    fn widest_sequences(count: u32) -> Vec<EncodedSequence> {
        (0..count)
            .map(|index| EncodedSequence {
                literals_length: 65_536 + index,
                match_length: 65_539 + index,
                offset_value: (1 << 30) + index,
            })
            .collect()
    }

    #[test]
    fn passing_sequences_of_few_extra_bits_decode_back() {
        let sequences = varied_sequences(3_000);
        assert_eq!(decoded(&section_of(&sequences)), expected(&sequences));
    }

    /// Extra bits that pass the group are split by a second flush: the decoder still
    /// reads every sequence back.
    #[test]
    fn breaking_extra_bits_past_the_group_take_a_second_flush() {
        let sequences = widest_sequences(500);
        assert_eq!(decoded(&section_of(&sequences)), expected(&sequences));
    }

    /// Flushing is invisible in the stream: one flush or two, the same bytes.
    #[test]
    fn neutral_one_flush_or_two_write_the_same_bytes() {
        let sequences = varied_sequences(2_000);
        let one_flush = extra_bits_stream(&sequences, BITS_PER_FLUSHED_GROUP);
        let two_flushes = extra_bits_stream(&sequences, 0);
        assert_eq!(one_flush, two_flushes);
    }

    #[test]
    fn inverse_widest_and_varied_sequences_mixed_decode_back() {
        let mut sequences = varied_sequences(400);
        for (index, widest) in widest_sequences(400).into_iter().enumerate() {
            sequences.insert(2 * index, widest);
        }
        assert_eq!(decoded(&section_of(&sequences)), expected(&sequences));
    }

    /// The widest sequences still fit the room the sliced writer is given per sequence.
    #[test]
    fn derived_the_widest_sequence_fits_its_proven_room() {
        let sequences = widest_sequences(1);
        let stream = extra_bits_stream(&sequences, 0);
        assert!(stream.len() <= LARGEST_SEQUENCE_BYTES);
    }
}

/// The entropy bound that spares the normalization of tables that cannot win (small inputs).
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::cast_precision_loss,
    reason = "a failure is the test failure, with its location"
)]
mod entropy_bound_tests {
    use super::test_support::{decoded, expected, varied_sequences};
    use super::{
        COST_UNITS_PER_BIT, CompressedTables, SequenceTablesState, SequencesWorkspace, TableChoice,
        choose_table, compressed_cannot_win, distribution_cost, fse_cost, predefined_encode_table,
        smallest_written_table_units, write_sequences_section,
    };
    use crate::fse::{FseAlphabet, predefined_distribution};
    use crate::fse_encode::{append_distribution, normalize_counts};

    const SEQUENCE_ALPHABETS: [(FseAlphabet, usize); 3] = [
        (FseAlphabet::LiteralsLengths, 36),
        (FseAlphabet::Offsets, 29),
        (FseAlphabet::MatchLengths, 53),
    ];

    /// Counts of `total` sequences over the alphabet's first `present` codes, drawn by a
    /// xorshift generator with a skew set by `seed`.
    fn random_counts(alphabet_size: usize, present: usize, total: u32, seed: u64) -> Vec<u32> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut counts = vec![0_u32; alphabet_size];
        for _ in 0..total {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let first_draw = usize::try_from(state % present as u64).unwrap();
            let second_draw = usize::try_from((state >> 32) % present as u64).unwrap();
            counts[first_draw.min(second_draw)] += 1;
        }
        counts
    }

    /// A written table's full price, as `choose_table` computes it.
    fn written_table_units(counts: &[u32], alphabet: FseAlphabet) -> u64 {
        let distribution = normalize_counts(counts, alphabet.largest_accuracy_log());
        let mut description = Vec::new();
        append_distribution(&distribution, &mut description);
        let description_units = description.len() as u64 * 8 * u64::from(COST_UNITS_PER_BIT);
        distribution_cost(&distribution, counts).unwrap() + description_units
    }

    /// The choice the full pricing makes: the predefined table, or the written one when
    /// strictly cheaper (no previous table).
    fn fully_priced_mode(counts: &[u32], alphabet: FseAlphabet) -> u8 {
        let predefined_units =
            fse_cost(predefined_encode_table(alphabet), counts).unwrap_or(u64::MAX);
        if written_table_units(counts, alphabet) < predefined_units {
            2
        } else {
            0
        }
    }

    fn chosen_mode(counts: &[u32], alphabet: FseAlphabet) -> u8 {
        let mut description = Vec::new();
        let choice = choose_table(
            counts,
            alphabet,
            None,
            CompressedTables::Allowed,
            &mut description,
        );
        choice.mode_bits()
    }

    /// A section of a few sequences counted as the predefined distribution of literals
    /// lengths shares its states (codes 0 to 31): the written table is never priced, and
    /// the predefined one is chosen.
    #[test]
    fn passing_a_few_sequences_spread_as_the_predefined_table_skip_the_written_one() {
        let predefined = predefined_distribution(FseAlphabet::LiteralsLengths);
        let mut counts = vec![0_u32; 36];
        for (count, probability) in counts.iter_mut().zip(predefined.probabilities()) {
            *count = u32::try_from(*probability).unwrap_or(0);
        }
        let predefined_units = fse_cost(
            predefined_encode_table(FseAlphabet::LiteralsLengths),
            &counts,
        )
        .unwrap();
        assert!(compressed_cannot_win(&counts, predefined_units));
        assert_eq!(chosen_mode(&counts, FseAlphabet::LiteralsLengths), 0);
    }

    /// A long skewed section is priced and written: the bound never refuses a table that
    /// wins.
    #[test]
    fn breaking_a_long_skewed_section_is_still_written() {
        let mut counts = vec![0_u32; 36];
        counts[20] = 3_000;
        counts[3] = 40;
        counts[30] = 12;
        let predefined_units = fse_cost(
            predefined_encode_table(FseAlphabet::LiteralsLengths),
            &counts,
        )
        .unwrap();
        assert!(!compressed_cannot_win(&counts, predefined_units));
        assert!(matches!(
            choose_table(
                &counts,
                FseAlphabet::LiteralsLengths,
                None,
                CompressedTables::Allowed,
                &mut Vec::new()
            ),
            TableChoice::Compressed(_)
        ));
    }

    /// The bound changes no choice: the mode is the full pricing's on sections of 2 to
    /// 3 000 sequences.
    #[test]
    fn neutral_the_choice_is_the_full_pricings() {
        let mut seed = 1;
        for (alphabet, alphabet_size) in SEQUENCE_ALPHABETS {
            for total in [2, 5, 20, 60, 200, 1_000, 3_000] {
                for present in [2, 4, 9, alphabet_size] {
                    seed += 1;
                    let counts = random_counts(alphabet_size, present, total, seed);
                    if counts.iter().filter(|count| **count > 0).count() < 2 {
                        continue;
                    }
                    assert_eq!(
                        chosen_mode(&counts, alphabet),
                        fully_priced_mode(&counts, alphabet),
                        "{alphabet:?} {total} {present}"
                    );
                }
            }
        }
    }

    /// Sections of a few sequences, whose tables the bound may skip, decode back.
    #[test]
    fn inverse_short_sections_decode_back() {
        for count in [1, 2, 3, 7, 20, 64] {
            let sequences = varied_sequences(count);
            let mut section = Vec::new();
            write_sequences_section(
                &sequences,
                &SequenceTablesState::default(),
                &mut SequencesWorkspace::default(),
                &mut section,
            );
            assert_eq!(decoded(&section), expected(&sequences), "{count} sequences");
        }
    }

    /// The bound is a bound: never above a written table's full price (Gibbs'
    /// inequality, less the truncation of each state's price).
    #[test]
    fn derived_the_bound_never_passes_a_written_tables_price() {
        let mut seed = 1_000;
        for (alphabet, alphabet_size) in SEQUENCE_ALPHABETS {
            for total in [2, 3, 10, 33, 150, 700, 4_000, 20_000] {
                for present in [2, 3, 6, 17, alphabet_size] {
                    seed += 1;
                    let counts = random_counts(alphabet_size, present, total, seed);
                    if counts.iter().filter(|count| **count > 0).count() < 2 {
                        continue;
                    }
                    let bound = smallest_written_table_units(&counts).unwrap();
                    let price = written_table_units(&counts, alphabet) as f64;
                    assert!(
                        bound <= price,
                        "{alphabet:?} {total} {present}: {bound} > {price}"
                    );
                }
            }
        }
    }
}

/// The codes, the extra bits and the counts of a block, found in one pass over pairs.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod coding_pass_tests {
    use super::test_support::varied_sequences;
    use super::{
        EncodedSequence, LITERALS_LENGTHS, MATCH_LENGTHS, code_sequences, codes_of, extra_bits_of,
        sequence_codes,
    };

    fn with_lengths(literals_length: u32, match_length: u32) -> EncodedSequence {
        EncodedSequence {
            literals_length,
            match_length,
            offset_value: 1 + literals_length,
        }
    }

    /// Every length a block can hold: the codes of the tables, the extra bits as many as theirs.
    #[test]
    fn passing_every_length_has_its_code_and_extra_bits() {
        for length in 0..=131_071 {
            let sequence = with_lengths(length, length + 3);
            let codes = codes_of(&sequence);
            let found = (codes.literals_length, codes.offset, codes.match_length);
            assert_eq!(found, sequence_codes(&sequence), "length {length}");
            let extra_bit_count = extra_bits_of(codes.literals_length, &LITERALS_LENGTHS)
                + extra_bits_of(codes.match_length, &MATCH_LENGTHS)
                + u32::from(codes.offset);
            assert_eq!(u32::from(codes.extra_bit_count), extra_bit_count);
        }
    }

    /// The most extra bits a sequence can have: 63, that one word still holds.
    #[test]
    fn breaking_the_widest_fields_fit_one_word() {
        let widest = EncodedSequence {
            literals_length: 131_071,
            match_length: 131_074,
            offset_value: u32::MAX,
        };
        let codes = codes_of(&widest);
        assert_eq!(codes.extra_bit_count, 63);
        assert_eq!(codes.extra_bits, u64::MAX >> 1);
    }

    #[test]
    fn neutral_a_workspace_used_before_gives_the_codes_of_a_new_one() {
        let mut used = Vec::new();
        code_sequences(&varied_sequences(900), &mut used);
        for count in [0, 1, 2, 7, 400] {
            let sequences = varied_sequences(count);
            let mut new = Vec::new();
            code_sequences(&sequences, &mut new);
            code_sequences(&sequences, &mut used);
            assert_eq!(used, new);
        }
    }

    /// The values are read back from the extra bits, the literals length's lowest.
    #[test]
    fn inverse_the_extra_bits_hold_the_low_bits_of_each_value() {
        for sequence in varied_sequences(2_000) {
            let codes = codes_of(&sequence);
            let mut left = codes.extra_bits;
            let fields = [
                (
                    sequence.literals_length,
                    extra_bits_of(codes.literals_length, &LITERALS_LENGTHS),
                ),
                (
                    sequence.match_length - 3,
                    extra_bits_of(codes.match_length, &MATCH_LENGTHS),
                ),
                (sequence.offset_value, u32::from(codes.offset)),
            ];
            for (value, bit_count) in fields {
                let mask = (1_u64 << bit_count) - 1;
                assert_eq!(left & mask, u64::from(value) & mask);
                left >>= bit_count;
            }
            assert_eq!(left, 0);
        }
    }

    #[test]
    fn derived_the_counts_are_those_of_the_codes_one_by_one() {
        for count in [1, 2, 3, 1_000, 1_001] {
            let sequences = varied_sequences(count);
            let mut codes = Vec::new();
            let counts = code_sequences(&sequences, &mut codes);
            let mut expected = ([0; 36], [0; 32], [0; 53]);
            for sequence in &sequences {
                let (literals_length, offset, match_length) = sequence_codes(sequence);
                expected.0[usize::from(literals_length)] += 1;
                expected.1[usize::from(offset)] += 1;
                expected.2[usize::from(match_length)] += 1;
            }
            let found = (
                counts.literals_lengths,
                counts.offsets,
                counts.match_lengths,
            );
            assert_eq!(found, expected, "{count} sequences");
            assert_eq!(codes.len(), sequences.len());
        }
    }
}

/// Tables made where a guess promises that they pay, against those made and priced every time.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod promising_table_tests {
    use super::test_support::{decoded, expected, varied_sequences};
    use super::{
        CompressedTables, EncodedSequence, FEWEST_SEQUENCES_WITH_THEIR_TABLES, KnownTables,
        MOST_SEQUENCES_GUESSED, SequenceTablesState, SequencesWorkspace, THREE_PREDEFINED_TABLES,
        TableRules, TableTrial, write_sequences_section_with,
    };

    /// Lengths and offsets of a few codes, as messages have them, `spread` making them more varied.
    fn sequences_of(count: usize, spread: u32, seed: u32) -> Vec<EncodedSequence> {
        let mut state = seed | 1;
        let mut next = |bound: u32| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 12) % bound
        };
        (0..count)
            .map(|_| EncodedSequence {
                literals_length: next(1 + spread),
                match_length: 3 + next(2 + spread),
                offset_value: 4 + next(1 + 40 * spread),
            })
            .collect()
    }

    fn section_with(
        own: CompressedTables,
        sequences: &[EncodedSequence],
        previous: &SequenceTablesState,
    ) -> (Vec<u8>, SequenceTablesState) {
        let mut section = Vec::new();
        let mut workspace = SequencesWorkspace::default();
        let rules = TableRules {
            own,
            known: KnownTables::Weighed,
        };
        let tables =
            write_sequences_section_with(rules, sequences, previous, &mut workspace, &mut section);
        (section, tables.unwrap_or_else(|| previous.clone()))
    }

    fn after_nothing(own: CompressedTables, sequences: &[EncodedSequence]) -> Vec<u8> {
        section_with(own, sequences, &SequenceTablesState::default()).0
    }

    /// The modes follow the count, of one byte below 128 sequences.
    #[test]
    fn passing_few_sequences_have_the_three_predefined_tables() {
        for count in [1, 6, 9, 12, FEWEST_SEQUENCES_WITH_THEIR_TABLES - 1] {
            for sequences in [sequences_of(count, 20, 1), sequences_of(count, 60, 2)] {
                let section = after_nothing(CompressedTables::WherePromising, &sequences);
                assert_eq!(section[1], THREE_PREDEFINED_TABLES, "{count} sequences");
                assert_eq!(decoded(&section), expected(&sequences));
            }
        }
    }

    /// Few sequences that all have one offset: its table takes a byte, and they no bit. One alone is not
    /// worth that byte.
    #[test]
    fn passing_few_sequences_with_a_code_in_common_have_its_table() {
        const OFFSETS_MODE: u8 = 0b0011_0000;
        const SINGLE_SYMBOL: u8 = 0b0001_0000;
        for count in 1..FEWEST_SEQUENCES_WITH_THEIR_TABLES {
            let mut sequences = sequences_of(count, 60, 2);
            for sequence in &mut sequences {
                sequence.offset_value = 300;
            }
            let section = after_nothing(CompressedTables::WherePromising, &sequences);
            let has_its_table = section[1] & OFFSETS_MODE == SINGLE_SYMBOL;
            assert_eq!(has_its_table, count > 1, "{count} sequences");
            assert_eq!(decoded(&section), expected(&sequences));
        }
    }

    /// Offsets past half a gigabyte have a code the predefined table lacks: they get a table, and a
    /// section past the count of the few is guessed about no more.
    #[test]
    fn breaking_an_offset_no_predefined_table_has_still_gets_a_table() {
        for count in [2, 15, 16, 200] {
            let mut sequences = varied_sequences(count);
            sequences[1].offset_value = 1 << 29;
            let section = after_nothing(CompressedTables::WherePromising, &sequences);
            assert_eq!(decoded(&section), expected(&sequences), "{count} sequences");
        }
    }

    #[test]
    fn neutral_past_the_guessed_count_every_table_is_priced() {
        for spread in [1, 9, 60, 700] {
            let sequences = sequences_of(MOST_SEQUENCES_GUESSED + 1, spread, spread);
            let guessed = after_nothing(CompressedTables::WherePromising, &sequences);
            let priced = after_nothing(CompressedTables::Allowed, &sequences);
            assert_eq!(guessed, priced);
        }
    }

    /// The tables of the block before are still weighed: a second block like the first repeats them.
    #[test]
    fn neutral_the_tables_of_the_block_before_are_still_repeated() {
        const THREE_REPEATED_TABLES: u8 = 0b1111_1100;
        let fresh = SequenceTablesState::default();
        let (_, tables) = section_with(CompressedTables::Allowed, &varied_sequences(3_000), &fresh);
        for count in [10, 100] {
            let sequences = varied_sequences(count);
            let (section, kept) =
                section_with(CompressedTables::WherePromising, &sequences, &tables);
            assert_eq!(section[1], THREE_REPEATED_TABLES, "{count} sequences");
            assert_eq!(kept, tables);
        }
    }

    #[test]
    fn inverse_every_section_is_read_back() {
        for count in [1, 15, 16, 17, 60, 300, 1_024, 1_025] {
            for spread in [1, 4, 20, 90, 2_000] {
                let sequences = sequences_of(count, spread, spread * 7);
                let section = after_nothing(CompressedTables::WherePromising, &sequences);
                assert_eq!(decoded(&section), expected(&sequences));
            }
        }
    }

    /// No guess for a section without sequences; a table that hardly promises to pay is priced first.
    #[test]
    fn neutral_only_a_guess_far_under_the_best_cost_is_not_checked() {
        let saving = TableTrial::SURE_SAVING_UNITS;
        let trial = |guess| TableTrial::by_guess(guess, 100_000);
        assert_eq!(trial(None), TableTrial::Skipped);
        assert_eq!(trial(Some(100_000)), TableTrial::Skipped);
        assert_eq!(trial(Some(99_999)), TableTrial::Priced);
        assert_eq!(trial(Some(100_000 - saving)), TableTrial::Priced);
        assert_eq!(trial(Some(100_000 - saving - 1)), TableTrial::Sure);
    }

    /// A table is left out when it would save two bytes at most, or as many more as the guess is wrong:
    /// all the sections together are less than a fiftieth larger.
    #[test]
    fn derived_the_guess_costs_few_bytes() {
        let mut totals = (0, 0);
        for count in [16, 30, 50, 100, 250, 600] {
            for spread in [1, 4, 20, 90, 2_000] {
                for seed in 0..5 {
                    let sequences = sequences_of(count, spread, seed * 31 + spread);
                    let guessed = after_nothing(CompressedTables::WherePromising, &sequences).len();
                    let priced = after_nothing(CompressedTables::Allowed, &sequences).len();
                    assert!(
                        guessed <= priced + 3 * 8,
                        "{count} {spread}: {guessed} {priced}"
                    );
                    totals = (totals.0 + guessed, totals.1 + priced);
                }
            }
        }
        assert!(totals.0 * 50 <= totals.1 * 51, "{totals:?}");
    }
}
