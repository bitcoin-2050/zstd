// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The sequences section of a compressed block (RFC 8878, 3.1.1.3.2) and
//! the repeat offsets (RFC 8878, 3.1.1.5).

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::fmt;
use core::hint::select_unpredictable;

use crate::bits::{BITS_AVAILABLE_AFTER_REFILL, BackwardBitReader, BackwardBits, BitstreamError};
use crate::fse::{
    FseAlphabet, FseDecodeEntry, FseDecodeTable, FseError, NormalizedDistribution, SpreadScratch,
    read_predefined_table, visit_state_entries_with,
};
use crate::shared::Arc;
use crate::step_words::{StepRows, StepWord};

/// A match is at least 3 bytes long (match length code 0 is 3), so a block of
/// `Block_Maximum_Size` bytes holds at most a third as many sequences.
pub(crate) const SMALLEST_MATCH_LENGTH: usize = 3;

/// `Number_of_Sequences` thresholds.
const ONE_BYTE_COUNT_LIMIT: u8 = 128;
const THREE_BYTE_COUNT_MARKER: u8 = 255;
const THREE_BYTE_COUNT_BASE: usize = 0x7F00;
const TWO_BYTE_COUNT_HIGH_OFFSET: u8 = 0x80;
/// The two low bits of the modes byte are reserved and must be zero.
const RESERVED_MODE_BITS_MASK: u8 = 0b11;
const LITERALS_LENGTHS_MODE_SHIFT: u32 = 6;
const OFFSETS_MODE_SHIFT: u32 = 4;
const MATCH_LENGTHS_MODE_SHIFT: u32 = 2;
const MODE_MASK: u8 = 0b11;

/// The starting repeat offsets of a frame without dictionary.
pub(crate) const INITIAL_REPEAT_OFFSETS: [u32; 3] = [1, 4, 8];

/// `(Baseline, Number_of_Bits)` of literals length codes 0 to 35.
pub(crate) const LITERALS_LENGTH_CODES: [(u32, u8); 36] = [
    (0, 0),
    (1, 0),
    (2, 0),
    (3, 0),
    (4, 0),
    (5, 0),
    (6, 0),
    (7, 0),
    (8, 0),
    (9, 0),
    (10, 0),
    (11, 0),
    (12, 0),
    (13, 0),
    (14, 0),
    (15, 0),
    (16, 1),
    (18, 1),
    (20, 1),
    (22, 1),
    (24, 2),
    (28, 2),
    (32, 3),
    (40, 3),
    (48, 4),
    (64, 6),
    (128, 7),
    (256, 8),
    (512, 9),
    (1024, 10),
    (2048, 11),
    (4096, 12),
    (8192, 13),
    (16384, 14),
    (32768, 15),
    (65536, 16),
];

/// `(Baseline, Number_of_Bits)` of match length codes 0 to 52.
pub(crate) const MATCH_LENGTH_CODES: [(u32, u8); 53] = [
    (3, 0),
    (4, 0),
    (5, 0),
    (6, 0),
    (7, 0),
    (8, 0),
    (9, 0),
    (10, 0),
    (11, 0),
    (12, 0),
    (13, 0),
    (14, 0),
    (15, 0),
    (16, 0),
    (17, 0),
    (18, 0),
    (19, 0),
    (20, 0),
    (21, 0),
    (22, 0),
    (23, 0),
    (24, 0),
    (25, 0),
    (26, 0),
    (27, 0),
    (28, 0),
    (29, 0),
    (30, 0),
    (31, 0),
    (32, 0),
    (33, 0),
    (34, 0),
    (35, 1),
    (37, 1),
    (39, 1),
    (41, 1),
    (43, 2),
    (47, 2),
    (51, 3),
    (59, 3),
    (67, 4),
    (83, 4),
    (99, 5),
    (131, 7),
    (259, 8),
    (515, 9),
    (1027, 10),
    (2051, 11),
    (4099, 12),
    (8195, 13),
    (16387, 14),
    (32771, 15),
    (65539, 16),
];

/// How the table of one symbol type is given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CompressionMode {
    /// The predefined distribution.
    Predefined,
    /// One symbol for every sequence.
    Rle,
    /// A distribution written in the block.
    FseCompressed,
    /// The table of the previous block with sequences (or of the dictionary).
    Repeat,
}

impl CompressionMode {
    /// Whether a section in this mode replaces the frame's table.
    fn table_change(self) -> TableChange {
        match self {
            CompressionMode::Repeat => TableChange::Kept,
            CompressionMode::Predefined | CompressionMode::Rle | CompressionMode::FseCompressed => {
                TableChange::Replaced
            }
        }
    }

    fn from_bits(bits: u8) -> CompressionMode {
        match bits & MODE_MASK {
            0 => CompressionMode::Predefined,
            1 => CompressionMode::Rle,
            2 => CompressionMode::FseCompressed,
            _ => CompressionMode::Repeat,
        }
    }
}

/// Why a sequences section is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SequencesError {
    /// The section is shorter than its header or tables.
    Truncated,
    /// Bytes follow a sequence count of zero (reference at `zstd@5a241e6`,
    /// "extraneous data present in the Sequences section").
    BytesAfterZeroSequences,
    /// More sequences than a block can hold (each regenerates at least 3 bytes).
    TooManySequences {
        /// Sequences announced.
        sequence_count: usize,
        /// The most a block of this frame can hold.
        largest: usize,
    },
    /// The reserved bits of the modes byte are not zero.
    ReservedModeBits,
    /// An RLE symbol beyond its alphabet.
    RleSymbolOutOfRange {
        /// The alphabet.
        alphabet: FseAlphabet,
        /// The symbol.
        symbol: u8,
    },
    /// `Repeat_Mode` with no previous table in the frame or dictionary.
    MissingRepeatTable {
        /// The alphabet.
        alphabet: FseAlphabet,
    },
    /// A distribution is refused.
    Table(FseError),
    /// The bitstream cannot be read.
    Bitstream(BitstreamError),
    /// The bitstream is not consumed exactly by the sequences.
    BitstreamNotExactlyConsumed,
    /// A decoded symbol has no code entry (a table outside its alphabet). Not reachable: every
    /// table holds symbols of its alphabet only, and `(1 << 31) + extra` fits a `u32`. Kept as
    /// a typed refusal where a broken invariant would otherwise give a wrong output silently.
    CodeOutOfRange,
    /// A repeat offset resolves to zero (`Repeated_Offset1 - 1` with offset 1).
    ZeroOffset,
}

impl fmt::Display for SequencesError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SequencesError::Truncated => write!(formatter, "sequences section truncated"),
            SequencesError::BytesAfterZeroSequences => {
                write!(formatter, "bytes after a sequence count of zero")
            }
            SequencesError::TooManySequences {
                sequence_count,
                largest,
            } => write!(
                formatter,
                "{sequence_count} sequences, a block holds at most {largest}"
            ),
            SequencesError::ReservedModeBits => write!(formatter, "reserved mode bits set"),
            SequencesError::RleSymbolOutOfRange { alphabet, symbol } => {
                write!(
                    formatter,
                    "RLE symbol {symbol} out of the {alphabet:?} alphabet"
                )
            }
            SequencesError::MissingRepeatTable { alphabet } => {
                write!(
                    formatter,
                    "repeat mode without a previous {alphabet:?} table"
                )
            }
            SequencesError::Table(error) => write!(formatter, "sequences: {error}"),
            SequencesError::Bitstream(error) => write!(formatter, "sequences bitstream: {error}"),
            SequencesError::BitstreamNotExactlyConsumed => {
                write!(formatter, "sequences bitstream not consumed exactly")
            }
            SequencesError::CodeOutOfRange => write!(formatter, "sequence code out of range"),
            SequencesError::ZeroOffset => write!(formatter, "repeat offset resolves to zero"),
        }
    }
}

impl core::error::Error for SequencesError {}

impl From<FseError> for SequencesError {
    fn from(error: FseError) -> SequencesError {
        SequencesError::Table(error)
    }
}

/// One decoded sequence, its offset already resolved against the repeat offsets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Sequence {
    /// Literals copied before the match.
    pub literals_length: u32,
    /// Bytes copied by the match.
    pub match_length: u32,
    /// Distance back to the match, at least 1.
    pub offset: u32,
}

/// The three tables a frame carries from block to block for `Repeat_Mode`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct SequenceTables {
    /// Literals length codes.
    pub literals_lengths: Option<FseDecodeTable>,
    /// Offset codes.
    pub offsets: Option<FseDecodeTable>,
    /// Match length codes.
    pub match_lengths: Option<FseDecodeTable>,
}

impl SequenceTables {
    /// Makes these the tables a frame starts with: copies of `source`'s, or none.
    pub(crate) fn start_from(&mut self, source: Option<&SequenceTables>) {
        let pairs = [
            (
                &mut self.literals_lengths,
                source.and_then(|tables| tables.literals_lengths.as_ref()),
            ),
            (
                &mut self.offsets,
                source.and_then(|tables| tables.offsets.as_ref()),
            ),
            (
                &mut self.match_lengths,
                source.and_then(|tables| tables.match_lengths.as_ref()),
            ),
        ];
        for (table, starting_table) in pairs {
            match starting_table {
                Some(starting_table) => replace_table_with(table, starting_table),
                None => *table = None,
            }
        }
    }
}

/// Decodes the sequences section `section` into `sequences`, updating the repeat tables
/// and the repeat offsets.
///
/// # Errors
///
/// Any [`SequencesError`].
#[cfg(test)]
pub(crate) fn decode_sequences_section(
    section: &[u8],
    block_maximum_bytes: usize,
    tables: &mut SequenceTables,
    repeat_offsets: &mut [u32; 3],
    sequences: &mut Vec<Sequence>,
) -> Result<(), SequencesError> {
    sequences.clear();
    let head = read_section_head(section, block_maximum_bytes, tables)?;
    decode_bitstream(&head, tables, repeat_offsets, sequences)
}

/// What comes before a sequences section's bitstream: the sequence count, then the
/// modes and tables, already read into the frame's tables.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SectionHead<'section> {
    /// `Number_of_Sequences`.
    pub(crate) sequence_count: usize,
    /// The FSE bitstream; empty when there is no sequence.
    pub(crate) bitstream: &'section [u8],
    /// Which of the frame's tables the section replaced.
    pub(crate) changes: TableChanges,
}

/// Whether a section replaced one of the frame's tables or repeated it (`Repeat_Mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TableChange {
    /// The previous table is used again.
    Kept,
    /// A new table (predefined, RLE or described) replaces it.
    Replaced,
}

/// The change of each of the three tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TableChanges {
    pub(crate) literals_lengths: TableChange,
    pub(crate) offsets: TableChange,
    pub(crate) match_lengths: TableChange,
}

impl TableChanges {
    /// No table changed (a section without sequences reads none).
    pub(crate) const NONE: TableChanges = TableChanges {
        literals_lengths: TableChange::Kept,
        offsets: TableChange::Kept,
        match_lengths: TableChange::Kept,
    };
    /// Every table changed (what a decoder that knows nothing of them must assume).
    pub(crate) const ALL: TableChanges = TableChanges {
        literals_lengths: TableChange::Replaced,
        offsets: TableChange::Replaced,
        match_lengths: TableChange::Replaced,
    };
}

/// Reads the sequence count and, when there are sequences, the modes and the tables
/// (which replace or repeat the frame's tables).
///
/// # Errors
///
/// [`SequencesError::Truncated`], [`SequencesError::BytesAfterZeroSequences`],
/// [`SequencesError::TooManySequences`], or the refusal of a table.
pub(crate) fn read_section_head<'section>(
    section: &'section [u8],
    block_maximum_bytes: usize,
    tables: &mut SequenceTables,
) -> Result<SectionHead<'section>, SequencesError> {
    let (sequence_count, count_bytes) = read_sequence_count(section)?;
    let after_count = section.get(count_bytes..).unwrap_or_default();
    if sequence_count == 0 {
        if !after_count.is_empty() {
            return Err(SequencesError::BytesAfterZeroSequences);
        }
        return Ok(SectionHead {
            sequence_count,
            bitstream: &[],
            changes: TableChanges::NONE,
        });
    }
    let largest = block_maximum_bytes / SMALLEST_MATCH_LENGTH;
    if sequence_count > largest {
        return Err(SequencesError::TooManySequences {
            sequence_count,
            largest,
        });
    }
    let (bitstream, changes) = read_tables(after_count, tables)?;
    Ok(SectionHead {
        sequence_count,
        bitstream,
        changes,
    })
}

/// Decodes the bitstream of a section whose head is read: every sequence, its offset
/// resolved, into `sequences` (the exact path of the decoder).
///
/// # Errors
///
/// [`SequencesError::MissingRepeatTable`], [`SequencesError::Bitstream`],
/// [`SequencesError::ZeroOffset`] or [`SequencesError::BitstreamNotExactlyConsumed`].
pub(crate) fn decode_bitstream(
    head: &SectionHead<'_>,
    tables: &SequenceTables,
    repeat_offsets: &mut [u32; 3],
    sequences: &mut Vec<Sequence>,
) -> Result<(), SequencesError> {
    sequences.clear();
    if head.sequence_count == 0 {
        return Ok(());
    }
    sequences.reserve_exact(head.sequence_count);
    let decoding = SequenceDecoding::fold(tables)?;
    decoding.decode_all(
        head.bitstream,
        head.sequence_count,
        repeat_offsets,
        sequences,
    )
}

fn table_of(
    table: Option<&FseDecodeTable>,
    alphabet: FseAlphabet,
) -> Result<&FseDecodeTable, SequencesError> {
    table.ok_or(SequencesError::MissingRepeatTable { alphabet })
}

fn read_sequence_count(section: &[u8]) -> Result<(usize, usize), SequencesError> {
    let Some(&first_byte) = section.first() else {
        return Err(SequencesError::Truncated);
    };
    if first_byte < ONE_BYTE_COUNT_LIMIT {
        return Ok((usize::from(first_byte), 1));
    }
    if first_byte < THREE_BYTE_COUNT_MARKER {
        let Some(&second_byte) = section.get(1) else {
            return Err(SequencesError::Truncated);
        };
        let count =
            (usize::from(first_byte - TWO_BYTE_COUNT_HIGH_OFFSET) << 8) + usize::from(second_byte);
        return Ok((count, 2));
    }
    let Some(&[low_byte, high_byte]) = section.get(1..3).and_then(|bytes| bytes.first_chunk::<2>())
    else {
        return Err(SequencesError::Truncated);
    };
    let count = usize::from(low_byte) + (usize::from(high_byte) << 8) + THREE_BYTE_COUNT_BASE;
    Ok((count, 3))
}

/// Reads the modes byte and the three tables (in the order literals lengths, offsets,
/// match lengths); returns the bitstream that follows.
fn read_tables<'section>(
    bytes: &'section [u8],
    tables: &mut SequenceTables,
) -> Result<(&'section [u8], TableChanges), SequencesError> {
    let Some((&modes_byte, mut remaining)) = bytes.split_first() else {
        return Err(SequencesError::Truncated);
    };
    if modes_byte & RESERVED_MODE_BITS_MASK != 0 {
        return Err(SequencesError::ReservedModeBits);
    }
    let literals_lengths_mode =
        CompressionMode::from_bits(modes_byte >> LITERALS_LENGTHS_MODE_SHIFT);
    let offsets_mode = CompressionMode::from_bits(modes_byte >> OFFSETS_MODE_SHIFT);
    let match_lengths_mode = CompressionMode::from_bits(modes_byte >> MATCH_LENGTHS_MODE_SHIFT);
    remaining = read_one_table(
        remaining,
        literals_lengths_mode,
        FseAlphabet::LiteralsLengths,
        &mut tables.literals_lengths,
    )?;
    remaining = read_one_table(
        remaining,
        offsets_mode,
        FseAlphabet::Offsets,
        &mut tables.offsets,
    )?;
    remaining = read_one_table(
        remaining,
        match_lengths_mode,
        FseAlphabet::MatchLengths,
        &mut tables.match_lengths,
    )?;
    let changes = TableChanges {
        literals_lengths: literals_lengths_mode.table_change(),
        offsets: offsets_mode.table_change(),
        match_lengths: match_lengths_mode.table_change(),
    };
    Ok((remaining, changes))
}

fn read_one_table<'section>(
    bytes: &'section [u8],
    mode: CompressionMode,
    alphabet: FseAlphabet,
    table: &mut Option<FseDecodeTable>,
) -> Result<&'section [u8], SequencesError> {
    match mode {
        CompressionMode::Predefined => {
            read_predefined_table(alphabet, |predefined| {
                replace_table_with(table, predefined);
            });
            Ok(bytes)
        }
        CompressionMode::Rle => {
            let Some((&symbol, after_symbol)) = bytes.split_first() else {
                return Err(SequencesError::Truncated);
            };
            if symbol > alphabet.largest_symbol() {
                return Err(SequencesError::RleSymbolOutOfRange { alphabet, symbol });
            }
            *table = Some(FseDecodeTable::single_symbol(symbol));
            Ok(after_symbol)
        }
        CompressionMode::FseCompressed => {
            // Read into the storage of the table it replaces.
            let described = table.get_or_insert_with(FseDecodeTable::undescribed);
            match described.read_description(bytes, alphabet) {
                Ok(used_bytes) => Ok(bytes.get(used_bytes..).unwrap_or_default()),
                Err(refusal) => {
                    // A refused description leaves no table: its block, and the frame,
                    // are refused.
                    *table = None;
                    Err(SequencesError::from(refusal))
                }
            }
        }
        CompressionMode::Repeat => {
            if table.is_none() {
                return Err(SequencesError::MissingRepeatTable { alphabet });
            }
            Ok(bytes)
        }
    }
}

/// Replaces `table` with a copy of `source`, in the storage it already has (a predefined table
/// was cloned into a fresh allocation every block), without its rows
/// ([`FseDecodeTable::describe_as`]).
fn replace_table_with(table: &mut Option<FseDecodeTable>, source: &FseDecodeTable) {
    match table {
        Some(existing) => existing.describe_as(source),
        None => *table = Some(source.clone()),
    }
}

/// The rows of a sequence-decoding table: at most `1 << 9` states, the largest accuracy
/// log of the sequence alphabets.
pub(crate) const LARGEST_SEQUENCE_TABLE_ROWS: usize = 1 << 9;
/// Masks a state into the row array. States are always below their table's size (read
/// on `accuracy_log` bits, or a baseline plus fewer bits): the mask only makes it
/// visible to the compiler, which then drops the bounds check of every lookup.
const ROW_INDEX_MASK: usize = LARGEST_SEQUENCE_TABLE_ROWS - 1;

/// One row of a sequence-decoding table: the FSE transition of a state (RFC 8878, 4.1.1) and
/// the value its code stands for, folded together. The specification
/// describes two lookups per field, the state's symbol then the code's baseline and extra bits;
/// both depend on the state only, so one table built per block holds both and a field costs one
/// lookup (our composition of the specification's two tables).
///
/// The tables keep their rows as [`StepWord`]s, which the area loop reads whole; this is the form
/// the other readers take, field by field.
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
struct FoldedRow {
    /// A literals or match length baseline, or `1 << code` for an offset code.
    base_value: u32,
    /// Added to those bits to make the next state.
    next_state_base: u16,
    /// Extra bits read and added to the baseline.
    extra_bits: u8,
    /// Bits read for the next state.
    state_bits: u8,
}

/// Where each field sits in the word of a [`FoldedRow`], the C library the tests check the
/// step words against.
#[cfg(test)]
const NEXT_STATE_BASE_SHIFT: u32 = 32;
#[cfg(test)]
const EXTRA_BITS_SHIFT: u32 = 48;
#[cfg(test)]
const STATE_BITS_SHIFT: u32 = 56;
// The word's fields match the row's layout, checked when compiling.
const _: () = assert!(size_of::<FoldedRow>() == size_of::<u64>());

impl FoldedRow {
    /// The row a step word holds.
    #[expect(
        clippy::inline_always,
        reason = "read once per sequence by the exact path and the prefetching loop"
    )]
    #[inline(always)]
    fn of_step(word: StepWord) -> FoldedRow {
        FoldedRow {
            base_value: word.base_value(),
            next_state_base: u16::try_from(word.state_base()).unwrap_or(0),
            extra_bits: u8::try_from(word.extra_bits()).unwrap_or(0),
            state_bits: u8::try_from(word.state_bits()).unwrap_or(0),
        }
    }

    /// The folded row of a table row: its transition, and its code's value.
    #[cfg(test)]
    fn of_entry(entry: FseDecodeEntry, codes: &CodeValues) -> FoldedRow {
        let code_word = codes.word_of(entry.symbol);
        let transition_word = (u64::from(entry.baseline) << NEXT_STATE_BASE_SHIFT)
            | (u64::from(entry.bit_count) << STATE_BITS_SHIFT);
        FoldedRow::from_word(code_word | transition_word)
    }

    /// The row whose fields are the parts of `word`. Each part is masked to its width,
    /// so every conversion is exact.
    #[cfg(test)]
    fn from_word(word: u64) -> FoldedRow {
        FoldedRow {
            base_value: u32::try_from(word & u64::from(u32::MAX)).unwrap_or(0),
            next_state_base: u16::try_from((word >> NEXT_STATE_BASE_SHIFT) & u64::from(u16::MAX))
                .unwrap_or(0),
            extra_bits: u8::try_from((word >> EXTRA_BITS_SHIFT) & u64::from(u8::MAX)).unwrap_or(0),
            state_bits: u8::try_from(word >> STATE_BITS_SHIFT).unwrap_or(0),
        }
    }
}

/// A table that serves more than a frame, a predefined one or a dictionary's, folded once: a short
/// message took less time to read than its three tables to fold.
#[derive(Debug)]
pub(crate) struct LastingTable {
    table: FseDecodeTable,
    folded: FoldedTable,
}

impl LastingTable {
    /// The table as it was described.
    pub(crate) fn table(&self) -> &FseDecodeTable {
        &self.table
    }
}

/// The heap a lasting table takes: its rows and its distribution.
pub(crate) const LASTING_TABLE_BYTES: usize =
    size_of::<LastingTable>() + size_of::<NormalizedDistribution>();

/// The table of `distribution`, folded for all the frames that will use it. One that does not fold is
/// left to them, who say why.
pub(crate) fn lasting_table(
    distribution: &NormalizedDistribution,
    alphabet: FseAlphabet,
) -> FseDecodeTable {
    let table = FseDecodeTable::from_distribution(distribution);
    let mut folded = FoldedTable::default();
    if folded
        .fold_into(&table, alphabet, &mut SpreadScratch::new())
        .is_err()
    {
        return table;
    }
    FseDecodeTable::copy_of_lasting(&Arc::new(LastingTable { table, folded }))
}

/// What was done for the rows a decoder reads: nothing shows it but a count.
#[cfg(test)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct FoldingWork {
    /// Tables folded from their description.
    pub(crate) folded: usize,
    /// Times the rows of a lasting table took the place of others.
    pub(crate) copied: usize,
}

/// A sequence-decoding table, folded for one block.
#[derive(Debug)]
struct FoldedTable {
    accuracy_log: u8,
    /// The lasting table whose rows are read in the place of these: messages in turn with a dictionary and
    /// without took longer to copy them than to read their sequences.
    lasting: Option<Arc<LastingTable>>,
    #[cfg(test)]
    work: FoldingWork,
    steps: StepWords,
    /// The same rows field by field, folded apart: the C library of the tests, in test builds
    /// only.
    #[cfg(test)]
    rows: [FoldedRow; LARGEST_SEQUENCE_TABLE_ROWS],
}

impl Default for FoldedTable {
    fn default() -> FoldedTable {
        FoldedTable {
            accuracy_log: 0,
            lasting: None,
            #[cfg(test)]
            work: FoldingWork::default(),
            steps: [StepWord::default(); LARGEST_SEQUENCE_TABLE_ROWS],
            #[cfg(test)]
            rows: [FoldedRow::default(); LARGEST_SEQUENCE_TABLE_ROWS],
        }
    }
}

impl FoldedTable {
    #[cfg(test)]
    fn fold(table: &FseDecodeTable, alphabet: FseAlphabet) -> Result<FoldedTable, SequencesError> {
        let mut folded = FoldedTable::default();
        folded.fold_into(table, alphabet, &mut SpreadScratch::new())?;
        Ok(folded)
    }

    /// Folds `table` over the first rows (as many as the table has states; the rows past them
    /// are never reached, states being below the table's size). Folding into rows kept by the
    /// decoder, and only for a table the block replaced, is what makes the folded tables pay:
    /// folding 512 fresh rows per block cost more than it saved on the small blocks of zstd -3.
    fn fold_into(
        &mut self,
        table: &FseDecodeTable,
        alphabet: FseAlphabet,
        spread: &mut SpreadScratch,
    ) -> Result<(), SequencesError> {
        if let Some(lasting) = table.lasting() {
            self.take_rows_of(lasting);
            return Ok(());
        }
        self.lasting = None;
        #[cfg(test)]
        {
            self.work.folded += 1;
        }
        let codes = CodeValues::of_alphabet(alphabet);
        self.accuracy_log = table.accuracy_log();
        // Straight from the distribution while the table's own rows are not built: one pass
        // over the states instead of building the rows, then folding them.
        let largest_symbol = match (table.built_entries(), table.distribution()) {
            (None, Some(distribution)) => self.fold_distribution(distribution, codes, spread),
            _ => self.fold_entries(table.entries(), codes),
        };
        // Checked once for the table: a symbol outside the alphabet leaves the rows unusable,
        // and the refusal sends the block to the exact path, as the check of every row did.
        match codes.largest_symbol {
            Some(largest) if largest_symbol <= largest => Ok(()),
            _ => Err(SequencesError::CodeOutOfRange),
        }
    }

    /// Has the rows of `lasting` read, unless they are already.
    fn take_rows_of(&mut self, lasting: &Arc<LastingTable>) {
        let is_still_here = self
            .lasting
            .as_ref()
            .is_some_and(|source| Arc::ptr_eq(source, lasting));
        if is_still_here {
            return;
        }
        let source = &lasting.folded;
        #[cfg(test)]
        {
            self.rows = source.rows;
            self.work.copied += 1;
        }
        self.accuracy_log = source.accuracy_log;
        self.lasting = Some(Arc::clone(lasting));
    }

    /// Folds built rows; returns the largest symbol they decode.
    fn fold_entries(&mut self, entries: &[FseDecodeEntry], codes: &CodeValues) -> u8 {
        let mut largest_symbol = 0_u8;
        for (state, entry) in entries.iter().enumerate() {
            largest_symbol = largest_symbol.max(entry.symbol);
            self.put_row(state, *entry, codes);
        }
        largest_symbol
    }

    /// Folds the rows of `distribution` as they are computed; returns the largest symbol
    /// they decode, the last one the distribution gives a probability, found once rather
    /// than state by state.
    fn fold_distribution(
        &mut self,
        distribution: &NormalizedDistribution,
        codes: &CodeValues,
        spread: &mut SpreadScratch,
    ) -> u8 {
        visit_state_entries_with(distribution, spread, |state, entry| {
            self.put_row(state, entry, codes);
        });
        distribution.largest_present_symbol()
    }

    /// Writes the row of a state. A sequence table has at most [`LARGEST_SEQUENCE_TABLE_ROWS`]
    /// states (`read_distribution` refuses larger ones), so the mask never folds two states onto
    /// one row; it lets the compiler drop the bounds check.
    #[inline]
    fn put_row(&mut self, state: usize, entry: FseDecodeEntry, codes: &CodeValues) {
        if let Some(step) = self.steps.get_mut(state & ROW_INDEX_MASK) {
            let code_step = codes.step_of(entry.symbol);
            *step = code_step.with_transition(entry.bit_count, entry.baseline);
        }
        #[cfg(test)]
        if let Some(row) = self.rows.get_mut(state & ROW_INDEX_MASK) {
            *row = FoldedRow::of_entry(entry, codes);
        }
    }

    #[expect(
        clippy::inline_always,
        reason = "with three callers (exact path, both fast loops) LLVM called it once per sequence, the reader and the sequence passing through the stack"
    )]
    #[inline(always)]
    fn row(&self, state: usize) -> FoldedRow {
        FoldedRow::of_step(self.step(state))
    }

    #[expect(clippy::inline_always, reason = "part of the reading of a sequence")]
    #[inline(always)]
    fn step(&self, state: usize) -> StepWord {
        step_in(self.steps(), state)
    }

    /// The rows read: its own, or those of a lasting table.
    #[inline]
    fn steps(&self) -> &StepWords {
        match &self.lasting {
            Some(lasting) => &lasting.folded.steps,
            None => &self.steps,
        }
    }
}

/// The rows of a folded table.
pub(crate) type StepWords = [StepWord; LARGEST_SEQUENCE_TABLE_ROWS];

#[expect(clippy::inline_always, reason = "part of the area loop")]
#[inline(always)]
fn step_in(steps: &StepWords, state: usize) -> StepWord {
    let step = steps.get(state & ROW_INDEX_MASK);
    step.copied().unwrap_or_default()
}

/// The rows of a table, of which the first `state_count` are those of its states.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[derive(Clone, Copy)]
pub(crate) struct UsedRows<'decoding> {
    pub(crate) rows: &'decoding StepWords,
    pub(crate) state_count: usize,
}

/// The rows of the three tables, for a loop to find them once.
#[derive(Clone, Copy)]
pub(crate) struct StepTables<'decoding> {
    literals_lengths: &'decoding StepWords,
    offsets: &'decoding StepWords,
    match_lengths: &'decoding StepWords,
}

impl StepTables<'_> {
    /// The step words of three states.
    #[expect(clippy::inline_always, reason = "part of the area loop")]
    #[inline(always)]
    pub(crate) fn rows_of(self, states: States) -> StepRows {
        StepRows {
            literals_length: step_in(self.literals_lengths, states.literals_length),
            offset: step_in(self.offsets, states.offset),
            match_length: step_in(self.match_lengths, states.match_length),
        }
    }
}

/// The baseline and extra bits of every code of an alphabet, as constants of the format (looked
/// up per table, not per state; computed at compile time, since computing them per fold cost as
/// much as folding a small table).
struct CodeValues {
    /// By code, the part of a [`StepWord`] that depends on it: one load per state. The codes past
    /// the alphabet's last have no value and are never used.
    steps: [StepWord; CODE_VALUE_SLOTS],
    /// By code, as parts of a [`FoldedRow`]'s word (baseline, extra bits), for the tests.
    #[cfg(test)]
    words: [u64; CODE_VALUE_SLOTS],
    /// The alphabet's last code, `None` for an alphabet of no sequence field.
    largest_symbol: Option<u8>,
}

/// Slots of [`CodeValues`]: the longest alphabet, match lengths, has 53 codes.
const CODE_VALUE_SLOTS: usize = 64;
const CODE_VALUE_MASK: usize = CODE_VALUE_SLOTS - 1;
/// Offset codes 0 to 31: `1 << code` plus `code` extra bits.
const OFFSET_CODE_COUNT: usize = 32;

/// `codes` in the first slots of a [`CodeValues`] table.
#[expect(
    clippy::indexing_slicing,
    reason = "evaluated at compile time, where an index out of bounds fails the build"
)]
const fn padded_code_values<const CODE_COUNT: usize>(
    codes: &[(u32, u8); CODE_COUNT],
) -> [(u32, u8); CODE_VALUE_SLOTS] {
    let mut values = [(0, 0); CODE_VALUE_SLOTS];
    let mut code = 0;
    while code < CODE_COUNT {
        values[code] = codes[code];
        code += 1;
    }
    values
}

/// The offset codes' values: `1 << code`, `code` extra bits.
#[expect(
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    reason = "evaluated at compile time, where an index out of bounds fails the build; the codes are below 32"
)]
const fn offset_code_values() -> [(u32, u8); CODE_VALUE_SLOTS] {
    let mut values = [(0, 0); CODE_VALUE_SLOTS];
    let mut code = 0;
    while code < OFFSET_CODE_COUNT {
        values[code] = (1 << code, code as u8);
        code += 1;
    }
    values
}

/// The code values as parts of a [`StepWord`].
#[expect(
    clippy::indexing_slicing,
    reason = "evaluated at compile time, where an index out of bounds fails the build"
)]
const fn code_steps(values: &[(u32, u8); CODE_VALUE_SLOTS]) -> [StepWord; CODE_VALUE_SLOTS] {
    let mut steps = [StepWord::of_code(0, 0); CODE_VALUE_SLOTS];
    let mut code = 0;
    while code < CODE_VALUE_SLOTS {
        let (base_value, extra_bits) = values[code];
        steps[code] = StepWord::of_code(base_value, extra_bits);
        code += 1;
    }
    steps
}

/// The code values as parts of a [`FoldedRow`]'s word.
#[cfg(test)]
const fn code_words(values: &[(u32, u8); CODE_VALUE_SLOTS]) -> [u64; CODE_VALUE_SLOTS] {
    let mut words = [0; CODE_VALUE_SLOTS];
    let mut code = 0;
    while code < CODE_VALUE_SLOTS {
        let (base_value, extra_bits) = values[code];
        words[code] = (base_value as u64) | ((extra_bits as u64) << EXTRA_BITS_SHIFT);
        code += 1;
    }
    words
}

const LITERALS_LENGTH_VALUES: [(u32, u8); CODE_VALUE_SLOTS] =
    padded_code_values(&LITERALS_LENGTH_CODES);
const MATCH_LENGTH_VALUES: [(u32, u8); CODE_VALUE_SLOTS] = padded_code_values(&MATCH_LENGTH_CODES);
const OFFSET_VALUES: [(u32, u8); CODE_VALUE_SLOTS] = offset_code_values();
const LITERALS_LENGTH_CODE_VALUES: CodeValues = CodeValues {
    steps: code_steps(&LITERALS_LENGTH_VALUES),
    #[cfg(test)]
    words: code_words(&LITERALS_LENGTH_VALUES),
    largest_symbol: Some(35),
};
const MATCH_LENGTH_CODE_VALUES: CodeValues = CodeValues {
    steps: code_steps(&MATCH_LENGTH_VALUES),
    #[cfg(test)]
    words: code_words(&MATCH_LENGTH_VALUES),
    largest_symbol: Some(52),
};
const OFFSET_CODE_VALUES: CodeValues = CodeValues {
    steps: code_steps(&OFFSET_VALUES),
    #[cfg(test)]
    words: code_words(&OFFSET_VALUES),
    largest_symbol: Some(31),
};
const NO_CODE_VALUES: CodeValues = CodeValues {
    steps: [StepWord::of_code(0, 0); CODE_VALUE_SLOTS],
    #[cfg(test)]
    words: [0; CODE_VALUE_SLOTS],
    largest_symbol: None,
};

impl CodeValues {
    fn of_alphabet(alphabet: FseAlphabet) -> &'static CodeValues {
        match alphabet {
            FseAlphabet::LiteralsLengths => &LITERALS_LENGTH_CODE_VALUES,
            FseAlphabet::MatchLengths => &MATCH_LENGTH_CODE_VALUES,
            FseAlphabet::Offsets => &OFFSET_CODE_VALUES,
            FseAlphabet::HuffmanWeights | FseAlphabet::DictionaryHuffmanWeights => &NO_CODE_VALUES,
        }
    }

    /// The part of a step word that `symbol` gives; the masked index is always in bounds.
    #[inline]
    fn step_of(&self, symbol: u8) -> StepWord {
        self.steps
            .get(usize::from(symbol) & CODE_VALUE_MASK)
            .copied()
            .unwrap_or_default()
    }

    /// The value of `symbol` as parts of a row's word.
    #[cfg(test)]
    fn word_of(&self, symbol: u8) -> u64 {
        self.words
            .get(usize::from(symbol) & CODE_VALUE_MASK)
            .copied()
            .unwrap_or_default()
    }

    /// The value of `symbol` (baseline, extra bits), read back from its word.
    #[cfg(test)]
    fn value_of(&self, symbol: u8) -> (u32, u8) {
        let word = self.word_of(symbol);
        let row = FoldedRow::from_word(word);
        (row.base_value, row.extra_bits)
    }
}

/// The baseline and extra bits of a code: the tables of the lengths,
/// or `1 << n` plus `n` extra bits for offset code `n`. A code outside
/// its table is [`SequencesError::CodeOutOfRange`]. The specification's rule, written
/// independently of [`CodeValues`]: the C library the tests check the constants against.
#[cfg(test)]
fn code_value(alphabet: FseAlphabet, symbol: u8) -> Result<(u32, u8), SequencesError> {
    let code = usize::from(symbol);
    let found = match alphabet {
        FseAlphabet::LiteralsLengths => LITERALS_LENGTH_CODES.get(code).copied(),
        FseAlphabet::MatchLengths => MATCH_LENGTH_CODES.get(code).copied(),
        FseAlphabet::Offsets => {
            let baseline = 1_u32.checked_shl(u32::from(symbol));
            baseline.map(|offset_baseline| (offset_baseline, symbol))
        }
        FseAlphabet::HuffmanWeights | FseAlphabet::DictionaryHuffmanWeights => None,
    };
    found.ok_or(SequencesError::CodeOutOfRange)
}

/// The three folded tables of one block, and the three FSE states that walk them.
#[derive(Default)]
pub(crate) struct SequenceDecoding {
    literals_lengths: FoldedTable,
    offsets: FoldedTable,
    match_lengths: FoldedTable,
    /// Where the tables' symbols are spread, kept from one fold to the next.
    spread: SpreadScratch,
}

/// The three states, each an index into its table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct States {
    pub(crate) literals_length: usize,
    pub(crate) offset: usize,
    pub(crate) match_length: usize,
}

/// The bits of one state in [`PackedStates`]: a state is below 512, the largest table.
const PACKED_STATE_BITS: u32 = 16;
/// Keeps one state of [`PackedStates`].
const PACKED_STATE_MASK: u64 = (1 << PACKED_STATE_BITS) - 1;
// The three lanes of [`PackedStates`] fit one word, checked when compiling.
const _: () = assert!(3 * PACKED_STATE_BITS <= u64::BITS);

/// The three states in one word, 16 bits each: how `fused_sequences` keeps them from one sequence
/// to the next. The area loop, which has registers for the three, unpacks them once: packed again at
/// every sequence, they cost it two cycles of the chain it runs at (`step_words`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct PackedStates(u64);

impl States {
    /// The same states: each is below the size of its table, which the masks show the compiler.
    pub(crate) fn within_tables(self) -> States {
        States {
            literals_length: self.literals_length & ROW_INDEX_MASK,
            offset: self.offset & ROW_INDEX_MASK,
            match_length: self.match_length & ROW_INDEX_MASK,
        }
    }
}

impl PackedStates {
    #[expect(
        clippy::inline_always,
        reason = "part of the sequence reading forced inline into the fast loops"
    )]
    #[inline(always)]
    pub(crate) fn pack(states: States) -> PackedStates {
        // A state is below 512 (`largest_accuracy_log` is at most 9): each conversion is
        // exact, and the fallback is never taken.
        let literals_length = u64::try_from(states.literals_length).unwrap_or(0);
        let offset = u64::try_from(states.offset).unwrap_or(0);
        let match_length = u64::try_from(states.match_length).unwrap_or(0);
        let packed = literals_length
            | (offset << PACKED_STATE_BITS)
            | (match_length << (2 * PACKED_STATE_BITS));
        PackedStates(packed)
    }

    #[expect(
        clippy::inline_always,
        reason = "part of the sequence reading forced inline into the fast loops"
    )]
    #[inline(always)]
    pub(crate) fn unpack(self) -> States {
        // Each lane is masked to 16 bits: each conversion is exact.
        let literals_length = self.0 & PACKED_STATE_MASK;
        let offset = (self.0 >> PACKED_STATE_BITS) & PACKED_STATE_MASK;
        let match_length = (self.0 >> (2 * PACKED_STATE_BITS)) & PACKED_STATE_MASK;
        States {
            literals_length: usize::try_from(literals_length).unwrap_or(0),
            offset: usize::try_from(offset).unwrap_or(0),
            match_length: usize::try_from(match_length).unwrap_or(0),
        }
    }
}

/// The rows of the three current states.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SequenceRows {
    literals_length: FoldedRow,
    offset: FoldedRow,
    match_length: FoldedRow,
}

impl SequenceDecoding {
    /// Folds the frame's three current tables for one block.
    ///
    /// # Errors
    ///
    /// [`SequencesError::MissingRepeatTable`] when a table is absent, or the (not
    /// reachable) [`SequencesError::CodeOutOfRange`].
    pub(crate) fn fold(tables: &SequenceTables) -> Result<Box<SequenceDecoding>, SequencesError> {
        let mut decoding = Box::<SequenceDecoding>::default();
        decoding.refold(tables, TableChanges::ALL)?;
        Ok(decoding)
    }

    /// What was done for the three tables since this decoder was made.
    #[cfg(test)]
    pub(crate) fn work(&self) -> FoldingWork {
        let tables = [&self.literals_lengths, &self.offsets, &self.match_lengths];
        FoldingWork {
            folded: tables.iter().map(|table| table.work.folded).sum(),
            copied: tables.iter().map(|table| table.work.copied).sum(),
        }
    }

    /// Folds again the tables `changes` names as replaced.
    ///
    /// # Errors
    ///
    /// As [`SequenceDecoding::fold`].
    pub(crate) fn refold(
        &mut self,
        tables: &SequenceTables,
        changes: TableChanges,
    ) -> Result<(), SequencesError> {
        if changes.literals_lengths == TableChange::Replaced {
            let table = table_of(
                tables.literals_lengths.as_ref(),
                FseAlphabet::LiteralsLengths,
            )?;
            self.literals_lengths.fold_into(
                table,
                FseAlphabet::LiteralsLengths,
                &mut self.spread,
            )?;
        }
        if changes.offsets == TableChange::Replaced {
            let table = table_of(tables.offsets.as_ref(), FseAlphabet::Offsets)?;
            self.offsets
                .fold_into(table, FseAlphabet::Offsets, &mut self.spread)?;
        }
        if changes.match_lengths == TableChange::Replaced {
            let table = table_of(tables.match_lengths.as_ref(), FseAlphabet::MatchLengths)?;
            self.match_lengths
                .fold_into(table, FseAlphabet::MatchLengths, &mut self.spread)?;
        }
        Ok(())
    }

    fn decode_all(
        &self,
        bitstream: &[u8],
        sequence_count: usize,
        repeat_offsets: &mut [u32; 3],
        sequences: &mut Vec<Sequence>,
    ) -> Result<(), SequencesError> {
        let mut reader = BackwardBitReader::new(bitstream).map_err(SequencesError::Bitstream)?;
        let mut states = self.read_initial_states(&mut reader);
        for sequence_index in 0..sequence_count {
            let rows = self.rows_of(states);
            let is_last = sequence_index + 1 == sequence_count;
            // One refill per sequence on this path too: the next states are read with the
            // sequence, the same bits in the same order.
            let raw = if is_last {
                read_sequence_values(&mut reader, rows)?
            } else {
                let (raw, next_states) = read_sequence_and_next_states(&mut reader, rows)?;
                states = next_states;
                raw
            };
            let offset = resolve_offset(raw.offset_value, raw.literals_length, repeat_offsets)?;
            sequences.push(Sequence {
                literals_length: raw.literals_length,
                match_length: raw.match_length,
                offset,
            });
        }
        if !reader.is_exactly_consumed() {
            return Err(SequencesError::BitstreamNotExactlyConsumed);
        }
        Ok(())
    }

    /// Literals length first, then offset, then match length.
    #[expect(
        clippy::inline_always,
        reason = "out of line, it took the reader's address, and the fast loop then kept the whole reader in memory"
    )]
    #[inline(always)]
    pub(crate) fn read_initial_states(&self, reader: &mut impl BackwardBits) -> States {
        let literals_length = read_state(reader, self.literals_lengths.accuracy_log);
        let offset = read_state(reader, self.offsets.accuracy_log);
        let match_length = read_state(reader, self.match_lengths.accuracy_log);
        reader.refill();
        States {
            literals_length,
            offset,
            match_length,
        }
    }

    /// How many of the offset table's states name a code of at least `smallest_code`,
    /// and how many states it has (the share of long offsets a block can expect).
    pub(crate) fn offset_states_from_code(&self, smallest_code: u8) -> (usize, usize) {
        let state_count = 1_usize << self.offsets.accuracy_log;
        let long_states = self
            .offsets
            .steps()
            .iter()
            .take(state_count)
            .filter(|step| step.extra_bits() >= u32::from(smallest_code))
            .count();
        (long_states, state_count)
    }

    /// The rows of the offsets, the match lengths and the literals lengths, with how many states each
    /// table has.
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    pub(crate) fn rows_by_symbol(&self) -> [UsedRows<'_>; 3] {
        [&self.offsets, &self.match_lengths, &self.literals_lengths].map(|table| UsedRows {
            rows: table.steps(),
            state_count: 1 << table.accuracy_log,
        })
    }

    pub(crate) fn step_tables(&self) -> StepTables<'_> {
        StepTables {
            literals_lengths: self.literals_lengths.steps(),
            offsets: self.offsets.steps(),
            match_lengths: self.match_lengths.steps(),
        }
    }

    #[expect(
        clippy::inline_always,
        reason = "with three callers (exact path, both fast loops) LLVM called it once per sequence, the reader and the sequence passing through the stack"
    )]
    #[inline(always)]
    pub(crate) fn rows_of(&self, states: States) -> SequenceRows {
        SequenceRows {
            literals_length: self.literals_lengths.row(states.literals_length),
            offset: self.offsets.row(states.offset),
            match_length: self.match_lengths.row(states.match_length),
        }
    }
}

#[expect(
    clippy::inline_always,
    reason = "part of the initial states, see `read_initial_states`"
)]
#[inline(always)]
fn read_state(reader: &mut impl BackwardBits, accuracy_log: u8) -> usize {
    let state_bits = reader.read_bits(u32::from(accuracy_log));
    usize::try_from(state_bits).unwrap_or(0)
}

/// A sequence before its offset is resolved.
pub(crate) struct RawSequence {
    pub(crate) literals_length: u32,
    pub(crate) match_length: u32,
    pub(crate) offset_value: u32,
}

/// Offset bits first, then match length, then literals length.
#[expect(
    clippy::inline_always,
    reason = "with three callers (exact path, both fast loops) LLVM called it once per sequence, the reader and the sequence passing through the stack"
)]
#[inline(always)]
pub(crate) fn read_sequence_values(
    reader: &mut impl BackwardBits,
    rows: SequenceRows,
) -> Result<RawSequence, SequencesError> {
    let offset_extra = reader.read_bits(u32::from(rows.offset.extra_bits));
    reader.refill();
    let offset_value = offset_value(rows.offset, offset_extra)?;
    let match_extra = reader.read_bits(u32::from(rows.match_length.extra_bits));
    let literals_extra = reader.read_bits(u32::from(rows.literals_length.extra_bits));
    reader.refill();
    let match_length = length_value(rows.match_length, match_extra);
    let literals_length = length_value(rows.literals_length, literals_extra);
    Ok(RawSequence {
        literals_length,
        match_length,
        offset_value,
    })
}

/// The most extra bits of a length code: 16 (RFC 8878, 3.1.1.3.2.1.1, the last codes of
/// both length tables).
const LARGEST_LENGTH_EXTRA_BITS: u32 = 16;
/// Keeps the bits a length's extra field can have.
const LENGTH_EXTRA_MASK: u64 = (1 << LARGEST_LENGTH_EXTRA_BITS) - 1;

/// A literals or match length: the code's baseline plus its extra bits. The extra value has at
/// most 16 bits, so the mask changes nothing, and lets the conversion compile to nothing where
/// `unwrap_or` kept a compare and a select per field; baselines are at most 65 539, so the sum
/// stays far below `u32::MAX`.
#[expect(
    clippy::inline_always,
    reason = "part of the sequence reading forced inline into the fast loops"
)]
#[inline(always)]
fn length_value(row: FoldedRow, extra: u64) -> u32 {
    let extra_value = u32::try_from(extra & LENGTH_EXTRA_MASK).unwrap_or(0);
    row.base_value + extra_value
}

/// An `Offset_Value`: `1 << code` plus `code` extra bits. A code of at most 31 (the folded
/// tables refuse larger ones) reads at most 31 extra bits, so the mask to 32 bits changes
/// nothing, and gives at most `2^31 + 2^31 - 1`, which fits a `u32`; the checked addition keeps
/// the refusal typed should a table ever break that bound, with one branch where the 64-bit sum
/// and its range test took three instructions.
#[expect(
    clippy::inline_always,
    reason = "part of the sequence reading forced inline into the fast loops"
)]
#[inline(always)]
fn offset_value(row: FoldedRow, extra: u64) -> Result<u32, SequencesError> {
    let extra_value = u32::try_from(extra & u64::from(u32::MAX)).unwrap_or(u32::MAX);
    row.base_value
        .checked_add(extra_value)
        .ok_or(SequencesError::CodeOutOfRange)
}

impl SequenceRows {
    /// The most bits a sequence and its state transitions take: its three extra-bit
    /// fields and its three transitions.
    #[expect(
        clippy::inline_always,
        reason = "with three callers (exact path, both fast loops) LLVM called it once per sequence, the reader and the sequence passing through the stack"
    )]
    #[inline(always)]
    fn bits_needed(&self) -> u32 {
        let extra_bits = u32::from(self.offset.extra_bits)
            + u32::from(self.match_length.extra_bits)
            + u32::from(self.literals_length.extra_bits);
        let state_bits = u32::from(self.literals_length.state_bits)
            + u32::from(self.match_length.state_bits)
            + u32::from(self.offset.state_bits);
        extra_bits + state_bits
    }
}

/// Reads a sequence that is not the last one, and the next states, in the order of the
/// specification (offset, match length and literals length bits, then the literals
/// length, match length and offset transitions).
///
/// Refill once (refills placed at a fixed cadence and several fields read per refill, as in
/// Fabian Giesen's series "Reading bits in far too many ways", 2018, fgiesen.wordpress.com):
/// when the six fields fit in what a refill guarantees, which is the common case, they are read
/// with no refill between them, and the reader refills once at the end; a refill puts a load on
/// the chain that links every read to the next, so three refills per sequence were three loads
/// on it. Otherwise (long offsets, long length codes) the reader refills between the groups as
/// before. The bits read are the same either way: a refill only moves the container.
///
/// # Errors
///
/// [`SequencesError::CodeOutOfRange`], not reachable (see [`read_sequence_values`]).
#[expect(
    clippy::inline_always,
    reason = "with three callers (exact path, both fast loops) LLVM called it once per sequence, the reader and the sequence passing through the stack"
)]
#[inline(always)]
pub(crate) fn read_sequence_and_next_states(
    reader: &mut impl BackwardBits,
    rows: SequenceRows,
) -> Result<(RawSequence, States), SequencesError> {
    if rows.bits_needed() > BITS_AVAILABLE_AFTER_REFILL {
        let raw = read_sequence_values(reader, rows)?;
        let states = update_states(reader, rows);
        return Ok((raw, states));
    }
    let offset_extra = reader.read_bits(u32::from(rows.offset.extra_bits));
    let match_extra = reader.read_bits(u32::from(rows.match_length.extra_bits));
    let literals_extra = reader.read_bits(u32::from(rows.literals_length.extra_bits));
    let literals_length_state = next_state(reader, rows.literals_length);
    let match_length_state = next_state(reader, rows.match_length);
    let offset_state = next_state(reader, rows.offset);
    reader.refill();
    let offset_value = offset_value(rows.offset, offset_extra)?;
    let match_length = length_value(rows.match_length, match_extra);
    let literals_length = length_value(rows.literals_length, literals_extra);
    let raw = RawSequence {
        literals_length,
        match_length,
        offset_value,
    };
    let states = States {
        literals_length: literals_length_state,
        offset: offset_state,
        match_length: match_length_state,
    };
    Ok((raw, states))
}

/// Literals length, then match length, then offset.
#[inline]
pub(crate) fn update_states(reader: &mut impl BackwardBits, rows: SequenceRows) -> States {
    let literals_length = next_state(reader, rows.literals_length);
    let match_length = next_state(reader, rows.match_length);
    let offset = next_state(reader, rows.offset);
    reader.refill();
    States {
        literals_length,
        offset,
        match_length,
    }
}

#[expect(
    clippy::inline_always,
    reason = "with three callers (exact path, both fast loops) LLVM called it once per sequence, the reader and the sequence passing through the stack"
)]
#[inline(always)]
fn next_state(reader: &mut impl BackwardBits, row: FoldedRow) -> usize {
    let added_bits = reader.read_bits(u32::from(row.state_bits));
    usize::from(row.next_state_base) + usize::try_from(added_bits).unwrap_or(0)
}

/// Resolves an `offset_value` to an offset and updates the repeat offsets: above 3 a new offset; 1 to 3 a repeat, shifted by one when the sequence has
/// no literals, where 3 means `Repeated_Offset1 - 1`.
///
/// # Errors
///
/// [`SequencesError::ZeroOffset`] when `Repeated_Offset1 - 1` is zero.
pub(crate) fn resolve_offset(
    offset_value: u32,
    literals_length: u32,
    repeat_offsets: &mut [u32; 3],
) -> Result<u32, SequencesError> {
    let [first, second, third] = *repeat_offsets;
    if offset_value > 3 {
        let offset = offset_value - 3;
        *repeat_offsets = [offset, first, second];
        return Ok(offset);
    }
    let shift = u32::from(literals_length == 0);
    let repeat_index = offset_value - 1 + shift;
    match repeat_index {
        0 => Ok(first),
        1 => {
            *repeat_offsets = [second, first, third];
            Ok(second)
        }
        2 => {
            *repeat_offsets = [third, first, second];
            Ok(third)
        }
        _ => {
            let offset = first
                .checked_sub(1)
                .filter(|offset| *offset > 0)
                .ok_or(SequencesError::ZeroOffset)?;
            *repeat_offsets = [offset, first, second];
            Ok(offset)
        }
    }
}

/// The repeat offsets a sequence uses, by `Offset_Value` 1 to 3 shifted by one when it
/// has no literals: the first, second and third repeat offsets, then the
/// first minus one; their index fits two bits.
const REPEAT_INDEX_MASK: u32 = 0b11;
/// The largest `Offset_Value` that names a repeat offset; above it, the value is the new
/// offset plus 3.
const LARGEST_REPEAT_OFFSET_VALUE: u32 = 3;

/// [`resolve_offset`] without a branch, for the fast path: whether the offset is new, which
/// repeat offset it names, and how the three repeat offsets move are all computed, then
/// selected, so that the processor never guesses between a new offset and a repeat (the two
/// alternate with the data, and a wrong guess costs a pipeline refill; Fabian Giesen, "Reading
/// bits in far too many ways", part 3, 2018, on keeping data-dependent choices out of the
/// branch predictor of a decoding loop; our own formulation of the specification's update rule).
///
/// A new offset moves the repeat offsets as the fourth repeat choice, the first minus one
/// (`Repeated_Offset1 - 1`), does: its own offset first, the first and second moved down; it is
/// therefore selected as that choice, with its own offset in place of the first minus one (one
/// choice of four where there were two kinds of choices, 16 instructions where the disassembly
/// showed 24).
///
/// Returns 0 exactly where [`resolve_offset`] refuses with [`SequencesError::ZeroOffset`]
/// (`Repeated_Offset1 - 1` of an offset 1); the repeat offsets are then left in a state
/// the caller discards, as the fast path does on every refusal.
#[expect(
    clippy::inline_always,
    reason = "with three callers (exact path, both fast loops) LLVM called it once per sequence, the reader and the sequence passing through the stack"
)]
#[inline(always)]
pub(crate) fn resolve_offset_without_branches(
    offset_value: u32,
    literals_length: u32,
    repeat_offsets: &mut [u32; 3],
) -> u32 {
    let [first, second, third] = *repeat_offsets;
    let is_new = offset_value > LARGEST_REPEAT_OFFSET_VALUE;
    let shift = u32::from(literals_length == 0);
    // Meaningful for a repeat only (1 to 3, shifted to 0..=3).
    let repeat_index = offset_value.wrapping_add(shift).wrapping_sub(1) & REPEAT_INDEX_MASK;
    // A new offset moves the repeat offsets as index 3 (the first minus one) does: both
    // put their own offset first and move the first and second down.
    let kind = choose(is_new, REPEAT_INDEX_MASK, repeat_index);
    let index_three_offset = choose(
        is_new,
        offset_value.wrapping_sub(LARGEST_REPEAT_OFFSET_VALUE),
        first.wrapping_sub(1),
    );
    let is_odd_kind = kind & 1 == 1;
    let is_high_kind = kind >= 2;
    let low_pick = choose(is_odd_kind, second, first);
    let high_pick = choose(is_odd_kind, index_three_offset, third);
    let offset = choose(is_high_kind, high_pick, low_pick);
    *repeat_offsets = [
        offset,
        choose(kind == 0, second, first),
        choose(is_high_kind, second, third),
    ];
    offset
}

/// `when_true` or `when_false`, without a branch: [`select_unpredictable`] tells the compiler
/// that the condition follows the data (the disassembly showed an `if`, then a mask, compiled
/// back to a branch on whether the offset is new, the repeat choice being sunk behind it).
#[expect(clippy::inline_always, reason = "one select, inside the fast loop")]
#[inline(always)]
fn choose(condition: bool, when_true: u32, when_false: u32) -> u32 {
    select_unpredictable(condition, when_true, when_false)
}

/// The folded tables against the specification's two tables they replace.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod folded_table_tests {
    use super::{
        FoldedTable, LITERALS_LENGTH_CODES, MATCH_LENGTH_CODES, SequencesError, code_value,
    };
    use crate::fse::{FseAlphabet, FseDecodeTable, predefined_table};

    const SEQUENCE_ALPHABETS: [FseAlphabet; 3] = [
        FseAlphabet::LiteralsLengths,
        FseAlphabet::Offsets,
        FseAlphabet::MatchLengths,
    ];

    #[test]
    fn passing_the_largest_offset_code_folds_to_two_to_the_31_with_31_extra_bits() {
        assert_eq!(code_value(FseAlphabet::Offsets, 31), Ok((1 << 31, 31)));
    }

    #[test]
    fn breaking_a_symbol_outside_its_alphabet_cannot_be_folded() {
        let beyond_literals = FseDecodeTable::single_symbol(36);
        let literals_refusal = FoldedTable::fold(&beyond_literals, FseAlphabet::LiteralsLengths);
        assert_eq!(literals_refusal.err(), Some(SequencesError::CodeOutOfRange));
        let beyond_offsets = FseDecodeTable::single_symbol(32);
        let offsets_refusal = FoldedTable::fold(&beyond_offsets, FseAlphabet::Offsets);
        assert_eq!(offsets_refusal.err(), Some(SequencesError::CodeOutOfRange));
    }

    #[test]
    fn neutral_rows_past_the_table_are_never_reached_by_a_masked_state() {
        let table = predefined_table(FseAlphabet::Offsets);
        let folded = FoldedTable::fold(&table, FseAlphabet::Offsets).unwrap();
        let table_size = table.entries().len();
        for state in 0..table_size {
            assert_eq!(folded.row(state).base_value, folded.rows[state].base_value);
        }
    }

    #[test]
    fn inverse_each_row_gives_back_the_transition_of_its_state() {
        for alphabet in SEQUENCE_ALPHABETS {
            let table = predefined_table(alphabet);
            let folded = FoldedTable::fold(&table, alphabet).unwrap();
            for (state, entry) in table.entries().iter().enumerate() {
                let row = folded.row(state);
                assert_eq!(row.state_bits, entry.bit_count, "{alphabet:?} {state}");
                assert_eq!(row.next_state_base, entry.baseline, "{alphabet:?} {state}");
            }
        }
    }

    #[test]
    fn derived_every_row_carries_its_codes_baseline_and_extra_bits() {
        for alphabet in SEQUENCE_ALPHABETS {
            let table = predefined_table(alphabet);
            let folded = FoldedTable::fold(&table, alphabet).unwrap();
            for (state, entry) in table.entries().iter().enumerate() {
                let code = usize::from(entry.symbol);
                let expected = match alphabet {
                    FseAlphabet::LiteralsLengths => LITERALS_LENGTH_CODES[code],
                    FseAlphabet::MatchLengths => MATCH_LENGTH_CODES[code],
                    FseAlphabet::Offsets
                    | FseAlphabet::HuffmanWeights
                    | FseAlphabet::DictionaryHuffmanWeights => (1 << entry.symbol, entry.symbol),
                };
                let row = folded.row(state);
                assert_eq!(
                    (row.base_value, row.extra_bits),
                    expected,
                    "{alphabet:?} {state}"
                );
            }
        }
    }
}

/// One refill per sequence against the stepwise reads of the exact path, on streams written by
/// the bit writer.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod refill_once_tests {
    use super::{
        BackwardBitReader, FoldedRow, SequenceRows, read_sequence_and_next_states,
        read_sequence_values, update_states,
    };
    use crate::bit_writer::BitWriter;
    use crate::bits::BITS_AVAILABLE_AFTER_REFILL;

    fn row(extra_bits: u8, state_bits: u8) -> FoldedRow {
        FoldedRow {
            base_value: 1 << extra_bits.min(31),
            extra_bits,
            state_bits,
            next_state_base: 7,
        }
    }

    fn rows(offset_extra: u8, length_extra: u8, state_bits: u8) -> SequenceRows {
        SequenceRows {
            literals_length: row(length_extra, state_bits),
            offset: row(offset_extra, state_bits),
            match_length: row(length_extra, state_bits),
        }
    }

    /// A stream of `field_count` fields of `width` bits, all ones, behind a little room.
    fn stream(field_count: u32, width: u32) -> Vec<u8> {
        let mut writer = BitWriter::with_capacity(64);
        for _ in 0..field_count {
            writer.write_bits(u64::MAX, width);
        }
        writer.write_bits(0b1010, 4);
        writer.finish_with_end_mark()
    }

    /// Both ways of reading, from the same start: their sequences, states and positions.
    fn both_ways(bytes: &[u8], rows: SequenceRows) {
        let mut stepwise = BackwardBitReader::new(bytes).unwrap();
        stepwise.refill();
        let mut once = stepwise.clone();
        let raw = read_sequence_values(&mut stepwise, rows).unwrap();
        let states = update_states(&mut stepwise, rows);
        let (raw_once, states_once) = read_sequence_and_next_states(&mut once, rows).unwrap();
        assert_eq!(raw.offset_value, raw_once.offset_value);
        assert_eq!(raw.match_length, raw_once.match_length);
        assert_eq!(raw.literals_length, raw_once.literals_length);
        assert_eq!(states.literals_length, states_once.literals_length);
        assert_eq!(states.match_length, states_once.match_length);
        assert_eq!(states.offset, states_once.offset);
        assert_eq!(stepwise.is_overrun(), once.is_overrun());
        assert_eq!(stepwise.is_exactly_consumed(), once.is_exactly_consumed());
    }

    #[test]
    fn passing_a_sequence_that_fits_one_refill_reads_as_the_stepwise_reads() {
        let typical = rows(17, 2, 6);
        assert!(typical.bits_needed() <= BITS_AVAILABLE_AFTER_REFILL);
        both_ways(&stream(12, 9), typical);
    }

    #[test]
    fn breaking_a_stream_too_short_overruns_the_same_way_on_both_paths() {
        let typical = rows(17, 2, 6);
        let short_stream = stream(1, 5);
        both_ways(&short_stream, typical);
        let mut reader = BackwardBitReader::new(&short_stream).unwrap();
        let (raw, _) = read_sequence_and_next_states(&mut reader, typical).unwrap();
        // The 17 offset bits: the 4-bit field, the 5-bit field, then 8 bits before the
        // stream's first bit, which read as zeros.
        let expected_extra = 0b1_0101_1111_0000_0000;
        assert_eq!(raw.offset_value, (1 << 17) + expected_extra);
        assert!(reader.is_overrun());
    }

    #[test]
    fn neutral_a_sequence_too_long_for_one_refill_still_reads_as_the_stepwise_reads() {
        let long = rows(31, 16, 9);
        assert!(long.bits_needed() > BITS_AVAILABLE_AFTER_REFILL);
        both_ways(&stream(16, 16), long);
    }

    #[test]
    fn inverse_written_fields_come_back_in_the_specifications_order() {
        // Written in the encoder's order (state transitions, then the extra bits of
        // literals, match and offset), read back offset first.
        let mut writer = BitWriter::with_capacity(16);
        for (value, width) in [(0b11, 2), (0b01, 2), (0b10, 2), (5, 3), (9, 4), (0x155, 9)] {
            writer.write_bits(value, width);
        }
        let bytes = writer.finish_with_end_mark();
        let mut reader = BackwardBitReader::new(&bytes).unwrap();
        let rows = SequenceRows {
            literals_length: row(3, 2),
            offset: row(9, 2),
            match_length: row(4, 2),
        };
        let (raw, states) = read_sequence_and_next_states(&mut reader, rows).unwrap();
        assert_eq!(raw.offset_value, (1 << 9) + 0x155);
        assert_eq!(raw.match_length, (1 << 4) + 9);
        assert_eq!(raw.literals_length, (1 << 3) + 5);
        assert_eq!(states.literals_length, 7 + 0b10);
        assert_eq!(states.match_length, 7 + 0b01);
        assert_eq!(states.offset, 7 + 0b11);
        assert!(reader.is_exactly_consumed());
    }

    #[test]
    fn derived_the_bits_needed_are_the_six_counts_and_stay_bounded() {
        assert_eq!(rows(17, 2, 6).bits_needed(), 17 + 2 + 2 + 3 * 6);
        let largest = SequenceRows {
            literals_length: row(16, 9),
            offset: row(31, 8),
            match_length: row(16, 9),
        };
        assert_eq!(largest.bits_needed(), 31 + 16 + 16 + 9 + 9 + 8);
    }
}

/// Folding only the replaced tables into kept rows.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod refold_tests {
    use super::{
        FoldingWork, SequenceDecoding, SequenceTables, SequencesError, TableChange, TableChanges,
        read_section_head,
    };
    use crate::fse::{FseAlphabet, FseDecodeTable, predefined_table};

    fn predefined_tables() -> SequenceTables {
        SequenceTables {
            literals_lengths: Some(predefined_table(FseAlphabet::LiteralsLengths)),
            offsets: Some(predefined_table(FseAlphabet::Offsets)),
            match_lengths: Some(predefined_table(FseAlphabet::MatchLengths)),
        }
    }

    /// The rows each table's states reach, as (base value, extra bits, state bits).
    fn reached_rows(decoding: &SequenceDecoding, tables: &SequenceTables) -> Vec<(u32, u8, u8)> {
        let mut rows = Vec::new();
        let pairs = [
            (&decoding.literals_lengths, tables.literals_lengths.as_ref()),
            (&decoding.offsets, tables.offsets.as_ref()),
            (&decoding.match_lengths, tables.match_lengths.as_ref()),
        ];
        for (folded, table) in pairs {
            for state in 0..table.unwrap().entries().len() {
                let row = folded.row(state);
                rows.push((row.base_value, row.extra_bits, row.state_bits));
            }
        }
        rows
    }

    #[test]
    fn passing_a_replaced_table_is_folded_again_and_a_kept_one_is_not() {
        let tables = predefined_tables();
        let mut decoding = SequenceDecoding::fold(&tables).unwrap();
        let mut changed = tables.clone();
        changed.offsets = Some(FseDecodeTable::single_symbol(7));
        let only_offsets = TableChanges {
            offsets: TableChange::Replaced,
            ..TableChanges::NONE
        };
        decoding.refold(&changed, only_offsets).unwrap();
        assert_eq!(decoding.offsets.row(0).base_value, 1 << 7);
        assert_eq!(decoding.offsets.accuracy_log, 0);
        let fresh = SequenceDecoding::fold(&changed).unwrap();
        assert_eq!(
            reached_rows(&decoding, &changed),
            reached_rows(&fresh, &changed)
        );
    }

    /// The format's own tables are folded once for all the decoders there are, and copied once in each.
    #[test]
    fn derived_the_predefined_tables_are_copied_once_and_never_folded() {
        let tables = predefined_tables();
        let mut decoding = SequenceDecoding::fold(&tables).unwrap();
        for _ in 0..10 {
            decoding.refold(&tables, TableChanges::ALL).unwrap();
        }
        let three_copies = FoldingWork {
            folded: 0,
            copied: 3,
        };
        assert_eq!(decoding.work(), three_copies);
        let mut described = tables.clone();
        described.offsets = Some(FseDecodeTable::single_symbol(7));
        decoding.refold(&described, TableChanges::ALL).unwrap();
        decoding.refold(&tables, TableChanges::ALL).unwrap();
        let one_folded_and_its_place_taken_back = FoldingWork {
            folded: 1,
            copied: 4,
        };
        assert_eq!(decoding.work(), one_folded_and_its_place_taken_back);
    }

    #[test]
    fn breaking_a_replaced_table_that_is_absent_is_refused_with_its_alphabet() {
        let mut decoding = SequenceDecoding::fold(&predefined_tables()).unwrap();
        let mut missing = predefined_tables();
        missing.match_lengths = None;
        let refusal = decoding.refold(&missing, TableChanges::ALL);
        assert_eq!(
            refusal,
            Err(SequencesError::MissingRepeatTable {
                alphabet: FseAlphabet::MatchLengths,
            })
        );
    }

    #[test]
    fn neutral_a_section_in_repeat_mode_keeps_its_tables() {
        let mut tables = predefined_tables();
        // One sequence, all three tables in Repeat_Mode (0b11_11_11_00), a bitstream byte.
        let section = [1_u8, 0b1111_1100, 0x80];
        let head = read_section_head(&section, 1 << 17, &mut tables).unwrap();
        assert_eq!(head.changes, TableChanges::NONE);
        assert_eq!(tables, predefined_tables());
    }

    #[test]
    fn inverse_folding_the_same_tables_again_changes_no_reached_row() {
        let tables = predefined_tables();
        let mut decoding = SequenceDecoding::fold(&tables).unwrap();
        let before = reached_rows(&decoding, &tables);
        decoding.refold(&tables, TableChanges::ALL).unwrap();
        assert_eq!(reached_rows(&decoding, &tables), before);
    }

    #[test]
    fn derived_predefined_rle_and_described_modes_replace_their_table() {
        let mut tables = predefined_tables();
        // Literals lengths predefined (00), offsets RLE (01), match lengths repeat (11).
        let section = [1_u8, 0b0001_1100, 5, 0x80];
        let head = read_section_head(&section, 1 << 17, &mut tables).unwrap();
        assert_eq!(
            head.changes,
            TableChanges {
                literals_lengths: TableChange::Replaced,
                offsets: TableChange::Replaced,
                match_lengths: TableChange::Kept,
            }
        );
    }
}

/// The exact path's one refill per sequence against the stepwise reads it replaces, on random
/// bitstreams: the same sequences, or the same refusal.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod exact_path_refill_tests {
    use super::{
        BackwardBitReader, INITIAL_REPEAT_OFFSETS, Sequence, SequenceDecoding, SequenceTables,
        SequencesError, decode_sequences_section, read_sequence_values, resolve_offset,
        update_states,
    };
    use crate::bits::BitstreamError;
    use crate::fse::{FseAlphabet, predefined_table};
    use crate::sequences_encode::{
        EncodedSequence, SequenceTablesState, SequencesWorkspace, write_sequences_section,
    };

    fn predefined_tables() -> SequenceTables {
        SequenceTables {
            literals_lengths: Some(predefined_table(FseAlphabet::LiteralsLengths)),
            offsets: Some(predefined_table(FseAlphabet::Offsets)),
            match_lengths: Some(predefined_table(FseAlphabet::MatchLengths)),
        }
    }

    /// The exact path as it was: values, then the next states, each group refilled.
    fn decode_stepwise(
        decoding: &SequenceDecoding,
        bitstream: &[u8],
        sequence_count: usize,
    ) -> Result<Vec<Sequence>, SequencesError> {
        let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
        let mut sequences = Vec::new();
        let mut reader = BackwardBitReader::new(bitstream).map_err(SequencesError::Bitstream)?;
        let mut states = decoding.read_initial_states(&mut reader);
        for sequence_index in 0..sequence_count {
            let rows = decoding.rows_of(states);
            let raw = read_sequence_values(&mut reader, rows)?;
            let offset =
                resolve_offset(raw.offset_value, raw.literals_length, &mut repeat_offsets)?;
            sequences.push(Sequence {
                literals_length: raw.literals_length,
                match_length: raw.match_length,
                offset,
            });
            if sequence_index + 1 < sequence_count {
                states = update_states(&mut reader, rows);
            }
        }
        if !reader.is_exactly_consumed() {
            return Err(SequencesError::BitstreamNotExactlyConsumed);
        }
        Ok(sequences)
    }

    fn decode_once_per_sequence(
        decoding: &SequenceDecoding,
        bitstream: &[u8],
        sequence_count: usize,
    ) -> Result<Vec<Sequence>, SequencesError> {
        let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
        let mut sequences = Vec::new();
        decoding
            .decode_all(
                bitstream,
                sequence_count,
                &mut repeat_offsets,
                &mut sequences,
            )
            .map(|()| sequences)
    }

    /// Pseudo-random bytes, the last one nonzero (it carries the end mark).
    fn random_stream(length: usize, seed: u64) -> Vec<u8> {
        let mut state = seed.wrapping_mul(0x2545_F491_4F6C_DD1D) | 1;
        let mut bytes: Vec<u8> = (0..length)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state.to_le_bytes()[3]
            })
            .collect();
        if let Some(last) = bytes.last_mut() {
            *last |= 1;
        }
        bytes
    }

    #[test]
    fn passing_an_exactly_consumed_stream_gives_the_same_sequences() {
        let decoding = SequenceDecoding::fold(&predefined_tables()).unwrap();
        let mut agreements = 0;
        for seed in 0..4_000 {
            let stream = random_stream(1 + seed % 40, seed as u64);
            for sequence_count in 1..=12 {
                let stepwise = decode_stepwise(&decoding, &stream, sequence_count);
                let once = decode_once_per_sequence(&decoding, &stream, sequence_count);
                assert_eq!(once, stepwise, "seed {seed}, {sequence_count} sequences");
                agreements += usize::from(once.is_ok());
            }
        }
        assert!(agreements > 0, "some random streams decode exactly");
    }

    #[test]
    fn breaking_an_empty_or_unmarked_stream_is_refused_as_before() {
        let decoding = SequenceDecoding::fold(&predefined_tables()).unwrap();
        for (stream, error) in [
            (Vec::new(), BitstreamError::Empty),
            (vec![0x35, 0x00], BitstreamError::MissingEndMark),
        ] {
            let refusal = decode_once_per_sequence(&decoding, &stream, 3);
            assert_eq!(refusal, Err(SequencesError::Bitstream(error)));
            assert_eq!(refusal, decode_stepwise(&decoding, &stream, 3));
        }
    }

    #[test]
    fn neutral_a_single_sequence_reads_no_next_state_either_way() {
        let decoding = SequenceDecoding::fold(&predefined_tables()).unwrap();
        for seed in 0..500 {
            let stream = random_stream(1 + seed % 8, seed as u64 + 7);
            let once = decode_once_per_sequence(&decoding, &stream, 1);
            assert_eq!(once, decode_stepwise(&decoding, &stream, 1), "seed {seed}");
        }
    }

    #[test]
    fn inverse_sequences_the_encoder_writes_are_read_back_by_the_exact_path() {
        for count in [1_u32, 2, 3, 50, 700] {
            let encoded: Vec<EncodedSequence> = (0..count)
                .map(|index| EncodedSequence {
                    literals_length: 1 + index % 70,
                    match_length: 3 + (index * 7) % 300,
                    offset_value: 4 + (index * 977) % 100_000,
                })
                .collect();
            let mut section = Vec::new();
            write_sequences_section(
                &encoded,
                &SequenceTablesState::default(),
                &mut SequencesWorkspace::default(),
                &mut section,
            );
            let mut tables = SequenceTables::default();
            let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
            let mut decoded = Vec::new();
            decode_sequences_section(
                &section,
                1 << 17,
                &mut tables,
                &mut repeat_offsets,
                &mut decoded,
            )
            .unwrap();
            let expected: Vec<Sequence> = encoded
                .iter()
                .map(|sequence| Sequence {
                    literals_length: sequence.literals_length,
                    match_length: sequence.match_length,
                    offset: sequence.offset_value - 3,
                })
                .collect();
            assert_eq!(decoded, expected, "{count} sequences");
        }
    }

    #[test]
    fn derived_every_refusal_variant_is_the_stepwise_one() {
        let decoding = SequenceDecoding::fold(&predefined_tables()).unwrap();
        let mut refusals = Vec::new();
        for seed in 0..3_000 {
            let stream = random_stream(2 + seed % 30, seed as u64 + 13);
            let once = decode_once_per_sequence(&decoding, &stream, 1 + seed % 9);
            assert_eq!(once, decode_stepwise(&decoding, &stream, 1 + seed % 9));
            if let Err(error) = once
                && !refusals.contains(&error)
            {
                refusals.push(error);
            }
        }
        assert!(refusals.contains(&SequencesError::BitstreamNotExactlyConsumed));
        assert!(refusals.contains(&SequencesError::ZeroOffset));
    }
}

/// The repeat offsets resolved without a branch against the specification's rule as
/// `resolve_offset` writes it.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod branchless_offset_tests {
    use super::{
        INITIAL_REPEAT_OFFSETS, SequencesError, resolve_offset, resolve_offset_without_branches,
    };

    /// Repeat offset states, including first offsets of 1 and 2 (the edge of the
    /// "first minus one" choice) and equal offsets.
    fn repeat_states() -> Vec<[u32; 3]> {
        let mut states = vec![INITIAL_REPEAT_OFFSETS];
        for first in [1_u32, 2, 3, 9, 1_000, u32::MAX - 3] {
            for second in [1_u32, 4, 77] {
                for third in [1_u32, 8, 65_536] {
                    states.push([first, second, third]);
                }
            }
        }
        states
    }

    #[test]
    fn passing_every_offset_value_resolves_as_the_specification_rule() {
        for state in repeat_states() {
            for offset_value in (1..=8).chain([100, 1 << 20, u32::MAX]) {
                for literals_length in [0_u32, 1, 17] {
                    let mut exact = state;
                    let mut branchless = state;
                    let expected = resolve_offset(offset_value, literals_length, &mut exact);
                    let found = resolve_offset_without_branches(
                        offset_value,
                        literals_length,
                        &mut branchless,
                    );
                    if let Ok(offset) = expected {
                        assert_eq!(found, offset, "{state:?} {offset_value} {literals_length}");
                        assert_eq!(
                            branchless, exact,
                            "{state:?} {offset_value} {literals_length}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn breaking_first_minus_one_of_an_offset_1_resolves_to_zero_where_the_rule_refuses() {
        let mut exact = [1, 4, 8];
        let mut branchless = [1, 4, 8];
        assert_eq!(
            resolve_offset(3, 0, &mut exact).err(),
            Some(SequencesError::ZeroOffset)
        );
        assert_eq!(resolve_offset_without_branches(3, 0, &mut branchless), 0);
        // With literals, the same value names the third repeat offset: no refusal.
        let mut with_literals = [1, 4, 8];
        assert_eq!(resolve_offset_without_branches(3, 5, &mut with_literals), 8);
    }

    #[test]
    fn neutral_the_first_repeat_with_literals_moves_no_offset() {
        for state in repeat_states() {
            let mut branchless = state;
            let offset = resolve_offset_without_branches(1, 5, &mut branchless);
            assert_eq!(offset, state[0]);
            assert_eq!(branchless, state);
        }
    }

    #[test]
    fn inverse_a_new_offset_then_its_repeat_give_it_back() {
        let mut offsets = INITIAL_REPEAT_OFFSETS;
        let new = resolve_offset_without_branches(1_000 + 3, 9, &mut offsets);
        assert_eq!(new, 1_000);
        assert_eq!(offsets, [1_000, 1, 4]);
        // The second repeat swaps the first two; repeating it swaps them back.
        assert_eq!(resolve_offset_without_branches(2, 9, &mut offsets), 1);
        assert_eq!(resolve_offset_without_branches(2, 9, &mut offsets), 1_000);
        assert_eq!(offsets, [1_000, 1, 4]);
    }

    #[test]
    fn derived_zero_is_returned_exactly_where_the_rule_refuses() {
        for state in repeat_states() {
            for offset_value in 1..=6 {
                for literals_length in [0_u32, 3] {
                    let mut exact = state;
                    let mut branchless = state;
                    let refused =
                        resolve_offset(offset_value, literals_length, &mut exact).is_err();
                    let found = resolve_offset_without_branches(
                        offset_value,
                        literals_length,
                        &mut branchless,
                    );
                    assert_eq!(
                        found == 0,
                        refused,
                        "{state:?} {offset_value} {literals_length}"
                    );
                }
            }
        }
    }
}

/// A folded row written as one word: its fields, the word's parts and the code values agree,
/// and an out-of-alphabet symbol is still refused.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod row_word_tests {
    use super::{
        CodeValues, EXTRA_BITS_SHIFT, FoldedRow, FoldedTable, NEXT_STATE_BASE_SHIFT,
        STATE_BITS_SHIFT, SequencesError, code_value,
    };
    use crate::fse::{FseAlphabet, FseDecodeEntry, FseDecodeTable, NormalizedDistribution};

    /// The word of a row, field by field, as the specification's tables give them.
    fn word_of_fields(
        base_value: u32,
        next_state_base: u16,
        extra_bits: u8,
        state_bits: u8,
    ) -> u64 {
        u64::from(base_value)
            | (u64::from(next_state_base) << NEXT_STATE_BASE_SHIFT)
            | (u64::from(extra_bits) << EXTRA_BITS_SHIFT)
            | (u64::from(state_bits) << STATE_BITS_SHIFT)
    }

    #[test]
    fn passing_a_word_gives_back_every_field() {
        for (base_value, next_state_base, extra_bits, state_bits) in [
            (0, 0, 0, 0),
            (1, 1, 1, 1),
            (65_539, 511, 16, 9),
            (1 << 31, 255, 31, 8),
            (u32::MAX, u16::MAX, u8::MAX, u8::MAX),
        ] {
            let row = FoldedRow::from_word(word_of_fields(
                base_value,
                next_state_base,
                extra_bits,
                state_bits,
            ));
            assert_eq!(row.base_value, base_value);
            assert_eq!(row.next_state_base, next_state_base);
            assert_eq!(row.extra_bits, extra_bits);
            assert_eq!(row.state_bits, state_bits);
        }
    }

    #[test]
    fn breaking_a_symbol_past_the_offset_codes_is_refused_through_the_word_fold() {
        // 33 symbols at accuracy 5, no "less than 1": the fold without a spread pass.
        let mut probabilities = vec![1_i16; 32];
        probabilities.push(0);
        probabilities[31] = 0;
        probabilities.push(1);
        let distribution = NormalizedDistribution::from_probabilities(5, &probabilities);
        let table = FseDecodeTable::from_distribution(&distribution);
        let refusal = FoldedTable::fold(&table, FseAlphabet::Offsets);
        assert_eq!(refusal.err(), Some(SequencesError::CodeOutOfRange));
    }

    #[test]
    fn neutral_the_row_is_one_word_and_its_layout_keeps_the_fields_apart() {
        assert_eq!(size_of::<FoldedRow>(), size_of::<u64>());
        let only_state_bits = FoldedRow::from_word(word_of_fields(0, 0, 0, 7));
        assert_eq!(
            (
                only_state_bits.base_value,
                only_state_bits.next_state_base,
                only_state_bits.extra_bits
            ),
            (0, 0, 0)
        );
        let only_extra_bits = FoldedRow::from_word(word_of_fields(0, 0, 5, 0));
        assert_eq!(
            (
                only_extra_bits.base_value,
                only_extra_bits.next_state_base,
                only_extra_bits.state_bits
            ),
            (0, 0, 0)
        );
    }

    #[test]
    fn inverse_a_row_of_an_entry_carries_the_entry_and_its_code() {
        let codes = CodeValues::of_alphabet(FseAlphabet::MatchLengths);
        for symbol in 0..=52_u8 {
            let entry = FseDecodeEntry {
                symbol,
                bit_count: symbol % 10,
                baseline: u16::from(symbol) * 9,
            };
            let row = FoldedRow::of_entry(entry, codes);
            let (base_value, extra_bits) = code_value(FseAlphabet::MatchLengths, symbol).unwrap();
            assert_eq!(row.base_value, base_value);
            assert_eq!(row.extra_bits, extra_bits);
            assert_eq!(row.state_bits, entry.bit_count);
            assert_eq!(row.next_state_base, entry.baseline);
        }
    }

    #[test]
    fn derived_every_code_word_holds_the_specifications_value() {
        for (alphabet, last) in [
            (FseAlphabet::LiteralsLengths, 35_u8),
            (FseAlphabet::MatchLengths, 52),
            (FseAlphabet::Offsets, 31),
        ] {
            let codes = CodeValues::of_alphabet(alphabet);
            for symbol in 0..=last {
                let (base_value, extra_bits) = code_value(alphabet, symbol).unwrap();
                assert_eq!(
                    codes.word_of(symbol),
                    word_of_fields(base_value, 0, extra_bits, 0),
                    "{alphabet:?} {symbol}"
                );
            }
        }
    }
}

/// A new offset selected as the fourth repeat choice, `Repeated_Offset1 - 1`: both move the
/// repeat offsets the same way, only the offset put first differs.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod offset_kind_tests {
    use super::{resolve_offset, resolve_offset_without_branches};

    const STATES: [[u32; 3]; 4] = [[1, 4, 8], [9, 1_000, 3], [70_000, 70_000, 2], [2, 3, 4]];

    #[test]
    fn passing_a_new_offset_moves_the_repeat_offsets_as_the_first_minus_one_does() {
        for state in STATES {
            let mut after_new = state;
            let mut after_first_minus_one = state;
            let new = resolve_offset_without_branches(500 + 3, 5, &mut after_new);
            let first_minus_one = resolve_offset_without_branches(3, 0, &mut after_first_minus_one);
            assert_eq!(new, 500);
            assert_eq!(after_new, [500, state[0], state[1]]);
            assert_eq!(first_minus_one, state[0] - 1);
            assert_eq!(after_new[1..], after_first_minus_one[1..], "{state:?}");
        }
    }

    #[test]
    fn breaking_the_first_minus_one_of_an_offset_1_is_zero_and_a_new_offset_never_is() {
        let mut refused = [1, 4, 8];
        assert_eq!(resolve_offset_without_branches(3, 0, &mut refused), 0);
        for offset_value in [4_u32, 5, 1 << 20, u32::MAX] {
            let mut state = [1, 4, 8];
            assert_ne!(
                resolve_offset_without_branches(offset_value, 0, &mut state),
                0,
                "{offset_value}"
            );
        }
    }

    #[test]
    fn neutral_a_new_offset_does_not_depend_on_the_literals_length() {
        for state in STATES {
            let mut without_literals = state;
            let mut with_literals = state;
            let first = resolve_offset_without_branches(77 + 3, 0, &mut without_literals);
            let second = resolve_offset_without_branches(77 + 3, 9, &mut with_literals);
            assert_eq!(first, second);
            assert_eq!(without_literals, with_literals);
        }
    }

    #[test]
    fn inverse_the_third_repeat_after_a_new_offset_brings_back_the_old_second() {
        let mut offsets = [10, 20, 30];
        assert_eq!(resolve_offset_without_branches(40 + 3, 1, &mut offsets), 40);
        assert_eq!(offsets, [40, 10, 20]);
        assert_eq!(resolve_offset_without_branches(3, 1, &mut offsets), 20);
        assert_eq!(offsets, [20, 40, 10]);
    }

    #[test]
    fn derived_every_small_offset_value_resolves_as_the_rule_from_varied_states() {
        let mut state_seed = 0x9E37_79B9_u32;
        for _ in 0..200 {
            let mut state = [0_u32; 3];
            for slot in &mut state {
                state_seed ^= state_seed << 13;
                state_seed ^= state_seed >> 17;
                state_seed ^= state_seed << 5;
                *slot = 1 + state_seed % 5_000;
            }
            for offset_value in 1..=40 {
                for literals_length in [0_u32, 1] {
                    let mut exact = state;
                    let mut branchless = state;
                    let expected = resolve_offset(offset_value, literals_length, &mut exact);
                    let found = resolve_offset_without_branches(
                        offset_value,
                        literals_length,
                        &mut branchless,
                    );
                    match expected {
                        Ok(offset) => {
                            assert_eq!(found, offset);
                            assert_eq!(branchless, exact);
                        }
                        Err(_) => assert_eq!(found, 0),
                    }
                }
            }
        }
    }
}

/// Tables built and folded faster: the code values looked up once per table, the bad symbol
/// checked once per table.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod per_table_code_tests {
    use super::{
        CodeValues, FoldedTable, LITERALS_LENGTH_CODES, LITERALS_LENGTH_VALUES, MATCH_LENGTH_CODES,
        MATCH_LENGTH_VALUES, OFFSET_VALUES, SequencesError, code_value, code_words,
    };
    use crate::fse::{FseAlphabet, FseDecodeTable, NormalizedDistribution, predefined_table};

    const SEQUENCE_ALPHABETS: [FseAlphabet; 3] = [
        FseAlphabet::LiteralsLengths,
        FseAlphabet::Offsets,
        FseAlphabet::MatchLengths,
    ];

    #[test]
    fn passing_every_code_value_is_the_one_of_its_code() {
        for alphabet in SEQUENCE_ALPHABETS {
            let codes = CodeValues::of_alphabet(alphabet);
            let largest = codes.largest_symbol.unwrap();
            for code in 0..=largest {
                assert_eq!(
                    Ok(codes.value_of(code)),
                    code_value(alphabet, code),
                    "{alphabet:?} {code}"
                );
            }
        }
    }

    #[test]
    fn breaking_a_bad_symbol_in_the_last_state_alone_refuses_the_fold() {
        // Accuracy 5: symbol 0 everywhere but the last state, which gets symbol 40 (past
        // the 36 literals length codes).
        let mut probabilities = vec![0_i16; 41];
        probabilities[0] = 31;
        probabilities[40] = -1;
        let distribution = NormalizedDistribution::from_probabilities(5, &probabilities);
        let table = FseDecodeTable::from_distribution(&distribution);
        assert_eq!(table.entries().last().unwrap().symbol, 40);
        let refusal = FoldedTable::fold(&table, FseAlphabet::LiteralsLengths);
        assert_eq!(refusal.err(), Some(SequencesError::CodeOutOfRange));
        // The same table folds as offsets, whose codes go up to 31: still refused.
        let as_offsets = FoldedTable::fold(&table, FseAlphabet::Offsets);
        assert_eq!(as_offsets.err(), Some(SequencesError::CodeOutOfRange));
    }

    #[test]
    fn neutral_the_huffman_weights_alphabets_fold_nothing() {
        for alphabet in [
            FseAlphabet::HuffmanWeights,
            FseAlphabet::DictionaryHuffmanWeights,
        ] {
            assert_eq!(CodeValues::of_alphabet(alphabet).largest_symbol, None);
            let refusal = FoldedTable::fold(&FseDecodeTable::single_symbol(0), alphabet);
            assert_eq!(refusal.err(), Some(SequencesError::CodeOutOfRange));
        }
    }

    #[test]
    fn inverse_each_folded_row_gives_back_its_states_code_value() {
        for alphabet in SEQUENCE_ALPHABETS {
            let table = predefined_table(alphabet);
            let folded = FoldedTable::fold(&table, alphabet).unwrap();
            for (state, entry) in table.entries().iter().enumerate() {
                let row = folded.row(state);
                assert_eq!(
                    Ok((row.base_value, row.extra_bits)),
                    code_value(alphabet, entry.symbol)
                );
            }
        }
    }

    #[test]
    fn derived_the_code_values_are_the_specifications_tables() {
        let literals = CodeValues::of_alphabet(FseAlphabet::LiteralsLengths);
        assert_eq!(literals.largest_symbol, Some(35));
        assert_eq!(&LITERALS_LENGTH_VALUES[..36], &LITERALS_LENGTH_CODES);
        assert_eq!(literals.words, code_words(&LITERALS_LENGTH_VALUES));
        let matches = CodeValues::of_alphabet(FseAlphabet::MatchLengths);
        assert_eq!(matches.largest_symbol, Some(52));
        assert_eq!(&MATCH_LENGTH_VALUES[..53], &MATCH_LENGTH_CODES);
        assert_eq!(matches.words, code_words(&MATCH_LENGTH_VALUES));
        let offsets = CodeValues::of_alphabet(FseAlphabet::Offsets);
        assert_eq!(offsets.largest_symbol, Some(31));
        assert_eq!(OFFSET_VALUES[31], (1 << 31, 31));
        assert_eq!(offsets.words, code_words(&OFFSET_VALUES));
    }
}

/// Folded rows built straight from the distribution, the exact rows built only when read,
/// against the fold of the built rows.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod direct_fold_tests {
    use super::{FoldedTable, SequenceDecoding, SequenceTables, SequencesError, read_section_head};
    use crate::fse::{FseAlphabet, FseDecodeTable, NormalizedDistribution};
    use crate::fse_encode::{normalize_counts, write_distribution};

    /// Pseudo-random symbol counts, some of them zero.
    fn counts(symbol_count: usize, seed: u64) -> Vec<u32> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..symbol_count)
            .map(|symbol| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                u32::try_from(state % 400).unwrap() * u32::from(symbol % 7 != 5)
            })
            .collect()
    }

    /// Every field of the rows a table's states reach.
    fn reached_rows(folded: &FoldedTable) -> Vec<(u32, u8, u8, u16)> {
        let states = 1_usize << folded.accuracy_log;
        folded.rows[..states]
            .iter()
            .map(|row| {
                (
                    row.base_value,
                    row.extra_bits,
                    row.state_bits,
                    row.next_state_base,
                )
            })
            .collect()
    }

    const SEQUENCE_ALPHABETS: [FseAlphabet; 3] = [
        FseAlphabet::LiteralsLengths,
        FseAlphabet::MatchLengths,
        FseAlphabet::Offsets,
    ];

    #[test]
    fn passing_rows_folded_from_the_distribution_are_those_of_the_built_rows() {
        for alphabet in SEQUENCE_ALPHABETS {
            let symbol_count = usize::from(alphabet.largest_symbol()) + 1;
            for accuracy_log in 5..=alphabet.largest_accuracy_log() {
                for seed in 0..20 {
                    let distribution = normalize_counts(&counts(symbol_count, seed), accuracy_log);
                    let described = FseDecodeTable::from_distribution(&distribution);
                    let direct = FoldedTable::fold(&described, alphabet).unwrap();
                    assert!(described.built_entries().is_none());
                    let built = FseDecodeTable::from_distribution(&distribution);
                    assert_eq!(built.entries().len(), 1 << accuracy_log);
                    let from_rows = FoldedTable::fold(&built, alphabet).unwrap();
                    assert_eq!(direct.accuracy_log, from_rows.accuracy_log);
                    assert_eq!(
                        reached_rows(&direct),
                        reached_rows(&from_rows),
                        "{alphabet:?} {accuracy_log} {seed}"
                    );
                }
            }
        }
    }

    #[test]
    fn breaking_a_symbol_past_the_alphabet_is_refused_folded_either_way() {
        // 40 literals length codes, where the alphabet stops at 35.
        let mut probabilities = vec![1_i16; 40];
        probabilities[0] = 64 - 39;
        let distribution = NormalizedDistribution::from_probabilities(6, &probabilities);
        let described = FseDecodeTable::from_distribution(&distribution);
        let direct = FoldedTable::fold(&described, FseAlphabet::LiteralsLengths);
        assert!(matches!(direct, Err(SequencesError::CodeOutOfRange)));
        let built = FseDecodeTable::from_distribution(&distribution);
        assert_eq!(built.entries().len(), 64);
        let from_rows = FoldedTable::fold(&built, FseAlphabet::LiteralsLengths);
        assert!(matches!(from_rows, Err(SequencesError::CodeOutOfRange)));
    }

    #[test]
    fn neutral_the_fast_paths_fold_leaves_the_exact_rows_unbuilt() {
        let mut descriptions = write_distribution(&normalize_counts(&counts(36, 1), 9));
        descriptions.extend(write_distribution(&normalize_counts(&counts(29, 2), 8)));
        descriptions.extend(write_distribution(&normalize_counts(&counts(53, 3), 9)));
        // One sequence, the three tables described (10 10 10 00), a bitstream byte.
        let mut section = vec![1, 0b1010_1000];
        section.extend(descriptions);
        section.push(0x80);
        let mut tables = SequenceTables::default();
        read_section_head(&section, 1 << 17, &mut tables).unwrap();
        SequenceDecoding::fold(&tables).unwrap();
        let described = [
            &tables.literals_lengths,
            &tables.offsets,
            &tables.match_lengths,
        ];
        for table in described {
            assert!(table.as_ref().unwrap().built_entries().is_none());
        }
    }

    #[test]
    fn inverse_a_table_described_again_drops_the_rows_of_the_previous_distribution() {
        let large = normalize_counts(&counts(53, 4), 9);
        let small = normalize_counts(&counts(20, 5), 5);
        let mut table = FseDecodeTable::from_distribution(&large);
        assert_eq!(table.entries().len(), 512);
        table.rebuild_from_distribution(&small);
        assert!(table.built_entries().is_none());
        let fresh = FseDecodeTable::from_distribution(&small);
        assert_eq!(table.entries(), fresh.entries());
    }

    #[test]
    fn derived_tables_compare_equal_whether_their_rows_are_built_or_not() {
        let distribution = normalize_counts(&counts(36, 6), 7);
        let unbuilt = FseDecodeTable::from_distribution(&distribution);
        let built = FseDecodeTable::from_distribution(&distribution);
        assert_eq!(built.entries().len(), 128);
        assert!(unbuilt.built_entries().is_none());
        assert_eq!(unbuilt, built);
        let other = FseDecodeTable::from_distribution(&normalize_counts(&counts(36, 7), 7));
        assert_ne!(unbuilt, other);
    }
}

/// Length and offset values without conversions that cannot fail.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod value_conversion_tests {
    use super::{
        FoldedRow, LARGEST_LENGTH_EXTRA_BITS, LITERALS_LENGTH_CODES, MATCH_LENGTH_CODES,
        SequencesError, length_value, offset_value,
    };
    use crate::fse::FseAlphabet;

    fn row(base_value: u32, extra_bits: u8) -> FoldedRow {
        FoldedRow {
            base_value,
            extra_bits,
            ..FoldedRow::default()
        }
    }

    #[test]
    fn passing_every_length_code_with_its_largest_extra_value_adds_up() {
        for (base_value, extra_bits) in LITERALS_LENGTH_CODES.iter().chain(&MATCH_LENGTH_CODES) {
            let largest_extra = (1_u64 << extra_bits) - 1;
            let expected = u64::from(*base_value) + largest_extra;
            let value = length_value(row(*base_value, *extra_bits), largest_extra);
            assert_eq!(u64::from(value), expected, "{base_value} {extra_bits}");
        }
    }

    #[test]
    fn breaking_an_offset_past_u32_is_refused_as_a_code_out_of_range() {
        let beyond = offset_value(row(1 << 31, 31), 1 << 31);
        assert_eq!(beyond, Err(SequencesError::CodeOutOfRange));
    }

    #[test]
    fn neutral_the_masks_change_no_value_the_format_allows() {
        for extra in [0_u64, 1, 255, 65_535] {
            assert_eq!(
                length_value(row(65_539, 16), extra),
                65_539 + u32::try_from(extra).unwrap()
            );
        }
        let largest_offset = offset_value(row(1 << 31, 31), (1 << 31) - 1);
        assert_eq!(largest_offset, Ok(u32::MAX));
    }

    #[test]
    fn inverse_the_extra_value_comes_back_from_the_length() {
        for extra in 0..1_000_u64 {
            let value = length_value(row(16, 16), extra * 61);
            assert_eq!(u64::from(value - 16), extra * 61);
        }
    }

    #[test]
    fn derived_the_masks_cover_the_widest_fields_of_the_format() {
        let widest_length = LITERALS_LENGTH_CODES
            .iter()
            .chain(&MATCH_LENGTH_CODES)
            .map(|(_, extra_bits)| u32::from(*extra_bits))
            .max()
            .unwrap();
        assert_eq!(widest_length, LARGEST_LENGTH_EXTRA_BITS);
        // An offset code reads as many extra bits as its number.
        assert!(u32::from(FseAlphabet::Offsets.largest_symbol()) < u32::BITS);
    }
}

/// A description read into the storage of the table it replaces.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod in_place_description_tests {
    use super::{SequenceTables, SequencesError, read_section_head};
    use crate::fse::{FseAlphabet, FseDecodeTable, FseError, read_distribution};
    use crate::fse_encode::{normalize_counts, write_distribution};

    /// One sequence, literals lengths described (mode 2), the two others predefined.
    const LITERALS_LENGTHS_DESCRIBED: u8 = 0b1000_0000;

    fn description(seed: u32) -> Vec<u8> {
        let counts: Vec<u32> = (0..30).map(|symbol| (symbol * seed + 7) % 23).collect();
        write_distribution(&normalize_counts(&counts, 9))
    }

    fn section(description: &[u8]) -> Vec<u8> {
        let mut section = vec![1, LITERALS_LENGTHS_DESCRIBED];
        section.extend_from_slice(description);
        section.push(0x80);
        section
    }

    #[test]
    fn breaking_a_refused_description_leaves_no_table_and_is_refused_exactly() {
        let mut tables = SequenceTables::default();
        let described = section(&description(3));
        read_section_head(&described, 1 << 17, &mut tables).unwrap();
        assert!(tables.literals_lengths.is_some());
        // Accuracy field 15: accuracy 20, past the 9 of literals lengths.
        let too_accurate = section(&[0x0F, 0, 0]);
        let refusal = read_section_head(&too_accurate, 1 << 17, &mut tables);
        assert_eq!(
            refusal.err(),
            Some(SequencesError::Table(FseError::AccuracyLogTooLarge {
                accuracy_log: 20,
                largest: 9,
            }))
        );
        assert!(tables.literals_lengths.is_none());
    }

    #[test]
    fn inverse_tables_described_block_after_block_are_those_of_fresh_reads() {
        let mut tables = SequenceTables::default();
        for seed in 1..20 {
            let bytes = description(seed);
            let described = section(&bytes);
            read_section_head(&described, 1 << 17, &mut tables).unwrap();
            let (fresh, _) = read_distribution(&bytes, FseAlphabet::LiteralsLengths).unwrap();
            assert_eq!(
                tables.literals_lengths.as_ref(),
                Some(&FseDecodeTable::from_distribution(&fresh)),
                "seed {seed}"
            );
        }
    }
}

/// The three states carried in one word by the fast loop.
#[cfg(test)]
mod packed_states_tests {
    use super::{PACKED_STATE_BITS, PACKED_STATE_MASK, PackedStates, States};
    use crate::fse::{FseAlphabet, FseError, read_distribution};

    /// The three alphabets of the sequences section (RFC 8878, 3.1.1.3.2.1).
    const SEQUENCE_ALPHABETS: [FseAlphabet; 3] = [
        FseAlphabet::LiteralsLengths,
        FseAlphabet::Offsets,
        FseAlphabet::MatchLengths,
    ];
    /// The accuracy log is the low 4 bits of a description plus 5 (RFC 8878, 4.1.1).
    const ACCURACY_LOG_OFFSET: u8 = 5;
    /// States at the edges of the tables: the first, the last of a 256-state table, the
    /// first past it, the last of the largest table (512 states).
    const EDGE_STATES: [usize; 5] = [0, 1, 255, 256, 511];
    /// Keeps a state of the largest table: 512 states, accuracy log 9.
    const LARGEST_TABLE_STATE_MASK: u64 = (1 << 9) - 1;

    fn states(literals_length: usize, offset: usize, match_length: usize) -> States {
        States {
            literals_length,
            offset,
            match_length,
        }
    }

    /// The largest state of an alphabet's largest table.
    fn largest_state(alphabet: FseAlphabet) -> usize {
        (1_usize << alphabet.largest_accuracy_log()) - 1
    }

    #[test]
    fn passing_states_at_every_edge_come_back_unpacked() {
        for literals_length in EDGE_STATES {
            for offset in EDGE_STATES {
                for match_length in EDGE_STATES {
                    let original = states(literals_length, offset, match_length);
                    assert_eq!(PackedStates::pack(original).unpack(), original);
                }
            }
        }
    }

    #[test]
    fn breaking_a_table_one_step_larger_than_its_alphabet_allows_is_refused() {
        // The refusal that keeps every state inside its 16-bit lane: no table of a
        // sequence alphabet has more than 512 states.
        for alphabet in SEQUENCE_ALPHABETS {
            let one_step_larger = alphabet.largest_accuracy_log() + 1;
            let accuracy_field = one_step_larger - ACCURACY_LOG_OFFSET;
            let description = [accuracy_field, 0, 0, 0];
            let refusal = read_distribution(&description, alphabet).err();
            assert_eq!(
                refusal,
                Some(FseError::AccuracyLogTooLarge {
                    accuracy_log: one_step_larger,
                    largest: alphabet.largest_accuracy_log(),
                }),
                "{alphabet:?}"
            );
        }
    }

    #[test]
    fn neutral_changing_one_state_leaves_the_two_others_unchanged() {
        let base = states(300, 77, 409);
        for changed_offset in EDGE_STATES {
            let changed = states(300, changed_offset, 409);
            let unpacked = PackedStates::pack(changed).unpack();
            assert_eq!(unpacked.literals_length, base.literals_length);
            assert_eq!(unpacked.match_length, base.match_length);
            assert_eq!(unpacked.offset, changed_offset);
        }
    }

    #[test]
    fn inverse_packing_an_unpacked_word_gives_the_same_word() {
        let mut word = 0x9E37_79B9_7F4A_7C15_u64;
        for _ in 0..10_000 {
            word ^= word << 13;
            word ^= word >> 7;
            word ^= word << 17;
            // Three lanes of nine bits, the fourth empty: what packing states gives.
            let literals_length_lane = word & LARGEST_TABLE_STATE_MASK;
            let offset_lane = (word >> 20) & LARGEST_TABLE_STATE_MASK;
            let match_length_lane = (word >> 40) & LARGEST_TABLE_STATE_MASK;
            let packed_word = literals_length_lane
                | (offset_lane << PACKED_STATE_BITS)
                | (match_length_lane << (2 * PACKED_STATE_BITS));
            let repacked = PackedStates::pack(PackedStates(packed_word).unpack());
            assert_eq!(repacked.0, packed_word);
        }
    }

    #[test]
    fn derived_the_largest_state_of_every_sequence_alphabet_fits_one_lane() {
        for alphabet in SEQUENCE_ALPHABETS {
            let largest = largest_state(alphabet);
            assert!(u64::try_from(largest).is_ok_and(|state| state <= PACKED_STATE_MASK));
        }
        let largest_everywhere = states(
            largest_state(FseAlphabet::LiteralsLengths),
            largest_state(FseAlphabet::Offsets),
            largest_state(FseAlphabet::MatchLengths),
        );
        assert_eq!(
            PackedStates::pack(largest_everywhere).unpack(),
            largest_everywhere
        );
    }
}
