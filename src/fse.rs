// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! FSE, the table-driven entropy coder of the format (RFC 8878, 4.1):
//! reading a table description, building the decoding table, and the predefined
//! distributions.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use core::hint::select_unpredictable;

use crate::bits::{BitstreamError, ForwardBitReader};
use crate::sequences::LastingTable;
#[cfg(feature = "std")]
use crate::sequences::lasting_table;
use crate::shared::{Arc, MadeOnce};

/// `Accuracy_Log = low4bits + 5` (RFC 8878, 4.1.1).
const ACCURACY_LOG_OFFSET: u32 = 5;
const ACCURACY_LOG_FIELD_BITS: u32 = 4;
/// After a zero probability, 2-bit flags give how many more zeros follow; 3 means
/// "three, and another flag".
const ZERO_REPEAT_FLAG_BITS: u32 = 2;
const ZERO_REPEAT_CONTINUES: u32 = 3;
/// A decoded value of 0 is the probability "less than 1", written -1.
pub(crate) const LESS_THAN_ONE_PROBABILITY: i16 = -1;

/// The alphabets an FSE table can describe, each with its bounds (dictionaries:
/// `doc/decompressor_permissive.md`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FseAlphabet {
    /// Literals length codes 0 to 35, accuracy at most 9.
    LiteralsLengths,
    /// Match length codes 0 to 52, accuracy at most 9.
    MatchLengths,
    /// Offset codes 0 to 31 (the C library's limit), accuracy at most 8.
    Offsets,
    /// Huffman weights 0 to 11 in a frame, accuracy at most 6.
    HuffmanWeights,
    /// Huffman weights 0 to 12 in a dictionary (zstd v0.7's trainer made 12-bit codes).
    DictionaryHuffmanWeights,
}

impl FseAlphabet {
    /// The largest symbol a table of this alphabet may give a probability.
    #[must_use]
    pub fn largest_symbol(self) -> u8 {
        match self {
            FseAlphabet::LiteralsLengths => 35,
            FseAlphabet::MatchLengths => 52,
            FseAlphabet::Offsets => 31,
            FseAlphabet::HuffmanWeights => 11,
            FseAlphabet::DictionaryHuffmanWeights => 12,
        }
    }

    /// The largest accuracy log a table of this alphabet may use.
    #[must_use]
    pub fn largest_accuracy_log(self) -> u8 {
        match self {
            FseAlphabet::LiteralsLengths | FseAlphabet::MatchLengths => 9,
            FseAlphabet::Offsets => 8,
            FseAlphabet::HuffmanWeights | FseAlphabet::DictionaryHuffmanWeights => 6,
        }
    }
}

/// Why an FSE table description is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FseError {
    /// The accuracy log is above what the alphabet allows.
    AccuracyLogTooLarge {
        /// The accuracy log read.
        accuracy_log: u8,
        /// The largest one allowed.
        largest: u8,
    },
    /// A symbol beyond the alphabet would get a probability (RFC 8878, 4.1.1).
    SymbolOutOfRange {
        /// The first symbol past the alphabet.
        symbol: usize,
        /// The largest symbol of the alphabet.
        largest: u8,
    },
    /// Only one symbol has a probability: "there must be two or more symbols with
    /// non-zero probabilities" (RFC 8878, 4.1.1).
    SingleSymbol {
        /// The only symbol.
        symbol: u8,
    },
    /// The description runs past its input.
    Bitstream(BitstreamError),
}

impl fmt::Display for FseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FseError::AccuracyLogTooLarge {
                accuracy_log,
                largest,
            } => write!(formatter, "FSE accuracy log {accuracy_log} above {largest}"),
            FseError::SymbolOutOfRange { symbol, largest } => write!(
                formatter,
                "FSE table gives a probability to symbol {symbol}, above {largest}"
            ),
            FseError::SingleSymbol { symbol } => {
                write!(formatter, "FSE table has a single symbol ({symbol})")
            }
            FseError::Bitstream(error) => write!(formatter, "FSE table description: {error}"),
        }
    }
}

impl core::error::Error for FseError {}

impl From<BitstreamError> for FseError {
    fn from(error: BitstreamError) -> FseError {
        FseError::Bitstream(error)
    }
}

/// A normalized distribution: the probability of each symbol from 0 to the last one
/// described, summing to `1 << accuracy_log` (a "less than 1" counts as one).
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct NormalizedDistribution {
    accuracy_log: u8,
    probabilities: Probabilities,
}

/// Copied field by field, so that a copy into a kept distribution copies only the probabilities
/// in use (see `Probabilities`).
impl Clone for NormalizedDistribution {
    fn clone(&self) -> NormalizedDistribution {
        NormalizedDistribution {
            accuracy_log: self.accuracy_log,
            probabilities: self.probabilities.clone(),
        }
    }

    fn clone_from(&mut self, source: &NormalizedDistribution) {
        self.accuracy_log = source.accuracy_log;
        self.probabilities.clone_from(&source.probabilities);
    }
}

/// The probabilities of a distribution, inline rather than on the heap (a block describes three
/// tables, and the allocation and the free of each list took more time than reading it). A
/// symbol is a byte, so a list holds at most 256 of them; every alphabet of the format has at
/// most 53.
struct Probabilities {
    values: [i16; SYMBOL_VALUES],
    count: usize,
}

impl Probabilities {
    fn new() -> Probabilities {
        Probabilities {
            values: [0; SYMBOL_VALUES],
            count: 0,
        }
    }

    /// Appends a probability; false, and nothing kept, past 256 symbols.
    fn push(&mut self, probability: i16) -> bool {
        let Some(slot) = self.values.get_mut(self.count) else {
            return false;
        };
        *slot = probability;
        self.count += 1;
        true
    }

    /// Writes `probability` at `index`; false past the 256 slots. The count is the
    /// caller's to set ([`Probabilities::set_count`]).
    fn store(&mut self, index: usize, probability: i16) -> bool {
        let Some(slot) = self.values.get_mut(index) else {
            return false;
        };
        *slot = probability;
        true
    }

    /// Writes zeros in the three slots from `index` (those past 256 are not written): a
    /// run of up to three zeros is then laid down whatever its length, and the caller
    /// counts only its own.
    fn store_three_zeros(&mut self, index: usize) {
        const WRITTEN_ZERO_SLOTS: usize = 3;
        let end = index
            .saturating_add(WRITTEN_ZERO_SLOTS)
            .min(self.values.len());
        if let Some(slots) = self.values.get_mut(index..end) {
            slots.fill(0);
        }
    }

    /// The count of probabilities in use, written once a description is read; never more
    /// than the 256 slots.
    fn set_count(&mut self, count: usize) {
        self.count = count.min(self.values.len());
    }

    fn len(&self) -> usize {
        self.count
    }

    /// Empties the list, keeping its storage: the values past the count are never read.
    fn clear(&mut self) {
        self.count = 0;
    }

    fn as_slice(&self) -> &[i16] {
        self.values.get(..self.count).unwrap_or_default()
    }

    fn iter(&self) -> core::slice::Iter<'_, i16> {
        self.as_slice().iter()
    }
}

/// Copies the probabilities in use only (the derived copy moved all 256 slots, 512 bytes, for
/// tables of at most 53 symbols, and a block of sequences copied each of its three
/// distributions that way).
impl Clone for Probabilities {
    fn clone(&self) -> Probabilities {
        let mut copy = Probabilities::new();
        copy.clone_from(self);
        copy
    }

    fn clone_from(&mut self, source: &Probabilities) {
        let used = source.as_slice();
        if let Some(slots) = self.values.get_mut(..used.len()) {
            slots.copy_from_slice(used);
        }
        self.count = used.len();
    }
}

impl Default for NormalizedDistribution {
    fn default() -> NormalizedDistribution {
        NormalizedDistribution::empty()
    }
}

impl PartialEq for Probabilities {
    fn eq(&self, other: &Probabilities) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for Probabilities {}

impl fmt::Debug for Probabilities {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_list().entries(self.as_slice()).finish()
    }
}

impl NormalizedDistribution {
    /// A distribution of no symbol, the storage a description is read into.
    pub(crate) fn empty() -> NormalizedDistribution {
        NormalizedDistribution {
            accuracy_log: 0,
            probabilities: Probabilities::new(),
        }
    }

    /// A distribution from known probabilities (the predefined ones, or the encoder's),
    /// of at most 256 symbols (a symbol is a byte; the alphabets have at most 53).
    pub(crate) fn from_probabilities(accuracy_log: u8, probabilities: &[i16]) -> Self {
        let mut distribution = NormalizedDistribution::empty();
        distribution.set_probabilities(accuracy_log, probabilities);
        distribution
    }

    /// Makes this distribution that of `probabilities`.
    pub(crate) fn set_probabilities(&mut self, accuracy_log: u8, probabilities: &[i16]) {
        self.accuracy_log = accuracy_log;
        self.probabilities.count = 0;
        for probability in probabilities.iter().take(SYMBOL_VALUES) {
            self.probabilities.push(*probability);
        }
    }

    /// The table size is `1 << accuracy_log`.
    #[must_use]
    pub(crate) fn accuracy_log(&self) -> u8 {
        self.accuracy_log
    }

    /// The probability of each symbol, -1 meaning "less than 1".
    #[must_use]
    pub(crate) fn probabilities(&self) -> &[i16] {
        self.probabilities.as_slice()
    }

    /// The last symbol with a probability: the largest symbol the table decodes (0 for a
    /// distribution without any).
    pub(crate) fn largest_present_symbol(&self) -> u8 {
        let largest = self
            .probabilities
            .as_slice()
            .iter()
            .rposition(|probability| *probability != 0)
            .unwrap_or(0);
        u8::try_from(largest).unwrap_or(u8::MAX)
    }
}

/// Reads a table description at the start of `bytes`; returns the distribution and the
/// number of bytes it used (a description ends on a byte boundary).
///
/// # Errors
///
/// Any [`FseError`]: accuracy too large, symbol out of range, single symbol, or a
/// description longer than its input.
pub(crate) fn read_distribution(
    bytes: &[u8],
    alphabet: FseAlphabet,
) -> Result<(NormalizedDistribution, usize), FseError> {
    let mut distribution = NormalizedDistribution::empty();
    let used_bytes = read_distribution_into(bytes, alphabet, &mut distribution)?;
    Ok((distribution, used_bytes))
}

/// Reads a table description at the start of `bytes` into `distribution`, in the storage it
/// has; returns the number of bytes it used. A distribution returned through a `Result` was
/// moved, 520 bytes, two or three times on its way to the table that keeps it. After a refusal
/// `distribution` holds part of a read and is not to be used.
///
/// # Errors
///
/// As [`read_distribution`].
pub(crate) fn read_distribution_into(
    bytes: &[u8],
    alphabet: FseAlphabet,
    distribution: &mut NormalizedDistribution,
) -> Result<usize, FseError> {
    let mut reader = ForwardBitReader::new(bytes);
    distribution.accuracy_log = read_accuracy_log(&mut reader, alphabet)?;
    let probabilities = &mut distribution.probabilities;
    probabilities.clear();
    read_probabilities(
        &mut reader,
        distribution.accuracy_log,
        alphabet,
        probabilities,
    )?;
    reject_single_symbol(probabilities.as_slice())?;
    Ok(reader.bytes_consumed())
}

fn read_accuracy_log(
    reader: &mut ForwardBitReader<'_>,
    alphabet: FseAlphabet,
) -> Result<u8, FseError> {
    let field = reader.peek_bits(ACCURACY_LOG_FIELD_BITS);
    reader.consume_bits(ACCURACY_LOG_FIELD_BITS)?;
    let accuracy_log = u8::try_from(field + ACCURACY_LOG_OFFSET).unwrap_or(u8::MAX);
    let largest = alphabet.largest_accuracy_log();
    if accuracy_log > largest {
        return Err(FseError::AccuracyLogTooLarge {
            accuracy_log,
            largest,
        });
    }
    Ok(accuracy_log)
}

/// The probabilities, one per symbol, until they fill the table, appended to the empty
/// `probabilities`.
fn read_probabilities(
    reader: &mut ForwardBitReader<'_>,
    accuracy_log: u8,
    alphabet: FseAlphabet,
    probabilities: &mut Probabilities,
) -> Result<(), FseError> {
    let largest = alphabet.largest_symbol();
    // Points still to distribute, plus one: the largest value the next field can hold.
    let mut remaining_plus_one: u32 = (1 << accuracy_log) + 1;
    // The count is kept here and written back to the list once (in the list, it was stored and
    // loaded again at every symbol, a round trip through memory on the chain from one symbol to
    // the next).
    let mut count = probabilities.len();
    while remaining_plus_one > 1 {
        if count > usize::from(largest) {
            probabilities.set_count(count);
            return Err(FseError::SymbolOutOfRange {
                symbol: count,
                largest,
            });
        }
        // One load per symbol: the value and the repeat flag that may follow it are both in the
        // window peeked before the value.
        let window = reader.peek_window();
        let field = probability_field(window, remaining_plus_one);
        reader.consume_bits(field.bit_count)?;
        let probability = i16::try_from(field.value).unwrap_or(i16::MAX) - 1;
        if !probabilities.store(count, probability) {
            // Not reached: the count is within the alphabet, far below the list's size.
            return Err(FseError::SymbolOutOfRange {
                symbol: count,
                largest,
            });
        }
        count += 1;
        remaining_plus_one -= u32::from(probability.unsigned_abs());
        // The first repeat flag after a zero probability is taken with no branch on the zero
        // (the profile of the Bitcoin blocks at `zstd -3` put a third of the description
        // reading at the first instructions after its mispredicted branches): consumed and
        // counted only after a zero, its three zero slots written either way. Only a refusal or
        // a run longer than three zeros branches.
        let is_zero = probability == 0;
        let flag = window_bits_after(window, field.bit_count, ZERO_REPEAT_FLAG_BITS);
        let repeat_count = select_unpredictable(is_zero, flag, 0);
        reader.consume_bits(ZERO_REPEAT_FLAG_BITS * u32::from(is_zero))?;
        probabilities.store_three_zeros(count);
        count += usize::try_from(repeat_count).unwrap_or(0);
        // A zero run ending past the alphabet is refused (below); after another
        // probability the list holds at most the alphabet, one more symbol than its
        // largest, so the bound is raised by one there and the test needs no branch on
        // the zero, which the compiler split out of a combined test.
        let largest_after = usize::from(largest) + usize::from(!is_zero);
        let is_past_alphabet = count > largest_after;
        #[expect(
            clippy::needless_bitwise_bool,
            reason = "one branch, rarely taken, where the conditions were each a branch"
        )]
        let needs_more = is_past_alphabet | (repeat_count == ZERO_REPEAT_CONTINUES);
        if needs_more {
            probabilities.set_count(count);
            continue_zero_repeats(reader, probabilities, largest)?;
            count = probabilities.len();
        }
    }
    probabilities.set_count(count);
    Ok(())
}

/// One value from 0 to `largest_value`: `log2sup` bits, or one less for the values
/// below the number of unused codes of that width (RFC 8878, 4.1.1). The description
/// reads its values from a window it keeps for the repeat flag ([`probability_field`]);
/// this single reading serves the tests that check a value against its two widths.
#[cfg(test)]
fn read_probability_value(
    reader: &mut ForwardBitReader<'_>,
    largest_value: u32,
) -> Result<u32, FseError> {
    let field = probability_field(reader.peek_window(), largest_value);
    reader.consume_bits(field.bit_count)?;
    Ok(field.value)
}

/// A field of a table description: its value and the bits it takes.
#[derive(Debug, Clone, Copy)]
struct DescriptionField {
    value: u32,
    bit_count: u32,
}

/// The value from 0 to `largest_value` at the start of `window` (the next bits of the
/// description, least significant first), and its width: `log2sup` bits, or one less for
/// the values below the number of unused codes of that width (RFC 8878, 4.1.1).
fn probability_field(window: u64, largest_value: u32) -> DescriptionField {
    let full_bit_count = u32::BITS - largest_value.leading_zeros();
    let short_bit_count = full_bit_count - 1;
    let unused_code_count = (1_u32 << full_bit_count) - 1 - largest_value;
    let high_half_start = 1_u32 << short_bit_count;
    // The full width read once: its low bits are the short field.
    let full_mask = (1_u64 << full_bit_count) - 1;
    let full_value = u32::try_from(window & full_mask).unwrap_or(u32::MAX);
    let short_value = full_value & (high_half_start - 1);
    // Both readings computed, one chosen (the branch between them follows the data and was
    // mispredicted for many values). A long value below the high half is its short field
    // itself, so only a long value of the high half differs.
    let is_short = short_value < unused_code_count;
    let is_high_long_value = !is_short && full_value >= high_half_start;
    let value = select_unpredictable(
        is_high_long_value,
        full_value.wrapping_sub(unused_code_count),
        short_value,
    );
    DescriptionField {
        value,
        bit_count: full_bit_count - u32::from(is_short),
    }
}

/// The `bit_count` bits of `window` past its first `skipped_bits` (at most 32 of them,
/// within the 57 a window holds).
fn window_bits_after(window: u64, skipped_bits: u32, bit_count: u32) -> u32 {
    let mask = (1_u64 << bit_count) - 1;
    u32::try_from((window >> skipped_bits) & mask).unwrap_or(u32::MAX)
}

/// Appends a probability; the alphabet bounds the list long before it is full, so a
/// full list is refused as a symbol out of range too.
fn push_probability(
    probabilities: &mut Probabilities,
    probability: i16,
    largest: u8,
) -> Result<(), FseError> {
    if probabilities.push(probability) {
        return Ok(());
    }
    Err(FseError::SymbolOutOfRange {
        symbol: probabilities.len(),
        largest,
    })
}

/// After a zero run's first flag: refuses a run past the alphabet, then reads the next
/// 2-bit flags while each adds three zeros, as the specification's loop (RFC 8878, 4.1.1).
fn continue_zero_repeats(
    reader: &mut ForwardBitReader<'_>,
    probabilities: &mut Probabilities,
    largest: u8,
) -> Result<(), FseError> {
    // A zero run never ends a description (zeros leave the points unchanged), so the
    // next symbol must be in the alphabet; checked here to bound the vector.
    if probabilities.len() > usize::from(largest) {
        return Err(FseError::SymbolOutOfRange {
            symbol: probabilities.len(),
            largest,
        });
    }
    read_zero_repeats(reader, probabilities, largest)
}

/// After a zero probability: 2-bit flags, each adding that many zero probabilities.
fn read_zero_repeats(
    reader: &mut ForwardBitReader<'_>,
    probabilities: &mut Probabilities,
    largest: u8,
) -> Result<(), FseError> {
    loop {
        let repeat_count = reader.peek_bits(ZERO_REPEAT_FLAG_BITS);
        reader.consume_bits(ZERO_REPEAT_FLAG_BITS)?;
        for _ in 0..repeat_count {
            push_probability(probabilities, 0, largest)?;
        }
        // A zero run never ends a description (zeros leave the points unchanged), so
        // the next symbol must be in the alphabet; checked here to bound the vector.
        if probabilities.len() > usize::from(largest) {
            return Err(FseError::SymbolOutOfRange {
                symbol: probabilities.len(),
                largest,
            });
        }
        if repeat_count != ZERO_REPEAT_CONTINUES {
            return Ok(());
        }
    }
}

fn reject_single_symbol(probabilities: &[i16]) -> Result<(), FseError> {
    let mut present_symbols = probabilities
        .iter()
        .enumerate()
        .filter(|(_, probability)| **probability != 0);
    let first_present = present_symbols.next();
    let second_present = present_symbols.next();
    if let (Some((symbol, _)), None) = (first_present, second_present) {
        return Err(FseError::SingleSymbol {
            symbol: u8::try_from(symbol).unwrap_or(u8::MAX),
        });
    }
    Ok(())
}

/// One row of a decoding table: the symbol of the state, and how to reach the next state
/// (`baseline` plus `bit_count` bits read from the stream).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct FseDecodeEntry {
    /// The symbol this state decodes.
    pub symbol: u8,
    /// Bits to read for the next state.
    pub bit_count: u8,
    /// Added to the bits read.
    pub baseline: u16,
}

/// A decoding table of `1 << accuracy_log` rows.
///
/// A described table keeps its distribution and builds its rows when they are first read: the
/// fast path of the sequences folds its own rows straight from the distribution, as the
/// reference builds its sequence tables (`zstd@5a241e6 lib/decompress/zstd_decompress_block.c`,
/// `ZSTD_buildFSETable`), so these rows are built only for the exact path or a Huffman
/// description, which read them.
#[derive(Debug, Clone)]
pub(crate) struct FseDecodeTable {
    accuracy_log: u8,
    /// The distribution the table was described by; none for a single-symbol table.
    ///
    /// In a box: a table is moved for each frame, and few are described.
    distribution: Option<Box<NormalizedDistribution>>,
    /// The rows, built from the distribution on first read.
    entries: MadeOnce<Vec<FseDecodeEntry>>,
    /// The table this one is a copy of, if that one lasts longer than a frame: all is read there, and
    /// what is above waits for the next description.
    lasting: Option<Arc<LastingTable>>,
}

/// Two tables are equal when they decode alike: the same rows, whether built yet or not.
impl PartialEq for FseDecodeTable {
    fn eq(&self, other: &FseDecodeTable) -> bool {
        self.accuracy_log == other.accuracy_log && self.entries() == other.entries()
    }
}

impl Eq for FseDecodeTable {}

impl FseDecodeTable {
    /// The table of `RLE_Mode`: one state, one symbol, no bit to read.
    #[must_use]
    pub(crate) fn single_symbol(symbol: u8) -> FseDecodeTable {
        let entry = FseDecodeEntry {
            symbol,
            bit_count: 0,
            baseline: 0,
        };
        FseDecodeTable {
            accuracy_log: 0,
            distribution: None,
            entries: MadeOnce::from(vec![entry]),
            lasting: None,
        }
    }

    /// The table of a distribution (RFC 8878, 4.1.1, "from normalized distribution to
    /// decoding tables"); its rows are built when first read.
    #[must_use]
    pub(crate) fn from_distribution(distribution: &NormalizedDistribution) -> FseDecodeTable {
        FseDecodeTable {
            accuracy_log: distribution.accuracy_log,
            distribution: Some(Box::new(distribution.clone())),
            entries: MadeOnce::new(),
            lasting: None,
        }
    }

    /// A copy of a table that lasts longer than a frame, for the price of a count.
    pub(crate) fn copy_of_lasting(source: &Arc<LastingTable>) -> FseDecodeTable {
        FseDecodeTable {
            accuracy_log: source.table().accuracy_log,
            distribution: None,
            entries: MadeOnce::new(),
            lasting: Some(Arc::clone(source)),
        }
    }

    fn is_copy_of(&self, other: &Arc<LastingTable>) -> bool {
        self.lasting
            .as_ref()
            .is_some_and(|lasting| Arc::ptr_eq(lasting, other))
    }

    /// The lasting table this one is a copy of, if it is one.
    pub(crate) fn lasting(&self) -> Option<&Arc<LastingTable>> {
        self.lasting.as_ref()
    }

    /// Makes this table the table of `distribution`, keeping the distribution in the storage it
    /// has (a frame replaces its three tables block after block); rows built for the previous
    /// distribution are dropped.
    pub(crate) fn rebuild_from_distribution(&mut self, distribution: &NormalizedDistribution) {
        self.accuracy_log = distribution.accuracy_log;
        match &mut self.distribution {
            Some(kept) => kept.as_mut().clone_from(distribution),
            None => self.distribution = Some(Box::new(distribution.clone())),
        }
        self.entries = MadeOnce::new();
        self.lasting = None;
    }

    /// A table to read a description into ([`FseDecodeTable::read_description`]).
    pub(crate) fn undescribed() -> FseDecodeTable {
        FseDecodeTable {
            accuracy_log: 0,
            distribution: Some(Box::new(NormalizedDistribution::empty())),
            entries: MadeOnce::new(),
            lasting: None,
        }
    }

    /// Makes this table the table of the description at the start of `bytes`, read into the
    /// storage of its distribution (see [`read_distribution_into`]); returns the number of
    /// bytes the description used. Rows built for the previous distribution are dropped. After
    /// a refusal the table is not to be used.
    ///
    /// # Errors
    ///
    /// As [`read_distribution`].
    pub(crate) fn read_description(
        &mut self,
        bytes: &[u8],
        alphabet: FseAlphabet,
    ) -> Result<usize, FseError> {
        let distribution = self
            .distribution
            .get_or_insert_with(|| Box::new(NormalizedDistribution::empty()));
        let read = read_distribution_into(bytes, alphabet, distribution);
        self.accuracy_log = distribution.accuracy_log;
        self.entries = MadeOnce::new();
        self.lasting = None;
        read
    }

    /// Makes this table a copy of `source` without copying its rows: a lasting source is shared, a
    /// described one is described again (its rows built only if they are read).
    pub(crate) fn describe_as(&mut self, source: &FseDecodeTable) {
        if let Some(lasting) = &source.lasting {
            self.accuracy_log = source.accuracy_log;
            // Most often the one it already is: the next message after the same dictionary.
            if !self.is_copy_of(lasting) {
                self.lasting = Some(Arc::clone(lasting));
            }
            return;
        }
        match &source.distribution {
            Some(distribution) => self.rebuild_from_distribution(distribution),
            None => self.clone_from(source),
        }
    }

    /// The distribution the table was described by; none for a single-symbol table.
    pub(crate) fn distribution(&self) -> Option<&NormalizedDistribution> {
        match &self.lasting {
            Some(lasting) => lasting.table().distribution(),
            None => self.distribution.as_deref(),
        }
    }

    /// The rows if they are built already, without building them.
    pub(crate) fn built_entries(&self) -> Option<&[FseDecodeEntry]> {
        match &self.lasting {
            Some(lasting) => lasting.table().built_entries(),
            None => self.entries.get().map(Vec::as_slice),
        }
    }

    /// Bits of the initial state.
    #[must_use]
    pub(crate) fn accuracy_log(&self) -> u8 {
        self.accuracy_log
    }

    /// The rows, indexed by state; built on the first call.
    #[must_use]
    pub(crate) fn entries(&self) -> &[FseDecodeEntry] {
        if let Some(lasting) = &self.lasting {
            return lasting.table().entries();
        }
        self.entries.get_or_init(|| {
            self.distribution
                .as_deref()
                .map_or_else(Vec::new, build_entries)
        })
    }
}

/// The rows of a distribution, in state order.
fn build_entries(distribution: &NormalizedDistribution) -> Vec<FseDecodeEntry> {
    let mut entries = Vec::with_capacity(1_usize << distribution.accuracy_log);
    visit_state_entries(distribution, |_, entry| entries.push(entry));
    entries
}

/// Hands the row of each state of `distribution` to `visit`, in state order. The symbols are
/// spread into arrays on the stack, every table of the format having at most
/// `LARGEST_TABLE_SIZE` states (three tables per block of sequences).
#[inline]
pub(crate) fn visit_state_entries(
    distribution: &NormalizedDistribution,
    visit: impl FnMut(usize, FseDecodeEntry),
) {
    let mut scratch = SpreadScratch::new();
    visit_state_entries_with(distribution, &mut scratch, visit);
}

/// As [`visit_state_entries`], the symbols spread in `scratch`, which a caller building many
/// tables keeps (the arrays of the spread were zero-filled for every table, three per block of
/// sequences).
#[inline]
pub(crate) fn visit_state_entries_with(
    distribution: &NormalizedDistribution,
    scratch: &mut SpreadScratch,
    visit: impl FnMut(usize, FseDecodeEntry),
) {
    let table_size = 1_usize << distribution.accuracy_log;
    if table_size > LARGEST_TABLE_SIZE {
        // Not reached: every alphabet's accuracy log is at most 9 (`read_distribution`).
        let mut symbols_by_state = vec![0_u8; table_size];
        spread_symbols_into(distribution, &mut symbols_by_state);
        assign_next_states(distribution, &symbols_by_state, visit);
        return;
    }
    // Without "less than 1" symbols (97 % of the tables of the Bitcoin blocks at
    // `zstd -3`), each state reads its symbol from the symbols in order, with no
    // scatter.
    let low_probability_count = lay_out_in_order(distribution, &mut scratch.in_order);
    if low_probability_count == 0 {
        assign_next_states_in_order(distribution, &scratch.in_order, visit);
        return;
    }
    spread_on_scratch(distribution, scratch, table_size);
    let symbols_by_state = scratch.by_state.get(..table_size).unwrap_or_default();
    assign_next_states(distribution, symbols_by_state, visit);
}

/// The inverse of the spread's step modulo `table_size` (a power of two, the step odd):
/// the symbol laid out `k`-th in natural order lands on state `k * step`, so state `s`
/// decodes the symbol laid out `s * inverse`-th. Newton's iteration doubles the correct
/// low bits of an inverse each time, from the three bits every odd number gives as its
/// own inverse modulo 8; five iterations give 96, past a `usize`.
fn inverse_spread_step(table_size: usize) -> usize {
    const NEWTON_ITERATIONS: usize = 5;
    let step = spread_step(table_size);
    let mut inverse = step;
    for _ in 0..NEWTON_ITERATIONS {
        let correction = 2_usize.wrapping_sub(step.wrapping_mul(inverse));
        inverse = inverse.wrapping_mul(correction);
    }
    inverse & table_size.saturating_sub(1)
}

/// The arrays a spread works in, for tables of the format's sizes. Every state of a table
/// is written before it is read, so a kept scratch is never emptied between tables.
pub(crate) struct SpreadScratch {
    /// The symbols in natural order, each repeated by its probability, with room for the
    /// last eight-byte write of a run.
    in_order: [u8; LARGEST_TABLE_SIZE + SPREAD_WRITE_BYTES],
    /// Which symbol each state decodes.
    by_state: [u8; LARGEST_TABLE_SIZE],
}

impl Default for SpreadScratch {
    fn default() -> SpreadScratch {
        SpreadScratch::new()
    }
}

impl SpreadScratch {
    pub(crate) fn new() -> SpreadScratch {
        SpreadScratch {
            in_order: [0; LARGEST_TABLE_SIZE + SPREAD_WRITE_BYTES],
            by_state: [0; LARGEST_TABLE_SIZE],
        }
    }
}

/// `position += (tableSize >> 1) + (tableSize >> 3) + 3` (RFC 8878, 4.1.1): odd for every
/// table size from 32 up, so the walk visits every position once.
pub(crate) fn spread_step(table_size: usize) -> usize {
    (table_size >> 1) + (table_size >> 3) + 3
}

/// The largest table of any alphabet: accuracy 9, for literals and match lengths.
const LARGEST_TABLE_SIZE: usize = 1 << 9;
/// Keeps a state within the scratch's arrays: states are below the table's size, at
/// most [`LARGEST_TABLE_SIZE`], so the mask changes nothing and drops the bounds check.
const SCRATCH_STATE_MASK: usize = LARGEST_TABLE_SIZE - 1;
/// A table's symbols are bytes: at most 256 of them.
const SYMBOL_VALUES: usize = 1 << u8::BITS;
/// The next-state counters of a table: the largest alphabet, match lengths, has 53
/// symbols (RFC 8878, 3.1.1.3.2.1.1).
const COUNTER_SLOTS: usize = 64;

/// Which symbol each state decodes (the encoder's table is built from the same spread).
#[cfg(test)]
pub(crate) fn spread_symbols(distribution: &NormalizedDistribution) -> Vec<u8> {
    let mut symbols_by_state = vec![0_u8; 1_usize << distribution.accuracy_log];
    spread_symbols_into(distribution, &mut symbols_by_state);
    symbols_by_state
}

/// Hands `visit` each state of a table of the format's sizes, in order, with the symbol it decodes.
#[inline]
pub(crate) fn visit_spread(
    distribution: &NormalizedDistribution,
    mut visit: impl FnMut(usize, u8),
) {
    let state_count = 1_usize << distribution.accuracy_log;
    let mut scratch = SpreadScratch::new();
    let low_probability_count = lay_out_in_order(distribution, &mut scratch.in_order);
    if low_probability_count > 0 {
        spread_on_scratch(distribution, &mut scratch, state_count);
        for (state, symbol) in scratch.by_state.iter().take(state_count).enumerate() {
            visit(state, *symbol);
        }
        return;
    }
    // As in `assign_next_states_in_order`: no state waits for the one before.
    let inverse = inverse_spread_step(state_count);
    for state in 0..state_count {
        let place = state.wrapping_mul(inverse) & (state_count - 1) & SCRATCH_STATE_MASK;
        visit(state, scratch.in_order.get(place).copied().unwrap_or(0));
    }
}

/// Which symbol each state decodes, into `symbols_by_state` (one slot per state):
/// "less than 1" symbols from the end, then the others spread in natural order with the
/// step above, skipping the positions already taken.
fn spread_symbols_into(distribution: &NormalizedDistribution, symbols_by_state: &mut [u8]) {
    let high_threshold = place_low_probability_symbols(distribution, symbols_by_state);
    let has_low_probabilities = high_threshold < symbols_by_state.len().saturating_sub(1);
    if !has_low_probabilities && spread_without_skips(distribution, symbols_by_state) {
        return;
    }
    walk_spread(distribution, symbols_by_state, high_threshold);
}

/// The spread of a table of the format's sizes, in `scratch`.
fn spread_on_scratch(
    distribution: &NormalizedDistribution,
    scratch: &mut SpreadScratch,
    table_size: usize,
) {
    let Some(symbols_by_state) = scratch.by_state.get_mut(..table_size) else {
        return;
    };
    let high_threshold = place_low_probability_symbols(distribution, symbols_by_state);
    if high_threshold < table_size - 1 {
        walk_spread(distribution, symbols_by_state, high_threshold);
        return;
    }
    scatter_in_order(distribution, scratch, table_size);
}

/// Puts the "less than 1" symbols in the last states, from the end down; returns the
/// highest state left to the others.
///
/// Every symbol is written at the current threshold and only a "less than 1" one moves it: the
/// slot a symbol of another probability took is written again, by the next "less than 1" symbol
/// or by the spread, which writes every state up to the threshold; so the processor guesses no
/// branch on which symbols are low.
fn place_low_probability_symbols(
    distribution: &NormalizedDistribution,
    symbols_by_state: &mut [u8],
) -> usize {
    let mut high_threshold = symbols_by_state.len().saturating_sub(1);
    for (symbol, probability) in distribution.probabilities.iter().enumerate() {
        if let Some(slot) = symbols_by_state.get_mut(high_threshold) {
            *slot = u8::try_from(symbol).unwrap_or(u8::MAX);
        }
        let is_low = *probability == LESS_THAN_ONE_PROBABILITY;
        high_threshold = high_threshold.saturating_sub(usize::from(is_low));
    }
    high_threshold
}

/// The specification's walk: each symbol's states at the step, skipping the states above
/// `high_threshold`, taken by the "less than 1" symbols.
fn walk_spread(
    distribution: &NormalizedDistribution,
    symbols_by_state: &mut [u8],
    high_threshold: usize,
) {
    let table_size = symbols_by_state.len();
    let step = spread_step(table_size);
    let mask = table_size.saturating_sub(1);
    let has_low_probabilities = high_threshold < mask;
    let mut position = 0_usize;
    for (symbol, probability) in distribution.probabilities.iter().enumerate() {
        let symbol_byte = u8::try_from(symbol).unwrap_or(u8::MAX);
        for _ in 0..(*probability).max(0) {
            if let Some(slot) = symbols_by_state.get_mut(position) {
                *slot = symbol_byte;
            }
            position = (position + step) & mask;
            // Without "less than 1" symbols no position is taken: the walk never skips (the
            // test leaves the loop of most states).
            if has_low_probabilities {
                while position > high_threshold {
                    position = (position + step) & mask;
                }
            }
        }
    }
}

/// The spread of a distribution without "less than 1" symbols, where the walk never skips: the
/// k-th state it visits is `k * step` modulo the table size, so each symbol is written straight
/// at its state (the walk made every position wait for the previous one; the "spread then
/// scatter" idea of the C library's table building, `zstd@5a241e6
/// lib/common/fse_decompress.c`). False, and nothing written, for a table larger than the
/// format allows.
fn spread_without_skips(
    distribution: &NormalizedDistribution,
    symbols_by_state: &mut [u8],
) -> bool {
    let table_size = symbols_by_state.len();
    if table_size > LARGEST_TABLE_SIZE {
        return false;
    }
    let mut scratch = SpreadScratch::new();
    scatter_in_order(distribution, &mut scratch, table_size);
    if let Some(spread) = scratch.by_state.get(..table_size) {
        symbols_by_state.copy_from_slice(spread);
    }
    true
}

/// The spread without skips in two passes (the C library's way): the symbols laid out in order
/// first, then every k-th one moved to state `k * step`. Writing each symbol straight at its
/// states took a loop per symbol, whose exit the processor guessed wrong for almost every
/// symbol of a table (the profile of the Bitcoin blocks at `zstd -3`, three tables a block, put
/// the spread at 9.7 % of the samples); the second pass is one loop of a fixed count.
fn scatter_in_order(
    distribution: &NormalizedDistribution,
    scratch: &mut SpreadScratch,
    table_size: usize,
) {
    lay_out_in_order(distribution, &mut scratch.in_order);
    let step = spread_step(table_size);
    let mask = table_size.saturating_sub(1);
    let mut state = 0_usize;
    for symbol in scratch.in_order.iter().take(table_size) {
        if let Some(slot) = scratch.by_state.get_mut(state & SCRATCH_STATE_MASK) {
            *slot = *symbol;
        }
        state = (state + step) & mask;
    }
}

/// Bytes a run of a symbol is written by, at once.
const SPREAD_WRITE_BYTES: usize = 8;
/// A byte value repeated in every byte of a word.
const EVERY_BYTE: u64 = 0x0101_0101_0101_0101;

/// The symbols in natural order, each repeated by its probability, from the first byte
/// of `in_order`; returns how many "less than 1" symbols the distribution has (laid out
/// as runs of zero, which the spread then places apart). The first eight states of every
/// run are one store, whatever the run's length (a run of zero is written over by the
/// next one, the bytes past a short run too), so that the many short runs and the zeros
/// take no branch the processor could guess wrong; longer runs go on by eight.
fn lay_out_in_order(
    distribution: &NormalizedDistribution,
    in_order: &mut [u8; LARGEST_TABLE_SIZE + SPREAD_WRITE_BYTES],
) -> usize {
    let mut run_start = 0_usize;
    let mut low_probability_count = 0_usize;
    for (symbol, probability) in distribution.probabilities.iter().enumerate() {
        low_probability_count += usize::from(*probability == LESS_THAN_ONE_PROBABILITY);
        let symbol_byte = u8::try_from(symbol).unwrap_or(u8::MAX);
        let repeated = (u64::from(symbol_byte) * EVERY_BYTE).to_le_bytes();
        let run_length = usize::try_from(*probability).unwrap_or(0);
        let mut written = 0_usize;
        loop {
            let write_start = run_start + written;
            if let Some(bytes) = in_order.get_mut(write_start..write_start + SPREAD_WRITE_BYTES) {
                bytes.copy_from_slice(&repeated);
            }
            written += SPREAD_WRITE_BYTES;
            if written >= run_length {
                break;
            }
        }
        run_start += run_length;
    }
    low_probability_count
}

/// Each symbol's states, in state order, take the values `probability` up to
/// `2 * probability - 1`; value `v` reads `accuracy_log - floor(log2 v)` bits on top of
/// the baseline `(v << bits) - table_size`. The lower states get one bit more, and the
/// baselines start with the states that read fewer bits (the specification's example).
#[inline]
fn assign_next_states(
    distribution: &NormalizedDistribution,
    symbols_by_state: &[u8],
    mut visit: impl FnMut(usize, FseDecodeEntry),
) {
    let accuracy_log = u32::from(distribution.accuracy_log);
    let table_size = 1_u32 << accuracy_log;
    let mut next_values = first_next_values(distribution);
    // Every row handed over once (the rows were first filled with a default, then each one
    // written again).
    for (state, symbol) in symbols_by_state.iter().enumerate() {
        visit(
            state,
            state_entry(*symbol, &mut next_values, accuracy_log, table_size),
        );
    }
}

/// [`assign_next_states`] for a distribution without "less than 1" symbols, each state's symbol
/// read from the symbols in natural order at `state * inverse`: the spread's scatter pass and
/// its array go, and the index of a state does not wait for the previous state's (a product,
/// not a walk).
#[inline]
fn assign_next_states_in_order(
    distribution: &NormalizedDistribution,
    in_order: &[u8; LARGEST_TABLE_SIZE + SPREAD_WRITE_BYTES],
    mut visit: impl FnMut(usize, FseDecodeEntry),
) {
    let accuracy_log = u32::from(distribution.accuracy_log);
    let table_size = 1_u32 << accuracy_log;
    let state_count = 1_usize << accuracy_log;
    let inverse = inverse_spread_step(state_count);
    let state_mask = state_count.saturating_sub(1);
    let mut next_values = first_next_values(distribution);
    for state in 0..state_count {
        // Masked twice: by the table, which the walk wraps around, and by the largest
        // table, which drops the bounds check.
        let position = state.wrapping_mul(inverse) & state_mask & SCRATCH_STATE_MASK;
        let symbol = in_order.get(position).copied().unwrap_or(0);
        visit(
            state,
            state_entry(symbol, &mut next_values, accuracy_log, table_size),
        );
    }
}

/// Each symbol's first next-state value, its probability ("less than 1" counts as 1). One
/// counter per symbol of the largest alphabet, on the stack (64 rather than one per byte value,
/// which zeroed 1 KiB per table): a symbol past them, which no distribution of the format has,
/// gets an empty row.
#[inline]
fn first_next_values(distribution: &NormalizedDistribution) -> [u32; COUNTER_SLOTS] {
    let mut next_values = [0_u32; COUNTER_SLOTS];
    for (next_value, probability) in next_values
        .iter_mut()
        .zip(distribution.probabilities.iter())
    {
        *next_value = u32::from(probability.unsigned_abs());
    }
    next_values
}

/// The row of the next state of `symbol`: its value counts up from the symbol's
/// probability, and reads `accuracy_log - floor(log2 value)` bits. A symbol past the
/// counters, which no distribution the format accepts has, keeps its symbol on an empty
/// row, and the fold refuses it as out of its alphabet.
#[inline]
fn state_entry(
    symbol: u8,
    next_values: &mut [u32; COUNTER_SLOTS],
    accuracy_log: u32,
    table_size: u32,
) -> FseDecodeEntry {
    let Some(next_value) = next_values.get_mut(usize::from(symbol)) else {
        return FseDecodeEntry {
            symbol,
            bit_count: 0,
            baseline: 0,
        };
    };
    let value = *next_value;
    *next_value += 1;
    let value_log = u32::BITS - 1 - value.leading_zeros();
    let bit_count = accuracy_log - value_log;
    let baseline = (value << bit_count) - table_size;
    // Masked to their fields: the bit count is at most 9 and the baseline below the table size,
    // so the masks change nothing, and the conversions compile to nothing (a compare and a
    // select each, for every state of every table).
    FseDecodeEntry {
        symbol,
        bit_count: u8::try_from(bit_count & u32::from(u8::MAX)).unwrap_or(u8::MAX),
        baseline: u16::try_from(baseline & u32::from(u16::MAX)).unwrap_or(u16::MAX),
    }
}

/// The predefined distribution of literals length codes, accuracy 6 (RFC 8878,
/// 3.1.1.3.2.2.1).
pub(crate) const PREDEFINED_LITERALS_LENGTHS: [i16; 36] = [
    4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1,
    -1, -1, -1, -1,
];
/// Accuracy of [`PREDEFINED_LITERALS_LENGTHS`].
pub(crate) const PREDEFINED_LITERALS_LENGTHS_ACCURACY_LOG: u8 = 6;

/// The predefined distribution of match length codes, accuracy 6.
pub(crate) const PREDEFINED_MATCH_LENGTHS: [i16; 53] = [
    1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1,
];
/// Accuracy of [`PREDEFINED_MATCH_LENGTHS`].
pub(crate) const PREDEFINED_MATCH_LENGTHS_ACCURACY_LOG: u8 = 6;

/// The predefined distribution of offset codes, accuracy 5, codes up to 28.
pub(crate) const PREDEFINED_OFFSETS: [i16; 29] = [
    1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1,
];
/// Accuracy of [`PREDEFINED_OFFSETS`].
pub(crate) const PREDEFINED_OFFSETS_ACCURACY_LOG: u8 = 5;

/// The decoding table of a predefined distribution.
///
/// Built once per alphabet and copied after: a block in `Predefined_Mode` costs a copy of 32 or
/// 64 rows instead of building them. The cells are set once and never changed: a constant
/// computed on first use, not a mutable global state.
#[cfg(test)]
#[must_use]
pub(crate) fn predefined_table(alphabet: FseAlphabet) -> FseDecodeTable {
    predefined_table_built_once(alphabet).clone()
}

/// Reads the predefined table of `alphabet`, which the decoder copies into the storage of the table
/// it replaces.
pub(crate) fn read_predefined_table<Read>(
    alphabet: FseAlphabet,
    read: impl FnOnce(&FseDecodeTable) -> Read,
) -> Read {
    #[cfg(feature = "std")]
    {
        read(predefined_table_built_once(alphabet))
    }
    // Nothing keeps a value for the process here. What the decoder copies is the distribution, a
    // list of at most 53 numbers: the rows are not built.
    #[cfg(not(feature = "std"))]
    {
        let distribution = predefined_distribution(alphabet);
        read(&FseDecodeTable::from_distribution(&distribution))
    }
}

/// The predefined table of `alphabet`, built on first use and kept.
#[cfg(feature = "std")]
fn predefined_table_built_once(alphabet: FseAlphabet) -> &'static FseDecodeTable {
    static LITERALS_LENGTHS: MadeOnce<FseDecodeTable> = MadeOnce::new();
    static MATCH_LENGTHS: MadeOnce<FseDecodeTable> = MadeOnce::new();
    static OFFSETS: MadeOnce<FseDecodeTable> = MadeOnce::new();
    let cell = match alphabet {
        FseAlphabet::MatchLengths => &MATCH_LENGTHS,
        FseAlphabet::Offsets => &OFFSETS,
        FseAlphabet::LiteralsLengths
        | FseAlphabet::HuffmanWeights
        | FseAlphabet::DictionaryHuffmanWeights => &LITERALS_LENGTHS,
    };
    cell.get_or_init(|| {
        let distribution = predefined_distribution(alphabet);
        lasting_table(&distribution, alphabet)
    })
}

/// The predefined distribution of a sequence alphabet; the weights alphabets have none,
/// and get the literals lengths one only to keep this total (never used that way).
pub(crate) fn predefined_distribution(alphabet: FseAlphabet) -> NormalizedDistribution {
    match alphabet {
        FseAlphabet::MatchLengths => NormalizedDistribution::from_probabilities(
            PREDEFINED_MATCH_LENGTHS_ACCURACY_LOG,
            &PREDEFINED_MATCH_LENGTHS,
        ),
        FseAlphabet::Offsets => NormalizedDistribution::from_probabilities(
            PREDEFINED_OFFSETS_ACCURACY_LOG,
            &PREDEFINED_OFFSETS,
        ),
        FseAlphabet::LiteralsLengths
        | FseAlphabet::HuffmanWeights
        | FseAlphabet::DictionaryHuffmanWeights => NormalizedDistribution::from_probabilities(
            PREDEFINED_LITERALS_LENGTHS_ACCURACY_LOG,
            &PREDEFINED_LITERALS_LENGTHS,
        ),
    }
}

/// Decoding tables built on the stack, the spread without its skip loop when nothing is
/// skipped, and the predefined tables built once, against the building they replace.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod fast_table_tests {
    use super::{
        FseAlphabet, FseDecodeEntry, FseDecodeTable, LESS_THAN_ONE_PROBABILITY,
        NormalizedDistribution, predefined_distribution, predefined_table, spread_step,
        spread_symbols, visit_spread,
    };

    /// The spread as the specification writes it: the skip loop after every state.
    pub(super) fn reference_spread(distribution: &NormalizedDistribution) -> Vec<u8> {
        let table_size = 1_usize << distribution.accuracy_log();
        let mut symbols = vec![0_u8; table_size];
        let mut high_threshold = table_size - 1;
        for (symbol, probability) in distribution.probabilities().iter().enumerate() {
            if *probability == LESS_THAN_ONE_PROBABILITY {
                symbols[high_threshold] = u8::try_from(symbol).unwrap();
                high_threshold -= 1;
            }
        }
        let mut position = 0;
        for (symbol, probability) in distribution.probabilities().iter().enumerate() {
            for _ in 0..(*probability).max(0) {
                symbols[position] = u8::try_from(symbol).unwrap();
                position = (position + spread_step(table_size)) & (table_size - 1);
                while position > high_threshold {
                    position = (position + spread_step(table_size)) & (table_size - 1);
                }
            }
        }
        symbols
    }

    /// The decoding rows as they were built, from the reference spread.
    pub(super) fn reference_table(distribution: &NormalizedDistribution) -> Vec<FseDecodeEntry> {
        let accuracy_log = u32::from(distribution.accuracy_log());
        let mut next_values: Vec<u32> = distribution
            .probabilities()
            .iter()
            .map(|probability| u32::from(probability.unsigned_abs()))
            .collect();
        reference_spread(distribution)
            .iter()
            .map(|symbol| {
                let value = next_values[usize::from(*symbol)];
                next_values[usize::from(*symbol)] += 1;
                let bit_count = accuracy_log - value.ilog2();
                FseDecodeEntry {
                    symbol: *symbol,
                    bit_count: u8::try_from(bit_count).unwrap(),
                    baseline: u16::try_from((value << bit_count) - (1 << accuracy_log)).unwrap(),
                }
            })
            .collect()
    }

    /// A pseudo-random distribution of `symbol_count` symbols at `accuracy_log`, with
    /// "less than 1" symbols when `with_low_probabilities`.
    fn distribution(
        accuracy_log: u8,
        symbol_count: usize,
        seed: u64,
        with_low_probabilities: bool,
    ) -> NormalizedDistribution {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next_draw = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            usize::try_from(state >> 33).unwrap()
        };
        let mut probabilities = vec![1_i16; symbol_count];
        if with_low_probabilities {
            for probability in probabilities.iter_mut().skip(1) {
                if next_draw() % 4 == 0 {
                    *probability = LESS_THAN_ONE_PROBABILITY;
                }
            }
        }
        let mut remaining = (1_usize << accuracy_log) - symbol_count;
        while remaining > 0 {
            let symbol = next_draw() % symbol_count;
            if probabilities[symbol] > 0 {
                probabilities[symbol] += 1;
                remaining -= 1;
            }
        }
        NormalizedDistribution::from_probabilities(accuracy_log, &probabilities)
    }

    #[test]
    fn passing_every_table_is_built_as_the_specification_builds_it() {
        for seed in 0..300 {
            let accuracy_log = 5 + u8::try_from(seed % 5).unwrap();
            let symbol_count = 2 + usize::try_from(seed).unwrap() % 30;
            let with_low_probabilities = seed % 2 == 0;
            let built = distribution(accuracy_log, symbol_count, seed, with_low_probabilities);
            let table = FseDecodeTable::from_distribution(&built);
            assert_eq!(
                table.entries(),
                reference_table(&built).as_slice(),
                "seed {seed}"
            );
        }
    }

    #[test]
    fn breaking_a_table_larger_than_the_format_allows_is_still_built_exactly() {
        // Accuracy 10 is refused by every alphabet (`read_distribution`); a table built
        // from it anyway takes the heap instead of the 512 slots on the stack.
        let larger = NormalizedDistribution::from_probabilities(10, &[700, -1, 323]);
        let table = FseDecodeTable::from_distribution(&larger);
        assert_eq!(table.entries().len(), 1 << 10);
        assert_eq!(table.entries(), reference_table(&larger).as_slice());
    }

    #[test]
    fn neutral_a_predefined_table_is_the_same_on_every_call_and_as_a_fresh_build() {
        for alphabet in [
            FseAlphabet::LiteralsLengths,
            FseAlphabet::MatchLengths,
            FseAlphabet::Offsets,
        ] {
            let fresh = FseDecodeTable::from_distribution(&predefined_distribution(alphabet));
            assert_eq!(predefined_table(alphabet), fresh, "{alphabet:?}");
            assert_eq!(
                predefined_table(alphabet),
                fresh,
                "{alphabet:?}, second call"
            );
        }
    }

    /// The states handed over one by one, for the encoder's tables, with "less than 1" symbols and
    /// without.
    #[test]
    fn neutral_the_states_visited_are_those_of_the_spread() {
        for seed in 0..200 {
            let accuracy_log = 5 + u8::try_from(seed % 5).unwrap();
            for with_low_probabilities in [false, true] {
                let built = distribution(accuracy_log, 12, seed, with_low_probabilities);
                let mut visited = Vec::new();
                visit_spread(&built, |state, symbol| visited.push((state, symbol)));
                let spread = reference_spread(&built);
                let expected: Vec<(usize, u8)> = spread.into_iter().enumerate().collect();
                assert_eq!(visited, expected, "seed {seed}");
            }
        }
    }

    #[test]
    fn inverse_each_symbol_gets_back_as_many_states_as_its_probability() {
        for seed in 0..100 {
            let built = distribution(9, 40, seed, true);
            let spread = spread_symbols(&built);
            for (symbol, probability) in built.probabilities().iter().enumerate() {
                let states = spread
                    .iter()
                    .filter(|state_symbol| usize::from(**state_symbol) == symbol)
                    .count();
                let expected = usize::from(probability.unsigned_abs());
                assert_eq!(states, expected, "seed {seed}, symbol {symbol}");
            }
        }
    }

    #[test]
    fn derived_without_low_probabilities_the_spread_never_skips() {
        for seed in 0..200 {
            let accuracy_log = 5 + u8::try_from(seed % 5).unwrap();
            let built = distribution(
                accuracy_log,
                3 + usize::try_from(seed).unwrap() % 20,
                seed,
                false,
            );
            assert!(
                built
                    .probabilities()
                    .iter()
                    .all(|probability| *probability > 0)
            );
            assert_eq!(
                spread_symbols(&built),
                reference_spread(&built),
                "seed {seed}"
            );
        }
    }
}

/// Table descriptions read with one 8-byte load per peek, and tables rebuilt in the storage
/// they replace.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod in_place_table_tests {
    use super::{FseAlphabet, FseDecodeTable, NormalizedDistribution, read_distribution};
    use crate::bits::{BitstreamError, ForwardBitReader};
    use crate::fse_encode::{normalize_counts, write_distribution};
    use crate::sequences::{SequenceTables, read_section_head};

    /// The peek as it was: the window built byte by byte.
    fn bytewise_peek(bytes: &[u8], bit_position: usize, bit_count: u32) -> u32 {
        let mut window = [0_u8; 8];
        for (slot, byte) in window.iter_mut().zip(bytes.iter().skip(bit_position / 8)) {
            *slot = *byte;
        }
        let aligned = u64::from_le_bytes(window) >> (bit_position % 8);
        u32::try_from(aligned & ((1_u64 << bit_count) - 1)).unwrap()
    }

    fn counts(symbol_count: usize, seed: u64) -> Vec<u32> {
        let mut state = seed | 1;
        (0..symbol_count)
            .map(|symbol| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                u32::try_from(state % 500).unwrap() * u32::from(symbol % 5 != 3)
            })
            .collect()
    }

    #[test]
    fn passing_every_peek_reads_the_bits_of_the_bytewise_window() {
        let bytes: Vec<u8> = (0..40_u32)
            .map(|value| u8::try_from(value * 37 % 256).unwrap())
            .collect();
        for bit_position in 0..bytes.len() * 8 {
            let mut reader = ForwardBitReader::new(&bytes);
            reader
                .consume_bits(u32::try_from(bit_position).unwrap())
                .unwrap();
            for bit_count in 0..=32 {
                assert_eq!(
                    reader.peek_bits(bit_count),
                    bytewise_peek(&bytes, bit_position, bit_count),
                    "bit {bit_position}, {bit_count} bits"
                );
            }
        }
    }

    #[test]
    fn breaking_a_read_past_a_short_input_is_refused_with_its_counts() {
        let bytes = [0xA5_u8, 0x3C, 0x0F];
        let mut reader = ForwardBitReader::new(&bytes);
        reader.consume_bits(20).unwrap();
        assert_eq!(reader.peek_bits(4), bytewise_peek(&bytes, 20, 4));
        assert_eq!(
            reader.consume_bits(5),
            Err(BitstreamError::ForwardOverrun {
                needed_bits: 25,
                available_bits: 24,
            })
        );
    }

    #[test]
    fn neutral_a_table_rebuilt_in_a_larger_tables_storage_is_a_fresh_table() {
        let large = normalize_counts(&counts(53, 1), 9);
        let small = normalize_counts(&counts(10, 2), 6);
        let mut reused = FseDecodeTable::from_distribution(&large);
        reused.rebuild_from_distribution(&small);
        assert_eq!(reused, FseDecodeTable::from_distribution(&small));
    }

    #[test]
    fn inverse_descriptions_the_encoder_writes_are_read_back() {
        for seed in 0..200 {
            let symbol_count = 2 + usize::try_from(seed % 50).unwrap();
            let distribution = normalize_counts(&counts(symbol_count, seed), 9);
            if distribution
                .probabilities()
                .iter()
                .filter(|probability| **probability != 0)
                .count()
                < 2
            {
                continue;
            }
            let description = write_distribution(&distribution);
            let (read, used_bytes) =
                read_distribution(&description, FseAlphabet::MatchLengths).unwrap();
            assert_eq!(used_bytes, description.len(), "seed {seed}");
            let trimmed_length = read.probabilities().len();
            assert_eq!(
                read.accuracy_log(),
                distribution.accuracy_log(),
                "seed {seed}"
            );
            assert_eq!(
                read.probabilities(),
                &distribution.probabilities()[..trimmed_length],
                "seed {seed}"
            );
        }
    }

    /// One sequence, with the three tables in the modes of `modes_byte`, then their
    /// descriptions and a bitstream byte.
    fn section(modes_byte: u8, descriptions: &[u8]) -> Vec<u8> {
        let mut bytes = vec![1, modes_byte];
        bytes.extend_from_slice(descriptions);
        bytes.push(0x80);
        bytes
    }

    #[test]
    fn derived_tables_replaced_block_after_block_are_those_of_a_fresh_frame() {
        let first = normalize_counts(&counts(36, 3), 9);
        let second = normalize_counts(&counts(20, 4), 7);
        let mut descriptions = write_distribution(&first);
        descriptions.extend(write_distribution(&normalize_counts(&counts(28, 5), 8)));
        descriptions.extend(write_distribution(&normalize_counts(&counts(40, 6), 9)));
        // All three described (10 10 10 00), then all three predefined (00 00 00 00),
        // then the literals lengths described again and the others repeated (10 11 11 00).
        let blocks = [
            section(0b1010_1000, &descriptions),
            section(0b0000_0000, &[]),
            section(0b1011_1100, &write_distribution(&second)),
        ];
        let mut kept = SequenceTables::default();
        for (index, block) in blocks.iter().enumerate() {
            read_section_head(block, 1 << 17, &mut kept).unwrap();
            let mut fresh = SequenceTables::default();
            for earlier in &blocks[..=index] {
                read_section_head(earlier, 1 << 17, &mut fresh).unwrap();
            }
            assert_eq!(kept, fresh, "block {index}");
        }
        let distribution: &NormalizedDistribution = &second;
        assert_eq!(
            kept.literals_lengths,
            Some(FseDecodeTable::from_distribution(distribution))
        );
    }
}

/// The spread laid out in order then scattered against the walk of the specification.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod scatter_spread_tests {
    use super::{
        FseDecodeTable, LESS_THAN_ONE_PROBABILITY, NormalizedDistribution, spread_step,
        spread_without_skips,
    };

    /// The walk without skips, one position after the other.
    fn walked(distribution: &NormalizedDistribution) -> Vec<u8> {
        let table_size = 1_usize << distribution.accuracy_log();
        let mut states = vec![0_u8; table_size];
        let mut position = 0;
        for (symbol, probability) in distribution.probabilities().iter().enumerate() {
            for _ in 0..*probability {
                states[position] = u8::try_from(symbol).unwrap();
                position = (position + spread_step(table_size)) & (table_size - 1);
            }
        }
        states
    }

    fn even(accuracy_log: u8, symbol_count: usize) -> NormalizedDistribution {
        let table_size = 1_usize << accuracy_log;
        let mut probabilities =
            vec![i16::try_from(table_size / symbol_count).unwrap(); symbol_count];
        probabilities[0] += i16::try_from(table_size % symbol_count).unwrap();
        NormalizedDistribution::from_probabilities(accuracy_log, &probabilities)
    }

    #[test]
    fn passing_the_scattered_spread_is_the_walk_for_every_size() {
        for accuracy_log in 5..=9 {
            for symbol_count in [2, 3, 7, 20, 31] {
                let distribution = even(accuracy_log, symbol_count);
                let mut scattered = vec![0_u8; 1 << accuracy_log];
                assert!(spread_without_skips(&distribution, &mut scattered));
                assert_eq!(
                    scattered,
                    walked(&distribution),
                    "{accuracy_log} {symbol_count}"
                );
            }
        }
    }

    #[test]
    fn breaking_a_table_larger_than_the_format_is_left_to_the_walk() {
        let larger = even(10, 3);
        let mut states = vec![7_u8; 1 << 10];
        assert!(!spread_without_skips(&larger, &mut states));
        assert!(states.iter().all(|state| *state == 7), "nothing written");
    }

    #[test]
    fn neutral_low_probabilities_keep_the_walk_with_its_skips() {
        let mut probabilities = vec![3_i16; 10];
        probabilities[9] = LESS_THAN_ONE_PROBABILITY;
        probabilities[0] = 32 - 3 * 8 - 1;
        let distribution = NormalizedDistribution::from_probabilities(5, &probabilities);
        let table = FseDecodeTable::from_distribution(&distribution);
        // The "less than 1" symbol takes the last state, as the specification places it.
        assert_eq!(table.entries().last().unwrap().symbol, 9);
    }

    #[test]
    fn inverse_every_state_gets_exactly_one_symbol_of_the_right_count() {
        let distribution = even(9, 13);
        let mut scattered = vec![u8::MAX; 1 << 9];
        assert!(spread_without_skips(&distribution, &mut scattered));
        for (symbol, probability) in distribution.probabilities().iter().enumerate() {
            let states = scattered
                .iter()
                .filter(|state| usize::from(**state) == symbol)
                .count();
            assert_eq!(
                states,
                usize::try_from(*probability).unwrap(),
                "symbol {symbol}"
            );
        }
    }

    #[test]
    fn derived_a_table_built_by_the_scatter_reads_states_as_the_walk_would() {
        for symbol_count in [2, 5, 17, 36] {
            let distribution = even(8, symbol_count);
            let table = FseDecodeTable::from_distribution(&distribution);
            let symbols: Vec<u8> = table.entries().iter().map(|entry| entry.symbol).collect();
            assert_eq!(symbols, walked(&distribution), "{symbol_count} symbols");
        }
    }
}

/// Probabilities kept inline and rows written once.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod inline_probabilities_tests {
    use super::{
        FseAlphabet, FseDecodeTable, FseError, NormalizedDistribution, Probabilities,
        SYMBOL_VALUES, read_distribution,
    };
    use crate::fse_encode::{normalize_counts, write_distribution};

    #[test]
    fn passing_a_description_reads_back_the_probabilities_it_was_written_from() {
        let counts: Vec<u32> = (0..53)
            .map(|code| (code * 37 % 11) * u32::from(code % 4 != 2))
            .collect();
        let distribution = normalize_counts(&counts, 9);
        let (read, _) = read_distribution(
            &write_distribution(&distribution),
            FseAlphabet::MatchLengths,
        )
        .unwrap();
        let length = read.probabilities().len();
        assert_eq!(
            read.probabilities(),
            &distribution.probabilities()[..length]
        );
    }

    #[test]
    fn breaking_a_full_list_refuses_one_more_probability() {
        let mut full = Probabilities::new();
        for _ in 0..SYMBOL_VALUES {
            assert!(full.push(1));
        }
        assert!(!full.push(1));
        assert_eq!(full.len(), SYMBOL_VALUES);
        // A description that runs past its alphabet: accuracy 5, a probability of 0
        // (the value 1 on 5 bits, 33 points remaining), then zero-repeat flags of 3,
        // three zeros each: the list passes the 31 offset codes at 34 symbols.
        let mut writer = crate::bit_writer::BitWriter::with_capacity(64);
        writer.write_bits(0, 4);
        writer.write_bits(1, 5);
        for _ in 0..11 {
            writer.write_bits(3, 2);
        }
        let description = writer.finish_padded();
        let refusal = read_distribution(&description, FseAlphabet::Offsets).map(|(read, _)| read);
        assert_eq!(
            refusal,
            Err(FseError::SymbolOutOfRange {
                symbol: 34,
                largest: 31
            })
        );
    }

    #[test]
    fn neutral_stale_values_past_the_count_change_no_equality() {
        let mut first = Probabilities::new();
        let mut second = Probabilities::new();
        for probability in [3, -1, 4] {
            first.push(probability);
            second.push(probability);
        }
        second.values[10] = 99;
        assert_eq!(first, second);
        assert_eq!(format!("{first:?}"), "[3, -1, 4]");
    }

    #[test]
    fn inverse_from_probabilities_gives_back_its_slice() {
        let probabilities = [5_i16, 0, 0, -1, 7, 2, 0, 1];
        let distribution = NormalizedDistribution::from_probabilities(4, &probabilities);
        assert_eq!(distribution.probabilities(), &probabilities);
    }

    #[test]
    fn derived_a_rebuilt_table_has_one_row_per_state_whatever_it_held_before() {
        let large = NormalizedDistribution::from_probabilities(9, &[256, 200, 56]);
        let small = NormalizedDistribution::from_probabilities(5, &[20, 12]);
        let mut table = FseDecodeTable::from_distribution(&large);
        assert_eq!(table.entries().len(), 512);
        table.rebuild_from_distribution(&small);
        assert_eq!(table.entries().len(), 32);
        assert_eq!(table, FseDecodeTable::from_distribution(&small));
    }
}

/// Sixty-four next-state counters and the symbols written straight at their state.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod counter_slots_tests {
    use std::collections::HashSet;

    use super::fast_table_tests::reference_table;
    use super::{
        COUNTER_SLOTS, FseAlphabet, FseDecodeEntry, FseDecodeTable, LARGEST_TABLE_SIZE,
        LESS_THAN_ONE_PROBABILITY, NormalizedDistribution, SYMBOL_VALUES, spread_step,
        spread_without_skips,
    };

    /// `symbol_count` symbols sharing the states of `accuracy_log` as evenly as possible,
    /// the first ones taking one more.
    fn evenly_shared(accuracy_log: u8, symbol_count: usize) -> Vec<i16> {
        let table_size = 1_usize << accuracy_log;
        let share = table_size / symbol_count;
        let remainder = table_size % symbol_count;
        (0..symbol_count)
            .map(|symbol| i16::try_from(share + usize::from(symbol < remainder)).unwrap())
            .collect()
    }

    #[test]
    fn passing_the_largest_alphabet_at_the_largest_accuracy_is_built_as_specified() {
        let largest_symbol_count = usize::from(FseAlphabet::MatchLengths.largest_symbol()) + 1;
        let accuracy_log = FseAlphabet::MatchLengths.largest_accuracy_log();
        let without_low = evenly_shared(accuracy_log, largest_symbol_count);
        let mut with_low = without_low.clone();
        with_low[largest_symbol_count - 1] = LESS_THAN_ONE_PROBABILITY;
        with_low[0] += 9 - 1;
        for probabilities in [without_low, with_low] {
            let distribution =
                NormalizedDistribution::from_probabilities(accuracy_log, &probabilities);
            let table = FseDecodeTable::from_distribution(&distribution);
            assert_eq!(table.entries(), reference_table(&distribution).as_slice());
        }
    }

    #[test]
    fn breaking_a_symbol_past_the_counters_keeps_its_symbol_on_an_empty_row() {
        // 70 symbols, which no alphabet of the format accepts: the first one takes the
        // states the others leave.
        let mut probabilities = vec![1_i16; 70];
        probabilities[0] = 128 - 69;
        let distribution = NormalizedDistribution::from_probabilities(7, &probabilities);
        let table = FseDecodeTable::from_distribution(&distribution);
        let reference = reference_table(&distribution);
        for (entry, expected) in table.entries().iter().zip(&reference) {
            if usize::from(entry.symbol) < COUNTER_SLOTS {
                assert_eq!(entry, expected);
            } else {
                let empty_row = FseDecodeEntry {
                    symbol: expected.symbol,
                    bit_count: 0,
                    baseline: 0,
                };
                assert_eq!(*entry, empty_row);
            }
        }
    }

    #[test]
    fn neutral_the_direct_scatter_writes_every_state_whatever_the_slots_held() {
        for accuracy_log in 5..=9 {
            let distribution = NormalizedDistribution::from_probabilities(
                accuracy_log,
                &evenly_shared(accuracy_log, 23),
            );
            let mut from_zeros = vec![0_u8; 1 << accuracy_log];
            let mut from_stale = vec![0xAA_u8; 1 << accuracy_log];
            assert!(spread_without_skips(&distribution, &mut from_zeros));
            assert!(spread_without_skips(&distribution, &mut from_stale));
            assert_eq!(from_zeros, from_stale, "accuracy {accuracy_log}");
        }
    }

    #[test]
    fn inverse_each_state_is_reached_by_exactly_one_step_of_the_walk() {
        for accuracy_log in 5..=9 {
            let table_size = 1_usize << accuracy_log;
            let step = spread_step(table_size);
            let reached: HashSet<usize> = (0..table_size)
                .map(|walk_index| (walk_index * step) & (table_size - 1))
                .collect();
            assert_eq!(reached.len(), table_size, "accuracy {accuracy_log}");
        }
    }

    #[test]
    fn derived_the_counters_and_the_stack_spread_cover_every_alphabet() {
        let alphabets = [
            FseAlphabet::LiteralsLengths,
            FseAlphabet::MatchLengths,
            FseAlphabet::Offsets,
            FseAlphabet::HuffmanWeights,
            FseAlphabet::DictionaryHuffmanWeights,
        ];
        for alphabet in alphabets {
            assert!(
                usize::from(alphabet.largest_symbol()) < COUNTER_SLOTS,
                "{alphabet:?}"
            );
            assert!(1_usize << alphabet.largest_accuracy_log() <= LARGEST_TABLE_SIZE);
        }
        const { assert!(COUNTER_SLOTS <= SYMBOL_VALUES) };
    }
}

/// The path of a table: descriptions read into the storage they replace, distributions copied
/// as far as they are used, one peek per probability, and the spread laid out in order then
/// scattered, in a kept scratch.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod kept_storage_tests {
    use super::fast_table_tests::reference_spread;
    use super::{
        FseAlphabet, FseDecodeTable, FseError, LARGEST_TABLE_SIZE, LESS_THAN_ONE_PROBABILITY,
        NormalizedDistribution, SPREAD_WRITE_BYTES, SpreadScratch, lay_out_in_order,
        place_low_probability_symbols, read_distribution, spread_on_scratch, visit_state_entries,
        visit_state_entries_with,
    };
    use crate::bits::ForwardBitReader;
    use crate::fse_encode::{normalize_counts, write_distribution};

    /// A distribution of `symbol_count` symbols at `accuracy_log`, some "less than 1",
    /// some zero, the others sharing the rest; `seed` picks which.
    fn mixed(accuracy_log: u8, symbol_count: usize, seed: u64) -> NormalizedDistribution {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut probabilities = vec![1_i16; symbol_count];
        for probability in &mut probabilities {
            match next() % 5 {
                0 => *probability = LESS_THAN_ONE_PROBABILITY,
                1 => *probability = 0,
                _ => {}
            }
        }
        probabilities[0] = 1;
        let used: i16 = probabilities
            .iter()
            .map(|probability| probability.abs())
            .sum();
        let mut left = (1_i16 << accuracy_log) - used;
        while left > 0 {
            let symbol = usize::try_from(next() % u64::try_from(symbol_count).unwrap()).unwrap();
            if probabilities[symbol] > 0 {
                probabilities[symbol] += 1;
                left -= 1;
            }
        }
        NormalizedDistribution::from_probabilities(accuracy_log, &probabilities)
    }

    fn spread_in(distribution: &NormalizedDistribution, scratch: &mut SpreadScratch) -> Vec<u8> {
        let table_size = 1_usize << distribution.accuracy_log();
        spread_on_scratch(distribution, scratch, table_size);
        scratch.by_state[..table_size].to_vec()
    }

    /// The description the encoder writes for counts drawn from `seed`.
    fn description(symbol_count: usize, seed: u64) -> Vec<u8> {
        let counts: Vec<u32> = (0..symbol_count)
            .map(|symbol| {
                let spread =
                    u32::try_from((seed + 3) * (u64::try_from(symbol).unwrap() + 1) % 97).unwrap();
                spread * u32::from(symbol % 5 != 3) + u32::from(symbol < 2)
            })
            .collect();
        write_distribution(&normalize_counts(&counts, 9))
    }

    #[test]
    fn passing_the_spread_in_a_scratch_is_the_specifications_walk() {
        let mut scratch = SpreadScratch::new();
        for accuracy_log in 5..=9 {
            for seed in 0..40 {
                let distribution = mixed(accuracy_log, 9 + usize::try_from(seed).unwrap(), seed);
                assert_eq!(
                    spread_in(&distribution, &mut scratch),
                    reference_spread(&distribution),
                    "accuracy {accuracy_log} seed {seed}"
                );
            }
        }
    }

    #[test]
    fn passing_a_description_read_into_a_kept_table_is_the_table_read_afresh() {
        let mut kept = FseDecodeTable::undescribed();
        for seed in 0..30 {
            let bytes = description(20 + usize::try_from(seed).unwrap(), seed);
            let used = kept
                .read_description(&bytes, FseAlphabet::MatchLengths)
                .unwrap();
            let (fresh, fresh_used) = read_distribution(&bytes, FseAlphabet::MatchLengths).unwrap();
            assert_eq!(used, fresh_used, "seed {seed}");
            assert_eq!(
                kept,
                FseDecodeTable::from_distribution(&fresh),
                "seed {seed}"
            );
        }
    }

    #[test]
    fn breaking_a_refused_description_gives_the_refusal_of_a_fresh_read() {
        let mut kept = FseDecodeTable::undescribed();
        kept.read_description(&description(30, 1), FseAlphabet::MatchLengths)
            .unwrap();
        // Accuracy field 15: accuracy 20, past the 9 of literals lengths.
        let too_accurate = [0x0F, 0, 0, 0];
        let refusal = kept.read_description(&too_accurate, FseAlphabet::LiteralsLengths);
        assert_eq!(
            refusal,
            Err(FseError::AccuracyLogTooLarge {
                accuracy_log: 20,
                largest: 9,
            })
        );
        let fresh = read_distribution(&too_accurate, FseAlphabet::LiteralsLengths);
        assert_eq!(refusal, fresh.map(|(_, used)| used));
    }

    #[test]
    fn neutral_a_kept_scratch_spreads_as_a_fresh_one_whatever_it_held() {
        let mut kept = SpreadScratch::new();
        kept.in_order = [0xAA; LARGEST_TABLE_SIZE + SPREAD_WRITE_BYTES];
        kept.by_state = [0x55; LARGEST_TABLE_SIZE];
        for (accuracy_log, seed) in [(9, 1), (5, 2), (8, 3), (6, 4), (9, 5), (7, 6)] {
            let distribution = mixed(accuracy_log, 30, seed);
            let from_kept = spread_in(&distribution, &mut kept);
            let from_fresh = spread_in(&distribution, &mut SpreadScratch::new());
            assert_eq!(from_kept, from_fresh, "accuracy {accuracy_log} seed {seed}");
        }
    }

    #[test]
    fn neutral_a_distribution_copied_over_a_longer_one_is_the_copied_one() {
        let longer = mixed(9, 50, 7);
        let shorter = mixed(6, 12, 8);
        let mut kept = longer.clone();
        kept.clone_from(&shorter);
        assert_eq!(kept, shorter);
        assert_eq!(kept.probabilities(), shorter.probabilities());
        assert_eq!(kept.accuracy_log(), 6);
    }

    #[test]
    fn inverse_the_last_states_give_back_the_low_symbols_from_the_end() {
        for seed in 0..30 {
            let distribution = mixed(6, 20, seed);
            let mut states = [0xFF_u8; 64];
            let high_threshold = place_low_probability_symbols(&distribution, &mut states);
            let low_symbols: Vec<u8> = distribution
                .probabilities()
                .iter()
                .enumerate()
                .filter(|(_, probability)| **probability == LESS_THAN_ONE_PROBABILITY)
                .map(|(symbol, _)| u8::try_from(symbol).unwrap())
                .collect();
            assert_eq!(high_threshold, 63 - low_symbols.len(), "seed {seed}");
            let mut from_the_end: Vec<u8> = states[high_threshold + 1..].to_vec();
            from_the_end.reverse();
            assert_eq!(from_the_end, low_symbols, "seed {seed}");
        }
    }

    #[test]
    fn derived_the_symbols_laid_out_in_order_are_each_repeated_by_its_probability() {
        let probabilities = [1_i16, 0, 9, 8, 16, 0, 0, 22, 7, 1];
        let distribution = NormalizedDistribution::from_probabilities(6, &probabilities);
        let mut in_order = [0xEE; LARGEST_TABLE_SIZE + SPREAD_WRITE_BYTES];
        lay_out_in_order(&distribution, &mut in_order);
        let mut expected = Vec::new();
        for (symbol, probability) in probabilities.iter().enumerate() {
            for _ in 0..*probability {
                expected.push(u8::try_from(symbol).unwrap());
            }
        }
        assert_eq!(expected.len(), 64);
        assert_eq!(in_order[..64].to_vec(), expected);
    }

    #[test]
    fn derived_one_peek_reads_each_value_as_two_peeks_did() {
        // Every largest value of a 9-bit table, against every window of its bits.
        for largest_value in 2_u32..=513 {
            let full_bit_count = u32::BITS - largest_value.leading_zeros();
            for window in 0_u32..1 << full_bit_count {
                let bytes = window.to_le_bytes();
                let mut one_peek = ForwardBitReader::new(&bytes);
                let value = super::read_probability_value(&mut one_peek, largest_value).unwrap();
                let short_bit_count = full_bit_count - 1;
                let unused = (1_u32 << full_bit_count) - 1 - largest_value;
                let short_value = window & ((1 << short_bit_count) - 1);
                let (expected, expected_bits) = if short_value < unused {
                    (short_value, short_bit_count)
                } else if window >= 1 << short_bit_count {
                    (window - unused, full_bit_count)
                } else {
                    (window, full_bit_count)
                };
                assert_eq!(value, expected, "{largest_value} {window}");
                let consumed_bits = one_peek.bytes_consumed();
                assert_eq!(
                    consumed_bits,
                    usize::try_from(expected_bits.div_ceil(8)).unwrap()
                );
            }
        }
    }

    #[test]
    fn derived_the_kept_scratch_builds_the_rows_of_the_stack_one() {
        let mut kept = SpreadScratch::new();
        for seed in 0..20 {
            let distribution = mixed(5 + u8::try_from(seed % 5).unwrap(), 25, seed);
            let mut from_kept = Vec::new();
            visit_state_entries_with(&distribution, &mut kept, |state, entry| {
                from_kept.push((state, entry));
            });
            let mut from_stack = Vec::new();
            visit_state_entries(&distribution, |state, entry| {
                from_stack.push((state, entry));
            });
            assert_eq!(from_kept, from_stack, "seed {seed}");
        }
    }
}

/// Each state's symbol read from the symbols in natural order through the inverse of the
/// spread's step, with no scatter, for the distributions without "less than 1" symbols, against
/// the spread of the specification.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod inverse_step_tests {
    use super::{
        FseDecodeEntry, LARGEST_TABLE_SIZE, NormalizedDistribution, SpreadScratch,
        assign_next_states, inverse_spread_step, spread_on_scratch, spread_step, spread_symbols,
        visit_state_entries_with,
    };

    /// A distribution of `symbol_count` symbols over `1 << accuracy_log` states, drawn
    /// from `seed`, every symbol at least 1 (no "less than 1"), some of them 0 when
    /// `with_zeros`.
    fn drawn(accuracy_log: u8, symbol_count: usize, seed: u64, with_zeros: bool) -> Vec<i16> {
        let table_size = 1_i32 << accuracy_log;
        let mut state = seed | 1;
        let mut probabilities = vec![0_i16; symbol_count];
        let mut left = table_size;
        for (index, slot) in probabilities.iter_mut().enumerate() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let is_zero = with_zeros && index % 4 == 2 && index + 1 < symbol_count;
            let symbols_after = i32::try_from(symbol_count - index - 1).unwrap();
            if is_zero || left <= symbols_after {
                continue;
            }
            let room = left - symbols_after;
            let share = 1 + i32::try_from(state % u64::try_from(room).unwrap()).unwrap();
            let probability = if index + 1 == symbol_count {
                left
            } else {
                share.min(room)
            };
            *slot = i16::try_from(probability).unwrap();
            left -= probability;
        }
        if left > 0 {
            let last = probabilities
                .iter()
                .rposition(|probability| *probability > 0)
                .unwrap();
            probabilities[last] += i16::try_from(left).unwrap();
        }
        probabilities
    }

    /// The rows by the walk of the specification (the spread then the counters).
    fn walked(distribution: &NormalizedDistribution) -> Vec<FseDecodeEntry> {
        let symbols_by_state = spread_symbols(distribution);
        let mut entries = Vec::new();
        assign_next_states(distribution, &symbols_by_state, |_, entry| {
            entries.push(entry);
        });
        entries
    }

    fn visited(
        distribution: &NormalizedDistribution,
        scratch: &mut SpreadScratch,
    ) -> Vec<FseDecodeEntry> {
        let mut entries = Vec::new();
        visit_state_entries_with(distribution, scratch, |state, entry| {
            assert_eq!(state, entries.len());
            entries.push(entry);
        });
        entries
    }

    #[test]
    fn passing_tables_without_low_probabilities_get_the_rows_of_the_walk() {
        let mut scratch = SpreadScratch::new();
        for accuracy_log in 5..=9_u8 {
            for (symbol_count, seed) in [(2, 3), (9, 5), (27, 7), (37, 11), (53, 13)] {
                let probabilities = drawn(accuracy_log, symbol_count, seed, true);
                let distribution =
                    NormalizedDistribution::from_probabilities(accuracy_log, &probabilities);
                assert_eq!(
                    visited(&distribution, &mut scratch),
                    walked(&distribution),
                    "accuracy {accuracy_log}, {symbol_count} symbols"
                );
            }
        }
    }

    #[test]
    fn breaking_a_table_with_low_probabilities_does_not_take_the_inverse_step() {
        // The predefined literals lengths end with four "less than 1" symbols: the states
        // they take are skipped by the walk, which no product can follow.
        let distribution = NormalizedDistribution::from_probabilities(
            6,
            &[
                4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1,
                1, 1, 1, 1, -1, -1, -1, -1,
            ],
        );
        let mut scratch = SpreadScratch::new();
        let entries = visited(&distribution, &mut scratch);
        assert_eq!(entries, walked(&distribution));
        // The last four states are the "less than 1" symbols, from the end down.
        let last_symbols: Vec<u8> = entries[60..].iter().map(|entry| entry.symbol).collect();
        assert_eq!(last_symbols, [35, 34, 33, 32]);
    }

    #[test]
    fn neutral_a_kept_scratch_full_of_other_symbols_changes_no_row() {
        let probabilities = drawn(8, 31, 17, true);
        let distribution = NormalizedDistribution::from_probabilities(8, &probabilities);
        let mut fresh = SpreadScratch::new();
        let mut kept = SpreadScratch::new();
        kept.in_order = [0x7B; LARGEST_TABLE_SIZE + super::SPREAD_WRITE_BYTES];
        kept.by_state = [0x7C; LARGEST_TABLE_SIZE];
        assert_eq!(
            visited(&distribution, &mut kept),
            visited(&distribution, &mut fresh)
        );
    }

    #[test]
    fn inverse_the_step_and_its_inverse_undo_each_other_at_every_table_size() {
        for accuracy_log in 5..=9_u32 {
            let table_size = 1_usize << accuracy_log;
            let mask = table_size - 1;
            let step = spread_step(table_size);
            let inverse = inverse_spread_step(table_size);
            assert_eq!(step.wrapping_mul(inverse) & mask, 1, "size {table_size}");
            for position in 0..table_size {
                let state = position.wrapping_mul(step) & mask;
                assert_eq!(state.wrapping_mul(inverse) & mask, position);
            }
        }
    }

    #[test]
    fn derived_every_state_decodes_the_symbol_the_scatter_puts_there() {
        for accuracy_log in 5..=9_u8 {
            let probabilities = drawn(accuracy_log, 20, u64::from(accuracy_log) * 31, false);
            let distribution =
                NormalizedDistribution::from_probabilities(accuracy_log, &probabilities);
            let table_size = 1_usize << accuracy_log;
            let mut scratch = SpreadScratch::new();
            spread_on_scratch(&distribution, &mut scratch, table_size);
            let scattered = scratch.by_state[..table_size].to_vec();
            let symbols: Vec<u8> = visited(&distribution, &mut scratch)
                .iter()
                .map(|entry| entry.symbol)
                .collect();
            assert_eq!(symbols, scattered, "accuracy {accuracy_log}");
        }
    }
}

/// The description read with no branch on the value's width nor on a zero, one window per
/// symbol and the count kept apart from the list, against the descriptions our encoder writes
/// and the refusals of the reading before it.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod branchless_description_tests {
    use super::{FseAlphabet, FseError, NormalizedDistribution, read_distribution};
    use crate::bits::ForwardBitReader;
    use crate::fse_encode::write_distribution;

    /// Probabilities with runs of `run` zeros between present symbols of probability 1,
    /// at most `symbol_count` symbols, the last present one taking what is left of the
    /// `1 << accuracy_log` states.
    fn with_zero_runs(accuracy_log: u8, run: usize, symbol_count: usize) -> Vec<i16> {
        let table_size = 1_i32 << accuracy_log;
        let mut probabilities = Vec::new();
        let mut left = table_size;
        while probabilities.len() + run + 2 <= symbol_count && left > 2 {
            probabilities.push(1);
            left -= 1;
            probabilities.extend(std::iter::repeat_n(0, run));
        }
        probabilities.push(i16::try_from(left).unwrap());
        probabilities
    }

    /// The description read as the specification writes the reading (RFC 8878, 4.1.1),
    /// one branch per choice, the repeat flags read only after a zero: the reading the
    /// branch-free one replaces, for its exact refusals.
    fn reference_read(bytes: &[u8], alphabet: FseAlphabet) -> Result<(Vec<i16>, usize), FseError> {
        let mut reader = ForwardBitReader::new(bytes);
        let accuracy_log = reader.peek_bits(4) + 5;
        reader.consume_bits(4)?;
        let largest_accuracy = u32::from(alphabet.largest_accuracy_log());
        if accuracy_log > largest_accuracy {
            return Err(FseError::AccuracyLogTooLarge {
                accuracy_log: u8::try_from(accuracy_log).unwrap(),
                largest: alphabet.largest_accuracy_log(),
            });
        }
        let largest = alphabet.largest_symbol();
        let mut probabilities: Vec<i16> = Vec::new();
        let mut remaining_plus_one = (1_u32 << accuracy_log) + 1;
        while remaining_plus_one > 1 {
            if probabilities.len() > usize::from(largest) {
                return Err(FseError::SymbolOutOfRange {
                    symbol: probabilities.len(),
                    largest,
                });
            }
            let value = reference_value(&mut reader, remaining_plus_one)?;
            let probability = i16::try_from(value).unwrap() - 1;
            probabilities.push(probability);
            remaining_plus_one -= u32::from(probability.unsigned_abs());
            if probability == 0 {
                reference_zero_repeats(&mut reader, &mut probabilities, largest)?;
            }
        }
        let present = probabilities
            .iter()
            .filter(|probability| **probability != 0)
            .count();
        if present == 1 {
            let symbol = probabilities
                .iter()
                .position(|probability| *probability != 0)
                .unwrap();
            return Err(FseError::SingleSymbol {
                symbol: u8::try_from(symbol).unwrap(),
            });
        }
        Ok((probabilities, reader.bytes_consumed()))
    }

    /// One value of the reference reading: the short width or the full one, by a branch.
    fn reference_value(
        reader: &mut ForwardBitReader<'_>,
        remaining_plus_one: u32,
    ) -> Result<u32, FseError> {
        let full_bit_count = u32::BITS - remaining_plus_one.leading_zeros();
        let unused = (1_u32 << full_bit_count) - 1 - remaining_plus_one;
        let half = 1_u32 << (full_bit_count - 1);
        let full_value = reader.peek_bits(full_bit_count);
        let short_value = full_value & (half - 1);
        if short_value < unused {
            reader.consume_bits(full_bit_count - 1)?;
            return Ok(short_value);
        }
        reader.consume_bits(full_bit_count)?;
        if full_value >= half {
            return Ok(full_value - unused);
        }
        Ok(full_value)
    }

    /// The reference reading's repeat flags after a zero, read only after a zero.
    fn reference_zero_repeats(
        reader: &mut ForwardBitReader<'_>,
        probabilities: &mut Vec<i16>,
        largest: u8,
    ) -> Result<(), FseError> {
        loop {
            let repeat = reader.peek_bits(2);
            reader.consume_bits(2)?;
            probabilities.extend(std::iter::repeat_n(0, usize::try_from(repeat).unwrap()));
            if probabilities.len() > usize::from(largest) {
                return Err(FseError::SymbolOutOfRange {
                    symbol: probabilities.len(),
                    largest,
                });
            }
            if repeat != 3 {
                return Ok(());
            }
        }
    }

    /// Our reading, in the C library's shape.
    fn our_read(bytes: &[u8], alphabet: FseAlphabet) -> Result<(Vec<i16>, usize), FseError> {
        read_distribution(bytes, alphabet)
            .map(|(distribution, used)| (distribution.probabilities().to_vec(), used))
    }

    #[test]
    fn passing_descriptions_with_zero_runs_of_every_length_read_back() {
        for run in 0..=10 {
            let probabilities = with_zero_runs(6, run, 36);
            let distribution = NormalizedDistribution::from_probabilities(6, &probabilities);
            let written = write_distribution(&distribution);
            let (read, used) = read_distribution(&written, FseAlphabet::LiteralsLengths).unwrap();
            assert_eq!(
                read.probabilities(),
                distribution.probabilities(),
                "run {run}"
            );
            assert_eq!(used, written.len(), "run {run}");
        }
    }

    #[test]
    fn breaking_every_cut_or_overlong_description_is_refused_as_the_reference_refuses_it() {
        let mut cuts = 0;
        let mut read_whole = 0;
        for accuracy_log in 5..=8_u8 {
            for run in [0, 1, 2, 3, 4, 6, 9] {
                let probabilities = with_zero_runs(accuracy_log, run, 53);
                let distribution =
                    NormalizedDistribution::from_probabilities(accuracy_log, &probabilities);
                let written = write_distribution(&distribution);
                for alphabet in [FseAlphabet::Offsets, FseAlphabet::MatchLengths] {
                    for cut in 0..=written.len() {
                        let bytes = &written[..cut];
                        let ours = our_read(bytes, alphabet);
                        // Counted only to show the cuts reach refusals; each result,
                        // refusals included with their variant and values, is compared
                        // below.
                        read_whole += usize::from(ours.is_ok());
                        cuts += 1;
                        assert_eq!(
                            ours,
                            reference_read(bytes, alphabet),
                            "accuracy {accuracy_log}, run {run}, {alphabet:?}, cut {cut}"
                        );
                    }
                }
            }
        }
        let refused = cuts - read_whole;
        assert!(refused > 100, "the cuts reach the refusals: {refused}");
    }

    #[test]
    fn neutral_bytes_after_a_description_change_neither_the_distribution_nor_its_length() {
        let probabilities = with_zero_runs(7, 2, 53);
        let distribution = NormalizedDistribution::from_probabilities(7, &probabilities);
        let written = write_distribution(&distribution);
        let (alone, alone_used) = read_distribution(&written, FseAlphabet::MatchLengths).unwrap();
        for filler in [0x00_u8, 0xFF, 0x5A] {
            let mut followed = written.clone();
            followed.extend([filler; 16]);
            let (read, used) = read_distribution(&followed, FseAlphabet::MatchLengths).unwrap();
            assert_eq!(read, alone);
            assert_eq!(used, alone_used);
        }
    }

    #[test]
    fn inverse_written_then_read_distributions_are_the_same_at_every_accuracy() {
        for accuracy_log in 5..=9_u8 {
            for run in [0, 1, 3, 4, 7] {
                let probabilities = with_zero_runs(accuracy_log, run, 53);
                let distribution =
                    NormalizedDistribution::from_probabilities(accuracy_log, &probabilities);
                let written = write_distribution(&distribution);
                let (read, _) = read_distribution(&written, FseAlphabet::MatchLengths).unwrap();
                assert_eq!(read, distribution, "accuracy {accuracy_log}, run {run}");
            }
        }
    }

    #[test]
    fn derived_a_description_may_end_on_the_alphabets_largest_symbol() {
        // 32 offset codes, the last one present: 32 symbols, one more than the largest
        // code, which the raised bound after a nonzero probability accepts.
        let mut probabilities = vec![1_i16; 31];
        probabilities.push(1);
        let distribution = NormalizedDistribution::from_probabilities(5, &probabilities);
        let written = write_distribution(&distribution);
        let (read, _) = read_distribution(&written, FseAlphabet::Offsets).unwrap();
        assert_eq!(read.probabilities().len(), 32);
        assert_eq!(read.probabilities()[31], 1);
    }
}
