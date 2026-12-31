// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Huffman coding of the literals (RFC 8878, 4.2): the tree
//! description (weights, direct or FSE-compressed), the decoding table, and the decoding
//! of one stream.

#[cfg(test)]
use alloc::boxed::Box;
use alloc::vec::Vec;
use core::fmt;

use crate::bits::{BITS_AVAILABLE_AFTER_REFILL, BackwardBitReader, BitstreamError};
use crate::early_bits::{BITS_AFTER_EARLY_REFILL, EarlyBitReader, PaddedStream};
use crate::fse::{
    FseAlphabet, FseDecodeEntry, FseError, NormalizedDistribution, read_distribution_into,
    visit_state_entries,
};
use crate::shared::Arc;

/// "This specification limits maximum code length to 11 bits" (RFC 8878, 4.2.1).
pub(crate) const LARGEST_CODE_BITS_IN_FRAME: u8 = 11;
/// Dictionaries made by zstd v0.7's trainer have 12-bit codes, still accepted in a
/// dictionary (`zstd@5a241e6 doc/decompressor_permissive.md`, "Huffman codes of 12 bits").
pub(crate) const LARGEST_CODE_BITS_IN_DICTIONARY: u8 = 12;

/// At most 255 weights are written: the 256th (last) symbol's weight is deduced.
const LARGEST_WRITTEN_WEIGHT_COUNT: usize = 255;
/// A header byte from 128 up announces `header - 127` directly written weights.
const DIRECT_WEIGHTS_HEADER_START: u8 = 128;
const DIRECT_WEIGHTS_COUNT_OFFSET: u8 = 127;
const WEIGHT_NIBBLE_BITS: u32 = 4;
const WEIGHT_NIBBLE_MASK: u8 = 0x0F;
/// Symbols decoded between two refills of the reader when codes may have 12 bits (a
/// dictionary's tree): as many as the bits available after a refill hold, that is 4.
const SYMBOLS_PER_REFILL_OF_DICTIONARY_CODES: usize =
    (BITS_AVAILABLE_AFTER_REFILL / LARGEST_CODE_BITS_IN_DICTIONARY as u32) as usize;
/// The same for a frame's codes, at most 11 bits: 5.
const SYMBOLS_PER_REFILL_OF_FRAME_CODES: usize =
    (BITS_AVAILABLE_AFTER_REFILL / LARGEST_CODE_BITS_IN_FRAME as u32) as usize;
/// The rows of every decoding table: enough for the longest codes, 12 bits. A frame's
/// tree uses the first `1 << 11` fixed-width rows and leaves the others empty.
pub(crate) const TABLE_ROWS: usize = 1 << LARGEST_CODE_BITS_IN_DICTIONARY;
/// Masks a peeked index into the rows. A peek of `code_bits` bits is already below
/// `1 << code_bits`: the mask only shows the compiler that every lookup is in bounds,
/// so that no lookup carries a check (bounds proven once, by the table's type).
pub(crate) const ROW_INDEX_MASK: usize = TABLE_ROWS - 1;
/// Where the symbol sits in a fixed-width row; the code's bit count takes the low bits.
const SYMBOL_SHIFT_IN_ROW: u32 = 8;
/// The peek widths of the fixed-width rows, as constants of the decoding loops.
const FRAME_PEEK_BITS: u32 = LARGEST_CODE_BITS_IN_FRAME as u32;
const DICTIONARY_PEEK_BITS: u32 = LARGEST_CODE_BITS_IN_DICTIONARY as u32;
/// In the place of a constant width, for the loops over narrow rows: the table says it.
const PEEK_OF_THE_TABLE: u32 = 0;
/// Codes so short that seven fit between two refills.
const SHORT_CODE_BITS: u8 = 8;
const SYMBOLS_PER_REFILL_OF_SHORT_CODES: usize =
    (BITS_AVAILABLE_AFTER_REFILL / SHORT_CODE_BITS as u32) as usize;
/// A tree read for at most this many literals has the rows of its depth, no more: to write 2,048 of
/// them took longer than to decode the literals of a short message. For more literals, a width the loops
/// know when they are compiled is worth it.
pub(crate) const MOST_LITERALS_OF_NARROW_ROWS: usize = 4_096;
/// Sections of fewer literals take less time in the usual decoder than in the lanes that share a stream.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
pub(crate) const FEWEST_LITERALS_FOR_LANES: usize = 8_192;
/// Weights 0 to 12: the ranks of the rank-ordered table building.
pub(crate) const WEIGHT_RANKS: usize = LARGEST_CODE_BITS_IN_DICTIONARY as usize + 1;

/// Where a tree description comes from, which sets its longest code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TreeSource {
    /// A `Compressed_Literals_Block` of a frame: codes of at most 11 bits.
    Frame,
    /// The entropy tables of a formatted dictionary: codes of at most 12 bits.
    Dictionary,
}

impl TreeSource {
    fn largest_code_bits(self) -> u8 {
        match self {
            TreeSource::Frame => LARGEST_CODE_BITS_IN_FRAME,
            TreeSource::Dictionary => LARGEST_CODE_BITS_IN_DICTIONARY,
        }
    }

    fn weights_alphabet(self) -> FseAlphabet {
        match self {
            TreeSource::Frame => FseAlphabet::HuffmanWeights,
            TreeSource::Dictionary => FseAlphabet::DictionaryHuffmanWeights,
        }
    }
}

/// Why a tree description or a Huffman-coded stream is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HuffmanError {
    /// The description is longer than its input.
    TruncatedDescription {
        /// Bytes the description needs.
        needed_bytes: usize,
        /// Bytes available.
        available_bytes: usize,
    },
    /// The FSE table of the compressed weights is refused.
    WeightsTable(FseError),
    /// The stream of the compressed weights is refused.
    WeightsStream(BitstreamError),
    /// One of the two initial states of the compressed weights is missing or truncated.
    TruncatedInitialStates,
    /// More than 255 weights would be decoded.
    TooManyWeights,
    /// A directly written weight is above the longest code.
    WeightTooLarge {
        /// The symbol.
        symbol: usize,
        /// Its weight.
        weight: u8,
    },
    /// Every written weight is zero.
    AllWeightsZero,
    /// The codes would be longer than allowed.
    CodeTooLong {
        /// The tree depth the weights imply.
        code_bits: u8,
        /// The longest code allowed here.
        largest: u8,
    },
    /// The last weight cannot complete the sum to a power of two.
    IncompleteTree,
    /// No symbol has weight 1, so the tree depth is wrong (RFC 8878, 4.2.1.1).
    MissingWeightOne,
    /// A Huffman-coded stream cannot be read (empty, or its last byte is zero).
    Stream(BitstreamError),
    /// A stream is not consumed exactly by its symbols (RFC 8878, 4.2.2).
    StreamNotExactlyConsumed,
}

impl fmt::Display for HuffmanError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HuffmanError::TruncatedDescription {
                needed_bytes,
                available_bytes,
            } => write!(
                formatter,
                "Huffman tree description needs {needed_bytes} bytes, {available_bytes} available"
            ),
            HuffmanError::WeightsTable(error) => write!(formatter, "Huffman weights: {error}"),
            HuffmanError::WeightsStream(error) => {
                write!(formatter, "Huffman weights stream: {error}")
            }
            HuffmanError::TruncatedInitialStates => {
                write!(formatter, "Huffman weights: initial states truncated")
            }
            HuffmanError::TooManyWeights => write!(formatter, "more than 255 Huffman weights"),
            HuffmanError::WeightTooLarge { symbol, weight } => {
                write!(
                    formatter,
                    "Huffman weight {weight} of symbol {symbol} too large"
                )
            }
            HuffmanError::AllWeightsZero => write!(formatter, "all Huffman weights are zero"),
            HuffmanError::CodeTooLong { code_bits, largest } => {
                write!(
                    formatter,
                    "Huffman codes of {code_bits} bits, above {largest}"
                )
            }
            HuffmanError::IncompleteTree => {
                write!(
                    formatter,
                    "Huffman weights do not complete to a power of two"
                )
            }
            HuffmanError::MissingWeightOne => write!(formatter, "no Huffman weight of 1"),
            HuffmanError::Stream(error) => write!(formatter, "Huffman stream: {error}"),
            HuffmanError::StreamNotExactlyConsumed => {
                write!(formatter, "Huffman stream not consumed exactly")
            }
        }
    }
}

impl core::error::Error for HuffmanError {}

/// One row of a decoding table: the symbol whose code prefixes the index, and the
/// length of that code.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct HuffmanDecodeEntry {
    /// The literal byte.
    pub symbol: u8,
    /// Bits its code uses.
    pub bit_count: u8,
}

/// A decoding table indexed by the next `code_bits` bits of a stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HuffmanDecodeTable {
    code_bits: u8,
    /// How many bits index the rows: 11 or 12 ([`fixed_peek_bits`]), or `code_bits` for a tree read for
    /// few literals.
    peek_bits: u8,
    /// The rows indexed by a peek of `code_bits`: the C library the tests check the fixed-width
    /// rows against, built in test builds only.
    #[cfg(test)]
    entries: Box<[HuffmanDecodeEntry; TABLE_ROWS]>,
    /// The rows the decoding loops read: indexed by a peek of a fixed width (11 bits for a
    /// frame's trees, 12 for a dictionary's) whatever the tree's depth, each the symbol above
    /// its code's bit count ([`SYMBOL_SHIFT_IN_ROW`]). The C library widens its tables the same
    /// way so that its fast loop peeks with a constant shift (`zstd@5a241e6
    /// lib/decompress/huf_decompress.c`, `HUF_DECODER_FAST_TABLELOG`): the index needs no mask,
    /// and the count feeds the next shift without extraction.
    ///
    /// Shared: a frame starts from the rows of its dictionary without copying them.
    fixed_width_rows: Arc<[u16; TABLE_ROWS]>,
    /// Rows of one or two symbols, for a tree that serves many frames.
    pairs: Option<Arc<PairRows>>,
    /// The bits of each symbol's code, for the lanes that share a stream. `None` for a tree of few
    /// literals, whose sections are not for them: the list took a sixth of the time of a message of a
    /// kilobyte. Shared, as the rows are.
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    symbol_code_bits: Option<Arc<[u8; LARGEST_SYMBOL_COUNT]>>,
}

/// Fewer literals in a segment take less time in the usual decoder.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
const FEWEST_SHARED_SEGMENT_BYTES: usize = 200;

#[cfg(all(target_arch = "x86_64", feature = "std"))]
impl HuffmanDecodeTable {
    /// Decodes the four streams that `bounds` cut in `section`, two lanes to a stream, where the processor
    /// has the instructions for it ([`crate::shared_streams`]). `None` for a section to leave to the usual
    /// decoder.
    pub(crate) fn decode_shared(
        &self,
        section: &[u8],
        bounds: [usize; FOUR_STREAMS + 1],
        literals: &mut [u8],
        segment_bytes: usize,
    ) -> Option<()> {
        let code_lengths = self.symbol_code_bits.as_ref()?;
        let has_the_rows = u32::from(self.peek_bits) == crate::shared_streams::PEEK_BITS;
        if !has_the_rows || segment_bytes < FEWEST_SHARED_SEGMENT_BYTES {
            return None;
        }
        let vectors = crate::processor::vectors()?;
        let streams = crate::shared_streams::SharedStreams {
            rows: &self.fixed_width_rows,
            code_lengths,
            section,
            bounds,
        };
        streams.decode(vectors.decode_lanes, literals, segment_bytes)
    }
}

impl HuffmanDecodeTable {
    /// This table with rows of pairs beside its own: for one that serves many frames, which spares each
    /// a third of the time of its literals.
    pub(crate) fn with_pairs(self) -> HuffmanDecodeTable {
        HuffmanDecodeTable {
            pairs: PairRows::of_table(&self).map(Arc::new),
            ..self
        }
    }

    /// Whether this table is a clone of `other`, neither read since.
    pub(crate) fn has_the_rows_of(&self, other: &HuffmanDecodeTable) -> bool {
        Arc::ptr_eq(&self.fixed_width_rows, &other.fixed_width_rows)
    }

    /// Whether another table has the same rows, a dictionary's or a clone.
    pub(crate) fn is_shared(&self) -> bool {
        Arc::strong_count(&self.fixed_width_rows) > 1
    }

    /// The tree depth (`Max_Number_of_Bits`).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn code_bits(&self) -> u8 {
        self.code_bits
    }

    /// The row of a peek of `code_bits` (masked into the rows, see [`ROW_INDEX_MASK`]): the
    /// reference the tests check the fixed-width rows against.
    #[cfg(test)]
    pub(crate) fn entry(&self, peeked: usize) -> HuffmanDecodeEntry {
        self.entries
            .get(peeked & ROW_INDEX_MASK)
            .copied()
            .unwrap_or_default()
    }

    /// The table of written weights (the last symbol's weight is deduced), as a tree
    /// description gives them.
    ///
    /// # Errors
    ///
    /// The [`HuffmanError`] of invalid weights.
    #[cfg(test)]
    pub(crate) fn from_written_weights(
        written_weights: &[u8],
        source: TreeSource,
    ) -> Result<HuffmanDecodeTable, HuffmanError> {
        if written_weights.len() > LARGEST_WRITTEN_WEIGHT_COUNT {
            return Err(HuffmanError::TooManyWeights);
        }
        let weights = complete_weights(written_weights.to_vec(), source.largest_code_bits())?;
        Ok(build_decode_table(&weights.weights, weights.code_bits))
    }
}

/// Reads a tree description at the start of `bytes` into `table`, rebuilt in the storage
/// it has (made if there is none); returns the bytes the description used. A refused
/// description leaves `table` as it was.
///
/// # Errors
///
/// Any [`HuffmanError`] of a description.
#[cfg(test)]
pub(crate) fn read_tree_into(
    bytes: &[u8],
    source: TreeSource,
    table: &mut Option<HuffmanDecodeTable>,
) -> Result<usize, HuffmanError> {
    let (written_weights, description_bytes) = read_written_weights(bytes, source)?;
    let weights = complete_weights(written_weights, source.largest_code_bits())?;
    let peek_bits = fixed_peek_bits(weights.code_bits);
    replace_rows(table, &weights, peek_bits);
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    keep_code_bits(table.as_mut(), &weights);
    Ok(description_bytes)
}

/// As [`read_tree_into`], a frame's tree that is to decode `literal_count` literals first: few of them
/// get narrow rows ([`MOST_LITERALS_OF_NARROW_ROWS`]).
///
/// # Errors
///
/// Any [`HuffmanError`] of a description.
pub(crate) fn read_tree_for_literals(
    bytes: &[u8],
    literal_count: usize,
    table: &mut Option<HuffmanDecodeTable>,
) -> Result<usize, HuffmanError> {
    let (written_weights, description_bytes) = read_written_weights(bytes, TreeSource::Frame)?;
    let weights = complete_weights(written_weights, TreeSource::Frame.largest_code_bits())?;
    let peek_bits = if literal_count <= MOST_LITERALS_OF_NARROW_ROWS {
        weights.code_bits
    } else {
        fixed_peek_bits(weights.code_bits)
    };
    replace_rows(table, &weights, peek_bits);
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    if literal_count > MOST_LITERALS_OF_NARROW_ROWS {
        keep_code_bits(table.as_mut(), &weights);
    }
    Ok(description_bytes)
}

/// Has a tree ready for the lanes that share a stream.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
fn keep_code_bits(table: Option<&mut HuffmanDecodeTable>, weights: &CompletedWeights) {
    if let Some(table) = table {
        table.symbol_code_bits = Some(Arc::new(weights.symbol_code_bits()));
    }
}

/// Makes `table` the table of `weights`, in the storage it has.
fn replace_rows(table: &mut Option<HuffmanDecodeTable>, weights: &CompletedWeights, peek_bits: u8) {
    match table {
        Some(existing) => existing.rebuild_of_width(weights, peek_bits),
        None => *table = Some(build_table_of_width(weights, peek_bits)),
    }
}

/// Reads a tree description at the start of `bytes`; returns the table and the bytes the
/// description used.
///
/// # Errors
///
/// Any [`HuffmanError`] of a description.
pub(crate) fn read_tree(
    bytes: &[u8],
    source: TreeSource,
) -> Result<(HuffmanDecodeTable, usize), HuffmanError> {
    let (written_weights, description_bytes) = read_written_weights(bytes, source)?;
    let weights = complete_weights(written_weights, source.largest_code_bits())?;
    let table = build_decode_table(&weights.weights, weights.code_bits);
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    let table = HuffmanDecodeTable {
        symbol_code_bits: Some(Arc::new(weights.symbol_code_bits())),
        ..table
    };
    Ok((table, description_bytes))
}

fn read_written_weights(
    bytes: &[u8],
    source: TreeSource,
) -> Result<(Vec<u8>, usize), HuffmanError> {
    let Some((&header_byte, after_header)) = bytes.split_first() else {
        return Err(HuffmanError::TruncatedDescription {
            needed_bytes: 1,
            available_bytes: 0,
        });
    };
    if header_byte >= DIRECT_WEIGHTS_HEADER_START {
        let weight_count = usize::from(header_byte - DIRECT_WEIGHTS_COUNT_OFFSET);
        let weights = read_direct_weights(after_header, weight_count)?;
        let used_bytes = 1 + weight_count.div_ceil(2);
        return Ok((weights, used_bytes));
    }
    let compressed_size = usize::from(header_byte);
    let Some(compressed_weights) = after_header.get(..compressed_size) else {
        return Err(HuffmanError::TruncatedDescription {
            needed_bytes: 1 + compressed_size,
            available_bytes: bytes.len(),
        });
    };
    let weights = decode_compressed_weights(compressed_weights, source.weights_alphabet())?;
    Ok((weights, 1 + compressed_size))
}

/// Weights written 4 bits each, the first in the high half of each byte.
fn read_direct_weights(bytes: &[u8], weight_count: usize) -> Result<Vec<u8>, HuffmanError> {
    let byte_count = weight_count.div_ceil(2);
    let Some(weight_bytes) = bytes.get(..byte_count) else {
        return Err(HuffmanError::TruncatedDescription {
            needed_bytes: 1 + byte_count,
            available_bytes: 1 + bytes.len(),
        });
    };
    let mut weights = Vec::with_capacity(weight_count + 1);
    for byte in weight_bytes {
        weights.push(byte >> WEIGHT_NIBBLE_BITS);
        weights.push(byte & WEIGHT_NIBBLE_MASK);
    }
    weights.truncate(weight_count);
    Ok(weights)
}

/// The states of a weights table: its accuracy is at most 6 (RFC 8878, 4.2.1.2;
/// `read_distribution` refuses more), so its rows fit on the stack.
const WEIGHT_TABLE_STATES: usize = 1 << 6;
const WEIGHT_STATE_MASK: usize = WEIGHT_TABLE_STATES - 1;

/// Two interleaved FSE states over one table; decoding stops when an update would read
/// past the start of the stream, after emitting the other state's symbol (RFC 8878,
/// 4.2.1.2).
///
/// The table's rows are built once into an array on the stack: a table built on the heap, its
/// distribution copied and its rows reached through a lazy cell at every weight, cost more than
/// reading the weights of a tree.
fn decode_compressed_weights(bytes: &[u8], alphabet: FseAlphabet) -> Result<Vec<u8>, HuffmanError> {
    // Read in place (returned through a `Result`, the distribution was moved, 520 bytes, on its
    // way here).
    let mut distribution = NormalizedDistribution::empty();
    let description_bytes = read_distribution_into(bytes, alphabet, &mut distribution)
        .map_err(HuffmanError::WeightsTable)?;
    let mut rows = [FseDecodeEntry::default(); WEIGHT_TABLE_STATES];
    visit_state_entries(&distribution, |state, entry| {
        if let Some(row) = rows.get_mut(state) {
            *row = entry;
        }
    });
    let stream = bytes.get(description_bytes..).unwrap_or_default();
    let mut reader = BackwardBitReader::new(stream).map_err(HuffmanError::WeightsStream)?;
    let accuracy_log = u32::from(distribution.accuracy_log());
    let mut states = [0_usize; 2];
    for state in &mut states {
        *state = usize::try_from(reader.read_bits(accuracy_log)).unwrap_or(usize::MAX);
    }
    reader.refill();
    if reader.is_overrun() {
        return Err(HuffmanError::TruncatedInitialStates);
    }
    run_weight_states(&rows, &mut reader, states)
}

/// Weights two states give between two refills: a row takes at most 6 bits.
const WEIGHTS_PER_REFILL: usize = 8;
// Fewer bits than a refill leaves, checked when compiling.
const _: () = assert!(
    WEIGHTS_PER_REFILL * WEIGHT_TABLE_STATES.ilog2() as usize
        <= BITS_AVAILABLE_AFTER_REFILL as usize
);

fn run_weight_states(
    rows: &[FseDecodeEntry; WEIGHT_TABLE_STATES],
    reader: &mut BackwardBitReader<'_>,
    mut states: [usize; 2],
) -> Result<Vec<u8>, HuffmanError> {
    let mut weights = Vec::with_capacity(LARGEST_WRITTEN_WEIGHT_COUNT + 1);
    // As long as a refill leaves bytes below the container, it leaves a group's bits in it: no read
    // passes the first one.
    while !reader.holds_the_first_bit()
        && weights.len() + WEIGHTS_PER_REFILL + 2 <= LARGEST_WRITTEN_WEIGHT_COUNT
    {
        let mut group = [0_u8; WEIGHTS_PER_REFILL];
        let (pairs, _) = group.as_chunks_mut::<2>();
        for pair in pairs {
            for (slot, state) in pair.iter_mut().zip(&mut states) {
                *slot = next_weight(rows, reader, state);
            }
        }
        weights.extend_from_slice(&group);
        reader.refill();
    }
    let mut current = 0_usize;
    loop {
        // Room for this symbol and for the final one of the other state.
        if weights.len() + 2 > LARGEST_WRITTEN_WEIGHT_COUNT {
            return Err(HuffmanError::TooManyWeights);
        }
        let other = 1 - current;
        if let Some(state) = states.get_mut(current) {
            weights.push(next_weight(rows, reader, state));
        }
        if !reader.holds_the_first_bit() {
            reader.refill();
        }
        if reader.is_overrun() {
            let final_entry = weight_entry(rows, states.get(other).copied().unwrap_or_default());
            weights.push(final_entry.symbol);
            return Ok(weights);
        }
        current = other;
    }
}

/// The weight of `state`, which moves to the next one.
#[inline]
fn next_weight(
    rows: &[FseDecodeEntry; WEIGHT_TABLE_STATES],
    reader: &mut BackwardBitReader<'_>,
    state: &mut usize,
) -> u8 {
    let entry = weight_entry(rows, *state);
    let next_bits = reader.read_bits(u32::from(entry.bit_count));
    *state = usize::from(entry.baseline) + usize::try_from(next_bits).unwrap_or(0);
    entry.symbol
}

/// The row of a state. States are read on `accuracy_log` bits or built from the
/// table's own baselines, so they are below its size, at most 64; the mask makes that
/// visible.
fn weight_entry(rows: &[FseDecodeEntry; WEIGHT_TABLE_STATES], state: usize) -> FseDecodeEntry {
    rows.get(state & WEIGHT_STATE_MASK)
        .copied()
        .unwrap_or_default()
}

/// All 256 weights and the tree depth.
struct CompletedWeights {
    weights: Vec<u8>,
    code_bits: u8,
}

#[cfg(all(target_arch = "x86_64", feature = "std"))]
impl CompletedWeights {
    /// The bits of each symbol's code, 0 for a symbol without one.
    fn symbol_code_bits(&self) -> [u8; LARGEST_SYMBOL_COUNT] {
        let mut code_bits = [0; LARGEST_SYMBOL_COUNT];
        for (bit_count, weight) in code_bits.iter_mut().zip(&self.weights) {
            // Without a branch: which symbols have a code is nothing a processor guesses.
            let has_a_code = u8::from(*weight > 0);
            *bit_count = (self.code_bits + 1).wrapping_sub(*weight) * has_a_code;
        }
        code_bits
    }
}

/// Every weight, 0 to 12, is within these bits.
const WEIGHT_MASK: u8 = 0b1111;

/// Checks the written weights and deduces the last one (RFC 8878, 4.2.1).
fn complete_weights(
    mut weights: Vec<u8>,
    largest_code_bits: u8,
) -> Result<CompletedWeights, HuffmanError> {
    // Whole passes, which the compiler makes of vectors: a test of each weight was a branch no processor
    // guesses.
    let largest = weights
        .iter()
        .fold(0, |largest, weight| largest.max(*weight));
    if largest > largest_code_bits {
        let is_too_large = |weight: &u8| *weight > largest_code_bits;
        let symbol = weights.iter().position(is_too_large).unwrap_or_default();
        return Err(HuffmanError::WeightTooLarge {
            symbol,
            weight: weights.get(symbol).copied().unwrap_or_default(),
        });
    }
    let share_of = |weight: &u8| (1_u32 << (weight & WEIGHT_MASK)) >> 1;
    let weight_total: u32 = weights.iter().map(share_of).sum();
    if weight_total == 0 {
        return Err(HuffmanError::AllWeightsZero);
    }
    let code_bits_u32 = u32::BITS - weight_total.leading_zeros();
    let code_bits = u8::try_from(code_bits_u32).unwrap_or(u8::MAX);
    if code_bits > largest_code_bits {
        return Err(HuffmanError::CodeTooLong {
            code_bits,
            largest: largest_code_bits,
        });
    }
    let rest = (1_u32 << code_bits_u32) - weight_total;
    if !rest.is_power_of_two() {
        return Err(HuffmanError::IncompleteTree);
    }
    let last_weight = u8::try_from(rest.trailing_zeros() + 1).unwrap_or(u8::MAX);
    weights.push(last_weight);
    let weight_one_count: u16 = weights.iter().map(|weight| u16::from(*weight == 1)).sum();
    if weight_one_count < 2 {
        return Err(HuffmanError::MissingWeightOne);
    }
    Ok(CompletedWeights { weights, code_bits })
}

/// Canonical codes: symbols by increasing weight, then natural order, each taking
/// `2^(weight-1)` consecutive rows (RFC 8878, 4.2.1.3).
///
/// Built by rank in one pass over the symbols: the rows of each weight start where the lighter
/// weights' rows end, so each symbol's rows are known when it is met, where the table was built
/// by a pass over all 256 symbols for each weight (the rank tables of Yann Collet's "Huffman
/// revisited" series, 2015, fastcompression.blogspot.com). `complete_weights` checked that the
/// weights fill exactly `1 << code_bits` rows.
fn build_decode_table(weights: &[u8], code_bits: u8) -> HuffmanDecodeTable {
    let weights = CompletedWeights {
        weights: weights.to_vec(),
        code_bits,
    };
    build_table_of_width(&weights, fixed_peek_bits(code_bits))
}

fn build_table_of_width(weights: &CompletedWeights, peek_bits: u8) -> HuffmanDecodeTable {
    let mut rows = [0_u16; TABLE_ROWS];
    fill_rows(&mut rows, weights, peek_bits);
    HuffmanDecodeTable {
        code_bits: weights.code_bits,
        peek_bits,
        #[cfg(test)]
        entries: depth_rows(&weights.weights, weights.code_bits),
        fixed_width_rows: Arc::new(rows),
        pairs: None,
        #[cfg(all(target_arch = "x86_64", feature = "std"))]
        symbol_code_bits: None,
    }
}

impl HuffmanDecodeTable {
    /// Rebuilds this table for `weights` in the storage it has (each tree allocated and
    /// zero-filled two arrays of rows). Rows past the new width that a wider previous tree used
    /// are emptied, as a fresh table's are.
    #[cfg(test)]
    fn rebuild(&mut self, weights: &[u8], code_bits: u8) {
        let weights = CompletedWeights {
            weights: weights.to_vec(),
            code_bits,
        };
        self.rebuild_of_width(&weights, fixed_peek_bits(code_bits));
    }

    fn rebuild_of_width(&mut self, weights: &CompletedWeights, peek_bits: u8) {
        let previous_rows = 1_usize << self.peek_bits;
        let Some(rows) = Arc::get_mut(&mut self.fixed_width_rows) else {
            // Those of a dictionary, or of a clone: they stay as they are.
            *self = build_table_of_width(weights, peek_bits);
            return;
        };
        let used_rows = fill_rows(rows, weights, peek_bits);
        if let Some(stale_rows) = rows.get_mut(used_rows..previous_rows) {
            stale_rows.fill(0);
        }
        self.code_bits = weights.code_bits;
        self.peek_bits = peek_bits;
        self.pairs = None;
        #[cfg(all(target_arch = "x86_64", feature = "std"))]
        {
            self.symbol_code_bits = None;
        }
        #[cfg(test)]
        {
            self.entries = depth_rows(&weights.weights, weights.code_bits);
        }
    }
}

/// The width of the fixed peek of a tree of `code_bits`: 11 bits for a frame's trees, 12
/// for a dictionary's deepest ones.
fn fixed_peek_bits(code_bits: u8) -> u8 {
    code_bits.max(LARGEST_CODE_BITS_IN_FRAME)
}

/// The first row of each weight's symbols, by rank: the lightest weight's (longest codes)
/// first, each symbol of weight `w` taking `2^(w-1)` rows, times `2^widening`. The rows at the
/// tree's depth of the tests are built with it.
#[cfg(test)]
fn first_rows_by_weight(weights: &[u8], widening: u32) -> [usize; WEIGHT_RANKS] {
    let mut symbols_of_weight = [0_usize; WEIGHT_RANKS];
    for weight in weights {
        if let Some(count) = symbols_of_weight.get_mut(usize::from(*weight)) {
            *count += 1;
        }
    }
    let mut first_row_of_weight = [0_usize; WEIGHT_RANKS];
    let mut next_row = 0_usize;
    let ranks = first_row_of_weight
        .iter_mut()
        .zip(symbols_of_weight)
        .enumerate();
    for (weight, (first_row, symbol_count)) in ranks.skip(1) {
        *first_row = next_row;
        next_row += symbol_count << (weight - 1 + usize::try_from(widening).unwrap_or(0));
    }
    first_row_of_weight
}

/// Fills the fixed-width rows of a tree straight from its weights, by rank: each symbol
/// above its code's bit count; returns how many rows the width uses (every one of them is
/// written, the weights of a complete tree covering the width exactly).
///
/// Weight by weight: the symbols sorted by weight first, so that all the symbols of a weight
/// take spans of the same length, written by fixed-size stores; a fill of each symbol's span,
/// whose length the loop learnt symbol by symbol, cost five times the C library's table
/// building on the trees of Silesia at level 3 (`HUF_readDTableX1_wksp`, which writes its spans
/// of 4 entries and more as 64-bit words, `zstd@5a241e6 lib/decompress/huf_decompress.c`).
fn fill_rows(rows: &mut [u16; TABLE_ROWS], weights: &CompletedWeights, peek_bits: u8) -> usize {
    let code_bits = weights.code_bits;
    let sorted = SymbolsByWeight::sort(&weights.weights);
    let widening = u32::from(peek_bits - code_bits.min(peek_bits));
    let mut next_row = 0_usize;
    for (weight, symbols) in sorted.by_weight() {
        if symbols.is_empty() {
            continue;
        }
        // A weight of a complete tree is at most its depth (`complete_weights`).
        let Some(bit_count) = (code_bits + 1).checked_sub(weight) else {
            break;
        };
        let span = 1_usize << (u32::from(weight) - 1 + widening);
        let region_end = next_row + symbols.len() * span;
        let Some(region) = rows.get_mut(next_row..region_end) else {
            break;
        };
        fill_weight_region(region, span, symbols, bit_count);
        next_row = region_end;
    }
    1_usize << peek_bits
}

#[cfg(test)]
fn fill_fixed_width_rows(rows: &mut [u16; TABLE_ROWS], weights: &[u8], code_bits: u8) -> usize {
    let weights = CompletedWeights {
        weights: weights.to_vec(),
        code_bits,
    };
    fill_rows(rows, &weights, fixed_peek_bits(code_bits))
}

/// A literal symbol is a byte: at most 256 symbols, the last one's weight deduced.
pub(crate) const LARGEST_SYMBOL_COUNT: usize = LARGEST_WRITTEN_WEIGHT_COUNT + 1;

/// The symbols of a tree with a nonzero weight, sorted by weight, each weight's in
/// increasing order (a counting sort): the order of their rows.
struct SymbolsByWeight {
    symbols: [u8; LARGEST_SYMBOL_COUNT],
    /// Where each weight's symbols start in `symbols`, then where the last ones end.
    first_of_weight: [usize; WEIGHT_RANKS + 1],
}

/// Which of 64 symbols have each bit of their weight: bit `s` of plane `b` is bit `b` of the weight of `s`.
#[derive(Clone, Copy, Default)]
struct WeightPlanes([u64; WEIGHT_MASK.count_ones() as usize]);

/// Words of 64 symbols.
const SYMBOL_WORDS: usize = LARGEST_SYMBOL_COUNT / u64::BITS as usize;

impl WeightPlanes {
    /// The planes of the first 64 symbols, then of the next ones.
    fn of_weights(weights: &[u8]) -> [WeightPlanes; SYMBOL_WORDS] {
        /// The lowest bit of each byte.
        const LOW_BITS: u64 = 0x0101_0101_0101_0101;
        /// Brings the lowest bit of byte `i` to bit `56 + i`, each by a shift of its own.
        const GATHER: u64 = 0x0102_0408_1020_4080;
        let mut every_weight = [0_u8; LARGEST_SYMBOL_COUNT];
        for (place, weight) in every_weight.iter_mut().zip(weights) {
            *place = (*weight).min(WEIGHT_MASK);
        }
        let mut every_plane = [WeightPlanes::default(); SYMBOL_WORDS];
        let (groups, _) = every_weight.as_chunks::<8>();
        let (words, _) = groups.as_chunks::<8>();
        for (planes_of_word, word) in every_plane.iter_mut().zip(words) {
            // Kept in registers: in memory, each group's bits would wait for those of the one before.
            let mut planes = [0_u64; WEIGHT_MASK.count_ones() as usize];
            for group in word.iter().rev() {
                let group_weights = u64::from_le_bytes(*group);
                for (bit, plane) in planes.iter_mut().enumerate() {
                    let gathered = ((group_weights >> bit) & LOW_BITS).wrapping_mul(GATHER) >> 56;
                    *plane = (*plane << u8::BITS) | gathered;
                }
            }
            *planes_of_word = WeightPlanes(planes);
        }
        every_plane
    }

    /// The symbols of `weight`, a bit each.
    fn symbols_of(self, weight: u8) -> u64 {
        let mut symbols = u64::MAX;
        for (bit, plane) in self.0.iter().enumerate() {
            let has_the_bit = (weight >> bit) & 1 == 1;
            // All the bits where the weight lacks this one: a symbol has to lack it too.
            let lacking = if has_the_bit { 0 } else { u64::MAX };
            symbols &= plane ^ lacking;
        }
        symbols
    }
}

impl SymbolsByWeight {
    /// Weight by weight, the symbols found by what their weights have in common: sorted symbol by symbol,
    /// each waited for the count of its weight, and those without one were a branch no processor guesses.
    fn sort(weights: &[u8]) -> SymbolsByWeight {
        let planes = WeightPlanes::of_weights(weights);
        let used_words = weights.len().div_ceil(u64::BITS as usize);
        let mut symbols = [0_u8; LARGEST_SYMBOL_COUNT];
        let mut first_of_weight = [0_usize; WEIGHT_RANKS + 1];
        let mut count = 0_usize;
        for (weight, end) in (1..).zip(first_of_weight.iter_mut().skip(2)) {
            let first_symbols = (0_u8..).step_by(64);
            for (planes_of_word, first_symbol) in planes.iter().zip(first_symbols).take(used_words)
            {
                let mut left = planes_of_word.symbols_of(weight);
                while left != 0 {
                    let symbol = u8::try_from(left.trailing_zeros()).unwrap_or(0);
                    if let Some(slot) = symbols.get_mut(count) {
                        *slot = first_symbol | symbol;
                    }
                    count += 1;
                    left &= left - 1;
                }
            }
            *end = count;
        }
        SymbolsByWeight {
            symbols,
            first_of_weight,
        }
    }

    /// Each nonzero weight, lightest first, with its symbols.
    fn by_weight(&self) -> impl Iterator<Item = (u8, &[u8])> {
        let starts = self.first_of_weight.iter().skip(1);
        let ends = self.first_of_weight.iter().skip(2);
        let weights = 1..=LARGEST_CODE_BITS_IN_DICTIONARY;
        weights.zip(starts.zip(ends)).map(|(weight, (start, end))| {
            (weight, self.symbols.get(*start..*end).unwrap_or_default())
        })
    }
}

/// Writes the rows of a weight's symbols: `span` rows each, one after the other, the
/// symbol above `bit_count`. Spans of 1, 2 and 4 rows are written as one store each,
/// longer ones by stores of 8 rows (spans are powers of two).
fn fill_weight_region(region: &mut [u16], span: usize, symbols: &[u8], bit_count: u8) {
    match span {
        1 => fill_spans::<1>(region, symbols, bit_count),
        2 => fill_spans::<2>(region, symbols, bit_count),
        4 => fill_spans::<4>(region, symbols, bit_count),
        _ => fill_wide_spans(region, span, symbols, bit_count),
    }
}

/// A fixed-width row: the symbol above its code's bit count.
fn packed_row(symbol: u8, bit_count: u8) -> u16 {
    (u16::from(symbol) << SYMBOL_SHIFT_IN_ROW) | u16::from(bit_count)
}

fn fill_spans<const SPAN: usize>(region: &mut [u16], symbols: &[u8], bit_count: u8) {
    let (spans, _) = region.as_chunks_mut::<SPAN>();
    for (span_rows, symbol) in spans.iter_mut().zip(symbols) {
        *span_rows = [packed_row(*symbol, bit_count); SPAN];
    }
}

/// Rows written by one store in a long span.
const WIDE_STORE_ROWS: usize = 8;

fn fill_wide_spans(region: &mut [u16], span: usize, symbols: &[u8], bit_count: u8) {
    let (stores, _) = region.as_chunks_mut::<WIDE_STORE_ROWS>();
    let stores_per_span = (span / WIDE_STORE_ROWS).max(1);
    for (span_stores, symbol) in stores.chunks_exact_mut(stores_per_span).zip(symbols) {
        let row = packed_row(*symbol, bit_count);
        for store in span_stores {
            *store = [row; WIDE_STORE_ROWS];
        }
    }
}

/// The rows indexed by a peek of `code_bits`: the C library of the tests.
#[cfg(test)]
fn depth_rows(weights: &[u8], code_bits: u8) -> Box<[HuffmanDecodeEntry; TABLE_ROWS]> {
    let mut first_row_of_weight = first_rows_by_weight(weights, 0);
    let mut entries = Box::new([HuffmanDecodeEntry::default(); TABLE_ROWS]);
    for (symbol, weight) in weights.iter().enumerate() {
        if *weight == 0 {
            continue;
        }
        let Some(first_row) = first_row_of_weight.get_mut(usize::from(*weight)) else {
            continue;
        };
        let span = 1_usize << (weight - 1);
        let entry = HuffmanDecodeEntry {
            symbol: u8::try_from(symbol).unwrap_or(u8::MAX),
            bit_count: code_bits + 1 - weight,
        };
        if let Some(rows) = entries.get_mut(*first_row..*first_row + span) {
            rows.fill(entry);
        }
        *first_row += span;
    }
    entries
}

/// The heap a dictionary's tree takes: its rows of one symbol and its rows of two.
pub(crate) const LASTING_TREE_BYTES: usize = size_of::<[u16; TABLE_ROWS]>() + size_of::<PairRows>();

/// How many bits index the pairs: those of a frame's longest code.
const PAIR_PEEK_BITS: u32 = FRAME_PEEK_BITS;
const PAIR_ROW_COUNT: usize = 1 << PAIR_PEEK_BITS;
/// Lookups between two refills.
const PAIRS_PER_REFILL: usize = (BITS_AVAILABLE_AFTER_REFILL / PAIR_PEEK_BITS) as usize;

/// What the next 11 bits of a stream say: a symbol, and the next one where its whole code is there too.
/// In one stream each symbol waits for the length of the one before; here half of them do not.
///
/// A row is, from its lowest bits: the bits of its codes on 8 bits, the first symbol, the second one, and
/// whether there is a second one. (The double-symbol tables of the C library's decoder, `zstd@5a241e6
/// lib/decompress/huf_decompress.c`, `HUF_DEltX2`, answer the same question.)
#[derive(PartialEq, Eq)]
struct PairRows([u32; PAIR_ROW_COUNT]);

impl fmt::Debug for PairRows {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("PairRows").finish_non_exhaustive()
    }
}

impl PairRows {
    const FIRST_SYMBOL_SHIFT: u32 = 8;
    const SECOND_SYMBOL_SHIFT: u32 = 16;
    const HAS_TWO_SHIFT: u32 = 24;

    /// The pairs of `table`, if every one of its codes is within a peek.
    fn of_table(table: &HuffmanDecodeTable) -> Option<PairRows> {
        if u32::from(table.peek_bits) != PAIR_PEEK_BITS {
            return None;
        }
        let single = |peeked: usize| {
            let row = table.fixed_width_rows.get(peeked).copied().unwrap_or(0);
            let [bit_count, symbol] = row.to_le_bytes();
            (u32::from(bit_count), u32::from(symbol))
        };
        let rows = core::array::from_fn(|peeked| {
            let (first_bits, first_symbol) = single(peeked);
            let one = first_bits | (first_symbol << PairRows::FIRST_SYMBOL_SHIFT);
            // The bits after the first code, then zeros: they tell the second symbol if its code is all
            // among them.
            let after_first = (peeked << first_bits) & (PAIR_ROW_COUNT - 1);
            let (second_bits, second_symbol) = single(after_first);
            if first_bits + second_bits > PAIR_PEEK_BITS {
                return one;
            }
            (one + second_bits)
                | (second_symbol << PairRows::SECOND_SYMBOL_SHIFT)
                | (1 << PairRows::HAS_TWO_SHIFT)
        });
        Some(PairRows(rows))
    }

    /// Fills `output` but for its last symbol, or none; returns how many symbols it wrote.
    fn decode(&self, reader: &mut EarlyBitReader<'_>, output: &mut [u8]) -> usize {
        let mut written = 0_usize;
        let mut has_room = true;
        while has_room {
            let mut packed_counts = 0_u32;
            for _ in 0..PAIRS_PER_REFILL {
                let place = output.get_mut(written..);
                let Some(slot) = place.and_then(<[u8]>::first_chunk_mut::<2>) else {
                    has_room = false;
                    break;
                };
                let peeked = usize::try_from(reader.peek_nonzero_bits(PAIR_PEEK_BITS)).unwrap_or(0);
                let row = self.0.get(peeked).copied().unwrap_or(0);
                reader.skip_bits_of_packed_count(row);
                packed_counts = packed_counts.wrapping_add(row);
                let [_, first, second, has_two] = row.to_le_bytes();
                *slot = [first, second];
                written += 1 + usize::from(has_two);
            }
            reader.refill(packed_counts);
        }
        written
    }
}

/// Decodes one stream into `output`, which has exactly the number of symbols the stream
/// carries; the stream must be consumed exactly.
///
/// # Errors
///
/// [`HuffmanError::Stream`] or [`HuffmanError::StreamNotExactlyConsumed`].
pub(crate) fn decode_stream(
    table: &HuffmanDecodeTable,
    stream: &[u8],
    output: &mut [u8],
) -> Result<(), HuffmanError> {
    let padded = PaddedStream::new(stream);
    let mut reader = padded.reader().map_err(HuffmanError::Stream)?;
    let pair_count = table
        .pairs
        .as_deref()
        .map_or(0, |pairs| pairs.decode(&mut reader, output));
    let rest = output.get_mut(pair_count..).unwrap_or_default();
    decode_symbols_alone(table, &mut reader, rest);
    if !reader.is_exactly_consumed() {
        return Err(HuffmanError::StreamNotExactlyConsumed);
    }
    Ok(())
}

/// Fills `output` from one stream, symbol by symbol, refilling at the cadence the code
/// lengths allow.
fn decode_symbols_alone(
    table: &HuffmanDecodeTable,
    reader: &mut EarlyBitReader<'_>,
    output: &mut [u8],
) {
    const FRAME: usize = SYMBOLS_PER_REFILL_OF_FRAME_CODES;
    const DICTIONARY: usize = SYMBOLS_PER_REFILL_OF_DICTIONARY_CODES;
    const SHORT: usize = SYMBOLS_PER_REFILL_OF_SHORT_CODES;
    let peek_bits = table.peek_bits;
    if peek_bits <= SHORT_CODE_BITS {
        decode_groups_alone::<SHORT>(table, reader, output);
    } else if peek_bits <= LARGEST_CODE_BITS_IN_FRAME {
        decode_groups_alone::<FRAME>(table, reader, output);
    } else {
        decode_groups_alone::<DICTIONARY>(table, reader, output);
    }
}

/// Fills `output` with the next symbols of a stream read alone, refilling after each `GROUP`.
fn decode_groups_alone<const GROUP: usize>(
    table: &HuffmanDecodeTable,
    reader: &mut EarlyBitReader<'_>,
    output: &mut [u8],
) {
    let rows: &[u16; TABLE_ROWS] = &table.fixed_width_rows;
    let peek_bits = u32::from(table.peek_bits);
    let (groups, rest) = output.as_chunks_mut::<GROUP>();
    for group in groups {
        decode_group_alone(rows, peek_bits, reader, group);
    }
    decode_group_alone(rows, peek_bits, reader, rest);
}

/// The symbols between two refills.
#[expect(clippy::inline_always, reason = "part of the Huffman decoding loops")]
#[inline(always)]
fn decode_group_alone(
    rows: &[u16; TABLE_ROWS],
    peek_bits: u32,
    reader: &mut EarlyBitReader<'_>,
    group: &mut [u8],
) {
    let mut packed_counts = 0_u32;
    for slot in group {
        *slot = decode_symbol(rows, peek_bits, reader, &mut packed_counts);
    }
    reader.refill(packed_counts);
}

// Every group of one stream read alone, checked when compiling.
const _: () = {
    let most_bits = BITS_AFTER_EARLY_REFILL;
    let short = SYMBOLS_PER_REFILL_OF_SHORT_CODES * SHORT_CODE_BITS as usize;
    let of_a_frame = SYMBOLS_PER_REFILL_OF_FRAME_CODES * FRAME_PEEK_BITS as usize;
    let of_a_dictionary = SYMBOLS_PER_REFILL_OF_DICTIONARY_CODES * DICTIONARY_PEEK_BITS as usize;
    let of_pairs = PAIRS_PER_REFILL * PAIR_PEEK_BITS as usize;
    assert!(short <= most_bits && of_a_frame <= most_bits);
    assert!(of_a_dictionary <= most_bits && of_pairs <= most_bits);
};

impl HuffmanDecodeTable {
    /// `PEEK_BITS`, a constant for the loop that asks, or the table's own width where that is
    /// [`PEEK_OF_THE_TABLE`].
    #[inline]
    fn width_of_peek<const PEEK_BITS: u32>(&self) -> u32 {
        if PEEK_BITS == PEEK_OF_THE_TABLE {
            return u32::from(self.peek_bits);
        }
        PEEK_BITS
    }

    /// Whether codes are at most 11 bits, so that five fit between two refills.
    #[cfg(test)]
    fn has_frame_code_lengths(&self) -> bool {
        self.code_bits <= LARGEST_CODE_BITS_IN_FRAME
    }

    /// Each byte's code length in bits, 0 for a byte without a code, read from the rows: what
    /// an encoder repeating this table needs (a dictionary's literals table,
    /// `dictionary_encode`).
    pub(crate) fn code_lengths(&self) -> [u8; LARGEST_SYMBOL_COUNT] {
        let mut lengths = [0_u8; LARGEST_SYMBOL_COUNT];
        let used_rows = 1_usize << self.peek_bits;
        for row in self.fixed_width_rows.iter().take(used_rows) {
            let symbol = usize::from(row >> SYMBOL_SHIFT_IN_ROW);
            let [bit_count, _] = row.to_le_bytes();
            if let Some(length) = lengths.get_mut(symbol) {
                *length = bit_count;
            }
        }
        lengths
    }
}

/// The streams of a four-stream literals section (RFC 8878, 3.1.1.3.1.6).
pub(crate) const FOUR_STREAMS: usize = 4;

/// How the interleaved decoding of four streams ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InterleavedOutcome {
    /// Every stream decoded and consumed exactly.
    Completed,
    /// A stream is refused: the caller decodes them one by one, which reports the
    /// refusal of the first failing stream, as before.
    NeedsSequential,
}

/// Decodes four streams at once. The four streams of a literals section are independent (RFC
/// 8878, 3.1.1.3.1.6), and the format splits the literals so that a decoder can interleave them
/// (`zstd@5a241e6 doc/zstd_compression_format.md`, "Huffman-coded Streams"; Fabian Giesen,
/// "Interleaved entropy coders", 2014, on why: one stream's next symbol waits for its previous
/// one's length, four streams give the processor four such chains to overlap).
///
/// Each segment is filled in its stream's order. The groups all four segments hold are
/// decoded together; each stream then finishes its own tail alone. Every symbol is read
/// from the same bits as by [`decode_stream`], so a stream ends exactly consumed here
/// when it does there; a refused stream makes the caller decode them one by one.
pub(crate) fn decode_four_interleaved(
    table: &HuffmanDecodeTable,
    streams: [&[u8]; FOUR_STREAMS],
    segments: [&mut [u8]; FOUR_STREAMS],
) -> InterleavedOutcome {
    const FRAME: usize = SYMBOLS_PER_REFILL_OF_FRAME_CODES;
    const DICTIONARY: usize = SYMBOLS_PER_REFILL_OF_DICTIONARY_CODES;
    let padded = streams.map(PaddedStream::new);
    let [Ok(first), Ok(second), Ok(third), Ok(fourth)] =
        padded.each_ref().map(PaddedStream::reader)
    else {
        return InterleavedOutcome::NeedsSequential;
    };
    let mut readers = [first, second, third, fourth];
    match u32::from(table.peek_bits) {
        FRAME_PEEK_BITS => {
            decode_four_singles::<FRAME, FRAME_PEEK_BITS>(table, &mut readers, segments);
        }
        DICTIONARY_PEEK_BITS => {
            decode_four_singles::<DICTIONARY, DICTIONARY_PEEK_BITS>(table, &mut readers, segments);
        }
        _ => decode_four_singles::<FRAME, PEEK_OF_THE_TABLE>(table, &mut readers, segments),
    }
    interleaved_outcome(&readers)
}

/// The four streams symbol by symbol, in groups of `GROUP` between two refills.
///
/// The groups that all four segments hold before a stream comes near its first byte, nearly all of them,
/// go first; then those near it, and those that not all segments hold.
fn decode_four_singles<const GROUP: usize, const PEEK_BITS: u32>(
    table: &HuffmanDecodeTable,
    readers: &mut [EarlyBitReader<'_>; FOUR_STREAMS],
    segments: [&mut [u8]; FOUR_STREAMS],
) {
    let rows: &[u16; TABLE_ROWS] = &table.fixed_width_rows;
    let peek_bits = table.width_of_peek::<PEEK_BITS>();
    let [first, second, third, fourth] = segments.map(<[u8]>::as_chunks_mut::<GROUP>);
    let mut groups = [first.0, second.0, third.0, fourth.0];
    let far_count = decode_far_groups(rows, peek_bits, readers, &mut groups);
    let near_groups = groups.map(|segment| segment.get_mut(far_count..).unwrap_or_default());
    let longest = near_groups.iter().map(|segment| segment.len()).max();
    let mut near_groups = near_groups.map(<[_]>::iter_mut);
    for _ in 0..longest.unwrap_or(0) {
        let group_of_each_stream = near_groups.each_mut().map(|segment| {
            segment
                .next()
                .map(<[u8; GROUP]>::as_mut_slice)
                .unwrap_or_default()
        });
        decode_near_group::<GROUP>(rows, peek_bits, readers, group_of_each_stream);
    }
    decode_near_group::<GROUP>(
        rows,
        peek_bits,
        readers,
        [first.1, second.1, third.1, fourth.1],
    );
}

/// The next symbols of each stream, at most `GROUP`: as many as its slice holds.
#[inline]
fn decode_near_group<const GROUP: usize>(
    rows: &[u16; TABLE_ROWS],
    peek_bits: u32,
    readers: &mut [EarlyBitReader<'_>; FOUR_STREAMS],
    mut groups: [&mut [u8]; FOUR_STREAMS],
) {
    let mut packed_counts = [0_u32; FOUR_STREAMS];
    for symbol_index in 0..GROUP {
        for ((reader, group), counts) in readers.iter_mut().zip(&mut groups).zip(&mut packed_counts)
        {
            if let Some(slot) = group.get_mut(symbol_index) {
                *slot = decode_symbol(rows, peek_bits, reader, counts);
            }
        }
    }
    for (reader, counts) in readers.iter_mut().zip(packed_counts) {
        reader.refill(counts);
    }
}

/// Completed when every stream is consumed exactly.
fn interleaved_outcome(readers: &[EarlyBitReader<'_>; FOUR_STREAMS]) -> InterleavedOutcome {
    if readers.iter().all(EarlyBitReader::is_exactly_consumed) {
        return InterleavedOutcome::Completed;
    }
    InterleavedOutcome::NeedsSequential
}

/// The groups before any of the four streams comes near its first byte, nearly all of them; returns how
/// many.
#[expect(clippy::inline_always, reason = "one loop for each constant width")]
#[inline(always)]
fn decode_far_groups<const GROUP: usize>(
    rows: &[u16; TABLE_ROWS],
    peek_bits: u32,
    readers: &mut [EarlyBitReader<'_>; FOUR_STREAMS],
    groups: &mut [&mut [[u8; GROUP]]; FOUR_STREAMS],
) -> usize {
    // Values of its own, that the loop keeps in registers.
    let mut standing = *readers;
    let fewest_groups = groups.iter().map(|segment| segment.len()).min();
    let group_count = fewest_groups.unwrap_or(0);
    let mut decoded_count = 0;
    loop {
        let refills_left = standing.iter().map(EarlyBitReader::whole_refills).min();
        let batch = refills_left.unwrap_or(0).min(group_count - decoded_count);
        if batch == 0 {
            break;
        }
        let of_the_batch = decoded_count..decoded_count + batch;
        let [first, second, third, fourth] = groups.each_mut().map(|segment| {
            let in_the_batch = segment.get_mut(of_the_batch.clone());
            in_the_batch.unwrap_or_default().iter_mut()
        });
        for (((first_group, second_group), third_group), fourth_group) in
            first.zip(second).zip(third).zip(fourth)
        {
            let mut group_of_each_stream = [first_group, second_group, third_group, fourth_group];
            let mut packed_counts = [0_u32; FOUR_STREAMS];
            // Symbol by symbol across the streams: the four lookups of a step depend on four
            // different readers, so the processor overlaps them.
            for symbol_index in 0..GROUP {
                for ((reader, group), counts) in standing
                    .iter_mut()
                    .zip(group_of_each_stream.iter_mut())
                    .zip(&mut packed_counts)
                {
                    if let Some(slot) = group.get_mut(symbol_index) {
                        *slot = decode_symbol(rows, peek_bits, reader, counts);
                    }
                }
            }
            for (reader, counts) in standing.iter_mut().zip(packed_counts) {
                reader.refill_whole(counts);
            }
        }
        decoded_count += batch;
    }
    *readers = standing;
    decoded_count
}

/// The next symbol of a stream, from a peek of `peek_bits` (the width of the table's rows): where the
/// width is a constant, the shift gives an index known to be within the rows, so the lookup carries
/// neither mask nor check; the row's low bits feed the next shift as they are, and `packed_counts` for the
/// refill.
#[expect(clippy::inline_always, reason = "part of the Huffman decoding loops")]
#[inline(always)]
fn decode_symbol(
    rows: &[u16; TABLE_ROWS],
    peek_bits: u32,
    reader: &mut EarlyBitReader<'_>,
    packed_counts: &mut u32,
) -> u8 {
    let peeked = usize::try_from(reader.peek_nonzero_bits(peek_bits)).unwrap_or(0);
    let row = rows.get(peeked & ROW_INDEX_MASK).copied().unwrap_or(0);
    reader.skip_bits_of_packed_count(u32::from(row));
    *packed_counts = packed_counts.wrapping_add(u32::from(row));
    u8::try_from(row >> SYMBOL_SHIFT_IN_ROW).unwrap_or(0)
}

/// Fixed-size tables built by rank against the table built weight by weight, and the two refill
/// cadences.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod rank_table_tests {
    use super::{
        HuffmanDecodeEntry, HuffmanDecodeTable, HuffmanError, LARGEST_CODE_BITS_IN_DICTIONARY,
        TABLE_ROWS, TreeSource, complete_weights, decode_stream, read_written_weights,
    };
    use crate::bit_writer::BitWriter;
    use crate::huffman_encode::{HuffmanEncodeTable, SYMBOL_COUNT};

    /// The table as it was built before: for each weight, a pass over every symbol.
    fn weight_by_weight(weights: &[u8], code_bits: u8) -> Vec<HuffmanDecodeEntry> {
        let mut entries = Vec::new();
        for weight in 1..=code_bits {
            for (symbol, symbol_weight) in weights.iter().enumerate() {
                if *symbol_weight == weight {
                    let entry = HuffmanDecodeEntry {
                        symbol: u8::try_from(symbol).unwrap(),
                        bit_count: code_bits + 1 - weight,
                    };
                    entries.extend(std::iter::repeat_n(entry, 1 << (weight - 1)));
                }
            }
        }
        entries
    }

    /// The completed weights of the tree the encoder builds for skewed counts.
    pub(super) fn encoder_weights(seed: u64) -> (Vec<u8>, u8) {
        let mut counts = [0_u32; SYMBOL_COUNT];
        let mut state = seed | 1;
        for _ in 0..5_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let symbol = usize::try_from(state % 1_000).unwrap()
                % (2 + usize::try_from(seed % 250).unwrap());
            counts[symbol] += 1 + u32::try_from(symbol % 7).unwrap();
        }
        let description = HuffmanEncodeTable::from_counts(&counts)
            .write_description()
            .unwrap();
        let (written, _) = read_written_weights(&description, TreeSource::Frame).unwrap();
        let completed = complete_weights(written, LARGEST_CODE_BITS_IN_DICTIONARY).unwrap();
        (completed.weights, completed.code_bits)
    }

    /// Weights giving codes of 1 to 12 bits: symbol `n` has weight `12 - n`, then two
    /// symbols of weight 1 (the last one deduced).
    pub(super) fn twelve_bit_table() -> HuffmanDecodeTable {
        let written: Vec<u8> = (1..=12).rev().collect();
        HuffmanDecodeTable::from_written_weights(&written, TreeSource::Dictionary).unwrap()
    }

    /// Each symbol's canonical code, read from its first row.
    fn codes_of(table: &HuffmanDecodeTable) -> Vec<Option<(u64, u32)>> {
        let rows = 1_usize << table.code_bits;
        let mut codes = vec![None; SYMBOL_COUNT];
        for (row, entry) in table.entries.iter().take(rows).enumerate() {
            let symbol = usize::from(entry.symbol);
            if codes[symbol].is_none() {
                let shift = table.code_bits - entry.bit_count;
                codes[symbol] = Some((
                    u64::try_from(row >> shift).unwrap(),
                    u32::from(entry.bit_count),
                ));
            }
        }
        codes
    }

    /// A stream of `symbols`, the first one written last, as the format reads them.
    pub(super) fn stream_of(table: &HuffmanDecodeTable, symbols: &[u8]) -> Vec<u8> {
        let codes = codes_of(table);
        let mut writer = BitWriter::with_capacity(symbols.len() * 2 + 8);
        for symbol in symbols.iter().rev() {
            let (code, length) = codes[usize::from(*symbol)].unwrap();
            writer.write_bits(code, length);
        }
        writer.finish_with_end_mark()
    }

    #[test]
    fn passing_a_rank_built_table_is_the_table_built_weight_by_weight() {
        for seed in 1..80 {
            let (weights, code_bits) = encoder_weights(seed);
            let table = super::build_decode_table(&weights, code_bits);
            let rows = 1_usize << code_bits;
            assert_eq!(
                table.entries[..rows].to_vec(),
                weight_by_weight(&weights, code_bits),
                "seed {seed}"
            );
        }
    }

    #[test]
    fn breaking_a_twelve_bit_stream_with_a_code_too_many_is_not_consumed_exactly() {
        let table = twelve_bit_table();
        assert_eq!(table.code_bits, 12);
        let symbols: Vec<u8> = (0..13).cycle().take(30).collect();
        let stream = stream_of(&table, &symbols);
        let mut one_short = vec![0_u8; symbols.len() - 1];
        assert_eq!(
            decode_stream(&table, &stream, &mut one_short),
            Err(HuffmanError::StreamNotExactlyConsumed)
        );
    }

    #[test]
    fn neutral_rows_past_the_codes_stay_empty_and_no_peek_reaches_them() {
        for seed in 1..40 {
            let (weights, code_bits) = encoder_weights(seed);
            let table = super::build_decode_table(&weights, code_bits);
            let rows = 1_usize << code_bits;
            assert!(
                table.entries[rows..]
                    .iter()
                    .all(|entry| *entry == HuffmanDecodeEntry::default())
            );
            assert!(rows <= TABLE_ROWS);
            assert_eq!((rows - 1) & super::ROW_INDEX_MASK, rows - 1);
        }
    }

    #[test]
    fn inverse_codes_written_from_the_table_read_back_at_both_refill_cadences() {
        let (weights, code_bits) = encoder_weights(9);
        let eleven_bits = super::build_decode_table(&weights, code_bits);
        assert!(eleven_bits.has_frame_code_lengths());
        let twelve_bits = twelve_bit_table();
        assert!(!twelve_bits.has_frame_code_lengths());
        for table in [&eleven_bits, &twelve_bits] {
            let present: Vec<u8> = codes_of(table)
                .iter()
                .enumerate()
                .filter(|(_, code)| code.is_some())
                .map(|(symbol, _)| u8::try_from(symbol).unwrap())
                .collect();
            for count in 0..=41 {
                let symbols: Vec<u8> = present
                    .iter()
                    .copied()
                    .cycle()
                    .skip(count)
                    .take(count)
                    .collect();
                let mut decoded = vec![0_u8; count];
                decode_stream(table, &stream_of(table, &symbols), &mut decoded).unwrap();
                assert_eq!(decoded, symbols, "{count} symbols");
            }
        }
    }

    #[test]
    fn derived_each_symbol_takes_its_weights_span_of_consecutive_rows() {
        let (weights, code_bits) = encoder_weights(21);
        let table = super::build_decode_table(&weights, code_bits);
        for (symbol, weight) in weights
            .iter()
            .enumerate()
            .filter(|(_, weight)| **weight > 0)
        {
            let rows: Vec<usize> = (0..1_usize << code_bits)
                .filter(|row| usize::from(table.entries[*row].symbol) == symbol)
                .collect();
            assert_eq!(rows.len(), 1 << (weight - 1), "symbol {symbol}");
            assert_eq!(
                rows.last().unwrap() - rows[0] + 1,
                rows.len(),
                "symbol {symbol}"
            );
        }
    }
}

/// Rows of a fixed peek width against the rows of the tree's own depth.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod fixed_width_rows_tests {
    use super::rank_table_tests::{encoder_weights, stream_of, twelve_bit_table};
    use super::{
        HuffmanDecodeTable, HuffmanError, LARGEST_CODE_BITS_IN_DICTIONARY,
        LARGEST_CODE_BITS_IN_FRAME, SYMBOL_SHIFT_IN_ROW, TABLE_ROWS, build_decode_table,
        decode_stream, fixed_peek_bits,
    };
    use crate::bits::BackwardBitReader;

    /// The symbols the table has a code for.
    fn coded_symbols(table: &HuffmanDecodeTable) -> Vec<u8> {
        let rows = 1_usize << table.code_bits;
        let mut symbols: Vec<u8> = table.entries[..rows]
            .iter()
            .map(|entry| entry.symbol)
            .collect();
        symbols.dedup();
        symbols
    }

    /// `count` pseudo-random symbols among those the table codes.
    pub(super) fn message(table: &HuffmanDecodeTable, count: usize, seed: u64) -> Vec<u8> {
        let symbols = coded_symbols(table);
        let mut state = seed | 1;
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                symbols[usize::try_from(state % 1_000_003).unwrap() % symbols.len()]
            })
            .collect()
    }

    /// Symbols decoded one by one through the rows of the tree's own depth, as before.
    fn decode_by_depth_rows(table: &HuffmanDecodeTable, stream: &[u8], count: usize) -> Vec<u8> {
        let mut reader = BackwardBitReader::new(stream).unwrap();
        let code_bits = u32::from(table.code_bits);
        let mut symbols = Vec::new();
        for _ in 0..count {
            let peeked = usize::try_from(reader.peek_nonzero_bits(code_bits)).unwrap();
            let entry = table.entry(peeked);
            reader.skip_bits(u32::from(entry.bit_count));
            reader.refill();
            symbols.push(entry.symbol);
        }
        symbols
    }

    #[test]
    fn passing_every_stream_decodes_as_by_the_rows_of_the_trees_depth() {
        for seed in 1..60 {
            let (weights, code_bits) = encoder_weights(seed);
            let table = build_decode_table(&weights, code_bits);
            let symbols = message(&table, 300 + usize::try_from(seed).unwrap(), seed);
            let stream = stream_of(&table, &symbols);
            let mut decoded = vec![0; symbols.len()];
            decode_stream(&table, &stream, &mut decoded).unwrap();
            assert_eq!(decoded, symbols, "seed {seed}");
            assert_eq!(
                decode_by_depth_rows(&table, &stream, symbols.len()),
                symbols
            );
        }
    }

    #[test]
    fn breaking_a_stream_with_one_code_too_many_is_still_refused() {
        let (weights, code_bits) = encoder_weights(7);
        let table = build_decode_table(&weights, code_bits);
        let symbols = message(&table, 101, 7);
        let stream = stream_of(&table, &symbols);
        let mut one_short = vec![0; symbols.len() - 1];
        assert_eq!(
            decode_stream(&table, &stream, &mut one_short),
            Err(HuffmanError::StreamNotExactlyConsumed)
        );
    }

    #[test]
    fn neutral_rows_past_the_fixed_width_stay_empty_and_the_depth_rows_are_kept() {
        for seed in 1..30 {
            let (weights, code_bits) = encoder_weights(seed);
            let table = build_decode_table(&weights, code_bits);
            let used = 1_usize << fixed_peek_bits(code_bits);
            assert!(table.fixed_width_rows[used..].iter().all(|row| *row == 0));
            let depth_rows = 1_usize << code_bits;
            assert!(
                table.entries[depth_rows..]
                    .iter()
                    .all(|entry| entry.bit_count == 0)
            );
        }
    }

    #[test]
    fn inverse_each_fixed_width_row_names_the_entry_of_its_top_bits() {
        for seed in 1..30 {
            let (weights, code_bits) = encoder_weights(seed);
            let table = build_decode_table(&weights, code_bits);
            let peek_bits = fixed_peek_bits(code_bits);
            for index in 0..1_usize << peek_bits {
                let row = table.fixed_width_rows[index];
                let entry = table.entry(index >> (peek_bits - code_bits));
                assert_eq!(
                    row >> SYMBOL_SHIFT_IN_ROW,
                    u16::from(entry.symbol),
                    "{seed} {index}"
                );
                assert_eq!(row & 0x3F, u16::from(entry.bit_count), "{seed} {index}");
            }
        }
    }

    #[test]
    fn derived_the_peek_is_11_bits_for_a_frames_trees_and_12_for_the_deepest() {
        for code_bits in 1..=LARGEST_CODE_BITS_IN_FRAME {
            assert_eq!(fixed_peek_bits(code_bits), LARGEST_CODE_BITS_IN_FRAME);
        }
        assert_eq!(
            fixed_peek_bits(LARGEST_CODE_BITS_IN_DICTIONARY),
            LARGEST_CODE_BITS_IN_DICTIONARY
        );
        const { assert!(1_usize << LARGEST_CODE_BITS_IN_DICTIONARY <= TABLE_ROWS) };
        let deepest = twelve_bit_table();
        let symbols = message(&deepest, 200, 3);
        let stream = stream_of(&deepest, &symbols);
        let mut decoded = vec![0; symbols.len()];
        decode_stream(&deepest, &stream, &mut decoded).unwrap();
        assert_eq!(decoded, symbols);
    }
}

/// Tables rebuilt in the storage they have against fresh ones.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod in_place_tree_tests {
    use super::rank_table_tests::encoder_weights;
    use super::{
        HuffmanDecodeTable, HuffmanError, LARGEST_CODE_BITS_IN_DICTIONARY, TreeSource,
        build_decode_table, complete_weights, read_tree, read_tree_into,
    };
    use crate::huffman_encode::{HuffmanEncodeTable, SYMBOL_COUNT};

    /// The description the encoder writes for skewed counts drawn from `seed`.
    fn description(seed: u64) -> Vec<u8> {
        let mut counts = [0_u32; SYMBOL_COUNT];
        let mut state = seed | 1;
        for _ in 0..3_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let symbol = usize::try_from(state % 1_000).unwrap()
                % (3 + usize::try_from(seed).unwrap() * 7 % 200);
            counts[symbol] += 1 + u32::try_from(symbol % 5).unwrap();
        }
        HuffmanEncodeTable::from_counts(&counts)
            .write_description()
            .unwrap()
    }

    /// The table of a tree whose codes reach 12 bits (a dictionary's).
    fn twelve_bit_table() -> HuffmanDecodeTable {
        let written: Vec<u8> = (1..=12).rev().collect();
        HuffmanDecodeTable::from_written_weights(&written, TreeSource::Dictionary).unwrap()
    }

    #[test]
    fn passing_a_table_rebuilt_in_place_is_the_fresh_table() {
        let mut kept = None;
        for seed in 1..40 {
            let bytes = description(seed);
            let used = read_tree_into(&bytes, TreeSource::Frame, &mut kept).unwrap();
            let (fresh, fresh_used) = read_tree(&bytes, TreeSource::Frame).unwrap();
            assert_eq!(used, fresh_used, "seed {seed}");
            assert_eq!(kept.as_ref(), Some(&fresh), "seed {seed}");
        }
    }

    #[test]
    fn breaking_a_refused_description_leaves_the_table_as_it_was() {
        let mut kept = None;
        read_tree_into(&description(5), TreeSource::Frame, &mut kept).unwrap();
        let before = kept.clone();
        let truncated = &description(9)[..1];
        let refusal = read_tree_into(truncated, TreeSource::Frame, &mut kept);
        let fresh_refusal = read_tree(truncated, TreeSource::Frame).map(|(_, used)| used);
        let expected = HuffmanError::TruncatedDescription {
            needed_bytes: 21,
            available_bytes: 1,
        };
        assert_eq!(refusal, Err(expected));
        assert_eq!(refusal, fresh_refusal);
        assert_eq!(kept, before);
    }

    #[test]
    fn neutral_a_frame_tree_after_a_dictionary_tree_empties_the_wider_rows() {
        let mut kept = Some(twelve_bit_table());
        let bytes = description(3);
        read_tree_into(&bytes, TreeSource::Frame, &mut kept).unwrap();
        let (fresh, _) = read_tree(&bytes, TreeSource::Frame).unwrap();
        assert_eq!(kept, Some(fresh));
    }

    #[test]
    fn inverse_a_tree_rebuilt_after_another_is_the_tree_again() {
        let (first_weights, first_bits) = encoder_weights(11);
        let (second_weights, second_bits) = encoder_weights(12);
        let mut table = build_decode_table(&first_weights, first_bits);
        table.rebuild(&second_weights, second_bits);
        assert_eq!(table, build_decode_table(&second_weights, second_bits));
        table.rebuild(&first_weights, first_bits);
        assert_eq!(table, build_decode_table(&first_weights, first_bits));
    }

    #[test]
    fn derived_a_dictionary_tree_rebuilt_in_place_keeps_its_twelve_bit_rows() {
        let written: Vec<u8> = (1..=12).rev().collect();
        let weights = complete_weights(written, LARGEST_CODE_BITS_IN_DICTIONARY).unwrap();
        let (frame_weights, frame_bits) = encoder_weights(4);
        let mut table = build_decode_table(&frame_weights, frame_bits);
        table.rebuild(&weights.weights, weights.code_bits);
        assert_eq!(table, twelve_bit_table());
        assert_eq!(table.code_bits(), LARGEST_CODE_BITS_IN_DICTIONARY);
    }
}

/// The weights table built on the stack against the heap table it replaces.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod stack_weight_table_tests {
    use super::{
        DIRECT_WEIGHTS_HEADER_START, HuffmanError, LARGEST_CODE_BITS_IN_FRAME, TreeSource,
        WEIGHT_TABLE_STATES, complete_weights, decode_compressed_weights, read_written_weights,
    };
    use crate::bits::BackwardBitReader;
    use crate::fse::{FseAlphabet, FseDecodeTable, NormalizedDistribution, read_distribution};
    use crate::fse_encode::write_distribution;
    use crate::huffman_encode::{HuffmanEncodeTable, SYMBOL_COUNT};

    /// The weights decoded as before: a table on the heap, its rows read through it.
    fn heap_table_weights(bytes: &[u8], alphabet: FseAlphabet) -> Result<Vec<u8>, HuffmanError> {
        let (distribution, description_bytes) =
            read_distribution(bytes, alphabet).map_err(HuffmanError::WeightsTable)?;
        let table = FseDecodeTable::from_distribution(&distribution);
        let mask = (1_usize << table.accuracy_log()) - 1;
        let mut reader = BackwardBitReader::new(&bytes[description_bytes..])
            .map_err(HuffmanError::WeightsStream)?;
        let accuracy_log = u32::from(table.accuracy_log());
        let mut states = [0_usize; 2];
        for state in &mut states {
            *state = usize::try_from(reader.read_bits(accuracy_log)).unwrap();
        }
        reader.refill();
        if reader.is_overrun() {
            return Err(HuffmanError::TruncatedInitialStates);
        }
        let mut weights = Vec::new();
        let mut current = 0;
        loop {
            if weights.len() + 2 > 255 {
                return Err(HuffmanError::TooManyWeights);
            }
            let entry = table.entries()[states[current] & mask];
            weights.push(entry.symbol);
            states[current] = usize::from(entry.baseline)
                + usize::try_from(reader.read_bits(u32::from(entry.bit_count))).unwrap();
            reader.refill();
            if reader.is_overrun() {
                weights.push(table.entries()[states[1 - current] & mask].symbol);
                return Ok(weights);
            }
            current = 1 - current;
        }
    }

    /// A tree description the encoder writes compressed, for skewed counts.
    fn compressed_description(seed: u64) -> Vec<u8> {
        let mut counts = [0_u32; SYMBOL_COUNT];
        let mut state = seed | 1;
        for _ in 0..4_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let symbol = usize::try_from(state % 1_009).unwrap() % 230;
            counts[symbol] += 1 + u32::try_from(symbol % 9).unwrap() * 3;
        }
        HuffmanEncodeTable::from_counts(&counts)
            .write_description()
            .unwrap()
    }

    /// The weights part of a compressed description (after its header byte).
    fn compressed_weights_of(description: &[u8]) -> &[u8] {
        let size = usize::from(description[0]);
        &description[1..=size]
    }

    #[test]
    fn passing_compressed_weights_decode_as_with_the_heap_table() {
        let mut compressed_seen = 0;
        for seed in 1..60 {
            let description = compressed_description(seed);
            if description[0] >= DIRECT_WEIGHTS_HEADER_START {
                continue;
            }
            compressed_seen += 1;
            let bytes = compressed_weights_of(&description);
            assert_eq!(
                decode_compressed_weights(bytes, FseAlphabet::HuffmanWeights),
                heap_table_weights(bytes, FseAlphabet::HuffmanWeights),
                "seed {seed}"
            );
        }
        assert!(
            compressed_seen > 10,
            "{compressed_seen} compressed descriptions"
        );
    }

    /// One weight takes nearly the whole table: a bit of the stream gives some thirty of them, and a few
    /// bytes from a stranger more than a tree can have.
    #[test]
    fn breaking_a_few_bytes_that_give_too_many_weights_stop_at_the_limit() {
        let accuracy_log = 5;
        let nearly_one_weight = NormalizedDistribution::from_probabilities(accuracy_log, &[31, 1]);
        let mut bytes = write_distribution(&nearly_one_weight);
        let bit_that_marks_the_end = 1;
        bytes.extend([0; 8]);
        bytes.push(bit_that_marks_the_end);
        assert_eq!(
            decode_compressed_weights(&bytes, FseAlphabet::HuffmanWeights),
            Err(HuffmanError::TooManyWeights)
        );
    }

    #[test]
    fn breaking_truncated_weights_are_refused_as_with_the_heap_table() {
        let description = (1..60)
            .map(compressed_description)
            .find(|description| description[0] < DIRECT_WEIGHTS_HEADER_START)
            .unwrap();
        let bytes = compressed_weights_of(&description);
        for cut in 1..bytes.len() {
            let truncated = &bytes[..cut];
            let refusal = decode_compressed_weights(truncated, FseAlphabet::HuffmanWeights);
            assert_eq!(
                refusal,
                heap_table_weights(truncated, FseAlphabet::HuffmanWeights),
                "cut {cut}"
            );
        }
    }

    #[test]
    fn neutral_direct_weights_never_reach_the_weights_table() {
        // A direct description: header 128 + 2 weights, both 1 (two symbols of 1 bit).
        let bytes = [DIRECT_WEIGHTS_HEADER_START + 1, 0x11];
        let (weights, used) = read_written_weights(&bytes, TreeSource::Frame).unwrap();
        assert_eq!(weights, vec![1, 1]);
        assert_eq!(used, 2);
    }

    #[test]
    fn inverse_the_weights_the_encoder_writes_are_read_back() {
        for seed in 1..30 {
            let description = compressed_description(seed);
            let (read, used) = read_written_weights(&description, TreeSource::Frame).unwrap();
            assert_eq!(used, description.len(), "seed {seed}");
            let completed = complete_weights(read, LARGEST_CODE_BITS_IN_FRAME).unwrap();
            assert!(
                completed.code_bits <= LARGEST_CODE_BITS_IN_FRAME,
                "seed {seed}"
            );
        }
    }

    #[test]
    fn derived_every_weights_alphabet_fits_the_stack_table() {
        for alphabet in [
            FseAlphabet::HuffmanWeights,
            FseAlphabet::DictionaryHuffmanWeights,
        ] {
            assert!(1_usize << alphabet.largest_accuracy_log() <= WEIGHT_TABLE_STATES);
        }
    }
}

/// The rows filled weight by weight.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod weight_order_fill_tests {
    use super::rank_table_tests::encoder_weights;
    use super::{
        SymbolsByWeight, TABLE_ROWS, fill_fixed_width_rows, fill_weight_region, fixed_peek_bits,
        packed_row,
    };

    /// The symbols with a nonzero weight, by weight then by symbol: a plain sort.
    fn sorted_plainly(weights: &[u8]) -> Vec<(u8, u8)> {
        let mut pairs: Vec<(u8, u8)> = weights
            .iter()
            .enumerate()
            .filter(|(_, weight)| **weight > 0)
            .map(|(symbol, weight)| (*weight, u8::try_from(symbol).unwrap()))
            .collect();
        pairs.sort_unstable();
        pairs
    }

    fn sorted_by_counting(weights: &[u8]) -> Vec<(u8, u8)> {
        let sorted = SymbolsByWeight::sort(weights);
        let mut pairs = Vec::new();
        for (weight, symbols) in sorted.by_weight() {
            for symbol in symbols {
                pairs.push((weight, *symbol));
            }
        }
        pairs
    }

    #[test]
    fn passing_symbols_are_sorted_by_weight_then_by_symbol() {
        for seed in 1..60 {
            let (weights, _) = encoder_weights(seed);
            assert_eq!(
                sorted_by_counting(&weights),
                sorted_plainly(&weights),
                "seed {seed}"
            );
        }
    }

    #[test]
    fn breaking_a_weight_past_the_ranks_is_left_out_of_the_rows() {
        let weights = [2, 13, 1, 0, 1];
        assert_eq!(
            sorted_by_counting(&weights),
            [(1, 2), (1, 4), (2, 0)].to_vec()
        );
    }

    #[test]
    fn neutral_the_rows_do_not_depend_on_what_the_storage_held() {
        for seed in 1..30 {
            let (weights, code_bits) = encoder_weights(seed);
            let mut over_zeros = [0_u16; TABLE_ROWS];
            let mut over_noise = [0xBEEF_u16; TABLE_ROWS];
            let used = fill_fixed_width_rows(&mut over_zeros, &weights, code_bits);
            fill_fixed_width_rows(&mut over_noise, &weights, code_bits);
            assert_eq!(used, 1 << fixed_peek_bits(code_bits));
            assert_eq!(over_zeros[..used], over_noise[..used], "seed {seed}");
        }
    }

    #[test]
    fn inverse_the_rows_read_span_by_span_give_back_the_sorted_symbols() {
        for seed in 1..30 {
            let (weights, code_bits) = encoder_weights(seed);
            let mut rows = [0_u16; TABLE_ROWS];
            fill_fixed_width_rows(&mut rows, &weights, code_bits);
            let widening = u32::from(fixed_peek_bits(code_bits) - code_bits);
            let mut next_row = 0_usize;
            for (weight, symbol) in sorted_plainly(&weights) {
                let span = 1_usize << (u32::from(weight) - 1 + widening);
                let expected = packed_row(symbol, code_bits + 1 - weight);
                assert!(
                    rows[next_row..next_row + span]
                        .iter()
                        .all(|row| *row == expected),
                    "seed {seed} symbol {symbol}"
                );
                next_row += span;
            }
            assert_eq!(next_row, 1 << fixed_peek_bits(code_bits));
        }
    }

    #[test]
    fn derived_every_span_length_writes_the_rows_of_one_fill_per_symbol() {
        let symbols: Vec<u8> = (0..=255).rev().collect();
        for span_log in 0..=11 {
            let span = 1_usize << span_log;
            let symbol_count = (TABLE_ROWS / span).min(symbols.len());
            let symbols = &symbols[..symbol_count];
            let mut by_region = [0_u16; TABLE_ROWS];
            fill_weight_region(&mut by_region[..span * symbol_count], span, symbols, 5);
            let mut by_symbol = [0_u16; TABLE_ROWS];
            for (index, symbol) in symbols.iter().enumerate() {
                by_symbol[index * span..(index + 1) * span].fill(packed_row(*symbol, 5));
            }
            assert_eq!(by_region, by_symbol, "span {span}");
        }
    }
}

/// The rows of few literals, narrow, and those of two symbols, against the rows of any tree.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod short_literals_tests {
    use super::fixed_width_rows_tests::message;
    use super::rank_table_tests::{encoder_weights, stream_of, twelve_bit_table};
    use super::{
        CompletedWeights, FOUR_STREAMS, HuffmanDecodeTable, HuffmanError, InterleavedOutcome,
        MOST_LITERALS_OF_NARROW_ROWS, build_decode_table, build_table_of_width,
        decode_four_interleaved, decode_stream, read_tree, read_tree_for_literals,
    };
    use crate::huffman::TreeSource;
    use crate::huffman_encode::{HuffmanEncodeTable, SYMBOL_COUNT};

    /// One tree three ways: rows of 11 bits, rows of its depth, rows of two symbols beside the first.
    fn one_tree(seed: u64) -> [HuffmanDecodeTable; 3] {
        let (weights, code_bits) = encoder_weights(seed);
        let wide = build_decode_table(&weights, code_bits);
        let narrow = build_table_of_width(&CompletedWeights { weights, code_bits }, code_bits);
        let of_pairs = wide.clone().with_pairs();
        assert!(of_pairs.pairs.is_some());
        [wide, narrow, of_pairs]
    }

    fn decoded(
        table: &HuffmanDecodeTable,
        stream: &[u8],
        count: usize,
    ) -> Result<Vec<u8>, HuffmanError> {
        let mut symbols = vec![0; count];
        decode_stream(table, stream, &mut symbols).map(|()| symbols)
    }

    #[test]
    fn passing_every_kind_of_rows_reads_the_same_literals() {
        for seed in 1..60 {
            let tables = one_tree(seed);
            let count = usize::try_from(seed * 7).unwrap();
            for length in [0, 1, 2, 9, 10, 11, 15, 16, 17, count] {
                let symbols = message(&tables[0], length, seed);
                let stream = stream_of(&tables[0], &symbols);
                for table in &tables {
                    let found = decoded(table, &stream, length);
                    assert_eq!(
                        found.as_ref(),
                        Ok(&symbols),
                        "seed {seed}, {length} literals"
                    );
                }
            }
        }
    }

    /// Too many literals asked of a stream, or too few: the same refusal.
    #[test]
    fn breaking_a_stream_of_another_length_is_refused_by_every_kind_of_rows() {
        for seed in 1..40 {
            let tables = one_tree(seed);
            let symbols = message(&tables[0], 50, seed);
            let stream = stream_of(&tables[0], &symbols);
            for count in [0, 1, 16, 34, 49, 51, 80] {
                for table in &tables {
                    let refusal = decoded(table, &stream, count);
                    let expected = Err(HuffmanError::StreamNotExactlyConsumed);
                    assert_eq!(refusal, expected, "seed {seed}, {count} literals");
                }
            }
        }
    }

    /// The width follows the literals a tree is read for, not the tree: one more than the few, and the
    /// rows are those of any tree.
    #[test]
    fn neutral_more_literals_have_the_rows_of_any_tree() {
        for used_symbols in [2, 5, 40, 200] {
            let mut counts = [0_u32; SYMBOL_COUNT];
            for (symbol, count) in (1..).zip(counts.iter_mut().take(used_symbols)) {
                *count = 1 + 1_000 / symbol;
            }
            let description = HuffmanEncodeTable::from_counts(&counts)
                .write_description()
                .unwrap();
            let (wide, wide_used) = read_tree(&description, TreeSource::Frame).unwrap();
            for (literal_count, is_narrow) in [
                (1, true),
                (MOST_LITERALS_OF_NARROW_ROWS, true),
                (MOST_LITERALS_OF_NARROW_ROWS + 1, false),
            ] {
                let mut table = None;
                let used = read_tree_for_literals(&description, literal_count, &mut table);
                assert_eq!(used, Ok(wide_used));
                let table = table.unwrap();
                assert_eq!(table.peek_bits == table.code_bits, is_narrow);
                assert_eq!(table == wide, !is_narrow);
            }
        }
    }

    /// A table is written over by the next one of another width, and leaves nothing.
    #[test]
    fn inverse_narrow_rows_after_wide_ones_and_back_are_fresh_rows() {
        let mut kept = one_tree(5)[2].clone();
        for seed in 1..30 {
            let (weights, code_bits) = encoder_weights(seed);
            let weights = CompletedWeights { weights, code_bits };
            for peek_bits in [code_bits, 11, code_bits] {
                kept.rebuild_of_width(&weights, peek_bits);
                assert_eq!(
                    kept,
                    build_table_of_width(&weights, peek_bits),
                    "seed {seed}"
                );
            }
        }
    }

    /// A clone is what a frame starts from: reading the next tree does not touch the rows it shares.
    #[test]
    fn neutral_a_tree_read_over_a_clone_leaves_the_first_one_as_it_was() {
        let [_, _, of_a_dictionary] = one_tree(7);
        let before = of_a_dictionary.clone();
        let mut of_the_frame = of_a_dictionary.clone();
        assert!(of_the_frame.is_shared());
        let (weights, code_bits) = encoder_weights(8);
        of_the_frame.rebuild(&weights, code_bits);
        assert_eq!(of_a_dictionary, before);
        assert_eq!(of_the_frame, build_decode_table(&weights, code_bits));
    }

    #[test]
    fn derived_four_streams_read_by_narrow_rows_what_wide_ones_read() {
        for seed in 1..40 {
            let [wide, narrow, _] = one_tree(seed);
            let length = 64 + usize::try_from(seed).unwrap();
            let symbols: [Vec<u8>; FOUR_STREAMS] =
                [1, 2, 3, 4].map(|stream| message(&wide, length, seed * stream));
            let streams = symbols.each_ref().map(|symbols| stream_of(&wide, symbols));
            for table in [&wide, &narrow] {
                let mut read = [(); FOUR_STREAMS].map(|()| vec![0_u8; length]);
                let segments = read.each_mut().map(Vec::as_mut_slice);
                let streams = streams.each_ref().map(Vec::as_slice);
                let outcome = decode_four_interleaved(table, streams, segments);
                assert_eq!(outcome, InterleavedOutcome::Completed, "seed {seed}");
                assert_eq!(read, symbols, "seed {seed}");
            }
        }
        // A code longer than the peek of two symbols: such a tree has no rows of them.
        assert_eq!(twelve_bit_table().with_pairs().pairs, None);
    }
}
