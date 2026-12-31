// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Huffman coding of the literals on the encoder side (RFC 8878, 4.2): code lengths
//! limited to 11 bits, the tree description (direct or FSE-compressed weights), and the
//! streams. Each step is the inverse of a step of `huffman`.

use alloc::vec::Vec;
use core::hint::select_unpredictable;
use core::ops::Range;

use crate::bit_writer::{BITS_PER_FLUSHED_GROUP, BitRun, BitSink, BitWriter, SliceBitWriter};
use crate::bits::on_32_bits;
use crate::cost::entropy_term;
use crate::fse::FseAlphabet;
use crate::fse_encode::{FseEncodeTable, append_distribution, normalize_counts};
use crate::huffman::LARGEST_CODE_BITS_IN_FRAME;

/// Literal bytes: 256 symbols.
pub(crate) const SYMBOL_COUNT: usize = 256;
/// Direct weights: header `127 + count`, at most 128 weights (RFC 8878, 4.2.1.1).
const LARGEST_DIRECT_WEIGHT_COUNT: usize = 128;
const DIRECT_WEIGHTS_COUNT_OFFSET: usize = 127;
/// A compressed weights description has a header byte below 128.
const LARGEST_COMPRESSED_WEIGHTS_BYTES: usize = 127;
/// Literal codes appended between two flushes: as many of the longest codes as a flushed
/// group holds (5 of 11 bits in 57).
const LITERALS_PER_FLUSH: usize =
    (BITS_PER_FLUSHED_GROUP / LARGEST_CODE_BITS_IN_FRAME as u32) as usize;
/// After a stream's codes: its end mark and last partial byte, and the 8 bytes a flush
/// stores.
const STREAM_SLACK_BYTES: usize = 2 + 8;
/// The fewest literals of a stream for the writer made for BMI2: it first lays the 256 codes out as
/// words, about four hundred cycles that a shorter stream does not give back.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
const FEWEST_LITERALS_FOR_CODES_AS_WORDS: usize = 1_024;
/// Bits in a byte, for a stream's size in bytes.
const BITS_PER_BYTE: usize = 8;
/// Weights 0 to 11: the alphabet of the FSE-compressed weights in a frame.
const WEIGHT_SYMBOL_COUNT: usize = LARGEST_CODE_BITS_IN_FRAME as usize + 1;

/// The code of each literal byte: its length (0 when absent) and its value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HuffmanEncodeTable {
    code_bits: u8,
    /// After the last byte value that has a code.
    symbols_end: usize,
    symbols_by_length: [u32; LENGTH_SLOTS],
    lengths: [u8; SYMBOL_COUNT],
    codes: [u16; SYMBOL_COUNT],
    /// Each byte's code above its length, one load per literal.
    fields: [u32; SYMBOL_COUNT],
}

impl HuffmanEncodeTable {
    /// The table of no literal.
    pub(crate) const EMPTY: HuffmanEncodeTable = HuffmanEncodeTable {
        code_bits: 0,
        symbols_end: 0,
        symbols_by_length: [0; LENGTH_SLOTS],
        lengths: [0; SYMBOL_COUNT],
        codes: [0; SYMBOL_COUNT],
        fields: [0; SYMBOL_COUNT],
    };

    /// The table of the literals counted in `counts` (at least two distinct bytes).
    pub(crate) fn from_counts(counts: &[u32; SYMBOL_COUNT]) -> HuffmanEncodeTable {
        let mut table = HuffmanEncodeTable::EMPTY;
        table.set_counts(counts, &mut PresentSymbols::default());
        table
    }

    /// Makes this table that of `counts`, whose symbols are listed in `present`.
    pub(crate) fn set_counts(
        &mut self,
        counts: &[u32; SYMBOL_COUNT],
        present: &mut PresentSymbols,
    ) {
        present.set_counts(counts);
        self.set_present(present);
    }

    /// Makes this table that of the counts in `present`.
    pub(crate) fn set_present(&mut self, present: &mut PresentSymbols) {
        self.lengths = present.limited_code_lengths(LARGEST_CODE_BITS_IN_FRAME);
        self.set_codes(present.symbols());
    }

    /// The table of a complete code given by its lengths (a dictionary's table, read by the
    /// decoder: `dictionary_encode`); none for codes longer than a frame's 11 bits, which the
    /// streams are not written for, or lengths that do not make a complete code.
    pub(crate) fn from_code_lengths(lengths: [u8; SYMBOL_COUNT]) -> Option<HuffmanEncodeTable> {
        let longest_bits = lengths.iter().copied().max().unwrap_or(0);
        if longest_bits == 0 || longest_bits > LARGEST_CODE_BITS_IN_FRAME {
            return None;
        }
        let mut kraft_sum: u64 = 0;
        for length in lengths.iter().filter(|length| **length > 0) {
            kraft_sum += 1 << (longest_bits - length);
        }
        if kraft_sum != 1 << longest_bits {
            return None;
        }
        let mut present = PresentSymbols::default();
        present.set_counts(&lengths.map(u32::from));
        let mut table = HuffmanEncodeTable {
            lengths,
            ..HuffmanEncodeTable::EMPTY
        };
        table.set_codes(present.symbols());
        Some(table)
    }

    /// Gives each length its codes; `present` are the byte values whose length is not 0, in order.
    fn set_codes(&mut self, present: impl Iterator<Item = usize> + Clone) {
        self.code_bits = self.lengths.iter().copied().max().unwrap_or(0);
        self.codes.fill(0);
        self.fields.fill(0);
        let mut symbols_seen = CountsByLength::default();
        let mut symbols_end = self.symbols_end;
        for symbol in present.clone() {
            let length = self.lengths.get(symbol).copied().unwrap_or(0);
            symbols_seen.add(length);
            symbols_end = symbol + 1;
        }
        self.symbols_end = symbols_end;
        self.symbols_by_length = symbols_seen.counts();
        let first_rows = first_rows_by_length(&self.symbols_by_length, self.code_bits);
        // The decoder fills its table by increasing weight (decreasing length), symbols in
        // natural order, each taking 2^(weight - 1) rows; a code is its first row shifted down
        // by (weight - 1). One pass in natural order gives each length's symbols their rows in
        // that order (where a pass per length read the 256 lengths up to eleven times).
        let mut symbols_before = CountsByLength::default();
        for symbol in present {
            let length = self.lengths.get(symbol).copied().unwrap_or(0);
            let (Some(first_row), Some(code), Some(field)) = (
                first_rows.get(usize::from(length)),
                self.codes.get_mut(symbol),
                self.fields.get_mut(symbol),
            ) else {
                continue;
            };
            let row_shift = self.code_bits - length;
            let code_value = (*first_row >> row_shift) + symbols_before.add(length);
            *code = u16::try_from(code_value).unwrap_or(u16::MAX);
            *field = (code_value << u8::BITS) | u32::from(length);
        }
    }

    /// Whether every byte of `counts` has a code (a previous table can be repeated).
    #[cfg(test)]
    pub(crate) fn covers(&self, counts: &[u32; SYMBOL_COUNT]) -> bool {
        counts
            .iter()
            .zip(&self.lengths)
            .all(|(count, length)| *count == 0 || *length > 0)
    }

    /// How often each byte comes in literals the codes suit, out of `2^LARGEST_CODE_BITS_IN_FRAME`; 0
    /// without a code.
    pub(crate) fn code_frequencies(&self) -> impl Iterator<Item = u32> {
        self.lengths.iter().map(|length| match length {
            0 => 0,
            length => 1 << LARGEST_CODE_BITS_IN_FRAME.saturating_sub(*length),
        })
    }

    /// The bits of `literals` coded, if every one has a code: as [`HuffmanEncodeTable::encoded_bits`],
    /// for literals too few for counting them to pay.
    pub(crate) fn bits_of(&self, literals: &[u8]) -> Option<u64> {
        let mut total_bits = 0_u64;
        let mut all_have_codes = true;
        for literal in literals {
            let length = self.lengths.get(usize::from(*literal))?;
            total_bits += u64::from(*length);
            all_have_codes &= *length > 0;
        }
        all_have_codes.then_some(total_bits)
    }

    /// The bits of the literals counted in `present`, if every one has a code.
    pub(crate) fn bits_of_present(&self, present: &PresentSymbols) -> Option<u64> {
        let mut total_bits = 0;
        let mut all_have_codes = true;
        for key in present.keys() {
            let length = self.lengths.get(symbol_of(*key)).copied().unwrap_or(0);
            total_bits += u64::from(count_of(*key)) * u64::from(length);
            all_have_codes &= length > 0;
        }
        all_have_codes.then_some(total_bits)
    }

    /// The bits of the coded literals.
    #[cfg(test)]
    pub(crate) fn encoded_bits(&self, counts: &[u32; SYMBOL_COUNT]) -> u64 {
        let mut total_bits = 0_u64;
        for (count, length) in counts.iter().zip(&self.lengths) {
            total_bits += u64::from(*count) * u64::from(*length);
        }
        total_bits
    }

    /// The tree description: direct weights or FSE-compressed ones, whichever is shorter.
    pub(crate) fn write_description(&self) -> Option<Vec<u8>> {
        let mut description = Vec::new();
        let mut weights_table = FseEncodeTable::SINGLE_SYMBOL;
        self.describe(&mut weights_table, &mut description)
            .then_some(description)
    }

    /// Writes the tree description alone in `description`, its weights coded by `weights_table`,
    /// which is made theirs; whether there is one.
    pub(crate) fn describe(
        &self,
        weights_table: &mut FseEncodeTable,
        description: &mut Vec<u8>,
    ) -> bool {
        let mut weights = [0_u8; SYMBOL_COUNT];
        let weights = self.written_weights(&mut weights);
        let direct_bytes = 1 + weights.len().div_ceil(2);
        let is_compressed = write_compressed_weights(
            weights,
            &self.written_weight_counts(),
            weights_table,
            description,
        );
        if is_compressed && description.len() < direct_bytes {
            return true;
        }
        write_direct_weights(weights, description) || is_compressed
    }

    /// Weights of symbols 0 to the last present one, the last excluded (it is deduced).
    fn written_weights<'weights>(
        &self,
        weights: &'weights mut [u8; SYMBOL_COUNT],
    ) -> &'weights [u8] {
        let last_present = self.symbols_end.saturating_sub(1);
        let written = weights.get_mut(..last_present).unwrap_or_default();
        for (weight, length) in written.iter_mut().zip(&self.lengths) {
            *weight = if *length == 0 {
                0
            } else {
                self.code_bits + 1 - length
            };
        }
        written
    }

    /// How many of the written weights have each value.
    fn written_weight_counts(&self) -> [u32; WEIGHT_SYMBOL_COUNT] {
        let mut counts = [0; WEIGHT_SYMBOL_COUNT];
        let mut present_count = 0;
        for length in 1..=self.code_bits {
            let symbols = self.symbols_by_length.get(usize::from(length));
            let symbols = symbols.copied().unwrap_or(0);
            let weight = usize::from(self.code_bits + 1 - length);
            if let Some(count) = counts.get_mut(weight) {
                *count = symbols;
            }
            present_count += symbols;
        }
        let last_present = self.symbols_end.saturating_sub(1);
        let last_length = self.lengths.get(last_present).copied().unwrap_or(0);
        let last_weight = usize::from(self.code_bits + 1 - last_length);
        if let Some(count) = counts.get_mut(last_weight) {
            *count = count.saturating_sub(1);
        }
        let [absent_count, ..] = &mut counts;
        *absent_count = on_32_bits(last_present + 1).saturating_sub(present_count);
        counts
    }

    /// Appends `literals` to `output` as one stream, the last literal first, so that the
    /// decoder reading backward gets them in order (written in place), through a writer over
    /// room sized to the stream's largest size, which stays in registers (the growing writer
    /// tested its room at every flush; Huffman literals are a tenth of the time on general
    /// data). The growing writer stays as the path of a room that would not hold the stream,
    /// which the bound rules out.
    pub(crate) fn append_stream(&self, literals: &[u8], output: &mut Vec<u8>) {
        self.append_stream_by(HuffmanEncodeTable::write_in_room, literals, output);
    }

    /// As [`HuffmanEncodeTable::append_stream`], by the writer that costs the least for this many
    /// literals: the same bytes.
    pub(crate) fn append_stream_of_a_block(&self, literals: &[u8], output: &mut Vec<u8>) {
        #[cfg(all(target_arch = "x86_64", feature = "std"))]
        if literals.len() < FEWEST_LITERALS_FOR_CODES_AS_WORDS {
            self.append_stream_by(HuffmanEncodeTable::write_in_room_anywhere, literals, output);
            return;
        }
        self.append_stream(literals, output);
    }

    /// Appends the stream that `write_in_room` writes in a room of the stream's largest size.
    fn append_stream_by(
        &self,
        write_in_room: fn(&HuffmanEncodeTable, &[u8], &mut [u8]) -> Option<usize>,
        literals: &[u8],
        output: &mut Vec<u8>,
    ) {
        let stream_start = output.len();
        let room_end = stream_start.saturating_add(largest_stream_bytes(literals.len()));
        output.resize(room_end, 0);
        let room = output.get_mut(stream_start..);
        let written_bytes = room.and_then(|room| write_in_room(self, literals, room));
        if let Some(stream_bytes) = written_bytes {
            output.truncate(stream_start + stream_bytes);
            return;
        }
        output.truncate(stream_start);
        let mut writer = BitWriter::appending_to(core::mem::take(output), literals.len());
        self.write_codes(&mut writer, literals);
        *output = writer.finish_with_end_mark();
    }

    /// Writes the stream of `literals` and its end mark in `room`; returns its bytes, `None` if it lacks
    /// room.
    fn write_in_room(&self, literals: &[u8], room: &mut [u8]) -> Option<usize> {
        #[cfg(all(target_arch = "x86_64", feature = "std"))]
        if let Some(vectors) = crate::processor::vectors() {
            return (vectors.write_stream)(&self.fields, literals, room);
        }
        self.write_in_room_anywhere(literals, room)
    }

    /// As [`HuffmanEncodeTable::write_in_room`], by the writer of every processor.
    fn write_in_room_anywhere(&self, literals: &[u8], room: &mut [u8]) -> Option<usize> {
        let mut writer = SliceBitWriter::new(room);
        self.write_codes(&mut writer, literals);
        writer.finish_with_end_mark()
    }

    /// The codes of `literals`, the last first, five to a flushed group.
    #[inline]
    fn write_codes(&self, writer: &mut impl BitSink, literals: &[u8]) {
        let (first_literals, groups) = literals.as_rchunks::<LITERALS_PER_FLUSH>();
        for group in groups.iter().rev() {
            writer.append(self.codes_of(group));
            writer.flush();
        }
        writer.append(self.codes_of(first_literals));
        writer.flush();
    }

    /// The codes of at most five literals, that of the last in the lowest bits.
    #[inline]
    fn codes_of(&self, literals: &[u8]) -> BitRun {
        let mut bits = 0_u64;
        let mut field_sum = 0;
        for literal in literals {
            let field = self.fields.get(usize::from(*literal)).copied().unwrap_or(0);
            // A shift takes its count from the lowest bits, where the length is; the lengths add up
            // below the codes, whose sum is left out at the end.
            bits = bits.wrapping_shl(field) | u64::from(field >> u8::BITS);
            field_sum += field;
        }
        BitRun {
            bits,
            bit_count: field_sum & u32::from(u8::MAX),
        }
    }

    /// The stream of `literals` through the growing writer, the sliced one's reference.
    #[cfg(test)]
    fn write_stream_growing(&self, literals: &[u8]) -> Vec<u8> {
        let mut writer = BitWriter::appending_to(Vec::new(), literals.len());
        self.write_codes(&mut writer, literals);
        writer.finish_with_end_mark()
    }

    /// `literals` as one stream on its own, for the decoder's tests.
    #[cfg(test)]
    pub(crate) fn write_stream(&self, literals: &[u8]) -> Vec<u8> {
        let mut stream = Vec::new();
        self.append_stream(literals, &mut stream);
        stream
    }
}

/// Writes the codes of the literals, the last first, and the end mark; returns the stream's bytes, `None`
/// if it lacks room. The codes are given as [`HuffmanEncodeTable`] keeps them.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
pub(crate) type WriteStream = fn(&[u32; SYMBOL_COUNT], &[u8], &mut [u8]) -> Option<usize>;

/// The stream [`HuffmanEncodeTable::write_codes`] writes, for a processor with BMI2. Each code is at the top
/// of a word with its length at the bottom: to put it over those before it takes one shift and one `or`,
/// where the usual way takes two shifts. The lengths go down with the codes, and never leave the lowest
/// eight bits, which five codes do not reach.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
pub(crate) fn write_stream_with_bmi2(
    fields: &[u32; SYMBOL_COUNT],
    literals: &[u8],
    room: &mut [u8],
) -> Option<usize> {
    const LENGTH_MASK: u32 = 0xFF;
    let mut codes = [0_u64; SYMBOL_COUNT];
    for (code, field) in codes.iter_mut().zip(fields) {
        let length = field & LENGTH_MASK;
        // In two shifts: a symbol without a code has a length of 0.
        let at_the_top = (u64::from(field >> u8::BITS) << 1).wrapping_shl(63 - length);
        *code = at_the_top | u64::from(length);
    }
    let run_of = |group: &[u8]| {
        let mut bits = 0_u64;
        let mut lengths = 0;
        for literal in group.iter().rev() {
            let code = codes.get(usize::from(*literal)).copied().unwrap_or(0);
            let length = on_32_bits_of(code);
            bits = bits.wrapping_shr(length) | code;
            lengths += length & LENGTH_MASK;
        }
        BitRun {
            bits: (bits >> 1).wrapping_shr(63 - lengths),
            bit_count: lengths,
        }
    };
    let mut writer = SliceBitWriter::new(room);
    let (first_literals, groups) = literals.as_rchunks::<LITERALS_PER_FLUSH>();
    for group in groups.iter().rev() {
        writer.append(run_of(group));
        writer.flush();
    }
    writer.append(run_of(first_literals));
    writer.flush();
    writer.finish_with_end_mark()
}

/// The low half of a word: the count of a shift reads its six lowest bits.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[inline]
fn on_32_bits_of(word: u64) -> u32 {
    u32::try_from(word & u64::from(u32::MAX)).unwrap_or(0)
}

/// How many symbols have each code length, in two registers: in memory each count waits for the one
/// before it, as neighbours often have the same length.
#[derive(Debug, Clone, Copy, Default)]
struct CountsByLength {
    /// Lengths 0 to 5.
    short: u64,
    /// Lengths 6 to 11.
    long: u64,
}

impl CountsByLength {
    /// The bits of each count: enough for 256 symbols.
    const COUNT_BITS: u32 = 10;
    const COUNT_MASK: u64 = (1 << CountsByLength::COUNT_BITS) - 1;
    const SHORT_LENGTHS: u8 = 6;

    /// Counts a symbol of this `length`; returns how many were counted before it.
    #[inline]
    fn add(&mut self, length: u8) -> u32 {
        let is_short = length < CountsByLength::SHORT_LENGTHS;
        let place = u32::from(length % CountsByLength::SHORT_LENGTHS) * CountsByLength::COUNT_BITS;
        let counts = select_unpredictable(is_short, self.short, self.long);
        self.short += u64::from(is_short) << place;
        self.long += u64::from(!is_short) << place;
        let count = (counts >> place) & CountsByLength::COUNT_MASK;
        u32::try_from(count).unwrap_or(0)
    }

    /// The count of each length.
    fn counts(self) -> [u32; LENGTH_SLOTS] {
        let mut lengths = 0_u8..;
        let mut counts = self;
        [(); LENGTH_SLOTS].map(|()| lengths.next().map_or(0, |length| counts.add(length)))
    }
}

/// The first table row of each code length (indexed by the length): the rows go to the
/// longest codes first.
fn first_rows_by_length(
    symbols_by_length: &[u32; LENGTH_SLOTS],
    code_bits: u8,
) -> [u32; LENGTH_SLOTS] {
    let mut first_rows = [0_u32; LENGTH_SLOTS];
    let mut next_row = 0_u32;
    for weight in 1..=code_bits {
        let length = usize::from(code_bits + 1 - weight);
        if let Some(first_row) = first_rows.get_mut(length) {
            *first_row = next_row;
        }
        let symbols = symbols_by_length.get(length).copied().unwrap_or(0);
        next_row += symbols << (weight - 1);
    }
    first_rows
}

/// Code lengths 0 to the format's largest, each with its slot.
const LENGTH_SLOTS: usize = LARGEST_CODE_BITS_IN_FRAME as usize + 1;

/// The largest stream of `literal_count` literals: every code at the largest length, then
/// the slack of its end.
fn largest_stream_bytes(literal_count: usize) -> usize {
    let largest_code_bits = usize::from(LARGEST_CODE_BITS_IN_FRAME);
    literal_count
        .saturating_mul(largest_code_bits)
        .div_ceil(BITS_PER_BYTE)
        .saturating_add(STREAM_SLACK_BYTES)
}

/// Writes `weights` alone in `description`, two a byte; whether they are few enough.
fn write_direct_weights(weights: &[u8], description: &mut Vec<u8>) -> bool {
    if weights.len() > LARGEST_DIRECT_WEIGHT_COUNT {
        return false;
    }
    let Ok(header) = u8::try_from(DIRECT_WEIGHTS_COUNT_OFFSET + weights.len()) else {
        return false;
    };
    description.clear();
    description.push(header);
    for pair in weights.chunks(2) {
        let high = pair.first().copied().unwrap_or(0);
        let low = pair.get(1).copied().unwrap_or(0);
        description.push((high << 4) | low);
    }
    true
}

/// Room for 255 weights of 6 bits, two states and the slack of a flush.
const WEIGHTS_STREAM_ROOM_BYTES: usize = 256;

/// Writes `weights` alone in `description`, `counts` telling how many have each value: a size, a
/// distribution, then two interleaved states over one table. Whether they can be written so, in at
/// most 127 bytes.
fn write_compressed_weights(
    weights: &[u8],
    counts: &[u32; WEIGHT_SYMBOL_COUNT],
    table: &mut FseEncodeTable,
    description: &mut Vec<u8>,
) -> bool {
    let present = counts.iter().filter(|count| **count > 0).count();
    if weights.len() < 2 || present < 2 {
        return false;
    }
    let distribution = normalize_counts(counts, FseAlphabet::HuffmanWeights.largest_accuracy_log());
    table.set_distribution(&distribution);
    description.clear();
    // The size of what follows, once it is known.
    description.push(0);
    append_distribution(&distribution, description);
    let stream_start = description.len();
    description.resize(stream_start + WEIGHTS_STREAM_ROOM_BYTES, 0);
    let room = description.get_mut(stream_start..).unwrap_or_default();
    let Some(stream_bytes) = write_weights_stream(table, weights, room) else {
        return false;
    };
    description.truncate(stream_start + stream_bytes);
    let size = description.len() - 1;
    let header = u8::try_from(size).ok();
    let header = header.filter(|_| size <= LARGEST_COMPRESSED_WEIGHTS_BYTES);
    if let (Some(header), Some(slot)) = (header, description.first_mut()) {
        *slot = header;
    }
    header.is_some()
}

/// Weights written between two flushes, as pairs: 8 of at most 6 bits.
const WEIGHT_PAIRS_PER_FLUSH: usize = 4;

/// The stream of `weights` at the start of `room`; its length. It is written so that the decoder
/// runs out of bits exactly after the second-to-last weight (RFC 8878, 4.2.1.2).
fn write_weights_stream(table: &FseEncodeTable, weights: &[u8], room: &mut [u8]) -> Option<usize> {
    let mut writer = SliceBitWriter::new(room);
    let (earlier, &[second_to_last, last]) = weights.split_last_chunk::<2>()?;
    // Each state writes the weights at even indices, or at odd ones: the last two weights start
    // them.
    let (pairs, unpaired) = earlier.as_chunks::<2>();
    let (mut even_state, mut odd_state) = if unpaired.is_empty() {
        (
            table.initial_state(second_to_last),
            table.initial_state(last),
        )
    } else {
        (
            table.initial_state(last),
            table.initial_state(second_to_last),
        )
    };
    for weight in unpaired {
        even_state = table.encode(&mut writer, even_state, *weight);
    }
    writer.flush();
    for group in pairs.rchunks(WEIGHT_PAIRS_PER_FLUSH) {
        for [even_weight, odd_weight] in group.iter().rev() {
            odd_state = table.encode(&mut writer, odd_state, *odd_weight);
            even_state = table.encode(&mut writer, even_state, *even_weight);
        }
        writer.flush();
    }
    // The decoder reads the even state first, so it is written last.
    table.write_final_state(&mut writer, odd_state);
    table.write_final_state(&mut writer, even_state);
    writer.finish_with_end_mark()
}

/// The code lengths of `counts`, at most `largest_bits`.
#[cfg(test)]
fn limited_code_lengths(counts: &[u32; SYMBOL_COUNT], largest_bits: u8) -> [u8; SYMBOL_COUNT] {
    let mut present = PresentSymbols::default();
    present.set_counts(counts);
    present.limited_code_lengths(largest_bits)
}

/// A symbol's sort key holds its count above its byte value, in this many bits.
const SYMBOL_KEY_BITS: u32 = u8::BITS;
/// Counts below this have a bucket each; those above share one per quarter of a power of two.
const COUNTS_WITH_A_BUCKET: u32 = 128;
const QUARTER_BITS: u32 = 2;
/// Room for the counts of the largest block, 2^17, and for one more start.
const COUNT_BUCKETS: usize = 256;

/// The byte values that have a count, in order: a small frame has about forty of the 256, which
/// everything after reads alone.
#[derive(Debug)]
pub(crate) struct PresentSymbols {
    /// A sort key each.
    keys: [u64; SYMBOL_COUNT],
    /// The same keys, by count then by byte value, once they are sorted.
    sorted_keys: [u64; SYMBOL_COUNT],
    symbol_count: usize,
}

const COUNTS_IN_A_MASK: usize = 64;
/// Brings the lowest bit of each of eight bytes to the highest byte, that of the first byte the lowest.
const GATHER_LOW_BITS: u64 = 0x0102_0408_1020_4080;

/// A bit for each count that is not 0, the first the lowest: where they are is no pattern the processor can
/// guess, and most of the 256 are 0.
fn mask_of_the_present(counts: &[u32; COUNTS_IN_A_MASK]) -> u64 {
    let are_present = counts.map(|count| u8::from(count > 0));
    let (eights, _) = are_present.as_chunks::<8>();
    let mut mask = 0;
    for eight in eights.iter().rev() {
        let bits =
            u64::from_le_bytes(*eight).wrapping_mul(GATHER_LOW_BITS) >> (u64::BITS - u8::BITS);
        mask = (mask << u8::BITS) | bits;
    }
    mask
}

impl Default for PresentSymbols {
    fn default() -> PresentSymbols {
        PresentSymbols {
            keys: [0; SYMBOL_COUNT],
            sorted_keys: [0; SYMBOL_COUNT],
            symbol_count: 0,
        }
    }
}

impl PresentSymbols {
    /// Lists the symbols of `counts`.
    pub(crate) fn set_counts(&mut self, counts: &[u32; SYMBOL_COUNT]) {
        self.symbol_count = 0;
        let (groups, _) = counts.as_chunks::<COUNTS_IN_A_MASK>();
        for (group_start, group) in (0_u32..).step_by(COUNTS_IN_A_MASK).zip(groups) {
            let mut present = mask_of_the_present(group);
            while present != 0 {
                let symbol = group_start + present.trailing_zeros();
                present &= present - 1;
                let count = counts.get(symbol as usize).copied().unwrap_or(0);
                if let Some(key) = self.keys.get_mut(self.symbol_count) {
                    *key = (u64::from(count) << SYMBOL_KEY_BITS) | u64::from(symbol);
                    self.symbol_count += 1;
                }
            }
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.symbol_count
    }

    /// The last symbol, 0 without any.
    pub(crate) fn last_symbol(&self) -> usize {
        self.keys().last().map_or(0, |key| symbol_of(*key))
    }

    /// `sum(count * log2(total / count))` over the symbols, whose counts add up to `total`, in
    /// [`crate::cost::COST_UNITS_PER_BIT`]: the fewest bits any prefix code spends on them.
    pub(crate) fn entropy_units(&self, total: usize) -> u64 {
        let counts_terms: u64 = self
            .keys()
            .iter()
            .map(|key| entropy_term(count_of(*key)))
            .sum();
        entropy_term(on_32_bits(total)).saturating_sub(counts_terms)
    }

    fn keys(&self) -> &[u64] {
        self.keys.get(..self.symbol_count).unwrap_or_default()
    }

    fn symbols(&self) -> impl Iterator<Item = usize> + Clone {
        self.keys().iter().map(|key| symbol_of(*key))
    }

    /// Optimal code lengths (Huffman), then lengthened where they pass `largest_bits`.
    fn limited_code_lengths(&mut self, largest_bits: u8) -> [u8; SYMBOL_COUNT] {
        let sorted_keys = self.sort_by_count();
        let mut lengths = lengths_of_sorted(sorted_keys);
        limit_lengths(&mut lengths, sorted_keys, largest_bits);
        lengths
    }

    /// The keys by count then by byte value.
    ///
    /// Most counts are small and few are alike: buckets place nearly every symbol at once, and what
    /// is left out of order is next to its place. A sort by comparisons took 3 % of the time of
    /// frames of 16 KB.
    fn sort_by_count(&mut self) -> &[u64] {
        let keys = self.keys.get(..self.symbol_count).unwrap_or_default();
        let mut bucket_ends = [0_u16; COUNT_BUCKETS];
        let mut last_bucket = 0;
        for key in keys {
            let bucket = count_bucket(count_of(*key));
            last_bucket = last_bucket.max(bucket);
            if let Some(end) = bucket_ends.get_mut(bucket) {
                *end += 1;
            }
        }
        let mut keys_before = 0;
        for end in bucket_ends.iter_mut().take(last_bucket + 1) {
            keys_before += *end;
            *end = keys_before;
        }
        // From the last symbol to the first, each bucket filled from its end: equal counts stay in
        // the order of the symbols.
        for key in keys.iter().rev() {
            if let Some(end) = bucket_ends.get_mut(count_bucket(count_of(*key))) {
                *end -= 1;
                if let Some(place) = self.sorted_keys.get_mut(usize::from(*end)) {
                    *place = *key;
                }
            }
        }
        let sorted_keys = self.sorted_keys.get_mut(..keys.len()).unwrap_or_default();
        insert_in_order(sorted_keys);
        sorted_keys
    }
}

/// The count of a sort key.
#[inline]
fn count_of(key: u64) -> u32 {
    u32::try_from(key >> SYMBOL_KEY_BITS).unwrap_or(u32::MAX)
}

/// The symbols present, by count then by byte value, as keys in `keys`.
#[cfg(test)]
#[allow(clippy::indexing_slicing, reason = "at most 256 symbols")]
fn sort_by_count<'keys>(
    counts: &[u32; SYMBOL_COUNT],
    keys: &'keys mut [u64; SYMBOL_COUNT],
) -> &'keys [u64] {
    let mut present = PresentSymbols::default();
    present.set_counts(counts);
    let sorted_keys = present.sort_by_count();
    let kept_keys = &mut keys[..sorted_keys.len()];
    kept_keys.copy_from_slice(sorted_keys);
    kept_keys
}

/// The bucket of a count, larger for a larger count or the same.
#[inline]
fn count_bucket(count: u32) -> usize {
    let bucket = if count < COUNTS_WITH_A_BUCKET {
        count
    } else {
        let power = count.ilog2();
        let quarter = (count >> (power - QUARTER_BITS)) & ((1 << QUARTER_BITS) - 1);
        let first_power = COUNTS_WITH_A_BUCKET.ilog2();
        COUNTS_WITH_A_BUCKET + ((power - first_power) << QUARTER_BITS) + quarter
    };
    usize::try_from(bucket)
        .unwrap_or(COUNT_BUCKETS)
        .min(COUNT_BUCKETS - 1)
}

/// Sorts keys that are nearly so: each moves down past the few larger ones before it.
fn insert_in_order(keys: &mut [u64]) {
    for end in 1..keys.len() {
        let mut place = end;
        while place > 0 && keys.get(place - 1) > keys.get(place) {
            keys.swap(place - 1, place);
            place -= 1;
        }
    }
}

/// The symbol of a sort key.
#[inline]
fn symbol_of(key: u64) -> usize {
    let [symbol, ..] = key.to_le_bytes();
    usize::from(symbol)
}

/// Code lengths of an optimal prefix code for `counts`.
#[cfg(test)]
fn huffman_code_lengths(counts: &[u32; SYMBOL_COUNT]) -> [u8; SYMBOL_COUNT] {
    lengths_of_sorted(sort_by_count(counts, &mut [0; SYMBOL_COUNT]))
}

/// The leaves of a tree for the literals of a small frame, and the room of its nodes; those of any
/// tree.
const FEW_LEAVES: usize = 64;
const NODES_OF_FEW_LEAVES: usize = nodes_of(FEW_LEAVES);
const LARGEST_NODE_COUNT: usize = nodes_of(SYMBOL_COUNT);

/// The leaves, two nodes heavier than all after them, the merged nodes, and one like them.
const fn nodes_of(leaf_count: usize) -> usize {
    2 * leaf_count + 2 + NODES_AFTER_LEAVES - 1
}

/// The two lightest nodes may be looked for past the last leaf.
const NODES_AFTER_LEAVES: usize = 2;

/// Code lengths of an optimal prefix code, by the two-queue construction over the symbols
/// sorted by count, then by byte value, in fixed arrays (no allocation).
fn lengths_of_sorted(sorted_keys: &[u64]) -> [u8; SYMBOL_COUNT] {
    if sorted_keys.len() <= FEW_LEAVES {
        CodeTree::<NODES_OF_FEW_LEAVES>::over(sorted_keys).code_lengths(sorted_keys)
    } else {
        CodeTree::<LARGEST_NODE_COUNT>::over(sorted_keys).code_lengths(sorted_keys)
    }
}

/// The tree of the two-queue construction: the leaves sorted by weight, then each
/// merged node, lighter ones first; every node but the root has a parent, after it. The nodes
/// that end both queues, or are not merged yet, are heavier than the others: which queue has the
/// lightest is then one comparison, whose answer is used in arithmetic, as no processor guesses it.
struct CodeTree<const NODE_COUNT: usize> {
    /// The weights add up to the literals of a block, at most 2^17, or to the samples of a
    /// dictionary: past 2^32 bytes of them the code is still one, no longer the shortest.
    weights: [u32; NODE_COUNT],
    parents: [u16; NODE_COUNT],
    leaf_count: usize,
    next_leaf: usize,
    next_merged: usize,
}

/// The weight of a node that is not there, and the largest of one that is.
const NO_NODE_WEIGHT: u32 = u32::MAX;
const LARGEST_WEIGHT: u32 = NO_NODE_WEIGHT - 1;

impl<const NODE_COUNT: usize> CodeTree<NODE_COUNT> {
    fn over(sorted_keys: &[u64]) -> CodeTree<NODE_COUNT> {
        let mut tree = CodeTree {
            weights: [NO_NODE_WEIGHT; NODE_COUNT],
            parents: [0; NODE_COUNT],
            leaf_count: sorted_keys.len(),
            next_leaf: 0,
            next_merged: sorted_keys.len() + NODES_AFTER_LEAVES,
        };
        for (weight, key) in tree.weights.iter_mut().zip(sorted_keys) {
            *weight = count_of(*key).min(LARGEST_WEIGHT);
        }
        tree.merge_all();
        tree
    }

    /// The merged nodes, the root last.
    fn merged_nodes(&self) -> Range<usize> {
        let first = self.leaf_count + NODES_AFTER_LEAVES;
        first..first + self.leaf_count.saturating_sub(1)
    }

    /// Merges the two lightest nodes until one root is left.
    fn merge_all(&mut self) {
        for merged in self.merged_nodes() {
            let next_leaf = self.next_leaf;
            let next_merged = self.next_merged;
            let [first_leaf, second_leaf] = self.two_weights_at(next_leaf);
            let [first_merged, second_merged] = self.two_weights_at(next_merged);
            // Both queues are sorted: the two lightest nodes are the first of each unless the second of
            // one is lighter than the first of the other, the leaf when they are as light.
            let are_leaves = second_leaf <= first_merged;
            let are_merged = second_merged < first_leaf;
            let other = select_unpredictable(are_leaves, second_leaf, first_merged);
            let one = select_unpredictable(are_merged, second_merged, first_leaf);
            if let Some(weight) = self.weights.get_mut(merged) {
                *weight = one.saturating_add(other).min(LARGEST_WEIGHT);
            }
            // The nodes not taken get their parent later, over this one.
            let merged_index = u16::try_from(merged).unwrap_or(u16::MAX);
            for first_child in [next_leaf, next_merged] {
                if let Some(parents) = self.two_parents_at(first_child) {
                    *parents = [merged_index; 2];
                }
            }
            let leaves_taken = 1 + usize::from(are_leaves) - usize::from(are_merged);
            self.next_leaf = next_leaf + leaves_taken;
            self.next_merged = next_merged + 2 - leaves_taken;
        }
    }

    #[inline]
    fn two_weights_at(&self, node: usize) -> [u32; 2] {
        let weights = self.weights.get(node..).and_then(<[u32]>::first_chunk);
        weights.copied().unwrap_or([NO_NODE_WEIGHT; 2])
    }

    #[inline]
    fn two_parents_at(&mut self, node: usize) -> Option<&mut [u16; 2]> {
        self.parents.get_mut(node..)?.first_chunk_mut()
    }

    /// The depth of each leaf, at its symbol. A parent comes after its children, so that every
    /// node, taken from the root down, finds its parent's depth set: one pass, where walking up
    /// from each leaf showed on small inputs.
    fn code_lengths(&self, sorted_keys: &[u64]) -> [u8; SYMBOL_COUNT] {
        let mut depths = [0_u8; NODE_COUNT];
        let merged_nodes = self.merged_nodes();
        let below_root = merged_nodes.start..merged_nodes.end.saturating_sub(1);
        for node in below_root.rev() {
            let depth = self.depth_below_parent(node, &depths);
            if let Some(slot) = depths.get_mut(node) {
                *slot = depth;
            }
        }
        let mut lengths = [0_u8; SYMBOL_COUNT];
        if self.leaf_count < 2 {
            return lengths;
        }
        for (leaf, key) in sorted_keys.iter().enumerate() {
            if let Some(length) = lengths.get_mut(symbol_of(*key)) {
                *length = self.depth_below_parent(leaf, &depths);
            }
        }
        lengths
    }

    #[inline]
    fn depth_below_parent(&self, node: usize, depths: &[u8; NODE_COUNT]) -> u8 {
        let parent = self.parents.get(node).copied().unwrap_or(0);
        let parent_depth = depths.get(usize::from(parent)).copied().unwrap_or(0);
        parent_depth.saturating_add(1)
    }
}

/// Brings every length to at most `largest_bits` and keeps the code complete: lengths
/// above the limit are cut to it, the excess of the Kraft sum is paid by lengthening the
/// least frequent short codes, and any room left is given back to the most frequent.
fn limit_lengths(lengths: &mut [u8; SYMBOL_COUNT], sorted_keys: &[u64], largest_bits: u8) {
    let longest = lengths.iter().copied().max().unwrap_or(0);
    if longest <= largest_bits {
        return;
    }
    for length in lengths.iter_mut() {
        *length = (*length).min(largest_bits);
    }
    // Kraft sum in units of 2^-largest_bits; a complete code sums to `capacity`.
    let capacity: i64 = 1 << largest_bits;
    let mut kraft_sum = kraft_units(lengths, largest_bits);
    // Only the least frequent of the codes that can still grow is lengthened: those before it have
    // the largest length, and keep it.
    let mut rising_symbols = sorted_keys.iter().map(|key| symbol_of(*key)).peekable();
    while kraft_sum > capacity {
        let Some(symbol) = rising_symbols.peek() else {
            return;
        };
        match lengths.get_mut(*symbol) {
            Some(length) if *length < largest_bits => {
                kraft_sum -= 1 << (largest_bits - *length - 1);
                *length += 1;
            }
            Some(_) | None => {
                rising_symbols.next();
            }
        }
    }
    shorten_into_room(lengths, sorted_keys, capacity - kraft_sum, largest_bits);
}

fn kraft_units(lengths: &[u8; SYMBOL_COUNT], largest_bits: u8) -> i64 {
    let mut sum = 0_i64;
    for length in lengths {
        if *length > 0 {
            sum += 1 << (largest_bits - length);
        }
    }
    sum
}

/// Shortens codes, most frequent first, while the room left allows; ends complete,
/// because the room is a multiple of the smallest step (the longest code's unit).
fn shorten_into_room(
    lengths: &mut [u8; SYMBOL_COUNT],
    sorted_keys: &[u64],
    room: i64,
    largest_bits: u8,
) {
    let mut room_left = room;
    while room_left > 0 {
        let mut shortened = false;
        for key in sorted_keys.iter().rev() {
            let Some(length) = lengths.get_mut(symbol_of(*key)) else {
                continue;
            };
            let gain = 1_i64 << (largest_bits - *length);
            if *length > 1 && gain <= room_left {
                *length -= 1;
                room_left -= gain;
                shortened = true;
                break;
            }
        }
        if !shortened {
            return;
        }
    }
}

/// The stream written in place through the sliced writer.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod sliced_stream_tests {
    use super::{
        HuffmanEncodeTable, LARGEST_CODE_BITS_IN_FRAME, SYMBOL_COUNT, largest_stream_bytes,
    };
    use crate::bit_writer::SliceBitWriter;
    use crate::huffman::{TreeSource, decode_stream, read_tree};

    /// Literals drawn by a xorshift generator, `frequent` of the 256 values ten times more
    /// often than the others.
    fn skewed_literals(count: usize, frequent: u8, seed: u64) -> Vec<u8> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut literals = Vec::with_capacity(count);
        for _ in 0..count {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let draw = state.to_le_bytes();
            let literal = if draw[0] < 230 {
                draw[1] % frequent
            } else {
                draw[1]
            };
            literals.push(literal);
        }
        literals
    }

    fn table_for(literals: &[u8]) -> HuffmanEncodeTable {
        let mut counts = [0_u32; SYMBOL_COUNT];
        for literal in literals {
            counts[usize::from(*literal)] += 1;
        }
        HuffmanEncodeTable::from_counts(&counts)
    }

    /// Counts doubling from one byte value to the next: the rarest values get the longest
    /// codes the frame allows.
    fn deepest_table() -> HuffmanEncodeTable {
        let mut counts = [0_u32; SYMBOL_COUNT];
        for (value, count) in counts.iter_mut().enumerate().take(20) {
            *count = 1 << value;
        }
        HuffmanEncodeTable::from_counts(&counts)
    }

    #[test]
    fn passing_each_field_holds_the_code_above_its_length() {
        let table = table_for(&skewed_literals(5_000, 12, 3));
        for symbol in 0..SYMBOL_COUNT {
            let field = table.fields[symbol];
            assert_eq!(
                field >> u8::BITS,
                u32::from(table.codes[symbol]),
                "{symbol}"
            );
            assert_eq!(field & 0xFF, u32::from(table.lengths[symbol]), "{symbol}");
        }
    }

    #[test]
    fn breaking_a_room_below_the_stream_is_refused_by_the_sliced_writer() {
        let literals = skewed_literals(1_000, 40, 5);
        let table = table_for(&literals);
        let mut room = vec![0_u8; 16];
        let mut writer = SliceBitWriter::new(&mut room);
        table.write_codes(&mut writer, &literals);
        assert_eq!(writer.finish_with_end_mark(), None);
    }

    #[test]
    fn neutral_the_sliced_stream_is_the_growing_writers_byte_for_byte() {
        for (count, frequent, seed) in [(0, 4, 1), (1, 4, 2), (3, 2, 3), (1_000, 12, 4)] {
            let literals = skewed_literals(count, frequent, seed);
            let table = table_for(&skewed_literals(2_000, frequent, seed));
            assert_eq!(
                table.write_stream(&literals),
                table.write_stream_growing(&literals),
                "{count} literals"
            );
        }
    }

    #[test]
    fn inverse_the_decoder_reads_back_every_literal() {
        let literals = skewed_literals(40_000, 20, 9);
        let table = table_for(&literals);
        let description = table.write_description().unwrap();
        let decode_table = read_tree(&description, TreeSource::Frame).unwrap().0;
        let stream = table.write_stream(&literals);
        let mut decoded = vec![0_u8; literals.len()];
        decode_stream(&decode_table, &stream, &mut decoded).unwrap();
        assert_eq!(decoded, literals);
    }

    /// Literals all of the longest code fit the room the bound gives, so the sliced path
    /// is the one taken.
    #[test]
    fn derived_the_room_holds_a_stream_of_the_longest_codes() {
        let table = deepest_table();
        assert_eq!(table.lengths[0], LARGEST_CODE_BITS_IN_FRAME);
        for count in [1, 2, 3, 4, 5, 100, 4_097] {
            let literals = vec![0_u8; count];
            let mut room = vec![0_u8; largest_stream_bytes(count)];
            let mut writer = SliceBitWriter::new(&mut room);
            table.write_codes(&mut writer, &literals);
            let written = writer.finish_with_end_mark();
            assert_eq!(written, Some(table.write_stream_growing(&literals).len()));
        }
    }
}

/// Code lengths and codes in linear passes (small inputs): the same lengths as each leaf
/// walking up to the root, the same codes as one pass per length.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod linear_passes_tests {
    use super::{
        FEW_LEAVES, HuffmanEncodeTable, LARGEST_CODE_BITS_IN_FRAME, PresentSymbols, SYMBOL_COUNT,
        WEIGHT_SYMBOL_COUNT, huffman_code_lengths, limited_code_lengths, sort_by_count, symbol_of,
    };
    use crate::huffman::{TreeSource, decode_stream, read_tree};

    /// Counts drawn by a xorshift generator: `present` byte values, each from 1 to
    /// `largest_count`, so that ties are frequent when `largest_count` is small.
    fn random_counts(present: usize, largest_count: u32, seed: u64) -> [u32; SYMBOL_COUNT] {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut counts = [0_u32; SYMBOL_COUNT];
        for count in counts.iter_mut().take(present) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *count = 1 + u32::try_from(state % u64::from(largest_count)).unwrap();
        }
        counts
    }

    /// The plain rule: leaves sorted as (count, byte value) pairs, the two lightest nodes
    /// merged (a leaf first on a tie), each leaf's depth by walking up.
    fn walked_up_lengths(counts: &[u32; SYMBOL_COUNT]) -> [u8; SYMBOL_COUNT] {
        let mut leaves: Vec<(u64, usize)> = Vec::new();
        for (symbol, count) in counts.iter().enumerate() {
            if *count > 0 {
                leaves.push((u64::from(*count), symbol));
            }
        }
        leaves.sort_unstable();
        let mut weights: Vec<u64> = leaves.iter().map(|(count, _)| *count).collect();
        let mut parents = vec![usize::MAX; 2 * leaves.len()];
        let (mut next_leaf, mut next_merged) = (0, leaves.len());
        let mut take_lightest = |node_weights: &[u64]| {
            let has_leaf = next_leaf < leaves.len();
            let has_merged = next_merged < node_weights.len();
            let is_leaf_lighter =
                has_merged && node_weights[next_leaf] <= node_weights[next_merged];
            if has_leaf && (!has_merged || is_leaf_lighter) {
                next_leaf += 1;
                return next_leaf - 1;
            }
            next_merged += 1;
            next_merged - 1
        };
        while weights.len() + 1 < 2 * leaves.len() {
            let first = take_lightest(&weights);
            let second = take_lightest(&weights);
            parents[first] = weights.len();
            parents[second] = weights.len();
            weights.push(weights[first] + weights[second]);
        }
        let mut lengths = [0_u8; SYMBOL_COUNT];
        for (leaf, (_, symbol)) in leaves.iter().enumerate() {
            let mut depth = 0_u8;
            let mut node = leaf;
            while parents[node] != usize::MAX {
                depth += 1;
                node = parents[node];
            }
            lengths[*symbol] = depth;
        }
        lengths
    }

    /// The codes the plain way: one pass over the 256 lengths per length, longest codes first,
    /// each symbol taking `2^(weight - 1)` rows.
    fn per_length_codes(lengths: &[u8; SYMBOL_COUNT]) -> [u16; SYMBOL_COUNT] {
        let code_bits = lengths.iter().copied().max().unwrap();
        let mut codes = [0_u16; SYMBOL_COUNT];
        let mut next_row = 0_u32;
        for weight in 1..=code_bits {
            let length = code_bits + 1 - weight;
            for symbol in 0..SYMBOL_COUNT {
                if lengths[symbol] == length {
                    codes[symbol] = u16::try_from(next_row >> (weight - 1)).unwrap();
                    next_row += 1 << (weight - 1);
                }
            }
        }
        codes
    }

    /// Counts that grow as the Fibonacci numbers do, which have the longest codes there are, then
    /// `alike` symbols of the first count.
    fn steep_counts(present: usize, fewest: u32, alike: usize) -> [u32; SYMBOL_COUNT] {
        let mut counts = [0_u32; SYMBOL_COUNT];
        let (mut count, mut next_count) = (fewest, fewest);
        for slot in counts.iter_mut().take(present) {
            *slot = count;
            (count, next_count) = (next_count, count + next_count);
        }
        counts[present..present + alike].fill(fewest);
        counts
    }

    /// The plain rule: while the codes cut to the largest length take too much room, the rarest one
    /// that is shorter grows by a bit, looked for from the start each time.
    fn lengthened_by_rescanning(counts: &[u32; SYMBOL_COUNT]) -> [u8; SYMBOL_COUNT] {
        let largest = LARGEST_CODE_BITS_IN_FRAME;
        let mut lengths = huffman_code_lengths(counts).map(|length| length.min(largest));
        let mut symbols: Vec<usize> = (0..SYMBOL_COUNT)
            .filter(|symbol| counts[*symbol] > 0)
            .collect();
        symbols.sort_by_key(|symbol| counts[*symbol]);
        while symbols
            .iter()
            .map(|symbol| 1_u32 << (largest - lengths[*symbol]))
            .sum::<u32>()
            > 1 << largest
        {
            let rarest = symbols.iter().find(|symbol| lengths[**symbol] < largest);
            lengths[*rarest.unwrap()] += 1;
        }
        lengths
    }

    /// No code is given a bit that the plain rule does not give, but for the room left at the end,
    /// which goes to the most frequent.
    #[test]
    fn neutral_the_rarest_codes_grow_as_by_the_plain_rule() {
        for present in 12..=24 {
            for alike in [0, 1, 7, 30, 100] {
                let counts = steep_counts(present, 1, alike);
                let lengths = limited_code_lengths(&counts, LARGEST_CODE_BITS_IN_FRAME);
                let plain = lengthened_by_rescanning(&counts);
                let longer = (0..SYMBOL_COUNT).filter(|symbol| lengths[*symbol] > plain[*symbol]);
                assert_eq!(longer.count(), 0, "{present} symbols and {alike}");
                let rarest = present..present + alike;
                assert_eq!(lengths[rarest.clone()], plain[rarest]);
            }
        }
    }

    /// However many codes pass the largest length, those left are at most that long, and complete.
    #[test]
    fn derived_the_longest_codes_are_cut_to_a_complete_code() {
        for present in 2..=24 {
            for fewest in [1, 2, 5] {
                let counts = steep_counts(present, fewest, 0);
                let lengths = limited_code_lengths(&counts, LARGEST_CODE_BITS_IN_FRAME);
                let coded = lengths.iter().filter(|length| **length > 0);
                let shares = coded.map(|length| 1_u32 << (LARGEST_CODE_BITS_IN_FRAME - length));
                assert_eq!(shares.sum::<u32>(), 1 << 11, "{present} symbols");
            }
        }
    }

    /// Counts of one bucket each, of shared ones and of the largest block, with many equal.
    #[test]
    fn neutral_the_buckets_give_the_order_of_a_sort() {
        for largest_count in [1, 3, 127, 128, 160, 5_000, 131_072] {
            for seed in 0..60 {
                let counts = random_counts(256, largest_count, seed);
                let mut sorted: Vec<(u32, usize)> = counts.iter().copied().zip(0..).collect();
                // One symbol in five is absent.
                let mut thinned = counts;
                for symbol in (0..SYMBOL_COUNT).step_by(5) {
                    thinned[symbol] = 0;
                }
                sorted.retain(|(_, symbol)| symbol % 5 != 0);
                sorted.sort_unstable();
                let mut keys = [0; SYMBOL_COUNT];
                let symbols = sort_by_count(&thinned, &mut keys).iter();
                let symbols: Vec<usize> = symbols.map(|key| symbol_of(*key)).collect();
                let expected: Vec<usize> = sorted.iter().map(|(_, symbol)| *symbol).collect();
                assert_eq!(symbols, expected, "up to {largest_count}, seed {seed}");
            }
        }
    }

    #[test]
    fn passing_depths_from_the_root_are_the_walked_up_depths() {
        for seed in 0..200 {
            let present = 2 + usize::try_from(seed % 255).unwrap();
            let counts = random_counts(present, 1 + u32::try_from(seed).unwrap() * 50, seed);
            assert_eq!(
                huffman_code_lengths(&counts),
                walked_up_lengths(&counts),
                "seed {seed}"
            );
        }
    }

    /// A lone byte value is the root itself: no code, the section is RLE or raw.
    #[test]
    fn breaking_a_lone_byte_gets_no_code_length() {
        let mut counts = [0_u32; SYMBOL_COUNT];
        counts[200] = 4_096;
        assert_eq!(huffman_code_lengths(&counts), [0_u8; SYMBOL_COUNT]);
    }

    /// Ties are broken by byte value as the pairs' sort broke them: equal counts give the
    /// same lengths as the walked-up rule, symbol for symbol.
    #[test]
    fn neutral_tied_counts_keep_the_byte_order_of_the_pairs_sort() {
        for present in [2, 3, 5, 100, 255, 256] {
            let mut counts = [0_u32; SYMBOL_COUNT];
            for count in counts.iter_mut().take(present) {
                *count = 7;
            }
            assert_eq!(
                huffman_code_lengths(&counts),
                walked_up_lengths(&counts),
                "{present} tied values"
            );
        }
    }

    /// A table and a list of symbols that served before give the table of new ones.
    #[test]
    fn neutral_a_kept_table_is_a_new_one() {
        let mut kept = HuffmanEncodeTable::EMPTY;
        let mut present = PresentSymbols::default();
        for seed in 0..100 {
            let alphabet = 2 + usize::try_from(seed * 89 % 255).unwrap();
            let counts = random_counts(alphabet, 1 << (seed % 20), seed);
            kept.set_counts(&counts, &mut present);
            assert_eq!(
                kept,
                HuffmanEncodeTable::from_counts(&counts),
                "seed {seed}"
            );
        }
    }

    /// The counts of the written weights come from those of the lengths: they are what counting the
    /// weights one by one gives.
    #[test]
    fn derived_the_counts_of_the_weights_are_those_of_the_written_ones() {
        for seed in 0..200 {
            let mut counts = random_counts(2 + usize::try_from(seed % 255).unwrap(), 3_000, seed);
            // One symbol in three is absent.
            counts
                .iter_mut()
                .skip(1)
                .step_by(3)
                .for_each(|count| *count = 0);
            counts[0] += 1;
            counts[200] += 1;
            let table = HuffmanEncodeTable::from_counts(&counts);
            let mut weights = [0; SYMBOL_COUNT];
            let mut expected = [0; WEIGHT_SYMBOL_COUNT];
            for weight in table.written_weights(&mut weights) {
                expected[usize::from(*weight)] += 1;
            }
            assert_eq!(table.written_weight_counts(), expected, "seed {seed}");
        }
    }

    /// The tree of a few leaves, in its own room, and the first that needs the larger one.
    #[test]
    fn breaking_a_tree_past_the_small_room_takes_the_larger_one() {
        for present in [FEW_LEAVES - 1, FEW_LEAVES, FEW_LEAVES + 1] {
            for seed in 0..20 {
                let counts = random_counts(present, 500, seed);
                let lengths = huffman_code_lengths(&counts);
                assert_eq!(lengths, walked_up_lengths(&counts), "{present} symbols");
            }
        }
    }

    /// The codes of the one pass, read back through the decoder's table from the tree
    /// description, give every literal back.
    #[test]
    fn inverse_the_decoder_reads_the_one_pass_codes_back() {
        for seed in 1..40 {
            let alphabet = 2 + usize::try_from(seed * 6).unwrap();
            let counts = random_counts(alphabet, 300, seed);
            let table = HuffmanEncodeTable::from_counts(&counts);
            let literals: Vec<u8> = (0..2_000_usize)
                .map(|index| u8::try_from(index % alphabet).unwrap())
                .collect();
            let description = table.write_description().unwrap();
            let decode_table = read_tree(&description, TreeSource::Frame).unwrap().0;
            let stream = table.write_stream(&literals);
            let mut decoded = vec![0_u8; literals.len()];
            decode_stream(&decode_table, &stream, &mut decoded).unwrap();
            assert_eq!(decoded, literals, "seed {seed}");
        }
    }

    /// The one pass gives the codes of the per-length passes, limited lengths included.
    #[test]
    fn derived_the_one_pass_codes_are_the_per_length_codes() {
        for seed in 0..200 {
            let present = 2 + usize::try_from(seed % 255).unwrap();
            let counts = random_counts(present, 1 << (seed % 20), seed);
            let lengths = limited_code_lengths(&counts, LARGEST_CODE_BITS_IN_FRAME);
            let table = HuffmanEncodeTable::from_counts(&counts);
            assert_eq!(table.lengths, lengths, "seed {seed}");
            assert_eq!(table.codes, per_length_codes(&lengths), "seed {seed}");
        }
    }
}

/// The bytes present, listed from masks, and what is counted on them alone.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod present_symbols_tests {
    use super::{
        CountsByLength, HuffmanEncodeTable, LENGTH_SLOTS, PresentSymbols, SYMBOL_COUNT, count_of,
        symbol_of,
    };
    use crate::cost::entropy_term;

    /// Counts with holes of every length, the first and the last bytes among those present or not.
    fn patterns() -> Vec<[u32; SYMBOL_COUNT]> {
        let mut patterns = vec![[0; SYMBOL_COUNT], [1; SYMBOL_COUNT]];
        for alone in [0, 1, 62, 63, 64, 65, 127, 128, 191, 192, 254, 255] {
            let mut counts = [0; SYMBOL_COUNT];
            counts[alone] = 1 << 17;
            patterns.push(counts);
        }
        for step in 2..70 {
            patterns.push(core::array::from_fn(|symbol| {
                let is_present = symbol % step == step / 2 || symbol * symbol % step == 1;
                u32::from(is_present) * u32::try_from(1 + symbol * step % 300).unwrap()
            }));
        }
        patterns
    }

    fn listed(counts: &[u32; SYMBOL_COUNT]) -> PresentSymbols {
        let mut present = PresentSymbols::default();
        present.set_counts(counts);
        present
    }

    #[test]
    fn passing_every_byte_present_is_listed_in_order_with_its_count() {
        for counts in patterns() {
            let expected: Vec<(usize, u32)> = (0..SYMBOL_COUNT)
                .zip(counts)
                .filter(|(_, count)| *count > 0)
                .collect();
            let present = listed(&counts);
            let keys = present.keys().iter();
            let found: Vec<(usize, u32)> =
                keys.map(|key| (symbol_of(*key), count_of(*key))).collect();
            assert_eq!(found, expected);
            assert_eq!(present.len(), expected.len());
            let last = expected.last().map_or(0, |(symbol, _)| *symbol);
            assert_eq!(present.last_symbol(), last);
        }
    }

    /// A byte the table has no code for: no number of bits, whatever the others take.
    #[test]
    fn breaking_a_byte_without_a_code_has_no_price() {
        let mut counts = [0; SYMBOL_COUNT];
        counts[10..14].fill(9);
        let table = HuffmanEncodeTable::from_counts(&counts);
        assert_eq!(table.bits_of_present(&listed(&counts)), Some(4 * 9 * 2));
        counts[200] = 1;
        assert_eq!(table.bits_of_present(&listed(&counts)), None);
    }

    #[test]
    fn neutral_a_list_that_served_before_is_a_new_one() {
        let mut kept = PresentSymbols::default();
        for counts in patterns() {
            kept.set_counts(&counts);
            assert_eq!(kept.keys(), listed(&counts).keys());
        }
    }

    /// The counts come back from the registers, those of 256 symbols of one length too.
    #[test]
    fn inverse_the_symbols_of_each_length_are_counted_back() {
        let mixed: Vec<u8> = (0..256_u32)
            .map(|symbol| u8::try_from(symbol * symbol % 12).unwrap())
            .collect();
        let alike = (0..12).map(|length| vec![length; SYMBOL_COUNT]);
        for lengths in alike.chain([mixed, Vec::new()]) {
            let mut counts = CountsByLength::default();
            let mut expected = [0_u32; LENGTH_SLOTS];
            for length in lengths {
                let slot = &mut expected[usize::from(length)];
                assert_eq!(counts.add(length), *slot, "length {length}");
                *slot += 1;
            }
            assert_eq!(counts.counts(), expected);
        }
    }

    /// Prices and entropies over the bytes present are those over all the 256 counts.
    #[test]
    fn derived_what_is_counted_on_the_bytes_present_is_what_every_count_gives() {
        for counts in patterns() {
            let total: u32 = counts.iter().sum();
            let terms: u64 = counts.iter().map(|count| entropy_term(*count)).sum();
            let present = listed(&counts);
            let expected = entropy_term(total).saturating_sub(terms);
            assert_eq!(present.entropy_units(total as usize), expected);
            if present.len() < 2 {
                continue;
            }
            let table = HuffmanEncodeTable::from_counts(&counts);
            assert!(table.covers(&counts));
            let bits = table.encoded_bits(&counts);
            assert_eq!(table.bits_of_present(&present), Some(bits));
        }
    }
}

/// The stream written with BMI2 against that of the growing writer, on its own path.
#[cfg(all(test, target_arch = "x86_64", feature = "std"))]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod bmi2_tests {
    use super::{HuffmanEncodeTable, SYMBOL_COUNT};

    /// Literals of `symbol_count` symbols, some far more common than others, and their table.
    fn literals_and_table(length: usize, symbol_count: u32) -> (Vec<u8>, HuffmanEncodeTable) {
        let literals: Vec<u8> = (0..u32::try_from(length).unwrap())
            .map(|index| {
                let drawn = index.wrapping_mul(2_654_435_761) >> 16;
                u8::try_from((drawn % symbol_count).min((drawn >> 5) % symbol_count)).unwrap()
            })
            .collect();
        let mut counts = [0_u32; SYMBOL_COUNT];
        for literal in &literals {
            counts[usize::from(*literal)] += 1;
        }
        let table = HuffmanEncodeTable::from_counts(&counts);
        (literals, table)
    }

    #[test]
    fn passing_streams_of_every_length_are_those_of_the_growing_writer() {
        for length in (2..40).chain([1_000, 1_001, 20_000]) {
            let (literals, table) = literals_and_table(length, 250);
            assert!(table.write_stream(&literals) == table.write_stream_growing(&literals));
        }
    }

    #[test]
    fn breaking_a_room_too_small_gives_no_stream() {
        let (literals, table) = literals_and_table(1_000, 100);
        let stream_bytes = table.write_stream(&literals).len();
        for room_bytes in [0, 7, stream_bytes / 2, stream_bytes - 1] {
            let mut room = vec![0; room_bytes];
            assert_eq!(table.write_in_room(&literals, &mut room), None);
        }
    }

    #[test]
    fn neutral_no_literal_is_an_end_mark_alone() {
        let (_, table) = literals_and_table(100, 9);
        assert_eq!(table.write_stream(&[]), [1]);
    }

    #[test]
    fn inverse_a_table_of_two_symbols_writes_a_bit_for_each() {
        let (literals, table) = literals_and_table(80, 2);
        assert_eq!(table.write_stream(&literals).len(), 80 / 8 + 1);
    }

    /// The stream as a block has it written.
    fn stream_of_a_block(table: &HuffmanEncodeTable, literals: &[u8]) -> Vec<u8> {
        let mut stream = Vec::new();
        table.append_stream_of_a_block(literals, &mut stream);
        stream
    }

    #[test]
    fn passing_a_block_has_the_same_stream_whatever_the_writer_its_length_takes() {
        let fewest = super::FEWEST_LITERALS_FOR_CODES_AS_WORDS;
        for length in [0, 1, 5, 300, fewest - 1, fewest, fewest + 1, 4 * fewest] {
            let (literals, table) = literals_and_table(length, 250);
            assert!(
                stream_of_a_block(&table, &literals) == table.write_stream_growing(&literals),
                "{length}"
            );
        }
    }

    #[test]
    fn neutral_a_stream_goes_after_what_the_output_already_holds() {
        let (literals, table) = literals_and_table(300, 90);
        let mut output = vec![7, 7, 7];
        table.append_stream_of_a_block(&literals, &mut output);
        assert_eq!(output[..3], [7, 7, 7]);
        assert!(output[3..] == table.write_stream_growing(&literals));
    }

    #[test]
    fn derived_the_bytes_past_the_stream_are_not_in_it() {
        let (literals, table) = literals_and_table(777, 200);
        let stream = table.write_stream(&literals);
        let mut room = vec![0xEE; stream.len() + 100];
        assert_eq!(
            table.write_in_room(&literals, &mut room),
            Some(stream.len())
        );
        assert!(room[..stream.len()] == stream);
    }
}
