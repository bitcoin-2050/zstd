// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! A backward bit reader for one stream read alone, in which every read waits for the one before.
//!
//! The usual refill moves a position by the bytes read, loads there, then shifts: the next read waits for
//! all of it. Here the place of the next load depends on the refill before, not on what was read since:
//! the load is under way while the reads go on, and joins the bits left with two operations (the refill
//! "variant 4" of Fabian Giesen, "Reading bits in far too many ways", part 2, 2018,
//! fgiesen.wordpress.com; written here for a stream read from its end).

use crate::bits::{BitstreamError, on_32_bits};

const BITS_PER_BYTE: usize = 8;
const CONTAINER_BYTES: usize = 8;
const CONTAINER_BITS: u32 = 64;
/// The bits of a count that a 64-bit shift reads.
const SHIFT_COUNT_MASK: u32 = CONTAINER_BITS - 1;

/// The bits a refill leaves to read, and the most read before the next one: it joins whole bytes, and stops
/// below 64 bits.
pub(crate) const BITS_AFTER_EARLY_REFILL: usize = 56;

/// The bytes of a stream, and the zeros before the first one if it is shorter than a load.
pub(crate) struct PaddedStream<'input> {
    stream: &'input [u8],
    short: [u8; CONTAINER_BYTES],
}

impl<'input> PaddedStream<'input> {
    pub(crate) fn new(stream: &'input [u8]) -> PaddedStream<'input> {
        let mut short = [0; CONTAINER_BYTES];
        let padding_bytes = CONTAINER_BYTES.saturating_sub(stream.len());
        if let Some(place) = short.get_mut(padding_bytes..)
            && place.len() == stream.len()
        {
            place.copy_from_slice(stream);
        }
        PaddedStream { stream, short }
    }

    /// The reader, just below the end mark.
    ///
    /// # Errors
    ///
    /// [`BitstreamError::Empty`] or [`BitstreamError::MissingEndMark`].
    pub(crate) fn reader(&self) -> Result<EarlyBitReader<'_>, BitstreamError> {
        let Some(last_byte) = self.stream.last() else {
            return Err(BitstreamError::Empty);
        };
        if *last_byte == 0 {
            return Err(BitstreamError::MissingEndMark);
        }
        let padding_bytes = CONTAINER_BYTES.saturating_sub(self.stream.len());
        let bytes = if padding_bytes == 0 {
            self.stream
        } else {
            &self.short
        };
        let mark_bits = last_byte.leading_zeros() + 1;
        let first_bit = padding_bytes * BITS_PER_BYTE;
        let mut reader = EarlyBitReader {
            bytes,
            unread_bits: 0,
            position: bytes.len() * BITS_PER_BYTE,
            first_bit,
        };
        reader.unread_bits = reader.load_below(bytes.len()) << mark_bits;
        reader.position -= usize::try_from(mark_bits).unwrap_or(0);
        Ok(reader)
    }
}

/// See the module's documentation.
#[derive(Debug, Clone, Copy)]
pub(crate) struct EarlyBitReader<'input> {
    /// At least a load.
    bytes: &'input [u8],
    /// The next bits, from the most significant down: [`BITS_AFTER_EARLY_REFILL`] of them at least after
    /// a refill, but near the first byte. Those below may be there or not: a refill finds them again.
    unread_bits: u64,
    /// The bits of `bytes` not read at the last refill. It wraps for a stream read past its first bit.
    position: usize,
    /// Where the stream starts in `bytes`.
    first_bit: usize,
}

impl EarlyBitReader<'_> {
    /// The next `bit_count` bits, at least one. Bits before the stream's first one read as zeros.
    #[expect(clippy::inline_always, reason = "part of the Huffman decoding loops")]
    #[inline(always)]
    pub(crate) fn peek_nonzero_bits(&self, bit_count: u32) -> u64 {
        self.unread_bits >> (CONTAINER_BITS - bit_count.max(1))
    }

    /// Consumes the bit count held in the low six bits of `packed_row`. The caller adds the rows up for
    /// the refill.
    #[expect(clippy::inline_always, reason = "part of the Huffman decoding loops")]
    #[inline(always)]
    pub(crate) fn skip_bits_of_packed_count(&mut self, packed_row: u32) {
        self.unread_bits = self.unread_bits.wrapping_shl(packed_row);
    }

    /// Joins the next bytes to the bits left. `packed_counts` is the sum of the rows skipped since the
    /// last refill, [`BITS_AFTER_EARLY_REFILL`] bits at most in all: they add up in its low six bits.
    #[expect(clippy::inline_always, reason = "part of the Huffman decoding loops")]
    #[inline(always)]
    pub(crate) fn refill(&mut self, packed_counts: u32) {
        let bytes_below = self.position.saturating_sub(BITS_AFTER_EARLY_REFILL) / BITS_PER_BYTE;
        let below = self.load_below(bytes_below);
        self.join(below, bytes_below, packed_counts);
    }

    /// [`EarlyBitReader::refill`] where there is a whole load below ([`EarlyBitReader::whole_refills`]).
    #[expect(clippy::inline_always, reason = "part of the Huffman decoding loops")]
    #[inline(always)]
    pub(crate) fn refill_whole(&mut self, packed_counts: u32) {
        let bytes_below = self.position.wrapping_sub(BITS_AFTER_EARLY_REFILL) / BITS_PER_BYTE;
        let below = self
            .bytes
            .get(..bytes_below)
            .and_then(<[u8]>::last_chunk::<CONTAINER_BYTES>)
            .map_or(0, |bytes| u64::from_le_bytes(*bytes));
        self.join(below, bytes_below, packed_counts);
    }

    /// Joins `below`, the load that ends after `bytes_below`, where the bits left end.
    #[expect(clippy::inline_always, reason = "part of the Huffman decoding loops")]
    #[inline(always)]
    fn join(&mut self, below: u64, bytes_below: usize, packed_counts: u32) {
        // The last refill left the bits down to `bytes_below`. The shift reads the low six bits of the
        // difference, the only ones that the sum of the rows has right.
        let loaded_bits = on_32_bits(self.position.wrapping_sub(bytes_below * BITS_PER_BYTE));
        self.unread_bits |= below.wrapping_shr(loaded_bits.wrapping_sub(packed_counts));
        let read_bits = usize::try_from(packed_counts & SHIFT_COUNT_MASK).unwrap_or(0);
        self.position = self.position.wrapping_sub(read_bits);
    }

    /// The eight bytes before `end`, zeros in the place of those before the first.
    #[expect(clippy::inline_always, reason = "part of the Huffman decoding loops")]
    #[inline(always)]
    fn load_below(&self, end: usize) -> u64 {
        let start = end.saturating_sub(CONTAINER_BYTES);
        let loaded = self
            .bytes
            .get(start..)
            .and_then(<[u8]>::first_chunk::<CONTAINER_BYTES>)
            .map_or(0, |bytes| u64::from_le_bytes(*bytes));
        // In two shifts: with no byte before the end, there are 64 bits past it.
        let bytes_past_end = CONTAINER_BYTES - (end - start);
        let half_shift = u32::try_from(bytes_past_end * BITS_PER_BYTE / 2).unwrap_or(0);
        (loaded << half_shift) << half_shift
    }

    /// How many times [`EarlyBitReader::refill_whole`] may be called before a load would pass the first
    /// byte.
    pub(crate) fn whole_refills(&self) -> usize {
        let bits_below = self
            .position
            .saturating_sub(BITS_AFTER_EARLY_REFILL + CONTAINER_BYTES * BITS_PER_BYTE);
        bits_below / BITS_AFTER_EARLY_REFILL
    }

    /// True when every bit of the stream has been read, and no bit before it. Asked after a refill.
    pub(crate) fn is_exactly_consumed(&self) -> bool {
        self.position == self.first_bit
    }
}

/// The reader against the usual one, and against the bits that were written.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod tests {
    use super::{BITS_AFTER_EARLY_REFILL, BITS_PER_BYTE, CONTAINER_BYTES, PaddedStream};
    use crate::bit_writer::BitWriter;
    use crate::bits::{BackwardBitReader, BitstreamError};

    /// Bytes that do not repeat, the last one with its end mark at any of its bits.
    fn stream(length: usize, seed: u32) -> Vec<u8> {
        let mut state = u64::from(seed) | 1;
        let mut bytes: Vec<u8> = (0..length)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state.to_le_bytes()[3]
            })
            .collect();
        let end_mark = 1 << (seed % 8);
        let last_byte = bytes.last_mut().unwrap();
        *last_byte = (*last_byte & (end_mark - 1)) | end_mark;
        bytes
    }

    /// The bits of `stream` below its end mark.
    fn bits_of(stream: &[u8]) -> usize {
        let last_byte = stream.last().unwrap();
        stream.len() * BITS_PER_BYTE - 1 - usize::try_from(last_byte.leading_zeros()).unwrap()
    }

    /// Five reads of 1 to 11 bits, as many as a group of literals.
    fn counts(turn: u32) -> [u32; 5] {
        [3, 11, 1, 7, 10].map(|count| 1 + (count + turn) % 11)
    }

    #[test]
    fn passing_every_read_is_that_of_the_usual_reader() {
        for length in 1..80 {
            for seed in 0..16 {
                let bytes = stream(length, seed);
                let padded = PaddedStream::new(&bytes);
                let mut early = padded.reader().unwrap();
                let mut usual = BackwardBitReader::new(&bytes).unwrap();
                // Past the first bit too, where both read zeros.
                for turn in 0..u32::try_from(length / 4 + 2).unwrap() {
                    for count in counts(turn) {
                        let expected = usual.peek_nonzero_bits(count);
                        assert_eq!(early.peek_nonzero_bits(count), expected, "{length} bytes");
                        usual.skip_bits(count);
                        early.skip_bits_of_packed_count(count);
                    }
                    usual.refill();
                    early.refill(counts(turn).iter().sum());
                    let is_consumed = usual.is_exactly_consumed();
                    assert_eq!(early.is_exactly_consumed(), is_consumed, "{length} bytes");
                }
            }
        }
    }

    #[test]
    fn breaking_a_stream_without_an_end_mark_has_no_reader() {
        let refusal_of = |bytes: &[u8]| PaddedStream::new(bytes).reader().err();
        assert_eq!(refusal_of(&[]), Some(BitstreamError::Empty));
        for length in 1..20 {
            let mut bytes = stream(length, 3);
            *bytes.last_mut().unwrap() = 0;
            assert_eq!(refusal_of(&bytes), Some(BitstreamError::MissingEndMark));
        }
    }

    /// The refill of a loop far from the first byte is the other one, wherever the loop is left for it.
    #[test]
    fn neutral_a_whole_refill_leaves_the_reader_as_a_careful_one_does() {
        for length in 8..90 {
            let bytes = stream(length, 5);
            let padded = PaddedStream::new(&bytes);
            let mut careful = padded.reader().unwrap();
            let mut whole = careful;
            for turn in 0..10 {
                let refills_left = whole.whole_refills();
                for count in counts(turn) {
                    let expected = careful.peek_nonzero_bits(count);
                    assert_eq!(whole.peek_nonzero_bits(count), expected, "{length} bytes");
                    careful.skip_bits_of_packed_count(count);
                    whole.skip_bits_of_packed_count(count);
                }
                let packed_counts = counts(turn).iter().sum();
                careful.refill(packed_counts);
                if refills_left > 0 {
                    whole.refill_whole(packed_counts);
                } else {
                    whole.refill(packed_counts);
                }
            }
        }
    }

    #[test]
    fn inverse_fields_are_read_back_in_the_opposite_order() {
        let fields: Vec<(u64, u32)> = (0..300_u32)
            .map(|index| (1 + index % 11, index))
            .map(|(width, index)| {
                (
                    u64::from(index.wrapping_mul(0x9E37)) & ((1 << width) - 1),
                    width,
                )
            })
            .collect();
        for field_count in [1, 2, 5, 9, 40, 300] {
            let mut writer = BitWriter::with_capacity(8);
            for (value, width) in &fields[..field_count] {
                writer.write_bits(*value, *width);
            }
            let bytes = writer.finish_with_end_mark();
            let padded = PaddedStream::new(&bytes);
            let mut reader = padded.reader().unwrap();
            for (value, width) in fields[..field_count].iter().rev() {
                assert_eq!(
                    reader.peek_nonzero_bits(*width),
                    *value,
                    "{field_count} fields"
                );
                reader.skip_bits_of_packed_count(*width);
                reader.refill(*width);
            }
            assert!(reader.is_exactly_consumed());
        }
    }

    /// The rows' symbols, above the counts, add up with them: only the low six bits of the sum count.
    #[test]
    fn neutral_what_a_row_holds_above_its_count_changes_nothing() {
        let bytes = stream(60, 7);
        let padded = PaddedStream::new(&bytes);
        let mut plain = padded.reader().unwrap();
        let mut packed = plain;
        for turn in 0..9 {
            let rows = counts(turn).map(|count| 0xFFC0 | count);
            for (row, count) in rows.iter().zip(counts(turn)) {
                packed.skip_bits_of_packed_count(*row);
                plain.skip_bits_of_packed_count(count);
            }
            packed.refill(rows.iter().sum());
            plain.refill(counts(turn).iter().sum());
            assert_eq!(packed.peek_nonzero_bits(11), plain.peek_nonzero_bits(11));
            assert_eq!(packed.position, plain.position);
        }
    }

    #[test]
    fn derived_a_stream_is_consumed_at_its_first_bit_and_neither_before_nor_after() {
        for length in 1..=2 * CONTAINER_BYTES + 1 {
            for seed in 0..8 {
                let bytes = stream(length, seed);
                let padded = PaddedStream::new(&bytes);
                let mut reader = padded.reader().unwrap();
                for _ in 0..bits_of(&bytes) {
                    assert!(!reader.is_exactly_consumed(), "{length} bytes");
                    reader.skip_bits_of_packed_count(1);
                    reader.refill(1);
                }
                assert!(reader.is_exactly_consumed(), "{length} bytes");
                reader.skip_bits_of_packed_count(1);
                reader.refill(1);
                assert!(!reader.is_exactly_consumed(), "{length} bytes");
            }
        }
    }

    /// The most bits a loop may read, at every turn it is allowed: there is always a whole load below.
    #[test]
    fn derived_the_whole_refills_never_pass_the_first_byte() {
        let most_bits = u32::try_from(BITS_AFTER_EARLY_REFILL).unwrap();
        for length in 1..200 {
            let bytes = stream(length, 5);
            let padded = PaddedStream::new(&bytes);
            let mut reader = padded.reader().unwrap();
            let allowed = reader.whole_refills();
            assert!(length > 14 || allowed == 0, "{length} bytes");
            for _ in 0..allowed {
                let load_end = (reader.position - BITS_AFTER_EARLY_REFILL) / BITS_PER_BYTE;
                assert!(load_end >= CONTAINER_BYTES, "{length} bytes");
                reader.skip_bits_of_packed_count(most_bits);
                reader.refill_whole(most_bits);
            }
        }
    }
}
