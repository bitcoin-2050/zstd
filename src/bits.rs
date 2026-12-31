// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Bit readers of the format: forward for FSE table descriptions (RFC 8878, 4.1.1), and
//! backward for Huffman, FSE and sequence bitstreams (RFC 8878, 3.1.1.3.2.2 and 4.2.2).
//!
//! A backward stream is written forward, little-endian, then closed by a `1` bit and zero
//! padding up to a byte. It is read from its last byte: the end mark is skipped, and each
//! field is the next group of bits going down. Bits before the first byte read as zeros;
//! the reader counts them, so that a decoder can tell an exactly consumed stream from an
//! overrun one after a whole loop, without a test on every read.

use core::fmt;

const BITS_PER_BYTE: u32 = 8;
/// The same, for a count of bits in memory.
const BITS_IN_A_BYTE: usize = BITS_PER_BYTE as usize;
const CONTAINER_BYTES: usize = 8;
const CONTAINER_BITS: u32 = 64;

/// The most bits a caller may read from a [`BackwardBitReader`] between two refills:
/// after a refill at most 7 bits of the container are consumed.
pub(crate) const BITS_AVAILABLE_AFTER_REFILL: u32 = CONTAINER_BITS - (BITS_PER_BYTE - 1);

/// Why a bitstream cannot be read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BitstreamError {
    /// A backward stream with no byte has no end mark.
    Empty,
    /// The last byte of a backward stream is zero, so it carries no end mark
    /// (RFC 8878, 4.2.2: "a last byte of 0 is not possible").
    MissingEndMark,
    /// A forward read needs bits past the end of its input.
    ForwardOverrun {
        /// Bits the reader would have consumed.
        needed_bits: usize,
        /// Bits the input holds.
        available_bits: usize,
    },
}

impl fmt::Display for BitstreamError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BitstreamError::Empty => write!(formatter, "empty bitstream"),
            BitstreamError::MissingEndMark => {
                write!(formatter, "bitstream's last byte is zero: no end mark")
            }
            BitstreamError::ForwardOverrun {
                needed_bits,
                available_bits,
            } => write!(
                formatter,
                "table description needs {needed_bits} bits but its input holds {available_bits}"
            ),
        }
    }
}

impl core::error::Error for BitstreamError {}

/// Reads fields forward, least significant bit first (FSE table descriptions).
#[derive(Debug)]
pub(crate) struct ForwardBitReader<'input> {
    bytes: &'input [u8],
    bit_position: usize,
}

impl<'input> ForwardBitReader<'input> {
    pub(crate) fn new(bytes: &'input [u8]) -> ForwardBitReader<'input> {
        ForwardBitReader {
            bytes,
            bit_position: 0,
        }
    }

    /// The next `bit_count` bits (at most 32) without consuming them; bits past the end
    /// read as zeros, since a short field may be followed by nothing.
    ///
    /// One 8-byte load while eight bytes remain (the window was built byte by byte on every
    /// peek, and a table description peeks once or twice per symbol, three descriptions per
    /// block); byte by byte at the end only.
    pub(crate) fn peek_bits(&self, bit_count: u32) -> u32 {
        let mask = (1_u64 << bit_count) - 1;
        u32::try_from(self.peek_window() & mask).unwrap_or(u32::MAX)
    }

    /// The next bits without consuming them, least significant first: at least 57 of them (one
    /// 8-byte load, shifted by at most 7), the bits past the end as zeros. A description reads
    /// a value and the flag after it from one window.
    pub(crate) fn peek_window(&self) -> u64 {
        let first_byte_index = self.bit_position / 8;
        let available = self.bytes.get(first_byte_index..).unwrap_or_default();
        let window = match available.first_chunk::<CONTAINER_BYTES>() {
            Some(eight_bytes) => u64::from_le_bytes(*eight_bytes),
            None => load_container(available, 0),
        };
        let shift_bits = u32::try_from(self.bit_position % 8).unwrap_or(0);
        window >> shift_bits
    }

    /// Consumes `bit_count` bits.
    ///
    /// # Errors
    ///
    /// [`BitstreamError::ForwardOverrun`] when the input does not hold them.
    pub(crate) fn consume_bits(&mut self, bit_count: u32) -> Result<(), BitstreamError> {
        let bit_count_wide = usize::try_from(bit_count).unwrap_or(usize::MAX);
        let needed_bits = self.bit_position.saturating_add(bit_count_wide);
        let available_bits = self.bytes.len().saturating_mul(8);
        if needed_bits > available_bits {
            return Err(BitstreamError::ForwardOverrun {
                needed_bits,
                available_bits,
            });
        }
        self.bit_position = needed_bits;
        Ok(())
    }

    /// Whole bytes used so far: a description ends on a byte boundary.
    pub(crate) fn bytes_consumed(&self) -> usize {
        self.bit_position.div_ceil(8)
    }
}

/// A distance or a length as sequences keep them: a block and a window are far below `2^32`.
#[inline]
pub(crate) fn on_32_bits(bytes: usize) -> u32 {
    let low_bits = bytes & usize::try_from(u32::MAX).unwrap_or(usize::MAX);
    u32::try_from(low_bits).unwrap_or(u32::MAX)
}

/// Reads fields backward from the end mark of a stream.
///
/// The bits not yet read sit at the top of a 64-bit buffer, and reading `n` bits shifts them
/// out (the "bit buffer with the consumed bits shifted out" of Fabian Giesen, "Reading bits in
/// far too many ways", part 2, 2018, fgiesen.wordpress.com). A read is then two shifts of the
/// buffer and a consume one more shift, with no test: the bits below the last loaded byte are
/// zeros, so the bits before the start of the stream read as zeros by themselves, which is what
/// the decoders' exactness checks rely on. Before, every read shifted the loaded word by the
/// count consumed so far, through a checked shift and a saturating addition (a compare and a
/// select each, on the chain that links every read to the next).
#[derive(Debug, Clone)]
pub(crate) struct BackwardBitReader<'input> {
    bytes: &'input [u8],
    /// The bits of the container not yet read, from the most significant bit down, then
    /// zeros.
    unread_bits: u64,
    /// Bits of the container already consumed, counted from its most significant bit.
    /// It goes past 64 only when the reader has gone before the first byte. A plain
    /// addition cannot overflow it: every decoder reads a bounded number of fields
    /// (at most `2^17 / 3` sequences of six fields of at most 31 bits, or `2^17` Huffman
    /// codes of at most 12 bits, far below `2^32` bits).
    bits_consumed: u32,
    /// Where the eight bytes of the container start in the stream.
    load_position: usize,
}

impl<'input> BackwardBitReader<'input> {
    /// A reader positioned just below the end mark.
    ///
    /// # Errors
    ///
    /// [`BitstreamError::Empty`] or [`BitstreamError::MissingEndMark`].
    pub(crate) fn new(bytes: &'input [u8]) -> Result<BackwardBitReader<'input>, BitstreamError> {
        let Some(&last_byte) = bytes.last() else {
            return Err(BitstreamError::Empty);
        };
        if last_byte == 0 {
            return Err(BitstreamError::MissingEndMark);
        }
        let load_position = bytes.len().saturating_sub(CONTAINER_BYTES);
        let container = load_container(bytes, load_position);
        // The top bytes of a short stream are zero, so the leading zeros count them too.
        let bits_consumed = container.leading_zeros() + 1;
        Ok(BackwardBitReader {
            bytes,
            unread_bits: container.checked_shl(bits_consumed).unwrap_or(0),
            bits_consumed,
            load_position,
        })
    }

    /// The next `bit_count` bits (at most [`BITS_AVAILABLE_AFTER_REFILL`]), without
    /// consuming them; bits before the start of the stream read as zeros.
    ///
    /// Branch-free for any count: the two shifts, by one then by `63 - bit_count`, give zero
    /// for a count of zero where a single shift by 64 would be out of range, so no test of the
    /// count is needed; extra bits are often zero, and a test on them would be mispredicted.
    #[expect(
        clippy::inline_always,
        reason = "part of the sequence reading forced inline into the fast loops"
    )]
    #[inline(always)]
    pub(crate) fn peek_bits(&self, bit_count: u32) -> u64 {
        (self.unread_bits >> 1) >> (CONTAINER_BITS - 1 - bit_count)
    }

    /// The next `bit_count` bits, for a count known to be at least 1 (a Huffman code
    /// prefix): one shift instead of two.
    #[cfg(test)]
    #[expect(
        clippy::inline_always,
        reason = "part of the sequence reading forced inline into the fast loops"
    )]
    #[inline(always)]
    pub(crate) fn peek_nonzero_bits(&self, bit_count: u32) -> u64 {
        self.unread_bits >> (CONTAINER_BITS - bit_count.max(1))
    }

    /// Consumes bits already peeked (at most [`BITS_AVAILABLE_AFTER_REFILL`]).
    #[expect(
        clippy::inline_always,
        reason = "part of the sequence reading forced inline into the fast loops"
    )]
    #[inline(always)]
    pub(crate) fn skip_bits(&mut self, bit_count: u32) {
        self.unread_bits <<= bit_count;
        self.bits_consumed += bit_count;
    }

    /// Reads and consumes `bit_count` bits.
    #[expect(
        clippy::inline_always,
        reason = "part of the sequence reading forced inline into the fast loops"
    )]
    #[inline(always)]
    pub(crate) fn read_bits(&mut self, bit_count: u32) -> u64 {
        let value = self.peek_bits(bit_count);
        self.skip_bits(bit_count);
        value
    }

    /// Moves the container down over the whole bytes consumed, so that
    /// [`BITS_AVAILABLE_AFTER_REFILL`] bits can be read again (fewer near the start).
    ///
    /// While eight bytes remain from the new position (all but the last few bytes of a stream),
    /// the container is one unaligned 8-byte load there, and the bits already read of its first
    /// byte are shifted out (the refill of Fabian Giesen's "Reading bits in far too many ways",
    /// part 2, 2018: position moved by the whole bytes consumed, count kept modulo 8). The
    /// position is not clamped and nothing is tested but the two bounds of that load; near the
    /// start, [`BackwardBitReader::refill_near_start`] moves by what is left.
    #[expect(
        clippy::inline_always,
        reason = "part of the sequence reading forced inline into the fast loops"
    )]
    #[inline(always)]
    pub(crate) fn refill(&mut self) {
        let consumed_bytes = usize::try_from(self.bits_consumed / BITS_PER_BYTE).unwrap_or(0);
        if let Some(new_position) = self.load_position.checked_sub(consumed_bytes)
            && let Some(eight_bytes) = self
                .bytes
                .get(new_position..)
                .and_then(<[u8]>::first_chunk::<CONTAINER_BYTES>)
        {
            self.load_position = new_position;
            self.bits_consumed %= BITS_PER_BYTE;
            self.unread_bits = u64::from_le_bytes(*eight_bytes) << self.bits_consumed;
            return;
        }
        self.refill_near_start();
    }

    /// The refill of a reader whose container would go below the first byte: it stops at
    /// the first byte, and the bits past it read as zeros.
    #[expect(
        clippy::inline_always,
        reason = "out of line, it took the reader's address, and the fast loop then kept the whole reader in memory"
    )]
    #[inline(always)]
    fn refill_near_start(&mut self) {
        let position = ReaderPosition {
            load_position: self.load_position,
            bits_consumed: self.bits_consumed,
        };
        let (moved, unread_bits) = refill_position_near_start(self.bytes, position);
        if let Some(unread) = unread_bits {
            self.load_position = moved.load_position;
            self.bits_consumed = moved.bits_consumed;
            self.unread_bits = unread;
        }
    }

    /// Whether the container holds all that is left of the stream: a refill has nothing to load.
    pub(crate) fn holds_the_first_bit(&self) -> bool {
        self.load_position == 0
    }

    /// True when every bit of the stream has been read, and no bit before it.
    pub(crate) fn is_exactly_consumed(&self) -> bool {
        self.load_position == 0 && self.bits_consumed == CONTAINER_BITS
    }

    /// True when the reads went before the first bit of the stream.
    pub(crate) fn is_overrun(&self) -> bool {
        self.load_position == 0 && self.bits_consumed > CONTAINER_BITS
    }
}

/// What the sequence readers need of a backward reader: reads of at most
/// [`BITS_AVAILABLE_AFTER_REFILL`] bits between refills. The exact path reads with a
/// [`BackwardBitReader`], `fused_sequences` with a [`SequenceBitReader`]; the sequence
/// reading is written once for both. The area loop reads a whole sequence from one word instead
/// (`step_words`).
pub(crate) trait BackwardBits {
    /// Reads and consumes `bit_count` bits.
    fn read_bits(&mut self, bit_count: u32) -> u64;

    /// Moves the container down over the whole bytes consumed.
    fn refill(&mut self);
}

impl BackwardBits for BackwardBitReader<'_> {
    #[expect(
        clippy::inline_always,
        reason = "part of the sequence reading forced inline into the fast loops"
    )]
    #[inline(always)]
    fn read_bits(&mut self, bit_count: u32) -> u64 {
        BackwardBitReader::read_bits(self, bit_count)
    }

    #[expect(
        clippy::inline_always,
        reason = "part of the sequence reading forced inline into the fast loops"
    )]
    #[inline(always)]
    fn refill(&mut self) {
        BackwardBitReader::refill(self);
    }
}

/// The backward reader of the sequences that `fused_sequences` reads field by field: a
/// [`BackwardBitReader`] whose container's position is the end of its slice, so that a refill tests
/// one bound where the position and the stream's length were two. It reads exactly the bits a
/// [`BackwardBitReader`] reads.
#[derive(Debug, Clone)]
pub(crate) struct SequenceBitReader<'input> {
    /// The stream from its first byte to the container's end: the container is the last
    /// eight bytes, or the whole slice, zero-extended at the top, for a stream shorter.
    up_to_container_end: &'input [u8],
    /// As [`BackwardBitReader`]'s: the bits of the container not yet read, from the most
    /// significant bit down, then zeros.
    unread_bits: u64,
    /// As [`BackwardBitReader`]'s: bits of the container consumed, past 64 only before
    /// the first byte.
    bits_consumed: u32,
}

impl<'input> SequenceBitReader<'input> {
    /// A reader positioned just below the end mark.
    ///
    /// # Errors
    ///
    /// As [`BackwardBitReader::new`].
    pub(crate) fn new(bytes: &'input [u8]) -> Result<SequenceBitReader<'input>, BitstreamError> {
        BackwardBitReader::new(bytes).map(|reader| SequenceBitReader::from_reader(&reader))
    }

    /// The reader standing where `reader` stands.
    pub(crate) fn from_reader(reader: &BackwardBitReader<'input>) -> SequenceBitReader<'input> {
        // A stream shorter than a container keeps its whole slice (its position is 0).
        let container_end = reader.load_position.saturating_add(CONTAINER_BYTES);
        let up_to_container_end = reader.bytes.get(..container_end).unwrap_or(reader.bytes);
        SequenceBitReader {
            up_to_container_end,
            unread_bits: reader.unread_bits,
            bits_consumed: reader.bits_consumed,
        }
    }

    /// How many bits of the stream are not read yet; `None` for a reader gone before its first bit.
    pub(crate) fn unread_bit_count(&self) -> Option<usize> {
        // The container of a stream shorter than it is zero-extended at the top.
        let container_end = self.up_to_container_end.len().max(CONTAINER_BYTES);
        let consumed = usize::try_from(self.bits_consumed).ok()?;
        (container_end * BITS_IN_A_BYTE).checked_sub(consumed)
    }

    /// The reader of `bytes` that has `unread_bit_count` bits left: where the area loop stopped.
    /// `None` when the stream has fewer bits.
    pub(crate) fn with_unread_bits(
        bytes: &'input [u8],
        unread_bit_count: usize,
    ) -> Option<SequenceBitReader<'input>> {
        let last_byte_end = unread_bit_count.div_ceil(BITS_IN_A_BYTE);
        if last_byte_end > bytes.len() {
            return None;
        }
        let container_end = last_byte_end.max(CONTAINER_BYTES);
        let container = load_container(bytes, container_end - CONTAINER_BYTES);
        let consumed = container_end * BITS_IN_A_BYTE - unread_bit_count;
        let bits_consumed = u32::try_from(consumed).ok()?;
        Some(SequenceBitReader {
            up_to_container_end: bytes.get(..container_end).unwrap_or(bytes),
            unread_bits: container.checked_shl(bits_consumed).unwrap_or(0),
            bits_consumed,
        })
    }

    /// Where the container starts in the stream: 0 for a stream shorter than it.
    fn load_position(&self) -> usize {
        self.up_to_container_end
            .len()
            .saturating_sub(CONTAINER_BYTES)
    }

    /// The refill of a reader whose container would go below the first byte, as
    /// [`BackwardBitReader`]'s: it stops at the first byte.
    #[expect(
        clippy::inline_always,
        reason = "out of line, it took the reader's address, and the fast loop then kept the whole reader in memory"
    )]
    #[inline(always)]
    fn refill_near_start(&mut self) {
        let position = ReaderPosition {
            load_position: self.load_position(),
            bits_consumed: self.bits_consumed,
        };
        let (moved, unread_bits) = refill_position_near_start(self.up_to_container_end, position);
        let Some(unread) = unread_bits else {
            return;
        };
        // The container moved down by whole bytes, so a whole container stays below the
        // old end and the slice only shortens.
        let container_end = moved.load_position.saturating_add(CONTAINER_BYTES);
        if let Some(shortened) = self.up_to_container_end.get(..container_end) {
            self.up_to_container_end = shortened;
            self.bits_consumed = moved.bits_consumed;
            self.unread_bits = unread;
        }
    }

    /// True when every bit of the stream has been read, and no bit before it.
    pub(crate) fn is_exactly_consumed(&self) -> bool {
        self.load_position() == 0 && self.bits_consumed == CONTAINER_BITS
    }
}

impl BackwardBits for SequenceBitReader<'_> {
    /// As [`BackwardBitReader::read_bits`].
    #[expect(
        clippy::inline_always,
        reason = "part of the sequence reading forced inline into the fast loops"
    )]
    #[inline(always)]
    fn read_bits(&mut self, bit_count: u32) -> u64 {
        let value = (self.unread_bits >> 1) >> (CONTAINER_BITS - 1 - bit_count);
        self.unread_bits <<= bit_count;
        self.bits_consumed += bit_count;
        value
    }

    /// As [`BackwardBitReader::refill`]: one unaligned load ending where the slice ends
    /// once it is shortened by the whole bytes consumed. The shortened slice lies within
    /// the old one, so its only test is that it still holds a container.
    #[expect(
        clippy::inline_always,
        reason = "part of the sequence reading forced inline into the fast loops"
    )]
    #[inline(always)]
    fn refill(&mut self) {
        let consumed_bytes = usize::try_from(self.bits_consumed / BITS_PER_BYTE).unwrap_or(0);
        if let Some(container_end) = self.up_to_container_end.len().checked_sub(consumed_bytes)
            && let Some(shortened) = self.up_to_container_end.get(..container_end)
            && let Some(eight_bytes) = shortened.last_chunk::<CONTAINER_BYTES>()
        {
            self.up_to_container_end = shortened;
            self.bits_consumed %= BITS_PER_BYTE;
            self.unread_bits = u64::from_le_bytes(*eight_bytes) << self.bits_consumed;
            return;
        }
        self.refill_near_start();
    }
}

/// The bits of `stream` below the one it reads next, from the most significant bit down, when
/// `bits_below` plus [`BITS_AVAILABLE_AFTER_REFILL`] are left: at least that many, then zeros. `None`
/// past the stream's end.
///
/// The position alone, where a [`SequenceBitReader`] carries its slice's length and the bits it
/// consumed of the container: one value for the area loop to keep, and one test.
#[expect(clippy::inline_always, reason = "part of the area loop")]
#[inline(always)]
pub(crate) fn load_unread_bits(stream: &[u8], bits_below: usize) -> Option<u64> {
    let container_start = bits_below / BITS_IN_A_BYTE;
    let container = stream
        .get(container_start..container_start + CONTAINER_BYTES)?
        .first_chunk::<CONTAINER_BYTES>()?;
    // The container starts up to 7 bits below `bits_below`; the bits above the next one to read, 7
    // less as many, are read already.
    let bits_read = LARGEST_BIT_OF_A_BYTE - bits_below % BITS_IN_A_BYTE;
    Some(u64::from_le_bytes(*container) << bits_read)
}
const LARGEST_BIT_OF_A_BYTE: usize = BITS_IN_A_BYTE - 1;

/// Where a backward reader stands: its container's position and the bits it consumed.
#[derive(Debug, Clone, Copy)]
struct ReaderPosition {
    load_position: usize,
    bits_consumed: u32,
}

/// The near-start refill on values: the moved position and the new unread bits, or no unread
/// bits when no whole byte can move. Kept out of the loops and given values, not the reader: it
/// runs for the last bytes of a stream only; inlined, it took registers from every sequence of
/// the fast loop, and given the reader's address it would have kept the reader in memory there.
#[cold]
#[inline(never)]
fn refill_position_near_start(
    bytes: &[u8],
    position: ReaderPosition,
) -> (ReaderPosition, Option<u64>) {
    let consumed_bytes = usize::try_from(position.bits_consumed / BITS_PER_BYTE).unwrap_or(0);
    let step_bytes = consumed_bytes.min(position.load_position);
    if step_bytes == 0 {
        return (position, None);
    }
    let step_bits = u32::try_from(step_bytes).unwrap_or(0) * BITS_PER_BYTE;
    let moved = ReaderPosition {
        load_position: position.load_position - step_bytes,
        bits_consumed: position.bits_consumed - step_bits,
    };
    let container = load_container(bytes, moved.load_position);
    let unread_bits = container.checked_shl(moved.bits_consumed).unwrap_or(0);
    (moved, Some(unread_bits))
}

/// Eight bytes from `position`, little-endian; a stream shorter than eight bytes is
/// zero-extended at the top, where the reader counts the zeros as consumed.
fn load_container(bytes: &[u8], position: usize) -> u64 {
    let full_window = bytes
        .get(position..)
        .and_then(|rest| rest.first_chunk::<CONTAINER_BYTES>());
    if let Some(eight_bytes) = full_window {
        return u64::from_le_bytes(*eight_bytes);
    }
    // Assembled by shifts, from the last byte down: a byte copy into a window compiles to a
    // call to `memcpy`, which inside the fast loop made the compiler keep fewer values in
    // registers.
    let available = bytes.get(position..).unwrap_or_default();
    let mut window = 0_u64;
    for byte in available.iter().take(CONTAINER_BYTES).rev() {
        window = (window << BITS_PER_BYTE) | u64::from(*byte);
    }
    window
}

/// The branch-free peek against the bit writer.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod peek_tests {
    use super::{BITS_AVAILABLE_AFTER_REFILL, BackwardBitReader};
    use crate::bit_writer::BitWriter;

    /// A field of every width from 0 to the most a refill guarantees, each holding its
    /// own width's top value pattern.
    fn field_of_width(bit_count: u32) -> u64 {
        0xA5A5_A5A5_A5A5_A5A5_u64 >> (u64::BITS - bit_count.max(1))
    }

    #[test]
    fn passing_a_peek_does_not_consume() {
        let mut writer = BitWriter::with_capacity(8);
        writer.write_bits(0b1011, 4);
        let stream = writer.finish_with_end_mark();
        let reader = BackwardBitReader::new(&stream).unwrap();
        assert_eq!(reader.peek_bits(4), 0b1011);
        assert_eq!(reader.peek_bits(4), 0b1011);
    }

    #[test]
    fn breaking_bits_before_the_stream_read_as_zeros_and_count_as_an_overrun() {
        let mut writer = BitWriter::with_capacity(8);
        writer.write_bits(0b1, 1);
        let stream = writer.finish_with_end_mark();
        let mut reader = BackwardBitReader::new(&stream).unwrap();
        assert_eq!(reader.read_bits(1), 1);
        assert_eq!(reader.read_bits(9), 0);
        assert!(reader.is_overrun());
    }

    #[test]
    fn neutral_a_peek_of_zero_bits_is_zero_in_every_state() {
        let stream = [0xFF_u8; 16];
        let mut reader = BackwardBitReader::new(&stream).unwrap();
        for _ in 0..40 {
            assert_eq!(reader.peek_bits(0), 0);
            reader.skip_bits(7);
            reader.refill();
        }
        assert!(reader.is_overrun());
        assert_eq!(reader.peek_bits(0), 0);
    }

    #[test]
    fn inverse_every_width_written_is_read_back() {
        let mut writer = BitWriter::with_capacity(512);
        for bit_count in 0..=BITS_AVAILABLE_AFTER_REFILL.min(56) {
            writer.write_bits(field_of_width(bit_count), bit_count);
        }
        let stream = writer.finish_with_end_mark();
        let mut reader = BackwardBitReader::new(&stream).unwrap();
        for bit_count in (0..=BITS_AVAILABLE_AFTER_REFILL.min(56)).rev() {
            let expected = if bit_count == 0 {
                0
            } else {
                field_of_width(bit_count)
            };
            assert_eq!(reader.read_bits(bit_count), expected, "width {bit_count}");
            reader.refill();
        }
        assert!(reader.is_exactly_consumed());
    }

    #[test]
    fn derived_a_peek_is_the_top_bits_of_a_wider_peek() {
        let stream: Vec<u8> = (1..=16).collect();
        let reader = BackwardBitReader::new(&stream).unwrap();
        let widest = reader.peek_bits(BITS_AVAILABLE_AFTER_REFILL);
        for bit_count in 0..=BITS_AVAILABLE_AFTER_REFILL {
            let expected = widest >> (BITS_AVAILABLE_AFTER_REFILL - bit_count);
            assert_eq!(reader.peek_bits(bit_count), expected, "width {bit_count}");
        }
    }
}

/// The bit buffer with the consumed bits shifted out against a model that reads the stream one
/// bit at a time, as the specification describes it.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod shifted_buffer_tests {
    use super::{BITS_AVAILABLE_AFTER_REFILL, BackwardBitReader};

    /// The stream's bits from just below the end mark down to its first bit.
    struct BitModel {
        bits: Vec<bool>,
        position: usize,
    }

    impl BitModel {
        fn new(stream: &[u8]) -> BitModel {
            let mut bits = Vec::new();
            for byte in stream.iter().rev() {
                for shift in (0..8).rev() {
                    bits.push((byte >> shift) & 1 == 1);
                }
            }
            let end_mark = bits.iter().position(|bit| *bit).unwrap();
            BitModel {
                bits: bits.split_off(end_mark + 1),
                position: 0,
            }
        }

        /// `count` bits, most significant first; zeros before the stream's first bit.
        fn read(&mut self, count: u32) -> u64 {
            let mut value = 0_u64;
            for _ in 0..count {
                let bit = self.bits.get(self.position).copied().unwrap_or(false);
                value = (value << 1) | u64::from(bit);
                self.position += 1;
            }
            value
        }
    }

    /// A deterministic stream of `length` bytes whose last byte carries an end mark.
    fn stream(length: usize, seed: u64) -> Vec<u8> {
        let mut state = seed | 1;
        let mut bytes: Vec<u8> = (0..length)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state.to_le_bytes()[0]
            })
            .collect();
        if let Some(last) = bytes.last_mut() {
            *last |= 0x10;
        }
        bytes
    }

    /// Widths from 0 to 31, refilling whenever the next one could pass what a refill
    /// guarantees, as the decoders do.
    fn read_like_a_decoder(stream_bytes: &[u8], field_count: usize) {
        let mut reader = BackwardBitReader::new(stream_bytes).unwrap();
        let mut model = BitModel::new(stream_bytes);
        let mut since_refill = 0;
        for field in 0..field_count {
            let width = u32::try_from((field * 7 + 3) % 32).unwrap();
            if since_refill + width > BITS_AVAILABLE_AFTER_REFILL {
                reader.refill();
                since_refill = 0;
            }
            assert_eq!(reader.read_bits(width), model.read(width), "field {field}");
            since_refill += width;
        }
    }

    #[test]
    fn passing_every_read_gives_the_bits_the_model_reads() {
        for length in [1, 2, 7, 8, 9, 31, 64, 300] {
            read_like_a_decoder(&stream(length, 11 + length as u64), length * 8 / 16);
        }
    }

    #[test]
    fn breaking_a_long_overrun_reads_zeros_and_is_counted_without_overflow() {
        let bytes = stream(20, 3);
        let mut reader = BackwardBitReader::new(&bytes).unwrap();
        // The most a Huffman stream can read: 2^17 codes of 12 bits, refilled every four.
        for _ in 0..(1 << 17) / 4 {
            for _ in 0..4 {
                reader.read_bits(12);
            }
            reader.refill();
        }
        assert!(reader.is_overrun());
        assert!(!reader.is_exactly_consumed());
        assert_eq!(reader.peek_bits(BITS_AVAILABLE_AFTER_REFILL), 0);
    }

    #[test]
    fn neutral_a_second_refill_in_a_row_changes_no_peek() {
        let bytes = stream(40, 5);
        let mut reader = BackwardBitReader::new(&bytes).unwrap();
        let mut model = BitModel::new(&bytes);
        for width in 0..40 {
            reader.refill();
            let mut refilled_again = reader.clone();
            refilled_again.refill();
            assert_eq!(
                refilled_again.peek_bits(BITS_AVAILABLE_AFTER_REFILL),
                reader.peek_bits(BITS_AVAILABLE_AFTER_REFILL),
                "width {width}"
            );
            assert_eq!(reader.read_bits(width % 9), model.read(width % 9));
        }
    }

    #[test]
    fn inverse_reading_a_stream_to_its_first_bit_ends_exactly_consumed() {
        for length in [1, 5, 8, 13, 100] {
            let bytes = stream(length, 7);
            let mut model = BitModel::new(&bytes);
            let mut reader = BackwardBitReader::new(&bytes).unwrap();
            let mut remaining = model.bits.len();
            while remaining > 0 {
                let width = u32::try_from(remaining.min(13)).unwrap();
                assert_eq!(reader.read_bits(width), model.read(width));
                reader.refill();
                remaining -= usize::try_from(width).unwrap();
            }
            assert!(reader.is_exactly_consumed(), "{length} bytes");
            assert!(!reader.is_overrun(), "{length} bytes");
        }
    }

    #[test]
    fn derived_a_nonzero_peek_is_the_peek_of_the_same_count() {
        let bytes = stream(50, 9);
        let mut reader = BackwardBitReader::new(&bytes).unwrap();
        for round in 0..30 {
            for bit_count in 1..=BITS_AVAILABLE_AFTER_REFILL {
                assert_eq!(
                    reader.peek_nonzero_bits(bit_count),
                    reader.peek_bits(bit_count),
                    "round {round}, {bit_count} bits"
                );
            }
            reader.skip_bits(11);
            reader.refill();
        }
    }
}

/// The refill with one 8-byte load against the stepwise refill it replaces away from the start
/// of a stream.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod one_load_refill_tests {
    use super::{BITS_AVAILABLE_AFTER_REFILL, BackwardBitReader, CONTAINER_BITS};

    /// The bytes 1, 2, 3... with an end mark in the last one.
    fn counting_stream(length: usize) -> Vec<u8> {
        (1..=length)
            .map(|value| u8::try_from(value % 251 + 1).unwrap())
            .collect()
    }

    /// Reads `width` bits per field and refills after each; returns every field.
    fn fields(reader: &mut BackwardBitReader<'_>, width: u32, count: usize) -> Vec<u64> {
        (0..count)
            .map(|_| {
                let value = reader.read_bits(width);
                reader.refill();
                value
            })
            .collect()
    }

    #[test]
    fn passing_the_one_load_refill_reads_as_the_stepwise_refill() {
        let bytes = counting_stream(200);
        let mut one_load = BackwardBitReader::new(&bytes).unwrap();
        let mut stepwise = one_load.clone();
        for field in 0..300 {
            let width = u32::try_from(field % 23).unwrap();
            assert_eq!(
                one_load.read_bits(width),
                stepwise.read_bits(width),
                "{field}"
            );
            one_load.refill();
            stepwise.refill_near_start();
            assert_eq!(one_load.load_position, stepwise.load_position, "{field}");
            assert_eq!(one_load.bits_consumed, stepwise.bits_consumed, "{field}");
        }
    }

    #[test]
    fn breaking_a_refill_never_moves_below_the_first_byte() {
        let bytes = counting_stream(9);
        let mut reader = BackwardBitReader::new(&bytes).unwrap();
        fields(&mut reader, 20, 10);
        assert_eq!(reader.load_position, 0);
        assert!(reader.is_overrun());
        assert!(reader.bits_consumed > CONTAINER_BITS);
        assert_eq!(reader.peek_bits(BITS_AVAILABLE_AFTER_REFILL), 0);
    }

    #[test]
    fn neutral_a_stream_shorter_than_a_load_reads_as_before() {
        for length in 1..=8 {
            let bytes = counting_stream(length);
            let mut reader = BackwardBitReader::new(&bytes).unwrap();
            let mut stepwise = reader.clone();
            for _ in 0..12 {
                assert_eq!(reader.read_bits(5), stepwise.read_bits(5), "{length} bytes");
                reader.refill();
                stepwise.refill_near_start();
            }
        }
    }

    #[test]
    fn inverse_every_byte_is_read_back_once_from_the_end_to_the_start() {
        let bytes = counting_stream(64);
        let mut reader = BackwardBitReader::new(&bytes).unwrap();
        // The last byte is 65 = 0b0100_0001: six bits below its end mark.
        reader.read_bits(6);
        reader.refill();
        let read_back: Vec<u64> = fields(&mut reader, 8, 63);
        let expected: Vec<u64> = bytes
            .iter()
            .rev()
            .skip(1)
            .map(|byte| u64::from(*byte))
            .collect();
        assert_eq!(read_back, expected);
        assert!(reader.is_exactly_consumed());
    }

    #[test]
    fn derived_after_a_refill_far_from_the_start_fewer_than_eight_bits_are_consumed() {
        let bytes = counting_stream(500);
        let mut reader = BackwardBitReader::new(&bytes).unwrap();
        for field in 0..150 {
            reader.read_bits(u32::try_from(field % 32).unwrap());
            reader.refill();
            if reader.load_position >= 8 {
                assert!(reader.bits_consumed < 8, "field {field}");
            }
        }
    }
}

/// The near-start refill kept out of the loops and given values, and the container of a short
/// stream assembled by shifts.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod near_start_tests {
    use super::{
        BITS_AVAILABLE_AFTER_REFILL, BITS_PER_BYTE, BackwardBitReader, ReaderPosition,
        load_container, refill_position_near_start,
    };

    /// The container as it was loaded: a window copied byte by byte.
    fn copied_container(bytes: &[u8], position: usize) -> u64 {
        let mut window = [0_u8; 8];
        for (slot, byte) in window.iter_mut().zip(bytes.iter().skip(position)) {
            *slot = *byte;
        }
        u64::from_le_bytes(window)
    }

    /// The near-start refill as it was, in place.
    fn stepwise(reader: &mut BackwardBitReader<'_>) {
        let consumed_bytes = usize::try_from(reader.bits_consumed / BITS_PER_BYTE).unwrap();
        let step_bytes = consumed_bytes.min(reader.load_position);
        if step_bytes == 0 {
            return;
        }
        reader.load_position -= step_bytes;
        reader.bits_consumed -= u32::try_from(step_bytes).unwrap() * BITS_PER_BYTE;
        let container = copied_container(reader.bytes, reader.load_position);
        reader.unread_bits = container.checked_shl(reader.bits_consumed).unwrap_or(0);
    }

    fn counting(length: usize) -> Vec<u8> {
        (1..=length)
            .map(|value| u8::try_from(value % 200 + 3).unwrap())
            .collect()
    }

    #[test]
    fn passing_a_short_container_assembled_by_shifts_is_the_copied_window() {
        for length in 0..=20 {
            let bytes = counting(length);
            for position in 0..=length + 2 {
                assert_eq!(
                    load_container(&bytes, position),
                    copied_container(&bytes, position),
                    "{length} bytes from {position}"
                );
            }
        }
    }

    #[test]
    fn breaking_no_whole_byte_consumed_moves_nothing_and_gives_no_bits() {
        let bytes = counting(12);
        let position = ReaderPosition {
            load_position: 4,
            bits_consumed: 7,
        };
        let (moved, unread) = refill_position_near_start(&bytes, position);
        assert!(unread.is_none());
        assert_eq!((moved.load_position, moved.bits_consumed), (4, 7));
    }

    #[test]
    fn neutral_a_reader_far_from_the_start_never_takes_the_near_start_refill() {
        let bytes = counting(64);
        let mut reader = BackwardBitReader::new(&bytes).unwrap();
        for _ in 0..30 {
            let before_position = reader.load_position;
            reader.read_bits(9);
            reader.refill();
            assert!(reader.load_position <= before_position);
            if reader.load_position >= 8 {
                assert!(reader.bits_consumed < 8);
            }
        }
    }

    #[test]
    fn inverse_every_stream_is_read_to_its_first_bit_through_the_near_start_refill() {
        for length in 1..=24 {
            let bytes = counting(length);
            let mut reader = BackwardBitReader::new(&bytes).unwrap();
            // Every bit below the end mark: the last byte's leading zeros and its mark
            // are not data.
            let last_byte = bytes[length - 1];
            let end_mark_bits = usize::try_from(last_byte.leading_zeros()).unwrap() + 1;
            let mut remaining = length * 8 - end_mark_bits;
            while remaining > 0 {
                let width = remaining.min(5);
                reader.read_bits(u32::try_from(width).unwrap());
                reader.refill();
                remaining -= width;
            }
            assert!(reader.is_exactly_consumed(), "{length} bytes");
        }
    }

    #[test]
    fn derived_the_refill_on_values_moves_the_reader_as_the_stepwise_refill() {
        for length in 1..=20 {
            let bytes = counting(length);
            let mut on_values = BackwardBitReader::new(&bytes).unwrap();
            let mut in_place = on_values.clone();
            for step in 0..20 {
                let width = u32::try_from(step % 7 + 1)
                    .unwrap()
                    .min(BITS_AVAILABLE_AFTER_REFILL);
                assert_eq!(on_values.read_bits(width), in_place.read_bits(width));
                on_values.refill_near_start();
                stepwise(&mut in_place);
                assert_eq!(
                    on_values.load_position, in_place.load_position,
                    "{length} bytes, step {step}"
                );
                assert_eq!(
                    on_values.bits_consumed, in_place.bits_consumed,
                    "{length} bytes, step {step}"
                );
                assert_eq!(
                    on_values.unread_bits, in_place.unread_bits,
                    "{length} bytes, step {step}"
                );
            }
        }
    }
}

/// The fused loops' reader against the reader it stands for: the same bits, the same end of
/// stream, one bound per refill.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod sequence_reader_tests {
    use super::{
        BITS_AVAILABLE_AFTER_REFILL, BackwardBitReader, BackwardBits, BitstreamError,
        CONTAINER_BITS, CONTAINER_BYTES, SequenceBitReader,
    };
    use crate::bit_writer::BitWriter;

    /// Bytes that differ from their neighbours, ending with a byte that holds an end mark.
    fn varied_stream(length: usize, seed: u64) -> Vec<u8> {
        let mut state = seed | 1;
        let mut bytes: Vec<u8> = (0..length)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state.to_le_bytes()[0]
            })
            .collect();
        if let Some(last) = bytes.last_mut() {
            *last |= 1;
        }
        bytes
    }

    /// The widths a run of reads takes: 0 to the most a refill guarantees, varied.
    fn width_of(step: usize) -> u32 {
        let width = u32::try_from(step * 7 % 59).unwrap();
        width.min(BITS_AVAILABLE_AFTER_REFILL)
    }

    /// Reads `steps` fields from both readers, refilling after each, and checks every
    /// field and the end-of-stream answer agree.
    fn read_both(bytes: &[u8], steps: usize) {
        let mut sequence_reader = SequenceBitReader::new(bytes).unwrap();
        let mut reference = BackwardBitReader::new(bytes).unwrap();
        for step in 0..steps {
            let width = width_of(step);
            assert_eq!(
                BackwardBits::read_bits(&mut sequence_reader, width),
                reference.read_bits(width),
                "{} bytes, step {step}",
                bytes.len()
            );
            BackwardBits::refill(&mut sequence_reader);
            reference.refill();
            assert_eq!(
                sequence_reader.is_exactly_consumed(),
                reference.is_exactly_consumed(),
                "{} bytes, step {step}",
                bytes.len()
            );
        }
    }

    #[test]
    fn passing_the_sequence_reader_reads_every_field_as_the_backward_reader() {
        for (length, seed) in [(9, 3), (40, 5), (500, 7), (4096, 11)] {
            read_both(&varied_stream(length, seed), 600);
        }
    }

    #[test]
    fn breaking_an_empty_stream_or_a_missing_end_mark_is_refused_as_by_the_backward_reader() {
        assert_eq!(
            SequenceBitReader::new(&[]).unwrap_err(),
            BitstreamError::Empty
        );
        assert_eq!(
            SequenceBitReader::new(&[0x41, 0x00]).unwrap_err(),
            BitstreamError::MissingEndMark
        );
    }

    #[test]
    fn neutral_streams_shorter_than_a_container_read_as_the_backward_reader() {
        for length in 1..=CONTAINER_BYTES + 1 {
            read_both(
                &varied_stream(length, 13 + u64::try_from(length).unwrap()),
                40,
            );
        }
    }

    #[test]
    fn inverse_written_fields_come_back_last_first_and_end_exactly_consumed() {
        let widths: Vec<u32> = (0..300).map(width_of).collect();
        let mut writer = BitWriter::with_capacity(4096);
        for (index, width) in widths.iter().enumerate() {
            let value = u64::try_from(index).unwrap() & ((1_u64 << width) - 1);
            writer.write_bits(value, *width);
        }
        let stream = writer.finish_with_end_mark();
        let mut reader = SequenceBitReader::new(&stream).unwrap();
        for (index, width) in widths.iter().enumerate().rev() {
            let expected = u64::try_from(index).unwrap() & ((1_u64 << width) - 1);
            assert_eq!(reader.read_bits(*width), expected, "field {index}");
            reader.refill();
        }
        assert!(reader.is_exactly_consumed());
    }

    #[test]
    fn derived_the_slice_ends_at_the_container_and_far_from_the_start_fewer_than_eight_bits_are_consumed()
     {
        let bytes = varied_stream(3000, 17);
        let mut sequence_reader = SequenceBitReader::new(&bytes).unwrap();
        let mut reference = BackwardBitReader::new(&bytes).unwrap();
        for step in 0..900 {
            let width = width_of(step);
            sequence_reader.read_bits(width);
            reference.read_bits(width);
            sequence_reader.refill();
            reference.refill();
            assert_eq!(
                sequence_reader.up_to_container_end.len(),
                reference.load_position + CONTAINER_BYTES,
                "step {step}"
            );
            assert_eq!(sequence_reader.bits_consumed, reference.bits_consumed);
            if reference.load_position >= CONTAINER_BYTES {
                assert!(sequence_reader.bits_consumed < 8, "step {step}");
            }
        }
        assert!(sequence_reader.bits_consumed <= CONTAINER_BITS + 64 * 900);
    }
}

/// A reader known by the bits it has left, and the load that follows from that count alone.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod bit_position_tests {
    use super::{
        BITS_AVAILABLE_AFTER_REFILL, BackwardBits, CONTAINER_BYTES, SequenceBitReader,
        load_unread_bits,
    };

    /// A stream of `length` bytes whose end mark is above `free_bits` zeros of the last one.
    fn stream(length: usize, free_bits: u32) -> Vec<u8> {
        let mut bytes: Vec<u8> = (1..=length)
            .map(|index| u8::try_from(index * 37 % 251).unwrap())
            .collect();
        *bytes.last_mut().unwrap() = 0x80 >> free_bits | (0x55 & (0x7F >> free_bits));
        bytes
    }

    /// The bits a stream has below its end mark.
    fn content_bits(length: usize, free_bits: u32) -> usize {
        length * 8 - 1 - usize::try_from(free_bits).unwrap()
    }

    /// The next bits, as many as every reader has after a refill.
    fn next_bits(mut reader: SequenceBitReader<'_>) -> u64 {
        reader.read_bits(BITS_AVAILABLE_AFTER_REFILL)
    }

    #[test]
    fn passing_a_load_at_a_position_gives_the_bits_of_the_reader_there() {
        let bytes = stream(40, 3);
        let mut reader = SequenceBitReader::new(&bytes).unwrap();
        reader.refill();
        for step in (0..40).map(|index| index % 9) {
            let unread = reader.unread_bit_count().unwrap();
            let below = usize::try_from(BITS_AVAILABLE_AFTER_REFILL).unwrap();
            let Some(bits_below) = unread.checked_sub(below) else {
                break;
            };
            let loaded = load_unread_bits(&bytes, bits_below).unwrap();
            assert_eq!(loaded >> 7, next_bits(reader.clone()), "{unread} bits left");
            reader.read_bits(step);
            reader.refill();
        }
    }

    #[test]
    fn breaking_a_position_past_the_stream_gives_nothing() {
        let bytes = stream(20, 0);
        // The last eight bytes start at the twelfth.
        assert!(load_unread_bits(&bytes, 12 * 8 + 7).is_some());
        assert!(load_unread_bits(&bytes, 13 * 8).is_none());
        assert!(load_unread_bits(&bytes[..CONTAINER_BYTES - 1], 0).is_none());
        assert!(SequenceBitReader::with_unread_bits(&bytes, 20 * 8).is_some());
        assert!(SequenceBitReader::with_unread_bits(&bytes, 20 * 8 + 1).is_none());
        // One bit read before the first one: no count says it.
        let mut overrun = SequenceBitReader::new(&[0x03]).unwrap();
        overrun.read_bits(1);
        assert_eq!(overrun.unread_bit_count(), Some(0));
        overrun.read_bits(1);
        assert_eq!(overrun.unread_bit_count(), None);
    }

    #[test]
    fn neutral_a_refill_leaves_the_count_as_it_was() {
        let bytes = stream(30, 5);
        let mut reader = SequenceBitReader::new(&bytes).unwrap();
        let mut left = content_bits(30, 5);
        for step in [0, 1, 7, 8, 9, 31, 57, 40, 57, 20] {
            assert_eq!(reader.unread_bit_count(), Some(left));
            reader.refill();
            assert_eq!(reader.unread_bit_count(), Some(left));
            reader.read_bits(step);
            left = left.saturating_sub(usize::try_from(step).unwrap());
        }
    }

    #[test]
    fn inverse_a_reader_made_from_the_count_of_another_reads_the_same_bits() {
        for length in 1..=20 {
            let bytes = stream(length, 2);
            let mut reader = SequenceBitReader::new(&bytes).unwrap();
            while let Some(unread) = reader.unread_bit_count().filter(|unread| *unread > 0) {
                reader.refill();
                let again = SequenceBitReader::with_unread_bits(&bytes, unread).unwrap();
                assert_eq!(again.unread_bit_count(), Some(unread));
                assert_eq!(next_bits(again), next_bits(reader.clone()), "{unread} left");
                reader.read_bits(5);
            }
        }
    }

    #[test]
    fn derived_the_count_is_every_bit_below_the_end_mark_whatever_the_length() {
        for length in 1..=2 * CONTAINER_BYTES + 1 {
            for free_bits in 0..8 {
                let bytes = stream(length, free_bits);
                let reader = SequenceBitReader::new(&bytes).unwrap();
                let expected = content_bits(length, free_bits);
                assert_eq!(reader.unread_bit_count(), Some(expected), "{length} bytes");
            }
        }
    }
}
