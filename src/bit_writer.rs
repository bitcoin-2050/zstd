// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The bit writer of the encoder: fields are appended least significant bit first, so a
//! stream closed by an end mark reads backward field by field (RFC 8878, 4.2.2), and a
//! table description padded to a byte reads forward (RFC 8878, 4.1.1).
//!
//! Fields go into a 64-bit container; a flush stores the container's eight bytes at once into
//! room kept past the written bytes, and moves on by its whole bytes only (the "add bits, then
//! flush" split of the C library's bit writer, `zstd@5a241e6 doc/zstd_compression_format.md`
//! describes only the stream; the split is a standard one: Fabian Giesen, "Reading bits in far
//! too many ways", 2018, discusses its writing twin). Busy writers append several fields
//! between two flushes.

use alloc::vec::Vec;

const BITS_PER_BYTE: u32 = 8;
/// A flush stores the whole container: the buffer always keeps this much room.
const FLUSH_BYTES: usize = 8;
/// When the room runs out, this many zeros are added at once past the written bytes, so
/// that a writer appending to a reserved buffer zeroes it in steps, not all at its start.
const ROOM_STEP_BYTES: usize = 256;
/// After a flush at most 7 bits wait: a group of fields between two flushes may add up
/// to this many bits.
pub(crate) const BITS_PER_FLUSHED_GROUP: u32 = u64::BITS - BITS_PER_BYTE;

/// Fields put one after the other in a word, to be appended at once.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct BitRun {
    /// The first field in the lowest bits, and nothing from the `bit_count`-th up.
    pub(crate) bits: u64,
    pub(crate) bit_count: u32,
}

impl BitRun {
    /// The low `bit_count` bits of `value`, 63 at most.
    #[inline]
    pub(crate) fn low_bits(value: u64, bit_count: u32) -> BitRun {
        BitRun {
            bits: value & !u64::MAX.wrapping_shl(bit_count),
            bit_count,
        }
    }

    /// These fields, then those of `next`: a word holds them both.
    #[inline]
    pub(crate) fn then(self, next: BitRun) -> BitRun {
        BitRun {
            bits: self.bits | next.bits.wrapping_shl(self.bit_count),
            bit_count: self.bit_count + next.bit_count,
        }
    }
}

/// Where bit fields go: the growing writer, or the one over a sized buffer.
pub(crate) trait BitSink {
    /// Appends the low `bit_count` bits of `value` without flushing (see
    /// [`BitWriter::append_bits`]).
    fn append_bits(&mut self, value: u64, bit_count: u32);
    /// Appends the fields of `run` without flushing.
    fn append(&mut self, run: BitRun);
    /// Stores the container and moves on by its whole bytes.
    fn flush(&mut self);
}

impl BitSink for BitWriter {
    #[inline]
    fn append_bits(&mut self, value: u64, bit_count: u32) {
        BitWriter::append_bits(self, value, bit_count);
    }

    #[inline]
    fn append(&mut self, run: BitRun) {
        self.container |= run.bits << self.pending_bits;
        self.pending_bits += run.bit_count;
    }

    #[inline]
    fn flush(&mut self) {
        BitWriter::flush(self);
    }
}

impl BitSink for SliceBitWriter<'_> {
    #[inline]
    fn append_bits(&mut self, value: u64, bit_count: u32) {
        SliceBitWriter::append_bits(self, value, bit_count);
    }

    #[inline]
    fn append(&mut self, run: BitRun) {
        self.container |= run.bits << self.pending_bits;
        self.pending_bits += run.bit_count;
    }

    #[inline]
    fn flush(&mut self) {
        SliceBitWriter::flush(self);
    }
}

/// Appends bit fields to a byte vector.
#[derive(Debug)]
pub(crate) struct BitWriter {
    /// The bytes before the stream and the bytes written, then room for a flush (zeros,
    /// or bytes a flush stored past the whole ones, which the next flush overwrites).
    bytes: Vec<u8>,
    written_bytes: usize,
    container: u64,
    pending_bits: u32,
}

impl BitWriter {
    #[cfg(test)]
    pub(crate) fn with_capacity(capacity_bytes: usize) -> BitWriter {
        BitWriter::appending_to(Vec::new(), capacity_bytes)
    }

    /// A stream written after the bytes `output` already holds (a block's bitstream goes
    /// straight into the block, with no buffer of its own to copy). `capacity_bytes` is
    /// reserved, not zeroed: the room grows by steps.
    pub(crate) fn appending_to(mut output: Vec<u8>, capacity_bytes: usize) -> BitWriter {
        let written_bytes = output.len();
        output.reserve(capacity_bytes.saturating_add(FLUSH_BYTES));
        BitWriter {
            bytes: output,
            written_bytes,
            container: 0,
            pending_bits: 0,
        }
    }

    /// Appends the low `bit_count` bits of `value`, at most 56, and flushes.
    #[inline]
    pub(crate) fn write_bits(&mut self, value: u64, bit_count: u32) {
        self.append_bits(value, bit_count);
        self.flush();
    }

    /// Appends the low `bit_count` bits of `value` without flushing: the fields appended
    /// since the last flush must add up to at most [`BITS_PER_FLUSHED_GROUP`]. A count
    /// of zero appends nothing: its mask is zero.
    #[inline]
    pub(crate) fn append_bits(&mut self, value: u64, bit_count: u32) {
        let mask = (1_u64 << bit_count) - 1;
        self.container |= (value & mask) << self.pending_bits;
        self.pending_bits += bit_count;
    }

    /// Stores the container and moves on by its whole bytes.
    #[inline]
    pub(crate) fn flush(&mut self) {
        self.keep_room_for_a_flush();
        let whole_bytes = self.pending_bits / BITS_PER_BYTE;
        let flush_end = self.written_bytes + FLUSH_BYTES;
        if let Some(room) = self.bytes.get_mut(self.written_bytes..flush_end) {
            room.copy_from_slice(&self.container.to_le_bytes());
        }
        self.written_bytes += whole_bytes as usize;
        let written_bits = whole_bytes * BITS_PER_BYTE;
        self.container = self.container.checked_shr(written_bits).unwrap_or(0);
        self.pending_bits -= written_bits;
    }

    /// Adds room when the buffer holds less than a flush past the written bytes (the
    /// vector's own growth doubles its capacity when the reserve runs out).
    #[inline]
    fn keep_room_for_a_flush(&mut self) {
        let needed_length = self.written_bytes + FLUSH_BYTES;
        if needed_length > self.bytes.len() {
            self.bytes.resize(needed_length + ROOM_STEP_BYTES, 0);
        }
    }

    /// Closes a backward-read stream: a `1` bit, then zeros up to the byte; returns the
    /// bytes before the stream followed by the stream.
    pub(crate) fn finish_with_end_mark(mut self) -> Vec<u8> {
        self.write_bits(1, 1);
        self.finish_padded()
    }

    /// Pads the last byte with zeros (a forward-read description).
    pub(crate) fn finish_padded(mut self) -> Vec<u8> {
        self.flush();
        if self.pending_bits > 0 {
            let [low_byte, ..] = self.container.to_le_bytes();
            if let Some(last) = self.bytes.get_mut(self.written_bytes) {
                *last = low_byte;
            }
            self.written_bytes += 1;
        }
        self.bytes.truncate(self.written_bytes);
        self.bytes
    }
}

/// A bit writer over a buffer sized beforehand: no room to grow, so nothing of it escapes to a
/// function the compiler keeps out of line, and its container, bit count and position stay in
/// registers through a hot loop (the growing writer, which may call into the vector, lived on
/// the stack: every field went through memory). The caller sizes the buffer to a proven bound;
/// a flush that would pass the end is refused and recorded, and `finish_with_end_mark` then
/// reports it.
#[derive(Debug)]
pub(crate) struct SliceBitWriter<'buffer> {
    bytes: &'buffer mut [u8],
    written_bytes: usize,
    container: u64,
    pending_bits: u32,
    has_overflowed: bool,
}

impl<'buffer> SliceBitWriter<'buffer> {
    /// A writer at the start of `bytes`, which must hold the stream and 8 bytes more.
    pub(crate) fn new(bytes: &'buffer mut [u8]) -> SliceBitWriter<'buffer> {
        SliceBitWriter {
            bytes,
            written_bytes: 0,
            container: 0,
            pending_bits: 0,
            has_overflowed: false,
        }
    }

    /// As [`BitWriter::append_bits`].
    #[inline]
    pub(crate) fn append_bits(&mut self, value: u64, bit_count: u32) {
        let mask = (1_u64 << bit_count) - 1;
        self.container |= (value & mask) << self.pending_bits;
        self.pending_bits += bit_count;
    }

    /// Stores the container and moves on by its whole bytes; past the buffer, stores
    /// nothing and records the overflow.
    #[inline]
    pub(crate) fn flush(&mut self) {
        let room = self.bytes.get_mut(self.written_bytes..);
        match room.and_then(<[u8]>::first_chunk_mut::<FLUSH_BYTES>) {
            Some(room) => *room = self.container.to_le_bytes(),
            None => self.has_overflowed = true,
        }
        self.written_bytes += (self.pending_bits / BITS_PER_BYTE) as usize;
        let left_bits = self.pending_bits % BITS_PER_BYTE;
        // Seven whole bytes at most, as a group leaves the container a bit short of full.
        self.container = self.container.wrapping_shr(self.pending_bits - left_bits);
        self.pending_bits = left_bits;
    }

    /// Closes a backward-read stream (a `1` bit, then zeros up to the byte) and returns
    /// its length in bytes, or `None` when a flush passed the buffer's end.
    pub(crate) fn finish_with_end_mark(mut self) -> Option<usize> {
        self.append_bits(1, 1);
        self.finish_padded()
    }

    /// Pads the last byte with zeros (a forward-read description) and returns the length in
    /// bytes, or `None` when a flush passed the buffer's end.
    pub(crate) fn finish_padded(mut self) -> Option<usize> {
        self.flush();
        if self.pending_bits > 0 {
            let [low_byte, ..] = self.container.to_le_bytes();
            match self.bytes.get_mut(self.written_bytes) {
                Some(last) => *last = low_byte,
                None => self.has_overflowed = true,
            }
            self.written_bytes += 1;
        }
        (!self.has_overflowed).then_some(self.written_bytes)
    }
}

/// The grouped flushes against one flush per field.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod tests {
    use super::{BITS_PER_FLUSHED_GROUP, BitWriter};
    use crate::bits::BackwardBitReader;

    /// Fields of widths 0 to 16 with patterns of their own.
    fn fields() -> Vec<(u64, u32)> {
        (0..400_u32)
            .map(|index| (u64::from(index).wrapping_mul(0x9E37_79B9), index % 17))
            .collect()
    }

    /// The fields in groups of at most a flushed group's bits.
    fn written_in_groups(capacity_bytes: usize) -> Vec<u8> {
        let mut writer = BitWriter::with_capacity(capacity_bytes);
        let mut group_bits = 0;
        for (value, width) in fields() {
            if group_bits + width > BITS_PER_FLUSHED_GROUP {
                writer.flush();
                group_bits = 0;
            }
            writer.append_bits(value, width);
            group_bits += width;
        }
        writer.finish_with_end_mark()
    }

    fn written_one_by_one() -> Vec<u8> {
        let mut writer = BitWriter::with_capacity(16);
        for (value, width) in fields() {
            writer.write_bits(value, width);
        }
        writer.finish_with_end_mark()
    }

    #[test]
    fn passing_grouped_fields_give_the_bytes_of_one_flush_per_field() {
        assert_eq!(written_in_groups(64), written_one_by_one());
    }

    #[test]
    fn breaking_a_buffer_far_too_small_grows_instead_of_losing_bytes() {
        assert_eq!(written_in_groups(0), written_one_by_one());
    }

    #[test]
    fn neutral_a_field_of_zero_bits_writes_nothing() {
        let mut with_empty_fields = BitWriter::with_capacity(4);
        let mut without = BitWriter::with_capacity(4);
        with_empty_fields.write_bits(0b101, 3);
        with_empty_fields.write_bits(u64::MAX, 0);
        with_empty_fields.append_bits(u64::MAX, 0);
        without.write_bits(0b101, 3);
        assert_eq!(with_empty_fields.finish_padded(), without.finish_padded());
    }

    #[test]
    fn inverse_the_backward_reader_gives_every_field_back() {
        let stream = written_in_groups(8);
        let mut reader = BackwardBitReader::new(&stream).unwrap();
        for (value, width) in fields().into_iter().rev() {
            let mask = (1_u64 << width) - 1;
            assert_eq!(reader.read_bits(width), value & mask, "width {width}");
            reader.refill();
        }
        assert!(reader.is_exactly_consumed());
    }

    #[test]
    fn derived_a_padded_description_has_exactly_its_whole_and_partial_bytes() {
        for bit_count in 0..=57_u32 {
            let mut writer = BitWriter::with_capacity(0);
            writer.write_bits(u64::MAX, bit_count.min(56));
            writer.write_bits(1, bit_count.saturating_sub(56));
            let expected_bytes = usize::try_from(bit_count.div_ceil(8)).unwrap();
            assert_eq!(
                writer.finish_padded().len(),
                expected_bytes,
                "{bit_count} bits"
            );
        }
    }
}

/// The writer over a sized buffer against the growing one.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod slice_writer_tests {
    use super::{BITS_PER_FLUSHED_GROUP, BitSink, BitWriter, SliceBitWriter};
    use crate::bits::BackwardBitReader;

    fn fields() -> Vec<(u64, u32)> {
        (0..600_u32)
            .map(|index| (u64::from(index).wrapping_mul(0x9E37_79B9_7F4A), index % 23))
            .collect()
    }

    fn append_in_groups(writer: &mut impl BitSink) {
        let mut group_bits = 0;
        for (value, width) in fields() {
            if group_bits + width > BITS_PER_FLUSHED_GROUP {
                writer.flush();
                group_bits = 0;
            }
            writer.append_bits(value, width);
            group_bits += width;
        }
    }

    fn growing() -> Vec<u8> {
        let mut writer = BitWriter::with_capacity(16);
        append_in_groups(&mut writer);
        writer.finish_with_end_mark()
    }

    fn sliced(room_bytes: usize) -> (Vec<u8>, Option<usize>) {
        let mut room = vec![0_u8; room_bytes];
        let mut writer = SliceBitWriter::new(&mut room);
        append_in_groups(&mut writer);
        let written = writer.finish_with_end_mark();
        (room, written)
    }

    #[test]
    fn passing_the_sliced_writer_writes_the_growing_writers_bytes() {
        let expected = growing();
        let (room, written) = sliced(expected.len() + 8);
        assert_eq!(written, Some(expected.len()));
        assert_eq!(room[..expected.len()], expected[..]);
    }

    #[test]
    fn breaking_a_buffer_too_small_is_reported_and_never_passed() {
        let expected = growing();
        let (room, written) = sliced(expected.len() / 2);
        assert_eq!(written, None);
        assert_eq!(room.len(), expected.len() / 2);
    }

    #[test]
    fn neutral_more_room_changes_nothing_in_the_stream() {
        let expected = growing();
        let (room, written) = sliced(expected.len() * 3);
        assert_eq!(written, Some(expected.len()));
        assert_eq!(room[..expected.len()], expected[..]);
    }

    #[test]
    fn inverse_the_backward_reader_gives_every_field_back_from_the_sliced_stream() {
        let expected_length = growing().len();
        let (room, written) = sliced(expected_length + 8);
        let stream = &room[..written.unwrap()];
        let mut reader = BackwardBitReader::new(stream).unwrap();
        for (value, width) in fields().into_iter().rev() {
            let mask = (1_u64 << width) - 1;
            assert_eq!(reader.read_bits(width), value & mask, "width {width}");
            reader.refill();
        }
        assert!(reader.is_exactly_consumed());
    }

    /// The room a stream needs is its length and the 8 bytes of one flush, whatever
    /// its fields: the bound the sequences section sizes its room with.
    #[test]
    fn derived_a_stream_fits_in_its_length_plus_one_flush() {
        let expected = growing();
        let (_, written) = sliced(expected.len() + 8);
        assert_eq!(written, Some(expected.len()));
    }
}

/// Fields put together before they are appended.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod bit_run_tests {
    use super::{BITS_PER_FLUSHED_GROUP, BitRun, BitSink, BitWriter, SliceBitWriter};

    /// Three fields a run, of every width up to 19.
    fn triples() -> Vec<[(u64, u32); 3]> {
        (0..500_u32)
            .map(|index| {
                [3, 7, 13].map(|step| {
                    let value = u64::from(index).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> step;
                    (value, index * step % 20)
                })
            })
            .collect()
    }

    fn append_runs(writer: &mut impl BitSink) {
        for fields in triples() {
            let [first, second, third] =
                fields.map(|(value, width)| BitRun::low_bits(value, width));
            writer.append(first.then(second).then(third));
            writer.flush();
        }
    }

    fn append_fields(writer: &mut impl BitSink) {
        for (value, width) in triples().into_iter().flatten() {
            writer.append_bits(value, width);
            writer.flush();
        }
    }

    fn growing(append: impl Fn(&mut BitWriter)) -> Vec<u8> {
        let mut writer = BitWriter::with_capacity(16);
        append(&mut writer);
        writer.finish_with_end_mark()
    }

    #[test]
    fn passing_a_run_writes_the_bytes_of_its_fields() {
        let expected = growing(append_fields);
        assert_eq!(growing(append_runs), expected);
        let mut room = vec![0; expected.len() + 8];
        let mut writer = SliceBitWriter::new(&mut room);
        append_runs(&mut writer);
        assert_eq!(writer.finish_with_end_mark(), Some(expected.len()));
        assert!(room.starts_with(&expected));
    }

    #[test]
    fn breaking_the_bits_above_a_field_never_reach_the_next_one() {
        let run = BitRun::low_bits(u64::MAX, 3).then(BitRun::low_bits(u64::MAX, 0));
        let expected = BitRun {
            bits: 0b111,
            bit_count: 3,
        };
        assert_eq!(run, expected);
        assert_eq!(BitRun::low_bits(u64::MAX, 63).bits, u64::MAX >> 1);
    }

    #[test]
    fn neutral_an_empty_run_changes_nothing() {
        let run = BitRun::low_bits(0b1_0110, 5);
        assert_eq!(run.then(BitRun::default()), run);
        assert_eq!(BitRun::default().then(run), run);
    }

    #[test]
    fn inverse_the_fields_of_a_run_are_found_back_from_its_lowest_bit() {
        for fields in triples() {
            let mut run = BitRun::default();
            for (value, width) in fields {
                run = run.then(BitRun::low_bits(value, width));
            }
            let mut left = run.bits;
            for (value, width) in fields {
                let mask = (1 << width) - 1;
                assert_eq!(left & mask, value & mask);
                left >>= width;
            }
            assert_eq!(left, 0);
        }
    }

    #[test]
    fn derived_runs_are_put_together_in_any_grouping() {
        for fields in triples() {
            let [first, second, third] =
                fields.map(|(value, width)| BitRun::low_bits(value, width));
            let from_the_left = first.then(second).then(third);
            assert_eq!(from_the_left, first.then(second.then(third)));
            assert!(from_the_left.bit_count <= BITS_PER_FLUSHED_GROUP);
        }
    }
}
