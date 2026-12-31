// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The fast path's output as a zero-filled area of the output vector, written by index.
//!
//! Appending to a `Vec` checks its capacity, stores its length, and keeps a call to grow it, on
//! every copy. In the fused loop, those calls on rare paths made the register allocator keep
//! the loop's values on the stack: the disassembly showed about 45 of the loop's 250
//! instructions per sequence moving values to and from the stack, and every match chunk going
//! through the stack. The C library writes into a buffer sized beforehand, with one bound per
//! sequence and copies allowed to run past the sequence's end (`zstd@5a241e6
//! lib/decompress/zstd_decompress_block.c`, the "overlength" of its wild copies).
//!
//! Safe Rust only writes bytes that are already initialized, so the area is zero-filled
//! in steps (`Vec::resize`, a `memset` that each output byte goes through once), never
//! past the vector's capacity, and cut back to the bytes really decoded when the block
//! ends or is refused. A byte past the real end is never readable from outside: the
//! area exists only inside the fast path.

use crate::block_output::BlockOutput;
use crate::execute::{
    FIRST_LITERAL_COPY_BYTES, NARROW_COPY_BYTES, WIDE_COPY_BYTES, repeating_pattern,
};

/// Bytes the area keeps writable past a sequence's last byte: the first literal copy
/// writes 64 bytes from the run's start, and the chunks of a match round its length up
/// to 32 bytes at most.
pub(crate) const AREA_SLACK_BYTES: usize = FIRST_LITERAL_COPY_BYTES;
/// The least step of the area past what the block is expected to write
/// ([`estimated_remaining_bytes`]): it keeps the steps few when the estimate falls short.
pub(crate) const AREA_GROWTH_BYTES: usize = 1 << 10;
/// Output bytes assumed per literal before a block has executed enough to measure its own rate:
/// Bitcoin blocks give 1.46 (zstd -1) to 1.51 (zstd -3) bytes per literal; any other rate only
/// costs more steps.
const ASSUMED_BYTES_PER_LITERAL_NUMERATOR: usize = 3;
const ASSUMED_BYTES_PER_LITERAL_DENOMINATOR: usize = 2;
/// Literals a block must have consumed before its own rate replaces the assumed one.
const LITERALS_TO_MEASURE_THE_RATE: usize = 256;
/// The margin on an estimate: a quarter more, so that a block close to its rate needs no
/// second step.
const ESTIMATE_MARGIN_DIVISOR: usize = 4;

/// How far a block's execution has gone: what the area's next step is estimated from.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BlockProgress {
    /// The block's literals.
    pub(crate) literal_count: usize,
    /// Literals already written.
    pub(crate) literals_consumed: usize,
    /// Bytes the block has written so far.
    pub(crate) bytes_written: usize,
}

/// The bytes the block is expected to write still: its remaining literals at the block's rate
/// of output bytes per literal so far (the assumed rate until it has consumed enough literals),
/// a quarter more (steps of a fixed 16 KiB zero-filled about 33 KiB for each 17 KiB block of
/// zstd -3).
pub(crate) fn estimated_remaining_bytes(progress: BlockProgress) -> usize {
    let remaining_literals = progress
        .literal_count
        .saturating_sub(progress.literals_consumed);
    let remaining_bytes = if progress.literals_consumed >= LITERALS_TO_MEASURE_THE_RATE {
        remaining_literals.saturating_mul(progress.bytes_written) / progress.literals_consumed
    } else {
        remaining_literals.saturating_mul(ASSUMED_BYTES_PER_LITERAL_NUMERATOR)
            / ASSUMED_BYTES_PER_LITERAL_DENOMINATOR
    };
    remaining_bytes.saturating_add(remaining_bytes / ESTIMATE_MARGIN_DIVISOR)
}

/// Zero-fills `output` up to `wanted_end` plus [`AREA_GROWTH_BYTES`], without going past
/// its capacity (the area never reallocates the vector) nor past `largest_end`. Never
/// shortens it.
pub(crate) fn grow_area(output: &mut impl BlockOutput, wanted_end: usize, largest_end: usize) {
    let target_end = wanted_end
        .saturating_add(AREA_GROWTH_BYTES)
        .min(largest_end)
        .min(output.capacity());
    if target_end > output.len() {
        output.grow_unread_area(target_end);
    }
}

/// Writes the first `count` bytes of `literals` at `position`: a first copy of 64 bytes, then
/// 32-byte chunks. `literals` holds at least 64 readable bytes past the run, and the area as
/// many past `position + count`: `None` otherwise, with the bytes from `position` on left
/// unspecified.
#[expect(
    clippy::inline_always,
    reason = "part of the fused loop, which must stay free of calls"
)]
#[inline(always)]
pub(crate) fn write_literals(
    area: &mut [u8],
    position: usize,
    literals: &[u8],
    count: usize,
) -> Option<()> {
    let first_source = literals.first_chunk::<FIRST_LITERAL_COPY_BYTES>()?;
    let destination = area.get_mut(position..)?;
    *destination.first_chunk_mut::<FIRST_LITERAL_COPY_BYTES>()? = *first_source;
    // Taken by the long runs only, so the branch is mostly predicted.
    let mut copied = FIRST_LITERAL_COPY_BYTES;
    while copied < count {
        let chunk = literals.get(copied..)?.first_chunk::<WIDE_COPY_BYTES>()?;
        *destination
            .get_mut(copied..)?
            .first_chunk_mut::<WIDE_COPY_BYTES>()? = *chunk;
        copied += WIDE_COPY_BYTES;
    }
    Some(())
}

/// Writes the literals as [`write_literals`] does, or exactly when they lack their 64
/// bytes of slack (raw literals read in the block, where the sequences section after the
/// last ones can be shorter): the fused loop leaves those to this copy.
pub(crate) fn write_literals_exactly(
    area: &mut [u8],
    position: usize,
    literals: &[u8],
    count: usize,
) -> Option<()> {
    if write_literals(area, position, literals, count).is_some() {
        return Some(());
    }
    let source = literals.get(..count)?;
    let destination = area.get_mut(position..position.checked_add(count)?)?;
    destination.copy_from_slice(source);
    Some(())
}

/// Copies a match from any offset of 1 or more; `None` for an offset of 0 or beyond `position`, or
/// an area shorter than `position + length + 48`, with the bytes from `position` on left
/// unspecified.
///
/// The first 16 bytes are one copy, which is the whole match five times out of six on Silesia. It is
/// right whatever the offset as long as the match does not reach its own output, since it is read
/// whole before it is written; a match that does repeats its period ([`copy_repeating_match`]). One
/// first copy of 32 bytes was slower, though it saved a branch: its second half often reads what the
/// sequences just before wrote, and the processor then waits for them.
#[expect(
    clippy::inline_always,
    reason = "part of the area loop, which must stay free of calls"
)]
#[inline(always)]
pub(crate) fn copy_any_match(
    area: &mut [u8],
    position: usize,
    offset: usize,
    length: usize,
) -> Option<()> {
    if offset < length.min(NARROW_COPY_BYTES) {
        return copy_repeating_match(area, position, offset, length);
    }
    let source = position.checked_sub(offset)?;
    let first_bytes = *area
        .get(source..source + NARROW_COPY_BYTES)?
        .first_chunk::<NARROW_COPY_BYTES>()?;
    *area
        .get_mut(position..position + NARROW_COPY_BYTES)?
        .first_chunk_mut::<NARROW_COPY_BYTES>()? = first_bytes;
    if length <= NARROW_COPY_BYTES {
        return Some(());
    }
    let rest_start = position + NARROW_COPY_BYTES;
    copy_distant_match(area, rest_start, offset, length - NARROW_COPY_BYTES)
}

/// Copies `part_bytes` bytes of `older` from `part_start` to `position` in the area: wide
/// chunks while the older segment holds a whole one past the part's next byte, then the
/// rest to the byte (less than a chunk, at the segment's end). A wide chunk may write past
/// the part, in the area's slack, as the other copies of the loop do.
#[expect(
    clippy::inline_always,
    reason = "part of the streaming reader's loop, which must stay free of calls"
)]
#[inline(always)]
pub(crate) fn copy_older_part(
    area: &mut [u8],
    position: usize,
    older: &[u8],
    part_start: usize,
    part_bytes: usize,
) -> Option<()> {
    let mut copied = 0;
    while copied < part_bytes {
        let source = older.get(part_start + copied..)?;
        let destination = area.get_mut(position + copied..)?;
        let Some(chunk) = source.first_chunk::<WIDE_COPY_BYTES>() else {
            return copy_short_run(destination, source, part_bytes - copied);
        };
        *destination.first_chunk_mut::<WIDE_COPY_BYTES>()? = *chunk;
        copied += WIDE_COPY_BYTES;
    }
    Some(())
}

/// Copies the first `byte_count` bytes of `source` and no more, for a source that may end there: by
/// chunks of 16 bytes, then by two that overlap, of the largest size the rest holds. `None`, with some of
/// them copied, if one of the two slices is shorter.
#[expect(
    clippy::inline_always,
    reason = "part of the streaming reader's loop, which must stay free of calls"
)]
#[inline(always)]
pub(crate) fn copy_short_run(
    destination: &mut [u8],
    source: &[u8],
    byte_count: usize,
) -> Option<()> {
    let source = source.get(..byte_count)?;
    let destination = destination.get_mut(..byte_count)?;
    let (chunks, rest) = source.as_chunks::<NARROW_COPY_BYTES>();
    let (places, rest_place) = destination.as_chunks_mut::<NARROW_COPY_BYTES>();
    for (place, chunk) in places.iter_mut().zip(chunks) {
        *place = *chunk;
    }
    if rest.len() >= 8 {
        copy_both_ends::<8>(rest_place, rest)
    } else if rest.len() >= 4 {
        copy_both_ends::<4>(rest_place, rest)
    } else {
        for (place, byte) in rest_place.iter_mut().zip(rest) {
            *place = *byte;
        }
        Some(())
    }
}

/// Copies a run of `SIZE` to `2 * SIZE` bytes as its first and its last ones.
#[expect(
    clippy::inline_always,
    reason = "part of the streaming reader's loop, which must stay free of calls"
)]
#[inline(always)]
fn copy_both_ends<const SIZE: usize>(destination: &mut [u8], source: &[u8]) -> Option<()> {
    let (first, last) = (
        *source.first_chunk::<SIZE>()?,
        *source.last_chunk::<SIZE>()?,
    );
    *destination.first_chunk_mut::<SIZE>()? = first;
    *destination.last_chunk_mut::<SIZE>()? = last;
    Some(())
}

/// Copies `length` bytes from `offset` bytes before `position` to `position`, in chunks
/// of `CHUNK` bytes: each chunk is read whole before it is written, and with `offset` at
/// least `CHUNK` it reads only bytes already final. `None` for an offset below `CHUNK` or
/// beyond `position`, or an area shorter than `position + length` rounded up to `CHUNK`,
/// with the bytes from `position` on left unspecified.
///
/// The first chunk is copied from the history to the bytes ahead of the position, the area
/// split there: with an offset of at least a chunk, the chunk lies within the history, so each
/// side has one test, where the loop's induction took about 28 instructions for a match of one
/// chunk (most matches: 79 to 85 % of Silesia's are at most 16 bytes). Only a longer match
/// enters the loop.
#[expect(
    clippy::inline_always,
    reason = "part of the fused loop, which must stay free of calls"
)]
#[inline(always)]
pub(crate) fn copy_match_in_chunks<const CHUNK: usize>(
    area: &mut [u8],
    position: usize,
    offset: usize,
    length: usize,
) -> Option<()> {
    if offset < CHUNK {
        return None;
    }
    let (history, ahead) = area.split_at_mut_checked(position)?;
    let source_start = history.len().checked_sub(offset)?;
    let first_source = history.get(source_start..)?.first_chunk::<CHUNK>()?;
    *ahead.first_chunk_mut::<CHUNK>()? = *first_source;
    if length <= CHUNK {
        return Some(());
    }
    copy_match_rest_in_chunks::<CHUNK>(area, position, offset, length)
}

/// The chunks of a match past its first one, from the chunk at `CHUNK` on, each read
/// whole before it is written.
#[expect(
    clippy::inline_always,
    reason = "part of the fused loop, which must stay free of calls"
)]
#[inline(always)]
fn copy_match_rest_in_chunks<const CHUNK: usize>(
    area: &mut [u8],
    position: usize,
    offset: usize,
    length: usize,
) -> Option<()> {
    let mut copied = CHUNK;
    while copied < length {
        let destination_start = position + copied;
        let source_start = destination_start - offset;
        let chunk = *area.get(source_start..)?.first_chunk::<CHUNK>()?;
        *area
            .get_mut(destination_start..)?
            .first_chunk_mut::<CHUNK>()? = chunk;
        copied += CHUNK;
    }
    Some(())
}

/// Copies a match at least 16 bytes back: 32-byte chunks from 32 bytes back, 16-byte
/// chunks from 16. `None` for a closer match, which the fused loop leaves to
/// [`copy_repeating_match`].
#[expect(
    clippy::inline_always,
    reason = "part of the fused loop, which must stay free of calls"
)]
#[inline(always)]
pub(crate) fn copy_distant_match(
    area: &mut [u8],
    position: usize,
    offset: usize,
    length: usize,
) -> Option<()> {
    if offset >= WIDE_COPY_BYTES {
        return copy_match_in_chunks::<WIDE_COPY_BYTES>(area, position, offset, length);
    }
    copy_match_in_chunks::<NARROW_COPY_BYTES>(area, position, offset, length)
}

/// Copies a match closer than 16 bytes by the repeated pattern of its period: 16-byte chunks
/// written a whole number of periods apart. `None` for an offset of 0, of 16 or more, or beyond
/// `position`, or an area shorter than `position + length + 16`.
#[expect(
    clippy::inline_always,
    reason = "part of the area loop, which must stay free of calls"
)]
#[inline(always)]
pub(crate) fn copy_repeating_match(
    area: &mut [u8],
    position: usize,
    offset: usize,
    length: usize,
) -> Option<()> {
    if offset == 0 || offset >= NARROW_COPY_BYTES {
        return None;
    }
    let period_start = position.checked_sub(offset)?;
    let first_bytes = *area
        .get(period_start..)?
        .first_chunk::<NARROW_COPY_BYTES>()?;
    let (chunk, stride) = repeating_pattern(first_bytes, offset);
    let mut written = 0;
    while written < length {
        *area
            .get_mut(position + written..)?
            .first_chunk_mut::<NARROW_COPY_BYTES>()? = chunk;
        written += stride;
    }
    Some(())
}

/// The area's writes against the byte-by-byte definition of a sequence (RFC 8878,
/// 3.1.1.4: literals, then each byte of the match copied from `offset` bytes back).
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod tests {
    use super::{
        AREA_GROWTH_BYTES, AREA_SLACK_BYTES, copy_distant_match, copy_repeating_match, grow_area,
        write_literals,
    };

    /// Bytes that differ from their neighbours, so a misplaced copy shows.
    fn counting(length: usize, seed: u8) -> Vec<u8> {
        (0..length)
            .map(|index| u8::try_from(index % 251).unwrap().wrapping_mul(7) ^ seed)
            .collect()
    }

    /// The match as the specification copies it: byte after byte.
    fn byte_by_byte_match(history: &[u8], offset: usize, length: usize) -> Vec<u8> {
        let mut output = history.to_vec();
        for _ in 0..length {
            output.push(output[output.len() - offset]);
        }
        output
    }

    /// An area holding `history`, then `room` writable bytes.
    fn area_after(history: &[u8], room: usize) -> Vec<u8> {
        let mut area = history.to_vec();
        area.resize(history.len() + room, 0xEE);
        area
    }

    #[test]
    fn passing_literal_runs_of_every_length_are_written_exactly() {
        let literals = counting(300 + AREA_SLACK_BYTES, 3);
        for count in 0..300 {
            let history = counting(40, 9);
            let mut area = area_after(&history, count + AREA_SLACK_BYTES);
            write_literals(&mut area, history.len(), &literals, count).unwrap();
            assert_eq!(&area[..history.len()], history.as_slice(), "run {count}");
            assert_eq!(
                &area[history.len()..history.len() + count],
                &literals[..count],
                "run {count}"
            );
        }
    }

    #[test]
    fn breaking_an_area_without_its_slack_is_refused() {
        let literals = counting(200, 3);
        let mut area = area_after(&counting(10, 1), 63);
        assert_eq!(write_literals(&mut area, 10, &literals, 0), None);
        let mut short_history = area_after(&counting(20, 1), 64);
        assert_eq!(copy_distant_match(&mut short_history, 20, 21, 5), None);
        assert_eq!(copy_repeating_match(&mut short_history, 20, 0, 5), None);
        assert_eq!(copy_repeating_match(&mut short_history, 20, 16, 5), None);
        let mut tight = area_after(&counting(40, 1), 20);
        assert_eq!(copy_distant_match(&mut tight, 40, 32, 20), None);
    }

    #[test]
    fn neutral_bytes_before_the_position_are_never_written() {
        for (offset, length) in [(16, 3), (17, 40), (32, 32), (33, 100), (1, 50), (15, 7)] {
            let history = counting(200, 5);
            let mut area = area_after(&history, length + AREA_SLACK_BYTES);
            let copied = if offset < 16 {
                copy_repeating_match(&mut area, history.len(), offset, length)
            } else {
                copy_distant_match(&mut area, history.len(), offset, length)
            };
            copied.unwrap();
            assert_eq!(
                &area[..history.len()],
                history.as_slice(),
                "{offset} {length}"
            );
        }
    }

    #[test]
    fn inverse_every_match_is_the_byte_by_byte_copy() {
        let history = counting(300, 11);
        for offset in 1..=200 {
            for length in [3, 4, 15, 16, 17, 31, 32, 33, 63, 64, 65, 130] {
                let expected = byte_by_byte_match(&history, offset, length);
                let mut area = area_after(&history, length + AREA_SLACK_BYTES);
                let copied = if offset < 16 {
                    copy_repeating_match(&mut area, history.len(), offset, length)
                } else {
                    copy_distant_match(&mut area, history.len(), offset, length)
                };
                copied.unwrap();
                assert_eq!(
                    &area[..history.len() + length],
                    expected.as_slice(),
                    "offset {offset} length {length}"
                );
            }
        }
    }

    #[test]
    fn derived_the_area_grows_by_steps_within_capacity_and_its_bound() {
        let mut output: Vec<u8> = Vec::with_capacity(100_000);
        output.extend_from_slice(&counting(1_000, 2));
        let capacity = output.capacity();
        grow_area(&mut output, 2_000, usize::MAX);
        assert_eq!(output.len(), 2_000 + AREA_GROWTH_BYTES);
        assert!(output[1_000..].iter().all(|byte| *byte == 0));
        grow_area(&mut output, 500, usize::MAX);
        assert_eq!(output.len(), 2_000 + AREA_GROWTH_BYTES, "never shortened");
        grow_area(&mut output, 30_000, 31_000);
        assert_eq!(output.len(), 31_000, "stopped at its bound");
        grow_area(&mut output, 99_990, usize::MAX);
        assert_eq!(output.len(), capacity, "stopped at the capacity");
        assert_eq!(output.capacity(), capacity, "never reallocated");
    }
}

/// The estimate the area's steps are sized from.
#[cfg(test)]
mod estimate_tests {
    use super::{BlockProgress, LITERALS_TO_MEASURE_THE_RATE, estimated_remaining_bytes};

    fn progress(literal_count: usize, literals_consumed: usize, bytes_written: usize) -> usize {
        estimated_remaining_bytes(BlockProgress {
            literal_count,
            literals_consumed,
            bytes_written,
        })
    }

    #[test]
    fn passing_halfway_through_a_block_the_estimate_follows_its_own_rate() {
        // Two bytes per literal so far, 5 000 literals left: 10 000 bytes, a quarter more.
        assert_eq!(progress(10_000, 5_000, 10_000), 12_500);
    }

    #[test]
    fn breaking_extreme_counts_saturate_instead_of_overflowing() {
        let estimate = progress(usize::MAX, LITERALS_TO_MEASURE_THE_RATE, usize::MAX);
        let remaining = usize::MAX / LITERALS_TO_MEASURE_THE_RATE;
        assert_eq!(estimate, remaining + remaining / 4);
    }

    #[test]
    fn neutral_a_block_with_every_literal_written_expects_nothing_more() {
        assert_eq!(progress(4_000, 4_000, 9_000), 0);
        assert_eq!(progress(0, 0, 0), 0);
    }

    #[test]
    fn inverse_the_assumed_rate_gives_way_to_the_measured_one() {
        let before_measure = LITERALS_TO_MEASURE_THE_RATE - 1;
        // 1.5 bytes per literal assumed, a quarter more.
        assert_eq!(progress(before_measure + 800, before_measure, 0), 1_500);
        // Four bytes per literal measured on the first 256.
        let measured = progress(
            LITERALS_TO_MEASURE_THE_RATE + 800,
            LITERALS_TO_MEASURE_THE_RATE,
            4 * LITERALS_TO_MEASURE_THE_RATE,
        );
        assert_eq!(measured, 4_000);
    }

    #[test]
    fn derived_a_block_at_the_assumed_rate_fits_its_first_step_within_a_quarter() {
        for literal_count in [1_000, 11_500, 87_000] {
            let block_bytes = literal_count * 3 / 2;
            let first_step = progress(literal_count, 0, 0);
            assert!(first_step >= block_bytes, "{literal_count}");
            assert!(
                first_step <= block_bytes + block_bytes / 4,
                "{literal_count}"
            );
        }
    }
}

/// A match's first chunk copied between the history and the bytes ahead of the position, with
/// one test for each side, and the loop entered only past it.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod first_chunk_tests {
    use super::{WIDE_COPY_BYTES, copy_match_in_chunks};
    use crate::execute::NARROW_COPY_BYTES;

    /// Bytes that differ from their neighbours, so a misplaced copy shows.
    fn varied(length: usize, seed: u8) -> Vec<u8> {
        (0..length)
            .map(|index| u8::try_from(index % 241).unwrap().wrapping_mul(11) ^ seed)
            .collect()
    }

    /// The history followed by `room` bytes of a filler.
    fn with_room(history: &[u8], room: usize) -> Vec<u8> {
        let mut area = history.to_vec();
        area.resize(history.len() + room, 0xA5);
        area
    }

    /// The match as the specification copies it, byte after byte.
    fn byte_by_byte(history: &[u8], offset: usize, length: usize) -> Vec<u8> {
        let mut output = history.to_vec();
        for _ in 0..length {
            output.push(output[output.len() - offset]);
        }
        output
    }

    #[test]
    fn passing_a_match_of_one_chunk_or_less_is_its_first_chunk_alone() {
        let history = varied(200, 3);
        for offset in WIDE_COPY_BYTES..=96 {
            for length in 3..=WIDE_COPY_BYTES {
                let mut area = with_room(&history, WIDE_COPY_BYTES);
                copy_match_in_chunks::<WIDE_COPY_BYTES>(&mut area, 200, offset, length).unwrap();
                let expected = byte_by_byte(&history, offset, length);
                assert_eq!(
                    &area[..200 + length],
                    expected.as_slice(),
                    "{offset} {length}"
                );
            }
        }
    }

    #[test]
    fn breaking_no_room_for_the_first_chunk_or_an_offset_past_the_start_is_refused() {
        let history = varied(100, 5);
        let mut short = with_room(&history, WIDE_COPY_BYTES - 1);
        assert_eq!(
            copy_match_in_chunks::<WIDE_COPY_BYTES>(&mut short, 100, 40, 3),
            None
        );
        let mut roomy = with_room(&history, 200);
        assert_eq!(
            copy_match_in_chunks::<WIDE_COPY_BYTES>(&mut roomy, 100, 101, 3),
            None
        );
        assert_eq!(
            copy_match_in_chunks::<WIDE_COPY_BYTES>(&mut roomy, 300, 40, 3),
            None,
            "a position past the area"
        );
        assert_eq!(
            copy_match_in_chunks::<WIDE_COPY_BYTES>(&mut roomy, 100, WIDE_COPY_BYTES - 1, 3),
            None,
            "closer than a chunk"
        );
    }

    #[test]
    fn neutral_the_history_is_left_as_it_was() {
        let history = varied(300, 7);
        for (offset, length) in [(32, 3), (32, 32), (33, 33), (64, 200), (290, 31)] {
            let mut area = with_room(&history, length + WIDE_COPY_BYTES);
            copy_match_in_chunks::<WIDE_COPY_BYTES>(&mut area, 300, offset, length).unwrap();
            assert_eq!(&area[..300], history.as_slice(), "{offset} {length}");
        }
    }

    #[test]
    fn inverse_matches_past_their_first_chunk_come_back_byte_for_byte() {
        let history = varied(400, 9);
        for offset in NARROW_COPY_BYTES..=120 {
            for length in [17, 31, 32, 33, 47, 48, 63, 64, 65, 97, 200] {
                let mut area = with_room(&history, length + WIDE_COPY_BYTES);
                let copied = if offset >= WIDE_COPY_BYTES {
                    copy_match_in_chunks::<WIDE_COPY_BYTES>(&mut area, 400, offset, length)
                } else {
                    copy_match_in_chunks::<NARROW_COPY_BYTES>(&mut area, 400, offset, length)
                };
                copied.unwrap();
                let expected = byte_by_byte(&history, offset, length);
                assert_eq!(
                    &area[..400 + length],
                    expected.as_slice(),
                    "{offset} {length}"
                );
            }
        }
    }

    #[test]
    fn derived_both_chunk_widths_write_the_same_match_from_32_bytes_back() {
        let history = varied(300, 13);
        for offset in WIDE_COPY_BYTES..=100 {
            for length in [3, 16, 17, 32, 33, 80] {
                let mut wide = with_room(&history, length + WIDE_COPY_BYTES);
                let mut narrow = wide.clone();
                copy_match_in_chunks::<WIDE_COPY_BYTES>(&mut wide, 300, offset, length).unwrap();
                copy_match_in_chunks::<NARROW_COPY_BYTES>(&mut narrow, 300, offset, length)
                    .unwrap();
                assert_eq!(
                    &wide[..300 + length],
                    &narrow[..300 + length],
                    "{offset} {length}"
                );
            }
        }
    }
}

/// The copies that may not read past the end of their source.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod short_run_tests {
    use super::{AREA_SLACK_BYTES, copy_older_part, copy_short_run};

    fn counted(length: usize) -> Vec<u8> {
        (1..=u8::MAX).cycle().take(length).collect()
    }

    #[test]
    fn passing_a_run_of_every_length_is_copied_to_the_byte() {
        for length in 0..=70 {
            let source = counted(length);
            let mut destination = vec![0; length + 3];
            copy_short_run(&mut destination, &source, length).unwrap();
            assert_eq!(destination[..length], source[..], "{length} bytes");
            assert_eq!(destination[length..], [0; 3], "{length} bytes");
        }
    }

    #[test]
    fn breaking_a_run_longer_than_a_slice_is_not_copied() {
        for length in 1..=40 {
            let source = counted(length);
            let mut long = vec![0; length];
            assert_eq!(copy_short_run(&mut long, &source[1..], length), None);
            let mut short = vec![0; length - 1];
            assert_eq!(copy_short_run(&mut short, &source, length), None);
        }
    }

    /// The last bytes of a dictionary, where no whole chunk is left to read.
    #[test]
    fn derived_the_end_of_an_older_segment_is_copied_whatever_is_left_of_it() {
        let older = counted(200);
        for part_start in 100..200 {
            for part_bytes in 1..=200 - part_start {
                let mut area = vec![0; 10 + part_bytes + AREA_SLACK_BYTES];
                copy_older_part(&mut area, 10, &older, part_start, part_bytes).unwrap();
                let part = &older[part_start..part_start + part_bytes];
                assert_eq!(
                    area[10..10 + part_bytes],
                    *part,
                    "{part_start} {part_bytes}"
                );
                assert_eq!(area[..10], [0; 10]);
            }
        }
    }
}
