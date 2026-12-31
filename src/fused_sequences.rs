// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The fast path of a compressed block's sequences: each sequence is decoded and executed at
//! once, with no list of sequences in between, so that the copies of one sequence overlap the
//! bit reading of the next in the processor (the decoding loop is bound by the latency of its
//! bit reader, the copies by their loads and stores: fused, each runs in the other's shadow).
//! The C library's decoder decodes and executes in one loop too (`zstd@5a241e6 CHANGELOG`,
//! v1.5.0: "Decompression loop refactor"); this code is our own.
//!
//! Every check of the exact path is kept here as a condition, and the fast path never
//! reports an error: when a condition fails it stops, the caller cuts the output back to
//! the block's start, restores the repeat offsets and decodes the block again by the
//! exact path (`decode_bitstream`, `regenerated_size`, `execute_sequences`), which gives
//! the precise refusal. Refusals therefore stay what they were, variant for variant and
//! value for value; only valid blocks take the fast path to its end.
//!
//! Almost every sequence goes through the area loop (`area_loop`). This module prepares it, executes
//! the few sequences it stops at and the last one of the block, and holds the loop of the blocks
//! whose matches lie far back in a long history.

use crate::block_output::BlockOutput;

use crate::area_loop::{AreaLoop, LoopPlace, LoopStop, ResolvedSequence};
use crate::bits::SequenceBitReader;
use crate::execute::{
    History, OlderBytes, OlderSegment, WIDE_COPY_BYTES, append_literals, copy_at_offset,
};
use crate::output_area::{
    AREA_SLACK_BYTES, BlockProgress, copy_any_match, estimated_remaining_bytes, grow_area,
    write_literals, write_literals_exactly,
};
use crate::sequences::{
    PackedStates, SectionHead, SequenceDecoding, read_sequence_and_next_states,
    read_sequence_values,
};

/// History beyond which a match may come from out of the caches: 16 MiB, where the C library
/// starts considering its prefetching decoder (`zstd@5a241e6
/// lib/decompress/zstd_decompress_block.c`, `totalHistorySize > (1u << 24)`).
const PREFETCH_HISTORY_BYTES: usize = 1 << 24;
/// Offset codes from 24 up name offsets of at least 16 MiB (RFC 8878, 3.1.1.3.2.1.1:
/// `Offset_Value = (1 << code) + extra bits`).
const LONG_OFFSET_CODE: u8 = 24;
/// The prefetching loop pays when at least 1 state in 32 of the offset table names such
/// an offset (our threshold; the C library's heuristic is of the same order).
const LONG_OFFSET_SHARE_DIVISOR: usize = 32;
/// A block of fewer sequences has too few matches to ask for them together.
const PREFETCH_DEPTH: usize = 8;

/// Whether sequences are read before those already read are executed: known when the loops are
/// compiled.
const READS_AHEAD: bool = true;
const READS_IN_ORDER: bool = !READS_AHEAD;

/// How the fast path ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FastPathOutcome {
    /// The block is decoded and executed, exactly as the exact path would have.
    Completed,
    /// A condition failed: the block must be decoded again by the exact path.
    NeedsExactPath,
}

/// What a block's fast path reads and how much it may write.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FastBlock<'block, Older> {
    /// The section's count and bitstream (its tables are already read).
    pub(crate) head: SectionHead<'block>,
    /// The block's literals, followed by bytes that wide copies may read past the last
    /// one (never copied to the output).
    pub(crate) literals_with_slack: &'block [u8],
    /// How many literals the block has.
    pub(crate) literal_count: usize,
    /// The most bytes the block may append: the smallest of `Block_Maximum_Size`, the
    /// room left under the output limit, and the content size still announced.
    pub(crate) room_bytes: usize,
    /// The older segment of the window, apart from the output (the streaming reader's
    /// ring after it wraps): [`OlderSegment`], or `NoOlderSegment`, with which the
    /// one-shot path is compiled without the older segment's branches.
    pub(crate) older_segment: Older,
}

impl<'block, Older> FastBlock<'block, Older> {
    /// The same block with `older_segment` as its older segment.
    pub(crate) fn with_older_segment<Other>(
        self,
        older_segment: Other,
    ) -> FastBlock<'block, Other> {
        FastBlock {
            head: self.head,
            literals_with_slack: self.literals_with_slack,
            literal_count: self.literal_count,
            room_bytes: self.room_bytes,
            older_segment,
        }
    }
}

/// Decodes and executes the sequences of `block`, appending to `output`. The repeat
/// offsets are updated only when the block completes. Blocks whose matches may lie far
/// back in a long history take the prefetching loop ([`uses_prefetching_loop`]).
///
/// A function of its own: inlined into the frame's decoder, the registers of its loop were
/// allocated over the whole decoder, and a change in a cold path (literals, tables, the exact
/// path) moved the loop's cycles by several percent.
#[inline(never)]
pub(crate) fn decode_and_execute<'block, Older: OlderBytes<'block>>(
    decoding: &SequenceDecoding,
    block: FastBlock<'block, Older>,
    history: &History<'_>,
    repeat_offsets: &mut [u32; 3],
    output: &mut impl BlockOutput,
) -> FastPathOutcome {
    if uses_prefetching_loop(decoding, &block, history, output.len()) {
        return decode_and_execute_prefetching(decoding, block, history, repeat_offsets, output);
    }
    decode_and_execute_in_order(decoding, block, history, repeat_offsets, output)
}

/// Each sequence decoded then executed at once: the loop of every block of a frame shorter than
/// [`PREFETCH_HISTORY_BYTES`].
fn decode_and_execute_in_order<'block, Older: OlderBytes<'block>>(
    decoding: &SequenceDecoding,
    block: FastBlock<'block, Older>,
    history: &History<'_>,
    repeat_offsets: &mut [u32; 3],
    output: &mut impl BlockOutput,
) -> FastPathOutcome {
    decode_and_execute_in_area::<READS_IN_ORDER, _>(
        decoding,
        block,
        history,
        repeat_offsets,
        output,
    )
}

/// The sequences of `block` are written in a zero-filled area of the output (`output_area`) by a loop that makes no call: what it does not do (more room, literals without
/// their slack, a refusal) stops it, is handled here, and the loop resumes. The last sequence is
/// executed by appending.
fn decode_and_execute_in_area<'block, const IS_READ_AHEAD: bool, Older: OlderBytes<'block>>(
    decoding: &SequenceDecoding,
    block: FastBlock<'block, Older>,
    history: &History<'_>,
    repeat_offsets: &mut [u32; 3],
    output: &mut impl BlockOutput,
) -> FastPathOutcome {
    let Some(mut stream) = SequenceStream::start(decoding, &block.head, *repeat_offsets) else {
        return FastPathOutcome::NeedsExactPath;
    };
    let frame_start = history.frame_start;
    let older_segment = block.older_segment;
    let mut cursor = BlockCursor::start(block, history, output.len());
    let largest_area_end = frame_start
        .saturating_add(cursor.frame_bytes_limit)
        .saturating_add(AREA_SLACK_BYTES);
    let block_start_frame_bytes = cursor.frame_bytes;
    let first_area_end = cursor.area_end_wanted(frame_start, block_start_frame_bytes);
    grow_area(output, first_area_end, largest_area_end);
    while stream.remaining_sequences > 1 {
        let Some(area) = output.as_mut_slice().get_mut(frame_start..) else {
            return FastPathOutcome::NeedsExactPath;
        };
        let stopped =
            match execute_in_area::<IS_READ_AHEAD>(&mut stream, &mut cursor, area, older_segment) {
                AreaStop::BeforeLastSequence => break,
                AreaStop::Finished { frame_bytes } => {
                    output.truncate(frame_start + frame_bytes);
                    *repeat_offsets = stream.offsets;
                    return FastPathOutcome::Completed;
                }
                AreaStop::Refused => return FastPathOutcome::NeedsExactPath,
                AreaStop::Stopped(sequence) => sequence,
            };
        let handled =
            execute_stopped_sequence(stopped, &mut cursor, output, frame_start, older_segment);
        if handled == FastPathOutcome::NeedsExactPath {
            return FastPathOutcome::NeedsExactPath;
        }
        let next_area_end = cursor.area_end_wanted(frame_start, block_start_frame_bytes);
        grow_area(output, next_area_end, largest_area_end);
    }
    let block_end = BlockEnd {
        frame_start,
        older_segment,
    };
    finish_block(stream, cursor, repeat_offsets, output, block_end)
}

/// Why [`execute_in_area`] stopped.
enum AreaStop {
    /// Every sequence but the last is executed.
    BeforeLastSequence,
    /// The block is written to its end: how many bytes the frame then has.
    Finished { frame_bytes: usize },
    /// A sequence the area loop does not execute, already read and its offset resolved.
    Stopped(ResolvedSequence),
    /// A read refused: the exact path decodes the block.
    Refused,
}

/// The farthest back the area loop looks for a match: its positions, which start there, stay below
/// 2^32 with a block and its slack after them. A match from farther stops it.
const LARGEST_LOOP_REACH_BYTES: usize = (1 << 31) - 1;

/// The first byte of the frame's output the area loop sees, `frame_bytes` being decoded: the first
/// one the window reaches.
fn first_byte_in_reach(frame_bytes: usize, window_bytes: usize) -> usize {
    frame_bytes.saturating_sub(window_bytes.min(LARGEST_LOOP_REACH_BYTES))
}

/// Runs the area loop ([`AreaLoop`]) from where `stream` and `cursor` stand, then moves them to where
/// it stopped. `area` is the frame's output from its start.
fn execute_in_area<'older, const IS_READ_AHEAD: bool>(
    stream: &mut SequenceStream<'_, '_>,
    cursor: &mut BlockCursor<'_>,
    area: &mut [u8],
    older_segment: impl OlderBytes<'older>,
) -> AreaStop {
    let Some(unread_bit_count) = stream.reader.unread_bit_count() else {
        return AreaStop::Refused;
    };
    let loop_start = first_byte_in_reach(cursor.frame_bytes, cursor.window_bytes);
    let area_end = cursor
        .frame_bytes_limit
        .saturating_add(AREA_SLACK_BYTES)
        .min(area.len());
    let Some(loop_area) = area.get_mut(loop_start..area_end) else {
        return AreaStop::Refused;
    };
    let area_loop = AreaLoop {
        decoding: stream.decoding,
        bitstream: stream.bitstream,
        literals: cursor.remaining_literals,
        window_bytes: cursor.window_bytes,
        // Past the first byte the window reaches, none of its bytes is before the frame's output.
        older_segment: if loop_start == 0 {
            older_segment
        } else {
            Default::default()
        },
    };
    let mut place = LoopPlace {
        states: stream.states.unpack(),
        offsets: stream.offsets,
        remaining_sequences: stream.remaining_sequences,
        unread_bit_count,
        literal_position: 0,
        position: u32::try_from(cursor.frame_bytes - loop_start).unwrap_or(u32::MAX),
    };
    let stop = if IS_READ_AHEAD {
        area_loop.execute_reading_ahead(&mut place, loop_area)
    } else {
        area_loop.execute(&mut place, loop_area)
    };
    if matches!(stop, LoopStop::BeforeLastSequence)
        && loop_start == 0
        && let Some(frame_bytes) = cursor.finish(&area_loop, &mut place, loop_area)
    {
        stream.offsets = place.offsets;
        return AreaStop::Finished { frame_bytes };
    }
    let position = usize::try_from(place.position).unwrap_or(usize::MAX);
    let literal_position = usize::try_from(place.literal_position).unwrap_or(usize::MAX);
    let has_moved = stream.move_to(&place).is_some()
        && cursor
            .move_to(literal_position, loop_start + position)
            .is_some();
    if !has_moved {
        return AreaStop::Refused;
    }
    match stop {
        LoopStop::BeforeLastSequence => AreaStop::BeforeLastSequence,
        LoopStop::Stopped(sequence) => AreaStop::Stopped(sequence),
        LoopStop::BeforeLongRead => stream
            .next_sequence_before_last()
            .map_or(AreaStop::Refused, AreaStop::Stopped),
        LoopStop::PastFirstBit => AreaStop::Refused,
    }
}

/// A sequence the area loop stopped at: refused if the exact path refuses it; written in
/// the area if it has room, its literals exactly when they lack their slack and a close
/// match by its repeated pattern; otherwise appended past the area cut back to the real
/// output (the area grows again after it). A match that starts in the older segment of
/// the window is written by [`execute_stopped_from_older_segment`].
fn execute_stopped_sequence<'older>(
    sequence: ResolvedSequence,
    cursor: &mut BlockCursor<'_>,
    output: &mut impl BlockOutput,
    frame_start: usize,
    older_segment: impl OlderBytes<'older>,
) -> FastPathOutcome {
    let Some(span) = cursor.admit(sequence, sequence.offset_bytes, cursor.frame_bytes_limit) else {
        let segment = older_segment.segment();
        if segment.is_empty() {
            return FastPathOutcome::NeedsExactPath;
        }
        return execute_stopped_from_older_segment(sequence, cursor, output, frame_start, segment);
    };
    let area_bytes = output.len().saturating_sub(frame_start);
    if span.frame_bytes_after + AREA_SLACK_BYTES > area_bytes {
        output.truncate(frame_start + cursor.frame_bytes);
        return cursor.execute_resolved(sequence, output);
    }
    let Some(area) = output.as_mut_slice().get_mut(frame_start..) else {
        return FastPathOutcome::NeedsExactPath;
    };
    let literals = cursor.remaining_literals;
    let literals_start = cursor.frame_bytes;
    let match_start = literals_start + sequence.literal_count;
    let literals_copy =
        write_literals_exactly(area, literals_start, literals, sequence.literal_count);
    if literals_copy.is_none() {
        return FastPathOutcome::NeedsExactPath;
    }
    let match_copy = copy_any_match(
        area,
        match_start,
        sequence.offset_bytes,
        sequence.match_length,
    );
    if match_copy.is_none() {
        return FastPathOutcome::NeedsExactPath;
    }
    cursor.advance(span);
    FastPathOutcome::Completed
}

/// A match that starts in the older segment of the window (the streaming reader's ring
/// after it wraps), stopped by the area loop as a match before the frame's output: its
/// literals, then the segment's part of the match, then the part that continues at the
/// output's start, written in the area if it has room, appended otherwise. Refused, for
/// the exact path to refuse it precisely, unless every condition holds
/// ([`BlockCursor::admit_from_older_segment`]). Cold: only blocks after a wrap take it,
/// and the area loop's code stays as it was.
#[cold]
#[inline(never)]
fn execute_stopped_from_older_segment(
    sequence: ResolvedSequence,
    cursor: &mut BlockCursor<'_>,
    output: &mut impl BlockOutput,
    frame_start: usize,
    older_segment: OlderSegment<'_>,
) -> FastPathOutcome {
    let Some(span) = cursor.admit_from_older_segment(sequence, older_segment) else {
        return FastPathOutcome::NeedsExactPath;
    };
    let area_bytes = output.len().saturating_sub(frame_start);
    if span.frame_bytes_after + AREA_SLACK_BYTES > area_bytes {
        output.truncate(frame_start + cursor.frame_bytes);
        return cursor.append_from_older_segment(sequence, older_segment, output);
    }
    let Some(area) = output.as_mut_slice().get_mut(frame_start..) else {
        return FastPathOutcome::NeedsExactPath;
    };
    let literals = cursor.remaining_literals;
    let match_start = cursor.frame_bytes + sequence.literal_count;
    let literals_copy =
        write_literals_exactly(area, cursor.frame_bytes, literals, sequence.literal_count);
    if literals_copy.is_none() {
        return FastPathOutcome::NeedsExactPath;
    }
    let match_copy = copy_match_from_older_segment(area, match_start, sequence, older_segment);
    if match_copy.is_none() {
        return FastPathOutcome::NeedsExactPath;
    }
    cursor.advance(span);
    FastPathOutcome::Completed
}

/// Writes at `match_start` in the area (the frame's output from its start) a match that
/// starts in the older segment: the segment's part, then, if the match is longer, the
/// part that continues at the area's start, `offset` bytes back. `None` if the area is
/// too short, with the bytes from `match_start` on left unspecified.
fn copy_match_from_older_segment(
    area: &mut [u8],
    match_start: usize,
    sequence: ResolvedSequence,
    older_segment: OlderSegment<'_>,
) -> Option<()> {
    let distance_into_older = sequence.offset_bytes.checked_sub(match_start)?;
    let older_part = older_segment.match_part(distance_into_older, sequence.match_length);
    let older_part_end = match_start.checked_add(older_part.len())?;
    area.get_mut(match_start..older_part_end)?
        .copy_from_slice(older_part);
    let output_part_bytes = sequence.match_length - older_part.len();
    if output_part_bytes == 0 {
        return Some(());
    }
    // The older part ends at the offset itself: the rest starts at the area's start.
    copy_any_match(
        area,
        older_part_end,
        sequence.offset_bytes,
        output_part_bytes,
    )
}

/// Up to this size, a block has its whole area at once.
const SMALL_BLOCK_BYTES: usize = 4_096;

/// What the last sequence of a block may reach besides the output.
#[derive(Debug, Clone, Copy)]
struct BlockEnd<Older> {
    frame_start: usize,
    older_segment: Older,
}

/// Executes the last sequence, then the literals after it: in the area if it has room, or cut back to the
/// real output and appended to it. The repeat offsets are updated only when the block completes.
fn finish_block<'older>(
    mut stream: SequenceStream<'_, '_>,
    mut cursor: BlockCursor<'_>,
    repeat_offsets: &mut [u32; 3],
    output: &mut impl BlockOutput,
    block_end: BlockEnd<impl OlderBytes<'older>>,
) -> FastPathOutcome {
    let real_end = block_end.frame_start + cursor.frame_bytes;
    if output.len() < real_end {
        // Not reached: the area only grows past the real output.
        return FastPathOutcome::NeedsExactPath;
    }
    let Some(last_sequence) = stream.next_sequence() else {
        return FastPathOutcome::NeedsExactPath;
    };
    let area = output.as_mut_slice().get_mut(block_end.frame_start..);
    let end_in_area = area.and_then(|area| {
        cursor.write_last_in_area(
            last_sequence,
            area,
            stream.decoding,
            block_end.older_segment,
        )
    });
    if let Some(frame_bytes) = end_in_area
        && stream.reader.is_exactly_consumed()
    {
        output.truncate(block_end.frame_start + frame_bytes);
        *repeat_offsets = stream.offsets;
        return FastPathOutcome::Completed;
    }
    output.truncate(real_end);
    let last_outcome =
        cursor.execute_last_or_from_older(last_sequence, block_end.older_segment, output);
    if last_outcome == FastPathOutcome::NeedsExactPath
        || !stream.reader.is_exactly_consumed()
        || cursor.append_last_literals(output) == FastPathOutcome::NeedsExactPath
    {
        return FastPathOutcome::NeedsExactPath;
    }
    *repeat_offsets = stream.offsets;
    FastPathOutcome::Completed
}

/// The fewest bytes of a block's last match that are copied in one piece. The loop copies 32 bytes
/// at a time, each after its own tests: right for the matches of a few bytes that fill a block, three
/// times too slow for the one long match of a block that repeats what came long before.
const FEWEST_BYTES_COPIED_IN_ONE_PIECE: usize = 256;

/// Writes the last sequence of a block at `position` in the area, as [`AreaLoop::write_sequence`] does
/// and with its refusals. A long match that ends before it starts, all of it in the area, is written as
/// a match of one chunk, which makes every test, then the rest in one copy between two parts of the area
/// that cannot share a byte: without the room, or if the match reached itself, nothing is copied.
fn write_last_sequence<'older>(
    area_loop: AreaLoop<'_, impl OlderBytes<'older>>,
    area: &mut [u8],
    position: usize,
    sequence: ResolvedSequence,
) -> Option<()> {
    let ResolvedSequence {
        literal_count,
        match_length,
        offset_bytes,
    } = sequence;
    let position_in_loop = u32::try_from(position).ok()?;
    let match_start = position.checked_add(literal_count)?;
    let is_long = match_length >= FEWEST_BYTES_COPIED_IN_ONE_PIECE;
    let is_apart_in_the_area = (match_length..=match_start).contains(&offset_bytes);
    if !is_long || !is_apart_in_the_area {
        return area_loop.write_sequence(area, 0, position_in_loop, sequence);
    }
    let first_chunk = ResolvedSequence {
        match_length: WIDE_COPY_BYTES,
        ..sequence
    };
    area_loop.write_sequence(area, 0, position_in_loop, first_chunk)?;
    let rest_start = match_start + WIDE_COPY_BYTES;
    let rest_bytes = match_length - WIDE_COPY_BYTES;
    let (written, ahead) = area.split_at_mut_checked(rest_start)?;
    let source_start = rest_start.checked_sub(offset_bytes)?;
    let source = written.get(source_start..source_start.checked_add(rest_bytes)?)?;
    ahead.get_mut(..rest_bytes)?.copy_from_slice(source);
    Some(())
}

/// Where the execution of a block stands. The literals left and the frame's length move, the rest
/// are the block's bounds. The literals left are a slice that shrinks from the front, cut to at most
/// 64 bytes past the last literal, so that its length gives their count.
struct BlockCursor<'block> {
    /// The literals not yet copied, followed by at most [`AREA_SLACK_BYTES`] readable
    /// bytes.
    remaining_literals: &'block [u8],
    /// How many readable bytes follow the last literal in `remaining_literals`: 64,
    /// unless the block's literals lie in the block with fewer bytes after them. Fixed
    /// for the block, and read outside the loop only.
    literal_slack_bytes: usize,
    /// How many literals the block has (read outside the loop only).
    block_literal_count: usize,
    /// Bytes of the frame decoded so far, this block's included.
    frame_bytes: usize,
    /// The most frame bytes the block may reach: those before it plus its room.
    frame_bytes_limit: usize,
    /// The frame's `Window_Size`, as a byte count.
    window_bytes: usize,
}

impl<'block> BlockCursor<'block> {
    fn start<Older: Copy>(
        block: FastBlock<'block, Older>,
        history: &History<'_>,
        output_bytes: usize,
    ) -> BlockCursor<'block> {
        let frame_bytes = output_bytes.saturating_sub(history.frame_start);
        // The literals and their slack, no more: the loop's test of a sequence's literals
        // against the slice's length then also covers their 64-byte copy.
        let trimmed_end = block.literal_count.saturating_add(AREA_SLACK_BYTES);
        let remaining_literals = block
            .literals_with_slack
            .get(..trimmed_end)
            .unwrap_or(block.literals_with_slack);
        BlockCursor {
            remaining_literals,
            literal_slack_bytes: remaining_literals.len().saturating_sub(block.literal_count),
            block_literal_count: block.literal_count,
            frame_bytes,
            frame_bytes_limit: frame_bytes.saturating_add(block.room_bytes),
            window_bytes: usize::try_from(history.window_size_bytes).unwrap_or(usize::MAX),
        }
    }

    /// Copies the sequence's literals and its match if every condition of the exact path
    /// holds ([`BlockCursor::admit`]), appending them to `output`.
    #[expect(
        clippy::inline_always,
        reason = "without it the bench build calls this once per sequence (see the module documentation)"
    )]
    #[inline(always)]
    fn execute_resolved(
        &mut self,
        sequence: ResolvedSequence,
        output: &mut impl BlockOutput,
    ) -> FastPathOutcome {
        let Some(span) = self.admit(sequence, sequence.offset_bytes, self.frame_bytes_limit) else {
            return FastPathOutcome::NeedsExactPath;
        };
        append_literals(output, self.remaining_literals, sequence.literal_count);
        copy_at_offset(output, sequence.offset_bytes, sequence.match_length);
        self.advance(span);
        FastPathOutcome::Completed
    }

    /// [`BlockCursor::execute_resolved`], or, for a match that starts in the older
    /// segment of the window, [`BlockCursor::append_from_older_segment`]: nothing is
    /// written when the first refuses.
    #[expect(
        clippy::inline_always,
        reason = "the prefetching loop calls it once per sequence"
    )]
    #[inline(always)]
    fn execute_resolved_or_from_older<'older>(
        &mut self,
        sequence: ResolvedSequence,
        older_segment: impl OlderBytes<'older>,
        output: &mut impl BlockOutput,
    ) -> FastPathOutcome {
        if self.execute_resolved(sequence, output) == FastPathOutcome::Completed {
            return FastPathOutcome::Completed;
        }
        let segment = older_segment.segment();
        if segment.is_empty() {
            return FastPathOutcome::NeedsExactPath;
        }
        self.append_from_older_segment(sequence, segment, output)
    }

    /// [`BlockCursor::execute_resolved_or_from_older`] for the last sequence of a block, out of
    /// every loop: a long match that ends before it starts is appended in one piece, where the
    /// loops append 32 bytes at a time.
    fn execute_last_or_from_older<'older>(
        &mut self,
        sequence: ResolvedSequence,
        older_segment: impl OlderBytes<'older>,
        output: &mut impl BlockOutput,
    ) -> FastPathOutcome {
        let is_long = sequence.match_length >= FEWEST_BYTES_COPIED_IN_ONE_PIECE;
        if !is_long || sequence.offset_bytes < sequence.match_length {
            return self.execute_resolved_or_from_older(sequence, older_segment, output);
        }
        let admitted = self.admit(sequence, sequence.offset_bytes, self.frame_bytes_limit);
        let Some(span) = admitted else {
            return self.execute_resolved_or_from_older(sequence, older_segment, output);
        };
        append_literals(output, self.remaining_literals, sequence.literal_count);
        let Some(match_start) = output.len().checked_sub(sequence.offset_bytes) else {
            // Not reached: an admitted match starts in the frame's own output.
            return FastPathOutcome::NeedsExactPath;
        };
        output.extend_from_within(match_start..match_start + sequence.match_length);
        self.advance(span);
        FastPathOutcome::Completed
    }

    /// Appends the sequence's literals and its match from the older segment, if every
    /// condition holds ([`BlockCursor::admit_from_older_segment`]). Cold: the area loop writes
    /// those that have their room.
    #[cold]
    #[inline(never)]
    fn append_from_older_segment(
        &mut self,
        sequence: ResolvedSequence,
        older_segment: OlderSegment<'_>,
        output: &mut impl BlockOutput,
    ) -> FastPathOutcome {
        let Some(span) = self.admit_from_older_segment(sequence, older_segment) else {
            return FastPathOutcome::NeedsExactPath;
        };
        append_literals(output, self.remaining_literals, sequence.literal_count);
        let distance_into_older =
            sequence.offset_bytes - (self.frame_bytes + sequence.literal_count);
        let older_part = older_segment.match_part(distance_into_older, sequence.match_length);
        output.extend_from_slice(older_part);
        let output_part_bytes = sequence.match_length - older_part.len();
        if output_part_bytes > 0 {
            // The older part ends at the offset itself: the rest starts at the frame's
            // output start.
            copy_at_offset(output, sequence.offset_bytes, output_part_bytes);
        }
        self.advance(span);
        FastPathOutcome::Completed
    }

    /// Where the sequence ends if its match starts in the older segment and every
    /// condition of the exact path holds: enough literals, at most `frame_bytes_limit`
    /// bytes in the frame after it, an offset past the frame's output but within the
    /// window and the older segment. `None` otherwise, among them every offset that
    /// [`BlockCursor::admit`] refused for another reason.
    fn admit_from_older_segment(
        &self,
        sequence: ResolvedSequence,
        older_segment: OlderSegment<'_>,
    ) -> Option<SequenceSpan> {
        let frame_bytes_after_literals = self.frame_bytes.checked_add(sequence.literal_count)?;
        let frame_bytes_after = frame_bytes_after_literals.checked_add(sequence.match_length)?;
        let distance_into_older = sequence
            .offset_bytes
            .checked_sub(frame_bytes_after_literals)?;
        let is_admitted = sequence.literal_count <= self.remaining_literal_count()
            && frame_bytes_after <= self.frame_bytes_limit
            && distance_into_older > 0
            && distance_into_older <= older_segment.len()
            && sequence.offset_bytes <= self.window_bytes;
        if !is_admitted {
            return None;
        }
        Some(SequenceSpan {
            literal_count: sequence.literal_count,
            frame_bytes_after,
        })
    }

    /// Where the sequence ends if every condition of the exact path holds: enough
    /// literals, at most `frame_bytes_limit` bytes in the frame after it, and
    /// `offset_bytes` (the sequence's offset, or a larger value that the caller wants
    /// refused with it) nonzero, within the frame's own output (a match into a
    /// dictionary takes the exact path) and within the window. `None` otherwise.
    #[expect(
        clippy::inline_always,
        reason = "part of the execution inlined into the loop"
    )]
    #[inline(always)]
    fn admit(
        &self,
        sequence: ResolvedSequence,
        offset_bytes: usize,
        frame_bytes_limit: usize,
    ) -> Option<SequenceSpan> {
        // Lengths are below 2^18 and the positions below the output's length: no
        // overflow.
        let frame_bytes_after_literals = self.frame_bytes + sequence.literal_count;
        let frame_bytes_after = frame_bytes_after_literals + sequence.match_length;
        let reachable_bytes = frame_bytes_after_literals.min(self.window_bytes);
        // One test for all the conditions: they hold on every valid block, so the branch
        // is always predicted, where four were four entries of the predictor. A zero
        // offset wraps to the largest value and is refused with the others.
        #[expect(
            clippy::needless_bitwise_bool,
            reason = "evaluating every condition is cheaper than a branch for each"
        )]
        let is_refused = (sequence.literal_count > self.remaining_literal_count())
            | (frame_bytes_after > frame_bytes_limit)
            | (offset_bytes.wrapping_sub(1) >= reachable_bytes);
        if is_refused {
            return None;
        }
        Some(SequenceSpan {
            literal_count: sequence.literal_count,
            frame_bytes_after,
        })
    }

    /// How many literals are left: the slice's length less its fixed slack.
    #[expect(
        clippy::inline_always,
        reason = "part of the execution inlined into the loop"
    )]
    #[inline(always)]
    fn remaining_literal_count(&self) -> usize {
        self.remaining_literals
            .len()
            .saturating_sub(self.literal_slack_bytes)
    }

    /// Moves past `literal_count` literals, to `frame_bytes` bytes of the frame: where the area loop
    /// stopped. `None` when it took more literals than were left, which it does not check: their
    /// slack let it go on.
    fn move_to(&mut self, literal_count: usize, frame_bytes: usize) -> Option<()> {
        if literal_count > self.remaining_literal_count() {
            return None;
        }
        self.remaining_literals = self.remaining_literals.get(literal_count..)?;
        self.frame_bytes = frame_bytes;
        Some(())
    }

    /// The output length the area should reach: the real output, what the rest of the
    /// block is expected to write ([`estimated_remaining_bytes`]), and the slack. All the room of a
    /// small block, which takes less time to fill than to estimate.
    fn area_end_wanted(&self, frame_start: usize, block_start_frame_bytes: usize) -> usize {
        if self.frame_bytes_limit - block_start_frame_bytes <= SMALL_BLOCK_BYTES {
            return usize::MAX;
        }
        let progress = BlockProgress {
            literal_count: self.block_literal_count,
            literals_consumed: self.block_literal_count - self.remaining_literal_count(),
            bytes_written: self.frame_bytes - block_start_frame_bytes,
        };
        let expected_bytes = estimated_remaining_bytes(progress);
        (frame_start + self.frame_bytes + AREA_SLACK_BYTES).saturating_add(expected_bytes)
    }

    /// Moves past a sequence that [`BlockCursor::admit`] admitted and that is written.
    #[expect(
        clippy::inline_always,
        reason = "part of the execution inlined into the loop"
    )]
    #[inline(always)]
    fn advance(&mut self, span: SequenceSpan) {
        self.remaining_literals = self
            .remaining_literals
            .get(span.literal_count..)
            .unwrap_or_default();
        self.frame_bytes = span.frame_bytes_after;
    }

    /// Writes the last sequence of the block and the literals after it, from `place` in the area of
    /// `area_loop`, the frame's output from its start; returns where they end. `None` where the usual way
    /// is to go on from the place, with the bytes from there on left unspecified.
    fn finish<'older>(
        &self,
        area_loop: &AreaLoop<'_, impl OlderBytes<'older>>,
        place: &mut LoopPlace,
        area: &mut [u8],
    ) -> Option<usize> {
        let mut after_last = *place;
        area_loop.execute_last(&mut after_last, area)?;
        let literals_read = usize::try_from(after_last.literal_position).ok()?;
        let frame_bytes = usize::try_from(after_last.position).ok()?;
        let literal_count = self.remaining_literal_count().checked_sub(literals_read)?;
        let end = frame_bytes + literal_count;
        if end > self.frame_bytes_limit {
            return None;
        }
        let literals = self.remaining_literals.get(literals_read..)?;
        write_literals(area, frame_bytes, literals, literal_count)?;
        *place = after_last;
        Some(end)
    }

    /// Writes the last sequence of the block and the literals after it in `area`, the frame's output from
    /// its start; returns where they end. `None` where the area loop would have stopped, for want of room
    /// or for a refusal, with the bytes from the cursor on left unspecified.
    fn write_last_in_area<'older>(
        &self,
        sequence: ResolvedSequence,
        area: &mut [u8],
        decoding: &SequenceDecoding,
        older_segment: impl OlderBytes<'older>,
    ) -> Option<usize> {
        let is_in_reach = first_byte_in_reach(self.frame_bytes, self.window_bytes) == 0;
        let area_end = self.frame_bytes_limit.saturating_add(AREA_SLACK_BYTES);
        let area_end = area_end.min(area.len());
        let area = area.get_mut(..area_end).filter(|_| is_in_reach)?;
        let area_loop = AreaLoop {
            decoding,
            bitstream: &[],
            literals: self.remaining_literals,
            window_bytes: self.window_bytes,
            older_segment,
        };
        write_last_sequence(area_loop, area, self.frame_bytes, sequence)?;
        let literals = self.remaining_literals.get(sequence.literal_count..)?;
        let literal_count = literals.len().checked_sub(self.literal_slack_bytes)?;
        let frame_bytes = self.frame_bytes + sequence.literal_count + sequence.match_length;
        let end = frame_bytes + literal_count;
        if end > self.frame_bytes_limit {
            return None;
        }
        write_literals(area, frame_bytes, literals, literal_count)?;
        Some(end)
    }

    /// The literals after the last sequence, if they fit the room.
    fn append_last_literals(&self, output: &mut impl BlockOutput) -> FastPathOutcome {
        let remaining_count = self.remaining_literal_count();
        if self.frame_bytes + remaining_count > self.frame_bytes_limit {
            return FastPathOutcome::NeedsExactPath;
        }
        let last_literals = self
            .remaining_literals
            .get(..remaining_count)
            .unwrap_or_default();
        output.extend_from_slice(last_literals);
        FastPathOutcome::Completed
    }
}

/// What an admitted sequence takes of the literals, and where it ends in the frame.
#[derive(Debug, Clone, Copy)]
struct SequenceSpan {
    literal_count: usize,
    frame_bytes_after: usize,
}

/// Whether a block takes the prefetching loop: its matches can reach more than
/// [`PREFETCH_HISTORY_BYTES`] back, it has more sequences than the loop decodes ahead, and at
/// least one state in [`LONG_OFFSET_SHARE_DIVISOR`] of its offset table names an offset of that
/// length.
fn uses_prefetching_loop<'block, Older: OlderBytes<'block>>(
    decoding: &SequenceDecoding,
    block: &FastBlock<'block, Older>,
    history: &History<'_>,
    output_bytes: usize,
) -> bool {
    let window_bytes = usize::try_from(history.window_size_bytes).unwrap_or(usize::MAX);
    let reachable_bytes = output_bytes
        .saturating_sub(history.frame_start)
        .saturating_add(block.older_segment.segment().len())
        .min(window_bytes);
    if reachable_bytes <= PREFETCH_HISTORY_BYTES || block.head.sequence_count <= PREFETCH_DEPTH {
        return false;
    }
    let (long_states, state_count) = decoding.offset_states_from_code(LONG_OFFSET_CODE);
    long_states * LONG_OFFSET_SHARE_DIVISOR >= state_count
}

/// The sequences of a block read in order, each with its offset resolved.
struct SequenceStream<'stream, 'tables> {
    decoding: &'tables SequenceDecoding,
    bitstream: &'stream [u8],
    reader: SequenceBitReader<'stream>,
    states: PackedStates,
    remaining_sequences: usize,
    offsets: [u32; 3],
}

impl<'stream, 'tables> SequenceStream<'stream, 'tables> {
    fn start(
        decoding: &'tables SequenceDecoding,
        head: &SectionHead<'stream>,
        offsets: [u32; 3],
    ) -> Option<SequenceStream<'stream, 'tables>> {
        let mut reader = SequenceBitReader::new(head.bitstream).ok()?;
        let states = decoding.read_initial_states(&mut reader);
        Some(SequenceStream {
            decoding,
            bitstream: head.bitstream,
            reader,
            states: PackedStates::pack(states),
            remaining_sequences: head.sequence_count,
            offsets,
        })
    }

    /// Moves to where the area loop stopped; `None` if the stream has fewer bits, not reachable.
    fn move_to(&mut self, place: &LoopPlace) -> Option<()> {
        self.reader = SequenceBitReader::with_unread_bits(self.bitstream, place.unread_bit_count)?;
        self.states = PackedStates::pack(place.states);
        self.offsets = place.offsets;
        self.remaining_sequences = place.remaining_sequences;
        Some(())
    }

    /// The next sequence; the last one reads no next states. `None` for a refused read
    /// (not reachable, see `read_sequence_values`).
    fn next_sequence(&mut self) -> Option<ResolvedSequence> {
        if self.remaining_sequences > 1 {
            return self.next_sequence_before_last();
        }
        self.remaining_sequences = self.remaining_sequences.checked_sub(1)?;
        let rows = self.decoding.rows_of(self.states.unpack());
        let raw = read_sequence_values(&mut self.reader, rows).ok()?;
        Some(ResolvedSequence::resolve(&raw, &mut self.offsets))
    }

    /// The next sequence, with the next states read after it: the caller checked that it
    /// is not the last.
    #[expect(clippy::inline_always, reason = "the reading of the fused loop")]
    #[inline(always)]
    fn next_sequence_before_last(&mut self) -> Option<ResolvedSequence> {
        let rows = self.decoding.rows_of(self.states.unpack());
        let (raw, next_states) = read_sequence_and_next_states(&mut self.reader, rows).ok()?;
        self.states = PackedStates::pack(next_states);
        self.remaining_sequences -= 1;
        Some(ResolvedSequence::resolve(&raw, &mut self.offsets))
    }
}

/// The loop of the blocks whose matches may lie far back in a long history: the same, which reads its
/// sequences ahead of those it executes (the idea of the C library's long-offsets decoder,
/// `zstd@5a241e6 CHANGELOG`, v1.5.0: "speed improvements ... for `--long` modes").
fn decode_and_execute_prefetching<'block, Older: OlderBytes<'block>>(
    decoding: &SequenceDecoding,
    block: FastBlock<'block, Older>,
    history: &History<'_>,
    repeat_offsets: &mut [u32; 3],
    output: &mut impl BlockOutput,
) -> FastPathOutcome {
    decode_and_execute_in_area::<READS_AHEAD, _>(decoding, block, history, repeat_offsets, output)
}

/// The long last match of a block, copied in one piece.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod long_last_match_tests {
    use super::FEWEST_BYTES_COPIED_IN_ONE_PIECE;
    use super::one_loop_tests::{counting, decode, expected_bytes, frame, sequence};
    use crate::decode::DecodeError;
    use crate::execute::ExecutionError;

    const LONG: u32 = 700;

    #[test]
    fn passing_a_long_last_match_is_copied_as_byte_by_byte() {
        let before = counting(1_024, 3);
        let literals = counting(24, 5);
        let fewest = u32::try_from(FEWEST_BYTES_COPIED_IN_ONE_PIECE).unwrap();
        for (match_length, offset) in [
            (fewest, fewest),
            (fewest, fewest + 1),
            (LONG, LONG),
            (LONG, 1_024),
            (1_000, 1_000),
        ] {
            let sequences = [sequence(24, match_length, offset)];
            let (result, paths) = decode(&frame(&before, &literals, &sequences));
            let expected = expected_bytes(&before, &literals, &sequences);
            assert!(
                result == Ok(expected),
                "{match_length} bytes from {offset} back"
            );
            assert_eq!(paths.exact, 0);
        }
    }

    #[test]
    fn breaking_a_long_last_match_from_too_far_is_refused_as_a_short_one() {
        let before = counting(1_024, 3);
        let literals = counting(24, 5);
        let (window_refusal, _) = decode(&frame(&before, &literals, &[sequence(24, LONG, 1_025)]));
        let window_error = ExecutionError::OffsetBeyondWindow {
            offset: 1_025,
            window_size_bytes: 1_024,
        };
        assert_eq!(window_refusal, Err(DecodeError::Execution(window_error)));
        let short_before = counting(800, 3);
        let frame_bytes = frame(&short_before, &literals, &[sequence(24, LONG, 900)]);
        let (history_refusal, _) = decode(&frame_bytes);
        let history_error = ExecutionError::OffsetBeyondHistory {
            offset: 900,
            available_bytes: 824,
        };
        assert_eq!(history_refusal, Err(DecodeError::Execution(history_error)));
    }

    #[test]
    fn neutral_a_match_that_reaches_itself_or_a_shorter_one_is_written_as_before() {
        let before = counting(1_024, 3);
        let literals = counting(24, 5);
        let fewest = u32::try_from(FEWEST_BYTES_COPIED_IN_ONE_PIECE).unwrap();
        for (match_length, offset) in [(LONG, 100), (LONG, LONG - 1), (LONG, 1), (fewest - 1, 600)]
        {
            let sequences = [sequence(24, match_length, offset)];
            let (result, _) = decode(&frame(&before, &literals, &sequences));
            let expected = expected_bytes(&before, &literals, &sequences);
            assert!(
                result == Ok(expected),
                "{match_length} bytes from {offset} back"
            );
        }
    }

    #[test]
    fn inverse_the_long_match_gives_the_same_bytes_last_or_followed_by_another() {
        let before = counting(1_024, 3);
        let literals = counting(30, 5);
        let alone = [sequence(24, LONG, 900)];
        let followed = [sequence(24, LONG, 900), sequence(2, 5, 40)];
        let (alone_result, _) = decode(&frame(&before, &literals, &alone));
        let (followed_result, _) = decode(&frame(&before, &literals, &followed));
        let match_end = 1_024 + 24 + usize::try_from(LONG).unwrap();
        assert!(alone_result.unwrap()[..match_end] == followed_result.unwrap()[..match_end]);
    }

    /// A content whose blocks are each one long match of what came `period` bytes before.
    fn repeated(period: usize, times: usize) -> Vec<u8> {
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        let piece: Vec<u8> = (0..period)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                state.to_le_bytes()[7] % 61
            })
            .collect();
        piece.repeat(times)
    }

    #[test]
    fn passing_blocks_of_one_long_match_open_to_their_content() {
        for (period, level) in [(300_000, 1), (300_000, 3), (140_000, 3), (1_000_000, 9)] {
            let content = repeated(period, 4);
            let level = crate::encode::CompressionLevel::new(level).unwrap();
            let options = crate::encode::EncoderOptions::new(level);
            let frame_bytes = crate::encode::compress(&content, &options);
            assert!(frame_bytes.len() < content.len() / 3, "{period}");
            let (result, paths) = decode(&frame_bytes);
            assert!(result.as_deref() == Ok(content.as_slice()), "{period}");
            assert!(paths.fast_tries > paths.exact, "{period}");
        }
    }

    #[test]
    fn inverse_a_buffer_of_the_exact_size_gets_the_long_matches_too() {
        let content = repeated(300_000, 4);
        let options = crate::encode::EncoderOptions::new(crate::encode::CompressionLevel::DEFAULT);
        let frame_bytes = crate::encode::compress(&content, &options);
        let limits = crate::limits::DecoderLimits::for_output(1 << 24);
        let mut room = vec![0xEE_u8; content.len()];
        let written = crate::decode::decompress_to_buffer(&frame_bytes, &limits, None, &mut room);
        assert_eq!(written, Ok(content.len()));
        assert!(room == content);
        let mut short_room = vec![0xEE_u8; content.len() - 1];
        let refusal =
            crate::decode::decompress_to_buffer(&frame_bytes, &limits, None, &mut short_room);
        assert_eq!(
            refusal,
            Err(DecodeError::DestinationTooSmall {
                capacity_bytes: content.len() - 1,
                needed_bytes: u64::try_from(content.len()).unwrap(),
            })
        );
    }

    #[test]
    fn derived_drawn_last_matches_are_those_of_the_definition() {
        let before = counting(1_024, 7);
        let literals = counting(40, 11);
        let mut drawn = 0x9E37_79B9_u32;
        for _ in 0..3_000 {
            drawn = drawn.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let literals_length = (drawn >> 8) % 41;
            let match_length = 3 + (drawn >> 14) % 900;
            let offset = 1 + (drawn >> 4) % (1_024 + literals_length);
            let sequences = [sequence(literals_length, match_length, offset)];
            let is_within_block = literals.len() + usize::try_from(match_length).unwrap() <= 1_024;
            if !is_within_block || offset > 1_024 {
                continue;
            }
            let (result, _) = decode(&frame(&before, &literals, &sequences));
            let expected = expected_bytes(&before, &literals, &sequences);
            assert!(
                result == Ok(expected),
                "{literals_length} {match_length} {offset}"
            );
        }
    }
}

/// One loop per block: the combined test refuses what the four tests refused, at their edges,
/// and the repeat offsets move only on completion.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod one_loop_tests {

    use crate::decode::{BlockPaths, DecodeError, Decoder, FRAME_MAGIC_NUMBER};
    use crate::execute::ExecutionError;
    use crate::limits::{DecoderLimits, REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES};
    use crate::sequences::SequencesError;
    use crate::sequences_encode::{
        EncodedSequence, SequenceTablesState, SequencesWorkspace, write_sequences_section,
    };

    const OUTPUT_LIMIT_BYTES: u64 = 1 << 24;
    /// A raw literals header on 3 bytes: `Size_Format` 11, the count on 20 bits from bit 4
    /// (RFC 8878, 3.1.1.3.1.1).
    const RAW_LITERALS_THREE_BYTE_HEADER: u32 = 0b1100;
    const LITERALS_COUNT_SHIFT: u32 = 4;
    /// No content size, not single segment: a window descriptor follows (RFC 8878,
    /// 3.1.1.1.1).
    const WINDOWED_DESCRIPTOR: u8 = 0;
    /// `Window_Descriptor` 0: a window of 1 KiB, the smallest (RFC 8878, 3.1.1.1.2).
    const ONE_KIBIBYTE_WINDOW: u8 = 0;
    const ONE_KIBIBYTE: usize = 1 << 10;
    /// Block header fields (RFC 8878, 3.1.1.2): last-block bit, type 2, size from bit 3.
    const LAST_BLOCK: u32 = 1;
    const COMPRESSED_BLOCK_TYPE: u32 = 2 << 1;
    const RAW_BLOCK_TYPE: u32 = 0;
    const BLOCK_SIZE_SHIFT: u32 = 3;
    /// An `Offset_Value` is the offset plus 3 (RFC 8878, 3.1.1.4).
    const NEW_OFFSET_BIAS: u32 = 3;

    pub(super) fn sequence(
        literals_length: u32,
        match_length: u32,
        offset: u32,
    ) -> EncodedSequence {
        EncodedSequence {
            literals_length,
            match_length,
            offset_value: offset + NEW_OFFSET_BIAS,
        }
    }

    fn block_header(block_type: u32, is_last: bool, size: usize) -> [u8; 3] {
        let last_bit = if is_last { LAST_BLOCK } else { 0 };
        let value = last_bit | block_type | (u32::try_from(size).unwrap() << BLOCK_SIZE_SHIFT);
        let [low, middle, high, _] = value.to_le_bytes();
        [low, middle, high]
    }

    /// A compressed block: raw literals, then the sequences.
    fn compressed_block(literals: &[u8], sequences: &[EncodedSequence], is_last: bool) -> Vec<u8> {
        let header = (u32::try_from(literals.len()).unwrap() << LITERALS_COUNT_SHIFT)
            | RAW_LITERALS_THREE_BYTE_HEADER;
        let mut content = header.to_le_bytes()[..3].to_vec();
        content.extend_from_slice(literals);
        write_sequences_section(
            sequences,
            &SequenceTablesState::default(),
            &mut SequencesWorkspace::default(),
            &mut content,
        );
        let mut block = block_header(COMPRESSED_BLOCK_TYPE, is_last, content.len()).to_vec();
        block.extend(content);
        block
    }

    /// A frame of a 1 KiB window: a raw block of `before` bytes, then one compressed block.
    pub(super) fn frame(before: &[u8], literals: &[u8], sequences: &[EncodedSequence]) -> Vec<u8> {
        let mut frame = FRAME_MAGIC_NUMBER.to_le_bytes().to_vec();
        frame.extend([WINDOWED_DESCRIPTOR, ONE_KIBIBYTE_WINDOW]);
        if !before.is_empty() {
            frame.extend(block_header(RAW_BLOCK_TYPE, false, before.len()));
            frame.extend_from_slice(before);
        }
        frame.extend(compressed_block(literals, sequences, true));
        frame
    }

    pub(super) fn decode(frame: &[u8]) -> (Result<Vec<u8>, DecodeError>, BlockPaths) {
        let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, OUTPUT_LIMIT_BYTES);
        let mut output = Vec::new();
        let mut decoder = Decoder::new(limits);
        let result = decoder.decompress_into(frame, None, &mut output);
        (result.map(|()| output), decoder.block_paths())
    }

    /// The bytes the sequences give, one at a time, after `before`.
    pub(super) fn expected_bytes(
        before: &[u8],
        literals: &[u8],
        sequences: &[EncodedSequence],
    ) -> Vec<u8> {
        let mut output = before.to_vec();
        let mut next_literal = 0;
        for sequence in sequences {
            let run_end = next_literal + usize::try_from(sequence.literals_length).unwrap();
            output.extend_from_slice(&literals[next_literal..run_end]);
            next_literal = run_end;
            let offset = usize::try_from(sequence.offset_value - NEW_OFFSET_BIAS).unwrap();
            for _ in 0..sequence.match_length {
                output.push(output[output.len() - offset]);
            }
        }
        output.extend_from_slice(&literals[next_literal..]);
        output
    }

    pub(super) fn counting(length: usize, step: u8) -> Vec<u8> {
        (0..length)
            .map(|index| u8::try_from(index % 251).unwrap().wrapping_mul(step))
            .collect()
    }

    #[test]
    fn passing_valid_sequences_are_executed_by_the_one_loop_alone() {
        let literals = counting(300, 7);
        let sequences = [
            sequence(40, 20, 33),
            sequence(60, 100, 3),
            sequence(0, 30, 90),
        ];
        let (result, paths) = decode(&frame(&[], &literals, &sequences));
        assert_eq!(result, Ok(expected_bytes(&[], &literals, &sequences)));
        assert_eq!(paths.exact, 0);
        assert!(paths.fast_tries > 0);
    }

    #[test]
    fn breaking_each_condition_of_the_combined_test_gets_its_exact_refusal() {
        // A full first block: with the next literals, more bytes decoded than the window.
        let before = counting(ONE_KIBIBYTE, 3);
        let literals = counting(20, 5);
        let beyond_history = [sequence(10, 4, 11)];
        let (history_refusal, paths) = decode(&frame(&[], &literals, &beyond_history));
        let history_error = ExecutionError::OffsetBeyondHistory {
            offset: 11,
            available_bytes: 10,
        };
        assert_eq!(history_refusal, Err(DecodeError::Execution(history_error)));
        assert!(paths.exact > 0, "the exact path ran");
        let beyond_window = [sequence(10, 4, 1_025)];
        let (window_refusal, _) = decode(&frame(&before, &literals, &beyond_window));
        let window_error = ExecutionError::OffsetBeyondWindow {
            offset: 1_025,
            window_size_bytes: 1_024,
        };
        assert_eq!(window_refusal, Err(DecodeError::Execution(window_error)));
        let first_minus_one_of_one = [EncodedSequence {
            literals_length: 0,
            match_length: 4,
            offset_value: 3,
        }];
        let (zero_refusal, _) = decode(&frame(&before, &literals, &first_minus_one_of_one));
        let zero_error = SequencesError::ZeroOffset;
        assert_eq!(zero_refusal, Err(DecodeError::Sequences(zero_error)));
    }

    /// Decodes and checks that the one loop alone gave the byte-by-byte bytes.
    fn assert_one_loop_alone(before: &[u8], literals: &[u8], sequences: &[EncodedSequence]) {
        let (result, paths) = decode(&frame(before, literals, sequences));
        assert_eq!(result, Ok(expected_bytes(before, literals, sequences)));
        assert_eq!(paths.exact, 0);
    }

    #[test]
    fn neutral_matches_at_every_edge_stay_on_the_one_loop() {
        let before = counting(1_000, 3);
        let literals = counting(24, 5);
        // An offset equal to the window, one equal to all the bytes decoded so far, and
        // the block filling `Block_Maximum_Size` (the window) exactly.
        assert_one_loop_alone(&before, &literals, &[sequence(24, 1_000 - 24, 1_024)]);
        assert_one_loop_alone(&[], &literals, &[sequence(24, 50, 24)]);
        let rest_of_block = u32::try_from(ONE_KIBIBYTE - 24).unwrap();
        assert_one_loop_alone(&[], &literals, &[sequence(24, rest_of_block, 5)]);
    }

    #[test]
    fn inverse_a_block_refused_at_its_last_sequence_restarts_from_the_offsets_it_found() {
        let literals = counting(40, 9);
        // The first two sequences are valid and move the repeat offsets; the last one
        // passes the block maximum (1 KiB), so the exact path decodes the whole block
        // again from the offsets the block started with and refuses it by its size.
        let sequences = [
            sequence(10, 5, 7),
            sequence(10, 5, 3),
            sequence(10, 2_000, 1),
        ];
        let (refusal, paths) = decode(&frame(&[], &literals, &sequences));
        let expected = ExecutionError::BlockTooLarge {
            regenerated_bytes: 40 + 5 + 5 + 2_000,
            block_maximum_bytes: ONE_KIBIBYTE,
        };
        assert_eq!(refusal, Err(DecodeError::Execution(expected)));
        assert!(paths.fast_tries > 0);
        assert!(paths.exact > 0);
    }

    #[test]
    fn derived_the_one_loop_writes_what_a_byte_by_byte_execution_writes() {
        // At most 300 literals and twelve matches of at most 42 bytes: within the 1 KiB
        // block maximum.
        let literals = counting(300, 13);
        for seed in 1..60_u32 {
            let mut sequences = Vec::new();
            let mut decoded = 0_u32;
            let mut taken = 0_u32;
            for index in 0..12_u32 {
                let literals_length = (seed * 7 + index * 3) % 20 + 1;
                taken += literals_length;
                decoded += literals_length;
                let offset = (seed * 31 + index * 17) % decoded + 1;
                let match_length = (seed + index * 11) % 40 + 3;
                sequences.push(sequence(literals_length, match_length, offset));
                decoded += match_length;
            }
            assert!(taken <= 300);
            let (result, paths) = decode(&frame(&[], &literals, &sequences));
            assert_eq!(
                result,
                Ok(expected_bytes(&[], &literals, &sequences)),
                "seed {seed}"
            );
            assert_eq!(paths.exact, 0, "seed {seed}");
        }
    }
}

/// The prefetching loop against the loop in order, and the rule that chooses it.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod prefetching_loop_tests {
    use super::{
        FastBlock, FastPathOutcome, PREFETCH_HISTORY_BYTES, decode_and_execute_in_order,
        decode_and_execute_prefetching, uses_prefetching_loop,
    };
    use crate::execute::{History, OlderSegment};
    use crate::sequences::{
        INITIAL_REPEAT_OFFSETS, SequenceDecoding, SequenceTables, read_section_head,
    };
    use crate::sequences_encode::{
        EncodedSequence, SequenceTablesState, SequencesWorkspace, write_sequences_section,
    };

    /// Bytes the wide copies may read past the last literal (the decoder's slack).
    const LITERALS_SLACK_BYTES: usize = 32;
    /// A block's largest regenerated size (RFC 8878, 3.1.1.2.4).
    const BLOCK_MAXIMUM_BYTES: usize = 1 << 17;
    /// An `Offset_Value` is the offset plus 3 (RFC 8878, 3.1.1.4).
    const NEW_OFFSET_BIAS: u32 = 3;
    /// A window of 32 MiB, above the prefetching threshold.
    const LONG_WINDOW_BYTES: u64 = 1 << 25;

    /// A block's sequences section and literals, ready for both loops.
    struct PreparedBlock {
        section: Vec<u8>,
        literals_with_slack: Vec<u8>,
        literal_count: usize,
    }

    impl PreparedBlock {
        fn new(literals: &[u8], sequences: &[EncodedSequence]) -> PreparedBlock {
            let mut section = Vec::new();
            let mut workspace = SequencesWorkspace::default();
            let no_tables = SequenceTablesState::default();
            write_sequences_section(sequences, &no_tables, &mut workspace, &mut section);
            let mut literals_with_slack = literals.to_vec();
            literals_with_slack.resize(literals.len() + LITERALS_SLACK_BYTES, 0);
            PreparedBlock {
                section,
                literals_with_slack,
                literal_count: literals.len(),
            }
        }
    }

    /// Which loop a run takes.
    #[derive(Clone, Copy, Debug)]
    enum Loop {
        InOrder,
        Prefetching,
    }

    /// Runs one loop on `prepared` after `history_bytes`; returns the outcome, the
    /// output and the repeat offsets.
    fn run(
        prepared: &PreparedBlock,
        history_bytes: &[u8],
        which: Loop,
    ) -> (FastPathOutcome, Vec<u8>, [u32; 3]) {
        let mut tables = SequenceTables::default();
        let head = read_section_head(&prepared.section, BLOCK_MAXIMUM_BYTES, &mut tables).unwrap();
        let decoding = SequenceDecoding::fold(&tables).unwrap();
        let block = FastBlock {
            head,
            literals_with_slack: &prepared.literals_with_slack,
            literal_count: prepared.literal_count,
            room_bytes: BLOCK_MAXIMUM_BYTES,
            older_segment: OlderSegment::default(),
        };
        let history = History {
            frame_start: 0,
            window_size_bytes: LONG_WINDOW_BYTES,
            dictionary: &[],
        };
        let mut output = Vec::with_capacity(history_bytes.len() + BLOCK_MAXIMUM_BYTES);
        output.extend_from_slice(history_bytes);
        let mut offsets = INITIAL_REPEAT_OFFSETS;
        let outcome = match which {
            Loop::InOrder => {
                decode_and_execute_in_order(&decoding, block, &history, &mut offsets, &mut output)
            }
            Loop::Prefetching => decode_and_execute_prefetching(
                &decoding,
                block,
                &history,
                &mut offsets,
                &mut output,
            ),
        };
        (outcome, output, offsets)
    }

    fn chooses_prefetching(prepared: &PreparedBlock, history_bytes: usize) -> bool {
        let mut tables = SequenceTables::default();
        let head = read_section_head(&prepared.section, BLOCK_MAXIMUM_BYTES, &mut tables).unwrap();
        let decoding = SequenceDecoding::fold(&tables).unwrap();
        let block = FastBlock {
            head,
            literals_with_slack: &prepared.literals_with_slack,
            literal_count: prepared.literal_count,
            room_bytes: BLOCK_MAXIMUM_BYTES,
            older_segment: OlderSegment::default(),
        };
        let history = History {
            frame_start: 0,
            window_size_bytes: LONG_WINDOW_BYTES,
            dictionary: &[],
        };
        uses_prefetching_loop(&decoding, &block, &history, history_bytes)
    }

    fn sequence(literals_length: u32, match_length: u32, offset: u32) -> EncodedSequence {
        EncodedSequence {
            literals_length,
            match_length,
            offset_value: offset + NEW_OFFSET_BIAS,
        }
    }

    /// The bytes the sequences give after `history`, one at a time.
    fn byte_by_byte(history: &[u8], literals: &[u8], sequences: &[EncodedSequence]) -> Vec<u8> {
        let mut output = history.to_vec();
        let mut next_literal = 0;
        for encoded in sequences {
            let run_end = next_literal + usize::try_from(encoded.literals_length).unwrap();
            output.extend_from_slice(&literals[next_literal..run_end]);
            next_literal = run_end;
            let offset = usize::try_from(encoded.offset_value - NEW_OFFSET_BIAS).unwrap();
            for _ in 0..encoded.match_length {
                output.push(output[output.len() - offset]);
            }
        }
        output.extend_from_slice(&literals[next_literal..]);
        output
    }

    /// A long history: 17 MiB of a pattern that differs from one kilobyte to the next.
    fn long_history() -> Vec<u8> {
        let length = PREFETCH_HISTORY_BYTES + (1 << 20);
        (0..length)
            .map(|index| u8::try_from((index / 1_024 + index * 7) % 251).unwrap())
            .collect()
    }

    fn long_offset_sequences(count: u32) -> Vec<EncodedSequence> {
        (0..count)
            .map(|index| sequence(5, 20 + index % 30, (1 << 24) + 1_000 * index))
            .collect()
    }

    #[test]
    fn passing_matches_far_in_a_long_history_take_the_prefetching_loop_and_copy_exactly() {
        let history = long_history();
        let literals: Vec<u8> = (0..200)
            .map(|index| u8::try_from(index % 256).unwrap())
            .collect();
        let sequences = long_offset_sequences(30);
        let prepared = PreparedBlock::new(&literals, &sequences);
        assert!(chooses_prefetching(&prepared, history.len()));
        let (outcome, output, _) = run(&prepared, &history, Loop::Prefetching);
        assert_eq!(outcome, FastPathOutcome::Completed);
        assert!(output == byte_by_byte(&history, &literals, &sequences));
    }

    #[test]
    fn breaking_an_offset_before_the_history_stops_the_prefetching_loop_with_offsets_untouched() {
        let history = vec![7_u8; 1_000];
        let literals = vec![1_u8; 100];
        let mut sequences: Vec<EncodedSequence> =
            (0..20).map(|index| sequence(2, 10, 1 + index)).collect();
        sequences.push(sequence(2, 10, 5_000));
        let prepared = PreparedBlock::new(&literals, &sequences);
        let (outcome, _, offsets) = run(&prepared, &history, Loop::Prefetching);
        assert_eq!(outcome, FastPathOutcome::NeedsExactPath);
        assert_eq!(offsets, INITIAL_REPEAT_OFFSETS);
    }

    #[test]
    fn neutral_a_history_within_16_mib_or_few_sequences_keep_the_loop_in_order() {
        let literals = vec![3_u8; 200];
        let long_offsets = PreparedBlock::new(&literals, &long_offset_sequences(30));
        assert!(!chooses_prefetching(&long_offsets, PREFETCH_HISTORY_BYTES));
        let few = PreparedBlock::new(&literals, &long_offset_sequences(8));
        assert!(!chooses_prefetching(&few, PREFETCH_HISTORY_BYTES * 2));
        let short_offsets: Vec<EncodedSequence> =
            (0..30).map(|index| sequence(5, 20, 100 + index)).collect();
        let near = PreparedBlock::new(&literals, &short_offsets);
        assert!(!chooses_prefetching(&near, PREFETCH_HISTORY_BYTES * 2));
    }

    #[test]
    fn inverse_both_loops_leave_the_same_output_and_repeat_offsets() {
        let history = long_history();
        let literals: Vec<u8> = (0..300)
            .map(|index| u8::try_from(index * 3 % 256).unwrap())
            .collect();
        let mut sequences = long_offset_sequences(25);
        // Repeat offsets (values 1 to 3) between the long ones.
        sequences.push(EncodedSequence {
            literals_length: 4,
            match_length: 9,
            offset_value: 2,
        });
        sequences.push(EncodedSequence {
            literals_length: 0,
            match_length: 9,
            offset_value: 1,
        });
        let prepared = PreparedBlock::new(&literals, &sequences);
        let in_order = run(&prepared, &history, Loop::InOrder);
        let prefetching = run(&prepared, &history, Loop::Prefetching);
        assert_eq!(in_order.0, FastPathOutcome::Completed);
        assert_eq!(prefetching.0, in_order.0);
        assert!(prefetching.1 == in_order.1);
        assert_eq!(prefetching.2, in_order.2);
    }

    #[test]
    fn derived_both_loops_agree_on_random_blocks_valid_or_not() {
        let history: Vec<u8> = (0..4_000)
            .map(|index| u8::try_from(index % 241).unwrap())
            .collect();
        let literals: Vec<u8> = (0..2_000)
            .map(|index| u8::try_from(index % 199).unwrap())
            .collect();
        let mut completed_blocks = 0;
        let mut refused_blocks = 0;
        for seed in 0..80_u32 {
            let count = 1 + seed % 40;
            let sequences: Vec<EncodedSequence> = (0..count)
                .map(|index| {
                    let offset = (seed * 97 + index * 389) % 4_500 + 1;
                    sequence((seed + index) % 30, 3 + (seed * index) % 50, offset)
                })
                .collect();
            let prepared = PreparedBlock::new(&literals, &sequences);
            let in_order = run(&prepared, &history, Loop::InOrder);
            let prefetching = run(&prepared, &history, Loop::Prefetching);
            assert_eq!(prefetching.0, in_order.0, "seed {seed}");
            if in_order.0 == FastPathOutcome::Completed {
                assert!(prefetching.1 == in_order.1, "seed {seed}");
                assert_eq!(prefetching.2, in_order.2, "seed {seed}");
                completed_blocks += 1;
            } else {
                refused_blocks += 1;
            }
        }
        assert!(
            completed_blocks > 0 && refused_blocks > 0,
            "both outcomes are covered"
        );
    }
}

/// The sequence reading forced inline, the offsets chosen without a branch and the smaller
/// cursor.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod smaller_cursor_tests {
    use super::{FastBlock, FastPathOutcome, decode_and_execute_in_order};
    use crate::execute::{History, OlderSegment};
    use crate::sequences::{
        INITIAL_REPEAT_OFFSETS, SequenceDecoding, SequenceTables, read_section_head,
        resolve_offset, resolve_offset_without_branches,
    };
    use crate::sequences_encode::{
        EncodedSequence, SequenceTablesState, SequencesWorkspace, write_sequences_section,
    };

    const LITERALS_SLACK_BYTES: usize = 32;
    const BLOCK_MAXIMUM_BYTES: usize = 1 << 17;
    const NEW_OFFSET_BIAS: u32 = 3;

    fn sequences() -> Vec<EncodedSequence> {
        (0..40_u32)
            .map(|index| EncodedSequence {
                literals_length: 1 + index % 9,
                match_length: 3 + index % 17,
                offset_value: if index % 3 == 0 {
                    1 + index % 3
                } else {
                    NEW_OFFSET_BIAS + 1 + index * 5
                },
            })
            .collect()
    }

    /// Runs the loop in order on the block of `sequences` over `literals`, after
    /// `before` bytes of output whose frame starts at `frame_start`, with `room_bytes`.
    fn run(
        literals: &[u8],
        encoded: &[EncodedSequence],
        before: &[u8],
        frame_start: usize,
        room_bytes: usize,
    ) -> (FastPathOutcome, Vec<u8>) {
        let mut section = Vec::new();
        let mut workspace = SequencesWorkspace::default();
        write_sequences_section(
            encoded,
            &SequenceTablesState::default(),
            &mut workspace,
            &mut section,
        );
        let mut tables = SequenceTables::default();
        let head = read_section_head(&section, BLOCK_MAXIMUM_BYTES, &mut tables).unwrap();
        let decoding = SequenceDecoding::fold(&tables).unwrap();
        let mut literals_with_slack = literals.to_vec();
        literals_with_slack.resize(literals.len() + LITERALS_SLACK_BYTES, 0);
        let block = FastBlock {
            head,
            literals_with_slack: &literals_with_slack,
            literal_count: literals.len(),
            room_bytes,
            older_segment: OlderSegment::default(),
        };
        let history = History {
            frame_start,
            window_size_bytes: 1 << 20,
            dictionary: &[],
        };
        let mut output = Vec::with_capacity(before.len() + room_bytes + 64);
        output.extend_from_slice(before);
        let mut offsets = INITIAL_REPEAT_OFFSETS;
        let outcome =
            decode_and_execute_in_order(&decoding, block, &history, &mut offsets, &mut output);
        (outcome, output)
    }

    fn regenerated(literals: &[u8], encoded: &[EncodedSequence]) -> usize {
        let matched: u32 = encoded.iter().map(|sequence| sequence.match_length).sum();
        literals.len() + usize::try_from(matched).unwrap()
    }

    #[test]
    fn passing_a_block_exactly_filling_its_room_completes() {
        let literals: Vec<u8> = (0..400)
            .map(|index| u8::try_from(index % 256).unwrap())
            .collect();
        let encoded = sequences();
        let before = vec![5_u8; 300];
        let exact_room = regenerated(&literals, &encoded);
        let (outcome, output) = run(&literals, &encoded, &before, 0, exact_room);
        assert_eq!(outcome, FastPathOutcome::Completed);
        assert_eq!(output.len(), before.len() + exact_room);
    }

    #[test]
    fn breaking_a_block_one_byte_past_its_room_is_refused() {
        let literals: Vec<u8> = (0..400)
            .map(|index| u8::try_from(index % 256).unwrap())
            .collect();
        let encoded = sequences();
        let before = vec![5_u8; 300];
        let short_room = regenerated(&literals, &encoded) - 1;
        let (outcome, _) = run(&literals, &encoded, &before, 0, short_room);
        assert_eq!(outcome, FastPathOutcome::NeedsExactPath);
    }

    #[test]
    fn neutral_bytes_before_the_frame_change_nothing_the_block_writes() {
        let literals: Vec<u8> = (0..400)
            .map(|index| u8::try_from(index * 7 % 256).unwrap())
            .collect();
        let encoded = sequences();
        let frame_bytes = vec![9_u8; 300];
        let (_, alone) = run(&literals, &encoded, &frame_bytes, 0, BLOCK_MAXIMUM_BYTES);
        let mut with_earlier_frames = vec![1_u8; 5_000];
        with_earlier_frames.extend_from_slice(&frame_bytes);
        let (outcome, after_earlier) = run(
            &literals,
            &encoded,
            &with_earlier_frames,
            5_000,
            BLOCK_MAXIMUM_BYTES,
        );
        assert_eq!(outcome, FastPathOutcome::Completed);
        assert_eq!(&after_earlier[5_000..], alone.as_slice());
    }

    #[test]
    fn inverse_every_literal_is_written_once_in_order() {
        let literals: Vec<u8> = (0..400)
            .map(|index| u8::try_from(index % 251).unwrap())
            .collect();
        // Matches far enough back that no literal is copied again: offsets above the
        // block, into bytes before it that no literal has.
        let encoded: Vec<EncodedSequence> = (0..30)
            .map(|_| EncodedSequence {
                literals_length: 10,
                match_length: 4,
                offset_value: 5_000 + NEW_OFFSET_BIAS,
            })
            .collect();
        let before = vec![0xFF_u8; 6_000];
        let (outcome, output) = run(&literals, &encoded, &before, 0, BLOCK_MAXIMUM_BYTES);
        assert_eq!(outcome, FastPathOutcome::Completed);
        let written: Vec<u8> = output[6_000..]
            .iter()
            .copied()
            .filter(|byte| *byte != 0xFF)
            .collect();
        assert_eq!(written, literals);
    }

    #[test]
    fn derived_the_branchless_offsets_follow_the_rule_over_a_long_run() {
        let mut exact = INITIAL_REPEAT_OFFSETS;
        let mut branchless = INITIAL_REPEAT_OFFSETS;
        let mut state = 0x1234_5678_u64;
        for step in 0..20_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let offset_value = if state.is_multiple_of(3) {
                // Offsets of one among them, from which the rule may have to take one more.
                let farthest = if state.is_multiple_of(5) { 3 } else { 100_000 };
                4 + u32::try_from(state % farthest).unwrap()
            } else {
                1 + u32::try_from(state % 3).unwrap()
            };
            let literals_length = u32::try_from(state >> 40).unwrap() % 4;
            let expected = resolve_offset(offset_value, literals_length, &mut exact);
            let found =
                resolve_offset_without_branches(offset_value, literals_length, &mut branchless);
            if let Ok(offset) = expected {
                assert_eq!(found, offset, "step {step}");
                assert_eq!(branchless, exact, "step {step}");
            } else {
                // The rule refuses (an offset of 1 minus one): zero, and the run goes on
                // from the rule's offsets, as the exact path would stop there.
                assert_eq!(found, 0, "step {step}");
                branchless = exact;
            }
        }
    }
}

/// The loop over a zero-filled area of the output against the byte-by-byte execution of the
/// same sequences (RFC 8878, 3.1.1.4).
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod area_loop_tests {
    use super::{FastBlock, FastPathOutcome, decode_and_execute_in_order};
    use crate::execute::{History, OlderSegment};
    use crate::output_area::{AREA_GROWTH_BYTES, AREA_SLACK_BYTES};
    use crate::sequences::{
        INITIAL_REPEAT_OFFSETS, SequenceDecoding, SequenceTables, read_section_head,
    };
    use crate::sequences_encode::{
        EncodedSequence, SequenceTablesState, SequencesWorkspace, write_sequences_section,
    };

    const BLOCK_MAXIMUM_BYTES: usize = 1 << 17;
    /// The readable bytes the decoder keeps past a block's literals.
    const DECODER_LITERALS_SLACK_BYTES: usize = 64;
    const WINDOW_BYTES: u64 = 1 << 20;
    /// An `Offset_Value` is the offset plus 3 (RFC 8878, 3.1.1.4).
    const NEW_OFFSET_BIAS: u32 = 3;

    /// A block's literals and sequences, every offset a new one.
    struct Block {
        literals: Vec<u8>,
        sequences: Vec<EncodedSequence>,
    }

    /// What the loop in order left.
    struct Run {
        outcome: FastPathOutcome,
        output: Vec<u8>,
        offsets: [u32; 3],
    }

    fn pseudo_random(state: &mut u64) -> usize {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        usize::try_from(*state >> 40).unwrap()
    }

    /// `sequence_count` sequences after `history_bytes` of frame output, with offsets of
    /// at least `smallest_offset` (and within what is decoded).
    fn block(sequence_count: usize, history_bytes: usize, smallest_offset: usize) -> Block {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64 ^ u64::try_from(sequence_count).unwrap();
        let mut literals = Vec::new();
        let mut sequences = Vec::new();
        let mut decoded_bytes = history_bytes;
        for _ in 0..sequence_count {
            let literals_length = pseudo_random(&mut state) % 90;
            let match_length = 3 + pseudo_random(&mut state) % 70;
            for _ in 0..literals_length {
                literals.push(u8::try_from(pseudo_random(&mut state) % 256).unwrap());
            }
            decoded_bytes += literals_length;
            let reach = decoded_bytes.min(4_000);
            let offset =
                smallest_offset + pseudo_random(&mut state) % (reach - smallest_offset + 1);
            sequences.push(EncodedSequence {
                literals_length: u32::try_from(literals_length).unwrap(),
                match_length: u32::try_from(match_length).unwrap(),
                offset_value: u32::try_from(offset).unwrap() + NEW_OFFSET_BIAS,
            });
            decoded_bytes += match_length;
        }
        literals.extend_from_slice(b"last literals");
        Block {
            literals,
            sequences,
        }
    }

    /// The block's bytes, one at a time, after `before`.
    fn expected(before: &[u8], block: &Block) -> Vec<u8> {
        let mut output = before.to_vec();
        let mut next_literal = 0;
        for sequence in &block.sequences {
            let run_end = next_literal + usize::try_from(sequence.literals_length).unwrap();
            output.extend_from_slice(&block.literals[next_literal..run_end]);
            next_literal = run_end;
            let offset = usize::try_from(sequence.offset_value - NEW_OFFSET_BIAS).unwrap();
            for _ in 0..sequence.match_length {
                output.push(output[output.len() - offset]);
            }
        }
        output.extend_from_slice(&block.literals[next_literal..]);
        output
    }

    fn regenerated_bytes(block: &Block) -> usize {
        let matched: u32 = block
            .sequences
            .iter()
            .map(|sequence| sequence.match_length)
            .sum();
        block.literals.len() + usize::try_from(matched).unwrap()
    }

    /// Runs the loop in order on `block` after `before` (a frame starting at 0), the
    /// literals followed by `literals_slack` readable bytes, the output reserved to
    /// `capacity` bytes.
    fn run(block: &Block, before: &[u8], literals_slack: usize, capacity: usize) -> Run {
        let mut section = Vec::new();
        write_sequences_section(
            &block.sequences,
            &SequenceTablesState::default(),
            &mut SequencesWorkspace::default(),
            &mut section,
        );
        let mut tables = SequenceTables::default();
        let head = read_section_head(&section, BLOCK_MAXIMUM_BYTES, &mut tables).unwrap();
        let decoding = SequenceDecoding::fold(&tables).unwrap();
        let mut literals_with_slack = block.literals.clone();
        literals_with_slack.resize(block.literals.len() + literals_slack, 0xA5);
        let fast_block = FastBlock {
            head,
            literals_with_slack: &literals_with_slack,
            literal_count: block.literals.len(),
            room_bytes: BLOCK_MAXIMUM_BYTES,
            older_segment: OlderSegment::default(),
        };
        let history = History {
            frame_start: 0,
            window_size_bytes: WINDOW_BYTES,
            dictionary: &[],
        };
        let mut output = Vec::with_capacity(capacity);
        output.extend_from_slice(before);
        let mut offsets = INITIAL_REPEAT_OFFSETS;
        let outcome =
            decode_and_execute_in_order(&decoding, fast_block, &history, &mut offsets, &mut output);
        Run {
            outcome,
            output,
            offsets,
        }
    }

    #[test]
    fn passing_a_block_crossing_several_growth_steps_completes_exactly() {
        let before = vec![7_u8; 4_000];
        let long_block = block(1_200, before.len(), 16);
        let regenerated = regenerated_bytes(&long_block);
        assert!(regenerated > 4 * AREA_GROWTH_BYTES && regenerated < BLOCK_MAXIMUM_BYTES);
        let room = before.len() + BLOCK_MAXIMUM_BYTES + AREA_SLACK_BYTES;
        let finished = run(&long_block, &before, DECODER_LITERALS_SLACK_BYTES, room);
        assert_eq!(finished.outcome, FastPathOutcome::Completed);
        assert!(finished.output == expected(&before, &long_block));
    }

    #[test]
    fn breaking_an_offset_beyond_the_history_after_several_steps_is_refused_offsets_untouched() {
        let before = vec![7_u8; 4_000];
        let mut refused_block = block(1_200, before.len(), 16);
        let beyond_everything = u32::try_from(BLOCK_MAXIMUM_BYTES * 2).unwrap();
        refused_block.sequences[1_000].offset_value = beyond_everything + NEW_OFFSET_BIAS;
        let room = before.len() + BLOCK_MAXIMUM_BYTES + AREA_SLACK_BYTES;
        let refused = run(&refused_block, &before, DECODER_LITERALS_SLACK_BYTES, room);
        assert_eq!(refused.outcome, FastPathOutcome::NeedsExactPath);
        assert_eq!(refused.offsets, INITIAL_REPEAT_OFFSETS);
    }

    #[test]
    fn neutral_an_output_reserved_to_the_exact_size_is_never_reallocated() {
        let before = vec![7_u8; 4_000];
        let long_block = block(600, before.len(), 16);
        let exact_capacity = before.len() + regenerated_bytes(&long_block);
        let finished = run(
            &long_block,
            &before,
            DECODER_LITERALS_SLACK_BYTES,
            exact_capacity,
        );
        assert_eq!(finished.outcome, FastPathOutcome::Completed);
        assert_eq!(finished.output.capacity(), exact_capacity);
        assert!(finished.output == expected(&before, &long_block));
    }

    #[test]
    fn inverse_close_matches_and_literals_without_slack_come_back_exactly() {
        let before = vec![7_u8; 4_000];
        let close_block = block(800, before.len(), 1);
        let has_close_matches = close_block
            .sequences
            .iter()
            .any(|sequence| sequence.offset_value - NEW_OFFSET_BIAS < 16);
        assert!(has_close_matches);
        let room = before.len() + BLOCK_MAXIMUM_BYTES + AREA_SLACK_BYTES;
        let without_slack = run(&close_block, &before, 0, room);
        assert_eq!(without_slack.outcome, FastPathOutcome::Completed);
        assert!(without_slack.output == expected(&before, &close_block));
    }

    #[test]
    fn derived_the_output_does_not_depend_on_where_the_growth_steps_fall() {
        let shifted_block = block(400, 200, 16);
        for history_bytes in [200, 201, 263, 264, 265, 1_023, 16_383, 16_384, 16_385] {
            let before = vec![3_u8; history_bytes];
            let room = before.len() + BLOCK_MAXIMUM_BYTES + AREA_SLACK_BYTES;
            let finished = run(&shifted_block, &before, DECODER_LITERALS_SLACK_BYTES, room);
            assert_eq!(
                finished.outcome,
                FastPathOutcome::Completed,
                "{history_bytes}"
            );
            assert!(
                finished.output == expected(&before, &shifted_block),
                "{history_bytes}"
            );
        }
    }
}

/// Matches that start in the older segment of the window (the streaming reader's ring after it
/// wraps) stay in the fast path, in both loops, in the area and by appending; past the window,
/// or with no older segment, the block goes to the exact path as before.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod older_segment_tests {
    use super::{
        FastBlock, FastPathOutcome, decode_and_execute_in_order, decode_and_execute_prefetching,
    };
    use crate::execute::{History, OlderSegment};
    use crate::output_area::AREA_SLACK_BYTES;
    use crate::sequences::{
        INITIAL_REPEAT_OFFSETS, SequenceDecoding, SequenceTables, read_section_head,
    };
    use crate::sequences_encode::{
        EncodedSequence, SequenceTablesState, SequencesWorkspace, write_sequences_section,
    };

    const WINDOW_BYTES: usize = 1 << 10;
    const BLOCK_MAXIMUM_BYTES: usize = WINDOW_BYTES;
    /// The literals' slack of a block, as `literals_with_slack` gives it.
    const LITERALS_SLACK_BYTES: usize = 64;
    /// An `Offset_Value` is the offset plus 3 (RFC 8878, 3.1.1.4).
    const NEW_OFFSET_BIAS: u32 = 3;
    const BYTE_PATTERN_MODULUS: usize = 251;

    #[derive(Debug, Clone, Copy)]
    enum Loop {
        InOrder,
        Prefetching,
    }

    /// The output vector's room past the block: enough for the area, or none, so that
    /// each sequence stopped by the area loop is appended.
    #[derive(Debug, Clone, Copy)]
    enum Room {
        ForTheArea,
        ExactlyTheBlock,
    }

    /// Literal count, match length, offset.
    type Step = (u32, u32, u32);

    /// Positions in the newer segment: 2 then 32 (6 bytes from the older segment, then a
    /// close repeat at the output's start), 37 then 137 (33 then 67), 140 then 160 (the
    /// whole window back), 170 then 210, 214 then 234 (within the output).
    const STEPS: [Step; 5] = [
        (2, 30, 8),
        (5, 100, 70),
        (3, 20, 1_024),
        (10, 40, 600),
        (4, 20, 30),
    ];

    fn varied_bytes(byte_count: usize, seed: usize) -> Vec<u8> {
        (0..byte_count)
            .map(|index| u8::try_from((index * 7 + seed * 13) % BYTE_PATTERN_MODULUS).unwrap())
            .collect()
    }

    fn block_bytes(literals: &[u8], steps: &[Step]) -> usize {
        let matched: u32 = steps.iter().map(|step| step.1).sum();
        literals.len() + usize::try_from(matched).unwrap()
    }

    /// Runs one loop on the block of `steps` over `literals`, at the start of a frame's
    /// newer segment, with `older` as the older segment.
    fn run(
        chosen_loop: Loop,
        room: Room,
        literals: &[u8],
        steps: &[Step],
        older: &[u8],
    ) -> (FastPathOutcome, Vec<u8>) {
        let encoded: Vec<EncodedSequence> = steps
            .iter()
            .map(|&(literals_length, match_length, offset)| EncodedSequence {
                literals_length,
                match_length,
                offset_value: offset + NEW_OFFSET_BIAS,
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
        let head = read_section_head(&section, BLOCK_MAXIMUM_BYTES, &mut tables).unwrap();
        let decoding = SequenceDecoding::fold(&tables).unwrap();
        let mut literals_with_slack = literals.to_vec();
        literals_with_slack.resize(literals.len() + LITERALS_SLACK_BYTES, 0);
        let room_bytes = block_bytes(literals, steps);
        let block = FastBlock {
            head,
            literals_with_slack: &literals_with_slack,
            literal_count: literals.len(),
            room_bytes,
            older_segment: OlderSegment { bytes: older },
        };
        let history = History {
            frame_start: 0,
            window_size_bytes: u64::try_from(WINDOW_BYTES).unwrap(),
            dictionary: &[],
        };
        let capacity_bytes = match room {
            Room::ForTheArea => room_bytes + 2 * AREA_SLACK_BYTES,
            Room::ExactlyTheBlock => room_bytes,
        };
        let mut output = Vec::with_capacity(capacity_bytes);
        let mut offsets = INITIAL_REPEAT_OFFSETS;
        let outcome = match chosen_loop {
            Loop::InOrder => {
                decode_and_execute_in_order(&decoding, block, &history, &mut offsets, &mut output)
            }
            Loop::Prefetching => decode_and_execute_prefetching(
                &decoding,
                block,
                &history,
                &mut offsets,
                &mut output,
            ),
        };
        (outcome, output)
    }

    /// The block's bytes, each match copied one byte at a time from the older segment
    /// followed by the output.
    fn expected_output(literals: &[u8], steps: &[Step], older: &[u8]) -> Vec<u8> {
        let mut history = older.to_vec();
        let mut next_literal = 0;
        for &(literal_count, match_length, offset) in steps {
            let run_end = next_literal + usize::try_from(literal_count).unwrap();
            history.extend_from_slice(&literals[next_literal..run_end]);
            next_literal = run_end;
            let offset = usize::try_from(offset).unwrap();
            for _ in 0..match_length {
                history.push(history[history.len() - offset]);
            }
        }
        history.extend_from_slice(&literals[next_literal..]);
        history.split_off(older.len())
    }

    #[test]
    fn passing_matches_from_the_older_segment_complete_in_the_area_loop() {
        let literals = varied_bytes(40, 1);
        let older = varied_bytes(WINDOW_BYTES, 2);
        let (outcome, output) = run(Loop::InOrder, Room::ForTheArea, &literals, &STEPS, &older);
        assert_eq!(outcome, FastPathOutcome::Completed);
        assert_eq!(output, expected_output(&literals, &STEPS, &older));
    }

    #[test]
    fn inverse_the_prefetching_loop_and_the_appending_path_write_the_same_bytes() {
        let literals = varied_bytes(40, 1);
        let older = varied_bytes(WINDOW_BYTES, 2);
        let expected = expected_output(&literals, &STEPS, &older);
        for (chosen_loop, room) in [
            (Loop::Prefetching, Room::ForTheArea),
            (Loop::InOrder, Room::ExactlyTheBlock),
        ] {
            let (outcome, output) = run(chosen_loop, room, &literals, &STEPS, &older);
            assert_eq!(
                outcome,
                FastPathOutcome::Completed,
                "{chosen_loop:?}, {room:?}"
            );
            assert_eq!(output, expected, "{chosen_loop:?}, {room:?}");
        }
    }

    /// One byte past the window, from the newer segment's start, though the older
    /// segment and the block's output would hold it: the exact path refuses it.
    #[test]
    fn breaking_an_offset_past_the_window_leaves_the_block_to_the_exact_path() {
        let literals = varied_bytes(40, 1);
        let older = varied_bytes(WINDOW_BYTES, 2);
        let past_window = u32::try_from(WINDOW_BYTES + 1).unwrap();
        let steps = [(10, 20, 30), (6, 4, past_window)];
        for chosen_loop in [Loop::InOrder, Loop::Prefetching] {
            let (outcome, _) = run(chosen_loop, Room::ForTheArea, &literals, &steps, &older);
            assert_eq!(outcome, FastPathOutcome::NeedsExactPath, "{chosen_loop:?}");
        }
    }

    /// Without an older segment (one-shot decoding), a match before the frame's output
    /// leaves the block to the exact path, as before the ring.
    #[test]
    fn neutral_without_an_older_segment_matches_before_the_output_take_the_exact_path() {
        let literals = varied_bytes(40, 1);
        for chosen_loop in [Loop::InOrder, Loop::Prefetching] {
            let (outcome, _) = run(chosen_loop, Room::ForTheArea, &literals, &STEPS, &[]);
            assert_eq!(outcome, FastPathOutcome::NeedsExactPath, "{chosen_loop:?}");
        }
    }

    /// The last sequence of a block, executed by appending, may start in the older
    /// segment too.
    #[test]
    fn derived_the_last_sequence_may_start_in_the_older_segment() {
        let literals = varied_bytes(40, 1);
        let older = varied_bytes(WINDOW_BYTES, 2);
        let steps = [(4, 20, 30), (3, 50, 900)];
        let (outcome, output) = run(Loop::InOrder, Room::ForTheArea, &literals, &steps, &older);
        assert_eq!(outcome, FastPathOutcome::Completed);
        assert_eq!(output, expected_output(&literals, &steps, &older));
    }
}

/// The literals left as a slice that shrinks from the front, with their count: every literal is
/// taken once, in order, and a block taking more literals than it has is refused exactly as
/// before.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod shrinking_literals_tests {

    use super::one_loop_tests::{counting, decode, expected_bytes, frame, sequence};
    use crate::decode::DecodeError;
    use crate::execute::ExecutionError;
    use crate::sequences_encode::EncodedSequence;

    /// Literals of every block below: within the 1 KiB block maximum of the test frames.
    const BLOCK_LITERAL_COUNT: usize = 300;

    /// What a byte-by-byte execution gives: the block's refusal when its sequences take
    /// more literals than it has (checked before any byte is written), its bytes
    /// otherwise.
    fn modelled(literals: &[u8], sequences: &[EncodedSequence]) -> Result<Vec<u8>, DecodeError> {
        let literals_taken: u64 = sequences
            .iter()
            .map(|encoded| u64::from(encoded.literals_length))
            .sum();
        if literals_taken > u64::try_from(literals.len()).unwrap() {
            return Err(DecodeError::Execution(ExecutionError::LiteralsOverrun {
                needed: literals_taken,
                available: literals.len(),
            }));
        }
        Ok(expected_bytes(&[], literals, sequences))
    }

    /// Sequences taking `literals_per_sequence` literals each, matches of 8 bytes at an
    /// offset of 5.
    fn sequences_taking(literals_per_sequence: u32, sequence_count: u32) -> Vec<EncodedSequence> {
        (0..sequence_count)
            .map(|_| sequence(literals_per_sequence, 8, 5))
            .collect()
    }

    #[test]
    fn passing_sequences_taking_every_literal_leave_none_last() {
        let literals = counting(BLOCK_LITERAL_COUNT, 11);
        let sequences = sequences_taking(30, 10);
        let (result, paths) = decode(&frame(&[], &literals, &sequences));
        assert_eq!(result, Ok(expected_bytes(&[], &literals, &sequences)));
        assert_eq!(paths.exact, 0);
    }

    #[test]
    fn breaking_one_literal_more_than_the_block_has_is_refused_by_the_exact_path() {
        let literals = counting(BLOCK_LITERAL_COUNT, 11);
        let mut sequences = sequences_taking(30, 10);
        sequences.push(sequence(1, 4, 5));
        let (refusal, paths) = decode(&frame(&[], &literals, &sequences));
        let expected = ExecutionError::LiteralsOverrun {
            needed: 301,
            available: BLOCK_LITERAL_COUNT,
        };
        assert_eq!(refusal, Err(DecodeError::Execution(expected)));
        assert!(paths.exact > 0, "the exact path ran");
    }

    #[test]
    fn neutral_sequences_without_literals_leave_every_literal_last() {
        let literals = counting(BLOCK_LITERAL_COUNT, 11);
        let mut sequences = vec![sequence(10, 20, 10)];
        sequences.extend((0..20).map(|_| sequence(0, 7, 9)));
        let (result, paths) = decode(&frame(&[], &literals, &sequences));
        let output = result.unwrap();
        assert_eq!(output, expected_bytes(&[], &literals, &sequences));
        assert_eq!(&output[output.len() - 290..], &literals[10..]);
        assert_eq!(paths.exact, 0);
    }

    #[test]
    fn inverse_the_literals_left_after_the_last_sequence_end_the_block() {
        // A raw block before: sequences without literals have bytes to match.
        let before = counting(16, 3);
        let literals = counting(BLOCK_LITERAL_COUNT, 13);
        for taken_per_sequence in [0_u32, 1, 7, 29, 30] {
            let sequences = sequences_taking(taken_per_sequence, 10);
            let (result, _) = decode(&frame(&before, &literals, &sequences));
            let output = result.unwrap();
            let taken = usize::try_from(taken_per_sequence * 10).unwrap();
            let last_literals = &literals[taken..];
            assert!(output.ends_with(last_literals), "{taken_per_sequence}");
            assert_eq!(
                output,
                expected_bytes(&before, &literals, &sequences),
                "{taken_per_sequence}"
            );
        }
    }

    #[test]
    fn derived_random_blocks_valid_or_overrun_decode_as_the_byte_by_byte_model() {
        let literals = counting(BLOCK_LITERAL_COUNT, 17);
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        for seed in 0..200 {
            let mut sequences = Vec::new();
            let mut decoded = 0_u32;
            for _ in 0..12 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                // Up to 39 literals per sequence: twelve can take more than the 300.
                let literals_length = u32::try_from(state % 40).unwrap() + 1;
                decoded += literals_length;
                let offset = u32::try_from((state >> 8) % u64::from(decoded)).unwrap() + 1;
                let match_length = u32::try_from((state >> 24) % 30).unwrap() + 3;
                sequences.push(sequence(literals_length, match_length, offset));
                decoded += match_length;
            }
            let (result, _) = decode(&frame(&[], &literals, &sequences));
            assert_eq!(result, modelled(&literals, &sequences), "seed {seed}");
        }
    }
}

/// The literals cut to 64 bytes past the last one, their count read from the slice's length:
/// one test in the loop covers the count and the slack, a short slack sends the last sequences
/// to the exact copy, and a block taking more literals than it has is still refused.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod literal_slack_tests {
    use super::one_loop_tests::{expected_bytes, sequence};
    use super::{
        BlockCursor, FastBlock, FastPathOutcome, SequenceSpan, decode_and_execute_in_order,
    };
    use crate::execute::{History, NoOlderSegment};
    use crate::output_area::AREA_SLACK_BYTES;
    use crate::sequences::{
        INITIAL_REPEAT_OFFSETS, SectionHead, SequenceDecoding, SequenceTables, TableChanges,
        read_section_head,
    };
    use crate::sequences_encode::{
        EncodedSequence, SequenceTablesState, SequencesWorkspace, write_sequences_section,
    };

    const BLOCK_MAXIMUM_BYTES: usize = 1 << 17;
    const LITERAL_COUNT: usize = 600;
    /// Output before the block: every offset below reaches into it or into the block.
    const BEFORE_BYTES: usize = 2_000;

    fn varied(length: usize, seed: u8) -> Vec<u8> {
        (0..length)
            .map(|index| u8::try_from(index % 239).unwrap().wrapping_mul(13) ^ seed)
            .collect()
    }

    /// Sequences of short literal runs, the last ones close to the end of the literals,
    /// with offsets of 32 bytes and more; `extra` literals more than the block has.
    fn sequences_taking(literal_total: usize) -> Vec<EncodedSequence> {
        let mut sequences = Vec::new();
        let mut taken = 0;
        let mut index = 0_u32;
        while taken < literal_total {
            let run = (5 + index as usize % 23).min(literal_total - taken);
            sequences.push(sequence(
                u32::try_from(run).unwrap(),
                3 + index % 29,
                32 + index * 7 % 900,
            ));
            taken += run;
            index += 1;
        }
        sequences
    }

    /// Runs the loop in order on `encoded` over `literals` followed by `slack_bytes`
    /// readable bytes; returns the outcome and the output.
    fn run(
        literals: &[u8],
        slack_bytes: usize,
        encoded: &[EncodedSequence],
    ) -> (FastPathOutcome, Vec<u8>) {
        let mut section = Vec::new();
        write_sequences_section(
            encoded,
            &SequenceTablesState::default(),
            &mut SequencesWorkspace::default(),
            &mut section,
        );
        let mut tables = SequenceTables::default();
        let head = read_section_head(&section, BLOCK_MAXIMUM_BYTES, &mut tables).unwrap();
        let decoding = SequenceDecoding::fold(&tables).unwrap();
        let mut literals_with_slack = literals.to_vec();
        literals_with_slack.extend(varied(slack_bytes, 0x5A));
        let block = FastBlock {
            head,
            literals_with_slack: &literals_with_slack,
            literal_count: literals.len(),
            room_bytes: BLOCK_MAXIMUM_BYTES,
            older_segment: NoOlderSegment,
        };
        let history = History {
            frame_start: 0,
            window_size_bytes: 1 << 20,
            dictionary: &[],
        };
        let before = varied(BEFORE_BYTES, 7);
        let mut output = Vec::with_capacity(BEFORE_BYTES + BLOCK_MAXIMUM_BYTES + 64);
        output.extend_from_slice(&before);
        let mut offsets = INITIAL_REPEAT_OFFSETS;
        let outcome =
            decode_and_execute_in_order(&decoding, block, &history, &mut offsets, &mut output);
        (outcome, output)
    }

    /// A cursor over `literal_count` literals followed by `slack_bytes` readable bytes.
    fn cursor_over(literals_with_slack: &[u8], literal_count: usize) -> BlockCursor<'_> {
        let block = FastBlock {
            head: SectionHead {
                sequence_count: 1,
                bitstream: &[],
                changes: TableChanges::NONE,
            },
            literals_with_slack,
            literal_count,
            room_bytes: BLOCK_MAXIMUM_BYTES,
            older_segment: NoOlderSegment,
        };
        let history = History {
            frame_start: 0,
            window_size_bytes: 1 << 20,
            dictionary: &[],
        };
        BlockCursor::start(block, &history, 0)
    }

    #[test]
    fn passing_literals_with_their_whole_slack_complete_as_the_specification_writes() {
        let literals = varied(LITERAL_COUNT, 3);
        let encoded = sequences_taking(LITERAL_COUNT - 10);
        let (outcome, output) = run(&literals, AREA_SLACK_BYTES, &encoded);
        assert_eq!(outcome, FastPathOutcome::Completed);
        // The model appends the ten literals left after the last sequence.
        let expected = expected_bytes(&varied(BEFORE_BYTES, 7), &literals, &encoded);
        assert_eq!(output, expected);
    }

    #[test]
    fn breaking_one_literal_more_than_the_block_has_is_refused_whatever_the_slack() {
        let literals = varied(LITERAL_COUNT, 3);
        let encoded = sequences_taking(LITERAL_COUNT + 1);
        for slack_bytes in [0, 1, 30, AREA_SLACK_BYTES, 500] {
            let (outcome, _) = run(&literals, slack_bytes, &encoded);
            assert_eq!(
                outcome,
                FastPathOutcome::NeedsExactPath,
                "slack {slack_bytes}"
            );
        }
    }

    /// The loop copies literals by whole chunks and may take some of their slack for literals: it is
    /// found out where the loop stops, though no later sequence takes a literal.
    #[test]
    fn breaking_literals_taken_from_the_slack_are_refused_whatever_comes_after() {
        let literals = varied(LITERAL_COUNT, 3);
        for extra in [0, 1, 31, 32, 63, 64, 65] {
            let encoded = [
                sequence(u32::try_from(LITERAL_COUNT).unwrap() + extra, 8, 40),
                sequence(0, 8, 40),
                sequence(0, 9, 40),
            ];
            let (outcome, _) = run(&literals, AREA_SLACK_BYTES, &encoded);
            let expected = if extra == 0 {
                FastPathOutcome::Completed
            } else {
                FastPathOutcome::NeedsExactPath
            };
            assert_eq!(outcome, expected, "{extra} literals too many");
        }
    }

    #[test]
    fn neutral_slack_beyond_64_bytes_changes_no_byte_written() {
        let literals = varied(LITERAL_COUNT, 5);
        let encoded = sequences_taking(LITERAL_COUNT);
        let (cut_outcome, cut) = run(&literals, AREA_SLACK_BYTES, &encoded);
        let (long_outcome, long) = run(&literals, 4_000, &encoded);
        assert_eq!(cut_outcome, FastPathOutcome::Completed);
        assert_eq!(long_outcome, FastPathOutcome::Completed);
        assert_eq!(cut, long);
    }

    #[test]
    fn inverse_literals_short_of_their_slack_near_the_end_still_complete_exactly() {
        let literals = varied(LITERAL_COUNT, 9);
        let encoded = sequences_taking(LITERAL_COUNT);
        let expected = expected_bytes(&varied(BEFORE_BYTES, 7), &literals, &encoded);
        for slack_bytes in [0, 1, 17, AREA_SLACK_BYTES - 1] {
            let (outcome, output) = run(&literals, slack_bytes, &encoded);
            assert_eq!(outcome, FastPathOutcome::Completed, "slack {slack_bytes}");
            assert_eq!(output, expected, "slack {slack_bytes}");
        }
    }

    #[test]
    fn derived_the_count_left_is_the_slice_less_its_fixed_slack_after_every_step() {
        for slack_bytes in [0, 17, AREA_SLACK_BYTES, 300] {
            let literals_with_slack = varied(LITERAL_COUNT + slack_bytes, 11);
            let mut cursor = cursor_over(&literals_with_slack, LITERAL_COUNT);
            assert_eq!(
                cursor.literal_slack_bytes,
                slack_bytes.min(AREA_SLACK_BYTES)
            );
            assert_eq!(cursor.remaining_literal_count(), LITERAL_COUNT);
            let mut taken = 0;
            for step in [1, 63, 64, 200, 272] {
                taken += step;
                let span = SequenceSpan {
                    literal_count: step,
                    frame_bytes_after: cursor.frame_bytes + step,
                };
                cursor.advance(span);
                assert_eq!(
                    cursor.remaining_literal_count(),
                    LITERAL_COUNT - taken,
                    "slack {slack_bytes}, after {taken}"
                );
                assert_eq!(
                    cursor.remaining_literals.first(),
                    literals_with_slack.get(taken),
                    "slack {slack_bytes}, after {taken}"
                );
            }
        }
    }
}

/// Where the area loop starts looking in a long output.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod loop_reach_tests {
    use super::{LARGEST_LOOP_REACH_BYTES, first_byte_in_reach};
    use crate::decode::Decoder;
    use crate::encode::CompressionLevel;
    use crate::limits::DecoderLimits;
    use crate::parameters::{
        CompressionParameter, CompressionParameters, compress_with_parameters,
    };
    use crate::window::LARGEST_BLOCK_SIZE_BYTES;

    const WINDOW_BYTES: usize = 1 << 17;

    #[test]
    fn passing_the_loop_starts_at_the_first_byte_the_window_reaches() {
        assert_eq!(first_byte_in_reach(WINDOW_BYTES + 5, WINDOW_BYTES), 5);
        assert_eq!(first_byte_in_reach(WINDOW_BYTES, WINDOW_BYTES), 0);
    }

    #[test]
    fn neutral_an_output_shorter_than_the_window_is_seen_from_its_start() {
        for frame_bytes in [0, 1, WINDOW_BYTES - 1] {
            assert_eq!(first_byte_in_reach(frame_bytes, WINDOW_BYTES), 0);
        }
    }

    #[test]
    fn derived_the_positions_of_a_block_stay_on_32_bits_whatever_the_output_and_the_window() {
        let block_bytes = usize::try_from(LARGEST_BLOCK_SIZE_BYTES).unwrap();
        for frame_bytes in [0, 1 << 20, 5 << 30, 1 << 40] {
            for window_bytes in [0, 1 << 17, LARGEST_LOOP_REACH_BYTES, 1 << 33, usize::MAX] {
                let position = frame_bytes - first_byte_in_reach(frame_bytes, window_bytes);
                assert!(u32::try_from(position + 2 * block_bytes).is_ok());
            }
        }
    }

    /// Several windows of output: the loop then starts past the first byte of the frame.
    #[test]
    fn inverse_an_output_of_many_windows_is_given_back() {
        let content: Vec<u8> = (0..1_500_000_u64)
            .map(|index| u8::try_from((index / 3 * index / 70_001) % 251).unwrap())
            .collect();
        let mut parameters = CompressionParameters::new(CompressionLevel::DEFAULT);
        parameters
            .set(CompressionParameter::WindowLog(Some(17)))
            .unwrap();
        let frame = compress_with_parameters(&content, &parameters);
        let mut decoder = Decoder::new(DecoderLimits::for_output(1 << 21));
        let mut output = Vec::new();
        decoder.decompress_into(&frame, None, &mut output).unwrap();
        assert!(output == content);
        assert_eq!(decoder.block_paths().exact, 0);
    }

    /// An offset past the window but within the output: refused, however far the output goes back.
    #[test]
    fn breaking_a_match_past_the_window_is_refused_after_many_windows() {
        use super::one_loop_tests::{counting, decode, frame, sequence};
        use crate::decode::DecodeError;
        use crate::execute::ExecutionError;
        // The frames of these tests have a window of 1 KiB, and so blocks of 1 KiB at most.
        let before = counting(1_000, 3);
        let sequences = [
            sequence(5, 900, 100),
            sequence(1, 20, 1_024),
            sequence(1, 20, 1_025),
            sequence(1, 5, 2),
        ];
        let (refusal, _) = decode(&frame(&before, &counting(20, 5), &sequences));
        let expected = ExecutionError::OffsetBeyondWindow {
            offset: 1_025,
            window_size_bytes: 1_024,
        };
        assert_eq!(refusal, Err(DecodeError::Execution(expected)));
    }
}
