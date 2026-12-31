// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Sequence execution (RFC 8878, 3.1.1.4): literals, then a match copied
//! from the frame's history or, while the frame is young, from the dictionary.

use crate::block_output::BlockOutput;
use core::fmt;

use crate::sequences::Sequence;

/// Bytes moved by one wide copy: two 128-bit registers on `AArch64` (NEON) and `x86-64` (SSE2),
/// so a fixed-size copy compiles to a pair of loads and a pair of stores. One such copy covers
/// most runs of Bitcoin blocks (literal runs of 42 bytes and matches of 23 bytes on average),
/// so the copy loop rarely turns.
pub(crate) const WIDE_COPY_BYTES: usize = 32;
/// The step of matches 16 to 31 bytes back, and of the repeated pattern of closer ones.
pub(crate) const NARROW_COPY_BYTES: usize = 16;
/// The first copy of a literal run, written whatever the run's length: two wide chunks, so that
/// the runs of up to 64 bytes (most runs of Bitcoin blocks, 42 bytes on average) take no branch
/// on their length, where a loop of 32-byte chunks left the processor to guess between one and
/// two turns.
pub(crate) const FIRST_LITERAL_COPY_BYTES: usize = 2 * WIDE_COPY_BYTES;

/// Why a block's sequences cannot be executed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionError {
    /// The sequences take more literals than the literals section holds.
    LiteralsOverrun {
        /// Literals the sequences take.
        needed: u64,
        /// Literals decoded.
        available: usize,
    },
    /// The block regenerates more than `Block_Maximum_Size`.
    BlockTooLarge {
        /// Bytes the block regenerates.
        regenerated_bytes: u64,
        /// The frame's `Block_Maximum_Size`.
        block_maximum_bytes: usize,
    },
    /// An offset beyond the window: offsets must be at most `Window_Size`.
    OffsetBeyondWindow {
        /// The offset.
        offset: u32,
        /// The frame's window.
        window_size_bytes: u64,
    },
    /// An offset into the dictionary after the frame has decoded `Window_Size` bytes:
    /// "the dictionary is dropped" then.
    DictionaryDropped {
        /// The offset.
        offset: u32,
        /// Bytes the frame had decoded.
        decoded_bytes: usize,
        /// The frame's window.
        window_size_bytes: u64,
    },
    /// An offset before the start of the frame's history (and of its dictionary).
    OffsetBeyondHistory {
        /// The offset.
        offset: u32,
        /// Bytes reachable: decoded so far, plus the dictionary while it is active.
        available_bytes: usize,
    },
    /// An offset of zero, which copies nothing. The sequences section never
    /// resolves one (`SequencesError::ZeroOffset`): this refuses a caller of this public module
    /// that gives one, instead of writing a short output.
    ZeroOffset,
}

impl fmt::Display for ExecutionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ExecutionError::LiteralsOverrun { needed, available } => {
                write!(
                    formatter,
                    "sequences take {needed} literals, {available} decoded"
                )
            }
            ExecutionError::BlockTooLarge {
                regenerated_bytes,
                block_maximum_bytes,
            } => write!(
                formatter,
                "block regenerates {regenerated_bytes} bytes, above {block_maximum_bytes}"
            ),
            ExecutionError::OffsetBeyondWindow {
                offset,
                window_size_bytes,
            } => write!(
                formatter,
                "offset {offset} beyond the window of {window_size_bytes} bytes"
            ),
            ExecutionError::DictionaryDropped {
                offset,
                decoded_bytes,
                window_size_bytes,
            } => write!(
                formatter,
                "offset {offset} into the dictionary after {decoded_bytes} bytes, past the window of {window_size_bytes}"
            ),
            ExecutionError::OffsetBeyondHistory {
                offset,
                available_bytes,
            } => write!(
                formatter,
                "offset {offset} beyond the {available_bytes} bytes of history"
            ),
            ExecutionError::ZeroOffset => write!(formatter, "offset 0"),
        }
    }
}

impl core::error::Error for ExecutionError {}

/// What a frame's matches may reach.
#[derive(Debug, Clone, Copy)]
pub(crate) struct History<'frame> {
    /// Where this frame's output starts in the output buffer (frames are independent).
    pub frame_start: usize,
    /// The frame's `Window_Size`.
    pub window_size_bytes: u64,
    /// The dictionary content, if the frame uses one.
    pub dictionary: &'frame [u8],
}

/// The older segment of a frame's window, when it lies apart from the output: once the
/// streaming reader's ring wraps, the window's bytes before the newer segment stay where they
/// were, at the ring's end. A match reaches into them within the window only, where a
/// dictionary stays reachable past the window while the frame is young (RFC 8878, section 5).
/// Empty in one-shot decoding.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct OlderSegment<'frame> {
    /// The segment's bytes, its last one just before the frame's output in the buffer.
    pub(crate) bytes: &'frame [u8],
}

/// The older segment as the fast path sees it: [`OlderSegment`] in the streaming reader once
/// its ring has wrapped, [`NoOlderSegment`] otherwise. The one-shot path is compiled with the
/// latter, whose segment is known empty: the older segment's branches and cold calls vanish
/// from its code. Kept in, they changed the register allocation of the fused loop (by
/// disassembly, 5 more stack loads and 6 more stores per turn) and cost 2 to 5 % of cycles on
/// the four sets measured.
pub(crate) trait OlderBytes<'frame>: Copy + Default {
    /// The segment, empty when there is none.
    fn segment(self) -> OlderSegment<'frame>;
}

impl<'frame> OlderBytes<'frame> for OlderSegment<'frame> {
    #[inline]
    fn segment(self) -> OlderSegment<'frame> {
        self
    }
}

/// No older segment: the one-shot path, and the streaming reader before its ring wraps.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct NoOlderSegment;

impl<'frame> OlderBytes<'frame> for NoOlderSegment {
    #[inline]
    fn segment(self) -> OlderSegment<'frame> {
        OlderSegment::default()
    }
}

impl<'frame> OlderSegment<'frame> {
    /// The segment's length.
    pub(crate) fn len(self) -> usize {
        self.bytes.len()
    }

    /// Whether the window has no byte apart from the output.
    pub(crate) fn is_empty(self) -> bool {
        self.bytes.is_empty()
    }

    /// The match bytes the segment gives to a match starting `distance` bytes before its
    /// end: up to `match_length` bytes, at most up to its end. The caller checked that
    /// `distance` is between 1 and the segment's length.
    pub(crate) fn match_part(self, distance: usize, match_length: usize) -> &'frame [u8] {
        let part_start = self.bytes.len().saturating_sub(distance);
        let part_bytes = match_length.min(distance);
        self.bytes
            .get(part_start..part_start.saturating_add(part_bytes))
            .unwrap_or_default()
    }
}

/// The bytes a block will regenerate: all literals, plus every match. Checked before
/// anything is written, so the caller can bound the output first.
///
/// # Errors
///
/// [`ExecutionError::LiteralsOverrun`] or [`ExecutionError::BlockTooLarge`].
pub(crate) fn regenerated_size(
    sequences: &[Sequence],
    literal_count: usize,
    block_maximum_bytes: usize,
) -> Result<usize, ExecutionError> {
    // Saturating: a sum that saturated is refused by the comparisons below, as it should.
    let mut literals_taken: u64 = 0;
    let mut matched_bytes: u64 = 0;
    for sequence in sequences {
        literals_taken = literals_taken.saturating_add(u64::from(sequence.literals_length));
        matched_bytes = matched_bytes.saturating_add(u64::from(sequence.match_length));
    }
    let literal_count_wide = u64::try_from(literal_count).unwrap_or(u64::MAX);
    if literals_taken > literal_count_wide {
        return Err(ExecutionError::LiteralsOverrun {
            needed: literals_taken,
            available: literal_count,
        });
    }
    let regenerated_bytes = literal_count_wide.saturating_add(matched_bytes);
    let block_maximum_wide = u64::try_from(block_maximum_bytes).unwrap_or(u64::MAX);
    if regenerated_bytes > block_maximum_wide {
        return Err(ExecutionError::BlockTooLarge {
            regenerated_bytes,
            block_maximum_bytes,
        });
    }
    Ok(usize::try_from(regenerated_bytes).unwrap_or(usize::MAX))
}

/// Executes the sequences and appends the remaining literals. The caller has checked
/// [`regenerated_size`] against its limits and reserved the room.
///
/// # Errors
///
/// [`ExecutionError::OffsetBeyondWindow`], [`ExecutionError::DictionaryDropped`],
/// [`ExecutionError::OffsetBeyondHistory`] or [`ExecutionError::ZeroOffset`]; and
/// [`ExecutionError::LiteralsOverrun`] for a caller that skipped [`regenerated_size`].
#[cfg(test)]
pub(crate) fn execute_sequences(
    output: &mut Vec<u8>,
    literals: &[u8],
    sequences: &[Sequence],
    history: &History<'_>,
) -> Result<(), ExecutionError> {
    let reach = Reach {
        history,
        older_segment: OlderSegment::default(),
    };
    execute_sequences_into(output, literals, sequences, reach)
}

/// What a block's matches may reach: the frame's [`History`], and the older segment of
/// its window when the streaming reader keeps it apart from the output.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Reach<'history, 'frame> {
    pub(crate) history: &'history History<'frame>,
    pub(crate) older_segment: OlderSegment<'frame>,
}

/// [`execute_sequences`] into any block output: the one-shot path's vector or the streaming
/// reader's ring area (`block_output`), with the older segment of the window that the ring
/// keeps apart.
pub(crate) fn execute_sequences_into(
    output: &mut impl BlockOutput,
    literals: &[u8],
    sequences: &[Sequence],
    reach: Reach<'_, '_>,
) -> Result<(), ExecutionError> {
    let mut remaining_literals = literals;
    for sequence in sequences {
        let literal_count = usize::try_from(sequence.literals_length).unwrap_or(usize::MAX);
        if literal_count > remaining_literals.len() {
            return Err(ExecutionError::LiteralsOverrun {
                needed: u64::from(sequence.literals_length),
                available: remaining_literals.len(),
            });
        }
        remaining_literals = append_literals(output, remaining_literals, literal_count);
        copy_match(output, sequence, reach)?;
    }
    output.extend_from_slice(remaining_literals);
    Ok(())
}

/// Appends the first `count` bytes of `literals` (the caller checked there are that
/// many) and returns the rest.
///
/// Wide copy, the idea the C library calls a "wild copy" (`zstd@5a241e6 CHANGELOG`, v1.4.6:
/// "Improve decompression speed by improving `ZSTD_wildcopy`"): while both the literals and the
/// output's spare capacity hold the run rounded up to 16 bytes, the run moves in fixed 16-byte
/// chunks and the excess is cut back, so that a short run costs a few register moves instead of
/// a call to `memcpy`. The excess is only ever written in the output's spare capacity, which
/// `truncate` makes unreachable again: no byte past the run is ever readable.
#[expect(
    clippy::inline_always,
    reason = "the fast path's loop calls it once per sequence otherwise"
)]
#[inline(always)]
pub(crate) fn append_literals<'literals>(
    output: &mut impl BlockOutput,
    literals: &'literals [u8],
    count: usize,
) -> &'literals [u8] {
    // At least the first copy, rounded up to whole chunks.
    let covered_count = count
        .max(FIRST_LITERAL_COPY_BYTES)
        .next_multiple_of(WIDE_COPY_BYTES);
    let spare_bytes = output.capacity() - output.len();
    let wide_source = literals
        .get(..covered_count)
        .and_then(<[u8]>::split_first_chunk::<FIRST_LITERAL_COPY_BYTES>);
    if let (true, Some((first_copy, rest))) = (spare_bytes >= covered_count, wide_source) {
        let final_length = output.len() + count;
        output.extend_from_slice(first_copy);
        // Taken by the long runs only, so the branch is mostly predicted.
        if count > FIRST_LITERAL_COPY_BYTES {
            let (chunks, _) = rest.as_chunks::<WIDE_COPY_BYTES>();
            for chunk in chunks {
                output.extend_from_slice(chunk);
            }
        }
        output.truncate(final_length);
    } else {
        let exact_run = literals.get(..count).unwrap_or_default();
        output.extend_from_slice(exact_run);
    }
    literals.get(count..).unwrap_or_default()
}

fn copy_match(
    output: &mut impl BlockOutput,
    sequence: &Sequence,
    reach: Reach<'_, '_>,
) -> Result<(), ExecutionError> {
    let history = reach.history;
    if sequence.offset == 0 {
        return Err(ExecutionError::ZeroOffset);
    }
    let offset = usize::try_from(sequence.offset).unwrap_or(usize::MAX);
    let match_length = usize::try_from(sequence.match_length).unwrap_or(usize::MAX);
    // A frame starting past the output is a caller's mistake: nothing is reachable.
    let Some(decoded_in_frame) = output.len().checked_sub(history.frame_start) else {
        return Err(ExecutionError::OffsetBeyondHistory {
            offset: sequence.offset,
            available_bytes: 0,
        });
    };
    if offset <= decoded_in_frame {
        check_window(sequence.offset, history)?;
        let match_start = output.len() - offset;
        copy_from_output(output, match_start, match_length);
        return Ok(());
    }
    if !reach.older_segment.is_empty() {
        return copy_through_older_segment(output, sequence, reach, decoded_in_frame);
    }
    copy_through_dictionary(output, sequence, history, decoded_in_frame)
}

/// A match that starts in the older segment of the window and may continue at the
/// frame's output start, within the window only. Past it, the refusal counts the bytes
/// the buffer holds (decoded, then the older segment): the streaming reader classifies
/// it again against the whole frame, as `decompress` would.
fn copy_through_older_segment(
    output: &mut impl BlockOutput,
    sequence: &Sequence,
    reach: Reach<'_, '_>,
    decoded_in_frame: usize,
) -> Result<(), ExecutionError> {
    let offset = usize::try_from(sequence.offset).unwrap_or(usize::MAX);
    let distance_into_older = offset - decoded_in_frame;
    let is_within_window = u64::from(sequence.offset) <= reach.history.window_size_bytes;
    if !is_within_window || distance_into_older > reach.older_segment.len() {
        return Err(ExecutionError::OffsetBeyondHistory {
            offset: sequence.offset,
            available_bytes: decoded_in_frame.saturating_add(reach.older_segment.len()),
        });
    }
    let match_length = usize::try_from(sequence.match_length).unwrap_or(usize::MAX);
    let older_part = reach
        .older_segment
        .match_part(distance_into_older, match_length);
    output.extend_from_slice(older_part);
    let output_part_bytes = match_length - older_part.len();
    if output_part_bytes > 0 {
        // The older part ends where the frame's output starts, `offset` bytes back.
        copy_at_offset(output, offset, output_part_bytes);
    }
    Ok(())
}

fn check_window(offset: u32, history: &History<'_>) -> Result<(), ExecutionError> {
    if u64::from(offset) > history.window_size_bytes {
        return Err(ExecutionError::OffsetBeyondWindow {
            offset,
            window_size_bytes: history.window_size_bytes,
        });
    }
    Ok(())
}

/// The dictionary stays reachable while the frame has decoded less than `Window_Size`
/// bytes, even past the window. A match may start in the dictionary
/// and continue into the frame's output.
fn copy_through_dictionary(
    output: &mut impl BlockOutput,
    sequence: &Sequence,
    history: &History<'_>,
    decoded_in_frame: usize,
) -> Result<(), ExecutionError> {
    let offset = usize::try_from(sequence.offset).unwrap_or(usize::MAX);
    let decoded_wide = u64::try_from(decoded_in_frame).unwrap_or(u64::MAX);
    let is_dictionary_active = decoded_wide < history.window_size_bytes;
    let distance_into_dictionary = offset - decoded_in_frame;
    if distance_into_dictionary > history.dictionary.len() {
        return Err(ExecutionError::OffsetBeyondHistory {
            offset: sequence.offset,
            available_bytes: decoded_in_frame.saturating_add(history.dictionary.len()),
        });
    }
    if !is_dictionary_active {
        return Err(ExecutionError::DictionaryDropped {
            offset: sequence.offset,
            decoded_bytes: decoded_in_frame,
            window_size_bytes: history.window_size_bytes,
        });
    }
    let dictionary_start = history.dictionary.len() - distance_into_dictionary;
    let match_length = usize::try_from(sequence.match_length).unwrap_or(usize::MAX);
    let from_dictionary = match_length.min(distance_into_dictionary);
    let dictionary_part = history
        .dictionary
        .get(dictionary_start..dictionary_start + from_dictionary)
        .unwrap_or_default();
    output.extend_from_slice(dictionary_part);
    copy_from_output(output, history.frame_start, match_length - from_dictionary);
    Ok(())
}

/// Appends `length` bytes starting at `match_start`; see [`copy_at_offset`].
fn copy_from_output(output: &mut impl BlockOutput, match_start: usize, length: usize) {
    let offset = output.len() - match_start;
    copy_at_offset(output, offset, length);
}

/// Appends `length` bytes starting `offset` bytes back (at least 1, at most the output's
/// length), with fixed-size copies into the output's spare capacity when it holds the
/// rounded length (see [`append_literals`]): 32-byte chunks for a match at least 32 bytes
/// back, 16-byte chunks from 16 bytes back (each chunk reads only bytes already final,
/// source and destination staying `offset` apart), and the repeated pattern of a closer
/// match ([`copy_repeating_period`]). Without the room, the exact copy.
#[expect(
    clippy::inline_always,
    reason = "the fast path's loop calls it once per sequence otherwise"
)]
#[inline(always)]
pub(crate) fn copy_at_offset(output: &mut impl BlockOutput, offset: usize, length: usize) {
    let match_start = output.len() - offset;
    let spare_bytes = output.capacity() - output.len();
    if offset >= WIDE_COPY_BYTES && spare_bytes >= length.next_multiple_of(WIDE_COPY_BYTES) {
        copy_in_chunks::<WIDE_COPY_BYTES>(output, match_start, length);
        return;
    }
    if offset >= NARROW_COPY_BYTES && spare_bytes >= length.next_multiple_of(NARROW_COPY_BYTES) {
        copy_in_chunks::<NARROW_COPY_BYTES>(output, match_start, length);
        return;
    }
    if offset < NARROW_COPY_BYTES && spare_bytes >= length + NARROW_COPY_BYTES {
        copy_repeating_period(output, offset, length);
        return;
    }
    copy_overlapping_from_output(output, match_start, length);
}

/// Appends `length` bytes from `match_start` in chunks of `CHUNK` bytes, then cuts the
/// excess. The caller checked that the match is at least `CHUNK` bytes back and that the
/// spare capacity holds the length rounded up to `CHUNK`.
#[expect(
    clippy::inline_always,
    reason = "part of the match copy inlined into the fast path's loop"
)]
#[inline(always)]
fn copy_in_chunks<const CHUNK: usize>(
    output: &mut impl BlockOutput,
    match_start: usize,
    length: usize,
) {
    let final_length = output.len() + length;
    let mut source_start = match_start;
    while output.len() < final_length {
        // Each chunk read into a fixed-size array, then appended: two vector loads and two
        // stores. `extend_from_within(start..start + CHUNK)` compiled to a call to `memmove`
        // with a computed length for every chunk, the range's overflow rule hiding the
        // constant; a sampling profile put 18 % of the decoder's time in that call.
        let chunk = output
            .as_slice()
            .get(source_start..)
            .and_then(<[u8]>::first_chunk::<CHUNK>)
            .copied();
        let Some(chunk) = chunk else {
            // Not reached: the match is at least `CHUNK` bytes back, so each chunk is
            // already written. Kept exact rather than short if that ever broke.
            let remaining = final_length.saturating_sub(output.len());
            copy_overlapping_from_output(output, source_start, remaining);
            break;
        };
        output.extend_from_slice(&chunk);
        source_start += CHUNK;
    }
    output.truncate(final_length);
}

/// A match closer than 16 bytes repeats the `offset` bytes before it: 16-byte chunks of the
/// repeated period are appended, and the output moves on by the largest whole number of periods in
/// 16 bytes, so that the next chunk starts the period again. The caller checked that the spare
/// capacity holds the length plus 16 bytes.
fn copy_repeating_period(output: &mut impl BlockOutput, offset: usize, length: usize) {
    let period_start = output.len() - offset;
    let period = output.as_slice().get(period_start..).unwrap_or_default();
    let mut first_bytes = [0_u8; NARROW_COPY_BYTES];
    for (first_byte, byte) in first_bytes.iter_mut().zip(period) {
        *first_byte = *byte;
    }
    let (chunk, stride) = repeating_pattern(first_bytes, offset);
    let final_length = output.len() + length;
    while output.len() < final_length {
        let chunk_start = output.len();
        output.extend_from_slice(&chunk);
        output.truncate(chunk_start + stride);
    }
    output.truncate(final_length);
}

/// What repeats a period of 1 to 15 bytes over 16.
#[derive(Debug, Clone, Copy)]
struct PeriodSpread {
    /// Keeps the period's bytes.
    mask: u128,
    /// A one at the start of each repetition: a product by it adds up shifted copies of the period
    /// that do not overlap, which is the period repeated.
    repetitions: u128,
    /// The largest whole number of periods in 16 bytes.
    stride: usize,
}

const NO_PERIOD: PeriodSpread = PeriodSpread {
    mask: 0,
    repetitions: 0,
    stride: NARROW_COPY_BYTES,
};
const PERIOD_SPREADS: [PeriodSpread; NARROW_COPY_BYTES] = period_spreads();

/// The spread of each period; that of 0, which is none, gives zeros.
#[expect(
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    reason = "evaluated at compile time, where an index out of bounds fails the build; the periods are below 16"
)]
const fn period_spreads() -> [PeriodSpread; NARROW_COPY_BYTES] {
    let mut spreads = [NO_PERIOD; NARROW_COPY_BYTES];
    let mut period = 1;
    while period < NARROW_COPY_BYTES {
        let period_bits = u8::BITS * period as u32;
        let mut repetitions = 0;
        let mut repetition_start = 0;
        while repetition_start < u128::BITS {
            repetitions |= 1 << repetition_start;
            repetition_start += period_bits;
        }
        spreads[period] = PeriodSpread {
            mask: (1 << period_bits) - 1,
            repetitions,
            stride: NARROW_COPY_BYTES - NARROW_COPY_BYTES % period,
        };
        period += 1;
    }
    spreads
}

/// The first `period` bytes of `first_bytes`, 1 to 15, repeated over 16 bytes, and the stride after
/// which the next chunk starts the period again: the largest whole number of periods in 16 bytes.
///
/// One product, whatever the period: the loop over the period's bytes it replaces took a branch
/// that followed the data.
#[expect(
    clippy::inline_always,
    reason = "part of the area loop, which must stay free of calls"
)]
#[inline(always)]
pub(crate) fn repeating_pattern(
    first_bytes: [u8; NARROW_COPY_BYTES],
    period: usize,
) -> ([u8; NARROW_COPY_BYTES], usize) {
    let spread = PERIOD_SPREADS
        .get(period % NARROW_COPY_BYTES)
        .copied()
        .unwrap_or(NO_PERIOD);
    let one_period = u128::from_le_bytes(first_bytes) & spread.mask;
    let repeated = one_period.wrapping_mul(spread.repetitions);
    (repeated.to_le_bytes(), spread.stride)
}

/// The exact copy: the run doubles at each step while the match overlaps its output.
fn copy_overlapping_from_output(output: &mut impl BlockOutput, match_start: usize, length: usize) {
    let mut remaining = length;
    while remaining > 0 {
        let available = output.len() - match_start;
        let chunk = remaining.min(available);
        // `copy_match` refuses offset 0, so `available` is never zero; the test keeps the
        // loop finite even if that invariant were broken.
        if chunk == 0 {
            return;
        }
        output.extend_from_within(match_start..match_start + chunk);
        remaining -= chunk;
    }
}

/// The first literal copy of 64 bytes against the byte-by-byte append it replaces.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod first_literal_copy_tests {
    use super::{FIRST_LITERAL_COPY_BYTES, append_literals};

    /// Literals followed by `slack` readable bytes that must never reach the output.
    fn literals_with_slack(count: usize, slack: usize) -> Vec<u8> {
        let mut bytes: Vec<u8> = (0..count)
            .map(|index| u8::try_from(index % 251).unwrap())
            .collect();
        bytes.extend(std::iter::repeat_n(0xEE, slack));
        bytes
    }

    #[test]
    fn passing_every_run_length_appends_exactly_its_literals() {
        for count in 0..=200 {
            let source = literals_with_slack(count, FIRST_LITERAL_COPY_BYTES);
            let mut output = Vec::with_capacity(512);
            output.extend_from_slice(b"before");
            let rest = append_literals(&mut output, &source, count);
            assert_eq!(&output[6..], &source[..count], "{count} literals");
            assert_eq!(rest.len(), FIRST_LITERAL_COPY_BYTES, "{count} literals");
        }
    }

    #[test]
    fn breaking_an_output_without_room_for_the_first_copy_is_never_reallocated() {
        for count in [0, 1, 40, 63, 64, 65, 100] {
            let source = literals_with_slack(count, FIRST_LITERAL_COPY_BYTES);
            let mut output = Vec::with_capacity(count);
            let capacity_before = output.capacity();
            append_literals(&mut output, &source, count);
            assert_eq!(output, &source[..count], "{count} literals");
            assert_eq!(output.capacity(), capacity_before, "{count} literals");
        }
    }

    #[test]
    fn neutral_literals_without_enough_slack_take_the_exact_copy_with_the_same_bytes() {
        for count in [10, 42, 64, 90] {
            let short_slack = literals_with_slack(count, 3);
            let long_slack = literals_with_slack(count, FIRST_LITERAL_COPY_BYTES);
            let mut from_short = Vec::with_capacity(512);
            let mut from_long = Vec::with_capacity(512);
            append_literals(&mut from_short, &short_slack, count);
            append_literals(&mut from_long, &long_slack, count);
            assert_eq!(from_short, from_long, "{count} literals");
        }
    }

    #[test]
    fn inverse_consecutive_runs_give_back_the_literals_in_order() {
        let source = literals_with_slack(3_000, FIRST_LITERAL_COPY_BYTES);
        let mut output = Vec::with_capacity(4_096);
        let mut rest = source.as_slice();
        let mut taken = 0;
        for count in (0..40).map(|run| (run * 13) % 70) {
            rest = append_literals(&mut output, rest, count);
            taken += count;
        }
        assert_eq!(output, &source[..taken]);
    }

    #[test]
    fn derived_the_output_grows_by_the_run_whatever_its_spare_capacity() {
        for spare in [0, 1, 31, 32, 63, 64, 65, 128] {
            for count in [0, 1, 32, 42, 64, 65, 96] {
                let source = literals_with_slack(count, FIRST_LITERAL_COPY_BYTES);
                let mut output = Vec::with_capacity(10 + count + spare);
                output.extend_from_slice(&[7; 10]);
                append_literals(&mut output, &source, count);
                assert_eq!(output.len(), 10 + count, "spare {spare}, {count} literals");
                assert_eq!(
                    &output[10..],
                    &source[..count],
                    "spare {spare}, {count} literals"
                );
            }
        }
    }
}

/// Match chunks read into fixed-size arrays against the byte-by-byte copy, the exact fallback
/// included.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod fixed_chunk_copy_tests {
    use super::{NARROW_COPY_BYTES, WIDE_COPY_BYTES, copy_at_offset, copy_in_chunks};

    /// `length` bytes copied from `offset` back, one byte at a time.
    fn byte_by_byte(mut output: Vec<u8>, offset: usize, length: usize) -> Vec<u8> {
        for _ in 0..length {
            output.push(output[output.len() - offset]);
        }
        output
    }

    fn history(length: usize) -> Vec<u8> {
        (0..length)
            .map(|index| u8::try_from(index * 7 % 253).unwrap())
            .collect()
    }

    #[test]
    fn passing_every_wide_match_copies_as_byte_by_byte() {
        for offset in WIDE_COPY_BYTES..=200 {
            for length in [3, 23, 31, 32, 33, 64, 65, 150, 300] {
                let mut output = Vec::with_capacity(600 + length + 64);
                output.extend_from_slice(&history(600));
                let expected = byte_by_byte(output.clone(), offset, length);
                copy_at_offset(&mut output, offset, length);
                assert!(output == expected, "offset {offset}, length {length}");
            }
        }
    }

    #[test]
    fn breaking_a_chunk_that_is_not_yet_written_falls_back_to_the_exact_copy() {
        // Five bytes back with 32-byte chunks: the first chunk is not readable, so the
        // fallback copies exactly, never short.
        let mut output = Vec::with_capacity(200);
        output.extend_from_slice(&history(40));
        let expected = byte_by_byte(output.clone(), 5, 70);
        let match_start = output.len() - 5;
        copy_in_chunks::<WIDE_COPY_BYTES>(&mut output, match_start, 70);
        assert!(output == expected);
    }

    #[test]
    fn neutral_matches_16_to_31_bytes_back_copy_as_byte_by_byte() {
        for offset in NARROW_COPY_BYTES..WIDE_COPY_BYTES {
            for length in [3, 16, 17, 40, 100] {
                let mut output = Vec::with_capacity(100 + length + 32);
                output.extend_from_slice(&history(100));
                let expected = byte_by_byte(output.clone(), offset, length);
                copy_at_offset(&mut output, offset, length);
                assert!(output == expected, "offset {offset}, length {length}");
            }
        }
    }

    #[test]
    fn inverse_a_match_over_a_run_gives_the_run_back() {
        let run: Vec<u8> = (0..90_u8).collect();
        let mut output = Vec::with_capacity(400);
        output.extend_from_slice(&run);
        copy_at_offset(&mut output, run.len(), run.len());
        assert_eq!(&output[run.len()..], run.as_slice());
    }

    #[test]
    fn derived_an_exactly_reserved_output_is_never_reallocated_by_a_match() {
        for offset in [32, 33, 64, 100] {
            for length in [3, 32, 70] {
                let mut output = Vec::with_capacity(200 + length);
                output.extend_from_slice(&history(200));
                let capacity_before = output.capacity();
                let expected = byte_by_byte(output.clone(), offset, length);
                copy_at_offset(&mut output, offset, length);
                assert!(output == expected, "offset {offset}, length {length}");
                assert_eq!(
                    output.capacity(),
                    capacity_before,
                    "offset {offset}, length {length}"
                );
            }
        }
    }
}

/// A period repeated by one product against its definition, byte after byte.
#[cfg(test)]
#[allow(
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod repeating_pattern_tests {
    use super::{NARROW_COPY_BYTES, repeating_pattern};

    /// The largest bytes everywhere: a product whose terms met would carry from one to the next.
    const LARGEST_BYTES: [u8; NARROW_COPY_BYTES] = [0xFF; NARROW_COPY_BYTES];
    const DISTINCT_BYTES: [u8; NARROW_COPY_BYTES] = [
        1, 250, 3, 252, 5, 254, 7, 128, 9, 200, 11, 202, 13, 204, 15, 206,
    ];

    #[test]
    fn passing_every_period_is_repeated_from_its_first_byte() {
        for first_bytes in [LARGEST_BYTES, DISTINCT_BYTES] {
            for period in 1..NARROW_COPY_BYTES {
                let (chunk, _) = repeating_pattern(first_bytes, period);
                for (index, byte) in chunk.iter().enumerate() {
                    assert_eq!(*byte, first_bytes[index % period], "period {period}");
                }
            }
        }
    }

    #[test]
    fn breaking_no_period_gives_zeros_and_a_stride_that_ends_any_loop() {
        assert_eq!(repeating_pattern(DISTINCT_BYTES, 0), ([0; 16], 16));
    }

    #[test]
    fn neutral_the_bytes_past_the_period_change_nothing() {
        for period in 1..NARROW_COPY_BYTES {
            let mut other_bytes = LARGEST_BYTES;
            other_bytes[..period].copy_from_slice(&DISTINCT_BYTES[..period]);
            assert_eq!(
                repeating_pattern(DISTINCT_BYTES, period),
                repeating_pattern(other_bytes, period)
            );
        }
    }

    #[test]
    fn inverse_the_chunk_starts_with_the_period_it_repeats() {
        for period in 1..NARROW_COPY_BYTES {
            let (chunk, _) = repeating_pattern(DISTINCT_BYTES, period);
            assert_eq!(chunk[..period], DISTINCT_BYTES[..period]);
            assert_eq!(repeating_pattern(chunk, period).0, chunk);
        }
    }

    #[test]
    fn derived_the_stride_is_the_most_whole_periods_a_chunk_holds() {
        for period in 1..NARROW_COPY_BYTES {
            let (_, stride) = repeating_pattern(DISTINCT_BYTES, period);
            assert_eq!(stride % period, 0);
            assert!(stride <= NARROW_COPY_BYTES);
            assert!(stride + period > NARROW_COPY_BYTES);
        }
    }
}
