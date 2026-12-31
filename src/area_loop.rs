// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The loop that decodes and executes almost every sequence of a block, over an area of the output
//! (`output_area`).
//!
//! What it does not do stops it, with everything before executed: a sequence that takes more bits
//! than one load gives, one that needs more room, one that a check refuses. The caller
//! (`fused_sequences`) executes or refuses that sequence, and the loop goes on after it.
//!
//! Two things set its shape. Each sequence depends on the one before through the three states, so
//! nothing goes on that chain that could go beside it (`step_words`). And it carries as few values as
//! it can from one sequence to the next, each of the three things it moves through, the bits, the
//! literals and the output, being one position: with a slice or two per thing, it had more values
//! than the processor has registers, and the chain went through the stack.

use core::hint::black_box;

use crate::bits::{BITS_AVAILABLE_AFTER_REFILL, load_unread_bits, on_32_bits};
use crate::execute::{OlderBytes, OlderSegment};
use crate::output_area::{
    AREA_SLACK_BYTES, copy_any_match, copy_older_part, copy_short_run, write_literals,
};
use crate::sequences::{RawSequence, SequenceDecoding, States, resolve_offset_without_branches};
#[cfg(all(target_arch = "x86_64", feature = "std"))]
use crate::vector_sequences::{GROUP, GroupLoop, MatchChunks};

/// The bits one load always gives.
const LOADED_BITS: usize = BITS_AVAILABLE_AFTER_REFILL as usize;
/// Zero bytes put before a stream's first ones, so that a load ending at the first bit has its
/// eight bytes.
const PADDING_BYTES: usize = 8;
const PADDING_BITS: usize = 8 * PADDING_BYTES;
/// The first bytes of the stream the loop reads behind that padding: as many as it leaves unread
/// when it stops for want of a whole load, and enough for the whole stream of a short message.
const FIRST_BYTES: usize = 56;

/// Sequences read before the first of them is executed, for matches far back.
const READ_AHEAD: usize = 32;

/// A block of fewer sequences does not pay for joining its tables: measured with four, eight and sixteen
/// groups, on messages of 300 to 16,000 bytes.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
const FEWEST_SEQUENCES_FOR_GROUPS: usize = 4 * GROUP;
/// A block whose groups are refused one after the other is not one for them.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
const MOST_GROUPS_REFUSED_IN_A_ROW: usize = 4;

/// A sequence with its offset resolved, as byte counts.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ResolvedSequence {
    pub(crate) literal_count: usize,
    pub(crate) match_length: usize,
    /// 0 for the exact path's `ZeroOffset` refusal, which the execution refuses.
    pub(crate) offset_bytes: usize,
}

impl ResolvedSequence {
    #[expect(clippy::inline_always, reason = "part of the area loop")]
    #[inline(always)]
    pub(crate) fn resolve(raw: &RawSequence, offsets: &mut [u32; 3]) -> ResolvedSequence {
        let offset =
            resolve_offset_without_branches(raw.offset_value, raw.literals_length, offsets);
        ResolvedSequence {
            literal_count: usize::try_from(raw.literals_length).unwrap_or(usize::MAX),
            match_length: usize::try_from(raw.match_length).unwrap_or(usize::MAX),
            offset_bytes: usize::try_from(offset).unwrap_or(usize::MAX),
        }
    }
}

/// What the loop reads and never changes.
#[derive(Clone, Copy)]
pub(crate) struct AreaLoop<'input, Older> {
    pub(crate) decoding: &'input SequenceDecoding,
    /// The sequences' bitstream, from its first byte.
    pub(crate) bitstream: &'input [u8],
    /// The literals not yet written, and the bytes that wide copies may read past the last.
    pub(crate) literals: &'input [u8],
    pub(crate) window_bytes: usize,
    /// The part of the window apart from the area, just before it.
    pub(crate) older_segment: Older,
}

/// Where the loop stands: after its last executed sequence, but for the bits, the states and the
/// repeat offsets, which are past the sequence it stopped at ([`LoopStop::Stopped`]).
#[derive(Debug, Clone, Copy)]
pub(crate) struct LoopPlace {
    pub(crate) states: States,
    pub(crate) offsets: [u32; 3],
    pub(crate) remaining_sequences: usize,
    /// Bits of the stream not read yet.
    pub(crate) unread_bit_count: usize,
    /// Where the next literal is. On 32 bits, as the next: a sum with the lengths of a sequence
    /// then needs no overflow check.
    pub(crate) literal_position: u32,
    /// Where the output goes on, in the area.
    pub(crate) position: u32,
}

/// Why the loop stopped.
#[derive(Debug, Clone, Copy)]
pub(crate) enum LoopStop {
    /// Every sequence but the last is executed.
    BeforeLastSequence,
    /// One load does not give the next sequence, which is not read: it takes more bits, or the
    /// stream has no whole load below it.
    BeforeLongRead,
    /// A sequence read but not executed: no room, literals without their slack, or a refusal.
    Stopped(ResolvedSequence),
    /// The sequences read bits before the stream's first one: the block is to be refused.
    PastFirstBit,
}

impl<'older, Older: OlderBytes<'older>> AreaLoop<'_, Older> {
    /// Executes sequences from `place` on in `area`, until the one before the last or the first it
    /// stops at.
    pub(crate) fn execute(&self, place: &mut LoopPlace, area: &mut [u8]) -> LoopStop {
        if place.unread_bit_count <= 8 * FIRST_BYTES {
            return self.execute_first_bits(place, area);
        }
        #[cfg(all(target_arch = "x86_64", feature = "std"))]
        if let Some(stop) = self.execute_groups(place, area) {
            return self.go_on_near_first_bit(stop, place, area);
        }
        let stop = self.execute_whole_loads(place, area);
        self.go_on_near_first_bit(stop, place, area)
    }

    /// Why the loop stopped at `place`, or stops further on if that was for want of a whole load.
    #[inline]
    fn go_on_near_first_bit(
        &self,
        stop: LoopStop,
        place: &mut LoopPlace,
        area: &mut [u8],
    ) -> LoopStop {
        let is_near_first_bit = place.unread_bit_count < PADDING_BITS + LOADED_BITS;
        if matches!(stop, LoopStop::BeforeLongRead) && is_near_first_bit {
            return self.execute_first_bits(place, area);
        }
        stop
    }

    /// Executes sequences by groups where the processor has the instructions for it
    /// ([`crate::vector_sequences`]), and one by one those of a group that is refused. `None` where the
    /// rest is for the usual loop, or why that loop stopped at one of these.
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    fn execute_groups(&self, place: &mut LoopPlace, area: &mut [u8]) -> Option<LoopStop> {
        if place.remaining_sequences < FEWEST_SEQUENCES_FOR_GROUPS {
            return None;
        }
        let vectors = crate::processor::vectors()?;
        let tables = self.decoding.rows_by_symbol();
        let [_, match_lengths, _] = tables;
        let input = GroupLoop {
            tables: &(vectors.join_tables)(tables),
            bitstream: self.bitstream,
            literals: self.literals,
            window_bytes: self.window_bytes,
            match_chunks: MatchChunks::for_table(match_lengths),
        };
        let mut groups_refused_in_a_row = 0;
        while groups_refused_in_a_row < MOST_GROUPS_REFUSED_IN_A_ROW {
            let sequences_before = place.remaining_sequences;
            (vectors.execute_groups)(&input, place, area);
            let has_moved = place.remaining_sequences < sequences_before;
            groups_refused_in_a_row = if has_moved {
                1
            } else {
                groups_refused_in_a_row + 1
            };
            // The usual loop leaves the last sequence it is given: one more than the group.
            let sequences_after = place.remaining_sequences.checked_sub(GROUP + 1)?;
            place.remaining_sequences = GROUP + 1;
            let stop = self.execute_whole_loads(place, area);
            place.remaining_sequences += sequences_after;
            if !matches!(stop, LoopStop::BeforeLastSequence) {
                return Some(stop);
            }
        }
        None
    }

    /// [`AreaLoop::execute`] for matches far back: sequences are read [`READ_AHEAD`] at a time, the first
    /// byte of each match is asked for as it is read, and only then are they executed. The bytes that
    /// come from out of the caches then come together, where the loop would wait for each in turn.
    pub(crate) fn execute_reading_ahead(&self, place: &mut LoopPlace, area: &mut [u8]) -> LoopStop {
        while self.execute_batch(place, area).is_some() {}
        // What stops a batch is met again, one sequence at a time.
        self.execute(place, area)
    }

    /// Reads [`READ_AHEAD`] sequences from `place` on, then executes them; `None`, with `place` where it
    /// was, if they are not all of those the loop executes. The area is then left as if none was: what
    /// was written after the place is written again.
    #[inline(never)]
    fn execute_batch(&self, place: &mut LoopPlace, area: &mut [u8]) -> Option<()> {
        let input = *self;
        let tables = input.decoding.step_tables();
        let mut batch = [ResolvedSequence::default(); READ_AHEAD];
        let mut states = place.states.within_tables();
        let mut offsets = place.offsets;
        let remaining_sequences = place.remaining_sequences.checked_sub(READ_AHEAD)?;
        if remaining_sequences == 0 {
            return None;
        }
        let mut bits_below = place.unread_bit_count.checked_sub(LOADED_BITS)?;
        let mut unread_bits = load_unread_bits(input.bitstream, bits_below)?;
        let mut read_position = usize::try_from(place.position).ok()?;
        let mut sources = [0_usize; READ_AHEAD];
        for (sequence, source) in batch.iter_mut().zip(&mut sources) {
            let rows = tables.rows_of(states);
            let sum = rows.sum();
            let bit_count = sum.bit_count();
            if bit_count > LOADED_BITS {
                return None;
            }
            bits_below = bits_below.checked_sub(bit_count)?;
            let (raw, next_states) = rows.read(sum, unread_bits);
            unread_bits = load_unread_bits(input.bitstream, bits_below)?;
            states = next_states;
            *sequence = ResolvedSequence::resolve(&raw, &mut offsets);
            let match_start = read_position.wrapping_add(sequence.literal_count);
            *source = match_start.wrapping_sub(sequence.offset_bytes);
            read_position = match_start.wrapping_add(sequence.match_length);
        }
        // Stable Rust has no safe prefetch: a byte that is read, and used, is the stand-in. The processor
        // goes on past those it waits for, as far as it has room for instructions: in a loop of their own,
        // all are asked for at once.
        let mut touched = 0;
        for source in sources {
            touched |= area.get(source).copied().unwrap_or(0);
        }
        black_box(touched);
        let mut literal_position = place.literal_position;
        let mut position = place.position;
        for sequence in batch {
            input.write_sequence(area, literal_position, position, sequence)?;
            // Below the lengths of the literals and of the area, as in the loop.
            let literal_count = on_32_bits(sequence.literal_count);
            literal_position = literal_position.wrapping_add(literal_count);
            position = position
                .wrapping_add(literal_count)
                .wrapping_add(on_32_bits(sequence.match_length));
        }
        *place = LoopPlace {
            states,
            offsets,
            remaining_sequences,
            unread_bit_count: bits_below + LOADED_BITS,
            literal_position,
            position,
        };
        Some(())
    }

    /// [`AreaLoop::execute`] on the first bytes of the stream, which are read last, copied behind
    /// zeros: the bits before the first one read as zeros, as they do for every reader.
    fn execute_first_bits(&self, place: &mut LoopPlace, area: &mut [u8]) -> LoopStop {
        let mut padded = [0_u8; PADDING_BYTES + FIRST_BYTES];
        let (_, first_bytes) = padded.split_at_mut(PADDING_BYTES);
        let copied_bytes = self.bitstream.len().min(FIRST_BYTES);
        copy_short_run(first_bytes, self.bitstream, copied_bytes);
        let near_first_bit = AreaLoop {
            bitstream: &padded,
            ..*self
        };
        let mut padded_place = *place;
        padded_place.unread_bit_count += PADDING_BITS;
        let stop = near_first_bit.execute_whole_loads(&mut padded_place, area);
        let Some(unread_bit_count) = padded_place.unread_bit_count.checked_sub(PADDING_BITS) else {
            return LoopStop::PastFirstBit;
        };
        *place = LoopPlace {
            unread_bit_count,
            ..padded_place
        };
        stop
    }

    /// Executes the last sequence of a block, `place` just before it, and moves `place` past it. `None`, with
    /// `place` as it was, if it is not the last, if it does not take exactly the bits left, or if the loop
    /// would not execute it.
    pub(crate) fn execute_last(&self, place: &mut LoopPlace, area: &mut [u8]) -> Option<()> {
        let first_word = u64::from_le_bytes(*self.bitstream.first_chunk::<8>()?);
        let bits_past_place = 64_usize.checked_sub(place.unread_bit_count)?;
        let unread_bits = first_word.checked_shl(on_32_bits(bits_past_place))?;
        let rows = self
            .decoding
            .step_tables()
            .rows_of(place.states.within_tables());
        let rows = rows.of_the_last();
        let sum = rows.sum();
        if place.remaining_sequences != 1 || sum.bit_count() != place.unread_bit_count {
            return None;
        }
        let (raw, _) = rows.read(sum, unread_bits);
        let mut offsets = place.offsets;
        let sequence = ResolvedSequence::resolve(&raw, &mut offsets);
        self.write_sequence(area, place.literal_position, place.position, sequence)?;
        *place = LoopPlace {
            states: place.states,
            offsets,
            remaining_sequences: 0,
            unread_bit_count: 0,
            literal_position: place.literal_position + raw.literals_length,
            position: place.position + raw.literals_length + raw.match_length,
        };
        Some(())
    }

    /// The loop itself.
    ///
    /// A function of its own, never inlined: the compiler then shares the registers out over the
    /// loop alone.
    #[inline(never)]
    fn execute_whole_loads(&self, place: &mut LoopPlace, area: &mut [u8]) -> LoopStop {
        let input = *self;
        let tables = input.decoding.step_tables();
        let mut states = place.states.within_tables();
        let mut offsets = place.offsets;
        let mut remaining_sequences = place.remaining_sequences;
        let mut literal_position = place.literal_position;
        let mut position = place.position;
        let Some(mut bits_below) = place.unread_bit_count.checked_sub(LOADED_BITS) else {
            return LoopStop::BeforeLongRead;
        };
        let Some(mut unread_bits) = load_unread_bits(input.bitstream, bits_below) else {
            return LoopStop::BeforeLongRead;
        };
        let stop = loop {
            if remaining_sequences <= 1 {
                break LoopStop::BeforeLastSequence;
            }
            let rows = tables.rows_of(states);
            let sum = rows.sum();
            let bit_count = sum.bit_count();
            if bit_count > LOADED_BITS {
                break LoopStop::BeforeLongRead;
            }
            let Some(next_bits_below) = bits_below.checked_sub(bit_count) else {
                break LoopStop::BeforeLongRead;
            };
            let Some(next_unread_bits) = load_unread_bits(input.bitstream, next_bits_below) else {
                break LoopStop::BeforeLongRead;
            };
            let (raw, next_states) = rows.read(sum, unread_bits);
            states = next_states;
            bits_below = next_bits_below;
            unread_bits = next_unread_bits;
            remaining_sequences -= 1;
            let sequence = ResolvedSequence::resolve(&raw, &mut offsets);
            let written = input.write_sequence(area, literal_position, position, sequence);
            if written.is_none() {
                break LoopStop::Stopped(sequence);
            }
            // Below the lengths of the literals and of the area, which the writes checked, plus one
            // sequence: no sum reaches 32 bits.
            literal_position = literal_position.wrapping_add(raw.literals_length);
            let match_start = position.wrapping_add(raw.literals_length);
            position = match_start.wrapping_add(raw.match_length);
        };
        *place = LoopPlace {
            states,
            offsets,
            remaining_sequences,
            unread_bit_count: bits_below + LOADED_BITS,
            literal_position,
            position,
        };
        stop
    }

    /// Writes a sequence's literals and its match at `position` in the area. `None` for a sequence
    /// the loop does not execute, with the bytes from `position` on left unspecified: not enough
    /// literals or room, an offset of zero, past the window or before its first byte.
    #[expect(
        clippy::inline_always,
        reason = "part of the area loop, which must stay free of calls"
    )]
    #[inline(always)]
    pub(crate) fn write_sequence(
        self,
        area: &mut [u8],
        literal_position: u32,
        position: u32,
        sequence: ResolvedSequence,
    ) -> Option<()> {
        let ResolvedSequence {
            literal_count,
            match_length,
            offset_bytes,
        } = sequence;
        let literal_position = usize::try_from(literal_position).unwrap_or(usize::MAX);
        let position = usize::try_from(position).unwrap_or(usize::MAX);
        let match_start = position + literal_count;
        let end = match_start + match_length;
        // An offset of zero wraps to the largest value and is refused with those past the window.
        let is_offset_refused = offset_bytes.wrapping_sub(1) >= self.window_bytes;
        if end + AREA_SLACK_BYTES > area.len() || is_offset_refused {
            return None;
        }
        let distance_into_older = offset_bytes.saturating_sub(match_start);
        let older_segment = self.older_segment.segment();
        if distance_into_older > older_segment.len() {
            return None;
        }
        let literals = self.literals.get(literal_position..)?;
        write_literals(area, position, literals, literal_count)?;
        if distance_into_older == 0 {
            return copy_any_match(area, match_start, offset_bytes, match_length);
        }
        copy_match_from_older(area, match_start, sequence, older_segment)
    }
}

/// Writes a match that starts in the older segment of the window: the segment's part, then the part
/// that goes on at the area's start.
#[expect(
    clippy::inline_always,
    reason = "part of the streaming reader's loop, which must stay free of calls"
)]
#[inline(always)]
fn copy_match_from_older(
    area: &mut [u8],
    match_start: usize,
    sequence: ResolvedSequence,
    older_segment: OlderSegment<'_>,
) -> Option<()> {
    let distance_into_older = sequence.offset_bytes.checked_sub(match_start)?;
    let older_part_start = older_segment.len().checked_sub(distance_into_older)?;
    let older_part_bytes = sequence.match_length.min(distance_into_older);
    copy_older_part(
        area,
        match_start,
        older_segment.bytes,
        older_part_start,
        older_part_bytes,
    )?;
    let area_part_bytes = sequence.match_length - older_part_bytes;
    if area_part_bytes == 0 {
        return Some(());
    }
    // The older part ends at the offset itself: the rest starts at the area's start.
    let area_part_start = match_start + older_part_bytes;
    copy_any_match(
        area,
        area_part_start,
        sequence.offset_bytes,
        area_part_bytes,
    )
}

/// The loop against the byte-by-byte definition of a sequence (RFC 8878, 3.1.1.4: its literals, then
/// each byte of its match copied from `offset` bytes back), and each reason it stops.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "a failure is the test failure, with its location"
)]
mod tests {
    use super::{AreaLoop, LoopPlace, LoopStop, ResolvedSequence};
    use crate::bits::SequenceBitReader;
    use crate::execute::{NoOlderSegment, OlderBytes, OlderSegment};
    use crate::output_area::AREA_SLACK_BYTES;
    use crate::sequences::{
        INITIAL_REPEAT_OFFSETS, SequenceDecoding, SequenceTables, read_section_head,
    };
    use crate::sequences_encode::{
        EncodedSequence, SequenceTablesState, SequencesWorkspace, write_sequences_section,
    };

    pub(super) const BLOCK_MAXIMUM_BYTES: usize = 1 << 17;
    pub(super) const WINDOW_BYTES: usize = 1 << 20;
    /// An `Offset_Value` is the offset plus 3 (RFC 8878, 3.1.1.4).
    const NEW_OFFSET_BIAS: u32 = 3;
    /// The sequence every block ends with: the loop leaves the last one.
    const LAST: (u32, u32, u32) = (0, 3, 1);

    /// (literals, match length, offset) of each sequence, then of [`LAST`].
    pub(super) struct Block {
        pub(super) section: Vec<u8>,
        pub(super) literals: Vec<u8>,
        pub(super) sequences: Vec<(u32, u32, u32)>,
    }

    pub(super) fn varied(length: usize, seed: usize) -> Vec<u8> {
        (0..length)
            .map(|index| u8::try_from((index * 31 + index / 7 + seed) % 253).unwrap())
            .collect()
    }

    pub(super) fn block(sequences: &[(u32, u32, u32)]) -> Block {
        let encoded: Vec<EncodedSequence> = sequences
            .iter()
            .chain([&LAST])
            .map(|(literals_length, match_length, offset)| EncodedSequence {
                literals_length: *literals_length,
                match_length: *match_length,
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
        let literal_count: u32 = sequences.iter().map(|sequence| sequence.0).sum();
        let literal_bytes = usize::try_from(literal_count).unwrap() + AREA_SLACK_BYTES;
        Block {
            section,
            literals: varied(literal_bytes, 11),
            sequences: sequences.to_vec(),
        }
    }

    /// What the loop did: why it stopped, where, and the area.
    struct Run {
        stop: LoopStop,
        place: LoopPlace,
        area: Vec<u8>,
    }

    fn run<'older>(
        block: &Block,
        before: &[u8],
        room_bytes: usize,
        window_bytes: usize,
        older_segment: impl OlderBytes<'older>,
    ) -> Run {
        run_by::<false, _>(block, before, room_bytes, window_bytes, older_segment)
    }

    /// As [`run`], in batches read ahead or in order.
    fn run_by<'older, const IS_READ_AHEAD: bool, Older: OlderBytes<'older>>(
        block: &Block,
        before: &[u8],
        room_bytes: usize,
        window_bytes: usize,
        older_segment: Older,
    ) -> Run {
        let mut tables = SequenceTables::default();
        let head = read_section_head(&block.section, BLOCK_MAXIMUM_BYTES, &mut tables).unwrap();
        let decoding = SequenceDecoding::fold(&tables).unwrap();
        let mut reader = SequenceBitReader::new(head.bitstream).unwrap();
        let states = decoding.read_initial_states(&mut reader);
        let mut place = LoopPlace {
            states,
            offsets: INITIAL_REPEAT_OFFSETS,
            remaining_sequences: head.sequence_count,
            unread_bit_count: reader.unread_bit_count().unwrap(),
            literal_position: 0,
            position: u32::try_from(before.len()).unwrap(),
        };
        let mut area = before.to_vec();
        area.resize(before.len() + room_bytes, 0xEE);
        let area_loop = AreaLoop {
            decoding: &decoding,
            bitstream: head.bitstream,
            literals: &block.literals,
            window_bytes,
            older_segment,
        };
        let stop = if IS_READ_AHEAD {
            area_loop.execute_reading_ahead(&mut place, &mut area)
        } else {
            area_loop.execute(&mut place, &mut area)
        };
        Run { stop, place, area }
    }

    /// The first `count` sequences executed a byte at a time after `before`.
    pub(super) fn byte_by_byte(block: &Block, before: &[u8], count: usize) -> Vec<u8> {
        let mut output = before.to_vec();
        let mut literals = block.literals.iter();
        for (literals_length, match_length, offset) in &block.sequences[..count] {
            let run_length = usize::try_from(*literals_length).unwrap();
            output.extend(literals.by_ref().take(run_length));
            for _ in 0..*match_length {
                output.push(output[output.len() - usize::try_from(*offset).unwrap()]);
            }
        }
        output
    }

    fn assert_executed_whole(block: &Block, before: &[u8], run: &Run) {
        let expected = byte_by_byte(block, before, block.sequences.len());
        assert!(matches!(run.stop, LoopStop::BeforeLastSequence));
        assert_eq!(run.place.remaining_sequences, 1);
        let end = usize::try_from(run.place.position).unwrap();
        assert_eq!(end, expected.len());
        assert!(run.area[..end] == expected);
    }

    /// Lengths and distances around every width of a copy.
    #[test]
    fn passing_every_length_and_distance_around_the_copies_widths_is_copied_exactly() {
        let before = varied(200, 3);
        let literal_runs = [0, 1, 15, 16, 17, 63, 64, 65, 95, 96, 97, 130];
        let match_lengths = [3, 7, 8, 15, 16, 17, 31, 32, 33, 47, 48, 49, 80, 81];
        for offset in (1..=34).chain([47, 48, 49, 64, 65, 199]) {
            let mut sequences = Vec::new();
            for literals in literal_runs {
                for match_length in match_lengths {
                    sequences.push((literals, match_length, offset));
                }
            }
            let block = block(&sequences);
            let run = run(&block, &before, 40_000, WINDOW_BYTES, NoOlderSegment);
            assert_executed_whole(&block, &before, &run);
        }
    }

    #[test]
    fn breaking_a_match_past_the_window_or_the_output_stops_the_loop_at_its_sequence() {
        let before = varied(5_000, 3);
        let window = 4_000;
        for (offset, stops) in [(4_000, false), (4_001, true)] {
            let block = block(&[(5, 9, 100), (7, 9, offset), (1, 9, 20)]);
            let run = run(&block, &before, 500, window, NoOlderSegment);
            let executed = if stops { 1 } else { 3 };
            let expected = byte_by_byte(&block, &before, executed);
            assert_eq!(usize::try_from(run.place.position).unwrap(), expected.len());
            assert!(run.area[..expected.len()] == expected);
            assert_eq!(matches!(run.stop, LoopStop::Stopped(_)), stops, "{offset}");
        }
        // The first byte of the output, then the one before it.
        for (offset, stops) in [(17, false), (18, true)] {
            let block = block(&[(7, 9, offset), (1, 9, 20)]);
            let run = run(&block, &before[..10], 500, window, NoOlderSegment);
            assert_eq!(matches!(run.stop, LoopStop::Stopped(_)), stops, "{offset}");
        }
    }

    /// One load gives 57 bits: a sequence with two lengths of 32 KiB and more, and an offset of as
    /// much, takes more once its states are read. It is left unread, and what follows it is read
    /// when the caller goes on.
    #[test]
    fn neutral_a_sequence_longer_than_a_load_is_left_as_if_the_stream_ended_before_it() {
        let before = varied(70_000, 3);
        let mut sequences: Vec<(u32, u32, u32)> = (0..200_u32)
            .map(|index| (index % 40, 3 + index * 7 % 60, 1 + index * index % 9_000))
            .collect();
        sequences.insert(100, (40_000, 40_000, 65_000));
        let block = block(&sequences);
        let run = run(&block, &before, 100_000, WINDOW_BYTES, NoOlderSegment);
        assert!(matches!(run.stop, LoopStop::BeforeLongRead));
        assert_eq!(run.place.remaining_sequences, sequences.len() + 1 - 100);
        let expected = byte_by_byte(&block, &before, 100);
        assert_eq!(usize::try_from(run.place.position).unwrap(), expected.len());
        assert!(run.area[..expected.len()] == expected);
    }

    #[test]
    fn inverse_a_loop_stopped_for_want_of_room_goes_on_from_its_place() {
        let before = varied(300, 3);
        let sequences: Vec<(u32, u32, u32)> = (0..60_u32)
            .map(|index| (index % 23, 3 + index % 50, 1 + index * 5 % 290))
            .collect();
        let block = block(&sequences);
        let whole = byte_by_byte(&block, &before, sequences.len());
        for room_bytes in (AREA_SLACK_BYTES..whole.len() - before.len()).step_by(37) {
            let run = run(&block, &before, room_bytes, WINDOW_BYTES, NoOlderSegment);
            let LoopStop::Stopped(ResolvedSequence {
                literal_count,
                match_length,
                offset_bytes,
            }) = run.stop
            else {
                panic!("{room_bytes} bytes of room stopped nothing");
            };
            let executed = sequences.len() - run.place.remaining_sequences;
            let stopped_at = sequences[executed];
            assert_eq!(u32::try_from(literal_count).unwrap(), stopped_at.0);
            assert_eq!(u32::try_from(match_length).unwrap(), stopped_at.1);
            assert_eq!(u32::try_from(offset_bytes).unwrap(), stopped_at.2);
            let expected = byte_by_byte(&block, &before, executed);
            assert_eq!(usize::try_from(run.place.position).unwrap(), expected.len());
            assert!(run.area[..expected.len()] == expected);
            // It stopped where the sequence and its slack no longer fit, not before.
            let end = expected.len() + literal_count + match_length;
            assert!(end + AREA_SLACK_BYTES > before.len() + room_bytes);
        }
    }

    /// The window in two pieces, as the streaming reader's ring holds it, against the same bytes in
    /// one piece.
    #[test]
    fn derived_an_older_segment_gives_the_bytes_one_buffer_would_give() {
        let older = varied(900, 5);
        let newer = varied(40, 9);
        let in_one_piece: Vec<u8> = older.iter().chain(&newer).copied().collect();
        let mut sequences = Vec::new();
        for distance in [41, 42, 60, 100, 500, 900, 940] {
            for match_length in [3, 16, 31, 32, 33, 64, 200] {
                sequences.push((2, match_length, distance));
            }
        }
        for sequence in sequences {
            let block = block(&[sequence, (1, 5, 3)]);
            let segment = OlderSegment { bytes: &older };
            let split = run(&block, &newer, 500, WINDOW_BYTES, segment);
            assert!(matches!(split.stop, LoopStop::BeforeLastSequence));
            let expected = byte_by_byte(&block, &in_one_piece, 2);
            let end = usize::try_from(split.place.position).unwrap();
            assert!(split.area[..end] == expected[older.len()..], "{sequence:?}");
        }
    }

    /// The bits below the first one read as zeros: a count of sequences too large goes on over them,
    /// and the loop never takes that stream for a whole one.
    #[test]
    fn breaking_a_stream_that_ends_before_its_sequences_is_never_taken_for_a_whole_one() {
        let before = varied(100, 2);
        let mut stops_past_first_bit = 0;
        for sequence_count in 5..90 {
            // The lengths are those of the last sequence: their tables have one state and take no
            // bit, so that a sequence can end a few bits below the first one. A longer one stops
            // the loop before.
            let sequences: Vec<(u32, u32, u32)> = (0..sequence_count)
                .map(|index| (0, 3, 1 + index * index % 90))
                .collect();
            let mut block = block(&sequences);
            block.literals = varied(3_000, 1);
            let whole = run(&block, &before, 9_000, WINDOW_BYTES, NoOlderSegment);
            assert!(matches!(whole.stop, LoopStop::BeforeLastSequence));
            // The count is the section's first byte.
            block.section[0] += 30;
            let cut_short = run(&block, &before, 9_000, WINDOW_BYTES, NoOlderSegment);
            match cut_short.stop {
                LoopStop::PastFirstBit => stops_past_first_bit += 1,
                LoopStop::BeforeLongRead | LoopStop::Stopped(_) => {}
                LoopStop::BeforeLastSequence => panic!("{sequence_count} sequences, and 30 more"),
            }
        }
        assert!(stops_past_first_bit > 0);
    }

    /// What a run leaves the caller: why it stopped, the sequence it stopped at, where it is, and the
    /// output up to there.
    fn left_by(run: &Run) -> (String, LoopPlaceLeft, &[u8]) {
        let place = &run.place;
        let written = usize::try_from(place.position).unwrap();
        let left = (
            place.offsets,
            place.remaining_sequences,
            place.unread_bit_count,
            place.literal_position,
        );
        (format!("{:?}", run.stop), left, &run.area[..written])
    }

    type LoopPlaceLeft = ([u32; 3], usize, usize, u32);

    fn assert_both_ways_leave_the_same(
        block: &Block,
        before: &[u8],
        room_bytes: usize,
        window_bytes: usize,
    ) {
        let in_order = run(block, before, room_bytes, window_bytes, NoOlderSegment);
        let ahead = run_by::<true, _>(block, before, room_bytes, window_bytes, NoOlderSegment);
        assert_eq!(
            left_by(&ahead),
            left_by(&in_order),
            "{} sequences",
            block.sequences.len()
        );
    }

    /// Lengths of every kind, and offsets near and far, some of them repeated.
    fn mixed_sequences(count: u32) -> Vec<(u32, u32, u32)> {
        (0..count)
            .map(|index| {
                (
                    index * 5 % 41,
                    3 + index * 7 % 90,
                    1 + index * index % 2_900,
                )
            })
            .collect()
    }

    #[test]
    fn passing_sequences_read_ahead_leave_what_the_loop_in_order_does() {
        let before = varied(3_000, 3);
        // Around one, two and three batches, whose last sequence the loop leaves.
        for count in (1..100).chain([1_000]) {
            let block = block(&mixed_sequences(count));
            assert_both_ways_leave_the_same(&block, &before, 90_000, WINDOW_BYTES);
        }
        // A stream of more sequences than its count says: the last one counted is left too.
        let mut block = block(&mixed_sequences(100));
        for _ in 0..90 {
            // The count is the section's first byte.
            block.section[0] -= 1;
            assert_both_ways_leave_the_same(&block, &before, 90_000, WINDOW_BYTES);
        }
    }

    /// In the first batch, at its edges, and later: a match past the window, and one before the output.
    #[test]
    fn breaking_a_refused_match_stops_what_is_read_ahead_at_its_sequence() {
        let before = varied(3_000, 3);
        for refused_at in [0, 1, 31, 32, 33, 70] {
            for offset in [2_901, 60_000] {
                let mut sequences = mixed_sequences(100);
                sequences[refused_at] = (4, 9, offset);
                let block = block(&sequences);
                assert_both_ways_leave_the_same(&block, &before, 90_000, 2_900);
                let ahead = run_by::<true, _>(&block, &before, 90_000, 2_900, NoOlderSegment);
                assert!(
                    matches!(ahead.stop, LoopStop::Stopped(_)),
                    "{refused_at}, {offset}"
                );
                assert_eq!(ahead.place.remaining_sequences, 100 - refused_at);
            }
        }
    }

    #[test]
    fn neutral_a_sequence_longer_than_a_load_stops_what_is_read_ahead_before_it() {
        let before = varied(70_000, 3);
        for long_at in [0, 10, 31, 32, 64, 99] {
            let mut sequences = mixed_sequences(100);
            sequences.insert(long_at, (40_000, 40_000, 65_000));
            let block = block(&sequences);
            assert_both_ways_leave_the_same(&block, &before, 190_000, WINDOW_BYTES);
        }
    }

    /// Room for some of the sequences of a batch: those are executed, and the loop goes on from there.
    #[test]
    fn inverse_a_batch_that_lacks_room_is_executed_up_to_it() {
        let before = varied(3_000, 3);
        let sequences = mixed_sequences(80);
        let block = block(&sequences);
        let whole_bytes = byte_by_byte(&block, &before, sequences.len()).len() - before.len();
        for room_bytes in (AREA_SLACK_BYTES..whole_bytes).step_by(61) {
            assert_both_ways_leave_the_same(&block, &before, room_bytes, WINDOW_BYTES);
        }
    }

    /// The window in two pieces: what a match read ahead takes from the older one is the same.
    #[test]
    fn derived_sequences_read_ahead_reach_an_older_segment() {
        let older = varied(2_960, 5);
        let newer = varied(40, 9);
        let in_one_piece: Vec<u8> = older.iter().chain(&newer).copied().collect();
        let sequences = mixed_sequences(90);
        let block = block(&sequences);
        let segment = OlderSegment { bytes: &older };
        let split = run_by::<true, _>(&block, &newer, 90_000, WINDOW_BYTES, segment);
        assert!(matches!(split.stop, LoopStop::BeforeLastSequence));
        let expected = byte_by_byte(&block, &in_one_piece, sequences.len());
        let end = usize::try_from(split.place.position).unwrap();
        assert!(split.area[..end] == expected[older.len()..]);
    }

    /// The last sequence of a block, after a loop that left it: where it ends, and the area.
    fn finish<'older>(
        block: &Block,
        before: &[u8],
        room_bytes: usize,
        change: impl FnOnce(&mut LoopPlace),
        older_segment: impl OlderBytes<'older>,
    ) -> (Option<()>, LoopPlace, Vec<u8>) {
        let Run {
            stop,
            mut place,
            mut area,
        } = run(block, before, room_bytes, WINDOW_BYTES, older_segment);
        assert!(matches!(stop, LoopStop::BeforeLastSequence));
        change(&mut place);
        let mut tables = SequenceTables::default();
        let head = read_section_head(&block.section, BLOCK_MAXIMUM_BYTES, &mut tables).unwrap();
        let decoding = SequenceDecoding::fold(&tables).unwrap();
        let area_loop = AreaLoop {
            decoding: &decoding,
            bitstream: head.bitstream,
            literals: &block.literals,
            window_bytes: WINDOW_BYTES,
            older_segment,
        };
        let finished = area_loop.execute_last(&mut place, &mut area);
        (finished, place, area)
    }

    /// Enough sequences for their stream to have a load.
    fn sequences_before_the_last(count: u32) -> Vec<(u32, u32, u32)> {
        (0..count)
            .map(|index| (index * 5 % 19, 3 + index * 7 % 60, 1 + index * 11 % 190))
            .collect()
    }

    /// What [`LAST`] says, after the others.
    fn with_the_last(block: &Block, before: &[u8]) -> Vec<u8> {
        let mut expected = byte_by_byte(block, before, block.sequences.len());
        let last_byte = *expected.last().unwrap();
        expected.extend([last_byte; 3]);
        expected
    }

    #[test]
    fn passing_the_last_sequence_is_executed_where_the_loop_stopped() {
        let before = varied(200, 3);
        for count in 4..80 {
            let block = block(&sequences_before_the_last(count));
            let expected = with_the_last(&block, &before);
            let (finished, place, area) = finish(&block, &before, 9_000, |_| {}, NoOlderSegment);
            assert_eq!(finished, Some(()), "{count} sequences");
            assert_eq!((place.remaining_sequences, place.unread_bit_count), (0, 0));
            let end = usize::try_from(place.position).unwrap();
            assert!(area[..end] == expected, "{count} sequences");
            // The rule of the repeat offsets (RFC 8878, 3.1.1.5).
            assert_eq!(place.offsets[0], LAST.2);
        }
    }

    /// A bit too many before it, one missing, another sequence after it: the place stays, for the usual
    /// way to refuse the block or to go on.
    #[test]
    fn breaking_a_sequence_that_does_not_end_the_stream_is_left() {
        let before = varied(200, 3);
        let block = block(&sequences_before_the_last(30));
        let changes: [fn(&mut LoopPlace); 4] = [
            |place| place.unread_bit_count += 1,
            |place| place.unread_bit_count -= 1,
            |place| place.unread_bit_count += 64,
            |place| place.remaining_sequences = 2,
        ];
        for change in changes {
            let (_, unchanged, _) = finish(&block, &before, 9_000, change, NoOlderSegment);
            assert_eq!(unchanged.position, {
                let end = byte_by_byte(&block, &before, 30).len();
                u32::try_from(end).unwrap()
            });
            assert!(unchanged.remaining_sequences > 0);
        }
    }

    /// No room for it and its slack: the area up to the place is as the loop left it.
    #[test]
    fn neutral_a_last_sequence_without_room_leaves_the_place() {
        let before = varied(200, 3);
        let block = block(&sequences_before_the_last(30));
        let expected = byte_by_byte(&block, &before, 30);
        let room_bytes = expected.len() - before.len() + AREA_SLACK_BYTES;
        let (finished, place, area) = finish(&block, &before, room_bytes, |_| {}, NoOlderSegment);
        assert_eq!(finished, None);
        assert_eq!(place.remaining_sequences, 1);
        assert!(area[..expected.len()] == expected);
        let (with_room, ..) = finish(&block, &before, room_bytes + 3, |_| {}, NoOlderSegment);
        assert_eq!(with_room, Some(()));
    }
}

/// The groups against the byte-by-byte definition of their sequences, and against the usual loop, which
/// executes what they refuse. A processor without their instructions has none: only the usual loop is
/// compared then.
#[cfg(all(test, target_arch = "x86_64", feature = "std"))]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod group_tests {
    use super::tests::{BLOCK_MAXIMUM_BYTES, Block, WINDOW_BYTES, block, byte_by_byte, varied};
    use super::{AreaLoop, LoopPlace, LoopStop};
    use crate::bits::SequenceBitReader;
    use crate::execute::NoOlderSegment;
    use crate::output_area::AREA_SLACK_BYTES;
    use crate::sequences::{
        INITIAL_REPEAT_OFFSETS, SequenceDecoding, SequenceTables, read_section_head, resolve_offset,
    };
    use crate::sequences_encode::{
        EncodedSequence, SequenceTablesState, SequencesWorkspace, write_sequences_section,
    };
    use crate::vector_sequences::GROUP;

    /// How the sequences of a block are executed.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Way {
        /// By groups where there are some, then one by one: as the decoder does.
        ByGroups,
        /// By groups alone, up to the first refused.
        GroupsAlone,
        OneByOne,
    }

    /// Where the sequences of a block were left, why if the usual loop had the last word, and the area.
    struct Run {
        stop: Option<LoopStop>,
        place: LoopPlace,
        area: Vec<u8>,
    }

    impl Run {
        fn written(&self) -> &[u8] {
            &self.area[..usize::try_from(self.place.position).unwrap()]
        }
    }

    fn run(
        block: &Block,
        before: &[u8],
        (room_bytes, window_bytes): (usize, usize),
        way: Way,
    ) -> Run {
        let mut tables = SequenceTables::default();
        let head = read_section_head(&block.section, BLOCK_MAXIMUM_BYTES, &mut tables).unwrap();
        let decoding = SequenceDecoding::fold(&tables).unwrap();
        let mut reader = SequenceBitReader::new(head.bitstream).unwrap();
        let states = decoding.read_initial_states(&mut reader);
        let mut place = LoopPlace {
            states,
            offsets: INITIAL_REPEAT_OFFSETS,
            remaining_sequences: head.sequence_count,
            unread_bit_count: reader.unread_bit_count().unwrap(),
            literal_position: 0,
            position: u32::try_from(before.len()).unwrap(),
        };
        let mut area = before.to_vec();
        area.resize(before.len() + room_bytes, 0xEE);
        let area_loop = AreaLoop {
            decoding: &decoding,
            bitstream: head.bitstream,
            literals: &block.literals,
            window_bytes,
            older_segment: NoOlderSegment,
        };
        let stop = match way {
            Way::ByGroups => Some(area_loop.execute(&mut place, &mut area)),
            Way::OneByOne => {
                let stop = area_loop.execute_whole_loads(&mut place, &mut area);
                Some(area_loop.go_on_near_first_bit(stop, &mut place, &mut area))
            }
            Way::GroupsAlone => area_loop.execute_groups(&mut place, &mut area),
        };
        Run { stop, place, area }
    }

    /// `count` sequences of every kind: long and short, close and far, repeats of each offset.
    fn sequences_of_every_kind(count: u32) -> Vec<(u32, u32, u32)> {
        let kinds = |index: u32| match index % 11 {
            0 => (0, 3 + index % 60, 1 + index % 40),
            1..=4 => (index % 16, 3 + index % 30, 40 + index * 7 % 900),
            5 => (17 + index % 90, 4, 33),
            6 => (1, 35 + index % 400, 900),
            7 => (3, 5, 1 + index % 31),
            _ => (index % 33, 3 + index % 33, 64),
        };
        (0..count).map(kinds).collect()
    }

    const ROOM: (usize, usize) = (400_000, WINDOW_BYTES);

    #[test]
    fn passing_groups_of_every_kind_of_sequence_write_the_bytes_of_their_definition() {
        let before = varied(1_000, 3);
        for count in [4 * GROUP - 1, 4 * GROUP, 5 * GROUP + 1, 2_000] {
            let block = block(&sequences_of_every_kind(u32::try_from(count).unwrap()));
            let by_groups = run(&block, &before, ROOM, Way::ByGroups);
            assert!(matches!(by_groups.stop, Some(LoopStop::BeforeLastSequence)));
            assert_eq!(by_groups.place.remaining_sequences, 1);
            assert!(
                by_groups.written() == byte_by_byte(&block, &before, count),
                "{count}"
            );
        }
    }

    /// Two kinds of sequences, the second rare: tables of 32 states, in rows made for 512.
    #[test]
    fn passing_groups_read_tables_of_few_states() {
        let before = varied(1_000, 3);
        let sequence_of = |index: u32| {
            if index.is_multiple_of(9) {
                (20, 40, 700)
            } else {
                (2, 5, 90)
            }
        };
        let sequences: Vec<(u32, u32, u32)> = (0..1_500).map(sequence_of).collect();
        let block = block(&sequences);
        let by_groups = run(&block, &before, ROOM, Way::ByGroups);
        assert_eq!(by_groups.place.remaining_sequences, 1);
        assert!(by_groups.written() == byte_by_byte(&block, &before, sequences.len()));
    }

    /// A block written with the offset values given, of which 1 to 3 repeat an offset.
    fn block_of_values(values: &[(u32, u32, u32)]) -> Block {
        let encoded: Vec<EncodedSequence> = values
            .iter()
            .chain([&(0, 3, 1 + 3)])
            .map(
                |(literals_length, match_length, offset_value)| EncodedSequence {
                    literals_length: *literals_length,
                    match_length: *match_length,
                    offset_value: *offset_value,
                },
            )
            .collect();
        let mut section = Vec::new();
        write_sequences_section(
            &encoded,
            &SequenceTablesState::default(),
            &mut SequencesWorkspace::default(),
            &mut section,
        );
        let mut offsets = INITIAL_REPEAT_OFFSETS;
        let resolved = values.iter().map(|(literals_length, match_length, value)| {
            let offset = resolve_offset(*value, *literals_length, &mut offsets).unwrap();
            (*literals_length, *match_length, offset)
        });
        Block {
            section,
            literals: varied(100_000, 11),
            sequences: resolved.collect(),
        }
    }

    /// Repeats of each of the three offsets, with and without literals, in every order of four; the last
    /// offset less one, now and then; new ones between them.
    #[test]
    fn passing_repeated_offsets_are_resolved_as_one_after_the_other() {
        let before = varied(1_000, 3);
        let values: Vec<(u32, u32, u32)> = (0..3_000_u32)
            .map(|index| {
                let drawn = index.wrapping_mul(2_654_435_761) >> 20;
                let literals_length = u32::from(drawn % 3 > 0) * (drawn % 7);
                let value = match drawn % 5 {
                    0 => 40 + index % 700,
                    // Without literals, 3 is the last offset less one: rare, as it goes down to 0.
                    1 if literals_length > 0 || drawn % 11 == 0 => 3,
                    2 | 1 => 2,
                    _ => 1,
                };
                (literals_length, 3 + drawn % 20, value)
            })
            .collect();
        let block = block_of_values(&values);
        let by_groups = run(&block, &before, ROOM, Way::ByGroups);
        assert!(matches!(by_groups.stop, Some(LoopStop::BeforeLastSequence)));
        assert!(by_groups.written() == byte_by_byte(&block, &before, values.len()));
    }

    /// An offset of 1 less one is 0, which no group executes.
    #[test]
    fn breaking_an_offset_of_zero_stops_as_without_groups() {
        let before = varied(1_000, 3);
        let mut values = vec![(5, 9, 100 + 3); 300];
        values.push((1, 9, 1 + 3));
        let sound = values.len();
        values.push((0, 9, 3));
        values.extend([(1, 9, 20 + 3); 200]);
        let mut block = block_of_values(&values[..sound]);
        let encoded_whole = {
            // The refused value cannot be resolved: only the section takes it.
            let mut section = Vec::new();
            let encoded: Vec<EncodedSequence> = values
                .iter()
                .map(
                    |(literals_length, match_length, offset_value)| EncodedSequence {
                        literals_length: *literals_length,
                        match_length: *match_length,
                        offset_value: *offset_value,
                    },
                )
                .collect();
            write_sequences_section(
                &encoded,
                &SequenceTablesState::default(),
                &mut SequencesWorkspace::default(),
                &mut section,
            );
            section
        };
        block.section = encoded_whole;
        let by_groups = run(&block, &before, ROOM, Way::ByGroups);
        assert!(matches!(by_groups.stop, Some(LoopStop::Stopped(_))));
        assert!(by_groups.written() == byte_by_byte(&block, &before, sound));
    }

    /// Lengths of 40 000 and a close offset: less than a load, but more extra bits than a lane holds.
    #[test]
    fn derived_more_extra_bits_than_a_lane_holds_are_read_all_the_same() {
        let before = varied(1_000, 3);
        let mut sequences = sequences_of_every_kind(600);
        sequences.insert(300, (40_000, 40_000, 100));
        let block = block(&sequences);
        let by_groups = run(&block, &before, ROOM, Way::ByGroups);
        assert_eq!(by_groups.place.remaining_sequences, 1);
        assert!(by_groups.written() == byte_by_byte(&block, &before, 601));
    }

    /// The sequence after 300 good ones is past the window, or past the first byte: the groups never
    /// execute it, and the usual loop stops at it as it always did.
    #[test]
    fn breaking_a_match_past_the_window_or_the_output_stops_as_without_groups() {
        let before = varied(5_000, 3);
        for (offset, window_bytes) in [(4_001, 4_000), (200_000, WINDOW_BYTES)] {
            let mut sequences = vec![(5, 9, 100); 300];
            sequences.push((7, 9, offset));
            sequences.extend([(1, 9, 20); 200]);
            let block = block(&sequences);
            let by_groups = run(&block, &before, (400_000, window_bytes), Way::ByGroups);
            let one_by_one = run(&block, &before, (400_000, window_bytes), Way::OneByOne);
            assert!(matches!(by_groups.stop, Some(LoopStop::Stopped(_))));
            assert!(matches!(one_by_one.stop, Some(LoopStop::Stopped(_))));
            let expected = byte_by_byte(&block, &before, 300);
            assert!(by_groups.written() == expected && one_by_one.written() == expected);
            assert_eq!(by_groups.place.offsets, one_by_one.place.offsets);
            assert_eq!(
                by_groups.place.unread_bit_count,
                one_by_one.place.unread_bit_count
            );
        }
    }

    /// Groups stop before the slack, wherever the room ends, and leave their place as one by one.
    #[test]
    fn breaking_no_group_ends_in_the_slack_of_the_area() {
        let before = varied(1_000, 3);
        let block = block(&sequences_of_every_kind(600));
        let whole = byte_by_byte(&block, &before, 600).len() - before.len();
        for room_bytes in (AREA_SLACK_BYTES..whole + AREA_SLACK_BYTES).step_by(97) {
            let by_groups = run(&block, &before, (room_bytes, WINDOW_BYTES), Way::ByGroups);
            let one_by_one = run(&block, &before, (room_bytes, WINDOW_BYTES), Way::OneByOne);
            assert_eq!(
                by_groups.place.position, one_by_one.place.position,
                "{room_bytes}"
            );
            assert!(by_groups.written() == one_by_one.written());
            assert!(by_groups.written().len() + AREA_SLACK_BYTES <= by_groups.area.len());
        }
    }

    /// Few sequences, or a processor without the instructions: the usual loop has them all.
    #[test]
    fn neutral_a_block_of_few_sequences_goes_through_no_group() {
        let before = varied(1_000, 3);
        let block = block(&sequences_of_every_kind(200));
        let groups_alone = run(&block, &before, ROOM, Way::GroupsAlone);
        assert!(groups_alone.stop.is_none());
        assert_eq!(groups_alone.place.remaining_sequences, 201);
        assert!(groups_alone.written() == before);
    }

    /// The place after the groups is one the usual loop goes on from: states, bits, offsets, literals.
    #[test]
    fn inverse_the_usual_loop_goes_on_from_where_the_groups_stopped() {
        let before = varied(1_000, 3);
        let block = block(&sequences_of_every_kind(1_500));
        let groups_alone = run(&block, &before, ROOM, Way::GroupsAlone);
        let executed = 1_501 - groups_alone.place.remaining_sequences;
        assert!(groups_alone.written() == byte_by_byte(&block, &before, executed));
        if crate::processor::vectors().is_some() {
            assert!(
                executed >= 1_500 - GROUP,
                "{executed} sequences went through groups"
            );
        }
        let one_by_one = run(&block, &before, ROOM, Way::OneByOne);
        let by_groups = run(&block, &before, ROOM, Way::ByGroups);
        assert_eq!(by_groups.place.offsets, one_by_one.place.offsets);
        assert_eq!(by_groups.place.states, one_by_one.place.states);
        assert_eq!(
            by_groups.place.literal_position,
            one_by_one.place.literal_position
        );
        assert_eq!(
            by_groups.place.unread_bit_count,
            one_by_one.place.unread_bit_count
        );
    }

    /// A sequence too long for a load, in the middle: its group is refused, and those after it go on.
    #[test]
    fn derived_the_groups_after_a_refused_one_are_executed_too() {
        let before = varied(70_000, 3);
        let mut sequences = sequences_of_every_kind(700);
        sequences.insert(350, (40_000, 40_000, 65_000));
        let block = block(&sequences);
        let by_groups = run(&block, &before, ROOM, Way::ByGroups);
        assert!(matches!(by_groups.stop, Some(LoopStop::BeforeLongRead)));
        assert_eq!(by_groups.place.remaining_sequences, 702 - 350);
        assert!(by_groups.written() == byte_by_byte(&block, &before, 350));
    }
}
