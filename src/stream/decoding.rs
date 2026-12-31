// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The streaming decoder's engine: input in, output out, with a frame's history held in a buffer
//! bounded by its window, not by the input or the output.
//!
//! Each block is decoded by the one-shot path's own block decoder
//! ([`FrameBlocks::decode_block`]); this module only feeds it and slides its output:
//!
//! - the frame's output is appended to a linear buffer; once the buffer holds more than the
//!   window plus a drain step, and the reader has taken every byte, the bytes before the last
//!   `Window_Size` are dropped by one copy;
//! - the block decoder counts a frame's bytes from the buffer's start: its refusals are
//!   brought back to the whole frame's counts ([`restore_frame_counts`]), so that every
//!   refusal is the one-shot path's, variant and values;
//! - a section cut short (magic number, header, block, checksum) is a
//!   [`DecodeError::Truncated`] that writes nothing: more input is asked for and the
//!   section is read again, or the refusal stands once the input has ended.

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::block_output::{BlockOutput, SliceArea};
use crate::decode::{
    BlockBuffers, CHECKSUM_BYTES, DecodeError, Extent, FRAME_MAGIC_NUMBER, FrameBlocks,
    FrameHeader, MAGIC_NUMBER_BYTES, SKIPPABLE_SIZE_BYTES, Section, StreamedBlock,
    check_regenerated_size, checksum_of_hash, is_skippable_magic_number, read_frame_header,
    read_magic_number, read_skippable_size, verify_stored_checksum,
};
use crate::dictionary::Dictionary;
use crate::execute::{ExecutionError, OlderSegment};
use crate::limits::{DecoderLimits, LimitExceeded};
use crate::output_area::AREA_SLACK_BYTES;
use crate::parameters::{DecompressionParameter, DecompressionParameters, ParameterError};
use crate::stream::INPUT_CHUNK_BYTES;
use crate::xxhash64::Xxh64;

/// Whether the source may still give input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InputEnd {
    /// More input may come: a section cut short waits for it.
    NotReached,
    /// The source has ended: a section cut short is refused.
    Reached,
}

/// What a call to [`DecodingEngine::advance`] produced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Advance {
    /// Decoded bytes wait in [`DecodingEngine::pending_output`].
    Output,
    /// Nothing can be decoded before at least this many more bytes of input.
    NeedsInput { missing_bytes: usize },
    /// The input has ended after a whole frame, or the one frame asked for is whole: the stream is
    /// complete.
    Finished,
}

/// Where the engine is in the stream.
#[derive(Debug)]
enum Phase {
    /// Before a magic number, or at the end of the stream.
    BeforeMagicNumber(StreamStart),
    /// After a skippable frame's magic number, before its size.
    SkippableSize,
    /// Inside a skippable frame's user data.
    SkippableData(SkippedFrame),
    /// After a Zstandard frame's magic number, before its header.
    FrameHeader,
    /// Inside a frame's blocks.
    Blocks(Box<StreamedFrame>),
    /// After a frame's last block, before its checksum.
    Checksum { computed: u32 },
    /// After the one frame asked for: what follows is left to the caller.
    FirstFrameEnded,
    /// A refusal: every later call gives it again.
    Failed(DecodeError),
}

/// Whether a frame has been read: an input without any is refused ([`DecodeError::NoFrame`],
/// as `decompress` refuses it and as the `zstd` program refuses an empty input).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamStart {
    NoFrameYet,
    AfterFrame,
}

/// A skippable frame being skipped.
#[derive(Debug, Clone, Copy)]
#[expect(
    clippy::struct_field_names,
    reason = "each field is a byte count, and the unit is in its name (rule rust-clean-code.md)"
)]
struct SkippedFrame {
    /// User data bytes still to skip.
    left_bytes: usize,
    /// The frame's bytes after its magic number (size field and user data), as the
    /// one-shot path counts them in its truncation.
    frame_bytes: usize,
    /// Bytes after the magic number skipped so far, size field included.
    skipped_bytes: usize,
}

/// A frame whose blocks are being decoded.
#[derive(Debug)]
struct StreamedFrame {
    header: FrameHeader,
    blocks: FrameBlocks,
    /// XXH64 of the frame's output so far, when the frame ends with a checksum.
    hasher: Option<Xxh64>,
}

/// Input not yet decoded, kept in storage initialized once, so that reading into it costs
/// no zero-filling per call.
#[derive(Debug, Default)]
struct InputBuffer {
    storage: Vec<u8>,
    start: usize,
    end: usize,
    /// Every byte consumed since the start of the stream.
    consumed_bytes: u64,
}

impl InputBuffer {
    fn unread(&self) -> &[u8] {
        self.storage.get(self.start..self.end).unwrap_or_default()
    }

    fn consume(&mut self, byte_count: usize) {
        let consumed_to = self.start.saturating_add(byte_count).min(self.end);
        let newly_consumed = u64::try_from(consumed_to - self.start).unwrap_or(u64::MAX);
        self.consumed_bytes = self.consumed_bytes.saturating_add(newly_consumed);
        self.start = consumed_to;
    }

    /// Room for at least `missing_bytes` (at most a chunk) after the unread bytes. When
    /// the room left is
    /// short, the unread bytes move to the front and the storage grows to hold a whole
    /// chunk more: a move happens at most once per section and per chunk of input, so
    /// reading one byte at a time stays linear, and the storage stays under the largest
    /// section (a block and its header) plus a chunk.
    fn space_for(&mut self, missing_bytes: usize) -> &mut [u8] {
        // No section held whole is larger than a chunk (a largest block and its header):
        // a larger request is an announced size, never allocated (limit before allocation).
        let missing_bytes = missing_bytes.min(INPUT_CHUNK_BYTES);
        let free_bytes = self.storage.len() - self.end;
        if free_bytes == 0 || free_bytes < missing_bytes {
            self.storage.copy_within(self.start..self.end, 0);
            self.end -= self.start;
            self.start = 0;
            let wanted_bytes = missing_bytes.max(INPUT_CHUNK_BYTES);
            let needed_bytes = self.end.saturating_add(wanted_bytes);
            if self.storage.len() < needed_bytes {
                self.storage.resize(needed_bytes, 0);
            }
        }
        self.storage.get_mut(self.end..).unwrap_or_default()
    }

    /// Counts `byte_count` bytes written at the start of [`InputBuffer::space_for`].
    fn commit(&mut self, byte_count: usize) {
        self.end = self.end.saturating_add(byte_count).min(self.storage.len());
    }

    /// Copies `bytes` in after the unread ones (the writer adapters' input).
    fn push(&mut self, bytes: &[u8]) {
        let space = self.space_for(bytes.len());
        if let Some(slot) = space.get_mut(..bytes.len()) {
            slot.copy_from_slice(bytes);
            self.commit(bytes.len());
        }
    }
}

/// The current frame's output in a ring of the window and two blocks' room (the C library's
/// layout): the newer history segment always starts at the ring's start; when the next block's
/// room would pass the ring's end, the last `Window_Size` bytes become the older segment and
/// writing starts over at the ring's start, over bytes the window no longer reaches. The block
/// decoder reads the older segment in its own place beside the history (`OlderSegment`), within
/// the window only, while the newer segment is shorter than the window, the only time the older
/// segment is needed; a dictionary keeps its own place, reachable past the window while the
/// frame is young (RFC 8878, section 5). No byte of history is ever copied.
#[derive(Debug, Default)]
struct RingWindow {
    /// The ring: zero-filled once, grown up to its capacity while the first segment grows.
    storage: Vec<u8>,
    /// The end of the newer segment, which starts at 0.
    newer_end: usize,
    /// The older segment, while the newer one is shorter than the window.
    older: Option<OlderSegmentSpan>,
    /// Bytes of the newer segment already given to the reader.
    taken_bytes: usize,
    /// The frame's window.
    window_bytes: usize,
    /// The room a block may use past the newer segment: a largest block of the frame and
    /// the slack of the block decoder's wide copies.
    block_room_bytes: usize,
    /// The most the ring holds: the window and two blocks' room.
    capacity_bytes: usize,
    /// The current frame's bytes before the newer segment.
    frame_bytes_before_newer: u64,
    /// The stream's output before the newer segment: earlier frames and the above.
    stream_bytes_before_newer: u64,
}

/// Where the older segment lies in the ring: the last `Window_Size` bytes before the
/// ring last wrapped.
#[derive(Debug, Clone, Copy)]
struct OlderSegmentSpan {
    start: usize,
    end: usize,
}

impl RingWindow {
    /// Starts a new frame (the reader has taken every byte) with the bounds of its window:
    /// the ring holds the window and two blocks' room, whatever the frame's size.
    fn start_frame(&mut self, window_size_bytes: u64, block_maximum_bytes: usize) {
        let newer_bytes = u64::try_from(self.newer_end).unwrap_or(u64::MAX);
        self.stream_bytes_before_newer = self.stream_bytes_before_newer.saturating_add(newer_bytes);
        self.frame_bytes_before_newer = 0;
        self.newer_end = 0;
        self.taken_bytes = 0;
        self.older = None;
        self.window_bytes = usize::try_from(window_size_bytes).unwrap_or(usize::MAX);
        self.block_room_bytes = block_maximum_bytes.saturating_add(AREA_SLACK_BYTES);
        self.capacity_bytes = self
            .window_bytes
            .saturating_add(self.block_room_bytes.saturating_mul(2));
    }

    /// Before a block (every byte taken): forgets the older segment once the newer one
    /// holds the window, wraps when the block's room would pass the ring's end, and grows
    /// the ring for the block's room while its first segment grows.
    fn prepare_block(&mut self) {
        if self.newer_end >= self.window_bytes {
            self.older = None;
        }
        if self.newer_end.saturating_add(self.block_room_bytes) > self.capacity_bytes {
            self.wrap();
        }
        let needed_bytes = self.newer_end.saturating_add(self.block_room_bytes);
        if self.storage.len() >= needed_bytes {
            return;
        }
        let doubled_bytes = self.storage.len().saturating_mul(2);
        let target_bytes = doubled_bytes
            .max(needed_bytes)
            .min(self.capacity_bytes.max(needed_bytes));
        // `resize` alone would take up to twice the target.
        self.storage
            .reserve_exact(target_bytes.saturating_sub(self.storage.len()));
        self.storage.resize(target_bytes, 0);
    }

    /// The last `Window_Size` bytes of the newer segment become the older segment, and
    /// the newer segment starts over at the ring's start. The ring holds the window and
    /// two blocks' room, so a wrap happens past the window and a block's room: the older
    /// segment starts after a block's room, which the next blocks write into first.
    fn wrap(&mut self) {
        let older_start = self.newer_end.saturating_sub(self.window_bytes);
        self.older = Some(OlderSegmentSpan {
            start: older_start,
            end: self.newer_end,
        });
        let newer_bytes = u64::try_from(self.newer_end).unwrap_or(u64::MAX);
        self.frame_bytes_before_newer = self.frame_bytes_before_newer.saturating_add(newer_bytes);
        self.stream_bytes_before_newer = self.stream_bytes_before_newer.saturating_add(newer_bytes);
        self.newer_end = 0;
        self.taken_bytes = 0;
    }

    /// The dictionary's content while the frame may reach it: once the ring has wrapped,
    /// the frame has decoded more than its window and the dictionary is dropped (RFC
    /// 8878, section 5).
    fn reachable_dictionary<'dictionary>(
        &self,
        dictionary: &'dictionary [u8],
    ) -> &'dictionary [u8] {
        if self.frame_bytes_before_newer == 0 {
            return dictionary;
        }
        &[]
    }

    /// The area a block writes into, and the part of the older segment that the window
    /// still reaches before the block (empty when the newer segment holds the window).
    /// The area ends where that part starts.
    fn split_for_block(&mut self) -> (&mut [u8], &[u8]) {
        let reached_older = match self.older {
            Some(older) if self.newer_end < self.window_bytes => Some(older),
            Some(_) | None => None,
        };
        let Some(older) = reached_older else {
            return (self.storage.as_mut_slice(), &[]);
        };
        let reached_start = older.start.saturating_add(self.newer_end);
        let reached_bytes = older.end.saturating_sub(reached_start);
        // The older segment lies inside the ring: the split is always found. Were it not,
        // an empty area makes the block's first write a `StreamRoomExceeded` refusal.
        let Some((area, rest)) = self.storage.split_at_mut_checked(reached_start) else {
            return (&mut [], &[]);
        };
        (area, rest.get(..reached_bytes).unwrap_or_default())
    }

    fn pending(&self) -> &[u8] {
        self.storage
            .get(self.taken_bytes..self.newer_end)
            .unwrap_or_default()
    }

    /// Drops the bytes not yet taken.
    fn drop_pending(&mut self) {
        self.newer_end = self.taken_bytes;
    }

    fn take(&mut self, byte_count: usize) {
        self.taken_bytes = self
            .taken_bytes
            .saturating_add(byte_count)
            .min(self.newer_end);
    }

    /// The frame's bytes so far.
    fn frame_bytes(&self) -> u64 {
        let newer_bytes = u64::try_from(self.newer_end).unwrap_or(u64::MAX);
        self.frame_bytes_before_newer.saturating_add(newer_bytes)
    }
}

/// The streaming decoder's state, shared by the `Read` and the `Write` adapters.
#[derive(Debug)]
pub(crate) struct DecodingEngine<'dictionary> {
    parameters: DecompressionParameters,
    dictionary: Option<&'dictionary Dictionary>,
    extent: Extent,
    input: InputBuffer,
    output: RingWindow,
    buffers: BlockBuffers,
    phase: Phase,
}

/// The result of one step: go on, or return to the adapter.
enum Step {
    Continue,
    Returns(Advance),
}

impl<'dictionary> DecodingEngine<'dictionary> {
    /// An engine that refuses what `decompress` refuses under the limits of `parameters`:
    /// the window limit bounds the memory; the output limit, the whole stream's output.
    pub(crate) fn new(
        parameters: &DecompressionParameters,
        dictionary: Option<&'dictionary Dictionary>,
    ) -> DecodingEngine<'dictionary> {
        DecodingEngine {
            parameters: *parameters,
            dictionary,
            extent: Extent::WholeInput,
            input: InputBuffer::default(),
            output: RingWindow::default(),
            buffers: BlockBuffers::default(),
            phase: Phase::BeforeMagicNumber(StreamStart::NoFrameYet),
        }
    }

    /// Stops after the first frame. From then on the engine asks for the bytes it needs and no more, so
    /// that nothing past the frame is taken from the source.
    pub(crate) fn stop_after_first_frame(&mut self) {
        self.extent = Extent::FirstFrame;
    }

    /// Whether the one frame asked for is whole, its checksum verified.
    pub(crate) fn has_first_frame_ended(&self) -> bool {
        matches!(self.phase, Phase::FirstFrameEnded)
    }

    /// The bytes of input decoded so far.
    pub(crate) fn decoded_input_bytes(&self) -> u64 {
        self.input.consumed_bytes
    }

    /// Sets one parameter; it applies from the next frame header.
    pub(crate) fn set_parameter(
        &mut self,
        parameter: DecompressionParameter,
    ) -> Result<(), ParameterError> {
        self.parameters.set(parameter)
    }

    /// Decoded bytes not yet taken.
    pub(crate) fn pending_output(&self) -> &[u8] {
        self.output.pending()
    }

    /// Marks `byte_count` pending bytes as taken.
    pub(crate) fn take_output(&mut self, byte_count: usize) {
        self.output.take(byte_count);
    }

    /// Room for at least `missing_bytes` of input, to be counted by
    /// [`Self::commit_input`]; for no more than them when the engine stops after the first frame.
    pub(crate) fn input_space(&mut self, missing_bytes: usize) -> &mut [u8] {
        let wanted_bytes = self.input_wanted(missing_bytes);
        let space = self.input.space_for(missing_bytes);
        let room_bytes = space.len().min(wanted_bytes);
        space.get_mut(..room_bytes).unwrap_or_default()
    }

    /// The input worth taking at once when `missing_bytes` are missing.
    pub(crate) fn input_wanted(&self, missing_bytes: usize) -> usize {
        match self.extent {
            Extent::WholeInput => usize::MAX,
            Extent::FirstFrame => missing_bytes,
        }
    }

    /// The capacity of the buffers that grow with the stream: the output window, the input and
    /// the block buffers. The window bounds it; the decoder's tables come on top, a fixed size.
    pub(crate) fn buffer_capacity_bytes(&self) -> usize {
        let window_bytes = self.output.storage.capacity();
        let input_bytes = self.input.storage.capacity();
        let block_bytes = self.buffers.capacity_bytes();
        window_bytes
            .saturating_add(input_bytes)
            .saturating_add(block_bytes)
    }

    /// Counts `byte_count` bytes written into [`Self::input_space`].
    pub(crate) fn commit_input(&mut self, byte_count: usize) {
        self.input.commit(byte_count);
    }

    /// Copies `bytes` in as input.
    pub(crate) fn push_input(&mut self, bytes: &[u8]) {
        self.input.push(bytes);
    }

    /// Decodes until bytes are pending, more input is needed, or the stream is complete.
    /// Called only once every pending byte has been taken.
    ///
    /// # Errors
    ///
    /// The [`DecodeError`] that `decompress` gives for the same input; once refused, every
    /// later call gives it again.
    pub(crate) fn advance(&mut self, input_end: InputEnd) -> Result<Advance, DecodeError> {
        loop {
            match self.step(input_end) {
                Ok(Step::Continue) => {}
                Ok(Step::Returns(advance)) => return Ok(advance),
                Err(error) => {
                    // A refusal ends the stream: bytes decoded but not yet taken (the last
                    // block of a frame refused at its end) are never given after it.
                    self.output.drop_pending();
                    self.phase = Phase::Failed(error);
                    return Err(error);
                }
            }
        }
    }

    fn step(&mut self, input_end: InputEnd) -> Result<Step, DecodeError> {
        match &self.phase {
            Phase::BeforeMagicNumber(start) => {
                let start = *start;
                self.step_magic_number(start, input_end)
            }
            Phase::SkippableSize => self.step_skippable_size(input_end),
            Phase::SkippableData(skipped) => {
                let skipped = *skipped;
                self.step_skippable_data(skipped, input_end)
            }
            Phase::FrameHeader => self.step_frame_header(input_end),
            Phase::Blocks(_) => self.step_block(input_end),
            Phase::Checksum { computed } => {
                let computed = *computed;
                self.step_checksum(computed, input_end)
            }
            Phase::FirstFrameEnded => Ok(Step::Returns(Advance::Finished)),
            Phase::Failed(error) => Err(*error),
        }
    }

    fn step_magic_number(
        &mut self,
        start: StreamStart,
        input_end: InputEnd,
    ) -> Result<Step, DecodeError> {
        if self.input.unread().is_empty() {
            return match (input_end, start) {
                (InputEnd::NotReached, _) => Ok(needs_input(MAGIC_NUMBER_BYTES)),
                (InputEnd::Reached, StreamStart::AfterFrame) => {
                    Ok(Step::Returns(Advance::Finished))
                }
                (InputEnd::Reached, StreamStart::NoFrameYet) => Err(DecodeError::NoFrame),
            };
        }
        let magic_number = match read_magic_number(self.input.unread()) {
            Ok(magic_number) => magic_number,
            Err(refusal) => return wait_for_input(refusal, input_end),
        };
        self.input.consume(MAGIC_NUMBER_BYTES);
        if magic_number == FRAME_MAGIC_NUMBER {
            self.phase = Phase::FrameHeader;
            return Ok(Step::Continue);
        }
        if is_skippable_magic_number(magic_number) {
            self.phase = Phase::SkippableSize;
            return Ok(Step::Continue);
        }
        Err(DecodeError::UnknownMagicNumber { magic_number })
    }

    fn step_skippable_size(&mut self, input_end: InputEnd) -> Result<Step, DecodeError> {
        let user_data_bytes = match read_skippable_size(self.input.unread()) {
            Ok(user_data_bytes) => user_data_bytes,
            Err(refusal) => return wait_for_input(refusal, input_end),
        };
        self.input.consume(SKIPPABLE_SIZE_BYTES);
        self.phase = Phase::SkippableData(SkippedFrame {
            left_bytes: user_data_bytes,
            frame_bytes: SKIPPABLE_SIZE_BYTES.saturating_add(user_data_bytes),
            skipped_bytes: SKIPPABLE_SIZE_BYTES,
        });
        Ok(Step::Continue)
    }

    /// Skips user data as it comes: a skippable frame is never held whole.
    fn step_skippable_data(
        &mut self,
        skipped: SkippedFrame,
        input_end: InputEnd,
    ) -> Result<Step, DecodeError> {
        let taken_bytes = skipped.left_bytes.min(self.input.unread().len());
        self.input.consume(taken_bytes);
        let left_bytes = skipped.left_bytes - taken_bytes;
        let skipped_bytes = skipped.skipped_bytes.saturating_add(taken_bytes);
        if left_bytes == 0 {
            self.phase = Phase::BeforeMagicNumber(match self.extent {
                Extent::WholeInput => StreamStart::AfterFrame,
                // The frame asked for is still to come.
                Extent::FirstFrame => StreamStart::NoFrameYet,
            });
            return Ok(Step::Continue);
        }
        self.phase = Phase::SkippableData(SkippedFrame {
            left_bytes,
            skipped_bytes,
            ..skipped
        });
        if input_end == InputEnd::Reached {
            return Err(DecodeError::Truncated {
                section: Section::SkippableFrame,
                needed_bytes: skipped.frame_bytes,
                available_bytes: skipped_bytes,
            });
        }
        // The user data is skipped, never held: a chunk at a time, whatever its size
        // (up to 4 GiB announced by four bytes of input).
        Ok(needs_input(left_bytes.min(INPUT_CHUNK_BYTES)))
    }

    /// The header, then the one-shot path's checks in its order: the window, the announced
    /// size against the output limit (no reservation: the buffer is bounded by the
    /// window), the dictionary.
    fn step_frame_header(&mut self, input_end: InputEnd) -> Result<Step, DecodeError> {
        let header = match read_frame_header(self.input.unread()) {
            Ok(header) => header,
            Err(refusal) => return wait_for_input(refusal, input_end),
        };
        let limits = self.parameters.limits();
        limits.check_window(header.window_size_bytes)?;
        if let Some(announced_bytes) = header.content_size {
            let stream_bytes = self.output.stream_bytes_before_newer;
            let newer_bytes = u64::try_from(self.output.newer_end).unwrap_or(u64::MAX);
            let before_frame_bytes = stream_bytes.saturating_add(newer_bytes);
            let after_frame_bytes = before_frame_bytes.saturating_add(announced_bytes);
            limits.check_output(after_frame_bytes)?;
        }
        let blocks = FrameBlocks::start(&header, self.dictionary, &mut self.buffers)?;
        self.input.consume(header.header_bytes);
        self.output
            .start_frame(header.window_size_bytes, blocks.block_maximum_bytes());
        let hasher = header.has_checksum.then(|| Xxh64::new(0));
        self.phase = Phase::Blocks(Box::new(StreamedFrame {
            header,
            blocks,
            hasher,
        }));
        Ok(Step::Continue)
    }

    fn step_block(&mut self, input_end: InputEnd) -> Result<Step, DecodeError> {
        let Phase::Blocks(frame) = &mut self.phase else {
            return Ok(Step::Continue);
        };
        self.output.prepare_block();
        let block_start = self.output.newer_end;
        let stream_bytes_before_newer = self.output.stream_bytes_before_newer;
        let frame_bytes_before_newer = self.output.frame_bytes_before_newer;
        let dictionary = self.dictionary.map_or(&[][..], Dictionary::content);
        let reachable_dictionary = self.output.reachable_dictionary(dictionary);
        let (area_bytes, older_segment_bytes) = self.output.split_for_block();
        let origin = BufferOrigin {
            stream_bytes_before_buffer: stream_bytes_before_newer,
            dropped_frame_bytes: frame_bytes_before_newer,
            window_size_bytes: frame.header.window_size_bytes,
            dictionary_bytes: dictionary.len(),
            older_segment_bytes: older_segment_bytes.len(),
        };
        let buffer_limits = origin.buffer_limits(&self.parameters.limits());
        let block = StreamedBlock {
            limits: &buffer_limits,
            dictionary: reachable_dictionary,
            older_segment: OlderSegment {
                bytes: older_segment_bytes,
            },
            frame_start: 0,
            content_size: origin.content_size_from_buffer(frame.header.content_size),
        };
        let planned_bytes = area_bytes.len().saturating_sub(block_start);
        let mut area = SliceArea::new(area_bytes, block_start);
        let decoded =
            frame
                .blocks
                .decode_block(self.input.unread(), block, &mut self.buffers, &mut area);
        let written_end = area.len();
        if area.has_overflowed() {
            return Err(DecodeError::StreamRoomExceeded { planned_bytes });
        }
        let (used_bytes, is_last_block) = match decoded {
            Ok(decoded) => decoded,
            Err(refusal) => {
                // A block refused part way may have written some of its bytes: they are
                // never given, as `decompress` gives nothing of a refused input.
                let restored = restore_frame_counts(refusal, &origin);
                return wait_for_input(restored, input_end);
            }
        };
        let written = WrittenBlock {
            block_start,
            written_end,
            used_bytes,
            is_last_block,
        };
        self.accept_block(written)
    }

    /// Counts a decoded block's bytes in the ring and in the frame's hash, and moves to
    /// the frame's end after its last block.
    fn accept_block(&mut self, written: WrittenBlock) -> Result<Step, DecodeError> {
        let Phase::Blocks(frame) = &mut self.phase else {
            return Ok(Step::Continue);
        };
        let WrittenBlock {
            block_start,
            written_end,
            used_bytes,
            is_last_block,
        } = written;
        self.output.newer_end = written_end;
        self.input.consume(used_bytes);
        let block_output = self
            .output
            .storage
            .get(block_start..written_end)
            .unwrap_or_default();
        let has_output = !block_output.is_empty();
        if let Some(hasher) = &mut frame.hasher {
            hasher.update(block_output);
        }
        if is_last_block {
            check_regenerated_size(frame.header.content_size, self.output.frame_bytes())?;
            self.phase = match &frame.hasher {
                Some(hasher) => Phase::Checksum {
                    computed: checksum_of_hash(hasher.digest()),
                },
                None => phase_after_frame(self.extent),
            };
        }
        if has_output {
            return Ok(Step::Returns(Advance::Output));
        }
        Ok(Step::Continue)
    }

    fn step_checksum(&mut self, computed: u32, input_end: InputEnd) -> Result<Step, DecodeError> {
        if let Err(refusal) = verify_stored_checksum(self.input.unread(), computed) {
            return wait_for_input(refusal, input_end);
        }
        self.input.consume(CHECKSUM_BYTES);
        self.phase = phase_after_frame(self.extent);
        Ok(Step::Continue)
    }
}

fn phase_after_frame(extent: Extent) -> Phase {
    match extent {
        Extent::WholeInput => Phase::BeforeMagicNumber(StreamStart::AfterFrame),
        Extent::FirstFrame => Phase::FirstFrameEnded,
    }
}

fn needs_input(missing_bytes: usize) -> Step {
    Step::Returns(Advance::NeedsInput { missing_bytes })
}

/// A section cut short waits for more input while the source may give it; any other
/// refusal, or a truncation once the source has ended, stands.
fn wait_for_input(refusal: DecodeError, input_end: InputEnd) -> Result<Step, DecodeError> {
    match (refusal, input_end) {
        (
            DecodeError::Truncated {
                needed_bytes,
                available_bytes,
                ..
            },
            InputEnd::NotReached,
        ) => Ok(needs_input(
            needed_bytes.saturating_sub(available_bytes).max(1),
        )),
        _ => Err(refusal),
    }
}

/// A block the ring holds once decoded: where it starts and ends in the ring, the input
/// bytes it used, and whether it ends its frame.
#[derive(Debug, Clone, Copy)]
struct WrittenBlock {
    block_start: usize,
    written_end: usize,
    used_bytes: usize,
    is_last_block: bool,
}

/// Where the buffer starts in the frame and in the stream, for the counts of a refusal:
/// the stream's and the frame's bytes before the newer segment, the frame's window, the
/// dictionary's length (a refusal is classified against it, as `decompress` does), and
/// the length of the older segment given to the block (counted in the block decoder's
/// refusals past it).
#[derive(Debug, Clone, Copy)]
struct BufferOrigin {
    stream_bytes_before_buffer: u64,
    dropped_frame_bytes: u64,
    window_size_bytes: u64,
    dictionary_bytes: usize,
    older_segment_bytes: usize,
}

impl BufferOrigin {
    /// The limits on the buffer: the stream's output limit less the output before the
    /// buffer, so that the block decoder refuses exactly where `decompress` would.
    fn buffer_limits(&self, limits: &DecoderLimits) -> DecoderLimits {
        let room_bytes = limits
            .max_output_bytes()
            .saturating_sub(self.stream_bytes_before_buffer);
        DecoderLimits::new(limits.max_window_bytes(), room_bytes)
    }

    /// The content size announced from the buffer's start: the frame's bytes dropped
    /// before it are no longer counted by the block decoder.
    fn content_size_from_buffer(&self, content_size: Option<u64>) -> Option<u64> {
        content_size.map(|announced_bytes| announced_bytes.saturating_sub(self.dropped_frame_bytes))
    }

    /// The frame's bytes decoded so far, from the bytes the buffer holds.
    fn frame_bytes(&self, buffered_bytes: u64) -> u64 {
        self.dropped_frame_bytes.saturating_add(buffered_bytes)
    }
}

/// The block decoder counts from the buffer's start; `decompress` counts from the
/// frame's and the stream's. Brings each count of a refusal back to the latter, so that
/// the streaming reader refuses with the very values of the one-shot path.
fn restore_frame_counts(refusal: DecodeError, origin: &BufferOrigin) -> DecodeError {
    match refusal {
        DecodeError::Limit(LimitExceeded::Output {
            requested_bytes,
            limit_bytes,
        }) => DecodeError::Limit(LimitExceeded::Output {
            requested_bytes: requested_bytes.saturating_add(origin.stream_bytes_before_buffer),
            limit_bytes: limit_bytes.saturating_add(origin.stream_bytes_before_buffer),
        }),
        DecodeError::ContentSizeMismatch {
            announced_bytes,
            regenerated_bytes,
        } => DecodeError::ContentSizeMismatch {
            announced_bytes: announced_bytes.saturating_add(origin.dropped_frame_bytes),
            regenerated_bytes: regenerated_bytes.saturating_add(origin.dropped_frame_bytes),
        },
        DecodeError::Execution(execution) => {
            DecodeError::Execution(restore_offset_refusal(execution, origin))
        }
        DecodeError::NoFrame
        | DecodeError::Truncated { .. }
        | DecodeError::UnknownMagicNumber { .. }
        | DecodeError::ReservedBitSet
        | DecodeError::ReservedContentSize { .. }
        | DecodeError::Limit(_)
        | DecodeError::DictionaryRequired { .. }
        | DecodeError::DictionaryMismatch { .. }
        | DecodeError::ReservedBlockType
        | DecodeError::BlockTooLarge { .. }
        | DecodeError::EmptyCompressedBlock
        | DecodeError::ChecksumMismatch { .. }
        | DecodeError::Literals(_)
        | DecodeError::Sequences(_)
        | DecodeError::StreamRoomExceeded { .. }
        | DecodeError::DestinationTooSmall { .. } => refusal,
    }
}

/// An offset past the buffer's history is classified again against the whole frame, by
/// the rules of the one-shot path (`execute.rs`, `copy_match` and
/// `copy_through_dictionary`): within the frame's output, it is past the window (the
/// buffer keeps the whole window); before the frame, it reaches into the dictionary,
/// dropped once the frame has decoded `Window_Size` bytes, or past it.
fn restore_offset_refusal(refusal: ExecutionError, origin: &BufferOrigin) -> ExecutionError {
    if origin.dropped_frame_bytes == 0 {
        return refusal;
    }
    let (offset, buffered_bytes) = match refusal {
        ExecutionError::OffsetBeyondHistory {
            offset,
            available_bytes,
        } => (
            offset,
            available_bytes.saturating_sub(origin.older_segment_bytes),
        ),
        ExecutionError::DictionaryDropped {
            offset,
            decoded_bytes,
            ..
        } => (offset, decoded_bytes),
        ExecutionError::LiteralsOverrun { .. }
        | ExecutionError::BlockTooLarge { .. }
        | ExecutionError::OffsetBeyondWindow { .. }
        | ExecutionError::ZeroOffset => return refusal,
    };
    let buffered_wide = u64::try_from(buffered_bytes).unwrap_or(u64::MAX);
    let decoded_bytes = origin.frame_bytes(buffered_wide);
    let offset_bytes = u64::from(offset);
    if offset_bytes <= decoded_bytes {
        return ExecutionError::OffsetBeyondWindow {
            offset,
            window_size_bytes: origin.window_size_bytes,
        };
    }
    let decoded_count = usize::try_from(decoded_bytes).unwrap_or(usize::MAX);
    let dictionary_bytes = u64::try_from(origin.dictionary_bytes).unwrap_or(u64::MAX);
    if offset_bytes - decoded_bytes > dictionary_bytes {
        return ExecutionError::OffsetBeyondHistory {
            offset,
            available_bytes: decoded_count.saturating_add(origin.dictionary_bytes),
        };
    }
    ExecutionError::DictionaryDropped {
        offset,
        decoded_bytes: decoded_count,
        window_size_bytes: origin.window_size_bytes,
    }
}

/// The input buffer and the constants of the engine.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod engine_tests {
    use super::{INPUT_CHUNK_BYTES, InputBuffer, RingWindow};
    use crate::decode::BLOCK_HEADER_BYTES;
    use crate::stream::LARGEST_BLOCK_BYTES;
    use crate::window::LARGEST_BLOCK_SIZE_BYTES;

    #[test]
    fn passing_bytes_pushed_are_read_back_in_order() {
        let mut input = InputBuffer::default();
        input.push(b"hello ");
        input.push(b"world");
        assert_eq!(input.unread(), b"hello world");
        input.consume(6);
        assert_eq!(input.unread(), b"world");
    }

    #[test]
    fn breaking_consuming_past_the_unread_bytes_stops_at_their_end() {
        let mut input = InputBuffer::default();
        input.push(b"abc");
        input.consume(10);
        assert_eq!(input.unread(), b"");
        input.push(b"d");
        assert_eq!(input.unread(), b"d");
    }

    #[test]
    fn neutral_asking_for_room_keeps_the_unread_bytes() {
        let mut input = InputBuffer::default();
        input.push(&[7; 1_000]);
        input.consume(400);
        let space = input.space_for(INPUT_CHUNK_BYTES);
        assert!(space.len() >= INPUT_CHUNK_BYTES);
        assert_eq!(input.unread(), &[7; 600][..]);
    }

    /// A request above a chunk is an announced size (a skippable frame's): it gets a
    /// chunk, never its size (the fuzzer's first finding on the stream).
    #[test]
    fn breaking_a_request_above_a_chunk_gets_a_chunk() {
        let mut input = InputBuffer::default();
        let space = input.space_for(1 << 32);
        assert_eq!(space.len(), INPUT_CHUNK_BYTES);
    }

    #[test]
    fn inverse_room_written_then_committed_is_unread() {
        let mut input = InputBuffer::default();
        let space = input.space_for(3);
        space[..3].copy_from_slice(b"xyz");
        input.commit(3);
        assert_eq!(input.unread(), b"xyz");
    }

    /// One byte at a time, consumed by blocks: the storage stays under a block and two
    /// chunks, so a source read byte by byte costs linear time and bounded memory.
    #[test]
    fn derived_one_byte_reads_keep_the_storage_bounded() {
        let mut input = InputBuffer::default();
        let mut largest_storage_bytes = 0;
        for index in 0..600_000_usize {
            let space = input.space_for(1);
            space[0] = u8::try_from(index % 256).unwrap();
            input.commit(1);
            if input.unread().len() == LARGEST_BLOCK_BYTES + BLOCK_HEADER_BYTES {
                input.consume(LARGEST_BLOCK_BYTES + BLOCK_HEADER_BYTES);
            }
            largest_storage_bytes = largest_storage_bytes.max(input.storage.len());
        }
        assert!(
            largest_storage_bytes <= 2 * INPUT_CHUNK_BYTES + 1,
            "{largest_storage_bytes}"
        );
    }

    /// The ring holds exactly the window and two blocks' room, wraps without growing,
    /// and its older segment, while needed, never meets the next block's room.
    #[test]
    fn derived_the_ring_holds_the_window_and_two_blocks_room() {
        const WINDOW_BYTES: usize = 1 << 17;
        const BLOCK_BYTES: usize = LARGEST_BLOCK_BYTES;
        let mut ring = RingWindow::default();
        ring.start_frame(u64::try_from(WINDOW_BYTES).unwrap(), BLOCK_BYTES);
        let room_bytes = BLOCK_BYTES + crate::output_area::AREA_SLACK_BYTES;
        assert_eq!(ring.capacity_bytes, WINDOW_BYTES + 2 * room_bytes);
        let mut wraps = 0;
        for block in 0..200_usize {
            ring.prepare_block();
            if ring.newer_end == 0 && block > 0 {
                wraps += 1;
            }
            assert!(ring.storage.len() <= ring.capacity_bytes);
            let block_start = ring.newer_end;
            let block_bytes = BLOCK_BYTES - (block % 7) * 1_000;
            let (area, history) = ring.split_for_block();
            assert!(area.len() >= block_start + room_bytes, "block {block}");
            if ring_needs_older(block_start, WINDOW_BYTES, wraps) {
                assert_eq!(history.len(), WINDOW_BYTES - block_start, "block {block}");
            }
            ring.newer_end = block_start + block_bytes;
            ring.taken_bytes = ring.newer_end;
        }
        assert!(wraps > 50, "{wraps} wraps");
    }

    /// Whether the older segment is needed before a block starting at `block_start`.
    fn ring_needs_older(block_start: usize, window_bytes: usize, wraps: usize) -> bool {
        wraps > 0 && block_start < window_bytes
    }

    #[test]
    fn derived_the_input_chunk_is_a_largest_block_and_its_header() {
        assert_eq!(
            u64::try_from(LARGEST_BLOCK_BYTES).unwrap(),
            LARGEST_BLOCK_SIZE_BYTES
        );
        assert_eq!(INPUT_CHUNK_BYTES, 131_075);
    }
}
