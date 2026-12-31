// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The streaming encoder's engine: input in, a frame out, its memory bounded by the window, and
//! the frame byte for byte the one-shot path's.
//!
//! The input accumulates in a buffer. While the whole input fits it, nothing is
//! compressed: at the end, the one-shot path compresses it, its size known (the
//! reference does the same when everything arrives before `ZSTD_e_end`). Once the buffer
//! is full, the frame starts with the size promised, or with no size: a block is written
//! only when a largest block and its lookahead follow it (the blocks the one-shot path
//! cuts, from the bytes it sees), then the bytes that left the window are dropped and the
//! finder's tables slid by the same amount, a multiple of its ring. Whatever the sizes
//! of the writes, the frame is therefore the one-shot frame of the whole input: with its
//! size when it fit or was promised, with the size omitted otherwise.
//!
//! A call writes blocks until its output reaches a budget of one block
//! (`STREAM_OUTPUT_BUDGET_BYTES`), then returns with the rest of its work for the next
//! call ([`Step::OutputPending`], [`Intake::OutputPending`]): the adapters hand the
//! output on in between, so that the compressed bytes held stay within the budget,
//! whatever the window, and the blocks are those of one call.
//!
//! With a dictionary, its content is at the start of the buffer when a frame begins: it leaves
//! as the window slides, like any other byte the frame can no longer reach.
//!
//! A frame cut into jobs, for threads or for far matches, takes another way ([`super::threaded`]):
//! a full buffer is handed over whole, the next one starts with the end of it, and the blocks of
//! each job are given as they come, in order. The frame is again that of one call. A flush does not
//! end a job: its buffer comes back with its blocks, and takes the content that follows.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::decode::checksum_of_hash;
use crate::dictionary_encode::EncoderDictionary;
use crate::encode::jobs::{JobEnd, JobSizes};
use crate::encode::{
    BatchProgress, ChecksumOption, Compressor, ContentKnowledge, FrameSettings, FrameWriter,
    NO_HISTORY_BYTES, StreamBatch,
};
use crate::shared::Arc;
use crate::stream::threaded::{
    JobInput, JobResult, JobsInProgress, OpenJob, SharedByJobs, StreamJobStart, ThreadPanicked,
    Wait,
};
use crate::xxhash64::Xxh64;

/// A promised content size not kept (`ZSTD_CCtx_setPledgedSrcSize`, `lib/zstd.h`:
/// "controlled at end of frame, and trigger an error if not respected").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PledgeError {
    /// A write would pass the promised size; nothing of it was taken.
    Exceeded {
        /// The size promised.
        pledged_bytes: u64,
        /// The frame's bytes with this write.
        given_bytes: u64,
    },
    /// The frame ends before the promised size.
    NotReached {
        /// The size promised.
        pledged_bytes: u64,
        /// The frame's bytes at its end.
        given_bytes: u64,
    },
}

impl fmt::Display for PledgeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PledgeError::Exceeded {
                pledged_bytes,
                given_bytes,
            } => write!(
                formatter,
                "{given_bytes} bytes given for a frame promised {pledged_bytes}"
            ),
            PledgeError::NotReached {
                pledged_bytes,
                given_bytes,
            } => write!(
                formatter,
                "frame ended at {given_bytes} bytes, {pledged_bytes} promised"
            ),
        }
    }
}

impl core::error::Error for PledgeError {}

/// Why a stream encoder cannot go on.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum EncodeError {
    /// The content is not of the size promised.
    Pledge(PledgeError),
    /// A thread that compressed a part of the content panicked: a defect of this library.
    ThreadPanicked(ThreadPanicked),
    /// Another defect of this library, reported rather than written past.
    Defect(String),
}

impl fmt::Display for EncodeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EncodeError::Pledge(refusal) => refusal.fmt(formatter),
            EncodeError::ThreadPanicked(panic) => panic.fmt(formatter),
            EncodeError::Defect(message) => formatter.write_str(message),
        }
    }
}

impl core::error::Error for EncodeError {}

/// The adapters over readers and writers give the refusal itself, found by
/// [`crate::stream::pledge_refusal_of`] and [`crate::stream::thread_panic_of`].
#[cfg(feature = "std")]
impl From<EncodeError> for std::io::Error {
    fn from(error: EncodeError) -> std::io::Error {
        use std::io::{Error, ErrorKind};

        match error {
            EncodeError::Pledge(refusal) => Error::new(ErrorKind::InvalidInput, refusal),
            EncodeError::ThreadPanicked(panic) => Error::other(panic),
            EncodeError::Defect(message) => Error::other(message),
        }
    }
}

/// What is left of a flush or a frame's end after a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Step {
    /// Nothing: the request is done.
    Done,
    /// Output is pending; the request goes on at the next call, once it is taken.
    OutputPending,
}

/// What a write took.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Intake {
    /// This many bytes of the data, at least one of a non-empty data.
    Taken(usize),
    /// None yet: the buffer is full and its blocks are being written; output is pending,
    /// and the same data is given again once it is taken.
    OutputPending,
}

/// The streaming encoder's state, shared by the `Write` and the `Read` adapters.
#[derive(Debug)]
pub(crate) struct EncodingEngine<'dictionary> {
    compressor: Compressor,
    /// What every frame starts from, if anything.
    dictionary: Option<&'dictionary EncoderDictionary>,
    pledged_bytes: Option<u64>,
    /// The dictionary's content, then the frame's, less what left the window.
    buffer: Vec<u8>,
    buffer_limit_bytes: usize,
    next_block_start: usize,
    /// `None` while the frame has not started: its whole input is in the buffer.
    writer: Option<FrameWriter>,
    /// The jobs of a frame that threads share, and the threads, kept from frame to frame.
    jobs: Option<JobsInProgress>,
    /// The job that a flush stopped, whose content so far starts the buffer.
    open_job: Option<OpenJob>,
    /// Whether that job is still among those under way, and the buffer with it.
    is_open_job_away: bool,
    /// Whether the job that ends the frame is among them.
    has_handed_over_the_end: bool,
    frame_input_bytes: u64,
    /// XXH64 of the frame's input, from the start of the frame on.
    hasher: Xxh64,
    output: Vec<u8>,
    taken_output_bytes: usize,
}

impl<'dictionary> EncodingEngine<'dictionary> {
    /// An engine writing frames with `settings`, from `dictionary` if one is given; no size is
    /// promised.
    pub(crate) fn new(
        settings: FrameSettings,
        dictionary: Option<&'dictionary EncoderDictionary>,
    ) -> EncodingEngine<'dictionary> {
        EncodingEngine {
            compressor: Compressor::with_settings(settings),
            dictionary,
            pledged_bytes: None,
            buffer: Vec::new(),
            buffer_limit_bytes: buffer_limit(&settings, dictionary, None),
            next_block_start: 0,
            writer: None,
            jobs: None,
            open_job: None,
            is_open_job_away: false,
            has_handed_over_the_end: false,
            frame_input_bytes: 0,
            hasher: Xxh64::new(0),
            output: Vec::new(),
            taken_output_bytes: 0,
        }
    }

    /// Whether the current frame has taken no byte yet: its parameters may still change.
    pub(crate) fn is_between_frames(&self) -> bool {
        self.frame_input_bytes == 0 && !self.has_started()
    }

    /// Whether the frame's header is written, or handed over with its first job.
    fn has_started(&self) -> bool {
        self.writer.is_some() || self.jobs.as_ref().is_some_and(|jobs| !jobs.is_empty())
    }

    /// New settings and promised size for the next frame (between frames only).
    pub(crate) fn reset_frame(&mut self, settings: FrameSettings, pledged_bytes: Option<u64>) {
        if settings != *self.compressor.settings() {
            self.compressor = Compressor::with_settings(settings);
            self.jobs = None;
        }
        self.pledged_bytes = pledged_bytes;
        self.buffer_limit_bytes = buffer_limit(&settings, self.dictionary, pledged_bytes);
    }

    /// Compressed bytes not yet taken.
    pub(crate) fn pending_output(&self) -> &[u8] {
        self.output
            .get(self.taken_output_bytes..)
            .unwrap_or_default()
    }

    /// Marks `byte_count` pending bytes as taken.
    pub(crate) fn take_output(&mut self, byte_count: usize) {
        self.taken_output_bytes = self
            .taken_output_bytes
            .saturating_add(byte_count)
            .min(self.output.len());
        if self.taken_output_bytes == self.output.len() {
            self.output.clear();
            self.taken_output_bytes = 0;
        }
    }

    /// The input held before a frame starts.
    pub(crate) fn input_buffer_bytes(&self) -> usize {
        self.buffer_limit_bytes
            .saturating_sub(content_bytes_of(self.dictionary))
    }

    /// The capacity of the buffers that grow with the stream: input and output, those of the
    /// jobs under way included.
    pub(crate) fn buffer_capacity_bytes(&self) -> usize {
        let job_bytes = self.jobs.as_ref().map_or(0, JobsInProgress::held_bytes);
        self.buffer
            .capacity()
            .saturating_add(self.output.capacity())
            .saturating_add(job_bytes)
    }

    /// Takes the start of `data` into the frame: as much as the buffer holds once the
    /// blocks it can write are written and the window has slid. Returns the bytes taken
    /// (at least one for a non-empty `data`), or [`Intake::OutputPending`] while the
    /// blocks of a full buffer are written within the output budget.
    ///
    /// # Errors
    ///
    /// [`PledgeError::Exceeded`] when `data` would pass the promised size; a slide that
    /// left no room, a defect of this library, reported rather than looped on.
    pub(crate) fn write(&mut self, data: &[u8]) -> Result<Intake, EncodeError> {
        if data.is_empty() {
            return Ok(Intake::Taken(0));
        }
        self.check_pledge_on_write(data.len())?;
        if self.is_open_job_away {
            self.collect_blocks(Wait::UntilFinished)?;
            return Ok(Intake::OutputPending);
        }
        self.begin_with_dictionary();
        if self.buffer.len() >= self.buffer_limit_bytes {
            let step = self.make_room()?;
            if step == Step::OutputPending {
                return Ok(Intake::OutputPending);
            }
        }
        let room_bytes = self.buffer_limit_bytes.saturating_sub(self.buffer.len());
        if room_bytes == 0 {
            let message = format!(
                "streaming writer: no room in a buffer of {} bytes after its slide",
                self.buffer_limit_bytes
            );
            return Err(EncodeError::Defect(message));
        }
        let taken = data.get(..room_bytes.min(data.len())).unwrap_or_default();
        self.reserve_within_limit(taken.len());
        self.buffer.extend_from_slice(taken);
        if self.has_started() {
            self.hasher.update(taken);
        }
        let taken_wide = u64::try_from(taken.len()).unwrap_or(u64::MAX);
        self.frame_input_bytes = self.frame_input_bytes.saturating_add(taken_wide);
        Ok(Intake::Taken(taken.len()))
    }

    /// Puts the dictionary's content at the start of the buffer of a frame that has nothing yet.
    fn begin_with_dictionary(&mut self) {
        let Some(dictionary) = self.dictionary else {
            return;
        };
        if self.is_between_frames() && self.buffer.is_empty() {
            self.buffer.extend_from_slice(dictionary.content());
            self.next_block_start = self.buffer.len();
        }
    }

    /// Grows the buffer for `added_bytes` more, doubling for an amortized cost but never
    /// past its limit: a short stream holds little, a long one its limit, not twice it.
    fn reserve_within_limit(&mut self, added_bytes: usize) {
        let needed_bytes = self.buffer.len().saturating_add(added_bytes);
        if needed_bytes <= self.buffer.capacity() {
            return;
        }
        let doubled_bytes = self.buffer.capacity().saturating_mul(2);
        let target_bytes = doubled_bytes
            .max(needed_bytes)
            .min(self.buffer_limit_bytes.max(needed_bytes));
        self.buffer.reserve_exact(target_bytes - self.buffer.len());
    }

    fn check_pledge_on_write(&self, data_bytes: usize) -> Result<(), EncodeError> {
        let Some(pledged_bytes) = self.pledged_bytes else {
            return Ok(());
        };
        let data_wide = u64::try_from(data_bytes).unwrap_or(u64::MAX);
        let given_bytes = self.frame_input_bytes.saturating_add(data_wide);
        if given_bytes > pledged_bytes {
            let refusal = PledgeError::Exceeded {
                pledged_bytes,
                given_bytes,
            };
            return Err(EncodeError::Pledge(refusal));
        }
        Ok(())
    }

    /// The buffer is full: starts the frame if needed, writes the blocks the one-shot
    /// path would cut within the output budget, and once they are all written drops the
    /// bytes that left the window.
    fn make_room(&mut self) -> Result<Step, EncodeError> {
        match self.job_sizes() {
            Some(sizes) => self.hand_over_job(sizes, JobEnd::FrameGoesOn),
            None => self.write_batch(StreamBatch::WholeBlocks),
        }
    }

    /// How the frame is cut into jobs, when it is.
    fn job_sizes(&self) -> Option<JobSizes> {
        let content = content_of(self.pledged_bytes);
        self.compressor.settings().job_sizes(content)
    }

    /// Hands the content of the buffer over to the threads, and starts the next buffer with the
    /// history of the next job. The results already there are given first, and one is waited for
    /// when the threads have as many jobs as they may hold ([`Step::OutputPending`]: the job is
    /// not taken yet).
    fn hand_over_job(&mut self, sizes: JobSizes, end: JobEnd) -> Result<Step, EncodeError> {
        if self.collect_blocks(Wait::Never)? == Step::OutputPending {
            return Ok(Step::OutputPending);
        }
        if self.jobs.as_ref().is_some_and(JobsInProgress::is_full) {
            return self.collect_blocks(Wait::UntilFinished);
        }
        let settings = *self.compressor.settings();
        let mut jobs = self
            .jobs
            .take()
            .unwrap_or_else(|| JobsInProgress::new(settings));
        let next_buffer = match end {
            JobEnd::FrameGoesOn => self.history_of_next_job(jobs.empty_buffer(), sizes),
            JobEnd::FrameEnds => jobs.empty_buffer(),
            JobEnd::JobGoesOn => Vec::new(),
        };
        self.is_open_job_away = end == JobEnd::JobGoesOn;
        let next_block_start = next_buffer.len();
        let mut input = JobInput {
            buffer: core::mem::replace(&mut self.buffer, next_buffer),
            history_bytes: core::mem::replace(&mut self.next_block_start, next_block_start),
            start: StreamJobStart::Overlap,
            end,
            open: self.open_job.take(),
        };
        if jobs.is_empty() {
            input.start = self.start_of_frame();
            let frame = self.begin_shared_frame(&input);
            jobs.add_first(frame, input, &mut self.compressor);
        } else {
            jobs.add(input, &mut self.compressor);
        }
        self.jobs = Some(jobs);
        Ok(Step::Done)
    }

    /// Starts `next_buffer`, empty, with the end of the current one: what the next job looks back
    /// over, before the content to come.
    fn history_of_next_job(&mut self, mut next_buffer: Vec<u8>, sizes: JobSizes) -> Vec<u8> {
        let overlap_start = self.buffer.len().saturating_sub(sizes.overlap_bytes);
        let overlap = self.buffer.get(overlap_start..).unwrap_or_default();
        self.buffer_limit_bytes = overlap.len().saturating_add(sizes.job_bytes);
        next_buffer.reserve_exact(self.buffer_limit_bytes);
        next_buffer.extend_from_slice(overlap);
        next_buffer
    }

    fn start_of_frame(&self) -> StreamJobStart {
        match self.dictionary {
            Some(dictionary) => StreamJobStart::Dictionary(Box::new(dictionary.clone())),
            None => StreamJobStart::Frame,
        }
    }

    /// Settles what the jobs of a frame have in common, from the first one: the search of its far
    /// matches. The content so far is hashed.
    fn begin_shared_frame(&mut self, first: &JobInput) -> SharedByJobs {
        let first_content = first.buffer.get(first.history_bytes..).unwrap_or_default();
        self.hasher.update(first_content);
        let settings = *self.compressor.settings();
        SharedByJobs {
            content: content_of(self.pledged_bytes),
            far_match_turns: settings.far_match_turns().map(Arc::new),
        }
    }

    /// Puts the blocks of the next job in order in the output; [`Step::Done`] when there are
    /// none to put.
    fn collect_blocks(&mut self, wait: Wait) -> Result<Step, EncodeError> {
        let Some(jobs) = &mut self.jobs else {
            return Ok(Step::Done);
        };
        let Some(result) = jobs.collect(wait).map_err(EncodeError::ThreadPanicked)? else {
            return Ok(Step::Done);
        };
        let JobResult {
            blocks,
            to_go_on_with,
        } = result;
        if let Some((open_job, buffer)) = to_go_on_with {
            self.next_block_start = buffer.len();
            self.buffer = buffer;
            self.open_job = Some(open_job);
            self.is_open_job_away = false;
        }
        if self.taken_output_bytes == self.output.len() {
            self.taken_output_bytes = 0;
            jobs.reuse_output(core::mem::replace(&mut self.output, blocks));
        } else {
            self.output.extend_from_slice(&blocks);
            jobs.reuse_output(blocks);
        }
        Ok(Step::OutputPending)
    }

    /// Hands over what the buffer holds, then gives the blocks of every job, one at a time;
    /// [`Step::Done`] once all are given.
    fn complete_jobs(&mut self, sizes: JobSizes, end: JobEnd) -> Result<Step, EncodeError> {
        if self.is_open_job_away {
            return self.collect_blocks(Wait::UntilFinished);
        }
        if self.is_buffer_to_hand_over(end) {
            let step = self.hand_over_job(sizes, end)?;
            if step == Step::OutputPending {
                return Ok(step);
            }
            self.has_handed_over_the_end = end == JobEnd::FrameEnds;
        }
        self.collect_blocks(Wait::UntilFinished)?;
        let is_collected = self.jobs.as_ref().is_none_or(JobsInProgress::is_collected);
        Ok(if is_collected {
            Step::Done
        } else {
            Step::OutputPending
        })
    }

    /// Whether a job is still to be made of the buffer: of any content not handed over, and of
    /// an empty one when it must end the frame.
    fn is_buffer_to_hand_over(&self, end: JobEnd) -> bool {
        match end {
            JobEnd::JobGoesOn | JobEnd::FrameGoesOn => self.buffer.len() > self.next_block_start,
            JobEnd::FrameEnds => !self.has_handed_over_the_end,
        }
    }

    /// Writes the blocks `batch` asks for, within the output budget. The frame is started first if it
    /// was not. The window slides once the blocks of a full buffer are written, and not at a flush: a
    /// slide goes through the whole buffer and the finder's tables, however little a flush wrote.
    fn write_batch(&mut self, batch: StreamBatch) -> Result<Step, EncodeError> {
        let writer = self.started_writer();
        let (writer, next_block_start, progress) =
            writer.write_blocks(&self.buffer, self.next_block_start, batch, &mut self.output);
        self.next_block_start = next_block_start;
        if progress == BatchProgress::Partial {
            self.writer = Some(writer);
            return Ok(Step::OutputPending);
        }
        let is_buffer_full = self.buffer.len() >= self.buffer_limit_bytes;
        let writer = if is_buffer_full {
            self.slide(writer)?
        } else {
            writer
        };
        self.writer = Some(writer);
        Ok(Step::Done)
    }

    /// The frame's writer, the frame started first if it was not (its size promised, or
    /// unknown), the input so far hashed.
    fn started_writer(&mut self) -> FrameWriter {
        if let Some(writer) = self.writer.take() {
            return writer;
        }
        let content = content_of(self.pledged_bytes);
        let history_bytes = content_bytes_of(self.dictionary);
        let frame_input = self.buffer.get(history_bytes..).unwrap_or_default();
        self.hasher.update(frame_input);
        match self.dictionary {
            None => self
                .compressor
                .start_frame(&self.buffer, content, &mut self.output),
            Some(dictionary) => {
                let history_frame = dictionary.history_frame(&self.buffer);
                self.compressor
                    .start_frame_after_history(&history_frame, content, &mut self.output)
            }
        }
    }

    /// Drops the bytes before the window that the next block may reach back to, in a
    /// multiple of the finder's ring, its tables slid first.
    fn slide(&mut self, writer: FrameWriter) -> Result<FrameWriter, EncodeError> {
        let content = content_of(self.pledged_bytes);
        let dictionary_bytes = content_bytes_of(self.dictionary);
        let settings = self.compressor.settings();
        let window_bytes = settings.window_bytes(content, dictionary_bytes);
        let removed_bytes = writer.removable_bytes(self.next_block_start, window_bytes);
        if removed_bytes == 0 {
            return Ok(writer);
        }
        let (writer, slid) = writer.slide(&self.buffer, removed_bytes);
        if let Err(refusal) = slid {
            // The amounts are chosen within the finder's rules: a refusal is a defect of
            // this library, reported rather than written past.
            let message = format!(
                "streaming writer: the finder refused a slide of {removed_bytes} bytes ({refusal:?})"
            );
            return Err(EncodeError::Defect(message));
        }
        self.buffer.drain(..removed_bytes);
        self.next_block_start -= removed_bytes;
        Ok(writer)
    }

    /// Ends the current block (`ZSTD_e_flush`): everything taken so far becomes
    /// decodable once the call returns [`Step::Done`]. Nothing to do before the frame's
    /// first byte.
    pub(crate) fn flush(&mut self) -> Result<Step, EncodeError> {
        if self.is_between_frames() {
            return Ok(Step::Done);
        }
        match self.job_sizes() {
            Some(sizes) => self.complete_jobs(sizes, self.end_of_flushed_job()),
            None => self.write_batch(StreamBatch::Flush),
        }
    }

    /// A job stopped by a flush goes on after it, unless it has all its content.
    fn end_of_flushed_job(&self) -> JobEnd {
        if self.buffer.len() < self.buffer_limit_bytes {
            JobEnd::JobGoesOn
        } else {
            JobEnd::FrameGoesOn
        }
    }

    /// Ends the frame (`ZSTD_e_end`): the one-shot frame of the buffer if the frame has
    /// not started, its last blocks and checksum otherwise, within the output budget
    /// ([`Step::OutputPending`] until the last block is written). The next byte starts a
    /// new frame, without a promised size.
    ///
    /// # Errors
    ///
    /// [`PledgeError::NotReached`] when the frame ends before its promised size.
    pub(crate) fn finish(&mut self) -> Result<Step, EncodeError> {
        if let Some(pledged_bytes) = self.pledged_bytes
            && self.frame_input_bytes != pledged_bytes
        {
            let refusal = PledgeError::NotReached {
                pledged_bytes,
                given_bytes: self.frame_input_bytes,
            };
            return Err(EncodeError::Pledge(refusal));
        }
        match self.writer.take() {
            None if self.has_started() => {
                if self.write_last_jobs()? == Step::OutputPending {
                    return Ok(Step::OutputPending);
                }
            }
            None => self.write_one_shot_frame(),
            Some(writer) => {
                if self.write_last_blocks(writer) == Step::OutputPending {
                    return Ok(Step::OutputPending);
                }
            }
        }
        self.buffer.clear();
        self.next_block_start = 0;
        self.frame_input_bytes = 0;
        self.hasher = Xxh64::new(0);
        // The promise held for this frame only; the compressor keeps its tables for the
        // next frame, as the C library keeps its context.
        self.pledged_bytes = None;
        self.buffer_limit_bytes = buffer_limit(self.compressor.settings(), self.dictionary, None);
        Ok(Step::Done)
    }

    fn write_one_shot_frame(&mut self) {
        self.begin_with_dictionary();
        if self.pending_output().is_empty() {
            let mut output = core::mem::take(&mut self.output);
            self.compress_buffer_into(&mut output);
            self.output = output;
            self.taken_output_bytes = 0;
            return;
        }
        let mut frame = Vec::new();
        self.compress_buffer_into(&mut frame);
        self.output.extend_from_slice(&frame);
    }

    /// The frame of the whole buffer, written to `frame` (cleared first).
    fn compress_buffer_into(&mut self, frame: &mut Vec<u8>) {
        match self.dictionary {
            None => self.compressor.compress_into(&self.buffer, frame),
            Some(dictionary) => {
                let history_frame = dictionary.history_frame(&self.buffer);
                // No statistics asked for: none given back.
                let _no_statistics =
                    self.compressor
                        .compress_after_history(&history_frame, frame, None);
            }
        }
    }

    /// Writes the frame's last blocks within the output budget, then its checksum; the
    /// writer is kept while blocks are left.
    fn write_last_blocks(&mut self, writer: FrameWriter) -> Step {
        let (writer, next_block_start, progress) = writer.write_blocks(
            &self.buffer,
            self.next_block_start,
            StreamBatch::End,
            &mut self.output,
        );
        self.next_block_start = next_block_start;
        if progress == BatchProgress::Partial {
            self.writer = Some(writer);
            return Step::OutputPending;
        }
        self.write_checksum();
        self.compressor.end_frame(writer);
        Step::Done
    }

    /// Writes the blocks of the jobs left, the last of which ends the frame, then its checksum.
    fn write_last_jobs(&mut self) -> Result<Step, EncodeError> {
        if let Some(sizes) = self.job_sizes()
            && self.complete_jobs(sizes, JobEnd::FrameEnds)? == Step::OutputPending
        {
            return Ok(Step::OutputPending);
        }
        self.write_checksum();
        self.has_handed_over_the_end = false;
        if let Some(jobs) = &mut self.jobs {
            jobs.end_frame();
        }
        Ok(Step::Done)
    }

    fn write_checksum(&mut self) {
        if self.compressor.settings().checksum == ChecksumOption::Included {
            let checksum = checksum_of_hash(self.hasher.digest());
            self.output.extend(checksum.to_le_bytes());
        }
    }
}

/// What the buffer holds for a frame promised `pledged_bytes`, or of unknown size: the
/// dictionary's content and the input.
fn buffer_limit(
    settings: &FrameSettings,
    dictionary: Option<&EncoderDictionary>,
    pledged_bytes: Option<u64>,
) -> usize {
    let content = content_of(pledged_bytes);
    let history_bytes = content_bytes_of(dictionary);
    if let Some(sizes) = settings.job_sizes(content) {
        return sizes.job_bytes.saturating_add(history_bytes);
    }
    settings.stream_buffer_bytes(content, history_bytes)
}

/// The history that a frame starts after.
fn content_bytes_of(dictionary: Option<&EncoderDictionary>) -> usize {
    match dictionary {
        Some(dictionary) => dictionary.content().len(),
        None => NO_HISTORY_BYTES,
    }
}

/// What a started frame knows of its size: the promised size, if any.
fn content_of(pledged_bytes: Option<u64>) -> ContentKnowledge {
    match pledged_bytes {
        Some(pledged) => ContentKnowledge::Known(pledged),
        None => ContentKnowledge::Unknown,
    }
}

/// What a flush leaves in the engine: no byte of the frame tells it.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod tests {
    use std::num::NonZeroUsize;

    use super::{EncodingEngine, Intake, Step};
    use crate::encode::{CompressionLevel, EncoderOptions, FrameSettings};
    use crate::internal_tests::support::inputs::SeededBytes;

    const LINE: &[u8] = b"one line of a log\n";
    const WINDOW_LOG: u32 = 17;

    fn settings(level: i32, threads: usize) -> FrameSettings {
        FrameSettings {
            window_log: Some(WINDOW_LOG),
            threads: NonZeroUsize::new(threads),
            ..FrameSettings::from(EncoderOptions::new(CompressionLevel::new(level).unwrap()))
        }
    }

    fn take_all(engine: &mut EncodingEngine<'_>) {
        engine.take_output(engine.pending_output().len());
    }

    fn write_all(engine: &mut EncodingEngine<'_>, content: &[u8]) {
        let mut left = content;
        while !left.is_empty() {
            if let Intake::Taken(taken_bytes) = engine.write(left).unwrap() {
                left = left.get(taken_bytes..).unwrap();
            }
            take_all(engine);
        }
    }

    fn flush(engine: &mut EncodingEngine<'_>) {
        while engine.flush().unwrap() == Step::OutputPending {
            take_all(engine);
        }
        take_all(engine);
    }

    /// An engine that has gone past its window, flushed.
    fn engine_past_its_window(settings: FrameSettings) -> EncodingEngine<'static> {
        let mut content = Vec::new();
        SeededBytes::new(1).fill(&mut content, 3 << 20);
        let mut engine = EncodingEngine::new(settings, None);
        write_all(&mut engine, &content);
        flush(&mut engine);
        engine
    }

    /// A slide copies the window and goes through every table: it took a flush of one line more than a
    /// millisecond at level 15.
    #[test]
    fn breaking_a_flush_does_not_slide_the_window() {
        for level in [-1, 1, 3, 5, 9, 13, 16, 19] {
            let mut engine = engine_past_its_window(settings(level, 0));
            let held_bytes = engine.buffer.len();
            for flushed_lines in 1..=3 {
                write_all(&mut engine, LINE);
                flush(&mut engine);
                assert_eq!(
                    engine.buffer.len(),
                    held_bytes + flushed_lines * LINE.len(),
                    "level {level}"
                );
            }
        }
    }

    /// The job that a flush stopped comes back with its buffer, and goes on in it.
    #[test]
    fn inverse_a_flushed_job_goes_on_in_its_buffer() {
        for (level, threads) in [(1, 1), (3, 2), (9, 1), (16, 2)] {
            let mut engine = engine_past_its_window(settings(level, threads));
            let held_bytes = engine.buffer.len();
            assert!(engine.open_job.is_some());
            write_all(&mut engine, LINE);
            flush(&mut engine);
            assert_eq!(
                engine.buffer.len(),
                held_bytes + LINE.len(),
                "level {level}"
            );
            assert!(engine.open_job.is_some());
        }
    }

    /// A buffer flushed when it is full makes room for what follows.
    #[test]
    fn derived_a_full_buffer_makes_room_after_a_flush() {
        for (level, threads) in [(1, 0), (3, 0), (9, 0), (19, 0), (1, 1), (9, 2)] {
            let mut engine = engine_past_its_window(settings(level, threads));
            let room_bytes = engine.buffer_limit_bytes - engine.buffer.len();
            write_all(&mut engine, &vec![7; room_bytes]);
            assert_eq!(engine.buffer.len(), engine.buffer_limit_bytes);
            flush(&mut engine);
            assert!(
                engine.buffer.len() < engine.buffer_limit_bytes,
                "level {level}"
            );
            write_all(&mut engine, LINE);
        }
    }
}
