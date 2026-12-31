// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The jobs of a stream, compressed on threads of their own while the input goes on arriving.
//!
//! Each job owns its input: the end of the content before it, then its own. The engine hands a
//! job over when the next byte comes, and collects the results in order. A thread more than the
//! jobs at hand is never started, and no more than [`JobsInProgress::is_full`] allows are held at
//! once: the memory follows the number of threads, not the stream. A job that a flush stopped comes
//! back with its blocks, and is handed over again with the content that follows.

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::dictionary_encode::EncoderDictionary;
use crate::encode::jobs::{Job, JobEnd, JobStart};
use crate::encode::{Compressor, ContentKnowledge, FrameSettings, FrameWriter};
use crate::frame_info::compress_bound;
use crate::long_distance::FarMatchTurns;
use crate::shared::{Arc, Lock};
#[cfg(feature = "std")]
use crate::workers::panic_message;
use crate::workers::{Outcome, Task, ThreadPool};

pub(super) use crate::workers::Wait;

/// A thread that compressed a part of a stream panicked: a defect of this library. The stream
/// cannot go on, and every later call gives this error again.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThreadPanicked {
    /// The job the thread was at, counted from the start of the frame. For a file made of several frames at once
    /// ([`seekable::Writer`](crate::seekable::Writer)), the frame, counted from the start of the file.
    pub job: usize,
    /// What it panicked with, when it is a text.
    pub message: String,
}

impl fmt::Display for ThreadPanicked {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "a compressing thread panicked at job {}: {}",
            self.job, self.message
        )
    }
}

impl core::error::Error for ThreadPanicked {}

/// What a job of a stream starts from ([`JobStart`]).
pub(super) enum StreamJobStart {
    Frame,
    Dictionary(Box<EncoderDictionary>),
    Overlap,
}

/// The search of the far matches of a stream, which keeps a copy of the window: the buffers of the
/// jobs hold more than their content, and serve again as soon as they are over.
pub(super) type Turns = FarMatchTurns<Vec<u8>>;

/// The part of a frame that a job is made of.
pub(super) struct JobInput {
    /// The history the job may reach, then its content.
    pub(super) buffer: Vec<u8>,
    pub(super) history_bytes: usize,
    pub(super) start: StreamJobStart,
    pub(super) end: JobEnd,
    /// The job itself, when a flush stopped it: its content so far is then history.
    pub(super) open: Option<OpenJob>,
}

/// What the next blocks of a job that a flush stopped are written with.
pub(super) type OpenJob = Box<FrameWriter>;

/// What became of a job.
pub(super) struct JobResult {
    pub(super) blocks: Vec<u8>,
    /// The job and its buffer, if a flush stopped it.
    pub(super) to_go_on_with: Option<(OpenJob, Vec<u8>)>,
}

/// What the jobs of a frame have in common.
#[derive(Clone)]
pub(super) struct SharedByJobs {
    pub(super) content: ContentKnowledge,
    /// The search of the far matches of the frame, when they are asked for.
    pub(super) far_match_turns: Option<Arc<Turns>>,
}

/// A job that owns what it reads.
struct StreamJob {
    frame: SharedByJobs,
    /// Its place among the jobs of the frame.
    index: usize,
    input: JobInput,
    /// The job as a flush left it: the one before, until this part is written, then the one after it.
    open: Lock<Option<OpenJob>>,
}

impl Task for StreamJob {
    fn run(&self, compressor: &mut Compressor, output: &mut Vec<u8>) {
        let JobInput {
            buffer,
            history_bytes,
            start,
            end,
            open: _,
        } = &self.input;
        let start = match start {
            StreamJobStart::Frame => JobStart::Frame,
            StreamJobStart::Dictionary(dictionary) => {
                JobStart::Dictionary(dictionary.history_frame(buffer))
            }
            StreamJobStart::Overlap => JobStart::Overlap,
        };
        let content = buffer.get(*history_bytes..).unwrap_or_default();
        let far_match_turns = self.frame.far_match_turns.as_ref();
        let far_matches = far_match_turns.map(|turns| turns.find(self.index, content));
        let job = Job {
            content: self.frame.content,
            buffer,
            history_bytes: *history_bytes,
            start,
            end: *end,
            far_matches: far_matches.as_deref().unwrap_or_default(),
        };
        let open = self.open.hold().take();
        let written = compressor.write_job(&job, open.map(|open| *open), output);
        match end {
            JobEnd::JobGoesOn => *self.open.hold() = Some(Box::new(written)),
            JobEnd::FrameGoesOn | JobEnd::FrameEnds => compressor.end_frame(written),
        }
    }

    fn output_bytes(&self) -> usize {
        let content_bytes = self
            .input
            .buffer
            .len()
            .saturating_sub(self.input.history_bytes);
        compress_bound(content_bytes)
    }
}

/// A frame whose jobs are under way.
pub(super) struct JobsInProgress {
    pool: ThreadPool<StreamJob>,
    most_threads: usize,
    /// Set by the first job of the frame.
    frame: Option<SharedByJobs>,
    added_count: usize,
    collected_count: usize,
    /// The capacity of the input of each job not yet collected.
    input_bytes: VecDeque<usize>,
    /// Buffers of jobs that are over.
    spare_buffers: Vec<Vec<u8>>,
    failure: Option<ThreadPanicked>,
}

impl fmt::Debug for JobsInProgress {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("JobsInProgress")
            .field("threads", &self.pool.thread_count())
            .field("added_count", &self.added_count)
            .field("collected_count", &self.collected_count)
            .finish_non_exhaustive()
    }
}

impl JobsInProgress {
    /// The jobs of the frames written with `settings`, whose threads are the most there will be.
    pub(super) fn new(settings: FrameSettings) -> JobsInProgress {
        JobsInProgress {
            pool: ThreadPool::new(settings),
            most_threads: settings.threads.map_or(0, usize::from),
            frame: None,
            added_count: 0,
            collected_count: 0,
            input_bytes: VecDeque::new(),
            spare_buffers: Vec::new(),
            failure: None,
        }
    }

    /// Whether no job of the frame was handed over yet.
    pub(super) fn is_empty(&self) -> bool {
        self.added_count == 0
    }

    /// Whether every job handed over was collected.
    pub(super) fn is_collected(&self) -> bool {
        self.collected_count == self.added_count
    }

    /// Whether each thread has a job and another waits: the next one is not taken before a
    /// result is.
    pub(super) fn is_full(&self) -> bool {
        self.input_bytes.len() > self.most_threads
    }

    /// Hands the first job of `frame` over, as [`JobsInProgress::add`] the others.
    pub(super) fn add_first(
        &mut self,
        frame: SharedByJobs,
        input: JobInput,
        compressor: &mut Compressor,
    ) {
        self.frame = Some(frame);
        self.add(input, compressor);
    }

    /// Hands a job over to the threads, or does it with `compressor` when there is none.
    pub(super) fn add(&mut self, mut input: JobInput, compressor: &mut Compressor) {
        let Some(frame) = &self.frame else {
            debug_assert!(false, "a job before the first of its frame");
            return;
        };
        self.input_bytes.push_back(input.buffer.capacity());
        let job = StreamJob {
            frame: frame.clone(),
            index: self.added_count,
            open: Lock::new(input.open.take()),
            input,
        };
        self.pool.add(job.index, job, self.most_threads, compressor);
        self.added_count += 1;
    }

    /// What became of the next job in order, or `None` when there is no such job, or it is not
    /// over and `wait` says not to wait.
    ///
    /// # Errors
    ///
    /// [`ThreadPanicked`], at this call and at every later one.
    pub(super) fn collect(&mut self, wait: Wait) -> Result<Option<JobResult>, ThreadPanicked> {
        if let Some(failure) = &self.failure {
            return Err(failure.clone());
        }
        if self.is_collected() {
            return Ok(None);
        }
        let index = self.collected_count;
        let Some(finished) = self.pool.collect(index, wait) else {
            return Ok(None);
        };
        self.collected_count += 1;
        self.input_bytes.pop_front();
        let open = finished.task.open.hold().take();
        let mut buffer = finished.task.input.buffer;
        let to_go_on_with = if let Some(open) = open {
            Some((open, buffer))
        } else {
            buffer.clear();
            self.spare_buffers.push(buffer);
            None
        };
        match finished.outcome {
            Outcome::Written(blocks) => Ok(Some(JobResult {
                blocks,
                to_go_on_with,
            })),
            #[cfg(feature = "std")]
            Outcome::Panicked(cause) => {
                self.pool.board.abandon();
                let failure = ThreadPanicked {
                    job: index,
                    message: panic_message(cause.as_ref()),
                };
                self.failure = Some(failure.clone());
                Err(failure)
            }
        }
    }

    /// An empty buffer for the input of a job.
    pub(super) fn empty_buffer(&mut self) -> Vec<u8> {
        self.spare_buffers.pop().unwrap_or_default()
    }

    /// Gives back a buffer whose blocks were written out.
    pub(super) fn reuse_output(&mut self, output: Vec<u8>) {
        self.pool.board.reuse(output);
    }

    /// Makes ready for the next frame, the threads and the buffers kept.
    pub(super) fn end_frame(&mut self) {
        self.frame = None;
        self.added_count = 0;
        self.collected_count = 0;
    }

    /// The capacity of every buffer of the jobs, each counted once: the inputs of those under way,
    /// their outputs, the spare ones, and what the far matches reach.
    pub(super) fn held_bytes(&self) -> usize {
        let spare_bytes: usize = self.spare_buffers.iter().map(Vec::capacity).sum();
        let input_bytes: usize = self.input_bytes.iter().sum();
        let far_match_turns = self
            .frame
            .as_ref()
            .and_then(|frame| frame.far_match_turns.as_ref());
        let far_bytes = far_match_turns.map_or(0, |turns| turns.held_bytes());
        spare_bytes
            .saturating_add(input_bytes)
            .saturating_add(far_bytes)
            .saturating_add(self.pool.board.output_bytes())
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod tests {
    use std::io::Write;
    use std::num::NonZeroUsize;

    use super::{JobInput, JobsInProgress, SharedByJobs, StreamJobStart, ThreadPanicked, Wait};
    use crate::encode::jobs::JobEnd;
    use crate::encode::jobs::panicking::PANICKING_CONTENT;
    use crate::encode::{
        CompressionLevel, Compressor, ContentKnowledge, EncoderOptions, FrameSettings,
    };
    use crate::parameters::{
        CompressionParameter, CompressionParameters, compress_with_parameters,
    };
    use crate::stream::{thread_panic_of, write};

    /// The job of a stream at level 1: two windows, and at least two mebibytes.
    const LEVEL_ONE_JOB_BYTES: usize = 1 << 21;

    fn input(content: &[u8], start: StreamJobStart, end: JobEnd) -> JobInput {
        JobInput {
            buffer: content.to_vec(),
            history_bytes: 0,
            start,
            end,
            open: None,
        }
    }

    /// A frame at level 1 begun with `first`, in jobs that `most_threads` do at most.
    fn frame_begun_with(first: &[u8], most_threads: usize) -> (JobsInProgress, Compressor) {
        let settings = FrameSettings {
            threads: NonZeroUsize::new(most_threads),
            ..FrameSettings::from(EncoderOptions::new(CompressionLevel::FASTEST))
        };
        let mut jobs = JobsInProgress::new(settings);
        let mut compressor = Compressor::with_settings(settings);
        let frame = SharedByJobs {
            content: ContentKnowledge::Unknown,
            far_match_turns: None,
        };
        let first = input(first, StreamJobStart::Frame, JobEnd::FrameGoesOn);
        jobs.add_first(frame, first, &mut compressor);
        (jobs, compressor)
    }

    fn middle(content: &[u8]) -> JobInput {
        input(content, StreamJobStart::Overlap, JobEnd::FrameGoesOn)
    }

    fn level_one(threads: usize) -> CompressionParameters {
        let mut parameters = CompressionParameters::new(CompressionLevel::FASTEST);
        let threads = NonZeroUsize::new(threads);
        parameters
            .set(CompressionParameter::Threads(threads))
            .unwrap();
        parameters
    }

    fn counted_lines(byte_count: usize) -> Vec<u8> {
        let mut lines: Vec<u8> = (0..byte_count / 12)
            .flat_map(|line| format!("line {line:06}\n").into_bytes())
            .collect();
        lines.truncate(byte_count);
        lines
    }

    #[test]
    fn passing_the_blocks_come_in_the_order_of_the_jobs() {
        // The first job takes the longest: the others end before it.
        let contents = [
            counted_lines(400_000),
            vec![1; 10],
            vec![2; 10],
            vec![3; 10],
        ];
        let (mut jobs, mut compressor) = frame_begun_with(&contents[0], 4);
        jobs.add(middle(&contents[1]), &mut compressor);
        jobs.add(middle(&contents[2]), &mut compressor);
        let last = input(&contents[3], StreamJobStart::Overlap, JobEnd::FrameEnds);
        jobs.add(last, &mut compressor);
        let mut frame = Vec::new();
        while let Some(result) = jobs.collect(Wait::UntilFinished).unwrap() {
            frame.extend(result.blocks);
        }
        assert!(jobs.is_collected());
        let checksum = crate::decode::content_checksum(&contents.concat());
        frame.extend(checksum.to_le_bytes());
        let limits = crate::limits::DecoderLimits::for_output(1 << 20);
        let given_back = crate::decode::decompress(&frame, &limits, None).unwrap();
        assert!(given_back == contents.concat());
    }

    /// The third job of a stream panics: the error names it, comes back at every later call, and
    /// neither the calls nor the end of the encoder wait for the jobs after it.
    #[test]
    fn breaking_a_thread_that_panics_gives_its_error_from_then_on() {
        let mut content = counted_lines(5 * LEVEL_ONE_JOB_BYTES);
        let third_job = 2 * LEVEL_ONE_JOB_BYTES;
        content[third_job..third_job + PANICKING_CONTENT.len()].copy_from_slice(PANICKING_CONTENT);
        let expected = ThreadPanicked {
            job: 2,
            message: "asked for by a test".to_owned(),
        };
        for threads in [1, 3] {
            let mut encoder = write::Encoder::with_parameters(Vec::new(), &level_one(threads));
            let refusal = encoder
                .write_all(&content)
                .and_then(|()| encoder.flush())
                .unwrap_err();
            assert_eq!(thread_panic_of(&refusal), Some(&expected));
            let again = encoder.flush().unwrap_err();
            assert_eq!(thread_panic_of(&again), Some(&expected));
            let at_the_end = encoder.finish().unwrap_err();
            assert_eq!(thread_panic_of(&at_the_end), Some(&expected));
        }
    }

    /// Where the system gives no thread, the caller's does the jobs: the blocks are the same.
    #[test]
    fn neutral_without_any_thread_the_caller_does_the_jobs() {
        let content = counted_lines(300_000);
        let mut blocks_by_threads = Vec::new();
        for most_threads in [0, 2] {
            let (mut jobs, mut compressor) = frame_begun_with(&content, most_threads);
            for _ in 0..2 {
                jobs.add(middle(&content), &mut compressor);
            }
            assert_eq!(jobs.pool.threads.is_empty(), most_threads == 0);
            let mut blocks = Vec::new();
            while let Some(result) = jobs.collect(Wait::UntilFinished).unwrap() {
                blocks.push(result.blocks);
            }
            blocks_by_threads.push(blocks);
        }
        assert_eq!(blocks_by_threads[0], blocks_by_threads[1]);
        assert_eq!(blocks_by_threads[0].len(), 3);
    }

    /// An encoder dropped in the middle of a frame lets its threads go: the drop returns.
    #[test]
    fn inverse_an_encoder_dropped_in_a_frame_ends_its_threads() {
        let content = counted_lines(4 * LEVEL_ONE_JOB_BYTES);
        let mut encoder = write::Encoder::with_parameters(Vec::new(), &level_one(4));
        encoder.write_all(&content).unwrap();
        drop(encoder);
        let (jobs, _) = frame_begun_with(b"ended", 3);
        let board = std::sync::Arc::clone(&jobs.pool.board);
        drop(jobs);
        assert_eq!(std::sync::Arc::strong_count(&board), 1);
    }

    /// Frame after frame, an encoder keeps its threads and its buffers, and writes what a new one
    /// writes.
    #[test]
    fn derived_the_threads_and_the_buffers_serve_from_frame_to_frame() {
        let content = counted_lines(3 * LEVEL_ONE_JOB_BYTES + 5);
        let parameters = level_one(2);
        let expected = compress_with_parameters(&content, &parameters);
        let mut encoder = crate::stream::raw::Encoder::with_parameters(&parameters);
        let mut output = vec![0; expected.len() + 100];
        for _ in 0..3 {
            let pledged_bytes = u64::try_from(content.len()).unwrap();
            encoder
                .set_pledged_source_size(Some(pledged_bytes))
                .unwrap();
            let taken = encoder.run(&content, &mut output).unwrap();
            assert_eq!(taken.bytes_read, content.len());
            let ended = encoder.finish(&mut output[taken.bytes_written..]).unwrap();
            assert_eq!(ended.completion, crate::stream::raw::Completion::Complete);
            let frame_bytes = taken.bytes_written + ended.bytes_written;
            assert!(output[..frame_bytes] == expected);
        }
    }
}
