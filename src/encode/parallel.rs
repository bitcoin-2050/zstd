// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! A whole content compressed in jobs by several threads, the calling one among them.
//!
//! The threads borrow the content and are gone when the call returns. When the system refuses
//! one, those that did start share its part: the frame is the same.

use alloc::boxed::Box;
use alloc::vec::Vec;

use super::jobs::{Job, JobEnd, JobSizes, JobStart};
use super::{ChecksumOption, Compressor, ContentKnowledge, HistoryFrame};
use crate::decode::content_checksum;
use crate::long_distance::FarMatchTurns;
use crate::workers::{Board, Outcome, Task};

/// The content of a frame, given whole.
#[derive(Clone, Copy)]
pub(super) enum FrameSource<'frame> {
    Alone(&'frame [u8]),
    /// After a dictionary's content.
    AfterHistory(HistoryFrame<'frame>),
    /// After an older version of it.
    AfterOlder(AfterOlder<'frame>),
}

/// A content, and the older version that whoever reads the frame has.
#[derive(Clone, Copy)]
pub(super) struct AfterOlder<'frame> {
    pub(super) older: &'frame [u8],
    pub(super) content: &'frame [u8],
    /// The end of the older version, then the content of the first job.
    pub(super) first_buffer: &'frame [u8],
    /// How much of `first_buffer` is of the older version.
    pub(super) older_end_bytes: usize,
}

impl<'frame> FrameSource<'frame> {
    fn content(&self) -> &'frame [u8] {
        match self {
            FrameSource::Alone(content) => content,
            FrameSource::AfterHistory(history_frame) => history_frame
                .buffer
                .get(history_frame.history_bytes..)
                .unwrap_or_default(),
            FrameSource::AfterOlder(newer) => newer.content,
        }
    }
}

/// The far matches of a frame given whole, each content a part of it.
type Turns<'frame> = FarMatchTurns<&'frame [u8]>;

/// What a thread does for a frame.
enum FrameTask<'frame> {
    Blocks(Box<BlocksTask<'frame>>),
    /// The checksum of the whole content, which ends the frame.
    Checksum(&'frame [u8]),
}

/// The blocks of a job, its far matches found first when they are asked for.
struct BlocksTask<'frame> {
    job: Job<'frame>,
    /// Its place among the jobs of the frame.
    index: usize,
    far_match_turns: Option<&'frame Turns<'frame>>,
}

impl Task for FrameTask<'_> {
    fn run(&self, compressor: &mut Compressor, output: &mut Vec<u8>) {
        match self {
            FrameTask::Blocks(task) => {
                let job = &task.job;
                let content = job.own_content();
                let found = task
                    .far_match_turns
                    .map(|turns| turns.find(task.index, content));
                let job = Job {
                    far_matches: found.as_deref().unwrap_or_default(),
                    ..*job
                };
                compressor.compress_job(&job, output);
            }
            FrameTask::Checksum(content) => {
                output.clear();
                output.extend(content_checksum(content).to_le_bytes());
            }
        }
    }

    fn output_bytes(&self) -> usize {
        match self {
            FrameTask::Blocks(task) => task.job.most_output_bytes(),
            FrameTask::Checksum(_) => size_of::<u32>(),
        }
    }
}

/// What the tasks of a frame are made from.
#[derive(Clone, Copy)]
struct FrameTasks<'frame> {
    source: FrameSource<'frame>,
    sizes: JobSizes,
    content: ContentKnowledge,
    far_match_turns: Option<&'frame Turns<'frame>>,
}

impl<'frame> FrameTasks<'frame> {
    /// The job of `index`, its content and what it looks back over.
    fn job(&self, index: usize) -> Job<'frame> {
        let content = self.source.content();
        let content_start = index * self.sizes.job_bytes;
        let content_end = content.len().min(content_start + self.sizes.job_bytes);
        let end = if content_end == content.len() {
            JobEnd::FrameEnds
        } else {
            JobEnd::FrameGoesOn
        };
        let (start, buffer, history_bytes) = match self.source {
            FrameSource::Alone(_) if index == 0 => (JobStart::Frame, content.get(..content_end), 0),
            FrameSource::AfterHistory(whole) if index == 0 => {
                let buffer = whole.buffer.get(..whole.history_bytes + content_end);
                let first = HistoryFrame {
                    buffer: buffer.unwrap_or_default(),
                    ..whole
                };
                (JobStart::Dictionary(first), buffer, whole.history_bytes)
            }
            FrameSource::AfterOlder(newer) if index == 0 => (
                JobStart::Frame,
                Some(newer.first_buffer),
                newer.older_end_bytes,
            ),
            FrameSource::Alone(_) | FrameSource::AfterHistory(_) | FrameSource::AfterOlder(_) => {
                let history_start = content_start.saturating_sub(self.sizes.overlap_bytes);
                let buffer = content.get(history_start..content_end);
                (JobStart::Overlap, buffer, content_start - history_start)
            }
        };
        Job {
            content: self.content,
            buffer: buffer.unwrap_or_default(),
            history_bytes,
            start,
            end,
            far_matches: &[],
        }
    }
}

/// What is known of a frame whose content is given whole.
fn known(content: &[u8]) -> ContentKnowledge {
    ContentKnowledge::Known(u64::try_from(content.len()).unwrap_or(u64::MAX))
}

impl Compressor {
    /// Compresses `source` into `frame`, cleared first, in jobs of `sizes`.
    pub(super) fn compress_in_jobs(
        &mut self,
        source: FrameSource<'_>,
        sizes: JobSizes,
        frame: &mut Vec<u8>,
    ) {
        let content = source.content();
        frame.clear();
        frame.reserve(content.len() / 2 + 32);
        let known_content = known(content);
        let far_match_turns = self.settings.far_match_finder().map(|mut finder| {
            if let FrameSource::AfterOlder(newer) = source {
                let content_bytes = u64::try_from(content.len()).unwrap_or(u64::MAX);
                finder.begin_after(newer.older, content_bytes);
            }
            FarMatchTurns::new(finder)
        });
        let board = Board::new();
        let tasks = FrameTasks {
            source,
            sizes,
            content: known_content,
            far_match_turns: far_match_turns.as_ref(),
        };
        #[cfg(feature = "std")]
        {
            let task_count = self.add_tasks(&board, tasks);
            board.close();
            self.work_with_helpers(&board, task_count, frame);
        }
        #[cfg(not(feature = "std"))]
        {
            self.add_tasks(&board, tasks);
            self.work_and_append(&board, frame);
        }
    }

    /// Does the tasks of `board` with as many threads as the settings ask for, the calling one among
    /// them, and appends the results to `frame` in order.
    #[cfg(feature = "std")]
    fn work_with_helpers(
        &mut self,
        board: &Board<FrameTask<'_>>,
        task_count: usize,
        frame: &mut Vec<u8>,
    ) {
        use std::thread;

        let threads = self.settings.threads.map_or(1, usize::from);
        // The calling thread works too.
        let helper_count = threads.min(task_count) - 1;
        let settings = self.settings;
        let mut helpers = core::mem::take(&mut self.helpers);
        helpers.resize_with(helper_count.max(helpers.len()), || {
            Compressor::with_settings(settings)
        });
        thread::scope(|scope| {
            for helper in helpers.iter_mut().take(helper_count) {
                let started =
                    thread::Builder::new().spawn_scoped(scope, || board.work_until_closed(helper));
                if started.is_err() {
                    // The tasks it would have taken wait for the others.
                    break;
                }
            }
            self.work_and_append(board, task_count, frame);
        });
        self.helpers = helpers;
    }

    /// Adds the jobs of a frame to `board`, and its checksum; returns how many tasks they are.
    /// The checksum is taken first: it reads the whole content, and must not be waited for once
    /// every job is done.
    fn add_tasks<'frame>(
        &mut self,
        board: &Board<FrameTask<'frame>>,
        tasks: FrameTasks<'frame>,
    ) -> usize {
        let content = tasks.source.content();
        // An empty content has a job too: it writes the frame.
        let job_count = content.len().div_ceil(tasks.sizes.job_bytes).max(1);
        let has_checksum = self.settings.checksum == ChecksumOption::Included;
        if has_checksum {
            board.add(job_count, FrameTask::Checksum(content));
        }
        for index in 0..job_count {
            let task = BlocksTask {
                job: tasks.job(index),
                index,
                far_match_turns: tasks.far_match_turns,
            };
            board.add(index, FrameTask::Blocks(Box::new(task)));
        }
        job_count + usize::from(has_checksum)
    }

    /// Does tasks of `board` as the helpers do, and appends the results to `frame` in order, as
    /// soon as they come.
    fn work_and_append(
        &mut self,
        board: &Board<FrameTask<'_>>,
        #[cfg(feature = "std")] task_count: usize,
        frame: &mut Vec<u8>,
    ) {
        let mut next = 0;
        while board.work_once(self) {
            while let Some(finished) = board.collect(next) {
                append(board, finished.outcome, frame);
                next += 1;
            }
        }
        // The calling thread has done every task when there is no other.
        #[cfg(feature = "std")]
        for index in next..task_count {
            append(board, board.wait_for(index).outcome, frame);
        }
    }
}

/// Appends a result to `frame`. A task that panicked panics here, as it would have without
/// threads.
fn append(board: &Board<FrameTask<'_>>, outcome: Outcome, frame: &mut Vec<u8>) {
    match outcome {
        Outcome::Written(output) => {
            frame.extend_from_slice(&output);
            board.reuse(output);
        }
        #[cfg(feature = "std")]
        Outcome::Panicked(cause) => {
            board.abandon();
            std::panic::resume_unwind(cause);
        }
    }
}

/// Jobs far smaller than those of any setting, so that every level is tried on many of them.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod tests {
    use std::num::NonZeroUsize;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use super::FrameSource;
    use crate::decode::decompress;
    use crate::dictionary::Dictionary;
    use crate::dictionary_encode::EncoderDictionary;
    use crate::encode::jobs::JobSizes;
    use crate::encode::jobs::panicking::PANICKING_CONTENT;
    use crate::encode::{CompressionLevel, Compressor, EncoderOptions, FrameSettings};
    use crate::internal_tests::support::inputs::{SeededBytes, input_named};
    use crate::limits::DecoderLimits;

    const JOB_BYTES: usize = 20_000;
    const SMALL_JOBS: JobSizes = JobSizes {
        job_bytes: JOB_BYTES,
        overlap_bytes: 6_000,
    };

    fn compressor(level: i32, threads: usize) -> Compressor {
        let options = EncoderOptions::new(CompressionLevel::new(level).unwrap());
        Compressor::with_settings(FrameSettings {
            threads: NonZeroUsize::new(threads),
            ..FrameSettings::from(options)
        })
    }

    fn frame_of(content: &[u8], level: i32, threads: usize, sizes: JobSizes) -> Vec<u8> {
        let mut frame = Vec::new();
        compressor(level, threads).compress_in_jobs(FrameSource::Alone(content), sizes, &mut frame);
        frame
    }

    fn ours(frame: &[u8]) -> Vec<u8> {
        decompress(frame, &DecoderLimits::for_output(1 << 24), None).unwrap()
    }

    fn c_library(frame: &[u8]) -> Vec<u8> {
        zstd::bulk::decompress(frame, 1 << 24).unwrap()
    }

    /// Records, text and runs, then the first bytes again: matches across the cuts, runs of one
    /// byte over whole jobs, and blocks that stay raw.
    fn varied_content() -> Vec<u8> {
        let mut content = input_named("mixed-80k").unwrap();
        content.extend(input_named("random-20k").unwrap());
        content.extend(input_named("records-40k").unwrap());
        content.extend(std::iter::repeat_n(7, 3 * JOB_BYTES));
        content.extend_from_within(..30_000);
        content
    }

    #[test]
    fn passing_every_level_is_read_back_by_both_libraries() {
        let content = varied_content();
        for level in (-3..=22).filter(|level| *level != 0) {
            let frame = frame_of(&content, level, 3, SMALL_JOBS);
            assert!(ours(&frame) == content, "level {level}");
            assert!(c_library(&frame) == content, "level {level}");
        }
    }

    /// A job whose first bytes match at offsets 1, 4 and 8, those a frame starts with, or at the
    /// offsets the job before it ended with: it knows neither, and must write them whole.
    #[test]
    fn breaking_a_job_never_repeats_an_offset_it_cannot_know() {
        for period in [1, 4, 8, 13] {
            let pattern: Vec<u8> = (0..period).map(|index| 40 + index).collect();
            let mut content = pattern.repeat(JOB_BYTES);
            content.truncate(5 * JOB_BYTES);
            for (index, job) in content.chunks_mut(JOB_BYTES).enumerate() {
                job[JOB_BYTES / 2] = u8::try_from(index).unwrap();
            }
            for level in [1, 3, 6, 9, 13, 16, 19, 22] {
                let frame = frame_of(&content, level, 2, SMALL_JOBS);
                assert!(ours(&frame) == content, "level {level}, period {period}");
                assert!(
                    c_library(&frame) == content,
                    "level {level}, period {period}"
                );
            }
        }
    }

    /// The content panics at its third job, first with a thread to help, then alone: the panic
    /// reaches the caller as it would without threads, and the compressor serves again.
    #[test]
    fn breaking_a_job_that_panics_reaches_the_caller() {
        let content = varied_content();
        let mut panicking = content.clone();
        let third_job = 2 * JOB_BYTES;
        panicking[third_job..third_job + PANICKING_CONTENT.len()]
            .copy_from_slice(PANICKING_CONTENT);
        for threads in [1, 4] {
            let mut compressor = compressor(3, threads);
            let mut frame = Vec::new();
            let caught = catch_unwind(AssertUnwindSafe(|| {
                let source = FrameSource::Alone(&panicking);
                compressor.compress_in_jobs(source, SMALL_JOBS, &mut frame);
            }));
            let cause = caught.unwrap_err();
            assert_eq!(
                *cause.downcast_ref::<&str>().unwrap(),
                "asked for by a test"
            );
            compressor.compress_in_jobs(FrameSource::Alone(&content), SMALL_JOBS, &mut frame);
            assert!(frame == frame_of(&content, 3, threads, SMALL_JOBS));
        }
    }

    #[test]
    fn neutral_the_number_of_threads_changes_no_byte() {
        let content = varied_content();
        for level in [-1, 1, 3, 5, 9, 14, 19] {
            let alone = frame_of(&content, level, 1, SMALL_JOBS);
            for threads in [2, 3, 5, 16, 40] {
                let shared = frame_of(&content, level, threads, SMALL_JOBS);
                assert!(shared == alone, "level {level}, {threads} threads");
            }
        }
    }

    /// The last bytes of each job, random, are the first of the next: a job that did not look back
    /// would write them again.
    #[test]
    fn derived_jobs_look_back_over_the_end_of_the_one_before() {
        const SHARED_BYTES: usize = 5_000;
        const NEW_BYTES: usize = JOB_BYTES - SHARED_BYTES;
        const JOB_COUNT: usize = 6;
        let mut generator = SeededBytes::new(12);
        let mut content = Vec::new();
        generator.fill(&mut content, JOB_BYTES);
        for _ in 1..JOB_COUNT {
            content.extend_from_within(content.len() - SHARED_BYTES..);
            generator.fill(&mut content, NEW_BYTES);
        }
        for level in (-1..=22).filter(|level| *level != 0) {
            let frame = frame_of(&content, level, 3, SMALL_JOBS);
            assert!(ours(&frame) == content, "level {level}");
            let most_bytes = JOB_BYTES + (JOB_COUNT - 1) * NEW_BYTES + 1_000;
            let frame_bytes = frame.len();
            assert!(
                frame_bytes < most_bytes,
                "level {level}: {frame_bytes} bytes"
            );
        }
    }

    /// The dictionary serves the first job, whose first bytes only it holds.
    #[test]
    fn inverse_a_frame_with_a_dictionary_needs_it_to_be_read() {
        let content = varied_content();
        let dictionary_bytes = content[..5_000].to_vec();
        let prepared = EncoderDictionary::parse(&dictionary_bytes).unwrap();
        let read_with = Dictionary::parse(&dictionary_bytes).unwrap();
        let mut buffer = prepared.content().to_vec();
        buffer.extend_from_slice(&content);
        let limits = DecoderLimits::for_output(1 << 24);
        for level in [1, 3, 9, 16, 19] {
            let source = FrameSource::AfterHistory(prepared.history_frame(&buffer));
            let mut frame = Vec::new();
            compressor(level, 3).compress_in_jobs(source, SMALL_JOBS, &mut frame);
            let given_back = decompress(&frame, &limits, Some(&read_with)).unwrap();
            assert!(given_back == content, "level {level}");
            assert_ne!(decompress(&frame, &limits, None), Ok(content.clone()));
            let mut c_reader =
                zstd::bulk::Decompressor::with_dictionary(&dictionary_bytes).unwrap();
            assert!(c_reader.decompress(&frame, content.len()).unwrap() == content);
        }
    }

    /// Contents that end on a cut or a byte beside it, jobs of one byte, and an overlap longer
    /// than a job.
    #[test]
    fn derived_no_cut_loses_or_doubles_a_byte() {
        let content = varied_content();
        for job_count in [1, 2, 5] {
            for length in job_count * JOB_BYTES - 1..=job_count * JOB_BYTES + 1 {
                let frame = frame_of(&content[..length], 3, 4, SMALL_JOBS);
                assert!(ours(&frame) == content[..length], "{length} bytes");
            }
        }
        for (job_bytes, overlap_bytes) in [(1, 0), (1, 300), (7, 50), (900, 5_000)] {
            let sizes = JobSizes {
                job_bytes,
                overlap_bytes,
            };
            for level in [1, 9, 19] {
                let frame = frame_of(&content[..2_000], level, 4, sizes);
                assert!(
                    c_library(&frame) == content[..2_000],
                    "{sizes:?}, level {level}"
                );
            }
        }
    }
}
