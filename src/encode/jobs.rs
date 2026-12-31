// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! A frame cut into jobs that threads compress side by side.
//!
//! The content is cut every [`JobSizes::job_bytes`], a size that follows from the settings of
//! the frame and never from the number of threads: the frame is the same whatever that number,
//! and whatever job ends first. The blocks of the jobs, one after the other, are the blocks of
//! one ordinary frame.
//!
//! A job knows nothing of what the others write. It indexes the end of the content before it
//! ([`JobSizes::overlap_bytes`]) to find matches there, repeats no table, and takes the repeat
//! offsets that the decoder holds at its start as unknown ([`UNKNOWN_REPEAT_OFFSETS`]) until its
//! own sequences have replaced them.
//!
//! A flush writes the blocks of a job that has not all its content yet. The job then goes on where it
//! was, with all it knows ([`JobEnd::JobGoesOn`]): to start another would be to index the overlap again,
//! megabytes for each line of a log that is flushed line by line.

use alloc::vec::Vec;
#[cfg(feature = "std")]
use core::num::NonZeroUsize;

use super::{
    BlocksToWrite, CarriedBlocks, Compressor, ContentKnowledge, EntropyState, FRAME_MAGIC_NUMBER,
    Finder, FrameBlocks, FrameGeometry, FrameOpening, FrameSettings, FrameWriter, OutputBudget,
    StreamBatch, write_frame_header,
};
use crate::encode::HistoryFrame;
use crate::encode::far_parse::FarMatches;
use crate::frame_info::compress_bound;
use crate::level_parameters::SearchStrategy;
use crate::long_distance::{FarMatch, FarMatchFinder, FarMatchParameters, FarMatchTurns};

/// No match has an offset of zero: a search never takes these for its own, and a sequence never
/// names them.
const UNKNOWN_REPEAT_OFFSETS: [u32; 3] = [0; 3];
/// A job holds at least this much content: a smaller one costs more to hand over and to start
/// than it saves.
const SMALLEST_JOB_BYTES: u64 = 1 << 21;
/// A job holds this many windows. Half as many bytes as in the C library's jobs: twice as many
/// threads find work in a file of a few jobs, and each holds half the memory.
const WINDOWS_PER_JOB: u64 = 2;
/// A job looks back over this part of a window, where the C library looks over an eighth at its
/// fast levels: with jobs of half its size, the Silesia corpus loses 0.05 to 0.3 % by its cuts.
const OVERLAPS_PER_WINDOW: u64 = 2;
/// The strongest levels look back over a whole window, as the C library's: the Silesia corpus
/// loses 0.01 % by its cuts at level 19, for a fifth more work.
const OVERLAPS_PER_WINDOW_OF_THE_STRONGEST: u64 = 1;

/// How the content of a frame is cut.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct JobSizes {
    /// The content of every job but the last, which holds what is left.
    pub(crate) job_bytes: usize,
    /// How far before its content a job looks for matches.
    pub(crate) overlap_bytes: usize,
}

/// What comes after the content of a job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum JobEnd {
    /// More content of the same job, after a flush.
    JobGoesOn,
    /// Other jobs follow.
    FrameGoesOn,
    /// Its last block is the frame's.
    FrameEnds,
}

/// What a job starts from.
#[derive(Clone, Copy)]
pub(crate) enum JobStart<'frame> {
    /// The start of a frame, whose header it writes. Its history, if any, is the end of a content that
    /// whoever reads the frame has: the frame does not name it.
    Frame,
    /// The start of a frame compressed with a dictionary: the history is the dictionary's
    /// content.
    Dictionary(HistoryFrame<'frame>),
    /// The end of the content before it.
    Overlap,
}

/// A part of a frame, compressed on its own.
#[derive(Clone, Copy)]
pub(crate) struct Job<'frame> {
    /// What is known of the content of the whole frame.
    pub(crate) content: ContentKnowledge,
    /// The history the job may reach, then its content.
    pub(crate) buffer: &'frame [u8],
    pub(crate) history_bytes: usize,
    pub(crate) start: JobStart<'frame>,
    pub(crate) end: JobEnd,
    /// The far matches of the content, by their places in it.
    pub(crate) far_matches: &'frame [FarMatch],
}

impl<'frame> Job<'frame> {
    /// The content of the job, without its history.
    pub(crate) fn own_content(&self) -> &'frame [u8] {
        self.buffer.get(self.history_bytes..).unwrap_or_default()
    }

    /// What the blocks of the job are given room for.
    pub(crate) fn most_output_bytes(&self) -> usize {
        compress_bound(self.own_content().len())
    }
}

impl FrameSettings {
    /// How a frame of `content` is cut, or `None` when it is written whole: no thread is asked
    /// for, or the content fits one job. A frame with far matches is made of jobs, whatever its
    /// size: only they look for these.
    pub(crate) fn job_sizes(&self, content: ContentKnowledge) -> Option<JobSizes> {
        if self.long_distance.is_some() {
            return Some(self.sizes_of_jobs());
        }
        self.threads?;
        let sizes = self.sizes_of_jobs();
        match content {
            ContentKnowledge::Known(bytes) if bytes <= to_u64(sizes.job_bytes) => None,
            ContentKnowledge::Known(_) | ContentKnowledge::Unknown => Some(sizes),
        }
    }

    /// The content that a job of a longer frame holds.
    #[cfg(feature = "std")]
    pub(crate) fn job_content_bytes(&self) -> usize {
        self.sizes_of_jobs().job_bytes
    }

    /// A job is long enough for the parameters of its frame to be those of any longer one, so
    /// that a stream can start its first job without knowing where its content ends.
    fn sizes_of_jobs(&self) -> JobSizes {
        let window_bytes = self.near_window_bytes();
        let strategy = self.search_parameters(u64::MAX).strategy;
        let overlaps_per_window = if strategy == SearchStrategy::BinaryTreeUltraTwo {
            OVERLAPS_PER_WINDOW_OF_THE_STRONGEST
        } else {
            OVERLAPS_PER_WINDOW
        };
        let job_bytes = window_bytes
            .saturating_mul(WINDOWS_PER_JOB)
            .max(SMALLEST_JOB_BYTES)
            .max(self.size_independent_bytes());
        JobSizes {
            job_bytes: to_usize(job_bytes),
            overlap_bytes: to_usize(window_bytes / overlaps_per_window),
        }
    }

    /// The window that the tables of the level search: that of the frame, unless far matches make
    /// it larger than the level's.
    pub(super) fn near_window_bytes(&self) -> u64 {
        let without_far_matches = FrameSettings {
            long_distance: None,
            ..*self
        };
        let window_bytes = self.largest_window_bytes();
        window_bytes.min(without_far_matches.largest_window_bytes())
    }

    /// The geometry a job searches its buffer with. With far matches the window of the frame holds
    /// the whole buffer; the level's own search stops at the length of a job, and leaves the few
    /// matches between that and the start of the buffer to that of the far ones. At the levels of a
    /// window of 2 MiB, a distance then fits the bits that a slot of the tables has for it beside a
    /// tag (`position_table`).
    fn near_geometry(&self, geometry: &FrameGeometry) -> FrameGeometry {
        let job_bytes = to_u64(self.sizes_of_jobs().job_bytes);
        FrameGeometry {
            window_bytes: geometry.window_bytes.min(job_bytes),
            ..*geometry
        }
    }

    /// The search of the far matches of a frame, its contents taken in turns, when they are asked for.
    pub(crate) fn far_match_turns<Content: AsRef<[u8]>>(&self) -> Option<FarMatchTurns<Content>> {
        self.far_match_finder().map(FarMatchTurns::new)
    }

    /// The search of the far matches of a frame, when they are asked for.
    pub(super) fn far_match_finder<Content: AsRef<[u8]>>(&self) -> Option<FarMatchFinder<Content>> {
        self.long_distance?;
        let parameters = if self
            .search_parameters(u64::MAX)
            .strategy
            .weighs_every_match()
        {
            FarMatchParameters::WEIGHED
        } else {
            FarMatchParameters::ALL_WRITTEN
        };
        let window_bytes = self.largest_window_bytes();
        Some(FarMatchFinder::new(parameters, window_bytes))
    }
}

impl Compressor {
    /// How many threads share each of the frames to come, whose bytes stay the same.
    #[cfg(feature = "std")]
    pub(crate) fn set_threads(&mut self, threads: NonZeroUsize) {
        self.settings.threads = Some(threads);
    }

    /// Writes the blocks of `job`, of a frame of this compressor's settings, to `blocks`, cleared
    /// first, after the frame header if the job starts its frame.
    pub(crate) fn compress_job(&mut self, job: &Job<'_>, blocks: &mut Vec<u8>) {
        let writer = self.write_job(job, None, blocks);
        self.end_frame(writer);
    }

    /// [`Self::compress_job`], for a job that may be written in several times: `open` is what an
    /// earlier call gave back, and `job` holds the content since, all of it before being its history.
    pub(crate) fn write_job(
        &mut self,
        job: &Job<'_>,
        open: Option<FrameWriter>,
        blocks: &mut Vec<u8>,
    ) -> FrameWriter {
        #[cfg(test)]
        panicking::panic_if_asked(job.own_content());
        blocks.clear();
        // Room for all of it from the start: what is not written takes no memory, and a buffer that
        // grows is copied.
        blocks.reserve_exact(job.most_output_bytes());
        let writer = open.unwrap_or_else(|| self.begin_job(job, blocks));
        let every_block = BlocksToWrite {
            batch: match job.end {
                JobEnd::JobGoesOn | JobEnd::FrameGoesOn => StreamBatch::Flush,
                JobEnd::FrameEnds => StreamBatch::End,
            },
            budget: OutputBudget::Unbounded,
            opening: match job.start {
                JobStart::Frame | JobStart::Dictionary(_) => FrameOpening::Here,
                JobStart::Overlap => FrameOpening::Earlier,
            },
            far_matches: FarMatches::of_job(job.far_matches, job.history_bytes),
        };
        let (writer, _, _) =
            writer.write_these_blocks(every_block, job.buffer, job.history_bytes, blocks);
        writer
    }

    /// What the blocks of `job` are written with, its history indexed.
    fn begin_job(&mut self, job: &Job<'_>, blocks: &mut Vec<u8>) -> FrameWriter {
        let settings = self.settings;
        let geometry = settings.geometry(job.content);
        match job.start {
            JobStart::Dictionary(history_frame) => {
                return self.start_frame_after_history(&history_frame, job.content, blocks);
            }
            JobStart::Frame => {
                blocks.extend(FRAME_MAGIC_NUMBER.to_le_bytes());
                write_frame_header(blocks, &geometry, settings.checksum);
            }
            JobStart::Overlap => {}
        }
        let near = match job.start {
            // A decoder keeps what comes before a frame while it has decoded less than the window.
            JobStart::Frame => {
                settings.near_geometry(&geometry.reaching_history(job.history_bytes))
            }
            JobStart::Overlap | JobStart::Dictionary(_) => settings.near_geometry(&geometry),
        };
        let mut finder = Finder::for_frame(job.buffer, &settings, &near, &mut self.tables);
        finder.index_history(job.history_bytes);
        let repeat_offsets = match job.start {
            JobStart::Overlap => UNKNOWN_REPEAT_OFFSETS,
            JobStart::Frame | JobStart::Dictionary(_) => EntropyState::starting().repeat_offsets,
        };
        let carried = CarriedBlocks {
            state: EntropyState {
                repeat_offsets,
                ..EntropyState::starting()
            },
            buffers: self.take_block_buffers(),
            statistics: None,
        };
        FrameWriter {
            settings,
            frame_blocks: FrameBlocks::for_frame(&settings, &geometry),
            ring_positions: finder.ring_positions(),
            finder: finder.suspend(),
            carried,
            frame_start: job.history_bytes,
        }
    }
}

impl Finder<'_> {
    /// Indexes the history of a job.
    fn index_history(&mut self, history_bytes: usize) {
        match self {
            Finder::HashTables(finder) => finder.index_history(history_bytes),
            Finder::Tables(finder) => finder.index_history(history_bytes),
            Finder::Strategies(parser) => parser.index_history(history_bytes),
        }
    }
}

fn to_u64(bytes: usize) -> u64 {
    u64::try_from(bytes).unwrap_or(u64::MAX)
}

fn to_usize(bytes: u64) -> usize {
    usize::try_from(bytes).unwrap_or(usize::MAX)
}

/// The sizes of the jobs, level by level.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod tests {
    use std::num::NonZeroUsize;

    use super::JobSizes;
    use crate::encode::{
        CompressionLevel, ContentKnowledge, EncoderOptions, FrameSettings, NO_HISTORY_BYTES,
    };

    const KIBIBYTE: usize = 1 << 10;
    const MEBIBYTE: usize = 1 << 20;

    fn settings(level: i32, threads: usize) -> FrameSettings {
        let level = CompressionLevel::new(level).unwrap();
        FrameSettings {
            threads: NonZeroUsize::new(threads),
            ..FrameSettings::from(EncoderOptions::new(level))
        }
    }

    fn sizes(level: i32) -> (usize, usize) {
        let sizes = settings(level, 1).job_sizes(ContentKnowledge::Unknown);
        let JobSizes {
            job_bytes,
            overlap_bytes,
        } = sizes.unwrap();
        (job_bytes, overlap_bytes)
    }

    #[test]
    fn passing_a_job_holds_two_windows_and_looks_back_over_half_of_one() {
        assert_eq!(sizes(1), (2 * MEBIBYTE, 256 * KIBIBYTE));
        assert_eq!(sizes(3), (4 * MEBIBYTE, MEBIBYTE));
        assert_eq!(sizes(9), (8 * MEBIBYTE, 2 * MEBIBYTE));
        assert_eq!(sizes(18), (16 * MEBIBYTE, 4 * MEBIBYTE));
        assert_eq!(sizes(19), (16 * MEBIBYTE, 8 * MEBIBYTE));
        assert_eq!(sizes(22), (256 * MEBIBYTE, 128 * MEBIBYTE));
    }

    /// A window of a kilobyte does not make a job of two.
    #[test]
    fn breaking_a_small_window_never_makes_small_jobs() {
        let small_window = FrameSettings {
            window_log: Some(10),
            ..settings(1, 4)
        };
        let expected = JobSizes {
            job_bytes: 2 * MEBIBYTE,
            overlap_bytes: 512,
        };
        assert_eq!(
            small_window.job_sizes(ContentKnowledge::Unknown),
            Some(expected)
        );
    }

    #[test]
    fn neutral_the_threads_change_no_size_and_none_asks_for_no_job() {
        for level in (-2..=22).filter(|level| *level != 0) {
            let one = settings(level, 1).job_sizes(ContentKnowledge::Unknown);
            assert!(one.is_some());
            let many = settings(level, 256).job_sizes(ContentKnowledge::Unknown);
            assert_eq!(many, one);
            let without_threads = settings(level, 0);
            assert_eq!(without_threads.job_sizes(ContentKnowledge::Unknown), None);
        }
    }

    /// The window of the frame, for the far matches, does not make the tables look further back than
    /// a job: at the default level, no further than their slots tell beside a tag.
    #[test]
    fn neutral_a_larger_window_leaves_the_search_of_the_tables_within_a_job() {
        for (level, far_window_log, job_bytes) in
            [(1, 27, 2 << 20), (3, 27, 4 << 20), (3, 21, 2 << 20)]
        {
            let with_far_matches = FrameSettings {
                long_distance: Some(far_window_log),
                ..settings(level, 0)
            };
            let geometry = with_far_matches.geometry(ContentKnowledge::Unknown);
            let near = with_far_matches.near_geometry(&geometry);
            assert_eq!(near.window_bytes, job_bytes, "level {level}");
        }
    }

    #[test]
    fn inverse_a_content_is_cut_from_the_first_byte_past_a_job() {
        let settings = settings(1, 2);
        let job_bytes = 2 << 20;
        assert_eq!(settings.job_sizes(ContentKnowledge::Known(0)), None);
        assert_eq!(settings.job_sizes(ContentKnowledge::Known(job_bytes)), None);
        let one_more = ContentKnowledge::Known(job_bytes + 1);
        assert!(settings.job_sizes(one_more).is_some());
    }

    /// A stream starts its first job before it knows where its content ends: a content longer than
    /// a job has the window and the parameters of an unknown size, whatever the level.
    #[test]
    fn derived_a_content_longer_than_a_job_has_the_parameters_of_an_unknown_size() {
        for level in (-2..=22).filter(|level| *level != 0) {
            let settings = settings(level, 2);
            let unknown = ContentKnowledge::Unknown;
            let job_bytes = settings.job_sizes(unknown).unwrap().job_bytes;
            let longer_bytes = u64::try_from(job_bytes).unwrap() + 1;
            assert_eq!(
                settings.window_bytes(ContentKnowledge::Known(longer_bytes), NO_HISTORY_BYTES),
                settings.window_bytes(unknown, NO_HISTORY_BYTES),
                "level {level}"
            );
            assert_eq!(
                settings.search_parameters(longer_bytes),
                settings.search_parameters(u64::MAX),
                "level {level}"
            );
        }
    }
}

/// A job whose content starts with [`PANICKING_CONTENT`] panics, for the tests of what becomes of
/// the others.
#[cfg(test)]
pub(crate) mod panicking {
    /// No other test compresses this.
    pub(crate) const PANICKING_CONTENT: &[u8] = b"the thread of this job panics";

    pub(crate) fn panic_if_asked(content: &[u8]) {
        assert!(
            !content.starts_with(PANICKING_CONTENT),
            "asked for by a test"
        );
    }
}
