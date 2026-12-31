// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The frames of a seekable file, compressed several at once.
//!
//! A frame of one mebibyte is too short to be cut between threads: each of them takes whole ones, and only a longer frame is shared by
//! some of them. Short frames go together, since a thread would wait for each longer than it takes to compress it. The frames come back in their order, and no more are held than
//! [`SeveralFrames::is_full`] allows: the memory follows the number of threads, not the file.

use alloc::vec::Vec;
use core::num::NonZeroUsize;
use std::io;

use crate::encode::{Compressor, FrameSettings};
use crate::frame_info::compress_bound;
use crate::shared::Lock;
use crate::stream::ThreadPanicked;
use crate::workers::{Outcome, Task, ThreadPool, Wait, panic_message};

/// A thread is given this much content at least, while more comes: some tens of microseconds of work at the fastest levels.
const SMALLEST_BATCH_BYTES: usize = 1 << 16;

/// The contents of frames that follow one another.
#[derive(Default)]
struct Batch {
    content: Vec<u8>,
    /// Where each of them ends.
    ends: Vec<usize>,
}

impl Batch {
    /// The content of each frame.
    fn frames(&self) -> impl Iterator<Item = &[u8]> {
        let mut start = 0;
        self.ends.iter().map(move |&end| {
            let frame = self.content.get(start..end).unwrap_or_default();
            start = end;
            frame
        })
    }
}

struct BatchTask {
    batch: Batch,
    /// How many threads share each of its frames.
    threads: NonZeroUsize,
    /// The length of each frame that is compressed. A thread that panics leaves those before.
    compressed_bytes: Lock<Vec<usize>>,
}

impl Task for BatchTask {
    fn run(&self, compressor: &mut Compressor, output: &mut Vec<u8>) {
        compressor.set_threads(self.threads);
        if let [_] = self.batch.ends.as_slice() {
            self.compress_frame(&self.batch.content, compressor, output);
            return;
        }
        output.clear();
        let mut frame = Vec::new();
        for content in self.batch.frames() {
            self.compress_frame(content, compressor, &mut frame);
            output.extend_from_slice(&frame);
        }
    }

    fn output_bytes(&self) -> usize {
        self.batch
            .frames()
            .map(|content| compress_bound(content.len()))
            .sum()
    }
}

impl BatchTask {
    fn compress_frame(&self, content: &[u8], compressor: &mut Compressor, frame: &mut Vec<u8>) {
        #[cfg(test)]
        crate::encode::jobs::panicking::panic_if_asked(content);
        compressor.compress_into(content, frame);
        self.compressed_bytes.hold().push(frame.len());
    }
}

/// Frames that are compressed, and not written yet.
pub(super) struct CompressedFrames {
    pub(super) bytes: Vec<u8>,
    /// The length of each, and that of its content.
    pub(super) lengths: Vec<(usize, usize)>,
}

pub(super) struct SeveralFrames {
    pool: ThreadPool<BatchTask>,
    /// How many threads there are, at most.
    threads: NonZeroUsize,
    /// How many of them the batches not collected yet take.
    busy_threads: usize,
    /// The content of a frame that keeps one thread busy.
    job_bytes: usize,
    /// For a system that gives no thread.
    compressor: Compressor,
    /// What the next thread is given.
    next_batch: Batch,
    added_count: usize,
    collected_count: usize,
    /// The frames, and their content, that are not collected yet, those of the next batch included.
    frame_count: usize,
    content_bytes: u64,
    collected_frame_count: usize,
    /// Buffers of batches that are over.
    spare_batches: Vec<Batch>,
    failure: Option<ThreadPanicked>,
}

impl SeveralFrames {
    /// `None` when several threads are not asked for: the calling one is enough.
    pub(super) fn with_settings(settings: FrameSettings) -> Option<SeveralFrames> {
        let threads = settings.threads.filter(|threads| threads.get() > 1)?;
        Some(SeveralFrames {
            pool: ThreadPool::new(settings),
            threads,
            busy_threads: 0,
            job_bytes: settings.job_content_bytes(),
            compressor: Compressor::with_settings(settings),
            next_batch: Batch::default(),
            added_count: 0,
            collected_count: 0,
            frame_count: 0,
            content_bytes: 0,
            collected_frame_count: 0,
            spare_batches: Vec::new(),
            failure: None,
        })
    }

    /// How many frames are not collected yet.
    pub(super) fn frame_count(&self) -> usize {
        self.frame_count
    }

    /// How much content they hold.
    pub(super) fn content_bytes(&self) -> u64 {
        self.content_bytes
    }

    /// Takes the content of the next frame, and leaves an empty buffer in its place.
    pub(super) fn add(&mut self, content: &mut Vec<u8>) {
        self.frame_count += 1;
        self.content_bytes += to_u64(content.len());
        let batch = &mut self.next_batch;
        if batch.ends.is_empty() {
            core::mem::swap(&mut batch.content, content);
        } else {
            batch.content.extend_from_slice(content);
            content.clear();
        }
        batch.ends.push(batch.content.len());
    }

    /// Whether the frames that no thread was given yet are worth one.
    pub(super) fn has_a_batch(&self) -> bool {
        self.next_batch.content.len() >= SMALLEST_BATCH_BYTES
    }

    /// Whether the next batch must wait until one is collected: each thread has work, and one batch more waits for them. A frame that
    /// keeps every thread busy is compressed alone.
    pub(super) fn is_full(&self) -> bool {
        let next_threads = self.threads_of_next_batch().get();
        self.busy_threads > 0 && self.busy_threads + next_threads > self.threads.get() + 1
    }

    /// The longest frame of the next batch is shared by as many threads as it keeps busy, or by a little fewer: then all of them have
    /// work, with several such frames at once.
    fn threads_of_next_batch(&self) -> NonZeroUsize {
        let longest_bytes = self.next_batch.frames().map(<[u8]>::len).max();
        let job_count = longest_bytes.unwrap_or(0).div_ceil(self.job_bytes).max(1);
        let frames_at_once = self.threads.get().div_ceil(job_count);
        NonZeroUsize::new(self.threads.get() / frames_at_once).unwrap_or(NonZeroUsize::MIN)
    }

    /// Gives a thread the frames that wait, if there are any.
    pub(super) fn give_batch(&mut self) {
        if self.next_batch.ends.is_empty() {
            return;
        }
        let threads = self.threads_of_next_batch();
        self.busy_threads += threads.get();
        let empty = self.spare_batches.pop().unwrap_or_default();
        let task = BatchTask {
            batch: core::mem::replace(&mut self.next_batch, empty),
            threads,
            compressed_bytes: Lock::new(Vec::new()),
        };
        self.pool.add(
            self.added_count,
            task,
            self.threads.get(),
            &mut self.compressor,
        );
        self.added_count += 1;
    }

    /// The next frames in order, or `None` when no thread was given any, or when they are not over and `wait` says not to
    /// wait.
    ///
    /// # Errors
    ///
    /// That of a thread that panicked, at this call and at every later one.
    pub(super) fn collect(&mut self, wait: Wait) -> io::Result<Option<CompressedFrames>> {
        if let Some(failure) = &self.failure {
            return Err(io::Error::other(failure.clone()));
        }
        if self.collected_count == self.added_count {
            return Ok(None);
        }
        let Some(finished) = self.pool.collect(self.collected_count, wait) else {
            return Ok(None);
        };
        let BatchTask {
            mut batch,
            threads,
            compressed_bytes,
        } = finished.task;
        let compressed_bytes = core::mem::take(&mut *compressed_bytes.hold());
        let bytes = match finished.outcome {
            Outcome::Written(bytes) => bytes,
            Outcome::Panicked(cause) => {
                self.pool.board.abandon();
                let failure = ThreadPanicked {
                    job: self.collected_frame_count + compressed_bytes.len(),
                    message: panic_message(cause.as_ref()),
                };
                self.failure = Some(failure.clone());
                return Err(io::Error::other(failure));
            }
        };
        let content_bytes = batch.frames().map(<[u8]>::len);
        let lengths: Vec<(usize, usize)> =
            compressed_bytes.into_iter().zip(content_bytes).collect();
        self.collected_count += 1;
        self.busy_threads -= threads.get();
        self.collected_frame_count += lengths.len();
        self.frame_count -= lengths.len();
        self.content_bytes -= to_u64(batch.content.len());
        batch.content.clear();
        batch.ends.clear();
        self.spare_batches.push(batch);
        Ok(Some(CompressedFrames { bytes, lengths }))
    }

    /// Gives back a buffer whose frames were written out.
    pub(super) fn reuse(&mut self, bytes: Vec<u8>) {
        self.pool.board.reuse(bytes);
    }
}

fn to_u64(bytes: usize) -> u64 {
    u64::try_from(bytes).unwrap_or(u64::MAX)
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

    use super::{SMALLEST_BATCH_BYTES, SeveralFrames, Wait};
    use crate::encode::jobs::panicking::PANICKING_CONTENT;
    use crate::encode::{CompressionLevel, EncoderOptions, FrameSettings};
    use crate::parameters::{CompressionParameter, CompressionParameters};
    use crate::seekable::Writer;
    use crate::stream::{ThreadPanicked, thread_panic_of};

    const MEBIBYTE: usize = 1 << 20;
    const FRAME_BYTES: u32 = 1_000;

    fn settings(threads: Option<usize>) -> FrameSettings {
        FrameSettings {
            threads: threads.and_then(NonZeroUsize::new),
            ..FrameSettings::from(EncoderOptions::new(CompressionLevel::FASTEST))
        }
    }

    fn writer(threads: usize) -> Writer<Vec<u8>> {
        let mut parameters = CompressionParameters::new(CompressionLevel::FASTEST);
        let threads = CompressionParameter::Threads(NonZeroUsize::new(threads));
        parameters.set(threads).unwrap();
        Writer::with_parameters(Vec::new(), &parameters, FRAME_BYTES).unwrap()
    }

    /// A job of level 1 holds two mebibytes: a longer frame keeps several threads busy.
    #[test]
    fn passing_the_threads_are_shared_out_between_the_frames() {
        let threads_for = |frame_bytes| {
            let mut several = SeveralFrames::with_settings(settings(Some(8))).unwrap();
            several.add(&mut vec![1; frame_bytes]);
            several.threads_of_next_batch().get()
        };
        assert_eq!(threads_for(10), 1);
        assert_eq!(threads_for(MEBIBYTE), 1);
        assert_eq!(threads_for(3 * MEBIBYTE), 2);
        // Two frames at once, each with half of the threads.
        assert_eq!(threads_for(9 * MEBIBYTE), 4);
        assert_eq!(threads_for(40 * MEBIBYTE), 8);
        assert!(SeveralFrames::with_settings(settings(Some(1))).is_none());
        assert!(SeveralFrames::with_settings(settings(None)).is_none());
    }

    /// The hundredth frame panics, in the second batch: the error names it, comes back at every later call, and nothing waits for
    /// the frames after it.
    #[test]
    fn breaking_a_thread_that_panics_gives_its_error_from_then_on() {
        let mut content = vec![7; 400_000];
        content[100_000..100_000 + PANICKING_CONTENT.len()].copy_from_slice(PANICKING_CONTENT);
        let mut writer = writer(3);
        let refusal = writer.write_all(&content).and_then(|()| writer.flush());
        let expected = ThreadPanicked {
            job: 100,
            message: "asked for by a test".to_owned(),
        };
        assert_eq!(thread_panic_of(&refusal.unwrap_err()), Some(&expected));
        let again = writer.flush().unwrap_err();
        assert_eq!(thread_panic_of(&again), Some(&expected));
        let at_the_end = writer.finish().unwrap_err();
        assert_eq!(thread_panic_of(&at_the_end), Some(&expected));
    }

    /// Short frames wait until they are worth a thread, and one batch waits behind those that threads are at, however long the file is.
    /// A frame for every thread goes alone.
    #[test]
    fn derived_the_frames_held_follow_the_threads() {
        for (frame_bytes, frames_of_a_batch, most_batches) in [
            (1_000, 66, 4),
            (SMALLEST_BATCH_BYTES, 1, 4),
            (6 * MEBIBYTE, 1, 1),
        ] {
            let mut several = SeveralFrames::with_settings(settings(Some(3))).unwrap();
            for _ in 0..20 * frames_of_a_batch {
                several.add(&mut vec![1; frame_bytes]);
                if !several.has_a_batch() {
                    continue;
                }
                while several.is_full() {
                    let frames = several.collect(Wait::UntilFinished).unwrap().unwrap();
                    assert_eq!(frames.lengths.len(), frames_of_a_batch);
                    several.reuse(frames.bytes);
                }
                several.give_batch();
                assert!(several.frame_count() <= most_batches * frames_of_a_batch);
                assert!(several.pool.threads.len() <= 3);
            }
            several.add(&mut vec![1; 10]);
            several.give_batch();
            while several.collect(Wait::UntilFinished).unwrap().is_some() {}
            assert_eq!((several.frame_count(), several.content_bytes()), (0, 0));
            assert_eq!(several.busy_threads, 0);
            assert!(several.spare_batches.len() <= most_batches + 1);
        }
    }

    /// A writer dropped before its end lets its threads go: the drop returns.
    #[test]
    fn inverse_a_writer_dropped_in_a_file_ends_its_threads() {
        let mut several = SeveralFrames::with_settings(settings(Some(2))).unwrap();
        several.add(&mut vec![1; 10_000]);
        several.give_batch();
        let board = std::sync::Arc::clone(&several.pool.board);
        drop(several);
        assert_eq!(std::sync::Arc::strong_count(&board), 1);
        let mut writer = writer(4);
        writer.write_all(&vec![1; 500_000]).unwrap();
        drop(writer);
    }
}
