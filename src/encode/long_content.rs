// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! A content given whole that is too long for the tables of a finder.
//!
//! They keep a position on 32 bits, the last number for none. A longer content is gone through as a
//! stream goes through its own: the finder sees a part of it, and when that part has no room left for
//! a block, the next part starts a window before this block, the tables slid by as much. The frame is
//! that of a stream of the same content, whose size was promised.

use super::{
    BlockPosition, BlocksToWrite, ChecksumOption, Compressor, ContentKnowledge, FrameWriter,
    HistoryFrame, OutputBudget, RAW_BLOCK, StreamBatch, write_block_header,
};
use crate::decode::content_checksum;
use crate::dictionary_format::EntropyCounts;

use alloc::boxed::Box;
use alloc::vec::Vec;

/// The bytes that the tables of a finder can number.
pub(crate) const MOST_NUMBERED_BYTES: usize = u32::MAX as usize;

/// What a frame is made from, gone through a part at a time.
#[derive(Clone, Copy)]
struct LongBuffer<'frame> {
    /// The history, then the content.
    bytes: &'frame [u8],
    history_bytes: usize,
    most_part_bytes: usize,
    /// What a part keeps before its next block.
    window_bytes: usize,
}

impl<'frame> LongBuffer<'frame> {
    fn part_from(&self, start: usize) -> &'frame [u8] {
        let end = self.bytes.len().min(start + self.most_part_bytes);
        self.bytes.get(start..end).unwrap_or_default()
    }

    fn content(&self) -> &'frame [u8] {
        self.bytes.get(self.history_bytes..).unwrap_or_default()
    }

    fn content_knowledge(&self) -> ContentKnowledge {
        ContentKnowledge::Known(u64::try_from(self.content().len()).unwrap_or(u64::MAX))
    }
}

impl Compressor {
    /// The frame of [`Compressor::compress_into`], the finder never shown more than `most_part_bytes`.
    pub(super) fn compress_in_parts(
        &mut self,
        input: &[u8],
        most_part_bytes: usize,
        frame: &mut Vec<u8>,
    ) {
        let long = self.long_buffer(input, 0, most_part_bytes);
        let writer = self.start_frame(long.part_from(0), long.content_knowledge(), frame);
        self.write_part_by_part(writer, long, frame);
    }

    /// The frame of [`Compressor::compress_after_history`], the finder never shown more than
    /// `most_part_bytes`, the whole history among the first ones.
    pub(super) fn compress_after_history_in_parts(
        &mut self,
        history_frame: &HistoryFrame<'_>,
        most_part_bytes: usize,
        frame: &mut Vec<u8>,
        statistics: Option<Box<EntropyCounts>>,
    ) -> Option<Box<EntropyCounts>> {
        let long = self.long_buffer(
            history_frame.buffer,
            history_frame.history_bytes,
            most_part_bytes,
        );
        let first_part = HistoryFrame {
            buffer: long.part_from(0),
            ..*history_frame
        };
        let mut writer =
            self.start_frame_after_history(&first_part, long.content_knowledge(), frame);
        writer.carried.statistics = statistics;
        self.write_part_by_part(writer, long, frame)
    }

    fn long_buffer<'frame>(
        &self,
        bytes: &'frame [u8],
        history_bytes: usize,
        most_part_bytes: usize,
    ) -> LongBuffer<'frame> {
        let mut long = LongBuffer {
            bytes,
            history_bytes,
            most_part_bytes,
            window_bytes: 0,
        };
        let content = long.content_knowledge();
        long.window_bytes = self.settings.window_bytes(content, history_bytes);
        long
    }

    /// Writes every block of `long`, then the checksum if there is one, and takes the tables back.
    fn write_part_by_part(
        &mut self,
        mut writer: FrameWriter,
        long: LongBuffer<'_>,
        frame: &mut Vec<u8>,
    ) -> Option<Box<EntropyCounts>> {
        let mut part_start = 0;
        let mut next_block_start = long.history_bytes;
        loop {
            let part = long.part_from(part_start);
            let is_last_part = part_start + part.len() == long.bytes.len();
            let batch = if is_last_part {
                StreamBatch::End
            } else {
                StreamBatch::WholeBlocks
            };
            let blocks = BlocksToWrite::of_batch(batch, OutputBudget::Unbounded);
            (writer, next_block_start, _) =
                writer.write_these_blocks(blocks, part, next_block_start, frame);
            if is_last_part {
                break;
            }
            let removed_bytes = writer.removable_bytes(next_block_start, long.window_bytes);
            let slid;
            (writer, slid) = writer.slide(part, removed_bytes);
            if removed_bytes == 0 || slid.is_err() {
                // A part holds many windows, and the amount is within the finder's rules: a defect of this
                // library, whose frame must still give the content back.
                let left = long.bytes.get(part_start + next_block_start..);
                write_raw_blocks(
                    left.unwrap_or_default(),
                    writer.block_maximum_bytes(),
                    frame,
                );
                break;
            }
            part_start += removed_bytes;
            next_block_start -= removed_bytes;
        }
        if self.settings.checksum == ChecksumOption::Included {
            frame.extend(content_checksum(long.content()).to_le_bytes());
        }
        let statistics = writer.carried.statistics.take();
        self.end_frame(writer);
        statistics
    }
}

/// Writes `content` to the end of the frame as it is.
fn write_raw_blocks(content: &[u8], block_maximum_bytes: usize, frame: &mut Vec<u8>) {
    let mut blocks = content.chunks(block_maximum_bytes.max(1)).peekable();
    while let Some(block) = blocks.next() {
        let position = if blocks.peek().is_some() {
            BlockPosition::NotLast
        } else {
            BlockPosition::Last
        };
        write_block_header(frame, RAW_BLOCK, block.len(), position);
        frame.extend_from_slice(block);
    }
}

/// Parts of a few hundred kilobytes, so that every level goes through many of them.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod tests {
    use std::num::NonZeroUsize;

    use super::MOST_NUMBERED_BYTES;
    use crate::decode::decompress;
    use crate::dictionary::Dictionary;
    use crate::dictionary_encode::{EncoderDictionary, LARGEST_CONTENT_BYTES};
    use crate::encode::{
        CompressionLevel, Compressor, ContentKnowledge, EncoderOptions, FrameSettings,
        LARGEST_LEVEL,
    };
    use crate::internal_tests::support::inputs::{SeededBytes, input_named};
    use crate::limits::DecoderLimits;
    use crate::parameters::LARGEST_WRITTEN_WINDOW_LOG;

    const WINDOW_LOG: u32 = 16;
    /// The window, the largest ring of the levels in it, and a few blocks.
    const PART_BYTES: usize = 300_000;

    fn compressor(level: i32) -> Compressor {
        let options = EncoderOptions::new(CompressionLevel::new(level).unwrap());
        Compressor::with_settings(FrameSettings {
            window_log: Some(WINDOW_LOG),
            ..FrameSettings::from(options)
        })
    }

    /// Text, noise, zeros, and the text again a window and a half later.
    fn content() -> Vec<u8> {
        let mut content = input_named("text-150k").unwrap();
        let text = content.clone();
        SeededBytes::new(1).fill(&mut content, 70_000);
        content.resize(content.len() + 400_000, 0);
        content.extend_from_slice(&text);
        content.extend_from_slice(&text);
        content
    }

    fn levels() -> impl Iterator<Item = i32> {
        (-7..=LARGEST_LEVEL).filter(|level| *level != 0)
    }

    #[test]
    fn passing_the_parts_give_the_frame_of_the_whole_at_every_level() {
        let content = content();
        for level in levels() {
            let [mut whole, mut in_parts] = [Vec::new(), Vec::new()];
            compressor(level).compress_into(&content, &mut whole);
            compressor(level).compress_in_parts(&content, PART_BYTES, &mut in_parts);
            assert!(in_parts == whole, "level {level}");
        }
    }

    /// Where no slide is possible, the content is still all there.
    #[test]
    fn breaking_a_part_too_small_to_slide_leaves_the_rest_as_it_is() {
        let content = content();
        let limits = DecoderLimits::for_output(1 << 20);
        for level in [1, 3, 9, 16, 19] {
            let mut frame = Vec::new();
            compressor(level).compress_in_parts(&content, 1 << WINDOW_LOG, &mut frame);
            assert!(frame.len() > content.len() / 2, "level {level}");
            let opened = decompress(&frame, &limits, None).unwrap();
            assert!(opened == content, "level {level}");
        }
    }

    #[test]
    fn neutral_a_content_that_fits_a_part_is_one_part() {
        let content = content();
        for part_bytes in [content.len(), content.len() + 1] {
            let [mut whole, mut in_parts] = [Vec::new(), Vec::new()];
            compressor(3).compress_into(&content, &mut whole);
            compressor(3).compress_in_parts(&content, part_bytes, &mut in_parts);
            assert!(in_parts == whole);
        }
    }

    #[test]
    fn inverse_the_parts_after_a_dictionary_give_the_content_back() {
        let content = content();
        let dictionary = EncoderDictionary::parse(&input_named("records-40k").unwrap()).unwrap();
        let known = Dictionary::parse(dictionary.content()).unwrap();
        let limits = DecoderLimits::for_output(1 << 20);
        for level in levels() {
            let buffer = [dictionary.content(), &content].concat();
            let history_frame = dictionary.history_frame(&buffer);
            let [mut whole, mut in_parts] = [Vec::new(), Vec::new()];
            let statistics = Some(Box::default());
            let counted_whole =
                compressor(level).compress_after_history(&history_frame, &mut whole, statistics);
            let counted_in_parts = compressor(level).compress_after_history_in_parts(
                &history_frame,
                PART_BYTES,
                &mut in_parts,
                Some(Box::default()),
            );
            assert!(in_parts == whole, "level {level}");
            assert_eq!(counted_in_parts, counted_whole, "level {level}");
            let opened = decompress(&in_parts, &limits, Some(&known)).unwrap();
            assert!(opened == content, "level {level}");
        }
    }

    /// Whatever the settings, a part holds the history, the window before the next block, the ring that
    /// a slide is a multiple of, and the block; and so does the buffer of a stream.
    #[test]
    fn derived_a_part_has_room_for_every_history_window_and_ring() {
        let content = ContentKnowledge::Unknown;
        for level in levels() {
            for window_log in [None, Some(LARGEST_WRITTEN_WINDOW_LOG)] {
                let settings = FrameSettings {
                    window_log,
                    ..*compressor(level).settings()
                };
                let bytes = settings.stream_buffer_bytes(content, LARGEST_CONTENT_BYTES);
                assert!(bytes < MOST_NUMBERED_BYTES, "level {level}, {bytes}");
                let in_jobs = FrameSettings {
                    threads: NonZeroUsize::new(1),
                    ..settings
                };
                let job_bytes = in_jobs.job_sizes(content).unwrap().job_bytes;
                let bytes_of_a_job = LARGEST_CONTENT_BYTES + job_bytes;
                assert!(
                    bytes_of_a_job < MOST_NUMBERED_BYTES,
                    "level {level}, {bytes_of_a_job}"
                );
            }
        }
    }
}
