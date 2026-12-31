// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The writer of a seekable file: a frame for every so many bytes of content, then the table.

use alloc::vec::Vec;
use std::fmt;
use std::io::{self, Write};

use super::several_frames::SeveralFrames;
use super::table::{LARGEST_FRAME_CONTENT_BYTES, LARGEST_FRAME_COUNT, SeekTable, SeekTableError};
use crate::encode::{CompressionLevel, Compressor, EncoderOptions, FrameSettings};
use crate::parameters::CompressionParameters;
use crate::workers::Wait;

/// What a frame holds unless [`Writer::with_parameters`] says otherwise, 1 MiB. A smaller frame gives a
/// part sooner, and compresses less.
pub const DEFAULT_FRAME_CONTENT_BYTES: u32 = 1 << 20;

/// Compresses what is written to it into a file that opens in the middle.
///
/// ```
/// use std::io::{Cursor, Read, Seek, SeekFrom, Write};
///
/// use bitcoin2050_zstd::CompressionLevel;
/// use bitcoin2050_zstd::seekable::{Reader, Writer};
///
/// # fn main() -> std::io::Result<()> {
/// let mut writer = Writer::new(Vec::new(), CompressionLevel::DEFAULT);
/// for line in 0..500_000 {
///     writeln!(writer, "{line:09}")?;
/// }
/// let file = writer.finish()?;
///
/// let mut reader = Reader::new(Cursor::new(file))?;
/// reader.seek(SeekFrom::Start(10 * 400_000))?;
/// let mut line = [0; 9];
/// reader.read_exact(&mut line)?;
/// assert_eq!(&line, b"000400000");
/// # Ok(())
/// # }
/// ```
///
/// It holds one frame, content and result. With [`CompressionParameter::Threads`](crate::CompressionParameter::Threads), several
/// frames are compressed at once: it holds two more than there are threads, and what they become, or as many times 64 KiB when they are
/// shorter. One long enough for all the threads is shared by them, and held with the next one alone. The file is the same to the byte
/// whatever the number of threads. A file without [`Writer::finish`] has no table: `zstd -d` reads what is
/// there, and [`Reader`](super::Reader) refuses it.
#[must_use = "`finish` writes the last frame and the table"]
pub struct Writer<W: Write> {
    destination: W,
    compressor: Compressor,
    /// The frames that threads are at; `None` when the calling thread compresses one after the other.
    several: Option<SeveralFrames>,
    frame_content_bytes: usize,
    /// The content of the frame to come.
    content: Vec<u8>,
    /// What is compressed and not written yet, from `written_bytes` on.
    compressed: Vec<u8>,
    written_bytes: usize,
    table: SeekTable,
}

impl<W: Write> fmt::Debug for Writer<W> {
    /// Without the frame it holds.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Writer")
            .field("frame_content_bytes", &self.frame_content_bytes)
            .field("held_bytes", &self.content.len())
            .field(
                "frames_in_progress",
                &self.several.as_ref().map_or(0, SeveralFrames::frame_count),
            )
            .finish_non_exhaustive()
    }
}

impl<W: Write> Writer<W> {
    /// Frames of [`DEFAULT_FRAME_CONTENT_BYTES`] at `level`, each with its checksum.
    pub fn new(destination: W, level: CompressionLevel) -> Writer<W> {
        let settings = FrameSettings::from(EncoderOptions::new(level));
        Writer::with_settings(destination, settings, DEFAULT_FRAME_CONTENT_BYTES)
    }

    /// Frames of `frame_content_bytes`, compressed with `parameters`.
    ///
    /// # Errors
    ///
    /// [`SeekTableError::FrameContentOutOfRange`] for a frame of no byte, or of more than
    /// [`LARGEST_FRAME_CONTENT_BYTES`].
    pub fn with_parameters(
        destination: W,
        parameters: &CompressionParameters,
        frame_content_bytes: u32,
    ) -> Result<Writer<W>, SeekTableError> {
        if !(1..=LARGEST_FRAME_CONTENT_BYTES).contains(&frame_content_bytes) {
            return Err(SeekTableError::FrameContentOutOfRange {
                content_bytes: frame_content_bytes,
            });
        }
        Ok(Writer::with_settings(
            destination,
            parameters.settings(),
            frame_content_bytes,
        ))
    }

    fn with_settings(
        destination: W,
        settings: FrameSettings,
        frame_content_bytes: u32,
    ) -> Writer<W> {
        let frame_content_bytes = usize::try_from(frame_content_bytes).unwrap_or(usize::MAX);
        Writer {
            destination,
            compressor: Compressor::with_settings(settings),
            several: SeveralFrames::with_settings(settings),
            frame_content_bytes,
            content: Vec::new(),
            compressed: Vec::new(),
            written_bytes: 0,
            table: SeekTable::new(),
        }
    }

    /// Ends the frame here, so that what comes next opens without what came before: call it between two files that go
    /// into one. With nothing written since the last frame, it does nothing. It does not wait for the frames that other threads
    /// are at: `flush` does.
    ///
    /// # Errors
    ///
    /// The destination's error. What is not written yet is kept, and written by the next call. With several threads,
    /// that of one that panicked too ([`thread_panic_of`](crate::stream::thread_panic_of)), at every later call.
    pub fn end_frame(&mut self) -> io::Result<()> {
        self.write_compressed()?;
        self.compress_frame()?;
        self.write_compressed()
    }

    /// How much content was written, that of the frame to come included: where what comes next will be.
    #[must_use]
    pub fn position(&self) -> u64 {
        let pending_bytes = u64::try_from(self.content.len()).unwrap_or(u64::MAX);
        let in_progress = self
            .several
            .as_ref()
            .map_or(0, SeveralFrames::content_bytes);
        self.table.content_bytes() + in_progress + pending_bytes
    }

    /// The destination.
    pub fn get_ref(&self) -> &W {
        &self.destination
    }

    /// Writes the last frame and the table, and gives the destination back.
    ///
    /// # Errors
    ///
    /// The destination's error: the file has no whole table then.
    pub fn finish(mut self) -> io::Result<W> {
        self.end_frame()?;
        self.write_all_frames()?;
        self.destination.write_all(&self.table.to_checked_bytes())?;
        self.destination.flush()?;
        Ok(self.destination)
    }

    /// The content held becomes a frame, counted in the table and not written yet.
    fn compress_frame(&mut self) -> io::Result<()> {
        if self.content.is_empty() {
            return Ok(());
        }
        if self.several.is_some() {
            return self.hand_frame_over();
        }
        self.compressor
            .compress_into(&self.content, &mut self.compressed);
        self.written_bytes = 0;
        if let Err(error) = self.count_frame(self.compressed.len(), self.content.len()) {
            self.compressed.clear();
            return Err(error);
        }
        self.content.clear();
        Ok(())
    }

    /// Counts in the table a frame that holds `content_bytes`.
    fn count_frame(&mut self, compressed_bytes: usize, content_bytes: usize) -> io::Result<()> {
        // Content of 1 GiB at most, and a frame is a little larger than its content at worst.
        let compressed_bytes = u32::try_from(compressed_bytes).unwrap_or(u32::MAX);
        let content_bytes = u32::try_from(content_bytes).unwrap_or(u32::MAX);
        self.table
            .add_frame(compressed_bytes, content_bytes)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))
    }

    /// Leaves the content held to the threads.
    fn hand_frame_over(&mut self) -> io::Result<()> {
        let Some(several) = &mut self.several else {
            return Ok(());
        };
        // Known before the frame is compressed: its content stays here, as without threads.
        let frame_count = self.table.frame_count() + several.frame_count();
        let frame_count = u32::try_from(frame_count).unwrap_or(u32::MAX);
        if frame_count >= LARGEST_FRAME_COUNT {
            let error = SeekTableError::TooManyFrames {
                frame_count: frame_count.saturating_add(1),
            };
            return Err(io::Error::new(io::ErrorKind::InvalidInput, error));
        }
        several.add(&mut self.content);
        if several.has_a_batch() {
            self.give_batch()?;
            self.write_frames(Wait::Never)?;
        }
        Ok(())
    }

    /// Gives a thread the frames that wait, once there is room for them.
    fn give_batch(&mut self) -> io::Result<()> {
        while self.several.as_ref().is_some_and(SeveralFrames::is_full) {
            self.write_next_frames(Wait::UntilFinished)?;
        }
        if let Some(several) = &mut self.several {
            several.give_batch();
        }
        Ok(())
    }

    /// Writes every frame that was left to the threads.
    fn write_all_frames(&mut self) -> io::Result<()> {
        self.give_batch()?;
        self.write_frames(Wait::UntilFinished)
    }

    /// Writes the frames that are over, or all of those that threads are at when `wait` says to wait.
    fn write_frames(&mut self, wait: Wait) -> io::Result<()> {
        while self.write_next_frames(wait)? {}
        Ok(())
    }

    /// Writes the next frames that a thread has compressed. `false` when there are none.
    fn write_next_frames(&mut self, wait: Wait) -> io::Result<bool> {
        let Some(several) = &mut self.several else {
            return Ok(false);
        };
        let Some(frames) = several.collect(wait)? else {
            return Ok(false);
        };
        several.reuse(core::mem::replace(&mut self.compressed, frames.bytes));
        for (compressed_bytes, content_bytes) in frames.lengths {
            self.count_frame(compressed_bytes, content_bytes)?;
        }
        self.write_compressed()?;
        Ok(true)
    }

    /// Writes what is compressed. After an error, the next call goes on where this one stopped.
    fn write_compressed(&mut self) -> io::Result<()> {
        while let Some(rest) = self.compressed.get(self.written_bytes..) {
            if rest.is_empty() {
                break;
            }
            match self.destination.write(rest) {
                Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
                Ok(byte_count) => self.written_bytes += byte_count,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error),
            }
        }
        self.compressed.clear();
        self.written_bytes = 0;
        Ok(())
    }
}

impl<W: Write> Write for Writer<W> {
    fn write(&mut self, content: &[u8]) -> io::Result<usize> {
        if self.content.len() == self.frame_content_bytes {
            self.end_frame()?;
        }
        let room = self.frame_content_bytes - self.content.len();
        let taken = content.get(..room).unwrap_or(content);
        self.content.extend_from_slice(taken);
        Ok(taken.len())
    }

    /// Ends the frame, so that all that was written is in the destination. The table comes with
    /// [`Writer::finish`] only.
    fn flush(&mut self) -> io::Result<()> {
        self.end_frame()?;
        self.write_all_frames()?;
        self.destination.flush()
    }
}
