// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The reader of a seekable file: the table first, then only the frames that hold what is asked for.

use alloc::vec::Vec;
use std::fmt;
use std::io::{self, Read, Seek, SeekFrom};

use super::table::{
    CHECK_FRAME_BYTES, FOOTER_BYTES, LARGEST_FRAME_CONTENT_BYTES, SeekTable, SeekTableError,
    SeekableFrame, TableFooter,
};
use crate::decode::{Decoder, content_checksum};
use crate::frame_info::{ContentSize, frame_content_size};
use crate::limits::DecoderLimits;
use crate::stream::refusal_as_io_error;

/// The magic number of a frame, and the longest header after it (RFC 8878, 3.1.1.1).
const LARGEST_HEAD_BYTES: u64 = 4 + 14;

/// Reads the content of a seekable file from wherever it is asked to.
///
/// It holds the table and one frame. The errors are those of the source, or of kind
/// [`io::ErrorKind::InvalidData`]: a table refused ([`table_refusal_of`]), or a frame
/// ([`refusal_of`](crate::stream::refusal_of)).
///
/// ```no_run
/// use std::fs::File;
/// use std::io::{Read, Seek, SeekFrom};
///
/// use bitcoin2050_zstd::seekable::Reader;
///
/// # fn main() -> std::io::Result<()> {
/// let mut reader = Reader::new(File::open("log.zst")?)?;
/// println!("{} bytes in {} frames", reader.table().content_bytes(), reader.table().frame_count());
/// // The last thousand bytes: the last frame alone is decompressed, or the last two.
/// reader.seek(SeekFrom::End(-1000))?;
/// let mut end = String::new();
/// reader.read_to_string(&mut end)?;
/// # Ok(())
/// # }
/// ```
pub struct Reader<R> {
    source: R,
    table: SeekTable,
    decoder: Decoder,
    /// Where the next byte is read, in the content.
    position: u64,
    /// The frame that `content` holds.
    held_frame: Option<usize>,
    content: Vec<u8>,
    compressed: Vec<u8>,
}

impl<R> fmt::Debug for Reader<R> {
    /// Without the frame it holds, nor the table: a large file has many frames.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Reader")
            .field("position", &self.position)
            .field("content_bytes", &self.table.content_bytes())
            .field("frame_count", &self.table.frame_count())
            .finish_non_exhaustive()
    }
}

impl<R: Read + Seek> Reader<R> {
    /// Reads the table at the end of `source`, which holds the seekable file and nothing else. A frame may
    /// hold up to [`LARGEST_FRAME_CONTENT_BYTES`].
    ///
    /// # Errors
    ///
    /// The source's error, or the refusal of the table.
    pub fn new(source: R) -> io::Result<Reader<R>> {
        let largest_frame = u64::from(LARGEST_FRAME_CONTENT_BYTES);
        Reader::with_limits(source, DecoderLimits::for_output(largest_frame))
    }

    /// As [`Reader::new`], with other limits: they are those of one frame, which is what the reader holds.
    ///
    /// # Errors
    ///
    /// The source's error, or the refusal of the table.
    pub fn with_limits(mut source: R, limits: DecoderLimits) -> io::Result<Reader<R>> {
        let table = read_table(&mut source)?;
        Ok(Reader {
            source,
            table,
            decoder: Decoder::new(limits),
            position: 0,
            held_frame: None,
            content: Vec::new(),
            compressed: Vec::new(),
        })
    }

    /// Where each frame is.
    pub fn table(&self) -> &SeekTable {
        &self.table
    }

    /// What the frame of number `index` holds. The position does not move.
    ///
    /// # Errors
    ///
    /// [`SeekTableError::NoSuchFrame`], the source's error, or the refusal of the frame.
    pub fn frame_content(&mut self, index: usize) -> io::Result<&[u8]> {
        if self.held_frame != Some(index) {
            self.hold_frame(index)?;
        }
        Ok(&self.content)
    }

    /// Compares the table with what each frame says of itself: a file of another program has no checksum of its table,
    /// and a damaged table gives other bytes of the content than those asked for. It reads some twenty bytes a frame,
    /// and opens a frame that does not say how much it holds. A file of [`Writer`](super::Writer) needs none of this.
    ///
    /// The position does not move.
    ///
    /// # Errors
    ///
    /// [`SeekTableError::WrongContentSize`], the source's error, or the refusal of a frame.
    pub fn check_table(&mut self) -> io::Result<()> {
        for index in 0..self.table.frame_count() {
            let Some(frame) = self.table.frame(index) else {
                break;
            };
            self.source.seek(SeekFrom::Start(frame.compressed_start))?;
            let head_bytes = u64::from(frame.compressed_bytes).min(LARGEST_HEAD_BYTES);
            let mut head = Vec::new();
            (&mut self.source).take(head_bytes).read_to_end(&mut head)?;
            let size = frame_content_size(&head).map_err(refusal_as_io_error)?;
            let ContentSize::Known(found) = size else {
                self.frame_content(index)?;
                continue;
            };
            if found != u64::from(frame.content_bytes) {
                return Err(table_error_as_io_error(SeekTableError::WrongContentSize {
                    index,
                    stored_bytes: frame.content_bytes,
                    found_bytes: usize::try_from(found).unwrap_or(usize::MAX),
                }));
            }
        }
        Ok(())
    }

    /// The source.
    pub fn get_ref(&self) -> &R {
        &self.source
    }

    /// Gives the source back, wherever its own position is.
    pub fn into_inner(self) -> R {
        self.source
    }

    fn hold_frame(&mut self, index: usize) -> io::Result<()> {
        let Some(frame) = self.table.frame(index) else {
            let frame_count = self.table.frame_count();
            let error = SeekTableError::NoSuchFrame { index, frame_count };
            return Err(io::Error::new(io::ErrorKind::InvalidInput, error));
        };
        self.held_frame = None;
        self.source.seek(SeekFrom::Start(frame.compressed_start))?;
        self.compressed.clear();
        let compressed_bytes = u64::from(frame.compressed_bytes);
        // The memory grows with what the source gives, not with what the table says.
        (&mut self.source)
            .take(compressed_bytes)
            .read_to_end(&mut self.compressed)?;
        self.decoder
            .decompress_into(&self.compressed, None, &mut self.content)
            .map_err(refusal_as_io_error)?;
        check_content(index, frame, &self.content).map_err(table_error_as_io_error)?;
        self.held_frame = Some(index);
        Ok(())
    }
}

impl<R: Read + Seek> Read for Reader<R> {
    fn read(&mut self, destination: &mut [u8]) -> io::Result<usize> {
        let position = self.position;
        let Some(index) = self.table.frame_at(position) else {
            return Ok(0);
        };
        if destination.is_empty() {
            return Ok(0);
        }
        let content_start = self
            .table
            .frame(index)
            .map_or(0, |frame| frame.content_start);
        let content = self.frame_content(index)?;
        let start = usize::try_from(position - content_start).unwrap_or(usize::MAX);
        let read_bytes = content.get(start..).unwrap_or_default().read(destination)?;
        self.position += u64::try_from(read_bytes).unwrap_or(u64::MAX);
        Ok(read_bytes)
    }
}

impl<R: Read + Seek> Seek for Reader<R> {
    /// Moves the position in the content: nothing is read before the next [`Read::read`].
    fn seek(&mut self, target: SeekFrom) -> io::Result<u64> {
        let moved = match target {
            SeekFrom::Start(position) => Some(position),
            SeekFrom::End(offset) => self.table.content_bytes().checked_add_signed(offset),
            SeekFrom::Current(offset) => self.position.checked_add_signed(offset),
        };
        self.position = moved.ok_or(io::ErrorKind::InvalidInput)?;
        Ok(self.position)
    }
}

/// The refusal of a table that an [`io::Error`] of a [`Reader`] carries, if it carries one.
#[must_use]
pub fn table_refusal_of(error: &io::Error) -> Option<&SeekTableError> {
    error.get_ref()?.downcast_ref::<SeekTableError>()
}

fn table_error_as_io_error(error: SeekTableError) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, error)
}

fn read_table<R: Read + Seek>(source: &mut R) -> io::Result<SeekTable> {
    let file_bytes = source.seek(SeekFrom::End(0))?;
    let mut footer = [0; FOOTER_BYTES];
    let Some(footer_start) = file_bytes.checked_sub(as_u64(FOOTER_BYTES)) else {
        return Err(table_error_as_io_error(SeekTableError::NoTable));
    };
    source.seek(SeekFrom::Start(footer_start))?;
    source.read_exact(&mut footer)?;
    let footer = TableFooter::read(footer).map_err(table_error_as_io_error)?;
    let table_bytes = footer
        .table_bytes(file_bytes)
        .map_err(table_error_as_io_error)?;
    let table_start = file_bytes - table_bytes;
    // A little more is read, where the checksum of the table is.
    let check_bytes = table_start.min(as_u64(CHECK_FRAME_BYTES));
    source.seek(SeekFrom::Start(table_start - check_bytes))?;
    let mut end = Vec::new();
    source
        .take(check_bytes + table_bytes)
        .read_to_end(&mut end)?;
    let check_length = usize::try_from(check_bytes).unwrap_or(usize::MAX);
    let (before, table) = end.split_at_checked(check_length).unwrap_or_default();
    SeekTable::read(footer, table, before, table_start).map_err(table_error_as_io_error)
}

fn as_u64(byte_count: usize) -> u64 {
    u64::try_from(byte_count).unwrap_or(u64::MAX)
}

/// Compares what a frame holds to what the table says of it.
fn check_content(index: usize, frame: SeekableFrame, content: &[u8]) -> Result<(), SeekTableError> {
    if u32::try_from(content.len()) != Ok(frame.content_bytes) {
        return Err(SeekTableError::WrongContentSize {
            index,
            stored_bytes: frame.content_bytes,
            found_bytes: content.len(),
        });
    }
    let Some(stored) = frame.checksum else {
        return Ok(());
    };
    let computed = content_checksum(content);
    if computed != stored {
        return Err(SeekTableError::WrongChecksum {
            index,
            stored,
            computed,
        });
    }
    Ok(())
}
