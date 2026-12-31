// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The table that ends a seekable file: a skippable frame, an entry for each frame before it, and a footer that is found
//! from the end of the file.
//!
//! The format gives the table no checksum: one bit changed in it moves all that comes after, and other bytes of the
//! content would be given for those asked. The files that we write have one more frame, right before the table: a
//! skippable one, that holds the checksum of the table. The table counts it as a frame of no content, which the format
//! allows, so that any other program opens the file as before.

use alloc::vec::Vec;
use core::fmt;

use crate::frame_info::frame_compressed_size;
use crate::xxhash64::xxh64;

/// The most frames a table may count, as `ZSTD_SEEKABLE_MAXFRAMES`.
pub const LARGEST_FRAME_COUNT: u32 = 0x0800_0000;

/// The most content one frame may hold, 1 GiB, as `ZSTD_SEEKABLE_MAX_FRAME_DECOMPRESSED_SIZE`.
pub const LARGEST_FRAME_CONTENT_BYTES: u32 = 1 << 30;

/// `Skippable_Magic_Number` of the frame that holds the table.
const TABLE_MAGIC_NUMBER: u32 = 0x184D_2A5E;
/// `Seekable_Magic_Number`: the last four bytes of the file.
const SEEKABLE_MAGIC_NUMBER: u32 = 0x8F92_EAB1;
/// `Skippable_Magic_Number` and `Frame_Size`.
const HEADER_BYTES: usize = 8;
/// `Number_Of_Frames`, `Seek_Table_Descriptor` and `Seekable_Magic_Number`.
pub(super) const FOOTER_BYTES: usize = 9;
const DESCRIPTOR_IN_FOOTER: usize = 4;
const MAGIC_NUMBER_IN_FOOTER: usize = 5;
/// `Compressed_Size` and `Decompressed_Size`, then the checksum if there is one.
const ENTRY_BYTES: usize = 8;
const CHECKSUM_BYTES: usize = 4;
/// The checksum of a frame of no content, the low half of the XXH64 of no byte.
const CHECKSUM_OF_NOTHING: u32 = 0x51D8_E999;
/// `Checksum_Flag` of the descriptor.
const CHECKSUM_FLAG: u8 = 0b1000_0000;
/// `Reserved_Bits` of the descriptor: a file that sets one is of a later format.
const RESERVED_BITS: u8 = 0b0111_1100;
/// The start of the frame that holds the checksum of the table: another `Skippable_Magic_Number`, its `Frame_Size`, and
/// a mark, since anybody may write a skippable frame.
const CHECK_FRAME_START: [u8; 12] = *b"\x5d\x2a\x4d\x18\x0c\x00\x00\x00seek";
/// The start, then the XXH64 of the table, its header and its footer included.
pub(super) const CHECK_FRAME_BYTES: usize = CHECK_FRAME_START.len() + size_of::<u64>();

/// One frame of a seekable file: where it is in the file, and what it holds of the content.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct SeekableFrame {
    /// Where the frame starts in the file.
    pub compressed_start: u64,
    /// The length of the frame.
    pub compressed_bytes: u32,
    /// Where what it holds starts in the content.
    pub content_start: u64,
    /// The length of what it holds.
    pub content_bytes: u32,
    /// The checksum of what it holds, the low half of its XXH64, when the table has one.
    pub checksum: Option<u32>,
}

/// Why a seekable file is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SeekTableError {
    /// The file does not end with a table.
    NoTable,
    /// The table is of a later format: a bit that is still reserved is set.
    ReservedBits {
        /// The `Seek_Table_Descriptor` found.
        descriptor: u8,
    },
    /// More frames than [`LARGEST_FRAME_COUNT`].
    TooManyFrames {
        /// The number of frames.
        frame_count: u32,
    },
    /// The table would start before the file does.
    TableLargerThanFile {
        /// The length of the table.
        table_bytes: u64,
        /// The length of the file.
        file_bytes: u64,
    },
    /// The table does not start as a skippable frame of its length.
    WrongHeader {
        /// The `Skippable_Magic_Number` found.
        magic_number: u32,
        /// The `Frame_Size` found.
        frame_size: u32,
    },
    /// The table does not have the checksum that the file holds for it: the table is damaged, and the frames may be good.
    WrongTableChecksum {
        /// The checksum that the file holds.
        stored: u64,
        /// The checksum found.
        computed: u64,
    },
    /// The frame that holds the checksum of the table does not start as it must: the file is damaged there.
    DamagedCheckFrame,
    /// The frames that the table counts do not fill the file up to the table.
    FramesDoNotFillTheFile {
        /// The length of all the frames of the table.
        frames_bytes: u64,
        /// What the file holds before the table.
        bytes_before_table: u64,
    },
    /// A frame larger than [`LARGEST_FRAME_CONTENT_BYTES`], or of no byte, asked of a writer.
    FrameContentOutOfRange {
        /// The length asked for.
        content_bytes: u32,
    },
    /// There is no frame of this number.
    NoSuchFrame {
        /// The number asked for.
        index: usize,
        /// How many frames there are.
        frame_count: usize,
    },
    /// A frame does not hold as much as the table says.
    WrongContentSize {
        /// The number of the frame.
        index: usize,
        /// The length that the table gives.
        stored_bytes: u32,
        /// The length found.
        found_bytes: usize,
    },
    /// What a frame holds does not have the checksum of the table.
    WrongChecksum {
        /// The number of the frame.
        index: usize,
        /// The checksum of the table.
        stored: u32,
        /// The checksum found.
        computed: u32,
    },
}

/// An error value of the standard kind, for callers that box or chain errors.
impl core::error::Error for SeekTableError {}

impl fmt::Display for SeekTableError {
    #[expect(
        clippy::too_many_lines,
        reason = "one arm for each error, and nothing else"
    )]
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SeekTableError::NoTable => write!(formatter, "the file does not end with a seek table"),
            SeekTableError::ReservedBits { descriptor } => write!(
                formatter,
                "the seek table is of a later format: its descriptor is {descriptor:#04x}"
            ),
            SeekTableError::TooManyFrames { frame_count } => write!(
                formatter,
                "{frame_count} frames in the seek table, above the limit of {LARGEST_FRAME_COUNT}"
            ),
            SeekTableError::TableLargerThanFile {
                table_bytes,
                file_bytes,
            } => write!(
                formatter,
                "a seek table of {table_bytes} bytes in a file of {file_bytes} bytes"
            ),
            SeekTableError::WrongHeader {
                magic_number,
                frame_size,
            } => write!(
                formatter,
                "the seek table starts with {magic_number:#010x} and a size of {frame_size}, which are not its own"
            ),
            SeekTableError::WrongTableChecksum { stored, computed } => write!(
                formatter,
                "the seek table is damaged: it has the checksum {computed:#018x}, and the file says {stored:#018x}"
            ),
            SeekTableError::DamagedCheckFrame => write!(
                formatter,
                "the frame before the seek table is damaged: it holds the checksum of the table"
            ),
            SeekTableError::FramesDoNotFillTheFile {
                frames_bytes,
                bytes_before_table,
            } => write!(
                formatter,
                "the seek table counts {frames_bytes} bytes of frames, and {bytes_before_table} bytes come before it"
            ),
            SeekTableError::FrameContentOutOfRange { content_bytes } => write!(
                formatter,
                "frames of {content_bytes} bytes of content: from 1 to {LARGEST_FRAME_CONTENT_BYTES} are accepted"
            ),
            SeekTableError::NoSuchFrame { index, frame_count } => {
                write!(formatter, "frame {index} of a file of {frame_count} frames")
            }
            SeekTableError::WrongContentSize {
                index,
                stored_bytes,
                found_bytes,
            } => write!(
                formatter,
                "frame {index} holds {found_bytes} bytes, and the seek table says {stored_bytes}"
            ),
            SeekTableError::WrongChecksum {
                index,
                stored,
                computed,
            } => write!(
                formatter,
                "frame {index} has the checksum {computed:#010x}, and the seek table says {stored:#010x}"
            ),
        }
    }
}

/// Where a frame ends, in the file and in the content: it starts where the one before ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct FrameEnd {
    compressed: u64,
    content: u64,
}

/// Where each frame of a seekable file is.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SeekTable {
    ends: Vec<FrameEnd>,
    /// One for each frame, or none at all.
    checksums: Vec<u32>,
}

/// What the end of a file says of its table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct TableFooter {
    frame_count: u32,
    has_checksums: bool,
}

impl TableFooter {
    /// Reads the last bytes of a file.
    pub(super) fn read(footer: [u8; FOOTER_BYTES]) -> Result<TableFooter, SeekTableError> {
        if number_at(&footer, MAGIC_NUMBER_IN_FOOTER) != SEEKABLE_MAGIC_NUMBER {
            return Err(SeekTableError::NoTable);
        }
        let descriptor = footer[DESCRIPTOR_IN_FOOTER];
        if descriptor & RESERVED_BITS != 0 {
            return Err(SeekTableError::ReservedBits { descriptor });
        }
        let frame_count = number_at(&footer, 0);
        if frame_count > LARGEST_FRAME_COUNT {
            return Err(SeekTableError::TooManyFrames { frame_count });
        }
        Ok(TableFooter {
            frame_count,
            has_checksums: descriptor & CHECKSUM_FLAG != 0,
        })
    }

    fn entry_bytes(self) -> usize {
        if self.has_checksums {
            ENTRY_BYTES + CHECKSUM_BYTES
        } else {
            ENTRY_BYTES
        }
    }

    /// The length of the whole table, its header and its footer included. It is compared to that of the file before
    /// a byte of it is read.
    pub(super) fn table_bytes(self, file_bytes: u64) -> Result<u64, SeekTableError> {
        let entries_bytes = u64::from(self.frame_count) * to_u64(self.entry_bytes());
        let table_bytes = entries_bytes + to_u64(HEADER_BYTES + FOOTER_BYTES);
        if table_bytes > file_bytes {
            return Err(SeekTableError::TableLargerThanFile {
                table_bytes,
                file_bytes,
            });
        }
        Ok(table_bytes)
    }
}

impl SeekTable {
    /// The table of a file of no frame.
    #[must_use]
    pub fn new() -> SeekTable {
        SeekTable::default()
    }

    /// Reads the table of `file`, the whole seekable file.
    ///
    /// # Errors
    ///
    /// A [`SeekTableError`] when the file does not end with a table, or when the table does not fit it.
    pub fn of_file(file: &[u8]) -> Result<SeekTable, SeekTableError> {
        let footer = file.last_chunk().ok_or(SeekTableError::NoTable)?;
        let footer = TableFooter::read(*footer)?;
        let table_bytes = footer.table_bytes(to_u64(file.len()))?;
        let table_start = usize::try_from(table_bytes).map_or(0, |bytes| file.len() - bytes);
        let (before, table) = file.split_at_checked(table_start).unwrap_or_default();
        SeekTable::read(footer, table, before, to_u64(table_start))
    }

    /// Reads `table`, the last bytes of a file, `bytes_before_table` after its start. `before` ends right before it.
    pub(super) fn read(
        footer: TableFooter,
        table: &[u8],
        before: &[u8],
        bytes_before_table: u64,
    ) -> Result<SeekTable, SeekTableError> {
        let stored_checksum = checksum_stored_before(before);
        if let Some(stored) = stored_checksum {
            let computed = xxh64(table, 0);
            if computed != stored {
                return Err(SeekTableError::WrongTableChecksum { stored, computed });
            }
        }
        let (header, rest) = table.split_at_checked(HEADER_BYTES).unwrap_or_default();
        let (magic_number, frame_size) = (number_at(header, 0), number_at(header, 4));
        if magic_number != TABLE_MAGIC_NUMBER || u64::from(frame_size) != to_u64(rest.len()) {
            return Err(SeekTableError::WrongHeader {
                magic_number,
                frame_size,
            });
        }
        let entries = rest.get(..rest.len().saturating_sub(FOOTER_BYTES));
        let mut seek_table = SeekTable::new();
        for entry in entries
            .unwrap_or_default()
            .chunks_exact(footer.entry_bytes())
        {
            seek_table.add_end(number_at(entry, 0), number_at(entry, 4));
            if footer.has_checksums {
                seek_table.checksums.push(number_at(entry, ENTRY_BYTES));
            }
        }
        let frames_bytes = seek_table.end().compressed;
        if frames_bytes != bytes_before_table {
            return Err(SeekTableError::FramesDoNotFillTheFile {
                frames_bytes,
                bytes_before_table,
            });
        }
        if stored_checksum.is_none() && seek_table.ends_with_a_damaged_check_frame(before) {
            return Err(SeekTableError::DamagedCheckFrame);
        }
        if stored_checksum.is_some() {
            // The frame of the checksum is ours: whoever counts the frames of the content does not see it.
            seek_table.ends.pop();
            seek_table.checksums.truncate(seek_table.ends.len());
        }
        Ok(seek_table)
    }

    /// Whether the last frame has the length and the content of the one that holds the checksum of the table, and is no whole frame:
    /// `decompress` would refuse the file there. Another program may well end its content with an empty frame of this length.
    fn ends_with_a_damaged_check_frame(&self, before: &[u8]) -> bool {
        let last_index = self.ends.len().checked_sub(1);
        let last = last_index.and_then(|index| self.frame(index));
        let is_of_its_length = last.is_some_and(|last| {
            last.content_bytes == 0
                && usize::try_from(last.compressed_bytes) == Ok(CHECK_FRAME_BYTES)
        });
        let bytes: Option<&[u8; CHECK_FRAME_BYTES]> = before.last_chunk();
        is_of_its_length
            && bytes.is_some_and(|bytes| frame_compressed_size(bytes) != Ok(CHECK_FRAME_BYTES))
    }

    /// Adds the frame that comes next in the file: its length, and that of what it holds.
    ///
    /// # Errors
    ///
    /// [`SeekTableError::TooManyFrames`] when the table has [`LARGEST_FRAME_COUNT`] frames already.
    pub fn add_frame(
        &mut self,
        compressed_bytes: u32,
        content_bytes: u32,
    ) -> Result<(), SeekTableError> {
        let frame_count = u32::try_from(self.ends.len()).unwrap_or(u32::MAX);
        if frame_count >= LARGEST_FRAME_COUNT {
            return Err(SeekTableError::TooManyFrames {
                frame_count: frame_count.saturating_add(1),
            });
        }
        // A table has a checksum for each of its frames, or none.
        self.checksums.clear();
        self.add_end(compressed_bytes, content_bytes);
        Ok(())
    }

    /// Two numbers of 32 bits, fewer than `LARGEST_FRAME_COUNT` times: 64 bits hold the sums.
    fn add_end(&mut self, compressed_bytes: u32, content_bytes: u32) {
        let start = self.end();
        self.ends.push(FrameEnd {
            compressed: start.compressed + u64::from(compressed_bytes),
            content: start.content + u64::from(content_bytes),
        });
    }

    fn end(&self) -> FrameEnd {
        self.ends.last().copied().unwrap_or_default()
    }

    /// What ends the file: a frame that holds the checksum of the table, then the table. Whoever reads the file with
    /// this crate learns of any damage to its table. Any other program opens it too.
    #[must_use]
    pub fn to_checked_bytes(&self) -> Vec<u8> {
        let mut counted = self.clone();
        counted.add_end(u32::try_from(CHECK_FRAME_BYTES).unwrap_or(u32::MAX), 0);
        if !counted.checksums.is_empty() {
            counted.checksums.push(CHECKSUM_OF_NOTHING);
        }
        let table = counted.to_bytes();
        let checksum = xxh64(&table, 0).to_le_bytes();
        [CHECK_FRAME_START.as_slice(), &checksum, &table].concat()
    }

    /// The table alone, as the skippable frame that ends the file: nothing would say that it is damaged, so take
    /// [`to_checked_bytes`](SeekTable::to_checked_bytes) for a file of yours.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let has_checksums = !self.checksums.is_empty();
        let footer = TableFooter {
            frame_count: u32::try_from(self.ends.len()).unwrap_or(u32::MAX),
            has_checksums,
        };
        let frame_size = self.ends.len() * footer.entry_bytes() + FOOTER_BYTES;
        let mut bytes = Vec::with_capacity(HEADER_BYTES + frame_size);
        bytes.extend(TABLE_MAGIC_NUMBER.to_le_bytes());
        // `LARGEST_FRAME_COUNT` entries of twelve bytes are fewer than 2^32 bytes.
        bytes.extend(u32::try_from(frame_size).unwrap_or(u32::MAX).to_le_bytes());
        for frame in self.frames() {
            bytes.extend(frame.compressed_bytes.to_le_bytes());
            bytes.extend(frame.content_bytes.to_le_bytes());
            bytes.extend(frame.checksum.map(u32::to_le_bytes).iter().flatten());
        }
        bytes.extend(footer.frame_count.to_le_bytes());
        bytes.push(if has_checksums { CHECKSUM_FLAG } else { 0 });
        bytes.extend(SEEKABLE_MAGIC_NUMBER.to_le_bytes());
        bytes
    }

    /// How many frames the file has.
    #[must_use]
    pub fn frame_count(&self) -> usize {
        self.ends.len()
    }

    /// The length of the whole content.
    #[must_use]
    pub fn content_bytes(&self) -> u64 {
        self.end().content
    }

    /// The frame of number `index`, counted from zero.
    #[must_use]
    pub fn frame(&self, index: usize) -> Option<SeekableFrame> {
        let end = self.ends.get(index)?;
        let start = match index.checked_sub(1) {
            Some(before) => *self.ends.get(before)?,
            None => FrameEnd::default(),
        };
        Some(SeekableFrame {
            compressed_start: start.compressed,
            compressed_bytes: difference(start.compressed, end.compressed),
            content_start: start.content,
            content_bytes: difference(start.content, end.content),
            checksum: self.checksums.get(index).copied(),
        })
    }

    /// Every frame, in the order of the file.
    pub fn frames(&self) -> impl Iterator<Item = SeekableFrame> + '_ {
        (0..self.frame_count()).filter_map(|index| self.frame(index))
    }

    /// The number of the frame that holds the byte of the content at `position`; none past its end.
    #[must_use]
    pub fn frame_at(&self, position: u64) -> Option<usize> {
        let index = self.ends.partition_point(|end| end.content <= position);
        (index < self.ends.len()).then_some(index)
    }
}

/// The checksum of the table, when the bytes `before` it end with the frame that holds one.
fn checksum_stored_before(before: &[u8]) -> Option<u64> {
    let frame: &[u8; CHECK_FRAME_BYTES] = before.last_chunk()?;
    let (start, checksum) = frame.split_last_chunk()?;
    (*start == CHECK_FRAME_START).then(|| u64::from_le_bytes(*checksum))
}

/// The number of 32 bits at `start` of `bytes`; zero where there is none.
fn number_at(bytes: &[u8], start: usize) -> u32 {
    let number = bytes.get(start..).and_then(<[u8]>::first_chunk);
    number.copied().map_or(0, u32::from_le_bytes)
}

/// The length of a frame, which was given in 32 bits.
fn difference(start: u64, end: u64) -> u32 {
    u32::try_from(end - start).unwrap_or(u32::MAX)
}

fn to_u64(bytes: usize) -> u64 {
    u64::try_from(bytes).unwrap_or(u64::MAX)
}
