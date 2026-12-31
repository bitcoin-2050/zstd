// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! What frames say about themselves, read without decoding them, and skippable frames written
//! and read. The C library's functions of the same purpose, `facebook/zstd@5a241e6
//! lib/zstd.h`, give the shape: `ZSTD_getFrameHeader`, `ZSTD_getFrameContentSize`, `ZSTD_findFrameCompressedSize`, `ZSTD_findDecompressedSize`,
//! `ZSTD_isSkippableFrame`, `ZSTD_writeSkippableFrame`,
//! `ZSTD_readSkippableFrame` and `ZSTD_compressBound`. Written from the
//! format (RFC 8878, 3.1); the bound is our encoder's own, proven by a test on it.
//!
//! A frame is walked with the decoder's own readers and its structural refusals (a
//! reserved block type, a block above `Block_Maximum_Size`, an empty compressed block, a
//! section cut short): a frame these functions accept is one whose blocks the decoder
//! will read, and a refusal is the decoder's [`DecodeError`].

use alloc::vec::Vec;
use core::fmt;

#[cfg(feature = "compress")]
use crate::block_partition::FINE_CHUNK_BYTES;
use crate::decode::{
    BLOCK_HEADER_BYTES, CHECKSUM_BYTES, COMPRESSED_BLOCK, DecodeError, MAGIC_NUMBER_BYTES,
    RAW_BLOCK, RLE_BLOCK, SKIPPABLE_SIZE_BYTES, Section, is_skippable_magic_number,
    read_block_header, read_frame_header, read_magic_number, read_skippable_size,
};
pub use crate::decode::{FRAME_MAGIC_NUMBER, FrameHeader, SKIPPABLE_MAGIC_NUMBER_BASE};
use crate::window::block_maximum_size_bytes;

/// The sixteen skippable magic numbers: `0x184D2A50` plus a variant from 0 to 15
/// (RFC 8878, 3.1.2).
const LARGEST_SKIPPABLE_VARIANT: u8 = 15;
/// The most bytes of our frame header: magic number, descriptor, window byte and an
/// 8-byte content size (RFC 8878, 3.1.1.1).
#[cfg(feature = "compress")]
const LARGEST_HEADER_BYTES: usize = MAGIC_NUMBER_BYTES + 1 + 1 + 8;
/// The smallest a whole block may be asked to be: the smallest window, a `WindowLog` of 10. The strongest levels cut a
/// larger block, and never finer than this.
#[cfg(feature = "compress")]
const SMALLEST_BLOCK_BYTES: usize = 1 << 10;
#[cfg(feature = "compress")]
const _: () = assert!(SMALLEST_BLOCK_BYTES <= FINE_CHUNK_BYTES);

/// Why a frame's information cannot be given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameInfoError {
    /// The frame is refused as the decoder refuses it.
    Frame(DecodeError),
    /// A skippable frame was asked for, and the input starts with another magic number.
    NotSkippable {
        /// The magic number read.
        magic_number: u32,
    },
    /// The frames announce more content in total than a 64-bit count holds.
    TotalOverflow {
        /// The frames counted before the sum overflowed.
        frames_counted: usize,
    },
}

impl fmt::Display for FrameInfoError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FrameInfoError::Frame(refusal) => write!(formatter, "{refusal}"),
            FrameInfoError::NotSkippable { magic_number } => {
                write!(
                    formatter,
                    "magic number {magic_number:#010x} is not a skippable frame's"
                )
            }
            FrameInfoError::TotalOverflow { frames_counted } => write!(
                formatter,
                "the content sizes overflow 64 bits after {frames_counted} frames"
            ),
        }
    }
}

impl core::error::Error for FrameInfoError {}

impl From<DecodeError> for FrameInfoError {
    fn from(refusal: DecodeError) -> FrameInfoError {
        FrameInfoError::Frame(refusal)
    }
}

/// The variant of a skippable frame's magic number, 0 to 15 (`magicVariant` of
/// `ZSTD_writeSkippableFrame`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SkippableVariant(u8);

/// A skippable variant above 15.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SkippableVariantOutOfRange {
    /// The variant asked for.
    pub variant: u8,
}

impl fmt::Display for SkippableVariantOutOfRange {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "skippable variant {} above {LARGEST_SKIPPABLE_VARIANT}",
            self.variant
        )
    }
}

impl core::error::Error for SkippableVariantOutOfRange {}

impl SkippableVariant {
    /// A variant, if from 0 to 15.
    ///
    /// # Errors
    ///
    /// [`SkippableVariantOutOfRange`] above 15.
    pub fn new(variant: u8) -> Result<SkippableVariant, SkippableVariantOutOfRange> {
        if variant > LARGEST_SKIPPABLE_VARIANT {
            return Err(SkippableVariantOutOfRange { variant });
        }
        Ok(SkippableVariant(variant))
    }

    /// The variant's number.
    #[must_use]
    pub fn value(self) -> u8 {
        self.0
    }

    /// The magic number it gives: `0x184D2A50` plus the variant.
    #[must_use]
    pub fn magic_number(self) -> u32 {
        SKIPPABLE_MAGIC_NUMBER_BASE + u32::from(self.0)
    }

    /// The variant of a skippable magic number.
    fn of_magic_number(magic_number: u32) -> SkippableVariant {
        let variant_bits = magic_number - SKIPPABLE_MAGIC_NUMBER_BASE;
        SkippableVariant(u8::try_from(variant_bits).unwrap_or(LARGEST_SKIPPABLE_VARIANT))
    }
}

/// The start of a frame, as `ZSTD_getFrameHeader` reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameHead {
    /// A Zstandard frame and its header.
    Zstandard(FrameHeader),
    /// A skippable frame: its variant, and the bytes of user data it announces.
    Skippable {
        /// The magic number's variant.
        variant: SkippableVariant,
        /// The user data announced.
        user_data_bytes: usize,
    },
}

/// The decompressed size of a frame or of an input, when the frames announce it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContentSize {
    /// Announced (skippable frames regenerate nothing: 0).
    Known(u64),
    /// A frame does not announce it (`ZSTD_CONTENTSIZE_UNKNOWN`): streaming decompression
    /// reads it in a memory bounded by its window.
    Unknown,
}

/// A skippable frame read whole: its variant and its user data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct SkippableFrame<'input> {
    /// The magic number's variant.
    pub variant: SkippableVariant,
    /// The user data.
    pub user_data: &'input [u8],
}

/// The head of the frame starting `input`: the header of a Zstandard frame, or the
/// variant and announced size of a skippable frame (`ZSTD_getFrameHeader`).
///
/// # Errors
///
/// The decoder's refusal of a magic number or a header ([`DecodeError::Truncated`],
/// [`DecodeError::UnknownMagicNumber`], [`DecodeError::ReservedBitSet`],
/// [`DecodeError::ReservedContentSize`]).
pub fn frame_head(input: &[u8]) -> Result<FrameHead, DecodeError> {
    let magic_number = read_magic_number(input)?;
    let after_magic = input.get(MAGIC_NUMBER_BYTES..).unwrap_or_default();
    if magic_number == FRAME_MAGIC_NUMBER {
        return Ok(FrameHead::Zstandard(read_frame_header(after_magic)?));
    }
    if is_skippable_magic_number(magic_number) {
        let user_data_bytes = read_skippable_size(after_magic)?;
        let variant = SkippableVariant::of_magic_number(magic_number);
        return Ok(FrameHead::Skippable {
            variant,
            user_data_bytes,
        });
    }
    Err(DecodeError::UnknownMagicNumber { magic_number })
}

/// Whether `input` starts with a skippable frame's magic number (`ZSTD_isSkippableFrame`).
#[must_use]
pub fn is_skippable_frame(input: &[u8]) -> bool {
    read_magic_number(input).is_ok_and(is_skippable_magic_number)
}

/// The content size announced by the frame starting `input` (`ZSTD_getFrameContentSize`):
/// a skippable frame's is 0.
///
/// # Errors
///
/// The refusals of [`frame_head`].
pub fn frame_content_size(input: &[u8]) -> Result<ContentSize, DecodeError> {
    match frame_head(input)? {
        FrameHead::Zstandard(header) => Ok(header
            .content_size
            .map_or(ContentSize::Unknown, ContentSize::Known)),
        FrameHead::Skippable { .. } => Ok(ContentSize::Known(0)),
    }
}

/// The bytes of the frame starting `input`, magic number to checksum, found by walking
/// its block headers without decoding the blocks (`ZSTD_findFrameCompressedSize`); a
/// skippable frame's is its user data and 8 bytes.
///
/// # Errors
///
/// The decoder's refusal of the frame's structure: a section cut short, a reserved
/// block type, a block above `Block_Maximum_Size`, an empty compressed block, or the
/// refusals of [`frame_head`].
pub fn frame_compressed_size(input: &[u8]) -> Result<usize, DecodeError> {
    let after_magic = input.get(MAGIC_NUMBER_BYTES..).unwrap_or_default();
    let frame_bytes_after_magic = match frame_head(input)? {
        FrameHead::Zstandard(header) => zstandard_frame_bytes(after_magic, &header)?,
        FrameHead::Skippable {
            user_data_bytes, ..
        } => skippable_frame_bytes(after_magic, user_data_bytes)?,
    };
    Ok(MAGIC_NUMBER_BYTES.saturating_add(frame_bytes_after_magic))
}

/// A skippable frame's bytes after its magic number, all present.
fn skippable_frame_bytes(after_magic: &[u8], user_data_bytes: usize) -> Result<usize, DecodeError> {
    let frame_bytes = SKIPPABLE_SIZE_BYTES.saturating_add(user_data_bytes);
    if frame_bytes > after_magic.len() {
        return Err(DecodeError::Truncated {
            section: Section::SkippableFrame,
            needed_bytes: frame_bytes,
            available_bytes: after_magic.len(),
        });
    }
    Ok(frame_bytes)
}

/// A Zstandard frame's bytes after its magic number: header, blocks, checksum.
fn zstandard_frame_bytes(after_magic: &[u8], header: &FrameHeader) -> Result<usize, DecodeError> {
    let block_maximum = block_maximum_size_bytes(header.window_size_bytes);
    let block_maximum_bytes = usize::try_from(block_maximum).unwrap_or(usize::MAX);
    let mut position = header.header_bytes;
    loop {
        let remaining = after_magic.get(position..).unwrap_or_default();
        let (block_bytes, is_last_block) = walk_block(remaining, block_maximum_bytes)?;
        position = position.saturating_add(block_bytes);
        if is_last_block {
            break;
        }
    }
    if !header.has_checksum {
        return Ok(position);
    }
    let checksum_field = after_magic.get(position..).unwrap_or_default();
    if checksum_field.len() < CHECKSUM_BYTES {
        return Err(DecodeError::Truncated {
            section: Section::Checksum,
            needed_bytes: CHECKSUM_BYTES,
            available_bytes: checksum_field.len(),
        });
    }
    Ok(position.saturating_add(CHECKSUM_BYTES))
}

/// One block's bytes, header included, with the decoder's structural refusals in its
/// order: the size against `Block_Maximum_Size`, the empty compressed block, the
/// content cut short.
fn walk_block(bytes: &[u8], block_maximum_bytes: usize) -> Result<(usize, bool), DecodeError> {
    let header = read_block_header(bytes)?;
    let (checked_size_bytes, content_bytes) = match header.block_type {
        RAW_BLOCK | COMPRESSED_BLOCK => (header.block_size, header.block_size),
        RLE_BLOCK => (header.block_size.max(1), 1),
        _ => return Err(DecodeError::ReservedBlockType),
    };
    if checked_size_bytes > block_maximum_bytes {
        return Err(DecodeError::BlockTooLarge {
            block_size_bytes: checked_size_bytes,
            block_maximum_bytes,
        });
    }
    if header.block_type == COMPRESSED_BLOCK && content_bytes == 0 {
        return Err(DecodeError::EmptyCompressedBlock);
    }
    let after_header = bytes.get(BLOCK_HEADER_BYTES..).unwrap_or_default();
    if content_bytes > after_header.len() {
        return Err(DecodeError::Truncated {
            section: Section::BlockContent,
            needed_bytes: content_bytes,
            available_bytes: after_header.len(),
        });
    }
    Ok((BLOCK_HEADER_BYTES + content_bytes, header.is_last))
}

/// The decompressed size of every frame of `input` together, when each announces its
/// own (`ZSTD_findDecompressedSize`): `input` must end at a frame boundary. Skippable
/// frames count 0. The sizes are the frames' word: an input from elsewhere may announce
/// anything, and the decoder's limits are what bound the memory.
///
/// # Errors
///
/// [`FrameInfoError::Frame`] for a frame refused by [`frame_compressed_size`], or for
/// an empty input ([`DecodeError::NoFrame`]); [`FrameInfoError::TotalOverflow`] when the
/// sum passes `u64::MAX`.
pub fn decompressed_size(input: &[u8]) -> Result<ContentSize, FrameInfoError> {
    if input.is_empty() {
        return Err(FrameInfoError::Frame(DecodeError::NoFrame));
    }
    let mut remaining = input;
    let mut total_bytes = Some(0_u64);
    let mut frames_counted = 0_usize;
    while !remaining.is_empty() {
        let frame_bytes = frame_compressed_size(remaining)?;
        total_bytes = match (total_bytes, frame_content_size(remaining)?) {
            (Some(sum_bytes), ContentSize::Known(frame_content_bytes)) => {
                let Some(new_sum) = sum_bytes.checked_add(frame_content_bytes) else {
                    return Err(FrameInfoError::TotalOverflow { frames_counted });
                };
                Some(new_sum)
            }
            (None, _) | (_, ContentSize::Unknown) => None,
        };
        frames_counted = frames_counted.saturating_add(1);
        remaining = remaining.get(frame_bytes..).unwrap_or_default();
    }
    Ok(total_bytes.map_or(ContentSize::Unknown, ContentSize::Known))
}

/// A skippable frame of `variant` carrying `user_data` (`ZSTD_writeSkippableFrame`).
///
/// # Errors
///
/// [`SkippableFrameError::UserDataTooLarge`] above `u32::MAX` bytes, the largest a
/// skippable frame announces.
pub fn write_skippable_frame(
    variant: SkippableVariant,
    user_data: &[u8],
) -> Result<Vec<u8>, SkippableFrameError> {
    let user_data_size = announced_user_data_size(user_data.len())?;
    let frame_bytes = MAGIC_NUMBER_BYTES + SKIPPABLE_SIZE_BYTES + user_data.len();
    let mut frame = Vec::with_capacity(frame_bytes);
    frame.extend(variant.magic_number().to_le_bytes());
    frame.extend(user_data_size.to_le_bytes());
    frame.extend_from_slice(user_data);
    Ok(frame)
}

/// The 4-byte `Frame_Size` of a skippable frame carrying `user_data_bytes`.
fn announced_user_data_size(user_data_bytes: usize) -> Result<u32, SkippableFrameError> {
    u32::try_from(user_data_bytes)
        .map_err(|_| SkippableFrameError::UserDataTooLarge { user_data_bytes })
}

/// A skippable frame that cannot be written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkippableFrameError {
    /// More user data than a 4-byte size announces.
    UserDataTooLarge {
        /// The bytes given.
        user_data_bytes: usize,
    },
}

impl fmt::Display for SkippableFrameError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SkippableFrameError::UserDataTooLarge { user_data_bytes } => write!(
                formatter,
                "{user_data_bytes} bytes of user data, above the {} a skippable frame announces",
                u32::MAX
            ),
        }
    }
}

impl core::error::Error for SkippableFrameError {}

/// The skippable frame starting `input`: its variant and user data
/// (`ZSTD_readSkippableFrame`, without a copy).
///
/// # Errors
///
/// [`FrameInfoError::NotSkippable`] for another magic number; [`FrameInfoError::Frame`]
/// for an input cut short.
pub fn read_skippable_frame(input: &[u8]) -> Result<SkippableFrame<'_>, FrameInfoError> {
    let magic_number = read_magic_number(input)?;
    if !is_skippable_magic_number(magic_number) {
        return Err(FrameInfoError::NotSkippable { magic_number });
    }
    let after_magic = input.get(MAGIC_NUMBER_BYTES..).unwrap_or_default();
    let user_data_bytes = read_skippable_size(after_magic)?;
    let frame_bytes = skippable_frame_bytes(after_magic, user_data_bytes)?;
    let user_data = after_magic
        .get(SKIPPABLE_SIZE_BYTES..frame_bytes)
        .unwrap_or_default();
    Ok(SkippableFrame {
        variant: SkippableVariant::of_magic_number(magic_number),
        user_data,
    })
}

/// The largest frame [`compress`](crate::compress) writes for `input_bytes` of input, with
/// or without checksum (`ZSTD_compressBound`, for our encoder): the largest header, the
/// checksum, the input itself (a block that does not shrink is written raw), and a block
/// header for every KiB: a block is no larger than the window, whose smallest is that, and
/// nothing cuts it finer. A test checks it against our encoder at every level.
#[cfg(feature = "compress")]
#[must_use]
pub fn compress_bound(input_bytes: usize) -> usize {
    let block_count = input_bytes.div_ceil(SMALLEST_BLOCK_BYTES).max(1);
    let block_headers_bytes = block_count.saturating_mul(BLOCK_HEADER_BYTES);
    input_bytes
        .saturating_add(LARGEST_HEADER_BYTES)
        .saturating_add(CHECKSUM_BYTES)
        .saturating_add(block_headers_bytes)
}

/// The sizes a test cannot reach through the public functions: a skippable frame's user data
/// past 4 GiB, and a block whose every part is written raw.
#[cfg(test)]
mod size_tests {
    use super::{
        BLOCK_HEADER_BYTES, CHECKSUM_BYTES, LARGEST_HEADER_BYTES, SkippableFrameError,
        announced_user_data_size, compress_bound,
    };

    #[test]
    fn breaking_user_data_past_four_gibibytes_is_refused_with_its_size() {
        let too_large_bytes = usize::try_from(u64::from(u32::MAX) + 1).unwrap_or(usize::MAX);
        assert_eq!(
            announced_user_data_size(too_large_bytes),
            Err(SkippableFrameError::UserDataTooLarge {
                user_data_bytes: too_large_bytes
            })
        );
    }

    /// The strongest levels cut a block into parts of 4 KiB: 32 of them, each written raw at
    /// worst, with its header.
    #[test]
    fn derived_the_bound_counts_a_header_for_every_finest_part() {
        const BLOCK_BYTES: usize = 128 * 1024;
        const PARTS: usize = 32;
        let written_raw = BLOCK_BYTES + PARTS * BLOCK_HEADER_BYTES;
        assert!(compress_bound(BLOCK_BYTES) >= LARGEST_HEADER_BYTES + written_raw + CHECKSUM_BYTES);
    }

    /// The smallest window cuts the content every KiB, and one byte past a cut is a block with its header.
    #[test]
    fn breaking_a_byte_past_a_block_counts_the_header_of_another() {
        for block_count in [1, 1_000, 5 << 20] {
            let whole_blocks = compress_bound(block_count * 1_024);
            let one_more_byte = compress_bound(block_count * 1_024 + 1);
            assert_eq!(one_more_byte, whole_blocks + 1 + BLOCK_HEADER_BYTES);
        }
    }

    #[test]
    fn passing_the_largest_announced_size_is_accepted() {
        let largest_bytes = usize::try_from(u32::MAX).unwrap_or(usize::MAX);
        assert_eq!(announced_user_data_size(largest_bytes), Ok(u32::MAX));
    }
}
