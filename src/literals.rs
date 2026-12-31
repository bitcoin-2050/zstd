// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The literals section of a compressed block (RFC 8878, 3.1.1.3.1).

use alloc::vec::Vec;
use core::fmt;

#[cfg(all(target_arch = "x86_64", feature = "std"))]
use crate::huffman::FEWEST_LITERALS_FOR_LANES;
use crate::huffman::{
    FOUR_STREAMS, HuffmanDecodeTable, HuffmanError, InterleavedOutcome, decode_four_interleaved,
    decode_stream, read_tree_for_literals,
};

/// The two low bits of the first header byte.
const BLOCK_TYPE_MASK: u8 = 0b11;
const SIZE_FORMAT_SHIFT: u32 = 2;
const SIZE_FORMAT_MASK: u8 = 0b11;
/// Four streams need at least six literals (RFC 8878 erratum on 3.1.1.3.1.1; reference
/// at `zstd@5a241e6 lib/decompress/zstd_decompress_block.c`, `MIN_LITERALS_FOR_4_STREAMS`).
pub(crate) const SMALLEST_FOUR_STREAM_LITERALS: usize = 6;
/// The jump table of four streams: three sizes of 2 bytes.
const JUMP_TABLE_BYTES: usize = 6;

/// The four kinds of literals section.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LiteralsBlockType {
    /// Stored as is.
    Raw,
    /// One byte repeated.
    Rle,
    /// Huffman-coded, with a new tree.
    Compressed,
    /// Huffman-coded with the previous tree.
    Treeless,
}

impl LiteralsBlockType {
    fn from_bits(bits: u8) -> LiteralsBlockType {
        match bits & BLOCK_TYPE_MASK {
            0 => LiteralsBlockType::Raw,
            1 => LiteralsBlockType::Rle,
            2 => LiteralsBlockType::Compressed,
            _ => LiteralsBlockType::Treeless,
        }
    }
}

/// Why a literals section is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LiteralsError {
    /// The section is longer than its block.
    Truncated {
        /// Bytes the section needs.
        needed_bytes: usize,
        /// Bytes the block holds.
        available_bytes: usize,
    },
    /// More literals than `Block_Maximum_Size`.
    TooManyLiterals {
        /// Literals announced.
        literal_count: usize,
        /// The frame's `Block_Maximum_Size`.
        block_maximum_bytes: usize,
    },
    /// Four streams for fewer than six literals.
    TooFewLiteralsForFourStreams {
        /// Literals announced.
        literal_count: usize,
    },
    /// A treeless section with no previous tree in the frame or dictionary.
    MissingPreviousTree,
    /// The tree description takes more than the compressed size. Not reachable: the tree reader
    /// never reports more bytes than it was given. Kept as a typed refusal where a broken
    /// invariant would otherwise read past the section.
    TreeLongerThanSection,
    /// The jump table's sizes do not leave at least one byte for the fourth stream.
    BadJumpTable,
    /// The tree or a stream is refused.
    Huffman(HuffmanError),
}

impl fmt::Display for LiteralsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LiteralsError::Truncated {
                needed_bytes,
                available_bytes,
            } => write!(
                formatter,
                "literals section needs {needed_bytes} bytes, block holds {available_bytes}"
            ),
            LiteralsError::TooManyLiterals {
                literal_count,
                block_maximum_bytes,
            } => write!(
                formatter,
                "{literal_count} literals above the block maximum of {block_maximum_bytes}"
            ),
            LiteralsError::TooFewLiteralsForFourStreams { literal_count } => {
                write!(formatter, "four streams for only {literal_count} literals")
            }
            LiteralsError::MissingPreviousTree => {
                write!(
                    formatter,
                    "treeless literals without a previous Huffman tree"
                )
            }
            LiteralsError::TreeLongerThanSection => {
                write!(
                    formatter,
                    "Huffman tree longer than the compressed literals"
                )
            }
            LiteralsError::BadJumpTable => write!(formatter, "jump table leaves no fourth stream"),
            LiteralsError::Huffman(error) => write!(formatter, "literals: {error}"),
        }
    }
}

impl core::error::Error for LiteralsError {}

impl From<HuffmanError> for LiteralsError {
    fn from(error: HuffmanError) -> LiteralsError {
        LiteralsError::Huffman(error)
    }
}

/// The decoded header of a literals section.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LiteralsHeader {
    block_type: LiteralsBlockType,
    header_bytes: usize,
    regenerated_size: usize,
    /// For Huffman-coded sections: the bytes after the header, tree included.
    compressed_size: usize,
    stream_count: usize,
}

/// Decodes the literals section at the start of `block` into `literals`; returns the
/// bytes the section used. `previous_tree` is the frame's last tree: replaced by a new
/// one, used by a treeless section.
///
/// # Errors
///
/// Any [`LiteralsError`].
#[cfg(test)]
pub(crate) fn decode_literals_section(
    block: &[u8],
    block_maximum_bytes: usize,
    previous_tree: &mut Option<HuffmanDecodeTable>,
    literals: &mut Vec<u8>,
) -> Result<usize, LiteralsError> {
    let (used_bytes, place) =
        read_literals_section(block, block_maximum_bytes, previous_tree, literals)?;
    if let LiteralsPlace::InBlock { start, count } = place {
        let raw_literals = block.get(start..start + count).unwrap_or_default();
        literals.extend_from_slice(raw_literals);
    }
    Ok(used_bytes)
}

/// Where a section's literals are once it is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LiteralsPlace {
    /// In the block itself, `count` bytes from `start`: a raw section, read in place.
    InBlock {
        /// Their first byte in the block.
        start: usize,
        /// How many.
        count: usize,
    },
    /// In the caller's buffer: an RLE or Huffman-coded section.
    InBuffer,
}

/// A literals section once read into a kept buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ReadSection {
    /// Bytes the section used in the block.
    pub(crate) used_bytes: usize,
    /// Where its literals are.
    pub(crate) place: LiteralsPlace,
    /// How many literals it has: in the buffer, its first `literal_count` bytes.
    pub(crate) literal_count: usize,
}

/// Reads the literals section at the start of `block` like [`decode_literals_section`], but
/// leaves a raw section where it is (the decoder's fast path copies raw literals straight from
/// the block to the output, one copy instead of two); returns the bytes the section used and
/// where its literals are.
///
/// # Errors
///
/// Any [`LiteralsError`], as [`decode_literals_section`].
#[cfg(test)]
pub(crate) fn read_literals_section(
    block: &[u8],
    block_maximum_bytes: usize,
    previous_tree: &mut Option<HuffmanDecodeTable>,
    literals: &mut Vec<u8>,
) -> Result<(usize, LiteralsPlace), LiteralsError> {
    literals.clear();
    let read = read_literals_into_kept_buffer(block, block_maximum_bytes, previous_tree, literals)?;
    Ok((read.used_bytes, read.place))
}

/// Reads the literals section at the start of `block` like [`read_literals_section`], into a
/// buffer kept from block to block: its length only grows, and the section's literals are its
/// first [`ReadSection::literal_count`] bytes (see [`literals_part`]).
///
/// # Errors
///
/// Any [`LiteralsError`], as [`decode_literals_section`].
pub(crate) fn read_literals_into_kept_buffer(
    block: &[u8],
    block_maximum_bytes: usize,
    previous_tree: &mut Option<HuffmanDecodeTable>,
    kept_buffer: &mut Vec<u8>,
) -> Result<ReadSection, LiteralsError> {
    let header = read_header(block)?;
    if header.regenerated_size > block_maximum_bytes {
        return Err(LiteralsError::TooManyLiterals {
            literal_count: header.regenerated_size,
            block_maximum_bytes,
        });
    }
    let (used_bytes, place) = match header.block_type {
        LiteralsBlockType::Raw => locate_raw(block, &header)?,
        LiteralsBlockType::Rle => {
            let used_bytes = repeat_byte(block, &header, kept_buffer)?;
            (used_bytes, LiteralsPlace::InBuffer)
        }
        LiteralsBlockType::Compressed | LiteralsBlockType::Treeless => {
            let used_bytes = decode_huffman_section(block, &header, previous_tree, kept_buffer)?;
            (used_bytes, LiteralsPlace::InBuffer)
        }
    };
    Ok(ReadSection {
        used_bytes,
        place,
        literal_count: header.regenerated_size,
    })
}

/// The first `count` bytes of `literals`, which is grown (with zeros) only when shorter: the
/// decoder's buffer keeps its length from block to block, so that the literals are written over
/// the bytes an earlier block left instead of over a fresh run of zeros. Every byte of the
/// returned part is written before it is read: the RLE byte fills it, and a Huffman section
/// writes every symbol or is refused.
fn literals_part(literals: &mut Vec<u8>, count: usize) -> &mut [u8] {
    if literals.len() < count {
        literals.resize(count, 0);
    }
    literals.get_mut(..count).unwrap_or_default()
}

/// Whether the literals section at the start of `block` describes a tree.
pub(crate) fn starts_with_a_tree(block: &[u8]) -> bool {
    block
        .first()
        .is_some_and(|byte| LiteralsBlockType::from_bits(*byte) == LiteralsBlockType::Compressed)
}

fn read_header(block: &[u8]) -> Result<LiteralsHeader, LiteralsError> {
    let Some(&first_byte) = block.first() else {
        return Err(LiteralsError::Truncated {
            needed_bytes: 1,
            available_bytes: 0,
        });
    };
    let block_type = LiteralsBlockType::from_bits(first_byte);
    let size_format = (first_byte >> SIZE_FORMAT_SHIFT) & SIZE_FORMAT_MASK;
    match block_type {
        LiteralsBlockType::Raw | LiteralsBlockType::Rle => {
            read_uncompressed_header(block, block_type, size_format)
        }
        LiteralsBlockType::Compressed | LiteralsBlockType::Treeless => {
            read_compressed_header(block, block_type, size_format)
        }
    }
}

/// `Size_Format` 00 or 10: 5 bits in 1 byte; 01: 12 bits in 2 bytes; 11: 20 bits in 3.
fn read_uncompressed_header(
    block: &[u8],
    block_type: LiteralsBlockType,
    size_format: u8,
) -> Result<LiteralsHeader, LiteralsError> {
    let (header_bytes, size_shift) = match size_format {
        0b01 => (2, 4),
        0b11 => (3, 4),
        _ => (1, 3),
    };
    let header_value = read_little_endian(block, header_bytes)?;
    let regenerated_size = usize::try_from(header_value >> size_shift).unwrap_or(usize::MAX);
    Ok(LiteralsHeader {
        block_type,
        header_bytes,
        regenerated_size,
        compressed_size: 0,
        stream_count: 1,
    })
}

/// `Size_Format` 00: one stream, sizes on 10 bits; 01: four streams, 10 bits; 10: four
/// streams, 14 bits; 11: four streams, 18 bits. Both sizes follow the 4 bits of type and
/// format, regenerated size first.
fn read_compressed_header(
    block: &[u8],
    block_type: LiteralsBlockType,
    size_format: u8,
) -> Result<LiteralsHeader, LiteralsError> {
    let (header_bytes, size_bits, stream_count) = match size_format {
        0b00 => (3, 10, 1),
        0b01 => (3, 10, FOUR_STREAMS),
        0b10 => (4, 14, FOUR_STREAMS),
        _ => (5, 18, FOUR_STREAMS),
    };
    let header_value = read_little_endian(block, header_bytes)?;
    let size_mask = (1_u64 << size_bits) - 1;
    let regenerated_size = (header_value >> 4) & size_mask;
    let compressed_size = (header_value >> (4 + size_bits)) & size_mask;
    Ok(LiteralsHeader {
        block_type,
        header_bytes,
        regenerated_size: usize::try_from(regenerated_size).unwrap_or(usize::MAX),
        compressed_size: usize::try_from(compressed_size).unwrap_or(usize::MAX),
        stream_count,
    })
}

fn read_little_endian(block: &[u8], byte_count: usize) -> Result<u64, LiteralsError> {
    let Some(header) = block.get(..byte_count) else {
        return Err(LiteralsError::Truncated {
            needed_bytes: byte_count,
            available_bytes: block.len(),
        });
    };
    let mut value = 0_u64;
    for (index, byte) in header.iter().enumerate() {
        value |= u64::from(*byte) << (8 * index);
    }
    Ok(value)
}

fn locate_raw(
    block: &[u8],
    header: &LiteralsHeader,
) -> Result<(usize, LiteralsPlace), LiteralsError> {
    let section_end = header.header_bytes + header.regenerated_size;
    if block.get(header.header_bytes..section_end).is_none() {
        return Err(LiteralsError::Truncated {
            needed_bytes: section_end,
            available_bytes: block.len(),
        });
    }
    let place = LiteralsPlace::InBlock {
        start: header.header_bytes,
        count: header.regenerated_size,
    };
    Ok((section_end, place))
}

fn repeat_byte(
    block: &[u8],
    header: &LiteralsHeader,
    literals: &mut Vec<u8>,
) -> Result<usize, LiteralsError> {
    let Some(&repeated_byte) = block.get(header.header_bytes) else {
        return Err(LiteralsError::Truncated {
            needed_bytes: header.header_bytes + 1,
            available_bytes: block.len(),
        });
    };
    literals_part(literals, header.regenerated_size).fill(repeated_byte);
    Ok(header.header_bytes + 1)
}

fn decode_huffman_section(
    block: &[u8],
    header: &LiteralsHeader,
    previous_tree: &mut Option<HuffmanDecodeTable>,
    literals: &mut Vec<u8>,
) -> Result<usize, LiteralsError> {
    if header.stream_count == FOUR_STREAMS
        && header.regenerated_size < SMALLEST_FOUR_STREAM_LITERALS
    {
        return Err(LiteralsError::TooFewLiteralsForFourStreams {
            literal_count: header.regenerated_size,
        });
    }
    let section_end = header.header_bytes + header.compressed_size;
    let Some(compressed) = block.get(header.header_bytes..section_end) else {
        return Err(LiteralsError::Truncated {
            needed_bytes: section_end,
            available_bytes: block.len(),
        });
    };
    let streams = take_tree(compressed, header, previous_tree)?;
    let Some(tree) = previous_tree.as_mut() else {
        return Err(LiteralsError::MissingPreviousTree);
    };
    let literals_to_write = literals_part(literals, header.regenerated_size);
    if header.stream_count == 1 {
        decode_stream(tree, streams, literals_to_write)?;
    } else {
        let section = block.get(..section_end).unwrap_or_default();
        decode_four_streams(tree, section, streams.len(), literals_to_write)?;
    }
    Ok(section_end)
}

/// Reads a new tree for a compressed section; returns the streams that follow it.
fn take_tree<'block>(
    compressed: &'block [u8],
    header: &LiteralsHeader,
    previous_tree: &mut Option<HuffmanDecodeTable>,
) -> Result<&'block [u8], LiteralsError> {
    let literal_count = header.regenerated_size;
    if header.block_type != LiteralsBlockType::Compressed {
        return Ok(compressed);
    }
    let tree_bytes = read_tree_for_literals(compressed, literal_count, previous_tree)?;
    let Some(streams) = compressed.get(tree_bytes..) else {
        return Err(LiteralsError::TreeLongerThanSection);
    };
    Ok(streams)
}

/// The jump table gives the sizes of the first three streams; each stream regenerates
/// `(total + 3) / 4` literals, the last one the rest. The jump table and the streams are the last
/// `size_after_tree` bytes of `section`.
fn decode_four_streams(
    tree: &HuffmanDecodeTable,
    section: &[u8],
    size_after_tree: usize,
    literals: &mut [u8],
) -> Result<(), LiteralsError> {
    let jump_table_start = section.len().saturating_sub(size_after_tree);
    let after_tree = section.get(jump_table_start..).unwrap_or_default();
    let Some((jump_table, stream_bytes)) = after_tree.split_first_chunk::<JUMP_TABLE_BYTES>()
    else {
        return Err(LiteralsError::BadJumpTable);
    };
    let [
        first_low,
        first_high,
        second_low,
        second_high,
        third_low,
        third_high,
    ] = *jump_table;
    let stream_sizes = [
        usize::from(u16::from_le_bytes([first_low, first_high])),
        usize::from(u16::from_le_bytes([second_low, second_high])),
        usize::from(u16::from_le_bytes([third_low, third_high])),
    ];
    let first_three_total: usize = stream_sizes.iter().sum();
    if first_three_total >= stream_bytes.len() {
        return Err(LiteralsError::BadJumpTable);
    }
    let segment_size = literals.len().div_ceil(FOUR_STREAMS);
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    if literals.len() >= FEWEST_LITERALS_FOR_LANES {
        let [first_size, second_size, _] = stream_sizes;
        let first = section.len() - stream_bytes.len();
        let second = first + first_size;
        let fourth = first + first_three_total;
        let bounds = [first, second, second + second_size, fourth, section.len()];
        if tree
            .decode_shared(section, bounds, literals, segment_size)
            .is_some()
        {
            return Ok(());
        }
    }
    // The interleaved decoding first; on a refused stream, the streams are decoded again one by
    // one, which gives the precise refusal.
    if let Some(cut) = split_four(stream_bytes, stream_sizes, literals, segment_size)
        && decode_four_interleaved(tree, cut.streams, cut.segments) == InterleavedOutcome::Completed
    {
        return Ok(());
    }
    decode_one_by_one(tree, stream_bytes, stream_sizes, literals, segment_size)
}

/// The four streams decoded one after the other: the first refused stream gives the
/// section's refusal.
fn decode_one_by_one(
    tree: &HuffmanDecodeTable,
    stream_bytes: &[u8],
    first_three_sizes: [usize; 3],
    literals: &mut [u8],
    segment_size: usize,
) -> Result<(), LiteralsError> {
    let mut remaining_streams = stream_bytes;
    let mut remaining_literals = literals;
    // After the total check of the caller, the two refusals of this loop are not reachable:
    // kept as typed refusals rather than a fallback.
    for stream_size in first_three_sizes {
        let Some((stream, after_stream)) = remaining_streams.split_at_checked(stream_size) else {
            return Err(LiteralsError::BadJumpTable);
        };
        let segment_length = segment_size.min(remaining_literals.len());
        let Some((segment, after_segment)) =
            remaining_literals.split_at_mut_checked(segment_length)
        else {
            return Err(LiteralsError::BadJumpTable);
        };
        decode_stream(tree, stream, segment)?;
        remaining_streams = after_stream;
        remaining_literals = after_segment;
    }
    decode_stream(tree, remaining_streams, remaining_literals)?;
    Ok(())
}

/// The four streams of a section and the four segments of literals they fill.
struct FourStreamCut<'section, 'literals> {
    streams: [&'section [u8]; FOUR_STREAMS],
    segments: [&'literals mut [u8]; FOUR_STREAMS],
}

/// The cut of the interleaved decoding: the first three segments hold `segment_size`
/// literals, the fourth the rest. `None` where the jump table or the sizes do not allow
/// that cut; the decoding one by one then gives the precise refusal.
fn split_four<'section, 'literals>(
    stream_bytes: &'section [u8],
    first_three_sizes: [usize; 3],
    literals: &'literals mut [u8],
    segment_size: usize,
) -> Option<FourStreamCut<'section, 'literals>> {
    let [first_size, second_size, third_size] = first_three_sizes;
    let (first_stream, after_first_stream) = stream_bytes.split_at_checked(first_size)?;
    let (second_stream, after_second_stream) = after_first_stream.split_at_checked(second_size)?;
    let (third_stream, fourth_stream) = after_second_stream.split_at_checked(third_size)?;
    let (first_segment, after_first_segment) = literals.split_at_mut_checked(segment_size)?;
    let (second_segment, after_second_segment) =
        after_first_segment.split_at_mut_checked(segment_size)?;
    let (third_segment, fourth_segment) =
        after_second_segment.split_at_mut_checked(segment_size)?;
    Some(FourStreamCut {
        streams: [first_stream, second_stream, third_stream, fourth_stream],
        segments: [first_segment, second_segment, third_segment, fourth_segment],
    })
}

/// Raw literals read in place against the copying reader.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod in_place_tests {
    use super::{LiteralsError, LiteralsPlace, decode_literals_section, read_literals_section};

    /// A raw section of `count` literals (`Size_Format` 01: 12 bits in 2 bytes), then a
    /// few bytes of what follows it in the block.
    fn raw_section(count: usize) -> Vec<u8> {
        let header = u16::try_from((count << 4) | 0b0100).unwrap();
        let mut block = header.to_le_bytes().to_vec();
        block.extend((0..count).map(|index| u8::try_from(index % 251).unwrap()));
        block.extend([0xAA, 0xBB, 0xCC]);
        block
    }

    #[test]
    fn passing_a_raw_section_is_located_in_the_block_and_not_copied() {
        let block = raw_section(300);
        let mut buffer = vec![9_u8; 7];
        let found = read_literals_section(&block, 1 << 17, &mut None, &mut buffer).unwrap();
        assert_eq!(
            found,
            (
                302,
                LiteralsPlace::InBlock {
                    start: 2,
                    count: 300
                }
            )
        );
        assert_eq!(buffer.len(), 0);
    }

    #[test]
    fn breaking_a_raw_section_longer_than_its_block_is_refused_with_its_sizes() {
        let block = raw_section(300);
        let cut = block.get(..200).unwrap();
        let refusal = read_literals_section(cut, 1 << 17, &mut None, &mut Vec::new());
        assert_eq!(
            refusal,
            Err(LiteralsError::Truncated {
                needed_bytes: 302,
                available_bytes: 200,
            })
        );
    }

    #[test]
    fn neutral_an_rle_section_is_decoded_into_the_buffer_as_before() {
        // RLE, `Size_Format` 00: 5 bits of size (20) in one byte, then the byte.
        let block = [0b1010_0001_u8, 0x5A, 0x00];
        let mut in_place = Vec::new();
        let mut copied = Vec::new();
        let found = read_literals_section(&block, 1 << 17, &mut None, &mut in_place).unwrap();
        let used = decode_literals_section(&block, 1 << 17, &mut None, &mut copied).unwrap();
        assert_eq!(found, (used, LiteralsPlace::InBuffer));
        assert_eq!(in_place, copied);
        assert_eq!(in_place, vec![0x5A; 20]);
    }

    #[test]
    fn inverse_the_copying_reader_gives_the_bytes_the_in_place_reader_points_to() {
        let block = raw_section(1_000);
        let mut copied = Vec::new();
        decode_literals_section(&block, 1 << 17, &mut None, &mut copied).unwrap();
        let (_, place) =
            read_literals_section(&block, 1 << 17, &mut None, &mut Vec::new()).unwrap();
        let LiteralsPlace::InBlock { start, count } = place else {
            panic!("a raw section is read in place");
        };
        assert_eq!(copied.as_slice(), block.get(start..start + count).unwrap());
    }

    #[test]
    fn derived_both_readers_use_the_same_bytes_for_every_size_format() {
        for count in [0, 1, 31, 32, 4_095, 4_096, 70_000] {
            let mut block = if count < 32 {
                vec![u8::try_from(count << 3).unwrap()]
            } else if count < 4_096 {
                u16::try_from((count << 4) | 0b0100)
                    .unwrap()
                    .to_le_bytes()
                    .to_vec()
            } else {
                let value = u32::try_from((count << 4) | 0b1100).unwrap();
                value.to_le_bytes().get(..3).unwrap().to_vec()
            };
            block.extend(std::iter::repeat_n(7_u8, count));
            let (in_place_used, _) =
                read_literals_section(&block, 1 << 17, &mut None, &mut Vec::new()).unwrap();
            let copied_used =
                decode_literals_section(&block, 1 << 17, &mut None, &mut Vec::new()).unwrap();
            assert_eq!(in_place_used, copied_used, "{count} literals");
        }
    }
}

/// The four streams decoded interleaved against the decoding one by one, on sections the
/// encoder writes.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod interleaved_tests {
    use super::{
        FOUR_STREAMS, LiteralsError, decode_literals_section, decode_one_by_one, split_four,
    };
    use crate::huffman::{
        HuffmanDecodeTable, HuffmanError, InterleavedOutcome, TreeSource, decode_four_interleaved,
        read_tree,
    };
    use crate::huffman_encode::{HuffmanEncodeTable, SYMBOL_COUNT};
    use crate::literals_encode::{HuffmanGainThreshold, write_literals_section};

    /// The largest block of a frame (RFC 8878, 3.1.1.2.4): the literals limit of the tests.
    const BLOCK_MAXIMUM_BYTES: usize = 1 << 17;
    /// `Literals_Block_Type` 2 with `Size_Format` 10: four streams, sizes on 14 bits, a
    /// header of 4 bytes (RFC 8878, 3.1.1.3.1.1).
    const COMPRESSED_FOUR_STREAMS_14_BIT_SIZES: u32 = 0b10_10;
    const SIZE_14_BITS_SHIFT: u32 = 14;
    const HEADER_TYPE_AND_FORMAT_BITS: u32 = 4;

    /// Skewed pseudo-random literals: a few bytes are frequent, so codes have many lengths.
    fn skewed_literals(count: usize, seed: u64) -> Vec<u8> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let draw = state % 1_000;
                let byte = if draw < 600 { draw % 6 } else { draw % 97 };
                u8::try_from(byte).unwrap()
            })
            .collect()
    }

    fn encode_table(literals: &[u8]) -> HuffmanEncodeTable {
        let mut counts = [0_u32; SYMBOL_COUNT];
        for literal in literals {
            counts[usize::from(*literal)] += 1;
        }
        HuffmanEncodeTable::from_counts(&counts)
    }

    fn decode_table(encoder: &HuffmanEncodeTable) -> HuffmanDecodeTable {
        let description = encoder.write_description().unwrap();
        read_tree(&description, TreeSource::Frame).unwrap().0
    }

    /// The four streams of `literals`, cut as the format cuts them.
    fn four_streams(encoder: &HuffmanEncodeTable, literals: &[u8]) -> Vec<Vec<u8>> {
        let segment_size = literals.len().div_ceil(FOUR_STREAMS);
        let mut streams: Vec<Vec<u8>> = literals
            .chunks(segment_size)
            .map(|segment| encoder.write_stream(segment))
            .collect();
        while streams.len() < FOUR_STREAMS {
            streams.push(encoder.write_stream(&[]));
        }
        streams
    }

    /// A compressed four-stream section of `regenerated` literals around given streams.
    fn section(encoder: &HuffmanEncodeTable, streams: &[Vec<u8>], regenerated: usize) -> Vec<u8> {
        let mut payload = encoder.write_description().unwrap();
        for stream in streams.iter().take(FOUR_STREAMS - 1) {
            payload.extend(u16::try_from(stream.len()).unwrap().to_le_bytes());
        }
        for stream in streams {
            payload.extend(stream);
        }
        let header = COMPRESSED_FOUR_STREAMS_14_BIT_SIZES
            | (u32::try_from(regenerated).unwrap() << HEADER_TYPE_AND_FORMAT_BITS)
            | (u32::try_from(payload.len()).unwrap()
                << (HEADER_TYPE_AND_FORMAT_BITS + SIZE_14_BITS_SHIFT));
        let mut bytes = header.to_le_bytes().to_vec();
        bytes.extend(payload);
        bytes
    }

    /// Both decodings of the same streams: interleaved, then one by one.
    fn both_ways(table: &HuffmanDecodeTable, streams: &[Vec<u8>], count: usize) -> [Vec<u8>; 2] {
        let mut stream_bytes = Vec::new();
        for stream in streams {
            stream_bytes.extend(stream);
        }
        let sizes = [streams[0].len(), streams[1].len(), streams[2].len()];
        let segment_size = count.div_ceil(FOUR_STREAMS);
        let mut interleaved = vec![0_u8; count];
        let cut = split_four(&stream_bytes, sizes, &mut interleaved, segment_size).unwrap();
        let outcome = decode_four_interleaved(table, cut.streams, cut.segments);
        assert_eq!(outcome, InterleavedOutcome::Completed, "{count} literals");
        let mut one_by_one = vec![0_u8; count];
        decode_one_by_one(table, &stream_bytes, sizes, &mut one_by_one, segment_size).unwrap();
        [interleaved, one_by_one]
    }

    #[test]
    fn passing_four_interleaved_streams_give_back_every_literal() {
        for count in [6, 16, 17, 63, 64, 65, 255, 256, 1_000, 4_097] {
            let literals = skewed_literals(count, 1);
            let encoder = encode_table(&literals);
            let streams = four_streams(&encoder, &literals);
            let [interleaved, _] = both_ways(&decode_table(&encoder), &streams, count);
            assert_eq!(interleaved, literals, "{count} literals");
        }
    }

    #[test]
    fn breaking_a_refused_stream_gets_the_one_by_one_refusal_of_the_first_failing_stream() {
        let literals = skewed_literals(800, 2);
        let encoder = encode_table(&literals);
        let mut streams = four_streams(&encoder, &literals);
        // A byte below the second stream's first: it is not consumed exactly.
        streams[1].insert(0, 0x5A);
        let with_extra_byte = section(&encoder, &streams, literals.len());
        let refusal = decode_literals_section(
            &with_extra_byte,
            BLOCK_MAXIMUM_BYTES,
            &mut None,
            &mut Vec::new(),
        );
        assert_eq!(
            refusal,
            Err(LiteralsError::Huffman(
                HuffmanError::StreamNotExactlyConsumed
            ))
        );
        // A third stream without end mark comes after: the second's refusal is reported.
        let third_length = streams[2].len();
        streams[2][third_length - 1] = 0;
        let two_refused = section(&encoder, &streams, literals.len());
        let first_failing = decode_literals_section(
            &two_refused,
            BLOCK_MAXIMUM_BYTES,
            &mut None,
            &mut Vec::new(),
        );
        assert_eq!(first_failing, refusal);
    }

    #[test]
    fn neutral_segments_shorter_than_a_group_decode_as_one_by_one() {
        for count in 6..=24 {
            let literals = skewed_literals(count, 3);
            let encoder = encode_table(&literals);
            let streams = four_streams(&encoder, &literals);
            let [interleaved, one_by_one] = both_ways(&decode_table(&encoder), &streams, count);
            assert_eq!(interleaved, one_by_one, "{count} literals");
            assert_eq!(interleaved, literals, "{count} literals");
        }
    }

    #[test]
    fn inverse_a_four_stream_section_the_encoder_writes_is_read_back() {
        let literals = skewed_literals(20_000, 4);
        let mut written = Vec::new();
        let gain = HuffmanGainThreshold { divisor: 64 };
        write_literals_section(&literals, None, gain, &mut written);
        // `Literals_Block_Type` 2 (compressed) with a four-stream `Size_Format`.
        assert_eq!(written[0] & 0b11, 2);
        assert_ne!((written[0] >> 2) & 0b11, 0);
        let mut read = Vec::new();
        let used =
            decode_literals_section(&written, BLOCK_MAXIMUM_BYTES, &mut None, &mut read).unwrap();
        assert_eq!(used, written.len());
        assert_eq!(read, literals);
    }

    #[test]
    fn derived_the_interleaved_bytes_are_the_one_by_one_bytes_for_every_count() {
        for count in (6..=300).chain([1_023, 1_024, 1_025, 70_001]) {
            let literals = skewed_literals(count, 5);
            let encoder = encode_table(&literals);
            let streams = four_streams(&encoder, &literals);
            let [interleaved, one_by_one] = both_ways(&decode_table(&encoder), &streams, count);
            assert!(interleaved == one_by_one, "{count} literals");
        }
    }
}

/// The literals buffer kept from block to block against the reader that clears it first.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod kept_buffer_tests {
    use super::{
        LiteralsError, LiteralsPlace, decode_literals_section, read_literals_into_kept_buffer,
    };
    use crate::bits::BitstreamError;
    use crate::huffman::HuffmanError;
    use crate::literals_encode::{HuffmanGainThreshold, write_literals_section};

    const BLOCK_MAXIMUM_BYTES: usize = 1 << 17;
    /// A byte no section of these tests writes, to see what is left over.
    const LEFT_OVER_BYTE: u8 = 0xEE;

    /// Skewed literals the encoder writes as a Huffman section.
    fn skewed(count: usize, seed: u64) -> Vec<u8> {
        let mut state = seed | 1;
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                u8::try_from(state % 1_000 % 13).unwrap()
            })
            .collect()
    }

    fn section_of(literals: &[u8]) -> Vec<u8> {
        let mut section = Vec::new();
        let gain = HuffmanGainThreshold { divisor: 64 };
        write_literals_section(literals, None, gain, &mut section);
        section
    }

    /// The literals the clearing reader gives for `section`.
    fn cleared(section: &[u8]) -> Result<Vec<u8>, LiteralsError> {
        let mut literals = vec![LEFT_OVER_BYTE; 5];
        decode_literals_section(section, BLOCK_MAXIMUM_BYTES, &mut None, &mut literals)?;
        Ok(literals)
    }

    #[test]
    fn passing_a_longer_kept_buffer_holds_the_literals_in_its_first_bytes() {
        let literals = skewed(30_000, 1);
        let mut kept = vec![LEFT_OVER_BYTE; 100_000];
        let read = read_literals_into_kept_buffer(
            &section_of(&literals),
            BLOCK_MAXIMUM_BYTES,
            &mut None,
            &mut kept,
        )
        .unwrap();
        assert_eq!(read.place, LiteralsPlace::InBuffer);
        assert_eq!(read.literal_count, literals.len());
        assert_eq!(&kept[..literals.len()], literals.as_slice());
        assert_eq!(kept.len(), 100_000);
    }

    #[test]
    fn breaking_a_refused_section_is_refused_as_by_the_clearing_reader() {
        let mut section = section_of(&skewed(20_000, 2));
        let last = section.len() - 1;
        section[last] = 0;
        let mut kept = vec![LEFT_OVER_BYTE; 50_000];
        let refusal =
            read_literals_into_kept_buffer(&section, BLOCK_MAXIMUM_BYTES, &mut None, &mut kept);
        assert_eq!(
            refusal.map(|read| read.literal_count),
            cleared(&section).map(|bytes| bytes.len())
        );
        let missing_end_mark = HuffmanError::Stream(BitstreamError::MissingEndMark);
        assert_eq!(refusal, Err(LiteralsError::Huffman(missing_end_mark)));
    }

    #[test]
    fn neutral_a_raw_section_leaves_the_kept_buffer_as_it_was() {
        let raw: Vec<u8> = (0..=255).collect();
        let section = section_of(&raw);
        let mut kept = vec![LEFT_OVER_BYTE; 1_000];
        let read =
            read_literals_into_kept_buffer(&section, BLOCK_MAXIMUM_BYTES, &mut None, &mut kept)
                .unwrap();
        assert!(matches!(
            read.place,
            LiteralsPlace::InBlock { count: 256, .. }
        ));
        assert_eq!(kept, vec![LEFT_OVER_BYTE; 1_000]);
    }

    #[test]
    fn inverse_sections_in_turn_through_one_kept_buffer_give_the_cleared_literals() {
        let sections = [
            section_of(&skewed(40_000, 3)),
            section_of(&[9_u8; 700]),
            section_of(&skewed(3_000, 4)),
            section_of(&skewed(90, 5)),
        ];
        let mut kept = Vec::new();
        for (index, section) in sections.iter().enumerate() {
            let read =
                read_literals_into_kept_buffer(section, BLOCK_MAXIMUM_BYTES, &mut None, &mut kept)
                    .unwrap();
            let expected = cleared(section).unwrap();
            let found = match read.place {
                LiteralsPlace::InBlock { start, count } => section[start..start + count].to_vec(),
                LiteralsPlace::InBuffer => kept[..read.literal_count].to_vec(),
            };
            assert_eq!(found, expected, "section {index}");
        }
    }

    #[test]
    fn derived_the_kept_buffer_grows_to_the_largest_section_and_never_shrinks() {
        let mut kept = Vec::new();
        let mut largest = 0;
        for (count, seed) in [(5_000, 6), (40_000, 7), (300, 8), (12_000, 9)] {
            let literals = skewed(count, seed);
            read_literals_into_kept_buffer(
                &section_of(&literals),
                BLOCK_MAXIMUM_BYTES,
                &mut None,
                &mut kept,
            )
            .unwrap();
            largest = largest.max(count);
            assert_eq!(kept.len(), largest, "{count} literals");
        }
    }
}
