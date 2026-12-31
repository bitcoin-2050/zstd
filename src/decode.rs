// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Frames and blocks (RFC 8878, 3.1): the decoder's entry point.
//!
//! Every size read from the input is compared to a bound before it is used: the window
//! to the caller's [`DecoderLimits`] (an announced resource, refused like the C library
//! refuses it; the decoder itself keeps the whole output and allocates no window), the
//! content size to the output limit before any reservation, each block to
//! `Block_Maximum_Size`, and the output to the limit before each block is appended.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::fmt;

use crate::block_output::{BlockOutput, SliceArea};
use crate::dictionary::Dictionary;
use crate::execute::{
    ExecutionError, FIRST_LITERAL_COPY_BYTES, History, NoOlderSegment, OlderSegment, Reach,
    execute_sequences_into, regenerated_size,
};
use crate::fused_sequences::{FastBlock, FastPathOutcome, decode_and_execute};
use crate::huffman::HuffmanDecodeTable;
use crate::limits::{DecoderLimits, LimitExceeded};
use crate::literals::{
    LiteralsError, LiteralsPlace, ReadSection, read_literals_into_kept_buffer, starts_with_a_tree,
};
use crate::output_area::AREA_SLACK_BYTES;
#[cfg(test)]
use crate::sequences::FoldingWork;
use crate::sequences::{
    INITIAL_REPEAT_OFFSETS, SectionHead, Sequence, SequenceDecoding, SequenceTables,
    SequencesError, TableChanges, decode_bitstream, read_section_head,
};
use crate::shared::{Arc, Weak};
use crate::window::{LARGEST_BLOCK_SIZE_BYTES, WindowDescriptor, block_maximum_size_bytes};
use crate::xxhash64::xxh64;

/// `Magic_Number` of a Zstandard frame, little-endian.
pub const FRAME_MAGIC_NUMBER: u32 = 0xFD2F_B528;
/// Skippable frames use the sixteen magic numbers `0x184D2A50` to `0x184D2A5F`.
pub const SKIPPABLE_MAGIC_NUMBER_BASE: u32 = 0x184D_2A50;
const SKIPPABLE_MAGIC_NUMBER_MASK: u32 = 0xFFFF_FFF0;
pub(crate) const MAGIC_NUMBER_BYTES: usize = 4;
pub(crate) const SKIPPABLE_SIZE_BYTES: usize = 4;
pub(crate) const BLOCK_HEADER_BYTES: usize = 3;
/// The smallest block that gives anything: a header, and the one byte an RLE block repeats.
const SMALLEST_FILLED_BLOCK_BYTES: usize = BLOCK_HEADER_BYTES + 1;
pub(crate) const CHECKSUM_BYTES: usize = 4;
/// `Frame_Header_Descriptor` is one byte.
const DESCRIPTOR_BYTES: usize = 1;
/// `Frame_Content_Size_Flag`: the descriptor's two high bits.
const CONTENT_SIZE_FLAG_SHIFT: u8 = 6;
/// `Dictionary_ID_Flag`: the descriptor's two low bits.
const DICTIONARY_ID_FLAG_MASK: u8 = 0b11;
/// `Frame_Content_Size` takes 2, 4 or 8 bytes for flags 1, 2 and 3; flag 0 takes one byte
/// in a single segment, none otherwise.
const CONTENT_SIZE_BYTES_BY_FLAG: [usize; 3] = [2, 4, 8];
/// `Dictionary_ID` takes 0, 1, 2 or 4 bytes for flags 0 to 3.
const DICTIONARY_ID_BYTES_BY_FLAG: [usize; 4] = [0, 1, 2, 4];
/// `Last_Block` is the lowest bit of a block header.
const LAST_BLOCK_BIT: u32 = 1;
/// `Block_Type` is the next two bits.
const BLOCK_TYPE_SHIFT: u32 = 1;
const BLOCK_TYPE_MASK: u32 = 0b11;
/// `Block_Size` is the 21 upper bits.
const BLOCK_SIZE_SHIFT: u32 = 3;
/// Bits in a byte, for little-endian fields.
const BITS_PER_BYTE: usize = 8;
/// `Frame_Content_Size` written on 2 bytes has 256 added.
const TWO_BYTE_CONTENT_SIZE_OFFSET: u64 = 256;
/// The two largest `Frame_Content_Size` values are reserved.
const SMALLEST_RESERVED_CONTENT_SIZE: u64 = u64::MAX - 1;

/// Which part of the input was cut short.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Section {
    /// A frame's magic number.
    MagicNumber,
    /// A frame header.
    FrameHeader,
    /// A block header.
    BlockHeader,
    /// A block's content.
    BlockContent,
    /// The content checksum.
    Checksum,
    /// A skippable frame's size or data.
    SkippableFrame,
}

/// Why a frame is refused. Each variant names the field and the values involved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeError {
    /// The input holds no frame.
    NoFrame,
    /// The input ends inside a section.
    Truncated {
        /// The section.
        section: Section,
        /// Bytes the section needs from where it starts.
        needed_bytes: usize,
        /// Bytes left.
        available_bytes: usize,
    },
    /// Neither a Zstandard nor a skippable magic number.
    UnknownMagicNumber {
        /// The four bytes read, little-endian.
        magic_number: u32,
    },
    /// The frame header's reserved bit is set.
    ReservedBitSet,
    /// `Frame_Content_Size` is one of the two reserved values.
    ReservedContentSize {
        /// The value.
        content_size: u64,
    },
    /// A size above the caller's limits.
    Limit(LimitExceeded),
    /// The frame names a dictionary and none was given.
    DictionaryRequired {
        /// The frame's `Dictionary_ID`.
        dictionary_id: u32,
    },
    /// The frame names another dictionary than the one given.
    DictionaryMismatch {
        /// The frame's `Dictionary_ID`.
        frame_dictionary_id: u32,
        /// The given dictionary's identifier (0 for raw content).
        given_dictionary_id: u32,
    },
    /// `Block_Type` 3 is reserved.
    ReservedBlockType,
    /// A block above `Block_Maximum_Size` (content, or regenerated size of an RLE
    /// block).
    BlockTooLarge {
        /// The block's size.
        block_size_bytes: usize,
        /// The frame's `Block_Maximum_Size`.
        block_maximum_bytes: usize,
    },
    /// A compressed block with no content: it needs a literals section and a sequences
    /// section; the C library at `zstd@5a241e6` refuses it too, "Only raw
    /// blocks can have an empty payload" (`lib/decompress/zstd_decompress.c`).
    EmptyCompressedBlock,
    /// The frame did not regenerate its announced `Frame_Content_Size`.
    ContentSizeMismatch {
        /// Announced.
        announced_bytes: u64,
        /// Regenerated (so far, when it went past the announced size).
        regenerated_bytes: u64,
    },
    /// The content checksum differs.
    ChecksumMismatch {
        /// Stored in the frame.
        stored: u32,
        /// Computed over the regenerated content.
        computed: u32,
    },
    /// The literals section is refused.
    Literals(LiteralsError),
    /// The sequences section is refused.
    Sequences(SequencesError),
    /// The sequences cannot be executed.
    Execution(ExecutionError),
    /// A block wrote past the room the streaming reader planned for it in its ring: a
    /// defect of this library, never expected (the ring holds a largest block and the
    /// block decoder's slack past every write position). The stream stops rather than
    /// give a block it could not hold whole.
    StreamRoomExceeded {
        /// The room planned for the block, from the block's start.
        planned_bytes: usize,
    },
    /// The output does not fit the caller's buffer ([`Decoder::decompress_to_buffer`],
    /// libzstd's `dstSize_tooSmall`). A frame that announces its size is refused before
    /// any of it is written; otherwise the block that would not fit is refused before it
    /// is written, and the bytes of the blocks before it are in the buffer.
    DestinationTooSmall {
        /// The buffer's length.
        capacity_bytes: usize,
        /// The output length the input asks for: the frame's announced size, or the
        /// output so far plus the block that does not fit.
        needed_bytes: u64,
    },
}

/// What starts with these four bytes, read as a number with the lowest byte first: what people give most often to the wrong
/// program.
fn other_format_of(magic_number: u32) -> Option<&'static str> {
    let bytes = magic_number.to_le_bytes();
    match bytes {
        [0x1f, 0x8b, ..] => Some("gzip"),
        [b'B', b'Z', b'h', _] => Some("bzip2"),
        [0xfd, b'7', b'z', b'X'] => Some("xz"),
        [0x04, 0x22, 0x4d, 0x18] => Some("lz4"),
        [b'P', b'K', 0x03, 0x04] => Some("zip"),
        _ => None,
    }
}

impl fmt::Display for DecodeError {
    #[expect(
        clippy::too_many_lines,
        reason = "one arm per variant of the public error, each its message: splitting the match would scatter them"
    )]
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DecodeError::NoFrame => write!(formatter, "input holds no frame"),
            DecodeError::Truncated {
                section,
                needed_bytes,
                available_bytes,
            } => write!(
                formatter,
                "the input is cut: {section:?} needs {needed_bytes} bytes, {available_bytes} left"
            ),
            DecodeError::UnknownMagicNumber { magic_number } => {
                write!(
                    formatter,
                    "this is no zstd frame: unknown magic number {magic_number:#010x}"
                )?;
                match other_format_of(*magic_number) {
                    Some(name) => write!(formatter, ", that of {name}"),
                    None => Ok(()),
                }
            }
            DecodeError::ReservedBitSet => write!(formatter, "frame header reserved bit set"),
            DecodeError::ReservedContentSize { content_size } => {
                write!(formatter, "reserved frame content size {content_size}")
            }
            DecodeError::Limit(limit) => write!(formatter, "{limit}"),
            DecodeError::DictionaryRequired { dictionary_id } => {
                write!(formatter, "frame needs dictionary {dictionary_id}")
            }
            DecodeError::DictionaryMismatch {
                frame_dictionary_id,
                given_dictionary_id,
            } => write!(
                formatter,
                "frame needs dictionary {frame_dictionary_id}, given {given_dictionary_id}"
            ),
            DecodeError::ReservedBlockType => write!(formatter, "reserved block type"),
            DecodeError::BlockTooLarge {
                block_size_bytes,
                block_maximum_bytes,
            } => write!(
                formatter,
                "block of {block_size_bytes} bytes above the maximum of {block_maximum_bytes}"
            ),
            DecodeError::EmptyCompressedBlock => {
                write!(formatter, "compressed block with no content")
            }
            DecodeError::ContentSizeMismatch {
                announced_bytes,
                regenerated_bytes,
            } => write!(
                formatter,
                "frame announced {announced_bytes} bytes and regenerated {regenerated_bytes}"
            ),
            DecodeError::ChecksumMismatch { stored, computed } => write!(
                formatter,
                "content checksum {stored:#010x} stored, {computed:#010x} computed"
            ),
            DecodeError::Literals(error) => write!(formatter, "{error}"),
            DecodeError::Sequences(error) => write!(formatter, "{error}"),
            DecodeError::Execution(error) => write!(formatter, "{error}"),
            DecodeError::StreamRoomExceeded { planned_bytes } => write!(
                formatter,
                "a block wrote past the {planned_bytes} bytes the stream planned for it (a defect of this library)"
            ),
            DecodeError::DestinationTooSmall {
                capacity_bytes,
                needed_bytes,
            } => write_destination_too_small(formatter, *capacity_bytes, *needed_bytes),
        }
    }
}

fn write_destination_too_small(
    formatter: &mut fmt::Formatter<'_>,
    capacity_bytes: usize,
    needed_bytes: u64,
) -> fmt::Result {
    write!(
        formatter,
        "output of {needed_bytes} bytes does not fit the buffer of {capacity_bytes} bytes"
    )
}

impl From<LimitExceeded> for DecodeError {
    fn from(limit: LimitExceeded) -> DecodeError {
        DecodeError::Limit(limit)
    }
}

impl From<LiteralsError> for DecodeError {
    fn from(error: LiteralsError) -> DecodeError {
        DecodeError::Literals(error)
    }
}

impl From<SequencesError> for DecodeError {
    fn from(error: SequencesError) -> DecodeError {
        DecodeError::Sequences(error)
    }
}

impl From<ExecutionError> for DecodeError {
    fn from(error: ExecutionError) -> DecodeError {
        DecodeError::Execution(error)
    }
}

/// A refusal is an error value of the standard kind, so that the streaming adapters can carry
/// it in an `io::Error` (`stream`), where the caller gets it back whole.
impl core::error::Error for DecodeError {}

/// A decoded `Frame_Header`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct FrameHeader {
    /// The window: from `Window_Descriptor`, or the content size of a single segment.
    pub window_size_bytes: u64,
    /// `Frame_Content_Size`, when present.
    pub content_size: Option<u64>,
    /// `Dictionary_ID`, when present and not zero.
    pub dictionary_id: Option<u32>,
    /// Whether a `Content_Checksum` ends the frame.
    pub has_checksum: bool,
    /// Bytes of the header, magic number excluded.
    pub header_bytes: usize,
}

/// How much of an input is decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Extent {
    /// Every frame, up to the end of the input.
    WholeInput,
    /// The first Zstandard frame, the skippable ones before it skipped. What follows is not looked at.
    FirstFrame,
}

/// What the first frame of an input took of it, and what it gave.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct FirstFrame {
    /// The bytes of the input used, those of the skippable frames before it included: what follows the
    /// frame starts there.
    pub compressed_bytes: usize,
    /// The bytes of its content.
    pub content_bytes: usize,
}

/// Decompresses every frame of `input` (skippable frames are skipped) and returns the
/// concatenated output.
///
/// # Errors
///
/// Any [`DecodeError`]; nothing is returned for a partially valid input.
pub fn decompress(
    input: &[u8],
    limits: &DecoderLimits,
    dictionary: Option<&Dictionary>,
) -> Result<Vec<u8>, DecodeError> {
    let mut output = Vec::new();
    Decoder::new(*limits).decompress_into(input, dictionary, &mut output)?;
    Ok(output)
}

/// Decompresses `input` with the `older` version that its content was compressed against
/// ([`compress_against`](crate::compress_against), or `zstd --patch-from`).
///
/// # Errors
///
/// Any [`DecodeError`]. With another content than the one compressed against, the output is another: the
/// frame does not name what it needs, and its checksum, if it has one, is what tells.
pub fn decompress_against(
    input: &[u8],
    older: &[u8],
    limits: &DecoderLimits,
) -> Result<Vec<u8>, DecodeError> {
    let mut output = Vec::new();
    let frames = FrameInputs {
        limits,
        dictionary: None,
        older,
    };
    let mut buffers = BlockBuffers::default();
    decode_frames(input, Extent::WholeInput, frames, &mut buffers, &mut output)?;
    Ok(output)
}

/// Decompresses every frame of `input` into the caller's initialised `output` and returns
/// the number of bytes written (libzstd's `ZSTD_decompressDCtx(dst, dstCapacity)`); see
/// [`Decoder::decompress_to_buffer`].
///
/// # Errors
///
/// Any [`DecodeError`], [`DecodeError::DestinationTooSmall`] when the output does not fit.
pub fn decompress_to_buffer(
    input: &[u8],
    limits: &DecoderLimits,
    dictionary: Option<&Dictionary>,
    output: &mut [u8],
) -> Result<usize, DecodeError> {
    Decoder::new(*limits).decompress_to_buffer(input, dictionary, output)
}

/// A decoder kept from one input to the next, as the C library keeps its decompression
/// context: its block buffers (literals, sequences) and the caller's output buffer are
/// reused, so that decoding many frames allocates nothing once the buffers have grown.
/// Every frame is still decoded independently, under the same limits.
///
/// Once it has read a message of 4 KiB or less with a dictionary, it holds a copy of that dictionary's
/// content for the messages to come, up to 256 KiB (a longer one is read where it is, more slowly), until
/// it reads with another. One that reads without a dictionary holds none.
#[derive(Debug)]
pub struct Decoder {
    limits: DecoderLimits,
    buffers: BlockBuffers,
}

/// The buffers a compressed block decodes into before its sequences are executed, and the
/// fast path's folded tables (allocated once).
#[derive(Default)]
pub(crate) struct BlockBuffers {
    literals: Vec<u8>,
    sequences: Vec<Sequence>,
    /// Where a small output is decoded for a caller's buffer ([`decode_with_slack`]).
    small_output: OutputRoom,
    folded_tables: Box<SequenceDecoding>,
    folding: Folding,
    /// The tables a frame carries from block to block. They stay here from frame to frame, for their
    /// storage and to know which of them the next frame starts from too.
    tables: SequenceTables,
    /// The content of the dictionary whose tables are all three still in `tables`: they need nothing for
    /// the next frame that starts from them.
    tables_owner: Option<Weak<Vec<u8>>>,
    tree: Option<HuffmanDecodeTable>,
    /// The tree of an earlier frame, whose rows the next one read takes.
    spare_tree: Option<HuffmanDecodeTable>,
    #[cfg(test)]
    paths: BlockPaths,
}

/// How many compressed blocks tried the fast path, and how many the exact path decoded: the
/// output is the same, so only a count shows which one ran.
#[cfg(test)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct BlockPaths {
    pub(crate) fast_tries: usize,
    pub(crate) exact: usize,
}

/// Whether the folded tables are those of the frame's current tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum Folding {
    /// A new frame, or a failed fold: every table must be folded again.
    #[default]
    Stale,
    /// Folded from the frame's tables: only the tables a block replaces are folded again.
    Current,
}

impl BlockBuffers {
    /// Before the first block of a frame: the tables of its dictionary, or none.
    fn start_frame(&mut self, dictionary: Option<&Dictionary>) {
        self.start_tables(dictionary);
        let of_the_dictionary = dictionary.and_then(Dictionary::huffman);
        if let (Some(tree), Some(next_tree)) = (&self.tree, of_the_dictionary)
            && tree.has_the_rows_of(next_tree)
        {
            return;
        }
        let last_tree = core::mem::replace(&mut self.tree, of_the_dictionary.cloned());
        if let Some(tree) = last_tree
            && !tree.is_shared()
        {
            self.spare_tree = Some(tree);
        }
    }

    fn start_tables(&mut self, dictionary: Option<&Dictionary>) {
        let content = dictionary.map(Dictionary::shared_content);
        if let (Some(owner), Some(content)) = (&self.tables_owner, content)
            && core::ptr::eq(owner.as_ptr(), Arc::as_ptr(content))
        {
            return;
        }
        self.folding = Folding::Stale;
        self.tables.start_from(dictionary.map(Dictionary::tables));
        self.tables_owner = content.map(Arc::downgrade);
    }

    /// Before a block that describes a tree: the rows of an earlier frame's are there to be written over,
    /// if this frame has none yet, or its dictionary's.
    fn offer_spare_tree(&mut self, block: &[u8]) {
        let has_rows_of_its_own = self.tree.as_ref().is_some_and(|tree| !tree.is_shared());
        if has_rows_of_its_own || !starts_with_a_tree(block) {
            return;
        }
        if let Some(spare) = self.spare_tree.take() {
            self.tree = Some(spare);
        }
    }

    /// The bytes the buffers that grow with a block hold: literals and sequences.
    pub(crate) fn capacity_bytes(&self) -> usize {
        let sequence_bytes = self
            .sequences
            .capacity()
            .saturating_mul(size_of::<Sequence>());
        self.literals.capacity().saturating_add(sequence_bytes)
    }
}

impl fmt::Debug for BlockBuffers {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BlockBuffers")
            .field("literals", &self.literals.len())
            .field("sequences", &self.sequences.len())
            .field("folding", &self.folding)
            .finish_non_exhaustive()
    }
}

impl Decoder {
    /// A decoder that enforces `limits` on every input.
    #[must_use]
    pub fn new(limits: DecoderLimits) -> Decoder {
        Decoder {
            limits,
            buffers: BlockBuffers::default(),
        }
    }

    /// Decompresses every frame of `input` into `output`, which is cleared first and
    /// keeps its capacity: the reuse the C library's benchmark also makes.
    ///
    /// # Errors
    ///
    /// Any [`DecodeError`]; `output` is left empty then, never partially decoded.
    pub fn decompress_into(
        &mut self,
        input: &[u8],
        dictionary: Option<&Dictionary>,
        output: &mut Vec<u8>,
    ) -> Result<(), DecodeError> {
        self.decode_into(input, Extent::WholeInput, dictionary, output)
            .map(|_| ())
    }

    /// Decompresses the first frame of `input` alone into `output`, which is cleared first and
    /// keeps its capacity. What follows the frame may be anything: another frame, or the rest of a
    /// format that holds frames among other things.
    ///
    /// ```
    /// use bitcoin2050_zstd::{Decoder, DecoderLimits, EncoderOptions, compress};
    ///
    /// # fn main() -> Result<(), bitcoin2050_zstd::DecodeError> {
    /// let mut record = compress(b"the header", &EncoderOptions::default());
    /// record.extend_from_slice(b"what is not compressed");
    ///
    /// let mut header = Vec::new();
    /// let mut decoder = Decoder::new(DecoderLimits::for_output(1 << 20));
    /// let frame = decoder.decompress_first_frame_into(&record, None, &mut header)?;
    /// assert_eq!(header, b"the header");
    /// assert_eq!(&record[frame.compressed_bytes..], b"what is not compressed");
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Any [`DecodeError`] of the frame, [`DecodeError::NoFrame`] when `input` holds skippable frames
    /// alone; `output` is left empty then.
    pub fn decompress_first_frame_into(
        &mut self,
        input: &[u8],
        dictionary: Option<&Dictionary>,
        output: &mut Vec<u8>,
    ) -> Result<FirstFrame, DecodeError> {
        let compressed_bytes = self.decode_into(input, Extent::FirstFrame, dictionary, output)?;
        Ok(FirstFrame {
            compressed_bytes,
            content_bytes: output.len(),
        })
    }

    /// Decodes into a vector cleared first, and cleared again by a refusal; returns the bytes of the
    /// input used.
    fn decode_into(
        &mut self,
        input: &[u8],
        extent: Extent,
        dictionary: Option<&Dictionary>,
        output: &mut Vec<u8>,
    ) -> Result<usize, DecodeError> {
        output.clear();
        let frames = FrameInputs {
            limits: &self.limits,
            dictionary,
            older: &[],
        };
        let result = if is_one_small_frame(input) {
            decode_in_room((input, extent), frames, &mut self.buffers, |content| {
                output.extend_from_slice(content);
            })
        } else {
            decode_frames(input, extent, frames, &mut self.buffers, output)
        };
        if result.is_err() {
            output.clear();
        }
        result
    }

    /// What was done for the tables of the blocks decoded so far.
    #[cfg(test)]
    pub(crate) fn folding_work(&self) -> FoldingWork {
        self.buffers.folded_tables.work()
    }

    /// The bytes held for small contents, a dictionary's copy among them.
    #[cfg(test)]
    pub(crate) fn small_room_bytes(&self) -> usize {
        self.buffers.small_output.bytes.capacity()
    }

    /// Which paths the blocks decoded so far took.
    #[cfg(test)]
    pub(crate) fn block_paths(&self) -> BlockPaths {
        self.buffers.paths
    }

    /// Decompresses every frame of `input` into the caller's `output`, a buffer it has
    /// initialised once and may reuse, and returns the number of bytes written: libzstd's
    /// `ZSTD_decompressDCtx(dst, dstCapacity)`. The output is written where it belongs, with no
    /// zero-fill ahead of the block decoder's wide copies, which a vector needs (6.7 % of the
    /// samples on the Bitcoin blocks at `zstd -3`).
    ///
    /// The bytes past the returned length are unspecified: the wide copies write into the
    /// room after the output.
    ///
    /// # Errors
    ///
    /// Any [`DecodeError`]. [`DecodeError::DestinationTooSmall`] when the output does not
    /// fit `output`: a frame that announces its size is refused before any of it is
    /// written; otherwise the block that would not fit is refused before it is written,
    /// and the bytes of the blocks before it are in `output`. The decoder's own output
    /// limit still applies, and refuses as [`DecodeError::Limit`] when it is the smaller.
    pub fn decompress_to_buffer(
        &mut self,
        input: &[u8],
        dictionary: Option<&Dictionary>,
        output: &mut [u8],
    ) -> Result<usize, DecodeError> {
        self.decode_to_buffer(input, Extent::WholeInput, dictionary, output)
            .map(|decoded| decoded.content_bytes)
    }

    /// Decompresses the first frame of `input` alone into the caller's `output`:
    /// [`Self::decompress_to_buffer`], with what follows the frame left as
    /// [`Self::decompress_first_frame_into`] leaves it.
    ///
    /// # Errors
    ///
    /// Those of [`Self::decompress_to_buffer`] for the frame, [`DecodeError::NoFrame`] when `input`
    /// holds skippable frames alone.
    pub fn decompress_first_frame_to_buffer(
        &mut self,
        input: &[u8],
        dictionary: Option<&Dictionary>,
        output: &mut [u8],
    ) -> Result<FirstFrame, DecodeError> {
        self.decode_to_buffer(input, Extent::FirstFrame, dictionary, output)
    }

    fn decode_to_buffer(
        &mut self,
        input: &[u8],
        extent: Extent,
        dictionary: Option<&Dictionary>,
        output: &mut [u8],
    ) -> Result<FirstFrame, DecodeError> {
        let capacity_bytes = output.len();
        let capacity_wide = u64::try_from(capacity_bytes).unwrap_or(u64::MAX);
        let is_buffer_the_limit = capacity_wide < self.limits.max_output_bytes();
        let buffer_limits = DecoderLimits::new(
            self.limits.max_window_bytes(),
            self.limits.max_output_bytes().min(capacity_wide),
        );
        let frames = FrameInputs {
            limits: &buffer_limits,
            dictionary,
            older: &[],
        };
        let is_small = capacity_bytes <= SMALL_OUTPUT_BYTES
            || (dictionary.is_some() && is_one_small_frame(input));
        let decoded = if is_small {
            decode_for_copy((input, extent), frames, &mut self.buffers, output)
        } else {
            decode_over((input, extent), frames, &mut self.buffers, output)
        };
        if decoded.has_overflowed {
            // Not reached: the buffer's length is the output limit, which refuses a block
            // before it is written.
            return Err(DecodeError::DestinationTooSmall {
                capacity_bytes,
                needed_bytes: capacity_wide.saturating_add(1),
            });
        }
        match decoded.compressed_bytes {
            Ok(compressed_bytes) => Ok(FirstFrame {
                compressed_bytes,
                content_bytes: decoded.content_bytes,
            }),
            Err(DecodeError::Limit(LimitExceeded::Output {
                requested_bytes, ..
            })) if is_buffer_the_limit => Err(DecodeError::DestinationTooSmall {
                capacity_bytes,
                needed_bytes: requested_bytes,
            }),
            Err(refusal) => Err(refusal),
        }
    }
}

/// A content of at most this size is decoded in the decoder's own room, then copied to the caller's.
const SMALL_OUTPUT_BYTES: usize = 4_096;

/// Whether `input` is a frame of one block and nothing else, that announces a small content.
fn is_one_small_frame(input: &[u8]) -> bool {
    let after_magic = input.get(MAGIC_NUMBER_BYTES..).unwrap_or_default();
    let Ok(header) = read_frame_header(after_magic) else {
        return false;
    };
    let blocks = after_magic.get(header.header_bytes..).unwrap_or_default();
    let Ok(block) = read_block_header(blocks) else {
        return false;
    };
    let checksum_bytes = if header.has_checksum {
        CHECKSUM_BYTES
    } else {
        0
    };
    let is_small = |content_bytes| content_bytes <= SMALL_OUTPUT_BYTES as u64;
    header.content_size.is_some_and(is_small)
        && block.is_last
        && blocks.len() == BLOCK_HEADER_BYTES + block.block_size + checksum_bytes
}

/// What was decoded into a buffer.
struct DecodedToBuffer {
    /// The bytes of the input the frames used, or the refusal.
    compressed_bytes: Result<usize, DecodeError>,
    /// The bytes written, those before a refusal too.
    content_bytes: usize,
    has_overflowed: bool,
}

/// Decodes where the output belongs.
fn decode_over(
    (input, extent): (&[u8], Extent),
    frames: FrameInputs<'_>,
    buffers: &mut BlockBuffers,
    output: &mut [u8],
) -> DecodedToBuffer {
    let mut area = SliceArea::over_buffer(output);
    let compressed_bytes = decode_frames(input, extent, frames, buffers, &mut area);
    DecodedToBuffer {
        compressed_bytes,
        content_bytes: area.len(),
        has_overflowed: area.has_overflowed(),
    }
}

/// Decodes in the decoder's room a content that fits both [`SMALL_OUTPUT_BYTES`] and `output`, and copies it
/// there.
fn decode_for_copy(
    frames_read: (&[u8], Extent),
    frames: FrameInputs<'_>,
    buffers: &mut BlockBuffers,
    output: &mut [u8],
) -> DecodedToBuffer {
    let mut content_bytes = 0;
    let mut has_overflowed = false;
    let compressed_bytes = decode_in_room(frames_read, frames, buffers, |content| {
        content_bytes = content.len();
        match output.get_mut(..content.len()) {
            Some(place) => place.copy_from_slice(content),
            None => has_overflowed = true,
        }
    });
    DecodedToBuffer {
        compressed_bytes,
        content_bytes,
        has_overflowed,
    }
}

/// The room of small contents, after the content of the dictionary they are read with: a match into it is
/// then a match like any other. The dictionary's stays from one message to the next.
#[derive(Debug, Default)]
struct OutputRoom {
    bytes: Vec<u8>,
    /// The content `bytes` starts with. It does not keep the dictionary, but its address: no other
    /// content is ever given the same.
    history: Weak<Vec<u8>>,
    history_bytes: usize,
}

impl OutputRoom {
    /// The history held, then the room; and where that starts. The history is that of `dictionary`, unless
    /// there is none or it is too long: what was held then stays, and no match reaches it.
    fn after(&mut self, dictionary: Option<&Dictionary>) -> (&mut [u8], usize) {
        if let Some(content) = dictionary.map(Dictionary::shared_content)
            && content.len() <= LARGEST_HISTORY_HELD_BYTES
            && !core::ptr::eq(self.history.as_ptr(), Arc::as_ptr(content))
        {
            self.bytes.clear();
            self.bytes.reserve_exact(content.len() + SMALL_ROOM_BYTES);
            self.bytes.extend_from_slice(content);
            self.history = Arc::downgrade(content);
            self.history_bytes = content.len();
        }
        self.bytes.resize(self.history_bytes + SMALL_ROOM_BYTES, 0);
        (&mut self.bytes, self.history_bytes)
    }
}

/// The room of a small content, and of what wide copies write past its end.
const SMALL_ROOM_BYTES: usize = SMALL_OUTPUT_BYTES + AREA_SLACK_BYTES;
/// A longer dictionary is read where it is.
const LARGEST_HISTORY_HELD_BYTES: usize = 256 * 1024;

/// Decodes a content of at most [`SMALL_OUTPUT_BYTES`], as the limits of `frames` or the frame's announce make
/// sure of, where wide copies have room after it; hands `take` what was decoded, a refusal's too. In a
/// buffer of the very size of its content those copies stop at each sequence of the last 64 bytes, a good
/// part of a short message.
fn decode_in_room(
    (input, extent): (&[u8], Extent),
    frames: FrameInputs<'_>,
    buffers: &mut BlockBuffers,
    take: impl FnOnce(&[u8]),
) -> Result<usize, DecodeError> {
    let mut room = core::mem::take(&mut buffers.small_output);
    let (bytes, history_bytes) = room.after(frames.dictionary);
    let mut area = SliceArea::after_history(bytes, history_bytes);
    let compressed_bytes = decode_frames(input, extent, frames, buffers, &mut area);
    take(area.as_slice());
    buffers.small_output = room;
    compressed_bytes
}

/// What every frame of an input is decoded with.
#[derive(Debug, Clone, Copy)]
struct FrameInputs<'inputs> {
    limits: &'inputs DecoderLimits,
    dictionary: Option<&'inputs Dictionary>,
    /// What comes before each frame when there is no dictionary: an older version, or nothing.
    older: &'inputs [u8],
}

/// Decodes the frames that `extent` asks for; returns the bytes of the input they used.
fn decode_frames(
    input: &[u8],
    extent: Extent,
    frames: FrameInputs<'_>,
    buffers: &mut BlockBuffers,
    output: &mut impl BlockOutput,
) -> Result<usize, DecodeError> {
    if input.is_empty() {
        return Err(DecodeError::NoFrame);
    }
    let mut remaining = input;
    while !remaining.is_empty() {
        let magic_number = read_magic_number(remaining)?;
        let after_magic = remaining.get(MAGIC_NUMBER_BYTES..).unwrap_or_default();
        let frame_bytes = if magic_number == FRAME_MAGIC_NUMBER {
            decode_frame(after_magic, frames, buffers, output)?
        } else if is_skippable_magic_number(magic_number) {
            skippable_frame_bytes(after_magic)?
        } else {
            return Err(DecodeError::UnknownMagicNumber { magic_number });
        };
        // Each frame has checked that its bytes are there: a frame past the input's end
        // would be a truncation, and is refused as one rather than ending the loop.
        let Some(after_frame) = after_magic.get(frame_bytes..) else {
            return Err(DecodeError::Truncated {
                section: Section::BlockContent,
                needed_bytes: frame_bytes,
                available_bytes: after_magic.len(),
            });
        };
        remaining = after_frame;
        if extent == Extent::FirstFrame && magic_number == FRAME_MAGIC_NUMBER {
            return Ok(input.len() - remaining.len());
        }
    }
    match extent {
        Extent::WholeInput => Ok(input.len()),
        // Skippable frames alone: the frame asked for is not there.
        Extent::FirstFrame => Err(DecodeError::NoFrame),
    }
}

/// Whether `magic_number` is one of the sixteen of skippable frames.
pub(crate) fn is_skippable_magic_number(magic_number: u32) -> bool {
    magic_number & SKIPPABLE_MAGIC_NUMBER_MASK == SKIPPABLE_MAGIC_NUMBER_BASE
}

pub(crate) fn read_magic_number(bytes: &[u8]) -> Result<u32, DecodeError> {
    let Some(magic_bytes) = bytes.first_chunk::<MAGIC_NUMBER_BYTES>() else {
        return Err(DecodeError::Truncated {
            section: Section::MagicNumber,
            needed_bytes: MAGIC_NUMBER_BYTES,
            available_bytes: bytes.len(),
        });
    };
    Ok(u32::from_le_bytes(*magic_bytes))
}

/// A skippable frame: a 4-byte size, then that many ignored bytes.
fn skippable_frame_bytes(bytes: &[u8]) -> Result<usize, DecodeError> {
    let user_data_bytes = read_skippable_size(bytes)?;
    let frame_bytes = SKIPPABLE_SIZE_BYTES.saturating_add(user_data_bytes);
    if frame_bytes > bytes.len() {
        return Err(DecodeError::Truncated {
            section: Section::SkippableFrame,
            needed_bytes: frame_bytes,
            available_bytes: bytes.len(),
        });
    }
    Ok(frame_bytes)
}

/// The `Frame_Size` of a skippable frame (after its magic number): the bytes of user data
/// that follow its 4-byte size field.
pub(crate) fn read_skippable_size(bytes: &[u8]) -> Result<usize, DecodeError> {
    let Some(size_bytes) = bytes.first_chunk::<SKIPPABLE_SIZE_BYTES>() else {
        return Err(DecodeError::Truncated {
            section: Section::SkippableFrame,
            needed_bytes: SKIPPABLE_SIZE_BYTES,
            available_bytes: bytes.len(),
        });
    };
    // On a 32-bit target, a size near `u32::MAX` saturates and is refused as truncated,
    // as the C library refuses it (`ZSTD_readSkippableFrameSize`).
    Ok(usize::try_from(u32::from_le_bytes(*size_bytes)).unwrap_or(usize::MAX))
}

/// Reads a frame header (after the magic number).
///
/// # Errors
///
/// [`DecodeError::Truncated`], [`DecodeError::ReservedBitSet`] or
/// [`DecodeError::ReservedContentSize`].
pub(crate) fn read_frame_header(bytes: &[u8]) -> Result<FrameHeader, DecodeError> {
    let Some(&descriptor) = bytes.first() else {
        return Err(truncated_header(DESCRIPTOR_BYTES, 0));
    };
    let layout = HeaderLayout::from_descriptor(descriptor)?;
    let Some(fields) = bytes.get(DESCRIPTOR_BYTES..layout.total_bytes()) else {
        return Err(truncated_header(layout.total_bytes(), bytes.len()));
    };
    let Some((window_field, after_window)) =
        fields.split_at_checked(layout.window_descriptor_bytes)
    else {
        return Err(truncated_header(layout.total_bytes(), bytes.len()));
    };
    let Some((dictionary_field, content_size_field)) =
        after_window.split_at_checked(layout.dictionary_id_bytes)
    else {
        return Err(truncated_header(layout.total_bytes(), bytes.len()));
    };
    let content_size = read_content_size(content_size_field)?;
    let dictionary_id = u32::try_from(little_endian_value(dictionary_field)).unwrap_or(0);
    let window_size_bytes = match window_field.first() {
        Some(&window_byte) => WindowDescriptor::from_byte(window_byte).window_size_bytes(),
        // A single segment has no descriptor: its window is its content size.
        None => content_size.unwrap_or(0),
    };
    Ok(FrameHeader {
        window_size_bytes,
        content_size,
        dictionary_id: (dictionary_id != 0).then_some(dictionary_id),
        has_checksum: layout.has_checksum,
        header_bytes: layout.total_bytes(),
    })
}

fn truncated_header(needed_bytes: usize, available_bytes: usize) -> DecodeError {
    DecodeError::Truncated {
        section: Section::FrameHeader,
        needed_bytes,
        available_bytes,
    }
}

/// Field sizes given by `Frame_Header_Descriptor`.
struct HeaderLayout {
    window_descriptor_bytes: usize,
    dictionary_id_bytes: usize,
    content_size_bytes: usize,
    has_checksum: bool,
}

impl HeaderLayout {
    fn from_descriptor(descriptor: u8) -> Result<HeaderLayout, DecodeError> {
        const RESERVED_BIT: u8 = 1 << 3;
        const CHECKSUM_BIT: u8 = 1 << 2;
        const SINGLE_SEGMENT_BIT: u8 = 1 << 5;
        if descriptor & RESERVED_BIT != 0 {
            return Err(DecodeError::ReservedBitSet);
        }
        let is_single_segment = descriptor & SINGLE_SEGMENT_BIT != 0;
        let content_size_flag = usize::from(descriptor >> CONTENT_SIZE_FLAG_SHIFT);
        let content_size_bytes = match content_size_flag.checked_sub(1) {
            None => usize::from(is_single_segment),
            Some(flag_index) => CONTENT_SIZE_BYTES_BY_FLAG
                .get(flag_index)
                .copied()
                .unwrap_or_default(),
        };
        let dictionary_id_flag = usize::from(descriptor & DICTIONARY_ID_FLAG_MASK);
        // Two bits index a table of four: always found.
        let dictionary_id_bytes = DICTIONARY_ID_BYTES_BY_FLAG
            .get(dictionary_id_flag)
            .copied()
            .unwrap_or_default();
        Ok(HeaderLayout {
            window_descriptor_bytes: usize::from(!is_single_segment),
            dictionary_id_bytes,
            content_size_bytes,
            has_checksum: descriptor & CHECKSUM_BIT != 0,
        })
    }

    fn total_bytes(&self) -> usize {
        // At most 1 + 1 + 4 + 8 bytes: no overflow.
        DESCRIPTOR_BYTES
            + self.window_descriptor_bytes
            + self.dictionary_id_bytes
            + self.content_size_bytes
    }
}

fn read_content_size(field: &[u8]) -> Result<Option<u64>, DecodeError> {
    if field.is_empty() {
        return Ok(None);
    }
    let mut content_size = little_endian_value(field);
    if field.len() == 2 {
        // At most 65 535 + 256: no overflow.
        content_size += TWO_BYTE_CONTENT_SIZE_OFFSET;
    }
    if content_size >= SMALLEST_RESERVED_CONTENT_SIZE {
        return Err(DecodeError::ReservedContentSize { content_size });
    }
    Ok(Some(content_size))
}

fn little_endian_value(bytes: &[u8]) -> u64 {
    let mut value = 0_u64;
    // The fields are at most 8 bytes: every shift stays below 64.
    for (index, byte) in bytes.iter().enumerate() {
        value |= u64::from(*byte) << (BITS_PER_BYTE * index);
    }
    value
}

/// What a frame carries from one block to the next.
struct FrameState<'frame> {
    history: History<'frame>,
    /// The older segment of the window, apart from the output (the streaming reader's
    /// ring after it wraps); empty in one-shot decoding.
    older_segment: OlderSegment<'frame>,
    block_maximum_bytes: usize,
    content_size: Option<u64>,
    repeat_offsets: [u32; 3],
    buffers: &'frame mut BlockBuffers,
}

/// Decodes one frame (after its magic number) and appends its output; returns the bytes
/// the frame used.
fn decode_frame(
    bytes: &[u8],
    frames: FrameInputs<'_>,
    buffers: &mut BlockBuffers,
    output: &mut impl BlockOutput,
) -> Result<usize, DecodeError> {
    let FrameInputs {
        limits,
        dictionary,
        older,
    } = frames;
    let header = read_frame_header(bytes)?;
    limits.check_window(header.window_size_bytes)?;
    let frame_start = output.len();
    reserve_announced_content(header.content_size, bytes.len(), limits, output)?;
    let frame_dictionary = select_dictionary(header.dictionary_id, dictionary)?;
    let mut state = FrameState::new(&header, frame_start, frame_dictionary, buffers);
    if frame_dictionary.is_none() {
        state.history.dictionary = older;
    }
    let mut position = header.header_bytes;
    loop {
        let remaining = bytes.get(position..).unwrap_or_default();
        let (block_bytes, is_last_block) = decode_block(remaining, limits, &mut state, output)?;
        // A block's bytes were found in `remaining`: the sum stays within the input.
        position = position.saturating_add(block_bytes);
        if is_last_block {
            break;
        }
    }
    let frame_output = output.as_slice().get(frame_start..).unwrap_or_default();
    check_content_size(header.content_size, frame_output.len())?;
    if header.has_checksum {
        let checksum_field = bytes.get(position..).unwrap_or_default();
        verify_checksum(checksum_field, frame_output)?;
        position = position.saturating_add(CHECKSUM_BYTES);
    }
    Ok(position)
}

/// Reserves the announced content once it is known to fit the limit: a frame that announces
/// more than the limit is refused before any allocation. The room grows as a block's does
/// ([`grow_within_limit`]), never by the exact size alone, so that many small frames in a row
/// cost a linear time with any allocator.
///
/// The limit is the caller's, who may set none: what is reserved is then still bounded by what
/// `input_bytes` can give. A frame that announces more is refused where its blocks end.
fn reserve_announced_content(
    content_size: Option<u64>,
    input_bytes: usize,
    limits: &DecoderLimits,
    output: &mut impl BlockOutput,
) -> Result<(), DecodeError> {
    let Some(announced_bytes) = content_size else {
        return Ok(());
    };
    let current_bytes = u64::try_from(output.len()).unwrap_or(u64::MAX);
    let after_frame_bytes = current_bytes.saturating_add(announced_bytes);
    limits.check_output(after_frame_bytes)?;
    let reachable_bytes = announced_bytes.min(largest_output_bytes(input_bytes));
    let after_reachable_bytes = current_bytes.saturating_add(reachable_bytes);
    // Within the output limit, checked above: it fits a `usize` wherever the limit does.
    let needed_bytes = usize::try_from(after_reachable_bytes).unwrap_or(usize::MAX);
    let limit_bytes = usize::try_from(limits.max_output_bytes()).unwrap_or(usize::MAX);
    grow_within_limit(output, needed_bytes, limit_bytes);
    Ok(())
}

/// The most that `input_bytes` of blocks can give: each block that gives anything takes at least
/// [`SMALLEST_FILLED_BLOCK_BYTES`], and gives at most [`LARGEST_BLOCK_SIZE_BYTES`].
fn largest_output_bytes(input_bytes: usize) -> u64 {
    let largest_block_count = input_bytes / SMALLEST_FILLED_BLOCK_BYTES;
    u64::try_from(largest_block_count)
        .unwrap_or(u64::MAX)
        .saturating_mul(LARGEST_BLOCK_SIZE_BYTES)
}

fn select_dictionary(
    frame_dictionary_id: Option<u32>,
    dictionary: Option<&Dictionary>,
) -> Result<Option<&Dictionary>, DecodeError> {
    match (frame_dictionary_id, dictionary) {
        (None, given) => Ok(given),
        (Some(dictionary_id), None) => Err(DecodeError::DictionaryRequired { dictionary_id }),
        (Some(frame_dictionary_id), Some(given)) => {
            if given.identifier() != frame_dictionary_id {
                return Err(DecodeError::DictionaryMismatch {
                    frame_dictionary_id,
                    given_dictionary_id: given.identifier(),
                });
            }
            Ok(Some(given))
        }
    }
}

impl<'frame> FrameState<'frame> {
    fn new(
        header: &FrameHeader,
        frame_start: usize,
        dictionary: Option<&'frame Dictionary>,
        buffers: &'frame mut BlockBuffers,
    ) -> Self {
        buffers.start_frame(dictionary);
        FrameState {
            history: History {
                frame_start,
                window_size_bytes: header.window_size_bytes,
                dictionary: dictionary.map_or(&[], Dictionary::content),
            },
            older_segment: OlderSegment::default(),
            block_maximum_bytes: frame_block_maximum_bytes(header),
            content_size: header.content_size,
            repeat_offsets: starting_repeat_offsets(dictionary),
            buffers,
        }
    }

    /// The most bytes a block may append before a limit would refuse it: the block
    /// maximum, the room under the output limit, and the content size still announced.
    fn fast_path_room(&self, limits: &DecoderLimits, output: &[u8]) -> usize {
        let output_bytes = u64::try_from(output.len()).unwrap_or(u64::MAX);
        let limit_room = limits.max_output_bytes().saturating_sub(output_bytes);
        let block_room = u64::try_from(self.block_maximum_bytes).unwrap_or(u64::MAX);
        let mut room = block_room.min(limit_room);
        if let Some(announced_bytes) = self.content_size {
            let frame_bytes = output.len().saturating_sub(self.history.frame_start);
            let frame_bytes_wide = u64::try_from(frame_bytes).unwrap_or(u64::MAX);
            room = room.min(announced_bytes.saturating_sub(frame_bytes_wide));
        }
        usize::try_from(room).unwrap_or(usize::MAX)
    }

    /// What the matches of a block of at most `room_bytes` may reach, as the fast path asks: a window,
    /// and what lies before the frame's output.
    ///
    /// A dictionary is reached past the window, but only while less than a window is decoded (RFC 8878,
    /// section 5). In a block that ends within the first window, that is all along, and no offset the
    /// output can hold passes the window either: the dictionary is then the older segment of a window
    /// without end. In the block that crosses it, the exact path tells the matches apart.
    fn fast_path_reach(
        &self,
        output_bytes: usize,
        room_bytes: usize,
    ) -> (History<'frame>, OlderSegment<'frame>) {
        let history = self.history;
        let decoded_bytes = output_bytes.saturating_sub(history.frame_start);
        let largest_end = decoded_bytes.saturating_add(room_bytes);
        let ends_within_first_window =
            u64::try_from(largest_end).is_ok_and(|end| end <= history.window_size_bytes);
        let is_dictionary_reached = self.older_segment.is_empty()
            && !history.dictionary.is_empty()
            && ends_within_first_window;
        if !is_dictionary_reached {
            return (history, self.older_segment);
        }
        let without_end = History {
            window_size_bytes: u64::MAX,
            ..history
        };
        let dictionary = OlderSegment {
            bytes: history.dictionary,
        };
        (without_end, dictionary)
    }

    /// Refuses a block whose output would pass the caller's limit or the announced
    /// content size, then makes room for it.
    fn make_room(
        &self,
        limits: &DecoderLimits,
        output: &mut impl BlockOutput,
        block_output_bytes: usize,
    ) -> Result<(), DecodeError> {
        let after_block = output.len().saturating_add(block_output_bytes);
        let after_block_wide = u64::try_from(after_block).unwrap_or(u64::MAX);
        limits.check_output(after_block_wide)?;
        if let Some(announced_bytes) = self.content_size {
            let frame_bytes = after_block.saturating_sub(self.history.frame_start);
            let frame_bytes_wide = u64::try_from(frame_bytes).unwrap_or(u64::MAX);
            if frame_bytes_wide > announced_bytes {
                return Err(DecodeError::ContentSizeMismatch {
                    announced_bytes,
                    regenerated_bytes: frame_bytes_wide,
                });
            }
        }
        let limit_bytes = usize::try_from(limits.max_output_bytes()).unwrap_or(usize::MAX);
        grow_within_limit(output, after_block, limit_bytes);
        Ok(())
    }
}

/// Makes room for `needed_bytes` of output, doubling the capacity for amortized growth
/// but never reserving beyond the output limit: the memory a frame can make us hold is
/// bounded by the limit, not by twice the limit.
fn grow_within_limit(output: &mut impl BlockOutput, needed_bytes: usize, limit_bytes: usize) {
    if needed_bytes <= output.capacity() {
        return;
    }
    let doubled_bytes = output.capacity().saturating_mul(2);
    let target_bytes = doubled_bytes
        .max(needed_bytes)
        .min(limit_bytes.max(needed_bytes));
    output.reserve_exact(target_bytes - output.len());
}

/// The 3-byte block header.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BlockHeader {
    pub(crate) is_last: bool,
    pub(crate) block_type: u8,
    pub(crate) block_size: usize,
}

pub(crate) const RAW_BLOCK: u8 = 0;
pub(crate) const RLE_BLOCK: u8 = 1;
pub(crate) const COMPRESSED_BLOCK: u8 = 2;

pub(crate) fn read_block_header(bytes: &[u8]) -> Result<BlockHeader, DecodeError> {
    let Some(&[low, middle, high]) = bytes.first_chunk::<BLOCK_HEADER_BYTES>() else {
        return Err(DecodeError::Truncated {
            section: Section::BlockHeader,
            needed_bytes: BLOCK_HEADER_BYTES,
            available_bytes: bytes.len(),
        });
    };
    let header_value = u32::from_le_bytes([low, middle, high, 0]);
    let block_type_bits = (header_value >> BLOCK_TYPE_SHIFT) & BLOCK_TYPE_MASK;
    // 21 bits at most: a `usize` on every target this crate builds for.
    let block_size = usize::try_from(header_value >> BLOCK_SIZE_SHIFT).unwrap_or(usize::MAX);
    Ok(BlockHeader {
        is_last: header_value & LAST_BLOCK_BIT != 0,
        block_type: u8::try_from(block_type_bits).unwrap_or(u8::MAX),
        block_size,
    })
}

/// Decodes one block; returns the bytes it used and whether it was the last.
fn decode_block(
    bytes: &[u8],
    limits: &DecoderLimits,
    state: &mut FrameState<'_>,
    output: &mut impl BlockOutput,
) -> Result<(usize, bool), DecodeError> {
    let header = read_block_header(bytes)?;
    let after_header = bytes.get(BLOCK_HEADER_BYTES..).unwrap_or_default();
    let content_bytes = match header.block_type {
        RAW_BLOCK => decode_raw_block(after_header, header.block_size, limits, state, output)?,
        RLE_BLOCK => decode_rle_block(after_header, header.block_size, limits, state, output)?,
        COMPRESSED_BLOCK => {
            let block = BlockInput {
                bytes: after_header,
                block_size: header.block_size,
            };
            decode_compressed_block(block, limits, state, output)?
        }
        _ => return Err(DecodeError::ReservedBlockType),
    };
    Ok((BLOCK_HEADER_BYTES + content_bytes, header.is_last))
}

fn check_block_size(block_size_bytes: usize, state: &FrameState<'_>) -> Result<(), DecodeError> {
    if block_size_bytes > state.block_maximum_bytes {
        return Err(DecodeError::BlockTooLarge {
            block_size_bytes,
            block_maximum_bytes: state.block_maximum_bytes,
        });
    }
    Ok(())
}

fn block_content(bytes: &[u8], content_bytes: usize) -> Result<&[u8], DecodeError> {
    bytes.get(..content_bytes).ok_or(DecodeError::Truncated {
        section: Section::BlockContent,
        needed_bytes: content_bytes,
        available_bytes: bytes.len(),
    })
}

fn decode_raw_block(
    bytes: &[u8],
    block_size: usize,
    limits: &DecoderLimits,
    state: &FrameState<'_>,
    output: &mut impl BlockOutput,
) -> Result<usize, DecodeError> {
    check_block_size(block_size, state)?;
    let content = block_content(bytes, block_size)?;
    state.make_room(limits, output, block_size)?;
    output.extend_from_slice(content);
    Ok(block_size)
}

/// An RLE block's content is one byte, so it too must fit `Block_Maximum_Size`: a
/// window of 0 allows no RLE block (`doc/decompressor_permissive.md`).
fn decode_rle_block(
    bytes: &[u8],
    repeat_count: usize,
    limits: &DecoderLimits,
    state: &FrameState<'_>,
    output: &mut impl BlockOutput,
) -> Result<usize, DecodeError> {
    check_block_size(repeat_count.max(1), state)?;
    let content = block_content(bytes, 1)?;
    let repeated_byte = content.first().copied().unwrap_or(0);
    state.make_room(limits, output, repeat_count)?;
    // `make_room` checked this size against the output limit.
    output.resize(output.len().saturating_add(repeat_count), repeated_byte);
    Ok(1)
}

/// A block's bytes (after its header) and its announced `Block_Size`.
#[derive(Debug, Clone, Copy)]
struct BlockInput<'input> {
    bytes: &'input [u8],
    block_size: usize,
}

fn decode_compressed_block(
    block: BlockInput<'_>,
    limits: &DecoderLimits,
    state: &mut FrameState<'_>,
    output: &mut impl BlockOutput,
) -> Result<usize, DecodeError> {
    let BlockInput { bytes, block_size } = block;
    check_block_size(block_size, state)?;
    if block_size == 0 {
        return Err(DecodeError::EmptyCompressedBlock);
    }
    let content = block_content(bytes, block_size)?;
    state.buffers.offer_spare_tree(content);
    let read = read_literals_into_kept_buffer(
        content,
        state.block_maximum_bytes,
        &mut state.buffers.tree,
        &mut state.buffers.literals,
    )?;
    let literals_bytes = read.used_bytes;
    let literals = BlockLiterals::locate(content, read, &mut state.buffers.literals);
    let sequences_section = content.get(literals_bytes..).unwrap_or_default();
    // A refused description leaves the tables to nobody.
    let tables_owner = state.buffers.tables_owner.take();
    let head = read_section_head(
        sequences_section,
        state.block_maximum_bytes,
        &mut state.buffers.tables,
    )?;
    if head.changes == TableChanges::NONE {
        state.buffers.tables_owner = tables_owner;
    }
    let has_folded_tables = fold_tables_for_block(&head, state);
    let sections = BlockSections { head, literals };
    #[cfg(test)]
    {
        state.buffers.paths.fast_tries += usize::from(has_folded_tables);
    }
    let outcome = if has_folded_tables {
        try_fast_path(sections, limits, state, output)
    } else {
        FastPathOutcome::NeedsExactPath
    };
    if outcome == FastPathOutcome::NeedsExactPath {
        #[cfg(test)]
        {
            state.buffers.paths.exact += 1;
        }
        decode_by_exact_path(sections, limits, state, output)?;
    }
    Ok(block_size)
}

/// A compressed block once its literals section and its sequences head are read.
#[derive(Debug, Clone, Copy)]
struct BlockSections<'content> {
    head: SectionHead<'content>,
    literals: BlockLiterals<'content>,
}

/// Bytes kept readable past a block's last literal, for the wide copies of the fast
/// path (the first literal copy, 64 bytes): they may read them, never copy them to the
/// output.
const LITERALS_SLACK_BYTES: usize = FIRST_LITERAL_COPY_BYTES;

/// So few raw literals are copied where they have their slack: the fast path stops at each sequence
/// whose literals lack it, all of them in a short message, and a stop takes longer than the copy.
const MOST_LITERALS_MOVED_FOR_THEIR_SLACK: usize = 4_096;

/// Copies `literals` to the start of the block buffer, followed by their slack.
fn copy_with_slack(literals: &[u8], buffer: &mut Vec<u8>) {
    let with_slack = literals.len() + LITERALS_SLACK_BYTES;
    if buffer.len() < with_slack {
        buffer.resize(with_slack, 0);
    }
    if let Some(place) = buffer.get_mut(..literals.len()) {
        place.copy_from_slice(literals);
    }
}

/// Where a block's literals are, with the bytes that follow them in the same buffer.
#[derive(Debug, Clone, Copy)]
enum BlockLiterals<'content> {
    /// A raw section, read in place: the block from its first literal on (the sequences
    /// section follows the literals). Its last literals may lack their slack, if it is a long one.
    InBlock {
        with_following_bytes: &'content [u8],
        count: usize,
    },
    /// Decoded into the start of the block buffer, followed by at least
    /// [`LITERALS_SLACK_BYTES`] readable bytes.
    InBuffer { count: usize },
}

impl<'content> BlockLiterals<'content> {
    /// Where the literals the section reader left are; pads a decoded buffer.
    fn locate(
        content: &'content [u8],
        read: ReadSection,
        buffer: &mut Vec<u8>,
    ) -> BlockLiterals<'content> {
        match read.place {
            LiteralsPlace::InBlock { start, count } => {
                let with_following_bytes = content.get(start..).unwrap_or_default();
                let lacks_slack = with_following_bytes.len() < count + LITERALS_SLACK_BYTES;
                if lacks_slack && count <= MOST_LITERALS_MOVED_FOR_THEIR_SLACK {
                    copy_with_slack(
                        with_following_bytes.get(..count).unwrap_or_default(),
                        buffer,
                    );
                    return BlockLiterals::InBuffer { count };
                }
                BlockLiterals::InBlock {
                    with_following_bytes,
                    count,
                }
            }
            LiteralsPlace::InBuffer => {
                // Only a buffer shorter than the literals and their slack grows: the bytes past
                // the literals may be an earlier block's, and wide copies read them without
                // copying them.
                let with_slack = read.literal_count + LITERALS_SLACK_BYTES;
                if buffer.len() < with_slack {
                    buffer.resize(with_slack, 0);
                }
                BlockLiterals::InBuffer {
                    count: read.literal_count,
                }
            }
        }
    }

    /// The literals followed by readable bytes, and how many literals there are.
    fn with_slack<'view>(self, buffer: &'view [u8]) -> (&'view [u8], usize)
    where
        'content: 'view,
    {
        match self {
            BlockLiterals::InBlock {
                with_following_bytes,
                count,
            } => (with_following_bytes, count),
            BlockLiterals::InBuffer { count } => (buffer, count),
        }
    }
}

/// Folds again the fast path's tables that the block replaced (all of them after a new
/// frame or a failed fold); false when the block has no sequence or a fold fails, and
/// the exact path decodes it.
fn fold_tables_for_block(head: &SectionHead<'_>, state: &mut FrameState<'_>) -> bool {
    if head.sequence_count == 0 {
        return false;
    }
    let changes = match state.buffers.folding {
        Folding::Stale => TableChanges::ALL,
        Folding::Current => head.changes,
    };
    if state
        .buffers
        .folded_tables
        .refold(&state.buffers.tables, changes)
        .is_err()
    {
        state.buffers.folding = Folding::Stale;
        return false;
    }
    state.buffers.folding = Folding::Current;
    true
}

/// The fast path of a block's sequences (`fused_sequences`): on any failed condition the
/// output is cut back to the block's start and the repeat offsets restored, so that the
/// exact path starts from the very state it would have started from.
///
/// Never inlined, as the compiler chose before the block output became generic: generic, it was
/// inlined into the frame's decoder with the exact path, which grew from 3 179 to 5 400
/// instructions and lost 2 to 3 % of cycles on Silesia level 1.
#[inline(never)]
fn try_fast_path(
    sections: BlockSections<'_>,
    limits: &DecoderLimits,
    state: &mut FrameState<'_>,
    output: &mut impl BlockOutput,
) -> FastPathOutcome {
    let BlockSections { head, literals } = sections;
    let room_bytes = state.fast_path_room(limits, output.as_slice());
    let limit_bytes = usize::try_from(limits.max_output_bytes()).unwrap_or(usize::MAX);
    // Within the limit: the room is at most what the limit leaves.
    grow_within_limit(output, output.len().saturating_add(room_bytes), limit_bytes);
    let block_start = output.len();
    let saved_offsets = state.repeat_offsets;
    let (literals_with_slack, literal_count) = literals.with_slack(&state.buffers.literals);
    let block = FastBlock {
        head,
        literals_with_slack,
        literal_count,
        room_bytes,
        older_segment: NoOlderSegment,
    };
    let (history, older_segment) = state.fast_path_reach(block_start, room_bytes);
    let decoding = &state.buffers.folded_tables;
    let repeat_offsets = &mut state.repeat_offsets;
    let is_just_before_the_output = history.frame_start == 0
        && !older_segment.is_empty()
        && output.history_before() == older_segment.len();
    // Two instances of the fast path: that of a frame alone, decoded at once, has no older segment at
    // all (`OlderBytes`). Nor has a frame whose dictionary lies just before its output.
    let outcome = if is_just_before_the_output {
        let mut outcome = FastPathOutcome::NeedsExactPath;
        output.with_history(|whole| {
            outcome = decode_and_execute(decoding, block, &history, repeat_offsets, whole);
        });
        outcome
    } else if older_segment.is_empty() {
        decode_and_execute(decoding, block, &history, repeat_offsets, output)
    } else {
        let block_with_older_segment = block.with_older_segment(older_segment);
        decode_and_execute(
            decoding,
            block_with_older_segment,
            &history,
            repeat_offsets,
            output,
        )
    };
    if outcome == FastPathOutcome::NeedsExactPath {
        output.truncate(block_start);
        state.repeat_offsets = saved_offsets;
    }
    outcome
}

/// The exact path: every sequence decoded, the block's size checked against the limits,
/// then the sequences executed; each refusal is the precise one. Never inlined, for the
/// reason given at [`try_fast_path`].
#[inline(never)]
fn decode_by_exact_path(
    sections: BlockSections<'_>,
    limits: &DecoderLimits,
    state: &mut FrameState<'_>,
    output: &mut impl BlockOutput,
) -> Result<(), DecodeError> {
    let BlockSections { head, literals } = sections;
    decode_bitstream(
        &head,
        &state.buffers.tables,
        &mut state.repeat_offsets,
        &mut state.buffers.sequences,
    )?;
    let (literals_with_slack, literal_count) = literals.with_slack(&state.buffers.literals);
    let exact_literals = literals_with_slack.get(..literal_count).unwrap_or_default();
    let block_output_bytes = regenerated_size(
        &state.buffers.sequences,
        exact_literals.len(),
        state.block_maximum_bytes,
    )?;
    state.make_room(limits, output, block_output_bytes)?;
    let reach = Reach {
        history: &state.history,
        older_segment: state.older_segment,
    };
    execute_sequences_into(output, exact_literals, &state.buffers.sequences, reach)?;
    Ok(())
}

fn check_content_size(
    content_size: Option<u64>,
    regenerated_bytes: usize,
) -> Result<(), DecodeError> {
    let regenerated_wide = u64::try_from(regenerated_bytes).unwrap_or(u64::MAX);
    check_regenerated_size(content_size, regenerated_wide)
}

/// Refuses a frame that did not regenerate its announced `Frame_Content_Size` (the
/// streaming reader counts a frame's bytes on 64 bits: it no longer holds them all).
pub(crate) fn check_regenerated_size(
    content_size: Option<u64>,
    regenerated_bytes: u64,
) -> Result<(), DecodeError> {
    let Some(announced_bytes) = content_size else {
        return Ok(());
    };
    if regenerated_bytes != announced_bytes {
        return Err(DecodeError::ContentSizeMismatch {
            announced_bytes,
            regenerated_bytes,
        });
    }
    Ok(())
}

/// The low 4 bytes of XXH64 (seed 0) of the frame's output, little-endian.
fn verify_checksum(field: &[u8], frame_output: &[u8]) -> Result<(), DecodeError> {
    verify_stored_checksum(field, content_checksum(frame_output))
}

/// Compares the `Content_Checksum` at the start of `field` to the one `computed` over the
/// frame's output (the streaming reader computes it piece by piece).
pub(crate) fn verify_stored_checksum(field: &[u8], computed: u32) -> Result<(), DecodeError> {
    let Some(checksum_bytes) = field.first_chunk::<CHECKSUM_BYTES>() else {
        return Err(DecodeError::Truncated {
            section: Section::Checksum,
            needed_bytes: CHECKSUM_BYTES,
            available_bytes: field.len(),
        });
    };
    let stored = u32::from_le_bytes(*checksum_bytes);
    if stored != computed {
        return Err(DecodeError::ChecksumMismatch { stored, computed });
    }
    Ok(())
}

/// `Content_Checksum` of a content: the low 32 bits of its XXH64 with seed 0.
#[must_use]
pub(crate) fn content_checksum(content: &[u8]) -> u32 {
    checksum_of_hash(xxh64(content, 0))
}

/// The `Content_Checksum` a frame stores for content whose XXH64 (seed 0) is `hash`: its
/// low 32 bits.
pub(crate) fn checksum_of_hash(hash: u64) -> u32 {
    let low_bits_mask = u64::from(u32::MAX);
    u32::try_from(hash & low_bits_mask).unwrap_or(0)
}

/// `Block_Maximum_Size` of a frame, as a byte count.
fn frame_block_maximum_bytes(header: &FrameHeader) -> usize {
    let block_maximum = block_maximum_size_bytes(header.window_size_bytes);
    usize::try_from(block_maximum).unwrap_or(usize::MAX)
}

/// The repeat offsets before the first block: the dictionary's, or the format's.
fn starting_repeat_offsets(dictionary: Option<&Dictionary>) -> [u32; 3] {
    dictionary.map_or(INITIAL_REPEAT_OFFSETS, Dictionary::repeat_offsets)
}

/// One frame decoded a block per call, for the streaming reader (`crate::stream`): what
/// [`decode_frame`] carries from one block to the next, kept between calls. Each block goes
/// through the one-shot path's own [`decode_block`]; only where the frame's output lives
/// differs: in a buffer the reader slides, which no longer holds the frame's first bytes once
/// they have left the window.
#[derive(Debug)]
pub(crate) struct FrameBlocks {
    window_size_bytes: u64,
    block_maximum_bytes: usize,
    repeat_offsets: [u32; 3],
}

/// What a streamed block is decoded under: the limits on the reader's buffer, the dictionary's
/// content while the frame may still reach it (before the reader's ring first wraps), the older
/// segment of the window that the ring keeps apart after it wraps, where the frame starts in
/// the buffer, and the content size announced from there (the announced size less the bytes
/// before it).
#[derive(Debug, Clone, Copy)]
pub(crate) struct StreamedBlock<'inputs> {
    pub(crate) limits: &'inputs DecoderLimits,
    pub(crate) dictionary: &'inputs [u8],
    pub(crate) older_segment: OlderSegment<'inputs>,
    pub(crate) frame_start: usize,
    pub(crate) content_size: Option<u64>,
}

impl FrameBlocks {
    /// A frame before its first block, started as [`decode_frame`] starts one once its
    /// window and announced size are accepted: the dictionary it names is the one given
    /// (refused otherwise), its tables and repeat offsets are the dictionary's. The tables are in
    /// `buffers`, which every block of the frame is to be given.
    ///
    /// # Errors
    ///
    /// [`DecodeError::DictionaryRequired`] or [`DecodeError::DictionaryMismatch`].
    pub(crate) fn start(
        header: &FrameHeader,
        dictionary: Option<&Dictionary>,
        buffers: &mut BlockBuffers,
    ) -> Result<FrameBlocks, DecodeError> {
        let frame_dictionary = select_dictionary(header.dictionary_id, dictionary)?;
        buffers.start_frame(frame_dictionary);
        Ok(FrameBlocks {
            window_size_bytes: header.window_size_bytes,
            block_maximum_bytes: frame_block_maximum_bytes(header),
            repeat_offsets: starting_repeat_offsets(frame_dictionary),
        })
    }

    /// The frame's `Block_Maximum_Size`.
    pub(crate) fn block_maximum_bytes(&self) -> usize {
        self.block_maximum_bytes
    }

    /// Decodes the block at the start of `bytes` (more bytes may follow) and appends its
    /// output; returns the bytes the block used and whether it ends the frame. A block cut
    /// short is refused by [`DecodeError::Truncated`] before anything is written, so the
    /// caller may call again with more bytes.
    ///
    /// # Errors
    ///
    /// Any [`DecodeError`] of a block, as in [`decompress`].
    pub(crate) fn decode_block(
        &mut self,
        bytes: &[u8],
        block: StreamedBlock<'_>,
        buffers: &mut BlockBuffers,
        output: &mut impl BlockOutput,
    ) -> Result<(usize, bool), DecodeError> {
        let mut state = FrameState {
            history: History {
                frame_start: block.frame_start,
                window_size_bytes: self.window_size_bytes,
                dictionary: block.dictionary,
            },
            older_segment: block.older_segment,
            block_maximum_bytes: self.block_maximum_bytes,
            content_size: block.content_size,
            repeat_offsets: self.repeat_offsets,
            buffers,
        };
        let result = decode_block(bytes, block.limits, &mut state, output);
        self.repeat_offsets = state.repeat_offsets;
        result
    }
}
