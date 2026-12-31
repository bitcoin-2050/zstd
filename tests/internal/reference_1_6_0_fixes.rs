// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The fixes of the reference's v1.6.0 (`facebook/zstd@5a241e6 CHANGELOG`, "v1.6.0 (Nov
//! 2026)"), each that maps to our API made a test of our streaming reader, writer and frame
//! information. Those of its threads and of its far matches have theirs beside the others of each
//! (`tests/threads.rs`, `tests/long_distance.rs`, `tests/older_version.rs`). The fixes without a counterpart
//! here (`refMultipleDDicts`, static contexts, the sequence APIs, legacy formats) have no test.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

use std::io::{self, Read, Write};

use super::support::inputs::SeededBytes;
use super::support::streams::{Pieces, read_through_stream};
use super::support::vectors::{read_vector, vectors_directory};
use bitcoin2050_zstd::error::{ExecutionError, Section};
use bitcoin2050_zstd::frame_info::FRAME_MAGIC_NUMBER;
use bitcoin2050_zstd::frame_info::{
    FrameHead, FrameInfoError, decompressed_size, frame_compressed_size, frame_head,
};
use bitcoin2050_zstd::parameters::{
    CompressionParameter, CompressionParameters, DecompressionParameters, compress_with_parameters,
};
use bitcoin2050_zstd::stream::{PledgeError, pledge_refusal_of, read, refusal_of, write};
use bitcoin2050_zstd::{
    ChecksumOption, CompressionLevel, ContentSizeOption, DecodeError, Dictionary, decompress,
};

/// A frame starts with its 4-byte magic number; a block with its 3-byte header (RFC
/// 8878, 3.1.1 and 3.1.1.2).
const MAGIC_NUMBER_BYTES: usize = 4;
const BLOCK_HEADER_BYTES: usize = 3;
/// `Block_Type` 1 is RLE, 3 reserved (RFC 8878, 3.1.1.2.2).
const RLE_BLOCK_TYPE: u32 = 1;
const RESERVED_BLOCK_TYPE: u32 = 3;
const ONE_MEBIBYTE: usize = 1 << 20;

fn level(value: i32) -> CompressionLevel {
    CompressionLevel::new(value).unwrap()
}

fn with_checksum(level_value: i32) -> CompressionParameters {
    let mut parameters = CompressionParameters::new(level(level_value));
    parameters
        .set(CompressionParameter::Checksum(ChecksumOption::Included))
        .unwrap();
    parameters
}

fn defaults() -> DecompressionParameters {
    DecompressionParameters::default()
}

fn mixed_content(seed: u64, byte_count: usize) -> Vec<u8> {
    let mut generator = SeededBytes::new(seed);
    let mut content = Vec::with_capacity(byte_count);
    while content.len() < byte_count {
        match generator.below(6) {
            0 => generator.fill(&mut content, 5_000),
            1 => content.resize(content.len() + 3_000, generator.next_byte()),
            _ => {
                for _ in 0..300 {
                    let word: &[u8] = match generator.below(4) {
                        0 => b"block ",
                        1 => b"frame ",
                        2 => b"window ",
                        _ => b"stream ",
                    };
                    content.extend_from_slice(word);
                }
            }
        }
    }
    content.truncate(byte_count);
    content
}

/// Each block of a single frame: where it starts, and its content's bytes.
fn block_starts(frame: &[u8]) -> Vec<BlockAt> {
    let zstandard_header = match frame_head(frame).unwrap() {
        FrameHead::Zstandard(header) => Some(header),
        FrameHead::Skippable { .. } => None,
    };
    let header = zstandard_header.unwrap();
    let mut position = MAGIC_NUMBER_BYTES + header.header_bytes;
    let mut starts = Vec::new();
    loop {
        let header_value =
            u32::from_le_bytes([frame[position], frame[position + 1], frame[position + 2], 0]);
        let block_type = (header_value >> 1) & 0b11;
        let size = usize::try_from(header_value >> 3).unwrap();
        let content_bytes = if block_type == RLE_BLOCK_TYPE {
            1
        } else {
            size
        };
        starts.push(BlockAt {
            start: position,
            content_bytes,
        });
        position += BLOCK_HEADER_BYTES + content_bytes;
        if header_value & 1 == 1 {
            return starts;
        }
    }
}

/// The stream's output and refusal, then a read after the refusal: it must give the
/// refusal again and no byte.
fn read_and_read_again(input: &[u8]) -> (Vec<u8>, Option<DecodeError>) {
    let mut decoder = read::Decoder::new(PiecesOf(input, 7_777));
    let mut output = Vec::new();
    let refusal = match decoder.read_to_end(&mut output) {
        Ok(_) => None,
        Err(error) => Some(*refusal_of(&error).unwrap()),
    };
    if let Some(refused) = refusal {
        let mut piece = [0_u8; 4_096];
        let again = decoder.read(&mut piece).unwrap_err();
        assert_eq!(refusal_of(&again), Some(&refused));
    }
    (output, refusal)
}

/// A source giving pieces of a fixed size.
struct PiecesOf<'bytes>(&'bytes [u8], usize);

impl Read for PiecesOf<'_> {
    fn read(&mut self, destination: &mut [u8]) -> io::Result<usize> {
        let count = self.0.len().min(destination.len()).min(self.1);
        destination[..count].copy_from_slice(&self.0[..count]);
        self.0 = &self.0[count..];
        Ok(count)
    }
}

/// Fix #5023, CVE-2026-124851: "streaming decompression of malformed data could expose
/// uninitialized memory". A frame corrupted at a block (its type made reserved, its size
/// past the maximum, its content cut) gives through the stream exactly the blocks before
/// the corruption, then the one-shot refusal: never a byte of the refused block, of the
/// buffer's zero-filled room, or of an earlier frame; a read after the refusal gives the
/// refusal again and no byte.
#[test]
fn breaking_malformed_streams_never_give_a_byte_that_was_not_decoded() {
    let content = mixed_content(1, 3 * ONE_MEBIBYTE / 2);
    let frame = compress_with_parameters(&content, &with_checksum(3));
    let starts = block_starts(&frame);
    assert!(starts.len() > 10, "{} blocks", starts.len());
    for block in starts {
        let start = block.start;
        let pieces = Pieces {
            source_bytes: 7_777,
            call_bytes: 7_777,
        };
        let before = read_through_stream(&frame[..start], pieces, &defaults(), None);
        assert!(content.starts_with(&before.output));
        let mut reserved = frame.clone();
        reserved[start] |= u8::try_from(RESERVED_BLOCK_TYPE << 1).unwrap();
        let mut oversized = frame.clone();
        oversized[start + 2] = 0xFF;
        let cut = frame[..=start + BLOCK_HEADER_BYTES].to_vec();
        for malformed in [reserved, oversized, cut] {
            let one_shot = decompress(&malformed, &defaults().limits(), None).unwrap_err();
            let (output, refusal) = read_and_read_again(&malformed);
            assert_eq!(refusal, Some(one_shot), "block at {start}");
            assert!(
                output == before.output,
                "block at {start}: bytes not decoded given"
            );
        }
        check_flips_inside_the_block(&frame, block, &before.output);
    }
}

/// A block of a frame: where its header starts, and its content's bytes.
#[derive(Debug, Clone, Copy)]
struct BlockAt {
    start: usize,
    content_bytes: usize,
}

/// Bytes flipped inside a block's content: the stream gives the blocks before it, then
/// either a refusal raised inside the block, with none of the block's bytes (part of it
/// may have been written before the refusal: never given), or the block as decoded.
fn check_flips_inside_the_block(frame: &[u8], block: BlockAt, before: &[u8]) {
    for flip_offset in [4, 9, 31, 200, 1_000] {
        // Two bytes flipped, both inside the block's content.
        if flip_offset + 2 > block.content_bytes {
            continue;
        }
        let position = block.start + BLOCK_HEADER_BYTES + flip_offset;
        let mut flipped = frame.to_vec();
        flipped[position] ^= 0x5A;
        flipped[position + 1] ^= 0xC3;
        let one_shot = decompress(&flipped, &defaults().limits(), None);
        let (output, refusal) = read_and_read_again(&flipped);
        assert_eq!(refusal, one_shot.err(), "flip at {position}");
        assert!(output.starts_with(before), "flip at {position}");
        let is_refused_inside_the_block = matches!(
            refusal,
            Some(
                DecodeError::Execution(_)
                    | DecodeError::Sequences(_)
                    | DecodeError::Literals(_)
                    | DecodeError::BlockTooLarge { .. }
            )
        );
        if is_refused_inside_the_block {
            assert!(
                output == before,
                "flip at {position}: bytes of a refused block given"
            );
        }
    }
}

/// Fix #4848 (a prefix used after a reset following a malformed frame header): a reader
/// holding a dictionary that refuses a malformed header refuses again and gives nothing,
/// and the dictionary, only borrowed, still decodes its frames in a new reader.
#[test]
fn breaking_a_reader_with_a_dictionary_refuses_a_bad_header_and_leaves_the_dictionary_whole() {
    let dictionary = Dictionary::parse(&read_vector("records.dict")).unwrap();
    let mut malformed = read_vector("records-40k.l3-dict.zst");
    let reserved_bit = 1 << 3;
    malformed[MAGIC_NUMBER_BYTES] |= reserved_bit;
    let mut refusing = read::Decoder::with_dictionary(malformed.as_slice(), &dictionary);
    let mut output = Vec::new();
    for _ in 0..2 {
        let refused = refusing.read_to_end(&mut output).unwrap_err();
        assert_eq!(refusal_of(&refused), Some(&DecodeError::ReservedBitSet));
    }
    assert_eq!(output, Vec::<u8>::new());
    let valid = read_vector("records-40k.l3-dict.zst");
    let mut decoding = read::Decoder::with_dictionary(valid.as_slice(), &dictionary);
    let mut decoded = Vec::new();
    decoding.read_to_end(&mut decoded).unwrap();
    let limits = defaults().limits();
    assert_eq!(
        decoded,
        decompress(&valid, &limits, Some(&dictionary)).unwrap()
    );
}

/// Fix #4991 ("rejects matches into formatted dictionary headers"): a dictionary of the
/// same identifier whose content is cut to its last bytes leaves the frame's matches
/// reaching past its content, where the header lies; the stream refuses each such offset
/// as the one-shot path, and never reads a byte of the header.
#[test]
fn breaking_offsets_past_a_dictionarys_content_are_refused_never_read_from_its_header() {
    let dictionary_bytes = std::fs::read(vectors_directory().join("records.dict")).unwrap();
    let whole = Dictionary::parse(&dictionary_bytes).unwrap();
    let header_bytes = dictionary_bytes.len() - whole.content().len();
    let largest_repeat = usize::try_from(*whole.repeat_offsets().iter().max().unwrap()).unwrap();
    let kept_content_bytes = largest_repeat.max(64);
    let mut trimmed_bytes = dictionary_bytes[..header_bytes].to_vec();
    trimmed_bytes
        .extend_from_slice(&dictionary_bytes[dictionary_bytes.len() - kept_content_bytes..]);
    let trimmed = Dictionary::parse(&trimmed_bytes).unwrap();
    assert_eq!(trimmed.identifier(), whole.identifier());
    let frame = read_vector("records-40k.l3-dict.zst");
    let one_shot = decompress(&frame, &defaults().limits(), Some(&trimmed)).unwrap_err();
    assert!(
        matches!(
            one_shot,
            DecodeError::Execution(ExecutionError::OffsetBeyondHistory { .. })
        ),
        "{one_shot:?}"
    );
    let pieces = Pieces {
        source_bytes: 1_000,
        call_bytes: 333,
    };
    let streamed = read_through_stream(&frame, pieces, &defaults(), Some(&trimmed));
    assert_eq!(streamed.refusal, Some(one_shot));
    let original = decompress(&frame, &defaults().limits(), Some(&whole)).unwrap();
    assert!(original.starts_with(&streamed.output));
}

/// Fix #4943 (`stableInBuffer` after an abandoned frame or a changed input buffer): a
/// write refused for passing the promised size takes nothing, and the frame finished
/// with the right bytes is the one-shot frame of exactly those bytes.
#[test]
fn neutral_a_refused_write_leaves_the_frame_as_if_it_never_happened() {
    let content = mixed_content(2, 10_000);
    let parameters = with_checksum(3);
    let mut encoder = write::Encoder::with_parameters(Vec::new(), &parameters);
    encoder.set_pledged_source_size(Some(10_000)).unwrap();
    encoder.write_all(&content[..6_000]).unwrap();
    let refused = encoder.write(&mixed_content(9, 5_000)).unwrap_err();
    assert_eq!(
        pledge_refusal_of(&refused),
        Some(&PledgeError::Exceeded {
            pledged_bytes: 10_000,
            given_bytes: 11_000,
        })
    );
    encoder.write_all(&content[6_000..]).unwrap();
    let frame = encoder.finish().unwrap();
    assert!(frame == compress_with_parameters(&content, &parameters));
}

/// Fix #4931 (a wrong promised size accepted): the promise is checked across flushes and
/// across the slides of a frame longer than the buffer.
#[test]
fn breaking_a_wrong_promise_is_refused_across_flushes_and_slides() {
    let content = mixed_content(3, 3 * ONE_MEBIBYTE);
    let promised_bytes = u64::try_from(content.len()).unwrap() + 1;
    let mut encoder = write::Encoder::with_parameters(Vec::new(), &with_checksum(1));
    encoder
        .set_pledged_source_size(Some(promised_bytes))
        .unwrap();
    for piece in content.chunks(300_001) {
        encoder.write_all(piece).unwrap();
        encoder.flush().unwrap();
    }
    let refused = encoder.finish().unwrap_err();
    assert_eq!(
        pledge_refusal_of(&refused),
        Some(&PledgeError::NotReached {
            pledged_bytes: promised_bytes,
            given_bytes: promised_bytes - 1,
        })
    );
}

/// Fix #4915 (repeat codes pointing into discarded content): content whose period is a
/// few bytes under the window keeps its repeat offsets near the window's edge across
/// every slide; the stream's frame is the one-shot frame and decodes to the content.
#[test]
fn inverse_repeat_offsets_at_the_windows_edge_survive_every_slide() {
    let window_bytes = 1 << 19;
    let period = mixed_content(4, window_bytes - 5);
    let mut content = Vec::new();
    while content.len() < 4 * ONE_MEBIBYTE {
        content.extend_from_slice(&period);
    }
    let parameters = with_checksum(1);
    let mut encoder = write::Encoder::with_parameters(Vec::new(), &parameters);
    for piece in content.chunks(65_536) {
        encoder.write_all(piece).unwrap();
    }
    let streamed = encoder.finish().unwrap();
    let mut omitted = parameters;
    omitted
        .set(CompressionParameter::ContentSize(
            ContentSizeOption::Omitted,
        ))
        .unwrap();
    assert!(streamed == compress_with_parameters(&content, &omitted));
    assert!(decompress(&streamed, &defaults().limits(), None).unwrap() == content);
    assert!(streamed.len() < content.len() / 4);
}

/// Fix #4981 (`targetCBlockSize` into a destination smaller than the bound): the frame
/// written into a destination that takes one byte per call is the same frame.
#[test]
fn passing_a_destination_taking_one_byte_per_write_gets_the_same_frame() {
    let content = mixed_content(5, 400_000);
    let parameters = with_checksum(3);
    let mut encoder = write::Encoder::with_parameters(Trickle(Vec::new()), &parameters);
    for piece in content.chunks(50_000) {
        encoder.write_all(piece).unwrap();
    }
    let Trickle(frame) = encoder.finish().unwrap();
    assert!(frame == compress_with_parameters(&content, &parameters));
}

/// A destination that takes one byte per call.
struct Trickle(Vec<u8>);

impl Write for Trickle {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        let Some(&first) = data.first() else {
            return Ok(0);
        };
        self.0.push(first);
        Ok(1)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Fix #4976 (dictionary identifiers above 4294967176 refused): an identifier of
/// `u32::MAX` is read whole from a frame header, and asked for whole by the reader.
#[test]
fn derived_dictionary_identifiers_up_to_u32_max_are_read_whole() {
    let mut frame = FRAME_MAGIC_NUMBER.to_le_bytes().to_vec();
    let four_byte_identifier_descriptor = 0b11;
    let one_kib_window = 0;
    frame.extend([four_byte_identifier_descriptor, one_kib_window]);
    frame.extend(u32::MAX.to_le_bytes());
    let last_empty_raw_block = [0b001, 0, 0];
    frame.extend(last_empty_raw_block);
    let FrameHead::Zstandard(header) = frame_head(&frame).unwrap() else {
        panic!("a Zstandard frame");
    };
    assert_eq!(header.dictionary_id, Some(u32::MAX));
    let pieces = Pieces {
        source_bytes: 2,
        call_bytes: 64,
    };
    let read = read_through_stream(&frame, pieces, &defaults(), None);
    assert_eq!(
        read.refusal,
        Some(DecodeError::DictionaryRequired {
            dictionary_id: u32::MAX
        })
    );
}

/// Fix #4833 of the program (`zstd -l` looping on a large skippable frame): the frame
/// information of a skippable frame announcing nearly 4 GiB stops at its truncation,
/// without reading or reserving its size.
#[test]
fn breaking_frame_information_on_a_huge_skippable_frame_stops_at_its_truncation() {
    let mut frame = 0x184D_2A5F_u32.to_le_bytes().to_vec();
    frame.extend((u32::MAX - 1).to_le_bytes());
    frame.extend_from_slice(b"short");
    let truncation = DecodeError::Truncated {
        section: Section::SkippableFrame,
        needed_bytes: 4 + usize::try_from(u32::MAX - 1).unwrap(),
        available_bytes: 4 + 5,
    };
    assert_eq!(frame_compressed_size(&frame), Err(truncation));
    assert_eq!(
        decompressed_size(&frame),
        Err(FrameInfoError::Frame(truncation))
    );
}

/// Fix #5023 again, on the path where a block is refused while its sequences are being
/// executed (an offset past the window, found after earlier sequences of the same block
/// were written): the stream gives exactly the blocks before the refusing one, found by
/// reading the frame cut at each block, and none of that block's written bytes.
#[test]
fn breaking_a_refusal_raised_while_a_block_executes_gives_none_of_its_bytes() {
    let mut generator = SeededBytes::new(6);
    let mut repeated = Vec::new();
    generator.fill(&mut repeated, 64 * 1024);
    let mut content = mixed_content(7, ONE_MEBIBYTE);
    content.extend_from_slice(&repeated);
    content.extend(mixed_content(8, 200_000));
    content.extend_from_slice(&repeated);
    let mut frame = compress_with_parameters(&content, &with_checksum(1));
    let window_of_128_kib = 7 << 3;
    frame[MAGIC_NUMBER_BYTES + 1] = window_of_128_kib;
    let refusal = decompress(&frame, &defaults().limits(), None).unwrap_err();
    assert!(
        matches!(
            refusal,
            DecodeError::Execution(ExecutionError::OffsetBeyondWindow { .. })
        ),
        "{refusal:?}"
    );
    let pieces = Pieces {
        source_bytes: 65_536,
        call_bytes: 65_536,
    };
    let mut decoded_before_refusing_block = Vec::new();
    for block in block_starts(&frame) {
        let through_block_end = block.start + BLOCK_HEADER_BYTES + block.content_bytes;
        let cut = read_through_stream(&frame[..through_block_end], pieces, &defaults(), None);
        if cut.refusal == Some(refusal) {
            break;
        }
        decoded_before_refusing_block = cut.output;
    }
    let (output, streamed_refusal) = read_and_read_again(&frame);
    assert_eq!(streamed_refusal, Some(refusal));
    assert!(output == decoded_before_refusing_block);
    assert!(content.starts_with(&output));
}

/// A frame refused at its end, after its last block is decoded (it announced more than it
/// regenerates): the reader refuses, and a read after the refusal gives the refusal again,
/// never the last block's pending bytes.
#[test]
fn breaking_a_frame_refused_at_its_end_gives_no_byte_after_the_refusal() {
    let content = mixed_content(9, 300_000);
    let frame = compress_with_parameters(&content, &with_checksum(3));
    let FrameHead::Zstandard(header) = frame_head(&frame).unwrap() else {
        panic!("a Zstandard frame");
    };
    let size_field = MAGIC_NUMBER_BYTES + header.header_bytes - 4;
    let mut announcing_more = frame.clone();
    let announced = u32::try_from(content.len()).unwrap() + 1;
    announcing_more[size_field..size_field + 4].copy_from_slice(&announced.to_le_bytes());
    let one_shot = decompress(&announcing_more, &defaults().limits(), None).unwrap_err();
    assert!(
        matches!(one_shot, DecodeError::ContentSizeMismatch { .. }),
        "{one_shot:?}"
    );
    let (output, refusal) = read_and_read_again(&announcing_more);
    assert_eq!(refusal, Some(one_shot));
    assert!(content.starts_with(&output));
    assert!(output.len() < content.len());
}
