// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The streaming decoders, [`read::Decoder`] and `write::Decoder`: exactly the one-shot path
//! cut in pieces, every refusal included, in a memory bounded by the window and not by the
//! input or the output.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

mod support;

use std::io::{self, Read, Write};

use bitcoin2050_zstd::dictionary::{DictionarySet, decompress_with_set};
use bitcoin2050_zstd::error::{ExecutionError, LimitExceeded, Section};
use bitcoin2050_zstd::frame_info::FRAME_MAGIC_NUMBER;
use bitcoin2050_zstd::parameters::{
    DecompressionParameter, DecompressionParameters, LARGEST_WINDOW_LOG_MAX, ParameterError,
    SMALLEST_WINDOW_LOG,
};
use bitcoin2050_zstd::stream::{copy_decode, decode_all, read, refusal_of, write};
use bitcoin2050_zstd::{
    ChecksumOption, CompressionLevel, CompressionParameter, CompressionParameters, DecodeError,
    DecoderLimits, Dictionary, EncoderDictionary, EncoderOptions, compress,
    compress_with_dictionary, decompress,
};
use support::inputs::SeededBytes;
use support::streams::{
    EVERY_CUT, LyingSource, Pieces, assert_stream_equals_one_shot, read_through_buffered_stream,
    read_through_stream,
};
use support::vectors::{load_dictionary, manifest, read_vector};

/// A frame starts with its 4-byte magic number (RFC 8878, 3.1.1).
const MAGIC_NUMBER_BYTES: usize = 4;
/// `Single_Segment_Flag` of the frame header descriptor (RFC 8878, 3.1.1.1.1).
const SINGLE_SEGMENT_FLAG: u8 = 1 << 5;
/// `Frame_Content_Size` takes 0, 2, 4 or 8 bytes for flags 0 to 3 outside a single
/// segment (RFC 8878, 3.1.1.1.4).
const CONTENT_SIZE_BYTES_BY_FLAG: [usize; 4] = [0, 2, 4, 8];
/// The window of our levels 1 and 2 (`encode.rs`, `window_log`).
const LEVEL_ONE_WINDOW_BYTES: usize = 1 << 19;
/// The largest block (RFC 8878, 3.1.1.2).
const LARGEST_BLOCK_BYTES: usize = 128 * 1024;
/// The largest window that a reader accepts by default, 2^27 bytes: exponent 17, mantissa 0.
const WINDOW_DESCRIPTOR_OF_128_MIB: u8 = 17 << 3;
/// `Frame_Content_Size` on eight bytes, outside a single segment (RFC 8878, 3.1.1.1.1).
const EIGHT_BYTE_CONTENT_SIZE_FLAG: u8 = 3 << 6;
/// A window of 2^17 bytes: exponent 7, mantissa 0 (RFC 8878, 3.1.1.1.2).
const WINDOW_DESCRIPTOR_OF_128_KIB: u8 = 7 << 3;
const ONE_MEBIBYTE: usize = 1 << 20;

fn options(level: u8) -> EncoderOptions {
    EncoderOptions::new(CompressionLevel::new(i32::from(level)).unwrap())
        .with_checksum(ChecksumOption::Included)
}

fn seeded_text(seed: u64, byte_count: usize) -> Vec<u8> {
    let words: [&[u8]; 8] = [
        b"block ", b"chain ", b"zstd ", b"frame ", b"window ", b"match ", b"stream ", b"slide ",
    ];
    let mut generator = SeededBytes::new(seed);
    let mut text = Vec::with_capacity(byte_count);
    while text.len() < byte_count {
        text.extend_from_slice(words[generator.below_usize(words.len())]);
    }
    text.truncate(byte_count);
    text
}

fn seeded_random(seed: u64, byte_count: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(byte_count);
    SeededBytes::new(seed).fill(&mut bytes, byte_count);
    bytes
}

/// A skippable frame (RFC 8878, 3.1.2) with `user_data`.
fn skippable_frame(user_data: &[u8]) -> Vec<u8> {
    let mut frame = 0x184D_2A53_u32.to_le_bytes().to_vec();
    frame.extend(u32::try_from(user_data.len()).unwrap().to_le_bytes());
    frame.extend_from_slice(user_data);
    frame
}

/// Where the content size field of a frame without dictionary identifier starts, and its
/// length (outside a single segment: after the descriptor and the window byte).
fn content_size_field(frame: &[u8]) -> (usize, usize) {
    let descriptor = frame[MAGIC_NUMBER_BYTES];
    assert_eq!(
        descriptor & SINGLE_SEGMENT_FLAG,
        0,
        "a frame with a window byte"
    );
    assert_eq!(
        descriptor & 0b11,
        0,
        "a frame without dictionary identifier"
    );
    let field_bytes = CONTENT_SIZE_BYTES_BY_FLAG[usize::from(descriptor >> 6)];
    (MAGIC_NUMBER_BYTES + 2, field_bytes)
}

/// The frame with its content size removed: what `zstd` writes from a pipe.
fn without_content_size(frame: &[u8]) -> Vec<u8> {
    let (field_start, field_bytes) = content_size_field(frame);
    let mut patched = frame[..field_start].to_vec();
    patched[MAGIC_NUMBER_BYTES] &= 0b0011_1111;
    patched.extend_from_slice(&frame[field_start + field_bytes..]);
    patched
}

/// The frame announcing `content_size` instead of its own (a 4-byte field).
fn with_announced_size(frame: &[u8], content_size: u32) -> Vec<u8> {
    let (field_start, field_bytes) = content_size_field(frame);
    assert_eq!(field_bytes, 4);
    let mut patched = frame.to_vec();
    patched[field_start..field_start + 4].copy_from_slice(&content_size.to_le_bytes());
    patched
}

/// A frame of `byte_count` text bytes at level 1, longer than its window of 2^19 bytes.
fn long_level_one_frame(byte_count: usize) -> (Vec<u8>, Vec<u8>) {
    let content = seeded_text(21, byte_count);
    let frame = compress(&content, &options(1));
    (content, frame)
}

fn defaults() -> DecompressionParameters {
    DecompressionParameters::default()
}

fn with_output_limit(limit_bytes: u64) -> DecompressionParameters {
    let mut parameters = DecompressionParameters::default();
    parameters
        .set(DecompressionParameter::MaxOutputBytes(Some(limit_bytes)))
        .unwrap();
    parameters
}

#[test]
fn passing_every_reference_vector_reads_through_the_stream_at_every_cut() {
    for entry in manifest() {
        let dictionary = entry.dictionary.as_deref().map(load_dictionary);
        let frame = read_vector(&entry.vector);
        assert_stream_equals_one_shot(&frame, &defaults(), dictionary.as_ref(), &entry.vector);
        let pieces = Pieces {
            source_bytes: 3,
            call_bytes: 5,
        };
        let read = read_through_stream(&frame, pieces, &defaults(), dictionary.as_ref());
        assert!(read.output == entry.original, "{}", entry.vector);
    }
}

#[test]
fn passing_a_stream_of_many_frames_and_skippable_frames_reads_as_one_output() {
    let mut frames = Vec::new();
    let mut expected = Vec::new();
    for (index, level) in [1_u8, 3, 9, 19].into_iter().enumerate() {
        let content = seeded_text(u64::from(level), 200_000 + 70_001 * index);
        frames.extend(compress(&content, &options(level)));
        frames.extend(skippable_frame(&seeded_random(5, 1_000 * index)));
        expected.extend(content);
    }
    frames.extend(read_vector("concatenated.zst"));
    frames.extend(read_vector("skippable.zst"));
    let tail = decompress(&read_vector("concatenated.zst"), &defaults().limits(), None).unwrap();
    expected.extend(tail);
    expected.extend(decompress(&read_vector("skippable.zst"), &defaults().limits(), None).unwrap());
    assert_stream_equals_one_shot(&frames, &defaults(), None, "many frames");
    assert!(decode_all(frames.as_slice()).unwrap() == expected);
}

/// A frame of raw blocks of `block_sizes` bytes with its checksum, written by hand from
/// the format (RFC 8878, 3.1.1): descriptor with `Content_Checksum_Flag` and no content
/// size, a 1 KiB window, then the blocks.
fn frame_of_raw_blocks(block_sizes: &[usize]) -> (Vec<u8>, Vec<u8>) {
    const CHECKSUM_FLAG: u8 = 1 << 2;
    const ONE_KIB_WINDOW_DESCRIPTOR: u8 = 0;
    let content = seeded_text(61, block_sizes.iter().sum());
    let mut frame = FRAME_MAGIC_NUMBER.to_le_bytes().to_vec();
    frame.extend([CHECKSUM_FLAG, ONE_KIB_WINDOW_DESCRIPTOR]);
    let mut position = 0;
    for (index, size) in block_sizes.iter().enumerate() {
        let is_last = u32::from(index + 1 == block_sizes.len());
        let header = (u32::try_from(*size).unwrap() << 3) | is_last;
        frame.extend(&header.to_le_bytes()[..3]);
        frame.extend_from_slice(&content[position..position + size]);
        position += size;
    }
    // The checksum ends the frame the encoder writes for the same content.
    let options = EncoderOptions::default().with_checksum(ChecksumOption::Included);
    let written = compress(&content, &options);
    frame.extend_from_slice(&written[written.len() - 4..]);
    (content, frame)
}

/// Blocks shorter than a stripe of the checksum's hash (32 bytes) leave part of a stripe
/// waiting from one block to the next: found by the hasher's own tests, a piece too short
/// to complete the waiting stripe once emptied it.
#[test]
fn passing_tiny_raw_blocks_with_their_checksum_read_through_the_stream() {
    let (content, frame) = frame_of_raw_blocks(&[5, 20, 3, 40, 1, 31, 33, 0, 64, 2]);
    assert!(decompress(&frame, &defaults().limits(), None).unwrap() == content);
    assert_stream_equals_one_shot(&frame, &defaults(), None, "tiny raw blocks");
}

#[test]
fn passing_copy_decode_writes_the_one_shot_output() {
    let (content, frame) = long_level_one_frame(3 * ONE_MEBIBYTE / 2);
    let mut copied = Vec::new();
    copy_decode(frame.as_slice(), &mut copied).unwrap();
    assert!(copied == content);
}

#[test]
fn breaking_a_frame_cut_anywhere_gives_the_one_shot_refusal_after_its_whole_blocks() {
    let records_dictionary = load_dictionary("records.dict");
    let cases = [
        ("text-1k.l3.zst", None),
        ("skippable.zst", None),
        ("concatenated.zst", None),
        ("text-150k.l19.zst", None),
        ("records-40k.l3-dict.zst", Some(&records_dictionary)),
    ];
    for (vector, dictionary) in cases {
        let frame = read_vector(vector);
        let step = (frame.len() / 300).max(1);
        for cut_bytes in (0..frame.len()).step_by(step) {
            let label = format!("{vector} cut at {cut_bytes}");
            assert_stream_equals_one_shot(&frame[..cut_bytes], &defaults(), dictionary, &label);
        }
    }
}

#[test]
fn breaking_a_frame_cut_short_gives_its_decoded_blocks_then_its_truncation() {
    let (content, frame) = long_level_one_frame(400_000);
    let cut = &frame[..frame.len() / 2];
    let pieces = Pieces {
        source_bytes: 1_000,
        call_bytes: 4_096,
    };
    let read = read_through_stream(cut, pieces, &defaults(), None);
    assert!(
        matches!(
            read.refusal,
            Some(DecodeError::Truncated {
                section: Section::BlockContent,
                ..
            })
        ),
        "{:?}",
        read.refusal
    );
    assert!(read.output.len() >= LARGEST_BLOCK_BYTES);
    assert!(content.starts_with(&read.output));
}

/// The output limit is refused at the block that passes it, long after the window has
/// slid: the refusal counts the whole stream's bytes, as `decompress` does.
#[test]
fn breaking_a_late_output_limit_is_refused_with_the_whole_streams_counts() {
    let (_, frame) = long_level_one_frame(3 * ONE_MEBIBYTE);
    let piped = without_content_size(&frame);
    let mut frames = compress(&seeded_text(2, 300_000), &options(3));
    frames.extend(piped);
    let parameters = with_output_limit(2_500_000);
    let refusal = decompress(&frames, &parameters.limits(), None).unwrap_err();
    assert!(
        matches!(
            refusal,
            DecodeError::Limit(LimitExceeded::Output {
                limit_bytes: 2_500_000,
                ..
            })
        ),
        "{refusal:?}"
    );
    assert_stream_equals_one_shot(&frames, &parameters, None, "late output limit");
}

#[test]
fn breaking_a_late_content_size_mismatch_is_refused_with_the_frames_counts() {
    let (content, frame) = long_level_one_frame(3 * ONE_MEBIBYTE);
    let content_bytes = u32::try_from(content.len()).unwrap();
    for announced_bytes in [content_bytes - 100_000, content_bytes + 1] {
        let patched = with_announced_size(&frame, announced_bytes);
        let refusal = decompress(&patched, &defaults().limits(), None).unwrap_err();
        assert!(
            matches!(refusal, DecodeError::ContentSizeMismatch { announced_bytes: announced, .. } if announced == u64::from(announced_bytes)),
            "{refusal:?}"
        );
        assert_stream_equals_one_shot(&patched, &defaults(), None, "content size");
    }
}

/// A frame whose window byte is narrowed below its matches' offsets: `decompress` refuses
/// the first offset past the window; the reader, which no longer holds the bytes the
/// offset reaches, refuses the same offset with the same refusal.
#[test]
fn breaking_an_offset_past_a_narrowed_window_is_refused_after_the_window_slid() {
    let repeated = seeded_random(31, 64 * 1024);
    let mut content = seeded_text(32, ONE_MEBIBYTE);
    content.extend_from_slice(&repeated);
    content.extend(seeded_text(33, 200_000));
    content.extend_from_slice(&repeated);
    let mut frame = compress(&content, &options(1));
    frame[MAGIC_NUMBER_BYTES + 1] = WINDOW_DESCRIPTOR_OF_128_KIB;
    let refusal = decompress(&frame, &defaults().limits(), None).unwrap_err();
    assert!(
        matches!(
            refusal,
            DecodeError::Execution(ExecutionError::OffsetBeyondWindow {
                window_size_bytes: 131_072,
                ..
            })
        ),
        "{refusal:?}"
    );
    assert_stream_equals_one_shot(&frame, &defaults(), None, "narrowed window");
}

/// The same after a dictionary, which is out of reach by then: the refusal says no other number for it.
#[test]
fn breaking_an_offset_past_a_narrowed_window_is_refused_alike_after_a_dictionary() {
    let dictionary_bytes = seeded_text(34, 50_000);
    let repeated = seeded_random(31, 64 * 1024);
    let mut content = seeded_text(32, ONE_MEBIBYTE);
    content.extend_from_slice(&repeated);
    content.extend(seeded_text(33, 200_000));
    content.extend_from_slice(&repeated);
    let prepared = EncoderDictionary::parse(&dictionary_bytes).unwrap();
    let mut frame = compress_with_dictionary(&content, &options(1), &prepared);
    frame[MAGIC_NUMBER_BYTES + 1] = WINDOW_DESCRIPTOR_OF_128_KIB;
    let dictionary = Dictionary::parse(&dictionary_bytes).unwrap();
    let refusal = decompress(&frame, &defaults().limits(), Some(&dictionary)).unwrap_err();
    assert!(matches!(refusal, DecodeError::Execution(_)), "{refusal:?}");
    let label = "narrowed window after a dictionary";
    assert_stream_equals_one_shot(&frame, &defaults(), Some(&dictionary), label);
}

#[test]
fn breaking_an_empty_source_is_refused_as_holding_no_frame() {
    assert_stream_equals_one_shot(&[], &defaults(), None, "empty");
    let refused = decode_all(&[][..]).unwrap_err();
    assert_eq!(refusal_of(&refused), Some(&DecodeError::NoFrame));
    assert_eq!(refused.kind(), io::ErrorKind::InvalidData);
}

#[test]
fn breaking_a_window_above_the_window_log_max_is_refused_before_any_byte() {
    let (_, frame) = long_level_one_frame(ONE_MEBIBYTE);
    let mut parameters = DecompressionParameters::default();
    parameters
        .set(DecompressionParameter::WindowLogMax(18))
        .unwrap();
    let read = read_through_stream(&frame, EVERY_CUT[2], &parameters, None);
    assert_eq!(
        read.refusal,
        Some(DecodeError::Limit(LimitExceeded::Window {
            window_size_bytes: 1 << 19,
            limit_bytes: 1 << 18,
        }))
    );
    assert_eq!(read.output, Vec::<u8>::new());
    for window_log in [SMALLEST_WINDOW_LOG - 1, LARGEST_WINDOW_LOG_MAX + 1] {
        let refused = parameters.set(DecompressionParameter::WindowLogMax(window_log));
        assert_eq!(
            refused,
            Err(ParameterError::WindowLogOutOfRange {
                window_log,
                smallest: SMALLEST_WINDOW_LOG,
                largest: LARGEST_WINDOW_LOG_MAX,
            })
        );
    }
    assert_eq!(parameters.max_window_bytes(), 1 << 18);
}

/// Found by fuzzing: a skippable frame announcing 13.6 MB made the reader reserve that much
/// input. Skipped data is asked for a chunk at a time: the buffers stay small, and the frame
/// cut short is refused with the one-shot truncation.
#[test]
fn breaking_a_skippable_frame_announcing_gigabytes_allocates_nothing_of_its_size() {
    let mut frames = 0x184D_2A50_u32.to_le_bytes().to_vec();
    frames.extend((u32::MAX - 1).to_le_bytes());
    frames.extend_from_slice(b"hello");
    for pieces in EVERY_CUT {
        let read = read_through_stream(&frames, pieces, &defaults(), None);
        assert_eq!(
            read.refusal,
            Some(DecodeError::Truncated {
                section: Section::SkippableFrame,
                needed_bytes: 4 + usize::try_from(u32::MAX - 1).unwrap(),
                available_bytes: 4 + 5,
            }),
            "{pieces:?}"
        );
        assert!(
            read.largest_buffer_bytes <= 4 * LARGEST_BLOCK_BYTES,
            "{pieces:?}: {}",
            read.largest_buffer_bytes
        );
    }
    assert_stream_equals_one_shot(&frames, &defaults(), None, "skippable announcing 4 GiB");
}

/// A window of 128 MiB and a content of a pebibyte, announced for one byte: what is held follows
/// the bytes received.
#[test]
fn breaking_a_huge_window_and_content_announced_for_one_byte_take_a_few_blocks() {
    let mut frame = FRAME_MAGIC_NUMBER.to_le_bytes().to_vec();
    frame.extend([EIGHT_BYTE_CONTENT_SIZE_FLAG, WINDOW_DESCRIPTOR_OF_128_MIB]);
    frame.extend((1_u64 << 50).to_le_bytes());
    let raw_block_of_one_byte_not_the_last = [0x08, 0x00, 0x00, b'a'];
    frame.extend(raw_block_of_one_byte_not_the_last);

    for pieces in EVERY_CUT {
        let read = read_through_stream(&frame, pieces, &defaults(), None);

        assert_eq!(
            read.refusal,
            Some(DecodeError::Truncated {
                section: Section::BlockHeader,
                needed_bytes: 3,
                available_bytes: 0,
            }),
            "{pieces:?}"
        );
        assert!(
            read.largest_buffer_bytes <= 8 * LARGEST_BLOCK_BYTES,
            "{pieces:?}: {}",
            read.largest_buffer_bytes
        );
    }
}

#[test]
fn breaking_a_refusal_is_given_again_by_every_later_read() {
    let mut frame = read_vector("text-150k.l3.zst");
    let last = frame.len() - 1;
    frame[last] ^= 0xFF;
    let mut decoder = read::Decoder::new(frame.as_slice());
    let mut output = Vec::new();
    let first = decoder.read_to_end(&mut output).unwrap_err();
    let expected = decompress(&frame, &defaults().limits(), None).unwrap_err();
    assert_eq!(refusal_of(&first), Some(&expected));
    let mut piece = [0_u8; 64];
    for _ in 0..3 {
        let again = decoder.read(&mut piece).unwrap_err();
        assert_eq!(refusal_of(&again), Some(&expected));
    }
}

#[test]
fn neutral_skippable_frames_of_any_size_add_nothing_to_the_stream() {
    let content = seeded_text(41, 300_000);
    let frame = compress(&content, &options(3));
    let mut with_skippable = skippable_frame(&[]);
    with_skippable.extend(skippable_frame(&seeded_random(42, 200_000)));
    with_skippable.extend_from_slice(&frame);
    with_skippable.extend(skippable_frame(b"x"));
    for pieces in EVERY_CUT {
        let plain = read_through_stream(&frame, pieces, &defaults(), None);
        let skipped = read_through_stream(&with_skippable, pieces, &defaults(), None);
        assert_eq!(skipped.refusal, None, "{pieces:?}");
        assert!(skipped.output == plain.output, "{pieces:?}");
    }
}

#[test]
fn neutral_buffered_reads_give_the_bytes_of_plain_reads() {
    let (content, frame) = long_level_one_frame(2 * ONE_MEBIBYTE);
    assert!(read_through_buffered_stream(&frame).unwrap() == content);
}

#[test]
fn inverse_our_frames_at_every_level_read_back_through_the_stream() {
    let mut content = seeded_text(51, 250_000);
    content.extend(seeded_random(52, 40_000));
    content.extend(seeded_text(53, 250_000));
    let pieces = Pieces {
        source_bytes: 1_111,
        call_bytes: 777,
    };
    for level in 1..=19 {
        let frame = compress(&content, &options(level));
        let read = read_through_stream(&frame, pieces, &defaults(), None);
        assert_eq!(read.refusal, None, "level {level}");
        assert!(read.output == content, "level {level}");
    }
}

/// The buffers depend on the window only (the ring): never more than the window and ten blocks
/// (the ring's window and two blocks' room, the input's two chunks, the block buffers), and a
/// stream four times longer holds at most a block more (the block buffers follow the contents
/// of the largest block met, not the stream's length). Before the ring the bound was twice the
/// window, and both streams happened to peak at the same byte.
#[test]
fn derived_the_buffers_are_bounded_by_the_window_and_not_by_the_stream() {
    let pieces = Pieces {
        source_bytes: 65_536,
        call_bytes: 65_536,
    };
    let mut largest_by_length = Vec::new();
    for byte_count in [3 * ONE_MEBIBYTE, 12 * ONE_MEBIBYTE] {
        let (content, frame) = long_level_one_frame(byte_count);
        let read = read_through_stream(&frame, pieces, &defaults(), None);
        assert!(read.output == content);
        let bound_bytes = LEVEL_ONE_WINDOW_BYTES + 10 * LARGEST_BLOCK_BYTES;
        assert!(
            read.largest_buffer_bytes <= bound_bytes,
            "{} bytes held for a window of {LEVEL_ONE_WINDOW_BYTES}",
            read.largest_buffer_bytes
        );
        largest_by_length.push(read.largest_buffer_bytes);
    }
    assert!(largest_by_length[1] <= largest_by_length[0] + LARGEST_BLOCK_BYTES);
}

/// A pipe that takes a few bytes, then nothing, again and again.
#[derive(Default)]
struct FullAtTimes {
    taken: Vec<u8>,
    is_full: bool,
}

impl Write for FullAtTimes {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        self.is_full = !self.is_full;
        if self.is_full {
            return Err(io::ErrorKind::WouldBlock.into());
        }
        let count = data.len().min(5);
        self.taken.extend_from_slice(&data[..count]);
        Ok(count)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// An error says that nothing was taken, and the caller gives the same bytes again (`std::io::Write`). They
/// were taken all the same, and opened twice.
#[test]
fn breaking_bytes_given_again_after_an_error_are_opened_once() {
    let messages = ["first, ", "second, a little longer, ", "third."];
    let mut decoder = write::Decoder::new(FullAtTimes::default());
    let mut refused = 0;
    for message in messages {
        let frame = compress(message.as_bytes(), &EncoderOptions::default());
        let mut left = frame.as_slice();
        while !left.is_empty() {
            match decoder.write(left) {
                Ok(count) => left = &left[count..],
                Err(error) => {
                    assert_eq!(error.kind(), io::ErrorKind::WouldBlock);
                    refused += 1;
                }
            }
        }
    }
    while let Err(error) = decoder.flush() {
        assert_eq!(error.kind(), io::ErrorKind::WouldBlock);
        refused += 1;
    }
    assert!(refused > 5, "{refused}");
    let taken = String::from_utf8(decoder.get_ref().taken.clone()).unwrap();
    assert_eq!(taken, messages.concat());
}

/// Nothing at all is no empty message: every way of opening says so.
#[test]
fn breaking_no_byte_at_all_is_refused_by_a_set_of_dictionaries_too() {
    let limits = DecoderLimits::for_output(1_000);
    let set = DictionarySet::new(Vec::new()).unwrap();
    let expected = decompress(b"", &limits, None).unwrap_err();
    assert_eq!(decompress_with_set(b"", &limits, &set), Err(expected));
}

/// What another library makes of an error of the decoder that it read from, as `tar` does: an error of its
/// own, which gives its cause.
#[derive(Debug)]
struct Unpacking(io::Error);

impl std::fmt::Display for Unpacking {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("failed to unpack")
    }
}

impl std::error::Error for Unpacking {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.0)
    }
}

#[test]
fn passing_a_refusal_is_found_under_the_error_of_another_library() {
    let refused = decode_all(&b"not a frame"[..]).unwrap_err();
    let refusal = *refusal_of(&refused).unwrap();
    let wrapped_once = io::Error::other(Unpacking(refused));
    let wrapped_twice = io::Error::other(Unpacking(wrapped_once));
    assert_eq!(refusal_of(&wrapped_twice), Some(&refusal));

    let of_the_disk = io::Error::from(io::ErrorKind::StorageFull);
    assert_eq!(refusal_of(&io::Error::other(Unpacking(of_the_disk))), None);
}

/// Once the reader has gone round its memory, what comes before a block lies apart from it. The last matches of the block
/// start there, and their literals are the last of a raw section, with too few bytes after them for a wide copy.
#[test]
fn inverse_the_last_matches_of_a_block_of_noise_start_in_the_older_part_of_the_window() {
    const WINDOW_LOG: u32 = 17;
    const BACK_BYTES: usize = 100_000;
    // A level that indexes every position: the fast ones pass over noise.
    let mut parameters = CompressionParameters::new(CompressionLevel::new(19).unwrap());
    parameters
        .set(CompressionParameter::WindowLog(Some(WINDOW_LOG)))
        .unwrap();
    for matches_at_the_end in 1..6 {
        let mut content = seeded_random(3, 3 << WINDOW_LOG);
        let first_blocks_end = content.len();
        content.extend(seeded_random(4, 5_000));
        for separator in seeded_random(5, 5 * matches_at_the_end).chunks(5) {
            let start = content.len() - BACK_BYTES;
            content.extend_from_within(start..start + 40);
            content.extend_from_slice(separator);
        }
        let mut encoder = write::Encoder::with_parameters(Vec::new(), &parameters);
        encoder.write_all(&content[..first_blocks_end]).unwrap();
        encoder.flush().unwrap();
        encoder.write_all(&content[first_blocks_end..]).unwrap();
        encoder.flush().unwrap();
        let frame = encoder.finish().unwrap();

        let ours = decode_all(frame.as_slice()).unwrap();
        assert!(ours == content, "{matches_at_the_end} matches");
        let theirs = zstd::stream::decode_all(frame.as_slice()).unwrap();
        assert!(theirs == content, "{matches_at_the_end} matches");
    }
}

/// A frame that announces less than it holds: the reader refuses it at the block that passes what is announced, however long
/// ago the first bytes left its buffer, and has given no byte more.
#[test]
fn breaking_a_content_longer_than_announced_gives_no_byte_past_it() {
    const ANNOUNCED_BYTES: u32 = 2_000_000;
    let content = seeded_random(5, 6_000_000);
    let mut encoder = zstd::stream::write::Encoder::new(Vec::new(), 1).unwrap();
    encoder.window_log(17).unwrap();
    encoder.include_checksum(false).unwrap();
    encoder.set_pledged_src_size(Some(6_000_000)).unwrap();
    encoder.write_all(&content).unwrap();
    let mut frame = encoder.finish().unwrap();
    // After the magic number, the descriptor and the window: four bytes (RFC 8878, 3.1.1.1).
    assert_eq!(frame[4] >> 6, 2);
    frame[6..10].copy_from_slice(&ANNOUNCED_BYTES.to_le_bytes());
    let mut decoder = read::Decoder::new(frame.as_slice());
    let mut opened = Vec::new();
    let error = decoder.read_to_end(&mut opened).unwrap_err();
    let refusal = refusal_of(&error);
    // The blocks are of 128 KiB: the sixteenth passes what is announced (RFC 8878, 3.1.1.1.4).
    let sixteen_blocks = u64::try_from(16 * LARGEST_BLOCK_BYTES).unwrap();
    assert_eq!(
        refusal,
        Some(&DecodeError::ContentSizeMismatch {
            announced_bytes: u64::from(ANNOUNCED_BYTES),
            regenerated_bytes: sixteen_blocks,
        })
    );
    assert!(opened.len() <= 2_000_000, "{} bytes given", opened.len());
    assert!(content.starts_with(&opened));
}

/// A source at fault says that it gave one byte more than there was room for: the bytes it speaks of are
/// nowhere, and the decoder would read what was there before.
#[test]
fn breaking_a_source_that_gives_more_than_there_is_room_for_is_refused() {
    let error = decode_all(LyingSource).unwrap_err();
    assert!(refusal_of(&error).is_none(), "{error}");
    assert!(error.to_string().contains("with room for"), "{error}");
}
