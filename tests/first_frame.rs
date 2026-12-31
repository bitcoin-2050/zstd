// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! One frame read out of bytes that hold something else after it: in one call, through a reader, and slice by slice.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

mod support;

use std::io::Read;

use bitcoin2050_zstd::frame_info::{
    SkippableVariant, frame_compressed_size, write_skippable_frame,
};
use bitcoin2050_zstd::stream::{raw, read, refusal_of};
use bitcoin2050_zstd::{
    ChecksumOption, CompressionLevel, DecodeError, Decoder, DecoderLimits, EncoderOptions,
    FirstFrame, compress, decompress,
};
use support::inputs::input_named;
use support::streams::PieceSource;

/// What follows the frame, and is no frame.
const REST: &[u8] = b"the rest of the record, which is not compressed";
const PIECE_SIZES: [usize; 4] = [1, 7, 4_096, usize::MAX];

fn limits() -> DecoderLimits {
    DecoderLimits::for_output(1 << 30)
}

fn frame_of(content: &[u8], checksum: ChecksumOption) -> Vec<u8> {
    let options = EncoderOptions::new(CompressionLevel::DEFAULT).with_checksum(checksum);
    compress(content, &options)
}

fn skippable_frame() -> Vec<u8> {
    write_skippable_frame(SkippableVariant::new(3).unwrap(), b"a note").unwrap()
}

/// Contents of no block, of one and of several, each in a frame, with a checksum then without; and one behind a
/// skippable frame.
fn contents_and_frames() -> Vec<(Vec<u8>, Vec<u8>)> {
    let long_text = input_named("text-150k").unwrap().repeat(3);
    let mut cases = Vec::new();
    for content in [Vec::new(), b"short".to_vec(), long_text] {
        for checksum in [ChecksumOption::Included, ChecksumOption::Omitted] {
            let frame = frame_of(&content, checksum);
            cases.push((content.clone(), frame));
        }
    }
    let after_a_note = [
        skippable_frame(),
        frame_of(b"behind", ChecksumOption::Included),
    ];
    cases.push((b"behind".to_vec(), after_a_note.concat()));
    cases
}

/// The content and the bytes used, by the reader over a source that gives `piece_bytes` at a time; then what the source
/// still holds.
fn read_first_frame(bytes: &[u8], piece_bytes: usize) -> (Vec<u8>, u64, Vec<u8>) {
    let source = PieceSource::new(bytes, piece_bytes);
    let mut decoder = read::Decoder::new(source).single_frame();
    let mut content = Vec::new();
    decoder.read_to_end(&mut content).unwrap();
    let compressed_bytes = decoder.compressed_bytes();
    let mut left = Vec::new();
    decoder.finish().read_to_end(&mut left).unwrap();
    (content, compressed_bytes, left)
}

/// The content and the bytes taken, by slices of `piece_bytes` each side.
fn run_first_frame(bytes: &[u8], piece_bytes: usize) -> (Vec<u8>, usize) {
    let mut decoder = raw::Decoder::new().single_frame();
    let mut output = vec![0; piece_bytes.min(1 << 16)];
    let (mut content, mut taken_bytes) = (Vec::new(), 0_usize);
    while !decoder.has_ended() {
        let piece_end = bytes.len().min(taken_bytes.saturating_add(piece_bytes));
        let status = decoder
            .run(&bytes[taken_bytes..piece_end], &mut output)
            .unwrap();
        content.extend_from_slice(&output[..status.bytes_written]);
        taken_bytes += status.bytes_read;
    }
    (content, taken_bytes)
}

#[test]
fn passing_the_first_frame_is_read_and_the_rest_is_left() {
    for (content, frame) in contents_and_frames() {
        let bytes = [frame.as_slice(), REST].concat();
        let mut output = Vec::new();
        let read = Decoder::new(limits())
            .decompress_first_frame_into(&bytes, None, &mut output)
            .unwrap();
        assert_eq!(read.compressed_bytes, frame.len());
        assert_eq!(read.content_bytes, content.len());
        assert!(output == content);
        let mut buffer = vec![0; content.len()];
        let into_a_buffer = Decoder::new(limits())
            .decompress_first_frame_to_buffer(&bytes, None, &mut buffer)
            .unwrap();
        assert_eq!(into_a_buffer, read);
        assert!(buffer == content);
        for piece_bytes in PIECE_SIZES {
            let (streamed, compressed_bytes, left) = read_first_frame(&bytes, piece_bytes);
            assert!(streamed == content);
            assert_eq!(compressed_bytes, u64::try_from(frame.len()).unwrap());
            assert_eq!(left, REST);
            let (run, taken_bytes) = run_first_frame(&bytes, piece_bytes);
            assert!(run == content);
            assert_eq!(taken_bytes, frame.len());
        }
    }
}

#[test]
fn breaking_no_frame_a_cut_one_and_a_damaged_one_are_refused_by_name() {
    let refusals = |bytes: &[u8]| -> [DecodeError; 2] {
        let mut output = vec![1; 3];
        let in_one_call = Decoder::new(limits())
            .decompress_first_frame_into(bytes, None, &mut output)
            .unwrap_err();
        assert_eq!(output, b"");
        let mut decoder = read::Decoder::new(bytes).single_frame();
        let as_a_stream = decoder.read_to_end(&mut Vec::new()).unwrap_err();
        [in_one_call, *refusal_of(&as_a_stream).unwrap()]
    };
    let frame = frame_of(b"a content", ChecksumOption::Included);
    let cut = &frame[..frame.len() - 1];
    let mut damaged = frame.clone();
    *damaged.last_mut().unwrap() ^= 1;
    let only_notes = [skippable_frame(), skippable_frame()].concat();
    assert_eq!(refusals(&only_notes), [DecodeError::NoFrame; 2]);
    for refused in [cut, damaged.as_slice()] {
        let expected = decompress(refused, &limits(), None).unwrap_err();
        assert_eq!(refusals(refused), [expected; 2]);
    }
}

/// Whoever does not ask for one frame still reads them all, and is still told of what is no frame.
#[test]
fn neutral_every_frame_is_read_unless_one_is_asked_for() {
    let frame = frame_of(b"twice", ChecksumOption::Included);
    let two_frames = [frame.as_slice(), frame.as_slice()].concat();
    let mut decoder = read::Decoder::new(two_frames.as_slice());
    let mut content = Vec::new();
    decoder.read_to_end(&mut content).unwrap();
    assert_eq!(content, b"twicetwice");
    assert_eq!(
        decoder.compressed_bytes(),
        u64::try_from(two_frames.len()).unwrap()
    );
    let with_a_rest = [frame.as_slice(), REST].concat();
    assert!(matches!(
        decompress(&with_a_rest, &limits(), None),
        Err(DecodeError::UnknownMagicNumber { .. })
    ));
}

#[test]
fn inverse_the_frames_read_one_by_one_make_the_whole_input() {
    let cases = contents_and_frames();
    let bytes: Vec<u8> = cases.iter().flat_map(|(_, frame)| frame.clone()).collect();
    let mut decoder = Decoder::new(limits());
    let (mut content, mut position) = (Vec::new(), 0);
    while position < bytes.len() {
        let mut output = Vec::new();
        let FirstFrame {
            compressed_bytes, ..
        } = decoder
            .decompress_first_frame_into(&bytes[position..], None, &mut output)
            .unwrap();
        content.append(&mut output);
        position += compressed_bytes;
    }
    assert!(content == decompress(&bytes, &limits(), None).unwrap());
}

/// The size found by walking the blocks, without decoding them, is the one that decoding gives.
#[test]
fn derived_the_bytes_used_are_the_size_of_the_frame() {
    let long_text = input_named("text-150k").unwrap();
    for checksum in [ChecksumOption::Included, ChecksumOption::Omitted] {
        let bytes = [frame_of(&long_text, checksum).as_slice(), REST].concat();
        let used = Decoder::new(limits())
            .decompress_first_frame_into(&bytes, None, &mut Vec::new())
            .unwrap();
        assert_eq!(
            used.compressed_bytes,
            frame_compressed_size(&bytes).unwrap()
        );
    }
}
