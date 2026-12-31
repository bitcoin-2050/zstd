// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The streaming adapters without a reader or a writer, `stream::raw::Encoder` and
//! `stream::raw::Decoder` (the shape of the `zstd` crate's `stream::raw`, libzstd's
//! `ZSTD_compressStream2` and `ZSTD_decompressStream`): the same frames and the same bytes as
//! the other adapters, whatever the sizes of the slices.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

mod support;

use bitcoin2050_zstd::parameters::{
    CompressionParameter, CompressionParameters, DecompressionParameters, ParameterError,
    compress_with_parameters,
};
use bitcoin2050_zstd::stream::raw::{Completion, Decoder, Encoder};
use bitcoin2050_zstd::stream::{PledgeError, pledge_refusal_of, refusal_of, write};
use bitcoin2050_zstd::{
    ChecksumOption, CompressionLevel, ContentSizeOption, DecodeError, decompress,
};
use support::inputs::SeededBytes;
use support::streams::{Flushing, write_through_encoder};

const ONE_MEBIBYTE: usize = 1 << 20;

fn parameters(level_value: i32) -> CompressionParameters {
    let mut parameters = CompressionParameters::new(CompressionLevel::new(level_value).unwrap());
    parameters
        .set(CompressionParameter::Checksum(ChecksumOption::Included))
        .unwrap();
    parameters
}

/// Words of a small vocabulary, random runs and byte runs.
fn mixed_content(seed: u64, byte_count: usize) -> Vec<u8> {
    let words: [&[u8]; 4] = [b"block ", b"frame ", b"window ", b"slide "];
    let mut generator = SeededBytes::new(seed);
    let mut content = Vec::with_capacity(byte_count);
    while content.len() < byte_count {
        match generator.below(8) {
            0 => generator.fill(&mut content, 2_000),
            1 => content.resize(content.len() + 1_500, generator.next_byte()),
            _ => content.extend_from_slice(words[generator.below_usize(words.len())]),
        }
    }
    content.truncate(byte_count);
    content
}

/// The frame of `content` through the raw encoder, input given `input_bytes` at a time
/// and output taken through slices of `output_bytes`; a flush after each piece if asked.
fn raw_encoded(
    content: &[u8],
    parameters: &CompressionParameters,
    input_bytes: usize,
    output_bytes: usize,
    flushing: Flushing,
) -> Vec<u8> {
    let mut encoder = Encoder::with_parameters(parameters);
    let mut slice = vec![0; output_bytes];
    let mut frame = Vec::new();
    for piece in content.chunks(input_bytes) {
        let mut given = piece;
        while !given.is_empty() {
            let status = encoder.run(given, &mut slice).unwrap();
            frame.extend_from_slice(&slice[..status.bytes_written]);
            given = &given[status.bytes_read..];
        }
        if flushing == Flushing::AfterEachWrite {
            loop {
                let flushed = encoder.flush(&mut slice).unwrap();
                frame.extend_from_slice(&slice[..flushed.bytes_written]);
                if flushed.completion == Completion::Complete {
                    break;
                }
            }
        }
    }
    loop {
        let ended = encoder.finish(&mut slice).unwrap();
        frame.extend_from_slice(&slice[..ended.bytes_written]);
        if ended.completion == Completion::Complete {
            return frame;
        }
    }
}

/// The bytes of `frames` through the raw decoder, input given `input_bytes` at a time
/// and output taken through slices of `output_bytes`; the refusal, if any.
fn raw_decoded(
    frames: &[u8],
    input_bytes: usize,
    output_bytes: usize,
) -> (Vec<u8>, Option<DecodeError>) {
    let mut decoder = Decoder::new();
    let mut slice = vec![0; output_bytes];
    let mut output = Vec::new();
    for piece in frames.chunks(input_bytes) {
        let mut given = piece;
        loop {
            match decoder.run(given, &mut slice) {
                Ok(status) => {
                    output.extend_from_slice(&slice[..status.bytes_written]);
                    given = &given[status.bytes_read..];
                    if given.is_empty() && status.bytes_written < slice.len() {
                        break;
                    }
                }
                Err(error) => return (output, Some(*refusal_of(&error).unwrap())),
            }
        }
    }
    loop {
        match decoder.finish(&mut slice) {
            Ok(ended) => {
                output.extend_from_slice(&slice[..ended.bytes_written]);
                if ended.completion == Completion::Complete {
                    return (output, None);
                }
            }
            Err(error) => return (output, Some(*refusal_of(&error).unwrap())),
        }
    }
}

/// The raw encoder writes the writer's frame and the raw decoder gives `decompress`'s
/// bytes, with slices of one byte, odd sizes and blocks, at levels 1, 3 and 9, on a
/// stream longer than the writer's buffer at level 1 (slides).
#[test]
fn passing_the_raw_adapters_give_the_writers_frame_and_decompress_bytes() {
    for level_value in [1, 3, 9] {
        let parameters = parameters(level_value);
        let byte_count = if level_value == 1 {
            3 * ONE_MEBIBYTE
        } else {
            400_000
        };
        let content = mixed_content(1, byte_count);
        let (written, _) =
            write_through_encoder(&content, 131_072, &parameters, None, Flushing::Never);
        for (input_bytes, output_bytes) in [(131_072, 131_072), (4_093, 999), (100_000, 1)] {
            if output_bytes == 1 && level_value != 9 {
                continue;
            }
            let frame = raw_encoded(
                &content,
                &parameters,
                input_bytes,
                output_bytes,
                Flushing::Never,
            );
            assert!(
                frame == written,
                "level {level_value}, {input_bytes}/{output_bytes}"
            );
            let (output, refusal) = raw_decoded(&frame, input_bytes, output_bytes);
            assert_eq!(refusal, None, "level {level_value}");
            assert!(
                output == content,
                "level {level_value}, {input_bytes}/{output_bytes}"
            );
        }
    }
}

/// A frame cut short is refused at the end of the input with `decompress`'s refusal;
/// bytes that are no frame at all are refused at once, with the magic number read.
#[test]
fn breaking_a_cut_frame_and_a_wrong_magic_number_are_refused_as_decompress_refuses_them() {
    let content = mixed_content(2, 300_000);
    let frame = compress_with_parameters(&content, &parameters(3));
    let cut = &frame[..frame.len() / 2];
    let expected = decompress(cut, &DecompressionParameters::default().limits(), None);
    let (_, refusal) = raw_decoded(cut, 10_000, 65_536);
    assert_eq!(refusal, Some(expected.unwrap_err()));
    assert!(matches!(refusal, Some(DecodeError::Truncated { .. })));
    let mut decoder = Decoder::new();
    let refused = decoder.run(b"not a frame", &mut [0; 64]).unwrap_err();
    assert_eq!(
        refusal_of(&refused),
        Some(&DecodeError::UnknownMagicNumber {
            magic_number: u32::from_le_bytes(*b"not ")
        })
    );
    let mut encoder = Encoder::with_parameters(&parameters(1));
    encoder.set_pledged_source_size(Some(10)).unwrap();
    encoder.run(b"0123", &mut [0; 64]).unwrap();
    let not_reached = encoder.finish(&mut [0; 64]).unwrap_err();
    assert_eq!(
        pledge_refusal_of(&not_reached),
        Some(&PledgeError::NotReached {
            pledged_bytes: 10,
            given_bytes: 4,
        })
    );
}

/// The size is written in the header, which the first byte sends.
#[test]
fn breaking_a_size_pledged_once_the_frame_has_begun_is_refused() {
    let mut encoder = Encoder::with_parameters(&parameters(1));
    encoder.run(b"0123", &mut [0; 64]).unwrap();
    assert_eq!(
        encoder.set_pledged_source_size(Some(10)),
        Err(ParameterError::FrameInProgress)
    );
}

/// Empty calls change nothing: no input and no room take and write nothing, and the
/// frame afterwards is the same; an empty output slice leaves the output for later.
#[test]
fn neutral_empty_slices_take_and_write_nothing_and_change_no_byte() {
    let content = mixed_content(3, 200_000);
    let parameters = parameters(3);
    let mut encoder = Encoder::with_parameters(&parameters);
    let nothing = encoder.run(&[], &mut [0; 16]).unwrap();
    assert_eq!((nothing.bytes_read, nothing.bytes_written), (0, 0));
    let mut slice = vec![0; 65_536];
    let mut frame = Vec::new();
    let mut given = content.as_slice();
    while !given.is_empty() {
        assert_eq!(encoder.run(&[], &mut []).unwrap().bytes_read, 0);
        let status = encoder.run(given, &mut slice).unwrap();
        frame.extend_from_slice(&slice[..status.bytes_written]);
        given = &given[status.bytes_read..];
    }
    let first_end = encoder.finish(&mut []).unwrap();
    assert_eq!(first_end.bytes_written, 0);
    assert_eq!(first_end.completion, Completion::Incomplete);
    loop {
        let ended = encoder.finish(&mut slice).unwrap();
        frame.extend_from_slice(&slice[..ended.bytes_written]);
        if ended.completion == Completion::Complete {
            break;
        }
    }
    assert!(frame == compress_with_parameters(&content, &parameters));
}

/// The other direction of each call: a flush makes everything given so far decodable,
/// and two frames ended one after the other read back as their two inputs.
#[test]
fn inverse_flushed_and_concatenated_frames_read_back_to_their_inputs() {
    let content = mixed_content(4, 500_000);
    let parameters = parameters(1);
    let flushed = raw_encoded(
        &content,
        &parameters,
        70_001,
        4_096,
        Flushing::AfterEachWrite,
    );
    let (flushed_output, flushed_refusal) = raw_decoded(&flushed, 8_192, 8_192);
    assert_eq!(flushed_refusal, None);
    assert!(flushed_output == content);
    let mut encoder = Encoder::with_parameters(&parameters);
    let mut slice = vec![0; 1 << 20];
    let mut frames = Vec::new();
    for half in content.chunks(content.len() / 2) {
        let status = encoder.run(half, &mut slice).unwrap();
        assert_eq!(status.bytes_read, half.len());
        frames.extend_from_slice(&slice[..status.bytes_written]);
        let ended = encoder.finish(&mut slice).unwrap();
        assert_eq!(ended.completion, Completion::Complete);
        frames.extend_from_slice(&slice[..ended.bytes_written]);
    }
    let (concatenated_output, concatenated_refusal) = raw_decoded(&frames, 50_000, 50_000);
    assert_eq!(concatenated_refusal, None);
    assert!(concatenated_output == content);
}

/// The rule of equivalence holds through the raw encoder: a stream longer than the
/// buffer is the one-shot frame with its size omitted; a promised size is written, and
/// the frame is then the one-shot frame with its size.
#[test]
fn derived_the_raw_encoder_keeps_the_rule_of_equivalence() {
    let parameters = parameters(1);
    let input_buffer_bytes =
        write::Encoder::with_parameters(Vec::new(), &parameters).input_buffer_bytes();
    let content = mixed_content(5, 2 * input_buffer_bytes + ONE_MEBIBYTE);
    let mut omitted = parameters;
    omitted
        .set(CompressionParameter::ContentSize(
            ContentSizeOption::Omitted,
        ))
        .unwrap();
    let streamed = raw_encoded(&content, &parameters, 65_537, 30_000, Flushing::Never);
    assert!(streamed == compress_with_parameters(&content, &omitted));
    let mut encoder = Encoder::with_parameters(&parameters);
    encoder
        .set_pledged_source_size(Some(u64::try_from(content.len()).unwrap()))
        .unwrap();
    let mut slice = vec![0; 1 << 22];
    let mut frame = Vec::new();
    let mut given = content.as_slice();
    while !given.is_empty() {
        let status = encoder.run(given, &mut slice).unwrap();
        frame.extend_from_slice(&slice[..status.bytes_written]);
        given = &given[status.bytes_read..];
    }
    let ended = encoder.finish(&mut slice).unwrap();
    assert_eq!(ended.completion, Completion::Complete);
    frame.extend_from_slice(&slice[..ended.bytes_written]);
    assert!(frame == compress_with_parameters(&content, &parameters));
}
