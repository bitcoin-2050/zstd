// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! `stream::slices`: the streams of a program that has no `std::io`, their errors by their own names.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

mod support;

use std::io;

use bitcoin2050_zstd::error::Section;
use bitcoin2050_zstd::stream::slices::{Completion, Decoder, Encoder, Status};
use bitcoin2050_zstd::stream::{
    EncodeError, PledgeError, encode_all, pledge_refusal_of, raw, thread_panic_of,
};
use bitcoin2050_zstd::{CompressionLevel, DecodeError};
use support::inputs::input_named;

const SLICE_SIZES: [usize; 3] = [1, 1_000, 1 << 20];

/// The frame of `content`, given and taken by slices of `slice_bytes`.
fn frame_by_slices(content: &[u8], slice_bytes: usize) -> Vec<u8> {
    let mut encoder = Encoder::new(CompressionLevel::DEFAULT);
    let mut output = vec![0; slice_bytes];
    let (mut frame, mut taken_bytes) = (Vec::new(), 0);
    while taken_bytes < content.len() {
        let slice_end = content.len().min(taken_bytes + slice_bytes);
        let status = encoder
            .run(&content[taken_bytes..slice_end], &mut output)
            .unwrap();
        taken_bytes += status.bytes_read;
        frame.extend_from_slice(&output[..status.bytes_written]);
    }
    loop {
        let end = encoder.finish(&mut output).unwrap();
        frame.extend_from_slice(&output[..end.bytes_written]);
        if end.completion == Completion::Complete {
            return frame;
        }
    }
}

fn content_by_slices(frame: &[u8], slice_bytes: usize) -> Vec<u8> {
    let mut decoder = Decoder::new();
    let mut output = vec![0; slice_bytes];
    let (mut content, mut taken_bytes) = (Vec::new(), 0);
    loop {
        let slice_end = frame.len().min(taken_bytes + slice_bytes);
        let Status {
            bytes_read,
            bytes_written,
            ..
        } = decoder
            .run(&frame[taken_bytes..slice_end], &mut output)
            .unwrap();
        taken_bytes += bytes_read;
        content.extend_from_slice(&output[..bytes_written]);
        if taken_bytes == frame.len() && bytes_written == 0 {
            break;
        }
    }
    let end = decoder.finish(&mut output).unwrap();
    assert_eq!(
        (end.bytes_written, end.completion),
        (0, Completion::Complete)
    );
    content
}

#[test]
fn passing_the_frame_by_slices_is_the_one_of_the_writer() {
    let content = input_named("text-150k").unwrap();
    let expected = encode_all(content.as_slice(), CompressionLevel::DEFAULT).unwrap();
    for slice_bytes in SLICE_SIZES {
        assert!(
            frame_by_slices(&content, slice_bytes) == expected,
            "{slice_bytes}"
        );
    }
}

#[test]
fn breaking_a_promise_not_kept_and_a_frame_cut_short_are_refused_by_name() {
    let mut encoder = Encoder::new(CompressionLevel::DEFAULT);
    encoder.set_pledged_source_size(Some(10)).unwrap();
    encoder.run(b"six by", &mut [0; 64]).unwrap();
    let refusal = PledgeError::NotReached {
        pledged_bytes: 10,
        given_bytes: 6,
    };
    let error = encoder.finish(&mut [0; 64]).unwrap_err();
    assert_eq!(error, EncodeError::Pledge(refusal));
    assert_eq!(error.to_string(), "frame ended at 6 bytes, 10 promised");

    let frame = encode_all(&b"a content"[..], CompressionLevel::DEFAULT).unwrap();
    let mut decoder = Decoder::new();
    decoder
        .run(&frame[..frame.len() - 1], &mut [0; 64])
        .unwrap();
    let expected = DecodeError::Truncated {
        section: Section::Checksum,
        needed_bytes: 4,
        available_bytes: 3,
    };
    assert_eq!(decoder.finish(&mut [0; 64]).unwrap_err(), expected);
}

/// `stream::raw` keeps its interface: the refusal is behind an `io::Error` of the same kind as before.
#[test]
fn neutral_raw_carries_the_same_refusal() {
    let content = input_named("records-40k").unwrap();
    let mut by_slices = vec![0; content.len() + 1_000];
    let mut by_raw = by_slices.clone();
    let mut slices_encoder = Encoder::new(CompressionLevel::DEFAULT);
    let mut raw_encoder = raw::Encoder::new(CompressionLevel::DEFAULT);
    slices_encoder.set_pledged_source_size(Some(1)).unwrap();
    raw_encoder.set_pledged_source_size(Some(1)).unwrap();
    let refusal = slices_encoder.run(&content, &mut by_slices).unwrap_err();
    let carried = raw_encoder.run(&content, &mut by_raw).unwrap_err();
    assert_eq!(carried.kind(), io::ErrorKind::InvalidInput);
    let of_raw = pledge_refusal_of(&carried)
        .copied()
        .map(EncodeError::Pledge);
    assert_eq!(of_raw, Some(refusal));
}

/// Without a promise, `stream::raw` and the slices write the same bytes at the same calls.
#[test]
fn neutral_raw_writes_the_bytes_of_the_slices() {
    let content = input_named("records-40k").unwrap();
    let mut by_slices = vec![0; content.len() + 1_000];
    let mut by_raw = by_slices.clone();
    let mut slices_encoder = Encoder::new(CompressionLevel::DEFAULT);
    let mut raw_encoder = raw::Encoder::new(CompressionLevel::DEFAULT);
    let taken = slices_encoder.run(&content, &mut by_slices).unwrap();
    assert_eq!(raw_encoder.run(&content, &mut by_raw).unwrap(), taken);
    let end = slices_encoder.finish(&mut by_slices).unwrap();
    assert_eq!(raw_encoder.finish(&mut by_raw).unwrap(), end);
    assert!(by_slices == by_raw);
}

#[test]
fn inverse_what_is_written_by_slices_is_read_back_by_slices() {
    let content = input_named("mixed-80k").unwrap();
    for slice_bytes in SLICE_SIZES {
        let frame = frame_by_slices(&content, slice_bytes);
        assert!(
            content_by_slices(&frame, slice_bytes) == content,
            "{slice_bytes}"
        );
    }
}

/// Each error says in an `io::Error` what it says alone, and the functions that look for one find it.
#[test]
fn derived_an_error_keeps_its_text_and_its_cause_as_an_io_error() {
    let pledge = PledgeError::Exceeded {
        pledged_bytes: 1,
        given_bytes: 2,
    };
    let errors = [
        EncodeError::Pledge(pledge),
        EncodeError::Defect("a defect".to_owned()),
    ];
    for error in errors {
        let text = error.to_string();
        let as_io = io::Error::from(error.clone());
        assert_eq!(as_io.to_string(), text);
        let found = pledge_refusal_of(&as_io).copied().map(EncodeError::Pledge);
        assert_eq!(found.is_some(), error == EncodeError::Pledge(pledge));
        assert!(thread_panic_of(&as_io).is_none());
    }
}
