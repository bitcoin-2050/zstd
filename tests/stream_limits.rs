// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! A stream from a stranger, opened with the limits of one call: what is refused, when, and with what reason.

#![allow(
    clippy::unwrap_used,
    reason = "a failing unwrap is the test failure, with its location"
)]

use std::io::{self, Read, Write};

use bitcoin2050_zstd::stream::{encode_all, read::Decoder, refusal_of, write::Encoder};
use bitcoin2050_zstd::{
    CompressionLevel, CompressionParameter, CompressionParameters, DecodeError, DecoderLimits,
    DecompressionParameters, LimitExceeded, decompress,
};

const LIMIT_BYTES: usize = 300_000;

fn limits() -> DecoderLimits {
    DecoderLimits::for_output(LIMIT_BYTES as u64)
}

/// `size_bytes` of the same letter, written by a stream: the frame does not announce its size.
fn packed(size_bytes: usize) -> Vec<u8> {
    encode_all(vec![b'a'; size_bytes].as_slice(), CompressionLevel::DEFAULT).unwrap()
}

/// What comes out, and the error that ends it.
fn opened(input: &[u8]) -> (Vec<u8>, io::Result<usize>) {
    let mut output = Vec::new();
    let ended = Decoder::with_limits(input, limits()).read_to_end(&mut output);
    (output, ended)
}

#[test]
fn passing_an_input_that_opens_to_the_limit_is_whole() {
    let (output, ended) = opened(&packed(LIMIT_BYTES));
    assert_eq!((output.len(), ended.unwrap()), (LIMIT_BYTES, LIMIT_BYTES));
}

#[test]
fn breaking_one_byte_above_the_limit_is_refused_with_the_reason() {
    let (output, ended) = opened(&packed(LIMIT_BYTES + 1));
    let error = ended.unwrap_err();
    let refusal = refusal_of(&error).unwrap();
    assert!(
        matches!(refusal, DecodeError::Limit(LimitExceeded::Output { .. })),
        "{refusal:?}"
    );
    assert!(output.len() <= LIMIT_BYTES);
}

/// Two frames, each below the limit: it is what the whole input opens to that counts.
#[test]
fn breaking_frames_that_pass_the_limit_together_are_refused() {
    let half = packed(LIMIT_BYTES * 2 / 3);
    let (output, ended) = opened(&[half.clone(), half].concat());
    let error = ended.unwrap_err();
    let refusal = refusal_of(&error);
    assert!(
        matches!(
            refusal,
            Some(DecodeError::Limit(LimitExceeded::Output { .. }))
        ),
        "{refusal:?}"
    );
    assert!(output.len() <= LIMIT_BYTES);
}

/// A broken connection is not a refusal of the decoder.
#[test]
fn neutral_an_error_of_the_source_is_given_as_it_is() {
    struct Cut;
    impl Read for Cut {
        fn read(&mut self, _buffer: &mut [u8]) -> io::Result<usize> {
            Err(io::ErrorKind::ConnectionReset.into())
        }
    }
    let error = Decoder::with_limits(Cut, limits())
        .read_to_end(&mut Vec::new())
        .unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::ConnectionReset);
    assert!(refusal_of(&error).is_none());
}

#[test]
fn inverse_the_same_limits_refuse_the_same_inputs_in_one_call() {
    for size_bytes in [
        0,
        1,
        LIMIT_BYTES - 1,
        LIMIT_BYTES,
        LIMIT_BYTES + 1,
        2 * LIMIT_BYTES,
    ] {
        let input = packed(size_bytes);
        let refusal = decompress(&input, &limits(), None).err();
        assert_eq!(refusal.is_some(), size_bytes > LIMIT_BYTES, "{size_bytes}");
        let in_a_stream = opened(&input).1.err();
        assert_eq!(
            in_a_stream.as_ref().and_then(refusal_of),
            refusal.as_ref(),
            "{size_bytes}"
        );
    }
}

#[test]
fn derived_the_parameters_of_limits_enforce_those_limits() {
    let narrow = DecoderLimits::new(1 << 16, 1_234);
    assert_eq!(DecompressionParameters::from(narrow).limits(), narrow);
    let cut = &packed(1_000)[..12];
    let error = opened(cut).1.unwrap_err();
    assert!(
        error.to_string().starts_with("the input is cut: "),
        "{error}"
    );
}

/// The reader holds the window, and four blocks at most: not twice the window, that a buffer grown by doubling would take. On a small
/// device, it is the memory that there is.
#[test]
fn derived_the_reader_holds_the_window_and_a_few_blocks() {
    const LARGEST_BLOCK_BYTES: usize = 1 << 17;
    for window_log in [17, 18, 20] {
        let window_bytes = 1_usize << window_log;
        let mut parameters = CompressionParameters::new(CompressionLevel::FASTEST);
        let window = CompressionParameter::WindowLog(Some(window_log));
        parameters.set(window).unwrap();
        let mut encoder = Encoder::with_parameters(Vec::new(), &parameters);
        encoder.write_all(&vec![7; 3 * window_bytes + 1]).unwrap();
        let frame = encoder.finish().unwrap();

        let mut decoder =
            Decoder::with_limits(frame.as_slice(), DecoderLimits::for_output(1 << 22));
        let mut piece = vec![0; 10_000];
        let mut most_held_bytes = 0;
        while decoder.read(&mut piece).unwrap() > 0 {
            most_held_bytes = most_held_bytes.max(decoder.buffer_capacity_bytes());
        }

        let allowed_bytes = window_bytes + 4 * LARGEST_BLOCK_BYTES;
        assert!(
            most_held_bytes <= allowed_bytes,
            "window of {window_bytes} bytes: {most_held_bytes} held, {allowed_bytes} allowed"
        );
    }
}
