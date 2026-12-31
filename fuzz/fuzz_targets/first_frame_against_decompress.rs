// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The first frame of any input, read alone in one call and as a stream, against `decompress` on just the bytes it says
//! it used: the same content, or the same refusal. The stream takes no byte past the frame.
//!
//! The first byte chooses how the source gives its bytes; the rest is the input.

#![no_main]
#![allow(
    clippy::panic,
    reason = "a fuzz target reports a broken property by panicking: libFuzzer keeps the input"
)]

use std::io::{self, Read};

use bitcoin2050_zstd::parameters::{DecompressionParameter, DecompressionParameters};
use bitcoin2050_zstd::stream::{read, refusal_of};
use bitcoin2050_zstd::{DecodeError, Decoder, DecoderLimits, FirstFrame, decompress};
use libfuzzer_sys::fuzz_target;

const LIMIT_BYTES: u64 = 1 << 24;

/// A source that gives at most `piece_bytes` at a time, and counts them.
struct CountedSource<'bytes> {
    left: &'bytes [u8],
    piece_bytes: usize,
}

impl Read for CountedSource<'_> {
    fn read(&mut self, destination: &mut [u8]) -> io::Result<usize> {
        let asked_bytes = destination.len().min(self.piece_bytes);
        let Some(slot) = destination.get_mut(..asked_bytes) else {
            return Ok(0);
        };
        self.left.read(slot)
    }
}

fuzz_target!(|data: &[u8]| {
    let Some((&piece_choice, input)) = data.split_first() else {
        return;
    };
    let mut content = Vec::new();
    let limits = DecoderLimits::for_output(LIMIT_BYTES);
    let in_one_call = Decoder::new(limits).decompress_first_frame_into(input, None, &mut content);
    let streamed = streamed_first_frame(input, usize::from(piece_choice) + 1);
    match (in_one_call, streamed) {
        (
            Ok(FirstFrame {
                compressed_bytes,
                content_bytes,
                ..
            }),
            Ok((streamed_content, left_bytes)),
        ) => {
            let used = input.get(..compressed_bytes).unwrap_or_default();
            let whole = decompress(used, &limits, None);
            assert!(
                whole.as_ref() == Ok(&content),
                "not what `decompress` gives"
            );
            assert!(
                content_bytes == content.len(),
                "a wrong count of the content"
            );
            assert!(
                streamed_content == content,
                "the stream gives something else"
            );
            assert!(
                left_bytes == input.len() - compressed_bytes,
                "the stream took more, or less"
            );
        }
        (Err(refusal), Err(streamed_refusal)) => {
            assert!(
                refusal == streamed_refusal,
                "{refusal:?}, then {streamed_refusal:?}"
            );
        }
        (one, other) => panic!("{one:?} in one call, {:?} as a stream", other.map(|_| ())),
    }
});

/// The content, and how many bytes the source still has.
fn streamed_first_frame(input: &[u8], piece_bytes: usize) -> Result<(Vec<u8>, usize), DecodeError> {
    let source = CountedSource {
        left: input,
        piece_bytes,
    };
    let mut parameters = DecompressionParameters::default();
    let limit = DecompressionParameter::MaxOutputBytes(Some(LIMIT_BYTES));
    assert!(parameters.set(limit).is_ok(), "{limit:?} refused");
    let mut decoder = read::Decoder::with_parameters(source, &parameters, None).single_frame();
    let mut content = Vec::new();
    if let Err(error) = decoder.read_to_end(&mut content) {
        match refusal_of(&error) {
            Some(refusal) => return Err(*refusal),
            None => panic!("an error of the source: {error}"),
        }
    }
    Ok((content, decoder.finish().left.len()))
}
