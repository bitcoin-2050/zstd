// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The streaming decoders against the one-shot decoder, on arbitrary bytes cut arbitrarily
//! (rule of equivalence): through `stream::read::Decoder` and `stream::write::Decoder`,
//! whatever the size of the source's pieces and of the calls, the output is exactly
//! `decompress`'s, and a refusal is exactly its refusal, variant and values, after the same
//! decoded prefix on both adapters. The streaming buffers stay bounded by the window limit,
//! whatever the output.
//!
//! The first byte chooses: bit 0, a dictionary taken from the input (its length on the
//! next byte, times 8, formatted or raw, whatever the bytes are); bits 1 to 3, the
//! source's piece size; bits 4 to 6, the call size; bit 7, a small output limit (64 KiB)
//! instead of 4 MiB, so that a refusal by the limit lands after the reader's ring has
//! wrapped.
//! The window limit is 1 MiB: frames of a fuzz input regenerate far more than their
//! window, so the ring wraps, matches reach into its older segment, and the refusals'
//! counts are restored often.

#![no_main]
#![allow(
    clippy::panic,
    reason = "a fuzz target reports a broken property by panicking: libFuzzer keeps the input"
)]

use std::io::{self, Read, Write};

use bitcoin2050_zstd::parameters::{DecompressionParameter, DecompressionParameters};
use bitcoin2050_zstd::stream::{read, refusal_of, write};
use bitcoin2050_zstd::{DecodeError, Dictionary, decompress};
use libfuzzer_sys::fuzz_target;

/// The window limit: `2^20` bytes.
const WINDOW_LOG_MAX: u32 = 20;
/// The output limits a mode chooses between.
const LARGE_OUTPUT_LIMIT_BYTES: u64 = 4 << 20;
const SMALL_OUTPUT_LIMIT_BYTES: u64 = 64 << 10;
/// The sizes of the source's pieces and of the calls a mode chooses among: one byte, a
/// few, odd sizes, a block and its header, everything at once.
const PIECE_SIZES: [usize; 8] = [1, 2, 3, 7, 64, 1_000, 131_075, usize::MAX];
/// A dictionary takes at most this many bytes of the input.
const LARGEST_DICTIONARY_BYTES: usize = 2048;
/// The buffers hold at most the window and a few blocks (the ring: the window and two
/// blocks' room; the input: two chunks; the block buffers), 1 MiB and 1 MiB. The linear
/// buffer before the ring held twice the window, and this bound was 1 MiB higher.
const LARGEST_BUFFER_BYTES: usize = (1 << WINDOW_LOG_MAX) + (1 << 20);

/// How one input is decoded.
#[derive(Debug, Clone, Copy)]
#[expect(
    clippy::struct_field_names,
    reason = "each size carries its unit in its name, by the project's naming rule"
)]
struct Settings {
    source_piece_bytes: usize,
    call_bytes: usize,
    output_limit_bytes: u64,
}

fuzz_target!(|data: &[u8]| {
    let Some((&mode, rest)) = data.split_first() else {
        return;
    };
    let (dictionary, frames) = split_dictionary(mode, rest);
    let settings = Settings {
        source_piece_bytes: piece_size(mode >> 1),
        call_bytes: piece_size(mode >> 4),
        output_limit_bytes: if mode & 0x80 == 0 {
            LARGE_OUTPUT_LIMIT_BYTES
        } else {
            SMALL_OUTPUT_LIMIT_BYTES
        },
    };
    let parameters = parameters_of(settings);
    let one_shot = decompress(frames, &parameters.limits(), dictionary.as_ref());
    let (read_output, read_refusal) =
        read_stream(frames, settings, &parameters, dictionary.as_ref());
    let (written_output, write_refusal) =
        write_stream(frames, settings, &parameters, dictionary.as_ref());
    match one_shot {
        Ok(expected) => {
            assert!(read_refusal.is_none(), "reader refused: {read_refusal:?}");
            assert!(write_refusal.is_none(), "writer refused: {write_refusal:?}");
            assert!(read_output == expected, "reader output differs");
            assert!(written_output == expected, "writer output differs");
        }
        Err(expected) => {
            assert_eq!(read_refusal, Some(expected), "reader refusal differs");
            assert_eq!(write_refusal, Some(expected), "writer refusal differs");
            assert!(read_output == written_output, "decoded prefixes differ");
        }
    }
});

fn parameters_of(settings: Settings) -> DecompressionParameters {
    let mut parameters = DecompressionParameters::default();
    let window = parameters.set(DecompressionParameter::WindowLogMax(WINDOW_LOG_MAX));
    let output = parameters.set(DecompressionParameter::MaxOutputBytes(Some(
        settings.output_limit_bytes,
    )));
    assert!(
        window.is_ok() && output.is_ok(),
        "the target's own parameters are refused: {window:?} {output:?}"
    );
    parameters
}

/// The piece size the low three bits of `choice` name.
fn piece_size(choice: u8) -> usize {
    PIECE_SIZES
        .get(usize::from(choice & 0b111))
        .copied()
        .unwrap_or(1)
}

/// Odd modes take a dictionary from the input: its length on the next byte (times 8).
fn split_dictionary(mode: u8, rest: &[u8]) -> (Option<Dictionary>, &[u8]) {
    if mode.is_multiple_of(2) {
        return (None, rest);
    }
    let Some((&length_byte, after_length)) = rest.split_first() else {
        return (None, rest);
    };
    let dictionary_length = (usize::from(length_byte) * 8).min(LARGEST_DICTIONARY_BYTES);
    let Some((dictionary_bytes, frames)) = after_length.split_at_checked(dictionary_length) else {
        return (None, after_length);
    };
    // A refused dictionary is a normal outcome of arbitrary bytes: the frames are then
    // decoded without one by both paths.
    (Dictionary::parse(dictionary_bytes).ok(), frames)
}

/// A source that gives at most `piece_bytes` bytes per read.
struct PieceSource<'bytes> {
    bytes: &'bytes [u8],
    piece_bytes: usize,
}

impl Read for PieceSource<'_> {
    fn read(&mut self, destination: &mut [u8]) -> io::Result<usize> {
        let count = self
            .bytes
            .len()
            .min(destination.len())
            .min(self.piece_bytes);
        let (given, rest) = self.bytes.split_at(count);
        if let Some(slot) = destination.get_mut(..count) {
            slot.copy_from_slice(given);
        }
        self.bytes = rest;
        Ok(count)
    }
}

/// The refusal an error of the adapters carries; any other error is a broken property.
fn refusal(error: &io::Error) -> DecodeError {
    match refusal_of(error) {
        Some(refusal) => *refusal,
        None => panic!("an error that is not a refusal: {error}"),
    }
}

fn read_stream(
    frames: &[u8],
    settings: Settings,
    parameters: &DecompressionParameters,
    dictionary: Option<&Dictionary>,
) -> (Vec<u8>, Option<DecodeError>) {
    let source = PieceSource {
        bytes: frames,
        piece_bytes: settings.source_piece_bytes,
    };
    let mut decoder = read::Decoder::with_parameters(source, parameters, dictionary);
    let call_bytes = settings.call_bytes.min(1 << 20);
    let mut piece = vec![0_u8; call_bytes];
    let mut output = Vec::new();
    loop {
        let read = decoder.read(&mut piece);
        let buffer_bytes = decoder.buffer_capacity_bytes();
        assert!(
            buffer_bytes <= LARGEST_BUFFER_BYTES,
            "buffers hold {buffer_bytes} bytes"
        );
        match read {
            Ok(0) => return (output, None),
            Ok(count) => output.extend_from_slice(piece.get(..count).unwrap_or_default()),
            Err(error) => return (output, Some(refusal(&error))),
        }
    }
}

fn write_stream(
    frames: &[u8],
    settings: Settings,
    parameters: &DecompressionParameters,
    dictionary: Option<&Dictionary>,
) -> (Vec<u8>, Option<DecodeError>) {
    let mut decoder = write::Decoder::with_parameters(Vec::new(), parameters, dictionary);
    let mut remaining = frames;
    while !remaining.is_empty() {
        let call_end = remaining.len().min(settings.call_bytes);
        let (call, _) = remaining.split_at(call_end);
        match decoder.write(call) {
            Ok(accepted) => remaining = remaining.get(accepted..).unwrap_or_default(),
            Err(error) => return (decoder.get_ref().clone(), Some(refusal(&error))),
        }
    }
    let written_before_finish = decoder.get_ref().clone();
    match decoder.finish() {
        Ok(output) => (output, None),
        Err(error) => (written_before_finish, Some(refusal(&error))),
    }
}
