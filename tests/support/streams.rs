// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Streaming helpers: a source that gives its bytes in pieces of a chosen size, and the
//! streaming reader and writer driven piece by piece, so that a test compares what they give to
//! the one-shot path (rule of equivalence).

use std::io::{self, BufRead, Read, Write};

use bitcoin2050_zstd::parameters::{CompressionParameters, DecompressionParameters};
use bitcoin2050_zstd::stream::{read, refusal_of, write};
use bitcoin2050_zstd::{DecodeError, Dictionary, decompress};

/// A source that gives at most `piece_bytes` bytes per read.
pub(crate) struct PieceSource<'bytes> {
    bytes: &'bytes [u8],
    position: usize,
    piece_bytes: usize,
}

impl<'bytes> PieceSource<'bytes> {
    pub(crate) fn new(bytes: &'bytes [u8], piece_bytes: usize) -> PieceSource<'bytes> {
        PieceSource {
            bytes,
            position: 0,
            piece_bytes,
        }
    }
}

impl Read for PieceSource<'_> {
    fn read(&mut self, destination: &mut [u8]) -> io::Result<usize> {
        let left = &self.bytes[self.position..];
        let count = left.len().min(destination.len()).min(self.piece_bytes);
        destination[..count].copy_from_slice(&left[..count]);
        self.position += count;
        Ok(count)
    }
}

/// A source at fault: it says that it gave one byte more than there was room for.
pub(crate) struct LyingSource;

impl Read for LyingSource {
    fn read(&mut self, destination: &mut [u8]) -> io::Result<usize> {
        Ok(destination.len() + 1)
    }
}

/// How a stream is cut: the source's pieces, and the reader's (or writer's) calls.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Pieces {
    pub(crate) source_bytes: usize,
    pub(crate) call_bytes: usize,
}

/// The cuts every equivalence test tries: one byte at a time each side, odd sizes,
/// a block and one byte, and large pieces.
pub(crate) const EVERY_CUT: [Pieces; 6] = [
    Pieces {
        source_bytes: 1,
        call_bytes: 1,
    },
    Pieces {
        source_bytes: 1,
        call_bytes: 1 << 20,
    },
    Pieces {
        source_bytes: 7,
        call_bytes: 13,
    },
    Pieces {
        source_bytes: 4_096,
        call_bytes: 1_000,
    },
    Pieces {
        source_bytes: 131_073,
        call_bytes: 65_536,
    },
    Pieces {
        source_bytes: 1 << 24,
        call_bytes: 1 << 24,
    },
];

/// What a streaming decoder gave: the bytes before any refusal, the refusal, and the
/// most its buffers held.
#[derive(Debug)]
pub(crate) struct StreamReading {
    pub(crate) output: Vec<u8>,
    pub(crate) refusal: Option<DecodeError>,
    pub(crate) largest_buffer_bytes: usize,
}

/// Reads `frames` through [`read::Decoder`], cut as `pieces` says.
pub(crate) fn read_through_stream(
    frames: &[u8],
    pieces: Pieces,
    parameters: &DecompressionParameters,
    dictionary: Option<&Dictionary>,
) -> StreamReading {
    let source = PieceSource::new(frames, pieces.source_bytes);
    let mut decoder = read::Decoder::with_parameters(source, parameters, dictionary);
    let mut piece = vec![0; pieces.call_bytes];
    let mut output = Vec::new();
    let mut largest_buffer_bytes = 0;
    loop {
        let read = decoder.read(&mut piece);
        largest_buffer_bytes = largest_buffer_bytes.max(decoder.buffer_capacity_bytes());
        match read {
            Ok(0) => {
                return StreamReading {
                    output,
                    refusal: None,
                    largest_buffer_bytes,
                };
            }
            Ok(count) => output.extend_from_slice(&piece[..count]),
            Err(error) => {
                return StreamReading {
                    output,
                    refusal: Some(*refusal_of(&error).unwrap()),
                    largest_buffer_bytes,
                };
            }
        }
    }
}

/// Reads `frames` through [`read::Decoder`]'s `fill_buf`, taking every byte it offers.
pub(crate) fn read_through_buffered_stream(frames: &[u8]) -> io::Result<Vec<u8>> {
    let mut decoder = read::Decoder::new(frames);
    let mut output = Vec::new();
    loop {
        let pending = decoder.fill_buf()?;
        if pending.is_empty() {
            return Ok(output);
        }
        let pending_bytes = pending.len();
        output.extend_from_slice(pending);
        decoder.consume(pending_bytes);
    }
}

/// Writes `frames` into [`write::Decoder`] in calls of `pieces.call_bytes`, then
/// finishes; the refusal and the bytes written before it.
pub(crate) fn write_through_stream(
    frames: &[u8],
    pieces: Pieces,
    parameters: &DecompressionParameters,
    dictionary: Option<&Dictionary>,
) -> (Vec<u8>, Option<DecodeError>) {
    let mut decoder = write::Decoder::with_parameters(Vec::new(), parameters, dictionary);
    let mut position = 0;
    while position < frames.len() {
        let end = (position + pieces.call_bytes).min(frames.len());
        match decoder.write(&frames[position..end]) {
            Ok(accepted) => position += accepted,
            Err(error) => {
                let refusal = *refusal_of(&error).unwrap();
                return (decoder.get_ref().clone(), Some(refusal));
            }
        }
    }
    let written_before_finish = decoder.get_ref().clone();
    match decoder.finish() {
        Ok(output) => (output, None),
        Err(error) => (written_before_finish, Some(*refusal_of(&error).unwrap())),
    }
}

/// Checks the rule of equivalence on `frames`: through the reader and the writer, at
/// every cut, the one-shot output, or the bytes decoded before the one-shot refusal and
/// then that refusal, variant and values.
pub(crate) fn assert_stream_equals_one_shot(
    frames: &[u8],
    parameters: &DecompressionParameters,
    dictionary: Option<&Dictionary>,
    label: &str,
) {
    let one_shot = decompress(frames, &parameters.limits(), dictionary);
    for pieces in EVERY_CUT {
        let read = read_through_stream(frames, pieces, parameters, dictionary);
        let (written, write_refusal) = write_through_stream(frames, pieces, parameters, dictionary);
        match &one_shot {
            Ok(expected) => {
                assert_eq!(read.refusal, None, "{label}, {pieces:?}");
                assert!(
                    read.output == *expected,
                    "{label}, {pieces:?}: read output differs"
                );
                assert_eq!(write_refusal, None, "{label}, {pieces:?}");
                assert!(
                    written == *expected,
                    "{label}, {pieces:?}: written output differs"
                );
            }
            Err(expected) => {
                assert_eq!(read.refusal.as_ref(), Some(expected), "{label}, {pieces:?}");
                assert_eq!(
                    write_refusal.as_ref(),
                    Some(expected),
                    "{label}, {pieces:?}"
                );
                assert!(
                    written == read.output,
                    "{label}, {pieces:?}: prefixes differ"
                );
            }
        }
    }
}

/// How a stream is written: the size of each write, and whether a flush follows it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Flushing {
    Never,
    AfterEachWrite,
}

/// Writes `input` through [`write::Encoder`] in writes of `write_bytes`, with a promised
/// size if given, then finishes; the frame and the largest buffers held.
pub(crate) fn write_through_encoder(
    input: &[u8],
    write_bytes: usize,
    parameters: &CompressionParameters,
    pledged_bytes: Option<u64>,
    flushing: Flushing,
) -> (Vec<u8>, usize) {
    let mut encoder = write::Encoder::with_parameters(Vec::new(), parameters);
    encoder.set_pledged_source_size(pledged_bytes).unwrap();
    let mut largest_buffer_bytes = 0;
    for piece in input.chunks(write_bytes) {
        encoder.write_all(piece).unwrap();
        if flushing == Flushing::AfterEachWrite {
            encoder.flush().unwrap();
        }
        largest_buffer_bytes = largest_buffer_bytes.max(encoder.buffer_capacity_bytes());
    }
    (encoder.finish().unwrap(), largest_buffer_bytes)
}

/// Reads the frame of `input` through [`read::Encoder`], the source giving pieces of
/// `source_bytes` and the reads asking `call_bytes`.
pub(crate) fn read_through_encoder(
    input: &[u8],
    pieces: Pieces,
    parameters: &CompressionParameters,
) -> Vec<u8> {
    let source = PieceSource::new(input, pieces.source_bytes);
    let mut encoder = read::Encoder::with_parameters(source, parameters);
    let mut piece = vec![0; pieces.call_bytes];
    let mut frame = Vec::new();
    loop {
        let read_bytes = encoder.read(&mut piece).unwrap();
        if read_bytes == 0 {
            return frame;
        }
        frame.extend_from_slice(&piece[..read_bytes]);
    }
}
