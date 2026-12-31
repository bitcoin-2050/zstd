// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! An encoder over a source.

use std::io::{self, Read};

use crate::dictionary_encode::EncoderDictionary;
use crate::encode::CompressionLevel;
use crate::parameters::CompressionParameters;
use crate::stream::INPUT_CHUNK_BYTES;
use crate::stream::encoding::{EncodingEngine, Intake, Step};
use crate::stream::read::read_at_most;

/// Compresses a source as it is read: the bytes read are the frame of everything the
/// source gives, the one-shot frame of it as for [`crate::stream::write::Encoder`], in a
/// memory bounded by the window (the shape of `zstd::stream::read::Encoder`).
#[derive(Debug)]
pub struct Encoder<'dictionary, R> {
    source: R,
    engine: EncodingEngine<'dictionary>,
    /// The last piece read from the source; its bytes from `piece_start` to `piece_end`
    /// are not yet in the frame.
    piece: Vec<u8>,
    piece_start: usize,
    piece_end: usize,
    progress: SourceProgress,
}

/// How far the reading encoder is through its source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SourceProgress {
    /// The source may give more bytes.
    Reading,
    /// The source has ended; the frame's last blocks are being written.
    EndingFrame,
    /// The frame is ended: every later read gives nothing.
    FrameEnded,
}

impl<R: Read> Encoder<'static, R> {
    /// An encoder at `level`, with the defaults of [`CompressionParameters::new`]: the checksum
    /// included, the content size written when known.
    pub fn new(source: R, level: CompressionLevel) -> Encoder<'static, R> {
        Encoder::with_parameters(source, &CompressionParameters::new(level))
    }

    /// An encoder with `parameters`.
    pub fn with_parameters(source: R, parameters: &CompressionParameters) -> Encoder<'static, R> {
        Encoder::starting_from(source, parameters, None)
    }
}

impl<'dictionary, R: Read> Encoder<'dictionary, R> {
    /// An encoder with `parameters` whose frame starts from `dictionary`: whoever reads it needs
    /// the same one ([`Decoder::with_dictionary`](super::Decoder::with_dictionary)).
    pub fn with_dictionary(
        source: R,
        parameters: &CompressionParameters,
        dictionary: &'dictionary EncoderDictionary,
    ) -> Encoder<'dictionary, R> {
        Encoder::starting_from(source, parameters, Some(dictionary))
    }

    fn starting_from(
        source: R,
        parameters: &CompressionParameters,
        dictionary: Option<&'dictionary EncoderDictionary>,
    ) -> Encoder<'dictionary, R> {
        Encoder {
            source,
            engine: EncodingEngine::new(parameters.settings(), dictionary),
            piece: vec![0; INPUT_CHUNK_BYTES],
            piece_start: 0,
            piece_end: 0,
            progress: SourceProgress::Reading,
        }
    }

    /// The source.
    pub fn get_ref(&self) -> &R {
        &self.source
    }

    /// The source, mutably: reading from it directly takes bytes from the frame.
    pub fn get_mut(&mut self) -> &mut R {
        &mut self.source
    }

    /// Gives the source back.
    pub fn finish(self) -> R {
        self.source
    }

    /// Moves the frame on by one call of the encoder: the rest of the last piece into
    /// the frame, a new piece read from the source when that one is all in, or the
    /// frame's end once the source has ended. A call stops as soon as output is
    /// pending.
    fn compress_next(&mut self) -> io::Result<()> {
        match self.progress {
            SourceProgress::Reading => self.take_from_source(),
            SourceProgress::EndingFrame => self.end_frame(),
            SourceProgress::FrameEnded => Ok(()),
        }
    }

    /// Gives the rest of the last piece to the frame, reading the next piece first if
    /// that one is all in; a read of zero bytes ends the frame.
    fn take_from_source(&mut self) -> io::Result<()> {
        if self.piece_start == self.piece_end {
            let read_bytes = read_at_most(&mut self.source, &mut self.piece)?;
            if read_bytes == 0 {
                self.progress = SourceProgress::EndingFrame;
                return self.end_frame();
            }
            self.piece_start = 0;
            self.piece_end = read_bytes;
        }
        while self.piece_start < self.piece_end {
            let remaining = self
                .piece
                .get(self.piece_start..self.piece_end)
                .unwrap_or_default();
            match self.engine.write(remaining)? {
                Intake::Taken(taken_bytes) => self.piece_start += taken_bytes,
                Intake::OutputPending => return Ok(()),
            }
        }
        Ok(())
    }

    /// One call towards the frame's end; the frame is ended once its last block is out.
    fn end_frame(&mut self) -> io::Result<()> {
        if self.engine.finish()? == Step::Done {
            self.progress = SourceProgress::FrameEnded;
        }
        Ok(())
    }
}

impl<R: Read> Read for Encoder<'_, R> {
    fn read(&mut self, destination: &mut [u8]) -> io::Result<usize> {
        if destination.is_empty() {
            return Ok(0);
        }
        while self.engine.pending_output().is_empty() {
            if self.progress == SourceProgress::FrameEnded {
                return Ok(0);
            }
            self.compress_next()?;
        }
        let pending = self.engine.pending_output();
        let copied_bytes = pending.len().min(destination.len());
        let (Some(copied), Some(slot)) = (
            pending.get(..copied_bytes),
            destination.get_mut(..copied_bytes),
        ) else {
            return Ok(0);
        };
        slot.copy_from_slice(copied);
        self.engine.take_output(copied_bytes);
        Ok(copied_bytes)
    }
}
