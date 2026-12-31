// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! An encoder over slices.

use crate::dictionary_encode::EncoderDictionary;
use crate::encode::CompressionLevel;
use crate::parameters::{CompressionParameters, ParameterError};
use crate::stream::encoding::{EncodeError, EncodingEngine, Intake, Step};
use crate::stream::slices::{Completion, EndStatus, Status, complete, copy_pending, incomplete};

/// Where the encoder is in ending its frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FrameEnd {
    /// The frame is open, or no frame has started.
    Open,
    /// Every block and the checksum are written, and nothing since; [`Encoder::finish`] has not said so
    /// yet: some of them waited for room.
    Written,
}

/// Compresses the input given to [`Encoder::run`] into frames, written to the caller's
/// output slices (`ZSTD_compressStream2` with `ZSTD_e_continue`, `ZSTD_e_flush` and
/// `ZSTD_e_end`).
#[derive(Debug)]
pub struct Encoder<'dictionary> {
    engine: EncodingEngine<'dictionary>,
    parameters: CompressionParameters,
    frame_end: FrameEnd,
}

impl Encoder<'static> {
    /// An encoder at `level`, with the defaults of [`CompressionParameters::new`]: the checksum
    /// included.
    #[must_use]
    pub fn new(level: CompressionLevel) -> Encoder<'static> {
        Encoder::with_parameters(&CompressionParameters::new(level))
    }

    /// An encoder with `parameters`.
    #[must_use]
    pub fn with_parameters(parameters: &CompressionParameters) -> Encoder<'static> {
        Encoder::starting_from(parameters, None)
    }
}

impl<'dictionary> Encoder<'dictionary> {
    /// An encoder with `parameters` whose frames start from `dictionary`: whoever reads them needs
    /// the same one ([`Decoder::with_parameters`](super::Decoder::with_parameters)).
    #[must_use]
    pub fn with_dictionary(
        parameters: &CompressionParameters,
        dictionary: &'dictionary EncoderDictionary,
    ) -> Encoder<'dictionary> {
        Encoder::starting_from(parameters, Some(dictionary))
    }

    fn starting_from(
        parameters: &CompressionParameters,
        dictionary: Option<&'dictionary EncoderDictionary>,
    ) -> Encoder<'dictionary> {
        Encoder {
            engine: EncodingEngine::new(parameters.settings(), dictionary),
            parameters: *parameters,
            frame_end: FrameEnd::Open,
        }
    }

    /// Promises the next frame's content size (`ZSTD_CCtx_setPledgedSrcSize`), as
    /// [`crate::stream::write::Encoder::set_pledged_source_size`]: valid for one frame,
    /// refused by [`Encoder::finish`] when not kept.
    ///
    /// # Errors
    ///
    /// [`ParameterError::FrameInProgress`] once the frame has taken a byte.
    pub fn set_pledged_source_size(
        &mut self,
        pledged_bytes: Option<u64>,
    ) -> Result<(), ParameterError> {
        if !self.engine.is_between_frames() || self.frame_end == FrameEnd::Written {
            return Err(ParameterError::FrameInProgress);
        }
        self.engine
            .reset_frame(self.parameters.settings(), pledged_bytes);
        Ok(())
    }

    /// Takes as much of `input` as it can and writes what is ready to `output`
    /// (`ZSTD_e_continue`). It stops when the input is all taken or the output is full;
    /// the output left waits for the next call. After an [`Encoder::finish`] that had no room for
    /// all of its frame, the rest of that frame is written first, and the input starts the next one.
    ///
    /// # Errors
    ///
    /// A defect of this library reported by the streaming engine; nothing else can fail.
    pub fn run(&mut self, input: &[u8], output: &mut [u8]) -> Result<Status, EncodeError> {
        let mut bytes_written = self.write_pending(output);
        let mut bytes_read = 0;
        while bytes_read < input.len() && self.engine.pending_output().is_empty() {
            let remaining = input.get(bytes_read..).unwrap_or_default();
            if let Intake::Taken(taken_bytes) = self.engine.write(remaining)? {
                bytes_read += taken_bytes;
                // These bytes are of a frame to end in its turn, whatever became of the one before.
                self.frame_end = FrameEnd::Open;
            }
            let room = output.get_mut(bytes_written..).unwrap_or_default();
            bytes_written += self.write_pending(room);
        }
        Ok(Status {
            bytes_read,
            bytes_written,
        })
    }

    /// Ends the current block (`ZSTD_e_flush`): once complete, everything taken so far
    /// is decodable from the output written.
    ///
    /// # Errors
    ///
    /// A defect of this library reported by the streaming engine.
    pub fn flush(&mut self, output: &mut [u8]) -> Result<EndStatus, EncodeError> {
        self.write_until_done(output, EncodingEngine::flush)
    }

    /// Ends the frame (`ZSTD_e_end`): once complete, the frame is whole in the output
    /// written, and the next input starts a new frame. A call with no input since the
    /// last frame writes an empty frame, as the C library's.
    ///
    /// # Errors
    ///
    /// A promised size not reached ([`crate::stream::PledgeError::NotReached`]).
    pub fn finish(&mut self, output: &mut [u8]) -> Result<EndStatus, EncodeError> {
        if self.frame_end == FrameEnd::Written {
            return Ok(self.drain_after_end(output));
        }
        let status = self.write_until_done(output, EncodingEngine::finish)?;
        if status.completion == Completion::Incomplete && self.engine.is_between_frames() {
            self.frame_end = FrameEnd::Written;
        }
        Ok(status)
    }

    /// Writes the output left by a frame ended in an earlier call.
    fn drain_after_end(&mut self, output: &mut [u8]) -> EndStatus {
        let bytes_written = self.write_pending(output);
        if !self.engine.pending_output().is_empty() {
            return incomplete(bytes_written);
        }
        self.frame_end = FrameEnd::Open;
        complete(bytes_written)
    }

    /// Calls `request` on the engine until it is done or the output is full.
    fn write_until_done(
        &mut self,
        output: &mut [u8],
        request: fn(&mut EncodingEngine<'dictionary>) -> Result<Step, EncodeError>,
    ) -> Result<EndStatus, EncodeError> {
        let mut bytes_written = self.write_pending(output);
        while self.engine.pending_output().is_empty() {
            let step = request(&mut self.engine)?;
            let room = output.get_mut(bytes_written..).unwrap_or_default();
            bytes_written += self.write_pending(room);
            if step == Step::Done && self.engine.pending_output().is_empty() {
                return Ok(complete(bytes_written));
            }
        }
        Ok(incomplete(bytes_written))
    }

    /// Copies the engine's pending output into `output`, as much as fits.
    fn write_pending(&mut self, output: &mut [u8]) -> usize {
        let copied_bytes = copy_pending(self.engine.pending_output(), output);
        self.engine.take_output(copied_bytes);
        copied_bytes
    }
}
