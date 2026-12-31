// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! An encoder over slices, whose errors are those of `std::io`.

use std::io;

use crate::dictionary_encode::EncoderDictionary;
use crate::encode::CompressionLevel;
use crate::parameters::{CompressionParameters, ParameterError};
use crate::stream::raw::{EndStatus, Status};
use crate::stream::slices;

/// Compresses the input given to [`Encoder::run`] into frames, written to the caller's
/// output slices (`ZSTD_compressStream2` with `ZSTD_e_continue`, `ZSTD_e_flush` and
/// `ZSTD_e_end`).
#[derive(Debug)]
pub struct Encoder<'dictionary> {
    over_slices: slices::Encoder<'dictionary>,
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
        Encoder {
            over_slices: slices::Encoder::with_parameters(parameters),
        }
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
        Encoder {
            over_slices: slices::Encoder::with_dictionary(parameters, dictionary),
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
        self.over_slices.set_pledged_source_size(pledged_bytes)
    }

    /// Takes as much of `input` as it can and writes what is ready to `output`
    /// (`ZSTD_e_continue`). It stops when the input is all taken or the output is full;
    /// the output left waits for the next call. After an [`Encoder::finish`] that had no room for
    /// all of its frame, the rest of that frame is written first, and the input starts the next one.
    ///
    /// # Errors
    ///
    /// A defect of this library reported by the streaming engine; nothing else can fail.
    pub fn run(&mut self, input: &[u8], output: &mut [u8]) -> io::Result<Status> {
        Ok(self.over_slices.run(input, output)?)
    }

    /// Ends the current block (`ZSTD_e_flush`): once complete, everything taken so far
    /// is decodable from the output written.
    ///
    /// # Errors
    ///
    /// A defect of this library reported by the streaming engine.
    pub fn flush(&mut self, output: &mut [u8]) -> io::Result<EndStatus> {
        Ok(self.over_slices.flush(output)?)
    }

    /// Ends the frame (`ZSTD_e_end`): once complete, the frame is whole in the output
    /// written, and the next input starts a new frame. A call with no input since the
    /// last frame writes an empty frame, as the C library's.
    ///
    /// # Errors
    ///
    /// A promised size not reached ([`crate::stream::PledgeError::NotReached`]).
    pub fn finish(&mut self, output: &mut [u8]) -> io::Result<EndStatus> {
        Ok(self.over_slices.finish(output)?)
    }
}
