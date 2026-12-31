// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! A decoder over slices, whose errors are those of `std::io`.

use std::io;

use crate::dictionary::Dictionary;
use crate::parameters::DecompressionParameters;
use crate::stream::raw::{EndStatus, Status};
use crate::stream::{refusal_as_io_error, slices};

/// Decompresses the input given to [`Decoder::run`] into the caller's output slices
/// (`ZSTD_decompressStream`), in a memory bounded by the frames' windows.
#[derive(Debug)]
pub struct Decoder<'dictionary> {
    over_slices: slices::Decoder<'dictionary>,
}

impl Decoder<'static> {
    /// A decoder with the C library's defaults: windows up to `2^27` bytes, no output
    /// limit, no dictionary.
    #[must_use]
    pub fn new() -> Decoder<'static> {
        Decoder {
            over_slices: slices::Decoder::new(),
        }
    }
}

impl Default for Decoder<'static> {
    fn default() -> Decoder<'static> {
        Decoder::new()
    }
}

impl<'dictionary> Decoder<'dictionary> {
    /// A decoder with `parameters` and, if given, a dictionary.
    #[must_use]
    pub fn with_parameters(
        parameters: &DecompressionParameters,
        dictionary: Option<&'dictionary Dictionary>,
    ) -> Decoder<'dictionary> {
        Decoder {
            over_slices: slices::Decoder::with_parameters(parameters, dictionary),
        }
    }

    /// Stops after the first frame (the skippable ones before it are skipped). [`Self::run`] then
    /// takes no byte past it, and [`Self::has_ended`] says when it is whole.
    #[must_use]
    pub fn single_frame(self) -> Decoder<'dictionary> {
        Decoder {
            over_slices: self.over_slices.single_frame(),
        }
    }

    /// Whether the frame asked for by [`Self::single_frame`] is whole, its checksum verified, and every
    /// byte of it given. Never without it: only [`Self::finish`] knows that no frame follows.
    #[must_use]
    pub fn has_ended(&self) -> bool {
        self.over_slices.has_ended()
    }

    /// Takes as much of `input` as decoding needs and writes the decoded bytes to
    /// `output`. It stops when the output is full, or when the input is all taken and
    /// decoding waits for more; the output left waits for the next call.
    ///
    /// # Errors
    ///
    /// The refusal of [`decompress`](crate::decompress) for the same input, carried as by
    /// the `Read` adapter ([`crate::stream::refusal_of`] gives it back).
    pub fn run(&mut self, input: &[u8], output: &mut [u8]) -> io::Result<Status> {
        self.over_slices
            .run(input, output)
            .map_err(refusal_as_io_error)
    }

    /// Tells the end of the input and writes what is left: complete once the stream's
    /// last frame is whole and every byte written; a frame cut short is refused.
    ///
    /// # Errors
    ///
    /// The refusal of [`decompress`](crate::decompress) for the input given, a truncation
    /// or an empty input included.
    pub fn finish(&mut self, output: &mut [u8]) -> io::Result<EndStatus> {
        self.over_slices.finish(output).map_err(refusal_as_io_error)
    }
}
