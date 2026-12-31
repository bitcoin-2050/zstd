// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! A decoder over slices.

use crate::decode::{DecodeError, Section};
use crate::dictionary::Dictionary;
use crate::parameters::DecompressionParameters;
use crate::stream::INPUT_CHUNK_BYTES;
use crate::stream::decoding::{Advance, DecodingEngine, InputEnd};
use crate::stream::slices::{EndStatus, Status, complete, copy_pending, incomplete};

/// Decompresses the input given to [`Decoder::run`] into the caller's output slices
/// (`ZSTD_decompressStream`), in a memory bounded by the frames' windows.
#[derive(Debug)]
pub struct Decoder<'dictionary> {
    engine: DecodingEngine<'dictionary>,
}

impl Decoder<'static> {
    /// A decoder with the C library's defaults: windows up to `2^27` bytes, no output
    /// limit, no dictionary.
    #[must_use]
    pub fn new() -> Decoder<'static> {
        Decoder::with_parameters(&DecompressionParameters::default(), None)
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
            engine: DecodingEngine::new(parameters, dictionary),
        }
    }

    /// Stops after the first frame (the skippable ones before it are skipped). [`Self::run`] then
    /// takes no byte past it, and [`Self::has_ended`] says when it is whole.
    #[must_use]
    pub fn single_frame(mut self) -> Decoder<'dictionary> {
        self.engine.stop_after_first_frame();
        self
    }

    /// Whether the frame asked for by [`Self::single_frame`] is whole, its checksum verified, and every
    /// byte of it given. Never without it: only [`Self::finish`] knows that no frame follows.
    #[must_use]
    pub fn has_ended(&self) -> bool {
        self.engine.has_first_frame_ended() && self.engine.pending_output().is_empty()
    }

    /// Takes as much of `input` as decoding needs and writes the decoded bytes to
    /// `output`. It stops when the output is full, or when the input is all taken and
    /// decoding waits for more; the output left waits for the next call.
    ///
    /// # Errors
    ///
    /// The refusal of [`decompress`](crate::decompress) for the same input.
    pub fn run(&mut self, input: &[u8], output: &mut [u8]) -> Result<Status, DecodeError> {
        let mut bytes_written = self.write_pending(output);
        let mut bytes_read = 0;
        while self.engine.pending_output().is_empty() {
            let advance = self.engine.advance(InputEnd::NotReached)?;
            match advance {
                Advance::Output => {
                    let room = output.get_mut(bytes_written..).unwrap_or_default();
                    bytes_written += self.write_pending(room);
                }
                Advance::NeedsInput { missing_bytes } if bytes_read < input.len() => {
                    let taken_bytes = (input.len() - bytes_read)
                        .min(INPUT_CHUNK_BYTES)
                        .min(self.engine.input_wanted(missing_bytes));
                    let taken = input.get(bytes_read..bytes_read + taken_bytes);
                    self.engine.push_input(taken.unwrap_or_default());
                    bytes_read += taken_bytes;
                }
                Advance::NeedsInput { .. } | Advance::Finished => break,
            }
        }
        Ok(Status {
            bytes_read,
            bytes_written,
        })
    }

    /// Tells the end of the input and writes what is left: complete once the stream's
    /// last frame is whole and every byte written; a frame cut short is refused.
    ///
    /// # Errors
    ///
    /// The refusal of [`decompress`](crate::decompress) for the input given, a truncation
    /// or an empty input included.
    pub fn finish(&mut self, output: &mut [u8]) -> Result<EndStatus, DecodeError> {
        let mut bytes_written = self.write_pending(output);
        while self.engine.pending_output().is_empty() {
            let advance = self.engine.advance(InputEnd::Reached)?;
            let room = output.get_mut(bytes_written..).unwrap_or_default();
            bytes_written += self.write_pending(room);
            match advance {
                Advance::Output => {}
                Advance::Finished => return Ok(complete(bytes_written)),
                Advance::NeedsInput { missing_bytes } => {
                    // Not reached: the engine refuses a truncation itself once the input has ended.
                    return Err(DecodeError::Truncated {
                        section: Section::BlockContent,
                        needed_bytes: missing_bytes,
                        available_bytes: 0,
                    });
                }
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
