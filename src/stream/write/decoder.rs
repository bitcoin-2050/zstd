// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! A decoder that writes to a destination.

use std::io::{self, Write};

use crate::dictionary::Dictionary;
use crate::parameters::{DecompressionParameter, DecompressionParameters, ParameterError};
use crate::stream::INPUT_CHUNK_BYTES;
use crate::stream::decoding::{Advance, DecodingEngine, InputEnd};
use crate::stream::{refusal_as_io_error, refusal_of};

/// Decompresses the frames written to it and writes their bytes to a destination, in a
/// memory bounded by the frames' windows. The bytes written are exactly those of
/// [`decompress`](crate::decompress) on everything written; a refusal is carried as by
/// [`crate::stream::read::Decoder`]. [`Decoder::finish`] tells the end of the input: a
/// frame cut short is refused there.
///
/// A call to `write` takes at most a largest block of input (about 128 KiB) and decodes
/// everything it can before returning. It takes nothing while the destination has not room for
/// what earlier calls gave, and gives the destination's error: behind a connection that never
/// blocks, the input waits with the caller. Once refused, every later call gives the refusal
/// again; the bytes of the call that was refused were taken.
#[derive(Debug)]
pub struct Decoder<'dictionary, W: Write> {
    destination: W,
    engine: DecodingEngine<'dictionary>,
}

impl<W: Write> Decoder<'static, W> {
    /// A decoder with the C library's defaults: windows up to `2^27` bytes, no output
    /// limit, no dictionary.
    pub fn new(destination: W) -> Decoder<'static, W> {
        Decoder::with_parameters(destination, &DecompressionParameters::default(), None)
    }
}

impl<'dictionary, W: Write> Decoder<'dictionary, W> {
    /// A decoder of frames made with `dictionary`.
    pub fn with_dictionary(
        destination: W,
        dictionary: &'dictionary Dictionary,
    ) -> Decoder<'dictionary, W> {
        Decoder::with_parameters(
            destination,
            &DecompressionParameters::default(),
            Some(dictionary),
        )
    }

    /// A decoder with `parameters` and, if given, a dictionary.
    pub fn with_parameters(
        destination: W,
        parameters: &DecompressionParameters,
        dictionary: Option<&'dictionary Dictionary>,
    ) -> Decoder<'dictionary, W> {
        Decoder {
            destination,
            engine: DecodingEngine::new(parameters, dictionary),
        }
    }

    /// The capacity of the buffers that grow with the stream (output window, input, block
    /// buffers), in bytes: at most the largest window read so far plus about four blocks,
    /// whatever the stream's size. The decoder's tables, a fixed size, come on top.
    pub fn buffer_capacity_bytes(&self) -> usize {
        self.engine.buffer_capacity_bytes()
    }

    /// Sets one parameter; it applies from the next frame header read.
    ///
    /// # Errors
    ///
    /// The [`ParameterError`] of a value out of its domain; nothing changes then.
    pub fn set_parameter(
        &mut self,
        parameter: DecompressionParameter,
    ) -> Result<(), ParameterError> {
        self.engine.set_parameter(parameter)
    }

    /// The destination.
    pub fn get_ref(&self) -> &W {
        &self.destination
    }

    /// The destination, mutably: writing to it directly mixes its bytes with the
    /// decoder's.
    pub fn get_mut(&mut self) -> &mut W {
        &mut self.destination
    }

    /// Ends the input: decodes what is left, refuses a frame cut short (or an input with
    /// no frame), flushes the destination and gives it back.
    ///
    /// # Errors
    ///
    /// The decoder's refusal, or the destination's error.
    pub fn finish(mut self) -> io::Result<W> {
        self.end_input()?;
        Ok(self.destination)
    }

    /// [`Decoder::finish`], which gives the decoder back with the error: for a destination that may take
    /// nothing for a while, a connection that never blocks or a full disk. Call it again until it ends.
    ///
    /// # Errors
    ///
    /// Those of [`Decoder::finish`], each with the decoder, in a box for its size.
    pub fn try_finish(mut self) -> Result<W, Box<(Self, io::Error)>> {
        match self.end_input() {
            Ok(()) => Ok(self.destination),
            Err(error) => Err(Box::new((self, error))),
        }
    }

    /// Writes what is left of the input, from where an earlier call was stopped by the destination.
    fn end_input(&mut self) -> io::Result<()> {
        self.decode_available(InputEnd::Reached)?;
        self.destination.flush()
    }

    /// Decodes until more input is needed (or the stream is complete), writing every
    /// decoded byte to the destination.
    fn decode_available(&mut self, input_end: InputEnd) -> io::Result<()> {
        loop {
            self.write_pending_output()?;
            let advance = self
                .engine
                .advance(input_end)
                .map_err(refusal_as_io_error)?;
            match advance {
                Advance::Output => {}
                Advance::NeedsInput { .. } | Advance::Finished => return Ok(()),
            }
        }
    }

    /// Writes the decoded bytes not yet written; a byte counts as written once the
    /// destination has taken it, so that an interrupted call never writes it twice.
    fn write_pending_output(&mut self) -> io::Result<()> {
        loop {
            let pending = self.engine.pending_output();
            if pending.is_empty() {
                return Ok(());
            }
            let written_bytes = match self.destination.write(pending) {
                Ok(0) => return Err(io::Error::from(io::ErrorKind::WriteZero)),
                Ok(written_bytes) => written_bytes,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error),
            };
            self.engine.take_output(written_bytes);
        }
    }
}

impl<W: Write> Write for Decoder<'_, W> {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        // All that was taken before goes out first: what waits is then one piece of input at most, however
        // slow the destination is.
        self.decode_available(InputEnd::NotReached)?;
        let accepted_bytes = data.len().min(INPUT_CHUNK_BYTES);
        let accepted = data.get(..accepted_bytes).unwrap_or_default();
        self.engine.push_input(accepted);
        match self.decode_available(InputEnd::NotReached) {
            // The destination takes nothing more for now, and these bytes are taken: an error would have
            // the caller give them again. What waits is written first by the next call, which says why
            // it cannot.
            Err(error) if refusal_of(&error).is_none() => Ok(accepted_bytes),
            decoded => decoded.map(|()| accepted_bytes),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        self.decode_available(InputEnd::NotReached)?;
        self.destination.flush()
    }
}
