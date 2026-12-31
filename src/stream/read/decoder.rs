// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! A decoder over a source.

use std::io::{self, BufRead, Read};

use crate::dictionary::Dictionary;
use crate::limits::DecoderLimits;
use crate::parameters::{DecompressionParameter, DecompressionParameters, ParameterError};
use crate::stream::decoding::{Advance, DecodingEngine, InputEnd};
use crate::stream::read::read_at_most;
use crate::stream::refusal_as_io_error;

/// Decompresses a source of concatenated frames as it is read, in a memory bounded by the
/// frames' windows (a ring of the window and two blocks, and one input block), not by the
/// source nor the output.
///
/// The bytes read are exactly those of [`decompress`](crate::decompress) on the whole
/// source; where it refuses the source, the reader first gives what it has decoded, then
/// the same [`DecodeError`](crate::DecodeError), carried by an [`io::Error`] of kind
/// [`io::ErrorKind::InvalidData`] ([`crate::stream::refusal_of`] gives it back). An empty
/// source is refused ([`DecodeError::NoFrame`](crate::DecodeError::NoFrame)), as by the `zstd`
/// program. Once refused, every later read gives the refusal again.
///
/// It reads its source in blocks of about 128 KiB and implements [`BufRead`]: a caller
/// that takes the decoded bytes through `fill_buf` copies nothing more.
#[derive(Debug)]
pub struct Decoder<'dictionary, R> {
    source: R,
    engine: DecodingEngine<'dictionary>,
    input_end: InputEnd,
}

impl<R: Read> Decoder<'static, R> {
    /// A decoder with the C library's defaults: windows up to `2^27` bytes, no output
    /// limit, no dictionary.
    pub fn new(source: R) -> Decoder<'static, R> {
        Decoder::with_parameters(source, &DecompressionParameters::default(), None)
    }

    /// A decoder for data sent by a stranger: it refuses a window or an output above `limits`, the output
    /// being that of all the frames together. A size that the frame announces is refused at once; otherwise
    /// the output comes up to the limit, then the refusal.
    pub fn with_limits(source: R, limits: DecoderLimits) -> Decoder<'static, R> {
        Decoder::with_parameters(source, &DecompressionParameters::from(limits), None)
    }
}

impl<'dictionary, R: Read> Decoder<'dictionary, R> {
    /// A decoder of frames made with `dictionary` (frames without a dictionary
    /// identifier also see its content, as in [`decompress`](crate::decompress)).
    pub fn with_dictionary(
        source: R,
        dictionary: &'dictionary Dictionary,
    ) -> Decoder<'dictionary, R> {
        Decoder::with_parameters(
            source,
            &DecompressionParameters::default(),
            Some(dictionary),
        )
    }

    /// A decoder with `parameters` and, if given, a dictionary.
    pub fn with_parameters(
        source: R,
        parameters: &DecompressionParameters,
        dictionary: Option<&'dictionary Dictionary>,
    ) -> Decoder<'dictionary, R> {
        Decoder {
            source,
            engine: DecodingEngine::new(parameters, dictionary),
            input_end: InputEnd::NotReached,
        }
    }

    /// Stops after the first frame (the skippable ones before it are skipped), whatever follows it.
    /// The source is then read by just what the frame needs: once the decoder has given its last
    /// byte, [`Self::finish`] gives the source back where the frame ends.
    ///
    /// Those reads are small, two for each block: a file is better read through a
    /// [`std::io::BufReader`].
    ///
    /// ```
    /// use std::io::Read;
    ///
    /// use bitcoin2050_zstd::CompressionLevel;
    /// use bitcoin2050_zstd::stream::{encode_all, read::Decoder};
    ///
    /// # fn main() -> std::io::Result<()> {
    /// let mut record = encode_all(&b"the header"[..], CompressionLevel::DEFAULT)?;
    /// record.extend_from_slice(b"what is not compressed");
    ///
    /// let mut header = Vec::new();
    /// let mut decoder = Decoder::new(record.as_slice()).single_frame();
    /// decoder.read_to_end(&mut header)?;
    /// assert_eq!(header, b"the header");
    /// assert_eq!(decoder.finish(), b"what is not compressed");
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn single_frame(mut self) -> Decoder<'dictionary, R> {
        self.engine.stop_after_first_frame();
        self
    }

    /// The bytes of the source decoded so far, whole sections of frames only: with
    /// [`Self::single_frame`], all those taken from the source once the frame has ended.
    pub fn compressed_bytes(&self) -> u64 {
        self.engine.decoded_input_bytes()
    }

    /// The capacity of the buffers that grow with the stream (output window, input, block
    /// buffers), in bytes: the largest window read so far and a few blocks (the ring's two, an
    /// input block, the block buffers), whatever the stream's size. The decoder's tables, a
    /// fixed size, come on top.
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

    /// The source.
    pub fn get_ref(&self) -> &R {
        &self.source
    }

    /// The source, mutably: reading from it directly desynchronizes the decoder.
    pub fn get_mut(&mut self) -> &mut R {
        &mut self.source
    }

    /// Gives the source back. Bytes the decoder has read ahead stay with the decoder: with
    /// [`Self::single_frame`], there are none.
    pub fn finish(self) -> R {
        self.source
    }

    /// Reads from the source into the decoder's input, with room for at least the bytes
    /// missing (a largest block and its header when the room is renewed). A read of zero
    /// bytes marks the end of the source.
    fn read_source(&mut self, missing_bytes: usize) -> io::Result<()> {
        let space = self.engine.input_space(missing_bytes);
        let read_bytes = read_at_most(&mut self.source, space)?;
        if read_bytes == 0 {
            self.input_end = InputEnd::Reached;
            return Ok(());
        }
        self.engine.commit_input(read_bytes);
        Ok(())
    }
}

impl<R: Read> BufRead for Decoder<'_, R> {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        while self.engine.pending_output().is_empty() {
            let advance = self
                .engine
                .advance(self.input_end)
                .map_err(refusal_as_io_error)?;
            match advance {
                Advance::Output => {}
                Advance::NeedsInput { missing_bytes } => self.read_source(missing_bytes)?,
                Advance::Finished => break,
            }
        }
        Ok(self.engine.pending_output())
    }

    fn consume(&mut self, amount: usize) {
        self.engine.take_output(amount);
    }
}

impl<R: Read> Read for Decoder<'_, R> {
    fn read(&mut self, destination: &mut [u8]) -> io::Result<usize> {
        if destination.is_empty() {
            return Ok(0);
        }
        let pending = self.fill_buf()?;
        let copied_bytes = pending.len().min(destination.len());
        let (Some(copied), Some(slot)) = (
            pending.get(..copied_bytes),
            destination.get_mut(..copied_bytes),
        ) else {
            return Ok(0);
        };
        slot.copy_from_slice(copied);
        self.consume(copied_bytes);
        Ok(copied_bytes)
    }
}
