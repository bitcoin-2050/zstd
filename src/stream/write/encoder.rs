// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! An encoder that writes to a destination.

use std::io::{self, Write};

use crate::dictionary_encode::EncoderDictionary;
use crate::encode::CompressionLevel;
use crate::parameters::{CompressionParameter, CompressionParameters, ParameterError};
use crate::stream::encoding::{EncodingEngine, Intake, Step};
use crate::stream::write::AutoFinishEncoder;

/// Compresses what is written to it into frames written to a destination, in a memory bounded
/// by the window (the shape of `zstd::stream::write::Encoder`).
///
/// The frame is the one-shot frame of everything written, whatever the sizes of the
/// writes: [`compress`](crate::compress)'s with the same parameters when the input fits the
/// encoder's buffer or its size was promised ([`Encoder::set_pledged_source_size`]), the
/// same with the content size omitted otherwise. [`Write::flush`] ends the current block
/// (`ZSTD_e_flush`): everything written becomes decodable, and the blocks follow the
/// flushes. [`Encoder::finish`] ends the frame: dropping the encoder without it leaves
/// the frame incomplete, since a drop has nobody to give an error to. [`Encoder::on_finish`]
/// names who receives it, and the drop then ends the frame.
///
/// With a dictionary, every frame starts from it, and is the one-shot frame of
/// [`crate::compress_with_dictionary`] in the same way.
#[derive(Debug)]
pub struct Encoder<'dictionary, W: Write> {
    destination: W,
    engine: EncodingEngine<'dictionary>,
    parameters: CompressionParameters,
    pledged_bytes: Option<u64>,
    /// Whether the end of the last frame is written, at least in the engine, and nothing since.
    is_frame_ended: bool,
}

impl<W: Write> Encoder<'static, W> {
    /// An encoder at `level`, with the defaults of [`CompressionParameters::new`]: the checksum
    /// included, the content size written when known.
    pub fn new(destination: W, level: CompressionLevel) -> Encoder<'static, W> {
        Encoder::with_parameters(destination, &CompressionParameters::new(level))
    }

    /// An encoder with `parameters`.
    pub fn with_parameters(
        destination: W,
        parameters: &CompressionParameters,
    ) -> Encoder<'static, W> {
        Encoder::starting_from(destination, parameters, None)
    }
}

impl<'dictionary, W: Write> Encoder<'dictionary, W> {
    /// An encoder with `parameters` whose frames start from `dictionary`: whoever reads them needs
    /// the same one ([`Decoder::with_dictionary`](super::Decoder::with_dictionary)).
    ///
    /// ```
    /// use std::io::Write;
    ///
    /// use bitcoin2050_zstd::parameters::CompressionParameters;
    /// use bitcoin2050_zstd::stream::write;
    /// use bitcoin2050_zstd::{CompressionLevel, Dictionary, EncoderDictionary};
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let shared = b"height, hash, time, transaction count, size, fees";
    /// let parameters = CompressionParameters::new(CompressionLevel::DEFAULT);
    /// let dictionary = EncoderDictionary::parse(shared)?;
    /// let mut encoder = write::Encoder::with_dictionary(Vec::new(), &parameters, &dictionary);
    /// encoder.write_all(b"height, hash, time, size")?;
    /// let frame = encoder.finish()?;
    ///
    /// let dictionary = Dictionary::parse(shared)?;
    /// let mut decoder = write::Decoder::with_dictionary(Vec::new(), &dictionary);
    /// decoder.write_all(&frame)?;
    /// assert_eq!(decoder.finish()?, b"height, hash, time, size");
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_dictionary(
        destination: W,
        parameters: &CompressionParameters,
        dictionary: &'dictionary EncoderDictionary,
    ) -> Encoder<'dictionary, W> {
        Encoder::starting_from(destination, parameters, Some(dictionary))
    }

    fn starting_from(
        destination: W,
        parameters: &CompressionParameters,
        dictionary: Option<&'dictionary EncoderDictionary>,
    ) -> Encoder<'dictionary, W> {
        Encoder {
            destination,
            engine: EncodingEngine::new(parameters.settings(), dictionary),
            parameters: *parameters,
            pledged_bytes: None,
            is_frame_ended: false,
        }
    }

    /// Sets one parameter of the next frame (`ZSTD_CCtx_setParameter`).
    ///
    /// # Errors
    ///
    /// The [`ParameterError`] of a value out of its range, or
    /// [`ParameterError::FrameInProgress`] once the frame has taken a byte; nothing
    /// changes then.
    pub fn set_parameter(&mut self, parameter: CompressionParameter) -> Result<(), ParameterError> {
        if !self.engine.is_between_frames() {
            return Err(ParameterError::FrameInProgress);
        }
        self.parameters.set(parameter)?;
        self.engine
            .reset_frame(self.parameters.settings(), self.pledged_bytes);
        Ok(())
    }

    /// Promises the next frame's content size (`ZSTD_CCtx_setPledgedSrcSize`): the
    /// frame announces it even when written in many blocks, and [`Encoder::finish`]
    /// refuses a frame of another size. Valid for one frame.
    ///
    /// # Errors
    ///
    /// [`ParameterError::FrameInProgress`] once the frame has taken a byte.
    pub fn set_pledged_source_size(
        &mut self,
        pledged_bytes: Option<u64>,
    ) -> Result<(), ParameterError> {
        if !self.engine.is_between_frames() {
            return Err(ParameterError::FrameInProgress);
        }
        self.pledged_bytes = pledged_bytes;
        self.engine
            .reset_frame(self.parameters.settings(), pledged_bytes);
        Ok(())
    }

    /// The capacity of the buffers that grow with the stream (input and output), in
    /// bytes: bounded by the window and a block, whatever the stream's size. With threads
    /// ([`CompressionParameter::Threads`]), by two jobs more than there are threads and what they
    /// become; with far matches, by their window as well.
    pub fn buffer_capacity_bytes(&self) -> usize {
        self.engine.buffer_capacity_bytes()
    }

    /// The input the encoder holds before it starts a frame: a frame of at most this many bytes
    /// is the one-shot frame with its size known; a longer one starts before its end, with its
    /// size omitted unless promised.
    pub fn input_buffer_bytes(&self) -> usize {
        self.engine.input_buffer_bytes()
    }

    /// The destination.
    pub fn get_ref(&self) -> &W {
        &self.destination
    }

    /// The destination, mutably: writing to it directly mixes its bytes with the frame's.
    pub fn get_mut(&mut self) -> &mut W {
        &mut self.destination
    }

    /// Hands the end of the frame to the drop of the writer: `handler` then receives the destination,
    /// or the error of the end. For the code that takes any writer and drops it once done.
    ///
    /// ```
    /// use std::io::Write;
    ///
    /// use bitcoin2050_zstd::CompressionLevel;
    /// use bitcoin2050_zstd::stream::{decode_all, write::Encoder};
    ///
    /// # fn main() -> std::io::Result<()> {
    /// let mut ended = None;
    /// let encoder = Encoder::new(Vec::new(), CompressionLevel::DEFAULT);
    /// let mut log = encoder.on_finish(|result| ended = Some(result));
    /// log.write_all(b"the last line")?;
    /// drop(log);
    ///
    /// let frame = ended.expect("the drop calls the function")?;
    /// assert_eq!(decode_all(frame.as_slice())?, b"the last line");
    /// # Ok(())
    /// # }
    /// ```
    pub fn on_finish<Handler: FnOnce(io::Result<W>)>(
        self,
        handler: Handler,
    ) -> AutoFinishEncoder<'dictionary, W, Handler> {
        AutoFinishEncoder::new(self, handler)
    }

    /// Ends the frame, writes it out, flushes the destination and gives it back.
    ///
    /// # Errors
    ///
    /// A promised size not reached ([`crate::stream::PledgeError::NotReached`]), or the
    /// destination's error.
    pub fn finish(mut self) -> io::Result<W> {
        self.end_frame()?;
        Ok(self.destination)
    }

    /// [`Encoder::finish`], which gives the encoder back with the error: for a destination that may take
    /// nothing for a while, a connection that never blocks or a full disk. Call it again until it ends.
    /// What is written to it in between starts another frame, after the end of this one.
    ///
    /// # Errors
    ///
    /// Those of [`Encoder::finish`], each with the encoder, in a box for its size.
    pub fn try_finish(mut self) -> Result<W, Box<(Self, io::Error)>> {
        match self.end_frame() {
            Ok(()) => Ok(self.destination),
            Err(error) => Err(Box::new((self, error))),
        }
    }

    /// Writes the end of the frame, from where an earlier call was stopped by the destination.
    fn end_frame(&mut self) -> io::Result<()> {
        write_all_pending(&mut self.engine, &mut self.destination)?;
        while !self.is_frame_ended {
            if self.engine.finish()? == Step::Done {
                self.is_frame_ended = true;
                // The promise was for this frame.
                self.pledged_bytes = None;
            }
            write_all_pending(&mut self.engine, &mut self.destination)?;
        }
        self.destination.flush()
    }
}

impl<W: Write> Write for Encoder<'_, W> {
    /// Takes the start of `data`, the blocks of a full buffer written out a budget of
    /// output at a time.
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        loop {
            write_all_pending(&mut self.engine, &mut self.destination)?;
            match self.engine.write(data)? {
                Intake::Taken(taken_bytes) => {
                    if taken_bytes > 0 {
                        // These bytes are of a frame to end in its turn, whatever became of the one before.
                        self.is_frame_ended = false;
                    }
                    // These bytes are taken: an error would have the caller give them again. What the
                    // destination leaves waits, and the next call says why.
                    write_all_pending(&mut self.engine, &mut self.destination).ok();
                    return Ok(taken_bytes);
                }
                Intake::OutputPending => {}
            }
        }
    }

    /// Ends the current block (`ZSTD_e_flush`), writes it out and flushes the destination.
    fn flush(&mut self) -> io::Result<()> {
        loop {
            let step = self.engine.flush()?;
            write_all_pending(&mut self.engine, &mut self.destination)?;
            if step == Step::Done {
                break;
            }
        }
        self.destination.flush()
    }
}

/// Writes the encoder's pending bytes; a byte counts once the destination has taken it.
fn write_all_pending(
    engine: &mut EncodingEngine<'_>,
    destination: &mut impl Write,
) -> io::Result<()> {
    loop {
        let pending = engine.pending_output();
        if pending.is_empty() {
            return Ok(());
        }
        let written_bytes = match destination.write(pending) {
            Ok(0) => return Err(io::Error::from(io::ErrorKind::WriteZero)),
            Ok(written_bytes) => written_bytes,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        };
        engine.take_output(written_bytes);
    }
}
