// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! An encoder that ends its frame when it is dropped, for the code that only holds a writer and
//! never says when it has written the last byte.

use std::fmt;
use std::io::{self, Write};
use std::thread;

use crate::stream::write::Encoder;

/// A [`write::Encoder`](Encoder) that ends its frame when it is dropped, and gives what came of it to
/// a function: the destination, or the error of the end. Made by [`Encoder::on_finish`].
///
/// A drop has nobody to return an error to, so the function is asked for: without it, a full disk
/// would leave half a frame and no word of it.
///
/// Dropped by a panic of its thread, it leaves the frame open, and says so to the function: ended, the
/// frame would pass a content cut short for a whole one.
pub struct AutoFinishEncoder<'dictionary, W: Write, Handler: FnOnce(io::Result<W>)> {
    /// Taken by [`Self::finish`] and by the drop, and there until then.
    open: Option<OpenFrame<'dictionary, W, Handler>>,
}

struct OpenFrame<'dictionary, W: Write, Handler> {
    encoder: Encoder<'dictionary, W>,
    handler: Handler,
}

impl<'dictionary, W: Write, Handler: FnOnce(io::Result<W>)>
    AutoFinishEncoder<'dictionary, W, Handler>
{
    pub(crate) fn new(
        encoder: Encoder<'dictionary, W>,
        handler: Handler,
    ) -> AutoFinishEncoder<'dictionary, W, Handler> {
        AutoFinishEncoder {
            open: Some(OpenFrame { encoder, handler }),
        }
    }

    /// Ends the frame now, as [`Encoder::finish`]: the result comes back here, and the function is not
    /// called.
    ///
    /// # Errors
    ///
    /// Those of [`Encoder::finish`].
    pub fn finish(mut self) -> io::Result<W> {
        match self.open.take() {
            Some(OpenFrame { encoder, .. }) => encoder.finish(),
            None => Err(already_ended()),
        }
    }

    fn encoder(&mut self) -> io::Result<&mut Encoder<'dictionary, W>> {
        match &mut self.open {
            Some(OpenFrame { encoder, .. }) => Ok(encoder),
            None => Err(already_ended()),
        }
    }
}

/// Never given: only what consumes the encoder takes its frame.
fn already_ended() -> io::Error {
    io::Error::other("the frame of this encoder has already ended")
}

impl<W: Write, Handler: FnOnce(io::Result<W>)> Write for AutoFinishEncoder<'_, W, Handler> {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        self.encoder()?.write(data)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.encoder()?.flush()
    }
}

impl<W: Write, Handler: FnOnce(io::Result<W>)> Drop for AutoFinishEncoder<'_, W, Handler> {
    fn drop(&mut self) {
        let Some(OpenFrame { encoder, handler }) = self.open.take() else {
            return;
        };
        let result = if thread::panicking() {
            let reason = "the frame is left open: its thread panicked before the last byte";
            Err(io::Error::other(reason))
        } else {
            encoder.finish()
        };
        handler(result);
    }
}

impl<W: Write + fmt::Debug, Handler: FnOnce(io::Result<W>)> fmt::Debug
    for AutoFinishEncoder<'_, W, Handler>
{
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let encoder = self.open.as_ref().map(|open| &open.encoder);
        formatter
            .debug_struct("AutoFinishEncoder")
            .field("encoder", &encoder)
            .finish_non_exhaustive()
    }
}
