// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Streaming over the caller's own slices, with nothing of `std::io`: what a program without the
//! standard library uses, an asynchronous one too. Each call is handed input and an output slice, and
//! says how much of each it used.
//!
//! Both are the same cores as the `Read` and `Write` adapters: the frame [`Encoder`] writes is
//! the one-shot frame of everything given, whatever the sizes of the slices, and the bytes
//! [`Decoder`] gives are those of [`decompress`](crate::decompress), refusals included. Output not
//! yet taken waits in the engine for the next call.
//!
//! ```
//! use bitcoin2050_zstd::stream::slices::{Completion, Decoder, Encoder};
//! use bitcoin2050_zstd::{CompressionLevel, DecodeError};
//!
//! # fn main() -> Result<(), Box<dyn core::error::Error>> {
//! let mut frame = [0; 64];
//! let mut encoder = Encoder::new(CompressionLevel::DEFAULT);
//! let taken = encoder.run(b"a line", &mut frame)?;
//! assert_eq!(taken.bytes_read, 6);
//! let end = encoder.finish(&mut frame[taken.bytes_written..])?;
//! assert_eq!(end.completion, Completion::Complete);
//! let frame_bytes = taken.bytes_written + end.bytes_written;
//!
//! let mut line = [0; 64];
//! let given = Decoder::new().run(&frame[..frame_bytes], &mut line)?;
//! assert_eq!(&line[..given.bytes_written], b"a line");
//! # Ok(())
//! # }
//! ```

#[cfg(feature = "decompress")]
mod decoder;
#[cfg(feature = "compress")]
mod encoder;

#[cfg(feature = "decompress")]
pub use decoder::Decoder;
#[cfg(feature = "compress")]
pub use encoder::Encoder;

/// What a call used: input bytes taken, output bytes written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Status {
    /// Bytes of the input taken.
    pub bytes_read: usize,
    /// Bytes written at the start of the output slice.
    pub bytes_written: usize,
}

/// Whether a flush, a frame's end or the end of the input is complete.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Completion {
    /// Complete: everything it had to write is in the output slices given so far.
    Complete,
    /// Output is left: call again with room in the output slice.
    Incomplete,
}

/// What a flush, a frame's end or the end of the input wrote.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct EndStatus {
    /// Bytes written at the start of the output slice.
    pub bytes_written: usize,
    /// Whether it is complete.
    pub completion: Completion,
}

/// Copies the start of `pending` into `output`, as much as fits; returns the bytes copied.
fn copy_pending(pending: &[u8], output: &mut [u8]) -> usize {
    let copied_bytes = pending.len().min(output.len());
    let (Some(copied), Some(slot)) = (pending.get(..copied_bytes), output.get_mut(..copied_bytes))
    else {
        return 0;
    };
    slot.copy_from_slice(copied);
    copied_bytes
}

fn complete(bytes_written: usize) -> EndStatus {
    EndStatus {
        bytes_written,
        completion: Completion::Complete,
    }
}

fn incomplete(bytes_written: usize) -> EndStatus {
    EndStatus {
        bytes_written,
        completion: Completion::Incomplete,
    }
}
