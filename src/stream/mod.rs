// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Streaming compression and decompression through [`std::io::Read`] and [`std::io::Write`], in
//! a memory bounded by the window, with the shape of the `zstd` crate's `stream` module:
//! [`write::Encoder`], [`read::Encoder`], [`read::Decoder`], [`write::Decoder`],
//! [`encode_all`], [`copy_encode`], [`decode_all`], [`copy_decode`]; and without a reader or a
//! writer, [`raw::Encoder`] and [`raw::Decoder`], which take input and output slices
//! (`ZSTD_compressStream2`, `ZSTD_decompressStream`). Without the feature `std`, those of
//! [`slices`] do the same with errors of their own.
//!
//! A stream is the one-shot path cut in pieces: the bytes a streaming decoder gives are
//! exactly those of [`decompress`](crate::decompress), and its refusals are the same, variant
//! and values (module `decoding`); the frame a streaming encoder writes is exactly one of
//! [`compress`](crate::compress), whatever the sizes of the writes (module `encoding`).

#[cfg(feature = "decompress")]
mod decoding;
#[cfg(feature = "compress")]
mod encoding;
#[cfg(feature = "std")]
pub mod raw;
#[cfg(feature = "std")]
pub mod read;
#[cfg(test)]
mod ring_tests;
pub mod slices;
#[cfg(feature = "compress")]
mod threaded;
#[cfg(feature = "std")]
pub mod write;

#[cfg(feature = "std")]
use alloc::vec::Vec;
#[cfg(all(feature = "decompress", feature = "std"))]
use std::io::BufRead;
#[cfg(feature = "std")]
use std::io::{self, Read, Write};

use crate::decode::BLOCK_HEADER_BYTES;
#[cfg(all(feature = "decompress", feature = "std"))]
use crate::decode::DecodeError;
#[cfg(all(feature = "compress", feature = "std"))]
use crate::encode::CompressionLevel;

#[cfg(feature = "compress")]
pub use encoding::{EncodeError, PledgeError};
#[cfg(feature = "compress")]
pub use threaded::ThreadPanicked;

/// The input asked for at once: a largest block and its header, the C library's
/// recommended input size (`zstd@5a241e6 lib/decompress/zstd_decompress.c`,
/// `ZSTD_DStreamInSize`: `ZSTD_BLOCKSIZE_MAX + ZSTD_blockHeaderSize`).
const INPUT_CHUNK_BYTES: usize = LARGEST_BLOCK_BYTES + BLOCK_HEADER_BYTES;

/// A largest block, 128 KiB (`window::LARGEST_BLOCK_SIZE_BYTES`, RFC 8878 3.1.1.2), as a
/// byte count; a test ties the two.
const LARGEST_BLOCK_BYTES: usize = 128 << 10;

/// Compresses everything `source` gives into one frame at `level`, as
/// `zstd::stream::encode_all`, and ends it with a checksum, which that one leaves out: a
/// damage is then an error when the frame is decompressed.
///
/// # Errors
///
/// The source's error.
#[cfg(all(feature = "compress", feature = "std"))]
pub fn encode_all<R: Read>(source: R, level: CompressionLevel) -> io::Result<Vec<u8>> {
    let mut frame = Vec::new();
    copy_encode(source, &mut frame, level)?;
    Ok(frame)
}

/// Compresses everything `source` gives into one frame at `level`, written to
/// `destination`, as `zstd::stream::copy_encode`, and ends it with a checksum as
/// [`encode_all`] does.
///
/// # Errors
///
/// The source's or the destination's error.
#[cfg(all(feature = "compress", feature = "std"))]
pub fn copy_encode<R: Read, W: Write>(
    mut source: R,
    destination: W,
    level: CompressionLevel,
) -> io::Result<()> {
    let mut encoder = write::Encoder::new(destination, level);
    io::copy(&mut source, &mut encoder)?;
    encoder.finish()?;
    Ok(())
}

/// The promise an [`io::Error`] of a streaming encoder says was broken, if it says one.
#[cfg(all(feature = "compress", feature = "std"))]
#[must_use]
pub fn pledge_refusal_of(error: &io::Error) -> Option<&PledgeError> {
    error.get_ref()?.downcast_ref::<PledgeError>()
}

/// The panic of a thread an [`io::Error`] of a streaming encoder carries, if it carries one.
#[cfg(all(feature = "compress", feature = "std"))]
#[must_use]
pub fn thread_panic_of(error: &io::Error) -> Option<&ThreadPanicked> {
    error.get_ref()?.downcast_ref::<ThreadPanicked>()
}

/// Decompresses everything `source` gives, with the C library's default limits (windows
/// up to `2^27` bytes, no output limit), as `zstd::stream::decode_all`.
///
/// # Errors
///
/// The source's error, or the refusal of the input (see [`refusal_of`]).
#[cfg(all(feature = "decompress", feature = "std"))]
pub fn decode_all<R: Read>(source: R) -> io::Result<Vec<u8>> {
    let mut decoder = read::Decoder::new(source);
    let mut output = Vec::new();
    decoder.read_to_end(&mut output)?;
    Ok(output)
}

/// Decompresses everything `source` gives into `destination`, as
/// `zstd::stream::copy_decode`; each decoded block is written straight from the
/// decoder's buffer.
///
/// # Errors
///
/// The source's or the destination's error, or the refusal of the input (see
/// [`refusal_of`]).
#[cfg(all(feature = "decompress", feature = "std"))]
pub fn copy_decode<R: Read, W: Write>(source: R, mut destination: W) -> io::Result<()> {
    let mut decoder = read::Decoder::new(source);
    loop {
        let pending = decoder.fill_buf()?;
        if pending.is_empty() {
            return Ok(());
        }
        let pending_bytes = pending.len();
        destination.write_all(pending)?;
        decoder.consume(pending_bytes);
    }
}

/// The decoder's refusal an [`io::Error`] carries, if it carries one (an error of the
/// source or the destination carries none). It is found under the error of a library that read from
/// the decoder too, `tar` for example, as long as that one gives its cause.
#[cfg(all(feature = "decompress", feature = "std"))]
#[must_use]
pub fn refusal_of(error: &io::Error) -> Option<&DecodeError> {
    let mut cause: Option<&(dyn core::error::Error + 'static)> = Some(error);
    while let Some(current) = cause {
        if let Some(refusal) = current.downcast_ref::<DecodeError>() {
            return Some(refusal);
        }
        // The source of an `io::Error` is that of the error it carries: that one would be passed over.
        cause = match current.downcast_ref::<io::Error>().map(io::Error::get_ref) {
            Some(carried) => carried.map(|carried| carried as &(dyn core::error::Error + 'static)),
            None => current.source(),
        };
    }
    None
}

/// A refusal as an [`io::Error`] of kind [`io::ErrorKind::InvalidData`].
#[cfg(all(feature = "decompress", feature = "std"))]
pub(crate) fn refusal_as_io_error(refusal: DecodeError) -> io::Error {
    refusal.into()
}

/// Gives an [`io::Error`] of this kind for each of these errors, so that `?` works in a function that
/// returns [`io::Result`].
#[cfg(feature = "std")]
macro_rules! into_io_error {
    ($($error:ty => $kind:ident,)+) => {$(
        impl From<$error> for io::Error {
            fn from(error: $error) -> io::Error {
                io::Error::new(io::ErrorKind::$kind, error)
            }
        }
    )+};
}

#[cfg(feature = "std")]
into_io_error! {
    crate::parameters::ParameterError => InvalidInput,
}
#[cfg(all(feature = "compress", feature = "std"))]
into_io_error! {
    crate::LevelOutOfRange => InvalidInput,
    crate::dictionary::TrainingError => InvalidInput,
}
#[cfg(all(feature = "decompress", feature = "std"))]
into_io_error! {
    DecodeError => InvalidData,
    crate::dictionary::DictionaryError => InvalidData,
    crate::dictionary::DictionarySetError => InvalidData,
}
