// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Streaming without a reader or a writer (the shape of the `zstd` crate's
//! `stream::raw`, and of libzstd's `ZSTD_compressStream2` and `ZSTD_decompressStream`):
//! the caller hands input and an output slice to each call and learns how much of each
//! was used. This is what an asynchronous adapter, which owns its own buffers, builds on.
//!
//! These are the encoder and the decoder of [`crate::stream::slices`], their errors carried by an
//! [`std::io::Error`].

#[cfg(feature = "decompress")]
mod decoder;
#[cfg(feature = "compress")]
mod encoder;

#[cfg(feature = "decompress")]
pub use decoder::Decoder;
#[cfg(feature = "compress")]
pub use encoder::Encoder;

pub use crate::stream::slices::{Completion, EndStatus, Status};
