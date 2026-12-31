// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Adapters over a destination written with [`std::io::Write`]: [`Encoder`] writes the frames
//! of what is written to it, [`Decoder`] its decompressed bytes (the shape of
//! `zstd::stream::write`).

#[cfg(feature = "compress")]
mod auto_finish;
#[cfg(feature = "decompress")]
mod decoder;
#[cfg(feature = "compress")]
mod encoder;

#[cfg(feature = "compress")]
pub use auto_finish::AutoFinishEncoder;
#[cfg(feature = "decompress")]
pub use decoder::Decoder;
#[cfg(feature = "compress")]
pub use encoder::Encoder;
