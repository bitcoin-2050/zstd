// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Adapters over a source read with [`std::io::Read`]: [`Decoder`] gives the decompressed bytes
//! of a compressed source, [`Encoder`] the frame of a source (the shape of
//! `zstd::stream::read`).

use std::io::{self, Read};

#[cfg(feature = "decompress")]
mod decoder;
#[cfg(feature = "compress")]
mod encoder;

#[cfg(feature = "decompress")]
pub use decoder::Decoder;
#[cfg(feature = "compress")]
pub use encoder::Encoder;

/// Reads from `source` into `room`. A source that says it gave more than there is room for is refused: the
/// bytes it speaks of are nowhere, and to wait for them would never end.
fn read_at_most(source: &mut impl Read, room: &mut [u8]) -> io::Result<usize> {
    let read_bytes = source.read(room)?;
    if read_bytes > room.len() {
        return Err(io::Error::other(format!(
            "the source says it gave {read_bytes} bytes, with room for {}",
            room.len()
        )));
    }
    Ok(read_bytes)
}
