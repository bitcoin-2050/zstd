// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! A file that opens in the middle: its content is cut into frames, and a table at its end says where each
//! one is ([the seekable format] of the zstd library). To read a part, only the frames that hold it are
//! decompressed.
//!
//! Whoever does not know the table reads the file as any other: the table is in a frame that the format says to skip,
//! and `zstd -d` gives the whole content.
//!
//! - [`Writer`] compresses what is written to it, and ends the file with its table.
//! - [`Reader`] is a [`std::io::Read`] and a [`std::io::Seek`] over the content.
//! - [`SeekTable`] is the table alone, for a program that reads or writes the frames by itself.
//!
//! [the seekable format]: https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md

#[cfg(all(feature = "decompress", feature = "std"))]
mod reader;
#[cfg(all(feature = "compress", feature = "std"))]
mod several_frames;
mod table;
#[cfg(all(feature = "compress", feature = "std"))]
mod writer;

#[cfg(all(feature = "decompress", feature = "std"))]
pub use reader::{Reader, table_refusal_of};
pub use table::{
    LARGEST_FRAME_CONTENT_BYTES, LARGEST_FRAME_COUNT, SeekTable, SeekTableError, SeekableFrame,
};
#[cfg(all(feature = "compress", feature = "std"))]
pub use writer::{DEFAULT_FRAME_CONTENT_BYTES, Writer};
