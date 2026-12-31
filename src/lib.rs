// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Compress and decompress data in the zstd format ([RFC 8878]), in plain Rust: no C library, no
//! dependency, and safe code but for one line, which asks an x86-64 processor for the functions
//! made for AVX2 and BMI2. It reads what the `zstd` program writes, and the program reads what it
//! writes. It is written from the RFC and follows the methods of the zstd library, whose
//! code is not copied. The comments give the names it uses.
//!
//! Use it when you want zstd and would rather not build C: to cross-compile, to target
//! WebAssembly, or to open files sent by strangers in a language that checks its memory.
//!
//! - In one call: [`compress`] and [`decompress`], or [`Compressor`] and [`Decoder`] to reuse
//!   their memory from one call to the next.
//! - As a stream, in a memory that does not grow with the data: [`stream`].
//! - With a dictionary, for many small messages that look alike: [`compress_with_dictionary`]
//!   and [`train_dictionary`]; their settings are in [`dictionary`].
//! - The size of a frame, without decompressing it: [`frame_info`].
//! - The window, the search and the strategy, one by one, several threads for one frame, and
//!   matches far behind: [`parameters`].
//!
//! Compressed data that is damaged, or made to harm, is refused with a [`DecodeError`], whose
//! parts are in [`error`].
//!
//! Three features, on by default. `compress` and `decompress` leave out half of the crate for the program
//! that needs the other; the reading of what a frame says of itself is there with either. Without
//! `std`, the crate takes `alloc` alone: no reader, no writer and no thread, but every level, the
//! dictionaries, and the streams of [`stream::slices`].
//!
//! [RFC 8878]: https://www.rfc-editor.org/rfc/rfc8878

#![warn(missing_debug_implementations)]
#![cfg_attr(not(any(feature = "std", test)), no_std)]
#![cfg_attr(
    not(all(feature = "compress", feature = "decompress", feature = "std")),
    allow(
        dead_code,
        unreachable_pub,
        reason = "a part of the crate alone leaves unused some of what the parts share"
    )
)]
#![cfg_attr(
    not(feature = "std"),
    allow(
        clippy::arc_with_non_send_sync,
        clippy::unused_self,
        reason = "without the standard library there is one thread, and the pool has none to stop"
    )
)]

extern crate alloc;

#[cfg(not(any(feature = "compress", feature = "decompress")))]
compile_error!("bitcoin2050-zstd needs the feature `compress`, the feature `decompress`, or both");

#[cfg(all(doctest, feature = "compress", feature = "decompress", feature = "std"))]
#[doc = include_str!("../README.md")]
struct ReadmeExamples;

pub mod dictionary;
pub mod error;
pub mod frame_info;
pub mod parameters;
pub mod seekable;
pub mod stream;

mod area_loop;
#[cfg(feature = "compress")]
mod binary_tree;
#[cfg(feature = "compress")]
mod bit_writer;
mod bits;
#[cfg(feature = "compress")]
mod block_literals;
mod block_output;
#[cfg(feature = "compress")]
mod block_partition;
#[cfg(feature = "compress")]
mod block_splitter;
#[cfg(feature = "compress")]
mod cost;
mod decode;
#[cfg(feature = "compress")]
mod dictionary_dmers;
#[cfg(feature = "compress")]
mod dictionary_encode;
#[cfg(feature = "compress")]
mod dictionary_format;
#[cfg(feature = "compress")]
mod dictionary_search;
#[cfg(feature = "compress")]
mod dictionary_segments;
#[cfg(feature = "decompress")]
mod dictionary_set;
#[cfg(feature = "compress")]
mod dictionary_table;
#[cfg(feature = "compress")]
mod dictionary_training;
mod early_bits;
#[cfg(feature = "compress")]
mod encode;
mod execute;
#[cfg(feature = "compress")]
mod fast_match_finder;
mod fse;
#[cfg(feature = "compress")]
mod fse_encode;
mod fused_sequences;
#[cfg(feature = "compress")]
mod history_buffer;
#[cfg(feature = "compress")]
mod history_index;
mod huffman;
#[cfg(feature = "compress")]
mod huffman_encode;
#[cfg(feature = "compress")]
mod kept_memory;
#[cfg(feature = "compress")]
mod lazy_parser;
#[cfg(feature = "compress")]
mod level_parameters;
mod limits;
mod literals;
#[cfg(feature = "compress")]
mod literals_encode;
#[cfg(feature = "compress")]
mod long_distance;
#[cfg(feature = "compress")]
mod match_finder;
#[cfg(feature = "compress")]
mod match_length;
#[cfg(feature = "compress")]
mod optimal_parser;
mod output_area;
#[cfg(feature = "compress")]
mod position_table;
#[cfg(all(target_arch = "x86_64", feature = "std"))]
mod processor;
#[cfg(feature = "compress")]
mod recent_offsets;
#[cfg(feature = "compress")]
mod row_match_finder;
#[cfg(feature = "compress")]
mod row_parser;
mod sequences;
#[cfg(feature = "compress")]
mod sequences_encode;
mod shared;
#[cfg(all(target_arch = "x86_64", feature = "std"))]
mod shared_streams;
#[cfg(feature = "compress")]
mod short_matches;
#[cfg(feature = "compress")]
mod small_tables;
mod step_words;
#[cfg(feature = "compress")]
mod strategy_parser;
#[cfg(feature = "compress")]
mod table_search;
#[cfg(feature = "compress")]
mod tree_walk;
#[cfg(all(target_arch = "x86_64", feature = "std"))]
mod vector_sequences;
mod window;
#[cfg(feature = "compress")]
mod workers;
mod xxhash64;

#[cfg(test)]
mod extreme_bits_vectors;
// The tests of the private parts name the crate as the others do.
#[cfg(test)]
extern crate self as bitcoin2050_zstd;
#[cfg(test)]
#[path = "../tests/internal/mod.rs"]
mod internal_tests;

#[cfg(feature = "decompress")]
pub use decode::{Decoder, FirstFrame, decompress, decompress_against, decompress_to_buffer};
pub use dictionary::Dictionary;
#[cfg(feature = "compress")]
pub use dictionary::{EncoderDictionary, compress_with_dictionary, train_dictionary};
#[cfg(feature = "compress")]
pub use encode::older_version::compress_against;
#[cfg(feature = "compress")]
pub use encode::{
    BufferTooSmall, ChecksumOption, CompressionLevel, Compressor, ContentSizeOption,
    EncoderOptions, LARGEST_LEVEL, LevelOutOfRange, SMALLEST_LEVEL, compress, compress_to_buffer,
};
pub use error::DecodeError;
#[cfg(feature = "decompress")]
pub use limits::{DecoderLimits, LimitExceeded, REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES};
pub use parameters::ParameterError;
#[cfg(feature = "compress")]
pub use parameters::{CompressionParameter, CompressionParameters, compress_with_parameters};
#[cfg(feature = "decompress")]
pub use parameters::{DecompressionParameter, DecompressionParameters};
