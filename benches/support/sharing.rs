// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! This crate and the C library given threads, and asked for far matches: neither writes a
//! checksum.

use std::num::NonZeroUsize;

use bitcoin2050_zstd::parameters::LARGEST_WINDOW_LOG_MAX;
use bitcoin2050_zstd::{
    ChecksumOption, CompressionLevel, CompressionParameter, CompressionParameters, Compressor,
    Decoder, DecoderLimits,
};

use crate::sides::{Compress, Decompress};

/// What a frame is written with besides its level.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Sharing {
    /// The threads that compress it together; 0 for the calling one, the frame written whole.
    pub(crate) threads: usize,
    /// How far back long matches are searched, as a power of two.
    pub(crate) long_distance: Option<u32>,
}

pub(crate) fn our_compressor(level: i32, sharing: Sharing) -> Compress {
    let mut parameters = CompressionParameters::new(CompressionLevel::new(level).unwrap());
    let threads = NonZeroUsize::new(sharing.threads);
    for parameter in [
        CompressionParameter::Checksum(ChecksumOption::Omitted),
        CompressionParameter::Threads(threads),
        CompressionParameter::LongDistance(sharing.long_distance),
    ] {
        parameters.set(parameter).unwrap();
    }
    let mut compressor = Compressor::with_parameters(&parameters);
    Box::new(move |content, frame| compressor.compress_to_buffer(content, frame).unwrap())
}

pub(crate) fn c_compressor(level: i32, sharing: Sharing) -> Compress {
    let mut compressor = zstd::bulk::Compressor::new(level).unwrap();
    compressor.include_checksum(false).unwrap();
    let threads = u32::try_from(sharing.threads).unwrap();
    compressor.multithread(threads).unwrap();
    if let Some(window_log) = sharing.long_distance {
        compressor.long_distance_matching(true).unwrap();
        compressor.window_log(window_log).unwrap();
    }
    Box::new(move |content, frame| compressor.compress_to_buffer(content, frame).unwrap())
}

/// Our decompressor and the C library's, told to read the largest windows.
pub(crate) fn decompressors() -> [Decompress; 2] {
    let limits = DecoderLimits::new(1 << LARGEST_WINDOW_LOG_MAX, u64::MAX);
    let mut decoder = Decoder::new(limits);
    let ours = move |frame: &[u8], content: &mut [u8]| {
        decoder.decompress_to_buffer(frame, None, content).unwrap()
    };
    let mut c_decompressor = zstd::bulk::Decompressor::new().unwrap();
    c_decompressor
        .window_log_max(LARGEST_WINDOW_LOG_MAX)
        .unwrap();
    let c_library = move |frame: &[u8], content: &mut [u8]| {
        c_decompressor.decompress_to_buffer(frame, content).unwrap()
    };
    [Box::new(ours), Box::new(c_library)]
}
