// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The five implementations behind the same two calls: compress a file into a buffer, and
//! decompress a frame into a buffer. Each keeps its working memory from one file to the next,
//! runs on the calling thread, and writes no checksum: ours, `zrip` and the C library are told so,
//! `mzstd` writes none unless it is asked, and `ruzstd` is built without its own.

use std::ops::RangeInclusive;

use bitcoin2050_zstd::{
    ChecksumOption, CompressionLevel, Compressor, Decoder, DecoderLimits, EncoderOptions,
    REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES,
};
use ruzstd::decoding::FrameDecoder;
use ruzstd::encoding::{CompressionLevel as RuzstdLevel, FrameCompressor};

/// Compresses the first argument into the second, and returns the length of the frame.
pub(crate) type Compress = Box<dyn FnMut(&[u8], &mut [u8]) -> usize>;
/// Decompresses the first argument into the second, and returns the length of the content.
pub(crate) type Decompress = Box<dyn FnMut(&[u8], &mut [u8]) -> usize>;

/// The implementations compared, in the order of the columns: those in Rust, then the C library.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Side {
    ThisCrate,
    Mzstd,
    Zrip,
    Ruzstd,
    Reference,
}

impl Side {
    pub(crate) const ALL: [Side; 5] = [
        Side::ThisCrate,
        Side::Mzstd,
        Side::Zrip,
        Side::Ruzstd,
        Side::Reference,
    ];

    pub(crate) fn name(self) -> &'static str {
        match self {
            Side::ThisCrate => "This crate",
            Side::Mzstd => "mzstd",
            Side::Zrip => "zrip",
            Side::Ruzstd => "ruzstd",
            Side::Reference => "C library",
        }
    }

    /// None when this side does not write `level`.
    pub(crate) fn compressor(self, level: i32) -> Option<Compress> {
        match self {
            Side::ThisCrate => Some(our_compressor(level)),
            Side::Mzstd => Some(mzstd_compressor(level)),
            Side::Zrip => ZRIP_LEVELS.contains(&level).then(|| zrip_compressor(level)),
            Side::Ruzstd => (level == RUZSTD_LEVEL).then(ruzstd_compressor),
            Side::Reference => Some(c_compressor(level)),
        }
    }

    pub(crate) fn decompressor(self) -> Decompress {
        match self {
            Side::ThisCrate => our_decompressor(),
            Side::Mzstd => mzstd_decompressor(),
            Side::Zrip => zrip_decompressor(),
            Side::Ruzstd => ruzstd_decompressor(),
            Side::Reference => c_decompressor(),
        }
    }
}

pub(crate) fn our_compressor(level: i32) -> Compress {
    let options = EncoderOptions::new(CompressionLevel::new(level).unwrap())
        .with_checksum(ChecksumOption::Omitted);
    let mut compressor = Compressor::new(options);
    Box::new(move |content, frame| compressor.compress_to_buffer(content, frame).unwrap())
}

pub(crate) fn c_compressor(level: i32) -> Compress {
    let mut compressor = zstd::bulk::Compressor::new(level).unwrap();
    compressor.include_checksum(false).unwrap();
    Box::new(move |content, frame| compressor.compress_to_buffer(content, frame).unwrap())
}

/// Its defaults write no checksum and keep every buffer.
fn mzstd_compressor(level: i32) -> Compress {
    let level = mzstd::Level::try_from(level).unwrap();
    let config = mzstd::EncoderConfig::default().with_level(level);
    let mut compressor = mzstd::Compressor::new(config).unwrap();
    Box::new(move |content, frame| compressor.compress_to_slice(content, frame).unwrap())
}

/// The levels `zrip` writes.
pub(crate) const ZRIP_LEVELS: RangeInclusive<i32> = zrip::MIN_LEVEL..=zrip::MAX_LEVEL;

fn zrip_compressor(level: i32) -> Compress {
    let mut context = zrip::CompressContext::new(level).unwrap();
    context.set_content_checksum(false);
    Box::new(move |content, frame| context.compress_into(content, frame).unwrap())
}

/// The one level `ruzstd` writes, `Fastest`: its documentation compares it to this level of zstd.
pub(crate) const RUZSTD_LEVEL: i32 = 1;

pub(crate) fn ruzstd_compressor() -> Compress {
    Box::new(move |content, frame| {
        let mut compressor = FrameCompressor::new(RuzstdLevel::Fastest);
        let mut unwritten = &mut *frame;
        compressor.set_source(content);
        compressor.set_drain(&mut unwritten);
        compressor.compress();
        drop(compressor);
        let unwritten_bytes = unwritten.len();
        frame.len() - unwritten_bytes
    })
}

fn our_decompressor() -> Decompress {
    let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, u64::MAX);
    let mut decoder = Decoder::new(limits);
    Box::new(move |frame, content| decoder.decompress_to_buffer(frame, None, content).unwrap())
}

fn c_decompressor() -> Decompress {
    let mut decompressor = zstd::bulk::Decompressor::new().unwrap();
    Box::new(move |frame, content| decompressor.decompress_to_buffer(frame, content).unwrap())
}

fn ruzstd_decompressor() -> Decompress {
    let mut decoder = FrameDecoder::new();
    Box::new(move |frame, content| decoder.decode_all(frame, content).unwrap())
}

fn mzstd_decompressor() -> Decompress {
    let mut decompressor = mzstd::Decompressor::default();
    Box::new(move |frame, content| decompressor.decompress_to_slice(frame, content).unwrap())
}

fn zrip_decompressor() -> Decompress {
    let mut context = zrip::DecompressContext::new();
    Box::new(move |frame, content| context.decompress_to_slice(frame, content).unwrap())
}

/// Every side, in the order of the columns.
pub(crate) fn decompressors() -> [Decompress; Side::ALL.len()] {
    Side::ALL.map(Side::decompressor)
}
