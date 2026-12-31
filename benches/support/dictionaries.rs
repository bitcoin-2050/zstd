// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The sides of the comparison with a dictionary. Each prepares it once, before the first message, and keeps it
//! with its working memory. `zrip` takes the length of the messages to come, and is told it.

use bitcoin2050_zstd::{
    ChecksumOption, CompressionLevel, Compressor, Decoder, DecoderLimits, Dictionary,
    EncoderDictionary, EncoderOptions, REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES,
};

use crate::sides::{Compress, Decompress, Side, ZRIP_LEVELS};

impl Side {
    /// None when this side does not write `level`, or writes no frame with a dictionary.
    pub(crate) fn compressor_with(
        self,
        level: i32,
        dictionary: &[u8],
        message_bytes: usize,
    ) -> Option<Compress> {
        match self {
            Side::ThisCrate => Some(our_compressor(level, dictionary)),
            Side::Mzstd => Some(mzstd_compressor(level, dictionary)),
            Side::Zrip if ZRIP_LEVELS.contains(&level) => {
                Some(zrip_compressor(level, dictionary, message_bytes))
            }
            Side::Zrip | Side::Ruzstd => None,
            Side::Reference => Some(c_compressor(level, dictionary)),
        }
    }

    pub(crate) fn decompressor_with(self, dictionary: &[u8]) -> Decompress {
        match self {
            Side::ThisCrate => our_decompressor(dictionary),
            Side::Mzstd => mzstd_decompressor(dictionary),
            Side::Zrip => zrip_decompressor(dictionary),
            Side::Ruzstd => ruzstd_decompressor(dictionary),
            Side::Reference => c_decompressor(dictionary),
        }
    }
}

/// With a dictionary this crate writes to a `Vec`: its time holds one copy more than the others'.
fn our_compressor(level: i32, dictionary: &[u8]) -> Compress {
    let options = EncoderOptions::new(CompressionLevel::new(level).unwrap())
        .with_checksum(ChecksumOption::Omitted);
    let mut compressor = Compressor::new(options);
    let dictionary = EncoderDictionary::parse(dictionary).unwrap();
    let mut written = Vec::new();
    Box::new(move |content, frame| {
        compressor.compress_with_dictionary_into(content, &dictionary, &mut written);
        frame[..written.len()].copy_from_slice(&written);
        written.len()
    })
}

fn c_compressor(level: i32, dictionary: &[u8]) -> Compress {
    let mut compressor = zstd::bulk::Compressor::with_dictionary(level, dictionary).unwrap();
    compressor.include_checksum(false).unwrap();
    Box::new(move |content, frame| compressor.compress_to_buffer(content, frame).unwrap())
}

fn mzstd_compressor(level: i32, dictionary: &[u8]) -> Compress {
    let level = mzstd::Level::try_from(level).unwrap();
    let config = mzstd::EncoderConfig::default().with_level(level);
    let dictionary = mzstd::dictionary::DictionaryBuilder::new(dictionary)
        .with_config(config)
        .build()
        .unwrap();
    let mut compressor = mzstd::Compressor::new(config).unwrap();
    Box::new(move |content, frame| {
        let written = compressor.compress_with_dictionary_to_slice(&dictionary, content, frame);
        written.unwrap()
    })
}

fn zrip_compressor(level: i32, dictionary: &[u8], message_bytes: usize) -> Compress {
    let dictionary = zrip::Dictionary::from_bytes(dictionary).unwrap();
    let context = zrip::CompressContext::with_dict_for_size(level, dictionary, message_bytes);
    let mut context = context.unwrap();
    context.set_content_checksum(false);
    Box::new(move |content, frame| context.compress_into(content, frame).unwrap())
}

fn our_decompressor(dictionary: &[u8]) -> Decompress {
    let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, u64::MAX);
    let mut decoder = Decoder::new(limits);
    let dictionary = Dictionary::parse(dictionary).unwrap();
    Box::new(move |frame, content| {
        let written = decoder.decompress_to_buffer(frame, Some(&dictionary), content);
        written.unwrap()
    })
}

fn c_decompressor(dictionary: &[u8]) -> Decompress {
    let mut decompressor = zstd::bulk::Decompressor::with_dictionary(dictionary).unwrap();
    Box::new(move |frame, content| decompressor.decompress_to_buffer(frame, content).unwrap())
}

fn mzstd_decompressor(dictionary: &[u8]) -> Decompress {
    let mut decompressor = mzstd::Decompressor::default();
    let prepared = mzstd::dictionary::DictionaryBuilder::new(dictionary).build();
    let prepared = prepared.unwrap();
    Box::new(move |frame, content| {
        let written = decompressor.decompress_with_dictionary_to_slice(&prepared, frame, content);
        written.unwrap()
    })
}

fn zrip_decompressor(dictionary: &[u8]) -> Decompress {
    let dictionary = zrip::Dictionary::from_bytes(dictionary).unwrap();
    let mut context = zrip::DecompressContext::with_dict(dictionary);
    Box::new(move |frame, content| context.decompress_to_slice(frame, content).unwrap())
}

fn ruzstd_decompressor(dictionary: &[u8]) -> Decompress {
    let mut decoder = ruzstd::decoding::FrameDecoder::new();
    let dictionary = ruzstd::decoding::Dictionary::decode_dict(dictionary).unwrap();
    decoder.add_dict(dictionary).unwrap();
    Box::new(move |frame, content| decoder.decode_all(frame, content).unwrap())
}
