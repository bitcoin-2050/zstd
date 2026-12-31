// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! What the crate does where an address has 32 bits, as in a web page: every level, every way in and out.
//!
//! `cargo build --release --target wasm32-unknown-unknown && node check.mjs`

use std::io::{Read, Write};

use bitcoin2050_zstd::dictionary::{TrainingMethod, TrainingOptions, TrainingSamples};
use bitcoin2050_zstd::seekable;
use bitcoin2050_zstd::stream::{decode_all, encode_all, write::Encoder};
use bitcoin2050_zstd::{
    CompressionLevel, CompressionParameter, CompressionParameters, DecoderLimits, Dictionary,
    EncoderDictionary, EncoderOptions, compress, compress_against, compress_with_dictionary,
    compress_with_parameters, decompress, decompress_against, train_dictionary,
};

type Failure = Box<dyn std::error::Error>;

const WORDS: [&str; 8] = [
    "the ",
    "log ",
    "of ",
    "a server ",
    "that ",
    "waits ",
    "again\n",
    "and ",
];

/// Words in no order, then hexadecimal, then a copy of a part of both from far, then zeros.
fn content_of(words: u32) -> Vec<u8> {
    let mut state = 2_050_u32;
    let mut draw = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        state >> 16
    };
    let mut content = Vec::new();
    for _ in 0..words {
        content.extend_from_slice(WORDS[draw() as usize % WORDS.len()].as_bytes());
    }
    for _ in 0..words {
        content.extend_from_slice(format!("{:04x}", draw()).as_bytes());
    }
    let part = content[content.len() / 7..content.len() / 3].to_vec();
    content.extend(part);
    content.resize(content.len() + words as usize, 0);
    content
}

/// Every way of writing `content` at `level`, opened again.
fn round_trips(content: &[u8], level: i32) -> Result<bool, Failure> {
    let level = CompressionLevel::new(level)?;
    let limits = DecoderLimits::for_output(1 << 28);
    let mut parameters = CompressionParameters::new(level);
    let in_memory = compress(content, &EncoderOptions::new(level));
    let mut is_same = decompress(&in_memory, &limits, None)? == content;
    is_same &= decode_all(encode_all(content, level)?.as_slice())? == content;

    let mut encoder = Encoder::with_parameters(Vec::new(), &parameters);
    for piece in content.chunks(1_009) {
        encoder.write_all(piece)?;
    }
    is_same &= decode_all(encoder.finish()?.as_slice())? == content;

    let older = &content[content.len() / 5..];
    let update = compress_against(content, older, &parameters);
    is_same &= decompress_against(&update, older, &limits)? == content;

    parameters.set(CompressionParameter::Threads(std::num::NonZeroUsize::new(
        4,
    )))?;
    parameters.set(CompressionParameter::LongDistance(Some(24)))?;
    let by_jobs = compress_with_parameters(content, &parameters);
    is_same &= decompress(&by_jobs, &limits, None)? == content;

    let mut writer = seekable::Writer::new(Vec::new(), level);
    writer.write_all(content)?;
    let mut opened = Vec::new();
    seekable::Reader::new(std::io::Cursor::new(writer.finish()?))?.read_to_end(&mut opened)?;
    Ok(is_same && opened == content)
}

/// Messages after a dictionary trained here, where no thread can be started.
fn dictionary_round_trips() -> Result<bool, Failure> {
    let messages: Vec<Vec<u8>> = (0..400)
        .map(|user| format!("user {user} logged in\n").into_bytes())
        .collect();
    let samples: Vec<&[u8]> = messages.iter().map(Vec::as_slice).collect();
    let samples = TrainingSamples::new(&samples)?;
    let trained = train_dictionary(
        &samples,
        TrainingMethod::fast_cover(),
        TrainingOptions::new(),
    )?;
    let (writes, reads) = (
        EncoderDictionary::parse(&trained.bytes)?,
        Dictionary::parse(&trained.bytes)?,
    );
    let packed = compress_with_dictionary(&messages[7], &EncoderOptions::default(), &writes);
    Ok(decompress(&packed, &DecoderLimits::for_output(1 << 20), Some(&reads))? == messages[7])
}

/// 1 when every way gives back what it was given, at this level and for so many words.
#[unsafe(no_mangle)]
pub extern "C" fn is_right(words: u32, level: i32) -> u32 {
    u32::from(round_trips(&content_of(words), level).unwrap_or(false))
}

/// The same with a dictionary.
#[unsafe(no_mangle)]
pub extern "C" fn is_dictionary_right() -> u32 {
    u32::from(dictionary_round_trips().unwrap_or(false))
}
