// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! What the dictionary targets share: the committed dictionaries (and the files the
//! reference reads them from), the levels an input chooses from, and the round trip of
//! a frame compressed with a dictionary through our decoder.

use bitcoin2050_zstd::dictionary::DictionaryIdOption;
use bitcoin2050_zstd::parameters::{CompressionParameter, CompressionParameters};
use bitcoin2050_zstd::stream::raw;
use bitcoin2050_zstd::{
    ChecksumOption, CompressionLevel, Compressor, DecoderLimits, Dictionary, EncoderDictionary,
    EncoderOptions, REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, decompress,
};

/// The levels a dictionary target chooses from: every strategy of the encoder, the
/// negative levels included.
pub const DICTIONARY_LEVELS: [i32; 13] = [-7, -1, 1, 2, 3, 4, 5, 7, 9, 12, 16, 19, 22];

/// The committed formatted dictionaries: zstd 1.5.7's trained one, and our two written
/// ones (literals tables of every byte and partial).
pub const COMMITTED_FORMATTED_DICTIONARIES: [&[u8]; 3] = [
    include_bytes!("../../tests/vectors/records.dict"),
    include_bytes!("../../tests/vectors/dictionaries/every-symbol.dict"),
    include_bytes!("../../tests/vectors/dictionaries/partial-literals.dict"),
];

/// Where the reference program reads the committed formatted dictionaries, in the same
/// order.
pub const COMMITTED_FORMATTED_DICTIONARY_PATHS: [&str; 3] = [
    concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/vectors/records.dict"),
    concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../tests/vectors/dictionaries/every-symbol.dict"
    ),
    concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../tests/vectors/dictionaries/partial-literals.dict"
    ),
];

/// The high bit of the settings byte leaves the identifier out of the header.
const NO_IDENTIFIER_BIT: u8 = 0x80;

/// The level and the header option a settings byte chooses.
#[must_use]
pub fn settings_of_byte(settings: u8) -> (CompressionLevel, DictionaryIdOption) {
    let level_index = usize::from(settings & !NO_IDENTIFIER_BIT) % DICTIONARY_LEVELS.len();
    let level_value = DICTIONARY_LEVELS.get(level_index).copied().unwrap_or(1);
    let level = CompressionLevel::new(level_value).unwrap_or(CompressionLevel::DEFAULT);
    let naming = if settings & NO_IDENTIFIER_BIT == 0 {
        DictionaryIdOption::Written
    } else {
        DictionaryIdOption::Omitted
    };
    (level, naming)
}

/// Compresses `input` at `level` with the dictionary `dictionary_bytes` and checks that
/// our decoder, given the same dictionary, gives it back, and that a dictionary that served
/// another message writes the same frame, as a stream does; returns the frame, or none when the dictionary is
/// refused (its parsing is fuzzed by `dictionary_decompress`).
///
/// # Panics
///
/// When the frame does not decode to `input`, or when the message before changes it: the
/// properties the targets check.
#[must_use]
pub fn checked_round_trip(
    input: &[u8],
    level: CompressionLevel,
    dictionary_bytes: &[u8],
    naming: DictionaryIdOption,
) -> Option<Vec<u8>> {
    let parsed = Dictionary::parse(dictionary_bytes).ok()?;
    let prepared = EncoderDictionary::new(&parsed).naming_in_frames(naming);
    let options = EncoderOptions::new(level).with_checksum(ChecksumOption::Included);
    let mut frame = Vec::new();
    Compressor::new(options).compress_with_dictionary_into(input, &prepared, &mut frame);
    let output_limit = u64::try_from(input.len()).unwrap_or(u64::MAX);
    let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, output_limit);
    let decoded = decompress(&frame, &limits, Some(&parsed));
    assert!(
        decoded.as_deref() == Ok(input),
        "round trip with a dictionary failed at {level:?}: {decoded:?}"
    );
    let served = EncoderDictionary::new(&parsed).naming_in_frames(naming);
    let (message_before, _) = input.split_at(input.len() / 2);
    let mut frame_after = Vec::new();
    for message in [message_before, input] {
        Compressor::new(options).compress_with_dictionary_into(message, &served, &mut frame_after);
    }
    assert!(
        frame_after == frame,
        "the message before changes the frame at {level:?}"
    );
    assert!(
        streamed(input, level, &served) == frame,
        "the stream writes another frame at {level:?}"
    );
    Some(frame)
}

/// The bytes given to the stream at once, and the room it has for its output: neither is a size of
/// the format.
const STREAMED_INPUT_BYTES: usize = 6_007;
const STREAMED_OUTPUT_BYTES: usize = 1_009;

/// The frame of `input` written as a stream, with the settings of [`checked_round_trip`].
fn streamed(input: &[u8], level: CompressionLevel, dictionary: &EncoderDictionary) -> Vec<u8> {
    let mut parameters = CompressionParameters::new(level);
    let checksum = parameters.set(CompressionParameter::Checksum(ChecksumOption::Included));
    assert!(checksum.is_ok(), "a checksum is always allowed");
    let mut encoder = raw::Encoder::with_dictionary(&parameters, dictionary);
    let mut output = [0; STREAMED_OUTPUT_BYTES];
    let mut frame = Vec::new();
    for mut piece in input.chunks(STREAMED_INPUT_BYTES) {
        while !piece.is_empty() {
            let Ok(status) = encoder.run(piece, &mut output) else {
                panic!("a stream without a promised size is never refused");
            };
            frame.extend_from_slice(output.get(..status.bytes_written).unwrap_or_default());
            piece = piece.get(status.bytes_read..).unwrap_or_default();
        }
    }
    loop {
        let Ok(status) = encoder.finish(&mut output) else {
            panic!("a stream without a promised size is never refused");
        };
        frame.extend_from_slice(output.get(..status.bytes_written).unwrap_or_default());
        if status.completion == raw::Completion::Complete {
            return frame;
        }
    }
}
