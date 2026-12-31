// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The small calls of the crate, each asked for what it says: the shortest ways to open a stream, what a stream was
//! opened on, the settings read back, and the two ways to train a dictionary.

#![allow(
    clippy::unwrap_used,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

mod support;

use std::io::{Read, Write};
use std::num::NonZeroUsize;

use bitcoin2050_zstd::dictionary::{
    DictionarySet, SearchParameters, TrainingError, TrainingMethod, TrainingOptions,
    TrainingParameter, TrainingSamples,
};
use bitcoin2050_zstd::frame_info::SkippableVariant;
use bitcoin2050_zstd::parameters::{
    CompressionParameter, CompressionParameters, DecompressionParameter, DecompressionParameters,
};
use bitcoin2050_zstd::stream::{raw, read, write};
use bitcoin2050_zstd::{
    ChecksumOption, CompressionLevel, ContentSizeOption, Dictionary, EncoderDictionary,
    EncoderOptions, compress, compress_with_dictionary, decompress, train_dictionary,
};
use support::vectors::{load_dictionary, read_vector};

const DICTIONARY: &str = "records.dict";

fn content() -> Vec<u8> {
    b"height, hash, time, transaction count, size, fees; ".repeat(200)
}

fn frame() -> Vec<u8> {
    compress(&content(), &EncoderOptions::default())
}

#[test]
fn passing_the_shortest_ways_to_open_a_writing_decoder_give_the_content() {
    let mut decoder = write::Decoder::new(Vec::new());
    decoder.write_all(&frame()).unwrap();
    assert_eq!(decoder.finish().unwrap(), content());

    let encoder_dictionary = EncoderDictionary::parse(&read_vector(DICTIONARY)).unwrap();
    let options = EncoderOptions::default();
    let frame = compress_with_dictionary(&content(), &options, &encoder_dictionary);
    let dictionary: Dictionary = load_dictionary(DICTIONARY);
    let mut with_dictionary = write::Decoder::with_dictionary(Vec::new(), &dictionary);
    with_dictionary.write_all(&frame).unwrap();
    assert_eq!(with_dictionary.finish().unwrap(), content());
}

/// What a stream was opened on stays in reach, and comes back at the end.
#[test]
fn inverse_a_stream_gives_back_what_it_was_opened_on() {
    let frame = frame();
    let mut decoder = read::Decoder::new(frame.as_slice());
    assert_eq!(*decoder.get_ref(), frame.as_slice());
    let mut text_read = Vec::new();
    decoder.read_to_end(&mut text_read).unwrap();
    assert_eq!(text_read, content());
    *decoder.get_mut() = b"next";
    assert_eq!(decoder.finish(), b"next");

    let content = content();
    let mut encoder = read::Encoder::new(content.as_slice(), CompressionLevel::DEFAULT);
    assert_eq!(*encoder.get_ref(), content.as_slice());
    let mut frame_made = Vec::new();
    encoder.read_to_end(&mut frame_made).unwrap();
    assert_eq!(frame_made, frame);
    *encoder.get_mut() = b"next";
    assert_eq!(encoder.finish(), b"next");

    let mut destination = write::Decoder::new(b"before ".to_vec());
    assert_eq!(destination.get_ref(), b"before ");
    destination.get_mut().extend(b"it: ");
    destination.write_all(&frame).unwrap();
    let whole = destination.finish().unwrap();
    assert_eq!(whole, [b"before it: ", content.as_slice()].concat());
}

/// Reading into no room asks for nothing and loses nothing.
#[test]
fn neutral_a_read_into_no_room_changes_nothing() {
    let (frame, content) = (frame(), content());
    let mut decoder = read::Decoder::new(frame.as_slice());
    let mut encoder = read::Encoder::new(content.as_slice(), CompressionLevel::DEFAULT);
    assert_eq!(decoder.read(&mut []).unwrap(), 0);
    assert_eq!(encoder.read(&mut []).unwrap(), 0);
    let (mut text_read, mut frame_made) = (Vec::new(), Vec::new());
    decoder.read_to_end(&mut text_read).unwrap();
    encoder.read_to_end(&mut frame_made).unwrap();
    assert_eq!((text_read, frame_made), (content, frame));
}

/// The decoder of the raw interface that nobody sets up is the one that `new` makes.
#[test]
fn derived_a_raw_decoder_by_default_reads_a_frame() {
    let mut decoder = raw::Decoder::default();
    let mut room = vec![0; content().len() + 1];
    let status = decoder.run(&frame(), &mut room).unwrap();
    assert_eq!(room.get(..status.bytes_written), Some(content().as_slice()));
}

#[test]
fn inverse_every_setting_of_a_compression_is_read_back() {
    let mut parameters = CompressionParameters::new(CompressionLevel::DEFAULT);
    assert_eq!(parameters.window_log(), None);
    assert_eq!(parameters.threads(), None);
    let threads = NonZeroUsize::new(3);
    for parameter in [
        CompressionParameter::Checksum(ChecksumOption::Omitted),
        CompressionParameter::ContentSize(ContentSizeOption::Omitted),
        CompressionParameter::WindowLog(Some(20)),
        CompressionParameter::HashLog(Some(17)),
        CompressionParameter::ChainLog(Some(16)),
        CompressionParameter::SearchLog(Some(5)),
        CompressionParameter::MinMatch(Some(4)),
        CompressionParameter::TargetLength(Some(32)),
        CompressionParameter::Threads(threads),
        CompressionParameter::LongDistance(Some(27)),
    ] {
        parameters.set(parameter).unwrap();
    }
    assert_eq!(parameters.level(), CompressionLevel::DEFAULT);
    assert_eq!(parameters.checksum(), ChecksumOption::Omitted);
    assert_eq!(parameters.content_size(), ContentSizeOption::Omitted);
    assert_eq!(parameters.window_log(), Some(20));
    assert_eq!(parameters.hash_log(), Some(17));
    assert_eq!(parameters.chain_log(), Some(16));
    assert_eq!(parameters.search_log(), Some(5));
    assert_eq!(parameters.min_match(), Some(4));
    assert_eq!(parameters.target_length(), Some(32));
    assert_eq!(parameters.threads(), threads);
    assert_eq!(parameters.long_distance(), Some(27));
}

#[test]
fn inverse_the_limits_of_a_decompression_are_read_back() {
    let mut parameters = DecompressionParameters::default();
    assert_eq!(parameters.max_output_bytes(), None);
    let most_output = DecompressionParameter::MaxOutputBytes(Some(900));
    parameters.set(most_output).unwrap();
    assert_eq!(parameters.max_output_bytes(), Some(900));
    let variant = SkippableVariant::new(7).unwrap();
    assert_eq!(variant.value(), 7);
    assert_eq!(variant.magic_number(), 0x184D_2A57);
}

/// Samples alike, as the messages of one program are.
fn samples() -> TrainingSamples {
    let messages: Vec<String> = (0..300)
        .map(|user| format!(r#"{{"user":{user},"action":"login","status":"accepted"}}"#))
        .collect();
    let messages: Vec<&[u8]> = messages.iter().map(String::as_bytes).collect();
    TrainingSamples::new(&messages).unwrap()
}

/// COVER, the slower of the two ways, tries fewer sizes here than by default.
#[test]
fn passing_a_dictionary_trained_the_exact_way_helps_a_message() {
    let TrainingMethod::Cover(by_default) = TrainingMethod::cover() else {
        unreachable!("`cover` is COVER");
    };
    assert_eq!((by_default.steps, by_default.split_percent), (40, 100));
    let method = TrainingMethod::Cover(SearchParameters {
        steps: 2,
        ..by_default
    });
    let options = TrainingOptions {
        dictionary_bytes: 2_000,
        ..TrainingOptions::default()
    };
    let trained = train_dictionary(&samples(), method, options).unwrap();
    let message = br#"{"user":7000,"action":"login","status":"accepted"}"#;
    let to_write = EncoderDictionary::parse(&trained.bytes).unwrap();
    let packed = compress_with_dictionary(message, &EncoderOptions::default(), &to_write);
    assert!(packed.len() < compress(message, &EncoderOptions::default()).len());
    let limits = DecompressionParameters::default().limits();
    let to_read = Dictionary::parse(&trained.bytes).unwrap();
    let read_back = decompress(&packed, &limits, Some(&to_read)).unwrap();
    assert_eq!(read_back, message);
}

/// The faster way counts pieces of 6 or 8 bytes, and no other.
#[test]
fn breaking_a_piece_of_seven_bytes_is_refused_by_the_faster_training() {
    let TrainingMethod::FastCover { search, counting } = TrainingMethod::fast_cover() else {
        unreachable!("`fast_cover` is fastCOVER");
    };
    let search = SearchParameters {
        dmer_bytes: Some(7),
        ..search
    };
    let method = TrainingMethod::FastCover { search, counting };
    let refusal = train_dictionary(&samples(), method, TrainingOptions::new()).unwrap_err();
    let expected = TrainingError::ParameterOutOfRange {
        parameter: TrainingParameter::DmerBytes,
        value: 7,
        smallest: 6,
        largest: 8,
    };
    assert_eq!(refusal, expected);
}

#[test]
fn derived_a_set_of_dictionaries_says_how_many_it_holds() {
    let none = DictionarySet::new(Vec::new()).unwrap();
    assert!(none.is_empty());
    let one = DictionarySet::new(vec![load_dictionary(DICTIONARY)]).unwrap();
    assert!(!one.is_empty());
    assert_eq!(one.len(), 1);
}
