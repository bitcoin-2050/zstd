// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! What a dictionary brings to a frame besides its content: the codes of its literals, of 12 bits where a frame's own stop at
//! 11, its tables, which a message may replace, and what an encoder indexed of it for one setting.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

mod support;

use bitcoin2050_zstd::{
    CompressionLevel, CompressionParameter, CompressionParameters, Compressor, DecoderLimits,
    Dictionary, EncoderDictionary, decompress,
};
use support::inputs::SeededBytes;

/// Where the description of the literals' tree starts: after the magic number and the identifier (RFC 8878, 5).
const TREE_START: usize = 8;
/// A first byte from this one up counts weights of four bits (RFC 8878, 4.2.1.1).
const DIRECT_WEIGHTS: u8 = 128;
/// The weights of the bytes 0 to 11: codes of 1 to 12 bits. That of the byte 12 is deduced: 12 bits as well.
const WEIGHTS: [u8; 12] = [12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1];
const WITH_THE_TREE_BEFORE: u8 = 3;

/// Bytes of 0 to 12, each half as frequent as the one before, the two rarest put in each of the four streams.
fn bytes_of_the_tree(random: &mut SeededBytes, length: usize) -> Vec<u8> {
    let mut bytes: Vec<u8> = (0..length)
        .map(|_| u8::try_from(random.next_u64().trailing_zeros().min(12)).unwrap())
        .collect();
    for eighth in 0..8 {
        bytes[eighth * length / 8 + length / 16] = if eighth % 2 == 0 { 11 } else { 12 };
    }
    bytes
}

/// A dictionary of the C library's trainer, the tree of its literals replaced.
fn dictionary_with_codes_of_twelve_bits() -> Vec<u8> {
    let mut random = SeededBytes::new(3);
    let samples: Vec<Vec<u8>> = (0..400)
        .map(|_| bytes_of_the_tree(&mut random, 300))
        .collect();
    let trained = zstd::dict::from_samples(&samples, 4_096).unwrap();
    let first = trained[TREE_START];
    let tree_bytes = if first < DIRECT_WEIGHTS {
        1 + usize::from(first)
    } else {
        1 + usize::from(first - DIRECT_WEIGHTS + 2) / 2
    };
    let mut dictionary = trained[..TREE_START].to_vec();
    dictionary.push(DIRECT_WEIGHTS - 1 + u8::try_from(WEIGHTS.len()).unwrap());
    dictionary.extend(WEIGHTS.chunks(2).map(|pair| pair[0] << 4 | pair[1]));
    dictionary.extend_from_slice(&trained[TREE_START + tree_bytes..]);
    dictionary
}

/// The first byte of the first block (RFC 8878, 3.1.1).
fn first_byte_of_the_literals(frame: &[u8]) -> u8 {
    let descriptor = frame[4];
    let identifier_bytes = [0, 1, 2, 4][usize::from(descriptor & 3)];
    let is_single_segment = descriptor & (1 << 5) != 0;
    let size_field_bytes = match descriptor >> 6 {
        0 => usize::from(is_single_segment),
        flag => 1 << flag,
    };
    frame[5 + usize::from(!is_single_segment) + identifier_bytes + size_field_bytes + 3]
}

#[test]
fn passing_four_streams_of_a_dictionary_with_codes_of_twelve_bits_are_read() {
    let bytes = dictionary_with_codes_of_twelve_bits();
    let dictionary = Dictionary::parse(&bytes).unwrap();
    let mut compressor = zstd::bulk::Compressor::with_dictionary(1, &bytes).unwrap();
    let mut random = SeededBytes::new(8);
    let mut with_the_tree_in_four_streams = 0;
    for length in [600, 900, 1_000, 2_000, 5_000, 12_000, 40_000] {
        for _ in 0..20 {
            let content = bytes_of_the_tree(&mut random, length);
            let frame = compressor.compress(&content).unwrap();
            let literals = first_byte_of_the_literals(&frame);
            let has_four_streams = literals & 0b1100 != 0;
            if literals & 0b11 == WITH_THE_TREE_BEFORE && has_four_streams {
                with_the_tree_in_four_streams += 1;
            }
            let limits = DecoderLimits::new(1 << 27, 1 << 20);
            let opened = decompress(&frame, &limits, Some(&dictionary)).unwrap();
            assert!(opened == content, "{length} bytes");
        }
    }
    assert!(
        with_the_tree_in_four_streams > 20,
        "{with_the_tree_in_four_streams}"
    );
}

/// A dictionary keeps what each setting indexed of it: compressors of other settings that share it write the frames they write
/// with a dictionary of their own.
#[test]
fn neutral_what_a_dictionary_keeps_serves_only_the_settings_it_was_made_for() {
    let mut random = SeededBytes::new(4);
    let content = bytes_of_the_tree(&mut random, 60_000);
    let shared = EncoderDictionary::parse(&content).unwrap();
    let mut settings = vec![Vec::new()];
    for log in [8, 12, 16] {
        settings.push(vec![CompressionParameter::ChainLog(Some(log))]);
        settings.push(vec![CompressionParameter::HashLog(Some(log))]);
    }
    for window_log in [11, 14] {
        settings.push(vec![CompressionParameter::WindowLog(Some(window_log))]);
        // Tables of the same size whatever the message: only its window tells what they hold of the dictionary.
        settings.push(vec![
            CompressionParameter::WindowLog(Some(window_log)),
            CompressionParameter::HashLog(Some(8)),
            CompressionParameter::ChainLog(Some(8)),
        ]);
    }
    settings.push(vec![CompressionParameter::SearchLog(Some(1))]);
    settings.push(vec![CompressionParameter::MinMatch(Some(6))]);
    settings.push(vec![CompressionParameter::TargetLength(Some(9))]);
    for level in [1, 3, 5, 7, 9, 13, 16, 18, 19, 22] {
        for setting in &settings {
            let mut parameters = CompressionParameters::new(CompressionLevel::new(level).unwrap());
            for parameter in setting {
                parameters.set(*parameter).unwrap();
            }
            // The first ones pass the smallest window, and look back over a part of the dictionary only.
            for length in [30_000, 4_000, 500] {
                let mut message = content[length..2 * length].to_vec();
                message.iter_mut().step_by(61).for_each(|byte| *byte ^= 1);
                let frame_with = |dictionary: &EncoderDictionary| {
                    let mut frame = Vec::new();
                    Compressor::with_parameters(&parameters)
                        .compress_with_dictionary_into(&message, dictionary, &mut frame);
                    frame
                };
                let frame = frame_with(&shared);
                let own = EncoderDictionary::parse(&content).unwrap();
                assert!(
                    frame == frame_with(&own),
                    "level {level}, {setting:?}, {length}"
                );
                let mut judge = zstd::bulk::Decompressor::with_dictionary(&content).unwrap();
                let opened = judge.decompress(&frame, length).unwrap();
                assert!(opened == message, "level {level}, {setting:?}, {length}");
            }
        }
    }
}
