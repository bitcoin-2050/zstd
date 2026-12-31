// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! A finder searches a buffer that may end where the input goes on: at a flush of the streaming
//! writer, before a slide. What it cannot know then must not decide what comes after. A frame
//! written with a flush after each write once decoded to other bytes than its input (the levels
//! that search a binary tree, found by fuzzing). A reader has an end of the same kind: a damaged stream of literals takes its
//! lanes before the start of their section.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]

mod support;

use bitcoin2050_zstd::error::{HuffmanError, LiteralsError};
use bitcoin2050_zstd::parameters::{
    CompressionParameters, DecompressionParameters, compress_with_parameters,
};
use bitcoin2050_zstd::stream::{decode_all, refusal_of};
use bitcoin2050_zstd::{
    CompressionLevel, DecodeError, Dictionary, EncoderDictionary, EncoderOptions,
    compress_with_dictionary, decompress,
};
use support::flushed::{FlushedCase, flushed_case, flushed_frame};
use support::streams::{Flushing, write_through_encoder};

/// Cases per property: a few seconds without optimisation.
const CASES: u64 = 1_500;
/// The fuzzing input of 889 bytes, reduced, and the writes that made it fail: 4 bytes, 14,
/// then the rest.
const REDUCED: &[u8; 45] = b"bbbbbbbbbcbbbbbbbbbbcbbbbbbbbbbabbbbbbbbbbbba";
const REDUCED_WRITE_ENDS: [usize; 2] = [4, 18];
/// A damaged frame found by fuzzing: on an x86-64 processor, a lane of its literals ends right before their section.
const LANE_BEFORE_ITS_SECTION: &str = "\
    28b52ffd043e6409006a47960208f039c743eafa0313270026002600f7fffffffffffdfff7f7fdfbd7fffdd7efd3ffff\
    fffefffffffff3f7ffffe8e8e8e8e8e8e81fbfffffffbfffffffbffdfffffffffffffdfffffffdbdfffffff7d8010000\
    00000000ffffdf0ffdbff7ffffdffffeff7f00000000fffffe7fefbffffffffffffffffffffffffffbffffdfff1fffff\
    fffffffdf7ffffffffffffff1a7efffbffffefffdefffdffefffffbffffffffbfffd40ff7b26a8710446808486098cc0\
    202460cccc0483d383e701a124c90c8382092c1a345cef729d808cc34e64e39831648d49fc253a2bed367b1bb96ee43d\
    a0ff0f6a71c71240840d9bec46f5550a171254217755ae51bc4852fcf2d3c6819fb8abfcc323d8dabcf90a2daa355adb\
    060fb632909df70d99ea1a5c801d007fffffbffbebfffff2ff";

fn decoded(frame: &[u8]) -> Vec<u8> {
    decompress(frame, &DecompressionParameters::default().limits(), None).unwrap()
}

fn frame_of(case: &FlushedCase) -> Vec<u8> {
    flushed_frame(case.input.chunks(case.write_bytes), &case.parameters)
}

#[test]
fn passing_every_flushed_frame_decodes_to_its_input() {
    for seed in 0..CASES {
        let case = flushed_case(seed);
        assert!(decoded(&frame_of(&case)) == case.input, "{}", case.name);
    }
}

/// The input that a tree ordered too early got wrong, at a level of each tree strategy.
#[test]
fn breaking_the_input_that_decoded_to_other_bytes_is_written_right() {
    let [first, second] = REDUCED_WRITE_ENDS;
    let pieces = [
        &REDUCED[..first],
        &REDUCED[first..second],
        &REDUCED[second..],
    ];
    for level in [13, 16, 18, 19] {
        let parameters = CompressionParameters::new(CompressionLevel::new(level).unwrap());
        let frame = flushed_frame(pieces, &parameters);
        assert_eq!(decoded(&frame), REDUCED, "level {level}");
    }
}

/// Without a flush, the stream is the one-shot frame, byte for byte, whatever the writes.
#[test]
fn neutral_without_a_flush_the_stream_is_the_one_shot_frame() {
    for seed in 0..CASES {
        let case = flushed_case(seed);
        let one_shot = compress_with_parameters(&case.input, &case.parameters);
        let (streamed, _) = write_through_encoder(
            &case.input,
            case.write_bytes,
            &case.parameters,
            None,
            Flushing::Never,
        );
        // Without a promise, the one-shot path alone knows the size it writes.
        assert!(decoded(&streamed) == case.input, "{}", case.name);
        assert!(decoded(&one_shot) == case.input, "{}", case.name);
        let promised = Some(u64::try_from(case.input.len()).unwrap());
        let (promised, _) = write_through_encoder(
            &case.input,
            case.write_bytes,
            &case.parameters,
            promised,
            Flushing::Never,
        );
        assert!(promised == one_shot, "{}", case.name);
    }
}

/// The streaming reader gives back what the one-shot decoder does.
#[test]
fn inverse_the_streaming_reader_gives_the_same_bytes() {
    for seed in 0..CASES / 3 {
        let case = flushed_case(seed);
        assert!(
            decode_all(frame_of(&case).as_slice()).unwrap() == case.input,
            "{}",
            case.name
        );
    }
}

/// A dictionary's content comes before the frame's, in one buffer: its end is not the
/// buffer's, and nothing is ordered too early. At every level with a tree, a frame after a
/// dictionary made of the same kind of bytes decodes to its input.
#[test]
fn derived_a_dictionary_end_orders_nothing_too_early() {
    for seed in 0..CASES / 10 {
        let case = flushed_case(seed);
        let (content, input) = case.input.split_at(case.input.len() / 2);
        let dictionary = Dictionary::raw_content(content);
        let prepared = EncoderDictionary::new(&dictionary);
        for level in [11, 13, 16, 19, 22] {
            let options = EncoderOptions::new(CompressionLevel::new(level).unwrap());
            let frame = compress_with_dictionary(input, &options, &prepared);
            let limits = DecompressionParameters::default().limits();
            let read_back = decompress(&frame, &limits, Some(&dictionary)).unwrap();
            assert!(read_back == input, "seed {seed}, level {level}");
        }
    }
}

/// Compiled with the checks of arithmetic, the count of the bits of such a lane went past 32 bits and ended the program.
///
/// Its literals are 2,334 for each of the first three streams, of 39 bytes at most: with one bit for each at least, a
/// stream ends long before its symbols (RFC 8878, 4.2.2). The C library finds the data corrupted.
#[test]
fn breaking_a_lane_before_its_section_ends_in_a_refusal() {
    let (pairs, _) = LANE_BEFORE_ITS_SECTION.as_bytes().as_chunks::<2>();
    let byte_of = |pair: &[u8; 2]| u8::from_str_radix(str::from_utf8(pair).unwrap(), 16).unwrap();
    let frame: Vec<u8> = pairs.iter().map(byte_of).collect();

    let limits = DecompressionParameters::default().limits();

    let by_the_c_library = zstd::stream::decode_all(frame.as_slice()).unwrap_err();
    assert_eq!(by_the_c_library.to_string(), "Data corruption detected");
    let refusal = decompress(&frame, &limits, None).unwrap_err();
    let of_its_literals = LiteralsError::Huffman(HuffmanError::StreamNotExactlyConsumed);
    assert_eq!(refusal, DecodeError::Literals(of_its_literals));
    let in_a_stream = decode_all(frame.as_slice()).unwrap_err();
    assert_eq!(refusal_of(&in_a_stream), Some(&refusal));
}
