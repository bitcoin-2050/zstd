// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The calls of a stream in an order that nobody expects: a content given while the end of the frame
//! before it still waits, for room or for the destination. Every byte taken comes out, and the C library
//! opens the frames.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

mod support;

use std::io::{self, ErrorKind, Write};
use std::num::NonZeroUsize;

use bitcoin2050_zstd::stream::slices::{Completion, Encoder};
use bitcoin2050_zstd::stream::write;
use bitcoin2050_zstd::{
    ChecksumOption, CompressionLevel, CompressionParameter, CompressionParameters,
};
use support::inputs::SeededBytes;

fn level(value: i32) -> CompressionLevel {
    CompressionLevel::new(value).unwrap()
}

fn noise(seed: u64, byte_count: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(byte_count);
    SeededBytes::new(seed).fill(&mut bytes, byte_count);
    bytes
}

fn opened_by_the_c_library(frames: &[u8]) -> Vec<u8> {
    zstd::stream::decode_all(frames).unwrap()
}

/// An encoder over slices, and all that it wrote.
struct Sliced {
    encoder: Encoder<'static>,
    frames: Vec<u8>,
}

impl Sliced {
    fn new(parameters: &CompressionParameters) -> Sliced {
        Sliced {
            encoder: Encoder::with_parameters(parameters),
            frames: Vec::new(),
        }
    }

    /// Gives `input` once, with `room_bytes` for the output; returns how much of it was taken.
    fn run(&mut self, input: &[u8], room_bytes: usize) -> usize {
        let mut room = vec![0; room_bytes];
        let status = self.encoder.run(input, &mut room).unwrap();
        self.frames.extend_from_slice(&room[..status.bytes_written]);
        status.bytes_read
    }

    fn run_all(&mut self, input: &[u8]) {
        let mut taken_bytes = 0;
        while taken_bytes < input.len() {
            taken_bytes += self.run(&input[taken_bytes..], 100_000);
        }
    }

    fn flush(&mut self, room_bytes: usize) {
        let mut room = vec![0; room_bytes];
        let status = self.encoder.flush(&mut room).unwrap();
        self.frames.extend_from_slice(&room[..status.bytes_written]);
    }

    fn finish(&mut self, room_bytes: usize) -> Completion {
        let mut room = vec![0; room_bytes];
        let status = self.encoder.finish(&mut room).unwrap();
        self.frames.extend_from_slice(&room[..status.bytes_written]);
        status.completion
    }

    fn finish_whole(&mut self) {
        while self.finish(100_000) == Completion::Incomplete {}
    }
}

/// A destination that takes a little, or nothing for a while, as its draws say.
struct Moody {
    taken: Vec<u8>,
    draws: SeededBytes,
}

impl Moody {
    fn new(seed: u64) -> Moody {
        Moody {
            taken: Vec::new(),
            draws: SeededBytes::new(seed),
        }
    }
}

impl Write for Moody {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if self.draws.below(3) == 0 {
            return Err(ErrorKind::WouldBlock.into());
        }
        let count = bytes.len().min(1 + self.draws.below_usize(3_000));
        self.taken.extend_from_slice(&bytes[..count]);
        Ok(count)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Every way through the streams: a table, two, rows, prices, a tree, threads, and far matches.
fn every_kind_of_parameters() -> Vec<CompressionParameters> {
    let mut kinds: Vec<CompressionParameters> = [-1, 1, 3, 9, 13, 19]
        .map(|value| CompressionParameters::new(level(value)))
        .into();
    for setting in [
        CompressionParameter::Threads(NonZeroUsize::new(2)),
        CompressionParameter::LongDistance(Some(20)),
    ] {
        let mut parameters = CompressionParameters::new(level(1));
        parameters.set(setting).unwrap();
        kinds.push(parameters);
    }
    // Windows that a few writes go past, but for the jobs, which hold two mebibytes.
    for parameters in &mut kinds {
        parameters
            .set(CompressionParameter::WindowLog(Some(12)))
            .unwrap();
    }
    kinds
}

/// A few bytes, a few kilobytes, or none: noise, a line again and again, or one byte.
fn piece(draws: &mut SeededBytes) -> Vec<u8> {
    let byte_count = match draws.below(4) {
        0 => draws.below_usize(3),
        1 => draws.below_usize(300),
        _ => draws.below_usize(20_000),
    };
    match draws.below(3) {
        0 => noise(draws.next_u64(), byte_count),
        1 => b"height, hash, time\n"
            .iter()
            .copied()
            .cycle()
            .take(byte_count)
            .collect(),
        _ => vec![draws.next_byte(); byte_count],
    }
}

/// What the end of a frame left is given by `run` itself, and `finish` then has nothing to add.
#[test]
fn passing_an_end_taken_by_a_run_of_nothing_adds_no_frame() {
    let content = noise(1, 5_000);
    let mut sliced = Sliced::new(&CompressionParameters::new(level(3)));
    sliced.run_all(&content);
    assert_eq!(sliced.finish(1_000), Completion::Incomplete);
    assert_eq!(sliced.run(&[], 100_000), 0);
    let frame_bytes = sliced.frames.len();
    assert_eq!(sliced.finish(100), Completion::Complete);
    assert_eq!(sliced.frames.len(), frame_bytes);
    assert_eq!(opened_by_the_c_library(&sliced.frames), content);
}

/// The second content was read, and its frame never written: `finish` took the end of the first for its own.
#[test]
fn breaking_a_content_given_while_the_end_before_it_waits_for_room_is_not_lost() {
    let (first, second) = (noise(1, 5_000), noise(2, 7_000));
    let mut sliced = Sliced::new(&CompressionParameters::new(level(3)));
    sliced.run_all(&first);
    assert_eq!(sliced.finish(1_000), Completion::Incomplete);
    sliced.run_all(&second);
    sliced.finish_whole();
    let opened = opened_by_the_c_library(&sliced.frames);
    assert!(
        opened == [first, second].concat(),
        "{} bytes opened",
        opened.len()
    );
}

/// The same behind a destination: `try_finish` gives the encoder back, which takes more.
#[test]
fn breaking_bytes_written_after_an_end_that_waits_for_the_destination_are_not_lost() {
    let (first, second) = (noise(1, 5_000), noise(2, 7_000));
    let mut encoder = write::Encoder::new(Moody::new(1), level(3));
    write_whole(&mut encoder, &first);
    let mut encoder = stopped_at_its_end(encoder);
    write_whole(&mut encoder, &second);
    let opened = opened_by_the_c_library(&finish_whole(encoder).taken);
    assert!(
        opened == [first, second].concat(),
        "{} bytes opened",
        opened.len()
    );
}

/// The encoder that an end stopped by the destination gives back.
fn stopped_at_its_end(encoder: write::Encoder<'_, Moody>) -> write::Encoder<'_, Moody> {
    match encoder.try_finish() {
        Ok(_) => panic!("the destination took the whole frame at once"),
        Err(stopped) => stopped.0,
    }
}

fn write_whole(encoder: &mut write::Encoder<'_, Moody>, content: &[u8]) {
    let mut left = content;
    while !left.is_empty() {
        match encoder.write(left) {
            Ok(taken_bytes) => left = &left[taken_bytes..],
            Err(error) => assert_eq!(error.kind(), ErrorKind::WouldBlock),
        }
    }
}

fn finish_whole(encoder: write::Encoder<'_, Moody>) -> Moody {
    let mut encoder = encoder;
    loop {
        match encoder.try_finish() {
            Ok(destination) => return destination,
            Err(stopped) => {
                assert_eq!(stopped.1.kind(), ErrorKind::WouldBlock);
                encoder = stopped.0;
            }
        }
    }
}

/// A promised size is for one frame, even when a parameter changes before that frame is all written.
#[test]
fn neutral_the_size_promised_for_a_frame_is_not_that_of_the_next() {
    let (first, second) = (noise(1, 5_000), noise(2, 7_000));
    let mut encoder = write::Encoder::new(Moody::new(1), level(3));
    encoder.set_pledged_source_size(Some(5_000)).unwrap();
    write_whole(&mut encoder, &first);
    let mut encoder = stopped_at_its_end(encoder);
    encoder
        .set_parameter(CompressionParameter::Checksum(ChecksumOption::Omitted))
        .unwrap();
    write_whole(&mut encoder, &second);
    let opened = opened_by_the_c_library(&finish_whole(encoder).taken);
    assert!(opened == [first, second].concat());
}

/// Fifteen calls drawn at random, any after any other: what is opened is what was taken.
#[test]
fn inverse_slices_in_any_order_give_back_what_they_took() {
    for (kind, parameters) in every_kind_of_parameters().iter().enumerate() {
        for seed in 0..40 {
            let mut draws = SeededBytes::new(seed);
            let mut sliced = Sliced::new(parameters);
            let mut given = Vec::new();
            for _ in 0..15 {
                let room_bytes = draws.below_usize(4_000);
                match draws.below(5) {
                    0 => sliced.flush(room_bytes),
                    1 => _ = sliced.finish(room_bytes),
                    _ => {
                        let input = piece(&mut draws);
                        let taken_bytes = sliced.run(&input, room_bytes);
                        given.extend_from_slice(&input[..taken_bytes]);
                    }
                }
            }
            sliced.finish_whole();
            let opened = opened_by_the_c_library(&sliced.frames);
            assert!(opened == given, "parameters {kind}, seed {seed}");
        }
    }
}

/// The same for the encoder over a destination that is often busy.
#[test]
fn derived_writes_flushes_and_ends_in_any_order_lose_nothing() {
    for (kind, parameters) in every_kind_of_parameters().iter().enumerate() {
        for seed in 0..40 {
            let mut draws = SeededBytes::new(seed);
            let mut encoder = write::Encoder::with_parameters(Moody::new(seed), parameters);
            let mut given = Vec::new();
            for _ in 0..15 {
                match draws.below(5) {
                    0 => _ = encoder.flush(),
                    1 => {
                        encoder = match encoder.try_finish() {
                            Err(stopped) => stopped.0,
                            Ok(destination) => {
                                write::Encoder::with_parameters(destination, parameters)
                            }
                        }
                    }
                    _ => {
                        let input = piece(&mut draws);
                        write_whole(&mut encoder, &input);
                        given.extend_from_slice(&input);
                    }
                }
            }
            let opened = opened_by_the_c_library(&finish_whole(encoder).taken);
            assert!(opened == given, "parameters {kind}, seed {seed}");
        }
    }
}
