// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! One slice longer than `2^32` bytes, compressed at once: the tables of the levels number positions on 32 bits.
//!
//! Zeros first, which cost nothing to go through, then lines of text on both sides of the boundary. The C library
//! opens the frames. Four gibibytes of memory are taken, by one test at a time: a system that promises no more than it
//! has, as Windows does, must have those four, and not two more for a frame of a few hundred kibibytes.

#![cfg(target_pointer_width = "64")]
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

use std::io::{Read, Write};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::sync::{Mutex, PoisonError};
use std::thread;
use std::time::Duration;

use bitcoin2050_zstd::{ChecksumOption, CompressionLevel, EncoderOptions, compress};

const MEBIBYTE: usize = 1 << 20;
const BOUNDARY: usize = 1 << 32;
/// What a run of zeros takes: a block of 128 KiB is four bytes (RFC 8878, 3.1.1.2).
const ZEROS_IN_A_BLOCK: usize = 128 * 1024;
const BYTES_OF_A_RUN: usize = 4;
/// It takes seconds, and a minute or two without optimisation: past this, it does not end.
const LONGEST_WAIT: Duration = Duration::from_secs(900);

static MEMORY_IN_USE: Mutex<()> = Mutex::new(());

/// Zeros, then a mebibyte of text before `middle`, and another after it.
fn zeros_then_text_around(middle: usize) -> Vec<u8> {
    let mut content = vec![0; middle + 2 * MEBIBYTE];
    content.truncate(middle - MEBIBYTE);
    let mut state = 1_u64;
    while content.len() < middle + MEBIBYTE {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        writeln!(
            content,
            "share accepted from worker {} height {}",
            state >> 58,
            state >> 40
        )
        .unwrap();
    }
    content.truncate(middle + MEBIBYTE);
    content
}

/// The length of the frame of [`zeros_then_text_around`], once the C library has opened it.
fn frame_length(middle: usize, level: i32) -> usize {
    let content = zeros_then_text_around(middle);
    let options = EncoderOptions::new(CompressionLevel::new(level).unwrap())
        .with_checksum(ChecksumOption::Omitted);
    let frame = compress(&content, &options);
    let mut decoder = zstd::stream::read::Decoder::new(&frame[..]).unwrap();
    let mut piece = vec![0; MEBIBYTE];
    for expected in content.chunks(MEBIBYTE) {
        decoder.read_exact(&mut piece[..expected.len()]).unwrap();
        assert!(piece[..expected.len()] == *expected);
    }
    assert_eq!(decoder.read(&mut piece).unwrap(), 0);
    frame.len()
}

/// The matches after the boundary are found as those of the same text sixty-four mebibytes in: the frames differ by
/// their zeros.
fn check_the_text_across_the_boundary_takes_no_more(level: i32) {
    const NEAR: usize = 64 * MEBIBYTE;
    let _alone = MEMORY_IN_USE.lock().unwrap_or_else(PoisonError::into_inner);
    let near = frame_length(NEAR, level);
    let across = frame_length(BOUNDARY, level);
    let more_zeros = (BOUNDARY - NEAR) / ZEROS_IN_A_BLOCK * BYTES_OF_A_RUN;
    let text_bytes = across - more_zeros;
    assert!(
        text_bytes < near + near / 50,
        "level {level}: {text_bytes} bytes, {near} far from the boundary"
    );
}

/// The tree of these levels numbered no position past the boundary, and waited for one without end.
#[test]
fn breaking_a_slice_past_four_gibibytes_ends_at_the_strong_levels() {
    let (sender, receiver) = channel();
    thread::spawn(move || {
        check_the_text_across_the_boundary_takes_no_more(16);
        sender.send(())
    });
    let answer = receiver.recv_timeout(LONGEST_WAIT);
    assert_ne!(answer, Err(RecvTimeoutError::Timeout), "still compressing");
    answer.unwrap();
}

/// The rows of these levels forgot every position past it.
#[test]
fn derived_matches_are_found_past_four_gibibytes_as_before_them() {
    check_the_text_across_the_boundary_takes_no_more(9);
}
