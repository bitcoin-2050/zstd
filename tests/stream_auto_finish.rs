// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! `write::Encoder::on_finish`: a writer dropped ends its frame, and whatever comes of it reaches the function that
//! asked for it.

#![allow(
    clippy::unwrap_used,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

use std::cell::RefCell;
use std::io::{self, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};

use bitcoin2050_zstd::CompressionLevel;
use bitcoin2050_zstd::error::DecodeError;
use bitcoin2050_zstd::stream::write::Encoder;
use bitcoin2050_zstd::stream::{decode_all, encode_all, refusal_of};

const CONTENT: &[u8] = b"a line, then the same line, then the same line again";

/// A destination whose disk is full once it has taken `room_bytes`.
#[derive(Debug)]
struct FullDisk {
    room_bytes: usize,
}

impl Write for FullDisk {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if self.room_bytes == 0 {
            return Err(io::Error::new(io::ErrorKind::StorageFull, "no room left"));
        }
        let taken_bytes = data.len().min(self.room_bytes);
        self.room_bytes -= taken_bytes;
        Ok(taken_bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn encoder<W: Write>(destination: W) -> Encoder<'static, W> {
    Encoder::new(destination, CompressionLevel::DEFAULT)
}

/// Writes the content to a writer it knows nothing of, and drops it.
fn write_and_drop(mut writer: impl Write) {
    writer.write_all(CONTENT).unwrap();
}

#[test]
fn passing_a_writer_dropped_gives_its_whole_frame_to_the_function() {
    let mut ended = None;
    write_and_drop(encoder(Vec::new()).on_finish(|result| ended = Some(result)));
    let frame = ended.unwrap().unwrap();
    assert_eq!(decode_all(frame.as_slice()).unwrap(), CONTENT);
}

#[test]
fn breaking_a_disk_full_at_the_last_moment_is_told_to_the_function() {
    let mut ended = None;
    write_and_drop(encoder(FullDisk { room_bytes: 5 }).on_finish(|result| ended = Some(result)));
    let error = ended.unwrap().unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::StorageFull);
    assert_eq!(error.to_string(), "no room left");
}

#[test]
fn neutral_a_frame_ended_by_hand_comes_back_to_the_caller_alone() {
    let mut calls = 0;
    let mut writer = encoder(Vec::new()).on_finish(|_| calls += 1);
    writer.write_all(CONTENT).unwrap();
    let frame = writer.finish().unwrap();
    assert_eq!(calls, 0);
    let level = CompressionLevel::DEFAULT;
    assert_eq!(frame, encode_all(CONTENT, level).unwrap());
}

/// The way in: a flush makes readable what was written, and the frame goes on until the drop.
#[test]
fn inverse_a_flush_does_not_end_the_frame() {
    let mut ended = None;
    let mut writer = encoder(Vec::new()).on_finish(|result| ended = Some(result));
    writer.write_all(CONTENT).unwrap();
    writer.flush().unwrap();
    write_and_drop(writer);
    let frame = ended.unwrap().unwrap();
    assert_eq!(
        decode_all(frame.as_slice()).unwrap(),
        [CONTENT, CONTENT].concat()
    );
}

/// Ended by a panic, the frame would pass half a content for the whole of it.
#[test]
fn derived_a_panic_leaves_the_frame_open_and_the_function_is_told() {
    let written = RefCell::new(Vec::new());
    let ended = RefCell::new(None);
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        let mut destination = written.borrow_mut();
        let report = |result: io::Result<_>| *ended.borrow_mut() = Some(result.map(|_| ()));
        let mut writer = encoder(&mut *destination).on_finish(report);
        writer.write_all(CONTENT).unwrap();
        writer.flush().unwrap();
        panic!("the program stops half way");
    }));
    assert!(outcome.is_err());
    let error = ended.into_inner().unwrap().unwrap_err();
    let expected = "the frame is left open: its thread panicked before the last byte";
    assert_eq!(error.to_string(), expected);
    let refusal = decode_all(written.into_inner().as_slice()).unwrap_err();
    assert!(matches!(
        refusal_of(&refusal),
        Some(DecodeError::Truncated { .. })
    ));
}
