// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! A server that decompresses towards a client who reads slowly: the decoder writes to a connection that
//! never blocks, and holds no more than its window and a few blocks, however much it is given.

#![allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]

mod support;

use std::io::{self, ErrorKind, Write};

use bitcoin2050_zstd::stream::refusal_of;
use bitcoin2050_zstd::stream::write::Decoder;
use bitcoin2050_zstd::{DecodeError, EncoderOptions, compress, decompress};
use support::inputs::input_named;

/// What the other end of the connection reads at a time.
const READ_BYTES: usize = 4 * 1024;

/// A connection whose other end reads a little at a time: after each, it takes nothing until it is asked again.
#[derive(Default)]
struct SlowConnection {
    taken: Vec<u8>,
    /// Those of `taken`, and those only counted.
    taken_bytes: usize,
    only_counts: bool,
    is_full: bool,
}

impl Write for SlowConnection {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.is_full = !self.is_full;
        if !self.is_full {
            return Err(ErrorKind::WouldBlock.into());
        }
        let read = bytes.get(..READ_BYTES).unwrap_or(bytes);
        self.taken_bytes += read.len();
        if !self.only_counts {
            self.taken.extend_from_slice(read);
        }
        Ok(read.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Gives `input` to `decoder` until it has taken all of it; returns the most bytes it held.
fn write_whole(decoder: &mut Decoder<'_, SlowConnection>, input: &[u8]) -> usize {
    let mut left = input;
    let mut most_held = 0;
    while !left.is_empty() {
        match decoder.write(left) {
            Ok(accepted_bytes) => left = left.get(accepted_bytes..).unwrap(),
            Err(error) => assert_eq!(error.kind(), ErrorKind::WouldBlock),
        }
        most_held = most_held.max(decoder.buffer_capacity_bytes());
    }
    most_held
}

/// The end of a stream may have to wait too: the decoder comes back with the error until it does not.
#[test]
fn passing_an_end_that_waits_is_taken_up_again() {
    let content = input_named("text-150k").unwrap();
    let frame = compress(&content, &EncoderOptions::default());
    let mut decoder = Decoder::new(SlowConnection::default());
    write_whole(&mut decoder, &frame);
    let mut waits = 0;
    let connection = loop {
        match decoder.try_finish() {
            Ok(connection) => break connection,
            Err(stopped) => {
                assert_eq!(stopped.1.kind(), ErrorKind::WouldBlock);
                decoder = stopped.0;
                waits += 1;
            }
        }
    };
    assert!(waits > 10, "{waits}");
    assert!(connection.taken == content);
}

/// Each call took another piece of the input behind a destination that took nothing, and the decoder held them
/// all: the client chose how much memory the server gave it.
#[test]
fn breaking_a_slow_destination_does_not_make_the_decoder_hold_its_input() {
    /// RFC 8878, 3.1.1.2: the last block's flag, the type of a block of one repeated byte, its size.
    const LAST_BLOCK: u32 = 1;
    const RUN_BLOCK: u32 = 1 << 1;
    const SIZE_SHIFT: u32 = 3;
    const WINDOW_OF_128_KIB: u8 = 7 << 3;
    const WINDOW_BYTES: usize = 128 * 1024;
    const BLOCK_COUNT: usize = 500_000;
    let mut frame = vec![0x28, 0xB5, 0x2F, 0xFD, 0, WINDOW_OF_128_KIB];
    for index in 0..BLOCK_COUNT {
        let size = u32::try_from(READ_BYTES).unwrap() << SIZE_SHIFT;
        let last = if index + 1 == BLOCK_COUNT {
            LAST_BLOCK
        } else {
            0
        };
        let [first, second, third, _] = (size | RUN_BLOCK | last).to_le_bytes();
        frame.extend_from_slice(&[first, second, third, b'z']);
    }
    let mut decoder = Decoder::new(SlowConnection {
        only_counts: true,
        ..SlowConnection::default()
    });
    let most_held = write_whole(&mut decoder, &frame);
    // The window, about four blocks (`Decoder::buffer_capacity_bytes`), and the piece of input being taken.
    assert!(
        most_held <= 8 * WINDOW_BYTES,
        "{most_held} bytes held for a window of {WINDOW_BYTES}"
    );
    while let Err(error) = decoder.flush() {
        assert_eq!(error.kind(), ErrorKind::WouldBlock);
    }
    assert_eq!(decoder.get_ref().taken_bytes, BLOCK_COUNT * READ_BYTES);
}

/// An error of the destination says that nothing was taken: the frame that follows is still whole.
#[test]
fn neutral_the_bytes_that_come_out_are_those_of_a_fast_destination() {
    let frames: Vec<u8> = ["runs-300k", "text-1k", "records-40k", "mixed-80k"]
        .iter()
        .flat_map(|name| compress(&input_named(name).unwrap(), &EncoderOptions::default()))
        .collect();
    let mut fast = Decoder::new(Vec::new());
    fast.write_all(&frames).unwrap();
    let expected = fast.finish().unwrap();
    for piece_bytes in [1, 1_000, frames.len()] {
        let mut slow = Decoder::new(SlowConnection::default());
        for piece in frames.chunks(piece_bytes) {
            write_whole(&mut slow, piece);
        }
        while let Err(error) = slow.flush() {
            assert_eq!(error.kind(), ErrorKind::WouldBlock);
        }
        assert!(slow.get_ref().taken == expected, "pieces of {piece_bytes}");
    }
}

/// More input may come after an end that had to wait.
#[test]
fn inverse_a_frame_given_after_an_end_that_waits_is_read_too() {
    let content = input_named("text-150k").unwrap();
    let frame = compress(&content, &EncoderOptions::default());
    let mut decoder = Decoder::new(SlowConnection::default());
    write_whole(&mut decoder, &frame);
    let mut decoder = match decoder.try_finish() {
        Ok(_) => panic!("the connection took everything at once"),
        Err(stopped) => stopped.0,
    };
    write_whole(&mut decoder, &frame);
    while let Err(error) = decoder.flush() {
        assert_eq!(error.kind(), ErrorKind::WouldBlock);
    }
    assert!(decoder.get_ref().taken == [content.clone(), content].concat());
}

/// A refusal is told once what comes before it is written, and stays the one of `decompress`.
#[test]
fn derived_a_frame_cut_short_is_refused_behind_a_slow_destination() {
    let content = input_named("text-150k").unwrap();
    let frame = compress(&content, &EncoderOptions::default());
    let cut = frame.get(..frame.len() - 1).unwrap();
    let expected = decompress(
        cut,
        &bitcoin2050_zstd::DecoderLimits::for_output(1 << 20),
        None,
    )
    .unwrap_err();
    let mut decoder = Decoder::new(SlowConnection::default());
    write_whole(&mut decoder, cut);
    let refusal: DecodeError = loop {
        let Err(stopped) = decoder.try_finish() else {
            panic!("a frame cut short was taken for a whole one");
        };
        if let Some(refusal) = refusal_of(&stopped.1) {
            break *refusal;
        }
        assert_eq!(stopped.1.kind(), ErrorKind::WouldBlock);
        decoder = stopped.0;
    };
    assert_eq!(refusal, expected);
}
