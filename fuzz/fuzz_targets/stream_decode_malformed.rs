// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Our streaming reader on malformed streams (the class of the reference's CVE-2026-124851,
//! "streaming decompression of malformed data could expose uninitialized memory", fixed in its
//! v1.6.0): it never gives a byte that was not decoded.
//!
//! A frame of ours is written from the input (level from the first byte, with its
//! checksum), then damaged at a place the fuzzer chooses (bytes flipped, or the frame cut
//! there). The reader's output and refusal must be the one-shot path's verdict; a read
//! after a refusal gives it again and no byte; and the bytes given before a refusal are
//! exactly those the reader gives for the damaged input cut just before the shortest
//! prefix that raises the same refusal: the blocks before the refusing one, and none of
//! the refusing block's bytes, whatever it wrote before it was refused.

#![no_main]
#![allow(
    clippy::panic,
    reason = "a fuzz target reports a broken property by panicking: libFuzzer keeps the input"
)]

use std::io::Read;

use bitcoin2050_zstd::parameters::{
    CompressionParameter, CompressionParameters, DecompressionParameters, compress_with_parameters,
};
use bitcoin2050_zstd::stream::{read, refusal_of};
use bitcoin2050_zstd::{ChecksumOption, CompressionLevel, DecodeError, LARGEST_LEVEL, decompress};
use libfuzzer_sys::fuzz_target;

/// The reader's output and refusal on one input.
#[derive(Debug, PartialEq, Eq)]
struct Reading {
    output: Vec<u8>,
    refusal: Option<DecodeError>,
}

fuzz_target!(|data: &[u8]| {
    let Some((&[level_byte, damage, place_high, place_low], content)) =
        data.split_first_chunk::<4>()
    else {
        return;
    };
    let frame = frame_of(content, level_byte);
    let place = usize::from(u16::from_be_bytes([place_high, place_low]));
    let damaged = damaged_frame(&frame, damage, place);
    let reading = read_twice(&damaged);
    let limits = DecompressionParameters::default().limits();
    match decompress(&damaged, &limits, None) {
        Ok(expected) => {
            assert!(reading.refusal.is_none(), "refused: {:?}", reading.refusal);
            assert!(
                reading.output == expected,
                "output differs from the one-shot path"
            );
        }
        Err(expected) => {
            assert_eq!(reading.refusal, Some(expected), "refusal differs");
            check_prefix_before_refusal(&damaged, &reading, expected);
        }
    }
});

fn frame_of(content: &[u8], level_byte: u8) -> Vec<u8> {
    let level_value = i32::from(level_byte % 32) % LARGEST_LEVEL + 1;
    let Ok(level) = CompressionLevel::new(level_value) else {
        panic!("level {level_value} refused");
    };
    let mut parameters = CompressionParameters::new(level);
    if parameters
        .set(CompressionParameter::Checksum(ChecksumOption::Included))
        .is_err()
    {
        panic!("the checksum parameter is refused");
    }
    compress_with_parameters(content, &parameters)
}

/// The frame damaged at `place` (scaled to the frame): odd `damage` cuts it there, even
/// `damage` flips the bits of `damage` in the byte there and the next.
fn damaged_frame(frame: &[u8], damage: u8, place: usize) -> Vec<u8> {
    let position = place.saturating_mul(frame.len()) / (usize::from(u16::MAX) + 1);
    if damage % 2 == 1 {
        return frame.get(..position).unwrap_or_default().to_vec();
    }
    let mut damaged = frame.to_vec();
    let flip = damage | 1;
    if let Some(byte) = damaged.get_mut(position) {
        *byte ^= flip;
    }
    if let Some(byte) = damaged.get_mut(position + 1) {
        *byte ^= flip.rotate_left(3);
    }
    damaged
}

/// Reads `input` to its end or refusal, in pieces of an odd size; after a refusal, reads
/// again: the refusal must come back, with no byte.
fn read_twice(input: &[u8]) -> Reading {
    let mut decoder = read::Decoder::new(input);
    let mut output = Vec::new();
    let mut piece = [0_u8; 4_093];
    loop {
        match decoder.read(&mut piece) {
            Ok(0) => {
                return Reading {
                    output,
                    refusal: None,
                };
            }
            Ok(count) => output.extend_from_slice(piece.get(..count).unwrap_or_default()),
            Err(error) => {
                let refusal = refusal_or_panic(&error);
                let again = decoder.read(&mut piece);
                match again {
                    Err(error_again) => {
                        assert_eq!(
                            refusal_or_panic(&error_again),
                            refusal,
                            "a second refusal differs"
                        );
                    }
                    Ok(count) => panic!("{count} bytes given after the refusal {refusal:?}"),
                }
                return Reading {
                    output,
                    refusal: Some(refusal),
                };
            }
        }
    }
}

fn refusal_or_panic(error: &std::io::Error) -> DecodeError {
    match refusal_of(error) {
        Some(refusal) => *refusal,
        None => panic!("an error that is not a refusal: {error}"),
    }
}

/// The bytes given before `refusal` are those of the input cut just before the shortest
/// prefix that raises it (found by bisection: a prefix shorter than the refusing block
/// is only cut short, a longer one raises the refusal).
fn check_prefix_before_refusal(input: &[u8], reading: &Reading, refusal: DecodeError) {
    if matches!(refusal, DecodeError::Truncated { .. }) {
        return;
    }
    let mut shortest_refusing = input.len();
    let mut longest_not_refusing = 0;
    while shortest_refusing - longest_not_refusing > 1 {
        let middle = longest_not_refusing + (shortest_refusing - longest_not_refusing) / 2;
        let prefix = input.get(..middle).unwrap_or_default();
        if read_once(prefix).refusal == Some(refusal) {
            shortest_refusing = middle;
        } else {
            longest_not_refusing = middle;
        }
    }
    let before = read_once(input.get(..longest_not_refusing).unwrap_or_default());
    assert!(
        reading.output == before.output,
        "{} bytes given before the refusal, {} decoded before the refusing block",
        reading.output.len(),
        before.output.len()
    );
}

fn read_once(input: &[u8]) -> Reading {
    let mut output = Vec::new();
    match read::Decoder::new(input).read_to_end(&mut output) {
        Ok(_) => Reading {
            output,
            refusal: None,
        },
        Err(error) => Reading {
            output,
            refusal: Some(refusal_or_panic(&error)),
        },
    }
}
