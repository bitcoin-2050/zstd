// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Streams flushed after each write, at the smallest windows and tables the public
//! parameters allow: every ring wraps within a few dozen bytes, and the finder's buffer ends
//! again and again where the input goes on. Shared by `tests/buffer_ends.rs` and
//! `examples/flushed_frames.rs`, whose frames the reference reads.

use std::io::Write;

use bitcoin2050_zstd::parameters::{
    CompressionParameter, CompressionParameters, CompressionStrategy,
};
use bitcoin2050_zstd::stream::write;
use bitcoin2050_zstd::{ChecksumOption, CompressionLevel};

use super::inputs::SeededBytes;

/// The searching strategies, `greedy` (3) to `btultra2` (9).
const FIRST_SEARCHING_STRATEGY: u32 = 3;
const SEARCHING_STRATEGIES: u32 = 7;
const WRITE_SIZES: [usize; 6] = [1, 5, 18, 64, 200, 700];
const TARGET_LENGTHS: [u32; 4] = [8, 48, 256, 999];

/// An input, what it is compressed with, and the sizes of its writes.
pub(crate) struct FlushedCase {
    pub(crate) input: Vec<u8>,
    pub(crate) parameters: CompressionParameters,
    pub(crate) write_bytes: usize,
    pub(crate) name: String,
}

/// The case of `seed`: the same on every machine.
pub(crate) fn flushed_case(seed: u64) -> FlushedCase {
    let mut draws = SeededBytes::new(seed);
    let strategy_value = FIRST_SEARCHING_STRATEGY + number(&mut draws, SEARCHING_STRATEGIES);
    let window_log = 10 + number(&mut draws, 3);
    let hash_log = 6 + number(&mut draws, 6);
    let chain_log = 6 + number(&mut draws, 6);
    let search_log = 1 + number(&mut draws, 6);
    let min_match = 3 + number(&mut draws, 4);
    let target_length = TARGET_LENGTHS[draws.below_usize(TARGET_LENGTHS.len())];
    let write_bytes = WRITE_SIZES[draws.below_usize(WRITE_SIZES.len())];
    let length = 20 + draws.below_usize(4_000);
    let strategy = CompressionStrategy::from_reference_value(strategy_value).unwrap();
    let mut parameters = CompressionParameters::new(CompressionLevel::new(19).unwrap());
    for parameter in [
        CompressionParameter::Checksum(ChecksumOption::Omitted),
        CompressionParameter::Strategy(Some(strategy)),
        CompressionParameter::WindowLog(Some(window_log)),
        CompressionParameter::HashLog(Some(hash_log)),
        CompressionParameter::ChainLog(Some(chain_log)),
        CompressionParameter::SearchLog(Some(search_log)),
        CompressionParameter::MinMatch(Some(min_match)),
        CompressionParameter::TargetLength(Some(target_length)),
    ] {
        parameters.set(parameter).unwrap();
    }
    FlushedCase {
        input: repetitive(&mut draws, length),
        parameters,
        write_bytes,
        name: format!(
            "seed {seed}: {strategy:?}, windowLog {window_log}, hashLog {hash_log}, \
             chainLog {chain_log}, searchLog {search_log}, minMatch {min_match}, \
             targetLength {target_length}, writes of {write_bytes}"
        ),
    }
}

fn number(draws: &mut SeededBytes, bound: u32) -> u32 {
    u32::try_from(draws.below(u64::from(bound))).unwrap()
}

/// Runs, copies of what came before, and letters of a small alphabet: suffixes equal for
/// long, then told apart by one byte.
fn repetitive(draws: &mut SeededBytes, length: usize) -> Vec<u8> {
    let mut bytes: Vec<u8> = Vec::with_capacity(length + 32);
    while bytes.len() < length {
        match draws.below(4) {
            0 => {
                let run = 1 + draws.below_usize(24);
                let byte = b'a' + draws.next_byte() % 3;
                bytes.extend(std::iter::repeat_n(byte, run));
            }
            1 if bytes.len() > 9 => {
                let start = draws.below_usize(bytes.len() - 8);
                let end = bytes.len().min(start + 8 + draws.below_usize(40));
                bytes.extend_from_within(start..end);
            }
            _ => bytes.push(b'a' + draws.next_byte() % 4),
        }
    }
    bytes.truncate(length);
    bytes
}

/// The frame of `pieces` written one after the other, a flush after each.
pub(crate) fn flushed_frame<'pieces>(
    pieces: impl IntoIterator<Item = &'pieces [u8]>,
    parameters: &CompressionParameters,
) -> Vec<u8> {
    let mut encoder = write::Encoder::with_parameters(Vec::new(), parameters);
    for piece in pieces {
        encoder.write_all(piece).unwrap();
        encoder.flush().unwrap();
    }
    encoder.finish().unwrap()
}
