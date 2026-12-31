// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! A content compressed against an older version of it, then opened with that version; opened with another, it is
//! refused or gives something else, and never panics.
//!
//! The first five bytes choose the level, the threads, how large the contents are, how many times the older version is cut, and the seed
//! of what the wrong version holds. The rest writes the older version, and says how the newer one is made of its pieces:
//! kept, left out, given twice, or replaced by bytes of the input.

#![no_main]
#![allow(
    clippy::panic,
    reason = "a fuzz target reports a broken property by panicking: libFuzzer keeps the input"
)]

use std::num::NonZeroUsize;

use bitcoin2050_zstd::{
    CompressionLevel, CompressionParameter, CompressionParameters, DecoderLimits, compress_against,
    decompress_against,
};
use libfuzzer_sys::fuzz_target;

const HEAD_BYTES: usize = 5;
const MOST_THREADS: u8 = 4;
/// Repeated so many times at most, each copy marked: an older version larger than the windows of the fast levels.
const MOST_COPIES: usize = 64;

fuzz_target!(|data: &[u8]| {
    let Some((&[level_choice, threads, copies, cuts, seed], instructions)) =
        data.split_first_chunk::<HEAD_BYTES>()
    else {
        return;
    };
    let level = i32::from(level_choice % 26) - 3;
    let older = older_version(instructions, usize::from(copies) % MOST_COPIES + 1);
    let newer = newer_version(&older, instructions, usize::from(cuts) + 1);
    let parameters = parameters_of(level, usize::from(threads % MOST_THREADS));

    let frame = compress_against(&newer, &older, &parameters);
    let limits = DecoderLimits::for_output(1 << 26);
    let opened = decompress_against(&frame, &older, &limits);
    assert!(
        opened.as_deref() == Ok(newer.as_slice()),
        "the newer version does not come back: {:?}",
        opened.map(|bytes| bytes.len())
    );

    let wrong: Vec<u8> = older.iter().map(|byte| byte ^ seed).collect();
    if let Ok(content) = decompress_against(&frame, &wrong, &limits) {
        // The checksum is there: what it lets through is the content itself.
        assert!(content == newer, "a wrong version went unseen");
    }
    // The bytes of the input are no frame: refused or not, they do no harm.
    drop(decompress_against(instructions, &older, &limits));
});

/// `piece` over and over, each copy after its own number.
fn older_version(piece: &[u8], copies: usize) -> Vec<u8> {
    let mut older = Vec::with_capacity((piece.len() + size_of::<u64>()) * copies);
    for copy in 0..copies {
        older.extend(copy.to_le_bytes());
        older.extend_from_slice(piece);
    }
    older
}

/// The pieces of `older`, each treated as a byte of `instructions` says.
fn newer_version(older: &[u8], instructions: &[u8], cuts: usize) -> Vec<u8> {
    let piece_bytes = older.len().div_ceil(cuts).max(1);
    let mut newer = Vec::with_capacity(older.len());
    let choices = instructions.iter().copied().chain(std::iter::repeat(0));
    for (piece, choice) in older.chunks(piece_bytes).zip(choices) {
        match choice % 4 {
            0 => newer.extend_from_slice(piece),
            1 => {}
            2 => newer.extend([piece, piece].concat()),
            _ => newer.extend(instructions.iter().rev().take(usize::from(choice))),
        }
    }
    newer
}

fn parameters_of(level: i32, threads: usize) -> CompressionParameters {
    let Ok(level) = CompressionLevel::new(level) else {
        panic!("level {level} refused");
    };
    let mut parameters = CompressionParameters::new(level);
    let threads = CompressionParameter::Threads(NonZeroUsize::new(threads));
    assert!(parameters.set(threads).is_ok(), "{threads:?} refused");
    parameters
}
