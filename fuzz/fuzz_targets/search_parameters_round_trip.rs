// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The searching strategies with given parameters, on arbitrary bytes: every frame gives its
//! input back. At the levels' own parameters, the rings, tables and windows only wrap on inputs
//! of megabytes, which no other target reaches; here they are as small as the public parameters
//! allow, and wrap within a few dozen bytes (a tree read slots of its ring already written
//! again, and only a test with a small ring saw it). The input is compressed at once, or
//! written with a flush after each piece: the finder's buffer then ends where the input goes on
//! (a tree ordered by bytes not yet known).
//!
//! The first seven bytes choose the strategy (`greedy` to `btultra2`) and the pieces, then
//! `windowLog` (10 to 17), `hashLog` and `chainLog` (6 to 17), `searchLog` (1 to 8),
//! `minMatch` (3 to 6) and `targetLength` (1 to 224, then from 1,022 to its largest); the
//! rest is the input. One frame in sixteen is read by the reference program too (`ZSTD_REFERENCE`, by
//! default `zstd`).

#![no_main]
#![allow(
    clippy::panic,
    reason = "a fuzz target reports a broken property by panicking: libFuzzer keeps the input"
)]

use std::io::Write;

use bitcoin2050_zstd::parameters::{CompressionStrategy, LARGEST_TARGET_LENGTH};
use bitcoin2050_zstd::stream::write;
use bitcoin2050_zstd::{
    CompressionLevel, CompressionParameter, CompressionParameters, DecoderLimits,
    REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, compress_with_parameters, decompress,
};
use bitcoin2050_zstd_fuzz::reference_decoded;
use libfuzzer_sys::fuzz_target;

const CHOICE_BYTES: usize = 7;
/// The level the parameters replace those of: one whose engine searches.
const REPLACED_LEVEL: i32 = 19;
/// `ZSTD_greedy` (3), and the seven strategies from it on.
const FIRST_SEARCHING_STRATEGY: u32 = 3;
const SEARCHING_STRATEGIES: u32 = 7;
/// Our decoder reads every frame; the reference program, run as an external process, takes too long for more
/// than one in this many.
const INPUTS_FOR_ONE_THE_REFERENCE_READS: usize = 16;
/// The pieces flushed one after the other; `None` compresses the input at once.
const PIECE_BYTES: [Option<usize>; 6] = [None, Some(1), Some(5), Some(18), Some(64), Some(200)];

fuzz_target!(|data: &[u8]| {
    let Some((choices, input)) = data.split_first_chunk::<CHOICE_BYTES>() else {
        return;
    };
    let Some(parameters) = parameters_from(*choices) else {
        return;
    };
    let [first_choice, ..] = *choices;
    let piece_choice = usize::from(first_choice) / 7 % PIECE_BYTES.len();
    let piece_bytes = PIECE_BYTES.get(piece_choice).copied().flatten();
    let frame = match piece_bytes {
        Some(piece_bytes) => flushed_frame(input, piece_bytes, &parameters),
        None => compress_with_parameters(input, &parameters),
    };
    let output_limit = u64::try_from(input.len()).unwrap_or(u64::MAX);
    let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, output_limit);
    let decoded = decompress(&frame, &limits, None);
    assert!(
        decoded.as_deref() == Ok(input),
        "round trip failed in pieces of {piece_bytes:?} with {parameters:?}"
    );
    if input
        .len()
        .is_multiple_of(INPUTS_FOR_ONE_THE_REFERENCE_READS)
    {
        assert!(
            reference_decoded(&frame).as_deref() == Some(input),
            "the reference reads something else in pieces of {piece_bytes:?} with {parameters:?}"
        );
    }
});

/// The frame of the input written in pieces, a flush after each.
fn flushed_frame(input: &[u8], piece_bytes: usize, parameters: &CompressionParameters) -> Vec<u8> {
    let mut encoder = write::Encoder::with_parameters(Vec::new(), parameters);
    for piece in input.chunks(piece_bytes) {
        let written = encoder.write_all(piece).and_then(|()| encoder.flush());
        assert!(written.is_ok(), "a write to a vector was refused");
    }
    match encoder.finish() {
        Ok(frame) => frame,
        Err(error) => panic!("finish refused: {error}"),
    }
}

/// The target a byte chooses: short, or around the longest match the encoder prices length by
/// length (1,024) and past it.
fn target_length_from(choice: u32) -> u32 {
    const SHORT_TARGETS: u32 = 224;
    match choice.checked_sub(SHORT_TARGETS) {
        None => 1 + choice,
        Some(31) => LARGEST_TARGET_LENGTH,
        Some(past) => 1_022 + past,
    }
}

/// The parameters the first bytes choose; `None` if the library refuses them.
fn parameters_from(choices: [u8; CHOICE_BYTES]) -> Option<CompressionParameters> {
    let [
        strategy_choice,
        window_log,
        hash_log,
        chain_log,
        search_log,
        min_match,
        target_length,
    ] = choices.map(u32::from);
    let strategy_value = FIRST_SEARCHING_STRATEGY + strategy_choice % SEARCHING_STRATEGIES;
    let strategy = CompressionStrategy::from_reference_value(strategy_value).ok()?;
    let level = CompressionLevel::new(REPLACED_LEVEL).ok()?;
    let mut parameters = CompressionParameters::new(level);
    for parameter in [
        CompressionParameter::Strategy(Some(strategy)),
        CompressionParameter::WindowLog(Some(10 + window_log % 8)),
        CompressionParameter::HashLog(Some(6 + hash_log % 12)),
        CompressionParameter::ChainLog(Some(6 + chain_log % 12)),
        CompressionParameter::SearchLog(Some(1 + search_log % 8)),
        CompressionParameter::MinMatch(Some(3 + min_match % 4)),
        CompressionParameter::TargetLength(Some(target_length_from(target_length))),
    ] {
        parameters.set(parameter).ok()?;
    }
    Some(parameters)
}
