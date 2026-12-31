// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Whatever is asked for with [`CompressionParameters`], what is written opens to what was given: every
//! strategy at every level, then settings and contents drawn at random. Both libraries open each frame.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

mod support;

use std::num::NonZeroUsize;

use bitcoin2050_zstd::parameters::{CompressionStrategy, compress_with_parameters};
use bitcoin2050_zstd::{
    CompressionLevel, CompressionParameter, CompressionParameters, DecoderLimits, decompress,
};
use support::inputs::SeededBytes;
use support::streams::{Flushing, write_through_encoder};

const STRATEGIES: [CompressionStrategy; 9] = [
    CompressionStrategy::Fast,
    CompressionStrategy::DoubleFast,
    CompressionStrategy::Greedy,
    CompressionStrategy::Lazy,
    CompressionStrategy::LazyTwo,
    CompressionStrategy::BinaryTreeLazyTwo,
    CompressionStrategy::BinaryTreeOptimal,
    CompressionStrategy::BinaryTreeUltra,
    CompressionStrategy::BinaryTreeUltraTwo,
];
/// The levels whose rows differ on small contents, and two fast ones.
const LEVELS: [i32; 13] = [-7, -1, 1, 2, 3, 4, 5, 7, 9, 13, 16, 19, 22];

fn at_level(level: i32) -> CompressionParameters {
    CompressionParameters::new(CompressionLevel::new(level).unwrap())
}

/// Letters drawn at random among a few, and copies of what came before: short matches everywhere, that
/// end anywhere.
fn copies(random: &mut SeededBytes, byte_count: usize) -> Vec<u8> {
    let letter_count = 2 + random.below(200);
    let longest_copy = 3 + random.below_usize(60);
    let mut content = Vec::with_capacity(byte_count + longest_copy);
    while content.len() < byte_count {
        if content.is_empty() || random.below(3) != 0 {
            content.push(u8::try_from(random.below(letter_count)).unwrap());
            continue;
        }
        let from = random.below_usize(content.len());
        for position in from..from + 2 + random.below_usize(longest_copy) {
            content.push(content[position]);
        }
    }
    content
}

fn assert_both_libraries_open(frame: &[u8], content: &[u8], settings: &str) {
    let limits = DecoderLimits::for_output(1 << 24);
    let ours = decompress(frame, &limits, None);
    assert!(
        ours.is_ok_and(|opened| opened == content),
        "{settings}, {} bytes",
        content.len()
    );
    let theirs = zstd::bulk::decompress(frame, content.len());
    assert!(theirs.is_ok_and(|opened| opened == content), "{settings}");
}

/// The rows of levels 1 to 3 have a target length of 0. The strategies that look for the best sequences
/// then took a place without a match for one, the match found last: these 22 bytes opened to others.
#[test]
fn breaking_a_level_without_a_target_length_takes_no_place_for_a_match() {
    let content = b"fgjlbcdefgjlbcefgijklm";
    for strategy in STRATEGIES {
        for level in LEVELS {
            let mut parameters = at_level(level);
            let strategy_set = CompressionParameter::Strategy(Some(strategy));
            parameters.set(strategy_set).unwrap();
            let shortest = CompressionParameter::TargetLength(Some(1));
            for target_length in [None, Some(shortest)] {
                if let Some(target_length) = target_length {
                    parameters.set(target_length).unwrap();
                }
                let frame = compress_with_parameters(content, &parameters);
                let settings = format!("{strategy:?} at level {level}, {target_length:?}");
                assert_both_libraries_open(&frame, content, &settings);
            }
        }
    }
}

#[test]
fn passing_every_strategy_at_every_level_opens_to_what_was_given() {
    let mut random = SeededBytes::new(20_501_227);
    let mut contents: Vec<Vec<u8>> = [2_000, 20_000, 150_000]
        .map(|byte_count| copies(&mut random, byte_count))
        .into();
    contents.extend((0..60).map(|number| copies(&mut random, 30 + 5 * number)));
    for strategy in STRATEGIES {
        for level in LEVELS {
            let mut parameters = at_level(level);
            let strategy_set = CompressionParameter::Strategy(Some(strategy));
            parameters.set(strategy_set).unwrap();
            for content in &contents {
                let frame = compress_with_parameters(content, &parameters);
                let settings = format!("{strategy:?} at level {level}");
                assert_both_libraries_open(&frame, content, &settings);
            }
        }
    }
}

/// One setting out of three is drawn, in the range that it may have.
fn drawn_settings(random: &mut SeededBytes) -> CompressionParameters {
    let mut parameters = at_level(LEVELS[random.below_usize(LEVELS.len())]);
    let strategy = STRATEGIES[random.below_usize(STRATEGIES.len())];
    let threads = NonZeroUsize::new(1 + random.below_usize(3));
    let mut between = |smallest: u64, largest: u64| {
        let value = smallest + random.below(largest - smallest + 1);
        Some(u32::try_from(value).unwrap())
    };
    let settings = [
        CompressionParameter::Strategy(Some(strategy)),
        CompressionParameter::WindowLog(between(10, 22)),
        CompressionParameter::HashLog(between(6, 20)),
        CompressionParameter::MinMatch(between(3, 7)),
        CompressionParameter::ChainLog(between(6, 20)),
        CompressionParameter::SearchLog(between(1, 8)),
        CompressionParameter::TargetLength(between(1, 4)),
        CompressionParameter::TargetLength(between(5, 1_100)),
        CompressionParameter::LongDistance(between(20, 22)),
        CompressionParameter::Threads(threads),
    ];
    for setting in settings {
        if random.below(3) == 0 {
            parameters.set(setting).unwrap();
        }
    }
    parameters
}

#[test]
fn derived_settings_drawn_at_random_open_to_what_was_given() {
    const TURNS: u64 = 1_500;
    for seed in 0..TURNS {
        let mut random = SeededBytes::new(seed);
        let parameters = drawn_settings(&mut random);
        let most_bytes = [30, 400, 5_000, 40_000][random.below_usize(4)];
        let byte_count = 1 + random.below_usize(most_bytes);
        let content = copies(&mut random, byte_count);
        let write_bytes = 1 + random.below_usize(9_000);

        let whole = compress_with_parameters(&content, &parameters);
        let (streamed, _) =
            write_through_encoder(&content, write_bytes, &parameters, None, Flushing::Never);

        for frame in [whole, streamed] {
            assert_both_libraries_open(&frame, &content, &format!("seed {seed}: {parameters:?}"));
        }
    }
}
