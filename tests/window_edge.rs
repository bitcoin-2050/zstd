// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Contents that repeat at the very edge of the window, and one byte past it, at every level and for every strategy.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

mod support;

use bitcoin2050_zstd::parameters::CompressionStrategy;
use bitcoin2050_zstd::{
    ChecksumOption, CompressionLevel, CompressionParameter, CompressionParameters, DecoderLimits,
    EncoderOptions, compress, compress_with_parameters, decompress,
};
use support::inputs::SeededBytes;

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

/// The settings tried: each level, then each strategy, with and without far matches.
fn every_setting(window_log: u32) -> Vec<(String, CompressionParameters)> {
    let mut settings = Vec::new();
    let mut add = |name: String, level: i32, strategy: Option<CompressionStrategy>| {
        let mut parameters = CompressionParameters::new(CompressionLevel::new(level).unwrap());
        parameters
            .set(CompressionParameter::Checksum(ChecksumOption::Omitted))
            .unwrap();
        parameters
            .set(CompressionParameter::WindowLog(Some(window_log)))
            .unwrap();
        parameters
            .set(CompressionParameter::Strategy(strategy))
            .unwrap();
        settings.push((name, parameters));
    };
    for level in (-7..=-1).chain(1..=22) {
        add(format!("level {level}"), level, None);
    }
    for strategy in STRATEGIES {
        add(format!("{strategy:?}"), 9, Some(strategy));
    }
    settings
}

/// The window of a level for a content larger than it (`encode.rs`, `CompressionLevel::window_log`).
fn own_window_bytes(level: i32) -> usize {
    1 << match level {
        ..=2 => 19,
        3..=8 => 21,
        9..=16 => 22,
        _ => 23,
    }
}

/// The same noise at both ends of `period` bytes, and zeros between them: a level goes over these at once, and
/// its tables still hold the first noise when the second comes.
fn noise_and_again_after(period: usize) -> Vec<u8> {
    const NOISE_BYTES: usize = 20_000;
    let mut noise = Vec::new();
    SeededBytes::new(1).fill(&mut noise, NOISE_BYTES);
    let mut content = noise.clone();
    content.resize(period, 0);
    content.extend(noise);
    content
}

/// Noise of `period` bytes, again and again: every match of the content is at a multiple of that distance.
fn repeated_noise(period: usize) -> Vec<u8> {
    let mut content = Vec::new();
    SeededBytes::new(period as u64).fill(&mut content, period);
    content.repeat(5)
}

/// Our decoder refuses an offset past the window, wherever the C library lets it pass when it holds the whole content.
#[test]
fn breaking_no_match_reaches_past_the_window_at_any_level() {
    let limits = DecoderLimits::new(1 << 27, 1 << 24);
    for window_log in [10, 13, 17] {
        let window_bytes = 1_usize << window_log;
        for (name, parameters) in every_setting(window_log) {
            for period in [
                window_bytes - 1,
                window_bytes,
                window_bytes + 1,
                window_bytes + 2,
            ] {
                let content = repeated_noise(period);
                let frame = compress_with_parameters(&content, &parameters);
                let label = format!("{name}, window of {window_bytes}, period of {period}");
                let opened = decompress(&frame, &limits, None);
                assert!(
                    opened.as_ref() == Ok(&content),
                    "{label}: {:?}",
                    opened.err()
                );
                let by_the_c_library = zstd::stream::decode_all(&frame[..]).unwrap();
                assert!(by_the_c_library == content, "{label}");
                if period > window_bytes {
                    assert!(
                        frame.len() >= content.len(),
                        "{label}: {} bytes",
                        frame.len()
                    );
                }
            }
        }
    }
}

/// The windows that the levels choose, of up to eight mebibytes, with the tables that they have for them alone: the
/// setting of a window changes both.
#[test]
fn breaking_no_match_reaches_past_the_window_of_the_level_itself() {
    let limits = DecoderLimits::new(1 << 27, 1 << 24);
    for level in (-7..=19).filter(|level| *level != 0) {
        let window_bytes = own_window_bytes(level);
        let sizes = [
            window_bytes - 1,
            window_bytes,
            window_bytes + 1,
            window_bytes + 2,
        ]
        .map(|period| {
            let content = noise_and_again_after(period);
            let options = EncoderOptions::new(CompressionLevel::new(level).unwrap());
            let frame = compress(&content, &options);
            let opened = decompress(&frame, &limits, None);
            assert!(
                opened.as_ref() == Ok(&content),
                "level {level}, period of {period}: {:?}",
                opened.err()
            );
            assert!(zstd::stream::decode_all(&frame[..]).unwrap() == content);
            frame.len()
        });
        let has_the_noise_once = |frame_bytes: usize| frame_bytes < 30_000;
        assert!(
            !has_the_noise_once(sizes[2]) && !has_the_noise_once(sizes[3]),
            "level {level}: {sizes:?}"
        );
        // The noise was still in the tables. Levels 1 and 2 empty theirs when the content changes, for the zeros.
        let keeps_its_tables = !(1..=2).contains(&level);
        assert_eq!(
            has_the_noise_once(sizes[0]),
            keeps_its_tables,
            "level {level}: {sizes:?}"
        );
        assert_eq!(
            has_the_noise_once(sizes[1]),
            keeps_its_tables,
            "level {level}: {sizes:?}"
        );
    }
}
