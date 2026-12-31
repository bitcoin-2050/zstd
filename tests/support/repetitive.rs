// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! What recorders and meters write: runs of zeros, columns of numbers that stay or move by one,
//! timestamps. Nearly every position has a long match there.

use bitcoin2050_zstd::{ChecksumOption, CompressionLevel, EncoderOptions, compress};

/// Above 256 KiB: the levels have their largest windows and tables.
pub(crate) const CONTENT_BYTES: usize = 900_000;
pub(crate) const STRONG_LEVELS: [i32; 6] = [16, 17, 18, 19, 20, 22];

/// `SplitMix64`'s output function (Steele, Lea, Flood, OOPSLA 2014): well-mixed words.
fn split_mix(index: u64) -> u64 {
    let mut mixed = index.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    mixed ^ (mixed >> 31)
}

/// Zeros, and a small number every hundred bytes or so.
pub(crate) fn rare_events() -> Vec<u8> {
    let byte = |index: usize| {
        let draw = split_mix(index as u64);
        if draw.is_multiple_of(120) {
            1 + draw.to_le_bytes()[7] % 20
        } else {
            0
        }
    };
    (0..CONTENT_BYTES).map(byte).collect()
}

/// Eight sensors in 32-bit integers, one after the other, each value the one before or next to it.
pub(crate) fn slow_sensors() -> Vec<u8> {
    let mut values = [200_i32, 185, 310, 95, 140, 260, 77, 222];
    let mut bytes = Vec::with_capacity(CONTENT_BYTES);
    for row in 0..CONTENT_BYTES / 4 {
        let draw = split_mix(row as u64);
        let sensor = row / 4_096 % values.len();
        values[sensor] += match draw % 18 {
            0 => 1,
            1 => -1,
            _ => 0,
        };
        bytes.extend_from_slice(&values[sensor].to_le_bytes());
    }
    bytes
}

/// Milliseconds since 1970 in 64 bits, one a second, a few of them late.
pub(crate) fn timestamps(byte_count: usize) -> Vec<u8> {
    let timestamp = |second: u64| {
        let draw = split_mix(second);
        let late = if draw.is_multiple_of(20) {
            draw >> 62
        } else {
            0
        };
        1_767_225_600_000 + 1_000 * second + late
    };
    let seconds = 0..byte_count as u64 / 8;
    seconds
        .flat_map(|second| timestamp(second).to_le_bytes())
        .collect()
}

/// Small numbers that nearly repeat themselves, and stretches of zeros: the same kilobyte comes back,
/// with a byte changed here and there.
pub(crate) fn near_repeats() -> Vec<u8> {
    let byte = |index: u64| {
        let is_zero = index / 60 % 16 > 12;
        let small = index.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 61;
        if is_zero { 0 } else { small.to_le_bytes()[0] }
    };
    (0..CONTENT_BYTES as u64).map(byte).collect()
}

pub(crate) fn frame_at(content: &[u8], level: i32) -> Vec<u8> {
    let options = EncoderOptions::new(CompressionLevel::new(level).unwrap())
        .with_checksum(ChecksumOption::Omitted);
    compress(content, &options)
}
