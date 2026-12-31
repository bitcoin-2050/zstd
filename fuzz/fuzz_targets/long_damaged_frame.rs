// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Frames long enough for the loops that take sequences by groups and streams by lanes, which the short
//! inputs of the other targets never reach. The input is a recipe: a level, a few bits to change, then the
//! runs and the copies of a content of 96 KiB. The sound frame opens to the content; the damaged one, whose
//! checksum is kept, is refused or opens to the content too, in one call and as a stream.

#![no_main]

use std::io::Read;

use bitcoin2050_zstd::stream::read;
use bitcoin2050_zstd::{
    ChecksumOption, CompressionLevel, DecoderLimits, EncoderOptions,
    REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, compress, decompress,
};
use libfuzzer_sys::fuzz_target;

const CONTENT_BYTES: usize = 96 << 10;
/// Bytes of the recipe that say one bit to change.
const DAMAGE_BYTES: usize = 3;
const DAMAGED_BITS: usize = 2;
/// Bytes of the recipe that say one run and one copy.
const STEP_BYTES: usize = 4;
const LEVELS: i32 = 6;

/// Runs of drawn bytes and copies of what comes before, as the steps say, over and over.
fn content_of(steps: &[u8]) -> Vec<u8> {
    let mut content: Vec<u8> = Vec::with_capacity(CONTENT_BYTES);
    let mut drawn = 0x9E37_79B9_u32;
    for step in steps.as_chunks::<STEP_BYTES>().0.iter().cycle() {
        if content.len() >= CONTENT_BYTES {
            break;
        }
        let [run_length, match_length, low_distance, high_distance] = *step;
        // A run of nothing and a short copy still go forward.
        for _ in 0..=run_length % 40 {
            drawn = drawn.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let [_, _, _, byte] = (drawn & 0x3F3F_3F3F).to_le_bytes();
            content.push(byte);
        }
        let distance = 1 + usize::from(u16::from_le_bytes([low_distance, high_distance]));
        let source = content.len().saturating_sub(distance);
        for index in source..source + usize::from(match_length) {
            let byte = content.get(index).copied().unwrap_or(0);
            content.push(byte);
        }
    }
    content.truncate(CONTENT_BYTES);
    content
}

fuzz_target!(|recipe: &[u8]| {
    let Some((&level, rest)) = recipe.split_first() else {
        return;
    };
    let Some((damage, steps)) = rest.split_at_checked(DAMAGE_BYTES * DAMAGED_BITS) else {
        return;
    };
    if steps.len() < STEP_BYTES {
        return;
    }
    // Levels -2 to 3: each strategy of one and two tables.
    let Ok(level) = CompressionLevel::new(i32::from(level) % LEVELS - 2) else {
        return;
    };
    let content = content_of(steps);
    let options = EncoderOptions::new(level).with_checksum(ChecksumOption::Included);
    let mut frame = compress(&content, &options);
    let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, u64::MAX);
    assert!(
        decompress(&frame, &limits, None).as_ref() == Ok(&content),
        "a sound frame"
    );
    let bit_count = frame.len() * 8;
    for place in damage.as_chunks::<DAMAGE_BYTES>().0 {
        let [low, middle, high] = *place;
        let bit =
            usize::try_from(u32::from_le_bytes([low, middle, high, 0])).unwrap_or(0) % bit_count;
        if let Some(byte) = frame.get_mut(bit / 8) {
            *byte ^= 1 << (bit % 8);
        }
    }
    let in_one_call = decompress(&frame, &limits, None).ok();
    if let Some(opened) = &in_one_call {
        assert!(
            *opened == content,
            "a damaged frame opened to something else"
        );
    }
    let mut streamed = Vec::new();
    let mut reader = read::Decoder::new(frame.as_slice());
    let is_streamed = reader.read_to_end(&mut streamed).is_ok();
    assert!(
        is_streamed == in_one_call.is_some(),
        "a stream and a call disagree"
    );
    assert!(
        !is_streamed || streamed == content,
        "a stream opened to something else"
    );
});
