// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Compression with a raw-content dictionary, then our decoder: the class
//! `raw_dictionary_round_trip` of libzstd's OSS-Fuzz targets.
//!
//! The first byte chooses the level; the next two a length (up to 64 KiB); that many
//! bytes are the dictionary's content, the rest is the input. Raw content of any size is
//! history, empty and tiny included, and a content larger than a frame's window tests
//! the window rule at the dictionary's edge. Property: the frame always decodes to the
//! input; the header never names a raw dictionary.

#![no_main]
#![allow(
    clippy::panic,
    reason = "a fuzz target reports a broken property by panicking: libFuzzer keeps the input"
)]

use bitcoin2050_zstd::dictionary::DICTIONARY_MAGIC_NUMBER;
use bitcoin2050_zstd::frame_info::{FrameHead, frame_head};
use bitcoin2050_zstd_fuzz::dictionaries::{checked_round_trip, settings_of_byte};
use libfuzzer_sys::fuzz_target;

const CONTENT_LENGTH_BYTES: usize = 2;
/// A frame starts with its 4-byte magic number (RFC 8878, 3.1.1).
const MAGIC_NUMBER_BYTES: usize = 4;

fuzz_target!(|data: &[u8]| {
    let Some((settings, rest)) = data.split_first() else {
        return;
    };
    let (level, naming) = settings_of_byte(*settings);
    let Some((length_bytes, after_length)) = rest.split_first_chunk::<CONTENT_LENGTH_BYTES>()
    else {
        return;
    };
    let length = usize::from(u16::from_le_bytes(*length_bytes));
    let Some((content, input)) = after_length.split_at_checked(length) else {
        return;
    };
    // Bytes that start with the formatted dictionary's magic number are parsed as one.
    let starts_formatted =
        content.get(..MAGIC_NUMBER_BYTES) == Some(&DICTIONARY_MAGIC_NUMBER.to_le_bytes()[..]);
    if starts_formatted {
        return;
    }
    let Some(frame) = checked_round_trip(input, level, content, naming) else {
        panic!("raw content is never refused");
    };
    let Ok(FrameHead::Zstandard(header)) = frame_head(&frame) else {
        panic!("a frame without its header");
    };
    assert!(
        header.dictionary_id.is_none(),
        "the header of a raw dictionary's frame names a dictionary"
    );
});
