// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Our frames compressed with a dictionary, read by the reference zstd program with the same
//! dictionary: `zstd -d -D` of the program in `ZSTD_REFERENCE`, run as an external process.
//!
//! The first byte chooses the level and whether the header names the dictionary; the
//! second one of the three committed formatted dictionaries, whose files the reference
//! reads; the rest is the input. Property: the reference accepts the frame and gives the
//! input back, and so does our decoder.

#![no_main]
#![allow(
    clippy::panic,
    reason = "a fuzz target reports a broken property by panicking: libFuzzer keeps the input"
)]

use bitcoin2050_zstd_fuzz::ReferenceVerdict;
use bitcoin2050_zstd_fuzz::dictionaries::{
    COMMITTED_FORMATTED_DICTIONARIES, COMMITTED_FORMATTED_DICTIONARY_PATHS, checked_round_trip,
    settings_of_byte,
};
use bitcoin2050_zstd_fuzz::{reference_program, run_reference};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Some((&[settings, choice], input)) = data.split_first_chunk::<2>() else {
        return;
    };
    let (level, naming) = settings_of_byte(settings);
    let dictionary_index = usize::from(choice) % COMMITTED_FORMATTED_DICTIONARIES.len();
    let (Some(dictionary), Some(path)) = (
        COMMITTED_FORMATTED_DICTIONARIES.get(dictionary_index),
        COMMITTED_FORMATTED_DICTIONARY_PATHS.get(dictionary_index),
    ) else {
        return;
    };
    let Some(frame) = checked_round_trip(input, level, dictionary, naming) else {
        panic!("a committed dictionary is refused");
    };
    let output_limit = u64::try_from(input.len()).unwrap_or(u64::MAX);
    match run_reference(&reference_program(), &["-D", path], &frame, output_limit) {
        ReferenceVerdict::Accepted(output) => {
            assert!(
                output == input,
                "the reference reads another output at {level:?}"
            );
        }
        ReferenceVerdict::AcceptedBeyondLimit => panic!("the reference reads more than the input"),
        ReferenceVerdict::Refused => panic!("the reference refuses our frame at {level:?}"),
    }
});
