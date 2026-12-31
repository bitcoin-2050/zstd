// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The streaming writer on arbitrary input cut arbitrarily: without a flush, its frame is byte
//! for byte the one-shot frame of the same parameters (the input of a fuzz case always fits the
//! writer's buffer); with a flush after each write, its frame decodes to the input by our
//! decoder, by our streaming reader, and by the reference program (`ZSTD_REFERENCE`, by default
//! `zstd`, an external process); a promised size is kept or refused with its exact error.
//!
//! The first two bytes choose: the level (1 to 22), the checksum, the content size
//! option, the size of the writes, whether a flush follows each write, and whether the
//! input's size, or one byte more, is promised. The rest is the input.

#![no_main]
#![allow(
    clippy::panic,
    reason = "a fuzz target reports a broken property by panicking: libFuzzer keeps the input"
)]

use std::io::Write;

use bitcoin2050_zstd::parameters::{
    CompressionParameter, CompressionParameters, DecompressionParameters, compress_with_parameters,
};
use bitcoin2050_zstd::stream::{PledgeError, decode_all, pledge_refusal_of, write};
use bitcoin2050_zstd::{
    ChecksumOption, CompressionLevel, ContentSizeOption, LARGEST_LEVEL, decompress,
};
use bitcoin2050_zstd_fuzz::{ReferenceVerdict, reference_program, run_reference};
use libfuzzer_sys::fuzz_target;

/// The sizes of the writes a case chooses among: one byte, a few, odd sizes, all at once.
const WRITE_SIZES: [usize; 8] = [1, 2, 3, 7, 64, 1_000, 40_000, usize::MAX];

/// What one case writes.
#[derive(Debug, Clone, Copy)]
struct Case {
    write_bytes: usize,
    flushing: Flushing,
    promise: Promise,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Flushing {
    Never,
    AfterEachWrite,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Promise {
    None,
    TheInputSize,
    OneByteMore,
}

fuzz_target!(|data: &[u8]| {
    let Some((&[first, second], input)) = data.split_first_chunk::<2>() else {
        return;
    };
    let parameters = parameters_of(first);
    let case = Case {
        write_bytes: WRITE_SIZES
            .get(usize::from(second & 0b111))
            .copied()
            .unwrap_or(1),
        flushing: if second & 0b1000 == 0 {
            Flushing::Never
        } else {
            Flushing::AfterEachWrite
        },
        promise: match (second >> 4) % 3 {
            0 => Promise::None,
            1 => Promise::TheInputSize,
            _ => Promise::OneByteMore,
        },
    };
    let input_bytes = u64::try_from(input.len()).unwrap_or(u64::MAX);
    let pledged_bytes = match case.promise {
        Promise::None => None,
        Promise::TheInputSize => Some(input_bytes),
        Promise::OneByteMore => Some(input_bytes + 1),
    };
    let written = write_stream(input, case, &parameters, pledged_bytes);
    let frame = match (written, case.promise) {
        (Err(refusal), Promise::OneByteMore) => {
            let expected = PledgeError::NotReached {
                pledged_bytes: input_bytes + 1,
                given_bytes: input_bytes,
            };
            assert_eq!(refusal, expected, "promise refusal differs");
            return;
        }
        (Err(refusal), _) => panic!("unexpected refusal {refusal:?} in {case:?}"),
        (Ok(_), Promise::OneByteMore) => panic!("a promise not kept was accepted: {case:?}"),
        (Ok(frame), _) => frame,
    };
    check_frame(input, &frame, case, &parameters);
});

fn parameters_of(settings: u8) -> CompressionParameters {
    let level_value = i32::from(settings % 32) % LARGEST_LEVEL + 1;
    let Ok(level) = CompressionLevel::new(level_value) else {
        panic!("level {level_value} refused");
    };
    let mut parameters = CompressionParameters::new(level);
    let checksum = if settings & 0x40 == 0 {
        ChecksumOption::Included
    } else {
        ChecksumOption::Omitted
    };
    let content_size = if settings & 0x80 == 0 {
        ContentSizeOption::Included
    } else {
        ContentSizeOption::Omitted
    };
    let set_checksum = parameters.set(CompressionParameter::Checksum(checksum));
    let set_size = parameters.set(CompressionParameter::ContentSize(content_size));
    assert!(
        set_checksum.is_ok() && set_size.is_ok(),
        "the target's own parameters are refused"
    );
    parameters
}

/// The frame, or the promise refusal of the writer.
fn write_stream(
    input: &[u8],
    case: Case,
    parameters: &CompressionParameters,
    pledged_bytes: Option<u64>,
) -> Result<Vec<u8>, PledgeError> {
    let mut encoder = write::Encoder::with_parameters(Vec::new(), parameters);
    let pledged = encoder.set_pledged_source_size(pledged_bytes);
    assert!(
        pledged.is_ok(),
        "a promise refused before the frame started"
    );
    for piece in input.chunks(case.write_bytes.max(1)) {
        if let Err(error) = encoder.write_all(piece) {
            panic!("write refused: {error}");
        }
        if case.flushing == Flushing::AfterEachWrite {
            let flushed = encoder.flush();
            assert!(flushed.is_ok(), "flush refused");
        }
    }
    match encoder.finish() {
        Ok(frame) => Ok(frame),
        Err(error) => match pledge_refusal_of(&error) {
            Some(refusal) => Err(*refusal),
            None => panic!("finish refused: {error}"),
        },
    }
}

fn check_frame(input: &[u8], frame: &[u8], case: Case, parameters: &CompressionParameters) {
    if case.flushing == Flushing::Never {
        let one_shot = compress_with_parameters(input, parameters);
        assert!(
            frame == one_shot,
            "the stream's frame is not the one-shot frame"
        );
        return;
    }
    let limits = DecompressionParameters::default().limits();
    let decoded = decompress(frame, &limits, None);
    assert!(decoded.as_deref() == Ok(input), "our decoder: {decoded:?}");
    let streamed = decode_all(frame);
    assert!(
        streamed.as_deref().ok() == Some(input),
        "our streaming reader differs"
    );
    let output_limit = u64::try_from(input.len()).unwrap_or(u64::MAX);
    let verdict = run_reference(&reference_program(), &[], frame, output_limit);
    match verdict {
        ReferenceVerdict::Accepted(output) => {
            assert!(output == input, "the reference decodes another output");
        }
        ReferenceVerdict::AcceptedBeyondLimit | ReferenceVerdict::Refused => {
            panic!("the reference refuses our flushed frame");
        }
    }
}
