// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Our decoder against the reference zstd program on the same bytes. The reference runs as an
//! external process (`zstd -d -c -q`, path in `ZSTD_REFERENCE`, by default `zstd`), never
//! linked.
//!
//! Agreement: both refuse, or both accept with the same output. When the reference accepts
//! and we refuse, the disagreement is explained only in three ways:
//! - the window rule, which the reference checks only in its fuzzing builds (`zstd@5a241e6
//!   lib/decompress/zstd_decompress_block.c`, `ZSTD_assertValidSequence`), and only with values
//!   that the input's own frame headers confirm (`is_confirmed_window_rule`);
//! - Huffman-coded literals that the reference accepts against the format, in three cases that are listed
//!   (`is_known_huffman_permissiveness`);
//! - the strict reference, a `zstd` built from the commit `5a241e6` of its repository (path in
//!   `ZSTD_STRICT_REFERENCE`; the target refuses to run without it), refuses the input too: a
//!   permissiveness of the released reference that its later code has fixed. zstd 1.6.0 still
//!   accepts `28b52ffd 2000 0300 0061`, an RLE block in a frame of window 0;
//!   `doc/decompressor_permissive.md` lists most of the others.
//!
//! Anything else stops the fuzzer. Dictionaries are compared by
//! `decode_against_reference_with_dictionary`.

#![no_main]
#![allow(
    clippy::panic,
    reason = "a fuzz target reports a broken property by panicking: libFuzzer keeps the input"
)]

use bitcoin2050_zstd::error::LimitExceeded;
use bitcoin2050_zstd::{
    DecodeError, DecoderLimits, REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, decompress,
};
use bitcoin2050_zstd_fuzz::{
    DictionaryUse, ReferenceVerdict, is_confirmed_window_rule, is_known_huffman_permissiveness,
    is_refused_by_strict_reference, reference_program, run_reference,
};
use libfuzzer_sys::fuzz_target;

/// Output compared per input: 4 MiB. Beyond it, both outputs are cut and only the
/// verdicts are compared.
const OUTPUT_LIMIT_BYTES: u64 = 4 << 20;

fuzz_target!(|data: &[u8]| {
    if data.is_empty() {
        return;
    }
    let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, OUTPUT_LIMIT_BYTES);
    let ours = decompress(data, &limits, None);
    if let Err(DecodeError::Limit(LimitExceeded::Output { .. })) = ours {
        return;
    }
    let reference = run_reference(&reference_program(), &[], data, OUTPUT_LIMIT_BYTES);
    match (ours, reference) {
        (Ok(our_output), ReferenceVerdict::Accepted(reference_output)) => {
            assert!(our_output == reference_output, "outputs differ");
        }
        (Ok(_), ReferenceVerdict::AcceptedBeyondLimit) => {
            panic!("we stopped below the limit, the reference went past it");
        }
        (Ok(_), ReferenceVerdict::Refused) => {
            panic!("we accept a frame the reference refuses");
        }
        (Err(error), ReferenceVerdict::Accepted(_) | ReferenceVerdict::AcceptedBeyondLimit) => {
            let is_explained = is_known_huffman_permissiveness(&error)
                || is_confirmed_window_rule(&error, data, DictionaryUse::Without)
                || is_refused_by_strict_reference(&[], data, OUTPUT_LIMIT_BYTES);
            assert!(
                is_explained,
                "the reference accepts, we refuse with {error:?}"
            );
        }
        (Err(_), ReferenceVerdict::Refused) => {}
    }
});
