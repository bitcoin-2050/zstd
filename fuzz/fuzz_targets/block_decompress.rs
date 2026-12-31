// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! One compressed block, against the reference zstd program: the class `block_decompress` of
//! libzstd's OSS-Fuzz targets.
//!
//! The input is the body of one compressed block: the frame around it is written here, so
//! that every execution reaches the block's literals and sequences instead of being spent
//! on frame headers (`decode_no_panic` and `decode_against_reference` fuzz those). The
//! first byte chooses the window, 1 KiB to 128 KiB (`Window_Descriptor` exponents 0 to 7,
//! no mantissa: RFC 8878, 3.1.1.1.2); the rest, cut to the window (a block is at most the
//! window: `Block_Maximum_Size`, RFC 8878, 3.1.1.2.3), is the block. The frame has no
//! content size and no checksum.
//!
//! Agreement with the reference (path in `ZSTD_REFERENCE`) as in
//! `decode_against_reference`: both refuse, or both accept with the same output; a
//! refusal of ours that the reference does not make is excused only by the window rule
//! confirmed from the input, or by the strict reference refusing too.

#![no_main]
#![allow(
    clippy::panic,
    reason = "a fuzz target reports a broken property by panicking: libFuzzer keeps the input"
)]

use bitcoin2050_zstd::error::LimitExceeded;
use bitcoin2050_zstd::frame_info::FRAME_MAGIC_NUMBER;
use bitcoin2050_zstd::{
    DecodeError, DecoderLimits, REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, decompress,
};
use bitcoin2050_zstd_fuzz::{
    DictionaryUse, ReferenceVerdict, is_confirmed_window_rule, is_refused_by_strict_reference,
    reference_program, run_reference,
};
use libfuzzer_sys::fuzz_target;

/// Output compared per input: a block regenerates at most 128 KiB.
const OUTPUT_LIMIT_BYTES: u64 = 1 << 20;
/// `Window_Descriptor` exponents 0 to 7: windows of `2^(10 + exponent)` bytes.
const WINDOW_EXPONENT_COUNT: u8 = 8;
/// The exponent's place in the `Window_Descriptor` byte (RFC 8878, 3.1.1.1.2).
const WINDOW_EXPONENT_SHIFT: u32 = 3;
/// The smallest window: `2^10` bytes.
const SMALLEST_WINDOW_LOG: u32 = 10;
/// A frame header descriptor with no content size, no single segment, no checksum and
/// no dictionary identifier (RFC 8878, 3.1.1.1.1).
const PLAIN_DESCRIPTOR: u8 = 0;
/// `Block_Type` 2, compressed (RFC 8878, 3.1.1.2.2), above the `Last_Block` flag; the
/// `Block_Size` above both (RFC 8878, 3.1.1.2).
const COMPRESSED_BLOCK_TYPE: u32 = 2;
const BLOCK_SIZE_SHIFT: u32 = 3;
const LAST_BLOCK_FLAG: u32 = 1;

fuzz_target!(|data: &[u8]| {
    let Some((window_choice, block_body)) = data.split_first() else {
        return;
    };
    let frame = framed_block(*window_choice, block_body);
    let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, OUTPUT_LIMIT_BYTES);
    let ours = decompress(&frame, &limits, None);
    if let Err(DecodeError::Limit(LimitExceeded::Output { .. })) = ours {
        return;
    }
    let reference = run_reference(&reference_program(), &[], &frame, OUTPUT_LIMIT_BYTES);
    match (ours, reference) {
        (Ok(our_output), ReferenceVerdict::Accepted(reference_output)) => {
            assert!(our_output == reference_output, "outputs differ");
        }
        (Ok(_), ReferenceVerdict::AcceptedBeyondLimit) => {
            panic!("we stopped below the limit, the reference went past it");
        }
        (Ok(_), ReferenceVerdict::Refused) => {
            panic!("we accept a block the reference refuses");
        }
        (Err(error), ReferenceVerdict::Accepted(_) | ReferenceVerdict::AcceptedBeyondLimit) => {
            let is_explained = is_confirmed_window_rule(&error, &frame, DictionaryUse::Without)
                || is_refused_by_strict_reference(&[], &frame, OUTPUT_LIMIT_BYTES);
            assert!(
                is_explained,
                "the reference accepts, we refuse with {error:?}"
            );
        }
        (Err(_), ReferenceVerdict::Refused) => {}
    }
});

/// A frame of one last compressed block holding `block_body`, cut to the window chosen
/// by `window_choice`.
fn framed_block(window_choice: u8, block_body: &[u8]) -> Vec<u8> {
    let window_exponent = window_choice % WINDOW_EXPONENT_COUNT;
    let window_bytes = 1_usize << (SMALLEST_WINDOW_LOG + u32::from(window_exponent));
    let block = block_body.get(..window_bytes).unwrap_or(block_body);
    let block_bytes = u32::try_from(block.len()).unwrap_or(0);
    let block_header =
        (block_bytes << BLOCK_SIZE_SHIFT) | (COMPRESSED_BLOCK_TYPE << 1) | LAST_BLOCK_FLAG;
    let [header_low, header_middle, header_high, _] = block_header.to_le_bytes();
    let mut frame = Vec::with_capacity(block.len() + 9);
    frame.extend_from_slice(&FRAME_MAGIC_NUMBER.to_le_bytes());
    frame.push(PLAIN_DESCRIPTOR);
    frame.push(window_exponent << WINDOW_EXPONENT_SHIFT);
    frame.extend_from_slice(&[header_low, header_middle, header_high]);
    frame.extend_from_slice(block);
    frame
}
