// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The window descriptor and the limits checked before allocation (RFC 8878, 3.1.1.1.2 and
//! 3.1.1.2).

use bitcoin2050_zstd::limits::{
    DecoderLimits, LimitExceeded, REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES,
};
use bitcoin2050_zstd::window::{
    LARGEST_BLOCK_SIZE_BYTES, LARGEST_WINDOW_BYTES, SMALLEST_WINDOW_BYTES, WindowDescriptor,
    block_maximum_size_bytes,
};

#[test]
fn passing_the_descriptor_examples_give_the_window_of_the_formula() {
    // Exponent 0, mantissa 0: 1 KiB. Exponent 10, mantissa 0: 1 MiB.
    assert_eq!(WindowDescriptor::from_byte(0x00).window_size_bytes(), 1024);
    assert_eq!(
        WindowDescriptor::from_byte(10 << 3).window_size_bytes(),
        1 << 20
    );
    // Exponent 10, mantissa 4: 1 MiB plus four eighths.
    let one_and_a_half_mebibytes = (1 << 20) + (1 << 19);
    assert_eq!(
        WindowDescriptor::from_byte((10 << 3) | 4).window_size_bytes(),
        one_and_a_half_mebibytes
    );
}

#[test]
fn breaking_a_window_above_the_limit_is_refused_with_both_sizes() {
    let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, u64::MAX);
    let largest = WindowDescriptor::from_byte(0xFF).window_size_bytes();
    assert_eq!(
        limits.check_window(largest),
        Err(LimitExceeded::Window {
            window_size_bytes: LARGEST_WINDOW_BYTES,
            limit_bytes: REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES,
        })
    );
}

#[test]
fn breaking_an_output_one_byte_above_the_limit_is_refused() {
    let limits = DecoderLimits::new(SMALLEST_WINDOW_BYTES, 4_000_000);
    assert_eq!(
        limits.check_output(4_000_001),
        Err(LimitExceeded::Output {
            requested_bytes: 4_000_001,
            limit_bytes: 4_000_000,
        })
    );
}

#[test]
fn neutral_a_window_or_an_output_exactly_at_the_limit_is_accepted() {
    let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, 4_000_000);
    assert_eq!(
        limits.check_window(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES),
        Ok(())
    );
    assert_eq!(limits.check_output(4_000_000), Ok(()));
}

#[test]
fn neutral_the_block_maximum_is_the_window_below_128_kib_and_128_kib_above() {
    assert_eq!(
        block_maximum_size_bytes(SMALLEST_WINDOW_BYTES),
        SMALLEST_WINDOW_BYTES
    );
    assert_eq!(block_maximum_size_bytes(1 << 27), LARGEST_BLOCK_SIZE_BYTES);
    assert_eq!(block_maximum_size_bytes(0), 0);
}

#[test]
fn inverse_every_descriptor_is_the_smallest_holding_its_own_window() {
    for descriptor_byte in 0..=u8::MAX {
        let descriptor = WindowDescriptor::from_byte(descriptor_byte);
        let window_size_bytes = descriptor.window_size_bytes();
        assert_eq!(
            WindowDescriptor::smallest_holding(window_size_bytes),
            Some(descriptor)
        );
    }
}

#[test]
fn inverse_the_smallest_holding_descriptor_holds_the_size_and_its_predecessor_does_not() {
    for window_size_bytes in [1, 1023, 1025, 300_000, 1_600_000, 4_000_000, 1 << 27] {
        let descriptor = WindowDescriptor::smallest_holding(window_size_bytes).unwrap();
        assert!(descriptor.window_size_bytes() >= window_size_bytes);
        if let Some(previous_byte) = descriptor.to_byte().checked_sub(1) {
            let previous = WindowDescriptor::from_byte(previous_byte);
            assert!(previous.window_size_bytes() < window_size_bytes);
        }
    }
    assert_eq!(
        WindowDescriptor::smallest_holding(LARGEST_WINDOW_BYTES + 1),
        None
    );
}

#[test]
fn derived_the_window_grows_strictly_with_the_descriptor_byte() {
    let mut previous_window_bytes = 0;
    for descriptor_byte in 0..=u8::MAX {
        let window_size_bytes = WindowDescriptor::from_byte(descriptor_byte).window_size_bytes();
        assert!(window_size_bytes > previous_window_bytes);
        previous_window_bytes = window_size_bytes;
    }
    assert_eq!(
        WindowDescriptor::from_byte(0).window_size_bytes(),
        SMALLEST_WINDOW_BYTES
    );
    assert_eq!(previous_window_bytes, LARGEST_WINDOW_BYTES);
}

#[test]
fn derived_the_limits_for_an_output_keep_the_window_limit_of_the_program() {
    let limits = DecoderLimits::for_output(1_000);
    let written_out = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, 1_000);
    assert_eq!(limits, written_out);
}
