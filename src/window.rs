// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The `Window_Descriptor` byte of a frame header and the block size it allows
//! (RFC 8878, sections 3.1.1.1.2 and 3.1.1.2).
//!
//! The window is the distance a match may reach back. It is the first size a decoder
//! learns, so it is the first size compared to a limit before anything is allocated
//! (see [`crate::limits`]).

/// `windowLog = 10 + Exponent`: the smallest window is 1 KiB (RFC 8878, 3.1.1.1.2).
const WINDOW_LOG_OF_EXPONENT_ZERO: u32 = 10;

/// The low three bits of the descriptor are the mantissa, the high five the exponent.
const MANTISSA_BIT_COUNT: u32 = 3;
const MANTISSA_MASK: u8 = 0b111;

/// The mantissa adds `Mantissa` eighths of the base window.
const MANTISSA_STEPS_PER_BASE: u64 = 8;

/// The largest exponent the five bits can carry.
const LARGEST_EXPONENT: u8 = 0b1_1111;

/// The largest block, compressed or regenerated, any frame may hold: 128 KiB
/// (RFC 8878, 3.1.1.2, `Block_Maximum_Size`).
pub(crate) const LARGEST_BLOCK_SIZE_BYTES: u64 = 128 * 1024;

/// The smallest window a descriptor can describe: 1 KiB (exponent 0, mantissa 0).
#[cfg(test)]
pub(crate) const SMALLEST_WINDOW_BYTES: u64 = 1 << WINDOW_LOG_OF_EXPONENT_ZERO;

/// The largest window a descriptor can describe: `(1 << 41) + 7 * (1 << 38)` bytes,
/// 3.75 TiB, about 4.12 TB (RFC 8878, 3.1.1.1.2).
pub(crate) const LARGEST_WINDOW_BYTES: u64 = (1 << 41) + 7 * (1 << 38);

/// A `Window_Descriptor` byte. Every one of the 256 values is a valid descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WindowDescriptor(u8);

impl WindowDescriptor {
    /// The descriptor as read from a frame header.
    #[must_use]
    pub(crate) fn from_byte(descriptor_byte: u8) -> WindowDescriptor {
        WindowDescriptor(descriptor_byte)
    }

    /// The byte written in a frame header.
    #[must_use]
    pub(crate) fn to_byte(self) -> u8 {
        self.0
    }

    /// `Window_Size = windowBase + windowBase / 8 * Mantissa`, with
    /// `windowBase = 1 << (10 + Exponent)`.
    #[must_use]
    pub(crate) fn window_size_bytes(self) -> u64 {
        let exponent = u32::from(self.0 >> MANTISSA_BIT_COUNT);
        let mantissa = u64::from(self.0 & MANTISSA_MASK);
        let window_base_bytes = 1_u64 << (WINDOW_LOG_OF_EXPONENT_ZERO + exponent);
        let mantissa_step_bytes = window_base_bytes / MANTISSA_STEPS_PER_BASE;
        window_base_bytes + mantissa_step_bytes * mantissa
    }

    /// The smallest descriptor whose window holds `window_size_bytes`, so that an encoder
    /// never announces less history than its matches use; `None` above
    /// [`LARGEST_WINDOW_BYTES`].
    #[must_use]
    pub(crate) fn smallest_holding(window_size_bytes: u64) -> Option<WindowDescriptor> {
        if window_size_bytes > LARGEST_WINDOW_BYTES {
            return None;
        }
        let largest_descriptor_byte = (LARGEST_EXPONENT << MANTISSA_BIT_COUNT) | MANTISSA_MASK;
        // Windows grow with the descriptor byte, so the first one that holds the size is
        // the smallest; 256 candidates at most.
        (0..=largest_descriptor_byte)
            .map(WindowDescriptor)
            .find(|descriptor| descriptor.window_size_bytes() >= window_size_bytes)
    }
}

/// `Block_Maximum_Size`: the smaller of the window and 128 KiB (RFC 8878, 3.1.1.2). Both
/// the content of a block and what it regenerates are bounded by it.
#[must_use]
pub(crate) fn block_maximum_size_bytes(window_size_bytes: u64) -> u64 {
    window_size_bytes.min(LARGEST_BLOCK_SIZE_BYTES)
}
