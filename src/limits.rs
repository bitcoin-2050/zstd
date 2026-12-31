// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The limits a decoder enforces before it allocates.
//!
//! A frame announces its window and, often, its content size. Both come from the input,
//! so both are compared to these limits before the first block is decoded; the output is
//! also checked before each block is appended, which refuses decompression bombs (a few
//! bytes that announce or regenerate gigabytes) with a typed error.
//!
//! What each limit protects:
//! - **the output limit bounds the memory**: this decoder keeps a frame's whole output
//!   and matches against it, so the output is all it ever holds;
//! - **the window limit protects no memory here**, since no window buffer is ever
//!   allocated. It refuses frames that a streaming decoder, which does hold the window,
//!   would refuse: the C library refuses windows above `1 << 27` by default. A window can be
//!   much larger than its content: `printf 'hello world' | zstd -9` (1.5.7) announces 4 MiB for
//!   11 bytes.

use core::fmt;

/// The window the C library decoder accepts by default, `1 << 27` bytes (128 MiB):
/// `ZSTD_WINDOWLOG_LIMIT_DEFAULT` in `facebook/zstd@5a241e6 lib/zstd.h`. Frames made with
/// `zstd --long` use exactly this window.
pub const REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES: u64 = 1 << 27;

/// What a frame asks for and the limit it went past.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LimitExceeded {
    /// The frame's window (its `Window_Descriptor`, or its content size for a
    /// single-segment frame) is larger than the window limit.
    Window {
        /// The window the frame announces.
        window_size_bytes: u64,
        /// The largest window this decoder accepts.
        limit_bytes: u64,
    },
    /// The output would grow past the output limit (announced content size, or bytes
    /// regenerated so far plus the next block).
    Output {
        /// The output size the frame asks for.
        requested_bytes: u64,
        /// The largest output this decoder accepts.
        limit_bytes: u64,
    },
}

/// An error value of the standard kind, for callers that box or chain errors (the stable API).
impl core::error::Error for LimitExceeded {}

impl fmt::Display for LimitExceeded {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LimitExceeded::Window {
                window_size_bytes,
                limit_bytes,
            } => write!(
                formatter,
                "frame window of {window_size_bytes} bytes is above the limit of {limit_bytes} bytes"
            ),
            LimitExceeded::Output {
                requested_bytes,
                limit_bytes,
            } => write!(
                formatter,
                "output of {requested_bytes} bytes would be above the limit of {limit_bytes} bytes"
            ),
        }
    }
}

/// The largest window and the largest output a decoder accepts for one call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecoderLimits {
    max_window_bytes: u64,
    max_output_bytes: u64,
}

impl DecoderLimits {
    /// Windows up to `max_window_bytes`, outputs up to `max_output_bytes`.
    #[must_use]
    pub fn new(max_window_bytes: u64, max_output_bytes: u64) -> DecoderLimits {
        DecoderLimits {
            max_window_bytes,
            max_output_bytes,
        }
    }

    /// Outputs up to `max_output_bytes`, and the windows the `zstd` program accepts, up to
    /// [`REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES`].
    #[must_use]
    pub fn for_output(max_output_bytes: u64) -> DecoderLimits {
        DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, max_output_bytes)
    }

    /// The largest window accepted.
    #[must_use]
    pub fn max_window_bytes(&self) -> u64 {
        self.max_window_bytes
    }

    /// The largest output accepted.
    #[must_use]
    pub fn max_output_bytes(&self) -> u64 {
        self.max_output_bytes
    }

    /// Refuses a window above the limit, before the first block is decoded.
    ///
    /// # Errors
    ///
    /// [`LimitExceeded::Window`] when the window is above the limit.
    pub(crate) fn check_window(&self, window_size_bytes: u64) -> Result<(), LimitExceeded> {
        if window_size_bytes > self.max_window_bytes {
            return Err(LimitExceeded::Window {
                window_size_bytes,
                limit_bytes: self.max_window_bytes,
            });
        }
        Ok(())
    }

    /// Refuses an output size above the limit, before the bytes are reserved.
    ///
    /// # Errors
    ///
    /// [`LimitExceeded::Output`] when the size is above the limit.
    pub(crate) fn check_output(&self, requested_bytes: u64) -> Result<(), LimitExceeded> {
        if requested_bytes > self.max_output_bytes {
            return Err(LimitExceeded::Output {
                requested_bytes,
                limit_bytes: self.max_output_bytes,
            });
        }
        Ok(())
    }
}
