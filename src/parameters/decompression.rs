// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The parameters of a decoder.

use crate::limits::{DecoderLimits, REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES};
use crate::parameters::{
    LARGEST_WINDOW_LOG_MAX, ParameterError, SMALLEST_WINDOW_LOG, check_window_log,
};

/// One decompression parameter, as `ZSTD_DCtx_setParameter` takes one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecompressionParameter {
    /// `ZSTD_d_windowLogMax` (`lib/zstd.h`): frames whose window is above `2^log`
    /// bytes are refused before any block is decoded. It bounds the streaming decoder's
    /// memory. From [`SMALLEST_WINDOW_LOG`] to [`LARGEST_WINDOW_LOG_MAX`].
    WindowLogMax(u32),
    /// Our own: the most output the whole input may regenerate, refused beyond (a
    /// decompression bomb gives a typed error, never an allocation). The C library has
    /// no such parameter; `None` sets no limit, as the C library.
    MaxOutputBytes(Option<u64>),
}

/// The parameters of a decoder: what [`DecoderLimits`] it enforces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecompressionParameters {
    max_window_bytes: u64,
    max_output_bytes: Option<u64>,
}

impl Default for DecompressionParameters {
    /// The C library's defaults: a window of `2^27` bytes at most, no output limit.
    fn default() -> DecompressionParameters {
        DecompressionParameters {
            max_window_bytes: REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES,
            max_output_bytes: None,
        }
    }
}

impl From<DecoderLimits> for DecompressionParameters {
    /// The parameters that enforce `limits`, those of [`crate::decompress`], on a stream.
    fn from(limits: DecoderLimits) -> DecompressionParameters {
        DecompressionParameters {
            max_window_bytes: limits.max_window_bytes(),
            max_output_bytes: Some(limits.max_output_bytes()),
        }
    }
}

impl DecompressionParameters {
    /// Sets one parameter.
    ///
    /// # Errors
    ///
    /// [`ParameterError::WindowLogOutOfRange`] for a window logarithm outside
    /// [`SMALLEST_WINDOW_LOG`] to [`LARGEST_WINDOW_LOG_MAX`]; nothing changes then.
    pub fn set(&mut self, parameter: DecompressionParameter) -> Result<(), ParameterError> {
        match parameter {
            DecompressionParameter::WindowLogMax(window_log) => {
                check_window_log(window_log, SMALLEST_WINDOW_LOG, LARGEST_WINDOW_LOG_MAX)?;
                self.max_window_bytes = 1_u64 << window_log;
            }
            DecompressionParameter::MaxOutputBytes(max_output_bytes) => {
                self.max_output_bytes = max_output_bytes;
            }
        }
        Ok(())
    }

    /// The largest window accepted, in bytes.
    #[must_use]
    pub fn max_window_bytes(&self) -> u64 {
        self.max_window_bytes
    }

    /// The output limit, if any.
    #[must_use]
    pub fn max_output_bytes(&self) -> Option<u64> {
        self.max_output_bytes
    }

    /// The limits a decoder enforces with these parameters.
    #[must_use]
    pub fn limits(&self) -> DecoderLimits {
        let output_limit_bytes = self.max_output_bytes.unwrap_or(u64::MAX);
        DecoderLimits::new(self.max_window_bytes, output_limit_bytes)
    }
}
