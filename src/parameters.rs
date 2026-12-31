// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Parameters of compression and decompression, in the shape of the C library's
//! advanced API: the `ZSTD_d_*` and `ZSTD_c_*` values of `facebook/zstd@5a241e6 lib/zstd.h`
//! become enum variants, each value is checked when it is set, and a value out of its domain is
//! refused with a typed error that names it. No parameter exists without working: a setting the
//! engines do not offer is absent, not accepted and ignored.

#[cfg(feature = "compress")]
mod compression;
#[cfg(feature = "decompress")]
mod decompression;

use core::fmt;

#[cfg(feature = "compress")]
pub use compression::{
    CompressionParameter, CompressionParameters, CompressionStrategy, compress_with_parameters,
};
#[cfg(feature = "decompress")]
pub use decompression::{DecompressionParameter, DecompressionParameters};

/// The smallest window a frame describes, `2^10` bytes (`ZSTD_WINDOWLOG_MIN`,
/// `lib/zstd.h`; RFC 8878, 3.1.1.1.2).
pub const SMALLEST_WINDOW_LOG: u32 = 10;

/// The largest window limit a decoder may be given, `2^31` bytes (`ZSTD_WINDOWLOG_MAX_64`,
/// `lib/zstd.h`): the C library's own bound on 64-bit targets.
pub const LARGEST_WINDOW_LOG_MAX: u32 = 31;

/// The window limit of a decoder that is given none, `2^27` bytes, the C library's
/// (`ZSTD_WINDOWLOG_LIMIT_DEFAULT`, `lib/zstd.h`).
pub const DEFAULT_WINDOW_LOG_MAX: u32 = 27;

/// The largest window our encoder writes, `2^27` bytes: the C library's default
/// decoder limit (`ZSTD_WINDOWLOG_LIMIT_DEFAULT`, `lib/zstd.h`), so that every frame
/// we write is read by a decoder left at its defaults. Only [`CompressionParameter::LongDistance`] goes further, when
/// it is asked to: whoever opens such a frame must allow its window.
pub const LARGEST_WRITTEN_WINDOW_LOG: u32 = 27;

/// The window that [`CompressionParameter::LongDistance`] usually asks for, `2^27` bytes, the
/// reference's `--long`: the largest that a decoder left at its defaults reads.
pub const DEFAULT_LONG_DISTANCE_WINDOW_LOG: u32 = 27;
/// The range of [`CompressionParameter::LongDistance`]: from a megabyte, about what the fast
/// levels search anyway, to the largest window the C library reads on 64-bit targets
/// (`ZSTD_WINDOWLOG_MAX_64`, `lib/zstd.h`).
pub const SMALLEST_LONG_DISTANCE_WINDOW_LOG: u32 = 20;
/// See [`SMALLEST_LONG_DISTANCE_WINDOW_LOG`].
pub const LARGEST_LONG_DISTANCE_WINDOW_LOG: u32 = 31;

/// The range of `ZSTD_c_hashLog`: `ZSTD_HASHLOG_MIN` and `ZSTD_HASHLOG_MAX` on 64-bit
/// targets (`lib/zstd.h`).
pub const SMALLEST_HASH_LOG: u32 = 6;
/// See [`SMALLEST_HASH_LOG`].
pub const LARGEST_HASH_LOG: u32 = 30;

/// The shortest match and the hash table of [`CompressionParameters::for_bitcoin_blocks`]: a
/// 6-byte hash into `2^14` buckets. They were chosen on the blocks of Bitcoin, and are of no use for another
/// content: a level is where to start. A test holds them equal to the encoder's own Bitcoin set.
pub const BITCOIN_BLOCKS_MIN_MATCH: u32 = 6;
/// See [`BITCOIN_BLOCKS_MIN_MATCH`].
pub const BITCOIN_BLOCKS_HASH_LOG: u32 = 14;

/// The range of `ZSTD_c_minMatch`: `ZSTD_MINMATCH_MIN` and `ZSTD_MINMATCH_MAX`
/// (`lib/zstd.h`).
pub const SMALLEST_MIN_MATCH: u32 = 3;
/// See [`SMALLEST_MIN_MATCH`].
pub const LARGEST_MIN_MATCH: u32 = 7;

/// The range of `ZSTD_c_chainLog`: `ZSTD_CHAINLOG_MIN` and `ZSTD_CHAINLOG_MAX` on 64-bit
/// targets (`lib/zstd.h`).
pub const SMALLEST_CHAIN_LOG: u32 = 6;
/// See [`SMALLEST_CHAIN_LOG`].
pub const LARGEST_CHAIN_LOG: u32 = 30;

/// The range of `ZSTD_c_searchLog`: `ZSTD_SEARCHLOG_MIN` and `ZSTD_SEARCHLOG_MAX`, the
/// largest window log less one (`lib/zstd.h`).
pub const SMALLEST_SEARCH_LOG: u32 = 1;
/// See [`SMALLEST_SEARCH_LOG`].
pub const LARGEST_SEARCH_LOG: u32 = 30;

/// The range of `ZSTD_c_targetLength`: up to `ZSTD_TARGETLENGTH_MAX`, the largest block
/// (`lib/zstd.h`). The C library's 0 means "the level's own", which is `None` here,
/// so the smallest value set is 1.
pub const SMALLEST_TARGET_LENGTH: u32 = 1;
/// See [`SMALLEST_TARGET_LENGTH`].
pub const LARGEST_TARGET_LENGTH: u32 = 131_072;

/// The range of `ZSTD_c_strategy`'s values: `ZSTD_fast` (1) to `ZSTD_btultra2` (9)
/// (`lib/zstd.h`, `ZSTD_STRATEGY_MIN` and `ZSTD_STRATEGY_MAX`).
pub const SMALLEST_STRATEGY_VALUE: u32 = 1;
/// See [`SMALLEST_STRATEGY_VALUE`].
pub const LARGEST_STRATEGY_VALUE: u32 = 9;

/// The most threads a frame is given ([`CompressionParameter::Threads`]): the C library's own
/// bound on 64-bit targets (`ZSTDMT_NBWORKERS_MAX`).
pub const LARGEST_THREAD_COUNT: usize = 256;

/// A parameter refused when it is set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParameterError {
    /// A window logarithm outside the range of its parameter.
    WindowLogOutOfRange {
        /// The logarithm given.
        window_log: u32,
        /// The smallest accepted.
        smallest: u32,
        /// The largest accepted.
        largest: u32,
    },
    /// A hash table logarithm outside [`SMALLEST_HASH_LOG`] to [`LARGEST_HASH_LOG`].
    HashLogOutOfRange {
        /// The logarithm given.
        hash_log: u32,
        /// The smallest accepted.
        smallest: u32,
        /// The largest accepted.
        largest: u32,
    },
    /// A shortest match outside [`SMALLEST_MIN_MATCH`] to [`LARGEST_MIN_MATCH`].
    MinMatchOutOfRange {
        /// The length given.
        min_match: u32,
        /// The smallest accepted.
        smallest: u32,
        /// The largest accepted.
        largest: u32,
    },
    /// A chain or tree logarithm outside [`SMALLEST_CHAIN_LOG`] to [`LARGEST_CHAIN_LOG`].
    ChainLogOutOfRange {
        /// The logarithm given.
        chain_log: u32,
        /// The smallest accepted.
        smallest: u32,
        /// The largest accepted.
        largest: u32,
    },
    /// A search logarithm outside [`SMALLEST_SEARCH_LOG`] to [`LARGEST_SEARCH_LOG`].
    SearchLogOutOfRange {
        /// The logarithm given.
        search_log: u32,
        /// The smallest accepted.
        smallest: u32,
        /// The largest accepted.
        largest: u32,
    },
    /// A target length outside [`SMALLEST_TARGET_LENGTH`] to [`LARGEST_TARGET_LENGTH`].
    TargetLengthOutOfRange {
        /// The length given.
        target_length: u32,
        /// The smallest accepted.
        smallest: u32,
        /// The largest accepted.
        largest: u32,
    },
    /// A strategy value outside [`SMALLEST_STRATEGY_VALUE`] to [`LARGEST_STRATEGY_VALUE`].
    StrategyOutOfRange {
        /// The value given.
        value: u32,
        /// The smallest accepted.
        smallest: u32,
        /// The largest accepted.
        largest: u32,
    },
    /// More threads than [`LARGEST_THREAD_COUNT`].
    TooManyThreads {
        /// The number given.
        threads: usize,
        /// The largest accepted.
        largest: usize,
    },
    /// A frame's parameters set after its first byte: they apply from a frame's start
    /// only, as the C library's ("parameters cannot be changed once compression is
    /// started", `lib/zstd.h`).
    FrameInProgress,
}

/// A value refused for its range, as its message names it.
struct RangeRefusal {
    name: &'static str,
    value: u32,
    smallest: u32,
    largest: u32,
}

impl ParameterError {
    /// The value and range of a refusal for range; `None` for the other refusals.
    fn range_refusal(self) -> Option<RangeRefusal> {
        let (name, value, smallest, largest) = match self {
            ParameterError::WindowLogOutOfRange {
                window_log,
                smallest,
                largest,
            } => ("window log", window_log, smallest, largest),
            ParameterError::HashLogOutOfRange {
                hash_log,
                smallest,
                largest,
            } => ("hash log", hash_log, smallest, largest),
            ParameterError::MinMatchOutOfRange {
                min_match,
                smallest,
                largest,
            } => ("shortest match", min_match, smallest, largest),
            ParameterError::ChainLogOutOfRange {
                chain_log,
                smallest,
                largest,
            } => ("chain log", chain_log, smallest, largest),
            ParameterError::SearchLogOutOfRange {
                search_log,
                smallest,
                largest,
            } => ("search log", search_log, smallest, largest),
            ParameterError::TargetLengthOutOfRange {
                target_length,
                smallest,
                largest,
            } => ("target length", target_length, smallest, largest),
            ParameterError::StrategyOutOfRange {
                value,
                smallest,
                largest,
            } => ("strategy", value, smallest, largest),
            ParameterError::TooManyThreads { .. } | ParameterError::FrameInProgress => return None,
        };
        Some(RangeRefusal {
            name,
            value,
            smallest,
            largest,
        })
    }
}

impl fmt::Display for ParameterError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let ParameterError::TooManyThreads { threads, largest } = self {
            return write!(formatter, "{threads} threads, {largest} at most");
        }
        let Some(refusal) = self.range_refusal() else {
            return write!(
                formatter,
                "a frame is in progress: its parameters are fixed"
            );
        };
        write!(
            formatter,
            "{} {} outside {} to {}",
            refusal.name, refusal.value, refusal.smallest, refusal.largest
        )
    }
}

impl core::error::Error for ParameterError {}

/// Refuses a window logarithm outside `smallest..=largest`.
fn check_window_log(window_log: u32, smallest: u32, largest: u32) -> Result<(), ParameterError> {
    if !(smallest..=largest).contains(&window_log) {
        return Err(ParameterError::WindowLogOutOfRange {
            window_log,
            smallest,
            largest,
        });
    }
    Ok(())
}
