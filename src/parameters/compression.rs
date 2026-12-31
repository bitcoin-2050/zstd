// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The parameters of a compressor.

use alloc::vec::Vec;
use core::num::NonZeroUsize;

use crate::encode::{
    ChecksumOption, CompressionLevel, Compressor, ContentSizeOption, EncoderOptions, FrameSettings,
};
use crate::level_parameters::SearchStrategy;
use crate::parameters::{
    BITCOIN_BLOCKS_HASH_LOG, BITCOIN_BLOCKS_MIN_MATCH, LARGEST_CHAIN_LOG, LARGEST_HASH_LOG,
    LARGEST_LONG_DISTANCE_WINDOW_LOG, LARGEST_MIN_MATCH, LARGEST_SEARCH_LOG,
    LARGEST_STRATEGY_VALUE, LARGEST_TARGET_LENGTH, LARGEST_THREAD_COUNT,
    LARGEST_WRITTEN_WINDOW_LOG, ParameterError, SMALLEST_CHAIN_LOG, SMALLEST_HASH_LOG,
    SMALLEST_LONG_DISTANCE_WINDOW_LOG, SMALLEST_MIN_MATCH, SMALLEST_SEARCH_LOG,
    SMALLEST_STRATEGY_VALUE, SMALLEST_TARGET_LENGTH, SMALLEST_WINDOW_LOG, check_window_log,
};

/// How matches are searched and chosen (`ZSTD_strategy`, `lib/zstd.h`), from
/// the fastest to the strongest. Each level has its own (the C library's table,
/// `clevels.h`); [`CompressionParameter::Strategy`] sets another.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CompressionStrategy {
    /// `ZSTD_fast`: one hash table, no chain.
    Fast,
    /// `ZSTD_dfast`: a long and a short hash table.
    DoubleFast,
    /// `ZSTD_greedy`: the first match found is taken.
    Greedy,
    /// `ZSTD_lazy`: a match is kept unless the next position offers a better one.
    Lazy,
    /// `ZSTD_lazy2`: the same, two positions ahead.
    LazyTwo,
    /// `ZSTD_btlazy2`: `lazy2` over a binary tree of the window's suffixes.
    BinaryTreeLazyTwo,
    /// `ZSTD_btopt`: the cheapest parse by prices, over a binary tree.
    BinaryTreeOptimal,
    /// `ZSTD_btultra`: the same with finer prices.
    BinaryTreeUltra,
    /// `ZSTD_btultra2`: the same, the first block priced by a first pass over it.
    BinaryTreeUltraTwo,
}

impl CompressionStrategy {
    /// Every strategy, from the fastest.
    const ALL: [CompressionStrategy; 9] = [
        CompressionStrategy::Fast,
        CompressionStrategy::DoubleFast,
        CompressionStrategy::Greedy,
        CompressionStrategy::Lazy,
        CompressionStrategy::LazyTwo,
        CompressionStrategy::BinaryTreeLazyTwo,
        CompressionStrategy::BinaryTreeOptimal,
        CompressionStrategy::BinaryTreeUltra,
        CompressionStrategy::BinaryTreeUltraTwo,
    ];

    /// The strategy of the C library's value (`ZSTD_fast` = 1 to `ZSTD_btultra2` = 9),
    /// for callers that carry the C library's numbers.
    ///
    /// # Errors
    ///
    /// [`ParameterError::StrategyOutOfRange`] outside [`SMALLEST_STRATEGY_VALUE`] to
    /// [`LARGEST_STRATEGY_VALUE`].
    pub fn from_reference_value(value: u32) -> Result<CompressionStrategy, ParameterError> {
        let refusal = ParameterError::StrategyOutOfRange {
            value,
            smallest: SMALLEST_STRATEGY_VALUE,
            largest: LARGEST_STRATEGY_VALUE,
        };
        CompressionStrategy::ALL
            .into_iter()
            .find(|strategy| strategy.reference_value() == value)
            .ok_or(refusal)
    }

    /// The C library's value of the strategy (`ZSTD_strategy`).
    #[must_use]
    pub fn reference_value(self) -> u32 {
        match self {
            CompressionStrategy::Fast => 1,
            CompressionStrategy::DoubleFast => 2,
            CompressionStrategy::Greedy => 3,
            CompressionStrategy::Lazy => 4,
            CompressionStrategy::LazyTwo => 5,
            CompressionStrategy::BinaryTreeLazyTwo => 6,
            CompressionStrategy::BinaryTreeOptimal => 7,
            CompressionStrategy::BinaryTreeUltra => 8,
            CompressionStrategy::BinaryTreeUltraTwo => 9,
        }
    }

    /// The encoder's strategy of the same name.
    fn search_strategy(self) -> SearchStrategy {
        match self {
            CompressionStrategy::Fast => SearchStrategy::Fast,
            CompressionStrategy::DoubleFast => SearchStrategy::DoubleFast,
            CompressionStrategy::Greedy => SearchStrategy::Greedy,
            CompressionStrategy::Lazy => SearchStrategy::Lazy,
            CompressionStrategy::LazyTwo => SearchStrategy::LazyTwo,
            CompressionStrategy::BinaryTreeLazyTwo => SearchStrategy::BinaryTreeLazyTwo,
            CompressionStrategy::BinaryTreeOptimal => SearchStrategy::BinaryTreeOptimal,
            CompressionStrategy::BinaryTreeUltra => SearchStrategy::BinaryTreeUltra,
            CompressionStrategy::BinaryTreeUltraTwo => SearchStrategy::BinaryTreeUltraTwo,
        }
    }

    /// The public name of the encoder's strategy.
    fn of_search_strategy(strategy: SearchStrategy) -> CompressionStrategy {
        match strategy {
            SearchStrategy::Fast => CompressionStrategy::Fast,
            SearchStrategy::DoubleFast => CompressionStrategy::DoubleFast,
            SearchStrategy::Greedy => CompressionStrategy::Greedy,
            SearchStrategy::Lazy => CompressionStrategy::Lazy,
            SearchStrategy::LazyTwo => CompressionStrategy::LazyTwo,
            SearchStrategy::BinaryTreeLazyTwo => CompressionStrategy::BinaryTreeLazyTwo,
            // Never set by a caller: the C library's nearest, which parses by prices too.
            SearchStrategy::RowsOptimal | SearchStrategy::BinaryTreeOptimal => {
                CompressionStrategy::BinaryTreeOptimal
            }
            SearchStrategy::BinaryTreeUltra => CompressionStrategy::BinaryTreeUltra,
            SearchStrategy::BinaryTreeUltraTwo => CompressionStrategy::BinaryTreeUltraTwo,
        }
    }
}

/// One compression parameter, as `ZSTD_CCtx_setParameter` takes one. `None` gives the
/// level's own value back (the C library's "value 0 means default").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompressionParameter {
    /// `ZSTD_c_compressionLevel` (`lib/zstd.h`): the level's own values for every
    /// parameter not set.
    Level(CompressionLevel),
    /// `ZSTD_c_windowLog`: matches reach `2^log` bytes back; a smaller input
    /// gets a smaller window. From [`SMALLEST_WINDOW_LOG`] to
    /// [`LARGEST_WRITTEN_WINDOW_LOG`].
    WindowLog(Option<u32>),
    /// `ZSTD_c_hashLog`: the first table of the search, `2^log` entries; at
    /// the double fast levels (3 and 4) the long table, as the C library's `dfast`. The
    /// fast tables of levels 1 to 4 hold at most `2^19` entries, the searching levels'
    /// at most twice the window: a larger value is used at that size, as the C library
    /// adjusts its tables to the input. From [`SMALLEST_HASH_LOG`] to [`LARGEST_HASH_LOG`].
    HashLog(Option<u32>),
    /// `ZSTD_c_minMatch`: the shortest match searched. As the C library's, the
    /// strategies below `btopt` search at least 4 bytes, and our fast tables at most 8.
    /// From [`SMALLEST_MIN_MATCH`] to [`LARGEST_MIN_MATCH`].
    MinMatch(Option<u32>),
    /// `ZSTD_c_chainLog`: the second structure of the search, `2^log` entries:
    /// the binary tree of the tree levels (13 and up on large inputs; two entries a
    /// position), and at the double fast levels (3 and 4) the short table, as the
    /// reference's `dfast`. The fast levels (1, 2 and the negative ones) have none, as
    /// the C library's `fast`, and the lazy levels (5 to 12) search rows of the hash
    /// table, as the C library's row-based match finder: the value changes nothing
    /// there. No larger than the window needs, as [`Self::HashLog`]. From
    /// [`SMALLEST_CHAIN_LOG`] to [`LARGEST_CHAIN_LOG`].
    ChainLog(Option<u32>),
    /// `ZSTD_c_searchLog`: `2^log` candidates tried at a position, at the
    /// searching levels (5 to 22); the fast and double fast levels try one, as the
    /// reference's. From [`SMALLEST_SEARCH_LOG`] to [`LARGEST_SEARCH_LOG`].
    SearchLog(Option<u32>),
    /// `ZSTD_c_targetLength`: at the optimal levels (16 to 22 on large
    /// inputs), the length of a match long enough to stop the search, 1,024 at most (a
    /// longer target is held to it: every match that long is taken whole); at the fast
    /// levels, the distance between the positions sampled (`--fast=N` is `N`), as the
    /// reference's; unused by the other strategies, as the C library's. From
    /// [`SMALLEST_TARGET_LENGTH`] to [`LARGEST_TARGET_LENGTH`].
    TargetLength(Option<u32>),
    /// `ZSTD_c_strategy`: how matches are searched and chosen, in place of the
    /// level's own. The level's other values stay (window, tables, search, shortest
    /// match, target), as in the C library; where the level's own tables are this
    /// encoder's (levels 1 to 4 keep their measured fast tables), a strategy of another
    /// family takes the C library's row of the level (`clevels.h`): its hash log, chain
    /// log, shortest match and target length. The block splitting follows the strategy;
    /// the literals' coding follows the level.
    Strategy(Option<CompressionStrategy>),
    /// `ZSTD_c_checksumFlag`: the content checksum at the frame's end. Included by
    /// default, unlike the C library's ([`ChecksumOption`]).
    Checksum(ChecksumOption),
    /// `ZSTD_c_contentSizeFlag`: the content size in the frame header, when
    /// known.
    ContentSize(ContentSizeOption),
    /// `ZSTD_c_nbWorkers`: the threads that compress a frame together. The content is cut into
    /// jobs of a size that follows from the other parameters, so that the frame is the same
    /// whatever the number of threads, 1 included. Without it (`None`, the default) the calling
    /// thread writes the frame whole, a little smaller. [`LARGEST_THREAD_COUNT`] at most.
    /// `std::thread::available_parallelism().ok()` gives as many as the machine runs at once.
    #[cfg(feature = "std")]
    Threads(Option<NonZeroUsize>),
    /// `ZSTD_c_enableLongDistanceMatching`, the `--long` of the `zstd` program: repeats of 64
    /// bytes or more are found up to `2^log` bytes back, whatever the level. It pays on files
    /// that say long things again far apart, such as an archive of several versions of a folder.
    ///
    /// Whoever reads the frame holds its window in memory, and refuses it past a limit: above
    /// `2^27` bytes, a decoder must be told ([`DecompressionParameter::WindowLogMax`](super::DecompressionParameter::WindowLogMax), `zstd
    /// --long=31`). The frame is cut into jobs, as [`Self::Threads`] says, whether it is given
    /// threads or not. `None`, the default, searches the window of the level only. From
    /// [`SMALLEST_LONG_DISTANCE_WINDOW_LOG`] to [`LARGEST_LONG_DISTANCE_WINDOW_LOG`];
    /// [`DEFAULT_LONG_DISTANCE_WINDOW_LOG`](super::DEFAULT_LONG_DISTANCE_WINDOW_LOG) is the usual one.
    LongDistance(Option<u32>),
}

/// The parameters of a compressor: a level, and the values that replace its own. The
/// defaults are the C library's, the content size written, but for the checksum, which
/// is included here ([`ChecksumOption`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompressionParameters {
    settings: FrameSettings,
}

impl CompressionParameters {
    /// The parameters of `level`: the content size written, as the C library does by
    /// default, and the checksum, which it leaves out by default ([`ChecksumOption`]).
    #[must_use]
    pub fn new(level: CompressionLevel) -> CompressionParameters {
        CompressionParameters::from(EncoderOptions::new(level))
    }

    /// Level 1 with the parameter set measured on Bitcoin blocks: a 6-byte hash into `2^14`
    /// buckets, where level 1 otherwise hashes 7 bytes into `2^15`. It is
    /// [`CompressionParameter::MinMatch`] and [`CompressionParameter::HashLog`] set at level 1,
    /// nothing more: the checksum is included, as at every level.
    #[must_use]
    pub fn for_bitcoin_blocks() -> CompressionParameters {
        let mut parameters = CompressionParameters::new(CompressionLevel::FASTEST);
        parameters.settings.min_match = Some(BITCOIN_BLOCKS_MIN_MATCH);
        parameters.settings.hash_log = Some(BITCOIN_BLOCKS_HASH_LOG);
        parameters
    }

    /// Sets one parameter.
    ///
    /// # Errors
    ///
    /// The [`ParameterError`] naming a value out of its range; nothing changes then.
    pub fn set(&mut self, parameter: CompressionParameter) -> Result<(), ParameterError> {
        let settings = &mut self.settings;
        match parameter {
            CompressionParameter::Level(level) => settings.level = level,
            CompressionParameter::WindowLog(window_log) => {
                if let Some(log) = window_log {
                    check_window_log(log, SMALLEST_WINDOW_LOG, LARGEST_WRITTEN_WINDOW_LOG)?;
                }
                settings.window_log = window_log;
            }
            CompressionParameter::HashLog(hash_log) => {
                if let Some(log) = hash_log {
                    check_hash_log(log)?;
                }
                settings.hash_log = hash_log;
            }
            CompressionParameter::MinMatch(min_match) => {
                if let Some(length) = min_match {
                    check_min_match(length)?;
                }
                settings.min_match = min_match;
            }
            CompressionParameter::ChainLog(chain_log) => {
                if let Some(log) = chain_log {
                    check_chain_log(log)?;
                }
                settings.chain_log = chain_log;
            }
            CompressionParameter::SearchLog(search_log) => {
                if let Some(log) = search_log {
                    check_search_log(log)?;
                }
                settings.search_log = search_log;
            }
            CompressionParameter::TargetLength(target_length) => {
                if let Some(length) = target_length {
                    check_target_length(length)?;
                }
                settings.target_length = target_length;
            }
            CompressionParameter::Strategy(strategy) => {
                settings.strategy = strategy.map(CompressionStrategy::search_strategy);
            }
            CompressionParameter::Checksum(checksum) => settings.checksum = checksum,
            CompressionParameter::ContentSize(content_size) => {
                settings.content_size = content_size;
            }
            #[cfg(feature = "std")]
            CompressionParameter::Threads(threads) => {
                threads.map_or(Ok(()), check_thread_count)?;
                settings.threads = threads;
            }
            CompressionParameter::LongDistance(window_log) => {
                window_log.map_or(Ok(()), check_long_distance_window)?;
                settings.long_distance = window_log;
            }
        }
        Ok(())
    }

    /// The level.
    #[must_use]
    pub fn level(&self) -> CompressionLevel {
        self.settings.level
    }

    /// The checksum option.
    #[must_use]
    pub fn checksum(&self) -> ChecksumOption {
        self.settings.checksum
    }

    /// The content size option.
    #[must_use]
    pub fn content_size(&self) -> ContentSizeOption {
        self.settings.content_size
    }

    /// The window logarithm set, if any.
    #[must_use]
    pub fn window_log(&self) -> Option<u32> {
        self.settings.window_log
    }

    /// The hash table logarithm set, if any.
    #[must_use]
    pub fn hash_log(&self) -> Option<u32> {
        self.settings.hash_log
    }

    /// The shortest match set, if any.
    #[must_use]
    pub fn min_match(&self) -> Option<u32> {
        self.settings.min_match
    }

    /// The chain or tree logarithm set, if any.
    #[must_use]
    pub fn chain_log(&self) -> Option<u32> {
        self.settings.chain_log
    }

    /// The search logarithm set, if any.
    #[must_use]
    pub fn search_log(&self) -> Option<u32> {
        self.settings.search_log
    }

    /// The target length set, if any.
    #[must_use]
    pub fn target_length(&self) -> Option<u32> {
        self.settings.target_length
    }

    /// The strategy set, if any.
    #[must_use]
    pub fn strategy(&self) -> Option<CompressionStrategy> {
        self.settings
            .strategy
            .map(CompressionStrategy::of_search_strategy)
    }

    /// The number of threads set, if any.
    #[must_use]
    pub fn threads(&self) -> Option<NonZeroUsize> {
        self.settings.threads
    }

    /// The window logarithm of the far matches, if they are asked for.
    #[must_use]
    pub fn long_distance(&self) -> Option<u32> {
        self.settings.long_distance
    }

    /// What the encoder writes frames with.
    pub(crate) fn settings(&self) -> FrameSettings {
        self.settings
    }
}

impl From<EncoderOptions> for CompressionParameters {
    /// The level and checksum of `options`, every other value the level's own.
    fn from(options: EncoderOptions) -> CompressionParameters {
        CompressionParameters {
            settings: FrameSettings::from(options),
        }
    }
}

impl Compressor {
    /// A compressor writing frames with `parameters`.
    #[must_use]
    pub fn with_parameters(parameters: &CompressionParameters) -> Compressor {
        Compressor::with_settings(parameters.settings())
    }
}

/// Compresses `input` into one frame with `parameters` (`ZSTD_compress2`).
#[must_use]
pub fn compress_with_parameters(input: &[u8], parameters: &CompressionParameters) -> Vec<u8> {
    let mut frame = Vec::new();
    Compressor::with_parameters(parameters).compress_into(input, &mut frame);
    frame
}

/// Refuses a hash table logarithm outside its range.
fn check_hash_log(hash_log: u32) -> Result<(), ParameterError> {
    if !(SMALLEST_HASH_LOG..=LARGEST_HASH_LOG).contains(&hash_log) {
        return Err(ParameterError::HashLogOutOfRange {
            hash_log,
            smallest: SMALLEST_HASH_LOG,
            largest: LARGEST_HASH_LOG,
        });
    }
    Ok(())
}

/// Refuses a shortest match outside its range.
fn check_min_match(min_match: u32) -> Result<(), ParameterError> {
    if !(SMALLEST_MIN_MATCH..=LARGEST_MIN_MATCH).contains(&min_match) {
        return Err(ParameterError::MinMatchOutOfRange {
            min_match,
            smallest: SMALLEST_MIN_MATCH,
            largest: LARGEST_MIN_MATCH,
        });
    }
    Ok(())
}

/// Refuses a chain or tree logarithm outside its range.
fn check_chain_log(chain_log: u32) -> Result<(), ParameterError> {
    if !(SMALLEST_CHAIN_LOG..=LARGEST_CHAIN_LOG).contains(&chain_log) {
        return Err(ParameterError::ChainLogOutOfRange {
            chain_log,
            smallest: SMALLEST_CHAIN_LOG,
            largest: LARGEST_CHAIN_LOG,
        });
    }
    Ok(())
}

/// Refuses a search logarithm outside its range.
fn check_search_log(search_log: u32) -> Result<(), ParameterError> {
    if !(SMALLEST_SEARCH_LOG..=LARGEST_SEARCH_LOG).contains(&search_log) {
        return Err(ParameterError::SearchLogOutOfRange {
            search_log,
            smallest: SMALLEST_SEARCH_LOG,
            largest: LARGEST_SEARCH_LOG,
        });
    }
    Ok(())
}

/// Refuses a window of far matches outside its range.
fn check_long_distance_window(window_log: u32) -> Result<(), ParameterError> {
    check_window_log(
        window_log,
        SMALLEST_LONG_DISTANCE_WINDOW_LOG,
        LARGEST_LONG_DISTANCE_WINDOW_LOG,
    )
}

/// Refuses more threads than a frame is given.
fn check_thread_count(threads: NonZeroUsize) -> Result<(), ParameterError> {
    if threads.get() > LARGEST_THREAD_COUNT {
        return Err(ParameterError::TooManyThreads {
            threads: threads.get(),
            largest: LARGEST_THREAD_COUNT,
        });
    }
    Ok(())
}

/// Refuses a target length outside its range.
fn check_target_length(target_length: u32) -> Result<(), ParameterError> {
    if !(SMALLEST_TARGET_LENGTH..=LARGEST_TARGET_LENGTH).contains(&target_length) {
        return Err(ParameterError::TargetLengthOutOfRange {
            target_length,
            smallest: SMALLEST_TARGET_LENGTH,
            largest: LARGEST_TARGET_LENGTH,
        });
    }
    Ok(())
}
