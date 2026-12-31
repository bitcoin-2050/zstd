// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The encoder's entry point: a frame of raw, RLE and compressed blocks (RFC 8878,
//! 3.1.1), readable by every zstd. Besides the format, it follows the rules of
//! `zstd@5a241e6 doc/decompressor_errata.md` that keep old decoders working: no RLE block
//! first in a frame of several blocks, no compressed block that is not smaller than its
//! content (so never one of exactly 128 KiB, nor an empty one), a sequence count of zero
//! on one byte, and no tiny last FSE table (`sequences_encode`).

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::fmt;
use core::num::{NonZeroU32, NonZeroUsize};
use core::ops::{Range, RangeInclusive};

use self::far_parse::FarMatches;
use self::long_content::MOST_NUMBERED_BYTES;
use self::parallel::FrameSource;
use crate::block_partition::{ChunkSize, PartEnd, PartitionWorkspace};
use crate::block_splitter::{CutThreshold, border_block_size, first_block_size_at};
use crate::decode::{FRAME_MAGIC_NUMBER, content_checksum};
use crate::dictionary_encode::StartingEntropy;
use crate::dictionary_format::EntropyCounts;
use crate::dictionary_table::{LARGEST_LOG_ALONE, LARGEST_LOG_OF_TWO};
use crate::fast_match_finder::{
    FastMatchFinder, FastParameters, HashTables, InsideIndexing, RepeatProbe, ShortestMatchLook,
};
use crate::history_buffer::HistoryBuffer;
use crate::history_index::{History, KeptIndexes};
use crate::huffman_encode::HuffmanEncodeTable;
use crate::level_parameters::{
    DEFAULT_LEVEL, LevelParameters, SearchStrategy, level_parameters, message_parameters,
    preferred_parameters,
};
use crate::literals_encode::{
    HuffmanGainThreshold, LiteralsChoice, LiteralsWorkspace, append_few_literals,
    append_literals_in_fewest_streams, append_literals_section, append_literals_where_promising,
    raw_literals_section_bytes, write_raw_literals_section,
};
use crate::match_finder::{BlockParse, SlideError, offset_value_for};
use crate::parameters::SMALLEST_WINDOW_LOG;
use crate::position_table::LARGEST_SLOT_LOG;
use crate::sequences::{INITIAL_REPEAT_OFFSETS, resolve_offset};
use crate::sequences_encode::{
    CompressedTables, EncodedSequence, KnownTables, SequenceTablesState, SequencesWorkspace,
    TableRules, write_sequences_section_with,
};
use crate::shared::Arc;
use crate::small_tables::LARGEST_SMALL_WINDOW_BYTES;
use crate::strategy_parser::{StrategyParser, StrategyTables, SuspendedParser};
use crate::table_search::{
    LARGEST_SHORT_LOG, LEVEL_FOUR_SHORT_LOG, LEVEL_ONE_KEY_BYTES,
    LEVEL_ONE_SMALLEST_FRAMES_KEY_BYTES, LOG_IN_CACHE, LONGEST_KEY_ALONE_BYTES, LooksOn,
    SHORT_FRAME_BYTES, SMALL_FRAMES_KEY_BYTES, SMALLEST_FRAMES_KEY_BYTES, SearchTables, ShortTable,
    ShortTableChoice, SupplyTables, TableFinder, TableParameters, TableSearchState,
};
use crate::window::{LARGEST_BLOCK_SIZE_BYTES, WindowDescriptor, block_maximum_size_bytes};

mod far_parse;
pub(crate) mod jobs;
mod long_content;
pub(crate) mod older_version;
mod parallel;

const RAW_BLOCK: u32 = 0;
const RLE_BLOCK: u32 = 1;
const COMPRESSED_BLOCK: u32 = 2;
const SINGLE_SEGMENT_FLAG: u8 = 1 << 5;
const CHECKSUM_FLAG: u8 = 1 << 2;
/// `Dictionary_ID_flag` 1, 2 and 3: an identifier on 1, 2 or 4 bytes (RFC 8878,
/// 3.1.1.1.1.6).
const ONE_BYTE_DICTIONARY_ID_FLAG: u8 = 1;
const TWO_BYTE_DICTIONARY_ID_FLAG: u8 = 2;
const FOUR_BYTE_DICTIONARY_ID_FLAG: u8 = 3;
const ONE_BYTE_CONTENT_SIZE_LIMIT: u64 = 256;
const TWO_BYTE_CONTENT_SIZE_OFFSET: u64 = 256;
const TWO_BYTE_CONTENT_SIZE_LIMIT: u64 = 256 + 65_536;

/// The strongest level, as zstd's (`zstd@5a241e6 lib/zstd.h`, `ZSTD_maxCLevel`: 22;
/// levels 20 to 22 are its "ultra" levels).
pub const LARGEST_LEVEL: i32 = 22;
/// The weakest level, as zstd's: `ZSTD_minCLevel()` is the negative of
/// `ZSTD_TARGETLENGTH_MAX`, itself `ZSTD_BLOCKSIZE_MAX` (`zstd@5a241e6 lib/zstd.h`,
/// lines 407 and 1517), 128 KiB. A negative level `-N` is zstd's `--fast=N`; 0 is the
/// default level, 3 (`ZSTD_c_compressionLevel`).
pub const SMALLEST_LEVEL: i32 = -(1 << 17);

/// A compression level from [`SMALLEST_LEVEL`] to [`LARGEST_LEVEL`]; level 0 is level 3.
///
/// Level 2 is for speed first: on the twelve files of the Silesia corpus it takes 13 % more time than
/// level 1 to write 2.7 % less, and its files are 2.4 % larger than those the C library writes at its
/// own level 2. For smaller files, take level 3.
///
/// Level -7 is for speed alone. In pieces of 32 KB or less its frames are 3 to 6 % larger in all than
/// the C library's at its own level -7: up to 25 % larger on the texts of that corpus, and 40 % on a
/// text of a few words said again. Level 1 writes such pieces as small as the C library's level 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompressionLevel(i32);

/// A level outside [`SMALLEST_LEVEL`] to [`LARGEST_LEVEL`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LevelOutOfRange {
    /// The level asked for.
    pub level: i32,
}

/// An error value of the standard kind, for callers that box or chain errors (the stable API).
impl core::error::Error for LevelOutOfRange {}

impl fmt::Display for LevelOutOfRange {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "compression level {} outside {SMALLEST_LEVEL} to {LARGEST_LEVEL}",
            self.level
        )
    }
}

impl CompressionLevel {
    /// The fastest regular level, 1.
    pub const FASTEST: CompressionLevel = CompressionLevel(1);
    /// The default level, 3 (`ZSTD_CLEVEL_DEFAULT`, `zstd@5a241e6 lib/zstd.h`), the one
    /// level 0 stands for.
    pub const DEFAULT: CompressionLevel = CompressionLevel(DEFAULT_LEVEL);

    /// A level, if within range; level 0 is the default level, 3, and `-N` is the fast
    /// level `--fast=N`.
    ///
    /// # Errors
    ///
    /// [`LevelOutOfRange`] below [`SMALLEST_LEVEL`] or above [`LARGEST_LEVEL`].
    pub fn new(level: i32) -> Result<CompressionLevel, LevelOutOfRange> {
        if !(SMALLEST_LEVEL..=LARGEST_LEVEL).contains(&level) {
            return Err(LevelOutOfRange { level });
        }
        if level == 0 {
            return Ok(CompressionLevel(DEFAULT_LEVEL));
        }
        Ok(CompressionLevel(level))
    }

    /// The level's number (3 for a level asked as 0).
    #[must_use]
    pub fn value(self) -> i32 {
        self.0
    }

    /// The level's parameters for an input of `input_bytes` (`level_parameters`, the
    /// reference's table): the levels above 4 search and parse with them.
    fn parameters(self, input_bytes: u64) -> LevelParameters {
        level_parameters(self.0, Some(input_bytes))
    }

    /// This encoder's own parameters for an input of `input_bytes` where it has some, the
    /// reference's elsewhere.
    fn preferred_parameters(self, input_bytes: u64) -> LevelParameters {
        preferred_parameters(self.0, Some(input_bytes))
    }

    /// Hash tables without chains at levels 1 to 4 (fast, then double fast); above, the
    /// strategy of the level's parameters (`strategy_parser`), which at levels 5 to 7 is again
    /// two hash tables ([`FrameSettings::frame_engine`]).
    fn strategy(self) -> Strategy {
        match self.0 {
            ..=2 => Strategy::Fast,
            3 | 4 => Strategy::DoubleFast,
            _ => Strategy::Searching,
        }
    }

    /// The tables of the fast levels (this encoder's own values, chosen by measure). Level 1
    /// hashes 7 bytes into 2^15 buckets, the only setting found with every Silesia file smaller
    /// than zstd -1's (2.23 % smaller in all).
    fn fast_parameters(self, window_bytes: usize) -> FastParameters {
        if self.0 < 0 {
            return self.negative_level_parameters(window_bytes);
        }
        let (short_hash_log, short_match_bytes, long_hash_log) = match self.0 {
            1 => (15, 7, None),
            2 => (17, 5, None),
            3 => (16, 5, Some(17)),
            // Level 4's short table has the C library's 2^18 buckets (`chainLog` 18).
            _ => (18, 5, Some(18)),
        };
        let short_match_bytes = self.short_key_for_size(short_match_bytes, window_bytes);
        // The double fast levels index inside their matches by the matches' length (at level 3
        // every Silesia file but x-ray under zstd -3, at level 4 all twelve under zstd -4, the
        // four samples smaller at both).
        let (repeat_probe, inside_indexing) = match long_hash_log {
            None => (RepeatProbe::Last, InsideIndexing::Ends),
            Some(_) => (RepeatProbe::LastThenSecond, InsideIndexing::ByMatchLength),
        };
        FastParameters {
            short_hash_log: tuned_to_window(short_hash_log, window_bytes),
            short_match_bytes,
            long_hash_log: long_hash_log.map(|hash_log| tuned_to_window(hash_log, window_bytes)),
            skip_strength: FAST_SKIP_STRENGTH,
            initial_step: FAST_INITIAL_STEP,
            window_bytes,
            repeat_probe,
            inside_indexing,
            shortest_match_look: self.shortest_match_look(short_match_bytes),
        }
    }

    /// The search of the levels that have tables of four bytes a position, where the shortest match
    /// is `min_match` if the caller set it: level 1, but on small frames, level 3, which chooses
    /// its short table block by block too, and level 4, which does so on large inputs and has the
    /// reference's 2^18 slots on the others.
    fn table_parameters(
        self,
        window_bytes: usize,
        min_match: Option<u32>,
    ) -> Option<TableParameters> {
        let short_table = self.short_table_choice(window_bytes, min_match)?;
        let level_two_sizes = LEVEL_TWO_ONE_TABLE_BYTES + 1..=MIDDLE_SIZE_CLASS_BYTES;
        let largest_long_log = match self.0 {
            2 if level_two_sizes.contains(&window_bytes) => Some(LOG_IN_CACHE),
            ..=2 => None,
            3 if window_bytes <= SHORT_FRAME_BYTES => Some(LONG_LOG_OF_SHORT_FRAMES),
            _ => Some(LONG_LOG),
        };
        let slot_log = slot_log_of(window_bytes, POSITIONS_PER_LONG_SLOT);
        Some(TableParameters {
            window_bytes,
            long_log: largest_long_log.map(|largest| largest.min(slot_log)),
            short_table,
            looks_on: match self.0 {
                ..0 => LooksOn::Nowhere {
                    left_out_positions: self.left_out_positions(window_bytes),
                },
                4 => LooksOn::FromEveryMatch,
                _ => LooksOn::FromShortMatches,
            },
        })
    }

    /// The search of a short message beside a dictionary, from the one it has `alone`; its short table is
    /// the dictionary's. Matches are plenty there, and longer keys find longer ones: at level 1, a key of
    /// 7 bytes instead of 5 takes 15 to 20 % less time, for messages of the same size.
    fn beside_dictionary(self, alone: TableParameters) -> Option<TableParameters> {
        if !matches!(alone.short_table, ShortTableChoice::OfSmallFrame(_)) {
            return None;
        }
        let short_table = if alone.long_log.is_some() {
            ShortTable {
                log: LARGEST_LOG_OF_TWO,
                key_bytes: SMALL_FRAMES_KEY_BYTES,
            }
        } else {
            ShortTable {
                log: self.log_of_a_dictionary_alone(),
                key_bytes: LONGEST_KEY_ALONE_BYTES,
            }
        };
        let looks_on = if alone.leaves_positions_out() {
            LooksOn::Nowhere {
                left_out_positions: self.left_out_beside_a_dictionary(),
            }
        } else {
            alone.looks_on
        };
        Some(TableParameters {
            short_table: ShortTableChoice::OfSmallFrame(short_table),
            looks_on,
            ..alone
        })
    }

    /// The most slots of the only table of a dictionary, in bits of index. Half as many at the levels where
    /// speed counts first: 3 to 5 % less time for messages of 300 to 1 000 bytes, 3 % larger.
    fn log_of_a_dictionary_alone(self) -> u32 {
        let is_for_speed = self.0 == 1 || self.0 <= FIRST_LEVEL_FOR_SPEED_ALONE;
        if is_for_speed {
            LARGEST_LOG_ALONE - 1
        } else {
            LARGEST_LOG_ALONE
        }
    }

    /// As [`CompressionLevel::left_out_positions`]: as in large frames, but in the smaller table of the
    /// levels for speed alone, where fewer are left out for messages of the same size.
    fn left_out_beside_a_dictionary(self) -> usize {
        if self.0 <= FIRST_LEVEL_FOR_SPEED_ALONE {
            let as_the_reference = self.0.unsigned_abs() - 1;
            return usize::try_from(as_the_reference).unwrap_or(usize::MAX);
        }
        self.left_out_positions(usize::MAX)
    }

    /// How many positions level `-N` leaves out between two pairs, where the C library leaves out
    /// `N - 1`. In large frames, half as many again: they stay smaller than its own from level -4
    /// down, thanks to a table twice as large. In smaller ones, as many, or one less with a longer
    /// key; for speed alone, one less only in the smallest, and one more past one short block.
    fn left_out_positions(self, window_bytes: usize) -> usize {
        let as_the_reference = self.0.unsigned_abs().saturating_sub(1);
        let left_out = if window_bytes > MIDDLE_SIZE_CLASS_BYTES {
            as_the_reference.saturating_mul(3) / 2
        } else if self.0 <= FIRST_LEVEL_FOR_SPEED_ALONE {
            if window_bytes <= SMALL_SIZE_CLASS_BYTES {
                as_the_reference - 1
            } else if window_bytes <= SHORT_FRAME_BYTES {
                as_the_reference
            } else {
                as_the_reference.saturating_add(1)
            }
        } else if self.0 < LAST_LEVEL_WITH_SHORT_KEY {
            as_the_reference - 1
        } else {
            as_the_reference
        };
        usize::try_from(left_out).unwrap_or(usize::MAX)
    }

    /// The short table of the level, for frames of its window.
    fn short_table_choice(
        self,
        window_bytes: usize,
        min_match: Option<u32>,
    ) -> Option<ShortTableChoice> {
        if self.0 < 0 {
            let is_the_levels_own = min_match.is_none();
            return is_the_levels_own.then(|| self.negative_level_table(window_bytes));
        }
        let is_small_frame = window_bytes <= SMALL_SIZE_CLASS_BYTES;
        let by_supply = |tables| ShortTableChoice::BySupply {
            tables,
            largest_log: tuned_to_window(LARGEST_SHORT_LOG, window_bytes),
        };
        let fixed = |log: u32, key_bytes| {
            let log = log.min(slot_log_of(window_bytes, POSITIONS_PER_SHORT_SLOT));
            ShortTableChoice::Fixed(ShortTable { log, key_bytes })
        };
        let of_small_frame = |log: u32, key_bytes| {
            let log = log.min(slot_log_of(window_bytes, POSITIONS_PER_SHORT_SLOT));
            ShortTableChoice::OfSmallFrame(ShortTable { log, key_bytes })
        };
        let has_small_window = window_bytes <= LARGEST_SMALL_WINDOW_BYTES;
        let short_table = match (self.0, min_match) {
            (1, None) if is_small_frame => {
                of_small_frame(LARGEST_SHORT_LOG, LEVEL_ONE_SMALLEST_FRAMES_KEY_BYTES)
            }
            (1, None) if has_small_window => of_small_frame(LARGEST_SHORT_LOG, LEVEL_ONE_KEY_BYTES),
            (1, None) if window_bytes <= MIDDLE_SIZE_CLASS_BYTES => {
                fixed(LOG_IN_CACHE, LEVEL_ONE_KEY_BYTES)
            }
            (1, None) => by_supply(&SupplyTables::ALONE),
            (2 | 3, None) if is_small_frame => {
                of_small_frame(LARGEST_SHORT_LOG, SMALLEST_FRAMES_KEY_BYTES)
            }
            (2, None) if has_small_window => of_small_frame(LARGEST_SHORT_LOG, LEVEL_TWO_KEY_BYTES),
            (2, None) if window_bytes <= LEVEL_TWO_ONE_TABLE_BYTES => ShortTableChoice::InCache {
                key_bytes: LEVEL_ONE_KEY_BYTES,
            },
            (2, None) if window_bytes <= MIDDLE_SIZE_CLASS_BYTES => {
                fixed(LOG_IN_CACHE, LEVEL_TWO_KEY_BYTES)
            }
            (2, None) => by_supply(&SupplyTables::ALONE_AND_LARGER),
            (3, Some(min_match)) => fixed(LARGEST_SHORT_LOG, min_match.clamp(4, 8)),
            (3, None) if has_small_window => {
                of_small_frame(LARGEST_SHORT_LOG, SMALL_FRAMES_KEY_BYTES)
            }
            (3, None) => by_supply(&SupplyTables::BESIDE_A_LONG_TABLE),
            (4, Some(min_match)) => fixed(LEVEL_FOUR_SHORT_LOG, min_match.clamp(4, 8)),
            (4, None) if is_small_frame => {
                of_small_frame(LEVEL_FOUR_SHORT_LOG, SMALLEST_FRAMES_KEY_BYTES)
            }
            (4, None) if has_small_window => {
                of_small_frame(LEVEL_FOUR_SHORT_LOG, SMALL_FRAMES_KEY_BYTES)
            }
            (4, None) if window_bytes <= MIDDLE_SIZE_CLASS_BYTES => fixed(LEVEL_FOUR_SHORT_LOG, 5),
            (4, None) => ShortTableChoice::BySupply {
                tables: &SupplyTables::BESIDE_A_LARGER_LONG_TABLE,
                largest_log: tuned_to_window(LARGEST_SLOT_LOG, window_bytes),
            },
            _ => return None,
        };
        Some(short_table)
    }

    /// The table of a negative level: level 1's slots, and a key that grows with the frame, one byte
    /// longer below level -2.
    fn negative_level_table(self, window_bytes: usize) -> ShortTableChoice {
        if window_bytes > MIDDLE_SIZE_CLASS_BYTES && self.0 >= LAST_LEVEL_WITH_CHOSEN_KEY {
            return ShortTableChoice::BySupply {
                tables: &SupplyTables::NEXT_TO_RAW_LITERALS,
                largest_log: LOG_IN_CACHE,
            };
        }
        let shortest_key_bytes = if window_bytes <= SMALL_SIZE_CLASS_BYTES {
            LEVEL_ONE_SMALLEST_FRAMES_KEY_BYTES
        } else {
            LEVEL_ONE_KEY_BYTES
        };
        let table = ShortTable {
            log: LOG_IN_CACHE,
            key_bytes: if self.0 <= FIRST_LEVEL_FOR_SPEED_ALONE {
                LEVEL_ONE_KEY_BYTES + 1
            } else if self.0 < LAST_LEVEL_WITH_SHORT_KEY {
                shortest_key_bytes + 1
            } else {
                shortest_key_bytes
            },
        };
        if window_bytes <= LARGEST_SMALL_WINDOW_BYTES {
            ShortTableChoice::OfSmallFrame(table)
        } else {
            ShortTableChoice::Fixed(table)
        }
    }

    /// The short key by the frame's size, which sets its window (small inputs): the general
    /// level 1 hashes 5 bytes up to [`SMALL_SIZE_CLASS_BYTES`] and 6 up to
    /// [`MIDDLE_SIZE_CLASS_BYTES`], level 3 hashes 4 bytes up to [`SMALL_SIZE_CLASS_BYTES`], as
    /// the C library's size classes (observed with `zstd -1 --show-default-cparams` and `-3`:
    /// `minMatch` 5 on 4 096 and 16 384 bytes, 6 on 16 385, 100 000 and 200 000 bytes, 7 above
    /// 256 KiB; at level 3, 4 up to 16 384 bytes). On the 490 small inputs, level 1's key of 7
    /// left its frames 2.9 % larger than the C library's, level 3's 0.1 %; with these keys they
    /// are 0.9 % smaller at both. Level 4 hashes 4 bytes up to [`MIDDLE_SIZE_CLASS_BYTES`] (1 %
    /// smaller on the small inputs, where it was behind level 3, 0.7 and 0.3 % on inputs of 64
    /// and 200 KB). The level's own key is kept above.
    fn short_key_for_size(self, level_key_bytes: usize, window_bytes: usize) -> usize {
        match self.0 {
            1 if window_bytes <= SMALL_SIZE_CLASS_BYTES => SMALL_CLASS_LEVEL_ONE_KEY_BYTES,
            1 if window_bytes <= MIDDLE_SIZE_CLASS_BYTES => MIDDLE_CLASS_LEVEL_ONE_KEY_BYTES,
            3 if window_bytes <= SMALL_SIZE_CLASS_BYTES => SMALL_CLASS_DOUBLE_FAST_KEY_BYTES,
            4 if window_bytes <= MIDDLE_SIZE_CLASS_BYTES => SMALL_CLASS_DOUBLE_FAST_KEY_BYTES,
            _ => level_key_bytes,
        }
    }

    /// Whether the level's shortest matches look one position on: the regular fast levels at a
    /// short key of at most [`LONGEST_KEY_LOOKING_ON_BYTES`]. The negative levels take their
    /// first match: their purpose is speed, and the look cost them 5 % more instructions and 5
    /// to 10 % more cycles on Silesia.
    fn shortest_match_look(self, short_match_bytes: usize) -> ShortestMatchLook {
        let is_regular_fast_level = self.0 >= 1 && self.strategy() == Strategy::Fast;
        if is_regular_fast_level && short_match_bytes <= LONGEST_KEY_LOOKING_ON_BYTES {
            return ShortestMatchLook::NextPosition;
        }
        ShortestMatchLook::FirstMatch
    }

    /// The fast finder at a negative level `-N`, zstd's `--fast=N`: the C library's row of
    /// the negative levels (`level_parameters`: a table of 2^13 entries, matches of 6
    /// bytes at least), its searches starting `N` positions apart where level 1 starts
    /// them one apart (`FastParameters::initial_step`: `--fast=N` steps its pairs `N + 1`
    /// apart, as `initial_step = N` does). The row is read as for any `fast` row
    /// ([`row_fast_parameters`]).
    fn negative_level_parameters(self, window_bytes: usize) -> FastParameters {
        row_fast_parameters(level_parameters(self.0, None), window_bytes)
    }

    /// Whether the first tables of a frame, a dictionary's, are compared with tables made for its blocks:
    /// these take longer than the search of a short message, and spare it a byte in a hundred.
    fn tables_of_a_dictionary(self) -> KnownTables {
        if self.0 <= LAST_LEVEL_WITH_KNOWN_TABLES {
            KnownTables::Taken
        } else if LAZY_LEVELS_OF_MESSAGES.contains(&self.0) {
            KnownTables::TakenForFew
        } else {
            KnownTables::WeighedToTheByte
        }
    }

    /// Whether the blocks of a frame may describe sequence tables of their own. To make them costs as
    /// much for a small block as for a full one: at level -7 a frame of 16 KB takes 12 % less time
    /// without, and is 3 % larger.
    fn sequence_tables(self, input_bytes: u64) -> CompressedTables {
        let is_small = usize::try_from(input_bytes)
            .is_ok_and(|input_bytes| input_bytes <= LARGEST_SMALL_WINDOW_BYTES);
        if self.0 <= FIRST_LEVEL_FOR_SPEED_ALONE && is_small {
            return CompressedTables::Forbidden;
        }
        CompressedTables::Allowed
    }

    /// [`CompressionLevel::sequence_tables`], but that the fast levels guess first what the tables of a
    /// message are worth ([`LARGEST_MESSAGE_GUESSED_BYTES`]).
    fn sequence_tables_by_promise(self, input_bytes: u64) -> CompressedTables {
        let tables = self.sequence_tables(input_bytes);
        let is_guessed =
            self.0 <= LAST_LEVEL_WITH_KNOWN_TABLES && input_bytes <= LARGEST_MESSAGE_GUESSED_BYTES;
        if is_guessed && tables == CompressedTables::Allowed {
            return CompressedTables::WherePromising;
        }
        tables
    }

    /// How the level codes its literals: raw at the negative levels; Huffman when it
    /// saves 1/64 of the section up to level 15, where decoding speed weighs, and 1/256
    /// above, where size does.
    fn literals_coding(self) -> LiteralsCoding {
        match self.0 {
            // The negative levels keep their literals raw, as the C library's do
            // (observed: `zstd --fast=1` leaves Silesia's `x-ray` at 8 469 956 bytes of
            // 8 474 240, where Huffman literals take it to 6.77 MB).
            ..0 => LiteralsCoding::RawOnly,
            0..=15 => LiteralsCoding::Huffman(HuffmanGainThreshold { divisor: 64 }),
            _ => LiteralsCoding::Huffman(HuffmanGainThreshold { divisor: 256 }),
        }
    }

    /// The window a frame of unknown or large size uses: 2^19 at the negative levels and
    /// levels 1 and 2, 2^21 at levels 3 and 4, then the C library's window of the level
    /// (`level_parameters`), up to 2^27 at level 22.
    fn window_log(self) -> u32 {
        const FAST_LEVELS_WINDOW_LOG: u32 = 19;
        const DOUBLE_FAST_LEVELS_WINDOW_LOG: u32 = 21;
        match self.0 {
            ..=2 => FAST_LEVELS_WINDOW_LOG,
            3 | 4 => DOUBLE_FAST_LEVELS_WINDOW_LOG,
            _ => level_parameters(self.0, None).window_log,
        }
    }
}

/// The tables of a short frame have a slot for this many positions of its window. They are emptied
/// for every frame, and those that fit the first cache are searched faster: with two slots for each
/// position in both, as the other hash tables have, frames of 64 KB took 9 % more cycles at level 3
/// to be 0.3 % smaller. Up to [`LARGEST_SMALL_WINDOW_BYTES`], only frames after a dictionary use
/// them: the others have tables that are not emptied.
const POSITIONS_PER_LONG_SLOT: usize = 4;
const POSITIONS_PER_SHORT_SLOT: usize = 2;
/// 32 KiB of slots for the long table of a frame of 64 KiB or less at level 3: with those of the
/// short one and the content itself, the first cache holds all.
const LONG_LOG_OF_SHORT_FRAMES: u32 = 13;
/// The levels below this one have a key one byte longer in frames of 256 KiB or less, and leave out
/// fewer positions: matches are fewer and longer. In frames of 64 KB, level -5 takes 4 % less time
/// than with a shorter key further apart, to write 0.7 % less.
const LAST_LEVEL_WITH_SHORT_KEY: i32 = -2;
/// From this level to level -1, each block chooses its key: programs are 3 to 6 % smaller for it,
/// and level -1 as fast. Further down it takes 5 % more time or more, all that a lower level gains.
const LAST_LEVEL_WITH_CHOSEN_KEY: i32 = -3;
/// The levels that parse lazily the messages after a dictionary.
const LAZY_LEVELS_OF_MESSAGES: RangeInclusive<i32> = 6..=13;
/// Up to this level, the tables of a dictionary are taken for the short blocks they can code.
const LAST_LEVEL_WITH_KNOWN_TABLES: i32 = 6;
/// The largest frame whose tables and trees are made where they promise to pay: weighing them all takes a
/// third of the time of a message of 300 bytes, and a hundredth of that of a frame of 16 KiB, which would
/// be larger for nothing.
const LARGEST_MESSAGE_GUESSED_BYTES: u64 = 8 * 1024;
/// From this level down, frames of 256 KiB or less give up some of their size for speed.
const FIRST_LEVEL_FOR_SPEED_ALONE: i32 = -7;
/// Level 2's key in frames of 16 to 32 KiB and of 128 to 256 KiB, the C library's. Between the two it
/// has level 1's: with the C library's and twice the slots, pieces of 64 KB took 16 % more time to be
/// 1.4 % smaller.
const LEVEL_TWO_KEY_BYTES: u32 = 5;
/// Past this size, and up to [`MIDDLE_SIZE_CLASS_BYTES`], level 2 searches two tables, as the
/// reference. One of 2^16 slots took as much time, for frames as large in all, but those of text
/// and of XML 4 and 7 % larger than the C library's.
const LEVEL_TWO_ONE_TABLE_BYTES: usize = 128 * 1024;
/// The long table of levels 3 and 4: 1 MiB of slots.
const LONG_LOG: u32 = 18;
/// The smallest hash table, in bits of index.
const SMALLEST_HASH_LOG: u32 = 10;
/// A table has at most `2^1` buckets per position of the window.
const WINDOW_TO_TABLE_LOG: u32 = 1;
/// The C library's smallest size class of the fast levels: frames up to 16 KiB.
const SMALL_SIZE_CLASS_BYTES: usize = 16 * 1024;
/// The C library's middle size classes of level 1: frames up to 256 KiB.
const MIDDLE_SIZE_CLASS_BYTES: usize = 256 * 1024;
/// The general level 1's short key in the small size class.
const SMALL_CLASS_LEVEL_ONE_KEY_BYTES: usize = 5;
/// The general level 1's short key in the middle size classes.
const MIDDLE_CLASS_LEVEL_ONE_KEY_BYTES: usize = 6;
/// Level 3's short key in the small size class.
const SMALL_CLASS_DOUBLE_FAST_KEY_BYTES: usize = 4;

/// A hash table needs no more buckets than twice the positions a frame's window holds: a small
/// input gets a small table, which is emptied and filled at its size instead of the level's.
/// The C library adjusts its parameters to a small input the same way (observed: `zstd -1
/// --show-default-cparams` on a block of 6 792 bytes gives a window of 2^13 and a hash table of
/// 2^14, against 2^19 and 2^14 on a block of 1.57 MB). On 490 small inputs, twice the window
/// saves level 3 six instructions per byte of emptied tables against eight times.
fn tuned_to_window(hash_log: u32, window_bytes: usize) -> u32 {
    let window_log = window_bytes
        .max(1)
        .checked_next_power_of_two()
        .map_or(usize::BITS, usize::ilog2);
    hash_log.min((window_log + WINDOW_TO_TABLE_LOG).max(SMALLEST_HASH_LOG))
}

/// The bits of index of a table with a slot for `positions_per_slot` positions of a window.
fn slot_log_of(window_bytes: usize, positions_per_slot: usize) -> u32 {
    let slot_count = window_bytes.div_ceil(positions_per_slot).max(1);
    let slot_log = slot_count
        .checked_next_power_of_two()
        .map_or(usize::BITS, usize::ilog2);
    slot_log.max(SMALLEST_HASH_LOG)
}

/// How a strategy's family cuts its blocks (a frame whose strategy is set cuts them as that
/// strategy's family does). Full blocks are cut where their content changes from level 3 up, as
/// the C library cuts them from its double fast strategy up. One block per 128 KiB left our
/// level 3 0.3 to 0.7 % behind zstd -3 on data that mixes random bytes and structured fields;
/// cut, it is ahead. The fast levels cut a full block only where its borders differ, a test of
/// three 512-byte counts (the chunk walk cost them 4.5 instructions per byte; the borders' test
/// makes Silesia's mozilla 0.6 % smaller and xml 0.3 %, for no measurable time).
fn block_splitting_of(strategy: Strategy) -> BlockSplitting {
    match strategy {
        Strategy::DoubleFast | Strategy::Searching => BlockSplitting::AtContentChanges,
        Strategy::Fast => BlockSplitting::AtBorders,
    }
}

/// The fast finder over the C library's row of a level (`clevels.h`), for a frame whose
/// strategy is `fast` or `dfast` at a level whose own tables are of another family: as
/// the C library reads the row, its hash log sizes the one table (`fast`) or the long
/// one (`dfast`, whose short table is its chain log), its shortest match is the short
/// key, and at `fast` its target length is the first step (`--fast=N`). Only these two
/// strategies reach here; the row's strategy says which.
fn row_fast_parameters(row: LevelParameters, window_bytes: usize) -> FastParameters {
    let short_match_bytes = usize::try_from(row.min_match)
        .unwrap_or(usize::MAX)
        .clamp(SHORTEST_FAST_MATCH_BYTES, LONGEST_FAST_MATCH_BYTES);
    let target_step = usize::try_from(row.target_length.max(1)).unwrap_or(usize::MAX);
    let (short_hash_log, long_hash_log, initial_step) = match row.strategy {
        SearchStrategy::DoubleFast => (row.chain_log, Some(row.hash_log), FAST_INITIAL_STEP),
        SearchStrategy::Fast
        | SearchStrategy::Greedy
        | SearchStrategy::Lazy
        | SearchStrategy::LazyTwo
        | SearchStrategy::RowsOptimal
        | SearchStrategy::BinaryTreeLazyTwo
        | SearchStrategy::BinaryTreeOptimal
        | SearchStrategy::BinaryTreeUltra
        | SearchStrategy::BinaryTreeUltraTwo => (row.hash_log, None, target_step),
    };
    let (repeat_probe, inside_indexing) = match long_hash_log {
        None => (RepeatProbe::Last, InsideIndexing::Ends),
        Some(_) => (RepeatProbe::LastThenSecond, InsideIndexing::ByMatchLength),
    };
    FastParameters {
        short_hash_log: tuned_to_window(short_hash_log, window_bytes),
        short_match_bytes,
        long_hash_log: long_hash_log.map(|hash_log| tuned_to_window(hash_log, window_bytes)),
        skip_strength: FAST_SKIP_STRENGTH,
        initial_step,
        window_bytes,
        repeat_probe,
        inside_indexing,
        // A row of another family, or the negative levels' row, takes its first match
        // (`Level::shortest_match_look`): the look is the regular fast levels' own.
        shortest_match_look: ShortestMatchLook::FirstMatch,
    }
}

/// The short key of the own rows of large inputs, where the data chooses between this one and a
/// shorter one.
const LARGE_INPUTS_WEIGHED_KEY_BYTES: u32 = 5;

/// The level whose own rows of two tables follow links between the positions of one long key.
const LEVEL_OF_LONG_KEY_LINKS: i32 = 7;

/// The search of an own row of two tables at `level`: every match is weighed against the next
/// positions' until `2^search_log` in a row give nothing better.
fn weighed_table_parameters(
    level: CompressionLevel,
    row: LevelParameters,
    window_bytes: usize,
) -> TableParameters {
    let short_log = tuned_to_window(row.chain_log, window_bytes);
    let short_table = if row.min_match == LARGE_INPUTS_WEIGHED_KEY_BYTES {
        ShortTableChoice::BySupply {
            tables: &SupplyTables::WEIGHED,
            largest_log: short_log,
        }
    } else {
        ShortTableChoice::Fixed(ShortTable {
            log: short_log,
            key_bytes: row.min_match,
        })
    };
    let fruitless_looks = 1 << row.search_log;
    let compared_positions = row.target_length;
    let looks_on = if level.value() == LEVEL_OF_LONG_KEY_LINKS {
        LooksOn::AlongLongKeys {
            fruitless_looks,
            compared_positions,
        }
    } else {
        LooksOn::AtNextPositions {
            fruitless_looks,
            compared_positions,
        }
    };
    TableParameters {
        window_bytes,
        long_log: Some(tuned_to_window(row.hash_log, window_bytes)),
        short_table,
        looks_on,
    }
}

/// How a level codes a block's literals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LiteralsCoding {
    /// Huffman when it saves at least the threshold, raw or RLE otherwise.
    Huffman(HuffmanGainThreshold),
    /// Always raw, the histogram never counted, as the C library stores the literals of
    /// its negative levels; a block whose raw literals alone could not be smaller than it
    /// is written raw without its sections.
    RawOnly,
}

/// A sequences section holds at least its count, one byte (RFC 8878, 3.1.1.3.2.1).
const SMALLEST_SEQUENCES_SECTION_BYTES: usize = 1;

/// The fast levels step one position more per `2^8` literals without a match.
const FAST_SKIP_STRENGTH: u32 = 8;
/// The longest short key at which a regular fast level looks one position on from its shortest
/// matches (measured): at 6 bytes, frames 0.18 % smaller on recent Bitcoin
/// blocks (from 0.03 % above the C library's at equal parameters to 0.14 % under) for 0.15 to
/// 0.25 more instructions per byte; at level 1's 7 bytes, Silesia 0.63 % smaller but 3 % more
/// instructions and 7 to 10 % more cycles, where level 1 is still slower than the C library and
/// already 2.3 % smaller: level 1 takes its first match.
const LONGEST_KEY_LOOKING_ON_BYTES: usize = 6;
/// Levels 1 to 4 look every position up at the start of a search (the negative levels,
/// when they come, start further apart: see `FastParameters::initial_step`).
const FAST_INITIAL_STEP: usize = 1;

/// How the input is cut into blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockSplitting {
    /// A full block after the first is cut where its borders differ
    /// (`block_splitter::border_block_size`).
    AtBorders,
    /// A full block ends earlier where its content changes (`block_splitter`).
    AtContentChanges,
}

/// How blocks are cut into sequences.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Strategy {
    /// One hash table, no chain (`fast_match_finder`).
    Fast,
    /// A long and a short hash table, no chain (`fast_match_finder`).
    DoubleFast,
    /// The level's search structure and parse (`strategy_parser`).
    Searching,
}

/// Whether a frame ends with the content checksum.
///
/// **Included by default, here and in the `zstd` program; the C library leaves it out by
/// default** (`ZSTD_c_checksumFlag`, "default:0"). To write the same bytes as the library,
/// choose the same option on both sides.
///
/// Without it, a damaged frame may decompress without an error into a content that is not the
/// one compressed: many damages leave a frame that still follows the format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChecksumOption {
    /// Write the low 32 bits of XXH64, on 4 bytes.
    #[default]
    Included,
    /// Leave it out (`zstd --no-check`), for a container that has its own checksum.
    Omitted,
}

/// How to compress: the level, and whether a checksum follows the content.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncoderOptions {
    /// The level.
    pub level: CompressionLevel,
    /// The checksum.
    pub checksum: ChecksumOption,
}

impl EncoderOptions {
    /// `level`, with the checksum, which the C library leaves out by default
    /// ([`ChecksumOption`]).
    #[must_use]
    pub fn new(level: CompressionLevel) -> EncoderOptions {
        EncoderOptions {
            level,
            checksum: ChecksumOption::default(),
        }
    }

    /// The same options with this `checksum`.
    #[must_use]
    pub fn with_checksum(self, checksum: ChecksumOption) -> EncoderOptions {
        EncoderOptions { checksum, ..self }
    }
}

/// The default level, 3, with the checksum.
impl Default for EncoderOptions {
    fn default() -> EncoderOptions {
        EncoderOptions::new(CompressionLevel::DEFAULT)
    }
}

/// Whether a frame announces its content size (`ZSTD_c_contentSizeFlag`,
/// `zstd@5a241e6 lib/zstd.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContentSizeOption {
    /// Written whenever it is known (the C library's default): a decoder can then
    /// refuse, before decoding, a frame that announces more than it accepts.
    Included,
    /// Left out, as the `zstd` program leaves it reading a pipe. A frame without it is
    /// never a single segment: it announces the smallest window that holds its content.
    Omitted,
}

/// Everything a frame is written with: the level, the frame's options, and the values that
/// replace the level's own when given (`parameters` builds them; [`EncoderOptions`] gives the
/// level's own).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FrameSettings {
    pub(crate) level: CompressionLevel,
    pub(crate) checksum: ChecksumOption,
    pub(crate) content_size: ContentSizeOption,
    /// `ZSTD_c_windowLog`: the window of a frame larger than it.
    pub(crate) window_log: Option<u32>,
    /// `ZSTD_c_hashLog`: the first table of the level's search.
    pub(crate) hash_log: Option<u32>,
    /// `ZSTD_c_minMatch`: the shortest match searched.
    pub(crate) min_match: Option<u32>,
    /// `ZSTD_c_chainLog`: the second structure of the search (the double fast levels'
    /// short table).
    pub(crate) chain_log: Option<u32>,
    /// `ZSTD_c_searchLog`: the candidates tried at a position, as a power of two.
    pub(crate) search_log: Option<u32>,
    /// `ZSTD_c_targetLength`: the optimal levels' stopping length, the fast levels'
    /// sampling distance.
    pub(crate) target_length: Option<u32>,
    /// `ZSTD_c_strategy`: the search and parse in place of the level's.
    pub(crate) strategy: Option<SearchStrategy>,
    /// `ZSTD_c_nbWorkers`: the threads that share a frame cut into jobs (`encode::jobs`); a
    /// frame is written whole by the calling thread without it.
    pub(crate) threads: Option<NonZeroUsize>,
    /// `ZSTD_c_enableLongDistanceMatching`: far matches are searched (`long_distance`), in a
    /// window of `2^log` bytes.
    pub(crate) long_distance: Option<u32>,
}

impl From<EncoderOptions> for FrameSettings {
    fn from(options: EncoderOptions) -> FrameSettings {
        FrameSettings {
            level: options.level,
            checksum: options.checksum,
            content_size: ContentSizeOption::Included,
            window_log: None,
            hash_log: None,
            min_match: None,
            chain_log: None,
            search_log: None,
            target_length: None,
            strategy: None,
            threads: None,
            long_distance: None,
        }
    }
}

/// What the encoder knows of a frame's content size when it writes the header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ContentKnowledge {
    /// The whole content (one-shot), or its size promised to the streaming writer.
    Known(u64),
    /// The streaming writer started before the end of its input.
    Unknown,
}

/// A frame's window and header fields, from its settings and what is known of its content: one
/// rule for the one-shot path and the streaming writer, so that both write the same frame for
/// the same input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FrameGeometry {
    pub(crate) window_bytes: u64,
    is_single_segment: bool,
    announced_content_bytes: Option<u64>,
    /// The input size the level's parameters are chosen for.
    parameter_input_bytes: u64,
}

impl FrameGeometry {
    /// The geometry the finder searches with when `history_bytes` of history (a
    /// dictionary's content) come before a content of known size: a content within its
    /// window reaches the whole history, since a decoder keeps a dictionary while it has
    /// decoded less than the window (RFC 8878, 5); a larger one reaches back its window
    /// only, the history included while it is within it. The parameters are chosen for
    /// history and content together.
    fn reaching_history(&self, history_bytes: usize) -> FrameGeometry {
        let history = u64::try_from(history_bytes).unwrap_or(u64::MAX);
        let content_bytes = self.parameter_input_bytes;
        let fits_window = content_bytes <= self.window_bytes;
        let window_bytes = if fits_window {
            content_bytes.saturating_add(history)
        } else {
            self.window_bytes
        };
        FrameGeometry {
            window_bytes,
            parameter_input_bytes: content_bytes.saturating_add(history),
            ..*self
        }
    }
}

impl FrameSettings {
    /// The window of a frame larger than it: that of the far matches, the parameter's, or the
    /// level's.
    pub(crate) fn largest_window_bytes(&self) -> u64 {
        let near_window_log = self.window_log.unwrap_or_else(|| self.level.window_log());
        1_u64 << self.long_distance.unwrap_or(near_window_log)
    }

    /// A content no larger than the largest window is a single segment when its size is
    /// written (its window is then the content), and announces the smallest window
    /// holding it otherwise; a larger or unknown content takes the largest window.
    pub(crate) fn geometry(&self, content: ContentKnowledge) -> FrameGeometry {
        let largest_window_bytes = self.largest_window_bytes();
        let ContentKnowledge::Known(content_bytes) = content else {
            return FrameGeometry {
                window_bytes: largest_window_bytes,
                is_single_segment: false,
                announced_content_bytes: None,
                // Every input of the stream's size class past the window gets these
                // parameters: those of the one-shot path on the stream's whole input.
                parameter_input_bytes: u64::MAX,
            };
        };
        let announced_content_bytes = match self.content_size {
            ContentSizeOption::Included => Some(content_bytes),
            ContentSizeOption::Omitted => None,
        };
        let fits_window = content_bytes <= largest_window_bytes;
        FrameGeometry {
            window_bytes: content_bytes.min(largest_window_bytes),
            is_single_segment: fits_window && announced_content_bytes.is_some(),
            announced_content_bytes,
            parameter_input_bytes: content_bytes,
        }
    }

    /// The fast finder's parameters: the level's, with the hash table and the shortest
    /// match given, as the C library maps them (`lib/zstd.h`): at the fast
    /// levels `hashLog` sizes the one table; at the double fast levels, the long table.
    /// The short table hashes 4 to 8 bytes: a shorter `minMatch` searches 4, as the
    /// reference's strategies below `btopt`.
    fn fast_parameters(&self, window_bytes: usize, input_bytes: u64) -> FastParameters {
        let level_parameters = self.fast_level_parameters(window_bytes, input_bytes);
        let short_match_bytes = match self.min_match {
            Some(min_match) => usize::try_from(min_match)
                .unwrap_or(usize::MAX)
                .clamp(SHORTEST_FAST_MATCH_BYTES, LONGEST_FAST_MATCH_BYTES),
            None => level_parameters.short_match_bytes,
        };
        let tables = self.fast_tables_set(level_parameters, window_bytes);
        // The look one position on follows the key in use, given or the level's: the
        // public parameters of Bitcoin blocks (level 1, `minMatch` 6) look on as the
        // encoder's own Bitcoin set does. Only the `fast` strategy reads it, and only a
        // regular fast level looks on, so a strategy set at a level of another family
        // takes its first match as before.
        let shortest_match_look = self.level.shortest_match_look(short_match_bytes);
        FastParameters {
            short_match_bytes,
            initial_step: self.fast_initial_step(&level_parameters),
            shortest_match_look,
            ..tables
        }
    }

    /// The fast finder's parameters before the values the caller set: the level's own
    /// tables when the frame's strategy is of the level's family, the level's row in the
    /// reference's table otherwise (a `fast` or `dfast` strategy set at a searching
    /// level, or `dfast` at level 1 and `fast` at level 3).
    fn fast_level_parameters(&self, window_bytes: usize, input_bytes: u64) -> FastParameters {
        if self.is_levels_own_engine() {
            return self.level.fast_parameters(window_bytes);
        }
        row_fast_parameters(self.row_parameters(input_bytes), window_bytes)
    }

    /// The level's row for `input_bytes` (`level_parameters`), its strategy replaced by
    /// the one set, if any.
    fn row_parameters(&self, input_bytes: u64) -> LevelParameters {
        let row = self.level.parameters(input_bytes);
        match self.strategy {
            Some(strategy) => LevelParameters { strategy, ..row },
            None => row,
        }
    }

    /// The engine of a frame whose parameters are chosen for `input_bytes`: the family of
    /// [`FrameSettings::engine`], but for the searching levels whose own row searches two hash
    /// tables.
    fn frame_engine(&self, input_bytes: u64) -> Strategy {
        if self.own_two_table_row(input_bytes).is_some() {
            return Strategy::DoubleFast;
        }
        self.engine()
    }

    /// The level's own row when it is a searching level's and searches two hash tables,
    /// and the caller asks for the level's own search ([`FrameSettings::search_parameters`]).
    /// A `dfast` strategy the caller sets is not of the searching family: it reads the
    /// reference's row.
    fn own_two_table_row(&self, input_bytes: u64) -> Option<LevelParameters> {
        if self.engine() != Strategy::Searching {
            return None;
        }
        let row = self.search_parameters(input_bytes);
        (row.strategy == SearchStrategy::DoubleFast).then_some(row)
    }

    /// The family of the frame's engine: the level's, or the set strategy's.
    fn engine(&self) -> Strategy {
        let Some(strategy) = self.strategy else {
            return self.level.strategy();
        };
        match strategy {
            SearchStrategy::Fast => Strategy::Fast,
            SearchStrategy::DoubleFast => Strategy::DoubleFast,
            SearchStrategy::Greedy
            | SearchStrategy::Lazy
            | SearchStrategy::LazyTwo
            | SearchStrategy::RowsOptimal
            | SearchStrategy::BinaryTreeLazyTwo
            | SearchStrategy::BinaryTreeOptimal
            | SearchStrategy::BinaryTreeUltra
            | SearchStrategy::BinaryTreeUltraTwo => Strategy::Searching,
        }
    }

    /// Whether the frame's engine is of the level's own family: its measured fast
    /// tables then apply.
    fn is_levels_own_engine(&self) -> bool {
        self.engine() == self.level.strategy()
    }

    /// How the frame's blocks are cut: as its engine's family cuts them.
    fn block_splitting(&self) -> BlockSplitting {
        block_splitting_of(self.engine())
    }

    /// How the blocks of a frame whose parameters are chosen for `input_bytes` are cut before their
    /// parse: as [`FrameSettings::block_splitting`] says, but for level 7 over its own two tables. It
    /// prices the parts of every block it has parsed: a cut guessed before gained nothing more, and
    /// its headers made long runs of bytes a third larger than the C library's.
    fn frame_block_splitting(&self, input_bytes: u64) -> BlockSplitting {
        let is_level_of_links = self.level.value() == LEVEL_OF_LONG_KEY_LINKS;
        if is_level_of_links && self.own_two_table_row(input_bytes).is_some() {
            return BlockSplitting::AtBorders;
        }
        self.block_splitting()
    }

    /// The fast tables the caller set, as the C library's: at the fast levels, `hashLog`
    /// sizes the one table and `chainLog` nothing; at the double fast levels, `hashLog`
    /// sizes the long table and `chainLog` the short one (`dfast`).
    fn fast_tables_set(&self, parameters: FastParameters, window_bytes: usize) -> FastParameters {
        let tuned = |log: u32| tuned_to_window(log, window_bytes);
        match parameters.long_hash_log {
            Some(long_hash_log) => FastParameters {
                long_hash_log: Some(self.hash_log.map_or(long_hash_log, tuned)),
                short_hash_log: self.chain_log.map_or(parameters.short_hash_log, tuned),
                ..parameters
            },
            None => FastParameters {
                short_hash_log: self.hash_log.map_or(parameters.short_hash_log, tuned),
                ..parameters
            },
        }
    }

    /// The first step of a search: at the fast levels, the target length the caller set
    /// (the C library's `fast` samples `targetLength` positions apart, at least one); the
    /// level's own otherwise, the double fast levels ignoring it as the C library's.
    fn fast_initial_step(&self, parameters: &FastParameters) -> usize {
        let is_fast_strategy = parameters.long_hash_log.is_none();
        match self.target_length {
            Some(target_length) if is_fast_strategy => {
                usize::try_from(target_length.max(1)).unwrap_or(usize::MAX)
            }
            Some(_) | None => parameters.initial_step,
        }
    }

    /// The search of levels 1, 3 and 4, unless the caller asks for another strategy, sizes the
    /// tables or, at level 1, makes the searches start further apart. What the level's strategy does
    /// not use changes nothing.
    fn table_parameters(&self, window_bytes: usize) -> Option<TableParameters> {
        let has_given_tables = match self.engine() {
            Strategy::Fast => self.hash_log.is_some(),
            Strategy::DoubleFast | Strategy::Searching => {
                self.hash_log.is_some() || self.chain_log.is_some()
            }
        };
        let first_step = self.target_length.unwrap_or(0).max(1);
        let has_given_step = self.engine() == Strategy::Fast && first_step > 1;
        if !self.is_levels_own_engine() || has_given_tables || has_given_step {
            return None;
        }
        self.level.table_parameters(window_bytes, self.min_match)
    }

    /// The search over tables of a short message beside a dictionary: level 5 has that of level 4, where
    /// it takes a tenth of the time of copying its own tables, for messages 1 or 2 % larger.
    fn message_table_parameters(&self, message_bytes: usize) -> Option<TableParameters> {
        let input_bytes = u64::try_from(message_bytes).ok()?;
        let is_level_five = self.level.value() == 5;
        if is_level_five && self.own_two_table_row(input_bytes).is_some() {
            let level_four = FrameSettings {
                level: CompressionLevel(4),
                ..*self
            };
            return level_four.table_parameters(message_bytes);
        }
        self.table_parameters(message_bytes)
    }

    /// The searching levels' parameters for `input_bytes`. A caller that sets a parameter
    /// means the C library's, on the level's row in the C library's table; one that sets
    /// none, or the values the level has anyway, asks for the level, whose search is this
    /// encoder's own where it has one.
    fn search_parameters(&self, input_bytes: u64) -> LevelParameters {
        let parameters = self.reference_search_parameters(input_bytes);
        if parameters == self.level.parameters(input_bytes) {
            return self.level.preferred_parameters(input_bytes);
        }
        parameters
    }

    /// The C library's parameters for `input_bytes`: the level's row, with the values the
    /// caller set. The hash table and the chain or tree are no larger than the
    /// frame's window needs, whether set or the level's: twice the window for the hash
    /// table, the window for a chain, twice for a binary tree (two entries a position),
    /// as the C library adjusts them to a known input (`ZSTD_adjustCParams`, its cycle
    /// log). The frame's window is the caller's when set, so that a small window set
    /// below the level's does not keep the level's tables. The strategies' own bounds on
    /// the shortest match apply, as the C library's (`strategy_parser`).
    fn reference_search_parameters(&self, input_bytes: u64) -> LevelParameters {
        let level_parameters = self.row_parameters(input_bytes);
        let window_log = self.frame_window_log(input_bytes);
        let tree_entries_log = u32::from(level_parameters.uses_binary_tree());
        let hash_log = self
            .hash_log
            .unwrap_or(level_parameters.hash_log)
            .min(window_log + 1);
        let chain_log = self
            .chain_log
            .unwrap_or(level_parameters.chain_log)
            .min(window_log + tree_entries_log);
        LevelParameters {
            hash_log,
            chain_log,
            search_log: self.search_log.unwrap_or(level_parameters.search_log),
            target_length: self.target_length.unwrap_or(level_parameters.target_length),
            min_match: self.min_match.unwrap_or(level_parameters.min_match),
            ..level_parameters
        }
    }

    /// The logarithm of the window a frame of `input_bytes` searches: the caller's or
    /// the level's largest window, no larger than the input, and never under the
    /// smallest window. Without a window set, it is the level's own for that input
    /// (`level_parameters`).
    fn frame_window_log(&self, input_bytes: u64) -> u32 {
        let window_bytes = self.largest_window_bytes().min(input_bytes).max(1);
        let window_log = window_bytes
            .checked_next_power_of_two()
            .map_or(u64::BITS, u64::ilog2);
        window_log.max(SMALLEST_WINDOW_LOG)
    }
}

impl FrameSettings {
    /// The bytes the streaming writer's buffer holds for a frame of `content`: the window kept
    /// behind the next block, a slide step ([`FrameSettings::slide_step_bytes`]), a largest
    /// block and its lookahead. Before its frame starts, the buffer also holds any input too
    /// small for the one-shot path's parameters to be those of an unknown size (below the
    /// level's own window, or the largest size class), so that a frame started before the end of
    /// its input is the one-shot frame of that input. All this comes after `history_bytes` of a
    /// dictionary's content.
    pub(crate) fn stream_buffer_bytes(
        &self,
        content: ContentKnowledge,
        history_bytes: usize,
    ) -> usize {
        let geometry = self.geometry(content).reaching_history(history_bytes);
        let slide_step_bytes = self.slide_step_bytes(&geometry);
        let held_bytes = geometry
            .window_bytes
            .saturating_add(slide_step_bytes)
            .max(self.size_independent_bytes())
            .saturating_add(LARGEST_BLOCK_SIZE_BYTES);
        usize::try_from(held_bytes)
            .unwrap_or(usize::MAX)
            .saturating_add(BLOCK_LOOKAHEAD_BYTES)
            .saturating_add(history_bytes)
    }

    /// The input from which the one-shot path's parameters are those of an unknown size.
    fn size_independent_bytes(&self) -> u64 {
        let level_window_bytes = 1_u64 << self.level.window_log();
        level_window_bytes.max(LARGEST_SIZE_CLASS_FIRST_BYTES)
    }

    /// The bytes one slide of the streaming writer drops: at least the search structure's ring,
    /// and [`FAST_SLIDE_STEP_WINDOWS`] windows at the fast strategy (levels 1 and 2, and the
    /// negative levels), one at the others. A slide copies the window kept and passes over the
    /// finder's tables: with one window per slide, that took 6 to 9 % of the stream's cycles at
    /// level 1, whose blocks cost little; with four, the stream costs what the one-shot path
    /// does. The other strategies spend more per byte, and level 3's window of 2 MiB would make
    /// four of them a buffer of 10 MiB.
    fn slide_step_bytes(&self, geometry: &FrameGeometry) -> u64 {
        let windows_per_slide = match self.engine() {
            Strategy::Fast => FAST_SLIDE_STEP_WINDOWS,
            Strategy::DoubleFast | Strategy::Searching => 1,
        };
        geometry
            .window_bytes
            .saturating_mul(windows_per_slide)
            .max(self.ring_bound_positions(geometry))
    }

    /// The window of a frame of `content` after `history_bytes` of a dictionary's content, as a
    /// byte count: what the streaming writer keeps behind its next block.
    pub(crate) fn window_bytes(&self, content: ContentKnowledge, history_bytes: usize) -> usize {
        let geometry = self.geometry(content).reaching_history(history_bytes);
        usize::try_from(geometry.window_bytes).unwrap_or(usize::MAX)
    }

    /// The most positions of the frame's search ring: hash chains of `2^chainLog`
    /// positions at most, a binary tree of `2^(chainLog - 1)`, none for the fast tables
    /// (`match_finder`, `binary_tree`; a test checks the finders' own rings against it).
    fn ring_bound_positions(&self, geometry: &FrameGeometry) -> u64 {
        match self.frame_engine(geometry.parameter_input_bytes) {
            Strategy::Fast | Strategy::DoubleFast => 1,
            Strategy::Searching => {
                let parameters = self.search_parameters(geometry.parameter_input_bytes);
                let ring_log = if parameters.uses_binary_tree() {
                    parameters.chain_log.saturating_sub(1)
                } else {
                    parameters.chain_log
                };
                1_u64 << ring_log
            }
        }
    }
}

/// The first input size of the C library's largest size class ("above 256 KiB",
/// `level_parameters`): from it on, the level's parameters depend on the input's size
/// only through its window.
const LARGEST_SIZE_CLASS_FIRST_BYTES: u64 = 256 * 1024 + 1;
/// The history of a frame compressed without a dictionary.
pub(crate) const NO_HISTORY_BYTES: usize = 0;
/// Windows dropped by one slide of the streaming writer at the fast strategy
/// ([`FrameSettings::slide_step_bytes`]).
pub(crate) const FAST_SLIDE_STEP_WINDOWS: u64 = 4;

/// The short table of the fast finder hashes at least 4 bytes and at most a word.
const SHORTEST_FAST_MATCH_BYTES: usize = 4;
const LONGEST_FAST_MATCH_BYTES: usize = 8;

/// Compresses `input` into one frame.
#[must_use]
pub fn compress(input: &[u8], options: &EncoderOptions) -> Vec<u8> {
    let mut frame = Vec::new();
    Compressor::new(*options).compress_into(input, &mut frame);
    frame
}

/// Compresses `input` into one frame written at the start of `output`, the caller's
/// buffer, and returns the frame's length (the `zstd` crate's
/// `bulk::compress_to_buffer`, libzstd's `ZSTD_compress2(dst, dstCapacity)`); see
/// [`Compressor::compress_to_buffer`].
///
/// # Errors
///
/// [`BufferTooSmall`] when the frame does not fit `output`; nothing is written then.
pub fn compress_to_buffer(
    input: &[u8],
    options: &EncoderOptions,
    output: &mut [u8],
) -> Result<usize, BufferTooSmall> {
    Compressor::new(*options).compress_to_buffer(input, output)
}

/// A frame longer than the caller's buffer (libzstd's `dstSize_tooSmall`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferTooSmall {
    /// The buffer's length.
    pub capacity_bytes: usize,
    /// The frame's length.
    pub frame_bytes: usize,
}

impl fmt::Display for BufferTooSmall {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "a frame of {} bytes does not fit a buffer of {} bytes",
            self.frame_bytes, self.capacity_bytes
        )
    }
}

/// An error value of the standard kind, for callers that box or chain errors (the stable API).
impl core::error::Error for BufferTooSmall {}

/// Copies `frame` to the start of `output` if it fits; nothing is written otherwise.
fn copy_frame_to_buffer(frame: &[u8], output: &mut [u8]) -> Result<usize, BufferTooSmall> {
    let Some(slot) = output.get_mut(..frame.len()) else {
        return Err(BufferTooSmall {
            capacity_bytes: output.len(),
            frame_bytes: frame.len(),
        });
    };
    slot.copy_from_slice(frame);
    Ok(frame.len())
}

/// A compressor kept from one input to the next, as the C library keeps its compression
/// context: the match finder's tables are allocated once and emptied for each frame, and the
/// caller's frame buffer is reused. Every frame is still independent: nothing of one input is
/// visible to the next.
#[derive(Debug)]
pub struct Compressor {
    settings: FrameSettings,
    tables: ContextTables,
    /// The frame [`Compressor::compress_to_buffer`] writes before it is copied to the
    /// caller's buffer, kept from call to call.
    frame_for_buffer: Vec<u8>,
    /// The last dictionary's content, then the last message, kept from call to call.
    history_buffer: HistoryBuffer,
    /// The compressors of the other threads that share a frame, kept from call to call.
    helpers: Vec<Compressor>,
}

/// The tables a compressor keeps: those of the searching strategies, the hash tables of the
/// fast levels, the sequences section's buffers and the block's parse.
#[derive(Debug, Default)]
struct ContextTables {
    strategies: StrategyTables,
    hashes: HashTables,
    search: SearchTables,
    /// None while a frame has them. Apart: they change hands several times for each frame, and moving
    /// their 500 bytes was a tenth of the time of a message of a few words.
    buffers: Option<Box<BlockBuffers>>,
}

/// The match finder of a frame: hash tables for the fast levels, the level's strategy
/// above.
enum Finder<'input> {
    HashTables(FastMatchFinder<'input>),
    /// Those of levels 1 to 7, unless the caller sets their search.
    Tables(TableFinder<'input>),
    /// Boxed: the searching strategies' state is larger than the fast finder's.
    Strategies(Box<StrategyParser<'input>>),
}

/// What a frame's finder is built with: the parameters of its level, for its size.
enum FinderParameters {
    HashTables(FastParameters),
    Tables(TableParameters),
    Strategies {
        parameters: LevelParameters,
        window_bytes: usize,
    },
}

impl FinderParameters {
    fn for_frame(settings: &FrameSettings, geometry: &FrameGeometry) -> FinderParameters {
        let window_bytes = usize::try_from(geometry.window_bytes).unwrap_or(usize::MAX);
        let input_bytes = geometry.parameter_input_bytes;
        if let Some(own_row) = settings.own_two_table_row(input_bytes) {
            let parameters = weighed_table_parameters(settings.level, own_row, window_bytes);
            return FinderParameters::Tables(parameters);
        }
        if let Some(parameters) = settings.table_parameters(window_bytes) {
            return FinderParameters::Tables(parameters);
        }
        match settings.frame_engine(input_bytes) {
            Strategy::Fast | Strategy::DoubleFast => {
                FinderParameters::HashTables(settings.fast_parameters(window_bytes, input_bytes))
            }
            Strategy::Searching => FinderParameters::Strategies {
                parameters: settings.search_parameters(input_bytes),
                window_bytes,
            },
        }
    }

    /// The parameters of a short message after a dictionary, where its level has some and the caller sets
    /// none ([`message_parameters`]).
    fn of_a_message(
        settings: &FrameSettings,
        geometry: &FrameGeometry,
        message_bytes: usize,
    ) -> Option<FinderParameters> {
        if message_bytes > LARGEST_SMALL_WINDOW_BYTES {
            return None;
        }
        let input_bytes = geometry.parameter_input_bytes;
        let level = settings.level;
        let is_the_levels_own = settings.strategy.is_none()
            && settings.search_parameters(input_bytes) == level.preferred_parameters(input_bytes);
        if !is_the_levels_own {
            return None;
        }
        Some(FinderParameters::Strategies {
            parameters: message_parameters(level.value(), input_bytes, message_bytes)?,
            window_bytes: usize::try_from(geometry.window_bytes).ok()?,
        })
    }

    /// Those of a frame that starts with a history. A short message finds most of its matches in
    /// the dictionary, and level 1 finds 1 % more there with its hash tables; level 2 keeps its own.
    fn after_history(settings: &FrameSettings, geometry: &FrameGeometry) -> FinderParameters {
        let window_bytes = usize::try_from(geometry.window_bytes).unwrap_or(usize::MAX);
        let is_short_frame_of_one_table =
            settings.level.value() <= 2 && window_bytes <= MIDDLE_SIZE_CLASS_BYTES;
        let parameters = FinderParameters::for_frame(settings, geometry);
        if is_short_frame_of_one_table && matches!(parameters, FinderParameters::Tables(_)) {
            let input_bytes = geometry.parameter_input_bytes;
            return FinderParameters::HashTables(
                settings.fast_parameters(window_bytes, input_bytes),
            );
        }
        parameters
    }
}

impl<'input> Finder<'input> {
    /// The frame's finder, over the context's tables.
    fn for_frame(
        input: &'input [u8],
        settings: &FrameSettings,
        geometry: &FrameGeometry,
        tables: &mut ContextTables,
    ) -> Finder<'input> {
        match FinderParameters::for_frame(settings, geometry) {
            FinderParameters::HashTables(parameters) => {
                let hashes = core::mem::take(&mut tables.hashes);
                Finder::HashTables(FastMatchFinder::with_tables(input, parameters, hashes))
            }
            FinderParameters::Tables(parameters) => {
                let slots = core::mem::take(&mut tables.search);
                Finder::Tables(TableFinder::with_tables(input, parameters, slots))
            }
            FinderParameters::Strategies {
                parameters,
                window_bytes,
            } => {
                let strategy_tables = core::mem::take(&mut tables.strategies);
                let parser = StrategyParser::new(input, parameters, window_bytes, strategy_tables);
                Finder::Strategies(Box::new(parser))
            }
        }
    }

    /// The finder of a short message beside a dictionary, whose content it follows in its buffer:
    /// that of a small frame at the levels that have one, for the message alone.
    fn beside_dictionary(
        history: &History<'input>,
        settings: &FrameSettings,
        geometry: &FrameGeometry,
        tables: &mut ContextTables,
    ) -> Option<Finder<'input>> {
        let message_bytes = usize::try_from(geometry.window_bytes).ok()?;
        let is_whole_message = geometry.parameter_input_bytes == geometry.window_bytes;
        if message_bytes > LARGEST_SMALL_WINDOW_BYTES || !is_whole_message {
            return None;
        }
        let alone = settings.message_table_parameters(message_bytes)?;
        let parameters = settings.level.beside_dictionary(alone)?;
        let finder = history.attached_finder(parameters, &mut tables.search)?;
        Some(Finder::Tables(finder))
    }

    /// The finder of a frame whose buffer starts with `history`, already indexed, over the
    /// context's tables.
    fn after_history(
        history: &History<'input>,
        settings: &FrameSettings,
        geometry: &FrameGeometry,
        tables: &mut ContextTables,
    ) -> Finder<'input> {
        let message_bytes = history.buffer.len().saturating_sub(history.bytes);
        let parameters = if history.is_empty() {
            // An empty dictionary changes nothing of the frame.
            FinderParameters::for_frame(settings, geometry)
        } else if let Some(of_the_message) =
            FinderParameters::of_a_message(settings, geometry, message_bytes)
        {
            of_the_message
        } else {
            FinderParameters::after_history(settings, geometry)
        };
        match parameters {
            FinderParameters::HashTables(parameters) => {
                let hashes = core::mem::take(&mut tables.hashes);
                Finder::HashTables(history.fast_finder(parameters, hashes))
            }
            FinderParameters::Tables(parameters) => {
                let slots = core::mem::take(&mut tables.search);
                Finder::Tables(history.table_finder(parameters, slots))
            }
            FinderParameters::Strategies {
                parameters,
                window_bytes,
            } => {
                let strategy_tables = core::mem::take(&mut tables.strategies);
                let parser = history.strategy_parser(parameters, window_bytes, strategy_tables);
                Finder::Strategies(Box::new(parser))
            }
        }
    }

    /// Gives the finder's tables back to the context.
    fn return_tables(self, tables: &mut ContextTables) {
        match self {
            Finder::HashTables(finder) => tables.hashes = finder.into_tables(),
            Finder::Tables(finder) => tables.search = finder.suspend().into_tables(),
            Finder::Strategies(parser) => tables.strategies = parser.into_tables(),
        }
    }
}

impl Compressor {
    /// The block buffers kept from frame to frame.
    fn take_block_buffers(&mut self) -> Box<BlockBuffers> {
        self.tables.buffers.take().unwrap_or_default()
    }

    pub(crate) fn take_history_buffer(&mut self) -> HistoryBuffer {
        core::mem::take(&mut self.history_buffer)
    }

    pub(crate) fn keep_history_buffer(&mut self, history_buffer: HistoryBuffer) {
        self.history_buffer = history_buffer.for_next_message();
    }

    /// A compressor writing frames with `options`.
    #[must_use]
    pub fn new(options: EncoderOptions) -> Compressor {
        Compressor::with_settings(FrameSettings::from(options))
    }

    /// A compressor writing frames with `settings` (the advanced parameters).
    pub(crate) fn with_settings(settings: FrameSettings) -> Compressor {
        Compressor {
            settings,
            tables: ContextTables::default(),
            frame_for_buffer: Vec::new(),
            history_buffer: HistoryBuffer::default(),
            helpers: Vec::new(),
        }
    }

    /// Compresses `input` into one frame written to `frame`, which is cleared first and
    /// keeps its capacity.
    pub fn compress_into(&mut self, input: &[u8], frame: &mut Vec<u8>) {
        let settings = self.settings;
        let content_bytes = u64::try_from(input.len()).unwrap_or(u64::MAX);
        let content = ContentKnowledge::Known(content_bytes);
        if let Some(sizes) = settings.job_sizes(content) {
            self.compress_in_jobs(FrameSource::Alone(input), sizes, frame);
            return;
        }
        let geometry = settings.geometry(content);
        frame.clear();
        make_room_for_half(frame, input.len());
        if input.len() > MOST_NUMBERED_BYTES {
            self.compress_in_parts(input, MOST_NUMBERED_BYTES, frame);
            return;
        }
        frame.extend(FRAME_MAGIC_NUMBER.to_le_bytes());
        write_frame_header(frame, &geometry, settings.checksum);
        let finder = Finder::for_frame(input, &settings, &geometry, &mut self.tables);
        let buffers = self.take_block_buffers();
        let frame_blocks = FrameBlocks::for_frame(&settings, &geometry);
        let mut encoder = BlockEncoder::new(input, frame_blocks, finder, buffers);
        encoder.write_blocks(frame);
        self.tables.buffers = Some(encoder.buffers);
        encoder.finder.return_tables(&mut self.tables);
        if settings.checksum == ChecksumOption::Included {
            frame.extend(content_checksum(input).to_le_bytes());
        }
    }

    /// Compresses `input` into one frame written at the start of `output`, the caller's
    /// buffer, and returns the frame's length: the frame of
    /// [`Compressor::compress_into`], byte for byte. A buffer of
    /// [`crate::frame_info::compress_bound`] bytes always holds it; the bytes after the
    /// frame are left as they were. The frame is written in the compressor's own buffer
    /// first, kept from call to call, then copied: a compressed frame is at most a few
    /// bytes per block longer than its input.
    ///
    /// # Errors
    ///
    /// [`BufferTooSmall`] with both lengths when the frame does not fit `output`; nothing
    /// is written to it then.
    pub fn compress_to_buffer(
        &mut self,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<usize, BufferTooSmall> {
        let mut frame = core::mem::take(&mut self.frame_for_buffer);
        self.compress_into(input, &mut frame);
        let copied = copy_frame_to_buffer(&frame, output);
        self.frame_for_buffer = frame;
        copied
    }
}

/// Room in `frame` for half of its content and its headers: most frames take less, and are then never moved as they grow.
/// It is asked for before anything is known of the frame, which may need a thousandth of it: a system that has not that
/// much memory to promise refuses, and the frame then grows as it is written.
fn make_room_for_half(frame: &mut Vec<u8>, content_bytes: usize) {
    const HEADERS_BYTES: usize = 32;
    frame.try_reserve(content_bytes / 2 + HEADERS_BYTES).ok();
}

fn write_frame_header(frame: &mut Vec<u8>, geometry: &FrameGeometry, checksum: ChecksumOption) {
    write_frame_header_naming(frame, geometry, checksum, None);
}

/// Writes the frame header, naming `dictionary_id` when given, on the fewest bytes that
/// hold it (RFC 8878, 3.1.1.1.3: 1, 2 or 4 bytes, little-endian, after the
/// `Window_Descriptor`).
fn write_frame_header_naming(
    frame: &mut Vec<u8>,
    geometry: &FrameGeometry,
    checksum: ChecksumOption,
    dictionary_id: Option<NonZeroU32>,
) {
    let FrameGeometry {
        window_bytes,
        is_single_segment,
        announced_content_bytes,
        ..
    } = *geometry;
    let (size_flag, size_bytes, size_value) = match announced_content_bytes {
        Some(content_size) => content_size_field(content_size, is_single_segment),
        // Flag 0 outside a single segment: no `Frame_Content_Size` field.
        None => (0, 0, 0),
    };
    let mut descriptor = size_flag << 6;
    if is_single_segment {
        descriptor |= SINGLE_SEGMENT_FLAG;
    }
    if checksum == ChecksumOption::Included {
        descriptor |= CHECKSUM_FLAG;
    }
    let (dictionary_id_flag, dictionary_id_bytes) = dictionary_id_field(dictionary_id);
    descriptor |= dictionary_id_flag;
    frame.push(descriptor);
    if !is_single_segment {
        let window_descriptor = WindowDescriptor::smallest_holding(window_bytes)
            .unwrap_or(WindowDescriptor::from_byte(0));
        frame.push(window_descriptor.to_byte());
    }
    if let Some(identifier) = dictionary_id {
        frame.extend(
            identifier
                .get()
                .to_le_bytes()
                .into_iter()
                .take(dictionary_id_bytes),
        );
    }
    frame.extend(size_value.to_le_bytes().into_iter().take(size_bytes));
}

/// The `Dictionary_ID_flag` and field size of an identifier: none, or the fewest bytes
/// that hold it.
fn dictionary_id_field(dictionary_id: Option<NonZeroU32>) -> (u8, usize) {
    let Some(identifier) = dictionary_id else {
        return (0, 0);
    };
    if u8::try_from(identifier.get()).is_ok() {
        return (ONE_BYTE_DICTIONARY_ID_FLAG, 1);
    }
    if u16::try_from(identifier.get()).is_ok() {
        return (TWO_BYTE_DICTIONARY_ID_FLAG, 2);
    }
    (FOUR_BYTE_DICTIONARY_ID_FLAG, 4)
}

/// The `Frame_Content_Size_flag`, field size and stored value: 1 byte
/// only in a single segment, 2 bytes store the size minus 256.
fn content_size_field(content_size: u64, is_single_segment: bool) -> (u8, usize, u64) {
    if is_single_segment && content_size < ONE_BYTE_CONTENT_SIZE_LIMIT {
        return (0, 1, content_size);
    }
    if (ONE_BYTE_CONTENT_SIZE_LIMIT..TWO_BYTE_CONTENT_SIZE_LIMIT).contains(&content_size) {
        return (1, 2, content_size - TWO_BYTE_CONTENT_SIZE_OFFSET);
    }
    if u32::try_from(content_size).is_ok() {
        return (2, 4, content_size);
    }
    (3, 8, content_size)
}

/// The state carried from block to block, as the decoder carries it.
struct EntropyState {
    huffman: Option<Arc<HuffmanEncodeTable>>,
    tables: SequenceTablesState,
    repeat_offsets: [u32; 3],
}

impl EntropyState {
    /// Before a frame's first block: no table yet, the initial repeat offsets.
    fn starting() -> EntropyState {
        EntropyState {
            huffman: None,
            tables: SequenceTablesState::default(),
            repeat_offsets: INITIAL_REPEAT_OFFSETS,
        }
    }

    /// Before the first block of a frame compressed with a dictionary: its tables and
    /// repeat offsets (RFC 8878, 5).
    fn from_dictionary(starting: &StartingEntropy) -> EntropyState {
        EntropyState {
            huffman: starting.huffman.clone(),
            tables: starting.tables.clone(),
            repeat_offsets: starting.repeat_offsets,
        }
    }
}

/// What every block of a frame is written with: the level's choices and the frame's
/// `Block_Maximum_Size`.
#[derive(Debug, Clone, Copy)]
struct FrameBlocks {
    level: CompressionLevel,
    block_maximum_bytes: usize,
    block_splitting: BlockSplitting,
    table_rules: TableRules,
}

impl FrameBlocks {
    fn for_frame(settings: &FrameSettings, geometry: &FrameGeometry) -> FrameBlocks {
        let block_maximum = block_maximum_size_bytes(geometry.window_bytes);
        FrameBlocks {
            level: settings.level,
            block_maximum_bytes: usize::try_from(block_maximum).unwrap_or(usize::MAX),
            block_splitting: settings.frame_block_splitting(geometry.parameter_input_bytes),
            table_rules: TableRules {
                own: settings
                    .level
                    .sequence_tables_by_promise(geometry.parameter_input_bytes),
                known: KnownTables::Weighed,
            },
        }
    }
}

/// What the first block an encoder writes is in its frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FrameOpening {
    /// The frame's first block.
    Here,
    /// A block after those of earlier jobs (`encode::jobs`).
    Earlier,
}

struct BlockEncoder<'input> {
    input: &'input [u8],
    finder: Finder<'input>,
    /// The frame's `Block_Maximum_Size`: the smaller of its window and 128 KiB (RFC
    /// 8878, 3.1.1.2); a window set below 128 KiB makes the blocks smaller.
    block_maximum_bytes: usize,
    block_splitting: BlockSplitting,
    literals_coding: LiteralsCoding,
    table_rules: TableRules,
    state: EntropyState,
    buffers: Box<BlockBuffers>,
    /// Where the frame's first byte is in `input`: after the history a dictionary puts
    /// before it, 0 otherwise.
    frame_start: usize,
    /// The matches of the job's content with bytes far behind, when they are asked for.
    far_matches: FarMatches,
    /// Whether the frame's first block is the one at `frame_start`.
    opening: FrameOpening,
    /// The counts of every block's literals and sequence codes, when a dictionary's
    /// statistics are gathered (`dictionary_search::finalize`).
    statistics: Option<Box<EntropyCounts>>,
}

/// The buffers a block is written with, kept by the compressor from block to block and
/// from frame to frame.
#[derive(Debug, Default)]
struct BlockBuffers {
    literals_workspace: LiteralsWorkspace,
    sequences_workspace: SequencesWorkspace,
    parse: BlockParse,
    /// A block parsed around far matches, part by part.
    whole_parse: BlockParse,
    partition: PartitionWorkspace,
}

impl BlockBuffers {
    /// The parse of a block of `content_bytes`, as one part.
    fn whole_block(&self, content_bytes: usize) -> Range<PartEnd> {
        let block_end = PartEnd {
            sequences: self.parse.sequences.len(),
            literals: self.parse.literals.len(),
            content: content_bytes,
        };
        PartEnd::default()..block_end
    }

    /// The ends of the parts the parsed block costs the least as.
    fn cheapest_parts(&mut self, content_bytes: usize) -> Vec<PartEnd> {
        self.partition.cheapest_parts(&self.parse, content_bytes)
    }
}

/// The parts a parsed block is written as.
#[derive(Debug, Clone, Copy)]
struct ParsedParts<'block> {
    ends: &'block [PartEnd],
    /// The decoder's repeat offsets before the block, those its parse started from.
    offsets_before: [u32; 3],
}

/// The repeat offsets as the parse followed them, and as the decoder will hold them.
#[derive(Debug, Clone, Copy)]
struct OffsetsTwice {
    parsed: [u32; 3],
    decoded: [u32; 3],
}

impl OffsetsTwice {
    /// Follows `sequences` on both sides, writing each offset again where the decoder's
    /// repeat offsets are not the parse's.
    fn follow(&mut self, sequences: &mut [EncodedSequence]) {
        for sequence in sequences {
            let literals_length = sequence.literals_length;
            let are_alike = self.parsed == self.decoded;
            let resolved = resolve_offset(sequence.offset_value, literals_length, &mut self.parsed);
            let Ok(offset) = resolved else {
                // A parse writes only values that resolve (its own debug assertions).
                debug_assert!(false, "{resolved:?}");
                continue;
            };
            if are_alike {
                self.decoded = self.parsed;
                continue;
            }
            sequence.offset_value = offset_value_for(offset, literals_length, &self.decoded);
            let written = resolve_offset(sequence.offset_value, literals_length, &mut self.decoded);
            debug_assert_eq!(written, Ok(offset));
        }
    }
}

impl<'input> BlockEncoder<'input> {
    /// A block encoder carrying `state` from blocks already written (the streaming
    /// writer's next batch).
    fn resume(
        input: &'input [u8],
        frame_blocks: FrameBlocks,
        finder: Finder<'input>,
        carried: CarriedBlocks,
    ) -> BlockEncoder<'input> {
        BlockEncoder {
            input,
            finder,
            block_maximum_bytes: frame_blocks.block_maximum_bytes,
            buffers: carried.buffers,
            block_splitting: frame_blocks.block_splitting,
            literals_coding: frame_blocks.level.literals_coding(),
            table_rules: frame_blocks.table_rules,
            state: carried.state,
            frame_start: 0,
            far_matches: FarMatches::default(),
            opening: FrameOpening::Here,
            statistics: carried.statistics,
        }
    }

    fn new(
        input: &'input [u8],
        frame_blocks: FrameBlocks,
        finder: Finder<'input>,
        buffers: impl Into<Box<BlockBuffers>>,
    ) -> BlockEncoder<'input> {
        let carried = CarriedBlocks {
            state: EntropyState::starting(),
            buffers: buffers.into(),
            statistics: None,
        };
        BlockEncoder::resume(input, frame_blocks, finder, carried)
    }

    fn write_blocks(&mut self, frame: &mut Vec<u8>) {
        if self.input.len() == self.frame_start {
            write_block_header(frame, RAW_BLOCK, 0, BlockPosition::Last);
            return;
        }
        let request = BatchRequest {
            blocks: BlockBatch::ToTheEnd(BlockPosition::Last),
            budget: OutputBudget::Unbounded,
        };
        self.write_blocks_from(self.frame_start, request, frame);
    }

    /// Writes the blocks from `start` that `request` asks for, within its budget; returns
    /// where the next block starts and whether the batch is written. Only the blocks of
    /// `input` the one-shot path would cut are written while more input may come: a block
    /// is cut and parsed with the very bytes, and the bytes after it
    /// ([`BLOCK_LOOKAHEAD_BYTES`]), that the one-shot path sees. A spent budget stops the
    /// batch before a block, never before the first: the next call goes on from there,
    /// and the blocks are the same as in one call.
    fn write_blocks_from(
        &mut self,
        first_start: usize,
        request: BatchRequest,
        frame: &mut Vec<u8>,
    ) -> (usize, BatchProgress) {
        let whole_block_bytes = self.block_maximum_bytes + BLOCK_LOOKAHEAD_BYTES;
        let mut start = first_start;
        while start < self.input.len() {
            let left_bytes = self.input.len() - start;
            if request.blocks == BlockBatch::WhileWholeBlocks && left_bytes < whole_block_bytes {
                break;
            }
            if start > first_start && request.budget.is_spent_by(frame) {
                return (start, BatchProgress::Partial);
            }
            let end = start + self.next_block_size(start);
            let span = self.block_span(start, end, request.blocks);
            self.write_block(frame, span);
            start = end;
        }
        (start, BatchProgress::Complete)
    }

    /// The block from `start` to `end` in a batch: the last of the frame when the batch
    /// ends it there, and allowed to be an RLE block unless it is the frame's first and
    /// others follow (decoders up to 1.4.3 refused that).
    fn block_span(&self, start: usize, end: usize, batch: BlockBatch) -> BlockSpan {
        let position = match batch {
            BlockBatch::ToTheEnd(BlockPosition::Last) if end == self.input.len() => {
                BlockPosition::Last
            }
            BlockBatch::ToTheEnd(_) | BlockBatch::WhileWholeBlocks => BlockPosition::NotLast,
        };
        let is_after_others = start > self.frame_start || self.opening == FrameOpening::Earlier;
        let rle = if is_after_others || position == BlockPosition::Last {
            RleBlocks::Allowed
        } else {
            RleBlocks::Forbidden
        };
        BlockSpan {
            start,
            end,
            position,
            rle,
        }
    }

    /// The size of the block starting at `start`: 128 KiB or what is left, cut earlier
    /// where the content changes when the level splits blocks. Never zero.
    fn next_block_size(&self, start: usize) -> usize {
        let largest_block_bytes = usize::try_from(LARGEST_BLOCK_SIZE_BYTES).unwrap_or(usize::MAX);
        let left_bytes = self.input.len().saturating_sub(start);
        let full_size = left_bytes.min(self.block_maximum_bytes);
        // Only a block of 128 KiB is cut where its content changes: a window set below
        // it gives smaller blocks, never cut.
        let is_full_block = full_size == largest_block_bytes;
        if !is_full_block || self.far_matches.covers(start..start + full_size) {
            return full_size;
        }
        let block = self.input.get(start..start + full_size).unwrap_or_default();
        match self.block_splitting {
            // The first block is kept whole, as the C library splits only once the frame
            // has shown savings (`ZSTD_optimalBlockSize`).
            BlockSplitting::AtBorders if start == self.frame_start => full_size,
            BlockSplitting::AtBorders => border_block_size(block).clamp(1, full_size),
            BlockSplitting::AtContentChanges => {
                let threshold = match self.finder {
                    Finder::HashTables(_) | Finder::Tables(_) => CutThreshold::Sensitive,
                    Finder::Strategies(_) => CutThreshold::Coarse,
                };
                first_block_size_at(block, threshold).clamp(1, full_size)
            }
        }
    }

    fn write_block(&mut self, frame: &mut Vec<u8>, span: BlockSpan) {
        let BlockSpan {
            start,
            end,
            position,
            rle,
        } = span;
        let content = self.input.get(start..end).unwrap_or_default();
        let first_byte = content.first().copied().unwrap_or(0);
        if rle == RleBlocks::Allowed && is_one_byte_run(content) {
            write_block_header(frame, RLE_BLOCK, content.len(), position);
            frame.push(first_byte);
            // The decoder's history now holds the run: later matches may use it.
            if let Finder::Strategies(parser) = &mut self.finder {
                parser.skip_to(end);
            }
            return;
        }
        let saved_offsets = self.state.repeat_offsets;
        self.parse_with_far_matches(start, end);
        if let Some(statistics) = self.statistics.as_deref_mut() {
            statistics.add_block(&self.buffers.parse);
        }
        if self.cannot_beat_raw(content.len()) {
            // Raw blocks leave the decoder's repeat offsets and tables as they were.
            self.state.repeat_offsets = saved_offsets;
            write_block_header(frame, RAW_BLOCK, content.len(), position);
            frame.extend_from_slice(content);
            return;
        }
        let part_ends = match &self.finder {
            Finder::Tables(finder) if finder.has_cheaper_parts() => {
                self.buffers.partition.chunk_size = ChunkSize::Usual;
                self.buffers.cheapest_parts(content.len())
            }
            Finder::HashTables(_) | Finder::Tables(_) => Vec::new(),
            Finder::Strategies(parser) => {
                self.buffers.partition.chunk_size = parser.chunk_size();
                self.buffers.cheapest_parts(content.len())
            }
        };
        if part_ends.len() < 2 {
            let whole = self.buffers.whole_block(content.len());
            let is_compressed = self.write_part(frame, whole, span);
            if !is_compressed {
                self.state.repeat_offsets = saved_offsets;
            }
            return;
        }
        let parts = ParsedParts {
            ends: &part_ends,
            offsets_before: saved_offsets,
        };
        self.write_parts(frame, parts, span);
    }

    /// Writes a parsed block as the blocks of its `parts`. A part written raw
    /// leaves the decoder's repeat offsets where they were before it: the offsets of the
    /// parts after it are written for what the decoder then holds.
    fn write_parts(&mut self, frame: &mut Vec<u8>, parts: ParsedParts<'_>, span: BlockSpan) {
        let mut offsets = OffsetsTwice {
            parsed: parts.offsets_before,
            decoded: parts.offsets_before,
        };
        let mut part_start = PartEnd::default();
        for (index, part_end) in parts.ends.iter().enumerate() {
            let is_last = index + 1 == parts.ends.len();
            let part_span = BlockSpan {
                position: if is_last {
                    span.position
                } else {
                    BlockPosition::NotLast
                },
                ..span
            };
            let decoded_before = offsets.decoded;
            let sequences = &mut self.buffers.parse.sequences;
            let part_sequences = sequences.get_mut(part_start.sequences..part_end.sequences);
            offsets.follow(part_sequences.unwrap_or_default());
            if !self.write_part(frame, part_start..*part_end, part_span) {
                offsets.decoded = decoded_before;
            }
            part_start = *part_end;
        }
        self.state.repeat_offsets = offsets.decoded;
    }

    /// Writes one part of the parsed block of `span` as a compressed block, or raw when
    /// that is no larger; returns whether it is compressed, its tables then kept for the
    /// next block. The caller keeps the repeat offsets.
    fn write_part(&mut self, frame: &mut Vec<u8>, part: Range<PartEnd>, span: BlockSpan) -> bool {
        let content_range = span.start + part.start.content..span.start + part.end.content;
        let content = self.input.get(content_range).unwrap_or_default();
        let header_start = frame.len();
        write_block_header(frame, COMPRESSED_BLOCK, 0, span.position);
        let body_start = frame.len();
        let (literals_choice, tables) = self.write_sections(&part, frame);
        let body_bytes = frame.len() - body_start;
        if body_bytes < content.len() {
            let header = block_header(COMPRESSED_BLOCK, body_bytes, span.position);
            if let Some(slot) = frame.get_mut(header_start..body_start) {
                slot.copy_from_slice(&header);
            }
            if let LiteralsChoice::NewTree(tree) = literals_choice {
                self.state.huffman = Some(tree);
            }
            if let Some(tables) = tables {
                self.state.tables = tables;
            }
            return true;
        }
        // Raw blocks leave the decoder's tables as they were.
        frame.truncate(header_start);
        write_block_header(frame, RAW_BLOCK, content.len(), span.position);
        frame.extend_from_slice(content);
        false
    }

    /// Whether the block's sections can only be at least as large as the block (the fast exit
    /// asked for the negative levels): with raw literals, their section alone and the sequences
    /// section's smallest size, one byte. The sections are then never written; a level that may
    /// code its literals with Huffman always tries.
    fn cannot_beat_raw(&self, content_bytes: usize) -> bool {
        match self.literals_coding {
            LiteralsCoding::Huffman(_) => false,
            LiteralsCoding::RawOnly => {
                let literal_count = self.buffers.parse.literals.len();
                let smallest_body = raw_literals_section_bytes(literal_count)
                    .saturating_add(SMALLEST_SEQUENCES_SECTION_BYTES);
                smallest_body >= content_bytes
            }
        }
    }

    /// Appends the block's literals and sequences sections to `frame`, in place (no buffer per
    /// block, and one copy of raw literals less); returns what the next block can repeat if
    /// this one is kept.
    fn write_sections(
        &mut self,
        part: &Range<PartEnd>,
        frame: &mut Vec<u8>,
    ) -> (LiteralsChoice, Option<SequenceTablesState>) {
        let BlockBuffers {
            literals_workspace,
            sequences_workspace,
            parse,
            ..
        } = &mut *self.buffers;
        let literals = parse.literals.get(part.start.literals..part.end.literals);
        let literals = literals.unwrap_or_default();
        let sequences = parse
            .sequences
            .get(part.start.sequences..part.end.sequences);
        let sequences = sequences.unwrap_or_default();
        let literals_choice = match self.literals_coding {
            LiteralsCoding::Huffman(gain_threshold) => {
                let TableRules { own, known } = self.table_rules;
                let known_tree = self.state.huffman.as_deref();
                let choice_for_few = known_tree
                    .filter(|_| literals.len() <= known.most_literals())
                    .and_then(|tree| append_few_literals(literals, tree, gain_threshold, frame));
                let write_section = if known == KnownTables::WeighedToTheByte {
                    append_literals_in_fewest_streams
                } else if own == CompressedTables::WherePromising {
                    append_literals_where_promising
                } else {
                    append_literals_section
                };
                choice_for_few.unwrap_or_else(|| {
                    write_section(
                        literals,
                        known_tree,
                        gain_threshold,
                        literals_workspace,
                        frame,
                    )
                })
            }
            LiteralsCoding::RawOnly => write_raw_literals_section(literals, frame),
        };
        let tables = write_sequences_section_with(
            self.table_rules,
            sequences,
            &self.state.tables,
            sequences_workspace,
            frame,
        );
        (literals_choice, tables)
    }
}

impl BlockEncoder<'_> {
    /// Cuts a block into sequences with the level's strategy, updating the repeat
    /// offsets as the decoder will.
    fn parse_block(&mut self, start: usize, end: usize) {
        let repeat_offsets = &mut self.state.repeat_offsets;
        let parse = &mut self.buffers.parse;
        match &mut self.finder {
            Finder::HashTables(finder) => {
                finder.parse_block_into(start, end, repeat_offsets, parse);
            }
            Finder::Tables(finder) => {
                finder.parse_block_into(start, end, repeat_offsets, parse);
            }
            Finder::Strategies(parser) => {
                parser.parse_block_into(start, end, repeat_offsets, parse);
            }
        }
    }
}

/// The blocks a call writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockBatch {
    /// The blocks followed by a largest block and [`BLOCK_LOOKAHEAD_BYTES`]: more input
    /// will come, and these blocks are the ones the one-shot path cuts.
    WhileWholeBlocks,
    /// Every byte of the input; the last block ends the frame if the position says so
    /// (a flush writes `NotLast`).
    ToTheEnd(BlockPosition),
}

/// How much frame output a call may leave pending: the one-shot path writes every block of its
/// frame at once; the streaming writer stops a batch once its output reaches a budget, so that
/// the compressed bytes it holds do not grow with the window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputBudget {
    /// Every block the batch asks for.
    Unbounded,
    /// No new block once the frame's pending bytes reach this many.
    Bytes(usize),
}

impl OutputBudget {
    /// Whether `frame` holds the budget's bytes: no block is started past it.
    fn is_spent_by(self, frame: &[u8]) -> bool {
        match self {
            OutputBudget::Unbounded => false,
            OutputBudget::Bytes(budget_bytes) => frame.len() >= budget_bytes,
        }
    }
}

/// What a call writes: which blocks, within which output budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BatchRequest {
    blocks: BlockBatch,
    budget: OutputBudget,
}

/// Whether a batch of the streaming writer wrote every block it asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BatchProgress {
    /// Every block: the batch is done.
    Complete,
    /// The output budget stopped it before a block: the next call goes on.
    Partial,
}

/// The output budget of a call of the streaming writer: one largest block
/// ([`LARGEST_BLOCK_SIZE_BYTES`], RFC 8878, 3.1.1.2). The bytes it holds are at most this
/// budget, one compressed block and a checksum, whatever the window: a batch of four windows at
/// level 1 held up to 2.3 MB, and the first batch of level 19 (two windows of 8 MiB) up to 9.2
/// MB (allocation probe).
pub(crate) const STREAM_OUTPUT_BUDGET_BYTES: usize = 128 * 1024;

/// The bytes after a block's end that cutting and parsing it may read: the 8-byte word
/// at its last position, which the hash chains and the tree read to index it
/// (`match_finder`, `binary_tree`). The streaming writer writes a block only once these
/// bytes are there, so that it sees what the one-shot path sees.
pub(crate) const BLOCK_LOOKAHEAD_BYTES: usize = 8;

/// What a frame's blocks carry from one batch of the streaming writer to the next.
struct CarriedBlocks {
    state: EntropyState,
    buffers: Box<BlockBuffers>,
    /// See [`BlockEncoder::statistics`].
    statistics: Option<Box<EntropyCounts>>,
}

/// Whether `content` is one byte repeated, twice at least. Each byte is then the one before it: the
/// content without its first byte is the content without its last, two slices that are compared many
/// bytes at a time, where a loop over the bytes compares them one by one.
fn is_one_byte_run(content: &[u8]) -> bool {
    let Some((_, after_first)) = content.split_first() else {
        return false;
    };
    let Some((_, before_last)) = content.split_last() else {
        return false;
    };
    !after_first.is_empty() && after_first == before_last
}

/// Whether a block may be written as an RLE block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RleBlocks {
    Allowed,
    Forbidden,
}

/// A block to write: its bytes in the input, its place in the frame, its RLE permission.
#[derive(Debug, Clone, Copy)]
struct BlockSpan {
    start: usize,
    end: usize,
    position: BlockPosition,
    rle: RleBlocks,
}

/// Whether a block ends the frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockPosition {
    NotLast,
    Last,
}

fn write_block_header(
    frame: &mut Vec<u8>,
    block_type: u32,
    block_size: usize,
    position: BlockPosition,
) {
    frame.extend(block_header(block_type, block_size, position));
}

/// The 3 bytes of a block header (RFC 8878, 3.1.1.2).
fn block_header(block_type: u32, block_size: usize, position: BlockPosition) -> [u8; 3] {
    let size_field = u32::try_from(block_size).unwrap_or(0) << 3;
    let last_flag = u32::from(position == BlockPosition::Last);
    let header = size_field | (block_type << 1) | last_flag;
    let [first, second, third, _] = header.to_le_bytes();
    [first, second, third]
}

/// A frame written a batch of blocks at a time (the streaming writer, `crate::stream`). Between
/// batches the writer slides its buffer: it drops the bytes that left the window, and the
/// finder's tables are slid by the same amount ([`Self::slide`]), so that every block is cut
/// and parsed as by the one-shot path on the whole input.
pub(crate) struct FrameWriter {
    settings: FrameSettings,
    frame_blocks: FrameBlocks,
    finder: SuspendedFinder,
    carried: CarriedBlocks,
    ring_positions: usize,
    /// Where the frame's first byte is in the writer's buffer, or was before slides dropped it:
    /// after a dictionary's content, 0 otherwise.
    frame_start: usize,
}

/// A finder set aside between batches, its tables kept.
enum SuspendedFinder {
    HashTables {
        parameters: FastParameters,
        tables: HashTables,
    },
    Tables(TableSearchState),
    Strategies(Box<SuspendedParser>),
}

impl fmt::Debug for FrameWriter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("FrameWriter")
            .field("settings", &self.settings)
            .field("ring_positions", &self.ring_positions)
            .finish_non_exhaustive()
    }
}

/// The blocks a batch of the streaming writer writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StreamBatch {
    /// The blocks the one-shot path would cut, more input to come.
    WholeBlocks,
    /// Every byte given; the frame goes on (`ZSTD_e_flush`).
    Flush,
    /// Every byte given; the last block ends the frame (`ZSTD_e_end`).
    End,
}

/// What a call of the writer writes.
struct BlocksToWrite {
    batch: StreamBatch,
    budget: OutputBudget,
    /// What the first of them is in the frame, if it is the first of the writer.
    opening: FrameOpening,
    /// The matches of their content with bytes far behind.
    far_matches: FarMatches,
}

impl BlocksToWrite {
    /// Those of a frame that is not cut into jobs.
    fn of_batch(batch: StreamBatch, budget: OutputBudget) -> BlocksToWrite {
        BlocksToWrite {
            batch,
            budget,
            opening: FrameOpening::Here,
            far_matches: FarMatches::default(),
        }
    }
}

impl Compressor {
    /// The settings frames are written with.
    pub(crate) fn settings(&self) -> &FrameSettings {
        &self.settings
    }

    /// Starts a frame whose blocks come in batches: writes its magic number and header
    /// to `frame`, and builds the finder over the writer's first `buffer`, whose first
    /// byte is the frame's first. The compressor lends its tables until
    /// [`Compressor::end_frame`].
    pub(crate) fn start_frame(
        &mut self,
        buffer: &[u8],
        content: ContentKnowledge,
        frame: &mut Vec<u8>,
    ) -> FrameWriter {
        let settings = self.settings;
        let geometry = settings.geometry(content);
        frame.extend(FRAME_MAGIC_NUMBER.to_le_bytes());
        write_frame_header(frame, &geometry, settings.checksum);
        let finder = Finder::for_frame(buffer, &settings, &geometry, &mut self.tables);
        let ring_positions = finder.ring_positions();
        FrameWriter {
            settings,
            frame_blocks: FrameBlocks::for_frame(&settings, &geometry),
            finder: finder.suspend(),
            carried: CarriedBlocks {
                state: EntropyState::starting(),
                buffers: self.take_block_buffers(),
                statistics: None,
            },
            ring_positions,
            frame_start: 0,
        }
    }

    /// Starts a frame as [`Compressor::start_frame`] does, its content after the history of
    /// `history_frame` in the writer's first buffer: the frame that
    /// [`Compressor::compress_after_history`] writes in one call.
    pub(crate) fn start_frame_after_history(
        &mut self,
        history_frame: &HistoryFrame<'_>,
        content: ContentKnowledge,
        frame: &mut Vec<u8>,
    ) -> FrameWriter {
        let (frame_blocks, finder, carried) =
            self.begin_after_history(history_frame, content, frame);
        let ring_positions = finder.ring_positions();
        FrameWriter {
            settings: self.settings,
            frame_blocks,
            finder: finder.suspend(),
            carried,
            ring_positions,
            frame_start: history_frame.history_bytes,
        }
    }

    /// Takes the tables back from a frame written in batches.
    pub(crate) fn end_frame(&mut self, writer: FrameWriter) {
        let FrameWriter {
            finder, carried, ..
        } = writer;
        match finder {
            SuspendedFinder::HashTables { tables, .. } => self.tables.hashes = tables,
            SuspendedFinder::Tables(state) => self.tables.search = state.into_tables(),
            SuspendedFinder::Strategies(suspended) => {
                let parser = StrategyParser::resume(&[], *suspended);
                self.tables.strategies = parser.into_tables();
            }
        }
        self.tables.buffers = Some(carried.buffers);
    }
}

impl<'input> Finder<'input> {
    /// The positions a slide must be a multiple of: the ring of the level's search
    /// structure; any number for the fast finder's hash tables.
    fn ring_positions(&self) -> usize {
        match self {
            Finder::HashTables(_) | Finder::Tables(_) => 1,
            Finder::Strategies(parser) => parser.ring_positions(),
        }
    }

    /// Sets the finder aside, its tables kept.
    fn suspend(self) -> SuspendedFinder {
        match self {
            Finder::HashTables(finder) => {
                let parameters = *finder.parameters();
                SuspendedFinder::HashTables {
                    parameters,
                    tables: finder.into_tables(),
                }
            }
            Finder::Tables(finder) => SuspendedFinder::Tables(finder.suspend()),
            Finder::Strategies(parser) => SuspendedFinder::Strategies(Box::new(parser.suspend())),
        }
    }

    /// A suspended finder over the writer's current buffer.
    fn resume(input: &'input [u8], suspended: SuspendedFinder) -> Finder<'input> {
        match suspended {
            SuspendedFinder::HashTables { parameters, tables } => {
                Finder::HashTables(FastMatchFinder::resume(input, parameters, tables))
            }
            SuspendedFinder::Tables(state) => Finder::Tables(TableFinder::resume(input, state)),
            SuspendedFinder::Strategies(parser) => {
                Finder::Strategies(Box::new(StrategyParser::resume(input, *parser)))
            }
        }
    }
}

impl FrameWriter {
    /// How many bytes a slide may drop: those that the block at `next_block_start` cannot reach
    /// back to in a window of `window_bytes`, in a multiple of the finder's ring.
    pub(crate) fn removable_bytes(&self, next_block_start: usize, window_bytes: usize) -> usize {
        let before_window = next_block_start.saturating_sub(window_bytes);
        before_window - before_window % self.ring_positions.max(1)
    }

    /// The frame's `Block_Maximum_Size`.
    fn block_maximum_bytes(&self) -> usize {
        self.frame_blocks.block_maximum_bytes
    }

    /// Writes the blocks of `buffer` from `next_block_start` that `batch` asks for,
    /// until the frame's pending bytes reach the output budget
    /// ([`STREAM_OUTPUT_BUDGET_BYTES`]); returns the writer, where the next block starts,
    /// and whether the batch is written (a partial batch goes on at the next call, from
    /// the same buffer).
    pub(crate) fn write_blocks(
        self,
        buffer: &[u8],
        next_block_start: usize,
        batch: StreamBatch,
        frame: &mut Vec<u8>,
    ) -> (FrameWriter, usize, BatchProgress) {
        let budget = OutputBudget::Bytes(STREAM_OUTPUT_BUDGET_BYTES);
        let blocks = BlocksToWrite::of_batch(batch, budget);
        self.write_these_blocks(blocks, buffer, next_block_start, frame)
    }

    /// [`Self::write_blocks`], as `to_write` says.
    fn write_these_blocks(
        self,
        to_write: BlocksToWrite,
        buffer: &[u8],
        next_block_start: usize,
        frame: &mut Vec<u8>,
    ) -> (FrameWriter, usize, BatchProgress) {
        let BlocksToWrite {
            batch,
            budget,
            opening,
            far_matches,
        } = to_write;
        let FrameWriter {
            settings,
            frame_blocks,
            finder: suspended,
            carried,
            ring_positions,
            frame_start,
        } = self;
        let block_batch = match batch {
            StreamBatch::WholeBlocks => BlockBatch::WhileWholeBlocks,
            StreamBatch::Flush => BlockBatch::ToTheEnd(BlockPosition::NotLast),
            StreamBatch::End => BlockBatch::ToTheEnd(BlockPosition::Last),
        };
        if batch == StreamBatch::End && next_block_start == buffer.len() {
            // Nothing left after a flush: an empty raw block ends the frame.
            write_block_header(frame, RAW_BLOCK, 0, BlockPosition::Last);
        }
        let resumed = Finder::resume(buffer, suspended);
        let mut encoder = BlockEncoder::resume(buffer, frame_blocks, resumed, carried);
        encoder.frame_start = frame_start;
        encoder.opening = opening;
        encoder.far_matches = far_matches;
        let request = BatchRequest {
            blocks: block_batch,
            budget,
        };
        let (next_start, progress) = encoder.write_blocks_from(next_block_start, request, frame);
        let BlockEncoder {
            finder,
            state,
            buffers,
            statistics,
            ..
        } = encoder;
        let writer = FrameWriter {
            settings,
            frame_blocks,
            finder: finder.suspend(),
            carried: CarriedBlocks {
                state,
                buffers,
                statistics,
            },
            ring_positions,
            frame_start,
        };
        (writer, next_start, progress)
    }

    /// Slides the finder's tables by `removed_bytes`: the writer is about to drop the
    /// first `removed_bytes` bytes of `buffer`. On a refusal nothing is changed.
    pub(crate) fn slide(
        self,
        buffer: &[u8],
        removed_bytes: usize,
    ) -> (FrameWriter, Result<(), SlideError>) {
        let FrameWriter {
            settings,
            frame_blocks,
            finder,
            carried,
            ring_positions,
            frame_start,
        } = self;
        let mut resumed = Finder::resume(buffer, finder);
        let slid = match &mut resumed {
            Finder::HashTables(fast) => fast.slide(removed_bytes),
            Finder::Tables(double_fast) => double_fast.slide(removed_bytes),
            Finder::Strategies(parser) => parser.slide(removed_bytes),
        };
        let kept_frame_start = match slid {
            Ok(()) => frame_start.saturating_sub(removed_bytes),
            Err(_) => frame_start,
        };
        let writer = FrameWriter {
            settings,
            frame_blocks,
            finder: resumed.suspend(),
            carried,
            ring_positions,
            frame_start: kept_frame_start,
        };
        (writer, slid)
    }
}

/// A frame whose content follows history in the finder's buffer: a dictionary's
/// content, the role of the C library's `ZSTD_compress_usingCDict` (`dictionary_encode`).
#[derive(Clone, Copy)]
pub(crate) struct HistoryFrame<'frame> {
    /// The history, then the frame's content.
    pub(crate) buffer: &'frame [u8],
    /// How many bytes at the start of `buffer` are history.
    pub(crate) history_bytes: usize,
    /// The tables and repeat offsets the first block starts from.
    pub(crate) starting: &'frame StartingEntropy,
    /// The `Dictionary_ID` the header names, if any.
    pub(crate) dictionary_id: Option<NonZeroU32>,
    /// What earlier frames indexed of the history.
    pub(crate) kept_indexes: &'frame KeptIndexes,
}

impl Compressor {
    /// Compresses the content of `history_frame` into one frame written to `frame`: its
    /// header names the dictionary, the finder starts with the history indexed, and the
    /// first block with the given tables and repeat offsets. With `statistics`, every
    /// block's literals and sequence codes are added to them, and they are given back.
    pub(crate) fn compress_after_history(
        &mut self,
        history_frame: &HistoryFrame<'_>,
        frame: &mut Vec<u8>,
        statistics: Option<Box<EntropyCounts>>,
    ) -> Option<Box<EntropyCounts>> {
        let HistoryFrame {
            buffer,
            history_bytes,
            ..
        } = *history_frame;
        let content = buffer.get(history_bytes..).unwrap_or_default();
        let content_bytes = u64::try_from(content.len()).unwrap_or(u64::MAX);
        let known_content = ContentKnowledge::Known(content_bytes);
        if statistics.is_none()
            && let Some(sizes) = self.settings.job_sizes(known_content)
        {
            self.compress_in_jobs(FrameSource::AfterHistory(*history_frame), sizes, frame);
            return None;
        }
        frame.clear();
        make_room_for_half(frame, content.len());
        if buffer.len() > MOST_NUMBERED_BYTES {
            return self.compress_after_history_in_parts(
                history_frame,
                MOST_NUMBERED_BYTES,
                frame,
                statistics,
            );
        }
        let (frame_blocks, finder, carried) =
            self.begin_after_history(history_frame, known_content, frame);
        let mut encoder = BlockEncoder::resume(buffer, frame_blocks, finder, carried);
        encoder.frame_start = history_bytes;
        encoder.statistics = statistics;
        encoder.write_blocks(frame);
        self.tables.buffers = Some(encoder.buffers);
        encoder.finder.return_tables(&mut self.tables);
        if self.settings.checksum == ChecksumOption::Included {
            frame.extend(content_checksum(content).to_le_bytes());
        }
        encoder.statistics
    }

    /// Writes the magic number and the header of a frame after history, and gives what its blocks
    /// are written with: the finder has the history indexed, and the first block starts from the
    /// given tables and repeat offsets.
    fn begin_after_history<'frame>(
        &mut self,
        history_frame: &HistoryFrame<'frame>,
        content: ContentKnowledge,
        frame: &mut Vec<u8>,
    ) -> (FrameBlocks, Finder<'frame>, CarriedBlocks) {
        let HistoryFrame {
            buffer,
            history_bytes,
            starting,
            dictionary_id,
            kept_indexes,
        } = *history_frame;
        let settings = self.settings;
        let geometry = settings.geometry(content);
        frame.extend(FRAME_MAGIC_NUMBER.to_le_bytes());
        write_frame_header_naming(frame, &geometry, settings.checksum, dictionary_id);
        let finder_geometry = geometry.reaching_history(history_bytes);
        let history = History {
            buffer,
            bytes: history_bytes,
            kept: kept_indexes,
        };
        let mut finder =
            Finder::beside_dictionary(&history, &settings, &geometry, &mut self.tables)
                .unwrap_or_else(|| {
                    Finder::after_history(&history, &settings, &finder_geometry, &mut self.tables)
                });
        if let Finder::Strategies(parser) = &mut finder {
            parser.price_first_block_by(starting.statistics.as_ref());
        }
        let carried = CarriedBlocks {
            state: EntropyState::from_dictionary(starting),
            buffers: self.take_block_buffers(),
            statistics: None,
        };
        let mut frame_blocks = FrameBlocks::for_frame(&settings, &geometry);
        if history_bytes > 0 {
            frame_blocks.table_rules.known = settings.level.tables_of_a_dictionary();
        }
        (frame_blocks, finder, carried)
    }
}

#[cfg(test)]
mod room_tests {
    use super::{Vec, make_room_for_half};

    #[test]
    fn passing_there_is_room_for_half_of_the_content() {
        let mut frame = Vec::new();
        make_room_for_half(&mut frame, 1_000);
        assert!(frame.capacity() >= 500);
    }

    /// No system has it: asked for as something that must be there, it ends the program.
    #[test]
    fn breaking_room_that_the_system_refuses_leaves_a_frame_that_grows() {
        let mut frame = Vec::new();
        make_room_for_half(&mut frame, usize::MAX);
        assert_eq!(frame.capacity(), 0);
        frame.extend([1, 2, 3]);
        assert_eq!(frame, [1, 2, 3]);
    }
}

/// The fast parameters of a level for a full window, for the tests of the finders.
#[cfg(test)]
pub(crate) fn tests_support_fast_parameters(level: u8) -> FastParameters {
    let level = CompressionLevel(i32::from(level));
    let window_bytes = 1_usize << level.window_log();
    level.fast_parameters(window_bytes)
}

/// Which frames are searched in tables of four bytes a position, and in which.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod table_choice_tests {
    use super::LARGEST_MESSAGE_GUESSED_BYTES;
    use super::{
        ChecksumOption, CompressedTables, CompressionLevel, ContentKnowledge, EncoderOptions,
        FinderParameters, FrameSettings, KnownTables, LARGEST_LEVEL, LARGEST_SHORT_LOG,
        LARGEST_SMALL_WINDOW_BYTES, LevelParameters, LooksOn, MIDDLE_SIZE_CLASS_BYTES,
        SHORT_FRAME_BYTES, SMALL_SIZE_CLASS_BYTES, SMALLEST_LEVEL, SearchStrategy, ShortTable,
        ShortTableChoice, SupplyTables, TableParameters,
    };

    const LARGE_WINDOW_BYTES: usize = 1 << 19;

    fn settings(level: i32) -> FrameSettings {
        FrameSettings::from(EncoderOptions {
            level: CompressionLevel::new(level).unwrap(),
            checksum: ChecksumOption::Omitted,
        })
    }

    fn chosen(level: i32, window_bytes: usize) -> Option<TableParameters> {
        settings(level).table_parameters(window_bytes)
    }

    #[test]
    fn passing_levels_one_three_and_four_have_their_tables() {
        let one = chosen(1, LARGE_WINDOW_BYTES).unwrap();
        assert_eq!(one.long_log, None);
        let three = chosen(3, LARGE_WINDOW_BYTES).unwrap();
        assert_eq!(three.long_log, Some(17));
        assert_eq!(three.looks_on, LooksOn::FromShortMatches);
        for parameters in [one, three] {
            let choice = parameters.short_table;
            assert!(matches!(choice, ShortTableChoice::BySupply { .. }));
        }
        let four = chosen(4, LARGE_WINDOW_BYTES).unwrap();
        let block_by_block = ShortTableChoice::BySupply {
            tables: &SupplyTables::BESIDE_A_LARGER_LONG_TABLE,
            largest_log: 19,
        };
        assert_eq!(four.short_table, block_by_block);
        assert_eq!(four.looks_on, LooksOn::FromEveryMatch);
    }

    #[test]
    fn breaking_a_shortest_match_set_at_a_negative_level_leaves_its_own_table() {
        let mut given = settings(-3);
        given.min_match = Some(5);
        assert_eq!(given.table_parameters(LARGE_WINDOW_BYTES), None);
        assert!(chosen(-3, LARGE_WINDOW_BYTES).is_some());
    }

    /// A caller that sets what a level searches with asks for the C library's search.
    #[test]
    fn breaking_a_search_the_caller_sets_is_not_the_levels() {
        let given = [
            FrameSettings {
                hash_log: Some(14),
                ..settings(1)
            },
            FrameSettings {
                min_match: Some(7),
                ..settings(1)
            },
            FrameSettings {
                target_length: Some(2),
                ..settings(1)
            },
            FrameSettings {
                strategy: Some(SearchStrategy::DoubleFast),
                ..settings(1)
            },
            FrameSettings {
                hash_log: Some(17),
                ..settings(3)
            },
            FrameSettings {
                chain_log: Some(16),
                ..settings(3)
            },
            FrameSettings {
                strategy: Some(SearchStrategy::Fast),
                ..settings(3)
            },
        ];
        for settings in given {
            let choice = settings.table_parameters(LARGE_WINDOW_BYTES);
            assert_eq!(choice, None, "{settings:?}");
        }
    }

    /// What a level's strategy does not use, or has already, changes nothing.
    #[test]
    fn neutral_what_the_strategy_does_not_use_changes_nothing() {
        let given = [
            FrameSettings {
                target_length: Some(1),
                ..settings(1)
            },
            FrameSettings {
                chain_log: Some(12),
                ..settings(1)
            },
            FrameSettings {
                strategy: Some(SearchStrategy::Fast),
                ..settings(1)
            },
            FrameSettings {
                target_length: Some(8),
                ..settings(3)
            },
            FrameSettings {
                strategy: Some(SearchStrategy::DoubleFast),
                ..settings(3)
            },
        ];
        for settings in given {
            let of_the_level = chosen(settings.level.value(), LARGE_WINDOW_BYTES);
            assert!(of_the_level.is_some());
            let choice = settings.table_parameters(LARGE_WINDOW_BYTES);
            assert_eq!(choice, of_the_level, "{settings:?}");
        }
    }

    /// The negative levels have the table of level 1, search it further and further apart, and never
    /// look on from a match. The first three choose their key block by block.
    #[test]
    fn passing_the_negative_levels_search_one_table_further_apart() {
        for (level, left_out_positions) in
            [(-1, 0), (-2, 1), (-3, 3), (-5, 6), (-7, 9), (-100, 148)]
        {
            let parameters = chosen(level, LARGE_WINDOW_BYTES).unwrap();
            assert_eq!(parameters.long_log, None, "level {level}");
            let expected = LooksOn::Nowhere { left_out_positions };
            assert_eq!(parameters.looks_on, expected, "level {level}");
            let is_chosen = matches!(parameters.short_table, ShortTableChoice::BySupply { .. });
            assert_eq!(is_chosen, level >= -3, "level {level}");
        }
        let lowest = chosen(SMALLEST_LEVEL, LARGE_WINDOW_BYTES).unwrap();
        let every_slot = ShortTable {
            log: 14,
            key_bytes: 7,
        };
        assert_eq!(lowest.short_table, ShortTableChoice::Fixed(every_slot));
    }

    /// The smaller a frame, the shorter its key, as at level 1; below level -2 it has one byte more,
    /// and one position less is left out.
    #[test]
    fn derived_small_frames_of_the_negative_levels_have_shorter_keys() {
        for (level, window_bytes, key_bytes, is_kept_filled, left_out_positions) in [
            (-2, 16_384, 5, true, 1),
            (-3, 16_384, 6, true, 1),
            (-2, LARGEST_SMALL_WINDOW_BYTES, 6, true, 1),
            (-5, LARGEST_SMALL_WINDOW_BYTES, 7, true, 3),
            (-2, LARGEST_SMALL_WINDOW_BYTES + 1, 6, false, 1),
            (-2, MIDDLE_SIZE_CLASS_BYTES, 6, false, 1),
            (-6, MIDDLE_SIZE_CLASS_BYTES, 7, false, 4),
        ] {
            let parameters = chosen(level, window_bytes).unwrap();
            let expected = LooksOn::Nowhere { left_out_positions };
            assert_eq!(parameters.looks_on, expected, "level {level}");
            let choice = parameters.short_table;
            let (ShortTableChoice::OfSmallFrame(table) | ShortTableChoice::Fixed(table)) = choice
            else {
                unreachable!("a table is chosen by supply in large frames only");
            };
            assert_eq!(table.key_bytes, key_bytes, "{window_bytes} bytes");
            let is_small = matches!(choice, ShortTableChoice::OfSmallFrame(_));
            assert_eq!(is_small, is_kept_filled, "{window_bytes} bytes");
        }
    }

    /// Level -7 has one key for all its frames, and leaves out one position more as they grow.
    #[test]
    fn passing_the_fastest_level_searches_its_frames_further_apart_as_they_grow() {
        for (window_bytes, left_out_positions) in [
            (4_096, 5),
            (SMALL_SIZE_CLASS_BYTES, 5),
            (SMALL_SIZE_CLASS_BYTES + 1, 6),
            (SHORT_FRAME_BYTES, 6),
            (SHORT_FRAME_BYTES + 1, 7),
            (MIDDLE_SIZE_CLASS_BYTES, 7),
            (MIDDLE_SIZE_CLASS_BYTES + 1, 9),
        ] {
            let parameters = chosen(-7, window_bytes).unwrap();
            let expected = LooksOn::Nowhere { left_out_positions };
            assert_eq!(parameters.looks_on, expected, "{window_bytes} bytes");
            let (ShortTableChoice::OfSmallFrame(table) | ShortTableChoice::Fixed(table)) =
                parameters.short_table
            else {
                unreachable!("level -7 has one table");
            };
            assert_eq!(table.key_bytes, 7, "{window_bytes} bytes");
        }
    }

    /// A stream does not tell its size: its frames are not taken for small ones.
    #[test]
    fn neutral_only_small_frames_of_the_fastest_levels_go_without_tables_of_their_own() {
        let largest = u64::try_from(LARGEST_SMALL_WINDOW_BYTES).unwrap();
        for (level, input_bytes, expected) in [
            (-7, 0, CompressedTables::Forbidden),
            (-7, largest, CompressedTables::Forbidden),
            (SMALLEST_LEVEL, largest, CompressedTables::Forbidden),
            (-7, largest + 1, CompressedTables::Allowed),
            (-7, u64::MAX, CompressedTables::Allowed),
            (-6, 1_000, CompressedTables::Allowed),
            (1, 1_000, CompressedTables::Allowed),
        ] {
            let level = CompressionLevel::new(level).unwrap();
            let found = level.sequence_tables(input_bytes);
            assert_eq!(found, expected, "{level:?}, {input_bytes} bytes");
        }
    }

    /// Up to level 6 a guess tells what a table is worth in a message; in a larger frame and above that
    /// level every table is priced. The rule of the fastest levels stays.
    #[test]
    fn derived_the_fast_levels_alone_guess_what_a_table_is_worth_in_messages() {
        let largest = LARGEST_MESSAGE_GUESSED_BYTES;
        for (level, input_bytes, expected) in [
            (-7, 1_000, CompressedTables::Forbidden),
            (-7, largest + 1, CompressedTables::Forbidden),
            (-1, 1_000, CompressedTables::WherePromising),
            (3, 0, CompressedTables::WherePromising),
            (6, largest, CompressedTables::WherePromising),
            (6, largest + 1, CompressedTables::Allowed),
            (3, u64::MAX, CompressedTables::Allowed),
            (7, 1_000, CompressedTables::Allowed),
            (LARGEST_LEVEL, 1_000, CompressedTables::Allowed),
        ] {
            let level = CompressionLevel::new(level).unwrap();
            let found = level.sequence_tables_by_promise(input_bytes);
            assert_eq!(found, expected, "{level:?}, {input_bytes} bytes");
        }
    }

    /// What a message beside a dictionary is searched with: the slots and the key of the dictionary's
    /// short table, and whether there is a long one.
    fn beside_a_dictionary(level: i32, message_bytes: usize) -> Option<(u32, u32, bool)> {
        let settings = settings(level);
        let alone = settings.message_table_parameters(message_bytes)?;
        let parameters = settings.level.beside_dictionary(alone)?;
        let ShortTableChoice::OfSmallFrame(ShortTable { log, key_bytes }) = parameters.short_table
        else {
            return None;
        };
        Some((log, key_bytes, parameters.long_log.is_some()))
    }

    #[test]
    fn passing_short_messages_are_searched_beside_a_dictionary() {
        for message_bytes in [1, 300, 16_384, LARGEST_SMALL_WINDOW_BYTES] {
            for (level, expected) in [
                (-100, (14, 7, false)),
                (-7, (14, 7, false)),
                (-6, (15, 7, false)),
                (-1, (15, 7, false)),
                (1, (14, 7, false)),
                (2, (15, 7, false)),
                (3, (17, 5, true)),
                (4, (17, 5, true)),
                (5, (17, 5, true)),
            ] {
                let found = beside_a_dictionary(level, message_bytes);
                assert_eq!(
                    found,
                    Some(expected),
                    "level {level}, {message_bytes} bytes"
                );
            }
        }
    }

    /// Nor is a search the caller has set: it is the one asked for.
    #[test]
    fn breaking_a_long_message_is_not_searched_beside_a_dictionary() {
        for level in 1..=5 {
            let past_the_small = LARGEST_SMALL_WINDOW_BYTES + 1;
            assert_eq!(beside_a_dictionary(level, past_the_small), None);
            let set_by_the_caller = FrameSettings {
                hash_log: Some(12),
                ..settings(level)
            };
            let parameters = set_by_the_caller.message_table_parameters(300);
            assert_eq!(parameters, None, "level {level}");
        }
        for level in 6..=LARGEST_LEVEL {
            let set_by_the_caller = FrameSettings {
                search_log: Some(2),
                ..settings(level)
            };
            let geometry = set_by_the_caller.geometry(ContentKnowledge::Known(100_000));
            let rows = FinderParameters::of_a_message(&set_by_the_caller, &geometry, 300);
            assert!(rows.is_none(), "level {level}");
        }
    }

    /// The parameters a message of `message_bytes` has after a dictionary, if it has some of its own.
    fn parameters_after_a_dictionary(level: i32, message_bytes: usize) -> Option<LevelParameters> {
        let settings = settings(level);
        let geometry = settings.geometry(ContentKnowledge::Known(100_000));
        match FinderParameters::of_a_message(&settings, &geometry, message_bytes)? {
            FinderParameters::Strategies { parameters, .. } => Some(parameters),
            FinderParameters::HashTables(_) | FinderParameters::Tables(_) => None,
        }
    }

    /// The levels below 6 have tables, and a longer message the search of any input.
    #[test]
    fn neutral_only_short_messages_have_parameters_of_their_own() {
        for level in -7..=22 {
            let short = parameters_after_a_dictionary(level, 300);
            assert_eq!(short.is_some(), level >= 6, "level {level}");
            let past_the_small = LARGEST_SMALL_WINDOW_BYTES + 1;
            assert_eq!(parameters_after_a_dictionary(level, past_the_small), None);
        }
    }

    /// Level 2 has the slots and the key of level 1 in frames of 32 to 128 KiB, and only there.
    #[test]
    fn passing_level_two_has_a_table_in_cache_in_middle_frames() {
        for (window_bytes, is_in_cache) in [
            (LARGEST_SMALL_WINDOW_BYTES, false),
            (LARGEST_SMALL_WINDOW_BYTES + 1, true),
            (128 * 1024, true),
            (128 * 1024 + 1, false),
            (LARGE_WINDOW_BYTES, false),
        ] {
            let choice = chosen(2, window_bytes).unwrap();
            let in_cache = ShortTableChoice::InCache { key_bytes: 6 };
            assert_eq!(
                choice.short_table == in_cache,
                is_in_cache,
                "{window_bytes} bytes"
            );
            if is_in_cache {
                assert_eq!(choice.long_log, None);
            }
        }
    }

    /// The other levels keep the searches they had.
    #[test]
    fn inverse_the_other_levels_have_none() {
        for level in [5, 6, 9, 19] {
            assert_eq!(chosen(level, LARGE_WINDOW_BYTES), None, "level {level}");
        }
    }

    /// The key of levels 1 and 2 grows with the frame, as the C library's; the slots of level 1
    /// stay in the first cache.
    #[test]
    fn derived_the_key_of_the_fastest_levels_follows_the_size_of_the_frame() {
        for (window_bytes, log, key_bytes, is_small) in [
            (4_096, 11, 5, true),
            (SMALL_SIZE_CLASS_BYTES, 13, 5, true),
            (SMALL_SIZE_CLASS_BYTES + 1, 14, 6, true),
            (LARGEST_SMALL_WINDOW_BYTES, 14, 6, true),
            (LARGEST_SMALL_WINDOW_BYTES + 1, 14, 6, false),
            (MIDDLE_SIZE_CLASS_BYTES, 14, 6, false),
        ] {
            let choice = chosen(1, window_bytes).unwrap();
            assert_eq!(choice.long_log, None);
            let short_table = ShortTable { log, key_bytes };
            let expected = if is_small {
                ShortTableChoice::OfSmallFrame(short_table)
            } else {
                ShortTableChoice::Fixed(short_table)
            };
            assert_eq!(choice.short_table, expected, "{window_bytes} bytes");
        }
        for (window_bytes, log, long_log, key_bytes, is_small) in [
            (SMALL_SIZE_CLASS_BYTES, 13, None, 4, true),
            (SMALL_SIZE_CLASS_BYTES + 1, 14, None, 5, true),
            (MIDDLE_SIZE_CLASS_BYTES, 14, Some(14), 5, false),
        ] {
            let choice = chosen(2, window_bytes).unwrap();
            assert_eq!(choice.long_log, long_log);
            let short_table = ShortTable { log, key_bytes };
            let expected = if is_small {
                ShortTableChoice::OfSmallFrame(short_table)
            } else {
                ShortTableChoice::Fixed(short_table)
            };
            assert_eq!(
                choice.short_table, expected,
                "level 2, {window_bytes} bytes"
            );
        }
        let larger = chosen(2, LARGE_WINDOW_BYTES).unwrap().short_table;
        let expected = ShortTableChoice::BySupply {
            tables: &SupplyTables::ALONE_AND_LARGER,
            largest_log: LARGEST_SHORT_LOG,
        };
        assert_eq!(larger, expected);
        let past_the_class = chosen(1, MIDDLE_SIZE_CLASS_BYTES + 1).unwrap();
        assert!(matches!(
            past_the_class.short_table,
            ShortTableChoice::BySupply { .. }
        ));
    }

    /// After a dictionary, the short frames of levels 1 and 2 are searched in their hash tables, and
    /// the others as they are without one.
    #[test]
    fn neutral_a_dictionary_leaves_short_frames_of_one_table_their_hash_tables() {
        let middle_bytes = MIDDLE_SIZE_CLASS_BYTES as u64;
        for (level, input_bytes, has_hash_tables) in [
            (1, 1_000, true),
            (1, middle_bytes, true),
            (1, middle_bytes + 1, false),
            (3, 1_000, false),
            (2, 1_000, true),
            (2, middle_bytes + 1, false),
        ] {
            let settings = settings(level);
            let geometry = settings.geometry(ContentKnowledge::Known(input_bytes));
            let parameters = FinderParameters::after_history(&settings, &geometry);
            assert_eq!(
                matches!(parameters, FinderParameters::HashTables(_)),
                has_hash_tables,
                "level {level}, {input_bytes} bytes"
            );
        }
    }

    /// The steps of the negative levels beside a dictionary, and when its entropy tables are taken.
    #[test]
    fn derived_speed_comes_first_beside_a_dictionary_at_the_lower_levels() {
        for (level, left_out_positions) in [(-1, 0), (-2, 1), (-3, 3), (-6, 7), (-7, 6), (-100, 99)]
        {
            let level = CompressionLevel::new(level).unwrap();
            assert_eq!(
                level.left_out_beside_a_dictionary(),
                left_out_positions,
                "{level:?}"
            );
        }
        for level in -7..=22 {
            let expected = match level {
                ..=6 => KnownTables::Taken,
                7..=13 => KnownTables::TakenForFew,
                _ => KnownTables::WeighedToTheByte,
            };
            if level != 0 {
                let level = CompressionLevel::new(level).unwrap();
                assert_eq!(level.tables_of_a_dictionary(), expected, "{level:?}");
            }
        }
    }

    /// So are those of the negative levels, whose frames of any size have the other tables without a
    /// dictionary.
    #[test]
    fn neutral_a_dictionary_leaves_short_frames_of_negative_levels_their_hash_tables() {
        for (input_bytes, keeps_them) in [(4_000, true), (200_000, true), (1 << 20, false)] {
            let settings = settings(-1);
            let geometry = settings.geometry(ContentKnowledge::Known(input_bytes));
            let parameters = FinderParameters::after_history(&settings, &geometry);
            let has_hash_tables = matches!(parameters, FinderParameters::HashTables(_));
            assert_eq!(has_hash_tables, keeps_them, "{input_bytes} bytes");
            let alone = FinderParameters::for_frame(&settings, &geometry);
            assert!(matches!(alone, FinderParameters::Tables(_)));
        }
    }

    /// Small frames have small tables, and keys of 4 bytes, the C library's for their class.
    #[test]
    fn derived_the_tables_follow_the_size_of_the_frame() {
        for level in [3, 4] {
            for (window_bytes, long_log, short_log) in [
                (1, 10, 10),
                (4_096, 10, 11),
                (4_097, 11, 12),
                (SMALL_SIZE_CLASS_BYTES, 12, 13),
            ] {
                let small = chosen(level, window_bytes).unwrap();
                assert_eq!(small.long_log, Some(long_log), "{window_bytes} bytes");
                let after_a_dictionary = ShortTable {
                    log: short_log,
                    key_bytes: 4,
                };
                assert_eq!(
                    small.short_table,
                    ShortTableChoice::OfSmallFrame(after_a_dictionary)
                );
            }
            let past_the_class = chosen(level, SMALL_SIZE_CLASS_BYTES + 1).unwrap();
            assert_eq!(past_the_class.long_log, Some(13));
            for (window_bytes, is_small) in [
                (SMALL_SIZE_CLASS_BYTES + 1, true),
                (LARGEST_SMALL_WINDOW_BYTES, true),
                (LARGEST_SMALL_WINDOW_BYTES + 1, false),
            ] {
                let choice = chosen(level, window_bytes).unwrap().short_table;
                let five_byte_key = ShortTableChoice::OfSmallFrame(ShortTable {
                    log: 14,
                    key_bytes: 5,
                });
                assert_eq!(choice == five_byte_key, is_small, "{window_bytes} bytes");
            }
            let short = chosen(level, 65_536).unwrap();
            assert_eq!(short.long_log, Some(if level == 3 { 13 } else { 14 }));
            let past_the_short_ones = chosen(level, 65_537).unwrap();
            assert_eq!(past_the_short_ones.long_log, Some(15));
            let largest_tables = chosen(level, 1 << 20).unwrap();
            assert_eq!(largest_tables.long_log, Some(18));
            assert_eq!(chosen(level, usize::MAX).unwrap().long_log, Some(18));
        }
        let given = FrameSettings {
            min_match: Some(3),
            ..settings(3)
        };
        let shortest = given.table_parameters(LARGE_WINDOW_BYTES).unwrap();
        let every_slot = ShortTable {
            log: 16,
            key_bytes: 4,
        };
        assert_eq!(shortest.short_table, ShortTableChoice::Fixed(every_slot));
    }
}

/// Hash tables sized to the frame's window.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod table_size_tests {
    use super::{
        ChecksumOption, CompressionLevel, EncoderOptions, SMALLEST_HASH_LOG, compress,
        tuned_to_window,
    };
    use crate::decode::decompress;
    use crate::limits::{DecoderLimits, REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES};

    fn level(value: u8) -> CompressionLevel {
        CompressionLevel::new(i32::from(value)).unwrap()
    }

    /// The tables are held to twice the window.
    #[test]
    fn passing_a_small_input_gets_tables_sized_to_its_window() {
        let fast = level(1).fast_parameters(340);
        assert_eq!(fast.short_hash_log, SMALLEST_HASH_LOG);
        let double_fast = level(3).fast_parameters(6_792);
        assert_eq!(double_fast.short_hash_log, 14);
        assert_eq!(double_fast.long_hash_log, Some(14));
        // Level 9 takes the C library's table for its size (`level_parameters`): its
        // first table holds twice the window of 2^13 bytes.
        assert_eq!(level(9).parameters(6_792).hash_log, 14);
    }

    #[test]
    fn breaking_an_empty_or_unbounded_window_never_overflows() {
        assert_eq!(tuned_to_window(16, 0), SMALLEST_HASH_LOG);
        assert_eq!(tuned_to_window(16, 1), SMALLEST_HASH_LOG);
        assert_eq!(tuned_to_window(16, usize::MAX), 16);
    }

    #[test]
    fn neutral_a_full_window_keeps_the_levels_tables() {
        let fast = level(1).fast_parameters(1 << 19);
        assert_eq!(fast.short_hash_log, 15);
        let double_fast = level(3).fast_parameters(1 << 21);
        assert_eq!(
            (double_fast.short_hash_log, double_fast.long_hash_log),
            (16, Some(17))
        );
    }

    #[test]
    fn inverse_tiny_inputs_round_trip_at_every_level() {
        let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, 1 << 20);
        for length in [1_usize, 2, 9, 64, 300, 1_025] {
            let input: Vec<u8> = (0..length)
                .map(|index| u8::try_from(index * 7 % 11).unwrap())
                .collect();
            for value in [1, 3, 9, 19] {
                let options = EncoderOptions {
                    level: level(value),
                    checksum: ChecksumOption::Included,
                };
                let frame = compress(&input, &options);
                assert_eq!(
                    decompress(&frame, &limits, None).unwrap(),
                    input,
                    "{length} at {value}"
                );
            }
        }
    }

    #[test]
    fn derived_a_table_never_has_more_than_eight_buckets_per_window_position() {
        for window_log in 0..=23_u32 {
            let tuned = tuned_to_window(22, 1 << window_log);
            assert!(
                tuned <= (window_log + 3).max(SMALLEST_HASH_LOG),
                "window 2^{window_log}"
            );
        }
    }
}

/// A block of one repeated byte is told from every other.
#[cfg(test)]
mod one_byte_run_tests {
    use super::is_one_byte_run;

    /// The definition: two bytes at least, all of them the first.
    fn is_run_byte_by_byte(content: &[u8]) -> bool {
        content.len() > 1 && content.iter().all(|byte| *byte == content[0])
    }

    #[test]
    fn passing_runs_of_every_length_from_two_are_told() {
        for length in (2..200).chain([4_095, 4_096, 131_072]) {
            assert!(is_one_byte_run(&vec![0x5A; length]), "{length}");
        }
    }

    #[test]
    fn breaking_one_other_byte_anywhere_is_no_run() {
        for length in [2, 3, 17, 64, 65, 1_000, 131_072] {
            for place in [0, 1, length / 2, length - 2, length - 1] {
                let mut content = vec![0_u8; length];
                content[place] = 1;
                assert!(!is_one_byte_run(&content), "{length} bytes, {place}");
            }
        }
    }

    #[test]
    fn neutral_nothing_and_a_single_byte_are_no_run() {
        assert!(!is_one_byte_run(&[]));
        assert!(!is_one_byte_run(&[9]));
    }

    #[test]
    fn inverse_the_answer_is_that_of_a_loop_over_the_bytes() {
        let mut drawn = 0x2545_F491_u32;
        for _ in 0..2_000 {
            drawn = drawn.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let length = usize::try_from(drawn >> 24).unwrap();
            // Mostly runs, with a rare other byte.
            let content: Vec<u8> = (0..length)
                .map(|index| u8::from(index == usize::try_from(drawn % 400).unwrap()))
                .collect();
            assert_eq!(is_one_byte_run(&content), is_run_byte_by_byte(&content));
        }
    }

    #[test]
    fn breaking_a_frame_with_one_other_byte_in_a_later_block_opens_to_it() {
        let options = super::EncoderOptions::new(super::CompressionLevel::DEFAULT);
        for place in [131_072, 200_000, 262_143, 299_999] {
            let mut content = vec![0_u8; 300_000];
            content[place] = 1;
            let frame = super::compress(&content, &options);
            let limits = crate::limits::DecoderLimits::for_output(1 << 20);
            let opened = crate::decode::decompress(&frame, &limits, None);
            assert!(opened.as_deref() == Ok(content.as_slice()), "{place}");
        }
    }

    #[test]
    fn derived_a_frame_of_zeros_holds_a_block_of_one_byte_for_each_full_block() {
        let options = super::EncoderOptions::new(super::CompressionLevel::DEFAULT);
        let frame = super::compress(&vec![0_u8; 1 << 20], &options);
        assert!(frame.len() < 100, "{} bytes", frame.len());
    }
}

/// Blocks written in place, with buffers kept by the compressor.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod block_writing_tests {
    use super::{ChecksumOption, CompressionLevel, Compressor, EncoderOptions, compress};
    use crate::decode::decompress;
    use crate::limits::{DecoderLimits, REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES};

    const TEST_OUTPUT_LIMIT_BYTES: u64 = 1 << 24;
    /// Magic number, frame header descriptor and a 4-byte content size: the frame
    /// header of a single-segment input of 65 792 bytes to 4 GiB.
    const FRAME_HEADER_BYTES: usize = 4 + 1 + 4;
    const BLOCK_HEADER_BYTES: usize = 3;
    const RAW_BLOCK_TYPE: u32 = 0;
    const RLE_BLOCK_TYPE: u32 = 1;

    fn options(level: u8) -> EncoderOptions {
        EncoderOptions {
            level: CompressionLevel::new(i32::from(level)).unwrap(),
            checksum: ChecksumOption::Omitted,
        }
    }

    /// `SplitMix64`'s output function (Steele, Lea, Flood, OOPSLA 2014): well-mixed words.
    fn split_mix(index: u64) -> u64 {
        let mut mixed = index.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^ (mixed >> 31)
    }

    fn random_bytes(length: usize, seed: u64) -> Vec<u8> {
        (0..length)
            .map(|index| split_mix(seed * 1_000_003 + index as u64).to_le_bytes()[0])
            .collect()
    }

    fn records(count: u64) -> Vec<u8> {
        let mut input = Vec::new();
        for index in 0..count {
            input.extend_from_slice(b"\x76\xa9\x14template-of-a-script!");
            input.extend_from_slice(&split_mix(index).to_le_bytes());
            input.extend_from_slice(&(index % 13).to_be_bytes());
        }
        input
    }

    /// Records, then random bytes, then records again: a raw block between compressed
    /// ones.
    fn mixed() -> Vec<u8> {
        let mut input = records(5_000);
        input.extend(random_bytes(150_000, 9));
        input.extend(records(4_000));
        input
    }

    /// Each block's type and the bytes it takes in the frame, walking the headers from
    /// a 9-byte frame header to the last block.
    fn blocks(frame: &[u8]) -> Vec<(u32, usize)> {
        let mut position = FRAME_HEADER_BYTES;
        let mut walked = Vec::new();
        loop {
            let header =
                u32::from_le_bytes([frame[position], frame[position + 1], frame[position + 2], 0]);
            let block_type = (header >> 1) & 3;
            let size = (header >> 3) as usize;
            let content_bytes = if block_type == RLE_BLOCK_TYPE {
                1
            } else {
                size
            };
            walked.push((block_type, content_bytes));
            position += BLOCK_HEADER_BYTES + content_bytes;
            if header & 1 == 1 {
                assert_eq!(position, frame.len(), "the last block ends the frame");
                return walked;
            }
        }
    }

    /// Letters, then marks, in a frame shorter than a block: level 6 prices its parts and cuts
    /// it, level 5 writes it whole.
    #[test]
    fn derived_a_short_frame_of_two_contents_is_cut_at_level_six() {
        let noise = random_bytes(100_000, 9);
        let (first, second) = noise.split_at(50_000);
        let letters = first.iter().map(|byte| b'a' + byte % 16);
        let marks = second.iter().map(|byte| b' ' + byte % 16);
        let input: Vec<u8> = letters.chain(marks).collect();
        assert_eq!(blocks(&compress(&input, &options(5))).len(), 1);
        assert!(blocks(&compress(&input, &options(6))).len() > 1);
    }

    #[test]
    fn passing_every_block_header_written_in_place_holds_its_size() {
        for level in [1, 3, 9] {
            let frame = compress(&mixed(), &options(level));
            let walked = blocks(&frame);
            assert!(walked.len() >= 3, "level {level}");
        }
    }

    #[test]
    fn breaking_an_incompressible_block_is_cut_back_to_a_raw_block() {
        let input = random_bytes(200_000, 4);
        let frame = compress(&input, &options(1));
        assert_eq!(
            frame.len(),
            FRAME_HEADER_BYTES + input.len() + 2 * BLOCK_HEADER_BYTES
        );
        assert!(
            blocks(&frame)
                .iter()
                .all(|(block_type, _)| *block_type == RAW_BLOCK_TYPE)
        );
    }

    #[test]
    fn neutral_a_kept_compressor_writes_each_frame_as_a_fresh_one() {
        let inputs = [
            mixed(),
            random_bytes(70_000, 5),
            records(100),
            Vec::new(),
            records(3_000),
        ];
        for level in [1, 3, 9] {
            let mut compressor = Compressor::new(options(level));
            let mut frame = Vec::new();
            for input in &inputs {
                compressor.compress_into(input, &mut frame);
                assert_eq!(frame, compress(input, &options(level)), "level {level}");
            }
        }
    }

    #[test]
    fn inverse_frames_with_a_raw_block_between_compressed_ones_decode_back() {
        let input = mixed();
        let limits = DecoderLimits::new(
            REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES,
            TEST_OUTPUT_LIMIT_BYTES,
        );
        for level in [1, 3, 5, 9] {
            let frame = compress(&input, &options(level));
            assert_eq!(
                decompress(&frame, &limits, None).unwrap(),
                input,
                "level {level}"
            );
        }
    }

    /// Whatever the cuts, an incompressible input costs its bytes plus 3 per block.
    #[test]
    fn derived_an_incompressible_frame_is_its_input_plus_the_block_headers() {
        let input = random_bytes(300_000, 6);
        for level in [1, 3] {
            let frame = compress(&input, &options(level));
            let walked = blocks(&frame);
            let expected = FRAME_HEADER_BYTES + input.len() + BLOCK_HEADER_BYTES * walked.len();
            assert_eq!(frame.len(), expected, "level {level}");
        }
    }
}

/// The rules the streaming writer relies on: an input past its buffer gets the parameters and
/// the window of an input of unknown size, and the ring the writer slides by is no larger than
/// the bound its buffer was sized with.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod stream_rule_tests {
    use super::{
        BlockSplitting, ChecksumOption, CompressionLevel, Compressor, ContentKnowledge,
        EncoderOptions, FrameSettings, LARGEST_LEVEL, NO_HISTORY_BYTES, SearchStrategy, Strategy,
        StreamBatch,
    };

    fn settings(level: i32) -> FrameSettings {
        FrameSettings::from(EncoderOptions {
            level: CompressionLevel::new(level).unwrap(),
            checksum: ChecksumOption::Omitted,
        })
    }

    /// The last positions of a block are indexed by words that run into the next bytes: the block waits for
    /// them, whatever the flushes before it.
    #[test]
    fn breaking_a_block_waits_for_the_bytes_after_it() {
        for level in [1, 3, 9, 16, 19] {
            let mut compressor = Compressor::with_settings(settings(level));
            let buffer: Vec<u8> = (0_u8..=255).cycle().take(5 + 128 * 1024 + 8).collect();
            for (bytes_after_the_block, expected_end) in [(7, 5), (8, 5 + 128 * 1024)] {
                let mut frame = Vec::new();
                let writer = compressor.start_frame(&buffer, ContentKnowledge::Unknown, &mut frame);
                let flushed = &buffer[..5];
                let (writer, flushed_end, _) =
                    writer.write_blocks(flushed, 0, StreamBatch::Flush, &mut frame);
                let given = &buffer[..5 + 128 * 1024 + bytes_after_the_block];
                let (writer, end, _) =
                    writer.write_blocks(given, flushed_end, StreamBatch::WholeBlocks, &mut frame);
                assert_eq!(end, expected_end, "level {level}");
                compressor.end_frame(writer);
            }
        }
    }

    #[test]
    fn passing_every_input_past_the_buffer_gets_the_unknown_sizes_parameters() {
        for level in 5..=LARGEST_LEVEL {
            let settings = settings(level);
            let buffer_bytes =
                settings.stream_buffer_bytes(ContentKnowledge::Unknown, NO_HISTORY_BYTES);
            let past_bytes = u64::try_from(buffer_bytes).unwrap() + 1;
            for input_bytes in [past_bytes, 3 * past_bytes, u64::MAX / 2] {
                assert_eq!(
                    settings.search_parameters(input_bytes),
                    settings.search_parameters(u64::MAX),
                    "level {level}, {input_bytes} bytes"
                );
            }
        }
    }

    #[test]
    fn neutral_the_window_of_an_input_past_the_buffer_is_the_unknown_sizes() {
        for level in 1..=LARGEST_LEVEL {
            let settings = settings(level);
            let buffer_bytes =
                settings.stream_buffer_bytes(ContentKnowledge::Unknown, NO_HISTORY_BYTES);
            let past_bytes = u64::try_from(buffer_bytes).unwrap() + 1;
            let known = settings.geometry(ContentKnowledge::Known(past_bytes));
            let unknown = settings.geometry(ContentKnowledge::Unknown);
            assert_eq!(known.window_bytes, unknown.window_bytes, "level {level}");
        }
    }

    /// The finder's own ring, over a first buffer as full as the writer's, never passes
    /// the bound the buffer is sized with, and the buffer holds the window and a slide.
    #[test]
    fn derived_the_finders_ring_stays_within_the_buffers_bound() {
        for level in 1..=LARGEST_LEVEL {
            let settings = settings(level);
            let content = ContentKnowledge::Unknown;
            let buffer_bytes = settings.stream_buffer_bytes(content, NO_HISTORY_BYTES);
            let buffer = vec![0x5A_u8; buffer_bytes];
            let mut compressor = Compressor::with_settings(settings);
            let mut frame = Vec::new();
            let writer = compressor.start_frame(&buffer, content, &mut frame);
            let geometry = settings.geometry(content);
            let ring_bound = settings.ring_bound_positions(&geometry);
            let ring = u64::try_from(writer.ring_positions).unwrap();
            assert!(
                ring <= ring_bound,
                "level {level}: ring {ring} above {ring_bound}"
            );
            let window_and_slide =
                settings.window_bytes(content, NO_HISTORY_BYTES) + writer.ring_positions;
            assert!(window_and_slide < buffer_bytes, "level {level}");
            compressor.end_frame(writer);
        }
    }

    /// A slide drops four windows at the fast strategy (levels 1 and 2 and the negative
    /// levels), one at the others, and never less than the search ring.
    #[test]
    fn derived_the_fast_strategy_slides_four_windows_at_once() {
        assert_eq!(
            super::FAST_SLIDE_STEP_WINDOWS,
            4,
            "tests/stream_encoding.rs relies on it"
        );
        for level in [-5, -1, 1, 2, 3, 4, 5, 9, 13, 19, LARGEST_LEVEL] {
            let settings = settings(level);
            let geometry = settings.geometry(ContentKnowledge::Unknown);
            let windows = match settings.level.strategy() {
                Strategy::Fast => 4,
                Strategy::DoubleFast | Strategy::Searching => 1,
            };
            let expected =
                (geometry.window_bytes * windows).max(settings.ring_bound_positions(&geometry));
            assert_eq!(
                settings.slide_step_bytes(&geometry),
                expected,
                "level {level}"
            );
        }
    }

    /// A chain or tree set above what the window needs is used at the window's size, as
    /// the C library's cycle log: the window's logarithm at the chain levels, one more at
    /// the tree levels (two entries a position). Search logarithm and target length pass
    /// as set.
    #[test]
    fn derived_a_chain_set_past_the_window_is_used_at_the_windows_size() {
        for (level, tree_entries_log) in [(9, 0), (19, 1)] {
            let mut settings = settings(level);
            settings.chain_log = Some(30);
            settings.search_log = Some(2);
            settings.target_length = Some(77);
            let parameters = settings.search_parameters(u64::MAX);
            assert_eq!(
                parameters.chain_log,
                parameters.window_log + tree_entries_log,
                "level {level}"
            );
            assert_eq!(parameters.search_log, 2, "level {level}");
            assert_eq!(parameters.target_length, 77, "level {level}");
        }
    }

    /// A window set below the level's keeps no table larger than that window needs,
    /// whether the table is the level's own or set: twice the window for the hash
    /// table, the window for a chain, twice for a binary tree (the C library's
    /// adjustment, `ZSTD_adjustCParams`). Before, the level's own window bounded them:
    /// level 19 with a window of 2^18 kept its tree of 2^24 entries.
    #[test]
    fn derived_a_window_set_below_the_levels_bounds_every_table() {
        const SET_WINDOW_LOG: u32 = 18;
        for (level, tree_entries_log) in [(9, 0), (13, 1), (19, 1)] {
            let mut settings = settings(level);
            settings.window_log = Some(SET_WINDOW_LOG);
            let levels_own = settings.search_parameters(u64::MAX);
            settings.hash_log = Some(30);
            settings.chain_log = Some(30);
            let set = settings.search_parameters(u64::MAX);
            for parameters in [levels_own, set] {
                assert_eq!(parameters.hash_log, SET_WINDOW_LOG + 1, "level {level}");
                assert_eq!(
                    parameters.chain_log,
                    SET_WINDOW_LOG + tree_entries_log,
                    "level {level}"
                );
            }
        }
    }

    /// A strategy set in place of the level's brings its engine, whose tables are read
    /// from the level's row as the C library reads them (`clevels.h`: level 19's hash
    /// log 22, shortest match 3, target length 256; level 1's chain log 13), and its
    /// slide step and block cutting.
    #[test]
    fn derived_a_strategy_set_brings_its_engine_and_reads_the_levels_row() {
        let mut fast_at_nineteen = settings(19);
        fast_at_nineteen.strategy = Some(SearchStrategy::Fast);
        assert_eq!(fast_at_nineteen.engine(), Strategy::Fast);
        assert_eq!(
            fast_at_nineteen.block_splitting(),
            BlockSplitting::AtBorders
        );
        let tables = fast_at_nineteen.fast_parameters(1 << 23, u64::MAX);
        assert_eq!(tables.long_hash_log, None);
        assert_eq!(tables.short_hash_log, 22);
        // The fast tables hash at least 4 bytes.
        assert_eq!(tables.short_match_bytes, 4);
        assert_eq!(tables.initial_step, 256);
        let geometry = fast_at_nineteen.geometry(ContentKnowledge::Unknown);
        assert_eq!(
            fast_at_nineteen.slide_step_bytes(&geometry),
            4 * geometry.window_bytes
        );
        let mut tree_at_one = settings(1);
        tree_at_one.strategy = Some(SearchStrategy::BinaryTreeOptimal);
        assert_eq!(tree_at_one.engine(), Strategy::Searching);
        assert_eq!(
            tree_at_one.block_splitting(),
            BlockSplitting::AtContentChanges
        );
        let parameters = tree_at_one.search_parameters(u64::MAX);
        assert_eq!(parameters.strategy, SearchStrategy::BinaryTreeOptimal);
        assert_eq!(parameters.chain_log, 13);
    }

    /// At the double fast levels the caller's chain log sizes the short table and its
    /// hash log the long one (the C library's `dfast`); at the fast levels the target
    /// length is the first step of a search, and the chain log changes nothing.
    #[test]
    fn derived_the_fast_tables_follow_the_references_parameter_roles() {
        const WINDOW_BYTES: usize = 1 << 21;
        let mut double_fast = settings(3);
        double_fast.chain_log = Some(10);
        double_fast.hash_log = Some(12);
        let tables = double_fast.fast_parameters(WINDOW_BYTES, u64::MAX);
        assert_eq!(tables.short_hash_log, 10);
        assert_eq!(tables.long_hash_log, Some(12));
        let mut fast = settings(1);
        let plain = fast.fast_parameters(WINDOW_BYTES, u64::MAX);
        fast.chain_log = Some(10);
        fast.target_length = Some(5);
        let set = fast.fast_parameters(WINDOW_BYTES, u64::MAX);
        assert_eq!(set.short_hash_log, plain.short_hash_log);
        assert_eq!(set.initial_step, 5);
    }

    /// Levels 3 and up keep their buffer of one window's slide: the window, the larger of
    /// the window and the search ring, a block and its lookahead.
    #[test]
    fn neutral_levels_from_three_keep_a_slide_of_one_window() {
        for level in 3..=LARGEST_LEVEL {
            let settings = settings(level);
            let geometry = settings.geometry(ContentKnowledge::Unknown);
            let one_window = geometry
                .window_bytes
                .max(settings.ring_bound_positions(&geometry));
            assert_eq!(
                settings.slide_step_bytes(&geometry),
                one_window,
                "level {level}"
            );
        }
    }

    #[test]
    fn passing_a_promised_size_below_the_window_shrinks_the_window_to_it() {
        let settings = settings(19);
        let window_bytes = settings.window_bytes(ContentKnowledge::Known(5_000), NO_HISTORY_BYTES);
        assert_eq!(window_bytes, 5_000);
    }

    #[test]
    fn inverse_the_level_window_comes_back_when_the_size_is_unknown() {
        let settings = settings(3);
        let unknown_bytes = settings.window_bytes(ContentKnowledge::Unknown, NO_HISTORY_BYTES);
        assert_eq!(unknown_bytes, 1 << 21);
    }
}

/// How each level codes its literals, and the raw-block exit of the levels whose literals are
/// always raw.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod literals_coding_tests {
    use super::{
        ChecksumOption, CompressionLevel, Compressor, EncoderOptions, HuffmanGainThreshold,
        LARGEST_LEVEL, LiteralsCoding, compress,
    };
    use crate::decode::{decompress, read_frame_header};
    use crate::limits::{DecoderLimits, REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES};

    const TEST_OUTPUT_LIMIT_BYTES: u64 = 1 << 24;
    /// A frame starts with its 4-byte magic number (RFC 8878, 3.1.1).
    const MAGIC_NUMBER_BYTES: usize = 4;
    const BLOCK_HEADER_BYTES: usize = 3;
    const RAW_BLOCK_TYPE: u32 = 0;
    const RLE_BLOCK_TYPE: u32 = 1;
    const COMPRESSED_BLOCK_TYPE: u32 = 2;
    /// A literals section's two low bits: its type, 0 for raw (RFC 8878, 3.1.1.3.1.1).
    const LITERALS_TYPE_MASK: u8 = 0b11;
    const RAW_LITERALS_TYPE: u8 = 0;
    /// Levels from `--fast=1` to `--fast=100`.
    const NEGATIVE_LEVELS: [i32; 4] = [-1, -3, -5, -100];

    fn options(level: i32) -> EncoderOptions {
        EncoderOptions {
            level: CompressionLevel::new(level).unwrap(),
            checksum: ChecksumOption::Omitted,
        }
    }

    /// `SplitMix64`'s output function (Steele, Lea, Flood, OOPSLA 2014): well-mixed words.
    fn split_mix(index: u64) -> u64 {
        let mut mixed = index.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^ (mixed >> 31)
    }

    fn random_bytes(length: usize, seed: u64) -> Vec<u8> {
        (0..length)
            .map(|index| split_mix(seed * 1_000_003 + index as u64).to_le_bytes()[0])
            .collect()
    }

    /// Records sharing a template, with skewed numbers between them: matches, and
    /// literals Huffman would code.
    fn records(count: u64) -> Vec<u8> {
        let mut input = Vec::new();
        for index in 0..count {
            input.extend_from_slice(b"\x76\xa9\x14template-of-a-script!");
            let number = split_mix(index) % 1_000;
            input.extend_from_slice(number.to_string().as_bytes());
        }
        input
    }

    /// Records, then random bytes, then records again: a raw block between compressed
    /// ones.
    fn mixed() -> Vec<u8> {
        let mut input = records(6_000);
        input.extend(random_bytes(150_000, 9));
        input.extend(records(5_000));
        input
    }

    /// Each block of `frame`: its type and the first byte of its content.
    fn blocks(frame: &[u8]) -> Vec<(u32, u8)> {
        let header = read_frame_header(&frame[MAGIC_NUMBER_BYTES..]).unwrap();
        let mut position = MAGIC_NUMBER_BYTES + header.header_bytes;
        let mut walked = Vec::new();
        loop {
            let block_header =
                u32::from_le_bytes([frame[position], frame[position + 1], frame[position + 2], 0]);
            let block_type = (block_header >> 1) & 3;
            let size = (block_header >> 3) as usize;
            let content_bytes = if block_type == RLE_BLOCK_TYPE {
                1
            } else {
                size
            };
            walked.push((block_type, frame[position + BLOCK_HEADER_BYTES]));
            position += BLOCK_HEADER_BYTES + content_bytes;
            if block_header & 1 == 1 {
                assert_eq!(position, frame.len(), "the last block ends the frame");
                return walked;
            }
        }
    }

    #[test]
    fn passing_negative_levels_write_every_literals_section_raw() {
        for level in NEGATIVE_LEVELS {
            let frame = compress(&records(8_000), &options(level));
            let walked = blocks(&frame);
            let compressed = walked
                .iter()
                .filter(|(block_type, _)| *block_type == COMPRESSED_BLOCK_TYPE);
            let mut compressed_blocks = 0;
            for (_, first_byte) in compressed {
                assert_eq!(
                    first_byte & LITERALS_TYPE_MASK,
                    RAW_LITERALS_TYPE,
                    "{level}"
                );
                compressed_blocks += 1;
            }
            assert!(compressed_blocks > 0, "level {level}");
        }
    }

    /// The table modes of a frame of one block whose literals are raw (RFC 8878, 3.1.1.3.1.1 and
    /// 3.1.1.3.2.1): they follow the literals and the count of sequences.
    fn table_modes_of_the_only_block(frame: &[u8]) -> u8 {
        assert_eq!(blocks(frame).len(), 1);
        let header = read_frame_header(&frame[MAGIC_NUMBER_BYTES..]).unwrap();
        let block = &frame[MAGIC_NUMBER_BYTES + header.header_bytes + BLOCK_HEADER_BYTES..];
        let [first, second, third] = [block[0], block[1], block[2]].map(usize::from);
        let (literals_header_bytes, literal_count) = match (first >> 2) & 0b11 {
            0b01 => (2, first >> 4 | second << 4),
            0b11 => (3, first >> 4 | second << 4 | third << 12),
            _ => (1, first >> 3),
        };
        let sequences_section = &block[literals_header_bytes + literal_count..];
        let count_bytes = match sequences_section[0] {
            ..0x80 => 1,
            0x80..0xFF => 2,
            0xFF => 3,
        };
        sequences_section[count_bytes]
    }

    #[test]
    fn derived_a_small_frame_of_the_fastest_level_describes_no_table() {
        // The second bit of each mode: without a block before, a table the block describes.
        const ANY_WRITTEN_TABLE: u8 = 0b1010_1000;
        let input = records(600);
        let modes_at = |level| table_modes_of_the_only_block(&compress(&input, &options(level)));
        assert_ne!(modes_at(-6) & ANY_WRITTEN_TABLE, 0);
        assert_eq!(modes_at(-7) & ANY_WRITTEN_TABLE, 0);
    }

    /// Random bytes leave as many literals as bytes: at a negative level their raw
    /// section alone is the block's size, so every block is stored raw.
    #[test]
    fn breaking_a_negative_level_block_that_cannot_beat_raw_is_stored_raw() {
        let input = random_bytes(300_000, 4);
        for level in NEGATIVE_LEVELS {
            let frame = compress(&input, &options(level));
            let walked = blocks(&frame);
            let header = read_frame_header(&frame[MAGIC_NUMBER_BYTES..]).unwrap();
            let expected = MAGIC_NUMBER_BYTES
                + header.header_bytes
                + input.len()
                + BLOCK_HEADER_BYTES * walked.len();
            assert_eq!(frame.len(), expected, "level {level}");
            for (block_type, _) in walked {
                assert_eq!(block_type, RAW_BLOCK_TYPE, "level {level}");
            }
        }
    }

    /// Levels 1 to 22 keep the gain they asked of Huffman literals before the negative
    /// levels' coding: their frames are unchanged.
    #[test]
    fn neutral_levels_one_to_twenty_two_keep_their_huffman_threshold() {
        for level in 1..=LARGEST_LEVEL {
            let expected_divisor = if level <= 15 { 64 } else { 256 };
            let coding = CompressionLevel::new(level).unwrap().literals_coding();
            let expected = LiteralsCoding::Huffman(HuffmanGainThreshold {
                divisor: expected_divisor,
            });
            assert_eq!(coding, expected, "level {level}");
        }
        assert_eq!(
            CompressionLevel::new(-1).unwrap().literals_coding(),
            LiteralsCoding::RawOnly
        );
    }

    /// A raw block between compressed ones, at the negative levels. No offset is followed in it:
    /// `tests/encoder_round_trip.rs` has one whose offsets must be given back.
    #[test]
    fn inverse_negative_level_frames_with_raw_blocks_decode_back() {
        let input = mixed();
        let limits = DecoderLimits::new(
            REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES,
            TEST_OUTPUT_LIMIT_BYTES,
        );
        for level in NEGATIVE_LEVELS {
            let frame = compress(&input, &options(level));
            let walked = blocks(&frame);
            let has_raw_block = walked
                .iter()
                .any(|(block_type, _)| *block_type == RAW_BLOCK_TYPE);
            assert!(has_raw_block, "level {level}");
            assert_eq!(
                decompress(&frame, &limits, None).unwrap(),
                input,
                "level {level}"
            );
        }
    }

    /// A compressor kept across frames that leave by the raw-block exit writes each frame
    /// as a fresh one: the exit leaves no state behind.
    #[test]
    fn derived_a_kept_compressor_after_raw_exits_writes_fresh_frames() {
        let inputs = [
            random_bytes(200_000, 5),
            mixed(),
            random_bytes(70_000, 6),
            records(3_000),
        ];
        for level in NEGATIVE_LEVELS {
            let mut compressor = Compressor::new(options(level));
            let mut frame = Vec::new();
            for input in &inputs {
                compressor.compress_into(input, &mut frame);
                assert_eq!(frame, compress(input, &options(level)), "level {level}");
            }
        }
    }
}

/// Level 1's own parameters, and those for Bitcoin blocks.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod bitcoin_blocks_tests {
    use super::{
        ChecksumOption, CompressionLevel, Compressor, EncoderOptions, FrameSettings,
        ShortestMatchLook, compress,
    };
    use crate::decode::decompress;
    use crate::fast_match_finder::FastParameters;
    use crate::limits::{DecoderLimits, REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES};
    use crate::parameters::CompressionParameters;

    /// What the parameters for Bitcoin blocks give the finder.
    fn for_bitcoin_blocks(window_bytes: usize) -> FastParameters {
        let settings = CompressionParameters::for_bitcoin_blocks().settings();
        settings.fast_parameters(window_bytes, u64::try_from(window_bytes).unwrap())
    }

    fn bitcoin_compressor() -> Compressor {
        Compressor::with_parameters(&CompressionParameters::for_bitcoin_blocks())
    }

    fn options(level: u8) -> EncoderOptions {
        EncoderOptions {
            level: CompressionLevel::new(i32::from(level)).unwrap(),
            checksum: ChecksumOption::Omitted,
        }
    }

    /// Words of a small vocabulary drawn by a xorshift generator, each followed by a
    /// drawn number: text whose repeats are short.
    fn text(length: usize) -> Vec<u8> {
        const WORDS: [&[u8]; 8] = [
            b"the ",
            b"block ",
            b"of ",
            b"transactions ",
            b"and ",
            b"a ",
            b"chain ",
            b"node ",
        ];
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        let mut bytes = Vec::new();
        while bytes.len() < length {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let word = WORDS[usize::try_from(state % 8).unwrap()];
            bytes.extend_from_slice(word);
            bytes.extend_from_slice(format!("{} ", (state >> 8) % 1000).as_bytes());
        }
        bytes.truncate(length);
        bytes
    }

    fn frame_with(compressor: &mut Compressor, input: &[u8]) -> Vec<u8> {
        let mut frame = Vec::new();
        compressor.compress_into(input, &mut frame);
        frame
    }

    #[test]
    fn passing_the_general_level_one_hashes_seven_bytes_into_two_to_the_fifteen() {
        let general = CompressionLevel::new(1).unwrap().fast_parameters(1 << 19);
        assert_eq!((general.short_match_bytes, general.short_hash_log), (7, 15));
        let bitcoin = for_bitcoin_blocks(1 << 19);
        assert_eq!((bitcoin.short_match_bytes, bitcoin.short_hash_log), (6, 14));
    }

    /// A small input holds both sets to the table its window needs: the smallest table (twice
    /// the window of 2^9 bytes).
    #[test]
    fn breaking_a_small_window_holds_both_sets_to_a_small_table() {
        let general = CompressionLevel::new(1).unwrap().fast_parameters(340);
        for parameters in [general, for_bitcoin_blocks(340)] {
            assert_eq!(parameters.short_hash_log, 10, "{parameters:?}");
        }
    }

    /// The same key and table set by hand are the parameters for Bitcoin blocks.
    #[test]
    fn neutral_the_same_values_set_by_hand_write_the_same_frames() {
        let input = text(300_000);
        let by_hand = FrameSettings {
            min_match: Some(6),
            hash_log: Some(14),
            ..FrameSettings::from(EncoderOptions::new(CompressionLevel::FASTEST))
        };
        assert_eq!(
            frame_with(&mut Compressor::with_settings(by_hand), &input),
            frame_with(&mut bitcoin_compressor(), &input)
        );
    }

    #[test]
    fn inverse_frames_of_the_bitcoin_set_decode_back() {
        let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, 1 << 22);
        let input = text(400_000);
        let frame = frame_with(&mut bitcoin_compressor(), &input);
        assert_eq!(decompress(&frame, &limits, None).unwrap(), input);
    }

    /// `compress` and a plain compressor use the general set; the Bitcoin set writes other
    /// frames of the same input at level 1.
    #[test]
    fn derived_the_general_set_is_the_default() {
        let input = text(400_000);
        let general = frame_with(&mut Compressor::new(options(1)), &input);
        assert_eq!(compress(&input, &options(1)), general);
        let bitcoin = frame_with(&mut bitcoin_compressor(), &input);
        assert_ne!(general, bitcoin);
    }

    /// Who looks one position on from a shortest match: the regular fast levels at a key of at
    /// most 6 bytes (the Bitcoin set, level 2, and level 1 given `minMatch` 6 as the public
    /// Bitcoin parameters give it); never the general level 1 (7 bytes), the negative levels,
    /// nor the double fast levels.
    #[test]
    fn derived_the_look_one_position_on_follows_the_level_and_its_key() {
        let window_bytes = 1 << 19;
        let looks = |level: i32| {
            CompressionLevel::new(level)
                .unwrap()
                .fast_parameters(window_bytes)
                .shortest_match_look
        };
        assert_eq!(looks(2), ShortestMatchLook::NextPosition);
        assert_eq!(looks(1), ShortestMatchLook::FirstMatch);
        for level in [-1, -5, -100, 3, 4] {
            assert_eq!(looks(level), ShortestMatchLook::FirstMatch, "{level}");
        }
        let given = for_bitcoin_blocks(window_bytes);
        assert_eq!(given.shortest_match_look, ShortestMatchLook::NextPosition);
    }
}

/// The short keys of the C library's size classes (small inputs).
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod size_class_tests {
    use super::{
        ChecksumOption, CompressionLevel, EncoderOptions, FrameSettings, MIDDLE_SIZE_CLASS_BYTES,
        SMALL_SIZE_CLASS_BYTES, ShortestMatchLook, compress,
    };
    use crate::decode::decompress;
    use crate::limits::{DecoderLimits, REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES};

    fn key(level: i32, window_bytes: usize) -> usize {
        CompressionLevel::new(level)
            .unwrap()
            .fast_parameters(window_bytes)
            .short_match_bytes
    }

    /// Text whose repeats are short: words of a small vocabulary, drawn by a xorshift
    /// generator.
    fn text(length: usize, seed: u64) -> Vec<u8> {
        const WORDS: [&[u8]; 6] = [b"fn ", b"let ", b"match ", b"self", b".get(", b");\n"];
        let mut state = seed | 1;
        let mut output = Vec::with_capacity(length + 8);
        while output.len() < length {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let word = WORDS[usize::try_from(state % 6).unwrap()];
            output.extend_from_slice(word);
            output.push(b'a' + u8::try_from((state >> 8) % 26).unwrap());
        }
        output.truncate(length);
        output
    }

    #[test]
    fn passing_level_one_and_three_take_the_reference_keys_of_each_class() {
        assert_eq!(key(1, 4_096), 5);
        assert_eq!(key(1, SMALL_SIZE_CLASS_BYTES), 5);
        assert_eq!(key(1, SMALL_SIZE_CLASS_BYTES + 1), 6);
        assert_eq!(key(1, MIDDLE_SIZE_CLASS_BYTES), 6);
        assert_eq!(key(1, MIDDLE_SIZE_CLASS_BYTES + 1), 7);
        assert_eq!(key(3, SMALL_SIZE_CLASS_BYTES), 4);
        assert_eq!(key(3, SMALL_SIZE_CLASS_BYTES + 1), 5);
    }

    /// A key the caller gives is never replaced by the class's.
    #[test]
    fn breaking_a_given_key_is_kept_in_a_small_frame() {
        let options = EncoderOptions {
            level: CompressionLevel::new(1).unwrap(),
            checksum: ChecksumOption::Omitted,
        };
        let given = FrameSettings {
            min_match: Some(7),
            ..FrameSettings::from(options)
        };
        assert_eq!(given.fast_parameters(4_096, 4_096).short_match_bytes, 7);
    }

    /// The other levels, and frames above the classes, keep their keys.
    #[test]
    fn neutral_other_levels_and_large_frames_keep_their_keys() {
        for window_bytes in [4_096, SMALL_SIZE_CLASS_BYTES, 1 << 19] {
            assert_eq!(key(2, window_bytes), 5);
            // Level 4: 4 bytes up to 256 KiB, 5 above.
            let level_four_key = if window_bytes <= 256 * 1024 { 4 } else { 5 };
            assert_eq!(key(4, window_bytes), level_four_key);
            assert_eq!(key(-1, window_bytes), 6);
        }
        assert_eq!(key(1, 1 << 19), 7);
        assert_eq!(key(3, 1 << 21), 5);
    }

    /// Level 4 never writes more than level 3 on inputs of 4, 64 and 200 KB, the sizes of the
    /// sets it is measured on: with its key of 5 bytes, its frames of 4 KB were 1 % larger than
    /// level 3's.
    #[test]
    fn derived_level_four_never_writes_more_than_level_three() {
        for length in [4_096, 65_536, 200_000] {
            let frame_bytes = |level: i32| {
                let options = EncoderOptions {
                    level: CompressionLevel::new(level).unwrap(),
                    checksum: ChecksumOption::Omitted,
                };
                let inputs = (1..=8).map(|seed| text(length, seed));
                inputs.map(|input| compress(&input, &options).len()).sum()
            };
            let (level_three, level_four): (usize, usize) = (frame_bytes(3), frame_bytes(4));
            assert!(
                level_four <= level_three,
                "{length} bytes: {level_four} at level 4, {level_three} at level 3"
            );
        }
    }

    /// Frames at the classes' borders decode back.
    #[test]
    fn inverse_frames_at_the_class_borders_decode_back() {
        let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, 1 << 20);
        for level in [1, 3] {
            for length in [
                100,
                SMALL_SIZE_CLASS_BYTES - 1,
                SMALL_SIZE_CLASS_BYTES,
                SMALL_SIZE_CLASS_BYTES + 1,
                MIDDLE_SIZE_CLASS_BYTES,
                MIDDLE_SIZE_CLASS_BYTES + 1,
            ] {
                let input = text(length, u64::try_from(length).unwrap());
                let options = EncoderOptions {
                    level: CompressionLevel::new(level).unwrap(),
                    checksum: ChecksumOption::Included,
                };
                let frame = compress(&input, &options);
                assert_eq!(
                    decompress(&frame, &limits, None).unwrap(),
                    input,
                    "{level} {length}"
                );
            }
        }
    }

    /// The general level 1's short keys of the small classes look one position on, as every
    /// regular fast level at a key of at most 6 bytes.
    #[test]
    fn derived_small_frames_of_level_one_look_one_position_on() {
        let look = |window_bytes| {
            CompressionLevel::new(1)
                .unwrap()
                .fast_parameters(window_bytes)
                .shortest_match_look
        };
        assert_eq!(look(4_096), ShortestMatchLook::NextPosition);
        assert_eq!(
            look(MIDDLE_SIZE_CLASS_BYTES),
            ShortestMatchLook::NextPosition
        );
        assert_eq!(look(1 << 19), ShortestMatchLook::FirstMatch);
    }
}

/// A parsed block written as several blocks, some of them raw.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod part_writing_tests {
    use super::{
        BlockBuffers, BlockEncoder, BlockPosition, BlockSpan, COMPRESSED_BLOCK, ChecksumOption,
        CompressionLevel, ContentKnowledge, ContextTables, EncoderOptions, Finder, FrameBlocks,
        FrameSettings, OffsetsTwice, ParsedParts, RAW_BLOCK, RleBlocks, compress,
        write_frame_header,
    };
    use crate::block_partition::PartEnd;
    use crate::decode::{FRAME_MAGIC_NUMBER, decompress};
    use crate::limits::DecoderLimits;
    use crate::sequences::{INITIAL_REPEAT_OFFSETS, resolve_offset};
    use crate::sequences_encode::EncodedSequence;

    /// Bytes of each region of [`records_and_random_bytes`].
    const REGION_BYTES: usize = 24_000;

    fn sequence(literals_length: u32, offset_value: u32) -> EncodedSequence {
        EncodedSequence {
            literals_length,
            match_length: 10,
            offset_value,
        }
    }

    fn offsets_of(sequences: &[EncodedSequence], mut repeat_offsets: [u32; 3]) -> Vec<u32> {
        let resolve = |sequence: &EncodedSequence| {
            let lengths = sequence.literals_length;
            resolve_offset(sequence.offset_value, lengths, &mut repeat_offsets).unwrap()
        };
        sequences.iter().map(resolve).collect()
    }

    fn sample() -> Vec<EncodedSequence> {
        vec![
            sequence(3, 1),
            sequence(0, 1),
            sequence(2, 503),
            sequence(1, 3),
            sequence(0, 3),
            sequence(4, 2),
        ]
    }

    /// After a raw part the decoder holds older repeat offsets than the parse: every
    /// sequence is written again so that it still means its own offset.
    #[test]
    fn passing_sequences_after_a_raw_part_keep_their_offsets() {
        let (parsed, decoded) = ([100, 200, 300], [7, 100, 9]);
        let mut sequences = sample();
        let meant = offsets_of(&sequences, parsed);
        OffsetsTwice { parsed, decoded }.follow(&mut sequences);
        assert_eq!(offsets_of(&sequences, decoded), meant);
        assert_ne!(sequences, sample());
    }

    #[test]
    fn neutral_sequences_are_untouched_while_both_sides_agree() {
        let alike = [100, 200, 300];
        let mut sequences = sample();
        let mut offsets = OffsetsTwice {
            parsed: alike,
            decoded: alike,
        };
        offsets.follow(&mut sequences);
        assert_eq!(sequences, sample());
        assert_eq!(offsets.parsed, offsets.decoded);
    }

    /// `regions` regions of [`REGION_BYTES`]: records, then random bytes, in turn.
    fn records_and_random_bytes(regions: usize) -> Vec<u8> {
        let mut input = Vec::new();
        let mut state: u64 = 99;
        for region in 0..regions {
            let end = input.len() + REGION_BYTES;
            while input.len() < end {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                let word = (state >> 20).to_le_bytes();
                if region % 2 == 0 {
                    input.extend_from_slice(b"field=");
                    input.extend(word.iter().take(2));
                } else {
                    input.extend_from_slice(word.first_chunk::<5>().unwrap());
                }
            }
        }
        input
    }

    fn options_at(level: u8) -> EncoderOptions {
        EncoderOptions {
            level: CompressionLevel::new(i32::from(level)).unwrap(),
            checksum: ChecksumOption::Omitted,
        }
    }

    fn decoded(frame: &[u8]) -> Vec<u8> {
        decompress(frame, &DecoderLimits::new(1 << 27, 1 << 27), None).unwrap()
    }

    /// The ends of parts of a parsed block: each the end of the first sequence past a cut,
    /// the last one the block's.
    fn part_ends(
        sequences: &[EncodedSequence],
        cuts: &[usize],
        block_end: PartEnd,
    ) -> Vec<PartEnd> {
        let mut ends = Vec::new();
        let mut end = PartEnd::default();
        let mut cuts = cuts.iter().copied().peekable();
        for sequence in sequences {
            end.sequences += 1;
            end.literals += sequence.literals_length as usize;
            end.content += (sequence.literals_length + sequence.match_length) as usize;
            if cuts.next_if(|cut| end.content > *cut).is_some() {
                ends.push(end);
            }
        }
        ends.push(block_end);
        ends
    }

    /// The frame of `input` parsed at level 19 as one block and written as parts.
    fn frame_cut_at(input: &[u8], cuts: &[usize]) -> Vec<u8> {
        let settings = FrameSettings::from(options_at(19));
        let content_bytes = u64::try_from(input.len()).unwrap();
        let geometry = settings.geometry(ContentKnowledge::Known(content_bytes));
        let finder = Finder::for_frame(input, &settings, &geometry, &mut ContextTables::default());
        let frame_blocks = FrameBlocks::for_frame(&settings, &geometry);
        let mut encoder = BlockEncoder::new(input, frame_blocks, finder, BlockBuffers::default());
        let mut frame = FRAME_MAGIC_NUMBER.to_le_bytes().to_vec();
        write_frame_header(&mut frame, &geometry, ChecksumOption::Omitted);
        encoder.parse_block(0, input.len());
        let block_end = encoder.buffers.whole_block(input.len()).end;
        let ends = part_ends(&encoder.buffers.parse.sequences, cuts, block_end);
        let parts = ParsedParts {
            ends: &ends,
            offsets_before: INITIAL_REPEAT_OFFSETS,
        };
        let span = BlockSpan {
            start: 0,
            end: input.len(),
            position: BlockPosition::Last,
            rle: RleBlocks::Forbidden,
        };
        encoder.write_parts(&mut frame, parts, span);
        frame
    }

    /// The type of each block of a frame whose header is 9 bytes long (single segment,
    /// content size on 4 bytes).
    fn block_types(frame: &[u8]) -> Vec<u32> {
        let mut blocks = frame.split_at(9).1;
        let mut types = Vec::new();
        while let Some(([low, middle, high], rest)) = blocks.split_first_chunk::<3>() {
            let header = u32::from_le_bytes([*low, *middle, *high, 0]);
            types.push((header >> 1) & 3);
            blocks = rest.split_at((header >> 3) as usize).1;
        }
        types
    }

    /// The random part would grow: it is written raw, and the part after it, whose parse
    /// followed the repeat offsets through it, still decodes.
    #[test]
    fn breaking_a_part_that_would_grow_is_written_raw() {
        let input = records_and_random_bytes(3);
        let frame = frame_cut_at(&input, &[REGION_BYTES - 9, 2 * REGION_BYTES]);
        assert_eq!(
            block_types(&frame),
            [COMPRESSED_BLOCK, RAW_BLOCK, COMPRESSED_BLOCK]
        );
        assert_eq!(decoded(&frame), input);
    }

    /// Wherever a parsed block is cut, its parts decode to it.
    #[test]
    fn derived_every_partition_of_a_block_decodes_to_it() {
        let input = records_and_random_bytes(5);
        for spacing in [700, 5_000, 23_990, 48_001, 200_000] {
            let cuts: Vec<usize> = (spacing..input.len()).step_by(spacing).collect();
            let frame = frame_cut_at(&input, &cuts);
            assert_eq!(decoded(&frame), input, "cut every {spacing} bytes");
        }
    }

    /// Records, then random bytes, then records at the same distances: blocks cut into
    /// compressed and raw parts read back at every searching level.
    #[test]
    fn inverse_blocks_cut_into_compressed_and_raw_parts_read_back() {
        let input = records_and_random_bytes(6);
        for level in [5, 9, 12, 13, 16, 18, 19] {
            let frame = compress(&input, &options_at(level));
            assert_eq!(decoded(&frame), input, "level {level}");
        }
    }
}

/// Levels 5 and 6 over two hash tables, every match weighed against the next positions'.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod two_table_levels_tests {
    use super::{
        BlockSplitting, ChecksumOption, CompressionLevel, ContentKnowledge, EncoderOptions,
        FinderParameters, FrameSettings, LooksOn, ShortTable, ShortTableChoice, ShortestMatchLook,
        Strategy, SupplyTables, TableParameters, compress,
    };
    use crate::decode::decompress;
    use crate::level_parameters::SearchStrategy;
    use crate::limits::{DecoderLimits, REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES};

    const LARGE_INPUT_BYTES: u64 = 1 << 20;
    const LARGE_WINDOW_BYTES: usize = 1 << 20;

    fn settings(level: i32) -> FrameSettings {
        FrameSettings::from(options(level))
    }

    fn options(level: i32) -> EncoderOptions {
        EncoderOptions {
            level: CompressionLevel::new(level).unwrap(),
            checksum: ChecksumOption::Omitted,
        }
    }

    /// Lines of a log: words from a small vocabulary, a counter and a varying value, so that
    /// matches of every length overlap.
    fn log_lines(count: u32) -> Vec<u8> {
        const WORDS: [&str; 7] = [
            "block", "blocks", "header", "peer", "peers", "output", "outputs",
        ];
        let mut lines = Vec::new();
        for index in 0..count {
            let mixed = index.wrapping_mul(2_654_435_761);
            let first = WORDS[usize::try_from(mixed % 7).unwrap()];
            let second = WORDS[usize::try_from((mixed >> 9) % 7).unwrap()];
            let line = format!("{index} {first} {second} {} from {first}\n", mixed >> 20);
            lines.extend_from_slice(line.as_bytes());
        }
        lines
    }

    /// The search a frame of `input_bytes` is written with, when it is one over tables of four
    /// bytes a position.
    fn table_parameters(settings: &FrameSettings, input_bytes: u64) -> Option<TableParameters> {
        let geometry = settings.geometry(ContentKnowledge::Known(input_bytes));
        match FinderParameters::for_frame(settings, &geometry) {
            FinderParameters::Tables(parameters) => Some(parameters),
            FinderParameters::HashTables(_) | FinderParameters::Strategies { .. } => None,
        }
    }

    #[test]
    fn passing_levels_five_and_six_look_on_over_two_tables() {
        for (level, looks, compared, table_log) in [(5, 1, 8, 18), (6, 2, 32, 19)] {
            let settings = settings(level);
            assert_eq!(
                settings.frame_engine(LARGE_INPUT_BYTES),
                Strategy::DoubleFast
            );
            let parameters = table_parameters(&settings, LARGE_INPUT_BYTES).unwrap();
            let expected = LooksOn::AtNextPositions {
                fruitless_looks: looks,
                compared_positions: compared,
            };
            assert_eq!(parameters.looks_on, expected);
            assert_eq!(parameters.long_log, Some(table_log));
            let by_supply = ShortTableChoice::BySupply {
                tables: &SupplyTables::WEIGHED,
                largest_log: table_log,
            };
            assert_eq!(parameters.short_table, by_supply);
        }
    }

    /// Level 7 has the tables of level 6 at every size above 16 KiB, and follows other links.
    #[test]
    fn passing_level_seven_follows_the_links_of_long_keys() {
        let settings = settings(7);
        for (input_bytes, table_log) in [(100_000, 18), (200_000, 19), (LARGE_INPUT_BYTES, 19)] {
            assert_eq!(settings.frame_engine(input_bytes), Strategy::DoubleFast);
            let parameters = table_parameters(&settings, input_bytes).unwrap();
            let expected = LooksOn::AlongLongKeys {
                fruitless_looks: 2,
                compared_positions: 4,
            };
            assert_eq!(parameters.looks_on, expected, "{input_bytes} bytes");
            assert_eq!(parameters.long_log, Some(table_log), "{input_bytes} bytes");
        }
        assert_eq!(settings.frame_engine(16_384), Strategy::Searching);
    }

    /// Level 7 cuts its blocks by the price of their parts, once parsed: a long run of one byte
    /// after another is not cut before. The rows of the caller's own parameters are.
    #[test]
    fn derived_only_level_seven_leaves_its_blocks_whole_until_their_parse() {
        let splitting = |settings: &FrameSettings| settings.frame_block_splitting(1 << 20);
        assert_eq!(splitting(&settings(7)), BlockSplitting::AtBorders);
        let mut deeper = settings(7);
        deeper.search_log = Some(6);
        for other in [settings(6), settings(8), deeper] {
            assert_eq!(splitting(&other), BlockSplitting::AtContentChanges);
        }
    }

    #[test]
    fn breaking_a_parameter_set_at_level_seven_leaves_its_own_tables() {
        let mut deeper = settings(7);
        deeper.search_log = Some(6);
        assert_eq!(deeper.frame_engine(LARGE_INPUT_BYTES), Strategy::Searching);
        let parameters = deeper.search_parameters(LARGE_INPUT_BYTES);
        assert_eq!(parameters.strategy, SearchStrategy::Lazy);
        assert_eq!(parameters.search_log, 6);
        assert_eq!(table_parameters(&deeper, LARGE_INPUT_BYTES), None);
    }

    #[test]
    fn inverse_the_frames_of_level_seven_are_read_back_at_every_size_class() {
        for line_count in [0, 1, 40, 1_500, 5_000, 12_000] {
            let input = log_lines(line_count);
            let frame = compress(&input, &options(7));
            let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, 1 << 20);
            assert_eq!(decompress(&frame, &limits, None).unwrap(), input);
        }
    }

    /// A caller that sets a value other than the level's gets the C library's row and its
    /// search: the own tables are not a base for the caller's parameters.
    #[test]
    fn breaking_a_parameter_the_caller_sets_leaves_the_own_tables() {
        let mut deeper = settings(5);
        deeper.search_log = Some(6);
        assert_eq!(deeper.frame_engine(LARGE_INPUT_BYTES), Strategy::Searching);
        let parameters = deeper.search_parameters(LARGE_INPUT_BYTES);
        assert_eq!(parameters.strategy, SearchStrategy::Greedy);
        assert_eq!(parameters.search_log, 6);
        assert_eq!(table_parameters(&deeper, LARGE_INPUT_BYTES), None);
    }

    /// The small sizes search two tables too, and so does level 7 on large inputs; the other
    /// searching levels keep their rows and trees.
    #[test]
    fn neutral_small_inputs_and_other_levels_keep_their_search() {
        for (level, input_bytes) in [
            (5, 4_000),
            (5, 16_384),
            (6, 4_000),
            (6, 65_536),
            (6, 131_072),
        ] {
            let engine = settings(level).frame_engine(input_bytes);
            assert_eq!(
                engine,
                Strategy::DoubleFast,
                "level {level}, {input_bytes} bytes"
            );
        }
        let level_seven = settings(7).frame_engine(LARGE_INPUT_BYTES);
        assert_eq!(level_seven, Strategy::DoubleFast);
        for level in 8..=22 {
            let engine = settings(level).frame_engine(LARGE_INPUT_BYTES);
            assert_eq!(engine, Strategy::Searching, "level {level}");
        }
    }

    #[test]
    fn inverse_the_frames_are_read_back_at_every_size_class() {
        for line_count in [0, 1, 40, 1_500, 5_000, 12_000] {
            let input = log_lines(line_count);
            for level in [5, 6] {
                let frame = compress(&input, &options(level));
                let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, 1 << 20);
                let read_back = decompress(&frame, &limits, None).unwrap();
                assert_eq!(read_back, input, "level {level}");
            }
        }
    }

    #[test]
    fn derived_the_middle_sizes_have_shorter_keys_and_their_own_tables() {
        for (level, input_bytes, long_log, short_log) in [
            (5, 200_000, 18, 18),
            (6, 200_000, 19, 18),
            (5, 100_000, 18, 17),
            (6, 100_000, 18, 17),
        ] {
            let parameters = table_parameters(&settings(level), input_bytes).unwrap();
            assert_eq!(parameters.long_log, Some(long_log));
            let short_table = ShortTable {
                log: short_log,
                key_bytes: 4,
            };
            let expected = ShortTableChoice::Fixed(short_table);
            assert_eq!(parameters.short_table, expected, "{input_bytes} bytes");
        }
    }

    /// `dfast` set by the caller at level 5 is the C library's: its row (chain log 18, hash
    /// log 19) and its first match.
    #[test]
    fn derived_the_dfast_strategy_set_reads_the_references_row() {
        let mut double_fast = settings(5);
        double_fast.strategy = Some(SearchStrategy::DoubleFast);
        let parameters = double_fast.fast_parameters(LARGE_WINDOW_BYTES, LARGE_INPUT_BYTES);
        assert_eq!(
            parameters.shortest_match_look,
            ShortestMatchLook::FirstMatch
        );
        assert_eq!(parameters.short_hash_log, 18);
        assert_eq!(parameters.long_hash_log, Some(19));
    }

    /// Each step from level 4 to level 7 writes smaller frames on text.
    #[test]
    fn derived_the_frames_shrink_from_level_four_to_level_seven() {
        let input = log_lines(20_000);
        let sizes: Vec<usize> = (4..=7)
            .map(|level| compress(&input, &options(level)).len())
            .collect();
        assert!(
            sizes.is_sorted_by(|lower, higher| lower > higher),
            "{sizes:?}"
        );
    }
}
