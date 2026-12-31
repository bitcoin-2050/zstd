// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The search of levels 1 to 7 and of the negative ones: one table of positions or two, no chain to
//! walk.
//!
//! The strategies are the C library's. Levels 1 and 2 have one table (`ZSTD_fast`), and so do the
//! negative levels, which leave out more positions the lower they are. Levels 3 and
//! 4 have two ("double fast", `ZSTD_dfast`): a long one keyed on 8 bytes is asked first, a short one
//! keyed on fewer next, and a match that only the short table finds is weighed against the long
//! table's one position on. Levels 5 and 6 have the same two and weigh every match against those of
//! the next positions, as the C library does over rows of positions, which take longer to search.
//! Level 7 does as level 6, and links each position to the one before it with the same eight bytes.
//! All try the last offset before their tables, put every position they look at in them, then a few
//! of each match.
//!
//! Nearly all the time goes to waiting: the next search starts where a match ends, which is known
//! once the slot, then the bytes it names, have been read. So the tables hold four bytes a position
//! ([`crate::position_table`]), and the short one is kept to what the first cache holds. What it
//! should be keyed on depends on the data: text loses little with a long key and searches faster,
//! machine code and samples find most of their matches with a short one. Each block says how the
//! next one is searched, by its share of literals ([`MatchSupply`]).
//!
//! Small frames of levels 1 to 4 have tables of their own, which are not emptied
//! ([`crate::small_tables`]).

use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

use crate::bits::on_32_bits;
use crate::block_literals::BlockLiterals;
use crate::dictionary_table::{
    ANY_SLOT_COUNT, AttachedPlaces, AttachedTable, DictionaryTables, LARGEST_LOG_ALONE,
    LARGEST_LOG_OF_TWO,
};
use crate::lazy_parser::{LAZY_PENALTY_QUARTER_BYTES, match_gain};
use crate::match_finder::{BlockParse, SlideError, check_slide};
use crate::match_length::{
    TWO_WORDS_BYTES, WORD_BYTES, equal_bytes, equal_bytes_before, equal_bytes_before_by_word,
    equal_bytes_of, half_word_at, pair_at, two_words_at, word_at,
};
use crate::position_table::{
    KeyedTable, LARGEST_SLOT_LOG, PositionTable, Slots, USUAL_POSITION_BITS, WIDE_POSITION_BITS,
};
use crate::recent_offsets::RecentOffsets;
use crate::sequences_encode::EncodedSequence;
use crate::shared::Arc;
use crate::small_tables::{FramePlaces, SmallLongTable, SmallShortTable, SmallTable, SmallTables};

/// The most slots of the short table of levels 1 to 3, in bits of index: 256 KiB of them.
pub(crate) const LARGEST_SHORT_LOG: u32 = 16;
/// 64 KiB of slots, which stay in the first cache with the bytes being read.
pub(crate) const LOG_IN_CACHE: u32 = 14;
/// Level 2's slots, 128 KiB.
const LEVEL_TWO_LOG: u32 = 15;
/// Level 4's short table, where neither text nor many literals call for another: 1 MiB of slots.
pub(crate) const LEVEL_FOUR_SHORT_LOG: u32 = 18;
/// The shortest repeat taken: 4 bytes, compared as one 32-bit word.
const REPEAT_BYTES: usize = 4;
/// The slots of a small frame's short table beside a dictionary.
const ATTACHED_SHORT_LOG: u32 = 12;
/// The bytes a long table is keyed on.
pub(crate) const LONG_KEY_BYTES: u32 = 8;
/// Positions a search takes at once.
const PAIR_POSITIONS: usize = 2;
/// A smaller block changes nothing: it tells little, and a stream flushed every few bytes would
/// empty the short table each time.
const SMALLEST_TELLING_BLOCK_BYTES: usize = 16 * 1024;
/// The most positions linked, in bits: 1 MiB of links.
const LARGEST_LINKS_LOG: u32 = 18;
/// After a block of so few literals, the next follows links: on the Silesia corpus at level 6, the
/// two files that repeat the most are 3 to 4 % smaller for it, and the others as fast. At 4 %,
/// text followed them too: 1 to 1.5 % smaller, and the level no faster than the C library's.
const RARE_LITERALS_PERCENT: usize = 2;
/// After such a block, level 7 compares each position with this many times more: the file of the
/// Silesia corpus that repeats the most is 4.3 % larger than the C library's frame without it, and
/// 2.5 % with it.
const MORE_COMPARED_AFTER_RARE_LITERALS: u32 = 4;
/// How many positions level 7 compares with each it looks on at. With one, a longer match found
/// along the links is kept where the next position has a longer one still, one link further: on lines
/// of a log, level 7 then writes more than level 6, which follows no link there.
const COMPARED_AT_NEXT_POSITIONS: u32 = 2;
/// Under this size, the parts of a block save less than 0.1 % of it.
const SMALLEST_BLOCK_WITH_PARTS_BYTES: usize = 16 * 1024 + 1;
/// The search leaves out one position more between two pairs per 256 literals since the last match,
/// or per 128 (`TableParameters::skip_strength`).
const SKIP_STRENGTH: u32 = 8;
const FASTER_SKIP_STRENGTH: u32 = 7;
/// Per 32 literals at the negative levels: 5 % less time than per 128 for frames 1 % larger.
const FASTEST_SKIP_STRENGTH: u32 = 5;
/// The first bytes of a position the short table is keyed on in frames of 16 KiB or less, as the
/// reference's, and the bits of its index.
pub(crate) const SMALLEST_FRAMES_KEY_BYTES: u32 = 4;
const SMALLEST_FRAMES_SHORT_LOG: u32 = 13;
/// The same in the other small frames: a longer key, which finds fewer matches and longer ones.
pub(crate) const SMALL_FRAMES_KEY_BYTES: u32 = 5;
const SMALL_FRAMES_SHORT_LOG: u32 = 14;
/// Level 1's key in frames of 16 KiB or less, then in those of 256 KiB or less: the C library's.
pub(crate) const LEVEL_ONE_SMALLEST_FRAMES_KEY_BYTES: u32 = 5;
pub(crate) const LEVEL_ONE_KEY_BYTES: u32 = 6;
/// The key of the negative levels on large inputs, one byte longer than the C library's: a tenth
/// less time than with its own, for frames 5 % larger in a table of as many slots.
const NEGATIVE_LEVELS_KEY_BYTES: u32 = 7;
/// The key of level 1 beside a dictionary.
pub(crate) const LONGEST_KEY_ALONE_BYTES: u32 = 7;
/// A frame no longer than this has tables that stay in the first cache with all its content.
pub(crate) const SHORT_FRAME_BYTES: usize = 64 * 1024;
/// The most a block holds (RFC 8878, 3.1.1.2.4).
const LARGEST_BLOCK_BYTES: usize = 128 * 1024;
/// A match this long is not weighed against others.
const LONGEST_WEIGHED_BYTES: usize = 32;
/// The levels that weigh matches index every second position of this many, after the first four of
/// a match: 0.9 % smaller frames for 9 to 10 % more cycles, where a third look at level 6 gives
/// half of that for twice the cycles.
const INDEXED_BYTES: usize = 28;
/// The same two limits at level 7, whose links find longer matches: with half of them, frames are
/// 0.1 % larger, and those of the file that repeats the most 1.4 %.
const LONGEST_WEIGHED_ALONG_LINKS_BYTES: usize = 64;
const INDEXED_ALONG_LINKS_BYTES: usize = 64;
/// One history position in this many is indexed for a job, as the other fast levels do.
const HISTORY_INDEXING_STEP: usize = 3;
/// Level 1's one table remembers few positions: past this many for each slot, the first ones of a
/// history are mostly written over before the job starts. With threads, level 1 takes 1.5 % less
/// time without them, for 0.02 % more bytes.
const HISTORY_POSITIONS_PER_SLOT: usize = 2;

/// How the search works on a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TableParameters {
    /// The largest distance back.
    pub(crate) window_bytes: usize,
    /// The bits of the long table's index, for a search that has one.
    pub(crate) long_log: Option<u32>,
    pub(crate) short_table: ShortTableChoice,
    pub(crate) looks_on: LooksOn,
}

/// Which matches are weighed against others one position on or more.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LooksOn {
    /// None: each is taken as it comes, and between two pairs of positions searched, this many are
    /// left out from the start (the negative levels).
    Nowhere { left_out_positions: usize },
    /// Those of the short table, against the long table's one position on, as the C library does:
    /// the longer is taken.
    FromShortMatches,
    /// Those of the long table too: frames 0.7 % smaller, for 4 to 5 % more cycles.
    FromEveryMatch,
    /// Every match, repeats too, against those that both tables have at the positions after it, by
    /// what each saves (`lazy_parser::match_gain`): the C library's lazy matching, over tables.
    AtNextPositions {
        /// Positions in a row without a better match, after which the best is taken.
        fruitless_looks: u32,
        /// How many earlier positions of its short key each position is compared with: the one of
        /// the slot, then those linked behind it.
        compared_positions: u32,
    },
    /// The same, over links between the positions of one long key, followed in every block and from
    /// the next positions too. Those of one short key lead to more positions for each longer match:
    /// with as many compared, frames were 0.4 % larger for as much time.
    AlongLongKeys {
        fruitless_looks: u32,
        compared_positions: u32,
    },
}

/// Which positions are linked, each to the one before it in its slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LinkedKeys {
    None,
    /// Those of the short table.
    Short,
    /// Those of the long table.
    Long,
}

/// The positions of a match that are put in the tables. Those the search looked at are there
/// already.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MatchIndexing {
    /// The third and the last but one, as the C library's fastest levels: with one table, more
    /// change large frames little.
    TwoPositions,
    /// The second and the last too: small frames are 0.3 to 0.5 % smaller, for 1 to 2 % more time.
    FourPositions,
    /// The second and the third in both tables, the last but one in the long one and the last in
    /// the short one: small frames are 0.4 % larger than with [`MatchIndexing::FivePositions`],
    /// which fills ten slots, for 4 % less time.
    FourPositionsInSixSlots,
    /// The second to the fourth and the last two, in both tables.
    FivePositions,
    /// Every second position of the start as well.
    FivePositionsThenEverySecond,
}

/// The tables of a search and how it uses them, fixed at compile time: the search of a level reads
/// nothing of the others.
trait Layout: Default {
    const HAS_LONG_TABLE: bool;
    /// The bits of the short table's index, where they are always the same.
    const SHORT_LOG: Option<u32>;
    /// Whether matches are weighed against those of the next positions.
    const WEIGHS_MATCHES: bool;
    const LINKED_KEYS: LinkedKeys = LinkedKeys::None;
    /// Whether the long table is asked for both positions of a pair, or for the first alone.
    const ASKS_LONG_TABLE_AT_BOTH: bool = Self::HAS_LONG_TABLE;
    /// Whether positions are left out from the start of a search (`LooksOn::Nowhere`).
    const LEAVES_POSITIONS_OUT: bool = false;
    /// A match this long is not weighed against others.
    const LONGEST_WEIGHED_BYTES: usize = LONGEST_WEIGHED_BYTES;
    /// How much of a match has every second position indexed, for an indexing that does it.
    const INDEXED_BYTES: usize = INDEXED_BYTES;
    /// The first bytes of a position the short table is keyed on, where they are always as many.
    const SHORT_KEY_BYTES: Option<u32> = None;
    /// Which positions of a match are put in the tables.
    const INDEXING: MatchIndexing;

    /// What the tables know `position` by.
    #[inline]
    fn place_of(&self, position: usize) -> usize {
        position
    }
}

/// A table of any number of slots: the history of a job is put in the table of its level.
#[derive(Default)]
struct OneTable;

impl Layout for OneTable {
    const INDEXING: MatchIndexing = MatchIndexing::FourPositions;
    const HAS_LONG_TABLE: bool = false;
    const SHORT_LOG: Option<u32> = None;
    const WEIGHS_MATCHES: bool = false;
}

/// Levels 1 and 2 in frames of more than 256 KiB, after a dictionary: a table with room for one position
/// more of each match, for frames 0.3 % smaller in as much time.
#[derive(Default)]
struct OneLargestTable;

impl Layout for OneLargestTable {
    const INDEXING: MatchIndexing = MatchIndexing::FivePositions;
    const HAS_LONG_TABLE: bool = false;
    const SHORT_LOG: Option<u32> = Some(LARGEST_SHORT_LOG);
    const WEIGHS_MATCHES: bool = false;
}

/// Level 2, but in frames of 32 KiB or less, and in those of 128 to 256 KiB: twice the slots of level 1,
/// and two positions more of each match.
#[derive(Default)]
struct OneTableOfLevelTwo;

impl Layout for OneTableOfLevelTwo {
    const INDEXING: MatchIndexing = MatchIndexing::FourPositions;
    const HAS_LONG_TABLE: bool = false;
    const SHORT_LOG: Option<u32> = Some(LEVEL_TWO_LOG);
    const WEIGHS_MATCHES: bool = false;
}

/// Level 1 with its usual table.
#[derive(Default)]
struct OneTableInCache;

impl Layout for OneTableInCache {
    const INDEXING: MatchIndexing = MatchIndexing::TwoPositions;
    const HAS_LONG_TABLE: bool = false;
    const SHORT_LOG: Option<u32> = Some(LOG_IN_CACHE);
    const WEIGHS_MATCHES: bool = false;
}

/// The negative levels in frames of more than 32 KiB.
#[derive(Default)]
struct OneTableApart;

impl Layout for OneTableApart {
    const INDEXING: MatchIndexing = MatchIndexing::TwoPositions;
    const HAS_LONG_TABLE: bool = false;
    const SHORT_LOG: Option<u32> = Some(LOG_IN_CACHE);
    const WEIGHS_MATCHES: bool = false;
    const LEAVES_POSITIONS_OUT: bool = true;
}

/// Level 1 in frames of 128 to 256 KiB, which would be 0.1 % larger than the C library's with two
/// positions of each match, and are 0.2 % smaller with four.
#[derive(Default)]
struct OneTableOfMiddleFrames;

impl Layout for OneTableOfMiddleFrames {
    const INDEXING: MatchIndexing = MatchIndexing::FourPositions;
    const HAS_LONG_TABLE: bool = false;
    const SHORT_LOG: Option<u32> = Some(LOG_IN_CACHE);
    const WEIGHS_MATCHES: bool = false;
}

/// Level 2 in frames of 32 to 128 KiB: the slots and the key of level 1, and three positions more of
/// each match, for frames 0.5 % smaller in 4 % more time.
#[derive(Default)]
struct OneTableOfFivePositions;

impl Layout for OneTableOfFivePositions {
    const INDEXING: MatchIndexing = MatchIndexing::FivePositions;
    const HAS_LONG_TABLE: bool = false;
    const SHORT_LOG: Option<u32> = Some(LOG_IN_CACHE);
    const WEIGHS_MATCHES: bool = false;
}

/// Levels 3 and 4.
#[derive(Default)]
struct TwoTables;

impl Layout for TwoTables {
    const INDEXING: MatchIndexing = MatchIndexing::FivePositions;
    const HAS_LONG_TABLE: bool = true;
    const SHORT_LOG: Option<u32> = None;
    const WEIGHS_MATCHES: bool = false;
}

/// Level 2 in frames of 128 to 256 KiB: both tables stay in the first cache.
#[derive(Default)]
struct TwoTablesInCache;

impl Layout for TwoTablesInCache {
    const INDEXING: MatchIndexing = MatchIndexing::FourPositionsInSixSlots;
    const HAS_LONG_TABLE: bool = true;
    const SHORT_LOG: Option<u32> = Some(LOG_IN_CACHE);
    const WEIGHS_MATCHES: bool = false;
}

/// Levels 3 and 4 in small frames.
#[derive(Default)]
struct TwoSmallTables<const SHORT_KEY_BYTES: u32> {
    /// The place of the first byte of the buffer ([`crate::small_tables`]).
    first_place: usize,
}

impl<const SHORT_KEY_BYTES: u32> Layout for TwoSmallTables<SHORT_KEY_BYTES> {
    const INDEXING: MatchIndexing = MatchIndexing::FourPositionsInSixSlots;
    const HAS_LONG_TABLE: bool = true;
    const SHORT_LOG: Option<u32> = None;
    const WEIGHS_MATCHES: bool = false;
    /// Messages of 300 to 1,000 bytes take 4 to 5 % less time, and frames are 0.1 % larger.
    const ASKS_LONG_TABLE_AT_BOTH: bool = false;
    const SHORT_KEY_BYTES: Option<u32> = Some(SHORT_KEY_BYTES);

    #[inline]
    fn place_of(&self, position: usize) -> usize {
        position.wrapping_add(self.first_place)
    }
}

/// The layouts of small frames.
trait SmallLayout: Layout {
    /// For a buffer whose first byte has the place `first_place`.
    fn starting_at(first_place: usize) -> Self;
}

impl<const SHORT_KEY_BYTES: u32> SmallLayout for TwoSmallTables<SHORT_KEY_BYTES> {
    fn starting_at(first_place: usize) -> Self {
        TwoSmallTables { first_place }
    }
}

/// Levels 1 and 2 in small frames.
#[derive(Default)]
struct OneSmallTable<const KEY_BYTES: u32> {
    first_place: usize,
}

impl<const KEY_BYTES: u32> Layout for OneSmallTable<KEY_BYTES> {
    const INDEXING: MatchIndexing = if KEY_BYTES <= LEVEL_ONE_SMALLEST_FRAMES_KEY_BYTES {
        MatchIndexing::FourPositions
    } else {
        MatchIndexing::TwoPositions
    };
    const HAS_LONG_TABLE: bool = false;
    const SHORT_LOG: Option<u32> = None;
    const WEIGHS_MATCHES: bool = false;
    const SHORT_KEY_BYTES: Option<u32> = Some(KEY_BYTES);

    #[inline]
    fn place_of(&self, position: usize) -> usize {
        position.wrapping_add(self.first_place)
    }
}

impl<const KEY_BYTES: u32> SmallLayout for OneSmallTable<KEY_BYTES> {
    fn starting_at(first_place: usize) -> Self {
        OneSmallTable { first_place }
    }
}

/// The negative levels in small frames.
#[derive(Default)]
struct OneSmallTableApart<const KEY_BYTES: u32> {
    first_place: usize,
}

impl<const KEY_BYTES: u32> Layout for OneSmallTableApart<KEY_BYTES> {
    const INDEXING: MatchIndexing = MatchIndexing::TwoPositions;
    const HAS_LONG_TABLE: bool = false;
    const SHORT_LOG: Option<u32> = None;
    const WEIGHS_MATCHES: bool = false;
    const SHORT_KEY_BYTES: Option<u32> = Some(KEY_BYTES);
    const LEAVES_POSITIONS_OUT: bool = true;

    #[inline]
    fn place_of(&self, position: usize) -> usize {
        position.wrapping_add(self.first_place)
    }
}

impl<const KEY_BYTES: u32> SmallLayout for OneSmallTableApart<KEY_BYTES> {
    fn starting_at(first_place: usize) -> Self {
        OneSmallTableApart { first_place }
    }
}

/// Levels 5 and 6.
#[derive(Default)]
struct TwoTablesWeighed;

impl Layout for TwoTablesWeighed {
    const INDEXING: MatchIndexing = MatchIndexing::FivePositionsThenEverySecond;
    const HAS_LONG_TABLE: bool = true;
    const SHORT_LOG: Option<u32> = None;
    const WEIGHS_MATCHES: bool = true;
}

/// Level 6, and small frames of level 5.
#[derive(Default)]
struct TwoTablesLinked;

impl Layout for TwoTablesLinked {
    const INDEXING: MatchIndexing = MatchIndexing::FivePositionsThenEverySecond;
    const HAS_LONG_TABLE: bool = true;
    const SHORT_LOG: Option<u32> = None;
    const WEIGHS_MATCHES: bool = true;
    const LINKED_KEYS: LinkedKeys = LinkedKeys::Short;
}

/// Level 7.
#[derive(Default)]
struct TwoTablesLinkedByLongKeys;

impl Layout for TwoTablesLinkedByLongKeys {
    const INDEXING: MatchIndexing = MatchIndexing::FivePositionsThenEverySecond;
    const HAS_LONG_TABLE: bool = true;
    const SHORT_LOG: Option<u32> = None;
    const WEIGHS_MATCHES: bool = true;
    const LINKED_KEYS: LinkedKeys = LinkedKeys::Long;
    const LONGEST_WEIGHED_BYTES: usize = LONGEST_WEIGHED_ALONG_LINKS_BYTES;
    const INDEXED_BYTES: usize = INDEXED_ALONG_LINKS_BYTES;
}

/// How the short table of each block is chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ShortTableChoice {
    /// The one of `tables` that suits the matches of the block before, its index held to
    /// `largest_log` bits.
    BySupply {
        tables: &'static SupplyTables,
        largest_log: u32,
    },
    /// The same for every block.
    Fixed(ShortTable),
    /// The same for every block too, of `2^LOG_IN_CACHE` slots keyed on as many bytes, where each match
    /// leaves five of its positions ([`OneTableOfFivePositions`]).
    InCache { key_bytes: u32 },
    /// That of a small frame, which has tables of its own ([`crate::small_tables`]) keyed on as
    /// many bytes. After a dictionary the frame uses the others, and this short table.
    OfSmallFrame(ShortTable),
}

/// A use of the short table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ShortTable {
    /// The bits of its index.
    pub(crate) log: u32,
    /// The first bytes of a position it is keyed on, 4 to 8.
    pub(crate) key_bytes: u32,
}

/// What the block before tells of the matches there are to find, by its share of literals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MatchSupply {
    /// No block was searched yet.
    Unknown,
    /// No block was searched but a dictionary's content, of which every position may be of use to
    /// a short message.
    Dictionary,
    /// Text, records, sources: matches are long, and a long key finds them.
    Plentiful,
    /// Searched as [`MatchSupply::Fewer`]: a block had as few literals as text, and the next one says
    /// whether it was alone ([`FewLiterals::Twice`]).
    MaybePlentiful,
    /// Programs: many matches are of 4 or 5 bytes.
    Fewer,
    /// Samples, or structures that hold drawn bytes: most positions are searched for nothing, and
    /// only a larger table remembers the few that repeat.
    Scarce,
}

/// The short table of each supply, and the shares of literals that tell one from another.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct SupplyTables {
    unknown: ShortTable,
    dictionary: ShortTable,
    plentiful: ShortTable,
    fewer: ShortTable,
    scarce: ShortTable,
    /// Matches are plenty up to this share of literals.
    plentiful_up_to: Share,
    /// How many blocks must have so few for the next to be searched as text.
    few_literals: FewLiterals,
    /// Above this one, they are scarce.
    fewer_up_to: Share,
}

/// The blocks of few literals it takes to go to the tables of text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FewLiterals {
    Once,
    /// Two in a row. One block in four of a picture made of slices has as few literals as text, and
    /// the next has more than ever with a long key: such a picture was 1.6 % larger with one.
    Twice,
}

/// A share of literals, in percent, between two supplies. It takes a larger one to go to a
/// shorter key than to stay with it, so that data between the two does not empty the short table
/// at every block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Share {
    to_leave: usize,
    to_come_back: usize,
}

impl SupplyTables {
    /// Level 3. 64 KiB of slots stay in the first cache, twice less leave room beside them.
    pub(crate) const BESIDE_A_LONG_TABLE: SupplyTables = SupplyTables {
        unknown: ShortTable::new(14, 5),
        dictionary: ShortTable::new(LARGEST_SHORT_LOG, 5),
        plentiful: ShortTable::new(13, 7),
        fewer: ShortTable::new(14, 4),
        scarce: ShortTable::new(LARGEST_SHORT_LOG, 4),
        plentiful_up_to: Share {
            to_leave: 13,
            to_come_back: 9,
        },
        few_literals: FewLiterals::Once,
        fewer_up_to: Share {
            to_leave: 50,
            to_come_back: 40,
        },
    };

    /// Level 4 on large inputs, beside a long table of 2^18 slots. Text is searched with a longer key,
    /// over slots that stay in the first cache: up to 11 % less time, for frames at most 2 % larger.
    /// The largest table serves the blocks that find the least: a picture that was 1 % larger than with
    /// the C library is 1 % smaller. To come back from it takes few literals, or that picture would
    /// empty its table at every other block.
    pub(crate) const BESIDE_A_LARGER_LONG_TABLE: SupplyTables = SupplyTables {
        unknown: ShortTable::new(LEVEL_FOUR_SHORT_LOG, 5),
        dictionary: ShortTable::new(LEVEL_FOUR_SHORT_LOG, 5),
        plentiful: ShortTable::new(LOG_IN_CACHE, 6),
        fewer: ShortTable::new(LEVEL_FOUR_SHORT_LOG, 5),
        scarce: ShortTable::new(LARGEST_SLOT_LOG, 5),
        plentiful_up_to: Share {
            to_leave: 15,
            to_come_back: 4,
        },
        few_literals: FewLiterals::Twice,
        fewer_up_to: Share {
            to_leave: 50,
            to_come_back: 5,
        },
    };

    /// Level 1, whose only table this is: a key of 7 bytes keeps the matches few, and long enough
    /// for the time each takes; one of 6 where they would be too few, past half of literals. It
    /// was taken past a third: 2 % more time, for frames 0.6 % smaller. The first block has the
    /// shorter key, for frames of 300 KB 0.6 % smaller.
    pub(crate) const ALONE: SupplyTables = SupplyTables {
        unknown: ShortTable::new(LOG_IN_CACHE, 6),
        dictionary: ShortTable::new(LARGEST_SHORT_LOG, 6),
        plentiful: ShortTable::new(LOG_IN_CACHE, 7),
        fewer: ShortTable::new(LOG_IN_CACHE, 6),
        scarce: ShortTable::new(LOG_IN_CACHE, 6),
        plentiful_up_to: Share {
            to_leave: 50,
            to_come_back: 25,
        },
        few_literals: FewLiterals::Once,
        fewer_up_to: Share {
            to_leave: 100,
            to_come_back: 100,
        },
    };

    /// Level 2: twice the slots of level 1, and as level 1 a shorter key where matches would be few.
    /// With twice as many again and a key of five bytes there, frames were 3.3 % smaller and took a
    /// fifth more time. After a dictionary, whose every position may be of use, the slots are twice as
    /// many.
    pub(crate) const ALONE_AND_LARGER: SupplyTables = SupplyTables {
        unknown: ShortTable::new(LEVEL_TWO_LOG, 6),
        dictionary: ShortTable::new(LARGEST_SHORT_LOG, 6),
        plentiful: ShortTable::new(LEVEL_TWO_LOG, 7),
        fewer: ShortTable::new(LEVEL_TWO_LOG, 6),
        scarce: ShortTable::new(LEVEL_TWO_LOG, 6),
        plentiful_up_to: Share {
            to_leave: 33,
            to_come_back: 16,
        },
        ..SupplyTables::ALONE
    };

    /// Levels -1 to -3, whose literals are written as they are: each byte a match leaves is a byte of
    /// the frame. The key is shorter where they are many, as in programs, and long again where nearly
    /// all are, since a shorter one finds nothing there either.
    pub(crate) const NEXT_TO_RAW_LITERALS: SupplyTables = SupplyTables {
        unknown: ShortTable::new(LOG_IN_CACHE, NEGATIVE_LEVELS_KEY_BYTES),
        dictionary: ShortTable::new(LOG_IN_CACHE, NEGATIVE_LEVELS_KEY_BYTES),
        plentiful: ShortTable::new(LOG_IN_CACHE, NEGATIVE_LEVELS_KEY_BYTES),
        fewer: ShortTable::new(LOG_IN_CACHE, 6),
        scarce: ShortTable::new(LOG_IN_CACHE, NEGATIVE_LEVELS_KEY_BYTES),
        plentiful_up_to: Share {
            to_leave: 50,
            to_come_back: 25,
        },
        few_literals: FewLiterals::Once,
        fewer_up_to: Share {
            to_leave: 95,
            to_come_back: 90,
        },
    };

    /// Levels 5 to 7 on large inputs: a key of four bytes where matches are scarce, as in
    /// pictures and programs, of five elsewhere. The shorter key brings the literals of a picture
    /// from 43 to 24 %: it is left under 14 %. The slots are as many as the level gives.
    pub(crate) const WEIGHED: SupplyTables = SupplyTables {
        unknown: ShortTable::new(LARGEST_SLOT_LOG, 5),
        dictionary: ShortTable::new(LARGEST_SLOT_LOG, 5),
        plentiful: ShortTable::new(LARGEST_SLOT_LOG, 5),
        fewer: ShortTable::new(LARGEST_SLOT_LOG, 5),
        scarce: ShortTable::new(LARGEST_SLOT_LOG, 4),
        plentiful_up_to: Share {
            to_leave: 13,
            to_come_back: 9,
        },
        few_literals: FewLiterals::Once,
        fewer_up_to: Share {
            to_leave: 36,
            to_come_back: 14,
        },
    };

    fn table_for(&self, supply: MatchSupply) -> ShortTable {
        match supply {
            MatchSupply::Unknown => self.unknown,
            MatchSupply::Dictionary => self.dictionary,
            MatchSupply::Plentiful => self.plentiful,
            MatchSupply::MaybePlentiful | MatchSupply::Fewer => self.fewer,
            MatchSupply::Scarce => self.scarce,
        }
    }

    /// What a block of `block_bytes` searched with `supply` tells of the next, `literal_bytes` of
    /// it being literals.
    fn supply_after(
        &self,
        supply: MatchSupply,
        literal_bytes: usize,
        block_bytes: usize,
    ) -> MatchSupply {
        if block_bytes < SMALLEST_TELLING_BLOCK_BYTES {
            return supply;
        }
        let literal_percent = literal_bytes.saturating_mul(100) / block_bytes;
        let most_when_fewer = match supply {
            MatchSupply::Scarce => self.fewer_up_to.to_come_back,
            MatchSupply::Unknown
            | MatchSupply::Dictionary
            | MatchSupply::Plentiful
            | MatchSupply::MaybePlentiful
            | MatchSupply::Fewer => self.fewer_up_to.to_leave,
        };
        let most_when_plentiful = match supply {
            MatchSupply::Plentiful => self.plentiful_up_to.to_leave,
            MatchSupply::Unknown
            | MatchSupply::Dictionary
            | MatchSupply::MaybePlentiful
            | MatchSupply::Fewer
            | MatchSupply::Scarce => self.plentiful_up_to.to_come_back,
        };
        let is_first_in_a_row =
            !matches!(supply, MatchSupply::Plentiful | MatchSupply::MaybePlentiful);
        if literal_percent > most_when_fewer {
            MatchSupply::Scarce
        } else if literal_percent > most_when_plentiful {
            MatchSupply::Fewer
        } else if self.few_literals == FewLiterals::Twice && is_first_in_a_row {
            MatchSupply::MaybePlentiful
        } else {
            MatchSupply::Plentiful
        }
    }
}

impl ShortTable {
    const fn new(log: u32, key_bytes: u32) -> ShortTable {
        ShortTable { log, key_bytes }
    }
}

/// The tables of the search, kept from frame to frame by a compressor.
#[derive(Debug, Default)]
pub(crate) struct SearchTables {
    short: Vec<u32>,
    long: Vec<u32>,
    /// How far back the position is that the linked slot of each of the last positions held before
    /// it, by the low bits of the position; 0 for none. Nothing of another frame is left there: a
    /// search would follow it.
    links: Vec<u32>,
    small: SmallTables,
}

/// A dictionary whose content is before a small frame, in tables of its own.
#[derive(Debug)]
struct AttachedDictionary {
    tables: Arc<DictionaryTables>,
    places: AttachedPlaces,
    content_bytes: usize,
}

impl AttachedDictionary {
    /// The slots of each of its tables, or [`ANY_SLOT_COUNT`] if they have not as many.
    fn slot_count(&self) -> usize {
        let short_count = self.tables.short.slot_count();
        let long = self.tables.long.as_ref();
        if long.is_some_and(|long| long.slot_count() != short_count) {
            return ANY_SLOT_COUNT;
        }
        short_count
    }
}

/// The slots of a dictionary's only table, where its content is long enough for the most it may have: half
/// of them at the levels where speed counts first.
const SLOTS_ALONE: usize = 1 << LARGEST_LOG_ALONE;
const HALF_OF_SLOTS_ALONE: usize = SLOTS_ALONE / 2;
/// Those of each of two tables.
const SLOTS_OF_TWO: usize = 1 << LARGEST_LOG_OF_TWO;

/// Which tables a message beside a dictionary is searched with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AttachedLayout {
    /// Levels 3 and 4.
    Two,
    /// Levels 1 and 2.
    One,
    /// The negative levels.
    OneApart,
}

/// The search of a message beside a dictionary whose tables have `SLOT_COUNT` slots.
type AttachedSearch<'block, Tables, const SHORT_KEY_BYTES: u32, const SLOT_COUNT: usize> =
    BlockSearch<
        'block,
        Tables,
        AttachedTable<
            'block,
            SmallShortTable<'block, ATTACHED_SHORT_LOG, SHORT_KEY_BYTES>,
            SHORT_KEY_BYTES,
            SLOT_COUNT,
        >,
        AttachedTable<'block, SmallLongTable<'block>, LONG_KEY_BYTES, SLOT_COUNT>,
    >;

/// Everything of a search but the input: what a stream sets aside between two buffers.
#[derive(Debug)]
pub(crate) struct TableSearchState {
    parameters: TableParameters,
    tables: SearchTables,
    supply: MatchSupply,
    /// Where the positions of a small frame are, if this is one.
    small_places: Option<FramePlaces>,
    /// The dictionary a small frame is searched beside, if any.
    attached: Option<AttachedDictionary>,
    /// Whether the last block that tells it had at most [`RARE_LITERALS_PERCENT`] of literals.
    has_rare_literals: bool,
}

impl TableSearchState {
    /// Whether the next block follows links. Followed everywhere they take a third more time; they
    /// pay where matches are everywhere, many for each position, which the block before tells. A
    /// frame of one block has none before it, and follows them.
    fn follows_links(&self) -> bool {
        let has_links = self.parameters.compared_positions() > 1;
        has_links && (self.has_rare_literals || self.parameters.window_bytes <= LARGEST_BLOCK_BYTES)
    }

    /// How many earlier positions of its linked key each position of the next block is compared
    /// with.
    fn compared_positions(&self) -> u32 {
        let compared_positions = self.parameters.compared_positions();
        if self.parameters.links_long_keys() && self.has_rare_literals {
            return compared_positions.saturating_mul(MORE_COMPARED_AFTER_RARE_LITERALS);
        }
        compared_positions
    }

    /// Whether this is a frame of more than one full block, too small for its short table to follow
    /// the matches, at level 1.
    fn is_middle_frame_of_level_one(&self) -> bool {
        let has_fixed_table = matches!(self.parameters.short_table, ShortTableChoice::Fixed(_));
        has_fixed_table
            && self.short_table().log == LOG_IN_CACHE
            && self.parameters.window_bytes > LARGEST_BLOCK_BYTES
    }

    /// The short table of the next block.
    fn short_table(&self) -> ShortTable {
        match self.parameters.short_table {
            ShortTableChoice::Fixed(short_table) | ShortTableChoice::OfSmallFrame(short_table) => {
                short_table
            }
            ShortTableChoice::InCache { key_bytes } => ShortTable::new(LOG_IN_CACHE, key_bytes),
            ShortTableChoice::BySupply {
                tables,
                largest_log,
            } => {
                let suited = tables.table_for(self.supply);
                ShortTable {
                    log: suited.log.min(largest_log),
                    ..suited
                }
            }
        }
    }

    /// Takes in what a block of `block_bytes` found. A table used another way starts empty: its
    /// slots would name positions of other keys.
    fn follow_supply(&mut self, literal_bytes: usize, block_bytes: usize) {
        let table_before = self.short_table();
        if let ShortTableChoice::BySupply { tables, .. } = self.parameters.short_table {
            self.supply = tables.supply_after(self.supply, literal_bytes, block_bytes);
        }
        if block_bytes >= SMALLEST_TELLING_BLOCK_BYTES {
            let literal_percent = literal_bytes.saturating_mul(100) / block_bytes;
            self.has_rare_literals = literal_percent <= RARE_LITERALS_PERCENT;
        }
        let table_after = self.short_table();
        if table_after != table_before {
            empty(&mut self.tables.short, table_after.log);
        }
    }

    /// Gives the tables back for the next frame.
    pub(crate) fn into_tables(self) -> SearchTables {
        self.tables
    }
}

/// The slots a search has filled, kept to start others from.
#[derive(Debug)]
pub(crate) struct TableIndex {
    short: Vec<u32>,
    long: Vec<u32>,
    links: Vec<u32>,
    supply: MatchSupply,
}

/// The search of one frame.
pub(crate) struct TableFinder<'input> {
    input: &'input [u8],
    state: TableSearchState,
}

/// `$work` on the search of a small frame, bound to `$search`, for the tables of its level and the
/// key of its size: each compiled apart.
// The formatter moves the lines of this body to the right each time it runs.
#[rustfmt::skip]
macro_rules! in_small_tables {
    ($made_by:ident, $finder:expr, $readable:expr, $searched:expr, $search:ident => $work:expr) => {{
        let long_log = $finder.state.parameters.long_log;
        let leaves_positions_out = $finder.state.parameters.leaves_positions_out();
        let short_key_bytes = $finder.state.short_table().key_bytes;
        match (long_log, short_key_bytes) {
            (None, ..=LEVEL_ONE_SMALLEST_FRAMES_KEY_BYTES) if leaves_positions_out => {
                let search = $finder.$made_by::<
                    OneSmallTableApart<LEVEL_ONE_SMALLEST_FRAMES_KEY_BYTES>,
                    LEVEL_ONE_SMALLEST_FRAMES_KEY_BYTES,
                    SMALL_FRAMES_SHORT_LOG,
                >($readable, $searched);
                if let Some($search) = search {
                    $work
                }
            }
            (None, ..=LEVEL_ONE_KEY_BYTES) if leaves_positions_out => {
                let search = $finder.$made_by::<
                    OneSmallTableApart<LEVEL_ONE_KEY_BYTES>,
                    LEVEL_ONE_KEY_BYTES,
                    SMALL_FRAMES_SHORT_LOG,
                >($readable, $searched);
                if let Some($search) = search {
                    $work
                }
            }
            (None, _) if leaves_positions_out => {
                let search = $finder.$made_by::<
                    OneSmallTableApart<NEGATIVE_LEVELS_KEY_BYTES>,
                    NEGATIVE_LEVELS_KEY_BYTES,
                    SMALL_FRAMES_SHORT_LOG,
                >($readable, $searched);
                if let Some($search) = search {
                    $work
                }
            }
            (None, ..=SMALLEST_FRAMES_KEY_BYTES) => {
                let search = $finder.$made_by::<
                    OneSmallTable<SMALLEST_FRAMES_KEY_BYTES>,
                    SMALLEST_FRAMES_KEY_BYTES,
                    SMALL_FRAMES_SHORT_LOG,
                >($readable, $searched);
                if let Some($search) = search {
                    $work
                }
            }
            (None, ..=LEVEL_ONE_SMALLEST_FRAMES_KEY_BYTES) => {
                let search = $finder.$made_by::<
                    OneSmallTable<LEVEL_ONE_SMALLEST_FRAMES_KEY_BYTES>,
                    LEVEL_ONE_SMALLEST_FRAMES_KEY_BYTES,
                    SMALL_FRAMES_SHORT_LOG,
                >($readable, $searched);
                if let Some($search) = search {
                    $work
                }
            }
            (None, LONGEST_KEY_ALONE_BYTES..) => {
                let search = $finder.$made_by::<
                    OneSmallTable<LONGEST_KEY_ALONE_BYTES>,
                    LONGEST_KEY_ALONE_BYTES,
                    SMALL_FRAMES_SHORT_LOG,
                >($readable, $searched);
                if let Some($search) = search {
                    $work
                }
            }
            (None, _) => {
                let search = $finder.$made_by::<
                    OneSmallTable<LEVEL_ONE_KEY_BYTES>,
                    LEVEL_ONE_KEY_BYTES,
                    SMALL_FRAMES_SHORT_LOG,
                >($readable, $searched);
                if let Some($search) = search {
                    $work
                }
            }
            (Some(_), ..=SMALLEST_FRAMES_KEY_BYTES) => {
                let search = $finder.$made_by::<
                    TwoSmallTables<SMALLEST_FRAMES_KEY_BYTES>,
                    SMALLEST_FRAMES_KEY_BYTES,
                    SMALLEST_FRAMES_SHORT_LOG,
                >($readable, $searched);
                if let Some($search) = search {
                    $work
                }
            }
            (Some(_), _) => {
                let search = $finder.$made_by::<
                    TwoSmallTables<SMALL_FRAMES_KEY_BYTES>,
                    SMALL_FRAMES_KEY_BYTES,
                    SMALL_FRAMES_SHORT_LOG,
                >($readable, $searched);
                if let Some($search) = search {
                    $work
                }
            }
        }
    }};
}

impl<'input> TableFinder<'input> {
    /// A search over `tables`, their slots emptied. An empty slot names position 0, which is
    /// compared as any other before a match is taken.
    pub(crate) fn with_tables(
        input: &'input [u8],
        parameters: TableParameters,
        tables: SearchTables,
    ) -> TableFinder<'input> {
        TableFinder::starting(input, parameters, tables, MatchSupply::Unknown)
    }

    /// A search over `tables`, emptied, whose input starts with the content of a dictionary.
    pub(crate) fn before_dictionary(
        input: &'input [u8],
        parameters: TableParameters,
        tables: SearchTables,
    ) -> TableFinder<'input> {
        TableFinder::starting(input, parameters, tables, MatchSupply::Dictionary)
    }

    fn starting(
        input: &'input [u8],
        parameters: TableParameters,
        mut tables: SearchTables,
        supply: MatchSupply,
    ) -> TableFinder<'input> {
        let is_small_frame = matches!(parameters.short_table, ShortTableChoice::OfSmallFrame(_));
        let has_small_tables = is_small_frame && supply == MatchSupply::Unknown;
        let mut state = TableSearchState {
            parameters,
            small_places: has_small_tables.then(|| tables.small.start_frame()),
            attached: None,
            tables,
            supply,
            has_rare_literals: false,
        };
        if has_small_tables {
            return TableFinder { input, state };
        }
        empty(&mut state.tables.long, parameters.long_log.unwrap_or(0));
        let short_table = state.short_table();
        empty(&mut state.tables.short, short_table.log);
        empty(&mut state.tables.links, state.parameters.links_log());
        TableFinder { input, state }
    }

    /// A search that starts where the one `index` was kept from stood.
    pub(crate) fn with_index(
        input: &'input [u8],
        parameters: TableParameters,
        mut tables: SearchTables,
        index: &TableIndex,
    ) -> TableFinder<'input> {
        fill(&mut tables.short, &index.short);
        fill(&mut tables.long, &index.long);
        fill(&mut tables.links, &index.links);
        let state = TableSearchState {
            parameters,
            tables,
            supply: index.supply,
            small_places: None,
            attached: None,
            has_rare_literals: false,
        };
        TableFinder { input, state }
    }

    /// A search of a small frame, whose `parameters` are for it alone, after `content_bytes` of a
    /// dictionary that has its own `dictionary` tables.
    pub(crate) fn beside_dictionary(
        input: &'input [u8],
        parameters: TableParameters,
        mut tables: SearchTables,
        dictionary: Arc<DictionaryTables>,
        content_bytes: usize,
    ) -> TableFinder<'input> {
        let small_places = tables.small.start_frame_after(content_bytes);
        let content = on_32_bits(small_places.first());
        let attached = AttachedDictionary {
            tables: dictionary,
            places: AttachedPlaces {
                content,
                message: content.wrapping_add(on_32_bits(content_bytes)),
            },
            content_bytes,
        };
        let state = TableSearchState {
            parameters,
            tables,
            supply: MatchSupply::Unknown,
            small_places: Some(small_places),
            attached: Some(attached),
            has_rare_literals: false,
        };
        TableFinder { input, state }
    }

    /// A copy of the slots in use.
    pub(crate) fn index(&self) -> TableIndex {
        let tables = &self.state.tables;
        let used = |slots: &[u32], log: u32| slots.iter().take(1 << log).copied().collect();
        TableIndex {
            short: used(&tables.short, self.state.short_table().log),
            long: used(&tables.long, self.state.parameters.long_log.unwrap_or(0)),
            links: used(&tables.links, self.state.parameters.links_log()),
            supply: self.state.supply,
        }
    }

    /// Whether the parse of a block is cut into its cheapest parts.
    pub(crate) fn has_cheaper_parts(&self) -> bool {
        self.state.parameters.has_cheaper_parts()
    }

    /// Sets the search aside until the next buffer.
    pub(crate) fn suspend(self) -> TableSearchState {
        self.state
    }

    /// A search set aside, over the stream's current buffer.
    pub(crate) fn resume(input: &'input [u8], state: TableSearchState) -> TableFinder<'input> {
        TableFinder { input, state }
    }

    /// Follows the stream's buffer, about to lose its first `removed_bytes` bytes.
    ///
    /// # Errors
    ///
    /// [`SlideError::PastIndexedPositions`] when the buffer holds fewer; nothing is changed then.
    pub(crate) fn slide(&mut self, removed_bytes: usize) -> Result<(), SlideError> {
        check_slide(removed_bytes, 1, self.input.len())?;
        if let Some(places) = &mut self.state.small_places {
            places.slide(removed_bytes);
            return Ok(());
        }
        let is_wide = self.has_wide_window();
        let short_log = self.state.short_table().log;
        let long_log = self.state.parameters.long_log.unwrap_or(0);
        let links_log = self.state.parameters.links_log();
        let SearchTables {
            short, long, links, ..
        } = &mut self.state.tables;
        // The links stay true, each found by the low bits its position has from now on.
        if let Some(used) = links.get_mut(..1 << links_log) {
            used.rotate_left(removed_bytes & (used.len() - 1));
        }
        for (slots, log) in [(short, short_log), (long, long_log)] {
            let used = slots.get_mut(..1 << log).unwrap_or_default();
            if is_wide {
                PositionTable::<WIDE_POSITION_BITS>::slide(used, removed_bytes);
            } else {
                PositionTable::<USUAL_POSITION_BITS>::slide(used, removed_bytes);
            }
        }
        Ok(())
    }

    /// Parses `input[start..end]` into sequences, `repeat_offsets` changed as the decoder will
    /// change them; `parse` is emptied first.
    pub(crate) fn parse_block_into(
        &mut self,
        start: usize,
        end: usize,
        repeat_offsets: &mut [u32; 3],
        parse: &mut BlockParse,
    ) {
        self.parse_dictionary_into(start, end, repeat_offsets, parse);
        let block_bytes = end.saturating_sub(start);
        self.state.follow_supply(parse.literals.len(), block_bytes);
    }

    /// Parses a part of a dictionary's content, to index it: it tells nothing of the matches of
    /// the message, and the short table keeps all it holds.
    pub(crate) fn parse_dictionary_into(
        &mut self,
        start: usize,
        end: usize,
        repeat_offsets: &mut [u32; 3],
        parse: &mut BlockParse,
    ) {
        parse.clear();
        if self.state.attached.is_some() {
            self.parse_attached_block(start, end, repeat_offsets, parse);
        } else if self.state.small_places.is_some() {
            self.parse_small_block(start, end, repeat_offsets, parse);
        } else if self.has_wide_window() {
            self.parse_block::<WIDE_POSITION_BITS>(start, end, repeat_offsets, parse);
        } else {
            self.parse_block::<USUAL_POSITION_BITS>(start, end, repeat_offsets, parse);
        }
    }

    fn parse_small_block(
        &mut self,
        start: usize,
        end: usize,
        repeat_offsets: &mut [u32; 3],
        parse: &mut BlockParse,
    ) {
        let readable = self.input.get(..end).unwrap_or(self.input);
        let searched = start..readable.len();
        in_small_tables!(small_search, self, readable, searched, search => {
            search.parse(start, repeat_offsets, parse);
        });
    }

    /// As [`TableFinder::parse_small_block`], beside a dictionary: by a search of its own where the
    /// dictionary is long enough for its tables to have all the slots they may.
    fn parse_attached_block(
        &mut self,
        start: usize,
        end: usize,
        repeat_offsets: &mut [u32; 3],
        parse: &mut BlockParse,
    ) {
        const KEY: u32 = LONGEST_KEY_ALONE_BYTES;
        const KEY_OF_TWO: u32 = SMALL_FRAMES_KEY_BYTES;
        const HALF: usize = HALF_OF_SLOTS_ALONE;
        let parse_counted = match (
            self.layout_beside_a_dictionary(),
            self.attached_slot_count(),
        ) {
            (AttachedLayout::Two, SLOTS_OF_TWO) => {
                Self::parse_counted_block::<TwoSmallTables<KEY_OF_TWO>, KEY_OF_TWO, SLOTS_OF_TWO>
            }
            (AttachedLayout::One, HALF) => {
                Self::parse_counted_block::<OneSmallTable<KEY>, KEY, HALF>
            }
            (AttachedLayout::One, SLOTS_ALONE) => {
                Self::parse_counted_block::<OneSmallTable<KEY>, KEY, SLOTS_ALONE>
            }
            (AttachedLayout::OneApart, HALF) => {
                Self::parse_counted_block::<OneSmallTableApart<KEY>, KEY, HALF>
            }
            (AttachedLayout::OneApart, SLOTS_ALONE) => {
                Self::parse_counted_block::<OneSmallTableApart<KEY>, KEY, SLOTS_ALONE>
            }
            _ => Self::parse_uncounted_block,
        };
        parse_counted(self, start, end, repeat_offsets, parse);
    }

    fn layout_beside_a_dictionary(&self) -> AttachedLayout {
        if self.state.parameters.long_log.is_some() {
            AttachedLayout::Two
        } else if self.state.parameters.leaves_positions_out() {
            AttachedLayout::OneApart
        } else {
            AttachedLayout::One
        }
    }

    fn attached_slot_count(&self) -> usize {
        let attached = self.state.attached.as_ref();
        attached.map_or(ANY_SLOT_COUNT, AttachedDictionary::slot_count)
    }

    /// Beside a dictionary whose tables have `SLOT_COUNT` slots each.
    fn parse_counted_block<
        Tables: SmallLayout,
        const SHORT_KEY_BYTES: u32,
        const SLOT_COUNT: usize,
    >(
        &mut self,
        start: usize,
        end: usize,
        repeat_offsets: &mut [u32; 3],
        parse: &mut BlockParse,
    ) {
        let readable = self.input.get(..end).unwrap_or(self.input);
        let searched = start..readable.len();
        let search =
            self.attached_search_of::<Tables, SHORT_KEY_BYTES, SLOT_COUNT>(readable, searched);
        if let Some(search) = search {
            search.parse(start, repeat_offsets, parse);
        }
    }

    /// Beside a dictionary whose tables have any number of slots.
    fn parse_uncounted_block(
        &mut self,
        start: usize,
        end: usize,
        repeat_offsets: &mut [u32; 3],
        parse: &mut BlockParse,
    ) {
        let readable = self.input.get(..end).unwrap_or(self.input);
        let searched = start..readable.len();
        in_small_tables!(attached_search, self, readable, searched, search => {
            search.parse(start, repeat_offsets, parse);
        });
    }

    fn parse_block<const POSITION_BITS: u32>(
        &mut self,
        start: usize,
        end: usize,
        repeat_offsets: &mut [u32; 3],
        parse: &mut BlockParse,
    ) {
        let readable = self.input.get(..end).unwrap_or(self.input);
        let TableParameters {
            long_log, looks_on, ..
        } = self.state.parameters;
        match (long_log, looks_on) {
            (None, _) => {
                self.parse_over_one_table::<POSITION_BITS>(readable, start, repeat_offsets, parse);
            }
            (Some(LOG_IN_CACHE), LooksOn::FromShortMatches)
                if self.state.short_table().log == LOG_IN_CACHE =>
            {
                self.parse_over::<TwoTablesInCache, POSITION_BITS>(
                    readable,
                    start,
                    repeat_offsets,
                    parse,
                );
            }
            (
                Some(_),
                LooksOn::Nowhere { .. } | LooksOn::FromShortMatches | LooksOn::FromEveryMatch,
            ) => {
                self.parse_over::<TwoTables, POSITION_BITS>(readable, start, repeat_offsets, parse);
            }
            (Some(_), LooksOn::AtNextPositions { .. } | LooksOn::AlongLongKeys { .. }) => {
                self.parse_weighed_block::<POSITION_BITS>(readable, start, repeat_offsets, parse);
            }
        }
    }

    /// The levels of one table, by its slots where they are always as many.
    fn parse_over_one_table<const POSITION_BITS: u32>(
        &mut self,
        readable: &[u8],
        start: usize,
        repeat_offsets: &mut [u32; 3],
        parse: &mut BlockParse,
    ) {
        let parse_block = if self.state.parameters.leaves_positions_out() {
            TableFinder::parse_over::<OneTableApart, POSITION_BITS>
        } else if self.state.is_middle_frame_of_level_one() {
            TableFinder::parse_over::<OneTableOfMiddleFrames, POSITION_BITS>
        } else if matches!(
            self.state.parameters.short_table,
            ShortTableChoice::InCache { .. }
        ) {
            TableFinder::parse_over::<OneTableOfFivePositions, POSITION_BITS>
        } else {
            match self.state.short_table().log {
                LOG_IN_CACHE => TableFinder::parse_over::<OneTableInCache, POSITION_BITS>,
                LEVEL_TWO_LOG => TableFinder::parse_over::<OneTableOfLevelTwo, POSITION_BITS>,
                LARGEST_SHORT_LOG => TableFinder::parse_over::<OneLargestTable, POSITION_BITS>,
                _ => TableFinder::parse_over::<OneTable, POSITION_BITS>,
            }
        };
        parse_block(self, readable, start, repeat_offsets, parse);
    }

    /// The levels that weigh their matches, by the links they follow in this block.
    fn parse_weighed_block<const POSITION_BITS: u32>(
        &mut self,
        readable: &[u8],
        start: usize,
        repeat_offsets: &mut [u32; 3],
        parse: &mut BlockParse,
    ) {
        if self.state.parameters.links_long_keys() {
            self.parse_over::<TwoTablesLinkedByLongKeys, POSITION_BITS>(
                readable,
                start,
                repeat_offsets,
                parse,
            );
        } else if self.state.follows_links() {
            self.parse_over::<TwoTablesLinked, POSITION_BITS>(
                readable,
                start,
                repeat_offsets,
                parse,
            );
        } else {
            self.parse_over::<TwoTablesWeighed, POSITION_BITS>(
                readable,
                start,
                repeat_offsets,
                parse,
            );
        }
    }

    /// Parses the block of `readable` from `start` on with the search of one layout.
    fn parse_over<Tables: Layout, const POSITION_BITS: u32>(
        &mut self,
        readable: &[u8],
        start: usize,
        repeat_offsets: &mut [u32; 3],
        parse: &mut BlockParse,
    ) {
        if let Some(search) = self.block_search::<Tables, POSITION_BITS>(readable) {
            search.parse(start, repeat_offsets, parse);
        }
    }

    /// Whether a distance of the window needs more bits than a usual slot keeps.
    fn has_wide_window(&self) -> bool {
        self.state.parameters.window_bytes > 1 << USUAL_POSITION_BITS
    }

    fn block_search<'block, Tables: Layout, const POSITION_BITS: u32>(
        &'block mut self,
        readable: &'block [u8],
    ) -> Option<
        BlockSearch<
            'block,
            Tables,
            PositionTable<'block, POSITION_BITS>,
            PositionTable<'block, POSITION_BITS>,
        >,
    > {
        let ShortTable { log, key_bytes } = self.state.short_table();
        let compared_positions = self.state.compared_positions();
        let parameters = self.state.parameters;
        let SearchTables {
            short, long, links, ..
        } = &mut self.state.tables;
        let short_slots: &mut Slots = short.first_chunk_mut()?;
        let long_slots: &mut Slots = long.first_chunk_mut()?;
        Some(BlockSearch {
            readable,
            short: PositionTable::new(short_slots, log).keyed_on(key_bytes),
            long: PositionTable::new(long_slots, parameters.long_log.unwrap_or(0)),
            short_key_shift: u64::BITS - u8::BITS * key_bytes,
            links: links.get_mut(..1 << parameters.links_log())?,
            looks_on: parameters.looks_on,
            compared_positions,
            window_bytes: parameters.window_bytes,
            skip_strength: parameters.skip_strength(),
            layout: Tables::default(),
        })
    }

    /// The search of `searched`, a part of a small frame that ends `readable`.
    fn small_search<
        'block,
        Tables: SmallLayout,
        const SHORT_KEY_BYTES: u32,
        const SHORT_LOG: u32,
    >(
        &'block mut self,
        readable: &'block [u8],
        searched: Range<usize>,
    ) -> Option<
        BlockSearch<
            'block,
            Tables,
            SmallShortTable<'block, SHORT_LOG, SHORT_KEY_BYTES>,
            SmallLongTable<'block>,
        >,
    > {
        let parameters = self.state.parameters;
        let places = self.state.small_places.as_mut()?;
        let (short_slots, long_slots) = self.state.tables.small.slots_for(&searched, places)?;
        Some(BlockSearch {
            readable,
            short: SmallTable::new(short_slots),
            long: SmallTable::new(long_slots),
            short_key_shift: u64::BITS - u8::BITS * SHORT_KEY_BYTES,
            links: &mut [],
            looks_on: parameters.looks_on,
            compared_positions: parameters.compared_positions(),
            window_bytes: parameters.window_bytes,
            skip_strength: parameters.skip_strength(),
            layout: Tables::starting_at(places.first()),
        })
    }

    /// The search of `searched`, a part of a small frame that ends `readable`, beside a dictionary: the
    /// frame's own short table has fewer slots than those of the frames alone, which `_SHORT_LOG` is
    /// for. They stay in the first cache with the dictionary's: 2 to 4 % less time up to 4 KB, for frames 1 %
    /// larger at 30.
    fn attached_search<
        'block,
        Tables: SmallLayout,
        const SHORT_KEY_BYTES: u32,
        const _SHORT_LOG: u32,
    >(
        &'block mut self,
        readable: &'block [u8],
        searched: Range<usize>,
    ) -> Option<AttachedSearch<'block, Tables, SHORT_KEY_BYTES, ANY_SLOT_COUNT>> {
        self.attached_search_of(readable, searched)
    }

    /// [`TableFinder::attached_search`], for the tables of a dictionary that have `SLOT_COUNT` slots each.
    fn attached_search_of<
        'block,
        Tables: SmallLayout,
        const SHORT_KEY_BYTES: u32,
        const SLOT_COUNT: usize,
    >(
        &'block mut self,
        readable: &'block [u8],
        searched: Range<usize>,
    ) -> Option<AttachedSearch<'block, Tables, SHORT_KEY_BYTES, SLOT_COUNT>> {
        let parameters = self.state.parameters;
        let AttachedDictionary {
            tables: dictionary,
            places: attached_places,
            content_bytes,
        } = self.state.attached.as_ref()?;
        let places = self.state.small_places.as_mut()?;
        let (short_slots, long_slots) = self.state.tables.small.slots_for(&searched, places)?;
        // A search of one table reads nothing of the long ones.
        let long_dictionary = dictionary.long.as_ref().unwrap_or(&dictionary.short);
        Some(BlockSearch {
            readable,
            short: AttachedTable::of_slot_count(
                SmallTable::new(short_slots),
                &dictionary.short,
                *attached_places,
            )?,
            long: AttachedTable::of_slot_count(
                SmallTable::new(long_slots),
                long_dictionary,
                *attached_places,
            )?,
            short_key_shift: u64::BITS - u8::BITS * SHORT_KEY_BYTES,
            links: &mut [],
            looks_on: parameters.looks_on,
            compared_positions: parameters.compared_positions(),
            window_bytes: parameters.window_bytes.saturating_add(*content_bytes),
            skip_strength: parameters.skip_strength(),
            layout: Tables::starting_at(places.first()),
        })
    }

    /// Indexes one position in [`HISTORY_INDEXING_STEP`] before `history_end`: a job finds matches
    /// in its history, and writes no sequence for it.
    pub(crate) fn index_history(&mut self, history_end: usize) {
        let history_start = history_end.saturating_sub(self.remembered_history_bytes());
        self.index_every(HISTORY_INDEXING_STEP, history_start..history_end);
    }

    /// How far back a history is worth indexing.
    fn remembered_history_bytes(&self) -> usize {
        if self.state.parameters.long_log.is_some() {
            return usize::MAX;
        }
        let slot_count = 1_usize << self.state.short_table().log;
        HISTORY_INDEXING_STEP * HISTORY_POSITIONS_PER_SLOT * slot_count
    }

    /// Indexes one in `step` of the positions of `range`, without a search from any.
    pub(crate) fn index_every(&mut self, step: usize, range: Range<usize>) {
        let positions = range.clone().step_by(step);
        if self.state.small_places.is_some() {
            self.index_in_small_tables(range, positions);
        } else if self.has_wide_window() {
            self.index_in_slots_of::<WIDE_POSITION_BITS>(positions);
        } else {
            self.index_in_slots_of::<USUAL_POSITION_BITS>(positions);
        }
    }

    fn index_in_small_tables(
        &mut self,
        range: Range<usize>,
        positions: impl Iterator<Item = usize>,
    ) {
        let input = self.input;
        in_small_tables!(small_search, self, input, range, search => {
            let mut indexing = search;
            indexing.index_each(positions);
        });
    }

    fn index_in_slots_of<const POSITION_BITS: u32>(
        &mut self,
        positions: impl Iterator<Item = usize>,
    ) {
        let input = self.input;
        if self.state.parameters.long_log.is_some() {
            if let Some(mut search) = self.block_search::<TwoTables, POSITION_BITS>(input) {
                search.index_each(positions);
            }
        } else if let Some(mut search) = self.block_search::<OneTable, POSITION_BITS>(input) {
            search.index_each(positions);
        }
    }
}

/// Gives `slots` their capacity (once: the system hands the memory over untouched) and empties the
/// first `2^log`.
fn empty(slots: &mut Vec<u32>, log: u32) {
    if slots.len() != 1 << LARGEST_SLOT_LOG {
        *slots = vec![0; 1 << LARGEST_SLOT_LOG];
        return;
    }
    if let Some(used) = slots.get_mut(..1 << log) {
        used.fill(0);
    }
}

/// Puts `kept` at the start of `slots`, given their capacity.
fn fill(slots: &mut Vec<u32>, kept: &[u32]) {
    if slots.len() != 1 << LARGEST_SLOT_LOG {
        *slots = vec![0; 1 << LARGEST_SLOT_LOG];
    }
    if let Some(used) = slots.get_mut(..kept.len()) {
        used.copy_from_slice(kept);
    }
}

impl TableParameters {
    /// Leaving out more positions among literals is faster on data that does not compress, and made
    /// blocks of Bitcoin transactions, which are half hashes and signatures, up to 15 % larger.
    /// Level 1 leaves them out twice as fast as the others, and so does level 3 in short frames:
    /// 0.1 to 0.2 % larger for 2 % less time.
    fn skip_strength(&self) -> u32 {
        let is_short_frame = self.window_bytes <= SHORT_FRAME_BYTES;
        match (self.long_log, self.looks_on) {
            (None, _) | (Some(LOG_IN_CACHE), LooksOn::FromShortMatches) => FASTER_SKIP_STRENGTH,
            (Some(_), LooksOn::FromShortMatches) if is_short_frame => FASTER_SKIP_STRENGTH,
            (Some(_), _) => SKIP_STRENGTH,
        }
    }

    /// How many earlier positions of its linked key a position is compared with.
    fn compared_positions(&self) -> u32 {
        match self.looks_on {
            LooksOn::Nowhere { .. } | LooksOn::FromShortMatches | LooksOn::FromEveryMatch => 1,
            LooksOn::AtNextPositions {
                compared_positions, ..
            }
            | LooksOn::AlongLongKeys {
                compared_positions, ..
            } => compared_positions,
        }
    }

    /// Whether a search leaves positions out from its start, as at the negative levels.
    pub(crate) fn leaves_positions_out(&self) -> bool {
        matches!(self.looks_on, LooksOn::Nowhere { .. })
    }

    /// Whether positions are linked by their long key, as at level 7.
    fn links_long_keys(&self) -> bool {
        matches!(self.looks_on, LooksOn::AlongLongKeys { .. })
    }

    /// Whether a parsed block is worth cutting into its cheapest parts: where a frame is one block
    /// that no other announces, and long enough to have parts; at level 7, in every longer frame
    /// too, for 0.3 % smaller ones.
    fn has_cheaper_parts(&self) -> bool {
        if self.links_long_keys() {
            return self.window_bytes >= SMALLEST_BLOCK_WITH_PARTS_BYTES;
        }
        let is_one_long_block =
            (SMALLEST_BLOCK_WITH_PARTS_BYTES..=LARGEST_BLOCK_BYTES).contains(&self.window_bytes);
        self.compared_positions() > 1 && is_one_long_block
    }

    /// The bits of the index of the links: one for each of the last positions, as far back as the
    /// window or [`LARGEST_LINKS_LOG`].
    fn links_log(&self) -> u32 {
        if self.compared_positions() <= 1 {
            return 0;
        }
        let window_log = self.window_bytes.max(1).next_power_of_two().ilog2();
        window_log.min(LARGEST_LINKS_LOG)
    }
}

/// Where a search stopped, before the match is measured.
#[derive(Clone, Copy)]
enum Hit {
    /// Four bytes agree with those `offset` back.
    Repeat { position: usize, offset: usize },
    /// The long table's candidate, whose first eight bytes agree.
    Long { position: usize, candidate: usize },
    /// The short table's candidate, whose key agrees; `difference` is what its first eight bytes
    /// differ by.
    Short {
        position: usize,
        candidate: usize,
        difference: u64,
    },
}

impl Hit {
    fn position(self) -> usize {
        match self {
            Hit::Repeat { position, .. }
            | Hit::Long { position, .. }
            | Hit::Short { position, .. } => position,
        }
    }
}

/// A match measured both ways.
#[derive(Clone, Copy)]
struct Match {
    start: usize,
    length: usize,
    offset: usize,
    /// Where the next search starts: known before the start, which waits for the bytes counted
    /// backwards.
    end: usize,
}

/// Which candidates a position is compared with along the links.
#[derive(Clone, Copy)]
struct LinkWalk {
    /// The first of them, whose first eight bytes agree.
    nearest: usize,
    /// How many there are at most, the nearest among them.
    compared_positions: u32,
    /// Those behind the nearest are taken for a longer match than this only.
    outdone_bytes: usize,
}

/// Nearly every run of literals is shorter: this many bytes are copied whatever its length, which
/// spares the processor a guess.
const COPIED_AT_ONCE: usize = 32;

/// The literals of a block, copied one run after the other into room for all its bytes.
struct LiteralRuns<'literals> {
    room: &'literals mut [u8],
    written_bytes: usize,
}

impl LiteralRuns<'_> {
    /// Runs written in `room`, made long enough for a block of `block_bytes`.
    fn over(literals: &mut BlockLiterals, block_bytes: usize) -> LiteralRuns<'_> {
        let needed_bytes = block_bytes.saturating_add(COPIED_AT_ONCE);
        LiteralRuns {
            room: literals.room(needed_bytes),
            written_bytes: 0,
        }
    }

    /// Copies `input[start..start + length]` after the runs before it.
    #[expect(
        clippy::inline_always,
        reason = "inlined into the block's parse, whose registers it shares"
    )]
    #[inline(always)]
    fn append(&mut self, input: &[u8], start: usize, length: usize) {
        let written_bytes = self.written_bytes;
        self.written_bytes += length;
        let source = input.get(start..).unwrap_or_default();
        let room = self.room.get_mut(written_bytes..).unwrap_or_default();
        if length <= COPIED_AT_ONCE
            && let Some(copied) = source.first_chunk::<COPIED_AT_ONCE>()
            && let Some(place) = room.first_chunk_mut::<COPIED_AT_ONCE>()
        {
            *place = *copied;
            return;
        }
        copy_run(source, room, length);
    }
}

/// Copies the first `length` bytes of `source`: both hold them.
#[inline(never)]
fn copy_run(source: &[u8], room: &mut [u8], length: usize) {
    if let (Some(run), Some(place)) = (source.get(..length), room.get_mut(..length)) {
        place.copy_from_slice(run);
    }
}

/// The search of one block.
struct BlockSearch<'block, Tables, Short, Long> {
    /// The input up to the block's end: no byte past it is read, whatever follows.
    readable: &'block [u8],
    short: Short,
    long: Long,
    /// Takes out of a word the bytes past those the short table is keyed on.
    short_key_shift: u32,
    links: &'block mut [u32],
    looks_on: LooksOn,
    compared_positions: u32,
    window_bytes: usize,
    /// One of [`SKIP_STRENGTH`] and [`FASTER_SKIP_STRENGTH`]; level 1 knows its own.
    skip_strength: u32,
    layout: Tables,
}

impl<Tables: Layout, Short: KeyedTable, Long: KeyedTable> BlockSearch<'_, Tables, Short, Long> {
    /// Cuts the block from `start` on into sequences and their literals. Kept out of line, apart
    /// from the other strategies, so that its values stay in registers; all it calls is inlined
    /// for the same reason.
    #[inline(never)]
    fn parse(mut self, start: usize, repeat_offsets: &mut [u32; 3], parse: &mut BlockParse) {
        let BlockParse {
            sequences,
            literals,
        } = parse;
        let readable = self.readable;
        let mut offsets = RecentOffsets::from_decoder(*repeat_offsets);
        let block_bytes = readable.len().saturating_sub(start);
        let mut literal_runs = LiteralRuns::over(literals, block_bytes);
        let mut anchor = start;
        loop {
            let found = if let Some(repeat) = self.repeat_from_start(anchor, offsets.second) {
                repeat
            } else if let Some(hit) = self.search(anchor, offsets.last) {
                let found = if Tables::LINKED_KEYS != LinkedKeys::None
                    && let Hit::Long {
                        position,
                        candidate,
                    } = hit
                {
                    let walk = LinkWalk {
                        nearest: candidate,
                        compared_positions: self.compared_positions,
                        outdone_bytes: 0,
                    };
                    self.longest_linked(position, walk, anchor)
                } else {
                    self.measured(hit, anchor)
                };
                if Tables::WEIGHS_MATCHES {
                    self.weighed(found, hit.position(), anchor, offsets)
                } else {
                    found
                }
            } else {
                break;
            };
            let literals_length = found.start - anchor;
            literal_runs.append(readable, anchor, literals_length);
            sequences.push(EncodedSequence {
                literals_length: on_32_bits(literals_length),
                match_length: on_32_bits(found.length),
                offset_value: offsets.take(found.offset, literals_length),
            });
            self.index_match(found);
            anchor = found.end;
        }
        literal_runs.append(readable, anchor, readable.len().saturating_sub(anchor));
        let literal_count = literal_runs.written_bytes;
        literals.set_written(literal_count);
        *repeat_offsets = offsets.for_decoder();
    }

    /// The match that repeats `offset` from `position` on, if its first four bytes do. Right after
    /// another match, one at the second offset costs no more than a code, and has no literal to
    /// write.
    #[expect(
        clippy::inline_always,
        reason = "inlined into the block's parse, whose registers it shares"
    )]
    #[inline(always)]
    fn repeat_from_start(&self, position: usize, offset: usize) -> Option<Match> {
        if offset.wrapping_sub(1) >= position.min(self.window_bytes) {
            return None;
        }
        let earlier = position - offset;
        let agree = half_word_at(self.readable, position)? == half_word_at(self.readable, earlier)?;
        agree.then(|| self.repeat_at(position, offset))
    }

    /// The match at `position`, whose first four bytes are known to repeat those `offset` back.
    #[expect(
        clippy::inline_always,
        reason = "inlined into the block's parse, whose registers it shares"
    )]
    #[inline(always)]
    fn repeat_at(&self, position: usize, offset: usize) -> Match {
        let after = position + REPEAT_BYTES;
        let length = REPEAT_BYTES + equal_bytes(self.readable, after - offset, after);
        Match {
            start: position,
            length,
            offset,
            end: position + length,
        }
    }

    /// The first match from `anchor` on. Positions are taken two by two: the last offset is tried
    /// once for both, at the position after them then one byte back, and the tables are asked for
    /// each. Four bytes at the last offset cost less to write than a longer match at a new one,
    /// and are preferred to one up to two positions before. The C library's fastest levels take
    /// their positions so; at level 3, trying the repeat at each made frames 0.4 % larger and took
    /// 2 to 3 % more cycles.
    #[expect(
        clippy::inline_always,
        reason = "inlined into the block's parse, whose registers it shares"
    )]
    #[inline(always)]
    fn search(&mut self, anchor: usize, last_offset: usize) -> Option<Hit> {
        let searched_end = self.readable.len().checked_sub(PAIR_POSITIONS)?;
        let searched = self.readable.get(..searched_end)?;
        // Without an offset to repeat, that of a run of two bytes is tried: the loop asks the same
        // questions either way.
        let is_usable = last_offset.wrapping_sub(1) < self.window_bytes;
        let offset = if is_usable {
            last_offset
        } else {
            PAIR_POSITIONS
        };
        let mut position = anchor;
        let left_out_positions = if Tables::LEAVES_POSITIONS_OUT
            && let LooksOn::Nowhere { left_out_positions } = self.looks_on
        {
            left_out_positions
        } else {
            0
        };
        // Compared with the last place of a pair, a position needs no other test of the end.
        let pairs_end = searched_end.saturating_sub(TWO_WORDS_BYTES - 1);
        while position < pairs_end {
            let [word, next_word] = if Tables::HAS_LONG_TABLE {
                two_words_at(searched, position)?
            } else {
                // Without a table keyed on eight bytes, the next position is known by seven, which
                // are here already.
                let word = word_at(searched, position)?;
                [word, word >> u8::BITS]
            };
            let bytes_after_pair = (word >> (2 * u8::BITS)) & u64::from(u32::MAX);
            // An offset past the start of the input wraps past its end, where nothing is read.
            let repeated = (position + PAIR_POSITIONS).wrapping_sub(offset);
            if half_word_at(searched, repeated).map(u64::from) == Some(bytes_after_pair) {
                self.index(word, position);
                self.index(next_word, position + 1);
                return Some(self.repeat_from(position + PAIR_POSITIONS, offset));
            }
            let hit = self.table_hit(word, position);
            if hit.is_some() {
                if !Tables::HAS_LONG_TABLE {
                    // Its word is read already; with two tables, the match's own positions do it.
                    self.index(next_word, position + 1);
                }
                return hit;
            }
            let next_hit = if Tables::ASKS_LONG_TABLE_AT_BOTH {
                self.table_hit(next_word, position + 1)
            } else {
                self.short_hit(next_word, position + 1)
            };
            if next_hit.is_some() {
                return next_hit;
            }
            let skip_strength = if Tables::HAS_LONG_TABLE {
                self.skip_strength
            } else if Tables::LEAVES_POSITIONS_OUT {
                FASTEST_SKIP_STRENGTH
            } else {
                FASTER_SKIP_STRENGTH
            };
            let skipped = left_out_positions + ((position - anchor) >> skip_strength);
            position += PAIR_POSITIONS + skipped;
        }
        let last_word = word_at(searched, position)?;
        self.table_hit(last_word, position)
    }

    /// The repeat at `position`, or at the position before when its byte repeats too.
    #[expect(
        clippy::inline_always,
        reason = "inlined into the block's parse, whose registers it shares"
    )]
    #[inline(always)]
    fn repeat_from(&self, position: usize, offset: usize) -> Hit {
        let earlier = position - offset;
        let starts_before =
            earlier > 0 && self.readable.get(earlier - 1) == self.readable.get(position - 1);
        Hit::Repeat {
            position: position - usize::from(starts_before),
            offset,
        }
    }

    /// The candidate of the long table for `position`, or else that of the short one. The position
    /// is put in both.
    #[expect(
        clippy::inline_always,
        reason = "inlined into the block's parse, whose registers it shares"
    )]
    #[inline(always)]
    fn table_hit(&mut self, word: u64, position: usize) -> Option<Hit> {
        if !Tables::HAS_LONG_TABLE {
            return self.short_hit(word, position);
        }
        let long_hit = self.long_hit(word, position);
        if long_hit.is_some() {
            self.put_in_short(word, position);
            return long_hit;
        }
        self.short_hit(word, position)
    }

    /// The long table's candidate for `position`, if its eight bytes are `word`.
    #[expect(
        clippy::inline_always,
        reason = "inlined into the block's parse, whose registers it shares"
    )]
    #[inline(always)]
    fn long_hit(&mut self, word: u64, position: usize) -> Option<Hit> {
        let distance = self.put_in_long(word, position)?;
        let candidate = self.candidate_at(distance, position)?;
        let agrees = word_at(self.readable, candidate)? == word;
        agrees.then_some(Hit::Long {
            position,
            candidate,
        })
    }

    /// The short table's candidate for `position`, if its key is that of `word`.
    #[expect(
        clippy::inline_always,
        reason = "inlined into the block's parse, whose registers it shares"
    )]
    #[inline(always)]
    fn short_hit(&mut self, word: u64, position: usize) -> Option<Hit> {
        let distance = self.put_in_short(word, position)?;
        let candidate = self.candidate_at(distance, position)?;
        let difference = word_at(self.readable, candidate)? ^ word;
        let key_shift = match Tables::SHORT_KEY_BYTES {
            Some(key_bytes) => u64::BITS - u8::BITS * key_bytes,
            None => self.short_key_shift,
        };
        (difference.wrapping_shl(key_shift) == 0).then_some(Hit::Short {
            position,
            candidate,
            difference,
        })
    }

    /// The longest match of `position` with the nearest candidate of `walk`, whose first word agrees,
    /// and with the positions the links lead to: the nearest of equal ones. The long key's go on
    /// from that candidate, which the long slot of `position` held.
    #[expect(
        clippy::inline_always,
        reason = "inlined into the search, whose registers it shares"
    )]
    #[inline(always)]
    fn longest_linked(&self, position: usize, walk: LinkWalk, anchor: usize) -> Match {
        let mut candidate = walk.nearest;
        let mut length = self.long_match_length(walk.nearest, position);
        let mut longest = length.max(walk.outdone_bytes);
        let mut linked = if Tables::LINKED_KEYS == LinkedKeys::Long {
            walk.nearest
        } else {
            position
        };
        for _ in 1..walk.compared_positions {
            let Some(earlier) = self.linked_before(linked) else {
                break;
            };
            linked = earlier;
            if position - linked > self.window_bytes {
                break;
            }
            // A longer match agrees on the four bytes that end one past the longest.
            let last_bytes = longest + 1 - REPEAT_BYTES;
            if half_word_at(self.readable, linked + last_bytes)
                != half_word_at(self.readable, position + last_bytes)
            {
                continue;
            }
            let linked_length = equal_bytes(self.readable, linked, position);
            if linked_length > longest {
                candidate = linked;
                length = linked_length;
                longest = linked_length;
            }
        }
        self.extended_back(position, candidate, length, anchor)
    }

    /// The position before `position` with its linked key, if its slot still held it. The link of a
    /// position may have been written over by that of a later one: it then leads to any position
    /// further back, whose bytes are compared as those of the others.
    #[expect(
        clippy::inline_always,
        reason = "inlined into the search, whose registers it shares"
    )]
    #[inline(always)]
    fn linked_before(&self, position: usize) -> Option<usize> {
        let last_link = self.links.len() - 1;
        let distance = *self.links.get(position & last_link)?;
        if distance == 0 {
            return None;
        }
        position.checked_sub(usize::try_from(distance).ok()?)
    }

    /// Links `position` to the one its slot held, `distance` back.
    #[expect(
        clippy::inline_always,
        reason = "inlined into the search, whose registers it shares"
    )]
    #[inline(always)]
    fn link(&mut self, position: usize, distance: Option<usize>) {
        // The search looks at positions that are indexed again with the match it takes: their slot
        // holds them already, and none would be written over their link.
        let is_linked_already = distance == Some(0);
        if Tables::LINKED_KEYS == LinkedKeys::Long && is_linked_already {
            return;
        }
        let last_link = self.links.len() - 1;
        if let Some(link) = self.links.get_mut(position & last_link) {
            *link = distance.map_or(0, on_32_bits);
        }
    }

    /// Puts `position` in the long table, and links it to the position its slot held at the level
    /// that follows links of long keys; gives the distance to it.
    #[expect(
        clippy::inline_always,
        reason = "inlined into the search, whose registers it shares"
    )]
    #[inline(always)]
    fn put_in_long(&mut self, word: u64, position: usize) -> Option<usize> {
        let distance = self.long.swap(word, self.layout.place_of(position));
        if Tables::LINKED_KEYS == LinkedKeys::Long {
            self.link(position, distance);
        }
        distance
    }

    /// Puts `position` in the short table, and links it to the position its slot held at the levels
    /// that follow links of short keys; gives the distance to it.
    #[expect(
        clippy::inline_always,
        reason = "inlined into the search, whose registers it shares"
    )]
    #[inline(always)]
    fn put_in_short(&mut self, word: u64, position: usize) -> Option<usize> {
        let place = self.layout.place_of(position);
        let distance = self.short.swap_word(word, place, Tables::SHORT_LOG);
        if Tables::LINKED_KEYS == LinkedKeys::Short {
            self.link(position, distance);
        }
        distance
    }

    /// The bytes of `word` the short table is keyed on, those past them left out.
    #[cfg(test)]
    fn short_key(&self, word: u64) -> u64 {
        word.wrapping_shl(self.short_key_shift)
    }

    /// The position `distance` back, if the window and the input reach that far: 0, which a slot
    /// cannot tell from a multiple of what it holds, wraps above both.
    #[expect(
        clippy::inline_always,
        reason = "inlined into the block's parse, whose registers it shares"
    )]
    #[inline(always)]
    fn candidate_at(&self, distance: usize, position: usize) -> Option<usize> {
        let reach = if Short::IS_IN_REACH && Long::IS_IN_REACH {
            position
        } else {
            self.window_bytes.min(position)
        };
        (distance.wrapping_sub(1) < reach).then(|| position - distance)
    }

    /// The match a hit starts, extended over the literals before it.
    #[expect(
        clippy::inline_always,
        reason = "inlined into the block's parse, whose registers it shares"
    )]
    #[inline(always)]
    fn measured(&mut self, hit: Hit, anchor: usize) -> Match {
        match hit {
            Hit::Repeat { position, offset } => self.repeat_at(position, offset),
            Hit::Long {
                position,
                candidate,
            } => {
                let length = self.long_match_length(candidate, position);
                if self.looks_on == LooksOn::FromEveryMatch
                    && let Some((next_candidate, next_length)) =
                        self.longer_at(position + 1, length)
                {
                    return self.extended_back(position + 1, next_candidate, next_length, anchor);
                }
                self.extended_back(position, candidate, length, anchor)
            }
            Hit::Short {
                position,
                candidate,
                difference,
            } => {
                let length = if !Tables::HAS_LONG_TABLE {
                    // Most are longer than the key: what is known of it is counted again, and the
                    // processor has one guess less to make.
                    equal_bytes(self.readable, candidate, position)
                } else if difference == 0 {
                    self.long_match_length(candidate, position)
                } else {
                    equal_bytes_of(difference)
                };
                if Tables::HAS_LONG_TABLE
                    && !Tables::WEIGHS_MATCHES
                    && let Some((next_candidate, next_length)) =
                        self.longer_at(position + 1, length)
                {
                    return self.extended_back(position + 1, next_candidate, next_length, anchor);
                }
                self.extended_back(position, candidate, length, anchor)
            }
        }
    }

    /// The long table's candidate for `position` and its length, if longer than `length`.
    #[expect(
        clippy::inline_always,
        reason = "inlined into the block's parse, whose registers it shares"
    )]
    #[inline(always)]
    fn longer_at(&mut self, position: usize, length: usize) -> Option<(usize, usize)> {
        let word = word_at(self.readable, position)?;
        let Some(Hit::Long { candidate, .. }) = self.long_hit(word, position) else {
            return None;
        };
        let long_length = self.long_match_length(candidate, position);
        (long_length > length).then_some((candidate, long_length))
    }

    /// The length of a match whose first eight bytes are known to agree.
    #[expect(
        clippy::inline_always,
        reason = "inlined into the block's parse, whose registers it shares"
    )]
    #[inline(always)]
    fn long_match_length(&self, candidate: usize, position: usize) -> usize {
        WORD_BYTES + equal_bytes(self.readable, candidate + WORD_BYTES, position + WORD_BYTES)
    }

    #[expect(
        clippy::inline_always,
        reason = "inlined into the block's parse, whose registers it shares"
    )]
    #[inline(always)]
    fn extended_back(
        &self,
        position: usize,
        candidate: usize,
        length: usize,
        anchor: usize,
    ) -> Match {
        // With one table the bytes before are counted without a guess: 2 % fewer cycles at level 1,
        // 2 % more with two tables.
        let before = if Tables::HAS_LONG_TABLE {
            equal_bytes_before(self.readable, candidate, position, anchor)
        } else {
            equal_bytes_before_by_word(self.readable, candidate, position, anchor)
        };
        Match {
            start: position - before,
            length: before + length,
            offset: position - candidate,
            end: position + length,
        }
    }

    /// The best of `first`, found at `hit_position`, and of the matches both tables have at the
    /// positions after it: a better one is looked on from in its turn. A long match is taken as it
    /// is, which changes the frames by less than 0.1 %.
    #[expect(
        clippy::inline_always,
        reason = "inlined into the block's parse, whose registers it shares"
    )]
    #[inline(always)]
    fn weighed(
        &mut self,
        first: Match,
        hit_position: usize,
        anchor: usize,
        offsets: RecentOffsets,
    ) -> Match {
        let (LooksOn::AtNextPositions {
            fruitless_looks, ..
        }
        | LooksOn::AlongLongKeys {
            fruitless_looks, ..
        }) = self.looks_on
        else {
            return first;
        };
        let mut chosen = first;
        let mut position = hit_position;
        let mut looks_left = fruitless_looks;
        while looks_left > 0 && chosen.length < Tables::LONGEST_WEIGHED_BYTES {
            position += 1;
            looks_left -= 1;
            let Some(word) = word_at(self.readable, position) else {
                break;
            };
            let hit = self.table_hit(word, position);
            let found = hit.map(|hit| self.measured_after(chosen, hit, anchor));
            for next in [found, self.repeat_from_start(position, offsets.last)] {
                if let Some(next) = next
                    && next.worth(offsets) > chosen.worth(offsets)
                {
                    chosen = next;
                    looks_left = fruitless_looks;
                }
            }
        }
        chosen
    }

    /// The match of `hit`, at a position after the one `chosen` was found at. Where links are those
    /// of long keys, one more is followed: a match behind the nearest is worth something if it ends
    /// after `chosen`.
    #[expect(
        clippy::inline_always,
        reason = "inlined into the block's parse, whose registers it shares"
    )]
    #[inline(always)]
    fn measured_after(&mut self, chosen: Match, hit: Hit, anchor: usize) -> Match {
        if Tables::LINKED_KEYS == LinkedKeys::Long
            && let Hit::Long {
                position,
                candidate,
            } = hit
        {
            let walk = LinkWalk {
                nearest: candidate,
                compared_positions: COMPARED_AT_NEXT_POSITIONS,
                outdone_bytes: chosen.end.saturating_sub(position),
            };
            return self.longest_linked(position, walk, anchor);
        }
        self.measured(hit, anchor)
    }

    /// Puts positions of a match in the tables, where the search that ends with it did not look.
    #[expect(
        clippy::inline_always,
        reason = "inlined into the block's parse, whose registers it shares"
    )]
    #[inline(always)]
    fn index_match(&mut self, found: Match) {
        let second = found.start + 1;
        let last_two = found.end - 2;
        match Tables::INDEXING {
            MatchIndexing::TwoPositions => {
                self.index_at(second + 1);
                self.index_at(last_two);
            }
            MatchIndexing::FourPositions => {
                self.index_at(second);
                self.index_at(second + 1);
                self.index_at(last_two);
                self.index_at(last_two + 1);
            }
            MatchIndexing::FourPositionsInSixSlots => self.index_four(second, last_two),
            MatchIndexing::FivePositions => self.index_five(second, last_two),
            MatchIndexing::FivePositionsThenEverySecond => {
                self.index_five(second, last_two);
                self.index_every_second(found.start + 4..last_two);
            }
        }
    }

    /// Puts every second position of `positions` in both tables, as far as the layout's bytes.
    fn index_every_second(&mut self, positions: Range<usize>) {
        let reached = positions.end.min(positions.start + Tables::INDEXED_BYTES);
        for position in (positions.start..reached).step_by(2) {
            self.index_at(position);
        }
    }

    /// Puts the second position of a match and the two after it in both tables, and its last two.
    #[expect(
        clippy::inline_always,
        reason = "inlined into the block's parse, whose registers it shares"
    )]
    #[inline(always)]
    fn index_five(&mut self, second: usize, last_two: usize) {
        let (Some(start_bytes), Some(end_bytes)) = (
            pair_at(self.readable, second),
            pair_at(self.readable, last_two),
        ) else {
            return;
        };
        self.index(word_in(start_bytes, 0), second);
        self.index(word_in(start_bytes, 1), second + 1);
        self.index(word_in(start_bytes, 2), second + 2);
        self.index(word_in(end_bytes, 0), last_two);
        self.index(word_in(end_bytes, 1), last_two + 1);
    }

    /// Puts the second and the third position of a match in both tables, its last but one in the
    /// long one and its last in the short one: six slots where [`Self::index_five`] fills ten, for
    /// 4 % less time and small frames 0.4 % larger.
    #[expect(
        clippy::inline_always,
        reason = "inlined into the block's parse, whose registers it shares"
    )]
    #[inline(always)]
    fn index_four(&mut self, second: usize, last_two: usize) {
        let (Some(start_bytes), Some(end_bytes)) = (
            pair_at(self.readable, second),
            pair_at(self.readable, last_two),
        ) else {
            return;
        };
        self.index(word_in(start_bytes, 0), second);
        self.index(word_in(start_bytes, 1), second + 1);
        self.put_in_long(word_in(end_bytes, 0), last_two);
        self.put_in_short(word_in(end_bytes, 1), last_two + 1);
    }

    #[expect(
        clippy::inline_always,
        reason = "inlined into the block's parse, whose registers it shares"
    )]
    #[inline(always)]
    fn index_at(&mut self, position: usize) {
        if let Some(word) = word_at(self.readable, position) {
            self.index(word, position);
        }
    }

    #[expect(
        clippy::inline_always,
        reason = "inlined into the block's parse, whose registers it shares"
    )]
    #[inline(always)]
    fn index(&mut self, word: u64, position: usize) {
        if Tables::HAS_LONG_TABLE {
            self.put_in_long(word, position);
        }
        self.put_in_short(word, position);
    }

    fn index_each(&mut self, positions: impl Iterator<Item = usize>) {
        for position in positions {
            let Some(word) = word_at(self.readable, position) else {
                return;
            };
            self.index(word, position);
        }
    }
}

impl Match {
    /// What it saves, in quarters of a byte, less what the literals before it cost: comparable
    /// between two matches of one search.
    fn worth(&self, offsets: RecentOffsets) -> i64 {
        let offset_value = if self.offset == offsets.last {
            1
        } else if self.offset == offsets.second {
            2
        } else {
            on_32_bits(self.offset).saturating_add(3)
        };
        let start = i64::try_from(self.start).unwrap_or(i64::MAX);
        match_gain(self.length, offset_value) - LAZY_PENALTY_QUARTER_BYTES.saturating_mul(start)
    }
}

/// The eight bytes of `pair` from its byte `first_byte` on.
#[inline]
fn word_in(pair: u128, first_byte: u32) -> u64 {
    let word = (pair >> (u8::BITS * first_byte)) & u128::from(u64::MAX);
    u64::try_from(word).unwrap_or(0)
}

/// The parses of the search against the decoder's own rules.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "a failure is the test failure, with its location"
)]
mod tests {
    use super::{
        COPIED_AT_ONCE, LARGEST_BLOCK_BYTES, LARGEST_SHORT_LOG, LEVEL_ONE_KEY_BYTES,
        LEVEL_ONE_SMALLEST_FRAMES_KEY_BYTES, LOG_IN_CACHE, LooksOn,
        MORE_COMPARED_AFTER_RARE_LITERALS, Match, MatchSupply, OneTable, OneTableApart,
        OneTableOfFivePositions, OneTableOfLevelTwo, SMALL_FRAMES_KEY_BYTES,
        SMALL_FRAMES_SHORT_LOG, SMALLEST_FRAMES_KEY_BYTES, SMALLEST_FRAMES_SHORT_LOG,
        SMALLEST_TELLING_BLOCK_BYTES, SearchTables, ShortTable, ShortTableChoice, SupplyTables,
        TableFinder, TableParameters, TwoSmallTables, TwoTables, TwoTablesLinked,
        TwoTablesLinkedByLongKeys, USUAL_POSITION_BITS, on_32_bits, word_at,
    };
    use crate::match_finder::{BlockParse, SlideError};
    use crate::position_table::KeyedTable as _;
    use crate::sequences::{INITIAL_REPEAT_OFFSETS, resolve_offset};
    use crate::sequences_encode::EncodedSequence;

    const LEVEL_THREE: SupplyTables = SupplyTables::BESIDE_A_LONG_TABLE;
    const PARAMETERS: TableParameters = TableParameters {
        window_bytes: 1 << 21,
        long_log: Some(18),
        short_table: ShortTableChoice::BySupply {
            tables: &LEVEL_THREE,
            largest_log: LARGEST_SHORT_LOG,
        },
        looks_on: LooksOn::FromShortMatches,
    };
    const LEVEL_ONE: TableParameters = TableParameters {
        window_bytes: 1 << 19,
        long_log: None,
        short_table: ShortTableChoice::BySupply {
            tables: &SupplyTables::ALONE,
            largest_log: LARGEST_SHORT_LOG,
        },
        ..PARAMETERS
    };
    const LEVEL_TWO: TableParameters = TableParameters {
        short_table: ShortTableChoice::BySupply {
            tables: &SupplyTables::ALONE_AND_LARGER,
            largest_log: LARGEST_SHORT_LOG,
        },
        ..LEVEL_ONE
    };
    /// Positions on more bits than the usual slots keep.
    const WIDE: TableParameters = TableParameters {
        window_bytes: 1 << 24,
        ..PARAMETERS
    };

    const WIDE_LEVEL_ONE: TableParameters = TableParameters {
        window_bytes: 1 << 24,
        ..LEVEL_ONE
    };

    /// A frame of one block at level 6.
    const LINKED: TableParameters = TableParameters {
        window_bytes: LARGEST_BLOCK_BYTES,
        long_log: Some(16),
        short_table: ShortTableChoice::Fixed(ShortTable {
            log: 16,
            key_bytes: 4,
        }),
        looks_on: LooksOn::AtNextPositions {
            fruitless_looks: 2,
            compared_positions: 8,
        },
    };
    const NOT_LINKED: TableParameters = TableParameters {
        looks_on: LooksOn::AtNextPositions {
            fruitless_looks: 2,
            compared_positions: 1,
        },
        ..LINKED
    };
    /// A frame that follows links after blocks of rare literals only.
    const LINKED_AT_TIMES: TableParameters = TableParameters {
        window_bytes: 1 << 21,
        ..LINKED
    };

    /// A frame of one block at level 7, then a longer one.
    const LINKED_BY_LONG_KEYS: TableParameters = TableParameters {
        looks_on: LooksOn::AlongLongKeys {
            fruitless_looks: 2,
            compared_positions: 8,
        },
        ..LINKED
    };
    const LONGER_LINKED_BY_LONG_KEYS: TableParameters = TableParameters {
        window_bytes: 1 << 21,
        ..LINKED_BY_LONG_KEYS
    };

    const LEVEL_FOUR: TableParameters = TableParameters {
        short_table: ShortTableChoice::BySupply {
            tables: &SupplyTables::BESIDE_A_LARGER_LONG_TABLE,
            largest_log: 19,
        },
        looks_on: LooksOn::FromEveryMatch,
        ..PARAMETERS
    };

    /// Level -5: pairs of positions, six left out between two.
    const APART: TableParameters = TableParameters {
        window_bytes: 1 << 19,
        long_log: None,
        short_table: ShortTableChoice::Fixed(ShortTable {
            log: LOG_IN_CACHE,
            key_bytes: 7,
        }),
        looks_on: LooksOn::Nowhere {
            left_out_positions: 6,
        },
    };

    /// A frame of 16 KiB at level 3.
    const SMALLEST_FRAME: TableParameters = TableParameters {
        window_bytes: 16 * 1024,
        long_log: Some(12),
        short_table: ShortTableChoice::OfSmallFrame(ShortTable {
            log: 13,
            key_bytes: SMALLEST_FRAMES_KEY_BYTES,
        }),
        looks_on: LooksOn::FromShortMatches,
    };
    /// One of 32 KiB.
    const SMALL_FRAME: TableParameters = TableParameters {
        window_bytes: 32 * 1024,
        long_log: Some(13),
        short_table: ShortTableChoice::OfSmallFrame(ShortTable {
            log: 14,
            key_bytes: SMALL_FRAMES_KEY_BYTES,
        }),
        ..SMALLEST_FRAME
    };

    /// The same frames at level 1.
    const SMALLEST_FRAME_OF_LEVEL_ONE: TableParameters = TableParameters {
        long_log: None,
        short_table: ShortTableChoice::OfSmallFrame(ShortTable {
            log: 13,
            key_bytes: LEVEL_ONE_SMALLEST_FRAMES_KEY_BYTES,
        }),
        ..SMALLEST_FRAME
    };
    const SMALL_FRAME_OF_LEVEL_ONE: TableParameters = TableParameters {
        window_bytes: 32 * 1024,
        short_table: ShortTableChoice::OfSmallFrame(ShortTable {
            log: 14,
            key_bytes: LEVEL_ONE_KEY_BYTES,
        }),
        ..SMALLEST_FRAME_OF_LEVEL_ONE
    };
    const SMALLEST_FRAME_OF_LEVEL_TWO: TableParameters = TableParameters {
        short_table: ShortTableChoice::OfSmallFrame(ShortTable {
            log: 13,
            key_bytes: SMALLEST_FRAMES_KEY_BYTES,
        }),
        ..SMALLEST_FRAME_OF_LEVEL_ONE
    };
    /// Every search over tables that stay filled.
    const SMALL_FRAMES: [TableParameters; 5] = [
        SMALLEST_FRAME,
        SMALL_FRAME,
        SMALLEST_FRAME_OF_LEVEL_ONE,
        SMALL_FRAME_OF_LEVEL_ONE,
        SMALLEST_FRAME_OF_LEVEL_TWO,
    ];

    /// Draws of a xorshift generator.
    struct Draws(u64);

    impl Draws {
        fn next(&mut self) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            usize::try_from(self.0 >> 40).unwrap()
        }

        fn bytes(&mut self, length: usize) -> Vec<u8> {
            (0..length).map(|_| self.next().to_le_bytes()[0]).collect()
        }
    }

    /// Drawn bytes, others for each seed.
    fn drawn(seed: u64, length: usize) -> Vec<u8> {
        Draws(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1).bytes(length)
    }

    /// Text and records with a few drawn bytes: matches are plenty.
    fn records(length: usize) -> Vec<u8> {
        let mut draws = Draws(0x2545_F491_4F6C_DD1D);
        let mut bytes = Vec::with_capacity(length + 64);
        while bytes.len() < length {
            bytes.extend_from_slice(b"amount: ");
            bytes.extend_from_slice((draws.next() % 1_000).to_string().as_bytes());
            bytes.extend_from_slice(b", script: 76a914");
            bytes.extend(draws.bytes(3));
        }
        bytes.truncate(length);
        bytes
    }

    /// Tokens of 4 bytes, each before 12 drawn ones: matches are few, and short.
    fn tokens(length: usize) -> Vec<u8> {
        let mut draws = Draws(0x9E37_79B9_7F4A_7C15);
        let vocabulary = draws.bytes(4 * 64);
        let mut bytes = Vec::with_capacity(length + 16);
        while bytes.len() < length {
            let token = 4 * (draws.next() % 64);
            bytes.extend_from_slice(&vocabulary[token..token + 4]);
            bytes.extend(draws.bytes(12));
        }
        bytes.truncate(length);
        bytes
    }

    /// The parse of `input[start..end]` by `finder`, on its own offsets.
    fn parse_block(
        finder: &mut TableFinder<'_>,
        start: usize,
        end: usize,
        offsets: &mut [u32; 3],
    ) -> BlockParse {
        let mut parse = BlockParse::default();
        finder.parse_block_into(start, end, offsets, &mut parse);
        parse
    }

    /// Every sequence of `input`, cut into blocks of `block_bytes`, checked against the decoder's
    /// rules: the bytes it writes, the offsets it holds and the window it keeps.
    fn checked_sequences(
        input: &[u8],
        parameters: TableParameters,
        block_bytes: usize,
    ) -> Vec<EncodedSequence> {
        let tables = SearchTables::default();
        let mut finder = TableFinder::with_tables(input, parameters, tables);
        let (mut parsed_offsets, mut decoded_offsets) =
            (INITIAL_REPEAT_OFFSETS, INITIAL_REPEAT_OFFSETS);
        let mut sequences = Vec::new();
        let mut output = Vec::with_capacity(input.len());
        for start in (0..input.len()).step_by(block_bytes) {
            let end = input.len().min(start + block_bytes);
            let parse = parse_block(&mut finder, start, end, &mut parsed_offsets);
            let mut literals = parse.literals.as_slice();
            for sequence in &parse.sequences {
                let (copied, left) = literals.split_at(sequence.literals_length as usize);
                output.extend_from_slice(copied);
                literals = left;
                let EncodedSequence {
                    literals_length,
                    match_length,
                    offset_value,
                } = *sequence;
                let offset = resolve_offset(offset_value, literals_length, &mut decoded_offsets);
                let offset = offset.unwrap() as usize;
                assert!((1..=parameters.window_bytes).contains(&offset));
                assert!(match_length >= 4);
                for _ in 0..match_length {
                    output.push(output[output.len() - offset]);
                }
            }
            output.extend_from_slice(literals);
            assert_eq!(parsed_offsets, decoded_offsets);
            assert!(
                output == input[..end],
                "block at {start} of {}",
                input.len()
            );
            sequences.extend(parse.sequences);
        }
        sequences
    }

    fn literal_bytes(sequences: &[EncodedSequence], input: &[u8]) -> usize {
        let matched = sequences.iter().map(|sequence| sequence.match_length);
        input.len() - usize::try_from(matched.sum::<u32>()).unwrap()
    }

    #[test]
    fn passing_repeated_records_are_found_near_and_far() {
        let record = drawn(77, 1_000);
        // One small table forgets what is far behind drawn bytes.
        let reaches = [
            (PARAMETERS, 2_000_000),
            (WIDE, 2_000_000),
            (LEVEL_ONE, 5_000),
            (LEVEL_TWO, 70_000),
            (WIDE_LEVEL_ONE, 5_000),
        ];
        for (parameters, farthest) in reaches {
            for distance in [1_000, 5_000, 70_000, 2_000_000] {
                if distance > farthest {
                    continue;
                }
                let gap = drawn(5, distance - 1_000);
                let input = [&record[..], &gap, &record].concat();
                let sequences = checked_sequences(&input, parameters, 128 * 1024);
                let longest = sequences.iter().map(|sequence| sequence.match_length);
                assert!(longest.max().unwrap() >= 900, "{distance} back");
            }
        }
    }

    /// The slots of a wide window tell a distance that those of a usual one cannot.
    #[test]
    fn passing_a_match_five_million_bytes_back_is_found_in_a_wide_window() {
        let record = drawn(77, 1_000);
        let distance = 5_000_000;
        let mut input = record.clone();
        input.resize(distance, 0);
        input.extend_from_slice(&record);
        let tables = SearchTables::default();
        let mut finder = TableFinder::with_tables(&input, WIDE, tables);
        let mut offsets = INITIAL_REPEAT_OFFSETS;
        let parse = parse_block(&mut finder, 0, input.len(), &mut offsets);
        let last = parse.sequences.last().unwrap();
        assert_eq!(last.offset_value, on_32_bits(distance) + 3);
        assert!(last.match_length >= 990);
    }

    /// A match in the short table's reach only: 6 bytes, under the long table's 8.
    #[test]
    fn passing_a_match_shorter_than_a_word_is_found() {
        let mut input = drawn(3, 200);
        input.extend_from_slice(b"<six6>");
        input.extend(drawn(4, 300));
        input.extend_from_slice(b"<six6>");
        input.extend(drawn(6, 100));
        let sequences = checked_sequences(&input, PARAMETERS, input.len());
        assert_eq!(sequences.len(), 1);
        assert_eq!(sequences[0].match_length, 6);
        assert_eq!(sequences[0].offset_value, 306 + 3);
    }

    /// Records that differ by a few bytes: after them, the last offset goes on.
    #[test]
    fn passing_the_last_offset_goes_on_after_one_to_three_other_bytes() {
        let record = drawn(77, 400);
        let mut input = record.clone();
        input.extend_from_slice(&record);
        for (place, changed_bytes) in [(500, 1), (600, 2), (700, 3)] {
            for byte in &mut input[place..place + changed_bytes] {
                *byte ^= 0x55;
            }
        }
        let sequences = checked_sequences(&input, PARAMETERS, input.len());
        let found: Vec<(u32, u32)> = sequences
            .iter()
            .map(|sequence| (sequence.literals_length, sequence.offset_value))
            .collect();
        assert_eq!(found, [(400, 400 + 3), (1, 1), (2, 1), (3, 1)]);
    }

    /// The jobs of a frame but the first know no offset of the decoder's: a run is found all the
    /// same, at the start of the input too.
    #[test]
    fn passing_a_run_is_found_without_an_offset_to_repeat() {
        for literals in [&b""[..], b"x", b"xyz"] {
            let input = [literals, &b"ab".repeat(100)].concat();
            let tables = SearchTables::default();
            let mut finder = TableFinder::with_tables(&input, PARAMETERS, tables);
            let mut offsets = [0; 3];
            let parse = parse_block(&mut finder, 0, input.len(), &mut offsets);
            let [first, ..] = parse.sequences[..] else {
                panic!("no sequence after {} literals", literals.len());
            };
            assert_eq!(first.offset_value, 2 + 3);
            assert_eq!(first.match_length, 198);
            assert_eq!(offsets, [2, 0, 0]);
        }
    }

    /// Four bytes are a match wherever they are in frames of 16 KiB or less; five are asked for in
    /// the other small frames.
    #[test]
    fn passing_the_shortest_matches_of_small_frames_are_found_far_back() {
        for (distance, repeated_bytes, parameters, is_found) in [
            (2_048, 4, SMALLEST_FRAME, true),
            (2_049, 4, SMALLEST_FRAME, true),
            (2_049, 5, SMALLEST_FRAME, true),
            (15_000, 4, SMALLEST_FRAME, true),
            (2_049, 4, SMALL_FRAME, false),
            (2_049, 5, SMALL_FRAME, true),
            (31_000, 5, SMALL_FRAME, true),
            (15_000, 4, SMALLEST_FRAME_OF_LEVEL_ONE, false),
            (15_000, 5, SMALLEST_FRAME_OF_LEVEL_ONE, true),
            (31_000, 5, SMALL_FRAME_OF_LEVEL_ONE, false),
            (31_000, 6, SMALL_FRAME_OF_LEVEL_ONE, true),
            (15_000, 4, SMALLEST_FRAME_OF_LEVEL_TWO, true),
        ] {
            let name = &b"<name>"[..repeated_bytes];
            // A run is one match, after which every position is looked at.
            let run = vec![b'-'; distance - repeated_bytes - 20];
            let mut input = [&drawn(9, 30)[..], name, &drawn(3, 10), &run].concat();
            input.extend(drawn(5, 10));
            input.extend_from_slice(name);
            input.extend(drawn(6, 20));
            let sequences = checked_sequences(&input, parameters, input.len());
            let last_length = sequences.last().unwrap().match_length as usize;
            assert_eq!(
                last_length == repeated_bytes,
                is_found,
                "{repeated_bytes} bytes {distance} back"
            );
        }
    }

    #[test]
    fn breaking_a_match_past_the_window_is_never_taken() {
        let record = drawn(77, 1_000);
        for parameters in [PARAMETERS].into_iter().chain(SMALL_FRAMES) {
            let narrow = TableParameters {
                window_bytes: 4_096,
                ..parameters
            };
            for (distance, is_found) in [(4_096, true), (4_097, false)] {
                let mut input = record.clone();
                input.extend(drawn(5, distance - 1_000));
                input.extend_from_slice(&record);
                let sequences = checked_sequences(&input, narrow, input.len());
                assert_eq!(!sequences.is_empty(), is_found, "{distance} back");
            }
        }
    }

    /// A search reads nothing past its block, so that a stream which has not seen the rest yet
    /// writes the same.
    #[test]
    fn neutral_what_follows_a_block_does_not_change_its_parse() {
        for block_end in [1, 9, 17, 4_000, 60_000] {
            let mut input = records(60_000);
            let mut parses = Vec::new();
            for following_byte in [0, 1] {
                input.truncate(block_end);
                input.resize(block_end + 100, following_byte);
                let tables = SearchTables::default();
                let mut finder = TableFinder::with_tables(&input, PARAMETERS, tables);
                let mut offsets = INITIAL_REPEAT_OFFSETS;
                let parse = parse_block(&mut finder, 0, block_end, &mut offsets);
                parses.push((parse.sequences, parse.literals, offsets));
            }
            assert_eq!(parses[0], parses[1], "block of {block_end}");
        }
    }

    /// Tables left by another frame give the frame of new ones, also when a block starts to use
    /// slots that none before it did: those hold the positions the other frame left there.
    #[test]
    fn neutral_tables_used_before_change_nothing() {
        let input = tokens(400_000);
        let every_slot = TableParameters {
            short_table: ShortTableChoice::Fixed(LEVEL_THREE.scarce),
            ..PARAMETERS
        };
        let sequences_with = |parameters, tables, end: usize| {
            let mut finder = TableFinder::with_tables(&input, parameters, tables);
            let mut offsets = INITIAL_REPEAT_OFFSETS;
            let mut sequences = Vec::new();
            for start in (0..end).step_by(100_000) {
                let parse = parse_block(&mut finder, start, start + 100_000, &mut offsets);
                sequences.extend(parse.sequences);
            }
            (sequences, finder.suspend().into_tables())
        };
        let (from_new, _) = sequences_with(PARAMETERS, SearchTables::default(), 400_000);
        let (_, used_tables) = sequences_with(every_slot, SearchTables::default(), 100_000);
        let (from_used, _) = sequences_with(PARAMETERS, used_tables, 400_000);
        assert_eq!(from_new, from_used);
    }

    #[test]
    fn inverse_the_decoder_rebuilds_inputs_of_every_small_length() {
        let sources = [
            vec![0; 200],
            records(200),
            tokens(200),
            b"ab".repeat(100),
            b"abcdefgh_".repeat(23),
        ];
        for source in sources {
            for length in 0..=200 {
                for parameters in [PARAMETERS, WIDE, LEVEL_ONE, LEVEL_TWO, WIDE_LEVEL_ONE]
                    .into_iter()
                    .chain(SMALL_FRAMES)
                {
                    checked_sequences(&source[..length], parameters, 200);
                    checked_sequences(&source[..length], parameters, 13);
                }
            }
        }
    }

    #[test]
    fn inverse_the_decoder_rebuilds_long_inputs_block_by_block() {
        let mut mixed = records(300_000);
        mixed.extend(tokens(300_000));
        mixed.extend(vec![0; 200_000]);
        mixed.extend(records(300_000));
        for parameters in [PARAMETERS, WIDE, LEVEL_ONE, LEVEL_TWO, WIDE_LEVEL_ONE] {
            for block_bytes in [1_000, 33_333, 128 * 1024] {
                checked_sequences(&mixed, parameters, block_bytes);
            }
        }
    }

    /// The parse goes on from a buffer that lost its first bytes as from the whole input.
    #[test]
    fn inverse_a_slid_buffer_gives_the_parse_of_the_whole_input() {
        const WINDOW_BYTES: usize = 1 << 16;
        let narrow = TableParameters {
            window_bytes: WINDOW_BYTES,
            ..PARAMETERS
        };
        let mut input = records(200_000);
        input.extend(tokens(200_000));
        let tables = SearchTables::default();
        let mut finder = TableFinder::with_tables(&input, narrow, tables);
        let mut offsets = INITIAL_REPEAT_OFFSETS;
        for start in [0, 100_000, 200_000] {
            parse_block(&mut finder, start, start + 100_000, &mut offsets);
        }
        let mut slid_offsets = offsets;
        let index = finder.index();
        let whole = parse_block(&mut finder, 300_000, 400_000, &mut offsets);

        let removed_bytes = 300_000 - WINDOW_BYTES;
        let new_tables = SearchTables::default();
        let mut slid = TableFinder::with_index(&input, narrow, new_tables, &index);
        slid.slide(removed_bytes).unwrap();
        let mut slid = TableFinder::resume(&input[removed_bytes..], slid.suspend());
        let (start, end) = (WINDOW_BYTES, WINDOW_BYTES + 100_000);
        let from_slid = parse_block(&mut slid, start, end, &mut slid_offsets);
        assert_eq!(whole.sequences, from_slid.sequences);
        assert_eq!(offsets, slid_offsets);
    }

    #[test]
    fn breaking_a_slide_past_the_buffer_is_refused() {
        let input = records(1_000);
        let tables = SearchTables::default();
        let mut finder = TableFinder::with_tables(&input, PARAMETERS, tables);
        let refusal = SlideError::PastIndexedPositions {
            removed_bytes: 1_001,
            next_to_insert: 1_000,
        };
        assert_eq!(finder.slide(1_001), Err(refusal));
        assert_eq!(finder.slide(1_000), Ok(()));
    }

    /// What `parameters` find in `input`, block by block, against a key and a table that stay.
    fn literals_against_one_table(input: &[u8], log: u32, key_bytes: u32) -> (usize, usize) {
        let fixed = TableParameters {
            short_table: ShortTableChoice::Fixed(ShortTable { log, key_bytes }),
            ..PARAMETERS
        };
        let found = checked_sequences(input, PARAMETERS, 64 * 1024);
        let found_by_fixed = checked_sequences(input, fixed, 64 * 1024);
        (
            literal_bytes(&found, input),
            literal_bytes(&found_by_fixed, input),
        )
    }

    #[test]
    fn passing_a_block_of_literals_makes_the_next_one_search_shorter_matches() {
        let input = tokens(256 * 1024);
        let (literals, literals_of_long_key) = literals_against_one_table(&input, 13, 6);
        assert!(
            literals + input.len() / 10 < literals_of_long_key,
            "{literals} {literals_of_long_key}"
        );
    }

    /// What the first block found plenty of, the others search with the longer key.
    #[test]
    fn neutral_plenty_of_matches_are_all_found_with_the_longer_key() {
        let input = records(300_000);
        let (literals, literals_of_short_key) = literals_against_one_table(&input, 16, 4);
        assert!(literals < input.len() / 7);
        assert!(literals < literals_of_short_key + input.len() / 50);
    }

    /// Each supply is left at one share of literals and found again at another.
    #[test]
    fn derived_the_supply_follows_the_share_of_literals() {
        let supplies = [
            (MatchSupply::Unknown, [9, 50]),
            (MatchSupply::Dictionary, [9, 50]),
            (MatchSupply::Plentiful, [13, 50]),
            (MatchSupply::Fewer, [9, 50]),
            (MatchSupply::Scarce, [9, 40]),
        ];
        for (supply, [most_when_plentiful, most_when_fewer]) in supplies {
            for literal_percent in 0..=100 {
                let expected = if literal_percent > most_when_fewer {
                    MatchSupply::Scarce
                } else if literal_percent > most_when_plentiful {
                    MatchSupply::Fewer
                } else {
                    MatchSupply::Plentiful
                };
                let after = LEVEL_THREE.supply_after(supply, literal_percent * 1_000, 100_000);
                assert_eq!(after, expected, "{literal_percent} % after {supply:?}");
            }
        }
    }

    /// Scarce above 36 % of literals, and until the shorter key brings them to 14 %.
    #[test]
    fn derived_levels_five_and_six_shorten_their_key_where_matches_are_scarce() {
        let tables = &SupplyTables::WEIGHED;
        let mut supply = MatchSupply::Unknown;
        for (literal_percent, key_bytes) in [(36, 5), (37, 4), (20, 4), (15, 4), (14, 5), (36, 5)] {
            supply = tables.supply_after(supply, literal_percent * 1_000, 100_000);
            let short_table = tables.table_for(supply);
            assert_eq!(short_table.key_bytes, key_bytes, "{literal_percent} %");
        }
    }

    /// Level 1 has two uses of its table: a key of 7 bytes, and one of 6 once a block has more
    /// than a third of literals.
    #[test]
    fn derived_level_one_shortens_its_key_past_half_of_literals() {
        let key_after = |supply, literal_percent: usize| {
            let after = SupplyTables::ALONE.supply_after(supply, literal_percent * 1_000, 100_000);
            SupplyTables::ALONE.table_for(after).key_bytes
        };
        assert_eq!(key_after(MatchSupply::Plentiful, 50), 7);
        assert_eq!(key_after(MatchSupply::Plentiful, 51), 6);
        assert_eq!(key_after(MatchSupply::Fewer, 26), 6);
        assert_eq!(key_after(MatchSupply::Fewer, 25), 7);
        assert_eq!(key_after(MatchSupply::Fewer, 100), 6);
    }

    #[test]
    fn breaking_a_small_block_does_not_change_the_supply() {
        for supply in [
            MatchSupply::Unknown,
            MatchSupply::Plentiful,
            MatchSupply::Scarce,
        ] {
            assert_eq!(
                LEVEL_THREE.supply_after(supply, 0, SMALLEST_TELLING_BLOCK_BYTES - 1),
                supply
            );
            assert_eq!(
                LEVEL_THREE.supply_after(supply, 16_383, SMALLEST_TELLING_BLOCK_BYTES - 1),
                supply
            );
        }
        let told =
            LEVEL_THREE.supply_after(MatchSupply::Plentiful, 16_384, SMALLEST_TELLING_BLOCK_BYTES);
        assert_eq!(told, MatchSupply::Scarce);
    }

    /// The last position searched leaves a word and a pair of positions: the ten last bytes of a
    /// block are found wherever they are, whether a pair starts there or one position is left.
    #[test]
    fn derived_the_last_ten_bytes_of_a_block_are_searched() {
        let repeated = b"0123456789";
        for literal_bytes in 20..60 {
            let mut input = repeated.to_vec();
            input.extend(drawn(9, literal_bytes));
            input.extend_from_slice(repeated);
            let sequences = checked_sequences(&input, PARAMETERS, input.len());
            assert_eq!(sequences.len(), 1, "after {literal_bytes} literals");
            assert_eq!(sequences[0].match_length, 10);
        }
    }

    /// The long table's candidate one position on is taken when it makes a longer match, not when it
    /// makes one as long.
    #[test]
    fn breaking_a_match_as_long_one_position_on_is_refused() {
        let record = drawn(77, 40);
        let input = [&record[..], &drawn(5, 60), &record, &drawn(6, 20)].concat();
        let tables = SearchTables::default();
        let mut finder = TableFinder::with_tables(&input, PARAMETERS, tables);
        let mut search = finder
            .block_search::<TwoTables, USUAL_POSITION_BITS>(&input)
            .unwrap();
        for (length, expected) in [(39, Some((0, 40))), (40, None), (41, None)] {
            search.index(word_at(&input, 0).unwrap(), 0);
            assert_eq!(search.longer_at(100, length), expected, "against {length}");
        }
    }

    /// Five positions of a match are found again from both tables, and none of the others: a slot
    /// that holds a position tells it at a distance of 0.
    #[test]
    fn derived_a_match_leaves_five_positions_in_both_tables() {
        let record = drawn(77, 100);
        let input = [&record[..], &drawn(5, 300), &record, &drawn(6, 50)].concat();
        let tables = SearchTables::default();
        let mut finder = TableFinder::with_tables(&input, PARAMETERS, tables);
        let (mut offsets, mut parse) = (INITIAL_REPEAT_OFFSETS, BlockParse::default());
        finder.parse_dictionary_into(0, input.len(), &mut offsets, &mut parse);
        assert_eq!(parse.sequences.len(), 1);
        let mut search = finder
            .block_search::<TwoTables, USUAL_POSITION_BITS>(&input)
            .unwrap();
        for position in 401..500 {
            let word = word_at(&input, position).unwrap();
            let is_kept = [401, 402, 403, 498, 499].contains(&position);
            let long_distance = search.long.swap(word, position);
            let short_key = search.short_key(word);
            let short_distance = search.short.swap(short_key, position);
            assert_eq!(long_distance == Some(0), is_kept, "long, {position}");
            assert_eq!(short_distance == Some(0), is_kept, "short, {position}");
        }
    }

    /// With one table, a match leaves its third position and its last but one; and its second when
    /// it starts a pair, whose words are both read.
    #[test]
    fn derived_a_match_of_level_one_leaves_three_positions_at_most() {
        let record = drawn(77, 100);
        for (gap_bytes, kept_after_start) in [(20, &[1, 2, 98][..]), (21, &[2, 98])] {
            let input = [&record[..], &drawn(5, gap_bytes), &record, &drawn(6, 50)].concat();
            let tables = SearchTables::default();
            let mut finder = TableFinder::with_tables(&input, LEVEL_ONE, tables);
            let (mut offsets, mut parse) = (INITIAL_REPEAT_OFFSETS, BlockParse::default());
            finder.parse_dictionary_into(0, input.len(), &mut offsets, &mut parse);
            assert_eq!(parse.sequences.len(), 1);
            let mut search = finder
                .block_search::<OneTable, USUAL_POSITION_BITS>(&input)
                .unwrap();
            let start = 100 + gap_bytes;
            for after_start in 1..100 {
                let position = start + after_start;
                let key = search.short_key(word_at(&input, position).unwrap());
                let is_kept = kept_after_start.contains(&after_start);
                let distance = search.short.swap(key, position);
                assert_eq!(distance == Some(0), is_kept, "{gap_bytes}, {after_start}");
            }
        }
    }

    /// The table of a dictionary has four times the usual slots, and its positions go to all parts of
    /// it.
    #[test]
    fn derived_a_dictionary_at_level_one_fills_its_larger_table() {
        let dictionary = tokens(400_000);
        let tables = SearchTables::default();
        let mut finder = TableFinder::before_dictionary(&dictionary, LEVEL_ONE, tables);
        let (mut offsets, mut parse) = (INITIAL_REPEAT_OFFSETS, BlockParse::default());
        finder.parse_dictionary_into(0, dictionary.len(), &mut offsets, &mut parse);
        let slots = finder.index().short;
        assert_eq!(slots.len(), 1 << LARGEST_SHORT_LOG);
        for part in slots.chunks(1 << LOG_IN_CACHE) {
            assert!(part.iter().any(|slot| *slot != 0));
        }
    }

    /// Seven bytes are one position of level 1's key: it is asked at even places and odd ones.
    #[test]
    fn passing_level_one_finds_seven_bytes_wherever_they_are() {
        let name = b"<seven>";
        for literal_bytes in 20..60 {
            let gap = drawn(9, literal_bytes);
            let input = [&name[..], &gap, name, &drawn(10, 40)].concat();
            let sequences = checked_sequences(&input, LEVEL_ONE, input.len());
            assert_eq!(sequences.len(), 1, "after {literal_bytes} literals");
            assert_eq!(sequences[0].match_length, 7);
        }
    }

    /// A job finds what its history holds, without a sequence for it.
    #[test]
    fn derived_an_indexed_history_is_searched() {
        let record = drawn(77, 400);
        let mut input = record.clone();
        input.extend_from_slice(&record);
        let tables = SearchTables::default();
        let mut finder = TableFinder::with_tables(&input, PARAMETERS, tables);
        finder.index_history(400);
        let mut offsets = [0; 3];
        let parse = parse_block(&mut finder, 400, 800, &mut offsets);
        assert_eq!(parse.sequences.len(), 1);
        assert_eq!(parse.sequences[0].match_length, 400);
        assert_eq!(offsets, [400, 0, 0]);
    }

    /// A record that comes again `far_bytes` further on, and its first bytes between: the nearest
    /// position of its key gives a short match, the one behind it the whole record.
    fn record_behind_a_shorter_copy(far_bytes: usize) -> Vec<u8> {
        let record = drawn(77, 60);
        // A run is one match, after which every position is looked at.
        let run = vec![b'-'; far_bytes - 172];
        let mut input = [&record[..], &run, &record[..12]].concat();
        input.extend(drawn(6, 100));
        input.extend_from_slice(&record);
        input.extend(drawn(7, 20));
        input
    }

    #[test]
    fn passing_links_lead_to_a_longer_match_than_the_nearest() {
        let input = record_behind_a_shorter_copy(1_000);
        let lengths = |parameters| -> Vec<u32> {
            let sequences = checked_sequences(&input, parameters, input.len());
            let lengths = sequences.iter().map(|sequence| sequence.match_length);
            lengths.collect()
        };
        assert_eq!(lengths(LINKED), [827, 12, 60]);
        assert_eq!(lengths(NOT_LINKED), [827, 12, 12, 48]);
    }

    /// One byte longer is enough to be taken for a farther offset.
    #[test]
    fn passing_a_linked_match_one_byte_longer_is_taken() {
        let record = drawn(77, 14);
        let mut input = [&record[..13], b"|", &[b'-'; 50], &record[..12]].concat();
        input.extend(drawn(6, 100));
        input.extend_from_slice(&record);
        input.extend(drawn(7, 20));
        let sequences = checked_sequences(&input, LINKED, input.len());
        assert_eq!(sequences.last().unwrap().match_length, 13);
    }

    /// A position whose slot held none of its key leads nowhere, whatever link an earlier position
    /// had left in its place.
    #[test]
    fn breaking_a_position_without_an_earlier_one_has_no_link() {
        let input = drawn(77, 100);
        let few_links = TableParameters {
            window_bytes: 32,
            ..LINKED
        };
        let tables = SearchTables::default();
        let mut finder = TableFinder::with_tables(&input, few_links, tables);
        let mut search = finder
            .block_search::<TwoTablesLinked, USUAL_POSITION_BITS>(&input)
            .unwrap();
        search.put_in_short(1, 10);
        assert_eq!(search.linked_before(10), None);
        search.put_in_short(1, 15);
        assert_eq!(search.linked_before(15), Some(10));
        search.put_in_short(2, 15 + 32);
        assert_eq!(search.linked_before(15 + 32), None);
    }

    #[test]
    fn breaking_a_link_past_the_window_is_not_followed() {
        let narrow = TableParameters {
            window_bytes: 4_096,
            ..LINKED
        };
        for (distance, is_found) in [(4_096, true), (4_097, false)] {
            let input = record_behind_a_shorter_copy(distance);
            let sequences = checked_sequences(&input, narrow, input.len());
            let is_whole = sequences.iter().any(|sequence| sequence.match_length == 60);
            assert_eq!(is_whole, is_found, "{distance} back");
        }
    }

    /// Text that repeats with few changes, whose blocks have hardly a literal: links lead
    /// everywhere, over those that later positions wrote.
    fn nearly_repeated(length: usize) -> Vec<u8> {
        let mut draws = Draws(0x2545_F491_4F6C_DD1D);
        let lines: Vec<Vec<u8>> = (0..40).map(|seed| drawn(seed, 90)).collect();
        let mut bytes = Vec::with_capacity(length + 100);
        while bytes.len() < length {
            let mut line = lines[draws.next() % lines.len()].clone();
            line[draws.next() % 90] = b'#';
            bytes.extend(line);
        }
        bytes.truncate(length);
        bytes
    }

    /// The same bytes again and again, one in ninety changed: the links of a position lead further
    /// back than they are kept, to positions that never had one.
    fn changed_copies(length: usize, copied_bytes: usize) -> Vec<u8> {
        let mut draws = Draws(0x2545_F491_4F6C_DD1D);
        let copied = drawn(5, copied_bytes);
        let mut bytes = Vec::with_capacity(length + copied_bytes);
        while bytes.len() < length {
            let copy_start = bytes.len();
            bytes.extend_from_slice(&copied);
            for start in (copy_start..copy_start + copied_bytes - 90).step_by(90) {
                bytes[start + draws.next() % 90] = b'#';
            }
        }
        bytes.truncate(length);
        bytes
    }

    #[test]
    fn neutral_links_of_another_frame_change_nothing() {
        let other = records(1_000_000);
        let input = changed_copies(1_000_000, 5_000);
        let parses_with = |content: &[u8], tables| {
            let mut finder = TableFinder::with_tables(content, LINKED_AT_TIMES, tables);
            let mut offsets = INITIAL_REPEAT_OFFSETS;
            let mut sequences = Vec::new();
            for start in (0..content.len()).step_by(100_000) {
                let parse = parse_block(&mut finder, start, start + 100_000, &mut offsets);
                sequences.extend(parse.sequences);
            }
            (sequences, finder.suspend().into_tables())
        };
        let (from_new, _) = parses_with(&input, SearchTables::default());
        let (_, mut used_tables) = parses_with(&other, SearchTables::default());
        used_tables.links.fill(1_000);
        let (from_used, _) = parses_with(&input, used_tables);
        assert_eq!(from_new, from_used);
    }

    #[test]
    fn inverse_the_decoder_rebuilds_what_links_found() {
        let source = [nearly_repeated(150), vec![0; 50]].concat();
        for length in 0..=200 {
            checked_sequences(&source[..length], LINKED, 200);
            checked_sequences(&source[..length], LINKED, 13);
        }
        let mut long = nearly_repeated(600_000);
        long.extend(tokens(300_000));
        long.extend(nearly_repeated(300_000));
        for block_bytes in [1_000, 33_333, 128 * 1024] {
            checked_sequences(&long[..100_000], LINKED, block_bytes);
            checked_sequences(&long, LINKED_AT_TIMES, block_bytes);
        }
    }

    /// The links follow the buffer of a stream that loses its first bytes.
    #[test]
    fn inverse_a_slid_buffer_keeps_its_links() {
        const WINDOW_BYTES: usize = 1 << 16;
        const REMOVED_BYTES: usize = 100_001;
        let narrow = TableParameters {
            window_bytes: WINDOW_BYTES,
            ..LINKED
        };
        let input = nearly_repeated(300_000);
        let mut offsets = INITIAL_REPEAT_OFFSETS;
        let mut finder = TableFinder::with_tables(&input, narrow, SearchTables::default());
        parse_block(&mut finder, 0, 200_000, &mut offsets);
        let mut slid_offsets = offsets;
        let index = finder.index();
        let whole = parse_block(&mut finder, 200_000, 300_000, &mut offsets);

        let new_tables = SearchTables::default();
        let mut slid = TableFinder::with_index(&input, narrow, new_tables, &index);
        slid.slide(REMOVED_BYTES).unwrap();
        let mut slid = TableFinder::resume(&input[REMOVED_BYTES..], slid.suspend());
        let (start, end) = (200_000 - REMOVED_BYTES, 300_000 - REMOVED_BYTES);
        let from_slid = parse_block(&mut slid, start, end, &mut slid_offsets);
        assert_eq!(whole.sequences, from_slid.sequences);
    }

    #[test]
    fn passing_links_of_long_keys_lead_to_a_longer_match_than_the_nearest() {
        let input = record_behind_a_shorter_copy(1_000);
        let nearest_only = TableParameters {
            looks_on: LooksOn::AlongLongKeys {
                fruitless_looks: 2,
                compared_positions: 1,
            },
            ..LINKED_BY_LONG_KEYS
        };
        let lengths = |parameters| -> Vec<u32> {
            let sequences = checked_sequences(&input, parameters, input.len());
            let lengths = sequences.iter().map(|sequence| sequence.match_length);
            lengths.collect()
        };
        assert_eq!(lengths(LINKED_BY_LONG_KEYS), [827, 12, 60]);
        assert_eq!(lengths(nearest_only), [827, 12, 12, 48]);
    }

    /// A record, then seven copies of its first bytes, then the record again: its eighth position
    /// back is found if as many are compared, and no other is as long.
    #[test]
    fn breaking_no_more_positions_are_compared_than_asked() {
        let record = drawn(77, 60);
        let mut input = record.clone();
        for (seed, apart_bytes) in (1..8).zip((100..).step_by(3)) {
            // No two are as far apart: a repeated offset would be taken before any link.
            input.extend(drawn(seed, apart_bytes));
            input.extend_from_slice(&record[..12]);
        }
        input.extend(drawn(8, 100));
        input.extend_from_slice(&record);
        input.extend(drawn(9, 20));
        for (compared_positions, is_found) in [(8, true), (7, false)] {
            let parameters = TableParameters {
                looks_on: LooksOn::AlongLongKeys {
                    fruitless_looks: 2,
                    compared_positions,
                },
                ..LINKED_BY_LONG_KEYS
            };
            let sequences = checked_sequences(&input, parameters, input.len());
            let is_whole = sequences.iter().any(|sequence| sequence.match_length == 60);
            assert_eq!(is_whole, is_found, "{compared_positions} compared");
        }
    }

    /// A position the search looked at is put in its slot again with the match it takes: its link
    /// stays. Another key at the same place has none.
    #[test]
    fn breaking_a_position_put_twice_keeps_its_link() {
        let input = drawn(77, 100);
        let few_links = TableParameters {
            window_bytes: 32,
            ..LINKED_BY_LONG_KEYS
        };
        let mut finder = TableFinder::with_tables(&input, few_links, SearchTables::default());
        let mut search = finder
            .block_search::<TwoTablesLinkedByLongKeys, USUAL_POSITION_BITS>(&input)
            .unwrap();
        search.put_in_long(1, 10);
        assert_eq!(search.linked_before(10), None);
        search.put_in_long(1, 15);
        search.put_in_long(1, 15);
        assert_eq!(search.linked_before(15), Some(10));
        search.put_in_long(2, 15 + 32);
        assert_eq!(search.linked_before(15 + 32), None);
    }

    /// The short table links nothing where the long one does, and the reverse.
    #[test]
    fn neutral_only_one_of_the_two_tables_links_its_positions() {
        let input = drawn(77, 100);
        let mut by_short = TableFinder::with_tables(&input, LINKED, SearchTables::default());
        let mut short_search = by_short
            .block_search::<TwoTablesLinked, USUAL_POSITION_BITS>(&input)
            .unwrap();
        short_search.put_in_long(1, 10);
        short_search.put_in_long(1, 15);
        assert_eq!(short_search.linked_before(15), None);
        let tables = SearchTables::default();
        let mut by_long = TableFinder::with_tables(&input, LINKED_BY_LONG_KEYS, tables);
        let mut long_search = by_long
            .block_search::<TwoTablesLinkedByLongKeys, USUAL_POSITION_BITS>(&input)
            .unwrap();
        long_search.put_in_short(1, 10);
        long_search.put_in_short(1, 15);
        assert_eq!(long_search.linked_before(15), None);
    }

    #[test]
    fn breaking_a_link_of_a_long_key_past_the_window_is_not_followed() {
        let narrow = TableParameters {
            window_bytes: 4_096,
            ..LINKED_BY_LONG_KEYS
        };
        for (distance, is_found) in [(4_096, true), (4_097, false)] {
            let input = record_behind_a_shorter_copy(distance);
            let sequences = checked_sequences(&input, narrow, input.len());
            let is_whole = sequences.iter().any(|sequence| sequence.match_length == 60);
            assert_eq!(is_whole, is_found, "{distance} back");
        }
    }

    #[test]
    fn neutral_links_of_long_keys_of_another_frame_change_nothing() {
        let input = changed_copies(1_000_000, 5_000);
        let sequences_with = |tables| {
            let mut finder = TableFinder::with_tables(&input, LONGER_LINKED_BY_LONG_KEYS, tables);
            let mut offsets = INITIAL_REPEAT_OFFSETS;
            let starts = (0..input.len()).step_by(100_000);
            let blocks = starts.map(|start| {
                parse_block(&mut finder, start, start + 100_000, &mut offsets).sequences
            });
            let sequences: Vec<_> = blocks.collect();
            (sequences, finder.suspend().into_tables())
        };
        let (from_new, mut used_tables) = sequences_with(SearchTables::default());
        used_tables.links.fill(1_000);
        let (from_used, _) = sequences_with(used_tables);
        assert_eq!(from_new, from_used);
    }

    #[test]
    fn inverse_the_decoder_rebuilds_what_links_of_long_keys_found() {
        let source = [nearly_repeated(150), vec![0; 50]].concat();
        for length in 0..=200 {
            checked_sequences(&source[..length], LINKED_BY_LONG_KEYS, 200);
            checked_sequences(&source[..length], LINKED_BY_LONG_KEYS, 13);
        }
        let mut long = nearly_repeated(600_000);
        long.extend(tokens(300_000));
        long.extend(changed_copies(300_000, 5_000));
        for block_bytes in [1_000, 33_333, 128 * 1024] {
            checked_sequences(&long[..100_000], LINKED_BY_LONG_KEYS, block_bytes);
            checked_sequences(&long, LONGER_LINKED_BY_LONG_KEYS, block_bytes);
        }
    }

    #[test]
    fn inverse_a_slid_buffer_keeps_the_links_of_its_long_keys() {
        const REMOVED_BYTES: usize = 100_001;
        let narrow = TableParameters {
            window_bytes: 1 << 16,
            ..LINKED_BY_LONG_KEYS
        };
        let input = nearly_repeated(300_000);
        let mut offsets = INITIAL_REPEAT_OFFSETS;
        let mut finder = TableFinder::with_tables(&input, narrow, SearchTables::default());
        parse_block(&mut finder, 0, 200_000, &mut offsets);
        let mut slid_offsets = offsets;
        let index = finder.index();
        let whole = parse_block(&mut finder, 200_000, 300_000, &mut offsets);

        let new_tables = SearchTables::default();
        let mut slid = TableFinder::with_index(&input, narrow, new_tables, &index);
        slid.slide(REMOVED_BYTES).unwrap();
        let mut slid = TableFinder::resume(&input[REMOVED_BYTES..], slid.suspend());
        let (start, end) = (200_000 - REMOVED_BYTES, 300_000 - REMOVED_BYTES);
        let from_slid = parse_block(&mut slid, start, end, &mut slid_offsets);
        assert_eq!(whole.sequences, from_slid.sequences);
    }

    /// Level 6 compares as many positions whatever the block before.
    #[test]
    fn derived_more_positions_are_compared_after_rare_literals() {
        let compared_after = |parameters, literal_bytes| {
            let tables = SearchTables::default();
            let mut state = TableFinder::with_tables(&[], parameters, tables).suspend();
            state.follow_supply(literal_bytes, 100_000);
            state.compared_positions()
        };
        let more = 8 * MORE_COMPARED_AFTER_RARE_LITERALS;
        assert_eq!(compared_after(LONGER_LINKED_BY_LONG_KEYS, 2_999), more);
        assert_eq!(compared_after(LONGER_LINKED_BY_LONG_KEYS, 3_000), 8);
        assert_eq!(compared_after(LINKED_AT_TIMES, 2_999), 8);
    }

    /// At level 7 the blocks of long frames are priced in parts too.
    #[test]
    fn derived_every_frame_with_links_of_long_keys_is_cut_into_parts() {
        for (window_bytes, is_cut) in [(16_384, false), (16_385, true), (1 << 21, true)] {
            let linked = TableParameters {
                window_bytes,
                ..LINKED_BY_LONG_KEYS
            };
            assert_eq!(linked.has_cheaper_parts(), is_cut, "{window_bytes} bytes");
        }
    }

    /// Level 2 has twice the slots of level 1 and its keys, but after a dictionary.
    #[test]
    fn passing_level_two_has_twice_the_slots_of_level_one() {
        let (one, two) = (&SupplyTables::ALONE, &SupplyTables::ALONE_AND_LARGER);
        for supply in [
            MatchSupply::Unknown,
            MatchSupply::Plentiful,
            MatchSupply::Fewer,
            MatchSupply::Scarce,
        ] {
            let (first, second) = (one.table_for(supply), two.table_for(supply));
            assert_eq!(second.log, first.log + 1, "{supply:?}");
            assert_eq!(second.key_bytes, first.key_bytes, "{supply:?}");
        }
        let after_dictionary = two.table_for(MatchSupply::Dictionary);
        assert_eq!(after_dictionary, one.table_for(MatchSupply::Dictionary));
    }

    #[test]
    fn derived_a_match_of_level_two_leaves_four_positions() {
        let input = drawn(8, 200);
        let found = Match {
            start: 20,
            length: 30,
            offset: 10,
            end: 50,
        };
        let mut finder = TableFinder::with_tables(&input, LEVEL_TWO, SearchTables::default());
        let mut search = finder
            .block_search::<OneTableOfLevelTwo, USUAL_POSITION_BITS>(&input)
            .unwrap();
        search.index_match(found);
        let positions = (1..100).filter(|position| {
            let word = word_at(&input, *position).unwrap();
            search.put_in_short(word, *position) == Some(0)
        });
        assert_eq!(positions.collect::<Vec<_>>(), [21, 22, 48, 49]);
    }

    /// Level 2 in frames of 32 to 128 KiB.
    const MIDDLE_FRAME_OF_LEVEL_TWO: TableParameters = TableParameters {
        window_bytes: 100_000,
        short_table: ShortTableChoice::InCache { key_bytes: 6 },
        ..LEVEL_ONE
    };

    /// Where level 1, with the same slots and the same key, puts two.
    #[test]
    fn derived_a_match_of_level_two_leaves_five_positions_in_a_middle_frame() {
        let input = drawn(8, 200);
        let found = Match {
            start: 20,
            length: 30,
            offset: 10,
            end: 50,
        };
        let tables = SearchTables::default();
        let mut finder = TableFinder::with_tables(&input, MIDDLE_FRAME_OF_LEVEL_TWO, tables);
        let mut search = finder
            .block_search::<OneTableOfFivePositions, USUAL_POSITION_BITS>(&input)
            .unwrap();
        search.index_match(found);
        let positions = (1..100).filter(|position| {
            let word = word_at(&input, *position).unwrap();
            search.put_in_short(word, *position) == Some(0)
        });
        assert_eq!(positions.count(), 5);
    }

    /// Its frames are its own: neither those of level 1 with the same table, nor another content's.
    #[test]
    fn inverse_the_decoder_rebuilds_what_level_two_finds_in_a_middle_frame() {
        let input = [nearly_repeated(40_000), tokens(30_000), drawn(4, 10_000)].concat();
        let level_two = checked_sequences(&input, MIDDLE_FRAME_OF_LEVEL_TWO, 128 * 1024);
        let as_level_one = TableParameters {
            short_table: ShortTableChoice::Fixed(ShortTable::new(LOG_IN_CACHE, 6)),
            ..MIDDLE_FRAME_OF_LEVEL_TWO
        };
        let level_one = checked_sequences(&input, as_level_one, 128 * 1024);
        assert_ne!(level_two, level_one);
    }

    /// The slots and the key of level 4 after blocks of these shares of literals, one after another.
    fn level_four_tables_after(literal_percents: &[usize]) -> Vec<(u32, u32)> {
        let tables = &SupplyTables::BESIDE_A_LARGER_LONG_TABLE;
        let mut supply = MatchSupply::Unknown;
        let after_each = literal_percents.iter().map(|percent| {
            supply = tables.supply_after(supply, percent * 1_000, 100_000);
            let table = tables.table_for(supply);
            (table.log, table.key_bytes)
        });
        after_each.collect()
    }

    #[test]
    fn passing_level_four_searches_text_with_a_longer_key_and_noise_with_more_slots() {
        let (usual, text, noise) = ((18, 5), (14, 6), (19, 5));
        assert_eq!(
            level_four_tables_after(&[10, 4, 4, 15]),
            [usual, usual, text, text]
        );
        assert_eq!(
            level_four_tables_after(&[50, 51, 6, 5]),
            [usual, noise, noise, usual]
        );
        assert_eq!(
            level_four_tables_after(&[4, 4, 16, 4]),
            [usual, text, usual, usual]
        );
    }

    #[test]
    fn derived_level_four_starts_with_its_usual_slots_with_or_without_a_dictionary() {
        let tables = &SupplyTables::BESIDE_A_LARGER_LONG_TABLE;
        for supply in [MatchSupply::Unknown, MatchSupply::Dictionary] {
            assert_eq!(
                tables.table_for(supply),
                ShortTable::new(18, 5),
                "{supply:?}"
            );
        }
    }

    /// The slices of a picture: one block in four has as few literals as text.
    #[test]
    fn breaking_one_block_of_few_literals_does_not_change_the_table_of_level_four() {
        let shares = [4, 10, 11, 8, 3, 10, 11, 8, 4, 10];
        assert_eq!(level_four_tables_after(&shares), [(18, 5); 10]);
    }

    #[test]
    fn neutral_the_other_levels_take_one_block_to_change_their_table() {
        for tables in [
            &SupplyTables::BESIDE_A_LONG_TABLE,
            &SupplyTables::ALONE,
            &SupplyTables::ALONE_AND_LARGER,
            &SupplyTables::NEXT_TO_RAW_LITERALS,
            &SupplyTables::WEIGHED,
        ] {
            let after_one = tables.supply_after(MatchSupply::Fewer, 1_000, 100_000);
            assert_eq!(after_one, MatchSupply::Plentiful);
        }
    }

    #[test]
    fn inverse_the_decoder_rebuilds_what_level_four_finds_as_its_table_changes() {
        let text = nearly_repeated(400_000);
        let input = [&text[..], &drawn(4, 300_000), &tokens(200_000), &text].concat();
        for block_bytes in [16 * 1024, 50_000, 128 * 1024] {
            checked_sequences(&input, LEVEL_FOUR, block_bytes);
        }
    }

    /// Among bytes that repeat nothing, a negative level puts in its table the pairs it searches, and
    /// none of the positions it leaves out: six, and one more for every 32 literals.
    #[test]
    fn passing_the_positions_left_out_are_not_searched() {
        let input = drawn(3, 200);
        let mut finder = TableFinder::with_tables(&input, APART, SearchTables::default());
        let mut offsets = INITIAL_REPEAT_OFFSETS;
        parse_block(&mut finder, 0, input.len(), &mut offsets);
        let mut search = finder
            .block_search::<OneTableApart, USUAL_POSITION_BITS>(&input)
            .unwrap();
        let mut searched = Vec::new();
        let mut pair = 0;
        while pair < 180 {
            searched.extend([pair, pair + 1]);
            pair += 2 + 6 + pair / 32;
        }
        for position in 0..180 {
            let word = word_at(&input, position).unwrap();
            let is_there = search.put_in_short(word, position) == Some(0);
            assert_eq!(is_there, searched.contains(&position), "at {position}");
        }
    }

    /// A long repeat is found from the first pair searched in both of its copies, then extended back
    /// over all that was left out before.
    #[test]
    fn breaking_a_long_match_is_whole_wherever_it_starts() {
        for bytes_between in 100..108 {
            let record = drawn(77, 1_000);
            let mut input = [drawn(1, 50), record.clone(), drawn(2, bytes_between)].concat();
            input.extend_from_slice(&record);
            input.extend(drawn(4, 40));
            let sequences = checked_sequences(&input, APART, input.len());
            let lengths: Vec<u32> = sequences.iter().map(|found| found.match_length).collect();
            assert_eq!(lengths, [1_000], "{bytes_between} bytes between");
        }
    }

    #[test]
    fn inverse_the_decoder_rebuilds_what_is_searched_apart() {
        let mut long = records(200_000);
        long.extend(tokens(200_000));
        long.extend(drawn(9, 50_000));
        for left_out_positions in [0, 1, 6, 1_000, usize::MAX / 4] {
            for (window_bytes, key_bytes) in [(1 << 14, 5), (1 << 15, 7), (1 << 19, 7)] {
                let table = ShortTable {
                    log: LOG_IN_CACHE,
                    key_bytes,
                };
                let parameters = TableParameters {
                    window_bytes,
                    short_table: if window_bytes <= 1 << 15 {
                        ShortTableChoice::OfSmallFrame(table)
                    } else {
                        ShortTableChoice::Fixed(table)
                    },
                    looks_on: LooksOn::Nowhere { left_out_positions },
                    ..APART
                };
                checked_sequences(&long, parameters, 100_000);
                checked_sequences(&long[..200], parameters, 13);
            }
        }
    }

    /// Below level -2, seven bytes make a match in frames of 32 KiB, and six do not.
    #[test]
    fn breaking_a_match_shorter_than_the_key_is_not_found_in_small_frames() {
        for (repeated_bytes, is_found) in [(6, false), (7, true)] {
            let name = &b"<names>"[..repeated_bytes];
            // A run is one match, after which every position is looked at.
            let mut input = [&drawn(9, 10)[..], name, &drawn(3, 10), &[b'-'; 60]].concat();
            input.extend(drawn(5, 10));
            input.extend_from_slice(name);
            input.extend(drawn(6, 20));
            let small_frame = TableParameters {
                window_bytes: 1 << 15,
                short_table: ShortTableChoice::OfSmallFrame(ShortTable {
                    log: LOG_IN_CACHE,
                    key_bytes: 7,
                }),
                looks_on: LooksOn::Nowhere {
                    left_out_positions: 0,
                },
                ..APART
            };
            let sequences = checked_sequences(&input, small_frame, input.len());
            let has_found_the_name = sequences.len() == 2;
            assert_eq!(has_found_the_name, is_found, "{repeated_bytes} bytes");
        }
    }

    /// Programs leave many literals, which are written as they are: the key is shorter there, and
    /// long again among bytes that repeat nothing.
    #[test]
    fn derived_the_first_negative_levels_choose_their_key_by_the_literals() {
        let tables = &SupplyTables::NEXT_TO_RAW_LITERALS;
        let mut supply = MatchSupply::Unknown;
        for (literal_bytes, key_bytes) in [
            (20_000, 7),
            (50_000, 7),
            (51_000, 6),
            (26_000, 6),
            (96_000, 7),
            (91_000, 7),
            (90_000, 6),
            (25_000, 7),
        ] {
            supply = tables.supply_after(supply, literal_bytes, 100_000);
            let table = tables.table_for(supply);
            assert_eq!(table.key_bytes, key_bytes, "{literal_bytes} literals");
            assert_eq!(table.log, LOG_IN_CACHE);
        }
    }

    /// A block tells whether the next follows links, unless it is too small to tell.
    #[test]
    fn derived_links_are_followed_after_rare_literals() {
        let tables = SearchTables::default();
        let mut state = TableFinder::with_tables(&[], LINKED_AT_TIMES, tables).suspend();
        assert!(!state.follows_links());
        for (literal_bytes, block_bytes, follows) in [
            (2_999, 100_000, true),
            (3_000, 100_000, false),
            (0, SMALLEST_TELLING_BLOCK_BYTES - 1, false),
            (0, SMALLEST_TELLING_BLOCK_BYTES, true),
            (10_000, SMALLEST_TELLING_BLOCK_BYTES - 1, true),
        ] {
            state.follow_supply(literal_bytes, block_bytes);
            assert_eq!(state.follows_links(), follows, "{literal_bytes} literals");
        }
        let one_block = TableFinder::with_tables(&[], LINKED, SearchTables::default());
        assert!(one_block.suspend().follows_links());
        let never = TableFinder::with_tables(&[], NOT_LINKED, SearchTables::default());
        assert!(!never.suspend().follows_links());
    }

    /// Among literals, level 1 and the short frames of level 3 leave out positions twice as fast.
    #[test]
    fn derived_short_frames_of_level_three_leave_out_more_literals() {
        let of_frame = |window_bytes, parameters| TableParameters {
            window_bytes,
            ..parameters
        };
        let every_match = TableParameters {
            looks_on: LooksOn::FromEveryMatch,
            ..PARAMETERS
        };
        assert_eq!(of_frame(65_536, PARAMETERS).skip_strength(), 7);
        assert_eq!(of_frame(65_537, PARAMETERS).skip_strength(), 8);
        assert_eq!(of_frame(65_536, every_match).skip_strength(), 8);
        assert_eq!(of_frame(65_536, LINKED).skip_strength(), 8);
        assert_eq!(LEVEL_ONE.skip_strength(), 7);
    }

    /// The room of the literals serves from block to block and from frame to frame.
    #[test]
    fn derived_the_room_of_the_literals_is_kept() {
        let input = tokens(100_000);
        let mut finder = TableFinder::with_tables(&input, PARAMETERS, SearchTables::default());
        let mut parse = BlockParse::default();
        for (start, end) in [(0, 60_000), (60_000, 100_000)] {
            let mut offsets = INITIAL_REPEAT_OFFSETS;
            finder.parse_block_into(start, end, &mut offsets, &mut parse);
            assert_eq!(parse.literals.room_bytes(), 60_000 + COPIED_AT_ONCE);
        }
    }

    /// What small frames parse with tables that others were searched with, against new ones: frames
    /// of other lengths, of the other key, of the large tables, and enough of them for the places
    /// to start again.
    #[test]
    fn neutral_frames_before_change_nothing_of_a_small_frame() {
        let source = [tokens(40_000), records(40_000)].concat();
        let mut draws = Draws(0x51AB_7E11);
        let mut tables = SearchTables::default();
        for index in 0..600 {
            let parameters = SMALL_FRAMES.get(index % 6).copied().unwrap_or(PARAMETERS);
            let length = 1 + draws.next() % parameters.window_bytes.min(32 * 1024);
            let start = draws.next() % (source.len() - length);
            let content = &source[start..start + length];
            let parsed = |given_tables| {
                let mut finder = TableFinder::with_tables(content, parameters, given_tables);
                let mut offsets = INITIAL_REPEAT_OFFSETS;
                let parse = parse_block(&mut finder, 0, length, &mut offsets);
                let sequences = (parse.sequences, parse.literals, offsets);
                (sequences, finder.suspend().into_tables())
            };
            let (from_new, _) = parsed(SearchTables::default());
            let (from_used, kept) = parsed(tables);
            assert_eq!(from_new, from_used, "frame {index} of {length} bytes");
            tables = kept;
        }
    }

    /// Two keys that share a slot and its tag: only their bytes tell them apart.
    #[test]
    fn breaking_another_key_of_the_same_slot_is_refused_by_its_bytes() {
        for (parameters, [earlier_key, key]) in [
            (SMALLEST_FRAME, [&b"adga"[..], b"raae"]),
            (SMALL_FRAME, [b"abaa.", b"vmto."]),
            (SMALLEST_FRAME_OF_LEVEL_ONE, [b"abaa.", b"vmto."]),
        ] {
            let parts = [&drawn(3, 40)[..], earlier_key, &drawn(4, 30), key];
            let input = [&parts.concat()[..], &drawn(5, 40)].concat();
            assert_eq!(checked_sequences(&input, parameters, input.len()), []);
        }
    }

    /// Well-mixed positions fill the share of the slots that chance gives them: 63 % when there are
    /// as many of both. Half the slots would keep 43 %.
    #[test]
    fn derived_every_slot_of_the_small_tables_serves() {
        let input = drawn(21, 32 * 1024);
        let mut finder = TableFinder::with_tables(&input, SMALL_FRAME, SearchTables::default());
        let mut search = finder
            .small_search::<TwoSmallTables<SMALL_FRAMES_KEY_BYTES>, SMALL_FRAMES_KEY_BYTES, SMALL_FRAMES_SHORT_LOG>(&input, 0..input.len())
            .unwrap();
        let word = |position| word_at(&input, position).unwrap();
        let long_positions = 0..1 << 13;
        let short_positions = 0..1 << 14;
        for position in long_positions.clone() {
            search.put_in_long(word(position), position);
        }
        for position in short_positions.clone() {
            search.put_in_short(word(position), position);
        }
        // Asked for from its own place, a position left in its slot is at no distance.
        let kept_long = long_positions
            .rev()
            .filter(|position| search.put_in_long(word(*position), *position) == Some(0))
            .count();
        let kept_short = short_positions
            .rev()
            .filter(|position| search.put_in_short(word(*position), *position) == Some(0))
            .count();
        assert!((5_000..5_400).contains(&kept_long), "{kept_long}");
        assert!((10_000..10_800).contains(&kept_short), "{kept_short}");
    }

    /// The same content twice: the second frame finds no match in the first.
    #[test]
    fn breaking_a_small_frame_takes_no_match_from_the_one_before() {
        let input = drawn(12, 8_000);
        for parameters in SMALL_FRAMES {
            let mut tables = SearchTables::default();
            for _ in 0..3 {
                let mut finder = TableFinder::with_tables(&input, parameters, tables);
                let mut offsets = INITIAL_REPEAT_OFFSETS;
                let parse = parse_block(&mut finder, 0, input.len(), &mut offsets);
                assert_eq!(parse.sequences, []);
                tables = finder.suspend().into_tables();
            }
        }
    }

    /// A window of a few kilobytes over a long content: blocks, then a slid buffer, past the places
    /// given to a frame.
    #[test]
    fn inverse_a_long_content_in_a_small_window_is_parsed_the_same_from_a_slid_buffer() {
        const BLOCK_BYTES: usize = 16 * 1024;
        const REMOVED_BYTES: usize = 4 * BLOCK_BYTES;
        let source = [records(700_000), tokens(500_000)].concat();
        checked_sequences(&source, SMALLEST_FRAME, BLOCK_BYTES);

        let mut whole = TableFinder::with_tables(&source, SMALLEST_FRAME, SearchTables::default());
        let mut slid = TableFinder::with_tables(&source, SMALLEST_FRAME, SearchTables::default());
        let (mut whole_offsets, mut slid_offsets) =
            (INITIAL_REPEAT_OFFSETS, INITIAL_REPEAT_OFFSETS);
        let mut buffer_start = 0;
        for start in (0..source.len() - BLOCK_BYTES).step_by(BLOCK_BYTES) {
            if start - buffer_start == 2 * REMOVED_BYTES {
                slid.slide(REMOVED_BYTES).unwrap();
                buffer_start += REMOVED_BYTES;
                slid = TableFinder::resume(&source[buffer_start..], slid.suspend());
            }
            let block = start..start + BLOCK_BYTES;
            let from_whole = parse_block(&mut whole, block.start, block.end, &mut whole_offsets);
            let from_slid = parse_block(
                &mut slid,
                block.start - buffer_start,
                block.end - buffer_start,
                &mut slid_offsets,
            );
            assert_eq!(
                from_whole.sequences, from_slid.sequences,
                "block at {start}"
            );
            assert_eq!(whole_offsets, slid_offsets);
        }
    }

    /// Its second and its third in both tables, its last but one in the long one, its last in the
    /// short one.
    #[test]
    fn derived_a_match_of_a_small_frame_leaves_four_positions() {
        let input = drawn(8, 200);
        let found = Match {
            start: 20,
            length: 30,
            offset: 10,
            end: 50,
        };
        let (mut in_long, mut in_short) = (Vec::new(), Vec::new());
        for position in 0..100 {
            // Each question leaves its own position: a frame for each.
            let tables = SearchTables::default();
            let mut finder = TableFinder::with_tables(&input, SMALLEST_FRAME, tables);
            let mut search = finder
                .small_search::<TwoSmallTables<SMALLEST_FRAMES_KEY_BYTES>, SMALLEST_FRAMES_KEY_BYTES, SMALLEST_FRAMES_SHORT_LOG>(
                    &input,
                    0..input.len(),
                )
                .unwrap();
            search.index_match(found);
            let word = word_at(&input, position).unwrap();
            if search.put_in_long(word, position) == Some(0) {
                in_long.push(position);
            }
            if search.put_in_short(word, position) == Some(0) {
                in_short.push(position);
            }
        }
        assert_eq!(in_long, [21, 22, 48]);
        assert_eq!(in_short, [21, 22, 49]);
    }

    /// Of a long history, the one table of level 1 is given the end, and the two tables all.
    #[test]
    fn derived_the_history_indexed_is_what_the_tables_remember() {
        let record = drawn(77, 400);
        let history = [
            &record[..],
            &drawn(78, 200_000),
            &drawn(79, 400),
            &drawn(80, 50_000),
        ];
        let history = history.concat();
        for (parameters, copied_from, is_found) in [
            (LEVEL_ONE, 0, false),
            (LEVEL_ONE, 200_400, true),
            (PARAMETERS, 0, true),
            (PARAMETERS, 200_400, true),
        ] {
            let copied = &history[copied_from..copied_from + 400];
            let input = [&history[..], copied].concat();
            let mut finder = TableFinder::with_tables(&input, parameters, SearchTables::default());
            let remembered = finder.remembered_history_bytes();
            // Three bytes a position, two positions a slot; two tables remember all of it.
            let expected = if parameters.long_log.is_some() {
                usize::MAX
            } else {
                3 * 2 * (1 << LOG_IN_CACHE)
            };
            assert_eq!(remembered, expected);
            finder.index_history(history.len());
            let mut offsets = INITIAL_REPEAT_OFFSETS;
            let parse = parse_block(&mut finder, history.len(), input.len(), &mut offsets);
            assert_eq!(
                !parse.sequences.is_empty(),
                is_found,
                "copied from {copied_from}"
            );
        }
    }

    /// The history of a job, in both kinds of small frames.
    #[test]
    fn derived_an_indexed_history_is_searched_in_a_small_window() {
        let record = drawn(77, 400);
        let input = [&record[..], &record].concat();
        for parameters in SMALL_FRAMES {
            let tables = SearchTables::default();
            let mut finder = TableFinder::with_tables(&input, parameters, tables);
            finder.index_history(400);
            let mut offsets = [0; 3];
            let parse = parse_block(&mut finder, 400, 800, &mut offsets);
            assert_eq!(parse.sequences.len(), 1);
            assert_eq!(parse.sequences[0].match_length, 400);
        }
    }

    /// A frame after a dictionary uses the large tables: the dictionary's index is a copy of them.
    #[test]
    fn derived_a_small_frame_after_a_dictionary_finds_it() {
        let record = drawn(77, 400);
        let input = [&record[..], &record].concat();
        for parameters in SMALL_FRAMES {
            let tables = SearchTables::default();
            let mut indexing = TableFinder::before_dictionary(&input, parameters, tables);
            let mut offsets = INITIAL_REPEAT_OFFSETS;
            indexing.parse_dictionary_into(0, 400, &mut offsets, &mut BlockParse::default());
            let index = indexing.index();
            for mut finder in [
                indexing,
                TableFinder::with_index(&input, parameters, SearchTables::default(), &index),
            ] {
                let parse = parse_block(&mut finder, 400, 800, &mut INITIAL_REPEAT_OFFSETS.clone());
                assert_eq!(parse.sequences.len(), 1);
                assert_eq!(parse.sequences[0].offset_value, 400 + 3);
            }
        }
    }

    /// A link for each position of the window and no more, up to 2^18.
    #[test]
    fn derived_the_links_go_as_far_back_as_the_window() {
        for (window_bytes, links_log) in [(1, 0), (1_000, 10), (131_072, 17), (1 << 21, 18)] {
            let linked = TableParameters {
                window_bytes,
                ..LINKED
            };
            assert_eq!(linked.links_log(), links_log, "{window_bytes} bytes");
        }
        assert_eq!(NOT_LINKED.links_log(), 0);
    }

    /// The parts of a block are priced where a frame is one block, and long enough.
    #[test]
    fn derived_a_frame_of_one_long_block_is_cut_into_parts() {
        for (window_bytes, is_cut) in [
            (16_384, false),
            (16_385, true),
            (131_072, true),
            (131_073, false),
        ] {
            let linked = TableParameters {
                window_bytes,
                ..LINKED
            };
            assert_eq!(linked.has_cheaper_parts(), is_cut, "{window_bytes} bytes");
            let not_linked = TableParameters {
                window_bytes,
                ..NOT_LINKED
            };
            assert!(!not_linked.has_cheaper_parts());
        }
    }
}

/// The weighing of levels 5 and 6, on every match of two tables.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    reason = "a failure is the test failure, with its location"
)]
mod weighing_tests {
    use std::ops::Range;

    use super::{
        LONGEST_WEIGHED_ALONG_LINKS_BYTES, LONGEST_WEIGHED_BYTES, LooksOn, Match, RecentOffsets,
        SearchTables, ShortTable, ShortTableChoice, TableFinder, TableParameters,
        TwoTablesLinkedByLongKeys, TwoTablesWeighed, USUAL_POSITION_BITS, word_at,
    };
    use crate::match_finder::BlockParse;
    use crate::position_table::KeyedTable as _;
    use crate::sequences::{INITIAL_REPEAT_OFFSETS, resolve_offset};

    /// Where the search hits its first match in `crafted`.
    const HIT: usize = 200;
    /// Where the copy of the pattern's first bytes is.
    const FIRST_COPY: usize = 20;
    /// Where the copy of its later bytes is.
    const LATER_COPY: usize = 100;
    const PATTERN_BYTES: usize = 64;
    const ONE_LOOK: LooksOn = LooksOn::AtNextPositions {
        fruitless_looks: 1,
        compared_positions: 1,
    };
    const TWO_LOOKS: LooksOn = LooksOn::AtNextPositions {
        fruitless_looks: 2,
        compared_positions: 1,
    };

    fn parameters(looks_on: LooksOn) -> TableParameters {
        let short_table = ShortTable {
            log: 14,
            key_bytes: 5,
        };
        TableParameters {
            window_bytes: 1 << 16,
            long_log: Some(14),
            short_table: ShortTableChoice::Fixed(short_table),
            looks_on,
        }
    }

    /// Bytes from `SplitMix64` words (Steele, Lea, Flood, OOPSLA 2014), from `seed`.
    fn distinct(length: usize, seed: u64) -> Vec<u8> {
        (0..length as u64)
            .map(|index| {
                let mut mixed = (index + seed * 1_000_003)
                    .wrapping_add(1)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15);
                mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                (mixed ^ (mixed >> 31)).to_le_bytes()[0]
            })
            .collect()
    }

    /// Distinct bytes with a pattern at `hit`, and copies of parts of it before: a place, and the
    /// bytes of the pattern put there.
    fn crafted_from(hit: usize, copies: &[(usize, Range<usize>)]) -> Vec<u8> {
        let mut input = distinct(hit + 300, 17);
        let pattern = distinct(PATTERN_BYTES, 18);
        input[hit..hit + PATTERN_BYTES].copy_from_slice(&pattern);
        for (place, copied) in copies {
            let end = place + copied.len();
            input[*place..end].copy_from_slice(&pattern[copied.clone()]);
            // The bytes around are others than the pattern's: a match extends neither way.
            input[place - 1] = input[hit + copied.start - 1] ^ 0xFF;
            input[end] = pattern[copied.end] ^ 0xFF;
        }
        input
    }

    /// The pattern at `HIT` agrees on exactly `first_match_bytes` with the bytes at `FIRST_COPY`,
    /// and `positions_on` bytes later on exactly `later_match_bytes` with those at `LATER_COPY`.
    fn crafted(first_match_bytes: usize, positions_on: usize, later_match_bytes: usize) -> Vec<u8> {
        let later_bytes = positions_on..positions_on + later_match_bytes;
        let copies = [
            (FIRST_COPY, 0..first_match_bytes),
            (LATER_COPY, later_bytes),
        ];
        crafted_from(HIT, &copies)
    }

    fn parse(input: &[u8], look: LooksOn) -> BlockParse {
        let tables = SearchTables::default();
        let mut finder = TableFinder::with_tables(input, parameters(look), tables);
        let (mut repeat_offsets, mut parse) = (INITIAL_REPEAT_OFFSETS, BlockParse::default());
        finder.parse_block_into(0, input.len(), &mut repeat_offsets, &mut parse);
        parse
    }

    /// Each sequence's start, length and distance back.
    fn matches(parse: &BlockParse) -> Vec<(usize, u32, u32)> {
        let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
        let mut position = 0;
        let mut found = Vec::new();
        for sequence in &parse.sequences {
            position += sequence.literals_length as usize;
            let offset = resolve_offset(
                sequence.offset_value,
                sequence.literals_length,
                &mut repeat_offsets,
            )
            .unwrap();
            found.push((position, sequence.match_length, offset));
            position += sequence.match_length as usize;
        }
        found
    }

    /// The input the decoder rebuilds from `parse`.
    fn replay(parse: &BlockParse) -> Vec<u8> {
        let mut output = Vec::new();
        let mut literal_position = 0;
        let mut position = 0;
        for (start, length, offset) in matches(parse) {
            let literal_end = literal_position + (start - position);
            output.extend_from_slice(&parse.literals[literal_position..literal_end]);
            literal_position = literal_end;
            for _ in 0..length {
                output.push(output[output.len() - offset as usize]);
            }
            position = start + length as usize;
        }
        output.extend_from_slice(&parse.literals[literal_position..]);
        output
    }

    /// Records of 40 bytes with a few fields varying: matches of every length.
    fn records(count: u64) -> Vec<u8> {
        let mut input = Vec::new();
        for index in 0..count {
            input.extend_from_slice(b"rec:");
            input.extend_from_slice(&(index * 7_919 % 1_000).to_le_bytes()[..3]);
            input.extend_from_slice(b"|fixed-field|");
            input.extend_from_slice(&distinct(6, index));
            input.extend_from_slice(&(index % 13).to_le_bytes()[..2]);
            input.extend_from_slice(b";\n");
        }
        input
    }

    /// A match of the long table gives way as one of the short table does: the look of
    /// level 3 weighs its short matches only.
    #[test]
    fn passing_a_match_worth_more_one_position_on_is_taken() {
        for first_match_bytes in [6, 12] {
            let input = crafted(first_match_bytes, 1, 24);
            let taken = matches(&parse(&input, ONE_LOOK));
            let later_offset = (HIT + 1 - LATER_COPY) as u32;
            assert!(taken.contains(&(HIT + 1, 24, later_offset)), "{taken:?}");
            assert!(!taken.iter().any(|(start, ..)| *start == HIT));
        }
    }

    /// Four bytes at the last offset, that no table is keyed on, one position after five at another:
    /// they cost less to write, wherever the pair of positions starts.
    #[test]
    fn passing_the_last_offset_is_weighed_one_position_on() {
        for hit in [200, 201] {
            let mut input = distinct(400, 17);
            input.copy_within(10..40, 150);
            let last_offset = 140;
            let name = distinct(5, 18);
            input[100..105].copy_from_slice(&name);
            input[hit..hit + 5].copy_from_slice(&name);
            let earlier = hit + 1 - last_offset;
            input[earlier..earlier + 4].copy_from_slice(&name[1..]);
            let taken = matches(&parse(&input, ONE_LOOK));
            assert_eq!(taken, [(150, 30, 140), (hit + 1, 4, 140)]);
        }
    }

    /// As long, one position on: the literal it leaves is not paid.
    #[test]
    fn breaking_a_match_as_long_one_position_on_is_refused() {
        let input = crafted(12, 1, 12);
        let taken = matches(&parse(&input, ONE_LOOK));
        let first_offset = (HIT - FIRST_COPY) as u32;
        assert!(taken.contains(&(HIT, 12, first_offset)), "{taken:?}");
    }

    /// The match that is worth more is looked on from in its turn, with as many looks.
    #[test]
    fn passing_a_better_match_is_looked_on_from() {
        let copies = [(FIRST_COPY, 0..6), (LATER_COPY, 1..13), (140, 2..42)];
        let taken = matches(&parse(&crafted_from(HIT, &copies), ONE_LOOK));
        assert!(taken.contains(&(HIT + 2, 40, 62)), "{taken:?}");
    }

    /// Past 512 literals, two positions in four are looked at. Where the first two of a match are
    /// skipped, the third finds it whole, and the look goes on from the third.
    #[test]
    fn derived_the_look_starts_where_the_match_was_found() {
        let copies = [(FIRST_COPY, 0..8), (LATER_COPY, 3..43)];
        let mut later_starts = 0;
        for hit in 700..704 {
            let taken = matches(&parse(&crafted_from(hit, &copies), ONE_LOOK));
            let starts_later = taken.iter().any(|(start, ..)| *start == hit + 3);
            later_starts += u32::from(starts_later);
        }
        assert_eq!(later_starts, 1);
    }

    /// One byte longer, one position on, but twice as far back: the offset costs more than the byte
    /// saves.
    #[test]
    fn breaking_a_longer_match_much_further_back_is_refused() {
        let input = crafted_from(HIT, &[(LATER_COPY, 0..12), (FIRST_COPY, 1..14)]);
        let taken = matches(&parse(&input, ONE_LOOK));
        let near_offset = (HIT - LATER_COPY) as u32;
        assert!(taken.contains(&(HIT, 12, near_offset)), "{taken:?}");
    }

    /// A match already long is taken as it is found, whatever comes after it.
    #[test]
    fn neutral_a_long_match_is_never_weighed() {
        let longest_weighed = LONGEST_WEIGHED_BYTES;
        let input = crafted(longest_weighed, 1, longest_weighed + 20);
        let first = matches(&parse(&input, LooksOn::FromShortMatches));
        assert_eq!(matches(&parse(&input, TWO_LOOKS)), first);
        let one_byte_shorter = crafted(longest_weighed - 1, 1, longest_weighed + 20);
        let weighed = matches(&parse(&one_byte_shorter, TWO_LOOKS));
        assert!(weighed.iter().any(|(start, ..)| *start == HIT + 1));
    }

    #[test]
    fn inverse_every_look_replays_to_the_input() {
        let input = records(2_000);
        for look in [LooksOn::FromShortMatches, ONE_LOOK, TWO_LOOKS] {
            assert_eq!(replay(&parse(&input, look)), input, "{look:?}");
        }
    }

    /// Bytes of a few symbols, runs and copies of earlier bytes, from `seed`: the buckets of
    /// a small table are fought over, and matches overlap everywhere.
    fn generated(length: usize, seed: u64) -> Vec<u8> {
        let choices = distinct(length * 3, seed);
        let mut input: Vec<u8> = Vec::with_capacity(length + 64);
        let (choices, _) = choices.as_chunks::<3>();
        for [kind, distance, count] in choices {
            let (kind, distance, count) = (*kind, usize::from(*distance), usize::from(*count));
            if kind < 90 && distance < input.len() {
                let start = input.len() - distance - 1;
                for index in 0..count % 60 {
                    input.push(input[start + index]);
                }
            } else {
                input.push(kind % 5);
            }
            if input.len() >= length {
                break;
            }
        }
        input
    }

    /// Blocks written as a stream's flushes write them, each over a buffer that ends with
    /// it, the tables kept: every block replays to its bytes, whatever the look indexed at
    /// the end of the block before.
    #[test]
    fn inverse_blocks_of_a_growing_buffer_replay_over_crowded_tables() {
        for seed in 0..400 {
            let input = generated(3_000, seed);
            let block_bytes = 1 + usize::try_from(seed * 37 % 700).unwrap();
            for look in [ONE_LOOK, TWO_LOOKS] {
                let crowded = TableParameters {
                    window_bytes: 1 << (6 + seed % 6),
                    long_log: Some(6),
                    short_table: ShortTableChoice::Fixed(ShortTable {
                        log: 6,
                        key_bytes: 4 + u32::try_from(seed % 2).unwrap(),
                    }),
                    looks_on: look,
                };
                let new = TableFinder::with_tables(&[], crowded, SearchTables::default());
                let mut state = new.suspend();
                let mut encoder_offsets = INITIAL_REPEAT_OFFSETS;
                let mut decoder_offsets = INITIAL_REPEAT_OFFSETS;
                let mut output = Vec::new();
                for start in (0..input.len()).step_by(block_bytes) {
                    let end = input.len().min(start + block_bytes);
                    let buffer = &input[..end];
                    let mut finder = TableFinder::resume(buffer, state);
                    let mut block = BlockParse::default();
                    finder.parse_block_into(start, end, &mut encoder_offsets, &mut block);
                    state = finder.suspend();
                    replay_after(&mut output, &block, &mut decoder_offsets);
                    assert_eq!(output, buffer, "seed {seed}, {look:?}");
                }
            }
        }
    }

    /// Appends to `output` the bytes the decoder rebuilds from a block that follows it.
    fn replay_after(output: &mut Vec<u8>, block: &BlockParse, repeat_offsets: &mut [u32; 3]) {
        let mut literals = block.literals.as_slice();
        for sequence in &block.sequences {
            let (run, rest) = literals.split_at(sequence.literals_length as usize);
            output.extend_from_slice(run);
            literals = rest;
            let offset = resolve_offset(
                sequence.offset_value,
                sequence.literals_length,
                repeat_offsets,
            )
            .unwrap() as usize;
            for _ in 0..sequence.match_length {
                output.push(output[output.len() - offset]);
            }
        }
        output.extend_from_slice(literals);
    }

    /// One fruitless look ends the search of level 5; level 6 goes one position further.
    #[test]
    fn derived_the_second_look_reaches_a_match_two_positions_on() {
        let input = crafted(6, 2, 40);
        let later_offset = (HIT + 2 - LATER_COPY) as u32;
        let one_look = matches(&parse(&input, ONE_LOOK));
        assert!(
            one_look.iter().any(|(start, ..)| *start == HIT),
            "{one_look:?}"
        );
        let two_looks = matches(&parse(&input, TWO_LOOKS));
        assert!(
            two_looks.contains(&(HIT + 2, 40, later_offset)),
            "{two_looks:?}"
        );
    }

    /// The offsets kept cost nearly nothing, the last least, and a byte of literals what a byte of
    /// match saves.
    #[test]
    fn derived_the_worth_follows_the_offset_and_the_literals_before() {
        let offsets = RecentOffsets::from_decoder([300, 400, 500]);
        let worth = |start, length, offset| {
            let end = start + length;
            let found = Match {
                start,
                length,
                offset,
                end,
            };
            found.worth(offsets)
        };
        assert!(worth(50, 10, 300) > worth(50, 10, 400));
        assert!(worth(50, 10, 400) > worth(50, 10, 3));
        assert!(worth(50, 10, 3) > worth(50, 10, 500));
        assert_eq!(worth(50, 10, 300), worth(51, 11, 300));
    }

    /// One position on, the nearest match is no longer than the one found first, and the one linked
    /// behind it is: level 7 takes it, where the levels that follow no link there keep the first.
    #[test]
    fn passing_a_longer_match_one_link_behind_the_next_position_is_taken() {
        let input = crafted_from(HIT, &[(20, 0..12), (60, 1..41), (120, 1..13)]);
        let along_long_keys = LooksOn::AlongLongKeys {
            fruitless_looks: 2,
            compared_positions: 4,
        };
        let found = matches(&parse(&input, along_long_keys));
        assert!(found.contains(&(HIT + 1, 40, 141)), "{found:?}");
        let without_links = matches(&parse(&input, TWO_LOOKS));
        assert!(without_links.contains(&(HIT, 12, 180)), "{without_links:?}");
    }

    /// Level 7 weighs matches twice as long as levels 5 and 6 do, and none longer.
    #[test]
    fn neutral_a_match_of_level_seven_is_weighed_up_to_its_own_length() {
        const ALONG_LONG_KEYS: LooksOn = LooksOn::AlongLongKeys {
            fruitless_looks: 2,
            compared_positions: 1,
        };
        let is_moved = |first_match_bytes| {
            let mut input = distinct(500, 17);
            let pattern = distinct(100, 18);
            input[HIT..HIT + 100].copy_from_slice(&pattern);
            input[FIRST_COPY..FIRST_COPY + first_match_bytes]
                .copy_from_slice(&pattern[..first_match_bytes]);
            input[LATER_COPY..LATER_COPY + 90].copy_from_slice(&pattern[1..91]);
            let found = matches(&parse(&input, ALONG_LONG_KEYS));
            found.iter().any(|(start, ..)| *start == HIT + 1)
        };
        assert!(is_moved(LONGEST_WEIGHED_BYTES));
        assert!(is_moved(LONGEST_WEIGHED_ALONG_LINKS_BYTES - 1));
        assert!(!is_moved(LONGEST_WEIGHED_ALONG_LINKS_BYTES));
    }

    /// At level 7 every second position of a match is kept for 64 bytes after the first four.
    #[test]
    fn derived_a_match_of_level_seven_leaves_more_positions() {
        let along_long_keys = LooksOn::AlongLongKeys {
            fruitless_looks: 1,
            compared_positions: 1,
        };
        let record = distinct(100, 77);
        let input = [&record[..], &distinct(300, 5), &record, &distinct(50, 6)].concat();
        let tables = SearchTables::default();
        let mut finder = TableFinder::with_tables(&input, parameters(along_long_keys), tables);
        let (mut offsets, mut parse) = (INITIAL_REPEAT_OFFSETS, BlockParse::default());
        finder.parse_block_into(0, input.len(), &mut offsets, &mut parse);
        assert_eq!(parse.sequences.len(), 1);
        let mut search = finder
            .block_search::<TwoTablesLinkedByLongKeys, USUAL_POSITION_BITS>(&input)
            .unwrap();
        for (after_start, is_kept) in [(66, true), (67, false), (68, false), (98, true)] {
            let position = 400 + after_start;
            let word = word_at(&input, position).unwrap();
            let is_there = search.long.swap(word, position) == Some(0);
            assert_eq!(is_there, is_kept, "{after_start}");
        }
    }

    /// Each position of a match among its first four and every second one of the next 28, then its
    /// last two, are found again from both tables: a slot that holds a position tells it at a
    /// distance of 0.
    #[test]
    fn derived_a_weighed_match_leaves_every_second_position_of_its_start() {
        let record = distinct(100, 77);
        let input = [&record[..], &distinct(300, 5), &record, &distinct(50, 6)].concat();
        let mut finder =
            TableFinder::with_tables(&input, parameters(ONE_LOOK), SearchTables::default());
        let (mut offsets, mut parse) = (INITIAL_REPEAT_OFFSETS, BlockParse::default());
        finder.parse_block_into(0, input.len(), &mut offsets, &mut parse);
        assert_eq!(parse.sequences.len(), 1);
        let mut search = finder
            .block_search::<TwoTablesWeighed, USUAL_POSITION_BITS>(&input)
            .unwrap();
        for after_start in 1..100 {
            let position = 400 + after_start;
            let is_in_its_start = after_start < 4 || (after_start < 32 && after_start % 2 == 0);
            let is_kept = is_in_its_start || after_start >= 98;
            let word = word_at(&input, position).unwrap();
            let long_distance = search.long.swap(word, position);
            let short_key = search.short_key(word);
            let short_distance = search.short.swap(short_key, position);
            assert_eq!(long_distance == Some(0), is_kept, "long, {after_start}");
            assert_eq!(short_distance == Some(0), is_kept, "short, {after_start}");
        }
    }
}

/// The searches that know the slots of a dictionary's tables, against the one for any number of them.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod counted_search_tests {
    use alloc::sync::Arc;

    use super::{
        ANY_SLOT_COUNT, DictionaryTables, HALF_OF_SLOTS_ALONE, LONGEST_KEY_ALONE_BYTES, LooksOn,
        SLOTS_ALONE, SLOTS_OF_TWO, SMALL_FRAMES_KEY_BYTES, SearchTables, ShortTable,
        ShortTableChoice, TableFinder, TableParameters,
    };
    use crate::match_finder::BlockParse;
    use crate::sequences::{INITIAL_REPEAT_OFFSETS, resolve_offset};
    use crate::sequences_encode::EncodedSequence;

    /// Words of a few letters, drawn from three hundred: matches of every length, near and far.
    fn words(length: usize, seed: usize) -> Vec<u8> {
        let mut text = Vec::new();
        let mut state = seed * 2 + 1;
        while text.len() < length {
            state = state
                .wrapping_mul(0x5851_F42D_4C95_7F2D)
                .wrapping_add(0x1405_7B7E);
            let word = (state >> 33) % 300;
            for letter in 0..2 + word % 7 {
                let place = (word * 31 + letter * 17) % 26;
                text.push(b'a' + u8::try_from(place).unwrap());
            }
            text.push(b' ');
        }
        text.truncate(length);
        text
    }

    /// The searches of levels 3, 1, 2, then of two negative levels: the slots their tables may have.
    fn searches(message_bytes: usize) -> [(TableParameters, usize); 5] {
        let parameters = |long_log, slot_count: usize, looks_on| {
            let key_bytes = match long_log {
                Some(_) => SMALL_FRAMES_KEY_BYTES,
                None => LONGEST_KEY_ALONE_BYTES,
            };
            let short_table = ShortTable {
                log: slot_count.ilog2(),
                key_bytes,
            };
            let parameters = TableParameters {
                window_bytes: message_bytes,
                long_log,
                short_table: ShortTableChoice::OfSmallFrame(short_table),
                looks_on,
            };
            (parameters, slot_count)
        };
        let apart = |left_out_positions| LooksOn::Nowhere { left_out_positions };
        [
            parameters(Some(13), SLOTS_OF_TWO, LooksOn::FromShortMatches),
            parameters(None, HALF_OF_SLOTS_ALONE, LooksOn::FromShortMatches),
            parameters(None, SLOTS_ALONE, LooksOn::FromShortMatches),
            parameters(None, HALF_OF_SLOTS_ALONE, apart(6)),
            parameters(None, SLOTS_ALONE, apart(1)),
        ]
    }

    fn finder(input: &[u8], content_bytes: usize, parameters: TableParameters) -> TableFinder<'_> {
        let ShortTableChoice::OfSmallFrame(short_table) = parameters.short_table else {
            unreachable!("the choice of every search here");
        };
        let content = &input[..content_bytes];
        let has_long_table = parameters.long_log.is_some();
        let dictionary = DictionaryTables::built_from(content, short_table, has_long_table);
        TableFinder::beside_dictionary(
            input,
            parameters,
            SearchTables::default(),
            Arc::new(dictionary),
            content_bytes,
        )
    }

    /// The sequences and the literals of the message.
    type Parsed = (Vec<EncodedSequence>, Vec<u8>);

    fn parsed(parse: &BlockParse) -> Parsed {
        let literals = parse.literals.get(0..parse.literals.len()).unwrap();
        (parse.sequences.clone(), literals.to_vec())
    }

    /// The message by the search chosen for the dictionary, then by that of any.
    fn both_ways(input: &[u8], content_bytes: usize, parameters: TableParameters) -> [Parsed; 2] {
        let mut offsets = [INITIAL_REPEAT_OFFSETS; 2];
        let mut chosen = BlockParse::default();
        finder(input, content_bytes, parameters).parse_attached_block(
            content_bytes,
            input.len(),
            &mut offsets[0],
            &mut chosen,
        );
        let mut of_any = BlockParse::default();
        finder(input, content_bytes, parameters).parse_uncounted_block(
            content_bytes,
            input.len(),
            &mut offsets[1],
            &mut of_any,
        );
        assert_eq!(offsets[0], offsets[1]);
        [parsed(&chosen), parsed(&of_any)]
    }

    #[test]
    fn passing_a_dictionary_of_the_usual_length_has_a_search_that_finds_as_much() {
        const CONTENT_BYTES: usize = 100_000;
        for message_bytes in [40, 300, 1_000, 5_000, 30_000] {
            let input = [words(CONTENT_BYTES, 1), words(message_bytes, 2)].concat();
            for (parameters, slot_count) in searches(message_bytes) {
                let search = finder(&input, CONTENT_BYTES, parameters);
                assert_eq!(search.attached_slot_count(), slot_count);
                let [chosen, of_any] = both_ways(&input, CONTENT_BYTES, parameters);
                assert!(message_bytes < 1_000 || chosen.0.len() > 20);
                assert_eq!(chosen, of_any, "{message_bytes} bytes, {parameters:?}");
            }
        }
    }

    /// Fewer slots than the usual: no search knows them, and that of any finds the matches.
    #[test]
    fn breaking_a_short_dictionary_has_the_search_of_any() {
        const CONTENT_BYTES: usize = 3_000;
        let input = [words(CONTENT_BYTES, 1), words(1_000, 2)].concat();
        for (parameters, slot_count) in searches(1_000) {
            let search = finder(&input, CONTENT_BYTES, parameters);
            assert_ne!(search.attached_slot_count(), slot_count);
            assert_ne!(search.attached_slot_count(), ANY_SLOT_COUNT);
            let [chosen, of_any] = both_ways(&input, CONTENT_BYTES, parameters);
            assert_eq!(chosen, of_any);
            assert!(chosen.0.len() > 20);
        }
    }

    /// What the decoder makes of the sequences, a byte at a time, with the dictionary before them.
    #[test]
    fn inverse_the_sequences_give_the_message_back() {
        const CONTENT_BYTES: usize = 70_000;
        let input = [words(CONTENT_BYTES, 5), words(4_000, 6)].concat();
        for (parameters, _) in searches(4_000) {
            let [(sequences, literals), _] = both_ways(&input, CONTENT_BYTES, parameters);
            let mut output = input[..CONTENT_BYTES].to_vec();
            let mut literals = literals.into_iter();
            let mut offsets = INITIAL_REPEAT_OFFSETS;
            for sequence in sequences {
                output.extend(literals.by_ref().take(sequence.literals_length as usize));
                let offset = resolve_offset(
                    sequence.offset_value,
                    sequence.literals_length,
                    &mut offsets,
                );
                let offset = offset.unwrap() as usize;
                for _ in 0..sequence.match_length {
                    output.push(output[output.len() - offset]);
                }
            }
            output.extend(literals);
            assert!(output == input);
        }
    }
}
