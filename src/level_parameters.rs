// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The parameters of each compression level, per size of input.
//!
//! The values are the C library's, as its program shows them: `zstd -<N> --ultra
//! --show-default-cparams` and `zstd --fast=<N> --show-default-cparams`, zstd 1.5.7, observed
//! on inputs of an unknown size (read from a pipe), of 262 145, 262 144, 131 072, 16 384 and 10
//! 000 bytes. Their meaning is the one the C library documents (`zstd@5a241e6 lib/zstd.h`,
//! `ZSTD_cParameter`, lines 505-560): a window of `2^window_log` bytes; a first table of
//! `2^hash_log` entries; a second structure of `2^chain_log` entries (a hash chain, or a binary
//! tree of two entries per position); `2^search_log` search attempts; the shortest match
//! searched; a target length (for the optimal strategies, the match length "good enough to stop
//! search"; for the fast strategy, the distance between match sampling); and the strategy.
//! Starting from the C library's own parameters keeps the comparison at equal work; this
//! encoder departs from a value only where a measurement shows a gain, noted where it is done.
//!
//! The adjustment of a row to a known input size is observed the same way: the window
//! shrinks to the smallest power of two holding the input (never below 2^10, the
//! reference's `ZSTD_WINDOWLOG_MIN`), the first table to at most twice the window, the
//! second structure to at most the window (twice for a binary tree, two entries per
//! position).

/// The smallest window, in bits (`zstd@5a241e6 lib/zstd.h`, `ZSTD_WINDOWLOG_ABSOLUTEMIN`).
const SMALLEST_WINDOW_LOG: u32 = 10;
/// Inputs up to these sizes use their own tables (observed: an input of 16 384 bytes
/// gets the small table, one of 16 385 bytes the next).
const SMALL_INPUT_BYTES: u64 = 16 * 1024;
const MEDIUM_INPUT_BYTES: u64 = 128 * 1024;
const LARGE_INPUT_BYTES: u64 = 256 * 1024;
/// The level 0 means the default level (`lib/zstd.h`, `ZSTD_CLEVEL_DEFAULT`).
pub(crate) const DEFAULT_LEVEL: i32 = 3;
/// Levels a table has a row for: 1 to 22.
const TABLE_LEVELS: usize = 22;

/// How a level finds and chooses its matches (`lib/zstd.h`, `ZSTD_strategy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum SearchStrategy {
    /// One hash table, no chain (`fast`).
    Fast,
    /// A long and a short hash table (`dfast`).
    DoubleFast,
    /// The first match found is taken (`greedy`).
    Greedy,
    /// A match is kept unless the next position offers a better one (`lazy`).
    Lazy,
    /// The same, two positions ahead (`lazy2`).
    LazyTwo,
    /// The cheapest parse by prices, over rows of recent positions: this encoder's own, the
    /// reference has no strategy of the kind.
    RowsOptimal,
    /// `lazy2` over a binary tree of the window's suffixes (`btlazy2`).
    BinaryTreeLazyTwo,
    /// The cheapest parse by prices, over a binary tree (`btopt`).
    BinaryTreeOptimal,
    /// The same with finer prices (`btultra`).
    BinaryTreeUltra,
    /// The same, its first block priced by a first pass over it (`btultra2`).
    BinaryTreeUltraTwo,
}

impl SearchStrategy {
    /// Whether the parse weighs every match of a block by its price, rather than take each as it
    /// comes.
    pub(crate) fn weighs_every_match(self) -> bool {
        match self {
            Fast | DoubleFast | Greedy | Lazy | LazyTwo | BinaryTreeLazyTwo => false,
            RowsOptimal | BinaryTreeOptimal | BinaryTreeUltra | BinaryTreeUltraTwo => true,
        }
    }
}

/// The parameters of a level for one input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LevelParameters {
    /// The window: matches reach `2^window_log` bytes back.
    pub(crate) window_log: u32,
    /// Entries of the second structure, as a power of two.
    pub(crate) chain_log: u32,
    /// Entries of the first table, as a power of two.
    pub(crate) hash_log: u32,
    /// Search attempts, as a power of two.
    pub(crate) search_log: u32,
    /// The shortest match searched.
    pub(crate) min_match: u32,
    /// The optimal strategies stop searching at a match this long; the fast strategy
    /// samples one position in this many plus one.
    pub(crate) target_length: u32,
    /// How matches are found and chosen.
    pub(crate) strategy: SearchStrategy,
}

impl LevelParameters {
    /// Whether the second structure is a binary tree (two entries per position).
    pub(crate) fn uses_binary_tree(self) -> bool {
        self.strategy >= BinaryTreeLazyTwo
    }
}

/// The input sizes that have their own table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InputSizeClass {
    /// Above 256 KiB, or unknown.
    Large,
    /// 128 KiB and one byte to 256 KiB.
    UpTo256KiB,
    /// 16 KiB and one byte to 128 KiB.
    UpTo128KiB,
    /// Up to 16 KiB.
    UpTo16KiB,
}

impl InputSizeClass {
    fn for_input_size(input_bytes: Option<u64>) -> InputSizeClass {
        let Some(bytes) = input_bytes else {
            return InputSizeClass::Large;
        };
        if bytes <= SMALL_INPUT_BYTES {
            return InputSizeClass::UpTo16KiB;
        }
        if bytes <= MEDIUM_INPUT_BYTES {
            return InputSizeClass::UpTo128KiB;
        }
        if bytes <= LARGE_INPUT_BYTES {
            return InputSizeClass::UpTo256KiB;
        }
        InputSizeClass::Large
    }

    fn table(self) -> &'static SizeClassTable {
        match self {
            InputSizeClass::Large => &LARGE_INPUTS,
            InputSizeClass::UpTo256KiB => &INPUTS_UP_TO_256_KIB,
            InputSizeClass::UpTo128KiB => &INPUTS_UP_TO_128_KIB,
            InputSizeClass::UpTo16KiB => &INPUTS_UP_TO_16_KIB,
        }
    }
}

impl InputSizeClass {
    fn own_levels(self) -> &'static [OwnLevels] {
        match self {
            InputSizeClass::Large => OWN_LARGE_INPUTS,
            InputSizeClass::UpTo256KiB => OWN_INPUTS_UP_TO_256_KIB,
            InputSizeClass::UpTo128KiB => OWN_INPUTS_UP_TO_128_KIB,
            InputSizeClass::UpTo16KiB => OWN_INPUTS_UP_TO_16_KIB,
        }
    }
}

/// One size class: the row of the negative levels (their target length is the level's
/// magnitude), then levels 1 to 22.
struct SizeClassTable {
    negative_levels: LevelParameters,
    levels: [LevelParameters; TABLE_LEVELS],
}

use SearchStrategy::{
    BinaryTreeLazyTwo, BinaryTreeOptimal, BinaryTreeUltra, BinaryTreeUltraTwo, DoubleFast, Fast,
    Greedy, Lazy, LazyTwo, RowsOptimal,
};

/// A row as the C library's program prints it: window, chain, hash and search logs,
/// shortest match, target length, strategy.
const fn row(
    logs: [u32; 4],
    min_match: u32,
    target_length: u32,
    strategy: SearchStrategy,
) -> LevelParameters {
    let [window_log, chain_log, hash_log, search_log] = logs;
    LevelParameters {
        window_log,
        chain_log,
        hash_log,
        search_log,
        min_match,
        target_length,
        strategy,
    }
}

/// Inputs above 256 KiB or of unknown size.
const LARGE_INPUTS: SizeClassTable = SizeClassTable {
    negative_levels: row([19, 12, 13, 1], 6, 0, Fast),
    levels: [
        row([19, 13, 14, 1], 7, 0, Fast),
        row([20, 15, 16, 1], 6, 0, Fast),
        row([21, 16, 17, 1], 5, 0, DoubleFast),
        row([21, 18, 18, 1], 5, 0, DoubleFast),
        row([21, 18, 19, 3], 5, 2, Greedy),
        row([21, 18, 19, 3], 5, 4, Lazy),
        row([21, 19, 20, 4], 5, 8, Lazy),
        row([21, 19, 20, 4], 5, 16, LazyTwo),
        row([22, 20, 21, 4], 5, 16, LazyTwo),
        row([22, 21, 22, 5], 5, 16, LazyTwo),
        row([22, 21, 22, 6], 5, 16, LazyTwo),
        row([22, 22, 23, 6], 5, 32, LazyTwo),
        row([22, 22, 22, 4], 5, 32, BinaryTreeLazyTwo),
        row([22, 22, 23, 5], 5, 32, BinaryTreeLazyTwo),
        row([22, 23, 23, 6], 5, 32, BinaryTreeLazyTwo),
        row([22, 22, 22, 5], 5, 48, BinaryTreeOptimal),
        row([23, 23, 22, 5], 4, 64, BinaryTreeOptimal),
        row([23, 23, 22, 6], 3, 64, BinaryTreeUltra),
        row([23, 24, 22, 7], 3, 256, BinaryTreeUltraTwo),
        row([25, 25, 23, 7], 3, 256, BinaryTreeUltraTwo),
        row([26, 26, 24, 7], 3, 512, BinaryTreeUltraTwo),
        row([27, 27, 25, 9], 3, 999, BinaryTreeUltraTwo),
    ],
};

/// Levels of a size class where this encoder departs from the C library's row, when the caller
/// sets none of their parameters: consecutive levels, from `first_level` on. At levels 5 to 7,
/// a `dfast` row searches two hash tables and weighs each match against the next positions',
/// until `2^search_log` positions in a row give nothing better; its target length is how many
/// earlier positions of one key a long match is compared with (`table_search`).
struct OwnLevels {
    first_level: i32,
    rows: &'static [LevelParameters],
}

impl OwnLevels {
    /// The row of `level`, if it is one of these.
    fn row_of(&self, level: i32) -> Option<&'static LevelParameters> {
        let index = usize::try_from(level.checked_sub(self.first_level)?).ok()?;
        self.rows.get(index)
    }
}

/// Levels 5 and 6: two hash tables, faster than rows and smaller than the C library's frames.
/// Level 7: the tables of level 6, and links between the positions of one long key. Its rows, the
/// reference's own, wrote frames 1.2 % smaller in a third more time, more than the C library takes.
/// Level 9: half the C library's rows, 4 MiB of them. Threads share the last cache, where rows twice
/// as large left each waiting for the others: 6 to 10 % faster with them, for 0.4 % larger frames.
/// Level 10: half the C library's too, 8 MiB: 7 % faster, for 0.4 % larger frames.
/// Level 11: as level 10, 10 % faster, for 0.5 % larger frames.
/// Level 12: half of its own, 16 MiB, 4 % faster, for 0.2 % larger frames.
/// Levels 13 to 15, where the C library searches a binary tree and parses lazily: prices over
/// rows. Levels 16 to 18: the C library's own rows, but for a longer match taken whole, and for
/// level 18 half the depth of its walks.
const OWN_LARGE_INPUTS: &[OwnLevels] = &[
    OwnLevels {
        first_level: 5,
        rows: &[
            row([21, 18, 18, 0], 5, 8, DoubleFast),
            row([21, 19, 19, 1], 5, 32, DoubleFast),
            row([21, 19, 19, 1], 5, 4, DoubleFast),
        ],
    },
    OwnLevels {
        first_level: 9,
        rows: &[
            row([22, 20, 20, 4], 5, 16, LazyTwo),
            row([22, 20, 21, 5], 5, 16, LazyTwo),
            row([22, 20, 21, 6], 5, 16, LazyTwo),
            row([22, 21, 22, 6], 5, 32, LazyTwo),
        ],
    },
    OwnLevels {
        first_level: 13,
        rows: &[
            row([22, 20, 22, 4], 5, 32, RowsOptimal),
            row([22, 20, 22, 5], 5, 32, RowsOptimal),
            row([22, 20, 22, 6], 5, 32, RowsOptimal),
            row([22, 22, 22, 5], 5, 64, BinaryTreeOptimal),
            row([23, 23, 22, 5], 4, 96, BinaryTreeOptimal),
            row([23, 23, 22, 5], 3, 128, BinaryTreeUltra),
        ],
    },
];

/// Prices over rows for the middle sizes, whose lazy trees start at level 11. A shortest match
/// of 3 adds the direct table of short matches to rows of 5 bytes. Levels 16 to 18 search the
/// tree and price a block once: these inputs are one block or two, and a second pass over the
/// first costs a third more for 0.17 %. Level 6 follows links up to 128 KiB
/// (`table_search`): in pieces of 64 KB, two tables alone wrote 0.2 % more than the C library, and
/// write 0.8 % less with them and with the blocks cut into parts.
const OWN_INPUTS_UP_TO_256_KIB: &[OwnLevels] = &[
    OwnLevels {
        first_level: 5,
        rows: &[
            row([18, 18, 18, 0], 4, 1, DoubleFast),
            row([18, 18, 19, 1], 4, 32, DoubleFast),
            row([18, 18, 19, 1], 4, 4, DoubleFast),
        ],
    },
    OwnLevels {
        first_level: 11,
        rows: &[
            row([18, 17, 19, 4], 5, 24, RowsOptimal),
            row([18, 17, 19, 4], 3, 16, RowsOptimal),
            row([18, 17, 19, 4], 3, 24, RowsOptimal),
            row([18, 17, 19, 5], 3, 48, RowsOptimal),
            row([18, 17, 19, 6], 3, 64, RowsOptimal),
            row([18, 19, 19, 5], 3, 256, BinaryTreeOptimal),
            row([18, 19, 19, 6], 3, 256, BinaryTreeOptimal),
        ],
    },
];
const OWN_INPUTS_UP_TO_128_KIB: &[OwnLevels] = &[
    OwnLevels {
        first_level: 5,
        rows: &[
            row([17, 17, 18, 0], 4, 1, DoubleFast),
            row([17, 17, 18, 1], 4, 8, DoubleFast),
            row([17, 17, 18, 1], 4, 4, DoubleFast),
        ],
    },
    OwnLevels {
        first_level: 11,
        rows: &[
            row([17, 16, 18, 4], 5, 24, RowsOptimal),
            row([17, 16, 18, 4], 3, 16, RowsOptimal),
            row([17, 16, 18, 4], 3, 24, RowsOptimal),
            row([17, 16, 18, 5], 3, 48, RowsOptimal),
            row([17, 16, 18, 6], 3, 64, RowsOptimal),
            row([17, 18, 17, 4], 3, 128, BinaryTreeOptimal),
            row([17, 18, 17, 5], 3, 256, BinaryTreeOptimal),
            row([17, 18, 17, 6], 3, 512, BinaryTreeOptimal),
        ],
    },
];
/// A few thousand positions: the tree is cheap to walk there, and finds more from level 13 on. Two
/// tables take half the time of the rows at levels 5 and 6, for frames of 16 KB about 1 % larger.
/// Level 7 keeps the C library's rows, with a quarter of its attempts and twice its table: a fifth
/// less time, for frames 0.06 % larger, under the C library's still.
/// Levels 9 and 10 search rows, where the C library walks a tree: a third of the time, for frames
/// 0.1 to 0.2 % larger.
const OWN_INPUTS_UP_TO_16_KIB: &[OwnLevels] = &[
    OwnLevels {
        first_level: 5,
        rows: &[
            row([14, 14, 15, 0], 4, 8, DoubleFast),
            row([14, 14, 15, 1], 4, 8, DoubleFast),
            row([14, 14, 15, 4], 4, 8, LazyTwo),
        ],
    },
    OwnLevels {
        first_level: 9,
        rows: &[
            row([14, 14, 15, 6], 4, 16, LazyTwo),
            row([14, 14, 15, 8], 4, 32, LazyTwo),
        ],
    },
    OwnLevels {
        first_level: 11,
        rows: &[
            row([14, 14, 15, 4], 3, 20, RowsOptimal),
            row([14, 14, 15, 5], 3, 48, RowsOptimal),
            row([14, 15, 15, 4], 3, 64, BinaryTreeOptimal),
            row([14, 15, 15, 5], 3, 48, BinaryTreeUltraTwo),
            row([14, 15, 15, 5], 3, 64, BinaryTreeUltraTwo),
        ],
    },
];

/// Inputs of 128 KiB and one byte to 256 KiB.
const INPUTS_UP_TO_256_KIB: SizeClassTable = SizeClassTable {
    negative_levels: row([18, 12, 13, 1], 5, 0, Fast),
    levels: [
        row([18, 13, 14, 1], 6, 0, Fast),
        row([18, 14, 14, 1], 5, 0, DoubleFast),
        row([18, 16, 16, 1], 4, 0, DoubleFast),
        row([18, 16, 17, 3], 5, 2, Greedy),
        row([18, 17, 18, 5], 5, 2, Greedy),
        row([18, 18, 19, 3], 5, 4, Lazy),
        row([18, 18, 19, 4], 4, 4, Lazy),
        row([18, 18, 19, 4], 4, 8, LazyTwo),
        row([18, 18, 19, 5], 4, 8, LazyTwo),
        row([18, 18, 19, 6], 4, 8, LazyTwo),
        row([18, 18, 19, 5], 4, 12, BinaryTreeLazyTwo),
        row([18, 19, 19, 7], 4, 12, BinaryTreeLazyTwo),
        row([18, 18, 19, 4], 4, 16, BinaryTreeOptimal),
        row([18, 18, 19, 4], 3, 32, BinaryTreeOptimal),
        row([18, 18, 19, 6], 3, 128, BinaryTreeOptimal),
        row([18, 19, 19, 6], 3, 128, BinaryTreeUltra),
        row([18, 19, 19, 8], 3, 256, BinaryTreeUltra),
        row([18, 19, 19, 6], 3, 128, BinaryTreeUltraTwo),
        row([18, 19, 19, 8], 3, 256, BinaryTreeUltraTwo),
        row([18, 19, 19, 10], 3, 512, BinaryTreeUltraTwo),
        row([18, 19, 19, 12], 3, 512, BinaryTreeUltraTwo),
        row([18, 19, 19, 13], 3, 999, BinaryTreeUltraTwo),
    ],
};

/// Inputs of 16 KiB and one byte to 128 KiB.
const INPUTS_UP_TO_128_KIB: SizeClassTable = SizeClassTable {
    negative_levels: row([17, 12, 12, 1], 5, 0, Fast),
    levels: [
        row([17, 12, 13, 1], 6, 0, Fast),
        row([17, 13, 15, 1], 5, 0, Fast),
        row([17, 15, 16, 2], 5, 0, DoubleFast),
        row([17, 17, 17, 2], 4, 0, DoubleFast),
        row([17, 16, 17, 3], 4, 2, Greedy),
        row([17, 16, 17, 3], 4, 4, Lazy),
        row([17, 16, 17, 3], 4, 8, LazyTwo),
        row([17, 16, 17, 4], 4, 8, LazyTwo),
        row([17, 16, 17, 5], 4, 8, LazyTwo),
        row([17, 16, 17, 6], 4, 8, LazyTwo),
        row([17, 17, 17, 5], 4, 8, BinaryTreeLazyTwo),
        row([17, 18, 17, 7], 4, 12, BinaryTreeLazyTwo),
        row([17, 18, 17, 3], 4, 12, BinaryTreeOptimal),
        row([17, 18, 17, 4], 3, 32, BinaryTreeOptimal),
        row([17, 18, 17, 6], 3, 256, BinaryTreeOptimal),
        row([17, 18, 17, 6], 3, 128, BinaryTreeUltra),
        row([17, 18, 17, 8], 3, 256, BinaryTreeUltra),
        row([17, 18, 17, 10], 3, 512, BinaryTreeUltra),
        row([17, 18, 17, 5], 3, 256, BinaryTreeUltraTwo),
        row([17, 18, 17, 7], 3, 512, BinaryTreeUltraTwo),
        row([17, 18, 17, 9], 3, 512, BinaryTreeUltraTwo),
        row([17, 18, 17, 11], 3, 999, BinaryTreeUltraTwo),
    ],
};

/// Inputs up to 16 KiB.
const INPUTS_UP_TO_16_KIB: SizeClassTable = SizeClassTable {
    negative_levels: row([14, 12, 13, 1], 5, 0, Fast),
    levels: [
        row([14, 14, 15, 1], 5, 0, Fast),
        row([14, 14, 15, 1], 4, 0, Fast),
        row([14, 14, 15, 2], 4, 0, DoubleFast),
        row([14, 14, 14, 4], 4, 2, Greedy),
        row([14, 14, 14, 3], 4, 4, Lazy),
        row([14, 14, 14, 4], 4, 8, LazyTwo),
        row([14, 14, 14, 6], 4, 8, LazyTwo),
        row([14, 14, 14, 8], 4, 8, LazyTwo),
        row([14, 15, 14, 5], 4, 8, BinaryTreeLazyTwo),
        row([14, 15, 14, 9], 4, 8, BinaryTreeLazyTwo),
        row([14, 15, 14, 3], 4, 12, BinaryTreeOptimal),
        row([14, 15, 14, 4], 3, 24, BinaryTreeOptimal),
        row([14, 15, 14, 5], 3, 32, BinaryTreeUltra),
        row([14, 15, 15, 6], 3, 64, BinaryTreeUltra),
        row([14, 15, 15, 7], 3, 256, BinaryTreeUltra),
        row([14, 15, 15, 5], 3, 48, BinaryTreeUltraTwo),
        row([14, 15, 15, 6], 3, 128, BinaryTreeUltraTwo),
        row([14, 15, 15, 7], 3, 256, BinaryTreeUltraTwo),
        row([14, 15, 15, 8], 3, 256, BinaryTreeUltraTwo),
        row([14, 15, 15, 8], 3, 512, BinaryTreeUltraTwo),
        row([14, 15, 15, 9], 3, 512, BinaryTreeUltraTwo),
        row([14, 15, 15, 10], 3, 999, BinaryTreeUltraTwo),
    ],
};

/// The parameters of `level` (0 is the default level, a negative level is a fast level
/// sampling one position in `1 - level`) for an input of `input_bytes`, or of unknown
/// size. A level above 22, which `CompressionLevel` never holds, gets level 22's.
pub(crate) fn level_parameters(level: i32, input_bytes: Option<u64>) -> LevelParameters {
    let table = InputSizeClass::for_input_size(input_bytes).table();
    let table_row = table_row(table, level);
    adjusted_to_input(table_row, input_bytes)
}

/// The parameters this encoder takes at `level` when the caller sets none: its own where
/// they were measured faster and smaller, else the C library's ([`level_parameters`]).
pub(crate) fn preferred_parameters(level: i32, input_bytes: Option<u64>) -> LevelParameters {
    let own_levels = InputSizeClass::for_input_size(input_bytes).own_levels();
    let own = own_levels.iter().find_map(|levels| levels.row_of(level));
    match own {
        Some(own) => adjusted_to_input(*own, input_bytes),
        None => level_parameters(level, input_bytes),
    }
}

/// The shortest match of a message after a dictionary at the levels that parse lazily. Where a whole
/// dictionary is there to find them, matches of 5 bytes and more make frames 1 to 3 % smaller than those
/// of 4 do, in 5 to 10 % less time.
const MESSAGE_MIN_MATCH: u32 = 5;
/// That of a message after a small dictionary, which has fewer long ones to give.
const MESSAGE_MIN_MATCH_AFTER_A_SMALL_DICTIONARY: u32 = 4;
/// The last level that parses rows lazily for inputs of every size.
const LAST_LEVEL_OF_LAZY_ROWS: i32 = 10;
/// Up to this size, copying the tree of a dictionary takes longer than all a message needs.
const LONGEST_MESSAGE_WITHOUT_A_TREE_BYTES: usize = 768;
/// Up to this size, copying the tree is still most of the work: a deeper search of it, or more rows,
/// takes 10 to 20 % longer for messages 0.3 to 0.5 % smaller.
const LONGEST_SHORT_MESSAGE_BYTES: usize = 1_536;
/// The level whose tree serves the short messages of those above.
const LEVEL_OF_THE_SHORT_MESSAGE_TREE: i32 = 16;
/// The level whose tree serves the longer messages of level 18 and above: their own is searched deeper,
/// for messages 0.1 % smaller at most.
const LEVEL_OF_THE_DEEPEST_MESSAGE_TREE: i32 = 19;
/// The level whose tree serves the messages after a small dictionary, for the same reason.
const LEVEL_OF_THE_TREE_OF_SMALL_DICTIONARIES: i32 = 17;

/// The parameters of `level`, 6 to 22, for a message of `message_bytes` after a dictionary, of
/// `input_bytes` together; none at the other levels, which have those of any input. Rows are put back
/// after each message where other tables are copied, and a dictionary's own tables tell the first prices.
pub(crate) fn message_parameters(
    level: i32,
    input_bytes: u64,
    message_bytes: usize,
) -> Option<LevelParameters> {
    let is_very_short = message_bytes <= LONGEST_MESSAGE_WITHOUT_A_TREE_BYTES;
    if input_bytes <= SMALL_INPUT_BYTES {
        return parameters_after_a_small_dictionary(level, input_bytes, is_very_short);
    }
    let is_short = message_bytes <= LONGEST_SHORT_MESSAGE_BYTES;
    let priced_rows =
        |search_log, target_length| priced_message_row(search_log, target_length, input_bytes);
    let level_of_the_tree = match level {
        _ if is_short => LEVEL_OF_THE_SHORT_MESSAGE_TREE,
        18..=22 => LEVEL_OF_THE_DEEPEST_MESSAGE_TREE,
        _ => level,
    };
    match level {
        6..=13 => Some(LevelParameters {
            min_match: MESSAGE_MIN_MATCH,
            ..lazy_message_row(level, input_bytes)
        }),
        14 if is_very_short => Some(priced_rows(4, 32)),
        14 => Some(priced_rows(5, 32)),
        15 if is_short => Some(priced_rows(4, 80)),
        15 => Some(priced_rows(5, 80)),
        16..=22 if is_very_short => Some(priced_rows(6, 80)),
        16..=22 => Some(preferred_parameters(level_of_the_tree, Some(input_bytes))),
        _ => None,
    }
}

/// As [`message_parameters`], where the dictionary and the message are 16 KiB at most: the C library
/// searches far deeper there, and takes twice the time of the same levels after a larger dictionary.
/// Its level 16 is faster than its levels 14 and 15, and so is this one.
fn parameters_after_a_small_dictionary(
    level: i32,
    input_bytes: u64,
    is_very_short: bool,
) -> Option<LevelParameters> {
    let priced_rows =
        |search_log, target_length| priced_message_row(search_log, target_length, input_bytes);
    match level {
        6..=11 => Some(LevelParameters {
            min_match: MESSAGE_MIN_MATCH_AFTER_A_SMALL_DICTIONARY,
            ..lazy_message_row(level, input_bytes)
        }),
        12 => Some(priced_rows(4, 24)),
        13 | 16 => Some(priced_rows(5, 64)),
        14 => Some(priced_rows(5, 80)),
        15 | 17..=22 if is_very_short => Some(priced_rows(6, 80)),
        15 | 17..=22 => Some(preferred_parameters(
            LEVEL_OF_THE_TREE_OF_SMALL_DICTIONARIES,
            Some(input_bytes),
        )),
        _ => None,
    }
}

/// Rows searched by prices, `2^search_log` places a position, a match of `target_length` taken whole.
fn priced_message_row(search_log: u32, target_length: u32, input_bytes: u64) -> LevelParameters {
    let row = row([17, 16, 18, search_log], 3, target_length, RowsOptimal);
    adjusted_to_input(row, Some(input_bytes))
}

/// The level's own rows, or the C library's at the levels that have two tables; those of level 10 above.
fn lazy_message_row(level: i32, input_bytes: u64) -> LevelParameters {
    let level = level.min(LAST_LEVEL_OF_LAZY_ROWS);
    let preferred = preferred_parameters(level, Some(input_bytes));
    if preferred.strategy == DoubleFast {
        return level_parameters(level, Some(input_bytes));
    }
    preferred
}

/// The table's row of `level`, before any adjustment to the input's size.
fn table_row(table: &SizeClassTable, level: i32) -> LevelParameters {
    if level < 0 {
        return LevelParameters {
            target_length: level.unsigned_abs(),
            ..table.negative_levels
        };
    }
    let level = if level == 0 { DEFAULT_LEVEL } else { level };
    let level_index = usize::try_from(level)
        .unwrap_or(usize::MAX)
        .saturating_sub(1);
    let [.., strongest] = table.levels;
    table.levels.get(level_index).copied().unwrap_or(strongest)
}

/// The row shrunk to an input of known size: no window larger than the input, and tables
/// no larger than the window needs.
fn adjusted_to_input(parameters: LevelParameters, input_bytes: Option<u64>) -> LevelParameters {
    let Some(bytes) = input_bytes else {
        return parameters;
    };
    let input_log = bytes
        .max(1)
        .checked_next_power_of_two()
        .map_or(u64::BITS, u64::ilog2);
    let window_log = parameters
        .window_log
        .min(input_log.max(SMALLEST_WINDOW_LOG));
    let chain_slack_log = u32::from(parameters.uses_binary_tree());
    LevelParameters {
        window_log,
        hash_log: parameters.hash_log.min(window_log + 1),
        chain_log: parameters.chain_log.min(window_log + chain_slack_log),
        ..parameters
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod tests {
    use super::{
        DEFAULT_LEVEL, LONGEST_MESSAGE_WITHOUT_A_TREE_BYTES, LONGEST_SHORT_MESSAGE_BYTES,
        LevelParameters, SMALL_INPUT_BYTES, SMALLEST_WINDOW_LOG, SearchStrategy, TABLE_LEVELS,
        level_parameters, message_parameters, preferred_parameters,
    };

    /// The C library's output for these inputs (module documentation), as printed:
    /// window, chain, hash, search, shortest match, target, strategy.
    fn printed(parameters: LevelParameters) -> (u32, u32, u32, u32, u32, u32, SearchStrategy) {
        (
            parameters.window_log,
            parameters.chain_log,
            parameters.hash_log,
            parameters.search_log,
            parameters.min_match,
            parameters.target_length,
            parameters.strategy,
        )
    }

    #[test]
    fn passing_levels_nine_and_nineteen_on_a_large_input_are_the_references() {
        let large = Some(51_220_480);
        assert_eq!(
            printed(level_parameters(9, large)),
            (22, 20, 21, 4, 5, 16, SearchStrategy::LazyTwo)
        );
        assert_eq!(
            printed(level_parameters(19, large)),
            (23, 24, 22, 7, 3, 256, SearchStrategy::BinaryTreeUltraTwo)
        );
    }

    /// A level above 22 never reaches the table (`CompressionLevel` refuses it); if one
    /// did, it would get level 22's parameters, not an index past the table.
    #[test]
    fn breaking_a_level_above_twenty_two_is_held_to_level_twenty_two() {
        assert_eq!(level_parameters(23, None), level_parameters(22, None));
        assert_eq!(
            level_parameters(i32::MAX, Some(1_000)),
            level_parameters(22, Some(1_000))
        );
    }

    /// Level 0 is the default level, whatever the size; an unknown size is a large one.
    #[test]
    fn neutral_level_zero_is_level_three_and_an_unknown_size_a_large_one() {
        for input_bytes in [None, Some(1), Some(10_000), Some(200_000), Some(1 << 30)] {
            assert_eq!(
                level_parameters(0, input_bytes),
                level_parameters(DEFAULT_LEVEL, input_bytes)
            );
        }
        for level in 1..=22 {
            assert_eq!(
                level_parameters(level, None),
                level_parameters(level, Some(1 << 40)),
                "level {level}"
            );
        }
    }

    /// The adjustments observed on inputs of 262 145 bytes (window 2^19) and 1 000 000
    /// bytes (window 2^20): the C library's printed parameters for the same levels.
    #[test]
    fn inverse_a_known_size_shrinks_the_window_and_tables_as_observed() {
        let just_above_256_kib = Some(262_145);
        assert_eq!(
            printed(level_parameters(9, just_above_256_kib)),
            (19, 19, 20, 4, 5, 16, SearchStrategy::LazyTwo)
        );
        assert_eq!(
            printed(level_parameters(13, just_above_256_kib)),
            (19, 20, 20, 4, 5, 32, SearchStrategy::BinaryTreeLazyTwo)
        );
        let one_megabyte = Some(1_000_000);
        assert_eq!(
            printed(level_parameters(12, one_megabyte)),
            (20, 20, 21, 6, 5, 32, SearchStrategy::LazyTwo)
        );
        assert_eq!(
            printed(level_parameters(-5, Some(16_384))),
            (14, 12, 13, 1, 5, 5, SearchStrategy::Fast)
        );
    }

    /// Level 9 has half the C library's 2^21 positions on large inputs; all the rest is its own.
    #[test]
    fn passing_level_nine_has_half_the_rows_on_large_inputs() {
        let expected = (22, 20, 20, 4, 5, 16, SearchStrategy::LazyTwo);
        assert_eq!(printed(preferred_parameters(9, None)), expected);
    }

    /// Level 10 too has half the C library's 2^22, and as many attempts.
    #[test]
    fn passing_level_ten_has_half_the_rows_on_large_inputs() {
        let expected = (22, 20, 21, 5, 5, 16, SearchStrategy::LazyTwo);
        assert_eq!(printed(preferred_parameters(10, None)), expected);
    }

    #[test]
    fn passing_level_eleven_has_half_the_rows_on_large_inputs() {
        let expected = (22, 20, 21, 6, 5, 16, SearchStrategy::LazyTwo);
        assert_eq!(printed(preferred_parameters(11, None)), expected);
    }

    #[test]
    fn passing_level_twelve_has_half_the_rows_on_large_inputs() {
        let expected = (22, 21, 22, 6, 5, 32, SearchStrategy::LazyTwo);
        assert_eq!(printed(preferred_parameters(12, None)), expected);
    }

    /// On small inputs, levels 9 and 10 search rows where the C library walks a tree.
    #[test]
    fn passing_levels_nine_and_ten_search_rows_on_small_inputs() {
        for input_bytes in [1, 4_000, 16_384] {
            for (level, searched) in [(9, (6, 4, 16)), (10, (8, 4, 32))] {
                let own = preferred_parameters(level, Some(input_bytes));
                assert_eq!(own.strategy, SearchStrategy::LazyTwo);
                let found = (own.search_log, own.min_match, own.target_length);
                assert_eq!(found, searched, "level {level}, {input_bytes} bytes");
                let theirs = level_parameters(level, Some(input_bytes));
                assert_eq!(theirs.strategy, SearchStrategy::BinaryTreeLazyTwo);
            }
        }
    }

    /// Level 7 searches the two tables of level 6, and on the smallest inputs a quarter as many
    /// positions as the C library, over its rows.
    #[test]
    fn passing_level_seven_has_two_tables_but_on_the_smallest_inputs() {
        let two_tables = SearchStrategy::DoubleFast;
        for (input_bytes, expected) in [
            (None, (21, 19, 19, 1, 5, 4, two_tables)),
            (Some(262_144), (18, 18, 19, 1, 4, 4, two_tables)),
            (Some(131_072), (17, 17, 18, 1, 4, 4, two_tables)),
            (Some(16_384), (14, 14, 15, 4, 4, 8, SearchStrategy::LazyTwo)),
        ] {
            let own = preferred_parameters(7, input_bytes);
            assert_eq!(printed(own), expected, "{input_bytes:?} bytes");
        }
    }

    /// Our own parameters are for levels 5 to 7 at every size, 9 to 12 on inputs with their whole
    /// window, 9 and 10 on the smallest,
    /// 13 to 18 on large inputs, 11 to 17 or 18 on the middle ones, 11 to 15 on the small ones:
    /// everywhere else, the preferred parameters are the C library's.
    #[test]
    fn neutral_the_preferred_parameters_are_the_references_outside_our_levels() {
        let sizes = [Some(1_000), Some(20_000), Some(200_000), Some(262_144)];
        for input_bytes in sizes.into_iter().chain([Some(262_145), None]) {
            // Level 7 has rows of its own on the smallest inputs, and two tables above.
            let two_table_levels: &[i32] = match input_bytes {
                Some(..=16_384) => &[5, 6],
                Some(_) | None => &[5, 6, 7],
            };
            let price_levels = match input_bytes {
                Some(..=16_384) => 11..=15,
                Some(..=131_072) => 11..=18,
                Some(..=262_144) => 11..=17,
                Some(_) | None => 13..=18,
            };
            // An input just past 256 KiB has the tables of its window, as many rows as ours.
            let row_levels: &[i32] = match input_bytes {
                Some(..=16_384) => &[7, 9, 10],
                Some(_) => &[],
                None => &[9, 10, 11, 12],
            };
            let is_ours = |level: &i32| {
                two_table_levels.contains(level)
                    || price_levels.contains(level)
                    || row_levels.contains(level)
            };
            for level in (-7..=22).filter(|level| !is_ours(level)) {
                assert_eq!(
                    preferred_parameters(level, input_bytes),
                    level_parameters(level, input_bytes),
                    "level {level} for {input_bytes:?} bytes"
                );
            }
            for level in (-7..=22).filter(is_ours) {
                let own = preferred_parameters(level, input_bytes);
                let window = level_parameters(level, input_bytes).window_log;
                assert_ne!(own, level_parameters(level, input_bytes), "level {level}");
                assert_eq!(own.window_log, window, "level {level}");
                let is_expected = if own.strategy == SearchStrategy::DoubleFast {
                    two_table_levels.contains(&level)
                } else if own.strategy == SearchStrategy::LazyTwo {
                    row_levels.contains(&level)
                } else {
                    own.strategy >= SearchStrategy::RowsOptimal
                };
                assert!(is_expected, "level {level} for {input_bytes:?} bytes");
                assert!(own.hash_log <= window + 1 && own.chain_log <= window + 1);
            }
        }
    }

    /// Whatever the level and the size: tables never larger than the window needs, a
    /// window never below the smallest, and the strength of the strategy never lower at a
    /// higher level of the large table.
    #[test]
    fn derived_every_row_respects_the_window_and_strategies_grow_with_the_level() {
        let sizes = [Some(0), Some(1), Some(16_384), Some(16_385), Some(131_072)];
        let more_sizes = [Some(262_144), Some(262_145), Some(9_999_999), None];
        for input_bytes in sizes.into_iter().chain(more_sizes) {
            for level in -7..=22 {
                let parameters = level_parameters(level, input_bytes);
                let slack = u32::from(parameters.uses_binary_tree());
                assert!(parameters.window_log >= SMALLEST_WINDOW_LOG);
                assert!(parameters.hash_log <= parameters.window_log + 1);
                assert!(parameters.chain_log <= parameters.window_log + slack);
            }
        }
        let mut previous = SearchStrategy::Fast;
        for level in 1..=i32::try_from(TABLE_LEVELS).unwrap() {
            let strategy = level_parameters(level, None).strategy;
            assert!(strategy >= previous, "level {level}");
            previous = strategy;
        }
    }

    /// A dictionary of a usual size with a message.
    const INPUT_BYTES: u64 = 113_000;

    #[test]
    fn passing_a_very_short_message_copies_no_tree() {
        for level in 6..=22 {
            let parameters = message_parameters(level, INPUT_BYTES, 300).unwrap();
            assert!(!parameters.uses_binary_tree(), "level {level}");
            let is_priced = parameters.strategy == SearchStrategy::RowsOptimal;
            assert_eq!(is_priced, level >= 14, "level {level}");
        }
    }

    /// One byte more than the longest without a tree: every level from 16 on has the tree of level 16.
    /// One byte more than the longest short one: levels 16 and 17 have their own
    /// again, and those above that of level 19.
    #[test]
    fn breaking_a_longer_message_has_a_tree_from_level_sixteen_on() {
        let longest = LONGEST_MESSAGE_WITHOUT_A_TREE_BYTES;
        let tree_of = |level: i32| Some(preferred_parameters(level, Some(INPUT_BYTES)));
        assert!(tree_of(16).unwrap().uses_binary_tree());
        for level in 16..=22 {
            let parameters_at = |bytes: usize| message_parameters(level, INPUT_BYTES, bytes);
            assert!(!parameters_at(longest).unwrap().uses_binary_tree());
            assert_eq!(parameters_at(longest + 1), tree_of(16), "level {level}");
            assert_eq!(parameters_at(LONGEST_SHORT_MESSAGE_BYTES), tree_of(16));
            let of_a_longer_one = parameters_at(LONGEST_SHORT_MESSAGE_BYTES + 1);
            let expected = if level >= 18 {
                tree_of(19)
            } else {
                tree_of(level)
            };
            assert_eq!(of_a_longer_one, expected, "level {level}");
        }
        for level in 6..=15 {
            let parameters = message_parameters(level, INPUT_BYTES, longest + 1).unwrap();
            assert!(!parameters.uses_binary_tree(), "level {level}");
        }
    }

    #[test]
    fn neutral_the_levels_that_search_tables_have_no_parameters_of_messages() {
        for level in -7..6 {
            assert_eq!(
                message_parameters(level, INPUT_BYTES, 300),
                None,
                "level {level}"
            );
        }
    }

    /// The lazy levels search 5 bytes and more, in the rows they have for 4 or in the C library's.
    #[test]
    fn inverse_a_message_differs_from_any_input_by_its_shortest_match() {
        for level in 8..=10 {
            let of_any_input = LevelParameters {
                min_match: 5,
                ..preferred_parameters(level, Some(INPUT_BYTES))
            };
            let parameters = message_parameters(level, INPUT_BYTES, 300);
            assert_eq!(parameters, Some(of_any_input), "level {level}");
        }
        let six = message_parameters(6, INPUT_BYTES, 300).unwrap();
        assert_eq!(six.strategy, SearchStrategy::Lazy);
        let ten = message_parameters(10, INPUT_BYTES, 300);
        for level in 11..=13 {
            assert_eq!(
                message_parameters(level, INPUT_BYTES, 300),
                ten,
                "level {level}"
            );
        }
    }

    /// To the byte: one more, and the dictionary is no small one.
    #[test]
    fn breaking_a_small_dictionary_is_searched_for_shorter_matches_and_deeper() {
        let small =
            |level: i32, bytes: usize| message_parameters(level, SMALL_INPUT_BYTES, bytes).unwrap();
        let larger = |level: i32, bytes: usize| {
            message_parameters(level, SMALL_INPUT_BYTES + 1, bytes).unwrap()
        };
        for level in 6..=11 {
            assert_eq!(small(level, 300).min_match, 4, "level {level}");
            assert_eq!(larger(level, 300).min_match, 5, "level {level}");
        }
        for level in [12, 13] {
            assert_eq!(small(level, 300).strategy, SearchStrategy::RowsOptimal);
            assert!(larger(level, 300).strategy < SearchStrategy::RowsOptimal);
        }
        let seventeen = preferred_parameters(17, Some(SMALL_INPUT_BYTES));
        for level in [15, 17, 18, 19, 20, 21, 22] {
            let longest = LONGEST_MESSAGE_WITHOUT_A_TREE_BYTES;
            assert!(!small(level, longest).uses_binary_tree(), "level {level}");
            assert_eq!(small(level, longest + 1), seventeen, "level {level}");
        }
        assert_eq!(small(16, 5_000), small(13, 5_000));
    }

    /// The tables of a small dictionary are small, whatever the row says.
    #[test]
    fn derived_the_rows_of_a_message_fit_its_dictionary() {
        for level in 14..=22 {
            let small = message_parameters(level, 5_000, 300).unwrap();
            let usual = message_parameters(level, INPUT_BYTES, 300).unwrap();
            assert!(small.hash_log < usual.hash_log, "level {level}");
            assert_eq!(small.window_log, 13, "level {level}");
        }
    }
}
