// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The match finding and parsing of the levels above the fast ones: from `greedy` to
//! `btultra2` (levels 7 to 22, `level_parameters`). The level's strategy
//! picks a search structure (rows of recent positions, or a binary tree of suffixes) and a parse
//! (lazy, or optimal by prices), as the C library's strategies pair them (`zstd@5a241e6
//! lib/zstd.h`, `ZSTD_strategy`: `greedy`, `lazy` and `lazy2` search rows of
//! recent positions, the `bt` strategies a binary tree; `btopt` and above parse by prices).
//! Some levels are this encoder's own: prices over rows (`level_parameters`).

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::binary_tree::{BinaryTree, BinaryTreeParameters, BinaryTreeTables};
use crate::block_partition::ChunkSize;
use crate::lazy_parser::{LazyParameters, LazyParse};
use crate::level_parameters::{LevelParameters, SearchStrategy};
use crate::long_distance::FarMatch;
use crate::match_finder::{
    BYTES_PER_WORD, BlockParse, FoundMatch, LongestMatchSearch, MatchCollector, PassedRun,
    SlideError,
};
use crate::optimal_parser::{
    CandidateStore, MOST_PRICED_LENGTHS, OptimalSearch, PathWorkspace, Prices, SegmentStart,
    Statistics, is_made_of_runs,
};
use crate::row_match_finder::{
    INSERTED_AT_EACH_END, RowParameters, RowSearch, RowTables, Rows, with_width,
};
use crate::row_parser::{RowParse, RowParseParameters};
use crate::sequences::SMALLEST_MATCH_LENGTH;
use crate::shared::{Arc, Weak};
use crate::short_matches::{RowsAndShortMatches, ShortMatchTable};

/// The strategies above `fast` search 4 bytes at least (`lib/zstd.h`, `ZSTD_c_minMatch`:
/// "for all strategies < btopt, effective minimum is 4").
const SMALLEST_LAZY_MIN_MATCH: u32 = 4;
/// A lazy parse takes a match this long at once, and its search stops there: this
/// encoder's own value (the C library documents no effect of the target length on its
/// lazy strategies).
const LAZY_SUFFICIENT_LENGTH_BYTES: usize = 256;
/// The shortest repeat match of the lazy strategies: 4 keeps fewer, longer sequences,
/// which decode faster (this encoder's own value).
const LAZY_MIN_REPEAT_MATCH_BYTES: usize = 4;
/// After `2^8` literals without a match, a lazy parse steps one position more per search,
/// as the fast levels do (`encode.rs`, `FAST_SKIP_STRENGTH`): runs that long are mostly
/// near-random bytes (the hashes, keys and signatures of Bitcoin blocks).
const LAZY_SKIP_STRENGTH: u32 = 8;
/// The optimal strategies' tree walks stop at a match of at least this many bytes, even where
/// the level's target length is shorter (48 at level 16): stopping at the target missed the
/// much longer matches of repetitive data (Silesia's `xml` 4.9 % larger than zstd's at level
/// 16, 3.1 % smaller with this floor). The target length still bounds the price search: a match
/// that long is taken whole.
const TREE_STOPPING_FLOOR_BYTES: usize = 256;
/// The optimal strategies price a block in this many parts, each part's prices counting the
/// parts already parsed (parts of 8 KiB of a full block, chosen by measure; a shorter block is
/// priced as many times for 0.15 % on inputs of a few kilobytes).
const PRICED_SEGMENTS_PER_BLOCK: usize = 16;
/// Shorter parts cost more in prices than they give.
const SMALLEST_PRICED_SEGMENT_BYTES: usize = 512;
/// The previous block's statistics enter a block's prices divided by this, then the block's own
/// counts are added part by part. Chosen by measure (five Silesia files, gap to zstd 1.6.0 at
/// levels 16 / 19): whole +0.06 / +0.42 %, halved +0.05 / +0.31 %, 1/16 +0.01 / +0.14 %, 1/32
/// +0.001 / +0.08 %, 1/64 +0.002 / +0.03 %, 1/128 +0.015 / -0.014 %, 1/256 +0.06 / +0.05 %;
/// none, each block priced from its own bytes, +1.6 / +2.3 %. The earlier block is a useful
/// prior (its symbols stay possible), but the block's own counts soon outweigh it.
const PREVIOUS_BLOCK_STATISTICS_DIVISOR: u32 = 128;
/// The statistics of a walk, where nothing else is known, enter a block's prices divided by this: the
/// parse chooses better than the walk did, and its own counts soon outweigh them (Silesia in pieces
/// of 64 KB, levels 12 and 16: 0.3 % smaller than with the walk's counts whole).
const WALK_STATISTICS_DIVISOR: u32 = 16;
/// The shortest match a level may ask for (`lib/zstd.h`, `ZSTD_c_minMatch`), which only a
/// direct table finds (`short_matches`).
const SHORTEST_MATCH: u32 = 3;
/// The shortest match of rows beside a table of short ones: rows of 4 bytes hold more entries
/// that end there, and older long ones leave them sooner (Silesia corpus at level 16, 1.1 %
/// larger with 4).
const ROWS_BESIDE_SHORT_MATCHES: u32 = 5;
/// The price searches that take whole only matches at least this long (levels 16 and above
/// on large inputs) have their blocks cut finely.
const SMALLEST_FINELY_CUT_NICE_LENGTH: usize = 64;
/// Every repeat offset is tried at every position above the fast levels.
const ALL_REPEAT_OFFSETS: usize = 3;
/// Rows keep each entry in place: a slide of any amount keeps them aligned.
const ROWS_HAVE_NO_RING: usize = 1;

/// The tables kept by a compressor from frame to frame.
#[derive(Debug, Default, Clone)]
pub(crate) struct StrategyTables {
    rows: RowTables,
    short_matches: ShortMatchTable,
    tree: BinaryTreeTables,
    optimal: OptimalBuffers,
    /// The history that the rows and the short matches hold, and nothing after it.
    holds: Weak<IndexedHistory>,
}

/// What the optimal parse keeps from block to block besides the tree, so that it is
/// allocated once.
#[derive(Debug, Default, Clone)]
struct OptimalBuffers {
    candidates: CandidateStore,
    paths: PathWorkspace,
    /// Boxed: tables of more than a kilobyte, in an engine moved around.
    prices: Box<Prices>,
}

/// A parse by prices, whatever the structure that finds its matches.
struct OptimalParse {
    passes: OptimalPasses,
    /// A match this long is taken whole by the price search (the level's target).
    nice_length: usize,
    /// Whether the search tries again the matches that literals beat: at levels 16 and 17 in large inputs,
    /// and at levels 18 to 22 after a block that other prices made clearly cheaper, where lines or rows
    /// differ by a number. Elsewhere it is a matter of chance: a table of a megabyte was 2.6 % larger for it
    /// at levels 18 to 22, and files of a hundred kilobytes up to 2 % larger.
    tries_beaten_matches: bool,
    /// Levels 16 to 22, and not those that price the matches of the rows.
    is_over_a_tree: bool,
    /// The shortest match the structure gives.
    min_match: usize,
    window_bytes: usize,
    buffers: OptimalBuffers,
}

/// How many times the optimal search prices a block: each pass priced by the
/// statistics of the one before.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct OptimalPasses {
    first_block: u8,
    later_blocks: u8,
}

/// A search structure with the parse that runs over it.
enum Engine<'input> {
    LazyRows {
        rows: Rows<'input>,
        parse: RowParseParameters,
    },
    LazyTree {
        tree: BinaryTree<'input>,
        lazy: LazyParameters,
    },
    OptimalRows {
        rows: Rows<'input>,
        /// Beside the rows when the level asks for matches shorter than they hash.
        short_matches: Option<ShortMatchTable>,
        optimal: OptimalParse,
    },
    OptimalTree {
        tree: BinaryTree<'input>,
        optimal: OptimalParse,
    },
}

/// The parser of one frame.
pub(crate) struct StrategyParser<'input> {
    input: &'input [u8],
    engine: Engine<'input>,
    parameters: LevelParameters,
    window_bytes: usize,
    /// What the last block used, for the next block's prices (optimal parsing).
    previous_statistics: Option<Statistics>,
    /// What the first block is priced by, when a dictionary tells it.
    dictionary_statistics: Option<Statistics>,
    blocks_parsed: usize,
    /// The far matches of the next block, weighed with those of the structure.
    far_matches: Vec<FarMatch>,
    /// The history the tables started with, if they came from one kept.
    started_with: Option<Arc<IndexedHistory>>,
}

/// A parser set aside while the streaming writer slides its buffer: its tables, already slid,
/// and what it carries from block to block.
#[derive(Debug, Clone)]
pub(crate) struct SuspendedParser {
    tables: StrategyTables,
    parameters: LevelParameters,
    window_bytes: usize,
    previous_statistics: Option<Statistics>,
    dictionary_statistics: Option<Statistics>,
    blocks_parsed: usize,
    next_to_insert: usize,
}

/// The tables of a parser that has indexed the start of a history, kept for the frames that
/// follow the same history (`history_index`).
#[derive(Debug)]
pub(crate) struct IndexedHistory {
    structure: IndexedStructure,
    next_to_insert: usize,
}

#[derive(Debug)]
enum IndexedStructure {
    Rows {
        rows: RowTables,
        /// Empty when the level asks for no short match.
        short_matches: ShortMatchTable,
    },
    Tree(BinaryTreeTables),
}

/// How a parser takes its tables: emptied for a new frame, or as they are for a
/// resumed one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TableStart {
    Emptied,
    Resumed { next_to_insert: usize },
}

impl<'input> StrategyParser<'input> {
    /// A parser for one frame of `input`, with the level's parameters for this input and
    /// the frame's window, over the kept `tables`.
    pub(crate) fn new(
        input: &'input [u8],
        parameters: LevelParameters,
        window_bytes: usize,
        tables: StrategyTables,
    ) -> StrategyParser<'input> {
        let engine = build_engine(input, parameters, window_bytes, tables, TableStart::Emptied);
        StrategyParser::before_first_block(input, engine, parameters, window_bytes)
    }

    /// A parser for one frame of `input`, whose start `index` holds already: made with the same
    /// parameters, over a history that `input` starts with.
    pub(crate) fn with_indexed_history(
        input: &'input [u8],
        parameters: LevelParameters,
        window_bytes: usize,
        mut tables: StrategyTables,
        index: &Arc<IndexedHistory>,
    ) -> StrategyParser<'input> {
        let holds_it_already = core::ptr::eq(tables.holds.as_ptr(), Arc::as_ptr(index));
        match &index.structure {
            IndexedStructure::Rows {
                rows,
                short_matches,
            } => {
                if !holds_it_already {
                    tables.rows.copy_from(rows);
                    tables.short_matches.copy_from(short_matches);
                }
            }
            IndexedStructure::Tree(tree) => tables.tree.copy_from(tree),
        }
        let start = TableStart::Resumed {
            next_to_insert: index.next_to_insert,
        };
        let engine = build_engine(input, parameters, window_bytes, tables, start);
        StrategyParser {
            started_with: Some(Arc::clone(index)),
            ..StrategyParser::before_first_block(input, engine, parameters, window_bytes)
        }
    }

    fn before_first_block(
        input: &'input [u8],
        engine: Engine<'input>,
        parameters: LevelParameters,
        window_bytes: usize,
    ) -> StrategyParser<'input> {
        StrategyParser {
            input,
            engine,
            parameters,
            window_bytes,
            previous_statistics: None,
            dictionary_statistics: None,
            blocks_parsed: 0,
            far_matches: Vec::new(),
            started_with: None,
        }
    }

    /// Indexes the positions of a history ending at `history_end` whose place no later byte can
    /// change, and gives a copy to start other frames from; `None` when there is none.
    pub(crate) fn index_settled_history(&mut self, history_end: usize) -> Option<IndexedHistory> {
        match &mut self.engine {
            Engine::LazyRows { .. } | Engine::OptimalRows { .. } => {
                // A position is placed by the word read there: the frame's bytes are in the last.
                self.index_history(history_end.saturating_sub(BYTES_PER_WORD - 1));
            }
            Engine::LazyTree { tree, .. } | Engine::OptimalTree { tree, .. } => {
                tree.insert_settled(history_end);
            }
        }
        let next_to_insert = self.next_to_insert();
        (next_to_insert > 0).then(|| IndexedHistory {
            structure: self.copied_structure(),
            next_to_insert,
        })
    }

    /// A copy of the tables that hold positions.
    fn copied_structure(&self) -> IndexedStructure {
        match &self.engine {
            Engine::LazyRows { rows, .. } => IndexedStructure::Rows {
                rows: rows.copied_tables(),
                short_matches: ShortMatchTable::default(),
            },
            Engine::OptimalRows {
                rows,
                short_matches,
                ..
            } => IndexedStructure::Rows {
                rows: rows.copied_tables(),
                short_matches: short_matches.clone().unwrap_or_default(),
            },
            Engine::LazyTree { tree, .. } | Engine::OptimalTree { tree, .. } => {
                IndexedStructure::Tree(tree.copied_tables())
            }
        }
    }

    /// The first position not yet indexed.
    fn next_to_insert(&self) -> usize {
        match &self.engine {
            Engine::LazyRows { rows, .. } | Engine::OptimalRows { rows, .. } => {
                rows.next_to_insert()
            }
            Engine::LazyTree { tree, .. } | Engine::OptimalTree { tree, .. } => {
                tree.next_to_insert()
            }
        }
    }

    /// Indexes every position of a history before `history_end` not yet indexed.
    pub(crate) fn index_history(&mut self, history_end: usize) {
        match &mut self.engine {
            Engine::LazyRows { rows, .. } => rows.insert_history_before(history_end),
            Engine::OptimalRows {
                rows,
                short_matches,
                ..
            } => index_rows_before(history_end, self.input, rows, short_matches.as_mut()),
            Engine::LazyTree { tree, .. } | Engine::OptimalTree { tree, .. } => {
                tree.insert_history_up_to(history_end);
            }
        }
    }

    /// Moves every indexed position `removed_bytes` down, the streaming writer's buffer having
    /// dropped its first `removed_bytes` bytes.
    ///
    /// # Errors
    ///
    /// [`SlideError`] when the amount is not a multiple of the structure's ring, or
    /// passes the positions indexed; nothing is changed then.
    pub(crate) fn slide(&mut self, removed_bytes: usize) -> Result<(), SlideError> {
        match &mut self.engine {
            Engine::LazyRows { rows, .. } => rows.slide(removed_bytes),
            Engine::OptimalRows {
                rows,
                short_matches,
                ..
            } => {
                rows.slide(removed_bytes)?;
                if let Some(short_matches) = short_matches {
                    short_matches.slide(removed_bytes);
                }
                Ok(())
            }
            Engine::LazyTree { tree, .. } | Engine::OptimalTree { tree, .. } => {
                tree.slide(removed_bytes)
            }
        }
    }

    /// Whether the parse weighs the far matches with those of the structure.
    pub(crate) fn weighs_every_match(&self) -> bool {
        self.parameters.strategy.weighs_every_match()
    }

    /// Tells the structure that far matches cover positions before `position`: those it has not
    /// inserted yet are left out, but for a few.
    pub(crate) fn leave_out_before(&mut self, position: usize) {
        match &mut self.engine {
            Engine::LazyRows { .. } | Engine::OptimalRows { .. } => {}
            Engine::LazyTree { tree, .. } | Engine::OptimalTree { tree, .. } => {
                tree.leave_out_before(position);
            }
        }
    }

    /// Gives the far matches of the next block to a parse that weighs every match: in order, and
    /// apart from each other.
    pub(crate) fn set_far_matches(&mut self, far_matches: Vec<FarMatch>) {
        self.far_matches = far_matches;
    }

    /// How finely the parsed blocks are cut into parts: finer where the search already costs
    /// much more.
    pub(crate) fn chunk_size(&self) -> ChunkSize {
        match &self.engine {
            Engine::OptimalRows { optimal, .. } | Engine::OptimalTree { optimal, .. }
                if optimal.nice_length >= SMALLEST_FINELY_CUT_NICE_LENGTH =>
            {
                ChunkSize::Fine
            }
            Engine::LazyRows { .. }
            | Engine::LazyTree { .. }
            | Engine::OptimalRows { .. }
            | Engine::OptimalTree { .. } => ChunkSize::Usual,
        }
    }

    /// Positions of the structure's ring: a slide moves by a multiple of it.
    pub(crate) fn ring_positions(&self) -> usize {
        match &self.engine {
            Engine::LazyRows { .. } | Engine::OptimalRows { .. } => ROWS_HAVE_NO_RING,
            Engine::LazyTree { tree, .. } | Engine::OptimalTree { tree, .. } => {
                tree.ring_positions()
            }
        }
    }

    /// Sets the parser aside, keeping its tables and what it carries from block to
    /// block, so that it resumes over the writer's next buffer.
    pub(crate) fn suspend(self) -> SuspendedParser {
        let next_to_insert = self.next_to_insert();
        SuspendedParser {
            parameters: self.parameters,
            window_bytes: self.window_bytes,
            previous_statistics: self.previous_statistics,
            dictionary_statistics: self.dictionary_statistics,
            blocks_parsed: self.blocks_parsed,
            next_to_insert,
            tables: tables_of(self.engine),
        }
    }

    /// A suspended parser over the writer's next buffer, whose first bytes are the ones
    /// its tables were slid to.
    pub(crate) fn resume(
        input: &'input [u8],
        suspended: SuspendedParser,
    ) -> StrategyParser<'input> {
        let SuspendedParser {
            tables,
            parameters,
            window_bytes,
            previous_statistics,
            dictionary_statistics,
            blocks_parsed,
            next_to_insert,
        } = suspended;
        let start = TableStart::Resumed { next_to_insert };
        let engine = build_engine(input, parameters, window_bytes, tables, start);
        StrategyParser {
            input,
            engine,
            parameters,
            window_bytes,
            previous_statistics,
            dictionary_statistics,
            blocks_parsed,
            far_matches: Vec::new(),
            started_with: None,
        }
    }

    /// Gives the tables back for the next frame.
    pub(crate) fn into_tables(mut self) -> StrategyTables {
        let holds = self.put_back_history().unwrap_or_default();
        StrategyTables {
            holds,
            ..tables_of(self.engine)
        }
    }

    /// Takes a short message out of the rows it was put in after a history, which the next one then
    /// finds there: copied for each, the rows of a dictionary took half the time of a message of 300
    /// bytes. None when the history is not there to be found.
    fn put_back_history(&mut self) -> Option<Weak<IndexedHistory>> {
        let history = self.started_with.take()?;
        let IndexedStructure::Rows {
            rows: kept_rows,
            short_matches: kept_matches,
        } = &history.structure
        else {
            return None;
        };
        let (Engine::LazyRows { rows, .. } | Engine::OptimalRows { rows, .. }) = &mut self.engine
        else {
            return None;
        };
        let positions = history.next_to_insert..self.input.len();
        // A row for each position, or all of them: the fewest.
        if positions.len() > rows.row_count() {
            return None;
        }
        rows.put_back(kept_rows, positions.clone());
        if let Engine::OptimalRows {
            short_matches: Some(short_matches),
            ..
        } = &mut self.engine
        {
            short_matches.put_back(kept_matches, self.input, positions);
        }
        Some(Arc::downgrade(&history))
    }

    /// Parses `input[start..end]` into `parse`, updating the repeat offsets as the
    /// decoder will.
    pub(crate) fn parse_block_into(
        &mut self,
        start: usize,
        end: usize,
        repeat_offsets: &mut [u32; 3],
        parse: &mut BlockParse,
    ) {
        let block_index = self.blocks_parsed;
        let is_first_block = block_index == 0;
        self.blocks_parsed += 1;
        let block = BlockToParse {
            input: self.input,
            start,
            end,
        };
        let optimal = match &mut self.engine {
            Engine::LazyRows {
                rows,
                parse: row_parse,
            } => {
                with_width!(rows, finder => finder.with_search(|search| {
                    parse_over_rows(search, block, *row_parse, repeat_offsets, parse);
                }));
                return;
            }
            Engine::LazyTree { tree, lazy } => {
                let mut block_parse = LazyParse {
                    search: tree,
                    input: self.input,
                    parameters: *lazy,
                    block_start: start,
                    block_end: end,
                };
                block_parse.parse_into(repeat_offsets, parse);
                return;
            }
            Engine::OptimalRows {
                rows,
                short_matches,
                optimal,
            } => {
                with_width!(rows, finder => finder.with_search(|search| {
                    optimal.gather_from_rows(search, short_matches.as_mut(), &self.far_matches, block);
                }));
                optimal
            }
            Engine::OptimalTree { tree, optimal } => {
                optimal.gather(tree, &self.far_matches, block);
                optimal
            }
        };
        let block_bytes = self.input.get(start..end).unwrap_or_default();
        let weaken = |earlier: Statistics| earlier.weakened(PREVIOUS_BLOCK_STATISTICS_DIVISOR);
        let from_dictionary = self.dictionary_statistics.take();
        let known = self
            .previous_statistics
            .take()
            .map(weaken)
            .or(from_dictionary);
        let mut first_pass = optimal.first_pass(known, is_first_block, block_bytes);
        first_pass.is_compared_with_near_prices = optimal.compares_with_near_prices(block_index);
        let after = optimal.parse_gathered(block, first_pass, repeat_offsets, parse);
        self.previous_statistics = Some(after);
    }

    /// Prices the first block by `statistics`, those of the tables it may repeat, if this level has prices.
    pub(crate) fn price_first_block_by(&mut self, statistics: Option<&Statistics>) {
        let has_prices = matches!(
            self.engine,
            Engine::OptimalRows { .. } | Engine::OptimalTree { .. }
        );
        if has_prices {
            self.dictionary_statistics = statistics.cloned();
        }
    }

    /// Indexes the positions up to `end` without parsing them (a block written another
    /// way, whose bytes later matches may still reference).
    pub(crate) fn skip_to(&mut self, end: usize) {
        match &mut self.engine {
            Engine::LazyRows { rows, .. } | Engine::OptimalRows { rows, .. } => {
                rows.insert_up_to(end);
            }
            Engine::LazyTree { tree, .. } | Engine::OptimalTree { tree, .. } => {
                tree.insert_up_to(end);
            }
        }
    }
}

/// One block of the input.
#[derive(Debug, Clone, Copy)]
struct BlockToParse<'input> {
    input: &'input [u8],
    start: usize,
    end: usize,
}

/// Lazy parsing of a block over rows, compiled apart for each width.
#[inline(never)]
fn parse_over_rows<const TAG_BYTES: usize, const WIDTH: usize>(
    search: &mut RowSearch<'_, TAG_BYTES, WIDTH>,
    block: BlockToParse<'_>,
    parameters: RowParseParameters,
    repeat_offsets: &mut [u32; 3],
    parse: &mut BlockParse,
) {
    let mut row_parse = RowParse {
        search,
        input: block.input,
        parameters,
        block_start: block.start,
        block_end: block.end,
    };
    row_parse.parse_into(repeat_offsets, parse);
}

/// The level's structure and parse over `input`, its tables taken as `start` says.
fn build_engine(
    input: &[u8],
    parameters: LevelParameters,
    window_bytes: usize,
    tables: StrategyTables,
    start: TableStart,
) -> Engine<'_> {
    let StrategyTables {
        rows,
        short_matches,
        tree,
        optimal,
        holds: _,
    } = tables;
    match parameters.strategy {
        SearchStrategy::Fast
        | SearchStrategy::DoubleFast
        | SearchStrategy::Greedy
        | SearchStrategy::Lazy
        | SearchStrategy::LazyTwo => Engine::LazyRows {
            rows: rows_over(input, row_parameters(parameters, window_bytes), rows, start),
            parse: RowParseParameters {
                lazy: row_lazy_parameters(parameters, window_bytes),
                longest_searched_after: longest_searched_after(parameters),
            },
        },
        SearchStrategy::RowsOptimal => Engine::OptimalRows {
            rows: rows_over(input, row_parameters(parameters, window_bytes), rows, start),
            short_matches: (parameters.min_match == SHORTEST_MATCH)
                .then(|| short_match_table(short_matches, window_bytes, start)),
            optimal: optimal_parse(parameters, window_bytes, optimal),
        },
        SearchStrategy::BinaryTreeLazyTwo => Engine::LazyTree {
            tree: tree_over(
                input,
                tree_parameters(parameters, window_bytes),
                tree,
                start,
            ),
            lazy: lazy_parameters(parameters, window_bytes),
        },
        SearchStrategy::BinaryTreeOptimal
        | SearchStrategy::BinaryTreeUltra
        | SearchStrategy::BinaryTreeUltraTwo => Engine::OptimalTree {
            tree: tree_over(
                input,
                tree_parameters(parameters, window_bytes),
                tree,
                start,
            )
            .inserting_one_in(insertion_stride(parameters, window_bytes)),
            optimal: optimal_parse(parameters, window_bytes, optimal),
        },
    }
}

/// Indexes the positions of a history before `end` in the rows, and in the table beside them if
/// the level has one.
fn index_rows_before(
    end: usize,
    input: &[u8],
    rows: &mut Rows<'_>,
    short_matches: Option<&mut ShortMatchTable>,
) {
    if let Some(short_matches) = short_matches {
        short_matches.insert_each(input, rows.next_to_insert()..end);
    }
    rows.insert_history_before(end);
}

/// The direct table of short matches, taken as `start` says.
fn short_match_table(
    kept: ShortMatchTable,
    window_bytes: usize,
    start: TableStart,
) -> ShortMatchTable {
    match start {
        TableStart::Emptied => kept.emptied(window_bytes),
        TableStart::Resumed { .. } => kept.resumed(window_bytes),
    }
}

fn rows_over(
    input: &[u8],
    parameters: RowParameters,
    tables: RowTables,
    start: TableStart,
) -> Rows<'_> {
    match start {
        TableStart::Emptied => Rows::with_tables(input, parameters, tables),
        TableStart::Resumed { next_to_insert } => {
            Rows::resume(input, parameters, tables, next_to_insert)
        }
    }
}

fn tree_over(
    input: &[u8],
    parameters: BinaryTreeParameters,
    tables: BinaryTreeTables,
    start: TableStart,
) -> BinaryTree<'_> {
    match start {
        TableStart::Emptied => BinaryTree::with_tables(input, parameters, tables),
        TableStart::Resumed { next_to_insert } => {
            BinaryTree::resume(input, parameters, tables, next_to_insert)
        }
    }
}

/// The tables an engine holds, for the next frame or the next buffer.
fn tables_of(engine: Engine<'_>) -> StrategyTables {
    let mut tables = StrategyTables::default();
    match engine {
        Engine::LazyRows { rows, .. } => tables.rows = rows.into_tables(),
        Engine::OptimalRows {
            rows,
            short_matches,
            optimal,
        } => {
            tables.rows = rows.into_tables();
            tables.short_matches = short_matches.unwrap_or_default();
            tables.optimal = optimal.buffers;
        }
        Engine::LazyTree { tree, .. } => tables.tree = tree.into_tables(),
        Engine::OptimalTree { tree, optimal } => {
            tables.tree = tree.into_tables();
            tables.optimal = optimal.buffers;
        }
    }
    tables
}

/// A search structure, and the far matches of a block beside it.
struct WithFarMatches<'block, Finder> {
    finder: &'block mut Finder,
    /// Those that end after the last position asked for.
    far_matches: &'block [FarMatch],
    /// Where the structure is: it found nothing before, and is not asked again.
    passed_to: usize,
}

impl<Finder: MatchCollector> WithFarMatches<'_, Finder> {
    /// The far match around `position`, or the next one after it.
    fn next_far_match(&mut self, position: usize) -> Option<FarMatch> {
        while let [first, others @ ..] = self.far_matches {
            if first.end() > position {
                return Some(*first);
            }
            self.far_matches = others;
        }
        None
    }
}

impl<Finder: MatchCollector> MatchCollector for WithFarMatches<'_, Finder> {
    fn collect_matches(
        &mut self,
        position: usize,
        longest_allowed: usize,
        found: &mut Vec<FoundMatch>,
    ) -> usize {
        let mut longest = 0;
        if position >= self.passed_to {
            self.finder.leave_out_before(position);
            longest = self
                .finder
                .collect_matches(position, longest_allowed, found);
        }
        let far_match = self.next_far_match(position);
        let Some(far_match) = far_match.filter(|far_match| far_match.start <= position) else {
            return longest;
        };
        let length = longest_allowed.min(far_match.end() - position);
        if length <= longest {
            return longest;
        }
        found.push(FoundMatch {
            length: u32::try_from(length).unwrap_or(u32::MAX),
            offset: far_match.offset,
        });
        length
    }

    fn pass_unmatched(&mut self, position: usize, end: usize, last_matched: usize) -> usize {
        let far_match = self.next_far_match(position);
        let far_start = far_match.map_or(end, |far_match| far_match.start.max(position));
        if far_start > position && position >= self.passed_to {
            self.finder.leave_out_before(position);
            self.passed_to = self.finder.pass_unmatched(position, end, last_matched);
        }
        far_start.min(self.passed_to.max(position))
    }

    fn leave_out_before(&mut self, position: usize) {
        self.finder.leave_out_before(position);
    }

    /// Only a run that no far match reaches: the matches of the others are weighed one by one.
    fn passed_run(&self, position: usize) -> Option<PassedRun> {
        let is_apart = |run: &PassedRun| {
            let mut ahead = self.far_matches.iter().filter(|far| far.end() > position);
            ahead.next().is_none_or(|far| far.start >= run.end)
        };
        self.finder.passed_run(position).filter(is_apart)
    }

    fn holds_one_byte_before(&self, position: usize, offset: u32) -> bool {
        self.finder.holds_one_byte_before(position, offset)
    }

    fn is_to_extend_back(&self) -> bool {
        self.finder.is_to_extend_back()
    }
}

/// What the first pass over a block is priced by, and how many passes there are.
struct FirstPass {
    statistics: Statistics,
    pass_count: u8,
    /// Whether the block is parsed once more, from the prices of a walk, and the cheaper parse kept.
    is_compared_with_a_walk: bool,
    /// The same, from prices that favour the last offsets ([`Statistics::near`]).
    is_compared_with_near_prices: bool,
}

/// A parse of a block, with the symbols it uses and the repeat offsets after it.
struct PricedParse {
    parse: BlockParse,
    statistics: Statistics,
    repeat_offsets: [u32; 3],
}

impl OptimalParse {
    /// Gathers the matches of `block`, which every pass reads.
    fn gather(
        &mut self,
        finder: &mut impl MatchCollector,
        far_matches: &[FarMatch],
        block: BlockToParse<'_>,
    ) {
        let candidates = &mut self.buffers.candidates;
        if far_matches.is_empty() {
            candidates.gather(finder, block.start, block.end, self.nice_length);
            return;
        }
        let mut with_far_matches = WithFarMatches {
            finder,
            far_matches,
            passed_to: block.start,
        };
        candidates.gather(
            &mut with_far_matches,
            block.start,
            block.end,
            self.nice_length,
        );
    }

    /// Gathers the matches of `block` from rows, with the short ones beside them if any.
    fn gather_from_rows<const TAG_BYTES: usize, const WIDTH: usize>(
        &mut self,
        rows: &mut RowSearch<'_, TAG_BYTES, WIDTH>,
        short_matches: Option<&mut ShortMatchTable>,
        far_matches: &[FarMatch],
        block: BlockToParse<'_>,
    ) {
        match short_matches {
            Some(short_matches) => {
                let mut both = RowsAndShortMatches {
                    rows,
                    short_matches,
                };
                self.gather(&mut both, far_matches, block);
            }
            None => self.gather(rows, far_matches, block),
        }
    }

    /// The first pass over a block: priced by what is `known` of it, from the block before or from a
    /// dictionary, which spares a first block its second pass.
    fn first_pass(
        &self,
        known: Option<Statistics>,
        is_first_block: bool,
        block_bytes: &[u8],
    ) -> FirstPass {
        let pass_count = if is_first_block && known.is_none() {
            self.passes.first_block
        } else {
            self.passes.later_blocks
        };
        // A short frame ends with its first block: it has no other to lead astray, and one more parse
        // would take a quarter of its time.
        let leads_other_blocks = self.window_bytes >= SMALLEST_LARGE_WINDOW_BYTES
            && block_bytes.len() >= SMALLEST_LEADING_BLOCK_BYTES;
        FirstPass {
            statistics: known.unwrap_or_else(|| self.starting_statistics(block_bytes, pass_count)),
            pass_count,
            is_compared_with_a_walk: pass_count > 1 && leads_other_blocks,
            is_compared_with_near_prices: false,
        }
    }

    /// Whether the block of this index is one of the few parsed from near prices too: in large inputs, over a
    /// tree, one in [`BLOCKS_PER_NEAR_PARSE`]. The levels that price the matches of the rows are too fast for
    /// it: inputs of half a megabyte took 6 % more time at level 13.
    ///
    /// Each block is priced by the one before, and the choices of a frame feed on themselves. A column of
    /// growing 64-bit timestamps changes its two low bytes: from copies of far rows, whole or nearly, the
    /// frame never comes to copy the six bytes that stay from the row just before, and is four times as
    /// large. One block parsed so, and found cheaper, is enough for those that follow.
    fn compares_with_near_prices(&self, block_index: usize) -> bool {
        let is_large_input = self.window_bytes >= SMALLEST_LARGE_WINDOW_BYTES;
        let is_its_turn = block_index % BLOCKS_PER_NEAR_PARSE == FIRST_NEAR_PARSE;
        is_large_input && self.is_over_a_tree && is_its_turn
    }

    /// What the first pass is priced by when nothing is known of the frame yet: a walk over the
    /// matches when the pass is the only one; the block's own bytes when another follows, which
    /// ends nearer the best from there (small inputs, level 16: 0.12 % smaller than after a
    /// walk).
    fn starting_statistics(&self, block_bytes: &[u8], pass_count: u8) -> Statistics {
        if pass_count > 1 {
            return Statistics::initial(block_bytes);
        }
        self.walk_statistics(block_bytes)
    }

    fn walk_statistics(&self, block_bytes: &[u8]) -> Statistics {
        Statistics::from_walk(&self.buffers.candidates, block_bytes)
            .weakened(WALK_STATISTICS_DIVISOR)
    }

    /// Parses a block whose matches are gathered, each pass priced by the statistics of the
    /// pass before, and within a pass by the statistics of the block's parts already parsed:
    /// the prices follow the block as it is parsed.
    fn parse_gathered(
        &mut self,
        block: BlockToParse<'_>,
        first_pass: FirstPass,
        repeat_offsets: &mut [u32; 3],
        parse: &mut BlockParse,
    ) -> Statistics {
        let mut statistics = first_pass.statistics;
        let start_offsets = *repeat_offsets;
        for _ in 0..first_pass.pass_count.max(1) {
            *repeat_offsets = self.parse_in_segments(block, &statistics, start_offsets, parse);
            statistics = Statistics::from_parse(parse);
        }
        let block_bytes = block.input.get(block.start..block.end).unwrap_or_default();
        let cost = statistics.coded_cost();
        let clearly_cheaper = cost - cost / CLEAR_GAIN_DIVISOR;
        let (other_start, cost_to_beat) = if first_pass.is_compared_with_a_walk {
            (self.walk_statistics(block_bytes), cost)
        } else if first_pass.is_compared_with_near_prices {
            (Statistics::near(block_bytes), clearly_cheaper)
        } else {
            return statistics;
        };
        let tried_beaten_matches = self.tries_beaten_matches;
        self.tries_beaten_matches |= first_pass.is_compared_with_near_prices;
        let other = self.parse_from(&other_start, block, start_offsets);
        let other_cost = other.statistics.coded_cost();
        self.tries_beaten_matches =
            tried_beaten_matches || (self.is_over_a_tree && other_cost < clearly_cheaper);
        if other_cost >= cost_to_beat {
            return statistics;
        }
        *parse = other.parse;
        *repeat_offsets = other.repeat_offsets;
        other.statistics
    }

    /// The parse of a block priced by other `statistics` than those known of it.
    ///
    /// Each pass takes the prices of the one before for true: a choice that looks dear is never made, and
    /// stays dear. From the block's bytes, lines that differ by a number kept short copies of near lines
    /// where long ones of far lines take half the room, and the blocks after the first, priced by it, did
    /// the same: such a log was twice as large at level 19 as at level 17. A walk starts from the long
    /// ones.
    fn parse_from(
        &mut self,
        statistics: &Statistics,
        block: BlockToParse<'_>,
        start_offsets: [u32; 3],
    ) -> PricedParse {
        let mut parse = BlockParse::default();
        let repeat_offsets = self.parse_in_segments(block, statistics, start_offsets, &mut parse);
        PricedParse {
            statistics: Statistics::from_parse(&parse),
            parse,
            repeat_offsets,
        }
    }

    /// One pass over a block, part by part: each part priced by `statistics` plus the
    /// counts of the parts before it. Returns the repeat offsets after it.
    fn parse_in_segments(
        &mut self,
        block: BlockToParse<'_>,
        statistics: &Statistics,
        start_offsets: [u32; 3],
        parse: &mut BlockParse,
    ) -> [u32; 3] {
        let OptimalBuffers {
            candidates,
            paths,
            prices,
        } = &mut self.buffers;
        let mut running = statistics.clone();
        parse.clear();
        let mut segment_start = SegmentStart {
            position: block.start,
            repeat_offsets: start_offsets,
            literal_start: block.start,
        };
        let block_bytes = block.input.get(block.start..block.end).unwrap_or_default();
        let is_made_of_runs = is_made_of_runs(block_bytes);
        let segment_bytes = ((block.end - block.start) / PRICED_SEGMENTS_PER_BLOCK)
            .max(SMALLEST_PRICED_SEGMENT_BYTES);
        loop {
            prices.refresh(&running, self.nice_length);
            let search = OptimalSearch {
                input: block.input,
                window_bytes: self.window_bytes,
                min_match: self.min_match,
                nice_length: self.nice_length,
                tries_beaten_matches: self.tries_beaten_matches,
                is_made_of_runs,
                candidates,
                prices,
                block_start: block.start,
                block_end: block.end,
            };
            let commit_end = (segment_start.position + segment_bytes).min(block.end);
            let sequences_before = parse.sequences.len();
            let literals_before = parse.literals.len();
            segment_start = search.parse_segment(segment_start, commit_end, paths, parse);
            let new_sequences = parse.sequences.get(sequences_before..).unwrap_or_default();
            let new_literals = parse.literals.get(literals_before..).unwrap_or_default();
            running.add_parsed(new_sequences, new_literals);
            if segment_start.position >= block.end {
                search.finish_block(segment_start, parse);
                return segment_start.repeat_offsets;
            }
        }
    }
}

/// The price search of a level over `buffers`.
fn optimal_parse(
    parameters: LevelParameters,
    window_bytes: usize,
    buffers: OptimalBuffers,
) -> OptimalParse {
    let min_match = match parameters.strategy {
        SearchStrategy::RowsOptimal => usize::try_from(parameters.min_match).unwrap_or(usize::MAX),
        SearchStrategy::Fast
        | SearchStrategy::DoubleFast
        | SearchStrategy::Greedy
        | SearchStrategy::Lazy
        | SearchStrategy::LazyTwo
        | SearchStrategy::BinaryTreeLazyTwo
        | SearchStrategy::BinaryTreeOptimal
        | SearchStrategy::BinaryTreeUltra
        | SearchStrategy::BinaryTreeUltraTwo => tree_parameters(parameters, window_bytes).min_match,
    };
    OptimalParse {
        passes: optimal_passes(parameters.strategy),
        nice_length: priced_target_length(parameters),
        tries_beaten_matches: is_optimal_in_large_input(parameters, window_bytes),
        is_over_a_tree: parameters.uses_binary_tree(),
        min_match,
        window_bytes,
        buffers,
    }
}

/// The target length of the price search, held to the lengths it has prices for. The rows of the
/// fast levels say 0, for a strategy that is not theirs: every match is then long enough, and a
/// position without a match, of length 0, must not be taken for one.
fn priced_target_length(parameters: LevelParameters) -> usize {
    usize::try_from(parameters.target_length)
        .unwrap_or(usize::MAX)
        .clamp(SMALLEST_MATCH_LENGTH, MOST_PRICED_LENGTHS)
}

fn row_parameters(parameters: LevelParameters, window_bytes: usize) -> RowParameters {
    let is_beside_short_matches = parameters.strategy == SearchStrategy::RowsOptimal
        && parameters.min_match == SHORTEST_MATCH;
    let min_match = if is_beside_short_matches {
        ROWS_BESIDE_SHORT_MATCHES
    } else {
        parameters.min_match.max(SMALLEST_LAZY_MIN_MATCH)
    };
    RowParameters {
        hash_log: parameters.hash_log,
        search_attempts: 1 << parameters.search_log,
        min_match: usize::try_from(min_match).unwrap_or(usize::MAX),
        sufficient_length: LAZY_SUFFICIENT_LENGTH_BYTES,
        window_bytes,
        inserted_at_each_end: INSERTED_AT_EACH_END,
    }
}

fn tree_parameters(parameters: LevelParameters, window_bytes: usize) -> BinaryTreeParameters {
    let stopping_length = match parameters.strategy {
        SearchStrategy::BinaryTreeOptimal
        | SearchStrategy::BinaryTreeUltra
        | SearchStrategy::BinaryTreeUltraTwo => {
            priced_target_length(parameters).max(TREE_STOPPING_FLOOR_BYTES)
        }
        SearchStrategy::Fast
        | SearchStrategy::DoubleFast
        | SearchStrategy::Greedy
        | SearchStrategy::Lazy
        | SearchStrategy::LazyTwo
        | SearchStrategy::RowsOptimal
        | SearchStrategy::BinaryTreeLazyTwo => LAZY_SUFFICIENT_LENGTH_BYTES,
    };
    let min_match = if parameters.strategy == SearchStrategy::BinaryTreeLazyTwo {
        parameters.min_match.max(SMALLEST_LAZY_MIN_MATCH)
    } else {
        parameters.min_match
    };
    BinaryTreeParameters {
        hash_log: parameters.hash_log,
        tree_log: parameters.chain_log,
        search_depth: 1 << parameters.search_log,
        min_match: usize::try_from(min_match).unwrap_or(usize::MAX),
        stopping_length,
        window_bytes,
    }
}

/// The shortest first block that is parsed twice over: a shorter one ends its frame, or tells little.
const SMALLEST_LEADING_BLOCK_BYTES: usize = 32 * 1024;
/// Windows of large inputs, as the C library's largest size class.
const SMALLEST_LARGE_WINDOW_BYTES: usize = 256 * 1024 + 1;
/// One block in this many is parsed from near prices too: a hundredth of the time of the others at
/// most.
const BLOCKS_PER_NEAR_PARSE: usize = 64;
/// The first of them, once there is something behind it to copy.
const FIRST_NEAR_PARSE: usize = 3;
/// A block is clearly cheaper from other prices by a twentieth at least, and a parse from near prices is kept
/// only then. The blocks after it are priced as it is: on the Silesia corpus, where it is never cheaper by a
/// hundredth, taking it all the same made files up to 0.06 % larger; on timestamps it is cheaper by 6 to 19 %.
const CLEAR_GAIN_DIVISOR: u64 = 20;
/// Of the positions inside a match taken whole, one in this many goes into the tree of a large input at
/// levels 16 and 17. The deeper levels insert all of them: with one in four at level 18, numbered lines were
/// 3 % larger, and with one in sixteen inside long copies at level 19, some files were 0.1 to 0.2 % larger.
const OPTIMAL_INSERTION_STRIDE: usize = 16;

/// Of the positions inside a match taken whole, how many there are for each that goes into the tree.
fn insertion_stride(parameters: LevelParameters, window_bytes: usize) -> usize {
    if is_optimal_in_large_input(parameters, window_bytes) {
        return OPTIMAL_INSERTION_STRIDE;
    }
    1
}

/// Whether these are levels 16 and 17 (`btopt`) over a large input.
fn is_optimal_in_large_input(parameters: LevelParameters, window_bytes: usize) -> bool {
    let is_large_input = window_bytes >= SMALLEST_LARGE_WINDOW_BYTES;
    is_large_input && parameters.strategy == SearchStrategy::BinaryTreeOptimal
}

fn lazy_parameters(parameters: LevelParameters, window_bytes: usize) -> LazyParameters {
    let lazy_depth = match parameters.strategy {
        SearchStrategy::Lazy => 1,
        SearchStrategy::LazyTwo | SearchStrategy::BinaryTreeLazyTwo => 2,
        SearchStrategy::Fast
        | SearchStrategy::DoubleFast
        | SearchStrategy::Greedy
        | SearchStrategy::RowsOptimal
        | SearchStrategy::BinaryTreeOptimal
        | SearchStrategy::BinaryTreeUltra
        | SearchStrategy::BinaryTreeUltraTwo => 0,
    };
    LazyParameters {
        lazy_depth,
        sufficient_length: LAZY_SUFFICIENT_LENGTH_BYTES,
        min_repeat_match: LAZY_MIN_REPEAT_MATCH_BYTES,
        repeat_offsets_tried: ALL_REPEAT_OFFSETS,
        window_bytes,
        skip_strength: Some(LAZY_SKIP_STRENGTH),
    }
}

/// The lazy parameters over rows: `lazy` looks two positions ahead as `lazy2` does, one search
/// through the end of a match costing the same for one or two (levels 6 and 7 on Bitcoin blocks
/// 0.3 % smaller).
fn row_lazy_parameters(parameters: LevelParameters, window_bytes: usize) -> LazyParameters {
    let lazy = lazy_parameters(parameters, window_bytes);
    LazyParameters {
        lazy_depth: if lazy.lazy_depth > 0 { 2 } else { 0 },
        ..lazy
    }
}

/// `lazy2` with at most `2^4` search attempts (levels 8 and 9 on large inputs) searches the next
/// position after the shortest matches only: that saves 0.1 % of the Silesia corpus for 1.5 % of
/// the time.
const FEW_ATTEMPTS_LOG: u32 = 4;
const SHORTEST_ONLY: u32 = 5;

/// The longest match after which `lazy2` also searches the next position on its own, by the
/// level's search attempts; the strategies below never do. Chosen by measure on the Silesia
/// corpus and Bitcoin blocks.
fn longest_searched_after(parameters: LevelParameters) -> u32 {
    if parameters.strategy != SearchStrategy::LazyTwo {
        return 0;
    }
    match parameters.search_log {
        ..=FEW_ATTEMPTS_LOG => SHORTEST_ONLY,
        5 => 10,
        _ => 16,
    }
}

/// One pass per block at every optimal strategy, its prices following the block as it is
/// parsed; `btultra` and `btultra2` parse the first block twice, the second time priced by its
/// own first parse (no earlier block gives them a prior). With prices that follow the block, a
/// second pass on every block bought nothing at level 19 (+0.306 % against zstd 1.6.0 either
/// way) for 18 % of its cycles, and 0.011 % at level 18.
fn optimal_passes(strategy: SearchStrategy) -> OptimalPasses {
    match strategy {
        SearchStrategy::BinaryTreeUltra | SearchStrategy::BinaryTreeUltraTwo => OptimalPasses {
            first_block: 2,
            later_blocks: 1,
        },
        SearchStrategy::Fast
        | SearchStrategy::DoubleFast
        | SearchStrategy::Greedy
        | SearchStrategy::Lazy
        | SearchStrategy::LazyTwo
        | SearchStrategy::RowsOptimal
        | SearchStrategy::BinaryTreeLazyTwo
        | SearchStrategy::BinaryTreeOptimal => OptimalPasses {
            first_block: 1,
            later_blocks: 1,
        },
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod tests {
    use super::{
        Engine, FIRST_NEAR_PARSE, IndexedHistory, IndexedStructure, OptimalBuffers, Statistics,
        StrategyParser, StrategyTables, optimal_parse,
    };
    use crate::level_parameters::{SearchStrategy, level_parameters, preferred_parameters};
    use crate::match_finder::BlockParse;
    use crate::sequences::{INITIAL_REPEAT_OFFSETS, resolve_offset};
    use crate::sequences_encode::EncodedSequence;
    use std::sync::Arc;

    const BLOCK_BYTES: usize = 128 * 1024;

    /// `SplitMix64`'s output function (Steele, Lea, Flood, OOPSLA 2014): well-mixed words.
    fn split_mix(index: u64) -> u64 {
        let mut mixed = index.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^ (mixed >> 31)
    }

    /// Words of a small vocabulary with numbers between them: matches of every length
    /// and offset, and literals.
    fn text(length: usize, seed: u64) -> Vec<u8> {
        let words: [&[u8]; 7] = [
            b"strategy ",
            b"parse ",
            b"tree ",
            b"chain ",
            b"<tag>",
            b"</tag>\n",
            b"level ",
        ];
        let mut bytes = Vec::with_capacity(length + 16);
        let mut index = 0;
        while bytes.len() < length {
            let draw = split_mix(seed * 1_000_003 + index);
            bytes.extend_from_slice(words[usize::try_from(draw % 7).unwrap()]);
            if draw.is_multiple_of(5) {
                bytes.extend_from_slice((draw % 997).to_string().as_bytes());
            }
            index += 1;
        }
        bytes.truncate(length);
        bytes
    }

    /// Parses `input` block by block at `level`, returning each block's parse.
    fn parse_blocks(
        input: &[u8],
        level: i32,
        tables: StrategyTables,
    ) -> (Vec<BlockParse>, StrategyTables) {
        let input_bytes = u64::try_from(input.len()).unwrap();
        let parameters = level_parameters(level, Some(input_bytes));
        let window_bytes = input.len().max(1);
        let mut parser = StrategyParser::new(input, parameters, window_bytes, tables);
        let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
        let mut block_parses = Vec::new();
        for start in (0..input.len()).step_by(BLOCK_BYTES) {
            let end = (start + BLOCK_BYTES).min(input.len());
            let mut parse = BlockParse::default();
            parser.parse_block_into(start, end, &mut repeat_offsets, &mut parse);
            block_parses.push(parse);
        }
        (block_parses, parser.into_tables())
    }

    /// Replays the blocks' parses as the decoder would.
    fn replay(parses: &[BlockParse]) -> Vec<u8> {
        let mut output = Vec::new();
        let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
        for parse in parses {
            let mut literals = parse.literals.iter().copied();
            for sequence in &parse.sequences {
                output.extend(literals.by_ref().take(sequence.literals_length as usize));
                let offset = resolve_offset(
                    sequence.offset_value,
                    sequence.literals_length,
                    &mut repeat_offsets,
                )
                .unwrap() as usize;
                for _ in 0..sequence.match_length {
                    output.push(output[output.len() - offset]);
                }
            }
            output.extend(literals);
        }
        output
    }

    /// The levels whose strategy is each of the searching strategies on a large input.
    const ONE_LEVEL_PER_STRATEGY: [i32; 7] = [5, 6, 9, 13, 16, 18, 19];

    #[test]
    fn passing_every_searching_strategy_parses_blocks_that_replay_exactly() {
        let input = text(300_000, 1);
        for level in ONE_LEVEL_PER_STRATEGY {
            let (parses, _) = parse_blocks(&input, level, StrategyTables::default());
            assert!(
                parses.iter().all(|parse| !parse.sequences.is_empty()),
                "level {level}"
            );
            assert_eq!(replay(&parses), input, "level {level}");
        }
        let strategies: Vec<SearchStrategy> = ONE_LEVEL_PER_STRATEGY
            .iter()
            .map(|level| level_parameters(*level, Some(300_000)).strategy)
            .collect();
        assert_eq!(strategies.len(), 7);
        assert!(strategies.windows(2).all(|pair| pair[0] < pair[1]));
    }

    /// A suspended parser cloned and resumed twice parses as the original resumed: a
    /// prepared state (a dictionary's history, indexed once) serves many frames.
    #[test]
    fn inverse_a_cloned_suspended_parser_resumes_as_the_original() {
        let input = text(200_000, 13);
        let input_bytes = u64::try_from(input.len()).unwrap();
        for level in [9, 13, 19] {
            let parameters = level_parameters(level, Some(input_bytes));
            let mut parser =
                StrategyParser::new(&input, parameters, input.len(), StrategyTables::default());
            parser.skip_to(70_000);
            let prepared = parser.suspend();
            let mut resumed_sequences = Vec::new();
            for suspended in [prepared.clone(), prepared] {
                let mut resumed = StrategyParser::resume(&input, suspended);
                let mut offsets = INITIAL_REPEAT_OFFSETS;
                let mut parse = BlockParse::default();
                resumed.parse_block_into(70_000, 198_000, &mut offsets, &mut parse);
                resumed_sequences.push(parse.sequences);
            }
            assert_eq!(resumed_sequences[0], resumed_sequences[1], "level {level}");
        }
    }

    /// A block's prices follow it part by part: a match crossing a part's end is kept whole,
    /// not cut into two sequences, at every optimal strategy.
    #[test]
    fn passing_a_match_across_priced_parts_is_kept_whole() {
        let half = text(40_000, 11);
        let mut input = half.clone();
        input.extend_from_slice(&half);
        for level in [16, 18, 19] {
            let (parses, _) = parse_blocks(&input, level, StrategyTables::default());
            assert_eq!(parses.len(), 1);
            let longest = parses[0]
                .sequences
                .iter()
                .map(|sequence| sequence.match_length)
                .max()
                .unwrap();
            assert!(longest >= 39_000, "level {level}: longest {longest}");
            assert_eq!(replay(&parses), input, "level {level}");
        }
    }

    #[test]
    fn breaking_blocks_too_short_to_search_are_all_literals() {
        let input = b"seven b".to_vec();
        for level in ONE_LEVEL_PER_STRATEGY {
            let (parses, _) = parse_blocks(&input, level, StrategyTables::default());
            assert_eq!(parses.len(), 1);
            assert!(parses[0].sequences.is_empty(), "level {level}");
            assert_eq!(parses[0].literals, input, "level {level}");
        }
    }

    /// Tables kept from another frame give the same parse as new tables.
    #[test]
    fn neutral_kept_tables_change_no_parse() {
        let first = text(200_000, 2);
        let second = text(150_000, 3);
        for level in ONE_LEVEL_PER_STRATEGY {
            let (_, kept) = parse_blocks(&first, level, StrategyTables::default());
            let (with_kept, _) = parse_blocks(&second, level, kept);
            let (with_new, _) = parse_blocks(&second, level, StrategyTables::default());
            for (kept_parse, new_parse) in with_kept.iter().zip(&with_new) {
                assert_eq!(kept_parse.sequences, new_parse.sequences, "level {level}");
                assert_eq!(kept_parse.literals, new_parse.literals, "level {level}");
            }
        }
    }

    /// The second block is priced by the first, whatever told the prices of that one.
    #[test]
    fn neutral_only_the_first_block_is_priced_by_the_dictionary() {
        let input = text(60_000, 31);
        let parameters = preferred_parameters(16, Some(60_000));
        let of_a_dictionary = Statistics::initial(&[7; 1_000]);
        let parses_with = |statistics: Option<Statistics>| {
            let tables = StrategyTables::default();
            let mut parser = StrategyParser::new(&input, parameters, input.len(), tables);
            parser.price_first_block_by(statistics.as_ref());
            let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
            let blocks = [(0, 30_000), (30_000, 60_000)];
            blocks.map(|(start, end)| {
                let mut parse = BlockParse::default();
                parser.parse_block_into(start, end, &mut repeat_offsets, &mut parse);
                assert_eq!(parser.dictionary_statistics, None);
                parse.sequences
            })
        };
        let [first_alone, _] = parses_with(None);
        let [first_told, _] = parses_with(Some(of_a_dictionary));
        assert_ne!(first_alone, first_told);
    }

    /// What a dictionary tells spares a first block the pass that would have found it out.
    #[test]
    fn derived_a_first_block_told_its_prices_is_parsed_once() {
        let parameters = preferred_parameters(19, Some(5_000));
        let optimal = optimal_parse(parameters, 1 << 14, OptimalBuffers::default());
        let block = text(1_000, 41);
        let told = Statistics::initial(&block);
        let passes_of = |known: Option<Statistics>, is_first_block: bool| {
            optimal.first_pass(known, is_first_block, &block).pass_count
        };
        assert!(passes_of(None, true) > 1);
        assert_eq!(passes_of(Some(told.clone()), true), 1);
        assert_eq!(passes_of(Some(told), false), 1);
    }

    /// Only a block that hands its prices to others is worth one more parse.
    #[test]
    fn neutral_the_first_block_of_a_short_frame_is_not_parsed_once_more() {
        const LARGE_WINDOW_BYTES: usize = 1 << 23;
        let full_block = text(BLOCK_BYTES, 43);
        for (level, window_bytes, block_bytes, expected) in [
            (19, LARGE_WINDOW_BYTES, BLOCK_BYTES, true),
            (19, LARGE_WINDOW_BYTES, 1_000, false),
            (19, 1 << 18, BLOCK_BYTES, false),
            (17, LARGE_WINDOW_BYTES, BLOCK_BYTES, false),
        ] {
            let parameters = preferred_parameters(level, None);
            let optimal = optimal_parse(parameters, window_bytes, OptimalBuffers::default());
            let first_pass = optimal.first_pass(None, true, &full_block[..block_bytes]);
            assert_eq!(
                first_pass.is_compared_with_a_walk, expected,
                "level {level}, window {window_bytes}, block {block_bytes}"
            );
        }
    }

    /// A level that parses lazily has no prices to start from: it copies nothing.
    #[test]
    fn inverse_a_lazy_level_keeps_no_statistics_of_a_dictionary() {
        let input = text(20_000, 37);
        let of_a_dictionary = Statistics::initial(&[7; 1_000]);
        for (level, has_prices) in [(8, false), (15, true), (19, true)] {
            let parameters = preferred_parameters(level, Some(200_000));
            let tables = StrategyTables::default();
            let mut parser = StrategyParser::new(&input, parameters, input.len(), tables);
            parser.price_first_block_by(Some(&of_a_dictionary));
            let is_kept = parser.dictionary_statistics.is_some();
            assert_eq!(is_kept, has_prices, "level {level}");
        }
    }

    /// The sequences of the fourth block of `content` at `level`, compared with near prices or not.
    fn fourth_block(content: &[u8], level: i32, is_compared: bool) -> Vec<EncodedSequence> {
        let parameters = preferred_parameters(level, None);
        let tables = StrategyTables::default();
        let mut parser = StrategyParser::new(content, parameters, 1 << 22, tables);
        let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
        let mut parse = BlockParse::default();
        for block in 0..4 {
            if block == FIRST_NEAR_PARSE && !is_compared {
                parser.blocks_parsed += 1;
            }
            let start = block * BLOCK_BYTES;
            parser.parse_block_into(start, start + BLOCK_BYTES, &mut repeat_offsets, &mut parse);
        }
        parse.sequences
    }

    /// The fourth block of a column of growing timestamps, a few of them late, is cheaper from near prices,
    /// and parsed so: nearly every sequence copies as far back as the one before.
    #[test]
    fn passing_timestamps_are_parsed_from_near_prices() {
        let timestamp = |second: u64| {
            let draw = split_mix(second);
            let late = if draw.is_multiple_of(20) {
                draw >> 62
            } else {
                0
            };
            1_767_225_600_000 + 1_000 * second + late
        };
        let seconds = 0..65_536;
        let content: Vec<u8> = seconds
            .flat_map(|second| timestamp(second).to_le_bytes())
            .collect();
        for level in [16, 18, 19] {
            let near = fourth_block(&content, level, true);
            let repeats = near.iter().filter(|sequence| sequence.offset_value == 1);
            assert!(2 * repeats.count() > near.len(), "level {level}");
            assert_ne!(near, fourth_block(&content, level, false), "level {level}");
        }
    }

    /// Where near prices give a block a hundredth cheaper, it stays as it was: those after it are priced by
    /// it, and would be dearer.
    #[test]
    fn breaking_a_block_only_just_cheaper_from_near_prices_is_not_kept() {
        let byte = |index: u64| {
            let is_zero = index / 60 % 16 > 12;
            let small = index.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 61;
            if is_zero { 0 } else { small.to_le_bytes()[0] }
        };
        let content: Vec<u8> = (0..1 << 19).map(byte).collect();
        let compared = fourth_block(&content, 19, true);
        assert_eq!(compared, fourth_block(&content, 19, false));
    }

    /// Near prices would make these lines smaller at level 13 too, for 6 % more time on inputs of half a
    /// megabyte: the levels that price the matches of the rows leave them.
    #[test]
    fn neutral_near_prices_are_left_out_of_the_levels_over_rows() {
        let lines = (0..30_000_u32).map(|number| format!("line {number} of the log\n"));
        let log = lines.collect::<String>().into_bytes();
        for level in [13, 15] {
            let compared = fourth_block(&log, level, true);
            assert_eq!(compared, fourth_block(&log, level, false), "level {level}");
        }
    }

    /// Each message moves its engine a few times, whatever its level: with the walks of a tree in it, six
    /// kilobytes, a tenth of the time of messages of 300 bytes at level 6.
    #[test]
    fn derived_an_engine_is_small_enough_to_move_for_each_message() {
        assert!(
            size_of::<Engine<'_>>() <= 512,
            "{}",
            size_of::<Engine<'_>>()
        );
    }

    /// Only `btopt`, and in large inputs only: levels 16 and 17.
    #[test]
    fn derived_two_levels_insert_few_positions_inside_matches() {
        const LARGE_WINDOW_BYTES: usize = 1 << 22;
        for (level, window_bytes, expected) in [
            (16, LARGE_WINDOW_BYTES, 16),
            (17, LARGE_WINDOW_BYTES, 16),
            (18, LARGE_WINDOW_BYTES, 1),
            (16, 256 * 1024, 1),
            (19, LARGE_WINDOW_BYTES, 1),
            (22, LARGE_WINDOW_BYTES, 1),
        ] {
            let parameters = preferred_parameters(level, None);
            let tables = StrategyTables::default();
            let parser = StrategyParser::new(b"", parameters, window_bytes, tables);
            let Engine::OptimalTree { tree, .. } = &parser.engine else {
                unreachable!("level {level} prices the matches of a tree");
            };
            let found = tree.insertion_stride();
            assert_eq!(found, expected, "level {level}, {window_bytes} bytes");
        }
    }

    /// The parse of `message` after `history`, from what `kept` holds of it, and the tables it leaves.
    fn parse_after_history(
        history: &Arc<IndexedHistory>,
        content: &[u8],
        message: &[u8],
        level: i32,
        kept: StrategyTables,
    ) -> (BlockParse, StrategyTables) {
        let input = [content, message].concat();
        let parameters = preferred_parameters(level, Some(HISTORY_SIZE_CLASS_BYTES));
        let mut parser =
            StrategyParser::with_indexed_history(&input, parameters, input.len(), kept, history);
        parser.index_history(content.len());
        let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
        let mut parse = BlockParse::default();
        parser.parse_block_into(content.len(), input.len(), &mut repeat_offsets, &mut parse);
        (parse, parser.into_tables())
    }

    /// The size every history of these tests is searched for: that of a dictionary.
    const HISTORY_SIZE_CLASS_BYTES: u64 = 100_000;
    /// A level that parses lazily over rows, and one that prices them and a table of short matches.
    const LEVELS_OF_ROWS: [i32; 2] = [8, 12];

    fn indexed(content: &[u8], level: i32) -> Arc<IndexedHistory> {
        let parameters = preferred_parameters(level, Some(HISTORY_SIZE_CLASS_BYTES));
        let tables = StrategyTables::default();
        let mut parser = StrategyParser::new(content, parameters, content.len(), tables);
        Arc::new(parser.index_settled_history(content.len()).unwrap())
    }

    #[test]
    fn passing_a_short_message_leaves_the_history_in_the_rows() {
        let content = text(90_000, 11);
        for level in LEVELS_OF_ROWS {
            let history = indexed(&content, level);
            let fresh = StrategyTables::default();
            let (_, left) = parse_after_history(&history, &content, &text(900, 12), level, fresh);
            assert!(std::ptr::eq(left.holds.as_ptr(), Arc::as_ptr(&history)));
            let IndexedStructure::Rows {
                rows,
                short_matches,
            } = &history.structure
            else {
                unreachable!("level {level} has rows");
            };
            assert!(left.rows.has_the_entries_of(rows), "level {level}");
            assert_eq!(left.short_matches, *short_matches, "level {level}");
        }
    }

    /// More positions than rows: to put them back would take longer than to copy the rows.
    #[test]
    fn breaking_a_long_message_leaves_no_history_behind() {
        let content = text(90_000, 11);
        let history = indexed(&content, 8);
        let fresh = StrategyTables::default();
        let (_, left) = parse_after_history(&history, &content, &text(20_000, 12), 8, fresh);
        assert_eq!(left.holds.strong_count(), 0);
    }

    /// A frame without a history leaves its own positions: the next message is not told otherwise.
    #[test]
    fn neutral_a_frame_without_a_history_leaves_none() {
        let content = text(90_000, 11);
        let history = indexed(&content, 8);
        let fresh = StrategyTables::default();
        let (_, left) = parse_after_history(&history, &content, &text(900, 12), 8, fresh);
        let (_, left) = parse_blocks(&text(5_000, 13), 8, left);
        assert_eq!(left.holds.strong_count(), 0);
    }

    /// Message after message, the rows are as the history left them: each parse is the one that a copy
    /// of the history gives.
    #[test]
    fn inverse_rows_put_back_give_the_parse_of_rows_copied() {
        let content = text(90_000, 11);
        for level in LEVELS_OF_ROWS {
            let history = indexed(&content, level);
            let mut kept = StrategyTables::default();
            for seed in 20..40 {
                let message = text(60 * usize::try_from(seed).unwrap(), seed);
                let (with_kept, left) =
                    parse_after_history(&history, &content, &message, level, kept);
                let fresh = StrategyTables::default();
                let (with_copy, _) =
                    parse_after_history(&history, &content, &message, level, fresh);
                assert_eq!(with_kept.sequences, with_copy.sequences, "level {level}");
                assert_eq!(with_kept.literals, with_copy.literals, "level {level}");
                kept = left;
            }
        }
    }

    /// The history does not live on for the tables' sake.
    #[test]
    fn derived_the_tables_do_not_keep_a_history_alive() {
        let content = text(90_000, 11);
        let history = indexed(&content, 8);
        let fresh = StrategyTables::default();
        let (_, left) = parse_after_history(&history, &content, &text(900, 12), 8, fresh);
        drop(history);
        assert!(left.holds.upgrade().is_none());
    }

    /// A block written without parsing (as an RLE block) is still indexed: the next
    /// block matches into it.
    #[test]
    fn inverse_a_skipped_block_is_matched_by_the_next_one() {
        let copy = text(40_000, 4);
        let mut input = copy.clone();
        input.extend_from_slice(&copy);
        for level in ONE_LEVEL_PER_STRATEGY {
            let parameters = level_parameters(level, Some(80_000));
            let mut parser =
                StrategyParser::new(&input, parameters, input.len(), StrategyTables::default());
            parser.skip_to(copy.len());
            let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
            let mut parse = BlockParse::default();
            parser.parse_block_into(copy.len(), input.len(), &mut repeat_offsets, &mut parse);
            assert!(
                parse.literals.len() < 100,
                "level {level}: {}",
                parse.literals.len()
            );
        }
    }

    /// Each block's literals and matches cover it exactly, and a parse is the same when
    /// run twice.
    #[test]
    fn derived_parses_cover_their_blocks_and_are_deterministic() {
        let input = text(260_000, 5);
        for level in ONE_LEVEL_PER_STRATEGY {
            let (parses, _) = parse_blocks(&input, level, StrategyTables::default());
            let (again, _) = parse_blocks(&input, level, StrategyTables::default());
            let mut covered = 0;
            for (parse, repeated) in parses.iter().zip(&again) {
                let matched: usize = parse
                    .sequences
                    .iter()
                    .map(|sequence| sequence.match_length as usize)
                    .sum();
                covered += matched + parse.literals.len();
                assert_eq!(parse.sequences, repeated.sequences, "level {level}");
            }
            assert_eq!(covered, input.len(), "level {level}");
        }
    }
}

/// Suspending, sliding and resuming a parser for the streaming writer.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod slide_tests {
    use super::{StrategyParser, StrategyTables};
    use crate::level_parameters::{LevelParameters, level_parameters};
    use crate::match_finder::{BlockParse, SlideError};
    use crate::sequences::{INITIAL_REPEAT_OFFSETS, resolve_offset};

    const BLOCK_BYTES: usize = 16 * 1024;
    const BLOCK_COUNT: usize = 4;
    const WINDOW_LOG: u32 = 12;
    const WINDOW_BYTES: usize = 1 << WINDOW_LOG;
    /// Levels of each searching strategy: greedy, lazy, lazy2, btlazy2, btopt, btultra,
    /// btultra2.
    const ONE_LEVEL_PER_STRATEGY: [i32; 7] = [5, 6, 9, 13, 16, 18, 19];

    /// The level's row with a small window and tables, so that a slide of a few rings
    /// leaves every later block's window in the buffer.
    fn small_window_parameters(level: i32) -> LevelParameters {
        let parameters = level_parameters(level, None);
        let tree_slack = u32::from(parameters.uses_binary_tree());
        LevelParameters {
            window_log: WINDOW_LOG,
            hash_log: WINDOW_LOG,
            chain_log: WINDOW_LOG + tree_slack,
            ..parameters
        }
    }

    /// Lines of numbered records: matches at many distances.
    fn records(byte_count: usize) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(byte_count + 64);
        let mut index: u64 = 0;
        while bytes.len() < byte_count {
            let line = format!(
                "row {} col {}: value {}\n",
                index % 37,
                index % 11,
                index * 13 % 97
            );
            bytes.extend_from_slice(line.as_bytes());
            index += 1;
        }
        bytes.truncate(byte_count);
        bytes
    }

    fn parse_block(
        parser: &mut StrategyParser<'_>,
        start: usize,
        repeat_offsets: &mut [u32; 3],
    ) -> BlockParse {
        let mut parse = BlockParse::default();
        parser.parse_block_into(start, start + BLOCK_BYTES, repeat_offsets, &mut parse);
        parse
    }

    fn one_shot(input: &[u8], level: i32) -> Vec<BlockParse> {
        let parameters = small_window_parameters(level);
        let mut parser =
            StrategyParser::new(input, parameters, WINDOW_BYTES, StrategyTables::default());
        let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
        (0..BLOCK_COUNT)
            .map(|block| parse_block(&mut parser, block * BLOCK_BYTES, &mut repeat_offsets))
            .collect()
    }

    /// Two blocks over the whole buffer, then a slide of `removed_bytes`, then the last
    /// two blocks over the buffer without them.
    fn streamed(input: &[u8], level: i32, removed_bytes: usize) -> Vec<BlockParse> {
        let parameters = small_window_parameters(level);
        let mut parser =
            StrategyParser::new(input, parameters, WINDOW_BYTES, StrategyTables::default());
        let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
        let mut block_parses = vec![
            parse_block(&mut parser, 0, &mut repeat_offsets),
            parse_block(&mut parser, BLOCK_BYTES, &mut repeat_offsets),
        ];
        parser.slide(removed_bytes).unwrap();
        let suspended = parser.suspend();
        let mut resumed = StrategyParser::resume(&input[removed_bytes..], suspended);
        for block in 2..BLOCK_COUNT {
            let start = block * BLOCK_BYTES - removed_bytes;
            block_parses.push(parse_block(&mut resumed, start, &mut repeat_offsets));
        }
        block_parses
    }

    fn same_parses(first: &[BlockParse], second: &[BlockParse]) -> bool {
        first.len() == second.len()
            && first.iter().zip(second).all(|(one, other)| {
                one.sequences == other.sequences && one.literals == other.literals
            })
    }

    /// Rows have no ring (any slide keeps them in place); the tree's ring is half its
    /// slots. Changed with the rows of the lazy levels, which replaced hash chains whose
    /// ring was the chain's.
    #[test]
    fn passing_rows_have_no_ring_and_the_tree_half_its_slots() {
        let input = records(BLOCK_BYTES * BLOCK_COUNT);
        for level in ONE_LEVEL_PER_STRATEGY {
            let parameters = small_window_parameters(level);
            let parser =
                StrategyParser::new(&input, parameters, WINDOW_BYTES, StrategyTables::default());
            let expected = if parameters.uses_binary_tree() {
                WINDOW_BYTES
            } else {
                1
            };
            assert_eq!(parser.ring_positions(), expected, "level {level}");
        }
    }

    #[test]
    fn breaking_a_slide_off_the_ring_is_refused_and_the_parse_goes_on_as_one_shot() {
        let input = records(BLOCK_BYTES * BLOCK_COUNT);
        let parameters = small_window_parameters(19);
        let mut parser =
            StrategyParser::new(&input, parameters, WINDOW_BYTES, StrategyTables::default());
        let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
        let mut block_parses = vec![parse_block(&mut parser, 0, &mut repeat_offsets)];
        assert_eq!(
            parser.slide(WINDOW_BYTES + 1),
            Err(SlideError::NotRingAligned {
                removed_bytes: WINDOW_BYTES + 1,
                ring_positions: WINDOW_BYTES,
            })
        );
        for block in 1..BLOCK_COUNT {
            block_parses.push(parse_block(
                &mut parser,
                block * BLOCK_BYTES,
                &mut repeat_offsets,
            ));
        }
        assert!(same_parses(&block_parses, &one_shot(&input, 19)));
    }

    /// Suspending and resuming over the same buffer, with no slide, changes nothing.
    #[test]
    fn neutral_a_resume_without_a_slide_is_the_one_shot_parse() {
        let input = records(BLOCK_BYTES * BLOCK_COUNT);
        for level in ONE_LEVEL_PER_STRATEGY {
            assert!(
                same_parses(&streamed(&input, level, 0), &one_shot(&input, level)),
                "level {level}"
            );
        }
    }

    /// Slid by a few rings, suspended and resumed over the shorter buffer, every strategy
    /// parses the later blocks as in one shot (its statistics and its count of blocks carried
    /// over).
    #[test]
    fn inverse_slid_and_resumed_parsers_give_the_one_shot_parse() {
        let input = records(BLOCK_BYTES * BLOCK_COUNT);
        for level in ONE_LEVEL_PER_STRATEGY {
            let expected = one_shot(&input, level);
            for rings in [1, 4, 6] {
                let removed = rings * WINDOW_BYTES;
                assert!(
                    same_parses(&streamed(&input, level, removed), &expected),
                    "level {level}"
                );
            }
        }
    }

    /// The streamed parses, replayed across the slide as the decoder would, give the
    /// input back.
    #[test]
    fn derived_streamed_parses_replay_to_the_input() {
        let input = records(BLOCK_BYTES * BLOCK_COUNT);
        let parses = streamed(&input, 16, 6 * WINDOW_BYTES);
        let mut output = Vec::new();
        let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
        for parse in &parses {
            let mut literals = parse.literals.iter().copied();
            for sequence in &parse.sequences {
                output.extend(literals.by_ref().take(sequence.literals_length as usize));
                let offset = resolve_offset(
                    sequence.offset_value,
                    sequence.literals_length,
                    &mut repeat_offsets,
                )
                .unwrap() as usize;
                for _ in 0..sequence.match_length {
                    output.push(output[output.len() - offset]);
                }
            }
            output.extend(literals);
        }
        assert_eq!(output, input);
    }
}

/// The far matches beside a structure that finds one near match, wherever it is asked.
#[cfg(test)]
mod far_match_tests {
    use super::WithFarMatches;
    use crate::long_distance::FarMatch;
    use crate::match_finder::{FoundMatch, MatchCollector};

    /// Finds one match, at `near_start`, and keeps the positions it was asked about.
    struct OneNearMatch {
        near_start: usize,
        near: FoundMatch,
        asked: Vec<usize>,
        left_out_before: usize,
    }

    impl MatchCollector for OneNearMatch {
        fn collect_matches(
            &mut self,
            position: usize,
            _longest_allowed: usize,
            found: &mut Vec<FoundMatch>,
        ) -> usize {
            self.asked.push(position);
            if position != self.near_start {
                return 0;
            }
            found.push(self.near);
            self.near.length as usize
        }

        fn pass_unmatched(&mut self, position: usize, end: usize, _last_matched: usize) -> usize {
            if position <= self.near_start {
                self.near_start.min(end)
            } else {
                end
            }
        }

        fn leave_out_before(&mut self, position: usize) {
            self.left_out_before = position;
        }
    }

    const FAR: FarMatch = FarMatch {
        start: 100,
        length: 80,
        offset: 9_000,
    };
    const BLOCK_END: usize = 1_000;

    fn near_match(near_start: usize, length: u32) -> OneNearMatch {
        OneNearMatch {
            near_start,
            near: FoundMatch { length, offset: 7 },
            asked: Vec::new(),
            left_out_before: 0,
        }
    }

    /// The lengths and offsets found at `position`.
    fn found_at(finder: &mut OneNearMatch, position: usize) -> Vec<(u32, u32)> {
        let mut both = WithFarMatches {
            finder,
            far_matches: &[FAR],
            passed_to: 0,
        };
        let mut found = Vec::new();
        let longest = both.collect_matches(position, BLOCK_END - position, &mut found);
        let last_length = found.last().map_or(0, |last| last.length as usize);
        assert_eq!(longest, last_length);
        found
            .iter()
            .map(|found| (found.length, found.offset))
            .collect()
    }

    #[test]
    fn passing_a_far_match_is_offered_from_each_of_its_positions() {
        let mut finder = near_match(500, 10);
        assert_eq!(found_at(&mut finder, 100), [(80, 9_000)]);
        assert_eq!(found_at(&mut finder, 130), [(50, 9_000)]);
        assert_eq!(found_at(&mut finder, 179), [(1, 9_000)]);
    }

    #[test]
    fn breaking_a_far_match_is_never_offered_outside_itself() {
        let mut finder = near_match(500, 10);
        assert_eq!(found_at(&mut finder, 99), []);
        assert_eq!(found_at(&mut finder, 180), []);
        assert_eq!(found_at(&mut finder, 500), [(10, 7)]);
    }

    /// A near match as long costs less: the far one is not put after it.
    #[test]
    fn neutral_a_near_match_as_long_is_kept_alone() {
        assert_eq!(found_at(&mut near_match(120, 60), 120), [(60, 7)]);
        assert_eq!(found_at(&mut near_match(120, 61), 120), [(61, 7)]);
        assert_eq!(
            found_at(&mut near_match(120, 59), 120),
            [(59, 7), (60, 9_000)]
        );
    }

    /// The passage stops at the first match of either kind.
    #[test]
    fn inverse_no_match_is_passed_over() {
        for (near_start, expected) in [(500, 100), (40, 40), (100, 100)] {
            let mut finder = near_match(near_start, 10);
            let mut both = WithFarMatches {
                finder: &mut finder,
                far_matches: &[FAR],
                passed_to: 0,
            };
            assert_eq!(both.pass_unmatched(0, BLOCK_END, 0), expected);
        }
    }

    /// What the structure has passed over is not asked of it again, and it is told what a far
    /// match covered.
    #[test]
    fn derived_the_structure_never_goes_back() {
        let mut finder = near_match(500, 10);
        let mut both = WithFarMatches {
            finder: &mut finder,
            far_matches: &[FAR],
            passed_to: 0,
        };
        assert_eq!(both.pass_unmatched(0, BLOCK_END, 0), 100);
        assert_eq!(both.collect_matches(100, 900, &mut Vec::new()), 80);
        assert_eq!(both.pass_unmatched(180, BLOCK_END, 100), 500);
        assert_eq!(both.collect_matches(500, 500, &mut Vec::new()), 10);
        assert_eq!(finder.asked, [500]);
        assert_eq!(finder.left_out_before, 500);
    }
}
