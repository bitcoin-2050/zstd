// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The binary tree match finder of the strongest levels (`btlazy2`, `btopt`, `btultra`,
//! `btultra2`: levels 13 to 22 on large inputs).
//!
//! Sources of the idea (no code was copied): T. Bell and D. Kulp, "Longest-match
//! string searching for Ziv-Lempel compression", Software: Practice and Experience
//! 23(7), 1993 (a binary search tree of the window's suffixes); the "bt4" match finder of
//! Igor Pavlov's LZMA SDK as its documentation describes it (a hash of the first bytes
//! picks a tree, each position is inserted at the root, the walk that inserts it also
//! returns its matches, shortest first, and a small direct table serves the 3-byte
//! matches); the C library's documentation of its parameters (`zstd@5a241e6
//! lib/zstd.h`, lines 531-560: `chainLog` sizes this "multi-probe search table",
//! `searchLog` bounds the attempts, `targetLength` is the length "good enough to stop
//! search").
//!
//! Each hash bucket heads a binary search tree of the earlier positions whose first bytes hash
//! there, ordered by their suffixes. Inserting a position walks down from the root. Each node
//! met is compared with the new suffix, skipping the bytes that both bounds of the walk already
//! share with it; the node goes to the side it sorts on, and the walk goes on into its subtree
//! on the new suffix's side. The nodes met are the earlier suffixes closest to the new one, so
//! each match found is longer than the one before. The walk stops after `2^search_log` nodes,
//! at a node outside the window, at the first node older than the tree's ring (compared, but
//! its children are lost), or at a match of the stopping length, where the new position takes
//! that node's place: the node's children become its own, ordered the same way over the bytes
//! compared.
//!
//! Every position is inserted, even inside long matches (leaving those out kept only the oldest
//! copy of repeated content in the tree, which then fell out of the tree's reach: `xml` of the
//! Silesia corpus 36 % larger at levels 13 and 16 than with every position inserted, for no time
//! saved), with two exceptions.
//!
//! The inside of a run, where the input repeats itself: a stretch of zeros, or a column of a table
//! whose value stays. Its suffixes sort one after the other, and the trees they make are lists:
//! each walk goes down one run after another and ends for want of steps, far from what follows
//! the run. The C library passes over them from nine bytes on (`zstd@1.6.0
//! lib/compress/zstd_opt.c`, `ZSTD_insertBt1`, `matchEndIdx - (curr + 8)`), and gives up their
//! matches. Here the price search gets them from the run's end ([`PassedRun`]).
//!
//! The inside of a match taken whole, at the levels whose walks are short: see
//! [`BinaryTree::inserting_one_in`].

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::match_finder::{
    FoundMatch, LongestMatchSearch, MatchCollector, NO_POSITION, PassedRun, SlideError,
    check_slide, common_length, slide_positions, word_at,
};
use crate::short_matches::{
    SHORT_MATCH_BYTES, ShortSearch, nearest_short_match, replace_head, short_buckets,
};
use crate::tree_walk::{LANES, NOTHING, OverlappingCopy, SideBySide, WalkLimits, WalkStart};

/// A 64-bit odd multiplier with well-mixed bits (the 64-bit golden ratio), for hashing.
const HASH_MULTIPLIER: u64 = 0x9E37_79B9_7F4A_7C15;
const BYTES_PER_WORD: usize = 8;
/// The tree hashes 4 to 6 bytes: a shortest match of 3 is served by the direct table,
/// and the C library documents 6 as the largest effective shortest match of its
/// strategies above `fast` (`lib/zstd.h`, `ZSTD_c_minMatch`).
const SMALLEST_TREE_HASH_BYTES: usize = 4;
const LARGEST_TREE_HASH_BYTES: usize = 6;
/// A position is not passed over if less than this is left of its run after the copy a period later:
/// the last positions of a run are those whose suffix says what follows it.
const RUN_TAIL_BYTES: usize = BYTES_PER_WORD;
/// The shortest run passed over where no match is asked for (its bytes past its period).
const SHORTEST_RUN_NOT_INSERTED: usize = 32;
/// The shortest run passed over where matches are asked for, whatever the walks cost. In a shorter one,
/// searching each position finds copies of the same length followed by the same bytes, which its end
/// alone does not always find: 1 to 8 % on columns of small numbers.
const SHORTEST_RUN_NOT_SEARCHED: usize = 128;
/// A run is passed over, however short, when a walk in it has this many steps left or fewer: always at
/// the levels whose walks are short, and at the others once a walk has gone down many runs.
const STEPS_LEFT_BY_A_USEFUL_WALK: u32 = 64;
/// A run is not measured past this many bytes, a block: the next one goes on.
const LONGEST_RUN_MEASURED: usize = 1 << 17;

/// How the tree searches (set by the level).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BinaryTreeParameters {
    /// Bits of the hash table index.
    pub(crate) hash_log: u32,
    /// Bits of the tree's slots: two per position, so `2^(tree_log - 1)` positions.
    pub(crate) tree_log: u32,
    /// Nodes visited per insertion, at most.
    pub(crate) search_depth: u32,
    /// The shortest match reported (3 to 6).
    pub(crate) min_match: usize,
    /// A match this long stops the walk; it is then measured to its full length.
    pub(crate) stopping_length: usize,
    /// Largest distance back.
    pub(crate) window_bytes: usize,
}

/// The tables of the tree, kept from frame to frame by a compressor so that they are
/// allocated once.
#[derive(Debug, Default, Clone)]
pub(crate) struct BinaryTreeTables {
    head: Vec<u32>,
    tree: Vec<u32>,
    three_byte_head: Vec<u32>,
}

impl BinaryTreeTables {
    /// Takes the content of `other`, keeping its own allocations.
    pub(crate) fn copy_from(&mut self, other: &BinaryTreeTables) {
        self.head.clone_from(&other.head);
        self.tree.clone_from(&other.tree);
        self.three_byte_head.clone_from(&other.three_byte_head);
    }
}

/// A tree over one frame's input.
pub(crate) struct BinaryTree<'input> {
    input: &'input [u8],
    parameters: BinaryTreeParameters,
    head: Vec<u32>,
    tree: Vec<u32>,
    three_byte_head: Vec<u32>,
    /// Keeps a position's index among the tree's positions.
    position_mask: usize,
    /// How far back a match may be: the window.
    window_bytes: usize,
    /// Bytes the tree hashes.
    hashed_bytes: usize,
    next_to_insert: usize,
    /// Of the positions whose matches nobody asks for, one in this many goes in.
    insertion_stride: usize,
    /// The last run passed over where matches were asked for.
    passed_run: Option<PassedRun>,
    /// The positions last inserted together, whose matches are not all asked for yet.
    group: Group,
}

/// Neighbouring positions inserted together, their walks side by side, one lane each.
struct Group {
    first: usize,
    /// From one position to the next.
    stride: usize,
    /// Boxed: five kilobytes, in an engine that each message moves around, whatever its level.
    walks: Box<SideBySide>,
}

impl Group {
    fn empty() -> Group {
        Group {
            first: 0,
            stride: 1,
            walks: Box::new(SideBySide::IDLE),
        }
    }

    fn start_at(&mut self, first: usize, stride: usize) {
        self.first = first;
        self.stride = stride;
        self.walks.clear();
    }

    /// The lane of `position`, if it is one of the group's. Where matches are asked for, a lane is for
    /// each position.
    #[inline]
    fn lane_of(&self, position: usize) -> Option<usize> {
        let lane = position.wrapping_sub(self.first);
        (lane < self.walks.count()).then_some(lane)
    }

    /// Whether `position`, one already inserted, went in with the group.
    #[inline]
    fn holds(&self, position: usize) -> bool {
        position.wrapping_sub(self.first) < self.walks.count() * self.stride
    }
}

impl<'input> BinaryTree<'input> {
    /// A tree for one frame over `tables`, emptied and sized for it.
    pub(crate) fn with_tables(
        input: &'input [u8],
        parameters: BinaryTreeParameters,
        tables: BinaryTreeTables,
    ) -> BinaryTree<'input> {
        let emptied = emptied_tables(parameters, tables);
        BinaryTree::over_tables(input, parameters, emptied, 0)
    }

    /// A tree over `tables` as they are, `next_to_insert` the first position not yet
    /// inserted: nothing is allocated nor filled.
    fn over_tables(
        input: &'input [u8],
        parameters: BinaryTreeParameters,
        tables: BinaryTreeTables,
        next_to_insert: usize,
    ) -> BinaryTree<'input> {
        let tree_positions = tree_positions(parameters);
        let hashed_bytes = parameters
            .min_match
            .clamp(SMALLEST_TREE_HASH_BYTES, LARGEST_TREE_HASH_BYTES);
        BinaryTree {
            input,
            parameters,
            head: tables.head,
            tree: tables.tree,
            three_byte_head: tables.three_byte_head,
            position_mask: tree_positions - 1,
            window_bytes: parameters.window_bytes,
            hashed_bytes,
            next_to_insert,
            insertion_stride: 1,
            passed_run: None,
            group: Group::empty(),
        }
    }

    /// The same tree, in which one in `insertion_stride` goes of the positions whose matches nobody asks
    /// for: those inside a match taken whole, half of the walks of a file full of matches.
    ///
    /// A later copy meets one of them within its first bytes, and the match found there is extended back
    /// ([`MatchCollector::holds_one_byte_before`]). All of them, with walks a quarter as long, took as much
    /// time and cut the tree where each walk ended: a pattern that comes back every kilobyte was 2.6 times
    /// as large as from the C library.
    pub(crate) fn inserting_one_in(self, insertion_stride: usize) -> BinaryTree<'input> {
        BinaryTree {
            insertion_stride: insertion_stride.max(1),
            ..self
        }
    }

    #[cfg(test)]
    pub(crate) fn insertion_stride(&self) -> usize {
        self.insertion_stride
    }

    /// Gives the tables back for the next frame.
    pub(crate) fn into_tables(self) -> BinaryTreeTables {
        BinaryTreeTables {
            head: self.head,
            tree: self.tree,
            three_byte_head: self.three_byte_head,
        }
    }

    /// A tree over a new buffer, keeping the tables of an earlier one already slid to it, with
    /// `next_to_insert` the first position not yet inserted. Tables that do not have the
    /// parameters' sizes (not slid from this tree) are emptied and sized as new.
    pub(crate) fn resume(
        input: &'input [u8],
        parameters: BinaryTreeParameters,
        tables: BinaryTreeTables,
        next_to_insert: usize,
    ) -> BinaryTree<'input> {
        let has_parameters_sizes = tables.head.len() == 1 << parameters.hash_log
            && tables.tree.len() == 2 * tree_positions(parameters)
            && tables.three_byte_head.len() == three_byte_buckets(parameters);
        if !has_parameters_sizes {
            return BinaryTree::with_tables(input, parameters, tables);
        }
        BinaryTree::over_tables(input, parameters, tables, next_to_insert)
    }

    /// Moves every inserted position `removed_bytes` down, the buffer having dropped its first
    /// `removed_bytes` bytes.
    ///
    /// # Errors
    ///
    /// [`SlideError`] when the amount is not a multiple of the tree's positions, or
    /// passes the positions inserted; nothing is changed then.
    pub(crate) fn slide(&mut self, removed_bytes: usize) -> Result<(), SlideError> {
        check_slide(removed_bytes, self.position_mask + 1, self.next_to_insert)?;
        slide_positions(&mut self.head, removed_bytes);
        slide_positions(&mut self.tree, removed_bytes);
        slide_positions(&mut self.three_byte_head, removed_bytes);
        self.next_to_insert -= removed_bytes;
        // Their positions are the old ones.
        self.group.start_at(self.next_to_insert, 1);
        self.passed_run = None;
        Ok(())
    }

    /// The first position not yet inserted.
    pub(crate) fn next_to_insert(&self) -> usize {
        self.next_to_insert
    }

    /// Positions of the tree's ring: a slide moves by a multiple of it.
    pub(crate) fn ring_positions(&self) -> usize {
        self.position_mask + 1
    }

    /// Inserts the positions before `position` not yet inserted, then `position`, and
    /// appends its matches to `found`: each at least the shortest match, each longer than
    /// the one before, none longer than `longest_allowed`. Returns the longest.
    pub(crate) fn collect_matches(
        &mut self,
        position: usize,
        longest_allowed: usize,
        found: &mut Vec<FoundMatch>,
    ) -> Option<FoundMatch> {
        let lane = self.lane_at(position, longest_allowed)?;
        let matches = self.group.walks.matches(lane)?;
        let extended = self.extended_past_stop(position, matches.longest(), longest_allowed)?;
        matches.append_to(found);
        if let Some(last) = found.last_mut() {
            *last = extended;
        }
        Some(extended)
    }

    /// The longest match at `position` (inserting it and the positions before it), at
    /// least the shortest match and at most `longest_allowed` long.
    pub(crate) fn best_match(
        &mut self,
        position: usize,
        longest_allowed: usize,
    ) -> Option<FoundMatch> {
        let lane = self.lane_at(position, longest_allowed)?;
        let longest = self.group.walks.matches(lane)?.longest();
        self.extended_past_stop(position, longest, longest_allowed)
    }

    /// The lane that holds the matches of `position`: of the current group if it is there
    /// already, else of a new one from it on, the positions before it inserted first. `None`
    /// within a periodic run, whose positions are not inserted, and without eight readable
    /// bytes.
    #[inline]
    fn lane_at(&mut self, position: usize, longest_allowed: usize) -> Option<usize> {
        if let Some(lane) = self.group.lane_of(position) {
            return Some(lane);
        }
        self.insert_up_to(position);
        if position < self.next_to_insert {
            return None;
        }
        self.insert_group::<true>(position, position + longest_allowed, 1);
        self.group.lane_of(position)
    }

    /// Inserts every position before `end` not yet inserted. No match is wanted there: the
    /// walks only order the tree (a run of zeros measured to the input's end at every position
    /// made 8 MiB of zeros take 9 s at level 19).
    #[inline]
    pub(crate) fn insert_up_to(&mut self, end: usize) {
        if self.next_to_insert < end {
            self.insert_one_in(self.insertion_stride, end);
        }
    }

    /// Leaves out for good the positions before `position` not yet inserted, but for the last
    /// [`INSERTED_BEFORE_A_SEARCH`]. No node leads to them: the tree is one that never saw them.
    pub(crate) fn leave_out_before(&mut self, position: usize) {
        let first_kept = position.saturating_sub(INSERTED_BEFORE_A_SEARCH);
        if self.next_to_insert < first_kept {
            self.next_to_insert = first_kept;
            self.group.start_at(first_kept, 1);
        }
    }

    /// Inserts the positions of a history before `history_end`: a whole message will ask for them.
    pub(crate) fn insert_history_up_to(&mut self, history_end: usize) {
        if self.next_to_insert < history_end {
            self.insert_one_in(1, history_end);
        }
    }

    /// Inserts one in `stride` of the positions before `end` not yet inserted.
    #[inline(never)]
    fn insert_one_in(&mut self, stride: usize, end: usize) {
        let hashable_end = self.input.len().saturating_sub(BYTES_PER_WORD - 1);
        let last_end = end.min(hashable_end);
        while self.next_to_insert < last_end {
            self.insert_group::<false>(self.next_to_insert, last_end, stride);
            // The last step may go past the end, which is asked for next.
            self.next_to_insert = self.next_to_insert.min(last_end);
        }
        // Their matches were not kept.
        self.group.start_at(end, 1);
    }

    /// Inserts the positions of the history before `history_end` that the bytes after it cannot
    /// move: a suffix is ordered by its first bytes, up to the stopping length. They go in by
    /// whole groups, those [`Self::insert_up_to`] makes: called after, it goes on to the same
    /// tree as if it had inserted them all.
    pub(crate) fn insert_settled(&mut self, history_end: usize) {
        let bytes_ahead = LANES.saturating_add(self.parameters.stopping_length);
        let settled_end = history_end.saturating_sub(bytes_ahead);
        while self.next_to_insert < settled_end {
            self.insert_group::<false>(self.next_to_insert, history_end, 1);
        }
        // Their matches were not kept.
        self.group.start_at(self.next_to_insert, 1);
    }

    /// A copy of its tables.
    pub(crate) fn copied_tables(&self) -> BinaryTreeTables {
        BinaryTreeTables {
            head: self.head.clone(),
            tree: self.tree.clone(),
            three_byte_head: self.three_byte_head.clone(),
        }
    }

    /// The longest match, measured past the stopping length when the walk stopped
    /// there; `None` when it is shorter than the shortest match.
    fn extended_past_stop(
        &self,
        position: usize,
        longest: FoundMatch,
        longest_allowed: usize,
    ) -> Option<FoundMatch> {
        let length = longest.length as usize;
        if length < self.parameters.min_match {
            return None;
        }
        if length < self.parameters.stopping_length.min(longest_allowed) {
            return Some(longest);
        }
        let earlier = position.checked_sub(longest.offset as usize)?;
        let full_length = common_length(self.input, earlier, position, longest_allowed);
        Some(FoundMatch {
            length: u32::try_from(full_length).unwrap_or(longest.length),
            ..longest
        })
    }

    /// Inserts `first` (which must be the next one) and every `stride`-th position after it, before
    /// `end`, as long as their walks can go side by side; if `KEEPS_MATCHES`, with their matches, none
    /// past `end`. A position without eight readable bytes is left for later: in a streamed
    /// input, the next buffer may complete it.
    ///
    /// The positions after `first` may be inserted for nothing: a match taken whole, or a run, passes
    /// over them. The tree is as good with them.
    fn insert_group<const KEEPS_MATCHES: bool>(&mut self, first: usize, end: usize, stride: usize) {
        self.group.start_at(first, stride);
        let limits = WalkLimits {
            position_mask: self.position_mask,
            window_bytes: self.window_bytes,
            search_depth: self.parameters.search_depth,
            min_match: self.parameters.min_match,
            stopping_length: self.parameters.stopping_length,
            matches_end: end,
            oldest_in_ring: 0,
        };
        // A group takes a small part of the ring at most.
        let most_positions = LANES.min(self.ring_positions() / 2).max(1);
        let mut position = first;
        while position < end.min(first + most_positions * stride) {
            let Some(root) = self.take_root(position) else {
                break;
            };
            let start = WalkStart {
                position: u32::try_from(position).unwrap_or(NO_POSITION),
                root,
                short: self.probe_three_bytes::<KEEPS_MATCHES>(position, end - position),
            };
            self.group.walks.add(start, &limits, &mut self.tree);
            position += stride;
        }
        if position > first {
            self.next_to_insert = self.next_to_insert.max(position);
        }
        self.group
            .walks
            .run::<KEEPS_MATCHES>(&limits, self.input, &mut self.tree);
        if self.group.walks.has_overlapping_copy()
            && let Some(run) = self.run_met(end)
        {
            self.pass_over::<KEEPS_MATCHES>(run);
        }
    }

    /// The run that the walks of the group met, the one that ends last if there are several, up to
    /// `end`. Its first position is the next one to insert.
    fn run_met(&self, end: usize) -> Option<PassedRun> {
        let copy = self.group.walks.most_overlapping_copy()?;
        let OverlappingCopy {
            position, offset, ..
        } = copy;
        let is_longer_than_compared = copy.length >= self.parameters.stopping_length;
        let length = if is_longer_than_compared {
            let earlier = position - offset;
            common_length(self.input, earlier, position, LONGEST_RUN_MEASURED)
        } else {
            copy.length
        };
        let run_end = end.min(position + length);
        Some(PassedRun {
            first: self.next_to_insert,
            tail_start: run_end.checked_sub(offset + RUN_TAIL_BYTES)?,
            end: run_end,
            period: offset,
        })
    }

    /// Passes over the inside of `run`, if it is long enough. Its last positions, one period of them
    /// each followed by [`RUN_TAIL_BYTES`] of the run, are left to insert.
    fn pass_over<const KEEPS_MATCHES: bool>(&mut self, run: PassedRun) {
        let passed_bytes = run.tail_start.saturating_sub(run.first);
        let shortest = if !KEEPS_MATCHES {
            SHORTEST_RUN_NOT_INSERTED
        } else if self.group.walks.fewest_steps_left() <= STEPS_LEFT_BY_A_USEFUL_WALK {
            1
        } else {
            SHORTEST_RUN_NOT_SEARCHED
        };
        if passed_bytes < shortest {
            return;
        }
        self.next_to_insert = run.tail_start;
        if KEEPS_MATCHES {
            self.passed_run = Some(run);
        }
    }

    /// Makes `position` the root of its bucket's tree, and returns the root before it. `None`
    /// without eight readable bytes, or when that root is in the group too: two walks of a
    /// group are never in the same tree.
    #[inline]
    fn take_root(&mut self, position: usize) -> Option<u32> {
        let bucket = self.hash_at(position)?;
        let root = self.head.get_mut(bucket)?;
        if self.group.holds(*root as usize) {
            return None;
        }
        let latest = u32::try_from(position).ok()?;
        Some(core::mem::replace(root, latest))
    }

    /// The match with the latest earlier position of the same 3 bytes, if near enough and
    /// shorter than the tree's hashed bytes, and makes `position` the latest.
    #[inline]
    fn probe_three_bytes<const KEEPS_MATCHES: bool>(
        &mut self,
        position: usize,
        longest_allowed: usize,
    ) -> FoundMatch {
        if self.three_byte_head.is_empty() {
            return NOTHING;
        }
        if !KEEPS_MATCHES {
            if let Some(word) = word_at(self.input, position) {
                replace_head(&mut self.three_byte_head, word, position);
            }
            return NOTHING;
        }
        let search = ShortSearch {
            input: self.input,
            position,
            window_bytes: self.window_bytes,
            longest_allowed,
            too_long: self.hashed_bytes,
        };
        nearest_short_match(&mut self.three_byte_head, search)
    }

    /// The bucket of the tree's hashed bytes at `position` (the eight bytes there are
    /// read, the extra ones shifted out); `None` without eight readable bytes.
    fn hash_at(&self, position: usize) -> Option<usize> {
        hash_of(
            self.input,
            position,
            self.hashed_bytes,
            self.parameters.hash_log,
        )
    }
}

impl MatchCollector for BinaryTree<'_> {
    #[inline]
    fn collect_matches(
        &mut self,
        position: usize,
        longest_allowed: usize,
        found: &mut Vec<FoundMatch>,
    ) -> usize {
        let longest = BinaryTree::collect_matches(self, position, longest_allowed, found);
        longest.map_or(0, |longest| longest.length as usize)
    }

    /// The positions whose walk, or whose empty tree, gave no match: all are inserted, a
    /// tree must take every position in.
    #[inline]
    fn pass_unmatched(&mut self, position: usize, end: usize, _last_matched: usize) -> usize {
        let mut position = position;
        while position < end {
            let Some(lane) = self.lane_at(position, end - position) else {
                return position;
            };
            if let Some(matched) = self.group.walks.first_matched_from(lane) {
                return self.group.first + matched;
            }
            position = self.group.first + self.group.walks.count();
        }
        end
    }

    fn leave_out_before(&mut self, position: usize) {
        BinaryTree::leave_out_before(self, position);
    }

    fn passed_run(&self, position: usize) -> Option<PassedRun> {
        let is_inside = |run: &PassedRun| (run.first..run.tail_start).contains(&position);
        self.passed_run.filter(is_inside)
    }

    #[inline]
    fn is_to_extend_back(&self) -> bool {
        self.insertion_stride > 1
    }

    #[inline]
    fn holds_one_byte_before(&self, position: usize, offset: u32) -> bool {
        let before = position.checked_sub(1).and_then(|before| {
            let earlier = before.checked_sub(offset as usize)?;
            Some(self.input.get(before)? == self.input.get(earlier)?)
        });
        before.unwrap_or(false)
    }
}

impl LongestMatchSearch for BinaryTree<'_> {
    fn insert_up_to(&mut self, end: usize) {
        BinaryTree::insert_up_to(self, end);
    }

    fn best_match(&mut self, position: usize, longest_allowed: usize) -> Option<FoundMatch> {
        BinaryTree::best_match(self, position, longest_allowed)
    }
}

/// Positions the tree's ring holds: two slots each in `2^tree_log` slots.
fn tree_positions(parameters: BinaryTreeParameters) -> usize {
    1_usize << parameters.tree_log.saturating_sub(1)
}

/// Buckets of the 3-byte table: none unless the level asks for 3-byte matches.
fn three_byte_buckets(parameters: BinaryTreeParameters) -> usize {
    if parameters.min_match == SHORT_MATCH_BYTES {
        short_buckets(parameters.window_bytes)
    } else {
        0
    }
}

/// `tables` emptied and sized for `parameters`, their allocations kept.
fn emptied_tables(parameters: BinaryTreeParameters, tables: BinaryTreeTables) -> BinaryTreeTables {
    let BinaryTreeTables {
        mut head,
        mut tree,
        mut three_byte_head,
    } = tables;
    head.clear();
    head.resize(1 << parameters.hash_log, NO_POSITION);
    tree.clear();
    tree.resize(2 * tree_positions(parameters), NO_POSITION);
    three_byte_head.clear();
    three_byte_head.resize(three_byte_buckets(parameters), NO_POSITION);
    BinaryTreeTables {
        head,
        tree,
        three_byte_head,
    }
}

/// The positions inserted at the end of what [`BinaryTree::leave_out_before`] leaves out: what
/// follows a far match often goes on repeating what is near.
const INSERTED_BEFORE_A_SEARCH: usize = 1 << 12;

/// The multiplicative hash of the `hashed_bytes` first bytes at `position`, on
/// `hash_log` bits.
fn hash_of(input: &[u8], position: usize, hashed_bytes: usize, hash_log: u32) -> Option<usize> {
    let word = word_at(input, position)?;
    let kept_bits = u32::try_from(8 * hashed_bytes).ok()?;
    let key = word << (u64::BITS - kept_bits);
    let mixed = key.wrapping_mul(HASH_MULTIPLIER);
    usize::try_from(mixed >> (u64::BITS - hash_log)).ok()
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod tests {
    use std::hash::{DefaultHasher, Hash as _, Hasher as _};

    use super::{BinaryTree, BinaryTreeParameters, BinaryTreeTables, FoundMatch};
    use crate::match_finder::{MatchCollector, NO_POSITION, offset_code};
    use crate::tree_walk::PositionMatches;

    /// `SplitMix64`'s output function (Steele, Lea, Flood, OOPSLA 2014): well-mixed words.
    fn split_mix(index: u64) -> u64 {
        let mut mixed = index.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^ (mixed >> 31)
    }

    /// Words drawn from a small vocabulary: many matches of every length.
    fn text(length: usize, seed: u64) -> Vec<u8> {
        let words: [&[u8]; 8] = [
            b"the ",
            b"tree ",
            b"of ",
            b"suffixes ",
            b"orders ",
            b"each ",
            b"match ",
            b"a ",
        ];
        let mut bytes = Vec::with_capacity(length + 16);
        let mut index = 0;
        while bytes.len() < length {
            let word = words[usize::try_from(split_mix(seed * 7_919 + index) % 8).unwrap()];
            bytes.extend_from_slice(word);
            index += 1;
        }
        bytes.truncate(length);
        bytes
    }

    fn parameters(min_match: usize, stopping_length: usize) -> BinaryTreeParameters {
        BinaryTreeParameters {
            hash_log: 16,
            tree_log: 18,
            search_depth: 1 << 20,
            min_match,
            stopping_length,
            window_bytes: 1 << 16,
        }
    }

    /// The longest match at `position` among all earlier positions within `reach`, by
    /// comparing bytes.
    fn brute_force_longest(input: &[u8], position: usize, reach: usize, limit: usize) -> usize {
        let lowest = position.saturating_sub(reach);
        let mut longest = 0;
        for earlier in lowest..position {
            let mut length = 0;
            while length < limit && input[earlier + length] == input[position + length] {
                length += 1;
            }
            longest = longest.max(length);
        }
        longest
    }

    fn is_real_match(input: &[u8], position: usize, found: FoundMatch) -> bool {
        let length = found.length as usize;
        let earlier = position - found.offset as usize;
        input[earlier..earlier + length] == input[position..position + length]
    }

    /// With no bound on the walk, the tree finds the longest match: the closest suffixes
    /// in sorted order are on the walk's path.
    #[test]
    fn passing_an_unbounded_walk_finds_the_longest_match() {
        let input = text(20_000, 1);
        let mut tree =
            BinaryTree::with_tables(&input, parameters(4, 1 << 20), BinaryTreeTables::default());
        for position in (0..19_000).step_by(13) {
            let limit = (input.len() - position).min(300);
            let expected = brute_force_longest(&input, position, 1 << 16, limit);
            let found = tree.best_match(position, limit);
            let found_length = found.map_or(0, |found| found.length as usize);
            if expected >= 4 {
                assert_eq!(found_length, expected, "position {position}");
            } else {
                assert_eq!(found, None, "position {position}");
            }
        }
    }

    /// A closer, shorter match is the cheaper edge for the shorter lengths: it is kept
    /// beside a longer, farther one, each with its offset code.
    #[test]
    fn passing_a_closer_shorter_match_is_kept_beside_a_longer_farther_one() {
        let pattern = b"ABCDEFGHIJKL";
        let mut input = pattern.to_vec();
        input.extend(text(40_000, 9).iter().map(u8::to_ascii_lowercase));
        input.extend_from_slice(b"ABCDEF0000");
        let position = input.len();
        input.extend_from_slice(pattern);
        input.extend_from_slice(b"..........");
        let mut tree =
            BinaryTree::with_tables(&input, parameters(4, 1 << 20), BinaryTreeTables::default());
        let mut found = Vec::new();
        tree.collect_matches(position, 20, &mut found);
        let closer = FoundMatch {
            length: 6,
            offset: 10,
        };
        let farther = FoundMatch {
            length: 12,
            offset: u32::try_from(position).unwrap(),
        };
        assert_eq!(found, vec![closer, farther]);
    }

    #[test]
    fn breaking_positions_without_eight_bytes_or_past_the_window_give_no_match() {
        let mut input = text(3_000, 2);
        input.extend_from_slice(&input.clone());
        let mut narrow = parameters(4, 64);
        narrow.window_bytes = 1_000;
        let mut tree = BinaryTree::with_tables(&input, narrow, BinaryTreeTables::default());
        // The second copy starts 3 000 bytes after the first: past the window.
        let found = tree.best_match(3_000, 64);
        assert!(found.is_none_or(|found| found.offset <= 1_000), "{found:?}");
        let last = input.len() - 3;
        assert_eq!(tree.best_match(last, 3), None);
        assert_eq!(tree.best_match(input.len() + 10, 0), None);
    }

    /// A tree over `input` whose walks have 32 steps, in which one in `insertion_stride` goes of the
    /// positions no search asks for.
    fn tree_inserting_one_in(input: &[u8], insertion_stride: usize) -> BinaryTree<'_> {
        let bounded = BinaryTreeParameters {
            search_depth: 32,
            ..parameters(4, 256)
        };
        BinaryTree::with_tables(input, bounded, BinaryTreeTables::default())
            .inserting_one_in(insertion_stride)
    }

    /// A digest of the tables: two trees that differ anywhere have two.
    fn digest_of(tree: &BinaryTree<'_>) -> u64 {
        let mut hasher = DefaultHasher::new();
        (&tree.head, &tree.tree).hash(&mut hasher);
        hasher.finish()
    }

    /// The positions that a table of the tree leads to.
    fn positions_in(tree: &BinaryTree<'_>) -> Vec<u32> {
        let stored = tree.head.iter().chain(&tree.tree).copied();
        let mut positions: Vec<u32> = stored.filter(|slot| *slot != NO_POSITION).collect();
        positions.sort_unstable();
        positions.dedup();
        positions
    }

    /// One position in four goes in the tree, and the first one asked for after them is searched.
    #[test]
    fn passing_one_position_in_four_is_inserted() {
        let input = text(30_000, 21);
        let mut tree = tree_inserting_one_in(&input, 4);
        tree.insert_up_to(28_999);
        assert_eq!(tree.next_to_insert(), 28_999);
        let positions = positions_in(&tree);
        let is_every_fourth = |position: &u32| position.is_multiple_of(4);
        assert!(positions.iter().all(is_every_fourth), "{positions:?}");
        assert!(positions.len() > 6_000, "{}", positions.len());
        assert!(tree.best_match(28_999, 200).is_some());
    }

    /// Words of eight letters, one after the other: every eighth position starts one, and many are in the
    /// same tree. Inserted by groups, they make the tree they make one by one.
    #[test]
    fn neutral_positions_far_apart_go_in_together_as_one_by_one() {
        let word = |index: u64| split_mix(split_mix(index) % 40).to_le_bytes();
        let input: Vec<u8> = (0..3_000).flat_map(word).collect();
        let mut together = tree_inserting_one_in(&input, 8);
        together.insert_up_to(20_000);
        let mut one_by_one = tree_inserting_one_in(&input, 8);
        for position in (0..20_000).step_by(8) {
            one_by_one.insert_up_to(position + 1);
            one_by_one.next_to_insert = position + 8;
        }
        assert_eq!(digest_of(&together), digest_of(&one_by_one));
    }

    /// Whatever positions were left out of the tree, what it gives is there.
    #[test]
    fn breaking_a_sparse_tree_gives_only_real_matches() {
        let input = text(30_000, 22);
        let mut tree = tree_inserting_one_in(&input, 7);
        let mut found_count = 0;
        for position in (0..29_000).step_by(37) {
            if let Some(found) = tree.best_match(position, 200) {
                assert!(
                    is_real_match(&input, position, found),
                    "position {position}"
                );
                found_count += 1;
            }
        }
        assert!(found_count > 700, "{found_count}");
    }

    #[test]
    fn neutral_a_tree_inserts_every_position_unless_told() {
        let input = text(30_000, 23);
        let bounded = BinaryTreeParameters {
            search_depth: 32,
            ..parameters(4, 256)
        };
        let mut untold = BinaryTree::with_tables(&input, bounded, BinaryTreeTables::default());
        let mut told = tree_inserting_one_in(&input, 1);
        for tree in [&mut untold, &mut told] {
            tree.insert_up_to(29_000);
        }
        assert_eq!(digest_of(&untold), digest_of(&told));
    }

    /// Where every position is searched, all are inserted.
    #[test]
    fn inverse_positions_searched_are_all_inserted() {
        let input = text(20_000, 24);
        let mut sparse = tree_inserting_one_in(&input, 4);
        let mut whole = tree_inserting_one_in(&input, 1);
        for position in 0..19_000 {
            let found = sparse.best_match(position, 200);
            assert_eq!(
                found,
                whole.best_match(position, 200),
                "position {position}"
            );
        }
    }

    /// What follows a history asks for its positions: they are all inserted, as those searched.
    #[test]
    fn derived_every_position_of_a_history_is_inserted() {
        let input = text(30_000, 25);
        let mut history = tree_inserting_one_in(&input, 4);
        history.insert_history_up_to(29_000);
        let mut whole = tree_inserting_one_in(&input, 1);
        whole.insert_up_to(29_000);
        assert_eq!(digest_of(&history), digest_of(&whole));
    }

    /// Letters drawn at random, and a run of `period` letters that repeat for `run_bytes` after their
    /// first; where the run starts, and where it ends.
    fn with_a_run(period: usize, run_bytes: usize) -> (Vec<u8>, usize, usize) {
        let letters = |count: usize, seed: u64| -> Vec<u8> {
            let draws = (0..).map(move |index| split_mix(seed * 7_919 + index));
            let letter = |draw: u64| b'a' + u8::try_from(draw % 26).unwrap();
            draws.map(letter).take(count).collect()
        };
        let mut input = letters(2_000, 1);
        let start = input.len();
        let repeated: Vec<u8> = (b'0'..).take(period).collect();
        input.extend(repeated.iter().cycle().take(period + run_bytes));
        let end = input.len();
        input.extend(letters(2_000, 2));
        (input, start, end)
    }

    /// The inside of a long run is passed over, and told: from the positions searched, up to one period
    /// and eight bytes before its end.
    #[test]
    fn passing_the_inside_of_a_run_is_passed_over_and_told() {
        for period in [1, 2, 4, 8, 100] {
            let (input, start, end) = with_a_run(period, 3_000);
            let mut tree = BinaryTree::with_tables(
                &input,
                BinaryTreeParameters {
                    search_depth: 512,
                    ..parameters(4, 256)
                },
                BinaryTreeTables::default(),
            );
            let mut found = Vec::new();
            for position in start..=start + period {
                tree.collect_matches(position, input.len() - position, &mut found);
            }
            let tail_start = end - period - 8;
            assert_eq!(tree.next_to_insert(), tail_start, "period {period}");
            let run = MatchCollector::passed_run(&tree, tail_start - 1).unwrap();
            assert_eq!((run.end, run.period), (end, period));
            assert_eq!(MatchCollector::passed_run(&tree, tail_start), None);
            assert_eq!(MatchCollector::passed_run(&tree, run.first - 1), None);
        }
    }

    /// A short run is searched, as long as the walks have steps left; a copy farther than its own length is
    /// no run.
    #[test]
    fn breaking_neither_a_short_run_nor_a_far_copy_is_passed_over() {
        let deep = BinaryTreeParameters {
            search_depth: 512,
            ..parameters(4, 256)
        };
        let (mut input, start, end) = with_a_run(1, 120);
        let copy = input[..1_500].to_vec();
        input.extend(copy);
        let mut tree = BinaryTree::with_tables(&input, deep, BinaryTreeTables::default());
        let mut searched = 0;
        for position in 0..input.len() - 8 {
            searched += usize::from(tree.lane_at(position, input.len() - position).is_some());
            assert_eq!(tree.passed_run, None, "position {position}");
        }
        assert_eq!(searched, input.len() - 8);
        assert!(end - start > 100);
    }

    /// The position asked for after an insertion is searched, wherever a run around it ends. It was
    /// passed over with the run, and had no match: 12 % more bytes for columns of 64-bit numbers at
    /// level 16.
    #[test]
    fn inverse_the_position_after_those_inserted_is_searched_inside_a_run_too() {
        for period in [1, 8] {
            let (input, start, end) = with_a_run(period, 3_000);
            for asked in [start + 500, start + 501, end - 300, end - 20] {
                let mut tree = tree_inserting_one_in(&input, 4);
                tree.insert_up_to(asked);
                assert_eq!(tree.next_to_insert(), asked);
                let found = tree.best_match(asked, input.len() - asked).unwrap();
                assert_eq!(found.length as usize, end - asked, "period {period}");
            }
        }
    }

    /// A run of a megabyte takes a handful of walks, where matches are asked for and where they are
    /// not.
    #[test]
    fn derived_a_long_run_takes_a_handful_of_walks() {
        let input = vec![0; 1 << 20];
        let deep = parameters(4, 256);
        let mut inserting = BinaryTree::with_tables(&input, deep, BinaryTreeTables::default());
        inserting.insert_up_to(input.len());
        assert!(positions_in(&inserting).len() < 200);
        let mut searching = BinaryTree::with_tables(&input, deep, BinaryTreeTables::default());
        for position in 0..input.len() {
            searching.lane_at(position, input.len() - position);
        }
        assert!(positions_in(&searching).len() < 200);
    }

    /// The tree's parameters with a ring of 1 024 positions in a window of 65 536.
    fn small_ring() -> BinaryTreeParameters {
        BinaryTreeParameters {
            tree_log: 11,
            ..parameters(4, 1 << 20)
        }
    }

    const LONE_COPY: &[u8; 23] = b"<the only earlier copy>";

    /// [`LONE_COPY`] twice, 40 000 bytes of one value between the two; and where the second
    /// one starts.
    fn two_far_copies() -> (Vec<u8>, usize) {
        let mut input = LONE_COPY.to_vec();
        input.extend(std::iter::repeat_n(b'.', 40_000));
        let second = input.len();
        input.extend_from_slice(LONE_COPY);
        input.extend_from_slice(b"........");
        (input, second)
    }

    /// A node older than the ring but within the window is still a match: here the only
    /// earlier copy, 40 000 bytes back in a tree that holds 1 024 positions.
    #[test]
    fn passing_a_node_older_than_the_ring_is_still_compared() {
        let (input, second) = two_far_copies();
        let mut tree = BinaryTree::with_tables(&input, small_ring(), BinaryTreeTables::default());
        let expected = FoundMatch {
            length: 23,
            offset: u32::try_from(second).unwrap(),
        };
        assert_eq!(tree.best_match(second, LONE_COPY.len()), Some(expected));
    }

    /// One byte past the window, the same copy is refused.
    #[test]
    fn breaking_a_node_older_than_the_window_is_no_match() {
        let (input, second) = two_far_copies();
        let mut narrow = small_ring();
        narrow.window_bytes = second - 1;
        let mut tree = BinaryTree::with_tables(&input, narrow, BinaryTreeTables::default());
        assert_eq!(tree.best_match(second, LONE_COPY.len()), None);
    }

    /// The slots of a node older than the ring belong to a newer position: over an input
    /// 88 times the ring, every match kept is still real and within the window.
    #[test]
    fn derived_a_small_ring_gives_only_real_matches_within_the_window() {
        let mut input = text(30_000, 8);
        input.extend(text(30_000, 9));
        input.extend(text(30_000, 8));
        let mut tree = BinaryTree::with_tables(&input, small_ring(), BinaryTreeTables::default());
        let mut positions_with_matches = 0;
        for position in 0..input.len() - 8 {
            let limit = (input.len() - position).min(300);
            let mut found = Vec::new();
            tree.collect_matches(position, limit, &mut found);
            positions_with_matches += usize::from(!found.is_empty());
            for each in &found {
                assert!(
                    is_real_match(&input, position, *each),
                    "position {position}"
                );
                assert!(each.offset as usize <= 1 << 16, "position {position}");
            }
        }
        assert!(positions_with_matches > 50_000, "{positions_with_matches}");
    }

    /// Of two matches with the same offset code the longer is kept, and one with a dearer
    /// code is kept beside.
    #[test]
    fn neutral_a_longer_match_of_the_same_offset_code_replaces_the_shorter() {
        let match_of = |length, offset| FoundMatch { length, offset };
        let mut kept = PositionMatches::NONE;
        assert_eq!(kept.longest().length, 0);
        kept.keep_longer(match_of(5, 100));
        kept.keep_longer(match_of(9, 110));
        assert_eq!(kept.as_slice(), [match_of(9, 110)]);
        kept.keep_longer(match_of(12, 5_000));
        assert_eq!(kept.as_slice(), [match_of(9, 110), match_of(12, 5_000)]);
        assert_eq!(kept.longest(), match_of(12, 5_000));
    }

    /// A tree that took its tables back from an earlier frame finds what a new one does.
    #[test]
    fn neutral_kept_tables_give_the_same_matches_as_new_ones() {
        let first = text(10_000, 3);
        let second = text(8_000, 4);
        let used = BinaryTree::with_tables(&first, parameters(3, 64), BinaryTreeTables::default());
        let mut used = used;
        let mut ignored = Vec::new();
        for position in 0..9_000 {
            used.collect_matches(position, 64, &mut ignored);
        }
        let tables = used.into_tables();
        let mut kept = BinaryTree::with_tables(&second, parameters(3, 64), tables);
        let mut fresh =
            BinaryTree::with_tables(&second, parameters(3, 64), BinaryTreeTables::default());
        for position in 0..7_900 {
            let mut kept_found = Vec::new();
            let mut fresh_found = Vec::new();
            kept.collect_matches(position, 64, &mut kept_found);
            fresh.collect_matches(position, 64, &mut fresh_found);
            assert_eq!(kept_found, fresh_found, "position {position}");
        }
    }

    /// Collecting every match and asking only for the longest agree on the longest.
    #[test]
    fn inverse_the_longest_collected_match_is_the_best_match() {
        let input = text(12_000, 5);
        let mut collecting =
            BinaryTree::with_tables(&input, parameters(3, 48), BinaryTreeTables::default());
        let mut best =
            BinaryTree::with_tables(&input, parameters(3, 48), BinaryTreeTables::default());
        for position in 0..11_900 {
            let limit = 200;
            let mut found = Vec::new();
            let collected = collecting.collect_matches(position, limit, &mut found);
            let longest = best.best_match(position, limit);
            assert_eq!(collected, longest, "position {position}");
            assert_eq!(found.last().copied(), longest, "position {position}");
        }
    }

    /// Every match kept is real, within the window, at least the shortest match, no
    /// longer than allowed, longer than the one kept before it, and its offset code
    /// dearer (the maximal matches, one per offset code).
    #[test]
    fn derived_recorded_matches_are_real_and_grow() {
        let mut input = text(30_000, 6);
        input.extend(std::iter::repeat_n(b'z', 5_000));
        input.extend(text(5_000, 6));
        let mut tree =
            BinaryTree::with_tables(&input, parameters(3, 32), BinaryTreeTables::default());
        for position in 0..input.len() - 8 {
            let limit = (input.len() - position).min(1_000);
            let mut found = Vec::new();
            tree.collect_matches(position, limit, &mut found);
            let mut previous: Option<FoundMatch> = None;
            for each in &found {
                assert!(
                    is_real_match(&input, position, *each),
                    "position {position}"
                );
                assert!(each.length as usize <= limit && each.length >= 3);
                assert!(each.offset as usize <= 1 << 16);
                if let Some(shorter) = previous {
                    assert!(each.length > shorter.length);
                    assert!(offset_code(each.offset) > offset_code(shorter.offset));
                }
                previous = Some(*each);
            }
        }
    }
}

/// Sliding the tree's positions for the streaming writer.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod slide_tests {
    use super::{BinaryTree, BinaryTreeParameters, BinaryTreeTables, NO_POSITION, SlideError};

    const TREE_LOG: u32 = 13;
    const RING_POSITIONS: usize = 1 << (TREE_LOG - 1);

    fn parameters(min_match: usize) -> BinaryTreeParameters {
        BinaryTreeParameters {
            hash_log: 12,
            tree_log: TREE_LOG,
            search_depth: 32,
            min_match,
            stopping_length: 64,
            window_bytes: 2_048,
        }
    }

    /// Lines of numbered records: matches at many distances.
    fn records(byte_count: usize) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(byte_count + 64);
        let mut index: u64 = 0;
        while bytes.len() < byte_count {
            let line = format!("entry {} in {}; ", index * 11 % 131, index % 19);
            bytes.extend_from_slice(line.as_bytes());
            index += 1;
        }
        bytes.truncate(byte_count);
        bytes
    }

    #[test]
    fn passing_the_ring_is_half_the_tree_slots() {
        let input = records(1_000);
        let tree = BinaryTree::with_tables(&input, parameters(4), BinaryTreeTables::default());
        assert_eq!(tree.ring_positions(), RING_POSITIONS);
    }

    #[test]
    fn breaking_a_slide_off_the_ring_or_past_the_inserted_positions_is_refused() {
        let input = records(20_000);
        let mut tree = BinaryTree::with_tables(&input, parameters(3), BinaryTreeTables::default());
        tree.insert_up_to(9_000);
        assert_eq!(
            tree.slide(100),
            Err(SlideError::NotRingAligned {
                removed_bytes: 100,
                ring_positions: RING_POSITIONS,
            })
        );
        assert_eq!(
            tree.slide(3 * RING_POSITIONS),
            Err(SlideError::PastIndexedPositions {
                removed_bytes: 3 * RING_POSITIONS,
                next_to_insert: 9_000,
            })
        );
        assert_eq!(tree.next_to_insert(), 9_000);
    }

    /// The last seven bytes of a buffer cannot be hashed yet: they wait for the next
    /// buffer instead of being passed over.
    #[test]
    fn neutral_positions_without_eight_bytes_stay_to_insert() {
        let input = records(5_000);
        let mut tree = BinaryTree::with_tables(&input, parameters(4), BinaryTreeTables::default());
        tree.insert_up_to(input.len());
        assert_eq!(tree.next_to_insert(), input.len() - 7);
        assert_eq!(tree.best_match(input.len() - 3, 3), None);
        assert_eq!(tree.next_to_insert(), input.len() - 7);
    }

    /// Slid, then resumed over the buffer that dropped the slid bytes, the tree finds the
    /// one-shot matches at every later position.
    #[test]
    fn inverse_a_slid_then_resumed_tree_finds_the_one_shot_matches() {
        let input = records(40_000);
        let removed = 2 * RING_POSITIONS;
        for min_match in [3, 4, 5] {
            let mut one_shot =
                BinaryTree::with_tables(&input, parameters(min_match), BinaryTreeTables::default());
            let mut first =
                BinaryTree::with_tables(&input, parameters(min_match), BinaryTreeTables::default());
            one_shot.insert_up_to(12_000);
            first.insert_up_to(12_000);
            first.slide(removed).unwrap();
            let next_to_insert = first.next_to_insert();
            let tables = first.into_tables();
            let mut resumed = BinaryTree::resume(
                &input[removed..],
                parameters(min_match),
                tables,
                next_to_insert,
            );
            for position in 12_000..39_000 {
                let mut expected = Vec::new();
                let mut found = Vec::new();
                one_shot.collect_matches(position, 200, &mut expected);
                resumed.collect_matches(position - removed, 200, &mut found);
                assert_eq!(found, expected, "{position} at {min_match}");
            }
        }
    }

    /// A resume builds the tree over the slid tables as they are: the tables it gives back are
    /// the very allocations it was given, none copied nor allocated again (the streaming writer
    /// resumes once per batch: a second set of tables per resume cost 60 to 120 MB at level
    /// 19). Allocations made and dropped inside cannot be seen without a counting allocator,
    /// which needs `unsafe`: the success path of `resume` builds no table at all
    /// (`over_tables`).
    #[test]
    fn derived_a_resume_keeps_every_table_allocation() {
        let input = records(30_000);
        let removed = 4 * RING_POSITIONS;
        let mut tree = BinaryTree::with_tables(&input, parameters(3), BinaryTreeTables::default());
        tree.insert_up_to(20_000);
        tree.slide(removed).unwrap();
        let next_to_insert = tree.next_to_insert();
        let tables = tree.into_tables();
        let addresses = (
            tables.head.as_ptr(),
            tables.tree.as_ptr(),
            tables.three_byte_head.as_ptr(),
        );
        let resumed = BinaryTree::resume(&input[removed..], parameters(3), tables, next_to_insert);
        let back = resumed.into_tables();
        let addresses_back = (
            back.head.as_ptr(),
            back.tree.as_ptr(),
            back.three_byte_head.as_ptr(),
        );
        assert_eq!(addresses_back, addresses);
    }

    /// After a slide, every stored position is empty or before the next one to insert.
    #[test]
    fn derived_slid_tables_hold_only_earlier_positions() {
        let input = records(30_000);
        let mut tree = BinaryTree::with_tables(&input, parameters(3), BinaryTreeTables::default());
        tree.insert_up_to(20_000);
        tree.slide(4 * RING_POSITIONS).unwrap();
        let next_to_insert = u32::try_from(tree.next_to_insert()).unwrap();
        let tables = tree.into_tables();
        let stored = tables
            .head
            .iter()
            .chain(&tables.tree)
            .chain(&tables.three_byte_head);
        for position in stored {
            assert!(*position == NO_POSITION || *position < next_to_insert);
        }
    }
}

/// A buffer that ends where the input does not: the streaming writer's at a flush, and a
/// dictionary indexed before the content that follows it (a frame that decoded to other bytes).
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod grown_buffer_tests {
    use super::{BinaryTree, BinaryTreeParameters, BinaryTreeTables, FoundMatch};

    /// Found by fuzzing, reduced from 889 bytes: with a buffer that ends after 18 bytes, then
    /// holds them all, the tree gave a match over bytes it had never compared.
    const REDUCED: &[u8; 45] = b"bbbbbbbbbcbbbbbbbbbbcbbbbbbbbbbabbbbbbbbbbbba";

    fn parameters(min_match: usize, stopping_length: usize) -> BinaryTreeParameters {
        BinaryTreeParameters {
            hash_log: 12,
            tree_log: 13,
            search_depth: 64,
            min_match,
            stopping_length,
            window_bytes: 1 << 12,
        }
    }

    /// `SplitMix64`'s output function (Steele, Lea, Flood, OOPSLA 2014): well-mixed words.
    fn split_mix(index: u64) -> u64 {
        let mut mixed = index.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^ (mixed >> 31)
    }

    /// Runs of two letters: suffixes equal for long, then told apart by one byte.
    fn runs(length: usize, seed: u64) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(length + 16);
        let mut index = 0;
        while bytes.len() < length {
            let draw = split_mix(seed * 1_000_003 + index);
            let run = usize::try_from(draw % 14).unwrap();
            bytes.extend(std::iter::repeat_n(b'b', run));
            bytes.push(if draw & (1 << 40) == 0 { b'a' } else { b'c' });
            index += 1;
        }
        bytes.truncate(length);
        bytes
    }

    /// The matches of every position, the buffer ending in turn at each of `ends`, then at
    /// the input's end.
    fn collected(
        input: &[u8],
        ends: &[usize],
        parameters: BinaryTreeParameters,
    ) -> Vec<Vec<FoundMatch>> {
        let mut tables = BinaryTreeTables::default();
        let mut next_to_insert = 0;
        let mut by_position = Vec::new();
        for end in ends.iter().copied().chain([input.len()]) {
            let buffer = &input[..end];
            let mut tree = if by_position.is_empty() {
                BinaryTree::with_tables(buffer, parameters, tables)
            } else {
                BinaryTree::resume(buffer, parameters, tables, next_to_insert)
            };
            for position in by_position.len()..end {
                let mut found = Vec::new();
                tree.collect_matches(position, end - position, &mut found);
                by_position.push(found);
            }
            next_to_insert = tree.next_to_insert();
            tables = tree.into_tables();
        }
        by_position
    }

    fn assert_real(input: &[u8], by_position: &[Vec<FoundMatch>], context: &str) {
        for (position, matches) in by_position.iter().enumerate() {
            for each in matches {
                let (length, offset) = (each.length as usize, each.offset as usize);
                let earlier = &input[position - offset..position - offset + length];
                let here = &input[position..position + length];
                assert_eq!(earlier, here, "{context}: position {position}, {each:?}");
            }
        }
    }

    /// A suffix equal to another as far as the buffer goes may differ from it further: it
    /// must not take its place, and its children, in the tree.
    #[test]
    fn breaking_a_suffix_equal_up_to_the_buffers_end_does_not_order_the_tree() {
        for (min_match, stopping_length) in [(3, 256), (4, 32), (5, 999)] {
            let parameters = parameters(min_match, stopping_length);
            let by_position = collected(REDUCED, &[4, 18], parameters);
            assert_real(REDUCED, &by_position, "reduced case");
        }
    }

    /// Wherever the buffer ends in turn, every match given is over bytes that are equal.
    #[test]
    fn derived_matches_are_real_wherever_the_buffer_ended_before() {
        for seed in 0..150 {
            let input = runs(160, seed);
            for piece in [9, 17, 40, 64] {
                let ends: Vec<usize> = (piece..input.len()).step_by(piece).collect();
                let by_position = collected(&input, &ends, parameters(3, 48));
                assert_real(
                    &input,
                    &by_position,
                    &format!("seed {seed}, pieces of {piece}"),
                );
            }
        }
    }
}
