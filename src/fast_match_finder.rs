// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The match finders of the fast levels: hash tables that keep one position per bucket, with no
//! chain to walk.
//!
//! - **Fast** (levels 1 and 2): one table, hashed on the shortest match. The C library
//!   documents the strategy by its name and its one table (`zstd` 1.5.7 manual, `--zstd`
//!   options: "`ZSTD_fast` ... only has the primary hash table"; `--show-default-cparams`
//!   gives it for level 1).
//! - **Double fast** (levels 3 and 4): a second table hashed on 8 bytes, looked up first,
//!   so that long matches are found where the short table only remembers the last
//!   position of a short pattern (`ZSTD_dfast`, "double fast", the C library's level 3
//!   strategy: same sources). When only a short match is found, the long table is also
//!   tried one position further, where a longer match often starts.
//!
//! Both try the last offset first (repeat offsets cost a few bits: RFC 8878, 3.1.1.5), extend
//! every match backward over the literals before it, index two positions inside each match so
//! that the tables stay fresh, and step faster through long runs without any match, which are
//! mostly incompressible (hashes, keys, signatures). This code is our own, written from these
//! descriptions; the parameters are this encoder's, chosen by measure on a corpus of Bitcoin
//! blocks.

use alloc::vec;
use alloc::vec::Vec;

use crate::match_finder::{BlockParse, SlideError, check_slide, common_length, offset_value_for};
use crate::sequences::resolve_offset;
use crate::sequences_encode::EncodedSequence;

/// Bytes read at once to hash or compare a position.
const WORD_BYTES: usize = 8;
/// The largest table of the fast finders, in bits of index (the C library's `dfast` rows).
const LARGEST_HASH_LOG: u32 = 19;

/// The bits of a short key of `short_match_bytes` bytes, between one byte and a word.
fn short_key_bits(short_match_bytes: usize) -> u32 {
    (8 * u32::try_from(short_match_bytes).unwrap_or(8)).clamp(8, 64)
}

/// The buckets of a table of `2^hash_log`, or none when there is no table.
fn bucket_count(hash_log: Option<u32>) -> usize {
    hash_log.map_or(0, |hash_log| 1 << hash_log)
}

/// Empties the first `bucket_count` buckets of `table`, which grows when a frame asks for more than
/// the frames before it. It grows into memory that the allocator hands over zeroed: the system gives
/// such memory in pages that cost nothing until they are touched.
fn empty_table(table: &mut Vec<u64>, bucket_count: usize) {
    match table.get_mut(..bucket_count) {
        Some(used) => used.fill(0),
        None => *table = vec![0; bucket_count],
    }
}

/// Puts `buckets` at the start of `table`, which grows if it is smaller.
fn fill_table(table: &mut Vec<u64>, buckets: &[u64]) {
    match table.get_mut(..buckets.len()) {
        Some(used) => used.copy_from_slice(buckets),
        None => *table = buckets.to_vec(),
    }
}

/// The last position a table stores: positions are kept on 32 bits.
const LARGEST_STORED_POSITION: usize = u32::MAX as usize;

/// The largest window a finder searches: positions are stored on 32 bits, and below
/// this bound one comparison decides whether a candidate is behind the position and
/// within the window (`CandidateProbe::agrees`). The format's windows stop far below.
pub(crate) const LARGEST_SEARCH_WINDOW_BYTES: usize = u32::MAX as usize;
/// A 64-bit odd multiplier with well-mixed bits (the 64-bit golden ratio), for hashing.
const HASH_MULTIPLIER: u64 = 0x9E37_79B9_7F4A_7C15;
/// The shortest repeat match taken: 4 bytes, compared as one 32-bit word.
const REPEAT_MATCH_BYTES: usize = 4;
/// Positions indexed inside a match at the fast levels: two past the position where the
/// search hit it, two before its end.
const INDEXED_POSITION_MARGIN: usize = 2;
/// The first bytes of a match indexed every fourth position: the C library indexes two
/// positions per match at its level 3; ours indexed every fourth over the whole match, a sixth
/// of level 3's time on the Silesia corpus. Capped at 16 bytes, level 3 runs 2.4 % fewer
/// instructions there, its frames grow by 0.004 to 0.008 % on samples of Bitcoin blocks, still
/// smaller than zstd -3's.
const INDEXED_REACH_BYTES: usize = 16;

/// The history of a job is indexed every third position, a match found from any of them being
/// extended back over the others: a job of the fast levels takes 4 to 6 % fewer instructions than
/// with every position, and the Silesia corpus is 0.002 % larger at level 1, 0.05 % at level 3.
const HISTORY_INDEXING_STEP: usize = 3;

/// How a fast finder searches (set by the compression level).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FastParameters {
    /// Bits of the short table's index.
    pub(crate) short_hash_log: u32,
    /// Bytes hashed by the short table: the shortest new match (4 to 8).
    pub(crate) short_match_bytes: usize,
    /// Bits of the long table's index, for double fast; `None` for fast.
    pub(crate) long_hash_log: Option<u32>,
    /// After `2^strength` literals without a match, the search skips one position more
    /// per step.
    pub(crate) skip_strength: u32,
    /// Positions from one look-up to the next at the start of a search: 1 looks every
    /// position up. The fast levels' pairs, two adjacent positions, start `initial_step`
    /// after the second position of the pair before (zstd's `--fast=N` steps its pairs
    /// `N + 1` positions apart: `initial_step` N). Set above 1 only by the negative
    /// levels; 0 is held to 1.
    pub(crate) initial_step: usize,
    /// Largest distance back.
    pub(crate) window_bytes: usize,
    /// The repeat offsets probed one position ahead.
    pub(crate) repeat_probe: RepeatProbe,
    /// The positions of a match indexed once it is taken.
    pub(crate) inside_indexing: InsideIndexing,
    /// Whether a fast level's shortest match looks one position on.
    pub(crate) shortest_match_look: ShortestMatchLook,
}

/// Whether a fast level's match of the shortest length, found where the search hit it, is
/// weighed against the short table's candidate one position further
/// (`FastMatchFinder::shortest_match_or_next`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ShortestMatchLook {
    /// The first match is taken, as the C library's fast strategy takes it.
    FirstMatch,
    /// The candidate one position on is taken when it is at least two bytes longer.
    NextPosition,
}

/// The repeat offsets probed one position ahead of the search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RepeatProbe {
    /// The last offset only (the fast levels).
    Last,
    /// The last offset, then the second (the double fast levels: on a corpus of Bitcoin blocks,
    /// part of the 0.1 % that makes our level 3 smaller than zstd -3).
    LastThenSecond,
}

/// The positions of a match indexed once it is taken, so that the tables keep recent
/// positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InsideIndexing {
    /// Two past its start and two before its end (the fast levels).
    Ends,
    /// By the match's length (the double fast levels: levels 3 and 4). A short match, under
    /// [`SHORT_MATCH_INDEXING_BYTES`], indexes its third position in both tables, the one
    /// before last in the long table and the last in the short one, as the C library does after
    /// a match (`zstd_double_fast.c`): on 16-bit samples (Silesia's x-ray) a match's second
    /// position is misaligned, and indexing it evicted aligned candidates. A longer match
    /// indexes its second and third positions, then every second position of its first
    /// [`INDEXED_REACH_BYTES`], then its last two, in both tables: text finds more of its
    /// matches there.
    ByMatchLength,
}

/// The tables a position inside a match is indexed in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChosenTables {
    Both,
    ShortOnly,
    LongOnly,
}

/// Matches shorter than this are indexed as the C library indexes its matches.
const SHORT_MATCH_INDEXING_BYTES: usize = 6;
/// Longer matches are indexed every this many positions after their third.
const DENSE_INDEXING_STEP: usize = 2;
/// The first position indexed every second one, after the second and third.
const DENSE_INDEXING_START: usize = 4;

/// The tables of the fast finders, kept from frame to frame by a compressor. Each bucket holds
/// a position and its first 4 bytes, its tag: a candidate whose tag differs from the position's
/// is refused without reading the input at the candidate, a load that waited on the table's own
/// and missed the cache (time profile, level 1). The C library keeps positions only.
#[derive(Debug, Default)]
pub(crate) struct HashTables {
    short: Vec<u64>,
    long: Vec<u64>,
}

/// The buckets a finder used of its tables, kept to start others from (`history_index`): a table that
/// served a larger frame before has more.
#[derive(Debug)]
pub(crate) struct UsedBuckets {
    short: Vec<u64>,
    long: Vec<u64>,
}

/// A fast finder for one frame.
pub(crate) struct FastMatchFinder<'input> {
    input: &'input [u8],
    parameters: FastParameters,
    /// Keeps the low `short_match_bytes` bytes of a word.
    short_mask: u64,
    /// The hash shifts, computed once per frame.
    shifts: HashShifts,
    short: Vec<u64>,
    long: Vec<u64>,
    /// Where the last search hit its match, before any backward extension: the fast levels
    /// index two positions past it (`index_inside`). Kept here rather than in the match, where
    /// it cost the inlined parse 1.5 to 2 instructions per byte of spilled registers.
    hit_position: Option<usize>,
}

/// Shifts of the multiplicative hashes: the key's unused high bytes out before the
/// multiplication, the index's bits down after it. All below 64, but the long index's
/// when there is no long table (64, never used).
#[derive(Debug, Clone, Copy)]
struct HashShifts {
    short_key: u32,
    short_index: u32,
    long_index: u32,
}

/// The positions a search visits: one at a time at first, one more skipped per
/// `2^skip_strength` bytes without a match (the step is kept and raised at a threshold, the
/// same positions as `1 + (position - anchor) >> strength` computed at every position, without
/// that shift on the chain from one position to the next).
#[derive(Debug, Clone, Copy)]
struct SkipWalk {
    step: usize,
    next_step_position: usize,
    step_bytes: usize,
}

impl SkipWalk {
    #[cfg(test)]
    fn from_anchor(anchor: usize, skip_strength: u32) -> SkipWalk {
        SkipWalk::stepping_from(anchor, skip_strength, 1)
    }

    /// A walk whose first step is `first_step` positions (`initial_step` for one
    /// position at a time, one more for the pairs of the fast levels).
    fn stepping_from(anchor: usize, skip_strength: u32, first_step: usize) -> SkipWalk {
        let step_bytes = 1_usize.checked_shl(skip_strength).unwrap_or(usize::MAX);
        SkipWalk {
            step: first_step,
            next_step_position: anchor.saturating_add(step_bytes),
            step_bytes,
        }
    }

    /// The position after `position`.
    #[inline]
    fn next(&mut self, position: usize) -> usize {
        while position >= self.next_step_position {
            self.step += 1;
            self.next_step_position = self.next_step_position.saturating_add(self.step_bytes);
        }
        position + self.step
    }
}

/// Positions a pair of the fast levels looks up.
const PAIR_POSITIONS: usize = 2;

/// Where the pairs' walk stopped, and the last position a search looks up.
#[derive(Debug, Clone, Copy)]
struct LastPositions {
    position: usize,
    last_position: usize,
}

/// The input range of a block.
#[derive(Debug, Clone, Copy)]
struct BlockSpan {
    start: usize,
    end: usize,
}

/// Where a search stands: the position looked at, the start of its literals, and the
/// end of its block (matches never cross it).
#[derive(Debug, Clone, Copy)]
struct SearchPoint {
    position: usize,
    anchor: usize,
    block_end: usize,
}

/// A search for the next match: from the anchor (the first byte not yet in a
/// sequence), up to the last position with a whole word, in a block; with the repeat
/// offsets the decoder will hold.
#[derive(Debug, Clone, Copy)]
struct MatchSearch {
    anchor: usize,
    search_end: usize,
    block_end: usize,
    repeat_offsets: [u32; 3],
}

/// The hash tables of a search loop, with what their lookups need.
struct TableLookup<'tables> {
    short: &'tables mut [u64],
    long: &'tables mut [u64],
    shifts: HashShifts,
    short_mask: u64,
    window_bytes: usize,
}

impl TableLookup<'_> {
    /// Stores `position` in the short table without looking its candidate up.
    #[inline]
    fn index_short(&mut self, position: usize, word: u64) {
        let bucket = hash_bucket(word, self.shifts.short_key, self.shifts.short_index);
        swap_bucket(self.short, bucket, position, word);
    }

    /// Stores `position` in the long table without looking its candidate up.
    #[inline]
    fn index_long(&mut self, position: usize, word: u64) {
        let bucket = hash_bucket(word, 0, self.shifts.long_index);
        swap_bucket(self.long, bucket, position, word);
    }

    /// The long table first (double fast), then the short one; the position is indexed in each
    /// table it looks up. A candidate is refused on its tag, then probed on its first bytes.
    #[inline]
    fn hit<Layout: TableLayout>(
        &mut self,
        input: &[u8],
        position: usize,
        word: u64,
    ) -> Option<Hit> {
        let probe = CandidateProbe {
            position,
            word,
            window_bytes: self.window_bytes,
        };
        if Layout::HAS_LONG_TABLE {
            let bucket = hash_bucket(word, 0, self.shifts.long_index);
            let previous = swap_bucket(self.long, bucket, position, word);
            if previous.tag == tag_of(word) && probe.agrees(input, previous.position, u64::MAX) {
                let candidate = previous.position;
                return Some(Hit::Long {
                    position,
                    candidate,
                });
            }
        }
        let bucket = hash_bucket(word, self.shifts.short_key, self.shifts.short_index);
        let previous = swap_bucket(self.short, bucket, position, word);
        if previous.tag == tag_of(word) && probe.agrees(input, previous.position, self.short_mask) {
            let candidate = previous.position;
            return Some(Hit::Short {
                position,
                candidate,
            });
        }
        None
    }
}

/// What the search loop hit, before the match is measured.
#[derive(Debug, Clone, Copy)]
enum Hit {
    /// A repeat offset whose 4 bytes agree at `position`.
    Repeat { position: usize, offset: usize },
    /// The long table's candidate, whose 8 bytes agree.
    Long { position: usize, candidate: usize },
    /// The short table's candidate, whose first `short_match_bytes` agree.
    Short { position: usize, candidate: usize },
}

impl Hit {
    /// Where the search hit, before any backward extension.
    fn position(self) -> usize {
        match self {
            Hit::Repeat { position, .. }
            | Hit::Long { position, .. }
            | Hit::Short { position, .. } => position,
        }
    }
}

/// The table layout of a fast strategy, fixed at compile time so that each search loop
/// is compiled for its own layout.
trait TableLayout {
    const HAS_LONG_TABLE: bool;
}

/// Fast: one table.
struct ShortTableOnly;

impl TableLayout for ShortTableOnly {
    const HAS_LONG_TABLE: bool = false;
}

/// Double fast: the long table first, then the short one.
struct LongThenShortTables;

impl TableLayout for LongThenShortTables {
    const HAS_LONG_TABLE: bool = true;
}

/// The repeat offsets the search tries one position ahead: the last, and the second
/// when the level probes it.
#[derive(Debug, Clone, Copy)]
struct RepeatsAhead {
    /// Within the window; 0 when the last offset is past it (never probed).
    last_offset: usize,
    /// Within the window and above 0 when present.
    second_probe: Option<usize>,
    /// Where the search ends (the tests' form of the probe checks it; the search loop
    /// stops before the last position instead).
    #[cfg(test)]
    search_end: usize,
    window_bytes: usize,
}

impl RepeatsAhead {
    /// A repeat at the position after `position`, whose 4 bytes are those of `word`
    /// after its first.
    #[cfg(test)]
    fn hit(self, input: &[u8], position: usize, word: u64) -> Option<Hit> {
        if position + 1 >= self.search_end {
            return None;
        }
        self.hit_before_the_end(input, position, word)
    }

    /// The last offset two positions after `position`, its 4 bytes those of `word` from its
    /// third, then one byte back: the probe of a pair of positions. The caller knows that
    /// `position + 2` is at most the last position.
    #[inline]
    fn last_two_ahead(self, input: &[u8], position: usize, word: u64) -> Option<Hit> {
        let ahead_position = position + 2;
        let ahead_bytes = (word >> (2 * u8::BITS)) & u64::from(u32::MAX);
        let ahead_value = u32::try_from(ahead_bytes).unwrap_or(0);
        // As in `hit_before_the_end`: an offset of 0 wraps above every position.
        if self.last_offset.wrapping_sub(1) > position + 1 {
            return None;
        }
        let earlier = ahead_position - self.last_offset;
        if read_u32(input, earlier) != Some(ahead_value) {
            return None;
        }
        let starts_one_back =
            earlier > 0 && input.get(earlier - 1) == input.get(ahead_position - 1);
        let start = if starts_one_back {
            ahead_position - 1
        } else {
            ahead_position
        };
        Some(Hit::Repeat {
            position: start,
            offset: self.last_offset,
        })
    }

    /// [`RepeatsAhead::hit`] for a position the caller knows to be before the last one.
    #[inline]
    fn hit_before_the_end(self, input: &[u8], position: usize, word: u64) -> Option<Hit> {
        let ahead_position = position + 1;
        let ahead_bytes = (word >> u8::BITS) & u64::from(u32::MAX);
        let ahead_value = u32::try_from(ahead_bytes).unwrap_or(0);
        // The last offset was checked against the window once per search
        // (`repeats_ahead`): only "behind the position" is left, one wrapping
        // comparison (an offset of 0 wraps above every position).
        let back_from_position = self.last_offset.wrapping_sub(1);
        if back_from_position <= position
            && read_u32(input, position - back_from_position) == Some(ahead_value)
        {
            return Some(Hit::Repeat {
                position: ahead_position,
                offset: self.last_offset,
            });
        }
        // The second offset, checked against the window once per search like the last (its
        // general probe was a tenth of level 3's samples).
        let second_offset = self.second_probe?;
        debug_assert!(
            second_offset <= self.window_bytes,
            "checked once per search"
        );
        let second_back = second_offset.wrapping_sub(1);
        let is_second =
            second_back <= position && read_u32(input, position - second_back) == Some(ahead_value);
        is_second.then_some(Hit::Repeat {
            position: ahead_position,
            offset: second_offset,
        })
    }
}

/// The repeat offsets a search loop probes, fixed at compile time with its table layout.
trait RepeatLayout {
    const PROBES_SECOND_OFFSET: bool;
}

/// The last offset only (the fast levels).
struct LastOffset;

impl RepeatLayout for LastOffset {
    const PROBES_SECOND_OFFSET: bool = false;
}

/// The last offset, then the second (the double fast levels).
struct LastThenSecondOffsets;

impl RepeatLayout for LastThenSecondOffsets {
    const PROBES_SECOND_OFFSET: bool = true;
}

/// A repeat offset tried at a position whose first 4 bytes are `value`.
#[derive(Debug, Clone, Copy)]
struct RepeatProbeAt {
    position: usize,
    value: u32,
    window_bytes: usize,
}

impl RepeatProbeAt {
    /// Whether the 4 bytes `offset` back are the position's, the offset reachable.
    #[inline]
    fn repeats(self, input: &[u8], offset: usize) -> bool {
        let is_reachable = offset > 0 && offset <= self.position && offset <= self.window_bytes;
        is_reachable && read_u32(input, self.position - offset) == Some(self.value)
    }
}

/// A table candidate tried at a position whose first 8 bytes are `word`.
#[derive(Debug, Clone, Copy)]
struct CandidateProbe {
    position: usize,
    word: u64,
    window_bytes: usize,
}

impl CandidateProbe {
    /// Whether the candidate's first bytes (those `mask` keeps) are the position's, and
    /// the candidate is behind the position within the window.
    ///
    /// "Behind the position and within the window" is one comparison, `distance - 1 < window`
    /// with the subtractions wrapping: a candidate at or after the position wraps to at least
    /// `2^64 - input length`, above any window up to [`LARGEST_SEARCH_WINDOW_BYTES`], which the
    /// finder holds its window to.
    #[inline]
    fn agrees(self, input: &[u8], candidate: usize, mask: u64) -> bool {
        // Behind the position, so its word ends before the position's (read already): the
        // compiler proves this read in bounds.
        if candidate >= self.position || self.position - candidate > self.window_bytes {
            return false;
        }
        let Some(candidate_word) = read_word(input, candidate) else {
            return false;
        };
        (candidate_word ^ self.word) & mask == 0
    }
}

/// A match found at a position: where it starts (after backward extension), its length
/// and its distance back.
#[derive(Debug, Clone, Copy)]
struct FoundMatch {
    start: usize,
    length: usize,
    offset: usize,
}

impl<'input> FastMatchFinder<'input> {
    /// A finder over `tables`, emptied and sized for this frame. An empty bucket holds
    /// position 0: a candidate is always checked byte for byte, so a stale 0 only ever
    /// yields a true match.
    pub(crate) fn with_tables(
        input: &'input [u8],
        parameters: FastParameters,
        tables: HashTables,
    ) -> FastMatchFinder<'input> {
        let HashTables {
            mut short,
            mut long,
        } = tables;
        let parameters = held_to_largest(parameters);
        empty_table(&mut short, bucket_count(Some(parameters.short_hash_log)));
        empty_table(&mut long, bucket_count(parameters.long_hash_log));
        FastMatchFinder::over_tables(input, parameters, HashTables { short, long })
    }

    /// A finder over `tables`, their buckets those of a finder of the same parameters, whatever
    /// its window.
    pub(crate) fn with_buckets(
        input: &'input [u8],
        parameters: FastParameters,
        tables: HashTables,
        buckets: &UsedBuckets,
    ) -> FastMatchFinder<'input> {
        let HashTables {
            mut short,
            mut long,
        } = tables;
        fill_table(&mut short, &buckets.short);
        fill_table(&mut long, &buckets.long);
        let parameters = held_to_largest(parameters);
        FastMatchFinder::over_tables(input, parameters, HashTables { short, long })
    }

    /// A copy of the buckets its parameters use.
    pub(crate) fn used_buckets(&self) -> UsedBuckets {
        let used = |table: &[u64], hash_log: Option<u32>| {
            let buckets = table.get(..bucket_count(hash_log)).unwrap_or(table);
            buckets.to_vec()
        };
        UsedBuckets {
            short: used(&self.short, Some(self.parameters.short_hash_log)),
            long: used(&self.long, self.parameters.long_hash_log),
        }
    }

    /// A finder over `tables` as they are, its parameters already held to the largest table:
    /// the hash shifts and masks computed once per frame.
    fn over_tables(
        input: &'input [u8],
        parameters: FastParameters,
        tables: HashTables,
    ) -> FastMatchFinder<'input> {
        let shifts = HashShifts {
            short_key: u64::BITS - short_key_bits(parameters.short_match_bytes),
            short_index: u64::BITS - parameters.short_hash_log,
            long_index: u64::BITS - parameters.long_hash_log.unwrap_or(0),
        };
        let parameters = FastParameters {
            window_bytes: parameters.window_bytes.min(LARGEST_SEARCH_WINDOW_BYTES),
            // A step of 0 would never move the search on.
            initial_step: parameters.initial_step.max(1),
            ..parameters
        };
        FastMatchFinder {
            input,
            parameters,
            short_mask: u64::MAX >> shifts.short_key,
            shifts,
            short: tables.short,
            long: tables.long,
            hit_position: None,
        }
    }

    /// A finder over the streaming writer's next buffer with `tables` as they are: slid by
    /// [`FastMatchFinder::slide`], not emptied. The finder indexes a position as it searches
    /// it, so no position waits to be indexed, unlike the hash chains' `next_to_insert`. Tables
    /// too small for `parameters` (not slid from this finder) are emptied as new.
    pub(crate) fn resume(
        input: &'input [u8],
        parameters: FastParameters,
        tables: HashTables,
    ) -> FastMatchFinder<'input> {
        let parameters = held_to_largest(parameters);
        let holds_both = tables.short.len() >= bucket_count(Some(parameters.short_hash_log))
            && tables.long.len() >= bucket_count(parameters.long_hash_log);
        if !holds_both {
            return FastMatchFinder::with_tables(input, parameters, tables);
        }
        FastMatchFinder::over_tables(input, parameters, tables)
    }

    /// Moves every stored position `removed_bytes` down, the streaming writer's buffer having
    /// dropped its first `removed_bytes` bytes; a position before the buffer's new start
    /// becomes [`SLID_OUT_POSITION`], which every probe refuses as it refused the old position
    /// for its distance (the probes take a candidate only behind the position and within the
    /// window). The tables have no ring: any amount keeps every bucket in place.
    ///
    /// # Errors
    ///
    /// [`SlideError::PastIndexedPositions`] when more bytes are removed than the buffer
    /// holds; nothing is changed then.
    pub(crate) fn slide(&mut self, removed_bytes: usize) -> Result<(), SlideError> {
        check_slide(removed_bytes, FAST_RING_POSITIONS, self.input.len())?;
        let short_count = bucket_count(Some(self.parameters.short_hash_log));
        let long_count = bucket_count(self.parameters.long_hash_log);
        slide_buckets(&mut self.short, short_count, removed_bytes);
        slide_buckets(&mut self.long, long_count, removed_bytes);
        Ok(())
    }

    /// The parameters the finder was built with (held to the largest table).
    pub(crate) fn parameters(&self) -> &FastParameters {
        &self.parameters
    }

    /// Gives the tables back for the next frame.
    pub(crate) fn into_tables(self) -> HashTables {
        HashTables {
            short: self.short,
            long: self.long,
        }
    }

    /// Parses `input[block_start..block_end]` into a new parse (the tests' form).
    #[cfg(test)]
    pub(crate) fn parse_block(
        &mut self,
        block_start: usize,
        block_end: usize,
        repeat_offsets: &mut [u32; 3],
    ) -> BlockParse {
        let mut parse = BlockParse::default();
        self.parse_block_into(block_start, block_end, repeat_offsets, &mut parse);
        parse
    }

    /// Parses `input[block_start..block_end]` into sequences, updating the repeat offsets as
    /// the decoder will; `parse` is emptied first and keeps its capacity (the block's buffers
    /// are kept by the compressor).
    pub(crate) fn parse_block_into(
        &mut self,
        block_start: usize,
        block_end: usize,
        repeat_offsets: &mut [u32; 3],
        parse: &mut BlockParse,
    ) {
        parse.clear();
        let span = BlockSpan {
            start: block_start,
            end: block_end,
        };
        match (self.parameters.long_hash_log, self.parameters.repeat_probe) {
            (None, RepeatProbe::Last) => {
                self.parse_block_with::<ShortTableOnly, LastOffset>(span, repeat_offsets, parse);
            }
            (None, RepeatProbe::LastThenSecond) => self
                .parse_block_with::<ShortTableOnly, LastThenSecondOffsets>(
                    span,
                    repeat_offsets,
                    parse,
                ),
            (Some(_), RepeatProbe::Last) => self
                .parse_block_with::<LongThenShortTables, LastOffset>(span, repeat_offsets, parse),
            (Some(_), RepeatProbe::LastThenSecond) => self
                .parse_block_with::<LongThenShortTables, LastThenSecondOffsets>(
                    span,
                    repeat_offsets,
                    parse,
                ),
        }
    }

    /// The block's parse, compiled once per table layout and repeat probe, with the search
    /// loop, the measure of each match and its writing inlined: the search loop was kept out of
    /// line, called once per sequence, and each call set its locals up again and returned its
    /// hit through memory; on the Silesia corpus, where sequences are short, that was a quarter
    /// of the parse. Kept out of line itself, apart from every other strategy, so that its
    /// values stay in registers.
    #[inline(never)]
    fn parse_block_with<Layout: TableLayout, Repeats: RepeatLayout>(
        &mut self,
        span: BlockSpan,
        repeat_offsets: &mut [u32; 3],
        parse: &mut BlockParse,
    ) {
        // A position needs a whole word to hash, inside the input and the block.
        let search_end = span.end.min(self.input.len()).saturating_sub(WORD_BYTES);
        let mut anchor = span.start;
        loop {
            let search = MatchSearch {
                anchor,
                search_end,
                block_end: span.end,
                repeat_offsets: *repeat_offsets,
            };
            let Some(found) = self.find_next_match::<Layout, Repeats>(search) else {
                break;
            };
            emit(self.input, parse, anchor, found, repeat_offsets);
            anchor = found.start + found.length;
            self.index_inside(found, search_end);
        }
        let tail = self.input.get(anchor..span.end).unwrap_or_default();
        parse.literals.extend_from_slice(tail);
    }

    /// The next match from `anchor` on. Right after a match, the second offset (a
    /// repeat code without literals); then the search loop, and the match it hits
    /// measured.
    #[expect(
        clippy::inline_always,
        reason = "inlined into the block's parse, whose locals it shares"
    )]
    #[inline(always)]
    fn find_next_match<Layout: TableLayout, Repeats: RepeatLayout>(
        &mut self,
        search: MatchSearch,
    ) -> Option<FoundMatch> {
        if search.anchor >= search.search_end {
            return None;
        }
        let [_, second_offset, _] = search.repeat_offsets;
        let immediate = self.offset_match(search.anchor, second_offset, search.block_end);
        if immediate.is_some() {
            self.hit_position = Some(search.anchor);
            return immediate;
        }
        let probes_one_position = Layout::HAS_LONG_TABLE || Repeats::PROBES_SECOND_OFFSET;
        let hit = if probes_one_position {
            self.search_hit::<Layout, Repeats>(search)
        } else {
            self.search_hit_in_pairs(search)
        }?;
        self.hit_position = Some(hit.position());
        Some(self.measure_hit(hit, search))
    }

    /// The fast levels' search loop, positions taken in pairs: the last offset two positions
    /// ahead of the pair, then one byte back, before the table at both positions of the pair;
    /// pairs start two positions apart, one more per `2^skip_strength` bytes without a match.
    /// The idea is the C library's fast strategy (zstd 1.5.7, `lib/compress/zstd_fast.c`,
    /// `ZSTD_compressBlock_fast_noDict_generic`: "ip0 and ip1 are always adjacent", the repeat
    /// code checked at `ip2` then one byte back), written here for our tagged tables: one bound
    /// and one step per two positions, one repeat probe per pair, and a repeat preferred to a
    /// table match up to two positions before it (the Silesia files where the C library is
    /// smaller, nci and xml, hold more repeats in its frames). The positions of a pair a hit
    /// leaves unlooked-up are indexed all the same, as the C library writes the hash it already
    /// computed (frames up to 1.3 % smaller on Silesia, nci the most, 0.03 to 0.05 % on samples
    /// of Bitcoin blocks, for 0.8 % more instructions).
    #[expect(
        clippy::inline_always,
        reason = "inlined into the block's parse, whose locals it shares"
    )]
    #[inline(always)]
    fn search_hit_in_pairs(&mut self, search: MatchSearch) -> Option<Hit> {
        let repeats = self.repeats_ahead::<LastOffset>(search);
        let first_step = self
            .parameters
            .initial_step
            .saturating_add(PAIR_POSITIONS - 1);
        let mut walk =
            SkipWalk::stepping_from(search.anchor, self.parameters.skip_strength, first_step);
        let looks_one_position_on =
            self.parameters.shortest_match_look == ShortestMatchLook::NextPosition;
        let input = self.input;
        let mut tables = self.table_lookup();
        let last_position = search.search_end - 1;
        let before_last = input.get(..last_position + WORD_BYTES - 1)?;
        // A pair reads the words at its two positions, and probes a repeat at the
        // position after them, at most the last: it starts at most 8 bytes before the
        // prefix's end, and below 2^32 (as `search_hit`'s bound).
        let pair_limit = before_last
            .len()
            .checked_sub(WORD_BYTES)?
            .min(LARGEST_STORED_POSITION);
        let mut position = search.anchor;
        while position < pair_limit {
            let (Some(word), Some(next_word)) = (
                read_word(before_last, position),
                read_word(before_last, position + 1),
            ) else {
                break;
            };
            let repeat = repeats.last_two_ahead(before_last, position, word);
            if repeat.is_some() {
                // The pair is not looked up, but indexed.
                tables.index_short(position, word);
                tables.index_short(position + 1, next_word);
                return repeat;
            }
            let table = tables.hit::<ShortTableOnly>(before_last, position, word);
            if table.is_some() {
                // Looking one position on, the pair's second position is looked up and
                // indexed when the match is measured (`shortest_match_or_next`).
                if !looks_one_position_on {
                    tables.index_short(position + 1, next_word);
                }
                return table;
            }
            let next_table = tables.hit::<ShortTableOnly>(before_last, position + 1, next_word);
            if next_table.is_some() {
                return next_table;
            }
            position = walk.next(position);
        }
        let last_positions = LastPositions {
            position,
            last_position,
        };
        self.search_last_positions(last_positions, repeats)
    }

    /// After the pairs: the position before the last, if the walk stopped there, then the
    /// last one, one position at a time as `search_hit` takes them.
    #[inline]
    fn search_last_positions(
        &mut self,
        mut last_positions: LastPositions,
        repeats: RepeatsAhead,
    ) -> Option<Hit> {
        let LastPositions { last_position, .. } = last_positions;
        let input = self.input;
        let mut tables = self.table_lookup();
        if last_positions.position + 1 == last_position {
            let position = last_positions.position;
            let word = read_word(input, position)?;
            let repeat = repeats.hit_before_the_end(input, position, word);
            if repeat.is_some() {
                return repeat;
            }
            let table = tables.hit::<ShortTableOnly>(input, position, word);
            if table.is_some() {
                return table;
            }
            last_positions.position = last_position;
        }
        if last_positions.position != last_position {
            return None;
        }
        let word = read_word(input, last_position)?;
        tables.hit::<ShortTableOnly>(input, last_position, word)
    }

    /// The tables, with what their lookups need.
    #[inline]
    fn table_lookup(&mut self) -> TableLookup<'_> {
        let FastMatchFinder {
            parameters,
            short_mask,
            shifts,
            short,
            long,
            ..
        } = self;
        TableLookup {
            short,
            long,
            shifts: *shifts,
            short_mask: *short_mask,
            window_bytes: parameters.window_bytes,
        }
    }

    /// The search loop: at each position visited, the repeat offsets one position ahead, then
    /// the tables, every position looked up also indexed. It only compares: a candidate is
    /// probed on its first bytes, one load and a masked comparison with the position's word,
    /// and the loop ends at the first hit, measured after it. It reads what it needs into
    /// locals, inlined into the block's parse compiled for its table layout (it was first kept
    /// out of line: merged into the block encoder with every other strategy, its values were
    /// spilled to the stack).
    ///
    /// The repeat offsets come first, as the C library's fast strategies try them (on a corpus
    /// of Bitcoin blocks 78 % of zstd -1's sequences reuse one of the last three offsets,
    /// against 50 % of ours before this order): the last offset one position ahead, where at
    /// least one literal makes the repeat code mean it (RFC 8878, 3.1.1.5), then the second at
    /// the double fast levels; the 4 bytes ahead come from the word already read. Blocks of
    /// Bitcoin data repeat fixed-layout records at constant distances, and a repeat code costs
    /// a few bits where a new offset costs about twenty.
    #[expect(
        clippy::inline_always,
        reason = "inlined into the block's parse, whose locals it shares"
    )]
    #[inline(always)]
    fn search_hit<Layout: TableLayout, Repeats: RepeatLayout>(
        &mut self,
        search: MatchSearch,
    ) -> Option<Hit> {
        let MatchSearch {
            anchor, search_end, ..
        } = search;
        let repeats = self.repeats_ahead::<Repeats>(search);
        let mut walk = SkipWalk::stepping_from(
            anchor,
            self.parameters.skip_strength,
            self.parameters.initial_step,
        );
        let FastMatchFinder {
            input,
            parameters,
            short_mask,
            shifts,
            short,
            long,
            ..
        } = self;
        let (window_bytes, short_mask, shifts) = (parameters.window_bytes, *short_mask, *shifts);
        let mut tables = TableLookup {
            short,
            long,
            shifts,
            short_mask,
            window_bytes,
        };
        // Every read of the main loop ends before `search_end + 6` (a position's word, a
        // candidate's behind it, 4 bytes a repeat offset back): on this prefix the position's
        // read fails exactly at `search_end - 1`, the last position, which has no position
        // ahead to probe for a repeat; the read is the loop's only test of its end, and the
        // last position is looked up after.
        let last_position = search_end - 1;
        let before_last = input.get(..last_position + WORD_BYTES - 1)?;
        // The loop's bound in one comparison, from which the compiler proves the word read in
        // bounds, and below 2^32, so that storing a position needs no test (positions past 4
        // GiB are never stored anyway).
        let word_limit = before_last
            .len()
            .checked_sub(WORD_BYTES - 1)?
            .min(LARGEST_STORED_POSITION);
        let mut position = anchor;
        while position < word_limit {
            let Some(word) = read_word(before_last, position) else {
                break;
            };
            let repeat = repeats.hit_before_the_end(before_last, position, word);
            if repeat.is_some() {
                return repeat;
            }
            let table = tables.hit::<Layout>(before_last, position, word);
            if table.is_some() {
                return table;
            }
            position = walk.next(position);
        }
        if position != last_position {
            return None;
        }
        let word = read_word(input, position)?;
        tables.hit::<Layout>(input, position, word)
    }

    /// The repeat offsets a search tries ahead of each position.
    fn repeats_ahead<Repeats: RepeatLayout>(&self, search: MatchSearch) -> RepeatsAhead {
        let [last_offset, second_offset, _] = search.repeat_offsets;
        // Known at compile time in each search loop: the fast levels' loop has no test of a
        // second probe.
        let second_offset = usize::try_from(second_offset).unwrap_or(0);
        let second_is_usable = second_offset > 0 && second_offset <= self.parameters.window_bytes;
        let second_probe = if Repeats::PROBES_SECOND_OFFSET && second_is_usable {
            Some(second_offset)
        } else {
            None
        };
        let last_offset = usize::try_from(last_offset).unwrap_or(0);
        let last_is_in_window = last_offset <= self.parameters.window_bytes;
        RepeatsAhead {
            // 0 is never probed: an offset past the window counts as none.
            last_offset: if last_is_in_window { last_offset } else { 0 },
            second_probe,
            #[cfg(test)]
            search_end: search.search_end,
            window_bytes: self.parameters.window_bytes,
        }
    }

    /// The match a hit starts: its length, and for a table hit its extension backward
    /// over the literals; when only the short table hit, the long table one position
    /// further (double fast) keeps the longer of the two.
    #[expect(
        clippy::inline_always,
        reason = "inlined into the block's parse, whose locals it shares"
    )]
    #[inline(always)]
    fn measure_hit(&mut self, hit: Hit, search: MatchSearch) -> FoundMatch {
        let point_at = |position| SearchPoint {
            position,
            anchor: search.anchor,
            block_end: search.block_end,
        };
        match hit {
            Hit::Repeat { position, offset } => {
                let earlier = position - offset;
                let longest = search.block_end - position;
                FoundMatch {
                    start: position,
                    length: length_after_known(
                        self.input,
                        earlier,
                        position,
                        REPEAT_MATCH_BYTES,
                        longest,
                    ),
                    offset,
                }
            }
            Hit::Long {
                position,
                candidate,
            } => self.extended(candidate, point_at(position), WORD_BYTES),
            Hit::Short {
                position,
                candidate,
            } => {
                let known_bytes = self.parameters.short_match_bytes;
                let short_match = self.extended(candidate, point_at(position), known_bytes);
                if self.parameters.long_hash_log.is_none() {
                    return match self.parameters.shortest_match_look {
                        ShortestMatchLook::FirstMatch => short_match,
                        ShortestMatchLook::NextPosition => {
                            self.shortest_match_or_next(short_match, point_at(position), search)
                        }
                    };
                }
                match self.long_match_after(point_at(position)) {
                    Some(long_match) if long_match.length > short_match.length => long_match,
                    _ => short_match,
                }
            }
        }
    }

    /// The fast levels' look one position on: the short table is looked up at the position
    /// after the hit, and the position indexed. A match of the shortest length that starts at
    /// the hit (not extended backward) gives way to the candidate there when that one is at
    /// least two bytes longer, which pays for the literal it leaves. The C library's fast
    /// strategy takes its first match; its double fast strategy looks one position on in its
    /// long table, as our double fast levels do (`long_match_after`). The levels that look are
    /// chosen by measure (`encode::shortest_match_look`).
    #[expect(
        clippy::inline_always,
        reason = "inlined into the block's parse, whose locals it shares"
    )]
    #[inline(always)]
    fn shortest_match_or_next(
        &mut self,
        short_match: FoundMatch,
        point: SearchPoint,
        search: MatchSearch,
    ) -> FoundMatch {
        let next = SearchPoint {
            position: point.position + 1,
            ..point
        };
        if next.position >= search.search_end {
            return short_match;
        }
        let Some(next_word) = read_word(self.input, next.position) else {
            return short_match;
        };
        let bucket = hash_bucket(next_word, self.shifts.short_key, self.shifts.short_index);
        let candidate = swap_bucket(&mut self.short, bucket, next.position, next_word).position;
        let short_match_bytes = self.parameters.short_match_bytes;
        let is_shortest_at_hit =
            short_match.length == short_match_bytes && short_match.start == point.position;
        if !is_shortest_at_hit {
            return short_match;
        }
        match self.confirm(candidate, next, short_match_bytes) {
            Some(next_match) if next_match.length > short_match.length + 1 => next_match,
            _ => short_match,
        }
    }

    /// The match of a candidate whose first `known_bytes` agree with the position's: its
    /// length forward, and backward over the literals (never before the anchor).
    #[expect(
        clippy::inline_always,
        reason = "inlined into the block's parse, whose locals it shares"
    )]
    #[inline(always)]
    fn extended(&self, candidate: usize, point: SearchPoint, known_bytes: usize) -> FoundMatch {
        let SearchPoint {
            position,
            anchor,
            block_end,
        } = point;
        let longest = block_end - position;
        let length = length_after_known(self.input, candidate, position, known_bytes, longest);
        let backward = backward_length(self.input, candidate, position, anchor);
        FoundMatch {
            start: position - backward,
            length: length + backward,
            offset: position - candidate,
        }
    }

    /// The match at `position` with a given offset, if its first 4 bytes agree.
    #[inline]
    fn offset_match(&self, position: usize, offset: u32, block_end: usize) -> Option<FoundMatch> {
        let value = read_u32(self.input, position)?;
        let offset = usize::try_from(offset).ok()?;
        let probe = RepeatProbeAt {
            position,
            value,
            window_bytes: self.parameters.window_bytes,
        };
        if !probe.repeats(self.input, offset) {
            return None;
        }
        let longest = block_end - position;
        let length = length_after_known(
            self.input,
            position - offset,
            position,
            REPEAT_MATCH_BYTES,
            longest,
        );
        Some(FoundMatch {
            start: position,
            length,
            offset,
        })
    }

    /// Double fast: when only a short match starts here, the long table one position
    /// further (indexed in passing).
    fn long_match_after(&mut self, point: SearchPoint) -> Option<FoundMatch> {
        let next = SearchPoint {
            position: point.position + 1,
            ..point
        };
        let next_word = read_word(self.input, next.position)?;
        let candidate = self.swap_long(next.position, next_word);
        self.confirm(candidate, next, WORD_BYTES)
    }

    /// A candidate is a match if it is behind the position, within the window, and its
    /// first `checked_bytes` bytes are the position's; the match is then extended both
    /// ways (backward over the literals, never before the anchor).
    #[inline]
    fn confirm(
        &self,
        candidate: usize,
        point: SearchPoint,
        checked_bytes: usize,
    ) -> Option<FoundMatch> {
        let SearchPoint {
            position,
            anchor,
            block_end,
        } = point;
        let offset = position
            .checked_sub(candidate)
            .filter(|offset| *offset > 0)?;
        if offset > self.parameters.window_bytes {
            return None;
        }
        let length = common_length(self.input, candidate, position, block_end - position);
        if length < checked_bytes {
            return None;
        }
        let backward = backward_length_by_words(self.input, candidate, position, anchor);
        Some(FoundMatch {
            start: position - backward,
            length: length + backward,
            offset,
        })
    }

    /// Indexes positions inside a taken match (see [`InsideIndexing`]).
    fn index_inside(&mut self, found: FoundMatch, search_end: usize) {
        let match_end = found.start + found.length;
        // Inside the match and with a whole word before the search's end.
        let indexed_end = match_end.min(search_end);
        let has_long_table = self.parameters.long_hash_log.is_some();
        let inside_indexing = self.parameters.inside_indexing;
        // A match measured without a search (the tests') is indexed past its start. When
        // the look one position on took the later match, the search's hit is one position
        // before it: two past the hit stays inside the match.
        let indexed_past = self.hit_position.unwrap_or(found.start);
        let input = self.input;
        // The positions indexed read their word from this prefix, at most up to its end (one
        // bound for the match, the tables at their capacity).
        let Some(readable) = input.get(..indexed_end.saturating_add(WORD_BYTES - 1)) else {
            return;
        };
        let mut tables = self.table_lookup();
        let mut index_in = |position: usize, chosen: ChosenTables| {
            if position >= indexed_end {
                return;
            }
            let Some(word) = read_word(readable, position) else {
                return;
            };
            if chosen != ChosenTables::LongOnly {
                tables.index_short(position, word);
            }
            if chosen != ChosenTables::ShortOnly && has_long_table {
                tables.index_long(position, word);
            }
        };
        match inside_indexing {
            InsideIndexing::Ends => {
                index_in(indexed_past + INDEXED_POSITION_MARGIN, ChosenTables::Both);
                index_in(
                    match_end.saturating_sub(INDEXED_POSITION_MARGIN),
                    ChosenTables::Both,
                );
            }
            InsideIndexing::ByMatchLength if found.length < SHORT_MATCH_INDEXING_BYTES => {
                index_in(found.start + 2, ChosenTables::Both);
                index_in(match_end.saturating_sub(2), ChosenTables::LongOnly);
                index_in(match_end.saturating_sub(1), ChosenTables::ShortOnly);
            }
            InsideIndexing::ByMatchLength => {
                index_in(found.start + 1, ChosenTables::Both);
                index_in(found.start + 2, ChosenTables::Both);
                let capped_end = match_end.min(found.start.saturating_add(INDEXED_REACH_BYTES));
                let dense_start = found.start + DENSE_INDEXING_START;
                for position in (dense_start..capped_end).step_by(DENSE_INDEXING_STEP) {
                    index_in(position, ChosenTables::Both);
                }
                index_in(match_end.saturating_sub(2), ChosenTables::Both);
                index_in(match_end.saturating_sub(1), ChosenTables::Both);
            }
        }
    }

    /// Indexes one position in [`HISTORY_INDEXING_STEP`] before `history_end`, without a search: a
    /// job finds matches in its history, and writes no sequence for it. Parsing the history
    /// instead took longer, and left out the positions inside its matches.
    pub(crate) fn index_history(&mut self, history_end: usize) {
        self.index_each((0..history_end).step_by(HISTORY_INDEXING_STEP));
    }

    /// Indexes `positions`, without a search from any.
    #[inline]
    pub(crate) fn index_each(&mut self, positions: impl Iterator<Item = usize>) {
        let has_long_table = self.parameters.long_hash_log.is_some();
        let input = self.input;
        let mut tables = self.table_lookup();
        for position in positions {
            let Some(word) = read_word(input, position) else {
                return;
            };
            tables.index_short(position, word);
            if has_long_table {
                tables.index_long(position, word);
            }
        }
    }

    /// Stores `position` in the long table and returns what the bucket held.
    #[inline]
    fn swap_long(&mut self, position: usize, word: u64) -> usize {
        let bucket = hash_bucket(word, 0, self.shifts.long_index);
        swap_bucket(&mut self.long, bucket, position, word).position
    }
}

/// The bucket of `word` without its `key_shift` high bits (multiplicative hashing: the
/// top `64 - index_shift` bits of the product mix every kept bit).
#[inline]
fn hash_bucket(word: u64, key_shift: u32, index_shift: u32) -> usize {
    // Both shifts are below 64 for every table in use (`HashShifts`): the wrapping forms
    // are plain shifts, with no test of the count.
    let key = word.wrapping_shl(key_shift);
    let mixed = key.wrapping_mul(HASH_MULTIPLIER);
    // At most 32 bits of index: it fits a `usize` on every target of this crate.
    usize::try_from(mixed.wrapping_shr(index_shift)).unwrap_or(0)
}

/// The parameters with each table held to the largest.
fn held_to_largest(parameters: FastParameters) -> FastParameters {
    FastParameters {
        short_hash_log: parameters.short_hash_log.min(LARGEST_HASH_LOG),
        long_hash_log: parameters
            .long_hash_log
            .map(|hash_log| hash_log.min(LARGEST_HASH_LOG)),
        ..parameters
    }
}

/// The fast finder's tables have no ring: a slide of any amount keeps each bucket.
const FAST_RING_POSITIONS: usize = 1;

/// The position a slid-out bucket holds: after every position of a buffer (the
/// streaming writer's is far below 4 GiB), so that a probe refuses it.
const SLID_OUT_POSITION: u32 = u32::MAX;

/// Moves the position of each of the table's first `bucket_count` buckets, those the frame
/// uses, `removed_bytes` down, its tag kept; a position before the buffer's new start
/// becomes [`SLID_OUT_POSITION`].
fn slide_buckets(table: &mut [u64], bucket_count: usize, removed_bytes: usize) {
    let removed = u32::try_from(removed_bytes).unwrap_or(SLID_OUT_POSITION);
    let position_mask = u64::from(u32::MAX);
    for bucket in table.iter_mut().take(bucket_count) {
        let tag_bits = *bucket & !position_mask;
        let position = u32::try_from(*bucket & position_mask).unwrap_or(SLID_OUT_POSITION);
        let slid_position = match position.checked_sub(removed) {
            Some(kept_position) if position != SLID_OUT_POSITION => kept_position,
            Some(_) | None => SLID_OUT_POSITION,
        };
        *bucket = tag_bits | u64::from(slid_position);
    }
}

/// A bucket's content: a position and the first 4 bytes found there (its tag).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BucketEntry {
    position: usize,
    tag: u32,
}

/// The first 4 bytes of a word: a candidate whose tag differs cannot agree on the 5 to
/// 8 bytes a table keys, and is refused without reading it.
#[inline]
fn tag_of(word: u64) -> u32 {
    u32::try_from(word & u64::from(u32::MAX)).unwrap_or(0)
}

/// Writes `position` and the tag of `word` in `table[bucket]`, returning what the bucket
/// held. Positions past 4 GiB are not stored: no match starts from them.
#[inline]
fn swap_bucket(table: &mut [u64], bucket: usize, position: usize, word: u64) -> BucketEntry {
    let Some(slot) = table.get_mut(bucket) else {
        return BucketEntry {
            position: 0,
            tag: 0,
        };
    };
    let previous = *slot;
    if let Ok(stored_position) = u32::try_from(position) {
        *slot = (u64::from(tag_of(word)) << u32::BITS) | u64::from(stored_position);
    }
    BucketEntry {
        position: usize::try_from(previous & u64::from(u32::MAX)).unwrap_or(0),
        tag: u32::try_from(previous >> u32::BITS).unwrap_or(0),
    }
}

/// Bytes equal before both positions, stopping at the anchor (the start of the literals) and at
/// the start of the input: 8 bytes at a time, the XOR of the two words before both positions
/// telling by its leading zeros how many of their last bytes agree (the byte just before a
/// position is a word's most significant), then byte by byte for what is left.
#[inline]
fn backward_length(input: &[u8], earlier: usize, position: usize, anchor: usize) -> usize {
    let most = (position - anchor).min(earlier);
    let mut length = 0;
    while length + WORD_BYTES <= most {
        let (Some(earlier_word), Some(position_word)) = (
            read_word(input, earlier - length - WORD_BYTES),
            read_word(input, position - length - WORD_BYTES),
        ) else {
            break;
        };
        let difference = earlier_word ^ position_word;
        if difference != 0 {
            let agreeing_bytes = difference.leading_zeros() / u8::BITS;
            return length + usize::try_from(agreeing_bytes).unwrap_or(0);
        }
        length += WORD_BYTES;
    }
    while length < most && input.get(earlier - length - 1) == input.get(position - length - 1) {
        length += 1;
    }
    length
}

/// [`backward_length`], its first word read whole wherever the input holds one, before the
/// anchor too, and its count cut to the bytes allowed. The look on every match has just read
/// the candidate: a few bytes then cost no branch the processor cannot foresee (level 5 on
/// Silesia: 3 % fewer cycles). The search loop keeps the walk by bytes, whose branches let it
/// go on before the candidate's bytes arrive (level 3 lost 2 % of its cycles with the word).
#[inline]
fn backward_length_by_words(input: &[u8], earlier: usize, position: usize, anchor: usize) -> usize {
    let most = (position - anchor).min(earlier);
    match agreeing_bytes_before(input, earlier, position) {
        Some(agreeing_bytes) if agreeing_bytes < WORD_BYTES || most <= WORD_BYTES => {
            agreeing_bytes.min(most)
        }
        _ => backward_length(input, earlier, position, anchor),
    }
}

/// How many of the last bytes of the words just before both positions agree, 8 at most:
/// the byte just before a position is its word's most significant, so the leading zeros
/// of the words' XOR tell. `None` within 8 bytes of the input's start.
#[inline]
fn agreeing_bytes_before(input: &[u8], earlier: usize, position: usize) -> Option<usize> {
    let earlier_word = read_word(input, earlier.checked_sub(WORD_BYTES)?)?;
    let position_word = read_word(input, position.checked_sub(WORD_BYTES)?)?;
    let agreeing_bits = (earlier_word ^ position_word).leading_zeros();
    usize::try_from(agreeing_bits / u8::BITS).ok()
}

/// The bytes equal from both positions on, at most `longest`, when their first `known_bytes`
/// are already known to agree (the probe compared them; the measure starts after them).
#[inline]
fn length_after_known(
    input: &[u8],
    earlier: usize,
    position: usize,
    known_bytes: usize,
    longest: usize,
) -> usize {
    let known = known_bytes.min(longest);
    known + common_length(input, earlier + known, position + known, longest - known)
}

/// Appends the literals since `anchor` and the match's sequence, its offset written as a
/// repeat code when it is one (the decoder's own rule updates the repeat offsets).
fn emit(
    input: &[u8],
    parse: &mut BlockParse,
    anchor: usize,
    found: FoundMatch,
    repeat_offsets: &mut [u32; 3],
) {
    let literals = input.get(anchor..found.start).unwrap_or_default();
    append_literals_wide(parse.literals.as_vec(), input, anchor, literals);
    let literals_length = u32::try_from(literals.len()).unwrap_or(u32::MAX);
    let offset = u32::try_from(found.offset).unwrap_or(u32::MAX);
    let offset_value = offset_value_for(offset, literals_length, repeat_offsets);
    let resolved = resolve_offset(offset_value, literals_length, repeat_offsets);
    debug_assert_eq!(resolved, Ok(offset));
    parse.sequences.push(EncodedSequence {
        literals_length,
        match_length: u32::try_from(found.length).unwrap_or(u32::MAX),
        offset_value,
    });
}

/// Bytes a wide literal copy moves at once.
const LITERAL_CHUNK_BYTES: usize = 16;

/// Appends the literal run `literals`, which starts at `start` in `input`, 16 bytes at a time,
/// the last chunk reading on past the run inside the input, its excess cut after (runs are
/// short, a few bytes on average, and a copy of any length called a general routine; 2 to 3 %
/// fewer cycles at level 1 on the Silesia corpus). A run too close to the input's end for its
/// last chunk is copied exactly.
#[inline]
pub(crate) fn append_literals_wide(
    destination: &mut Vec<u8>,
    input: &[u8],
    start: usize,
    literals: &[u8],
) {
    let chunk_count = literals.len().div_ceil(LITERAL_CHUNK_BYTES);
    let wide_length = chunk_count.saturating_mul(LITERAL_CHUNK_BYTES);
    let wide_source = input
        .get(start..)
        .and_then(|from_start| from_start.get(..wide_length));
    let Some(wide_source) = wide_source else {
        destination.extend_from_slice(literals);
        return;
    };
    let kept_length = destination.len() + literals.len();
    destination.reserve(wide_length);
    let (chunks, _) = wide_source.as_chunks::<LITERAL_CHUNK_BYTES>();
    for chunk in chunks {
        destination.extend_from_slice(chunk);
    }
    destination.truncate(kept_length);
}

#[inline]
fn read_word(input: &[u8], position: usize) -> Option<u64> {
    let bytes = input.get(position..)?.first_chunk::<WORD_BYTES>()?;
    Some(u64::from_le_bytes(*bytes))
}

#[inline]
fn read_u32(input: &[u8], position: usize) -> Option<u32> {
    let bytes = input.get(position..)?.first_chunk::<REPEAT_MATCH_BYTES>()?;
    Some(u32::from_le_bytes(*bytes))
}

/// The fast finders against a replay of their sequences by the decoder's own rules.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod tests {
    use super::{
        BlockParse, FastMatchFinder, FastParameters, HashTables, InsideIndexing, LastOffset,
        LongThenShortTables, MatchSearch, RepeatProbe, ShortTableOnly, ShortestMatchLook,
        TableLayout, WORD_BYTES,
    };
    use crate::match_finder::offset_value_for;
    use crate::sequences::{INITIAL_REPEAT_OFFSETS, resolve_offset};

    fn parameters(long_hash_log: Option<u32>, window_bytes: usize) -> FastParameters {
        let (repeat_probe, inside_indexing) = match long_hash_log {
            None => (RepeatProbe::Last, InsideIndexing::Ends),
            Some(_) => (RepeatProbe::LastThenSecond, InsideIndexing::ByMatchLength),
        };
        FastParameters {
            short_hash_log: 12,
            short_match_bytes: 5,
            long_hash_log,
            skip_strength: 8,
            initial_step: 1,
            window_bytes,
            repeat_probe,
            inside_indexing,
            shortest_match_look: ShortestMatchLook::FirstMatch,
        }
    }

    fn parse(input: &[u8], parameters: FastParameters) -> BlockParse {
        let mut finder = FastMatchFinder::with_tables(input, parameters, HashTables::default());
        let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
        finder.parse_block(0, input.len(), &mut repeat_offsets)
    }

    /// The block the decoder would rebuild from the parse, and the offsets it resolved.
    fn replay(parse: &BlockParse) -> (Vec<u8>, Vec<u32>) {
        let mut output = Vec::new();
        let mut offsets = Vec::new();
        let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
        let mut literal_position = 0;
        for sequence in &parse.sequences {
            let literal_end = literal_position + sequence.literals_length as usize;
            output.extend_from_slice(&parse.literals[literal_position..literal_end]);
            literal_position = literal_end;
            let offset = resolve_offset(
                sequence.offset_value,
                sequence.literals_length,
                &mut repeat_offsets,
            )
            .unwrap();
            offsets.push(offset);
            for _ in 0..sequence.match_length {
                output.push(output[output.len() - offset as usize]);
            }
        }
        output.extend_from_slice(&parse.literals[literal_position..]);
        (output, offsets)
    }

    /// `SplitMix64`'s output function (Steele, Lea, Flood, OOPSLA 2014): well-mixed words.
    fn split_mix(index: u64) -> u64 {
        let mut mixed = index.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^ (mixed >> 31)
    }

    /// Records of 40 bytes, each a fixed 24-byte template and 16 varying bytes: the
    /// shape of transaction outputs.
    fn records(count: u64) -> Vec<u8> {
        let mut input = Vec::new();
        for index in 0..count {
            input.extend_from_slice(b"\x76\xa9\x14template-of-a-script!");
            input.extend_from_slice(&index.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_le_bytes());
            input.extend_from_slice(&index.to_be_bytes());
        }
        input
    }

    #[test]
    fn passing_a_repeated_record_is_found_at_its_distance() {
        let mut input = b"0123456789abcdefghijklmnopqrstuv".to_vec();
        input.extend_from_slice(b"0123456789abcdefghijklmnopqrstuv0123");
        for long_hash_log in [None, Some(13)] {
            let found = parse(&input, parameters(long_hash_log, 1 << 16));
            let (_, offsets) = replay(&found);
            assert_eq!(offsets.first(), Some(&32), "{long_hash_log:?}");
        }
    }

    #[test]
    fn passing_records_at_a_constant_distance_are_written_as_repeat_codes() {
        let input = records(2_000);
        let found = parse(&input, parameters(None, 1 << 16));
        let repeat_codes = found
            .sequences
            .iter()
            .filter(|sequence| sequence.offset_value <= 3)
            .count();
        assert!(
            repeat_codes * 10 >= found.sequences.len() * 9,
            "{repeat_codes} repeat codes in {} sequences",
            found.sequences.len()
        );
    }

    #[test]
    fn breaking_an_offset_of_zero_or_beyond_the_input_or_the_window_is_never_tried() {
        let input = records(10);
        let finder =
            FastMatchFinder::with_tables(&input, parameters(None, 64), HashTables::default());
        assert!(finder.offset_match(100, 0, input.len()).is_none());
        assert!(finder.offset_match(30, 31, input.len()).is_none());
        assert!(finder.offset_match(200, 80, input.len()).is_none());
        assert!(finder.offset_match(200, 40, input.len()).is_some());
    }

    #[test]
    fn breaking_a_match_beyond_the_window_is_never_taken() {
        let input = records(200);
        for long_hash_log in [None, Some(13)] {
            let found = parse(&input, parameters(long_hash_log, 30));
            let (_, offsets) = replay(&found);
            assert!(
                offsets.iter().all(|offset| *offset <= 30),
                "{long_hash_log:?}"
            );
        }
    }

    #[test]
    fn neutral_an_input_without_repeats_stays_literals() {
        let mut input = Vec::new();
        for index in 0_u64..500 {
            input.extend_from_slice(&split_mix(index).to_le_bytes());
        }
        let found = parse(&input, parameters(Some(13), 1 << 16));
        let (rebuilt, _) = replay(&found);
        assert_eq!(rebuilt, input);
        let matched: u32 = found
            .sequences
            .iter()
            .map(|sequence| sequence.match_length)
            .sum();
        assert!(
            matched < 200,
            "{matched} bytes matched in near-random bytes"
        );
    }

    #[test]
    fn inverse_the_decoders_rules_rebuild_every_block() {
        let input = records(2_000);
        for long_hash_log in [None, Some(14)] {
            let found = parse(&input, parameters(long_hash_log, 1 << 16));
            let (rebuilt, _) = replay(&found);
            assert!(rebuilt == input, "{long_hash_log:?}");
            assert!(found.sequences.len() > 1_000, "{long_hash_log:?}");
        }
    }

    #[test]
    fn derived_double_fast_matches_at_least_as_much_as_fast() {
        // Only the long table differs: the same one-position loop, probe and indexing on both
        // sides.
        let input = records(2_000);
        let same_policy = |long_hash_log| FastParameters {
            repeat_probe: RepeatProbe::Last,
            inside_indexing: InsideIndexing::Ends,
            shortest_match_look: ShortestMatchLook::FirstMatch,
            ..parameters(long_hash_log, 1 << 16)
        };
        let with_long_table =
            matched_by_the_one_position_loop::<LongThenShortTables>(&input, same_policy(Some(14)));
        let short_table_only =
            matched_by_the_one_position_loop::<ShortTableOnly>(&input, same_policy(None));
        assert!(with_long_table >= short_table_only);
    }

    /// Matched bytes over the whole input when every search runs the one-position loop
    /// compiled for `Layout`, the repeat offsets updated by the decoder's rule.
    fn matched_by_the_one_position_loop<Layout: TableLayout>(
        input: &[u8],
        parameters: FastParameters,
    ) -> usize {
        let mut finder = FastMatchFinder::with_tables(input, parameters, HashTables::default());
        let search_end = input.len().saturating_sub(WORD_BYTES);
        let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
        let mut anchor = 0;
        let mut matched = 0;
        while anchor < search_end {
            let search = MatchSearch {
                anchor,
                search_end,
                block_end: input.len(),
                repeat_offsets,
            };
            let Some(hit) = finder.search_hit::<Layout, LastOffset>(search) else {
                break;
            };
            let found = finder.measure_hit(hit, search);
            let literals_length = u32::try_from(found.start - anchor).unwrap();
            let offset = u32::try_from(found.offset).unwrap();
            let offset_value = offset_value_for(offset, literals_length, &repeat_offsets);
            resolve_offset(offset_value, literals_length, &mut repeat_offsets).unwrap();
            matched += found.length;
            anchor = found.start + found.length;
            finder.index_inside(found, search_end);
        }
        matched
    }

    /// More indexing does not always mean more matched bytes (another table state, other
    /// matches: false on these records); what always holds is that every policy rebuilds the
    /// block. Their effect on the size is measured on the corpus.
    #[test]
    fn derived_every_probe_and_indexing_policy_rebuilds_the_block() {
        let input = records(2_000);
        for repeat_probe in [RepeatProbe::Last, RepeatProbe::LastThenSecond] {
            for inside_indexing in [InsideIndexing::Ends, InsideIndexing::ByMatchLength] {
                let policy = FastParameters {
                    repeat_probe,
                    inside_indexing,
                    shortest_match_look: ShortestMatchLook::FirstMatch,
                    ..parameters(Some(14), 1 << 16)
                };
                let (rebuilt, _) = replay(&parse(&input, policy));
                assert!(rebuilt == input, "{repeat_probe:?} {inside_indexing:?}");
            }
        }
    }
}

/// The search loop: the step kept by a threshold, the repeat probe from the position's word,
/// the hash shifts computed once.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod search_loop_tests {
    use super::{
        FastMatchFinder, FastParameters, HashTables, InsideIndexing, RepeatProbe, RepeatProbeAt,
        RepeatsAhead, ShortestMatchLook, SkipWalk, hash_bucket, read_u32, read_word,
    };
    use crate::sequences::{INITIAL_REPEAT_OFFSETS, resolve_offset};

    fn records(count: u64) -> Vec<u8> {
        let mut input = Vec::new();
        for index in 0..count {
            input.extend_from_slice(b"\x76\xa9\x14template-of-a-script!");
            input.extend_from_slice(&index.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_le_bytes());
            input.extend_from_slice(&(index % 7).to_be_bytes());
        }
        input
    }

    /// Positions up to 4 MiB past the anchor: a block is at most 128 KiB, and a smaller
    /// strength makes the step grow geometrically.
    #[test]
    fn passing_the_kept_step_visits_the_positions_of_the_shift_rule() {
        const FURTHEST_BYTES: usize = 4 << 20;
        for (anchor, strength) in [(0_usize, 8_u32), (1_000, 8), (77, 2), (5, 6)] {
            let mut walk = SkipWalk::from_anchor(anchor, strength);
            let mut kept = anchor;
            let mut by_rule = anchor;
            while by_rule - anchor < FURTHEST_BYTES {
                kept = walk.next(kept);
                by_rule += 1 + ((by_rule - anchor) >> strength);
                assert_eq!(kept, by_rule, "anchor {anchor} strength {strength}");
            }
        }
    }

    #[test]
    fn breaking_a_skip_strength_past_the_word_never_steps_nor_overflows() {
        let mut walk = SkipWalk::from_anchor(usize::MAX - 10, 64);
        let mut position = usize::MAX - 10;
        for _ in 0..5 {
            let next = walk.next(position);
            assert_eq!(next, position + 1);
            position = next;
        }
    }

    /// The 4 bytes ahead taken from the position's word are the input's: the probe
    /// agrees with one that reads them again, at every position and offset.
    #[test]
    fn neutral_the_repeat_probe_from_the_word_reads_what_the_input_holds() {
        let input = records(200);
        let search_end = input.len() - 8;
        for last_offset in [0_usize, 1, 40, 41, 80, 10_000] {
            let repeats = RepeatsAhead {
                last_offset,
                second_probe: None,
                search_end,
                window_bytes: 1 << 16,
            };
            for position in 0..search_end {
                let word = read_word(&input, position).unwrap();
                let ahead = position + 1;
                let read_again = RepeatProbeAt {
                    position: ahead,
                    value: read_u32(&input, ahead).unwrap(),
                    window_bytes: 1 << 16,
                };
                let expected = ahead < search_end && read_again.repeats(&input, last_offset);
                assert_eq!(repeats.hit(&input, position, word).is_some(), expected);
            }
        }
    }

    /// Every match found is extended backward as far as the bytes agree: the byte
    /// before it, when a literal, differs from the byte the same offset back.
    #[test]
    fn inverse_every_match_is_extended_backward_until_the_bytes_differ() {
        let input = records(2_000);
        for long_hash_log in [None, Some(14)] {
            let parameters = FastParameters {
                short_hash_log: 12,
                short_match_bytes: 5,
                long_hash_log,
                skip_strength: 8,
                initial_step: 1,
                window_bytes: 1 << 16,
                repeat_probe: RepeatProbe::LastThenSecond,
                inside_indexing: InsideIndexing::ByMatchLength,
                shortest_match_look: ShortestMatchLook::FirstMatch,
            };
            let mut finder =
                FastMatchFinder::with_tables(&input, parameters, HashTables::default());
            let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
            let parse = finder.parse_block(0, input.len(), &mut repeat_offsets);
            let mut offsets = INITIAL_REPEAT_OFFSETS;
            let mut position = 0;
            for sequence in &parse.sequences {
                let literals = sequence.literals_length as usize;
                let offset = resolve_offset(
                    sequence.offset_value,
                    sequence.literals_length,
                    &mut offsets,
                )
                .unwrap() as usize;
                position += literals;
                if literals > 0 && sequence.offset_value > 3 && position > offset {
                    assert_ne!(
                        input[position - 1],
                        input[position - 1 - offset],
                        "at {position}"
                    );
                }
                position += sequence.match_length as usize;
            }
        }
    }

    #[test]
    fn derived_every_bucket_is_inside_its_table() {
        for (key_bytes, hash_log) in [(5_u32, 12_u32), (6, 16), (8, 17), (5, 18)] {
            let key_shift = u64::BITS - 8 * key_bytes;
            let index_shift = u64::BITS - hash_log;
            for index in 0..10_000_u64 {
                let word = index.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (index << 40);
                assert!(hash_bucket(word, key_shift, index_shift) < 1 << hash_log);
            }
        }
    }
}

/// Match extension by words against byte-by-byte rules.
#[cfg(test)]
#[allow(
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod extension_tests {
    use super::{backward_length, backward_length_by_words, length_after_known};
    use crate::match_finder::common_length;

    /// Bytes with runs that repeat at several distances, so that extensions stop at
    /// every distance from the positions.
    fn patterned(length: usize) -> Vec<u8> {
        (0..length)
            .map(|index| {
                let low = u8::try_from(index % 7).unwrap_or(0);
                let high = u8::try_from((index / 97) % 3).unwrap_or(0);
                low ^ (high << 4)
            })
            .collect()
    }

    fn backward_by_bytes(input: &[u8], earlier: usize, position: usize, anchor: usize) -> usize {
        let most = (position - anchor).min(earlier);
        let mut length = 0;
        while length < most && input[earlier - length - 1] == input[position - length - 1] {
            length += 1;
        }
        length
    }

    #[test]
    fn passing_the_backward_extension_by_words_agrees_with_bytes() {
        let input = patterned(4_000);
        for position in (700..3_000).step_by(13) {
            for offset in [7_usize, 14, 21, 97, 291, 679] {
                for anchor in [0, position - 1, position - 9, position - 40] {
                    let earlier = position - offset;
                    assert_eq!(
                        backward_length(&input, earlier, position, anchor),
                        backward_by_bytes(&input, earlier, position, anchor),
                        "position {position} offset {offset} anchor {anchor}"
                    );
                }
            }
        }
    }

    /// Near the start of the input, fewer than 8 bytes lie before the earlier position:
    /// the bytes left are compared one by one, and nothing is read before the input.
    #[test]
    fn breaking_an_extension_near_the_start_stops_at_the_input() {
        let input = vec![5_u8; 64];
        for earlier in 0..10 {
            for offset in 1..10 {
                let position = earlier + offset;
                assert_eq!(backward_length(&input, earlier, position, 0), earlier);
            }
        }
    }

    #[test]
    fn neutral_starting_after_known_bytes_measures_the_same_length() {
        let input = patterned(4_000);
        for position in (200..3_800).step_by(11) {
            for offset in [7_usize, 14, 21, 97, 194] {
                let earlier = position - offset;
                let longest = (input.len() - position).min(300);
                let whole = common_length(&input, earlier, position, longest);
                for known_bytes in 0..=whole.min(8) {
                    let after_known =
                        length_after_known(&input, earlier, position, known_bytes, longest);
                    assert_eq!(after_known, whole, "position {position} offset {offset}");
                }
            }
        }
    }

    /// The extension of the look on every match reads a word before both positions, before the
    /// anchor too: it counts what the walk counts, near the input's start and right after the
    /// anchor included.
    #[test]
    fn neutral_the_extension_that_reads_a_word_counts_the_walks_bytes() {
        let input = patterned(4_000);
        for position in (1_usize..60).chain((700..3_000).step_by(13)) {
            for offset in [1_usize, 7, 14, 21, 97, 291, 679] {
                let Some(earlier) = position.checked_sub(offset) else {
                    continue;
                };
                for bytes_since_anchor in [0, 1, 7, 8, 9, 40, position] {
                    let anchor = position.saturating_sub(bytes_since_anchor);
                    assert_eq!(
                        backward_length_by_words(&input, earlier, position, anchor),
                        backward_by_bytes(&input, earlier, position, anchor),
                        "position {position} offset {offset} anchor {anchor}"
                    );
                }
            }
        }
    }

    /// Forward then backward, a match covers equal bytes only, and stops where they
    /// differ on both sides (or at a limit).
    #[test]
    fn inverse_a_match_measured_both_ways_is_bounded_by_differing_bytes() {
        let input = patterned(4_000);
        for position in (300..3_500).step_by(17) {
            let offset = 14;
            let earlier = position - offset;
            let forward = length_after_known(&input, earlier, position, 0, input.len() - position);
            let backward = backward_length(&input, earlier, position, 0);
            let start = position - backward;
            for index in 0..backward + forward {
                assert_eq!(input[start + index], input[start - offset + index]);
            }
            if start > offset {
                assert_ne!(input[start - 1], input[start - 1 - offset]);
            }
            if position + forward < input.len() {
                assert_ne!(input[position + forward], input[earlier + forward]);
            }
        }
    }

    #[test]
    fn derived_extensions_respect_the_anchor_and_the_longest_length() {
        let input = vec![9_u8; 1_000];
        assert_eq!(backward_length(&input, 300, 500, 480), 20);
        assert_eq!(length_after_known(&input, 300, 500, 4, 33), 33);
        assert_eq!(length_after_known(&input, 300, 500, 8, 5), 5);
    }
}

/// The leaner probes: reachability in one comparison, the repeat policy compiled into each
/// search loop.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod lean_probe_tests {
    use super::{
        CandidateProbe, FastMatchFinder, FastParameters, HashTables, InsideIndexing,
        LARGEST_SEARCH_WINDOW_BYTES, LastOffset, LastThenSecondOffsets, RepeatLayout, RepeatProbe,
        ShortestMatchLook,
    };
    use crate::sequences::{INITIAL_REPEAT_OFFSETS, resolve_offset};

    const POLICIES: [(Option<u32>, RepeatProbe); 4] = [
        (None, RepeatProbe::Last),
        (None, RepeatProbe::LastThenSecond),
        (Some(13), RepeatProbe::Last),
        (Some(13), RepeatProbe::LastThenSecond),
    ];

    fn parameters(long_hash_log: Option<u32>, repeat_probe: RepeatProbe) -> FastParameters {
        FastParameters {
            short_hash_log: 12,
            short_match_bytes: 5,
            long_hash_log,
            skip_strength: 8,
            initial_step: 1,
            window_bytes: 1 << 16,
            repeat_probe,
            inside_indexing: InsideIndexing::ByMatchLength,
            shortest_match_look: ShortestMatchLook::FirstMatch,
        }
    }

    fn records(count: u64) -> Vec<u8> {
        let mut input = Vec::new();
        for index in 0..count {
            input.extend_from_slice(b"\x76\xa9\x14template-of-a-script!");
            input.extend_from_slice(&index.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_le_bytes());
            input.extend_from_slice(&(index % 5).to_be_bytes());
        }
        input
    }

    /// The block the decoder rebuilds from a parse with each loop.
    fn rebuilt(input: &[u8], long_hash_log: Option<u32>, repeat_probe: RepeatProbe) -> Vec<u8> {
        let mut finder = FastMatchFinder::with_tables(
            input,
            parameters(long_hash_log, repeat_probe),
            HashTables::default(),
        );
        let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
        let parse = finder.parse_block(0, input.len(), &mut repeat_offsets);
        let mut output = Vec::new();
        let mut offsets = INITIAL_REPEAT_OFFSETS;
        let mut literal_position = 0;
        for sequence in &parse.sequences {
            let literal_end = literal_position + sequence.literals_length as usize;
            output.extend_from_slice(&parse.literals[literal_position..literal_end]);
            literal_position = literal_end;
            let offset = resolve_offset(
                sequence.offset_value,
                sequence.literals_length,
                &mut offsets,
            )
            .unwrap() as usize;
            for _ in 0..sequence.match_length {
                output.push(output[output.len() - offset]);
            }
        }
        output.extend_from_slice(&parse.literals[literal_position..]);
        output
    }

    #[test]
    fn passing_each_compiled_loop_finds_a_repeated_record() {
        let mut input = b"0123456789abcdefghijklmnopqrstuv".to_vec();
        input.extend_from_slice(b"0123456789abcdefghijklmnopqrstuv0123");
        for (long_hash_log, repeat_probe) in POLICIES {
            let mut finder = FastMatchFinder::with_tables(
                &input,
                parameters(long_hash_log, repeat_probe),
                HashTables::default(),
            );
            let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
            let parse = finder.parse_block(0, input.len(), &mut repeat_offsets);
            assert_eq!(
                parse.sequences.len(),
                1,
                "{long_hash_log:?} {repeat_probe:?}"
            );
            assert_eq!(parse.sequences[0].offset_value, 32 + 3);
        }
    }

    #[test]
    fn breaking_a_candidate_at_after_or_beyond_the_window_is_never_taken() {
        let input = vec![0_u8; 256];
        let probe = CandidateProbe {
            position: 100,
            word: 0,
            window_bytes: 30,
        };
        assert!(!probe.agrees(&input, 100, u64::MAX));
        assert!(!probe.agrees(&input, 101, u64::MAX));
        assert!(!probe.agrees(&input, 69, u64::MAX));
        assert!(probe.agrees(&input, 70, u64::MAX));
        assert!(probe.agrees(&input, 99, u64::MAX));
    }

    #[test]
    fn neutral_one_comparison_decides_reachability_as_two_did() {
        let input = vec![0_u8; 64];
        for position in [0_usize, 1, 2, 30, 31, 32, 55] {
            for candidate in 0..56 {
                for window_bytes in [0_usize, 1, 2, 29, 30, 31, LARGEST_SEARCH_WINDOW_BYTES] {
                    let probe = CandidateProbe {
                        position,
                        word: 0,
                        window_bytes,
                    };
                    let by_two = candidate < position && position - candidate <= window_bytes;
                    assert_eq!(probe.agrees(&input, candidate, u64::MAX), by_two);
                }
            }
        }
    }

    #[test]
    fn inverse_the_decoders_rules_rebuild_the_block_from_each_compiled_loop() {
        let input = records(3_000);
        for (long_hash_log, repeat_probe) in POLICIES {
            assert!(
                rebuilt(&input, long_hash_log, repeat_probe) == input,
                "{long_hash_log:?} {repeat_probe:?}"
            );
        }
    }

    /// A window parameter past the bound is held to it: the one comparison stays exact.
    #[test]
    fn breaking_a_window_past_the_bound_is_held_to_it() {
        let input = records(10);
        let wide = FastParameters {
            window_bytes: usize::MAX,
            ..parameters(None, RepeatProbe::Last)
        };
        let finder = FastMatchFinder::with_tables(&input, wide, HashTables::default());
        assert_eq!(finder.parameters.window_bytes, LARGEST_SEARCH_WINDOW_BYTES);
    }

    #[test]
    fn derived_the_levels_choose_the_loops_their_policies_name() {
        const {
            assert!(!LastOffset::PROBES_SECOND_OFFSET);
            assert!(LastThenSecondOffsets::PROBES_SECOND_OFFSET);
        }
        let level_one = crate::encode::tests_support_fast_parameters(1);
        assert_eq!(
            (level_one.long_hash_log, level_one.repeat_probe),
            (None, RepeatProbe::Last)
        );
        let level_three = crate::encode::tests_support_fast_parameters(3);
        assert_eq!(level_three.repeat_probe, RepeatProbe::LastThenSecond);
        assert!(level_three.long_hash_log.is_some());
    }
}

/// Bounds the compiler can prove: tables taken at a fixed capacity, a candidate read only once
/// known to be behind the position.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod proven_bounds_tests {
    use super::{
        CandidateProbe, FastMatchFinder, FastParameters, HashTables, InsideIndexing,
        LARGEST_HASH_LOG, RepeatProbe, ShortestMatchLook, hash_bucket,
    };
    use crate::sequences::INITIAL_REPEAT_OFFSETS;

    fn parameters(short_hash_log: u32, long_hash_log: Option<u32>) -> FastParameters {
        FastParameters {
            short_hash_log,
            short_match_bytes: 5,
            long_hash_log,
            skip_strength: 8,
            initial_step: 1,
            window_bytes: 1 << 16,
            repeat_probe: RepeatProbe::LastThenSecond,
            inside_indexing: InsideIndexing::ByMatchLength,
            shortest_match_look: ShortestMatchLook::FirstMatch,
        }
    }

    fn records(count: u64, salt: u64) -> Vec<u8> {
        let mut input = Vec::new();
        for index in 0..count {
            input.extend_from_slice(b"\x76\xa9\x14template-of-a-script!");
            input.extend_from_slice(
                &(index ^ salt)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .to_le_bytes(),
            );
            input.extend_from_slice(&(index % 11).to_be_bytes());
        }
        input
    }

    fn sequences_of(finder: &mut FastMatchFinder<'_>, length: usize) -> Vec<(u32, u32, u32)> {
        let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
        finder
            .parse_block(0, length, &mut repeat_offsets)
            .sequences
            .iter()
            .map(|sequence| {
                (
                    sequence.literals_length,
                    sequence.match_length,
                    sequence.offset_value,
                )
            })
            .collect()
    }

    #[test]
    fn passing_a_table_has_the_buckets_asked_for_and_grows_for_a_larger_frame() {
        let input = records(500, 1);
        let mut tables = HashTables::default();
        for (short_log, long_log, short_count, long_count) in [
            (12, None, 1 << 12, 0),
            (14, Some(10), 1 << 14, 1 << 10),
            // The memory of the larger frame is kept for those after it.
            (6, Some(11), 1 << 14, 1 << 11),
        ] {
            let asked = parameters(short_log, long_log);
            tables = FastMatchFinder::with_tables(&input, asked, tables).into_tables();
            assert_eq!(tables.short.len(), short_count);
            assert_eq!(tables.long.len(), long_count);
        }
    }

    #[test]
    fn breaking_a_hash_log_past_the_largest_is_held_to_it() {
        let input = records(500, 2);
        let finder =
            FastMatchFinder::with_tables(&input, parameters(22, Some(30)), HashTables::default());
        assert_eq!(finder.parameters.short_hash_log, LARGEST_HASH_LOG);
        assert_eq!(finder.parameters.long_hash_log, Some(LARGEST_HASH_LOG));
    }

    /// Buckets past the part a frame uses keep the positions of a frame with larger
    /// tables; they are never read: the next parse is a fresh finder's.
    #[test]
    fn neutral_buckets_past_the_used_part_never_reach_the_next_frame() {
        let first = records(3_000, 3);
        let second = records(2_000, 4);
        let mut large =
            FastMatchFinder::with_tables(&first, parameters(17, Some(18)), HashTables::default());
        sequences_of(&mut large, first.len());
        let kept = large.into_tables();
        let mut reused = FastMatchFinder::with_tables(&second, parameters(10, Some(11)), kept);
        let mut fresh =
            FastMatchFinder::with_tables(&second, parameters(10, Some(11)), HashTables::default());
        assert_eq!(
            sequences_of(&mut reused, second.len()),
            sequences_of(&mut fresh, second.len())
        );
    }

    /// The probe takes exactly the candidates behind the position, within the window,
    /// whose masked bytes agree.
    #[test]
    fn inverse_the_probe_takes_exactly_the_agreeing_candidates_in_the_window() {
        let input = records(40, 5);
        for position in [41_usize, 80, 200, 600] {
            let word = u64::from_le_bytes(input[position..position + 8].try_into().unwrap());
            let probe = CandidateProbe {
                position,
                word,
                window_bytes: 120,
            };
            for candidate in 0..input.len() - 8 {
                let candidate_word =
                    u64::from_le_bytes(input[candidate..candidate + 8].try_into().unwrap());
                let mask = u64::MAX >> 24;
                let expected = candidate < position
                    && position - candidate <= 120
                    && (candidate_word ^ word) & mask == 0;
                assert_eq!(
                    probe.agrees(&input, candidate, mask),
                    expected,
                    "{position} {candidate}"
                );
            }
        }
    }

    #[test]
    fn derived_a_bucket_is_within_the_table_of_its_hash_log() {
        for hash_log in 10..=LARGEST_HASH_LOG {
            for index in 0..5_000_u64 {
                let word = index.wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ (index << 33);
                let bucket = hash_bucket(word, 24, u64::BITS - hash_log);
                assert!(bucket < 1 << hash_log, "{bucket} of 2^{hash_log}");
            }
        }
    }
}

/// Tagged buckets.
#[cfg(test)]
mod tagged_bucket_tests {
    use super::{BucketEntry, swap_bucket, tag_of};

    #[test]
    fn passing_a_bucket_gives_back_the_position_and_tag_stored_before() {
        let mut table = vec![0_u64; 16];
        let first = swap_bucket(&mut table, 3, 1_000, 0x1122_3344_5566_7788);
        assert_eq!(
            first,
            BucketEntry {
                position: 0,
                tag: 0
            }
        );
        let second = swap_bucket(&mut table, 3, 2_000, 0x99AA_BBCC_DDEE_FF00);
        assert_eq!(
            second,
            BucketEntry {
                position: 1_000,
                tag: 0x5566_7788
            }
        );
    }

    #[test]
    fn breaking_a_position_past_4_gib_is_not_stored() {
        let mut table = vec![0_u64; 4];
        swap_bucket(&mut table, 1, 77, 0xABCD);
        let kept = swap_bucket(&mut table, 1, 1 << 33, 0x1234);
        assert_eq!(
            kept,
            BucketEntry {
                position: 77,
                tag: 0xABCD
            }
        );
        let still = swap_bucket(&mut table, 1, 78, 0x5678);
        assert_eq!(
            still,
            BucketEntry {
                position: 77,
                tag: 0xABCD
            }
        );
    }

    /// The tag is part of every key the tables hash (5 to 8 bytes): two words whose
    /// keys agree have the same tag, so the tag never refuses a candidate that agrees.
    #[test]
    fn neutral_the_tag_never_refuses_an_agreeing_candidate() {
        for key_bytes in 5..=8_u32 {
            let mask = u64::MAX >> (64 - 8 * key_bytes);
            for index in 0..20_000_u64 {
                let word = index.wrapping_mul(0x9E37_79B9_7F4A_7C15);
                let other = (word & mask) | (index.wrapping_mul(0xD6E8_FEB8_6659_FD93) & !mask);
                assert_eq!(tag_of(word), tag_of(other), "{key_bytes} bytes");
            }
        }
    }

    #[test]
    fn inverse_every_stored_position_and_tag_comes_back() {
        let mut table = vec![0_u64; 1];
        let mut previous = BucketEntry {
            position: 0,
            tag: 0,
        };
        for index in 0..10_000_u64 {
            let position = usize::try_from(index * 429_497).unwrap_or(0);
            let word = index.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let returned = swap_bucket(&mut table, 0, position, word);
            assert_eq!(returned, previous);
            previous = BucketEntry {
                position,
                tag: tag_of(word),
            };
        }
    }

    #[test]
    fn derived_the_tag_is_the_words_first_four_bytes() {
        assert_eq!(tag_of(0x0102_0304_0506_0708), 0x0506_0708);
        let bytes = 0x0102_0304_0506_0708_u64.to_le_bytes();
        assert_eq!(
            tag_of(0x0102_0304_0506_0708).to_le_bytes(),
            [bytes[0], bytes[1], bytes[2], bytes[3]]
        );
    }
}

/// The second repeat offset on the lean path.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod second_probe_tests {
    use super::{
        FastMatchFinder, FastParameters, HashTables, InsideIndexing, LastThenSecondOffsets,
        MatchSearch, RepeatProbe, RepeatProbeAt, RepeatsAhead, ShortestMatchLook, read_u32,
        read_word,
    };

    fn parameters(window_bytes: usize) -> FastParameters {
        FastParameters {
            short_hash_log: 12,
            short_match_bytes: 5,
            long_hash_log: Some(13),
            skip_strength: 8,
            initial_step: 1,
            window_bytes,
            repeat_probe: RepeatProbe::LastThenSecond,
            inside_indexing: InsideIndexing::ByMatchLength,
            shortest_match_look: ShortestMatchLook::FirstMatch,
        }
    }

    fn patterned(length: usize) -> Vec<u8> {
        (0..length)
            .map(|index| u8::try_from((index * 7 + index / 13) % 251).unwrap())
            .collect()
    }

    fn search(input: &[u8], repeat_offsets: [u32; 3]) -> MatchSearch {
        MatchSearch {
            anchor: 0,
            search_end: input.len() - 8,
            block_end: input.len(),
            repeat_offsets,
        }
    }

    #[test]
    fn passing_the_second_offset_is_found_when_the_last_fails() {
        let input = patterned(2_000);
        let finder =
            FastMatchFinder::with_tables(&input, parameters(1 << 16), HashTables::default());
        let repeats = finder.repeats_ahead::<LastThenSecondOffsets>(search(&input, [5, 91, 7]));
        let word = read_word(&input, 500).unwrap();
        let expected_second = read_u32(&input, 501 - 91) == read_u32(&input, 501);
        let expected_last = read_u32(&input, 501 - 5) == read_u32(&input, 501);
        let hit = repeats.hit(&input, 500, word);
        assert_eq!(hit.is_some(), expected_last || expected_second);
    }

    #[test]
    fn breaking_a_second_offset_past_the_window_is_never_probed() {
        let input = patterned(2_000);
        let finder = FastMatchFinder::with_tables(&input, parameters(64), HashTables::default());
        let repeats = finder.repeats_ahead::<LastThenSecondOffsets>(search(&input, [1, 65, 4]));
        assert_eq!(repeats.second_probe, None);
    }

    /// The lean probe decides as the general probe does, at every position and offset
    /// within the window.
    #[test]
    fn neutral_the_lean_second_probe_decides_as_the_general_one() {
        let input = patterned(1_500);
        let search_end = input.len() - 8;
        for second_offset in [1_usize, 2, 13, 91, 251, 900] {
            let repeats = RepeatsAhead {
                last_offset: 0,
                second_probe: Some(second_offset),
                search_end,
                window_bytes: 1 << 16,
            };
            for position in 0..search_end {
                let word = read_word(&input, position).unwrap();
                let general = RepeatProbeAt {
                    position: position + 1,
                    value: read_u32(&input, position + 1).unwrap(),
                    window_bytes: 1 << 16,
                };
                let expected = position + 1 < search_end && general.repeats(&input, second_offset);
                assert_eq!(
                    repeats.hit(&input, position, word).is_some(),
                    expected,
                    "{second_offset} at {position}"
                );
            }
        }
    }

    /// A match at the second offset after literals is written with repeat code 2, which
    /// the decoder reads back as that offset.
    #[test]
    fn inverse_a_second_offset_match_is_written_as_repeat_code_two() {
        let mut input = Vec::new();
        for index in 0..300_u32 {
            input.extend_from_slice(b"ABCDEFGHIJKLMNOP");
            input.extend_from_slice(&index.wrapping_mul(2_654_435_761).to_le_bytes());
        }
        let mut finder =
            FastMatchFinder::with_tables(&input, parameters(1 << 16), HashTables::default());
        let mut repeat_offsets = [7, 20, 3];
        let parse = finder.parse_block(0, input.len(), &mut repeat_offsets);
        assert!(
            parse
                .sequences
                .iter()
                .any(|sequence| sequence.offset_value == 2 && sequence.literals_length > 0)
        );
    }

    #[test]
    fn derived_an_offset_of_zero_is_never_probed() {
        let input = patterned(400);
        let finder =
            FastMatchFinder::with_tables(&input, parameters(1 << 16), HashTables::default());
        let repeats = finder.repeats_ahead::<LastThenSecondOffsets>(search(&input, [0, 0, 4]));
        assert_eq!(repeats.second_probe, None);
        assert_eq!(repeats.last_offset, 0);
    }
}

/// The last position out of the main loop.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod last_position_tests {
    use super::{
        FastMatchFinder, FastParameters, HashTables, InsideIndexing, LastOffset, MatchSearch,
        RepeatProbe, ShortestMatchLook, read_word,
    };
    use crate::sequences::{INITIAL_REPEAT_OFFSETS, resolve_offset};

    fn parameters() -> FastParameters {
        FastParameters {
            short_hash_log: 12,
            short_match_bytes: 6,
            long_hash_log: None,
            skip_strength: 8,
            initial_step: 1,
            window_bytes: 1 << 16,
            repeat_probe: RepeatProbe::Last,
            inside_indexing: InsideIndexing::Ends,
            shortest_match_look: ShortestMatchLook::FirstMatch,
        }
    }

    fn replayed(input: &[u8]) -> Vec<u8> {
        let mut finder = FastMatchFinder::with_tables(input, parameters(), HashTables::default());
        let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
        let parse = finder.parse_block(0, input.len(), &mut repeat_offsets);
        let mut output = Vec::new();
        let mut offsets = INITIAL_REPEAT_OFFSETS;
        let mut literal_position = 0;
        for sequence in &parse.sequences {
            let literal_end = literal_position + sequence.literals_length as usize;
            output.extend_from_slice(&parse.literals[literal_position..literal_end]);
            literal_position = literal_end;
            let offset = resolve_offset(
                sequence.offset_value,
                sequence.literals_length,
                &mut offsets,
            )
            .unwrap() as usize;
            for _ in 0..sequence.match_length {
                output.push(output[output.len() - offset]);
            }
        }
        output.extend_from_slice(&parse.literals[literal_position..]);
        output
    }

    /// 39 distinct bytes, then the first 9 again, so that they start at the last position
    /// searched (9 bytes before the end, the last with a whole word before the search's
    /// end): the table still finds them there.
    #[test]
    fn passing_a_match_at_the_last_position_is_still_found() {
        let distinct: Vec<u8> = (0..39_u8)
            .map(|index| index.wrapping_mul(37).wrapping_add(11))
            .collect();
        let mut input = distinct.clone();
        input.extend_from_slice(&distinct[..9]);
        let mut finder = FastMatchFinder::with_tables(&input, parameters(), HashTables::default());
        let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
        let parse = finder.parse_block(0, input.len(), &mut repeat_offsets);
        assert_eq!(parse.sequences.len(), 1);
        assert_eq!(parse.sequences[0].offset_value, 39 + 3);
    }

    /// A search whose anchor is the last position probes no repeat ahead of it (there is
    /// no position ahead to start one): only the tables answer.
    #[test]
    fn breaking_the_last_position_never_probes_a_repeat_ahead() {
        let input = vec![5_u8; 64];
        let mut finder = FastMatchFinder::with_tables(&input, parameters(), HashTables::default());
        let search = MatchSearch {
            anchor: input.len() - 9,
            search_end: input.len() - 8,
            block_end: input.len(),
            repeat_offsets: [1, 4, 8],
        };
        let hit = finder.search_hit::<super::ShortTableOnly, LastOffset>(search);
        assert!(!matches!(hit, Some(super::Hit::Repeat { .. })));
    }

    /// Before the last position, the main loop's probe and the tests' form agree.
    #[test]
    fn neutral_the_probe_before_the_end_agrees_with_the_checked_probe() {
        let input: Vec<u8> = (0..500_u32)
            .map(|index| u8::try_from(index % 7).unwrap())
            .collect();
        let finder = FastMatchFinder::with_tables(&input, parameters(), HashTables::default());
        let search = MatchSearch {
            anchor: 0,
            search_end: input.len() - 8,
            block_end: input.len(),
            repeat_offsets: [7, 14, 21],
        };
        let repeats = finder.repeats_ahead::<LastOffset>(search);
        for position in 0..search.search_end - 1 {
            let word = read_word(&input, position).unwrap();
            assert_eq!(
                repeats.hit(&input, position, word).is_some(),
                repeats.hit_before_the_end(&input, position, word).is_some(),
                "{position}"
            );
        }
    }

    #[test]
    fn inverse_inputs_of_every_short_length_rebuild_from_their_parse() {
        for length in 0..200_usize {
            let input: Vec<u8> = (0..length)
                .map(|index| u8::try_from(index % 13).unwrap())
                .collect();
            assert_eq!(replayed(&input), input, "{length} bytes");
        }
    }

    /// Lengths around a word: the last position's lookup reads exactly up to the end.
    #[test]
    fn derived_the_last_lookup_reads_no_byte_past_the_block() {
        for length in 8..40_usize {
            let mut input = vec![9_u8; length];
            input.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
            let block_end = length;
            let mut finder =
                FastMatchFinder::with_tables(&input, parameters(), HashTables::default());
            let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
            let parse = finder.parse_block(0, block_end, &mut repeat_offsets);
            let covered: u32 = parse
                .sequences
                .iter()
                .map(|sequence| sequence.literals_length + sequence.match_length)
                .sum();
            assert!(covered as usize + parse.literals.len() >= block_end);
            assert!(covered as usize <= block_end, "{length}");
        }
    }
}

/// The loop's bound in one comparison, below 2^32.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod loop_bound_tests {
    use super::{
        BucketEntry, FastMatchFinder, FastParameters, HashTables, Hit, InsideIndexing,
        LARGEST_STORED_POSITION, LastOffset, MatchSearch, RepeatProbe, ShortTableOnly,
        ShortestMatchLook, hash_bucket, read_word, swap_bucket, tag_of,
    };

    fn parameters() -> FastParameters {
        FastParameters {
            short_hash_log: 12,
            short_match_bytes: 6,
            long_hash_log: None,
            skip_strength: 8,
            initial_step: 1,
            window_bytes: 1 << 16,
            repeat_probe: RepeatProbe::Last,
            inside_indexing: InsideIndexing::Ends,
            shortest_match_look: ShortestMatchLook::FirstMatch,
        }
    }

    /// Bytes from `SplitMix64` words (Steele, Lea, Flood, OOPSLA 2014): no repeat of 6
    /// bytes by chance in a few hundred.
    fn distinct(length: usize) -> Vec<u8> {
        (0..length as u64)
            .map(|index| {
                let mut mixed = index.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                (mixed ^ (mixed >> 31)).to_le_bytes()[0]
            })
            .collect()
    }

    /// With no match to find, every position searched is stored in its bucket (unless
    /// a later position took it), with its tag.
    #[test]
    fn passing_every_searched_position_is_stored_with_its_tag() {
        let input = distinct(200);
        let mut finder = FastMatchFinder::with_tables(&input, parameters(), HashTables::default());
        let search = MatchSearch {
            anchor: 0,
            search_end: input.len() - 8,
            block_end: input.len(),
            repeat_offsets: [100_000, 100_000, 100_000],
        };
        assert!(
            finder
                .search_hit::<ShortTableOnly, LastOffset>(search)
                .is_none()
        );
        let last = search.search_end - 1;
        let word = read_word(&input, last).unwrap();
        let bucket = hash_bucket(word, finder.shifts.short_key, finder.shifts.short_index);
        let mut probe_table = finder.short.clone();
        let stored = swap_bucket(&mut probe_table, bucket, 0, 0);
        assert_eq!(
            stored,
            BucketEntry {
                position: last,
                tag: tag_of(word)
            }
        );
    }

    #[test]
    fn breaking_a_block_shorter_than_a_word_finds_nothing() {
        let input = distinct(20);
        let mut finder = FastMatchFinder::with_tables(&input, parameters(), HashTables::default());
        let search = MatchSearch {
            anchor: 0,
            search_end: 1,
            block_end: 8,
            repeat_offsets: [1, 4, 8],
        };
        assert!(
            finder
                .search_hit::<ShortTableOnly, LastOffset>(search)
                .is_none()
        );
    }

    /// A repeated record is found at the same place whatever the size of the input
    /// around it: the bound changes nothing below 4 GiB.
    #[test]
    fn neutral_the_bound_changes_no_match_below_4_gib() {
        let mut input = distinct(300);
        input.extend_from_slice(&distinct(300)[..40]);
        let mut finder = FastMatchFinder::with_tables(&input, parameters(), HashTables::default());
        let search = MatchSearch {
            anchor: 0,
            search_end: input.len() - 8,
            block_end: input.len(),
            repeat_offsets: [100_000, 100_000, 100_000],
        };
        let hit = finder.search_hit::<ShortTableOnly, LastOffset>(search);
        assert!(matches!(
            hit,
            Some(Hit::Short {
                position: 300,
                candidate: 0
            })
        ));
    }

    #[test]
    fn inverse_the_largest_stored_position_comes_back_unchanged() {
        let mut table = vec![0_u64; 2];
        swap_bucket(&mut table, 1, LARGEST_STORED_POSITION, 0xDEAD_BEEF);
        let back = swap_bucket(&mut table, 1, 0, 0);
        assert_eq!(
            back,
            BucketEntry {
                position: LARGEST_STORED_POSITION,
                tag: 0xDEAD_BEEF
            }
        );
    }

    #[test]
    fn derived_the_largest_stored_position_is_the_largest_u32() {
        assert_eq!(
            u64::try_from(LARGEST_STORED_POSITION).unwrap(),
            u64::from(u32::MAX)
        );
    }
}

/// The wide literal copy and the reach of the double fast levels' inside indexing.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod reach_and_wide_copy_tests {
    use super::{
        FastMatchFinder, FastParameters, FoundMatch, HashTables, INDEXED_REACH_BYTES,
        InsideIndexing, LITERAL_CHUNK_BYTES, RepeatProbe, ShortestMatchLook, append_literals_wide,
        hash_bucket, read_word, swap_bucket,
    };

    fn parameters() -> FastParameters {
        FastParameters {
            short_hash_log: 14,
            short_match_bytes: 5,
            long_hash_log: Some(14),
            skip_strength: 8,
            initial_step: 1,
            window_bytes: 1 << 16,
            repeat_probe: RepeatProbe::LastThenSecond,
            inside_indexing: InsideIndexing::ByMatchLength,
            shortest_match_look: ShortestMatchLook::FirstMatch,
        }
    }

    /// Bytes from `SplitMix64` words (Steele, Lea, Flood, OOPSLA 2014).
    fn distinct(length: usize) -> Vec<u8> {
        (0..length as u64)
            .map(|index| {
                let mut mixed = index.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                (mixed ^ (mixed >> 31)).to_le_bytes()[0]
            })
            .collect()
    }

    /// The positions of `range` that the short table holds.
    fn indexed_positions(
        finder: &FastMatchFinder<'_>,
        input: &[u8],
        range: std::ops::Range<usize>,
    ) -> Vec<usize> {
        let mut indexed = Vec::new();
        for position in range {
            let word = read_word(input, position).unwrap();
            let bucket = hash_bucket(word, finder.shifts.short_key, finder.shifts.short_index);
            let mut probe_table = finder.short.clone();
            if swap_bucket(&mut probe_table, bucket, 0, 0).position == position {
                indexed.push(position);
            }
        }
        indexed
    }

    #[test]
    fn passing_the_wide_copy_appends_exactly_the_run() {
        let input = distinct(300);
        for start in [0, 1, 7, 100] {
            for length in 0..=3 * LITERAL_CHUNK_BYTES {
                let mut destination = vec![0xAA; 3];
                append_literals_wide(
                    &mut destination,
                    &input,
                    start,
                    &input[start..start + length],
                );
                assert_eq!(
                    destination[3..],
                    input[start..start + length],
                    "{start} {length}"
                );
            }
        }
    }

    /// A run whose last chunk would read past the input is copied exactly.
    #[test]
    fn breaking_a_run_too_close_to_the_end_is_copied_without_a_wide_read() {
        let input = distinct(40);
        for length in 1..LITERAL_CHUNK_BYTES {
            let start = input.len() - length;
            let mut destination = Vec::new();
            append_literals_wide(&mut destination, &input, start, &input[start..]);
            assert_eq!(destination, input[start..], "{length}");
        }
    }

    #[test]
    fn neutral_the_bytes_already_appended_are_untouched() {
        let input = distinct(100);
        let earlier: Vec<u8> = (0..50).collect();
        let mut destination = earlier.clone();
        append_literals_wide(&mut destination, &input, 10, &input[10..27]);
        assert_eq!(destination[..earlier.len()], earlier[..]);
        assert_eq!(destination.len(), earlier.len() + 17);
    }

    #[test]
    fn inverse_runs_appended_one_after_another_rebuild_the_input() {
        let input = distinct(500);
        let cuts = [0, 3, 19, 20, 64, 65, 200, 333, 499, 500];
        let mut destination = Vec::new();
        for pair in cuts.windows(2) {
            let run = &input[pair[0]..pair[1]];
            append_literals_wide(&mut destination, &input, pair[0], run);
        }
        assert_eq!(destination, input);
    }

    /// A long match is indexed at its second and third positions, every second position from
    /// its fifth within its first 16 bytes, then at its last two; a match of 16 bytes the same
    /// way.
    #[test]
    fn derived_a_match_is_indexed_over_its_first_16_bytes_and_its_end() {
        let input = distinct(400);
        let search_end = input.len() - 8;
        let mut finder = FastMatchFinder::with_tables(&input, parameters(), HashTables::default());
        let long_match = FoundMatch {
            start: 100,
            length: 100,
            offset: 50,
        };
        finder.index_inside(long_match, search_end);
        let long_indexed = indexed_positions(&finder, &input, 100..200);
        assert_eq!(
            long_indexed,
            [101, 102, 104, 106, 108, 110, 112, 114, 198, 199]
        );
        let reach_match = FoundMatch {
            start: 250,
            length: INDEXED_REACH_BYTES,
            offset: 50,
        };
        finder.index_inside(reach_match, search_end);
        let reach_indexed = indexed_positions(&finder, &input, 250..266);
        assert_eq!(reach_indexed, [251, 252, 254, 256, 258, 260, 262, 264, 265]);
    }
}

/// The block's parse compiled per table layout and repeat probe, the search inlined.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod block_parse_tests {
    use super::{BlockParse, FastMatchFinder, HashTables};
    use crate::encode::tests_support_fast_parameters;
    use crate::sequences::INITIAL_REPEAT_OFFSETS;

    /// Records of 40 bytes, a few fields changing from one to the next.
    fn records(count: u32) -> Vec<u8> {
        let mut input = Vec::new();
        for index in 0..count {
            input.extend_from_slice(&index.to_le_bytes());
            input.extend_from_slice(&[0x5A; 20]);
            input.extend_from_slice(&(index.wrapping_mul(2_654_435_761)).to_le_bytes());
            input.extend_from_slice(&[0xC3; 12]);
        }
        input
    }

    fn parse_of(input: &[u8], level: u8, start: usize, end: usize) -> BlockParse {
        let parameters = tests_support_fast_parameters(level);
        let mut finder = FastMatchFinder::with_tables(input, parameters, HashTables::default());
        let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
        let mut parse = BlockParse::default();
        finder.parse_block_into(start, end, &mut repeat_offsets, &mut parse);
        parse
    }

    fn covered_bytes(parse: &BlockParse) -> usize {
        let matched: u32 = parse
            .sequences
            .iter()
            .map(|sequence| sequence.match_length)
            .sum();
        parse.literals.len() + usize::try_from(matched).unwrap()
    }

    #[test]
    fn passing_a_later_block_covers_exactly_its_span() {
        let input = records(500);
        for level in [1, 3] {
            let parse = parse_of(&input, level, 7_000, 15_000);
            assert!(!parse.sequences.is_empty(), "level {level}");
            assert_eq!(covered_bytes(&parse), 8_000, "level {level}");
        }
    }

    #[test]
    fn breaking_an_empty_span_gives_an_empty_parse() {
        let input = records(10);
        for level in [1, 3] {
            let parse = parse_of(&input, level, 100, 100);
            assert!(parse.sequences.is_empty() && parse.literals.is_empty());
        }
    }

    #[test]
    fn neutral_a_block_parsed_twice_from_fresh_tables_gives_the_same_parse() {
        let input = records(300);
        for level in [1, 3] {
            let first = parse_of(&input, level, 0, input.len());
            let second = parse_of(&input, level, 0, input.len());
            assert_eq!(first.sequences, second.sequences, "level {level}");
            assert_eq!(first.literals, second.literals, "level {level}");
        }
    }

    /// The first block's literals start with the input's first bytes, and the parse
    /// covers the whole block: what the decoder rebuilds from its start.
    #[test]
    fn inverse_the_first_block_starts_with_its_first_bytes_as_literals() {
        let input = records(300);
        for level in [1, 3] {
            let parse = parse_of(&input, level, 0, input.len());
            assert_eq!(parse.literals[..4], input[..4], "level {level}");
            assert_eq!(covered_bytes(&parse), input.len(), "level {level}");
        }
    }

    #[test]
    fn derived_every_match_is_at_least_the_shortest_a_fast_level_takes() {
        let input = records(300);
        for level in [1, 3] {
            let parse = parse_of(&input, level, 0, input.len());
            for sequence in &parse.sequences {
                assert!(sequence.match_length >= 4, "level {level}: {sequence:?}");
            }
        }
    }
}

/// The fast levels' search in pairs of positions, the last offset probed two positions ahead
/// then one byte back.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod pair_search_tests {
    use super::{
        FastMatchFinder, FastParameters, HashTables, Hit, InsideIndexing, MatchSearch,
        PAIR_POSITIONS, RepeatProbe, ShortestMatchLook, SkipWalk, read_word,
    };
    use crate::sequences::{INITIAL_REPEAT_OFFSETS, resolve_offset};

    fn parameters() -> FastParameters {
        FastParameters {
            short_hash_log: 12,
            short_match_bytes: 6,
            long_hash_log: None,
            skip_strength: 8,
            initial_step: 1,
            window_bytes: 1 << 16,
            repeat_probe: RepeatProbe::Last,
            inside_indexing: InsideIndexing::Ends,
            shortest_match_look: ShortestMatchLook::FirstMatch,
        }
    }

    /// Bytes from `SplitMix64` words (Steele, Lea, Flood, OOPSLA 2014).
    fn distinct(length: usize) -> Vec<u8> {
        (0..length as u64)
            .map(|index| {
                let mut mixed = index.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                (mixed ^ (mixed >> 31)).to_le_bytes()[0]
            })
            .collect()
    }

    /// 100 distinct bytes, then the first 30 again from `copy_start` on (offset
    /// `copy_start`), then distinct bytes again.
    fn with_copy(copy_start: usize) -> Vec<u8> {
        let mut input = distinct(copy_start);
        let head = input[..30].to_vec();
        input.extend_from_slice(&head);
        input.extend_from_slice(&distinct(200)[100..]);
        input
    }

    fn pair_hit(input: &[u8], anchor: usize, last_offset: u32) -> Option<Hit> {
        let mut finder = FastMatchFinder::with_tables(input, parameters(), HashTables::default());
        let search = MatchSearch {
            anchor,
            search_end: input.len() - 8,
            block_end: input.len(),
            repeat_offsets: [last_offset, 50_000, 60_000],
        };
        finder.search_hit_in_pairs(search)
    }

    fn replayed(input: &[u8]) -> Vec<u8> {
        let mut finder = FastMatchFinder::with_tables(input, parameters(), HashTables::default());
        let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
        let parse = finder.parse_block(0, input.len(), &mut repeat_offsets);
        let mut output = Vec::new();
        let mut offsets = INITIAL_REPEAT_OFFSETS;
        let mut literal_position = 0;
        for sequence in &parse.sequences {
            let literal_end = literal_position + sequence.literals_length as usize;
            output.extend_from_slice(&parse.literals[literal_position..literal_end]);
            literal_position = literal_end;
            let offset = resolve_offset(
                sequence.offset_value,
                sequence.literals_length,
                &mut offsets,
            )
            .unwrap() as usize;
            for _ in 0..sequence.match_length {
                output.push(output[output.len() - offset]);
            }
        }
        output.extend_from_slice(&parse.literals[literal_position..]);
        output
    }

    /// The pair at 98 probes the last offset at 100, where the copy starts: a repeat,
    /// before any table lookup.
    #[test]
    fn passing_a_repeat_two_positions_ahead_of_the_pair_is_found() {
        let input = with_copy(100);
        let hit = pair_hit(&input, 98, 100);
        assert!(matches!(
            hit,
            Some(Hit::Repeat {
                position: 100,
                offset: 100
            })
        ));
    }

    #[test]
    fn breaking_an_offset_of_zero_or_past_the_position_is_never_probed() {
        let input = with_copy(100);
        let finder = FastMatchFinder::with_tables(&input, parameters(), HashTables::default());
        for last_offset in [0, 101, 5_000] {
            let search = MatchSearch {
                anchor: 98,
                search_end: input.len() - 8,
                block_end: input.len(),
                repeat_offsets: [last_offset, 50_000, 60_000],
            };
            let repeats = finder.repeats_ahead::<super::LastOffset>(search);
            let word = read_word(&input, 98).unwrap();
            assert!(
                repeats.last_two_ahead(&input, 98, word).is_none(),
                "offset {last_offset}"
            );
        }
    }

    /// The pair at 99 probes 101; the byte before agrees too (the copy starts at 100):
    /// the repeat starts one byte back, where its bytes start.
    #[test]
    fn neutral_one_byte_back_the_repeat_starts_where_its_bytes_start() {
        let input = with_copy(100);
        let hit = pair_hit(&input, 99, 100);
        assert!(matches!(
            hit,
            Some(Hit::Repeat {
                position: 100,
                offset: 100
            })
        ));
    }

    /// Inputs of every short length and two periods, so that the pairs stop at every
    /// distance from the last position: the decoder's rules rebuild each.
    #[test]
    fn inverse_inputs_ending_at_every_distance_from_a_pair_rebuild() {
        for period in [13_usize, 29] {
            for length in 0..300_usize {
                let input: Vec<u8> = (0..length)
                    .map(|index| u8::try_from(index % period).unwrap())
                    .collect();
                assert_eq!(replayed(&input), input, "period {period}, {length} bytes");
            }
        }
    }

    #[test]
    fn derived_pairs_start_two_positions_apart_then_one_more_per_stride() {
        let mut walk = SkipWalk::stepping_from(0, 3, PAIR_POSITIONS);
        let mut positions = vec![0];
        for _ in 0..6 {
            positions.push(walk.next(*positions.last().unwrap()));
        }
        assert_eq!(positions, [0, 2, 4, 6, 8, 11, 14]);
    }
}

/// The first step of a search, set above 1 by the negative levels only.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod initial_step_tests {
    use super::{
        FastMatchFinder, FastParameters, HashTables, InsideIndexing, LastOffset, MatchSearch,
        PAIR_POSITIONS, RepeatProbe, ShortTableOnly, ShortestMatchLook, SkipWalk, hash_bucket,
        read_word, swap_bucket,
    };
    use crate::encode::tests_support_fast_parameters;
    use crate::sequences::{INITIAL_REPEAT_OFFSETS, resolve_offset};

    fn parameters(long_hash_log: Option<u32>, initial_step: usize) -> FastParameters {
        let (repeat_probe, inside_indexing) = match long_hash_log {
            None => (RepeatProbe::Last, InsideIndexing::Ends),
            Some(_) => (RepeatProbe::LastThenSecond, InsideIndexing::ByMatchLength),
        };
        FastParameters {
            short_hash_log: 12,
            short_match_bytes: 5,
            long_hash_log,
            skip_strength: 8,
            initial_step,
            window_bytes: 1 << 16,
            repeat_probe,
            inside_indexing,
            shortest_match_look: ShortestMatchLook::FirstMatch,
        }
    }

    /// Bytes from `SplitMix64` words (Steele, Lea, Flood, OOPSLA 2014).
    fn distinct(length: usize) -> Vec<u8> {
        (0..length as u64)
            .map(|index| {
                let mut mixed = index.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                (mixed ^ (mixed >> 31)).to_le_bytes()[0]
            })
            .collect()
    }

    fn replayed(input: &[u8], parameters: FastParameters) -> Vec<u8> {
        let mut finder = FastMatchFinder::with_tables(input, parameters, HashTables::default());
        let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
        let parse = finder.parse_block(0, input.len(), &mut repeat_offsets);
        let mut output = Vec::new();
        let mut offsets = INITIAL_REPEAT_OFFSETS;
        let mut literal_position = 0;
        for sequence in &parse.sequences {
            let literal_end = literal_position + sequence.literals_length as usize;
            output.extend_from_slice(&parse.literals[literal_position..literal_end]);
            literal_position = literal_end;
            let offset = resolve_offset(
                sequence.offset_value,
                sequence.literals_length,
                &mut offsets,
            )
            .unwrap() as usize;
            for _ in 0..sequence.match_length {
                output.push(output[output.len() - offset]);
            }
        }
        output.extend_from_slice(&parse.literals[literal_position..]);
        output
    }

    /// The positions of `range` that the short table holds.
    fn indexed_positions(
        finder: &FastMatchFinder<'_>,
        input: &[u8],
        range: std::ops::Range<usize>,
    ) -> Vec<usize> {
        let mut indexed = Vec::new();
        for position in range {
            let word = read_word(input, position).unwrap();
            let bucket = hash_bucket(word, finder.shifts.short_key, finder.shifts.short_index);
            let mut probe_table = finder.short.clone();
            if swap_bucket(&mut probe_table, bucket, 0, 0).position == position {
                indexed.push(position);
            }
        }
        indexed
    }

    /// A search over bytes without any repeat looks up (and indexes) every position with a
    /// first step of 1, every other one with a first step of 2.
    #[test]
    fn passing_a_first_step_of_two_looks_every_other_position_up() {
        let input = distinct(300);
        for (initial_step, expected) in [(1, vec![10, 11, 12, 13]), (2, vec![10, 12])] {
            // A table large enough that no later position takes these positions' buckets.
            let large_table = FastParameters {
                short_hash_log: 16,
                ..parameters(None, initial_step)
            };
            let mut finder =
                FastMatchFinder::with_tables(&input, large_table, HashTables::default());
            let search = MatchSearch {
                anchor: 0,
                search_end: input.len() - 8,
                block_end: input.len(),
                repeat_offsets: [50_000, 60_000, 70_000],
            };
            let hit = finder.search_hit::<ShortTableOnly, LastOffset>(search);
            assert!(hit.is_none(), "step {initial_step}");
            assert_eq!(indexed_positions(&finder, &input, 10..14), expected);
        }
    }

    #[test]
    fn breaking_a_first_step_of_zero_is_held_to_one() {
        let input = distinct(300);
        let finder =
            FastMatchFinder::with_tables(&input, parameters(None, 0), HashTables::default());
        assert_eq!(finder.parameters.initial_step, 1);
        assert_eq!(replayed(&input, parameters(None, 0)), input);
    }

    /// Levels 1 to 4 keep a first step of 1: their frames are those the size pins of
    /// `tests/sample_sizes.rs` hold.
    #[test]
    fn neutral_levels_one_to_four_look_every_position_up_first() {
        for level in 1..=4 {
            assert_eq!(
                tests_support_fast_parameters(level).initial_step,
                1,
                "level {level}"
            );
        }
    }

    #[test]
    fn inverse_a_parse_with_a_longer_first_step_still_rebuilds_its_block() {
        let mut input = Vec::new();
        for record in 0..200_u32 {
            input.extend_from_slice(&record.to_le_bytes());
            input.extend_from_slice(&[0x33; 17]);
        }
        for long_hash_log in [None, Some(14)] {
            for initial_step in [2, 3, 7] {
                let rebuilt = replayed(&input, parameters(long_hash_log, initial_step));
                assert_eq!(rebuilt, input, "{long_hash_log:?} step {initial_step}");
            }
        }
    }

    /// The fast levels' pairs start `initial_step` after the second position of the pair
    /// before: zstd's `--fast=N` pairs, `N + 1` apart, are an initial step of N.
    #[test]
    fn derived_pairs_start_one_position_more_than_the_initial_step_apart() {
        let initial_step = 3;
        let first_step = initial_step + PAIR_POSITIONS - 1;
        let mut walk = SkipWalk::stepping_from(0, 8, first_step);
        let mut position = 0;
        for _ in 0..3 {
            let next = walk.next(position);
            assert_eq!(next - position, initial_step + 1);
            position = next;
        }
    }
}

/// The positions of a pair a hit leaves unlooked-up, indexed all the same.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod pair_indexing_tests {
    use super::{
        FastMatchFinder, FastParameters, HashTables, Hit, InsideIndexing, MatchSearch, RepeatProbe,
        ShortestMatchLook, hash_bucket, read_word, swap_bucket,
    };
    use crate::sequences::{INITIAL_REPEAT_OFFSETS, resolve_offset};

    fn parameters() -> FastParameters {
        FastParameters {
            short_hash_log: 16,
            short_match_bytes: 6,
            long_hash_log: None,
            skip_strength: 8,
            initial_step: 1,
            window_bytes: 1 << 16,
            repeat_probe: RepeatProbe::Last,
            inside_indexing: InsideIndexing::Ends,
            shortest_match_look: ShortestMatchLook::FirstMatch,
        }
    }

    /// Bytes from `SplitMix64` words (Steele, Lea, Flood, OOPSLA 2014).
    fn distinct(length: usize, salt: u64) -> Vec<u8> {
        (0..length as u64)
            .map(|index| {
                let seed = index.wrapping_add(salt.wrapping_mul(1_000_003));
                let mut mixed = seed.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                (mixed ^ (mixed >> 31)).to_le_bytes()[0]
            })
            .collect()
    }

    /// 100 distinct bytes, then the first 30 again from 100 on, then other bytes.
    fn with_copy() -> Vec<u8> {
        let mut input = distinct(100, 0);
        let head = input[..30].to_vec();
        input.extend_from_slice(&head);
        input.extend_from_slice(&distinct(100, 1));
        input
    }

    fn is_indexed(finder: &FastMatchFinder<'_>, input: &[u8], position: usize) -> bool {
        let word = read_word(input, position).unwrap();
        let bucket = hash_bucket(word, finder.shifts.short_key, finder.shifts.short_index);
        let mut probe_table = finder.short.clone();
        swap_bucket(&mut probe_table, bucket, 0, 0).position == position
    }

    fn pair_search(finder: &mut FastMatchFinder<'_>, anchor: usize, last_offset: u32) -> Hit {
        let search = MatchSearch {
            anchor,
            search_end: finder.input.len() - 8,
            block_end: finder.input.len(),
            repeat_offsets: [last_offset, 50_000, 60_000],
        };
        finder.search_hit_in_pairs(search).unwrap()
    }

    /// The pair at 98 hits the last offset at 100: positions 98 and 99, never looked up,
    /// are in the table.
    #[test]
    fn passing_a_repeat_two_ahead_indexes_both_positions_of_its_pair() {
        let input = with_copy();
        let mut finder = FastMatchFinder::with_tables(&input, parameters(), HashTables::default());
        let hit = pair_search(&mut finder, 98, 100);
        assert!(matches!(hit, Hit::Repeat { position: 100, .. }));
        assert!(is_indexed(&finder, &input, 98));
        assert!(is_indexed(&finder, &input, 99));
    }

    /// The match itself is not indexed by the search: its start is the parse's to index
    /// once the match is measured.
    #[test]
    fn breaking_the_position_a_repeat_starts_at_is_not_indexed_by_the_search() {
        let input = with_copy();
        let mut finder = FastMatchFinder::with_tables(&input, parameters(), HashTables::default());
        pair_search(&mut finder, 98, 100);
        assert!(!is_indexed(&finder, &input, 100));
    }

    /// A table hit at the pair's first position indexes its second, which it did not look
    /// up; the hit is the same.
    #[test]
    fn neutral_a_table_hit_keeps_its_answer_and_indexes_the_second_position() {
        let mut input = distinct(200, 2);
        let head = input[..40].to_vec();
        input.extend_from_slice(&head);
        input.extend_from_slice(&distinct(100, 3));
        let mut finder = FastMatchFinder::with_tables(&input, parameters(), HashTables::default());
        let hit = pair_search(&mut finder, 0, 100_000);
        assert!(matches!(
            hit,
            Hit::Short {
                position: 200,
                candidate: 0
            }
        ));
        assert!(is_indexed(&finder, &input, 201));
    }

    /// Records repeated at a constant distance, where repeats hit pairs all along: the
    /// decoder's rules rebuild the block.
    #[test]
    fn inverse_a_block_of_repeats_rebuilds_from_its_parse() {
        let mut input = Vec::new();
        for record in 0..400_u32 {
            input.extend_from_slice(&[0x5A; 9]);
            input.extend_from_slice(&(record % 7).to_le_bytes());
            input.extend_from_slice(&distinct(3, u64::from(record)));
        }
        let mut finder = FastMatchFinder::with_tables(&input, parameters(), HashTables::default());
        let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
        let parse = finder.parse_block(0, input.len(), &mut repeat_offsets);
        let mut output = Vec::new();
        let mut offsets = INITIAL_REPEAT_OFFSETS;
        let mut literal_position = 0;
        for sequence in &parse.sequences {
            let literal_end = literal_position + sequence.literals_length as usize;
            output.extend_from_slice(&parse.literals[literal_position..literal_end]);
            literal_position = literal_end;
            let offset = resolve_offset(
                sequence.offset_value,
                sequence.literals_length,
                &mut offsets,
            )
            .unwrap() as usize;
            for _ in 0..sequence.match_length {
                output.push(output[output.len() - offset]);
            }
        }
        output.extend_from_slice(&parse.literals[literal_position..]);
        assert_eq!(output, input);
    }

    /// A hit at the pair's second position leaves nothing unlooked-up in the pair: the
    /// table holds the first position, as its own look-up stored it.
    #[test]
    fn derived_a_hit_at_the_second_position_finds_the_first_already_indexed() {
        let mut input = distinct(201, 4);
        let head = input[..40].to_vec();
        input.extend_from_slice(&head);
        input.extend_from_slice(&distinct(100, 5));
        let mut finder = FastMatchFinder::with_tables(&input, parameters(), HashTables::default());
        let hit = pair_search(&mut finder, 0, 100_000);
        assert!(matches!(
            hit,
            Hit::Short {
                position: 201,
                candidate: 0
            }
        ));
        assert!(is_indexed(&finder, &input, 200));
    }
}

/// The positions inside a match indexed over the tables at their capacity, with one bound for
/// the match.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod inside_index_tests {
    use super::{
        FastMatchFinder, FastParameters, FoundMatch, HashTables, InsideIndexing, RepeatProbe,
        ShortestMatchLook, hash_bucket, read_word, swap_bucket,
    };

    fn parameters(long_hash_log: Option<u32>, inside_indexing: InsideIndexing) -> FastParameters {
        FastParameters {
            short_hash_log: 16,
            short_match_bytes: 5,
            long_hash_log,
            skip_strength: 8,
            initial_step: 1,
            window_bytes: 1 << 16,
            repeat_probe: RepeatProbe::Last,
            inside_indexing,
            shortest_match_look: ShortestMatchLook::FirstMatch,
        }
    }

    /// Bytes from `SplitMix64` words (Steele, Lea, Flood, OOPSLA 2014).
    fn distinct(length: usize) -> Vec<u8> {
        (0..length as u64)
            .map(|index| {
                let mut mixed = index.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                (mixed ^ (mixed >> 31)).to_le_bytes()[0]
            })
            .collect()
    }

    fn held(table: &[u64], bucket: usize) -> usize {
        let mut probe_table = table.to_vec();
        swap_bucket(&mut probe_table, bucket, 0, 0).position
    }

    fn short_indexed(finder: &FastMatchFinder<'_>, input: &[u8], position: usize) -> bool {
        let word = read_word(input, position).unwrap();
        let bucket = hash_bucket(word, finder.shifts.short_key, finder.shifts.short_index);
        held(&finder.short, bucket) == position
    }

    fn long_indexed(finder: &FastMatchFinder<'_>, input: &[u8], position: usize) -> bool {
        let word = read_word(input, position).unwrap();
        let bucket = hash_bucket(word, 0, finder.shifts.long_index);
        held(&finder.long, bucket) == position
    }

    fn indexed_after(
        input: &[u8],
        parameters: FastParameters,
        found: FoundMatch,
        search_end: usize,
    ) -> Vec<usize> {
        let mut finder = FastMatchFinder::with_tables(input, parameters, HashTables::default());
        finder.index_inside(found, search_end);
        (found.start..found.start + found.length)
            .filter(|position| {
                *position + 8 <= input.len() && short_indexed(&finder, input, *position)
            })
            .collect()
    }

    #[test]
    fn passing_the_fast_levels_index_two_past_the_start_and_two_before_the_end() {
        let input = distinct(400);
        let found = FoundMatch {
            start: 100,
            length: 40,
            offset: 50,
        };
        let indexed = indexed_after(&input, parameters(None, InsideIndexing::Ends), found, 392);
        assert_eq!(indexed, [102, 138]);
    }

    /// A match running past the search's end indexes nothing at or after it.
    #[test]
    fn breaking_no_position_at_or_past_the_search_end_is_indexed() {
        let input = distinct(400);
        let found = FoundMatch {
            start: 100,
            length: 40,
            offset: 50,
        };
        let parameters = parameters(None, InsideIndexing::ByMatchLength);
        let indexed = indexed_after(&input, parameters, found, 110);
        assert_eq!(indexed, [101, 102, 104, 106, 108]);
    }

    /// The one-bound indexing over the capacity tables indexes the positions the double fast
    /// levels' policy states, in their short table (by the match's length).
    #[test]
    fn neutral_the_by_length_policy_keeps_its_positions() {
        let input = distinct(400);
        let found = FoundMatch {
            start: 100,
            length: 40,
            offset: 50,
        };
        let parameters = parameters(Some(16), InsideIndexing::ByMatchLength);
        let indexed = indexed_after(&input, parameters, found, 392);
        assert_eq!(indexed, [101, 102, 104, 106, 108, 110, 112, 114, 138, 139]);
    }

    /// Each position the double fast levels index is in both tables.
    #[test]
    fn inverse_every_indexed_position_is_in_both_tables() {
        let input = distinct(400);
        let found = FoundMatch {
            start: 100,
            length: 40,
            offset: 50,
        };
        let parameters = parameters(Some(16), InsideIndexing::ByMatchLength);
        let mut finder = FastMatchFinder::with_tables(&input, parameters, HashTables::default());
        finder.index_inside(found, 392);
        for position in [101, 102, 104, 106, 108, 110, 112, 114, 138, 139] {
            assert!(short_indexed(&finder, &input, position), "{position}");
            assert!(long_indexed(&finder, &input, position), "{position}");
        }
    }

    /// The fast levels have no long table: their indexing never writes one.
    #[test]
    fn derived_the_fast_levels_leave_the_long_table_empty() {
        let input = distinct(400);
        let found = FoundMatch {
            start: 100,
            length: 40,
            offset: 50,
        };
        let mut finder = FastMatchFinder::with_tables(
            &input,
            parameters(None, InsideIndexing::Ends),
            HashTables::default(),
        );
        finder.index_inside(found, 392);
        assert!(finder.long.iter().all(|bucket| *bucket == 0));
    }
}

/// Level 3's indexing inside a match by its length.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod by_length_indexing_tests {
    use super::{
        FastMatchFinder, FastParameters, FoundMatch, HashTables, InsideIndexing, RepeatProbe,
        ShortestMatchLook, hash_bucket, read_word, swap_bucket,
    };
    use crate::encode::tests_support_fast_parameters;
    use crate::sequences::{INITIAL_REPEAT_OFFSETS, resolve_offset};

    fn parameters() -> FastParameters {
        FastParameters {
            short_hash_log: 16,
            short_match_bytes: 5,
            long_hash_log: Some(16),
            skip_strength: 8,
            initial_step: 1,
            window_bytes: 1 << 16,
            repeat_probe: RepeatProbe::LastThenSecond,
            inside_indexing: InsideIndexing::ByMatchLength,
            shortest_match_look: ShortestMatchLook::FirstMatch,
        }
    }

    /// Bytes from `SplitMix64` words (Steele, Lea, Flood, OOPSLA 2014).
    fn distinct(length: usize) -> Vec<u8> {
        (0..length as u64)
            .map(|index| {
                let mut mixed = index.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                (mixed ^ (mixed >> 31)).to_le_bytes()[0]
            })
            .collect()
    }

    fn held(table: &[u64], bucket: usize) -> usize {
        let mut probe_table = table.to_vec();
        swap_bucket(&mut probe_table, bucket, 0, 0).position
    }

    /// The positions of `range` held by the short table, then by the long one.
    fn indexed(
        finder: &FastMatchFinder<'_>,
        input: &[u8],
        range: std::ops::Range<usize>,
    ) -> (Vec<usize>, Vec<usize>) {
        let mut short = Vec::new();
        let mut long = Vec::new();
        for position in range {
            let word = read_word(input, position).unwrap();
            let short_bucket =
                hash_bucket(word, finder.shifts.short_key, finder.shifts.short_index);
            if held(&finder.short, short_bucket) == position {
                short.push(position);
            }
            let long_bucket = hash_bucket(word, 0, finder.shifts.long_index);
            if held(&finder.long, long_bucket) == position {
                long.push(position);
            }
        }
        (short, long)
    }

    fn indexed_after(found: FoundMatch, search_end: usize) -> (Vec<usize>, Vec<usize>) {
        let input = distinct(400);
        let mut finder = FastMatchFinder::with_tables(&input, parameters(), HashTables::default());
        finder.index_inside(found, search_end);
        indexed(&finder, &input, found.start..found.start + found.length)
    }

    /// A match of 5 bytes: its third position in both tables, the one before last in the
    /// long table, the last in the short one.
    #[test]
    fn passing_a_short_match_is_indexed_as_the_reference_indexes_it() {
        let found = FoundMatch {
            start: 100,
            length: 5,
            offset: 50,
        };
        let (short, long) = indexed_after(found, 392);
        assert_eq!(short, [102, 104]);
        assert_eq!(long, [102, 103]);
    }

    #[test]
    fn breaking_no_position_of_a_short_match_past_the_search_end_is_indexed() {
        let found = FoundMatch {
            start: 100,
            length: 5,
            offset: 50,
        };
        let (short, long) = indexed_after(found, 103);
        assert_eq!(short, [102]);
        assert_eq!(long, [102]);
    }

    /// Levels 3 and 4 index by length; the fast levels keep their two positions.
    #[test]
    fn neutral_the_double_fast_levels_index_by_length_and_the_fast_ones_at_the_ends() {
        assert_eq!(
            tests_support_fast_parameters(3).inside_indexing,
            InsideIndexing::ByMatchLength
        );
        assert_eq!(
            tests_support_fast_parameters(4).inside_indexing,
            InsideIndexing::ByMatchLength
        );
        assert_eq!(
            tests_support_fast_parameters(1).inside_indexing,
            InsideIndexing::Ends
        );
    }

    #[test]
    fn inverse_a_block_parsed_with_this_indexing_rebuilds() {
        let mut input = Vec::new();
        for record in 0..300_u32 {
            input.extend_from_slice(&(record % 11).to_le_bytes());
            input.extend_from_slice(b"sample-field-");
            input.extend_from_slice(&distinct(3 + (record % 5) as usize)[..]);
        }
        let mut finder = FastMatchFinder::with_tables(&input, parameters(), HashTables::default());
        let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
        let parse = finder.parse_block(0, input.len(), &mut repeat_offsets);
        let mut output = Vec::new();
        let mut offsets = INITIAL_REPEAT_OFFSETS;
        let mut literal_position = 0;
        for sequence in &parse.sequences {
            let literal_end = literal_position + sequence.literals_length as usize;
            output.extend_from_slice(&parse.literals[literal_position..literal_end]);
            literal_position = literal_end;
            let offset = resolve_offset(
                sequence.offset_value,
                sequence.literals_length,
                &mut offsets,
            )
            .unwrap() as usize;
            for _ in 0..sequence.match_length {
                output.push(output[output.len() - offset]);
            }
        }
        output.extend_from_slice(&parse.literals[literal_position..]);
        assert_eq!(output, input);
    }

    /// A match of 40 bytes: its second and third positions, every second one from the
    /// fifth up to 16 bytes in, and its last two, in both tables.
    #[test]
    fn derived_a_long_match_is_indexed_densely_over_its_first_16_bytes() {
        let found = FoundMatch {
            start: 100,
            length: 40,
            offset: 50,
        };
        let expected = [101, 102, 104, 106, 108, 110, 112, 114, 138, 139];
        let (short, long) = indexed_after(found, 392);
        assert_eq!(short, expected);
        assert_eq!(long, expected);
    }

    /// A slide moves the positions of the buckets the frame uses, and leaves the others as
    /// they are: no search reads them, and a new frame empties what it uses.
    #[test]
    fn neutral_a_slide_leaves_the_buckets_the_frame_does_not_use() {
        const REMOVED_BYTES: usize = 100;
        let input = distinct(4_000);
        let used_buckets = 1 << 16;
        // Those of a larger frame before this one.
        let tables = HashTables {
            short: vec![0; 2 * used_buckets],
            long: vec![0; 2 * used_buckets],
        };
        let mut finder = FastMatchFinder::with_tables(&input, parameters(), tables);
        finder.short[used_buckets - 1] = 150;
        finder.short[used_buckets] = 150;
        finder.long[used_buckets] = 150;
        finder.slide(REMOVED_BYTES).unwrap();
        assert_eq!(finder.short[used_buckets - 1], 50);
        assert_eq!(finder.short[used_buckets], 150);
        assert_eq!(finder.long[used_buckets], 150);
    }
}

/// The fast levels' look one position on from their shortest matches, and the index two past
/// the search's hit.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    reason = "a failure is the test failure, with its location"
)]
mod next_position_look_tests {
    use super::{
        FastMatchFinder, FastParameters, HashTables, InsideIndexing, RepeatProbe,
        ShortestMatchLook, hash_bucket, read_word, swap_bucket,
    };
    use crate::match_finder::BlockParse;
    use crate::sequences::{INITIAL_REPEAT_OFFSETS, resolve_offset};

    /// Where the search hits a shortest match in `crafted`.
    const HIT: usize = 150;

    fn parameters(shortest_match_look: ShortestMatchLook) -> FastParameters {
        FastParameters {
            short_hash_log: 14,
            short_match_bytes: 6,
            long_hash_log: None,
            skip_strength: 8,
            initial_step: 1,
            window_bytes: 1 << 16,
            repeat_probe: RepeatProbe::Last,
            inside_indexing: InsideIndexing::Ends,
            shortest_match_look,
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

    /// Distinct bytes where the 20 bytes at `HIT` agree on exactly `first_match_bytes`
    /// with those at 20, and from their second byte on `next_match_bytes` with those at
    /// 61 (one position on, the candidate is 60 bytes before... the second copy).
    fn crafted(first_match_bytes: usize, next_match_bytes: usize) -> Vec<u8> {
        let mut input = distinct(400, 7);
        let pattern = distinct(20, 8);
        input[HIT..HIT + 20].copy_from_slice(&pattern);
        input[20..20 + first_match_bytes].copy_from_slice(&pattern[..first_match_bytes]);
        input[20 + first_match_bytes] = pattern[first_match_bytes] ^ 0xFF;
        input[61..61 + next_match_bytes].copy_from_slice(&pattern[1..=next_match_bytes]);
        input[61 + next_match_bytes] = pattern[next_match_bytes + 1] ^ 0xFF;
        // Neither copy extends backward over the byte before it.
        input[19] = input[HIT - 1] ^ 0xFF;
        input[60] = pattern[0] ^ 0xFF;
        input
    }

    fn parse(input: &[u8], parameters: FastParameters) -> BlockParse {
        let mut finder = FastMatchFinder::with_tables(input, parameters, HashTables::default());
        let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
        finder.parse_block(0, input.len(), &mut repeat_offsets)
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

    /// Records of 40 bytes with a few fields varying: shortest matches everywhere.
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

    #[test]
    fn passing_a_longer_match_one_position_on_replaces_the_shortest() {
        let input = crafted(6, 18);
        let looked_on = matches(&parse(&input, parameters(ShortestMatchLook::NextPosition)));
        assert!(looked_on.contains(&(HIT + 1, 18, 90)), "{looked_on:?}");
        assert!(!looked_on.iter().any(|(start, ..)| *start == HIT));
    }

    /// One byte longer one position on does not pay for the literal it leaves.
    #[test]
    fn breaking_a_match_only_one_byte_longer_one_position_on_is_refused() {
        let input = crafted(6, 7);
        let looked_on = matches(&parse(&input, parameters(ShortestMatchLook::NextPosition)));
        assert!(looked_on.contains(&(HIT, 6, 130)), "{looked_on:?}");
    }

    /// A match longer than the shortest at the hit is never weighed: both looks parse
    /// alike, and taking the first match keeps the C library's choice.
    #[test]
    fn neutral_a_longer_first_match_is_kept_whatever_the_look() {
        let input = crafted(9, 18);
        let first = parse(&input, parameters(ShortestMatchLook::FirstMatch));
        let looked_on = parse(&input, parameters(ShortestMatchLook::NextPosition));
        assert_eq!(matches(&first), matches(&looked_on));
        assert!(matches(&first).contains(&(HIT, 9, 130)));
    }

    /// The parse that looks on rebuilds its input, and so does the one that does not.
    #[test]
    fn inverse_both_looks_replay_to_the_input() {
        let input = records(500);
        for look in [
            ShortestMatchLook::FirstMatch,
            ShortestMatchLook::NextPosition,
        ] {
            let block = parse(&input, parameters(look));
            assert_eq!(replay(&block), input, "{look:?}");
        }
    }

    /// A match extended backward over two literals indexes the position two past the
    /// search's hit, not two past its start (the hit itself, indexed by the search). Pairs
    /// four positions apart (`initial_step` 3) look up 148 and 149, then 152 and 153: the
    /// copy of 12 bytes at 150 is hit at 152 (its candidate, 20, was looked up and
    /// indexed) and extended back to 150.
    #[test]
    fn derived_a_match_extended_backward_indexes_two_past_the_hit() {
        const COPY_START: usize = 150;
        const SEARCH_HIT: usize = 152;
        let mut input = distinct(400, 9);
        let pattern = distinct(12, 10);
        input[COPY_START..COPY_START + 12].copy_from_slice(&pattern);
        input[18..30].copy_from_slice(&pattern);
        input[COPY_START + 12] = input[30] ^ 0xFF;
        input[17] = input[COPY_START - 1] ^ 0xFF;
        let parameters = FastParameters {
            initial_step: 3,
            ..parameters(ShortestMatchLook::FirstMatch)
        };
        let mut finder = FastMatchFinder::with_tables(&input, parameters, HashTables::default());
        let mut repeat_offsets = INITIAL_REPEAT_OFFSETS;
        let block = finder.parse_block(0, input.len(), &mut repeat_offsets);
        assert!(
            matches(&block).contains(&(COPY_START, 12, 132)),
            "{:?}",
            matches(&block)
        );
        let past_hit = SEARCH_HIT + 2;
        let word = read_word(&input, past_hit).unwrap();
        let bucket = hash_bucket(word, finder.shifts.short_key, finder.shifts.short_index);
        let mut probe_table = finder.short.clone();
        assert_eq!(
            swap_bucket(&mut probe_table, bucket, 0, 0).position,
            past_hit
        );
    }
}
