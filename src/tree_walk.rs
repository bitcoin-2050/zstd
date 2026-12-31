// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The walks down the binary trees of suffixes (`binary_tree`): one alone, or several side
//! by side.

use alloc::vec::Vec;

use crate::match_finder::{FoundMatch, NO_POSITION, offset_code, word_at};

const BYTES_PER_WORD: usize = 8;

/// Matches kept per position at most: one per offset code (RFC 8878, 3.1.1.3.2.1.1).
const MOST_MATCHES: usize = 32;

/// Most positions have no more.
const MATCHES_COPIED_AT_ONCE: usize = 4;

/// The matches of one position, each longer than the one before and with a dearer offset
/// code. A tree's nodes are met from the latest position to the oldest (a node's children
/// are older than it), so a match met later is farther: it is of use only if it is longer,
/// and it makes the last one useless when their codes are the same. What is kept is then,
/// for each offset code, the longest match with an offset of that code: within a code every
/// offset costs the same bits (the code is the offset value's highest bit, the rest are its
/// extra bits), so these are the only edges a shortest path over prices needs, the "maximal
/// edges" of Ferragina, Nitto and Venturini, "On the bit-complexity of Lempel-Ziv
/// compression" (SODA 2009, SICOMP 42(4), 2013), for zstd's offset classes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PositionMatches {
    matches: [FoundMatch; MOST_MATCHES],
    count: usize,
}

impl PositionMatches {
    pub(crate) const NONE: PositionMatches = PositionMatches {
        matches: [NOTHING; MOST_MATCHES],
        count: 0,
    };

    /// Forgets the matches of an earlier position, and keeps `short`, of length 0 for none.
    #[inline]
    fn start_with(&mut self, short: FoundMatch) {
        let [first, ..] = &mut self.matches;
        *first = short;
        self.count = usize::from(short.length > 0);
    }

    /// The longest match kept, of length 0 if there is none.
    #[inline]
    pub(crate) fn longest(&self) -> FoundMatch {
        let last = self.count.wrapping_sub(1);
        self.matches.get(last).copied().unwrap_or(NOTHING)
    }

    /// Keeps `found`, longer than every match kept: in place of the last one when their
    /// offsets cost the same.
    #[inline]
    pub(crate) fn keep_longer(&mut self, found: FoundMatch) {
        let is_same_code =
            self.count > 0 && offset_code(self.longest().offset) >= offset_code(found.offset);
        let index = if is_same_code {
            self.count - 1
        } else {
            self.count
        };
        if let Some(slot) = self.matches.get_mut(index) {
            *slot = found;
            self.count = index + 1;
        }
    }

    /// Appends them to `found`: the first ones by a copy of a fixed length, which is not a call.
    #[inline]
    pub(crate) fn append_to(&self, found: &mut Vec<FoundMatch>) {
        let start = found.len();
        if let Some(first_ones) = self.matches.first_chunk::<MATCHES_COPIED_AT_ONCE>() {
            found.extend_from_slice(first_ones);
        }
        found.truncate(start + self.count);
        let others = self.as_slice().get(MATCHES_COPIED_AT_ONCE..);
        found.extend_from_slice(others.unwrap_or_default());
    }

    pub(crate) fn as_slice(&self) -> &[FoundMatch] {
        self.matches.get(..self.count).unwrap_or_default()
    }
}

/// What the walks of a group have in common.
#[derive(Debug, Clone, Copy)]
pub(crate) struct WalkLimits {
    /// Keeps a position's index among the tree's positions.
    pub(crate) position_mask: usize,
    /// Largest distance back.
    pub(crate) window_bytes: usize,
    /// Nodes visited by a walk, at most.
    pub(crate) search_depth: u32,
    /// The shortest match kept.
    pub(crate) min_match: usize,
    /// Suffixes are compared up to this many bytes; equal over them, the walk stops.
    pub(crate) stopping_length: usize,
    /// No match goes past this position.
    pub(crate) matches_end: usize,
    /// The oldest position whose slots are still its own; set for each group.
    pub(crate) oldest_in_ring: usize,
}

impl WalkLimits {
    /// The slots of a position's node: its smaller child's, then its larger child's.
    #[inline]
    fn node_of(&self, position: usize) -> usize {
        2 * (position & self.position_mask)
    }

    /// The oldest position whose slots are still its own once `position` has taken its.
    fn oldest_kept_by(&self, position: u32) -> usize {
        (position as usize).saturating_sub(self.position_mask)
    }

    /// Whether `candidate` is an earlier position within the window of `position`.
    #[inline]
    fn reaches(&self, position: u32, candidate: u32) -> bool {
        // No position is a larger number than all: its distance wraps past any window. On 64 bits
        // whatever the processor: on 32, it would wrap to just past the position, within the window.
        let distance = u64::from(position).wrapping_sub(u64::from(candidate));
        distance <= self.window_bytes as u64
    }
}

#[inline]
fn slot(tree: &[u32], index: usize) -> u32 {
    tree.get(index).copied().unwrap_or(NO_POSITION)
}

/// How two suffixes compare: the bytes they share, and whether the earlier one sorts first.
#[derive(Debug, Clone, Copy)]
struct SuffixOrder {
    common_length: usize,
    is_earlier_smaller: bool,
}

pub(crate) const NOTHING: FoundMatch = FoundMatch {
    length: 0,
    offset: 0,
};

#[inline]
fn set_slot(tree: &mut [u32], index: u32, value: u32) {
    if let Some(slot) = tree.get_mut(index as usize) {
        *slot = value;
    }
}

/// The order of two suffixes equal over `length` bytes, then holding these words.
#[inline]
fn order_of_words(
    earlier_word: u64,
    position_word: u64,
    length: usize,
    limit: usize,
) -> SuffixOrder {
    let equal_bits = (earlier_word ^ position_word).trailing_zeros();
    SuffixOrder {
        common_length: (length + (equal_bits / u8::BITS) as usize).min(limit),
        is_earlier_smaller: earlier_word.swap_bytes() < position_word.swap_bytes(),
    }
}

/// An earlier suffix whose first word to compare is already read.
#[derive(Debug, Clone, Copy)]
struct ReadSuffix {
    start: usize,
    word: Option<u64>,
}

/// Compares the suffixes at `earlier` and `position`, whose `known` first bytes are equal,
/// up to `limit` bytes. Most nodes of a walk differ within the first word read, whose
/// difference gives the length, and whose order as big-endian numbers is the suffixes'.
/// It calls nothing: a call would take half the registers of the walk's loop.
#[expect(
    clippy::inline_always,
    reason = "the walk's whole loop body: out of line, its results and arguments took the walk's registers"
)]
#[inline(always)]
fn suffix_order(
    input: &[u8],
    earlier: ReadSuffix,
    position: usize,
    known: usize,
    limit: usize,
) -> SuffixOrder {
    let ReadSuffix {
        start: earlier,
        word: first_word,
    } = earlier;
    let mut length = known;
    // The first word apart, and not the loop's first turn: its branch, taken by most nodes,
    // is then guessed from the nodes' first words alone.
    if let (Some(earlier_word), Some(position_word)) =
        (first_word, word_at(input, position + length))
    {
        if earlier_word != position_word {
            return order_of_words(earlier_word, position_word, length, limit);
        }
        length += BYTES_PER_WORD;
    }
    while let (Some(earlier_word), Some(position_word)) = (
        word_at(input, earlier + length),
        word_at(input, position + length),
    ) {
        if length >= limit || earlier_word != position_word {
            return order_of_words(earlier_word, position_word, length, limit);
        }
        length += BYTES_PER_WORD;
    }
    // Under eight bytes are left: a suffix that ends first sorts first (`None` is below
    // every byte).
    loop {
        let (earlier_byte, position_byte) =
            (input.get(earlier + length), input.get(position + length));
        if length >= limit || earlier_byte != position_byte {
            return SuffixOrder {
                common_length: length.min(limit),
                is_earlier_smaller: earlier_byte < position_byte,
            };
        }
        length += 1;
    }
}

/// Walks advanced side by side, at most.
pub(crate) const LANES: usize = 16;

/// Several walks, each in a tree of its own, advanced a step each in turn: while the memory
/// answers one, the others go on. A walk alone spends most of its time waiting, each of its
/// nodes being known only once the one before is read.
///
/// Sources of the idea: S. Chen, A. Ailamaki, P. Gibbons, T. Mowry, "Improving hash join
/// performance through prefetching" (ICDE 2004), for groups of lookups; O. Kocberber,
/// B. Falsafi, B. Grot, "Asynchronous memory access chaining" (PVLDB 9(4), 2015), for
/// lookups each at its own step of a chain. No code of theirs was read.
///
/// Walks in different trees read and write different nodes: whatever the order of their
/// steps, each finds and leaves what it would alone.
pub(crate) struct SideBySide {
    starts: [WalkStart; LANES],
    lanes: [Lane; LANES],
    found: [PositionMatches; LANES],
    /// How many lanes hold a position of the current group.
    count: usize,
    /// The lanes whose walk goes on, one bit each.
    walking: u32,
    /// The lanes that have a match.
    matched: u32,
    /// The lanes that had a root to walk from.
    walked: u32,
    /// The lanes that met a copy closer than its own length.
    overlapping: u32,
}

impl SideBySide {
    pub(crate) const IDLE: SideBySide = SideBySide {
        starts: [WalkStart::NONE; LANES],
        lanes: [Lane::IDLE; LANES],
        found: [PositionMatches::NONE; LANES],
        count: 0,
        walking: 0,
        matched: 0,
        walked: 0,
        overlapping: 0,
    };

    /// Forgets the walks of the group before.
    pub(crate) fn clear(&mut self) {
        self.count = 0;
        self.walking = 0;
        self.matched = 0;
        self.walked = 0;
        self.overlapping = 0;
    }

    /// Positions of the current group.
    #[inline]
    pub(crate) fn count(&self) -> usize {
        self.count
    }

    /// Adds a position, a leaf until a walk from its root says otherwise. Only while the
    /// group has fewer than [`LANES`].
    ///
    /// No branch depends on whether there is a root, which half of the positions of a
    /// Bitcoin block have: guessed wrong, it cost more than the walk.
    #[inline]
    pub(crate) fn add(&mut self, start: WalkStart, limits: &WalkLimits, tree: &mut [u32]) {
        let index = self.count;
        if let (Some(slot), Some(found)) = (self.starts.get_mut(index), self.found.get_mut(index)) {
            *slot = start;
            found.start_with(start.short);
            let node = limits.node_of(start.position as usize);
            if let Some(children) = tree.get_mut(node..node + 2) {
                children.fill(NO_POSITION);
            }
            self.walking |= u32::from(limits.reaches(start.position, start.root)) << index;
            self.count += 1;
        }
    }

    /// Takes every walk to its end, a step each in turn.
    #[inline(never)]
    pub(crate) fn run<const KEEPS_MATCHES: bool>(
        &mut self,
        limits: &WalkLimits,
        input: &[u8],
        tree: &mut [u32],
    ) {
        // The slots of the group's positions are its own already, for every walk of it: those
        // they had before, a ring earlier, are lost to all of them.
        let last = self.starts.get(self.count.saturating_sub(1));
        let limits = &WalkLimits {
            oldest_in_ring: last.map_or(0, |last| limits.oldest_kept_by(last.position)),
            ..*limits
        };
        self.read_first_nodes(limits, input, tree);
        self.walked = self.walking;
        let mut walking = self.walking;
        while walking != 0 {
            let mut to_advance = walking;
            while to_advance != 0 {
                let index = to_advance.trailing_zeros() as usize;
                to_advance &= to_advance - 1;
                let (Some(lane), Some(found)) =
                    (self.lanes.get_mut(index), self.found.get_mut(index))
                else {
                    return;
                };
                if lane.step::<KEEPS_MATCHES>(limits, input, tree, found) == LaneState::Ended {
                    walking &= !(1 << index);
                    self.overlapping |= u32::from(lane.overlap > 0) << index;
                }
            }
        }
        self.walking = 0;
        self.matched = 0;
        for (index, found) in self.found.iter().take(self.count).enumerate() {
            self.matched |= u32::from(found.count > 0) << index;
        }
    }

    /// Puts the positions that have a root on their way, their first node read ahead.
    #[inline]
    fn read_first_nodes(&mut self, limits: &WalkLimits, input: &[u8], tree: &[u32]) {
        let mut to_start = self.walking;
        while to_start != 0 {
            let index = to_start.trailing_zeros() as usize;
            to_start &= to_start - 1;
            if let (Some(lane), Some(start)) = (self.lanes.get_mut(index), self.starts.get(index)) {
                *lane = Lane::starting(*start, limits);
                lane.read_ahead(limits, input, tree);
            }
        }
    }

    /// The first lane from `lane` on that has a match, once run.
    #[inline]
    pub(crate) fn first_matched_from(&self, lane: usize) -> Option<usize> {
        let from_lane = self.matched.checked_shr(kept(lane))?;
        (from_lane != 0).then(|| lane + from_lane.trailing_zeros() as usize)
    }

    /// The matches of `lane`, once run.
    #[inline]
    pub(crate) fn matches(&self, lane: usize) -> Option<&PositionMatches> {
        self.found.get(lane)
    }

    /// The copy closer than its own length that overlaps the most, of those that the walks met.
    pub(crate) fn most_overlapping_copy(&self) -> Option<OverlappingCopy> {
        let copies = self.lanes_of(self.overlapping).map(|lane| OverlappingCopy {
            position: lane.position as usize,
            offset: lane.overlapping_offset as usize,
            length: (lane.overlap + lane.overlapping_offset) as usize,
        });
        copies.max_by_key(OverlappingCopy::earlier_end)
    }

    /// The steps that the longest walk of the group had left; all those of a walk if there was none.
    pub(crate) fn fewest_steps_left(&self) -> u32 {
        let steps_left = self.lanes_of(self.walked).map(|lane| lane.steps_left);
        steps_left.min().unwrap_or(u32::MAX)
    }

    /// Whether a walk met a copy closer than its own length.
    #[inline]
    pub(crate) fn has_overlapping_copy(&self) -> bool {
        self.overlapping != 0
    }

    /// The lanes whose bit is set.
    fn lanes_of(&self, bits: u32) -> impl Iterator<Item = &Lane> {
        let lanes = self.lanes.iter().zip(0..LANES);
        let chosen = lanes.filter(move |(_, index)| bits & (1 << index) != 0);
        chosen.map(|(lane, _)| lane)
    }
}

/// A copy of `position` closer than its own length: the input repeats itself there, every `offset` bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct OverlappingCopy {
    pub(crate) position: usize,
    pub(crate) offset: usize,
    /// As far as the bytes were compared.
    pub(crate) length: usize,
}

impl OverlappingCopy {
    /// Where the earlier copy ends.
    fn earlier_end(&self) -> usize {
        (self.position + self.length) - self.offset
    }
}

/// Where a walk starts.
#[derive(Debug, Clone, Copy)]
pub(crate) struct WalkStart {
    pub(crate) position: u32,
    /// The position before it in its tree, the root it takes the place of.
    pub(crate) root: u32,
    /// A match shorter than the tree's, of length 0 without one.
    pub(crate) short: FoundMatch,
}

impl WalkStart {
    const NONE: WalkStart = WalkStart {
        position: 0,
        root: NO_POSITION,
        short: NOTHING,
    };
}

/// Whether a walk goes on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LaneState {
    Walking,
    Ended,
}

/// A walk: what it holds from one of its steps to the next, in one cache line.
#[derive(Debug, Clone, Copy)]
struct Lane {
    position: u32,
    /// The node to visit next.
    candidate: u32,
    /// Its two children, and the first word of it to compare, read as soon as it is known,
    /// a turn before they are used.
    children: [u32; 2],
    candidate_word: Option<u64>,
    steps_left: u32,
    /// The longest match so far.
    longest: u32,
    /// By how much the copy that overlaps the most is longer than its distance back, 0 without one; and
    /// that distance.
    overlap: u32,
    overlapping_offset: u32,
    /// For each [`Side`], the place the walk attaches its next node to, and the bytes the new
    /// suffix shares with its last one.
    open_slots: [u32; 2],
    common: [u32; 2],
}

/// The side of the new suffix a node sorts on, as an index: the larger ones first. It is
/// also the child of such a node that the walk goes on into, the one nearer the new suffix:
/// a smaller node's larger child, a larger node's smaller child. As an index and not a
/// branch: which side is as hard to guess as a coin, and a wrong guess throws away the steps
/// begun in the other lanes.
#[derive(Debug, Clone, Copy)]
struct Side(usize);

impl Side {
    const LARGER: Side = Side(0);
    const SMALLER: Side = Side(1);

    #[inline]
    fn of_earlier(order: SuffixOrder) -> Side {
        Side(usize::from(order.is_earlier_smaller))
    }

    #[inline]
    fn other(self) -> Side {
        Side(self.0 ^ 1)
    }

    /// The value of `both` for this side.
    #[inline]
    fn of_both(self, both: [u32; 2]) -> u32 {
        let [larger, smaller] = both;
        if self.0 == 0 { larger } else { smaller }
    }

    #[inline]
    fn set(self, both: &mut [u32; 2], value: u32) {
        if let Some(own) = both.get_mut(self.0) {
            *own = value;
        }
    }
}

/// A position, a slot or a length as a lane keeps it.
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "positions are stored on 32 bits, a tree has fewer slots than that, and no length passes the input's"
)]
fn kept(value: usize) -> u32 {
    value as u32
}

impl Lane {
    const IDLE: Lane = Lane {
        position: 0,
        candidate: NO_POSITION,
        children: [NO_POSITION; 2],
        candidate_word: None,
        steps_left: 0,
        longest: 0,
        overlap: 0,
        overlapping_offset: 0,
        open_slots: [0; 2],
        common: [0; 2],
    };

    #[inline]
    fn starting(start: WalkStart, limits: &WalkLimits) -> Lane {
        let node = limits.node_of(start.position as usize);
        Lane {
            position: start.position,
            candidate: start.root,
            steps_left: limits.search_depth,
            longest: start.short.length.max(kept(limits.min_match - 1)),
            // Its smaller nodes go under its first slot, the larger ones under the second.
            open_slots: [kept(node + 1), kept(node)],
            ..Lane::IDLE
        }
    }

    /// The bytes every suffix further down shares with the new one.
    #[inline]
    fn known(&self) -> usize {
        let [larger, smaller] = self.common;
        larger.min(smaller) as usize
    }

    /// Reads what the step from the candidate needs.
    #[inline]
    fn read_ahead(&mut self, limits: &WalkLimits, input: &[u8], tree: &[u32]) {
        let candidate = self.candidate as usize;
        self.candidate_word = word_at(input, candidate + self.known());
        let node = limits.node_of(candidate);
        self.children = [slot(tree, node), slot(tree, node + 1)];
    }

    /// One step, from a node already read to the reading of the next. The node is compared
    /// with the new suffix past the bytes that both sides of the walk already share with it,
    /// and attached to the side it sorts on; the walk goes on into its subtree on the new
    /// suffix's side. If `KEEPS_MATCHES`, each longer match met is added to `found`.
    #[inline]
    fn step<const KEEPS_MATCHES: bool>(
        &mut self,
        limits: &WalkLimits,
        input: &[u8],
        tree: &mut [u32],
        found: &mut PositionMatches,
    ) -> LaneState {
        let (position, earlier) = (self.position as usize, self.candidate as usize);
        let compare_limit = limits.stopping_length.min(input.len() - position);
        let suffix = ReadSuffix {
            start: earlier,
            word: self.candidate_word,
        };
        let order = suffix_order(input, suffix, position, self.known(), compare_limit);
        if !KEEPS_MATCHES {
            self.note_overlap(order.common_length);
        } else if order.common_length > self.longest as usize {
            self.note_overlap(order.common_length);
            let longest_allowed = limits.matches_end - position;
            self.keep(order.common_length.min(longest_allowed), found);
        }
        // A node older than the ring has lost its children to newer positions: it is still
        // compared, being within the window, and ends the walk.
        let is_in_ring = earlier >= limits.oldest_in_ring;
        let node = limits.node_of(earlier);
        if order.common_length >= compare_limit {
            let is_equal_for_good = compare_limit == limits.stopping_length;
            self.stop_at_equal(is_in_ring && is_equal_for_good, tree);
            return LaneState::Ended;
        }
        let side = Side::of_earlier(order);
        set_slot(tree, side.of_both(self.open_slots), self.candidate);
        if !is_in_ring {
            set_slot(tree, side.other().of_both(self.open_slots), NO_POSITION);
            return LaneState::Ended;
        }
        side.set(&mut self.open_slots, kept(node + side.0));
        side.set(&mut self.common, kept(order.common_length));
        self.candidate = side.of_both(self.children);
        self.steps_left -= 1;
        if self.steps_left == 0 || !limits.reaches(self.position, self.candidate) {
            self.close(tree);
            return LaneState::Ended;
        }
        self.read_ahead(limits, input, tree);
        LaneState::Walking
    }

    /// Remembers the copy at the candidate if it overlaps the position more than those before.
    #[inline]
    fn note_overlap(&mut self, length: usize) {
        let offset = self.position - self.candidate;
        // Hardly any copy is so close, but in a run.
        if offset as usize >= length {
            return;
        }
        let overlap = kept(length) - offset;
        if overlap > self.overlap {
            self.overlap = overlap;
            self.overlapping_offset = offset;
        }
    }

    #[inline]
    fn keep(&mut self, length: usize, found: &mut PositionMatches) {
        if length > self.longest as usize {
            self.longest = kept(length);
            found.keep_longer(FoundMatch {
                length: self.longest,
                offset: self.position - self.candidate,
            });
        }
    }

    /// Ends the walk at a suffix equal over every byte compared. If `takes_its_place`, the
    /// new position does, and the children of that node become its own.
    ///
    /// It may not when the suffixes are equal only up to the end of the buffer: a flush, or a
    /// dictionary's end, puts it where the input goes on. Which of the two sorts first is
    /// then unknown, and the children were sorted by the older one's next bytes. Taking them
    /// all the same, later walks trusted an order that the bytes to come denied, and gave
    /// matches over bytes never compared. The node and its children are dropped, as the
    /// reference drops them (`zstd@5a241e6 lib/compress/zstd_opt.c`, `ZSTD_insertBt1`: "no
    /// way to know if inf or sup").
    #[inline]
    fn stop_at_equal(&mut self, takes_its_place: bool, tree: &mut [u32]) {
        if !takes_its_place {
            self.close(tree);
            return;
        }
        let [smaller_child, larger_child] = self.children;
        set_slot(tree, Side::SMALLER.of_both(self.open_slots), smaller_child);
        set_slot(tree, Side::LARGER.of_both(self.open_slots), larger_child);
    }

    /// Nothing more on either side.
    #[inline]
    fn close(&self, tree: &mut [u32]) {
        for open_slot in self.open_slots {
            set_slot(tree, open_slot, NO_POSITION);
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod tests {
    use super::{LANES, Lane, NOTHING, SideBySide, WalkLimits, WalkStart};
    use crate::match_finder::{FoundMatch, NO_POSITION, common_length, offset_code};

    const POSITIONS: usize = 6_000;
    const STOPPING_LENGTH: usize = 40;

    /// `SplitMix64`'s output function (Steele, Lea, Flood, OOPSLA 2014): well-mixed words.
    fn split_mix(index: u64) -> u64 {
        let mut mixed = index.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^ (mixed >> 31)
    }

    /// The number that stands for no position is out of reach, whatever the size of an address. On 32 bits it
    /// was one step past the position, and copies were made of nothing (`wasm/`).
    #[test]
    fn breaking_no_position_is_within_no_window() {
        let limits = limits(&[0; 100]);
        for position in [0, 1, 99, u32::MAX - 1] {
            assert!(!limits.reaches(position, NO_POSITION), "{position}");
        }
        assert!(limits.reaches(9, 3));
        assert!(!limits.reaches(6_000, 6_000 - 5_001));
    }

    /// Letters of a small alphabet: suffixes that share a few bytes with many others.
    fn letters(length: usize) -> Vec<u8> {
        let letter = |index: u64| b"etaoin"[usize::try_from(split_mix(index) % 6).unwrap()];
        (0..length as u64).map(letter).collect()
    }

    fn limits(input: &[u8]) -> WalkLimits {
        WalkLimits {
            position_mask: (1 << 13) - 1,
            window_bytes: 5_000,
            search_depth: 24,
            min_match: 3,
            stopping_length: STOPPING_LENGTH,
            matches_end: input.len(),
            oldest_in_ring: 0,
        }
    }

    /// The tree of a position: that of its first letter. Six trees, so that a group has at
    /// most six walks and they do go side by side.
    fn tree_of(input: &[u8], position: usize) -> usize {
        usize::from(input[position])
    }

    /// The matches of every position, `most_lanes` walks side by side at most, and the trees
    /// after them.
    fn walked(input: &[u8], most_lanes: usize) -> (Vec<Vec<FoundMatch>>, Vec<u32>) {
        let limits = limits(input);
        let mut roots = [NO_POSITION; 256];
        let mut tree = vec![NO_POSITION; 2 << 13];
        let mut walks = SideBySide::IDLE;
        let mut by_position = Vec::new();
        while by_position.len() < POSITIONS {
            walks.clear();
            let first = by_position.len();
            while walks.count() < most_lanes && first + walks.count() < POSITIONS {
                let position = u32::try_from(first + walks.count()).unwrap();
                let root = &mut roots[tree_of(input, position as usize)];
                if *root != NO_POSITION && *root as usize >= first {
                    break;
                }
                let start = WalkStart {
                    position,
                    root: std::mem::replace(root, position),
                    short: NOTHING,
                };
                walks.add(start, &limits, &mut tree);
            }
            walks.run::<true>(&limits, input, &mut tree);
            for lane in 0..walks.count() {
                by_position.push(walks.matches(lane).unwrap().as_slice().to_vec());
            }
        }
        (by_position, tree)
    }

    /// Side by side or one alone, the walks find the same matches and leave the same trees.
    #[test]
    fn passing_walks_side_by_side_are_the_walks_alone() {
        let input = letters(POSITIONS + 100);
        let (alone, tree_alone) = walked(&input, 1);
        for most_lanes in [2, 5, LANES] {
            let (together, tree_together) = walked(&input, most_lanes);
            assert!(together == alone, "{most_lanes} lanes: other matches");
            assert!(
                tree_together == tree_alone,
                "{most_lanes} lanes: other trees"
            );
        }
        assert!(alone.iter().map(Vec::len).sum::<usize>() > POSITIONS);
    }

    /// Without a root, or with one past the window, a position is a leaf without a match.
    #[test]
    fn breaking_a_root_out_of_the_window_is_not_walked() {
        let input = b"0123456789".repeat(900);
        let limits = limits(&input);
        let mut tree = vec![7; 2 << 13];
        let mut walks = SideBySide::IDLE;
        for root in [NO_POSITION, 6_000 - 5_001, 6_000 - 5_000] {
            walks.clear();
            let start = WalkStart {
                position: 6_000,
                root,
                short: NOTHING,
            };
            walks.add(start, &limits, &mut tree);
            walks.run::<true>(&limits, &input, &mut tree);
            let is_reached = root == 1_000;
            assert_eq!(walks.first_matched_from(0), is_reached.then_some(0));
            assert_eq!(walks.walked.count_ones(), u32::from(is_reached));
            if !is_reached {
                assert_eq!(tree[12_000..12_002], [NO_POSITION; 2]);
            }
        }
    }

    /// Walks whose matches are not kept leave the same trees.
    #[test]
    fn neutral_the_trees_do_not_depend_on_the_matches_being_kept() {
        let input = letters(600);
        let limits = limits(&input);
        let grown = |keeps_matches: bool| {
            let mut roots = [NO_POSITION; 256];
            let mut tree = vec![NO_POSITION; 2 << 13];
            let mut walks = SideBySide::IDLE;
            for position in 0..500 {
                walks.clear();
                let latest = u32::try_from(position).unwrap();
                let root = &mut roots[tree_of(&input, position)];
                let start = WalkStart {
                    position: latest,
                    root: std::mem::replace(root, latest),
                    short: NOTHING,
                };
                walks.add(start, &limits, &mut tree);
                if keeps_matches {
                    walks.run::<true>(&limits, &input, &mut tree);
                } else {
                    walks.run::<false>(&limits, &input, &mut tree);
                    assert_eq!(walks.first_matched_from(0), None);
                }
            }
            tree
        };
        let is_same_tree = grown(true) == grown(false);
        assert!(is_same_tree);
    }

    /// Read back from the root, each tree gives its positions in the order of their suffixes.
    #[test]
    fn inverse_a_tree_read_in_order_gives_its_suffixes_sorted() {
        let input = letters(POSITIONS + 100);
        let (_, tree) = walked(&input, LANES);
        let latest_of = |letter: u8| (0..POSITIONS).rev().find(|index| input[*index] == letter);
        let mut read = 0;
        for letter in *b"etaoin" {
            let mut in_order = Vec::new();
            let mut open = Vec::new();
            let mut next = u32::try_from(latest_of(letter).unwrap()).unwrap();
            while next != NO_POSITION || !open.is_empty() {
                if next == NO_POSITION {
                    let position: u32 = open.pop().unwrap();
                    in_order.push(position as usize);
                    next = tree[2 * position as usize + 1];
                } else {
                    open.push(next);
                    next = tree[2 * next as usize];
                }
            }
            for pair in in_order.windows(2) {
                let suffix = |position: usize| &input[position..position + STOPPING_LENGTH];
                assert!(suffix(pair[0]) < suffix(pair[1]), "{pair:?}");
            }
            read += in_order.len();
        }
        assert!(read > POSITIONS / 2, "{read}");
    }

    /// Whatever the walk: matches are real, longer and longer, of dearer and dearer codes,
    /// within the window; and a lane fits in a cache line, so that a step brings one in.
    #[test]
    fn derived_the_matches_are_real_and_a_lane_is_a_cache_line() {
        let input = letters(POSITIONS + 100);
        let (by_position, _) = walked(&input, LANES);
        for (position, matches) in by_position.iter().enumerate() {
            for each in matches {
                let (length, offset) = (each.length as usize, each.offset as usize);
                assert!(length >= 3 && offset <= 5_000);
                let shared = common_length(&input, position - offset, position, length);
                assert_eq!(shared, length, "position {position}");
            }
            for pair in matches.windows(2) {
                assert!(pair[1].length > pair[0].length);
                assert!(offset_code(pair[1].offset) > offset_code(pair[0].offset));
            }
        }
        assert_eq!(size_of::<Lane>(), 64);
    }
}
