// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Long matches found far back, past what the tables of a level remember (`zstd --long`).
//!
//! A table of every position of a window of 128 MiB would take gigabytes. A few positions are
//! enough to find a match of some tens of bytes, provided that both copies choose the same ones:
//! a position is chosen by the eight bytes that start there, one in sixty-four or so, whatever
//! comes before it. A chosen position is looked up by the bytes that follow it, compared with the
//! earlier ones of the same bytes, and the match that goes the farthest is kept, extended both
//! ways. The idea is that of the C library's long distance matching, which chooses positions with
//! a hash rolled over the bytes; here no position waits for the one before, and sixteen are looked
//! at together.
//!
//! A content is searched in two steps. Choosing the positions ([`Samples::chosen_in`]) reads
//! nothing but the content: threads do it side by side. Looking them up
//! ([`FarMatchFinder::find`]) follows the order of the frame, and touches the chosen ones only.

use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;
use core::hint::black_box;

#[cfg(feature = "std")]
use crate::shared::Signal;
use crate::shared::{Held, Lock};

/// How far matches are searched.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FarMatchParameters {
    /// One position in `2^log` is chosen, on average.
    pub(crate) sampling_log: u32,
    /// The shortest far match, a whole number of words: what is looked up of a chosen position.
    pub(crate) shortest_words: usize,
}

impl FarMatchParameters {
    /// For the parses that write every far match found: each is long enough to be worth more than
    /// the near ones it hides.
    pub(crate) const ALL_WRITTEN: FarMatchParameters = FarMatchParameters {
        sampling_log: 6,
        shortest_words: 8,
    };
    /// For those that weigh the far matches with the others: shorter ones, and more of them.
    pub(crate) const WEIGHED: FarMatchParameters = FarMatchParameters {
        sampling_log: 5,
        shortest_words: 4,
    };
}

const WORD_BYTES: usize = 8;
/// The farthest that a match reaches: the largest window that a decoder accepts, 2 GiB.
const FARTHEST_REACH_BYTES: u64 = 1 << 31;
/// Positions are at least this far apart once one is chosen, so that a run of equal bytes, where
/// all or none would be, does not fill the table with one content.
const SMALLEST_SAMPLE_GAP_BYTES: usize = 16;
/// Entries of a bucket: a line of the processor's cache.
const ENTRIES_PER_BUCKET: usize = 8;
/// Buckets brought from memory at a time.
const SAMPLES_LOADED_TOGETHER: usize = 32;
/// A 64-bit odd multiplier with well-mixed bits, a constant of `XXH64`.
const KEY_MULTIPLIER: u64 = 0xC2B2_AE3D_27D4_EB4F;
/// From the multiplier of a word to that of the next: even, so that each is odd.
const MULTIPLIER_STEP: u64 = 0x3C6E_F372_FE94_F82A;
/// What each of the bytes that choose a position is multiplied by.
const CHOICE_MULTIPLIERS: [u8; 8] = [0x9D, 0x3B, 0xE5, 0x67, 0xC1, 0x2F, 0x8B, 0x53];
/// The high bits of the sum of a chosen position. Not zero, which zeros give.
const CHOSEN_SUM: u8 = 1;
const POSITIONS_MARKED_TOGETHER: usize = 512;
/// Marks gathered together: one of them is set, on average.
const MARKS_PER_GROUP: usize = 64;
/// The places written for a group whatever its marks: few have more.
const PLACES_WRITTEN_TOGETHER: usize = 4;
/// Brings the low bit of each byte of a word to its high byte, the first byte's lowest.
const MARKS_TO_BITS: u64 = 0x0102_0408_1020_4080;
/// From the high byte of a word to its low one.
const MARKS_BITS_SHIFT: u32 = 56;
const MARKED_BYTES: usize = POSITIONS_MARKED_TOGETHER + CHOICE_MULTIPLIERS.len() - 1;

/// A match with bytes far behind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FarMatch {
    /// Where it starts in the content searched.
    pub(crate) start: usize,
    pub(crate) length: usize,
    pub(crate) offset: u32,
}

impl FarMatch {
    pub(crate) fn end(&self) -> usize {
        self.start + self.length
    }
}

/// The chosen positions of a content, each with the key of the bytes that follow it.
#[derive(Debug, Default)]
pub(crate) struct Samples {
    chosen: Vec<Sample>,
}

#[derive(Debug, Clone, Copy)]
struct Sample {
    position: usize,
    key: u64,
}

impl Samples {
    /// The chosen positions of `content` that enough bytes follow.
    #[inline(never)]
    pub(crate) fn chosen_in(content: &[u8], parameters: FarMatchParameters) -> Samples {
        let expected_count = content.len() >> parameters.sampling_log;
        let mut samples = Samples {
            chosen: Vec::with_capacity(expected_count),
        };
        let mut marked_places = MarkedPlaces::new();
        let mut allowed_from = 0;
        for block_start in (0..content.len()).step_by(POSITIONS_MARKED_TOGETHER) {
            let rest = content.get(block_start..).unwrap_or_default();
            let marks = match rest.first_chunk() {
                Some(block) => marks_of(block, parameters.sampling_log),
                None => marks_of(&followed_by_zeros(rest), parameters.sampling_log),
            };
            for distance in marked_places.gather(&marks) {
                let position = block_start + distance;
                if position >= allowed_from {
                    samples.choose(content, position, parameters.shortest_words);
                    allowed_from = position + SMALLEST_SAMPLE_GAP_BYTES;
                }
            }
        }
        samples
    }

    /// Keeps `position` with its key, unless the content ends too soon after it.
    fn choose(&mut self, content: &[u8], position: usize, key_words: usize) {
        let followed = content.get(position..).unwrap_or_default();
        let (words, _) = followed.as_chunks();
        if let Some(key_bytes) = words.get(..key_words) {
            self.chosen.push(Sample {
                position,
                key: key_of(key_bytes),
            });
        }
    }
}

/// The last bytes of a content, where a whole block is read: a position whose bytes run into the
/// zeros has too few of its own to be kept.
fn followed_by_zeros(rest: &[u8]) -> [u8; MARKED_BYTES] {
    let mut block = [0; MARKED_BYTES];
    if let Some(start) = block.get_mut(..rest.len()) {
        start.copy_from_slice(rest);
    }
    block
}

/// Where the marks of a block are, in order.
///
/// They come at random, about one a group: the processor would guess wrong, one time in two,
/// whether a group has another. So a few places are written for each group whatever it has, and the
/// next group writes over those that are not marks.
struct MarkedPlaces {
    places: [usize; POSITIONS_MARKED_TOGETHER + PLACES_WRITTEN_TOGETHER],
    count: usize,
}

impl MarkedPlaces {
    fn new() -> MarkedPlaces {
        MarkedPlaces {
            places: [0; POSITIONS_MARKED_TOGETHER + PLACES_WRITTEN_TOGETHER],
            count: 0,
        }
    }

    /// The places of the marks of a block, instead of those of the block before.
    fn gather(&mut self, marks: &[u8; POSITIONS_MARKED_TOGETHER]) -> &[usize] {
        self.count = 0;
        let (groups, _) = marks.as_chunks::<MARKS_PER_GROUP>();
        for (index, group) in groups.iter().enumerate() {
            self.add_group(index * MARKS_PER_GROUP, bits_of(group));
        }
        self.places.get(..self.count).unwrap_or_default()
    }

    /// Adds the place of each mark of a group: its bits are set, the first is that of the place
    /// `group_start`.
    #[inline]
    fn add_group(&mut self, group_start: usize, bits: u64) {
        let mark_count = usize::try_from(bits.count_ones()).unwrap_or(0);
        let written_count = mark_count.max(PLACES_WRITTEN_TOGETHER);
        let mut bits_left = bits;
        for place in self.places.iter_mut().skip(self.count).take(written_count) {
            *place = group_start + usize::try_from(bits_left.trailing_zeros()).unwrap_or(0);
            bits_left &= bits_left.wrapping_sub(1);
        }
        self.count += mark_count;
    }
}

/// The marks of a group, each 0 or 1 on a byte, as the bits of one number.
#[inline]
fn bits_of(marks: &[u8; MARKS_PER_GROUP]) -> u64 {
    let (words, _) = marks.as_chunks::<WORD_BYTES>();
    let mut bits = 0;
    for word in words.iter().rev() {
        let word_bits = u64::from_le_bytes(*word).wrapping_mul(MARKS_TO_BITS) >> MARKS_BITS_SHIFT;
        bits = (bits << WORD_BYTES) | word_bits;
    }
    bits
}

/// Marks with 1 each position whose bytes choose it: those whose sum, each byte times its own odd
/// number, falls on one value in `2^sampling_log`. The sums are taken modulo 256, one byte wide:
/// the compiler adds sixteen at once.
#[inline(never)]
fn marks_of(bytes: &[u8; MARKED_BYTES], sampling_log: u32) -> [u8; POSITIONS_MARKED_TOGETHER] {
    let mut sums = [0_u8; POSITIONS_MARKED_TOGETHER];
    for (distance, multiplier) in CHOICE_MULTIPLIERS.iter().enumerate() {
        let shifted = bytes.get(distance..).unwrap_or_default();
        for (sum, byte) in sums.iter_mut().zip(shifted) {
            *sum = sum.wrapping_add(byte.wrapping_mul(*multiplier));
        }
    }
    let dropped_bits = u8::BITS - sampling_log.min(u8::BITS);
    sums.map(|sum| u8::from(sum >> dropped_bits == CHOSEN_SUM))
}

/// The key of the bytes looked up: the sum of their words, each times its own odd number, then
/// mixed. No product waits for another.
fn key_of(words: &[[u8; WORD_BYTES]]) -> u64 {
    let mut sum = 0_u64;
    let mut multiplier = KEY_MULTIPLIER;
    for word in words {
        sum = sum.wrapping_add(u64::from_le_bytes(*word).wrapping_mul(multiplier));
        multiplier = multiplier.wrapping_add(MULTIPLIER_STEP);
    }
    let mixed = (sum ^ (sum >> 32)).wrapping_mul(KEY_MULTIPLIER);
    mixed ^ (mixed >> 32)
}

/// A bucket of the table: the latest positions of a few keys, the newest first. An entry is the
/// low 32 bits of its position in the frame, under the low 32 bits of its key; 0 is no entry.
type Bucket = [u64; ENTRIES_PER_BUCKET];

/// Where the chosen positions of a frame are, by their keys: the low bits of a key are the index
/// of its bucket. The table grows with the frame, so that a small one takes little memory, and
/// that a frame of unknown size finds what one of known size does.
#[derive(Default)]
struct PositionTable {
    /// None, or a power of two.
    buckets: Vec<Bucket>,
}

impl PositionTable {
    /// Doubles the table until it has room for `position_count` positions.
    fn make_room_for(&mut self, position_count: u64) {
        let wanted = position_count.div_ceil(to_u64(ENTRIES_PER_BUCKET));
        let wanted_buckets = usize::try_from(wanted.next_power_of_two()).unwrap_or(usize::MAX);
        if self.buckets.is_empty() {
            self.buckets = vec![[0; ENTRIES_PER_BUCKET]; wanted_buckets];
        }
        while self.buckets.len() < wanted_buckets {
            self.double();
        }
    }

    /// Gives each bucket a second one, for the keys whose next bit is 1. The newest entries stay
    /// first in both.
    fn double(&mut self) {
        let smaller = core::mem::take(&mut self.buckets);
        let next_bit = to_u64(smaller.len());
        self.buckets = vec![[0; ENTRIES_PER_BUCKET]; 2 * smaller.len()];
        let (zeros, ones) = self.buckets.split_at_mut(smaller.len());
        for ((bucket, zero), one) in smaller.iter().zip(zeros).zip(ones) {
            let mut zero_slots = zero.iter_mut();
            let mut one_slots = one.iter_mut();
            for entry in bucket.iter().filter(|entry| **entry != 0) {
                let is_zero = (entry >> u32::BITS) & next_bit == 0;
                let slots = if is_zero {
                    &mut zero_slots
                } else {
                    &mut one_slots
                };
                if let Some(slot) = slots.next() {
                    *slot = *entry;
                }
            }
        }
    }

    fn bucket_index(&self, key: u64) -> usize {
        let low_bits = usize::try_from(key & u64::from(u32::MAX)).unwrap_or(0);
        low_bits & self.buckets.len().wrapping_sub(1)
    }

    fn bucket(&self, key: u64) -> &[u64] {
        let bucket = self.buckets.get(self.bucket_index(key));
        bucket.map_or(&[], |bucket| bucket)
    }

    /// Puts `position` first in the bucket of its key; the oldest entry leaves.
    fn remember(&mut self, position: u64, key: u64) {
        let index = self.bucket_index(key);
        if let Some(bucket) = self.buckets.get_mut(index) {
            bucket.rotate_right(1);
            let [newest, ..] = bucket;
            *newest = entry_of(position, key);
        }
    }

    /// Reads the buckets of `samples` one after the other, before any is used: the processor
    /// brings several from memory at a time, where a search waits for each.
    fn load_buckets(&self, samples: &[Sample]) {
        let mut read = 0;
        for sample in samples {
            read ^= self.bucket(sample.key).first().copied().unwrap_or(0);
        }
        black_box(read);
    }

    fn bytes(&self) -> usize {
        size_of_val(self.buckets.as_slice())
    }
}

/// A content that the far matches of the next ones may reach: borrowed when the whole frame stays
/// in memory, copied when it does not.
pub(crate) trait KeptContent<'content>: AsRef<[u8]> + Sized {
    /// Keeps `content`, in the memory of `spare` if it needs any.
    fn keep(content: &'content [u8], spare: Option<Self>) -> Self;
}

impl<'content> KeptContent<'content> for &'content [u8] {
    fn keep(content: &'content [u8], _spare: Option<Self>) -> Self {
        content
    }
}

impl KeptContent<'_> for Vec<u8> {
    fn keep(content: &[u8], spare: Option<Self>) -> Self {
        let mut kept = spare.unwrap_or_default();
        kept.clear();
        kept.reserve_exact(content.len());
        kept.extend_from_slice(content);
        kept
    }
}

/// What a frame has seen, and where the chosen positions of it are.
pub(crate) struct FarMatchFinder<Content> {
    parameters: FarMatchParameters,
    window_bytes: u64,
    table: PositionTable,
    history: FarHistory<Content>,
}

impl<Content: AsRef<[u8]>> FarMatchFinder<Content> {
    /// A finder for a frame whose matches reach `window_bytes` back.
    pub(crate) fn new(
        parameters: FarMatchParameters,
        window_bytes: u64,
    ) -> FarMatchFinder<Content> {
        FarMatchFinder {
            parameters,
            window_bytes,
            table: PositionTable::default(),
            history: FarHistory::new(),
        }
    }

    /// Puts `older` before the frame: its matches may reach that content, for as long as a decoder
    /// keeps it. A decoder drops what comes before a frame once it has decoded more than the window
    /// (RFC 8878, 5): a frame of at most a window reaches all of it, a longer one what its window
    /// covers.
    pub(crate) fn begin_after(&mut self, older: Content, frame_bytes: u64) {
        let samples = Samples::chosen_in(older.as_ref(), self.parameters);
        if frame_bytes <= self.window_bytes {
            let whole_bytes = frame_bytes.saturating_add(to_u64(older.as_ref().len()));
            self.window_bytes = whole_bytes.min(FARTHEST_REACH_BYTES);
        }
        // What the older content repeats of itself is of no use.
        let _of_the_older_content = self.find(older, &samples);
    }

    /// The far matches of `content`, the next of the frame, in order and apart from each other;
    /// its samples are remembered for what follows.
    #[inline(never)]
    pub(crate) fn find(&mut self, content: Content, samples: &Samples) -> Vec<FarMatch> {
        let content_start = self.history.end;
        self.history
            .forget_before(content_start.saturating_sub(self.window_bytes));
        self.history.push(content);
        let reached_bytes = self.history.end.min(self.window_bytes);
        self.table
            .make_room_for(reached_bytes >> self.parameters.sampling_log);
        let mut found = Vec::new();
        let mut searched_from = content_start;
        for group in samples.chosen.chunks(SAMPLES_LOADED_TOGETHER) {
            self.table.load_buckets(group);
            for sample in group {
                let position = content_start + to_u64(sample.position);
                if position >= searched_from
                    && let Some(best) = self.longest_match(position, sample.key, searched_from)
                {
                    searched_from = best.end;
                    found.push(FarMatch {
                        start: usize::try_from(best.start - content_start).unwrap_or(0),
                        length: usize::try_from(best.end - best.start).unwrap_or(0),
                        offset: u32::try_from(best.offset).unwrap_or(0),
                    });
                }
                self.table.remember(position, sample.key);
            }
        }
        found
    }

    /// The match of the bytes around `position` with earlier ones of the same key that goes the
    /// farthest, the nearest of equal ones; it does not start before `earliest`.
    fn longest_match(&self, position: u64, key: u64, earliest: u64) -> Option<FramePart> {
        let mut best: Option<FramePart> = None;
        for entry in self.table.bucket(key) {
            if entry >> u32::BITS != entry_of(position, key) >> u32::BITS {
                continue;
            }
            // Positions are kept modulo 2^32, past any window: an older one is refused for its
            // distance, or for its bytes.
            let distance = entry_of(position, key).wrapping_sub(*entry) & u64::from(u32::MAX);
            if distance == 0 || distance > self.window_bytes || distance > position {
                continue;
            }
            if best.is_some_and(|best| !self.history.repeats_at(best.end, distance)) {
                continue;
            }
            let part = self.history.match_around(position, distance, earliest);
            let shortest_bytes = to_u64(self.parameters.shortest_words * WORD_BYTES);
            if part.end - position < shortest_bytes {
                continue;
            }
            if best.is_none_or(|best| part.end > best.end) {
                best = Some(part);
            }
        }
        best
    }
}

fn entry_of(position: u64, key: u64) -> u64 {
    (key << u32::BITS) | (position & u64::from(u32::MAX))
}

/// A part of the frame that repeats what is `offset` bytes before it.
#[derive(Debug, Clone, Copy)]
struct FramePart {
    start: u64,
    end: u64,
    offset: u64,
}

/// The contents of a frame that its matches may still reach, by their positions in the frame.
struct FarHistory<Content> {
    segments: VecDeque<Segment<Content>>,
    /// The last content forgotten, whose memory can serve again.
    spare: Option<Content>,
    /// Where the next content starts.
    end: u64,
}

struct Segment<Content> {
    start: u64,
    content: Content,
}

impl<Content: AsRef<[u8]>> FarHistory<Content> {
    fn new() -> FarHistory<Content> {
        FarHistory {
            segments: VecDeque::new(),
            spare: None,
            end: 0,
        }
    }

    fn push(&mut self, content: Content) {
        let start = self.end;
        self.end += to_u64(content.as_ref().len());
        self.segments.push_back(Segment { start, content });
    }

    /// Drops the contents that end before `position`.
    fn forget_before(&mut self, position: u64) {
        while self
            .segments
            .front()
            .is_some_and(|segment| segment.end() <= position)
        {
            self.spare = self.segments.pop_front().map(|segment| segment.content);
        }
    }

    /// The bytes from `position` on, up to the end of the content that holds the first.
    fn bytes_from(&self, position: u64) -> &[u8] {
        let Some((segment, distance)) = self.segment_of(position) else {
            return &[];
        };
        segment.content.as_ref().get(distance..).unwrap_or_default()
    }

    /// The bytes before `position`, from the start of the content that holds the last.
    fn bytes_before(&self, position: u64) -> &[u8] {
        let last = position.checked_sub(1);
        let Some((segment, distance)) = last.and_then(|last| self.segment_of(last)) else {
            return &[];
        };
        segment
            .content
            .as_ref()
            .get(..=distance)
            .unwrap_or_default()
    }

    /// The content that holds `position`, and where in it.
    fn segment_of(&self, position: u64) -> Option<(&Segment<Content>, usize)> {
        let after = self
            .segments
            .partition_point(|segment| segment.start <= position);
        let segment = self.segments.get(after.checked_sub(1)?)?;
        let distance = usize::try_from(position - segment.start).ok()?;
        Some((segment, distance))
    }

    /// Whether the byte at `position` is there and repeats the one `distance` before.
    fn repeats_at(&self, position: u64, distance: u64) -> bool {
        let here = self.bytes_from(position).first();
        here.is_some() && here == self.bytes_from(position - distance).first()
    }

    /// The match of the bytes around `position` with those `distance` before: extended up to the
    /// end of the history, and back to `earliest`.
    fn match_around(&self, position: u64, distance: u64, earliest: u64) -> FramePart {
        FramePart {
            start: self.common_start(position, distance, earliest),
            end: self.common_end(position, distance),
            offset: distance,
        }
    }

    /// Where the bytes from `position` on stop repeating those `distance` before.
    fn common_end(&self, position: u64, distance: u64) -> u64 {
        let mut end = position;
        loop {
            let here = self.bytes_from(end);
            let earlier = self.bytes_from(end - distance);
            let equal_bytes = common_prefix(here, earlier);
            end += to_u64(equal_bytes);
            // The end of a content that the match goes past, or of the match.
            if equal_bytes == 0 || equal_bytes < here.len().min(earlier.len()) {
                return end;
            }
        }
    }

    /// Where the bytes before `position` that repeat those `distance` before them start, not
    /// before `earliest`.
    fn common_start(&self, position: u64, distance: u64, earliest: u64) -> u64 {
        let mut start = position;
        loop {
            let allowed_bytes = usize::try_from(start - earliest).unwrap_or(usize::MAX);
            let here = last_bytes(self.bytes_before(start), allowed_bytes);
            let earlier = self.bytes_before(start - distance);
            let equal_bytes = common_suffix(here, earlier);
            start -= to_u64(equal_bytes);
            if equal_bytes == 0 || equal_bytes < here.len().min(earlier.len()) {
                return start;
            }
        }
    }
}

impl<Content: AsRef<[u8]>> Segment<Content> {
    fn end(&self) -> u64 {
        self.start + to_u64(self.content.as_ref().len())
    }
}

fn last_bytes(bytes: &[u8], most_bytes: usize) -> &[u8] {
    let start = bytes.len().saturating_sub(most_bytes);
    bytes.get(start..).unwrap_or_default()
}

/// How many last bytes `one` and `other` share: the last byte of a word is its highest.
fn common_suffix(one: &[u8], other: &[u8]) -> usize {
    let compared_bytes = one.len().min(other.len());
    let (one_rest, one_words) = last_bytes(one, compared_bytes).as_rchunks::<WORD_BYTES>();
    let (other_rest, other_words) = last_bytes(other, compared_bytes).as_rchunks::<WORD_BYTES>();
    let mut equal_bytes = 0;
    for (one_word, other_word) in one_words.iter().rev().zip(other_words.iter().rev()) {
        let difference = u64::from_le_bytes(*one_word) ^ u64::from_le_bytes(*other_word);
        if difference != 0 {
            let equal_bits = difference.leading_zeros();
            return equal_bytes + usize::try_from(equal_bits / u8::BITS).unwrap_or(0);
        }
        equal_bytes += WORD_BYTES;
    }
    let rests = one_rest.iter().rev().zip(other_rest.iter().rev());
    let equal_rest = rests.take_while(|(one_byte, other_byte)| one_byte == other_byte);
    equal_bytes + equal_rest.count()
}

/// Whether two pieces are the same, every byte compared: no branch keeps the compiler from taking
/// sixteen at once.
#[inline]
fn are_equal<const BYTES: usize>(one: &[u8; BYTES], other: &[u8; BYTES]) -> bool {
    let differences = one.iter().zip(other).map(|(first, second)| first ^ second);
    differences.fold(0, |all, difference| all | difference) == 0
}

/// How many first bytes `one` and `other` share. A match far away is often thousands of bytes
/// long: they are compared by large pieces.
fn common_prefix(one: &[u8], other: &[u8]) -> usize {
    const CHUNK_BYTES: usize = 128;
    let (one_chunks, _) = one.as_chunks::<CHUNK_BYTES>();
    let (other_chunks, _) = other.as_chunks::<CHUNK_BYTES>();
    let equal_chunks = one_chunks
        .iter()
        .zip(other_chunks)
        .take_while(|(one_chunk, other_chunk)| are_equal(one_chunk, other_chunk))
        .count();
    let equal_bytes = equal_chunks * CHUNK_BYTES;
    let one_rest = one.get(equal_bytes..).unwrap_or_default();
    let other_rest = other.get(equal_bytes..).unwrap_or_default();
    let equal_rest = one_rest
        .iter()
        .zip(other_rest)
        .take_while(|(one_byte, other_byte)| one_byte == other_byte)
        .count();
    equal_bytes + equal_rest
}

fn to_u64(bytes: usize) -> u64 {
    u64::try_from(bytes).unwrap_or(u64::MAX)
}

/// The far match finder of a frame whose contents several threads search: each waits for the ones
/// before it, for as long as looking their samples up takes.
pub(crate) struct FarMatchTurns<Content> {
    parameters: FarMatchParameters,
    state: Lock<TurnState<Content>>,
    #[cfg(feature = "std")]
    turn_ended: Signal,
}

struct TurnState<Content> {
    finder: FarMatchFinder<Content>,
    /// The content whose turn it is, by its index in the frame.
    next_index: usize,
    /// A thread panicked before its turn ended: no other waits for it.
    #[cfg(feature = "std")]
    is_broken: bool,
}

impl<Content: AsRef<[u8]>> FarMatchTurns<Content> {
    pub(crate) fn new(finder: FarMatchFinder<Content>) -> FarMatchTurns<Content> {
        FarMatchTurns {
            parameters: finder.parameters,
            state: Lock::new(TurnState {
                finder,
                next_index: 0,
                #[cfg(feature = "std")]
                is_broken: false,
            }),
            #[cfg(feature = "std")]
            turn_ended: Signal::new(),
        }
    }

    /// The far matches of `content`, the one of `index` in the frame: those before it must be
    /// searched already, or be under way in other threads. None once a thread has panicked: its
    /// frame is lost.
    pub(crate) fn find<'content>(&self, index: usize, content: &'content [u8]) -> Vec<FarMatch>
    where
        Content: KeptContent<'content>,
    {
        #[cfg(feature = "std")]
        let _told_if_it_panics = Turn { turns: self };
        let samples = Samples::chosen_in(content, self.parameters);
        let spare = self.state().finder.history.spare.take();
        let kept = Content::keep(content, spare);
        let Some(mut state) = self.turn_of(index) else {
            return Vec::new();
        };
        let found = state.finder.find(kept, &samples);
        state.next_index += 1;
        drop(state);
        #[cfg(feature = "std")]
        self.turn_ended.wake_all();
        found
    }

    /// Waits for the turn of the content of `index`; `None` once a thread has panicked.
    #[cfg(feature = "std")]
    fn turn_of(&self, index: usize) -> Option<Held<'_, TurnState<Content>>> {
        let mut state = self.state();
        while state.next_index != index && !state.is_broken {
            state = self.turn_ended.wait(state);
        }
        (!state.is_broken).then_some(state)
    }

    /// The turn of the content of `index`: the one thread there is takes them in order.
    #[cfg(not(feature = "std"))]
    fn turn_of(&self, index: usize) -> Option<Held<'_, TurnState<Content>>> {
        let state = self.state();
        (state.next_index == index).then_some(state)
    }

    fn state(&self) -> Held<'_, TurnState<Content>> {
        self.state.hold()
    }

    /// The bytes that the table, the contents still reached and the spare one take.
    pub(crate) fn held_bytes(&self) -> usize {
        let state = self.state();
        let table_bytes = state.finder.table.bytes();
        let history = &state.finder.history;
        let reached = history.segments.iter().map(|segment| &segment.content);
        let contents = reached.chain(history.spare.as_ref());
        let content_bytes: usize = contents.map(|content| content.as_ref().len()).sum();
        table_bytes.saturating_add(content_bytes)
    }
}

/// The turn of a thread: when a panic ends it, the threads that wait for it are told.
#[cfg(feature = "std")]
struct Turn<'turns, Content> {
    turns: &'turns FarMatchTurns<Content>,
}

#[cfg(feature = "std")]
impl<Content> Drop for Turn<'_, Content> {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            return;
        }
        self.turns.state.hold().is_broken = true;
        self.turns.turn_ended.wake_all();
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod tests {
    use std::sync::Arc;
    use std::thread;

    use super::{
        FarMatch, FarMatchFinder, FarMatchParameters, FarMatchTurns, KeptContent, MarkedPlaces,
        POSITIONS_MARKED_TOGETHER, PositionTable, Samples, entry_of,
    };
    use crate::internal_tests::support::inputs::SeededBytes;

    const PARAMETERS: [FarMatchParameters; 2] =
        [FarMatchParameters::ALL_WRITTEN, FarMatchParameters::WEIGHED];
    const WINDOW_BYTES: u64 = 1 << 20;

    fn random(seed: u64, byte_count: usize) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(byte_count);
        SeededBytes::new(seed).fill(&mut bytes, byte_count);
        bytes
    }

    /// The far matches of `pieces`, given one after the other, by their places in the whole.
    fn found_in(
        pieces: &[&[u8]],
        window_bytes: u64,
        parameters: FarMatchParameters,
        frame_start: u64,
    ) -> Vec<FarMatch> {
        let mut finder = FarMatchFinder::new(parameters, window_bytes);
        finder.history.end = frame_start;
        let mut piece_start = 0;
        let mut found = Vec::new();
        for piece in pieces {
            let samples = Samples::chosen_in(piece, parameters);
            for far_match in finder.find(*piece, &samples) {
                found.push(FarMatch {
                    start: piece_start + far_match.start,
                    ..far_match
                });
            }
            piece_start += piece.len();
        }
        found
    }

    /// Each match repeats what it says, and starts after the one before.
    fn assert_true(content: &[u8], found: &[FarMatch]) {
        let mut searched_from = 0;
        for far_match in found {
            let offset = usize::try_from(far_match.offset).unwrap();
            assert!(offset > 0 && offset <= far_match.start, "{far_match:?}");
            assert!(far_match.start >= searched_from, "{far_match:?}");
            let copied_from = far_match.start - offset..far_match.end() - offset;
            assert!(
                content[copied_from] == content[far_match.start..far_match.end()],
                "{far_match:?}"
            );
            searched_from = far_match.end();
        }
    }

    #[test]
    fn passing_a_repeat_is_found_from_its_first_byte_to_its_last() {
        let repeated = random(1, 5_000);
        let between = random(2, 300_000);
        let content = [&repeated[..], &between, &repeated, b"then something else"].concat();
        for parameters in PARAMETERS {
            let found = found_in(&[&content], WINDOW_BYTES, parameters, 0);
            let expected = FarMatch {
                start: 305_000,
                length: 5_000,
                offset: 305_000,
            };
            assert_eq!(found, [expected]);
        }
    }

    /// A nearer copy that stops sooner does not hide the longer one.
    #[test]
    fn passing_the_copy_that_goes_the_farthest_is_kept() {
        let repeated = random(15, 5_000);
        let content = [
            &repeated[..],
            &random(16, 20_000),
            &repeated[..700],
            &random(17, 20_000),
            &repeated,
        ]
        .concat();
        for parameters in PARAMETERS {
            let found = found_in(&[&content], WINDOW_BYTES, parameters, 0);
            assert_true(&content, &found);
            let last = found.last().unwrap();
            assert_eq!((last.end(), last.offset), (content.len(), 45_700));
            assert!(last.length > 4_500);
        }
    }

    /// Contents of a few hundred bytes, as flushes make them, have far matches too.
    #[test]
    fn passing_contents_shorter_than_a_block_are_searched() {
        let repeated: Vec<Vec<u8>> = (0..20).map(|seed| random(100 + seed, 300)).collect();
        let twice = [&repeated[..], &repeated].concat();
        let pieces: Vec<&[u8]> = twice.iter().map(Vec::as_slice).collect();
        let found = found_in(&pieces, WINDOW_BYTES, PARAMETERS[0], 0);
        assert_true(&twice.concat(), &found);
        assert!(found.len() >= 15, "{} of 20", found.len());
    }

    /// The last byte of the window is reached, and the one before it never is, whether its content
    /// is still held or not.
    #[test]
    fn breaking_a_repeat_past_the_window_is_never_found() {
        let repeated = random(3, 2_000);
        for (distance, is_reached) in [(1 << 20, true), ((1 << 20) + 1, false)] {
            let between = random(4, distance - repeated.len());
            let content = [&repeated[..], &between, &repeated].concat();
            for piece_bytes in [content.len(), 100_000] {
                let pieces: Vec<&[u8]> = content.chunks(piece_bytes).collect();
                let found = found_in(&pieces, WINDOW_BYTES, PARAMETERS[0], 0);
                assert_eq!(!found.is_empty(), is_reached, "{distance}");
                assert_true(&content, &found);
            }
        }
    }

    #[test]
    fn neutral_a_content_that_repeats_nothing_has_no_far_match() {
        let content = random(5, 400_000);
        for parameters in PARAMETERS {
            assert_eq!(found_in(&[&content], WINDOW_BYTES, parameters, 0), []);
            for length in [0, 1, 7, 63, 64, 518, 519, 520] {
                assert_eq!(
                    found_in(&[&content[..length]], WINDOW_BYTES, parameters, 0),
                    []
                );
            }
        }
    }

    /// Whatever the pieces a content comes in, its far matches are true, across them as well, and
    /// cover what one piece alone lets find, but for a few bytes at each cut.
    /// From every place marked to hardly any, and none left from the block before.
    #[test]
    fn neutral_the_places_gathered_by_group_are_those_of_the_marks() {
        let mut marked_places = MarkedPlaces::new();
        for one_in in [1, 2, 9, 64, 200] {
            for seed in 0..20 {
                let drawn = random(seed, POSITIONS_MARKED_TOGETHER);
                let mut marks = [0; POSITIONS_MARKED_TOGETHER];
                for (mark, byte) in marks.iter_mut().zip(drawn) {
                    *mark = u8::from(byte % one_in == 0);
                }
                let places = 0..POSITIONS_MARKED_TOGETHER;
                let one_by_one: Vec<usize> = places.filter(|place| marks[*place] == 1).collect();
                assert_eq!(marked_places.gather(&marks), one_by_one);
            }
        }
        let no_mark = [0; POSITIONS_MARKED_TOGETHER];
        assert_eq!(marked_places.gather(&no_mark), [0_usize; 0]);
    }

    #[test]
    fn inverse_matches_across_pieces_give_back_the_bytes_they_say() {
        let repeated = random(6, 30_000);
        let mut content = [&repeated[..], &random(7, 50_000), &repeated].concat();
        content.extend_from_within(10_000..90_000);
        for parameters in PARAMETERS {
            for piece_bytes in [997, 4_096, 25_000, content.len()] {
                let pieces: Vec<&[u8]> = content.chunks(piece_bytes).collect();
                let found = found_in(&pieces, WINDOW_BYTES, parameters, 0);
                assert_true(&content, &found);
                let covered: usize = found.iter().map(|far_match| far_match.length).sum();
                assert!(covered >= 100_000, "{piece_bytes}: {covered}");
            }
        }
    }

    /// The first copy lies across two contents: the match goes from one to the other, both ways.
    #[test]
    fn inverse_a_match_goes_on_where_its_source_changes_content() {
        let repeated = random(13, 6_000);
        let content = [&repeated[..], &random(14, 40_000), &repeated].concat();
        let expected = FarMatch {
            start: 46_000,
            length: 6_000,
            offset: 46_000,
        };
        for cut in [500, 3_000, 5_500] {
            let pieces = [&content[..cut], &content[cut..46_000], &content[46_000..]];
            let found = found_in(&pieces, WINDOW_BYTES, PARAMETERS[0], 0);
            assert_eq!(found, [expected], "{cut}");
        }
    }

    /// Positions are kept on 32 bits: a repeat on both sides of four gigabytes is found, and an
    /// entry four gigabytes old is not taken for a near one.
    #[test]
    fn derived_positions_go_past_four_gigabytes() {
        let repeated = random(8, 3_000);
        let content = [&repeated[..], &random(9, 90_000), &repeated].concat();
        let across = (1 << 32) - 50_000;
        for frame_start in [across, (1 << 32) + 5, 1 << 40] {
            let found = found_in(&[&content], WINDOW_BYTES, PARAMETERS[0], frame_start);
            assert_eq!(found.len(), 1, "{frame_start}");
            assert_true(&content, &found);
        }
        let mut finder = FarMatchFinder::new(PARAMETERS[0], WINDOW_BYTES);
        let samples = Samples::chosen_in(&repeated, PARAMETERS[0]);
        assert_eq!(finder.find(repeated.clone(), &samples), []);
        finder.history.end = (1 << 32) + 4_000;
        assert_eq!(finder.find(repeated.clone(), &samples), []);
    }

    /// The table grows as its frame does, and keeps the newest entries of each key in order.
    #[test]
    fn derived_the_table_keeps_its_entries_when_it_grows() {
        let mut grown = PositionTable::default();
        grown.make_room_for(1);
        assert_eq!(grown.buckets.len(), 1);
        let keys = [0x1_0000, 0x2_0001, 0x3_0002, 0x4_0001];
        for (position, key) in (1..).zip(keys) {
            grown.remember(position, key);
        }
        grown.make_room_for(4 * 8 + 1);
        assert_eq!(grown.buckets.len(), 8);
        let mut large = PositionTable::default();
        large.make_room_for(8 * 8);
        for (position, key) in (1..).zip(keys) {
            large.remember(position, key);
        }
        assert_eq!(grown.buckets, large.buckets);
        assert_eq!(
            grown.bucket(0x4_0001)[..3],
            [entry_of(4, 0x4_0001), entry_of(2, 0x2_0001), 0]
        );
    }

    /// A content copied goes into the memory of the last one forgotten.
    #[test]
    fn derived_the_memory_of_a_content_forgotten_serves_again() {
        let finder = FarMatchFinder::new(PARAMETERS[0], 5_000);
        let turns = FarMatchTurns::<Vec<u8>>::new(finder);
        let mut held_bytes = Vec::new();
        for index in 0..20 {
            turns.find(index, &random(12, 5_000));
            held_bytes.push(turns.held_bytes());
        }
        let table_bytes = turns.state().finder.table.bytes();
        let most_contents = 3;
        assert_eq!(held_bytes[19], table_bytes + most_contents * 5_000);
        assert_eq!(held_bytes[19], held_bytes[3]);
    }

    /// Runs of equal bytes, whose positions are all chosen or all left, do not fill the memory.
    #[test]
    fn derived_the_samples_are_bounded_whatever_the_content() {
        for byte in 0..=u8::MAX {
            let run = vec![byte; 20_000];
            for parameters in PARAMETERS {
                let samples = Samples::chosen_in(&run, parameters);
                assert!(samples.chosen.len() <= 20_000 / 16 + 1);
            }
        }
        let zeros = Samples::chosen_in(&vec![0; 20_000], PARAMETERS[0]);
        assert!(zeros.chosen.is_empty());
    }

    /// Threads that come in any order find what one alone finds in order.
    #[test]
    fn neutral_the_order_of_the_threads_changes_no_match() {
        let repeated = random(10, 20_000);
        let content = [&repeated[..], &random(11, 30_000), &repeated].concat();
        let pieces: Vec<&[u8]> = content.chunks(7_000).collect();
        let turns_of = || {
            let finder = FarMatchFinder::new(PARAMETERS[0], WINDOW_BYTES);
            FarMatchTurns::<&[u8]>::new(finder)
        };
        let alone = turns_of();
        let expected: Vec<_> = pieces
            .iter()
            .enumerate()
            .map(|(index, piece)| alone.find(index, piece))
            .collect();
        assert!(expected.iter().any(|found| !found.is_empty()));
        let shared = turns_of();
        let found: Vec<_> = thread::scope(|scope| {
            // The last piece comes first: its thread waits for the others.
            let mut threads: Vec<_> = pieces
                .iter()
                .enumerate()
                .rev()
                .map(|(index, piece)| {
                    let shared = &shared;
                    scope.spawn(move || shared.find(index, piece))
                })
                .collect();
            threads.reverse();
            threads
                .into_iter()
                .map(|thread| thread.join().unwrap())
                .collect()
        });
        assert_eq!(found, expected);
    }

    /// A content that panics when it is kept, if it is empty.
    struct Content(Vec<u8>);

    impl AsRef<[u8]> for Content {
        fn as_ref(&self) -> &[u8] {
            &self.0
        }
    }

    impl KeptContent<'_> for Content {
        fn keep(content: &[u8], _spare: Option<Self>) -> Self {
            assert!(!content.is_empty(), "asked for by a test");
            Content(content.to_vec())
        }
    }

    /// The thread of the first content panics: those that wait for its turn find nothing, and are
    /// not kept waiting.
    #[test]
    fn breaking_a_thread_that_panics_keeps_no_other_waiting() {
        let finder = FarMatchFinder::new(PARAMETERS[0], WINDOW_BYTES);
        let turns = Arc::new(FarMatchTurns::<Content>::new(finder));
        let waiting: Vec<_> = (1..4)
            .map(|index| {
                let turns = Arc::clone(&turns);
                thread::spawn(move || turns.find(index, &[0; 1_000]))
            })
            .collect();
        let panicking = Arc::clone(&turns);
        let panicked = thread::spawn(move || panicking.find(0, &[])).join();
        let cause = panicked.unwrap_err();
        assert_eq!(
            *cause.downcast_ref::<&str>().unwrap(),
            "asked for by a test"
        );
        for thread in waiting {
            assert_eq!(thread.join().unwrap(), []);
        }
    }
}
