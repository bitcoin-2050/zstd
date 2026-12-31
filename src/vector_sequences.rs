// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The sequences of a block by groups, for x86-64 processors with AVX2 and BMI2.
//!
//! The loop of every processor (`area_loop`) reads a sequence and executes it at once. These processors
//! have sixteen registers for it, half of what it was written for, and pay fifteen to twenty cycles for
//! each branch they guess wrong. Here a group goes through three short loops, each with few values to
//! keep and next to no branch: where the bits of each sequence are ([`find`]), what they say, eight
//! sequences at once ([`plan`]), and the copies ([`copy`]), a chunk of literals and a chunk or two of
//! the match whatever their lengths.
//!
//! A group with anything out of the ordinary is refused whole, and nothing of it is kept: the usual loop
//! executes it, or refuses it for its own reasons. All of this is safe code, with every access checked.

use core::arch::x86_64::{
    __m256i, _bzhi_u32, _mm_cvtsi32_si128, _mm_cvtsi64_si128, _mm256_add_epi32, _mm256_add_epi64,
    _mm256_and_si256, _mm256_andnot_si256, _mm256_blend_epi32, _mm256_castps_si256,
    _mm256_castsi256_ps, _mm256_cmpeq_epi32, _mm256_cmpgt_epi32, _mm256_cvtepu8_epi32,
    _mm256_extract_epi64, _mm256_max_epi32, _mm256_min_epi32, _mm256_movemask_ps, _mm256_or_si256,
    _mm256_permute2x128_si256, _mm256_permute4x64_epi64, _mm256_permutevar8x32_epi32,
    _mm256_set1_epi32, _mm256_set1_epi64x, _mm256_setr_epi32, _mm256_setr_epi64x,
    _mm256_setzero_si256, _mm256_shuffle_ps, _mm256_slli_epi32, _mm256_sllv_epi32,
    _mm256_srl_epi32, _mm256_srli_epi64, _mm256_srlv_epi32, _mm256_srlv_epi64, _mm256_sub_epi32,
    _mm256_testz_si256,
};

use crate::area_loop::LoopPlace;
use crate::bits::{BITS_AVAILABLE_AFTER_REFILL, load_unread_bits};
use crate::output_area::{AREA_SLACK_BYTES, copy_any_match};
use crate::sequences::{LARGEST_SEQUENCE_TABLE_ROWS as TABLE_ROWS, UsedRows};
use crate::step_words::StepWord;

/// The sequences of a group.
pub(crate) const GROUP: usize = 64;
/// Those worked out at once.
const LANES: usize = 8;
/// What a copy writes at once.
const CHUNK: usize = 32;
const CHUNK_BYTES: u32 = 32;
/// The bits one load always gives.
const LOADED_BITS: u32 = BITS_AVAILABLE_AFTER_REFILL;

// Where each field sits in the word of a state. The words of a sequence's three states are added up: each
// field comes from one of them, but for the first and the last, which add up.

// The state bits are the lowest eight, the first field.

/// The literals length without its extra bits, on 4 bits.
const LITERALS_OVER_SHIFT: u32 = 32;
/// How many extra bits it has, on 5.
const LITERALS_EXTRA_SHIFT: u32 = 36;
/// The match length less [`LEAST_MATCH`] without its extra bits, on 5 bits.
const MATCH_OVER_SHIFT: u32 = 41;
/// How many extra bits it has, on 5.
const MATCH_EXTRA_SHIFT: u32 = 46;
/// The offset code, on 5 bits.
const OFFSET_CODE_SHIFT: u32 = 51;
/// Less all the bits of the sequence, on 8 bits: added to a position, or taken as the count of a shift.
const LESS_TOTAL_SHIFT: u32 = 56;
const FOUR_BITS: u32 = 0b1111;
const FIVE_BITS: u32 = 0b1_1111;
/// What every match length has more than its field.
const LEAST_MATCH: u32 = 3;

/// The three symbols of a sequence, in the order of their tables here.
#[derive(Clone, Copy)]
enum Symbol {
    Offset,
    MatchLength,
    LiteralsLength,
}

/// The three tables of a block side by side, for one register to reach them: those of the offsets, the
/// match lengths and the literals lengths.
pub(crate) struct JoinedTables {
    words: [[u64; TABLE_ROWS]; 3],
    /// What the state bits are added to for the next state.
    bases: [[u32; TABLE_ROWS]; 3],
}

/// Joins the tables of the offsets, the match lengths and the literals lengths.
pub(crate) type JoinTables = fn([UsedRows<'_>; 3]) -> JoinedTables;

#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
pub(crate) fn join_tables(tables: [UsedRows<'_>; 3]) -> JoinedTables {
    let [offsets, match_lengths, literals_lengths] = tables;
    let mut joined = JoinedTables {
        words: [[0; TABLE_ROWS]; 3],
        bases: [[0; TABLE_ROWS]; 3],
    };
    let [offset_words, match_words, literals_words] = &mut joined.words;
    let [offset_bases, match_bases, literals_bases] = &mut joined.bases;
    join_table(offsets, Symbol::Offset, offset_words, offset_bases);
    join_table(match_lengths, Symbol::MatchLength, match_words, match_bases);
    join_table(
        literals_lengths,
        Symbol::LiteralsLength,
        literals_words,
        literals_bases,
    );
    joined
}

#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
#[inline]
fn join_table(
    table: UsedRows<'_>,
    symbol: Symbol,
    words: &mut [u64; TABLE_ROWS],
    bases: &mut [u32; TABLE_ROWS],
) {
    // The states of a small message are few: the rows past them are never read.
    let used_rows = table.rows.iter().take(table.state_count);
    for ((row, word), base) in used_rows.zip(words).zip(bases) {
        *word = joined_word(*row, symbol);
        *base = row.state_base();
    }
}

/// The word of a state, without a branch: a loop over a table then works on several at once.
#[inline]
fn joined_word(row: StepWord, symbol: Symbol) -> u64 {
    let [state_bits, extra_bits, base_field] = row.fields();
    let value = match symbol {
        Symbol::Offset => extra_bits << OFFSET_CODE_SHIFT,
        Symbol::MatchLength => {
            let over = base_field.wrapping_sub(u64::from(LEAST_MATCH)) >> extra_bits;
            ((over & u64::from(FIVE_BITS)) << MATCH_OVER_SHIFT) | (extra_bits << MATCH_EXTRA_SHIFT)
        }
        Symbol::LiteralsLength => {
            let over = base_field >> extra_bits;
            ((over & u64::from(FOUR_BITS)) << LITERALS_OVER_SHIFT)
                | (extra_bits << LITERALS_EXTRA_SHIFT)
        }
    };
    let less_total = 0_u64.wrapping_sub(state_bits + extra_bits) << LESS_TOTAL_SHIFT;
    less_total.wrapping_add(value) + state_bits
}

/// How many chunks are copied for every match that has no more.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MatchChunks {
    One,
    Two,
}

/// Two chunks pay when one state in twelve or more is that of a match longer than one.
const LONG_MATCH_SHARE_DIVISOR: usize = 12;

impl MatchChunks {
    /// What pays with this table of match lengths.
    pub(crate) fn for_table(table: UsedRows<'_>) -> MatchChunks {
        // The first code with extra bits is that of 35 bytes.
        let is_long = |row: &&StepWord| row.extra_bits() > 0;
        let long_states = table
            .rows
            .iter()
            .take(table.state_count)
            .filter(is_long)
            .count();
        if long_states * LONG_MATCH_SHARE_DIVISOR > table.state_count {
            return MatchChunks::Two;
        }
        MatchChunks::One
    }
}

/// What the groups of a block read and never change.
pub(crate) struct GroupLoop<'block> {
    pub(crate) tables: &'block JoinedTables,
    pub(crate) bitstream: &'block [u8],
    pub(crate) literals: &'block [u8],
    pub(crate) window_bytes: usize,
    pub(crate) match_chunks: MatchChunks,
}

/// Executes whole groups from a place on, in an area of the output, up to one that is not ordinary or to
/// the last sequences. The place is moved past those executed.
pub(crate) type ExecuteGroups = fn(&GroupLoop<'_>, &mut LoopPlace, &mut [u8]);

#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
pub(crate) fn execute_groups(input: &GroupLoop<'_>, place: &mut LoopPlace, area: &mut [u8]) {
    let mut found = FoundGroup {
        unread_bits: [0; GROUP],
        sums: [0; GROUP],
    };
    let mut planned = PlannedGroup {
        literals_lengths: [0; GROUP],
        match_lengths: [0; GROUP],
        offsets: [0; GROUP],
    };
    // The last sequence of a block has no next states to read.
    while place.remaining_sequences > GROUP {
        let mut next = *place;
        let is_executed = find(input, &mut next, &mut found).is_some()
            && plan(input, &mut next, &found, &mut planned).is_some()
            && copy_group(input, &mut next, &planned, area).is_some();
        if !is_executed {
            return;
        }
        *place = next;
    }
}

/// Where the bits of each sequence of a group are.
struct FoundGroup {
    /// From its first bit, at the top.
    unread_bits: [u64; GROUP],
    /// The words of its three states, added up.
    sums: [u64; GROUP],
}

/// The first loop: from state to state, with nothing on that chain but the states themselves. `None` where
/// the stream has no whole load any more.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
#[inline(never)]
fn find(input: &GroupLoop<'_>, place: &mut LoopPlace, found: &mut FoundGroup) -> Option<()> {
    let GroupLoop {
        tables, bitstream, ..
    } = input;
    let [offset_words, match_words, literals_words] = &tables.words;
    let [offset_bases, match_bases, literals_bases] = &tables.bases;
    let mut states = place.states;
    let mut bits_below = place.unread_bit_count.checked_sub(LOADED_BITS as usize)?;
    let mut unread_bits = load_unread_bits(bitstream, bits_below)?;
    for (found_bits, found_sum) in found.unread_bits.iter_mut().zip(&mut found.sums) {
        let offset_word = *offset_words.get(states.offset)?;
        let match_word = *match_words.get(states.match_length)?;
        let literals_word = *literals_words.get(states.literals_length)?;
        let without_literals = offset_word.wrapping_add(match_word);
        let sum = without_literals.wrapping_add(literals_word);
        *found_bits = unread_bits;
        *found_sum = sum;
        let less_total = sum.cast_signed() >> LESS_TOTAL_SHIFT;
        // Before the first bit of the stream, it wraps past its end, where nothing is read.
        bits_below = bits_below.wrapping_add_signed(less_total as isize);
        // The states' bits are the last of the sequence: the offset's, then above them the match
        // length's, then the literals length's. A shift reads the six low bits of its count, where the
        // words have the state bits alone.
        let next_state = |word: u64, words_below: u64, base: u32| {
            let count = less_total.cast_unsigned().wrapping_add(words_below);
            let fields = unread_bits.wrapping_shr(low_half(count));
            (_bzhi_u32(low_half(fields), low_half(word)) + base) as usize
        };
        states.offset = next_state(offset_word, 0, *offset_bases.get(states.offset)?);
        let match_base = *match_bases.get(states.match_length)?;
        states.match_length = next_state(match_word, offset_word, match_base);
        let literals_base = *literals_bases.get(states.literals_length)?;
        states.literals_length = next_state(literals_word, without_literals, literals_base);
        unread_bits = load_unread_bits(bitstream, bits_below)?;
    }
    place.states = states;
    place.unread_bit_count = bits_below + LOADED_BITS as usize;
    place.remaining_sequences -= GROUP;
    Some(())
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "the high half is left out on purpose"
)]
#[inline]
fn low_half(word: u64) -> u32 {
    word as u32
}

/// The numbers of each sequence of a group.
struct PlannedGroup {
    literals_lengths: [u32; GROUP],
    match_lengths: [u32; GROUP],
    /// With [`IS_SPECIAL`] over an offset whose sequence is not a chunk of each.
    offsets: [u32; GROUP],
}

/// An offset is below 2^31: the loop refuses more ([`LoopPlace`]).
const IS_SPECIAL: u32 = 1 << 31;

/// By which sequences of four repeat an offset, and which one (the low bits of the four numbers, then the
/// high bits): where the offset of each is, then the three to repeat after them, among the four new
/// offsets and the three to repeat before.
static ORDERS: [[u8; LANES]; 256] = orders();

#[expect(
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    reason = "evaluated at compile time, where an index out of bounds fails the build; the lanes are below 8"
)]
const fn orders() -> [[u8; LANES]; 256] {
    let mut orders = [[0; LANES]; 256];
    let mut index = 0;
    while index < orders.len() {
        let [mut first, mut second, mut third] = [4_u8, 5, 6];
        let mut lane = 0;
        while lane < 4 {
            let low_bit = (index >> lane) & 1;
            let high_bit = (index >> (lane + 4)) & 1;
            [first, second, third] = match (high_bit, low_bit) {
                (0, 0) => [lane as u8, first, second],
                (0, _) => [first, second, third],
                (_, 0) => [second, first, third],
                (_, _) => [third, first, second],
            };
            orders[index][lane] = first;
            lane += 1;
        }
        orders[index][4] = first;
        orders[index][5] = second;
        orders[index][6] = third;
        orders[index][7] = 7;
        index += 1;
    }
    orders
}

#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
#[inline]
fn order(index: u32) -> __m256i {
    let lanes = ORDERS
        .get(index as usize & 0xFF)
        .copied()
        .unwrap_or_default();
    _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(i64::from_le_bytes(lanes)))
}

/// What the second loop refuses a group for, gathered over its eight turns.
struct Refusals {
    /// The least of the high halves of the sums: the bits of a sequence, negated, are at its top.
    least_sum: __m256i,
    /// The extra bits of a sequence past the 32 that a lane holds.
    extra_past_lane: __m256i,
    largest_offset: __m256i,
}

impl Refusals {
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    #[inline]
    fn has_none(&self, window_bytes: usize) -> bool {
        let most_bits = _mm256_set1_epi32((LOADED_BITS.cast_signed()).wrapping_neg() << 24);
        let has_more_bits = _mm256_cmpgt_epi32(most_bits, self.least_sum);
        let window = _mm256_set1_epi32(i32::try_from(window_bytes).unwrap_or(i32::MAX));
        let is_past_window = _mm256_cmpgt_epi32(self.largest_offset, window);
        let refused = _mm256_or_si256(
            _mm256_or_si256(has_more_bits, is_past_window),
            self.extra_past_lane,
        );
        _mm256_testz_si256(refused, refused) == 1
    }
}

/// The second loop: what the bits of eight sequences at a time say. `None` for a sequence with more bits
/// than a load gives, more extra bits than a lane holds, or an offset past the window.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
#[inline(never)]
fn plan(
    input: &GroupLoop<'_>,
    place: &mut LoopPlace,
    found: &FoundGroup,
    planned: &mut PlannedGroup,
) -> Option<()> {
    let zero = _mm256_setzero_si256();
    let mut refusals = Refusals {
        least_sum: zero,
        extra_past_lane: zero,
        largest_offset: zero,
    };
    let [first, second, third] = place.offsets.map(u32::cast_signed);
    let mut recent = _mm256_setr_epi32(0, 0, 0, 0, first, second, third, 0);
    let (all_bits, _) = found.unread_bits.as_chunks::<LANES>();
    let (all_sums, _) = found.sums.as_chunks::<LANES>();
    let (literals_lengths, _) = planned.literals_lengths.as_chunks_mut::<LANES>();
    let (match_lengths, _) = planned.match_lengths.as_chunks_mut::<LANES>();
    let (offsets, _) = planned.offsets.as_chunks_mut::<LANES>();
    let outputs = literals_lengths.iter_mut().zip(match_lengths).zip(offsets);
    for ((bits, sums), ((literals_out, match_out), offsets_out)) in
        all_bits.iter().zip(all_sums).zip(outputs)
    {
        let numbers = numbers_of(bits, sums, &mut refusals);
        let (offset, recent_after) = resolve(numbers.offset_value, numbers.literals_length, recent);
        recent = recent_after;
        refusals.largest_offset = _mm256_max_epi32(refusals.largest_offset, offset);
        let special = special_among(&numbers, offset, input.match_chunks);
        store(numbers.literals_length, literals_out);
        store(numbers.match_length, match_out);
        store(_mm256_or_si256(offset, special), offsets_out);
    }
    if !refusals.has_none(input.window_bytes) {
        return None;
    }
    let mut lanes = [0; LANES];
    store(recent, &mut lanes);
    let [_, _, _, _, last, before_last, oldest, _] = lanes;
    place.offsets = [last, before_last, oldest];
    Some(())
}

/// The numbers of eight sequences.
struct Numbers {
    literals_length: __m256i,
    match_length: __m256i,
    offset_value: __m256i,
}

#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
#[inline]
fn numbers_of(bits: &[u64; LANES], sums: &[u64; LANES], refusals: &mut Refusals) -> Numbers {
    let [low_bits, high_bits] = load_halves(bits);
    let [low_sums, high_sums] = load_halves(sums);
    let low_extra = extra_bits_of(low_bits, low_sums);
    let high_extra = extra_bits_of(high_bits, high_sums);
    refusals.extra_past_lane = _mm256_or_si256(
        refusals.extra_past_lane,
        join::<HIGH_HALVES>(low_extra, high_extra),
    );
    let sum = join::<HIGH_HALVES>(low_sums, high_sums);
    refusals.least_sum = _mm256_min_epi32(refusals.least_sum, sum);
    let extra = join::<LOW_HALVES>(low_extra, high_extra);
    let literals_over = field(sum, LITERALS_OVER_SHIFT, FOUR_BITS);
    let literals_count = field(sum, LITERALS_EXTRA_SHIFT, FIVE_BITS);
    let (literals_length, extra) = split(extra, literals_over, literals_count);
    let match_over = field(sum, MATCH_OVER_SHIFT, FIVE_BITS);
    let match_count = field(sum, MATCH_EXTRA_SHIFT, FIVE_BITS);
    let (match_length, extra) = split(extra, match_over, match_count);
    // The offset's extra bits are left, and its code is their number: its baseline is a one over them.
    let offset_code = field(sum, OFFSET_CODE_SHIFT, FIVE_BITS);
    let offset_baseline = _mm256_sllv_epi32(_mm256_set1_epi32(1), offset_code);
    let least_match = _mm256_set1_epi32(LEAST_MATCH.cast_signed());
    Numbers {
        literals_length,
        match_length: _mm256_add_epi32(match_length, least_match),
        offset_value: _mm256_add_epi32(extra, offset_baseline),
    }
}

/// The extra bits of four sequences at the bottom of their words: the offset's, over the match length's,
/// over the literals length's.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
#[inline]
fn extra_bits_of(bits: __m256i, sums: __m256i) -> __m256i {
    let count_mask = _mm256_set1_epi64x(i64::from(u64::BITS - 1));
    // Less all the bits, and the state bits again: the sums have nothing else in what the mask keeps.
    let less_extra = _mm256_add_epi64(
        sums,
        _mm256_srli_epi64::<{ LESS_TOTAL_SHIFT.cast_signed() }>(sums),
    );
    // In two shifts: there may be no extra bit, and one shift cannot take all the others out.
    let count = _mm256_and_si256(_mm256_add_epi64(less_extra, count_mask), count_mask);
    _mm256_srlv_epi64(_mm256_srli_epi64::<1>(bits), count)
}

/// A field of the high halves of eight sums, by its place in the whole word.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
#[inline]
fn field(high_sums: __m256i, shift: u32, mask: u32) -> __m256i {
    let count = _mm_cvtsi32_si128((shift - u32::BITS).cast_signed());
    let mask = _mm256_set1_epi32(mask.cast_signed());
    _mm256_and_si256(_mm256_srl_epi32(high_sums, count), mask)
}

/// The `count` lowest bits of each lane with `over` above them, then the lane without them.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
#[inline]
fn split(lanes: __m256i, over: __m256i, count: __m256i) -> (__m256i, __m256i) {
    let above = _mm256_srlv_epi32(lanes, count);
    let taken_off = _mm256_sllv_epi32(_mm256_sub_epi32(above, over), count);
    (_mm256_sub_epi32(lanes, taken_off), above)
}

/// The offsets of eight sequences, and the three to repeat after them, in the lanes 4 to 6 of a vector as
/// `recent` has those before them (RFC 8878, 3.1.1.5).
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
#[inline]
fn resolve(values: __m256i, literals_lengths: __m256i, recent: __m256i) -> (__m256i, __m256i) {
    let largest_repeat = _mm256_set1_epi32(3);
    let is_new = _mm256_cmpgt_epi32(values, largest_repeat);
    // Without literals the repeats count from the second one: a comparison that holds is less one.
    let has_no_literals = _mm256_cmpeq_epi32(literals_lengths, _mm256_setzero_si256());
    let repeats = _mm256_andnot_si256(is_new, _mm256_sub_epi32(values, has_no_literals));
    if _mm256_testz_si256(repeats, _mm256_set1_epi32(4)) == 0 {
        return resolve_one_by_one(values, repeats, recent);
    }
    let low_bits = signs(_mm256_slli_epi32::<31>(repeats));
    let high_bits = signs(_mm256_slli_epi32::<30>(repeats));
    let new_offsets = _mm256_sub_epi32(values, largest_repeat);
    let first_four = _mm256_permutevar8x32_epi32(
        _mm256_blend_epi32::<0xF0>(new_offsets, recent),
        order((low_bits & 0xF) | ((high_bits & 0xF) << 4)),
    );
    let last_four = _mm256_permutevar8x32_epi32(
        _mm256_permute2x128_si256::<0x31>(new_offsets, first_four),
        order((low_bits >> 4) | (high_bits & 0xF0)),
    );
    let offsets = _mm256_permute2x128_si256::<0x20>(first_four, last_four);
    (offsets, last_four)
}

/// [`resolve`] where a sequence repeats the last offset less one, which no order has.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
#[cold]
#[inline(never)]
fn resolve_one_by_one(values: __m256i, repeats: __m256i, recent: __m256i) -> (__m256i, __m256i) {
    let mut value_lanes = [0; LANES];
    let mut repeat_lanes = [0; LANES];
    let mut recent_lanes = [0; LANES];
    store(values, &mut value_lanes);
    store(repeats, &mut repeat_lanes);
    store(recent, &mut recent_lanes);
    let [_, _, _, _, mut first, mut second, mut third, _] = recent_lanes;
    let mut offsets = [0; LANES];
    let sequences = value_lanes.iter().zip(repeat_lanes);
    for ((value, repeat), offset) in sequences.zip(&mut offsets) {
        [first, second, third] = match repeat {
            0 => [value.wrapping_sub(3), first, second],
            1 => [first, second, third],
            2 => [second, first, third],
            3 => [third, first, second],
            // One less than an offset of 1 is refused by the copies, as every offset of 0.
            _ => [first.wrapping_sub(1), first, second],
        };
        *offset = first;
    }
    let recent_after = [0, 0, 0, 0, first, second, third, 0];
    (load(&offsets), load(&recent_after))
}

/// The sign of each lane, the first one lowest.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
#[inline]
fn signs(lanes: __m256i) -> u32 {
    _mm256_movemask_ps(_mm256_castsi256_ps(lanes)).cast_unsigned()
}

/// [`IS_SPECIAL`] for the sequences of eight that are not a chunk of literals and the chunks of a match:
/// longer, or with a match that repeats itself within its first chunk.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
#[inline]
fn special_among(numbers: &Numbers, offset: __m256i, match_chunks: MatchChunks) -> __m256i {
    let chunk = _mm256_set1_epi32(CHUNK_BYTES.cast_signed());
    let copied_match = match match_chunks {
        MatchChunks::One => chunk,
        MatchChunks::Two => _mm256_add_epi32(chunk, chunk),
    };
    let has_more_literals = _mm256_cmpgt_epi32(numbers.literals_length, chunk);
    let has_longer_match = _mm256_cmpgt_epi32(numbers.match_length, copied_match);
    let first_chunk = _mm256_min_epi32(numbers.match_length, chunk);
    let is_close = _mm256_cmpgt_epi32(first_chunk, offset);
    let is_special = _mm256_or_si256(
        _mm256_or_si256(has_more_literals, has_longer_match),
        is_close,
    );
    _mm256_slli_epi32::<31>(is_special)
}

/// Picks the low halves of the words of two vectors, for [`join`].
const LOW_HALVES: i32 = 0b10_00_10_00;
/// Picks their high halves.
const HIGH_HALVES: i32 = 0b11_01_11_01;

/// Half of each word of two vectors, in order.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
#[inline]
fn join<const HALVES: i32>(low: __m256i, high: __m256i) -> __m256i {
    let picked = _mm256_shuffle_ps::<HALVES>(_mm256_castsi256_ps(low), _mm256_castsi256_ps(high));
    _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_castps_si256(picked))
}

#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
#[inline]
fn load_halves(words: &[u64; LANES]) -> [__m256i; 2] {
    let [first, second, third, fourth, fifth, sixth, seventh, eighth] = words.map(u64::cast_signed);
    [
        _mm256_setr_epi64x(first, second, third, fourth),
        _mm256_setr_epi64x(fifth, sixth, seventh, eighth),
    ]
}

#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
#[inline]
fn load(lanes: &[u32; LANES]) -> __m256i {
    let [first, second, third, fourth, fifth, sixth, seventh, eighth] = lanes.map(u32::cast_signed);
    _mm256_setr_epi32(first, second, third, fourth, fifth, sixth, seventh, eighth)
}

/// The lanes of a vector in an array: one store once compiled.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
#[inline]
fn store(lanes: __m256i, places: &mut [u32; LANES]) {
    let words = [
        _mm256_extract_epi64::<0>(lanes),
        _mm256_extract_epi64::<1>(lanes),
        _mm256_extract_epi64::<2>(lanes),
        _mm256_extract_epi64::<3>(lanes),
    ];
    let (pairs, _) = places.as_chunks_mut::<2>();
    for (pair, word) in pairs.iter_mut().zip(words) {
        let word = word.cast_unsigned();
        *pair = [low_half(word), low_half(word >> u32::BITS)];
    }
}

#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
#[inline]
fn copy_group(
    input: &GroupLoop<'_>,
    place: &mut LoopPlace,
    planned: &PlannedGroup,
    area: &mut [u8],
) -> Option<()> {
    match input.match_chunks {
        MatchChunks::One => copy::<false>(input.literals, place, planned, area),
        MatchChunks::Two => copy::<true>(input.literals, place, planned, area),
    }
}

/// The third loop: the literals and the match of each sequence. `None` where one would leave the literals,
/// the area or their slack.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
#[inline(never)]
fn copy<const COPIES_TWO_CHUNKS: bool>(
    literals: &[u8],
    place: &mut LoopPlace,
    planned: &PlannedGroup,
    area: &mut [u8],
) -> Option<()> {
    let mut literal_position = place.literal_position;
    let mut position = place.position;
    let lengths = planned.literals_lengths.iter().zip(&planned.match_lengths);
    for ((literals_length, match_length), offset) in lengths.zip(&planned.offsets) {
        let match_start = position.wrapping_add(*literals_length);
        copy_chunk(literals, literal_position, area, position)?;
        if offset & IS_SPECIAL == 0 {
            // An offset past the area's first byte wraps, to more than the area has.
            let source = match_start.wrapping_sub(*offset);
            copy_chunk_within(area, source, match_start)?;
            if COPIES_TWO_CHUNKS {
                let next_source = source.wrapping_add(CHUNK_BYTES);
                copy_chunk_within(area, next_source, match_start.wrapping_add(CHUNK_BYTES))?;
            }
        } else {
            let special = SpecialSequence {
                literals_length: *literals_length,
                match_length: *match_length,
                offset: offset & !IS_SPECIAL,
            };
            special.copy_rest(literals.get(literal_position as usize..)?, area, position)?;
        }
        literal_position = literal_position.wrapping_add(*literals_length);
        position = match_start.wrapping_add(*match_length);
    }
    // The copies stayed within the slack: where they end has to be before it.
    let keeps_slack = |end: u32, bytes: &[u8]| end as usize + AREA_SLACK_BYTES <= bytes.len();
    if !keeps_slack(literal_position, literals) || !keeps_slack(position, area) {
        return None;
    }
    place.literal_position = literal_position;
    place.position = position;
    Some(())
}

#[inline]
fn copy_chunk(source: &[u8], source_position: u32, area: &mut [u8], position: u32) -> Option<()> {
    let start = source_position as usize;
    let chunk = source.get(start..start + CHUNK)?;
    let place = area.get_mut(position as usize..position as usize + CHUNK)?;
    place.copy_from_slice(chunk);
    Some(())
}

/// The chunk is read whole before it is written.
#[inline]
fn copy_chunk_within(area: &mut [u8], source_position: u32, position: u32) -> Option<()> {
    let start = source_position as usize;
    let chunk = *area.get(start..start + CHUNK)?.first_chunk::<CHUNK>()?;
    let place = area.get_mut(position as usize..position as usize + CHUNK)?;
    place.copy_from_slice(&chunk);
    Some(())
}

/// A sequence that is more than a chunk of each, or whose match repeats itself.
struct SpecialSequence {
    literals_length: u32,
    match_length: u32,
    offset: u32,
}

impl SpecialSequence {
    /// Copies its literals past their first chunk, which is at `position` already, and its match.
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    #[inline(never)]
    fn copy_rest(&self, literals: &[u8], area: &mut [u8], position: u32) -> Option<()> {
        for copied in (CHUNK_BYTES..self.literals_length).step_by(CHUNK) {
            copy_chunk(literals, copied, area, position.checked_add(copied)?)?;
        }
        let match_start = position.checked_add(self.literals_length)?;
        if self.offset < CHUNK_BYTES {
            let [start, offset, length] =
                [match_start, self.offset, self.match_length].map(|bytes| bytes as usize);
            return copy_any_match(area, start, offset, length);
        }
        let source = match_start.checked_sub(self.offset)?;
        for copied in (0..self.match_length).step_by(CHUNK) {
            copy_chunk_within(
                area,
                source.checked_add(copied)?,
                match_start.checked_add(copied)?,
            )?;
        }
        Some(())
    }
}
