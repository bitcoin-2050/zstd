// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! FSE on the encoder side: normalizing counts, writing a table description, and the
//! encoding table, each the inverse of a step of the decoder (RFC 8878, 4.1).
//!
//! Encoding runs backward over the symbols. The encoder's state is the state the
//! decoder will be in after the symbol being encoded; for that symbol it finds the one
//! state of the symbol whose transition reaches it, writes the transition's bits, and
//! takes that state. The construction mirrors `fse::assign_next_states`: a symbol of
//! probability `p` owns the values `p .. 2p - 1`, and value `v` reaches the next states
//! `(v << bits) - table_size` and the following `2^bits - 1`.

use alloc::vec::Vec;
use core::hint::select_unpredictable;

use crate::bit_writer::{BitRun, BitSink, SliceBitWriter};
use crate::cost::{cost_of_frequency, log2};
use crate::fse::{LESS_THAN_ONE_PROBABILITY, NormalizedDistribution, visit_spread};

/// The smallest accuracy log a description can write (`low4bits + 5`).
pub(crate) const SMALLEST_ACCURACY_LOG: u8 = 5;
const ACCURACY_LOG_FIELD_BITS: u32 = 4;
const ZERO_REPEAT_FLAG_BITS: u32 = 2;
const ZERO_REPEAT_CONTINUES: u64 = 3;
/// The most a symbol takes in a description: a value of 16 bits at the largest accuracy, then a
/// flag of two after a zero.
const LARGEST_PROBABILITY_BYTES: usize = 3;
/// Around the symbols: the accuracy, and the 8 bytes a flush stores.
const DESCRIPTION_SLACK_BYTES: usize = 1 + 8;

/// Normalizes `counts` (at least two symbols present) to a table of an accuracy chosen
/// for their total, at most `largest_accuracy_log`. Every present symbol keeps at least
/// one state; the states left after rounding go where they save the most bits.
pub(crate) fn normalize_counts(counts: &[u32], largest_accuracy_log: u8) -> NormalizedDistribution {
    let mut distribution = NormalizedDistribution::empty();
    normalize_counts_into(counts, largest_accuracy_log, &mut distribution);
    distribution
}

/// As [`normalize_counts`], in a distribution kept from table to table.
pub(crate) fn normalize_counts_into(
    counts: &[u32],
    largest_accuracy_log: u8,
    distribution: &mut NormalizedDistribution,
) {
    let total: u64 = counts.iter().map(|count| u64::from(*count)).sum();
    let present_symbols = counts.iter().filter(|count| **count > 0).count();
    let accuracy_log = choose_accuracy_log(total, present_symbols, largest_accuracy_log);
    let table_size = 1_i64 << accuracy_log;
    // On the stack (a vector per normalization, four per block of small inputs).
    let mut all_probabilities = [0_i16; LARGEST_ALPHABET];
    let symbol_count = counts.len().min(LARGEST_ALPHABET);
    let probabilities = all_probabilities
        .get_mut(..symbol_count)
        .unwrap_or_default();
    scale_probabilities(counts, total, table_size, probabilities);
    let assigned: i64 = probabilities
        .iter()
        .map(|probability| i64::from(*probability))
        .sum();
    rebalance(probabilities, counts, table_size - assigned);
    let last_present = probabilities
        .iter()
        .rposition(|probability| *probability != 0)
        .unwrap_or(0);
    let used = probabilities.get(..=last_present).unwrap_or_default();
    distribution.set_probabilities(accuracy_log, used);
}

/// About a quarter of a state per sample, at least enough states for every present
/// symbol to have two on average, and within the format's bounds.
fn choose_accuracy_log(total: u64, present_symbols: usize, largest_accuracy_log: u8) -> u8 {
    let total_bits = u64::BITS - total.leading_zeros();
    let from_total = u8::try_from(total_bits.saturating_sub(2)).unwrap_or(u8::MAX);
    let mut accuracy_log = from_total.clamp(SMALLEST_ACCURACY_LOG, largest_accuracy_log);
    while accuracy_log < largest_accuracy_log && (1_usize << accuracy_log) < 2 * present_symbols {
        accuracy_log += 1;
    }
    accuracy_log
}

/// Each present symbol's share of the table, rounded to the nearest state and at least one,
/// into `probabilities` (one slot per count). Rounding to the nearest, where flooring left
/// about half a state per symbol to place one at a time, leaves `rebalance` only the few states
/// the roundings do not cancel. Which symbols are present is no question the processor can guess:
/// every share is computed, and that of an absent symbol left out.
fn scale_probabilities(counts: &[u32], total: u64, table_size: i64, probabilities: &mut [i16]) {
    let table_size_wide = u64::try_from(table_size).unwrap_or(0);
    let divisor = total.max(1);
    let multiplier = (divisor <= LARGEST_MULTIPLIED_TOTAL && table_size_wide <= LARGEST_TABLE_SIZE)
        .then(|| (1 << QUOTIENT_FRACTION_BITS) / divisor + 1);
    for (probability, count) in probabilities.iter_mut().zip(counts) {
        let dividend = u64::from(*count) * table_size_wide + divisor / 2;
        let scaled = match multiplier {
            Some(multiplier) => dividend.wrapping_mul(multiplier) >> QUOTIENT_FRACTION_BITS,
            None => dividend / divisor,
        };
        let share = i16::try_from(scaled.max(1)).unwrap_or(i16::MAX);
        *probability = if *count == 0 { 0 } else { share };
    }
}

/// Shares of totals up to this are divided by a multiplication: with 50 fractional bits, its
/// quotients are those of the division. The dividend, at most 2^9 totals and a half, is below
/// 2^30, and the multiplier too large by less than a total: the error stays under a total's part.
const LARGEST_MULTIPLIED_TOTAL: u64 = 1 << 20;
const QUOTIENT_FRACTION_BITS: u32 = 50;
const LARGEST_TABLE_SIZE: u64 = 1 << LARGEST_ACCURACY_LOG;

/// Room for the largest alphabet normalized here, the 53 match length codes (RFC 8878,
/// 3.1.1.3.2.1.1).
const LARGEST_ALPHABET: usize = 64;

/// Whether the rounded probabilities hold too few states, or too many.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Adjustment {
    AddStates,
    RemoveStates,
}

/// Adds or removes `difference` states, one at a time, where the cost in bits changes
/// least: a state given to symbol `s` of probability `p` saves `count_s * log2((p + 1) /
/// p)` bits, a state taken costs `count_s * log2(p / (p - 1))`.
///
/// Only the symbols that can change are scored, side by side, and each once, then again only when
/// it has just changed: a rebalance of `d` states takes `n + d` logarithms instead of `n * d`. The
/// removal picks the symbol that loses the fewest bits.
fn rebalance(probabilities: &mut [i16], counts: &[u32], difference: i64) {
    if difference == 0 {
        return;
    }
    let adjustment = if difference > 0 {
        Adjustment::AddStates
    } else {
        Adjustment::RemoveStates
    };
    let ratios = adjustment.ratios();
    let score_of = |probability: i16, count: u32| {
        let state_count = usize::from(probability.unsigned_abs());
        f64::from(count) * adjustment.ratio(ratios, state_count)
    };
    let mut symbols = [0_usize; LARGEST_ALPHABET];
    let mut scores = [0.0_f64; LARGEST_ALPHABET];
    let mut scored_count = 0;
    // Every symbol is scored, and written over by the next when it cannot change.
    for (symbol, (probability, count)) in probabilities.iter().zip(counts).enumerate() {
        if let (Some(place), Some(symbol_score)) =
            (symbols.get_mut(scored_count), scores.get_mut(scored_count))
        {
            *place = symbol;
            *symbol_score = score_of(*probability, *count);
        }
        scored_count += usize::from(adjustment.can_change(*probability));
    }
    let scores = scores.get_mut(..scored_count).unwrap_or_default();
    for _ in 0..difference.unsigned_abs() {
        let Some(best) = best_score_index(scores) else {
            return;
        };
        let symbol = symbols.get(best).copied().unwrap_or(0);
        let (Some(probability), Some(count), Some(score)) = (
            probabilities.get_mut(symbol),
            counts.get(symbol),
            scores.get_mut(best),
        ) else {
            return;
        };
        match adjustment {
            Adjustment::AddStates => *probability += 1,
            Adjustment::RemoveStates => *probability -= 1,
        }
        *score = if adjustment.can_change(*probability) {
            score_of(*probability, *count)
        } else {
            f64::NEG_INFINITY
        };
    }
}

impl Adjustment {
    /// Whether a symbol of `probability` states can change: it is present, and keeps one.
    #[inline]
    fn can_change(self, probability: i16) -> bool {
        match self {
            Adjustment::AddStates => probability >= 1,
            Adjustment::RemoveStates => probability >= 2,
        }
    }

    /// The logarithms of the change, by the states a symbol has.
    fn ratios(self) -> &'static StateRatios {
        let ratios = rebalance_ratios();
        match self {
            Adjustment::AddStates => &ratios.added,
            Adjustment::RemoveStates => &ratios.removed,
        }
    }

    /// The bits that one state more, or less, saves on each symbol coded with `state_count`
    /// states (the opposite of the bits it costs): the higher the better.
    #[inline]
    fn ratio(self, ratios: &StateRatios, state_count: usize) -> f64 {
        let step = match self {
            Adjustment::AddStates => 1.0,
            Adjustment::RemoveStates => -1.0,
        };
        ratio_log(ratios, state_count, step)
    }
}

/// `log2((p + 1) / p)` and `log2((p - 1) / p)` for every state count `p` of a table, computed
/// once (a logarithm per symbol and per state moved, the normalization's main cost on blocks of
/// small inputs). The same expressions as before, so the same values and the same choices.
struct RebalanceRatios {
    added: StateRatios,
    removed: StateRatios,
}

type StateRatios = [f64; LARGEST_TABLE_STATES + 1];

fn rebalance_ratios() -> &'static RebalanceRatios {
    static RATIOS: RebalanceRatios = RebalanceRatios {
        added: state_ratios(1.0),
        removed: state_ratios(-1.0),
    };
    &RATIOS
}

/// `log2((p + step) / p)` for every state count `p` of a table, worked out by the compiler.
#[expect(
    clippy::cast_precision_loss,
    clippy::indexing_slicing,
    reason = "a state count is exact in a f64, and the compiler refuses an index past the table"
)]
const fn state_ratios(step: f64) -> StateRatios {
    let mut ratios = [0.0; LARGEST_TABLE_STATES + 1];
    let mut state_count = 0;
    while state_count < ratios.len() {
        let current = state_count as f64;
        ratios[state_count] = log2((current + step) / current);
        state_count += 1;
    }
    ratios
}

/// The ratio's logarithm for `state_count` states from its table, or computed when the
/// count is past the table's sizes (`step` is +1 for an added state, -1 for a removed
/// one).
fn ratio_log(table: &StateRatios, state_count: usize, step: f64) -> f64 {
    if let Some(ratio) = table.get(state_count) {
        return *ratio;
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "a state count of a table of at most 2^15 states is exact in a f64"
    )]
    let current = state_count as f64;
    log2((current + step) / current)
}

/// The first of the highest scores, `None` when no symbol can change any more.
fn best_score_index(scores: &[f64]) -> Option<usize> {
    let mut best_index = 0;
    let mut best_score = f64::NEG_INFINITY;
    for (index, score) in scores.iter().enumerate() {
        let is_better = *score > best_score;
        best_index = select_unpredictable(is_better, index, best_index);
        best_score = select_unpredictable(is_better, *score, best_score);
    }
    (best_score > f64::NEG_INFINITY).then_some(best_index)
}

/// Writes the description of `distribution` (RFC 8878, 4.1.1): the inverse of
/// `fse::read_distribution`.
pub(crate) fn write_distribution(distribution: &NormalizedDistribution) -> Vec<u8> {
    let mut description = Vec::new();
    append_distribution(distribution, &mut description);
    description
}

/// Appends the description of `distribution` to `output` (the sequences section prices each
/// written table with its description, in a kept buffer).
pub(crate) fn append_distribution(distribution: &NormalizedDistribution, output: &mut Vec<u8>) {
    let start = output.len();
    let room_bytes = LARGEST_PROBABILITY_BYTES * distribution.probabilities().len();
    output.resize(start + room_bytes + DESCRIPTION_SLACK_BYTES, 0);
    let written_bytes = output
        .get_mut(start..)
        .and_then(|room| write_distribution_in(distribution, room));
    // The room holds any description.
    debug_assert!(written_bytes.is_some());
    output.truncate(start + written_bytes.unwrap_or(0));
}

/// Writes the description at the start of `room`; returns its length.
fn write_distribution_in(distribution: &NormalizedDistribution, room: &mut [u8]) -> Option<usize> {
    let mut writer = SliceBitWriter::new(room);
    let accuracy_log = distribution.accuracy_log();
    writer.append_bits(
        u64::from(accuracy_log - SMALLEST_ACCURACY_LOG),
        ACCURACY_LOG_FIELD_BITS,
    );
    let probabilities = distribution.probabilities();
    let mut remaining_plus_one: u32 = (1 << accuracy_log) + 1;
    let mut symbol = 0;
    while remaining_plus_one > 1 {
        let Some(&probability) = probabilities.get(symbol) else {
            break;
        };
        let value = u32::try_from(i32::from(probability) + 1).unwrap_or(0);
        write_probability_value(&mut writer, value, remaining_plus_one);
        remaining_plus_one -= u32::from(probability.unsigned_abs());
        symbol += 1;
        if probability == 0 {
            symbol +=
                write_zero_repeats(&mut writer, probabilities.get(symbol..).unwrap_or_default());
        }
    }
    writer.finish_padded()
}

/// The inverse of `fse::read_probability_value`. A value has one of two lengths, and one of two
/// codes when it has the longer: both chosen by arithmetic, as the processor cannot guess them.
fn write_probability_value(writer: &mut SliceBitWriter<'_>, value: u32, largest_value: u32) {
    let full_bit_count = u32::BITS - largest_value.leading_zeros();
    let short_bit_count = full_bit_count - 1;
    let unused_code_count = (1_u32 << full_bit_count) - 1 - largest_value;
    let is_short = value < unused_code_count;
    let is_in_high_half = value >= 1_u32 << short_bit_count;
    let written = value + u32::from(is_in_high_half) * unused_code_count;
    writer.append_bits(u64::from(written), full_bit_count - u32::from(is_short));
    writer.flush();
}

/// After a zero probability, the run of zeros that follows it; returns the run length.
fn write_zero_repeats(writer: &mut SliceBitWriter<'_>, following: &[i16]) -> usize {
    let run_length = following
        .iter()
        .take_while(|probability| **probability == 0)
        .count();
    let mut left = run_length;
    loop {
        let flag = left.min(3);
        writer.append_bits(flag as u64, ZERO_REPEAT_FLAG_BITS);
        writer.flush();
        left -= flag;
        if flag as u64 != ZERO_REPEAT_CONTINUES {
            return run_length;
        }
    }
}

/// The largest accuracy log an encoding table holds: the sequence alphabets' 9 (RFC
/// 8878, 3.1.1.3.2.2; the Huffman weights stop at 6).
const LARGEST_ACCURACY_LOG: u8 = 9;
/// States of the largest table.
const LARGEST_TABLE_STATES: usize = 1 << LARGEST_ACCURACY_LOG;
/// Symbols of the largest alphabet an encoding table holds: match length codes 0 to 52.
const LARGEST_SYMBOL_COUNT: usize = 53;
/// Slots of a table's transforms: the largest alphabet rounded up to a power of two, so that a
/// symbol masked to it is always a slot and the bitstream's loop reads a transform with no
/// bounds test. Slots 53 to 63 hold no symbol.
const TRANSFORM_SLOTS: usize = 64;
/// A transition's bit count sits above this bit of `state + bit_count_delta`.
const BIT_COUNT_SHIFT: u32 = 16;

/// An encoder state: the decoder's state plus the table size, so that a transition is one
/// addition and two shifts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FseState(u32);

/// What one symbol's transitions need, computed once per table: the "delta" form of FSE
/// encoding that Yann Collet describes for his FSE library ("FSE: Defining optimal subranges"
/// and "Finite State Entropy - A new breed of entropy coder", fastcompression.blogspot.com,
/// 2013-2014). A symbol of `p` states writes `largest - 1` bits from the states below `p <<
/// largest` and `largest` bits from the others, where `largest = accuracy_log - floor(log2(p -
/// 1))` (`accuracy_log` for `p = 1`); one addition carries that comparison into the bit count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SymbolTransform {
    /// `(state + bit_count_delta) >> 16` is the bit count of a transition.
    bit_count_delta: u32,
    /// Added (wrapping) to `state >> bit_count`: the index of the next state.
    next_state_delta: u16,
    /// The symbol's states: 0 when absent, 1 for "less than 1".
    state_count: u16,
}

impl Default for SymbolTransform {
    fn default() -> SymbolTransform {
        SymbolTransform::ABSENT
    }
}

impl SymbolTransform {
    /// The transform of a symbol without states: its transition writes no bit and stays
    /// at the first state.
    const ABSENT: SymbolTransform = SymbolTransform {
        state_count: 0,
        bit_count_delta: 0,
        next_state_delta: 0,
    };

    /// The transform of a symbol of `state_count` states whose next states start at
    /// `first_state_index`.
    const fn new(state_count: u16, accuracy_log: u8, first_state_index: u16) -> SymbolTransform {
        if state_count == 0 {
            return SymbolTransform::ABSENT;
        }
        let accuracy_log = accuracy_log as u32;
        let largest_bits = match state_count {
            1 => accuracy_log,
            _ => accuracy_log - (state_count - 1).ilog2(),
        };
        let smallest_state = (state_count as u32) << largest_bits;
        SymbolTransform {
            bit_count_delta: (largest_bits << BIT_COUNT_SHIFT) - smallest_state,
            next_state_delta: first_state_index.wrapping_sub(state_count),
            state_count,
        }
    }

    /// Where the symbol's next states start.
    fn first_state_index(self) -> usize {
        usize::from(self.next_state_delta.wrapping_add(self.state_count))
    }
}

/// The cost of a symbol of `state_count` states in a table of `2^accuracy_log`, in 1/256 bit:
/// `cost_of_frequency(states, table size)`, the same value, from a table that the compiler has worked
/// out for every accuracy up to 9 and every count up to the table's size (a logarithm per
/// symbol and per table priced, three to four tables a symbol type and a block, showed in the
/// entropy stage's profile).
#[cfg(test)]
pub(crate) fn state_cost(accuracy_log: u8, state_count: u32) -> u32 {
    let costs = &STATE_COSTS;
    let by_count = costs.get(usize::from(accuracy_log));
    let state_index = usize::try_from(state_count).unwrap_or(usize::MAX);
    match by_count.and_then(|row| row.get(state_index)) {
        Some(cost) => *cost,
        None => cost_of_frequency(
            f64::from(state_count),
            f64::from(1_u32 << accuracy_log.min(31)),
        ),
    }
}

/// What `counts[symbol]` times each symbol cost in a table that gives each the states of
/// `state_counts`, in 1/256 bit; none when a symbol present has no state. Every symbol is priced:
/// those present are no pattern the processor can guess, and an absent one costs 0.
pub(crate) fn cost_of_states(
    accuracy_log: u8,
    state_counts: impl ExactSizeIterator<Item = u16>,
    counts: &[u32],
) -> Option<u64> {
    let costs = STATE_COSTS.get(usize::from(accuracy_log))?;
    let is_past_the_table =
        |(symbol, count): (usize, &u32)| symbol >= state_counts.len() && *count > 0;
    let mut has_missing_symbol = counts.iter().enumerate().any(is_past_the_table);
    let mut cost = 0_u64;
    for (state_count, count) in state_counts.zip(counts) {
        has_missing_symbol |= state_count == 0 && *count > 0;
        let symbol_cost = costs.get(usize::from(state_count)).copied().unwrap_or(0);
        cost += u64::from(*count) * u64::from(symbol_cost);
    }
    (!has_missing_symbol).then_some(cost)
}

/// The costs of [`cost_of_states`].
static STATE_COSTS: StateCosts = state_costs();

/// Costs by accuracy log, then by state count.
type StateCosts = [[u32; LARGEST_TABLE_STATES + 1]; LARGEST_ACCURACY_LOG as usize + 1];

/// Every cost, worked out by the compiler.
#[expect(
    clippy::cast_precision_loss,
    clippy::indexing_slicing,
    clippy::large_stack_arrays,
    reason = "a state count is exact in a f64, the compiler refuses an index past the table, and the array is its own"
)]
const fn state_costs() -> StateCosts {
    let mut costs = [[0; LARGEST_TABLE_STATES + 1]; LARGEST_ACCURACY_LOG as usize + 1];
    let mut accuracy_log = 0;
    while accuracy_log < costs.len() {
        let table_size = 1_usize << accuracy_log;
        // A symbol that has every state, or none, costs nothing: the zeros already there.
        let mut state_count = 1;
        while state_count < table_size {
            costs[accuracy_log][state_count] =
                cost_of_frequency(state_count as f64, table_size as f64);
            state_count += 1;
        }
        accuracy_log += 1;
    }
    costs
}

/// One transition of the encoder: the bits it writes (the low `bit_count` bits of the
/// state it starts from) and the state it reaches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Transition {
    bit_count: u32,
    next: FseState,
}

/// The symbol of each state of a predefined table (RFC 8878, 4.1.1): those of a probability "less than
/// 1" at the last states, one each, then the others spread by a fixed step over the states left.
#[expect(
    clippy::cast_possible_truncation,
    clippy::indexing_slicing,
    reason = "a symbol is below 53, and the compiler refuses an index past the table"
)]
const fn predefined_spread(
    state_count: usize,
    probabilities: &[i16],
) -> [u8; LARGEST_TABLE_STATES] {
    let mut symbols = [0_u8; LARGEST_TABLE_STATES];
    let mut spread_states = state_count;
    let mut symbol = 0;
    while symbol < probabilities.len() {
        if probabilities[symbol] < 0 {
            spread_states -= 1;
            symbols[spread_states] = symbol as u8;
        }
        symbol += 1;
    }
    let step = (state_count >> 1) + (state_count >> 3) + 3;
    let mut state = 0;
    symbol = 0;
    while symbol < probabilities.len() {
        let mut left = probabilities[symbol];
        while left > 0 {
            symbols[state] = symbol as u8;
            state = (state + step) % state_count;
            while state >= spread_states {
                state = (state + step) % state_count;
            }
            left -= 1;
        }
        symbol += 1;
    }
    symbols
}

/// The states of a table of at most 64, as the bits of a word: at each place of the spread, those that the
/// places before it took. What two places differ by is the states of the symbol between them, in
/// increasing order as an encoding table wants them, and no count waits in memory for the one before.
struct StatesBefore([u64; MOST_STATES_IN_A_WORD + 1]);

const MOST_STATES_IN_A_WORD: usize = 64;
/// From the smallest accuracy up.
static STATES_BEFORE: [StatesBefore; 2] = [
    StatesBefore::in_a_table(SMALLEST_ACCURACY_LOG),
    StatesBefore::in_a_table(SMALLEST_ACCURACY_LOG + 1),
];

impl StatesBefore {
    #[expect(
        clippy::indexing_slicing,
        reason = "the compiler refuses an index past the table"
    )]
    const fn in_a_table(accuracy_log: u8) -> StatesBefore {
        let state_count = 1_usize << accuracy_log;
        // The step of RFC 8878, 4.1.1.
        let step = (state_count >> 1) + (state_count >> 3) + 3;
        let mut states_before = [0; MOST_STATES_IN_A_WORD + 1];
        let mut place = 0;
        while place < state_count {
            let state = (place * step) % state_count;
            states_before[place + 1] = states_before[place] | (1 << state);
            place += 1;
        }
        StatesBefore(states_before)
    }

    /// Those of a table of this accuracy, if it is small enough.
    fn for_accuracy(accuracy_log: u8) -> Option<&'static StatesBefore> {
        let index = accuracy_log.checked_sub(SMALLEST_ACCURACY_LOG)?;
        STATES_BEFORE.get(usize::from(index))
    }

    /// The states of each symbol, after those of the symbols before it, counted from `first_state`.
    fn group_by_symbol(
        &self,
        probabilities: &[i16],
        first_state: u16,
        next_states: &mut [u16; LARGEST_TABLE_STATES],
    ) {
        /// Written at once: most symbols have no more states, and those past a symbol's are written over
        /// by the next symbol.
        const AT_ONCE: usize = 4;
        let StatesBefore(states_before) = self;
        let mut group_start = 0;
        let mut before_group = 0;
        for probability in probabilities {
            let group_end = group_start + usize::from(probability.unsigned_abs());
            let Some(before_end) = states_before.get(group_end) else {
                return;
            };
            let mut states = before_end ^ before_group;
            let mut written_end = group_start;
            // Once for an absent symbol too, which the processor cannot guess.
            loop {
                let places = next_states.get_mut(written_end..);
                let Some(places) = places.and_then(<[u16]>::first_chunk_mut::<AT_ONCE>) else {
                    return;
                };
                for place in places {
                    *place = first_state + low_16_bits(states.trailing_zeros() as usize);
                    states &= states.wrapping_sub(1);
                }
                written_end += AT_ONCE;
                if written_end >= group_end {
                    break;
                }
            }
            group_start = group_end;
            before_group = *before_end;
        }
    }
}

/// The encoding table of a distribution, in fixed arrays: building one allocates nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FseEncodeTable {
    accuracy_log: u8,
    /// Each symbol's encoder states, grouped by symbol, in increasing order.
    next_states: [u16; LARGEST_TABLE_STATES],
    transforms: [SymbolTransform; TRANSFORM_SLOTS],
}

/// The low sixteen bits of a state's index, which hold it.
#[inline]
fn low_16_bits(state: usize) -> u16 {
    let [low, high, ..] = state.to_le_bytes();
    u16::from_le_bytes([low, high])
}

impl FseEncodeTable {
    /// The table of a section's single symbol (`RLE_Mode`, RFC 8878, 3.1.1.3.2.1.1): no state,
    /// every transition and the final state write no bit, so that the bitstream's loop treats
    /// the three symbol types alike, with no test of a missing table per sequence.
    pub(crate) const SINGLE_SYMBOL: FseEncodeTable = FseEncodeTable {
        accuracy_log: 0,
        next_states: [0; LARGEST_TABLE_STATES],
        transforms: [SymbolTransform::ABSENT; TRANSFORM_SLOTS],
    };

    /// The table of `distribution`. A distribution past the table's capacity (accuracy
    /// above 9 or more than 53 symbols, which no alphabet of the format has) gives a
    /// table without any symbol, which the table choice never uses.
    pub(crate) fn from_distribution(distribution: &NormalizedDistribution) -> FseEncodeTable {
        let mut table = FseEncodeTable::SINGLE_SYMBOL;
        table.fill(distribution);
        table
    }

    /// [`FseEncodeTable::from_distribution`] worked out by the compiler, for the distributions that the
    /// format defines: the tests hold the two to the same table.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::indexing_slicing,
        reason = "states and symbols are below 512, and the compiler refuses an index past a table"
    )]
    pub(crate) const fn of_predefined(accuracy_log: u8, probabilities: &[i16]) -> FseEncodeTable {
        let mut table = FseEncodeTable::SINGLE_SYMBOL;
        table.accuracy_log = accuracy_log;
        let mut next_slots = [0_usize; TRANSFORM_SLOTS];
        let mut group_start = 0_u16;
        let mut symbol = 0;
        while symbol < probabilities.len() {
            let state_count = probabilities[symbol].unsigned_abs();
            table.transforms[symbol] = SymbolTransform::new(state_count, accuracy_log, group_start);
            next_slots[symbol] = group_start as usize;
            group_start += state_count;
            symbol += 1;
        }
        let state_count = 1_usize << accuracy_log;
        let symbols = predefined_spread(state_count, probabilities);
        let mut state = 0;
        while state < state_count {
            let decoded = symbols[state] as usize;
            table.next_states[next_slots[decoded]] = (state_count + state) as u16;
            next_slots[decoded] += 1;
            state += 1;
        }
        table
    }

    /// Makes this table that of `distribution` ([`FseEncodeTable::from_distribution`]).
    pub(crate) fn set_distribution(&mut self, distribution: &NormalizedDistribution) {
        self.transforms = [SymbolTransform::ABSENT; TRANSFORM_SLOTS];
        self.fill(distribution);
    }

    /// Fills a table that has no symbol yet.
    fn fill(&mut self, distribution: &NormalizedDistribution) {
        let accuracy_log = distribution.accuracy_log();
        self.accuracy_log = accuracy_log;
        let probabilities = distribution.probabilities();
        if accuracy_log > LARGEST_ACCURACY_LOG || probabilities.len() > LARGEST_SYMBOL_COUNT {
            return;
        }
        // Where the next state of each symbol goes, among those of its group.
        let mut next_slots = [0_u16; TRANSFORM_SLOTS];
        let mut group_start = 0_u16;
        let described = self.transforms.iter_mut().zip(&mut next_slots);
        for ((transform, next_slot), probability) in described.zip(probabilities) {
            let state_count = probability.unsigned_abs();
            *transform = SymbolTransform::new(state_count, accuracy_log, group_start);
            *next_slot = group_start;
            group_start += state_count;
        }
        let first_state = 1_u16 << accuracy_log;
        let next_states = &mut self.next_states;
        if let Some(states_before) = StatesBefore::for_accuracy(accuracy_log)
            && !probabilities.contains(&LESS_THAN_ONE_PROBABILITY)
        {
            states_before.group_by_symbol(probabilities, first_state, next_states);
            return;
        }
        // A symbol and a slot are masked to their arrays, which they never leave: no bounds test.
        visit_spread(distribution, |state, symbol| {
            let Some(next_slot) = next_slots.get_mut(usize::from(symbol) & (TRANSFORM_SLOTS - 1))
            else {
                return;
            };
            let slot = usize::from(*next_slot) & (LARGEST_TABLE_STATES - 1);
            if let Some(next_state) = next_states.get_mut(slot) {
                *next_state = first_state + low_16_bits(state);
            }
            *next_slot += 1;
        });
    }

    fn transform(&self, symbol: u8) -> SymbolTransform {
        self.transforms
            .get(usize::from(symbol))
            .copied()
            .unwrap_or_default()
    }

    /// How many states each symbol has: its share of what the table codes best.
    pub(crate) fn state_counts(&self) -> impl Iterator<Item = u16> {
        self.transforms
            .iter()
            .map(|transform| transform.state_count)
    }

    /// Whether the table can encode `symbol` (it has at least one state).
    #[inline]
    pub(crate) fn has_symbol(&self, symbol: u8) -> bool {
        self.transform(symbol).state_count > 0
    }

    /// The first state of `symbol`: the encoder's state after the last symbol of a
    /// stream, which the decoder reads directly. Its transition reads the most bits, at
    /// least one, which the Huffman weights stream needs to end (RFC 8878, 4.2.1.2).
    pub(crate) fn initial_state(&self, symbol: u8) -> FseState {
        let first_state_index = self.transform(symbol).first_state_index();
        let state = self
            .next_states
            .get(first_state_index)
            .copied()
            .unwrap_or(0);
        FseState(u32::from(state))
    }

    /// The transition that encodes `symbol` from `state` (the decoder's next state). An
    /// absent symbol, which the table choice never sends, gives a meaningless state and
    /// never a panic.
    ///
    /// Both reads are masked to their arrays: a symbol is masked to the transform slots, the
    /// next state's index to the largest table, which a present symbol's index never leaves;
    /// the compiler then drops both bounds tests.
    #[inline]
    fn transition(&self, state: FseState, symbol: u8) -> Transition {
        let slot = usize::from(symbol) & (TRANSFORM_SLOTS - 1);
        let transform = self.transforms.get(slot).copied().unwrap_or_default();
        let FseState(value) = state;
        let bit_count = value.wrapping_add(transform.bit_count_delta) >> BIT_COUNT_SHIFT;
        // At most the accuracy (9): a plain shift.
        let shifted = value.wrapping_shr(bit_count);
        let next_index = shifted.wrapping_add(u32::from(transform.next_state_delta));
        let next_index = usize::try_from(next_index).unwrap_or(0) & (LARGEST_TABLE_STATES - 1);
        let next = self.next_states.get(next_index).copied().unwrap_or(0);
        Transition {
            bit_count,
            next: FseState(u32::from(next)),
        }
    }

    /// What encoding `symbol` from `state` writes, at most `accuracy_log` bits, and the symbol's
    /// state.
    #[inline]
    pub(crate) fn step(&self, state: FseState, symbol: u8) -> (BitRun, FseState) {
        let Transition { bit_count, next } = self.transition(state, symbol);
        let FseState(value) = state;
        // The transition has just cut the state there: what is above is at hand.
        let above = value.wrapping_shr(bit_count).wrapping_shl(bit_count);
        let bits = u64::from(value.wrapping_sub(above));
        (BitRun { bits, bit_count }, next)
    }

    /// Encodes `symbol` from `state`: appends the bits of the transition, at most
    /// `accuracy_log`, without flushing (the caller flushes, see
    /// `BitWriter::append_bits`), and returns the symbol's state.
    #[inline]
    pub(crate) fn encode(
        &self,
        writer: &mut impl BitSink,
        state: FseState,
        symbol: u8,
    ) -> FseState {
        let Transition { bit_count, next } = self.transition(state, symbol);
        let FseState(value) = state;
        writer.append_bits(u64::from(value), bit_count);
        next
    }

    /// The table's accuracy: the most bits a transition writes.
    pub(crate) fn accuracy_log(&self) -> u32 {
        u32::from(self.accuracy_log)
    }

    /// The cost of `counts[symbol]` times each symbol, in 1/256 bit; none when the table cannot
    /// encode one of them.
    pub(crate) fn cost_of_counts(&self, counts: &[u32]) -> Option<u64> {
        let state_counts = self
            .transforms
            .iter()
            .map(|transform| transform.state_count);
        cost_of_states(self.accuracy_log, state_counts, counts)
    }

    /// The cost of `symbol` in 1/256 bit: `accuracy_log - log2(probability)`.
    #[cfg(test)]
    pub(crate) fn symbol_cost(&self, symbol: u8) -> u32 {
        let state_count = self.transform(symbol).state_count;
        if state_count == 0 {
            return u32::MAX;
        }
        state_cost(self.accuracy_log, u32::from(state_count))
    }

    /// The final state, written last so that the decoder reads it first: the low
    /// `accuracy_log` bits of an encoder state are the decoder's state.
    pub(crate) fn write_final_state(&self, writer: &mut impl BitSink, state: FseState) {
        let FseState(value) = state;
        writer.append_bits(u64::from(value), u32::from(self.accuracy_log));
        writer.flush();
    }
}

/// The normalization's rebalance with kept scores.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod normalization_tests {
    use super::{
        LARGEST_ACCURACY_LOG, LARGEST_MULTIPLIED_TOTAL, SMALLEST_ACCURACY_LOG, normalize_counts,
        normalize_counts_into, rebalance, scale_probabilities, write_distribution,
    };
    use crate::fse::{FseAlphabet, NormalizedDistribution, read_distribution};

    /// Count vectors of every shape the encoder meets: skewed, flat, sparse, with rare
    /// symbols that rounding lifts to one state (a linear congruential generator, fixed
    /// seed).
    fn count_vectors() -> Vec<Vec<u32>> {
        let mut state: u64 = 0x2545_F491_4F6C_DD1D;
        let mut vectors = Vec::new();
        for vector_index in 0..300_u64 {
            let symbol_count = 2 + usize::try_from(vector_index % 52).unwrap();
            let mut counts = Vec::with_capacity(symbol_count);
            for _ in 0..symbol_count {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let draw = u32::try_from(state >> 54).unwrap();
                let count = match draw % 4 {
                    0 => 0,
                    1 => draw % 3,
                    2 => draw,
                    _ => draw * 40,
                };
                counts.push(count);
            }
            counts[0] += 1;
            counts[symbol_count - 1] += 1;
            vectors.push(counts);
        }
        vectors
    }

    /// The rebalance as first written, with the removal fixed: every score computed
    /// again at every step.
    fn rebalance_by_full_rescan(probabilities: &mut [i16], counts: &[u32], difference: i64) {
        let is_adding = difference > 0;
        for _ in 0..difference.unsigned_abs() {
            let mut best: Option<(usize, f64)> = None;
            for (index, (probability, count)) in probabilities.iter().zip(counts).enumerate() {
                let current = f64::from(*probability);
                let (can_change, changed) = if is_adding {
                    (*probability >= 1, current + 1.0)
                } else {
                    (*probability >= 2, current - 1.0)
                };
                if !can_change {
                    continue;
                }
                let score = f64::from(*count) * (changed / current).log2();
                if best.is_none_or(|(_, best_score)| score > best_score) {
                    best = Some((index, score));
                }
            }
            let Some((index, _)) = best else {
                return;
            };
            probabilities[index] += if is_adding { 1 } else { -1 };
        }
    }

    #[test]
    fn passing_every_distribution_fills_its_table_and_keeps_every_present_symbol() {
        for counts in count_vectors() {
            let distribution = normalize_counts(&counts, 9);
            let probabilities = distribution.probabilities();
            let total: i64 = probabilities.iter().map(|value| i64::from(*value)).sum();
            assert_eq!(total, 1 << distribution.accuracy_log(), "{counts:?}");
            for (index, count) in counts.iter().enumerate() {
                let probability = probabilities.get(index).copied().unwrap_or(0);
                assert_eq!(*count > 0, probability > 0, "{counts:?} symbol {index}");
            }
        }
    }

    /// The shares found by a multiplication are those of the division, up to the largest total it
    /// serves, and past it.
    #[test]
    fn neutral_the_shares_are_those_of_a_division() {
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let totals = [1, 2, 3, 1_000, 131_072, LARGEST_MULTIPLIED_TOTAL];
        for total in totals
            .into_iter()
            .chain([LARGEST_MULTIPLIED_TOTAL + 1, 1 << 31])
        {
            for accuracy_log in SMALLEST_ACCURACY_LOG..=LARGEST_ACCURACY_LOG {
                let table_size = 1_u64 << accuracy_log;
                let mut counts = vec![0, 1, u32::try_from(total).unwrap()];
                for _ in 0..50 {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1);
                    counts.push(u32::try_from((state >> 32) % (total + 1)).unwrap());
                }
                let mut shares = vec![0; counts.len()];
                scale_probabilities(&counts, total, 1 << accuracy_log, &mut shares);
                for (count, share) in counts.iter().zip(shares) {
                    let plain = (u64::from(*count) * table_size + total / 2) / total;
                    let expected = if *count == 0 { 0 } else { plain.max(1) };
                    assert_eq!(
                        u64::try_from(share).unwrap(),
                        expected,
                        "{count} of {total}"
                    );
                }
            }
        }
    }

    /// A distribution kept from another alphabet holds nothing of it.
    #[test]
    fn neutral_a_kept_distribution_is_a_new_one() {
        let mut kept = NormalizedDistribution::empty();
        for counts in count_vectors() {
            normalize_counts_into(&counts, 9, &mut kept);
            assert_eq!(kept, normalize_counts(&counts, 9));
        }
    }

    /// Removing one state from 30 (count 300) costs 300 * log2(30/29), about 14.7 bits;
    /// from 2 (count 20), 20 * log2(2/1) = 20 bits: the first loses fewer.
    #[test]
    fn breaking_a_state_is_taken_from_the_symbol_that_loses_the_fewest_bits() {
        let mut probabilities = [30, 2, 1];
        rebalance(&mut probabilities, &[300, 20, 1], -1);
        assert_eq!(probabilities, [29, 2, 1]);
    }

    #[test]
    fn breaking_symbols_down_to_one_state_are_never_emptied() {
        let mut probabilities = [1, 1, 1];
        rebalance(&mut probabilities, &[5, 5, 5], -2);
        assert_eq!(probabilities, [1, 1, 1]);
    }

    /// Counts already proportional to a table of 32 states: rounding fills it exactly.
    #[test]
    fn neutral_a_rounding_that_fills_the_table_is_left_as_it_is() {
        let distribution = normalize_counts(&[16, 8, 4, 4], 9);
        assert_eq!(distribution.accuracy_log(), 5);
        assert_eq!(distribution.probabilities(), [16, 8, 4, 4]);
    }

    #[test]
    fn inverse_every_written_distribution_reads_back_the_same() {
        for counts in count_vectors() {
            let distribution = normalize_counts(&counts, 9);
            let description = write_distribution(&distribution);
            let (read, used_bytes) =
                read_distribution(&description, FseAlphabet::MatchLengths).unwrap();
            assert_eq!(read, distribution, "{counts:?}");
            assert_eq!(used_bytes, description.len(), "{counts:?}");
        }
    }

    #[test]
    fn derived_kept_scores_give_the_distribution_of_a_full_rescan() {
        for counts in count_vectors() {
            for difference in [-7_i64, -3, -1, 1, 2, 5, 11] {
                let start: Vec<i16> = counts
                    .iter()
                    .map(|count| i16::try_from(*count % 23).unwrap())
                    .collect();
                let mut kept = start.clone();
                let mut rescanned = start;
                rebalance(&mut kept, &counts, difference);
                rebalance_by_full_rescan(&mut rescanned, &counts, difference);
                assert_eq!(kept, rescanned, "{counts:?} by {difference}");
            }
        }
    }
}

/// The encoding table's per-symbol transforms against the transition rule computed state by
/// state, and against the decoder's table.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod transform_tests {
    use super::{
        FseEncodeTable, FseState, LARGEST_ACCURACY_LOG, LARGEST_SYMBOL_COUNT, normalize_counts,
    };
    use crate::fse::{
        FseAlphabet, FseDecodeTable, NormalizedDistribution, predefined_distribution,
    };

    /// Distributions of every shape: the predefined ones (with "less than 1" symbols),
    /// and normalized counts from skewed to flat at accuracies 5 to 9.
    fn distributions() -> Vec<NormalizedDistribution> {
        let mut all: Vec<NormalizedDistribution> = [
            FseAlphabet::LiteralsLengths,
            FseAlphabet::Offsets,
            FseAlphabet::MatchLengths,
        ]
        .into_iter()
        .map(predefined_distribution)
        .collect();
        for symbol_count in [2_u32, 3, 12, 36, 53] {
            for skew in [1_u32, 3, 40] {
                let counts: Vec<u32> = (0..symbol_count)
                    .map(|symbol| 1 + (symbol * skew * 7919) % (50 * skew))
                    .collect();
                for accuracy_log in 5..=9 {
                    all.push(normalize_counts(&counts, accuracy_log));
                }
                // 53 symbols do not fit 32 states: such a table is never asked for.
                all.retain(fills_its_table);
            }
        }
        all
    }

    fn fills_its_table(distribution: &NormalizedDistribution) -> bool {
        let total: i64 = distribution
            .probabilities()
            .iter()
            .map(|probability| i64::from(probability.unsigned_abs()))
            .sum();
        total == 1 << distribution.accuracy_log()
    }

    /// Every encoder state of a table and every present symbol.
    fn states_and_symbols(distribution: &NormalizedDistribution) -> Vec<(u32, u8)> {
        let table_size = 1_u32 << distribution.accuracy_log();
        let mut pairs = Vec::new();
        for (symbol, probability) in distribution.probabilities().iter().enumerate() {
            if *probability == 0 {
                continue;
            }
            for value in table_size..2 * table_size {
                pairs.push((value, u8::try_from(symbol).unwrap()));
            }
        }
        pairs
    }

    /// The bit count of a transition as the specification's construction states it:
    /// `accuracy_log - floor(log2 p)` bits, one fewer below `p` after the shift.
    fn bit_count_by_rule(value: u32, state_count: u32, accuracy_log: u8) -> u32 {
        let mut bit_count = u32::from(accuracy_log) - state_count.ilog2();
        if (value >> bit_count) < state_count {
            bit_count -= 1;
        }
        bit_count
    }

    #[test]
    fn passing_every_transition_writes_the_bit_count_of_the_rule() {
        for distribution in distributions() {
            let table = FseEncodeTable::from_distribution(&distribution);
            for (value, symbol) in states_and_symbols(&distribution) {
                let state_count =
                    u32::from(distribution.probabilities()[usize::from(symbol)].unsigned_abs());
                let transition = table.transition(FseState(value), symbol);
                let expected = bit_count_by_rule(value, state_count, distribution.accuracy_log());
                assert_eq!(
                    transition.bit_count, expected,
                    "state {value} symbol {symbol}"
                );
            }
        }
    }

    #[test]
    fn breaking_an_absent_symbol_or_a_table_past_capacity_has_no_state_and_no_price() {
        let distribution = normalize_counts(&[10, 0, 30], 6);
        let table = FseEncodeTable::from_distribution(&distribution);
        assert!(!table.has_symbol(1));
        assert_eq!(table.symbol_cost(1), u32::MAX);
        let too_precise =
            NormalizedDistribution::from_probabilities(LARGEST_ACCURACY_LOG + 1, &[512, 512]);
        let empty = FseEncodeTable::from_distribution(&too_precise);
        assert!(!empty.has_symbol(0));
        assert!(!empty.has_symbol(1));
    }

    #[test]
    fn neutral_a_power_of_two_probability_writes_the_same_bit_count_from_every_state() {
        let distribution = NormalizedDistribution::from_probabilities(6, &[32, 16, 8, 4, 2, 1, 1]);
        let table = FseEncodeTable::from_distribution(&distribution);
        for (symbol, state_count) in [(0_u8, 32_u32), (1, 16), (2, 8), (3, 4), (4, 2), (5, 1)] {
            let expected = 6 - state_count.ilog2();
            for value in 64..128 {
                assert_eq!(
                    table.transition(FseState(value), symbol).bit_count,
                    expected
                );
            }
        }
    }

    /// The decoder, at the state the transition reaches, reads the symbol and comes back
    /// to the encoder's state with the bits written: `baseline + bits = state`.
    #[test]
    fn inverse_the_decoders_table_undoes_every_transition() {
        for distribution in distributions() {
            let table_size = 1_u32 << distribution.accuracy_log();
            let encoder = FseEncodeTable::from_distribution(&distribution);
            let decoder = FseDecodeTable::from_distribution(&distribution);
            for (value, symbol) in states_and_symbols(&distribution) {
                let transition = encoder.transition(FseState(value), symbol);
                let FseState(next) = transition.next;
                let entry = decoder.entries()[usize::try_from(next - table_size).unwrap()];
                assert_eq!(entry.symbol, symbol);
                assert_eq!(u32::from(entry.bit_count), transition.bit_count);
                let written_bits = value & ((1 << transition.bit_count) - 1);
                assert_eq!(u32::from(entry.baseline) + written_bits, value - table_size);
            }
        }
    }

    #[test]
    fn derived_the_fixed_arrays_hold_every_alphabet_the_encoder_tables() {
        for alphabet in [
            FseAlphabet::LiteralsLengths,
            FseAlphabet::Offsets,
            FseAlphabet::MatchLengths,
            FseAlphabet::HuffmanWeights,
        ] {
            assert!(alphabet.largest_accuracy_log() <= LARGEST_ACCURACY_LOG);
            assert!(usize::from(alphabet.largest_symbol()) < LARGEST_SYMBOL_COUNT);
        }
    }
}

/// The cost table and the narrower rebalance.
#[cfg(test)]
mod state_cost_tests {
    use super::{
        FseEncodeTable, LARGEST_ACCURACY_LOG, LARGEST_TABLE_STATES, TRANSFORM_SLOTS,
        normalize_counts, state_cost,
    };
    use crate::cost::{COST_UNITS_PER_BIT, cost_of_frequency};
    use crate::fse::NormalizedDistribution;

    #[test]
    fn passing_every_tabled_cost_is_the_computed_cost() {
        for accuracy_log in 0..=LARGEST_ACCURACY_LOG {
            let table_size = f64::from(1_u32 << accuracy_log);
            for state_count in 0..=u32::try_from(LARGEST_TABLE_STATES).unwrap_or(0) {
                assert_eq!(
                    state_cost(accuracy_log, state_count),
                    cost_of_frequency(f64::from(state_count), table_size),
                    "accuracy {accuracy_log}, {state_count} states"
                );
            }
        }
    }

    /// Every symbol priced side by side costs what each does alone, and one that has no state, inside
    /// the table or past it, has no price.
    #[test]
    fn breaking_a_symbol_without_a_state_has_no_price() {
        let distribution = NormalizedDistribution::from_probabilities(5, &[16, 0, -1, 15]);
        let table = FseEncodeTable::from_distribution(&distribution);
        let counts = [7, 0, 2, 5];
        let one_by_one = [(0_u8, 7), (2, 2), (3, 5)]
            .iter()
            .map(|(symbol, count)| count * u64::from(table.symbol_cost(*symbol)));
        assert_eq!(table.cost_of_counts(&counts), Some(one_by_one.sum()));
        assert_eq!(table.cost_of_counts(&[7, 1, 2, 5]), None);
        let mut past_the_table = [0; TRANSFORM_SLOTS + 1];
        assert_eq!(table.cost_of_counts(&past_the_table), Some(0));
        past_the_table[TRANSFORM_SLOTS] = 1;
        assert_eq!(table.cost_of_counts(&past_the_table), None);
    }

    #[test]
    fn breaking_a_cost_past_the_table_is_computed_without_panic() {
        assert_eq!(
            state_cost(12, 5_000),
            cost_of_frequency(5_000.0, f64::from(1_u32 << 12))
        );
        assert_eq!(
            state_cost(40, 3),
            cost_of_frequency(3.0, f64::from(1_u32 << 31))
        );
    }

    /// Absent symbols after the last present one change nothing: the scan covers the
    /// distribution's symbols only.
    #[test]
    fn neutral_trailing_absent_symbols_change_no_distribution() {
        let counts = [90_u32, 3, 0, 41, 7, 1, 1, 260];
        let mut longer = counts.to_vec();
        longer.extend([0; 40]);
        assert_eq!(normalize_counts(&counts, 9), normalize_counts(&longer, 9));
    }

    /// A symbol of `2^k` states in a table of `2^a` costs exactly `a - k` bits.
    #[test]
    fn inverse_a_power_of_two_share_costs_its_exact_bits() {
        for accuracy_log in 1..=LARGEST_ACCURACY_LOG {
            for share_log in 0..=accuracy_log {
                let expected =
                    (u32::from(accuracy_log) - u32::from(share_log)) * COST_UNITS_PER_BIT;
                assert_eq!(state_cost(accuracy_log, 1 << share_log), expected);
            }
        }
    }

    #[test]
    fn derived_a_symbol_with_more_states_never_costs_more() {
        for accuracy_log in 5..=LARGEST_ACCURACY_LOG {
            let table_size = 1_u32 << accuracy_log;
            for state_count in 1..table_size {
                assert!(
                    state_cost(accuracy_log, state_count + 1)
                        <= state_cost(accuracy_log, state_count)
                );
            }
        }
    }
}

/// The table of a single-symbol section and the masked slots of the transitions.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod masked_slot_tests {
    use super::{FseEncodeTable, FseState, LARGEST_SYMBOL_COUNT, TRANSFORM_SLOTS};
    use crate::bit_writer::BitWriter;
    use crate::fse::{FseAlphabet, predefined_distribution};

    fn match_lengths_table() -> FseEncodeTable {
        FseEncodeTable::from_distribution(&predefined_distribution(FseAlphabet::MatchLengths))
    }

    #[test]
    fn passing_the_single_symbol_table_starts_every_symbol_at_state_zero() {
        for symbol in 0..=u8::MAX {
            assert_eq!(
                FseEncodeTable::SINGLE_SYMBOL.initial_state(symbol),
                FseState(0)
            );
        }
    }

    /// A symbol past the slots is masked onto one: its transition is meaningless, as an
    /// absent symbol's always was, but it never panics nor writes more bits than the
    /// table's accuracy.
    #[test]
    fn breaking_a_symbol_past_the_slots_never_writes_more_than_the_accuracy() {
        let table = match_lengths_table();
        let accuracy_log =
            u32::from(predefined_distribution(FseAlphabet::MatchLengths).accuracy_log());
        let state = table.initial_state(0);
        for symbol in 0..=u8::MAX {
            let transition = table.transition(state, symbol);
            assert!(transition.bit_count <= accuracy_log, "symbol {symbol}");
        }
    }

    #[test]
    fn neutral_the_slots_past_the_largest_alphabet_hold_no_symbol() {
        let table = match_lengths_table();
        let first_empty_slot = u8::try_from(LARGEST_SYMBOL_COUNT).unwrap();
        for symbol in first_empty_slot..=u8::MAX {
            assert!(!table.has_symbol(symbol), "symbol {symbol}");
        }
    }

    /// Transitions and the final state of the single-symbol table write nothing: the
    /// stream is the end mark alone, as when no state was walked.
    #[test]
    fn inverse_the_single_symbol_table_leaves_the_stream_as_if_unwalked() {
        let table = &FseEncodeTable::SINGLE_SYMBOL;
        let mut walked = BitWriter::with_capacity(16);
        let mut state = table.initial_state(7);
        for _ in 0..100 {
            state = table.encode(&mut walked, state, 7);
            walked.flush();
        }
        table.write_final_state(&mut walked, state);
        let unwalked = BitWriter::with_capacity(16);
        assert_eq!(
            walked.finish_with_end_mark(),
            unwalked.finish_with_end_mark()
        );
    }

    #[test]
    fn derived_the_slots_are_a_power_of_two_covering_every_alphabet() {
        const { assert!(TRANSFORM_SLOTS.is_power_of_two()) };
        const { assert!(TRANSFORM_SLOTS >= LARGEST_SYMBOL_COUNT) };
    }
}

/// The logarithms of the rebalance computed once.
#[cfg(test)]
#[allow(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod rebalance_ratio_tests {
    use super::{LARGEST_TABLE_STATES, normalize_counts, ratio_log, rebalance_ratios};

    /// The exact logarithms rounded, computed by a tool that shares nothing with this code nor
    /// with the platform's library (60 decimal digits).
    const EXACT_LOGARITHMS: &str = include_str!("../tests/vectors/exact-logarithms.tsv");

    /// The exact logarithms for one state count.
    struct ExactRatios {
        state_count: usize,
        added: f64,
        /// Negative infinity for one state: none is left.
        removed: f64,
    }

    fn exact_ratios() -> Vec<ExactRatios> {
        let from_bits = |field: &str| u64::from_str_radix(field, 16).map(f64::from_bits);
        let mut ratios = Vec::new();
        for line in EXACT_LOGARITHMS.lines().skip(1) {
            let fields: Vec<&str> = line.split('\t').collect();
            let removed = match fields[2] {
                "none" => f64::NEG_INFINITY,
                bits => from_bits(bits).unwrap(),
            };
            ratios.push(ExactRatios {
                state_count: fields[0].parse().unwrap(),
                added: from_bits(fields[1]).unwrap(),
                removed,
            });
        }
        ratios
    }

    /// `ours` is the exact value to the last bit, and the platform's logarithm of the same
    /// ratio is at most one unit of the last place away.
    fn assert_exact(ours: f64, exact: f64, ratio: f64) {
        assert_eq!(
            ours.to_bits(),
            exact.to_bits(),
            "log2({ratio}): {ours} {exact}"
        );
        let platform = ratio.log2();
        let is_next_at_most = ours.to_bits().abs_diff(platform.to_bits()) <= 1;
        assert!(is_next_at_most, "log2({ratio}): {ours} {platform}");
    }

    #[test]
    fn passing_each_table_entry_is_the_logarithm_computed_directly() {
        let ratios = rebalance_ratios();
        let mut entries_checked = 0;
        for exact in exact_ratios() {
            if exact.state_count > LARGEST_TABLE_STATES {
                continue;
            }
            let current = f64::from(u32::try_from(exact.state_count).unwrap());
            let added = ratios.added[exact.state_count];
            let removed = ratios.removed[exact.state_count];
            assert_exact(added, exact.added, (current + 1.0) / current);
            assert_exact(removed, exact.removed, (current - 1.0) / current);
            entries_checked += 1;
        }
        assert_eq!(entries_checked, LARGEST_TABLE_STATES);
    }

    /// A state count past the table's sizes is computed, not refused.
    #[test]
    fn breaking_a_count_past_the_table_is_computed() {
        let ratios = rebalance_ratios();
        let mut counts_checked = 0;
        for exact in exact_ratios() {
            if exact.state_count <= LARGEST_TABLE_STATES {
                continue;
            }
            let current = f64::from(u32::try_from(exact.state_count).unwrap());
            let added = ratio_log(&ratios.added, exact.state_count, 1.0);
            let removed = ratio_log(&ratios.removed, exact.state_count, -1.0);
            assert_exact(added, exact.added, (current + 1.0) / current);
            assert_exact(removed, exact.removed, (current - 1.0) / current);
            counts_checked += 1;
        }
        assert_eq!(counts_checked, 8);
    }

    /// Counts whose shares round exactly (64 counts, a table of 32 states for their total)
    /// are not moved by the rebalance.
    #[test]
    fn neutral_exact_shares_are_not_moved() {
        let distribution = normalize_counts(&[16, 16, 32], 6);
        assert_eq!(distribution.accuracy_log(), 5);
        assert_eq!(distribution.probabilities(), &[8, 8, 16]);
    }

    /// Adding a state to `p` and removing one from `p + 1` are opposite moves.
    #[test]
    fn inverse_adding_to_p_and_removing_from_p_plus_one_cancel() {
        let ratios = rebalance_ratios();
        for state_count in 1..LARGEST_TABLE_STATES {
            let sum = ratios.added[state_count] + ratios.removed[state_count + 1];
            assert!(sum.abs() < 1e-12, "{state_count}: {sum}");
        }
    }

    /// Whatever the counts, the shares fill the table and every present symbol keeps one.
    #[test]
    fn derived_normalized_shares_fill_the_table() {
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        for alphabet in [2_usize, 7, 36, 53] {
            let mut counts = vec![0_u32; alphabet];
            for count in &mut counts {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                *count = u32::try_from(state % 300).unwrap_or(0) + 1;
            }
            let distribution = normalize_counts(&counts, 9);
            let total: i32 = distribution
                .probabilities()
                .iter()
                .map(|share| i32::from(share.unsigned_abs()))
                .sum();
            assert_eq!(total, 1 << distribution.accuracy_log(), "{alphabet}");
            assert!(distribution.probabilities().iter().all(|share| *share != 0));
        }
    }
}

/// The states of small tables, grouped from fixed masks, against the specification's spread.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod grouped_states_tests {
    use super::{
        FseEncodeTable, LARGEST_ACCURACY_LOG, SMALLEST_ACCURACY_LOG, STATES_BEFORE, StatesBefore,
        normalize_counts,
    };
    use crate::fse::{NormalizedDistribution, spread_symbols};

    /// Counts of `symbol_count` symbols, one in `absent_every` of them 0.
    fn counts(symbol_count: usize, absent_every: usize, seed: usize) -> Vec<u32> {
        (0..symbol_count)
            .map(|symbol| {
                let is_absent = (symbol + seed) % absent_every == 1;
                let count = 1 + (symbol * 7_919 + seed * 104_729) % 97;
                if is_absent {
                    0
                } else {
                    u32::try_from(count).unwrap()
                }
            })
            .collect()
    }

    /// The encoder states of every symbol in turn, each symbol's in increasing order.
    fn grouped_by_the_spread(distribution: &NormalizedDistribution) -> Vec<u16> {
        let symbols_by_state = spread_symbols(distribution);
        let first_state = symbols_by_state.len();
        let mut states = Vec::new();
        for symbol in 0..distribution.probabilities().len() {
            for (state, decoded) in symbols_by_state.iter().enumerate() {
                if usize::from(*decoded) == symbol {
                    states.push(u16::try_from(first_state + state).unwrap());
                }
            }
        }
        states
    }

    fn states_of(distribution: &NormalizedDistribution) -> Vec<u16> {
        let state_count = 1_usize << distribution.accuracy_log();
        let table = FseEncodeTable::from_distribution(distribution);
        table.next_states[..state_count].to_vec()
    }

    #[test]
    fn passing_every_symbol_has_the_states_of_the_spread_in_order() {
        for accuracy_log in SMALLEST_ACCURACY_LOG..=LARGEST_ACCURACY_LOG {
            for symbol_count in [2, 3, 7, 12, 16, 31] {
                for seed in 0..40 {
                    let counts = counts(symbol_count, 2 + seed % 5, seed);
                    if counts.iter().filter(|count| **count > 0).count() < 2 {
                        continue;
                    }
                    let distribution = normalize_counts(&counts, accuracy_log);
                    let expected = grouped_by_the_spread(&distribution);
                    assert_eq!(states_of(&distribution), expected, "{counts:?}");
                }
            }
        }
    }

    #[test]
    fn breaking_a_table_of_more_states_than_a_word_has_no_mask() {
        assert!(StatesBefore::for_accuracy(SMALLEST_ACCURACY_LOG - 1).is_none());
        assert!(StatesBefore::for_accuracy(6).is_some());
        assert!(StatesBefore::for_accuracy(7).is_none());
    }

    #[test]
    fn neutral_an_absent_symbol_takes_no_state_from_the_others() {
        let without = normalize_counts(&[5, 9, 1, 30], 6);
        let with = normalize_counts(&[0, 5, 0, 0, 9, 1, 0, 30], 6);
        assert_eq!(states_of(&with), states_of(&without));
    }

    /// One symbol has nearly every state, over many groups of four, and the last has one.
    #[test]
    fn neutral_a_symbol_of_many_states_has_them_all() {
        for counts in [[60, 1, 1], [1, 1, 60], [1, 60, 1]] {
            let distribution = normalize_counts(&counts, 6);
            assert_eq!(
                states_of(&distribution),
                grouped_by_the_spread(&distribution)
            );
        }
    }

    #[test]
    fn derived_each_place_adds_one_state_and_the_last_has_them_all() {
        for (index, StatesBefore(states_before)) in STATES_BEFORE.iter().enumerate() {
            let state_count = 1_usize << (usize::from(SMALLEST_ACCURACY_LOG) + index);
            for place in 0..state_count {
                let added = states_before[place] ^ states_before[place + 1];
                assert!(added.is_power_of_two(), "place {place}");
                assert_eq!(states_before[place] & added, 0, "place {place}");
            }
            let every_state = u64::MAX >> (64 - state_count);
            assert_eq!(states_before[state_count], every_state);
        }
    }
}
