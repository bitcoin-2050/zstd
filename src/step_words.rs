// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The rows of the sequence tables as the fast loop reads them, and the reading of a whole
//! sequence from three of them.
//!
//! Each state of a sequence depends on the one before: the row of a state says how many bits the
//! sequence takes, and the next states are among those bits. Nothing the processor does ahead of
//! time shortens that chain, so the loop runs at its pace, and an instruction on it costs a cycle
//! for every sequence where an instruction beside it is free. A row therefore holds what the chain
//! needs already computed: the count that shifts the sequence's bits into place, the mask of the
//! next state and its base. The three rows are added in one go, and the next states come out one
//! load, two additions, two shifts, a mask and a merge later.
//!
//! The six fields of a sequence are read from the lowest one up (RFC 8878, 3.1.1.3.2.1.2): the
//! transitions of the offset, the match length and the literals length, then the extra bits of the
//! literals length, the match length and the offset.

use crate::sequences::{RawSequence, States};

/// The bits a word holds.
const WORD_BITS: u64 = 64;
// Where each field sits in a word, from the low bits up. The first three are read from the sum of
// a sequence's three rows as well as from one row: each has room for the sum.
//
// The eight lowest bits hold `64 - total`, `total` being the row's state bits and extra bits: the
// shift that brings the end of a sequence down to the lowest bit reads six bits of its count, and
// those of the sum of three rows are 64 less the bits of the whole sequence.

/// The row's state bits and extra bits, at most 9 and 31.
const TOTAL_SHIFT: u32 = 8;
const TOTAL_MASK: u64 = 0x7F;
/// Bits read for the next state. A shift by this field reads the six low bits of its count: the
/// field takes six.
const STATE_BITS_SHIFT: u32 = 15;
const STATE_BITS_MASK: u64 = 0x3F;
/// Extra bits of the code, on six bits for the same reason.
const EXTRA_BITS_SHIFT: u32 = 21;
const EXTRA_BITS_MASK: u64 = 0x3F;
/// The code's baseline, when it fits.
const BASE_VALUE_SHIFT: u32 = 27;
const BASE_VALUE_MASK: u64 = (1 << (STATE_BASE_SHIFT - BASE_VALUE_SHIFT)) - 1;
/// Added to the state bits to make the next state.
const STATE_BASE_SHIFT: u32 = 46;
const STATE_BASE_MASK: u64 = 0x1FF;
/// The mask of the state bits, at the top: taken by one shift, it is below the size of the largest
/// table for the compiler too, which then checks no index.
const STATE_MASK_SHIFT: u32 = 55;
// The last field ends with the word.
const _: () = assert!(STATE_MASK_SHIFT + STATE_BASE_MASK.count_ones() == u64::BITS);
/// The top bit of a word.
const TOP_BIT: u64 = 1 << 63;

/// One row of a sequence table: the transition of its state, and what its code stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StepWord(u64);

impl Default for StepWord {
    fn default() -> StepWord {
        StepWord::of_code(0, 0)
    }
}

impl StepWord {
    /// The part of a row that depends on its code: `base_value` and `extra_bits` extra bits.
    ///
    /// A baseline too large for its field is one of an offset code, `1 << extra_bits`: it is left
    /// out, the loop does not read it ([`StepRows::read`]) and [`StepWord::base_value`] finds it
    /// again.
    pub(crate) const fn of_code(base_value: u32, extra_bits: u8) -> StepWord {
        let extra_bits = extra_bits as u64;
        let base_value = base_value as u64;
        let kept_base = if base_value <= BASE_VALUE_MASK {
            base_value
        } else {
            0
        };
        StepWord(
            (WORD_BITS - extra_bits)
                | (extra_bits << TOTAL_SHIFT)
                | (extra_bits << EXTRA_BITS_SHIFT)
                | (kept_base << BASE_VALUE_SHIFT),
        )
    }

    /// The row of a state of this code that reads `state_bits` bits, at most 9, over
    /// `state_base`.
    #[inline]
    pub(crate) fn with_transition(self, state_bits: u8, state_base: u16) -> StepWord {
        let state_bits = u64::from(state_bits);
        let state_mask = (1 << state_bits) - 1;
        // The shift field of a code is at least 33: the subtraction borrows nothing.
        let counted = self.0 - state_bits + (state_bits << TOTAL_SHIFT);
        StepWord(
            counted
                | (state_bits << STATE_BITS_SHIFT)
                | (u64::from(state_base) << STATE_BASE_SHIFT)
                | (state_mask << STATE_MASK_SHIFT),
        )
    }

    /// A field of at most 32 bits.
    fn field(self, shift: u32, mask: u64) -> u32 {
        low_half((self.0 >> shift) & mask)
    }

    /// The state bits, the extra bits and the field of the baseline, which leaves out those of the large
    /// offset codes ([`StepWord::of_code`]).
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    #[inline]
    pub(crate) fn fields(self) -> [u64; 3] {
        [
            (self.0 >> STATE_BITS_SHIFT) & STATE_BITS_MASK,
            (self.0 >> EXTRA_BITS_SHIFT) & EXTRA_BITS_MASK,
            (self.0 >> BASE_VALUE_SHIFT) & BASE_VALUE_MASK,
        ]
    }

    /// Bits read for the next state.
    pub(crate) fn state_bits(self) -> u32 {
        self.field(STATE_BITS_SHIFT, STATE_BITS_MASK)
    }

    /// Added to those bits to make the next state.
    pub(crate) fn state_base(self) -> u32 {
        self.field(STATE_BASE_SHIFT, STATE_BASE_MASK)
    }

    /// Extra bits read and added to the baseline.
    pub(crate) fn extra_bits(self) -> u32 {
        self.field(EXTRA_BITS_SHIFT, EXTRA_BITS_MASK)
    }

    /// The code's baseline.
    pub(crate) fn base_value(self) -> u32 {
        let offset_baseline = 1_u64 << self.extra_bits();
        if offset_baseline > BASE_VALUE_MASK {
            // No length code has as many extra bits: an offset code, whose baseline was left out.
            return low_half(offset_baseline);
        }
        self.field(BASE_VALUE_SHIFT, BASE_VALUE_MASK)
    }
}

/// The rows of the three current states.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StepRows {
    pub(crate) literals_length: StepWord,
    pub(crate) offset: StepWord,
    pub(crate) match_length: StepWord,
}

/// The sum of a sequence's three rows.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StepSum(u64);

impl StepSum {
    /// The bits the sequence takes, its three transitions included.
    #[expect(clippy::inline_always, reason = "part of the area loop")]
    #[inline(always)]
    pub(crate) fn bit_count(self) -> usize {
        usize::try_from((self.0 >> TOTAL_SHIFT) & TOTAL_MASK).unwrap_or(usize::MAX)
    }
}

impl StepWord {
    /// The row of a last sequence, which no transition follows.
    #[inline]
    fn without_transition(self) -> StepWord {
        let extra_bits = (self.0 >> EXTRA_BITS_SHIFT) & EXTRA_BITS_MASK;
        let code_fields =
            (EXTRA_BITS_MASK << EXTRA_BITS_SHIFT) | (BASE_VALUE_MASK << BASE_VALUE_SHIFT);
        StepWord((self.0 & code_fields) | (WORD_BITS - extra_bits) | (extra_bits << TOTAL_SHIFT))
    }
}

impl StepRows {
    /// The rows of the last sequence of a block, which reads no next states.
    #[inline]
    pub(crate) fn of_the_last(self) -> StepRows {
        StepRows {
            literals_length: self.literals_length.without_transition(),
            offset: self.offset.without_transition(),
            match_length: self.match_length.without_transition(),
        }
    }

    #[expect(clippy::inline_always, reason = "part of the area loop")]
    #[inline(always)]
    pub(crate) fn sum(self) -> StepSum {
        // No carry leaves the word: only the fields read from one row alone overflow, at the top.
        let first_two = self.offset.0.wrapping_add(self.match_length.0);
        StepSum(first_two.wrapping_add(self.literals_length.0))
    }

    /// The sequence, and the next states, from the bits at the top of `unread_bits`, which hold
    /// the whole sequence (`sum`, at most 63 bits).
    #[expect(clippy::inline_always, reason = "part of the area loop")]
    #[inline(always)]
    pub(crate) fn read(self, sum: StepSum, unread_bits: u64) -> (RawSequence, States) {
        let StepRows {
            literals_length: StepWord(literals_row),
            offset: StepWord(offset_row),
            match_length: StepWord(match_row),
        } = self;
        // The last field read is the lowest.
        let fields = shift_down(unread_bits, sum.0);
        let above_offset = shift_down(fields, offset_row >> STATE_BITS_SHIFT);
        let offset_and_match = offset_row.wrapping_add(match_row);
        let above_match = shift_down(fields, offset_and_match >> STATE_BITS_SHIFT);
        let next_states = States {
            literals_length: next_state(literals_row, above_match),
            offset: next_state(offset_row, fields),
            match_length: next_state(match_row, above_offset),
        };
        let extra_fields = shift_down(fields, sum.0 >> STATE_BITS_SHIFT);
        let literals_extra_bits = literals_row >> EXTRA_BITS_SHIFT;
        let literals_extra = low_bits(extra_fields, literals_extra_bits);
        let above_literals = shift_down(extra_fields, literals_extra_bits);
        let match_extra = low_bits(above_literals, match_row >> EXTRA_BITS_SHIFT);
        let sequence = RawSequence {
            literals_length: length_of(literals_row, literals_extra),
            match_length: length_of(match_row, match_extra),
            offset_value: offset_value_of(offset_row, unread_bits),
        };
        (sequence, next_states)
    }
}

/// `bits` moved down by the six low bits of `count`.
#[expect(clippy::inline_always, reason = "part of the area loop")]
#[inline(always)]
fn shift_down(bits: u64, count: u64) -> u64 {
    bits.wrapping_shr(low_half(count))
}

/// The low bits of `bits`, as many as the six low bits of `count` say.
#[expect(clippy::inline_always, reason = "part of the area loop")]
#[inline(always)]
fn low_bits(bits: u64, count: u64) -> u64 {
    bits & !u64::MAX.wrapping_shl(low_half(count))
}

/// The 32 low bits of a word.
#[expect(clippy::inline_always, reason = "part of the area loop")]
#[inline(always)]
fn low_half(word: u64) -> u32 {
    u32::try_from(word & u64::from(u32::MAX)).unwrap_or(0)
}

/// The next state of `row`, whose state bits are the lowest of `fields`. The base has no bit where
/// they go (RFC 8878, 4.1.1: it is a multiple of `1 << state_bits`), so they are merged, not added:
/// the state is then below 512 whatever the row, and its lookup needs no check.
#[expect(clippy::inline_always, reason = "part of the area loop")]
#[inline(always)]
fn next_state(row: u64, fields: u64) -> usize {
    let state_bits = fields & (row >> STATE_MASK_SHIFT);
    let state_base = (row >> STATE_BASE_SHIFT) & STATE_BASE_MASK;
    usize::try_from(state_bits | state_base).unwrap_or(0)
}

/// A literals or match length: the code's baseline plus its extra bits.
#[expect(clippy::inline_always, reason = "part of the area loop")]
#[inline(always)]
fn length_of(row: u64, extra: u64) -> u32 {
    low_half(((row >> BASE_VALUE_SHIFT) & BASE_VALUE_MASK) + extra)
}

/// The `Offset_Value` of a row, `1 << code` plus `code` extra bits, which are the first of
/// `unread_bits`: a one put above them is the baseline.
#[expect(clippy::inline_always, reason = "part of the area loop")]
#[inline(always)]
fn offset_value_of(row: u64, unread_bits: u64) -> u32 {
    let with_baseline = (unread_bits >> 1) | TOP_BIT;
    // Down by `63 - extra_bits`: the complement of a count of six bits.
    low_half(shift_down(with_baseline, !(row >> EXTRA_BITS_SHIFT)))
}

/// A sequence read in one step against the specification's order, one field after the other.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod tests {
    use super::{StepRows, StepSum, StepWord};
    use crate::sequences::{LITERALS_LENGTH_CODES, MATCH_LENGTH_CODES, States};

    const LARGEST_STATE_BITS: u8 = 9;
    const LARGEST_OFFSET_CODE: u8 = 31;

    /// The bits of a word taken from the top, one field at a time.
    struct FieldReader {
        unread_bits: u64,
    }

    impl FieldReader {
        fn next(&mut self, bit_count: u32) -> u64 {
            let field = self
                .unread_bits
                .checked_shr(u64::BITS - bit_count)
                .unwrap_or(0);
            self.unread_bits = self.unread_bits.checked_shl(bit_count).unwrap_or(0);
            field
        }

        /// The next state of a row.
        fn next_state(&mut self, row: StepWord) -> usize {
            let state = self.next(row.state_bits()) + u64::from(row.state_base());
            usize::try_from(state).unwrap()
        }

        fn next_value(&mut self, row: StepWord) -> u32 {
            row.base_value() + u32::try_from(self.next(row.extra_bits())).unwrap()
        }
    }

    /// The specification's reading (RFC 8878, 3.1.1.3.2.1.2): the values of the offset, the match
    /// length and the literals length, then the states of the literals length, the match length and
    /// the offset.
    fn read_field_by_field(rows: StepRows, unread_bits: u64) -> ([u32; 3], States) {
        let mut reader = FieldReader { unread_bits };
        let offset_value = reader.next_value(rows.offset);
        let match_length = reader.next_value(rows.match_length);
        let literals_length = reader.next_value(rows.literals_length);
        let literals_state = reader.next_state(rows.literals_length);
        let match_state = reader.next_state(rows.match_length);
        let offset_state = reader.next_state(rows.offset);
        let states = States {
            literals_length: literals_state,
            offset: offset_state,
            match_length: match_state,
        };
        ([literals_length, match_length, offset_value], states)
    }

    fn read_in_one_step(rows: StepRows, unread_bits: u64) -> ([u32; 3], States) {
        let (raw, states) = rows.read(rows.sum(), unread_bits);
        let values = [raw.literals_length, raw.match_length, raw.offset_value];
        (values, states)
    }

    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, limit: u8) -> u8 {
            u8::try_from((self.next() >> 20) % u64::from(limit)).unwrap()
        }

        /// A transition of the format: the base is a multiple of `1 << state_bits`, below 512.
        fn transition(&mut self) -> (u8, u16) {
            let state_bits = self.below(LARGEST_STATE_BITS + 1);
            let base = (self.next() >> 30) & 0x1FF & (u64::MAX << state_bits);
            (state_bits, u16::try_from(base).unwrap())
        }

        fn row(&mut self, base_value: u32, extra_bits: u8) -> StepWord {
            let (state_bits, state_base) = self.transition();
            StepWord::of_code(base_value, extra_bits).with_transition(state_bits, state_base)
        }

        /// Rows of codes of the three alphabets, the offset's at most `largest_offset_code`.
        fn rows(&mut self, largest_offset_code: u8) -> StepRows {
            let literals_code = usize::from(self.below(36));
            let match_code = usize::from(self.below(53));
            let offset_code = self.below(largest_offset_code + 1);
            let (literals_base, literals_extra) = LITERALS_LENGTH_CODES[literals_code];
            let (match_base, match_extra) = MATCH_LENGTH_CODES[match_code];
            StepRows {
                literals_length: self.row(literals_base, literals_extra),
                offset: self.row(1 << offset_code, offset_code),
                match_length: self.row(match_base, match_extra),
            }
        }
    }

    #[test]
    fn passing_a_sequence_read_in_one_step_is_the_one_read_field_by_field() {
        let mut random = Random(0x9E37_79B9_7F4A_7C15);
        let mut compared = 0;
        while compared < 20_000 {
            let rows = random.rows(LARGEST_OFFSET_CODE);
            if rows.sum().bit_count() >= 64 {
                continue;
            }
            for unread_bits in [random.next(), 0, u64::MAX] {
                assert_eq!(
                    read_in_one_step(rows, unread_bits),
                    read_field_by_field(rows, unread_bits),
                    "{rows:?} {unread_bits:#x}"
                );
            }
            compared += 1;
        }
    }

    #[test]
    fn breaking_a_sequence_of_more_bits_than_a_word_says_so_exactly() {
        // The longest codes of the three alphabets over the longest transitions.
        let longest = StepRows {
            literals_length: StepWord::of_code(65_536, 16).with_transition(9, 0),
            offset: StepWord::of_code(1 << 31, 31).with_transition(8, 256),
            match_length: StepWord::of_code(65_539, 16).with_transition(9, 0),
        };
        assert_eq!(longest.sum().bit_count(), 16 + 31 + 16 + 9 + 8 + 9);
        let one_bit_too_many = StepRows {
            literals_length: StepWord::of_code(0, 0).with_transition(9, 0),
            offset: StepWord::of_code(1 << 31, 31).with_transition(8, 256),
            match_length: StepWord::of_code(515, 9).with_transition(1, 0),
        };
        assert_eq!(one_bit_too_many.sum().bit_count(), 58);
    }

    #[test]
    fn neutral_a_sequence_without_bits_does_not_depend_on_those_left() {
        // Three tables of a single symbol: no transition, no extra bit.
        let rows = StepRows {
            literals_length: StepWord::of_code(5, 0),
            offset: StepWord::of_code(1, 0),
            match_length: StepWord::of_code(9, 0),
        };
        let first_states = States {
            literals_length: 0,
            offset: 0,
            match_length: 0,
        };
        assert_eq!(rows.sum().bit_count(), 0);
        for unread_bits in [0, u64::MAX, 0x0123_4567_89AB_CDEF] {
            assert_eq!(
                read_in_one_step(rows, unread_bits),
                ([5, 9, 1], first_states)
            );
        }
    }

    #[test]
    fn inverse_every_field_of_every_code_comes_back_from_its_word() {
        let offset_codes = (0..=LARGEST_OFFSET_CODE).map(|code| (1_u32 << code, code));
        let codes: Vec<(u32, u8)> = LITERALS_LENGTH_CODES
            .into_iter()
            .chain(MATCH_LENGTH_CODES)
            .chain(offset_codes)
            .collect();
        for (base_value, extra_bits) in codes {
            for state_bits in 0..=LARGEST_STATE_BITS {
                let state_base = 0x1FF & (u16::MAX << state_bits);
                let word = StepWord::of_code(base_value, extra_bits)
                    .with_transition(state_bits, state_base);
                assert_eq!(word.base_value(), base_value);
                assert_eq!(word.extra_bits(), u32::from(extra_bits));
                assert_eq!(word.state_bits(), u32::from(state_bits));
                assert_eq!(word.state_base(), u32::from(state_base));
            }
        }
    }

    #[test]
    fn derived_no_row_and_no_bits_lead_to_a_state_past_the_largest_table() {
        let mut random = Random(0xD1B5_4A32_D192_ED03);
        for _ in 0..20_000 {
            // Words that no table holds: the bound does not rest on the rows being right.
            let rows = StepRows {
                literals_length: StepWord(random.next()),
                offset: StepWord(random.next()),
                match_length: StepWord(random.next()),
            };
            let (_, states) = rows.read(StepSum(random.next()), random.next());
            assert!(states.literals_length < 512);
            assert!(states.offset < 512);
            assert!(states.match_length < 512);
        }
    }
}
