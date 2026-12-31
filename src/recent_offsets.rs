// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The three offsets a sequence may repeat, as a search follows them.
//!
//! The decoder keeps the last three offsets, and a sequence that repeats one names it with a code
//! instead of its distance (RFC 8878, 3.1.1.5). The fast searches write a sequence every fifteen
//! bytes: they keep the three as distances, in registers, and find the code of a match by
//! comparing it with them.

pub(crate) use crate::bits::on_32_bits;

/// The value of a new offset is its distance plus 3 (RFC 8878, 3.1.1.3.2.1.1).
const NEW_OFFSET_ADDEND: u32 = 3;

/// The last three offsets, the most recent first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RecentOffsets {
    pub(crate) last: usize,
    pub(crate) second: usize,
    third: usize,
}

impl RecentOffsets {
    pub(crate) fn from_decoder([last, second, third]: [u32; 3]) -> RecentOffsets {
        let distance = |offset| usize::try_from(offset).unwrap_or(usize::MAX);
        RecentOffsets {
            last: distance(last),
            second: distance(second),
            third: distance(third),
        }
    }

    pub(crate) fn for_decoder(self) -> [u32; 3] {
        [self.last, self.second, self.third].map(on_32_bits)
    }

    /// The value that writes `offset` after `literals_length` literals, the three offsets
    /// changed as the decoder changes them. Without literals the last offset has no code: a match
    /// that repeats it would have been the end of the one before.
    #[expect(
        clippy::inline_always,
        reason = "inlined into the search, whose registers it shares"
    )]
    #[inline(always)]
    pub(crate) fn take(&mut self, offset: usize, literals_length: usize) -> u32 {
        let has_literals = literals_length > 0;
        if offset == self.last && has_literals {
            return 1;
        }
        let is_second = offset == self.second;
        let is_third = offset == self.third;
        if !is_second {
            self.third = self.second;
        }
        self.second = self.last;
        self.last = offset;
        if is_second {
            return 1 + u32::from(has_literals);
        }
        if is_third {
            return 2 + u32::from(has_literals);
        }
        on_32_bits(offset).wrapping_add(NEW_OFFSET_ADDEND)
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod tests {
    use super::RecentOffsets;
    use crate::match_finder::offset_value_for;
    use crate::sequences::{INITIAL_REPEAT_OFFSETS, resolve_offset};

    fn after(offsets: [u32; 3], offset: usize, literals_length: usize) -> (u32, [u32; 3]) {
        let mut recent = RecentOffsets::from_decoder(offsets);
        let value = recent.take(offset, literals_length);
        (value, recent.for_decoder())
    }

    #[test]
    fn passing_each_recent_offset_has_its_code() {
        assert_eq!(after([10, 20, 30], 10, 1), (1, [10, 20, 30]));
        assert_eq!(after([10, 20, 30], 20, 1), (2, [20, 10, 30]));
        assert_eq!(after([10, 20, 30], 30, 1), (3, [30, 10, 20]));
        assert_eq!(after([10, 20, 30], 40, 1), (43, [40, 10, 20]));
        assert_eq!(after([10, 20, 30], 20, 0), (1, [20, 10, 30]));
        assert_eq!(after([10, 20, 30], 30, 0), (2, [30, 10, 20]));
    }

    /// A block can start with a match at the last offset, which has no code there.
    #[test]
    fn breaking_the_last_offset_without_literals_is_written_as_a_new_one() {
        assert_eq!(after([10, 20, 30], 10, 0), (13, [10, 10, 20]));
        let mut decoder = [10, 20, 30];
        assert_eq!(resolve_offset(13, 0, &mut decoder), Ok(10));
        assert_eq!(decoder, [10, 10, 20]);
    }

    #[test]
    fn neutral_offsets_come_back_as_they_were_given() {
        for offsets in [INITIAL_REPEAT_OFFSETS, [0; 3], [u32::MAX, 1, u32::MAX - 1]] {
            assert_eq!(RecentOffsets::from_decoder(offsets).for_decoder(), offsets);
        }
    }

    /// Every offset, among few so that repeats abound, as the decoder resolves it.
    #[test]
    fn inverse_the_decoder_finds_every_offset_back() {
        let mut recent = RecentOffsets::from_decoder(INITIAL_REPEAT_OFFSETS);
        let mut decoder = INITIAL_REPEAT_OFFSETS;
        let mut state = 0x2545_F491_u32;
        for _ in 0..20_000 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let offset = 1 + state % 6;
            let literals_length = (state >> 8) % 3;
            let value = recent.take(
                usize::try_from(offset).unwrap(),
                usize::try_from(literals_length).unwrap(),
            );
            let resolved = resolve_offset(value, literals_length, &mut decoder);
            assert_eq!(resolved, Ok(offset));
            assert_eq!(recent.for_decoder(), decoder);
        }
    }

    /// The other searches' rule writes the same value, but where a match without literals is one
    /// byte nearer than the last offset: a code these searches do not look for.
    #[test]
    fn derived_the_value_is_the_one_of_the_other_searches() {
        for offsets in [[1, 2, 3], [7, 7, 2], [5, 9, 5]] {
            for offset in 1..12_u32 {
                for literals_length in [0, 1, 70] {
                    let is_one_nearer = literals_length == 0 && offset + 1 == offsets[0];
                    let (value, _) = after(
                        offsets,
                        usize::try_from(offset).unwrap(),
                        usize::try_from(literals_length).unwrap(),
                    );
                    let expected = offset_value_for(offset, literals_length, &offsets);
                    if !is_one_nearer || expected != 3 {
                        assert_eq!(value, expected, "{offset} among {offsets:?}");
                    }
                }
            }
        }
    }
}
