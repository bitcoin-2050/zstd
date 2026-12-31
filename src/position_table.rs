// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! A hash table that keeps one position a slot, on four bytes.
//!
//! A slot holds the low `POSITION_BITS` bits of a position above a tag: the bits of the hash that
//! follow those of the slot. What a search needs is the distance back to the position, which those
//! bits give as long as it is below `2^POSITION_BITS`. A slot whose tag is another key's is refused
//! without reading the input there, a read that waited for the slot and often missed the cache. A
//! position further back than that gives another distance: the bytes at it are compared before a
//! match is taken, as for any other.
//!
//! Slots of half the bytes hold twice as many positions in the same memory, and a small table
//! stays whole in the first cache.

/// The most slots a table has, in bits of index.
pub(crate) const LARGEST_SLOT_LOG: u32 = 19;
const SLOT_CAPACITY: usize = 1 << LARGEST_SLOT_LOG;
/// The slots of a table at their capacity: an index masked to it is known to be inside.
pub(crate) type Slots = [u32; SLOT_CAPACITY];

/// The position bits of the usual windows, up to 4 MiB: ten bits are left for the tag.
pub(crate) const USUAL_POSITION_BITS: u32 = 22;
/// The position bits of every larger window the format's encoder writes, up to 2 GiB.
pub(crate) const WIDE_POSITION_BITS: u32 = 31;

/// A 64-bit odd multiplier with well-mixed bits (the 64-bit golden ratio), for hashing.
pub(crate) const HASH_MULTIPLIER: u64 = 0x9E37_79B9_7F4A_7C15;

/// A table that names the last position of each key.
pub(crate) trait KeyedTable {
    /// Whether every position it names is within the window, as those of a dictionary and of a whole
    /// message after it.
    const IS_IN_REACH: bool = false;

    /// Puts `position`, where the bytes of `key` are, in the key's slot, and gives the distance
    /// back to the position the slot held, or none when that one is known to be another key's. The
    /// distance may be one that no search reaches, or that of another key: the search compares it
    /// with its reach, then the bytes there with its own.
    fn swap(&mut self, key: u64, position: usize) -> Option<usize>;

    /// As [`KeyedTable::swap`] for the key of `word`, its first bytes, when the search knows the
    /// `fixed_slot_log` of the table at compile time.
    fn swap_word(
        &mut self,
        word: u64,
        position: usize,
        fixed_slot_log: Option<u32>,
    ) -> Option<usize>;
}

/// The slots of a table and what places a word among them.
pub(crate) struct PositionTable<'slots, const POSITION_BITS: u32> {
    slots: &'slots mut Slots,
    slot_log: u32,
    /// Multiplies a word whose first bytes only are its key: the product leaves the others out.
    word_multiplier: u64,
}

impl<const POSITION_BITS: u32> PositionTable<'_, POSITION_BITS> {
    const TAG_BITS: u32 = u32::BITS - POSITION_BITS;
    const TAG_MASK: u32 = (1 << Self::TAG_BITS) - 1;

    /// A table of `2^slot_log` slots.
    pub(crate) fn new(slots: &mut Slots, slot_log: u32) -> PositionTable<'_, POSITION_BITS> {
        let slot_log = slot_log.clamp(1, LARGEST_SLOT_LOG);
        PositionTable {
            slots,
            slot_log,
            word_multiplier: HASH_MULTIPLIER,
        }
    }

    /// The table for words keyed on their first `key_bytes` bytes, 1 to 8.
    pub(crate) fn keyed_on(self, key_bytes: u32) -> Self {
        let bits_left_out = u64::BITS - u8::BITS * key_bytes.clamp(1, 8);
        PositionTable {
            word_multiplier: HASH_MULTIPLIER << bits_left_out,
            ..self
        }
    }

    /// The slot of a key is in the highest bits of its product, the tag just below.
    #[expect(
        clippy::inline_always,
        reason = "inlined into the search, whose registers it shares"
    )]
    #[inline(always)]
    fn swap_product(&mut self, product: u64, slot_log: u32, position: usize) -> Option<usize> {
        let slot_shift = u64::BITS - slot_log;
        let tag = low_bits(product.wrapping_shr(slot_shift - Self::TAG_BITS)) & Self::TAG_MASK;
        let entry = position_bits::<POSITION_BITS>(position) | tag;
        let high_bits = usize::try_from(product.wrapping_shr(slot_shift)).unwrap_or(0);
        let slot = self.slots.get_mut(high_bits & (SLOT_CAPACITY - 1))?;
        let previous = core::mem::replace(slot, entry);
        if (previous ^ entry) & Self::TAG_MASK != 0 {
            return None;
        }
        // The tags are the same: nothing is left of them.
        let distance = entry.wrapping_sub(previous) >> Self::TAG_BITS;
        usize::try_from(distance).ok()
    }

    /// Moves every position `removed_bytes` down, the bytes before them having left the input:
    /// distances stay as they were.
    pub(crate) fn slide(slots: &mut [u32], removed_bytes: usize) {
        let removed = position_bits::<POSITION_BITS>(removed_bytes);
        for slot in slots {
            *slot = slot.wrapping_sub(removed);
        }
    }
}

impl<const POSITION_BITS: u32> KeyedTable for PositionTable<'_, POSITION_BITS> {
    /// Puts `position`, where the bytes of `key` are, in the key's slot, and gives the distance
    /// back to the position the slot held if its tag is the key's. A distance of 0 stands for one
    /// that cannot be told.
    #[expect(
        clippy::inline_always,
        reason = "inlined into the search, whose registers it shares"
    )]
    #[inline(always)]
    fn swap(&mut self, key: u64, position: usize) -> Option<usize> {
        self.swap_product(key.wrapping_mul(HASH_MULTIPLIER), self.slot_log, position)
    }

    /// As [`KeyedTable::swap`] for the key of `word`, its first bytes. The search waits for this
    /// answer to know where it goes: a shift less before the product, and one less after it when
    /// the compiler knows the `fixed_slot_log` of the table, are each 1 % of level 1's time.
    #[expect(
        clippy::inline_always,
        reason = "inlined into the search, whose registers it shares"
    )]
    #[inline(always)]
    fn swap_word(
        &mut self,
        word: u64,
        position: usize,
        fixed_slot_log: Option<u32>,
    ) -> Option<usize> {
        let product = word.wrapping_mul(self.word_multiplier);
        let slot_log = fixed_slot_log.unwrap_or(self.slot_log);
        self.swap_product(product, slot_log, position)
    }
}

/// The low 32 bits of `value`.
#[inline]
pub(crate) fn low_bits(value: u64) -> u32 {
    u32::try_from(value & u64::from(u32::MAX)).unwrap_or(0)
}

/// The bits of `position` a slot keeps, above those of the tag.
#[inline]
fn position_bits<const POSITION_BITS: u32>(position: usize) -> u32 {
    let low_bits = position & usize::try_from(u32::MAX).unwrap_or(usize::MAX);
    u32::try_from(low_bits).unwrap_or(0) << (u32::BITS - POSITION_BITS)
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod tests {
    use super::{
        KeyedTable as _, LARGEST_SLOT_LOG, PositionTable, SLOT_CAPACITY, Slots,
        USUAL_POSITION_BITS, WIDE_POSITION_BITS,
    };

    fn slots() -> Box<Slots> {
        vec![0; SLOT_CAPACITY]
            .into_boxed_slice()
            .try_into()
            .unwrap()
    }

    /// Well-mixed keys, one per index (`SplitMix64`'s output function).
    fn key(index: usize) -> u64 {
        let mut mixed = (index as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^ (mixed >> 31)
    }

    fn comes_back<const POSITION_BITS: u32>(earlier: usize, distance: usize) {
        for slot_log in [1, 14, LARGEST_SLOT_LOG] {
            let mut slots = slots();
            let mut table = PositionTable::<POSITION_BITS>::new(&mut slots, slot_log);
            table.swap(key(7), earlier);
            assert_eq!(table.swap(key(7), earlier + distance), Some(distance));
        }
    }

    #[test]
    fn passing_a_position_comes_back_as_its_distance() {
        for earlier in [0, 1, 4_194_303, 4_194_304, 6_000_000_000] {
            for distance in [1, 40_000, 4_194_303] {
                comes_back::<USUAL_POSITION_BITS>(earlier, distance);
                comes_back::<WIDE_POSITION_BITS>(earlier, distance);
            }
            comes_back::<WIDE_POSITION_BITS>(earlier, (1 << 31) - 1);
        }
    }

    /// Keys that share a slot are told apart by their tags, but for one in a thousand.
    #[test]
    fn breaking_another_keys_position_is_refused_by_its_tag() {
        let mut slots = slots();
        let mut table = PositionTable::<USUAL_POSITION_BITS>::new(&mut slots, 1);
        let taken = (1..20_000).filter(|index| table.swap(key(*index), *index).is_some());
        let taken_count = taken.count();
        assert!((1..60).contains(&taken_count), "{taken_count}");
    }

    /// The key of a word has one place, whether its other bytes are left out before the product or
    /// by it.
    #[test]
    fn neutral_a_word_is_placed_as_its_key() {
        for key_bytes in 4..=8 {
            for slot_log in [1, 14, LARGEST_SLOT_LOG] {
                let mut slots = slots();
                let new_table = PositionTable::<USUAL_POSITION_BITS>::new(&mut slots, slot_log);
                let mut table = new_table.keyed_on(key_bytes);
                for index in 0..500 {
                    let word = key(index);
                    let word_key = word << (64 - 8 * key_bytes);
                    table.swap(word_key, 1_000);
                    assert_eq!(table.swap_word(word, 1_030, None), Some(30));
                    let bytes_past_the_key = u64::MAX.checked_shl(8 * key_bytes).unwrap_or(0);
                    let same_key = word ^ bytes_past_the_key;
                    assert_eq!(table.swap_word(same_key, 1_050, Some(slot_log)), Some(20));
                }
            }
        }
    }

    /// A slot keeps what its last position left, whatever was there before.
    #[test]
    fn neutral_a_used_slot_answers_as_a_new_one() {
        for before in [0, u32::MAX, 0x1234_5678] {
            let mut slots = slots();
            slots.fill(before);
            let mut table = PositionTable::<USUAL_POSITION_BITS>::new(&mut slots, 16);
            table.swap(key(3), 100);
            assert_eq!(table.swap(key(3), 130), Some(30));
        }
    }

    fn distances_after_a_slide<const POSITION_BITS: u32>(removed_bytes: usize) {
        let mut slots = slots();
        let mut table = PositionTable::<POSITION_BITS>::new(&mut slots, 14);
        let first = 5_000_000;
        for index in 0..500 {
            table.swap(key(index), first + index);
        }
        PositionTable::<POSITION_BITS>::slide(&mut slots[..1 << 14], removed_bytes);
        let mut slid_table = PositionTable::<POSITION_BITS>::new(&mut slots, 14);
        let mut kept = 0;
        for index in 0..500 {
            let distance = slid_table.swap(key(index), first + 1_000 + index - removed_bytes);
            // Another key took the slot of a few.
            kept += usize::from(distance == Some(1_000));
        }
        assert!(kept > 470, "{kept} of 500");
    }

    #[test]
    fn inverse_a_slide_keeps_every_distance() {
        for removed_bytes in [0, 1, 4_194_304, 4_999_999] {
            distances_after_a_slide::<USUAL_POSITION_BITS>(removed_bytes);
            distances_after_a_slide::<WIDE_POSITION_BITS>(removed_bytes);
        }
    }

    /// A position that left the input is still told by its distance, as in an input that kept it.
    #[test]
    fn inverse_a_position_slid_out_keeps_its_distance() {
        let mut slots = slots();
        PositionTable::<USUAL_POSITION_BITS>::new(&mut slots, 14).swap(key(3), 100);
        PositionTable::<USUAL_POSITION_BITS>::slide(&mut slots[..1 << 14], 1_000);
        let mut slid_table = PositionTable::<USUAL_POSITION_BITS>::new(&mut slots, 14);
        assert_eq!(slid_table.swap(key(3), 50), Some(1_050 - 100));
    }

    #[test]
    fn derived_a_table_stays_within_its_slots() {
        for slot_log in [1, 10, 14, LARGEST_SLOT_LOG] {
            let mut slots = slots();
            let mut table = PositionTable::<USUAL_POSITION_BITS>::new(&mut slots, slot_log);
            for index in 1..100_000 {
                table.swap(key(index), index);
            }
            let (used, unused) = slots.split_at(1 << slot_log);
            let last_half = &used[used.len() / 2..];
            assert!(last_half.iter().any(|slot| *slot != 0));
            assert!(unused.iter().all(|slot| *slot == 0));
        }
    }
}
