// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The tables of small frames, which stay filled from one frame to the next.
//!
//! Emptying the tables took 1.5 % of the time of a frame of 16 KB, more of a smaller one, and only
//! small tables kept it there. Here each position of each frame has a place of its own, those of a
//! frame after those of the frame before it. A slot holds a place under a tag, the bits of the hash
//! that follow those of the slot. One subtraction gives the distance back to the position a slot
//! holds, and one comparison refuses three slots at once: another key's, whose tag makes the
//! distance larger than any window, another frame's, further back than the start of this one, and
//! one past the window.
//!
//! As nothing is emptied, their size is the same for every frame: the search knows it when it is
//! compiled, and keeps its registers for the rest.

use alloc::vec::Vec;
use core::ops::Range;

use crate::bits::on_32_bits;
use crate::position_table::{HASH_MULTIPLIER, KeyedTable, low_bits};

/// The largest window searched with these tables.
pub(crate) const LARGEST_SMALL_WINDOW_BYTES: usize = 32 * 1024;
/// The bits of the long table's index: 32 KiB of slots.
const SMALL_LONG_LOG: u32 = 13;
const LONG_SLOT_COUNT: usize = 1 << SMALL_LONG_LOG;
/// The slots the short table has room for: a frame uses half of them, or all.
const SHORT_SLOT_COUNT: usize = 1 << 14;

/// The bits of a place in a slot; ten are left for the tag.
const PLACE_BITS: u32 = 22;
const PLACE_COUNT: u32 = 1 << PLACE_BITS;
/// An empty slot holds 0: no position has that place.
const FIRST_PLACE: u32 = 1;
/// The places a frame is given. A frame that is longer, its window small, starts again with empty
/// tables after as many bytes: always the same ones, whatever the frames before it.
const PLACES_OF_A_FRAME: u32 = 1 << 20;

/// The slots of small frames, kept from frame to frame by a compressor.
#[derive(Debug, Default)]
pub(crate) struct SmallTables {
    short: Vec<u32>,
    long: Vec<u32>,
    /// After the places of every slot filled.
    next_place: u32,
}

/// Where the places of a frame are.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FramePlaces {
    /// The place of the first byte of the buffer, counted modulo `2^32`: it is before 0 when that
    /// byte has none.
    first: u32,
    /// After the last place the frame can use.
    end: u32,
}

/// The slots of both tables, short then long.
pub(crate) type SmallSlots<'tables> = (
    &'tables mut [u32; SHORT_SLOT_COUNT],
    &'tables mut [u32; LONG_SLOT_COUNT],
);

impl SmallTables {
    /// The places of a new frame, after those of the frames before it.
    pub(crate) fn start_frame(&mut self) -> FramePlaces {
        let has_slots = !self.long.is_empty();
        if !has_slots || self.next_place > PLACE_COUNT - PLACES_OF_A_FRAME {
            self.empty();
        }
        FramePlaces {
            first: self.next_place,
            end: self.next_place + PLACES_OF_A_FRAME,
        }
    }

    /// The places of a new frame whose buffer starts with `history_bytes` that need none: the frame's
    /// first byte has the first place.
    pub(crate) fn start_frame_after(&mut self, history_bytes: usize) -> FramePlaces {
        let places = self.start_frame();
        FramePlaces {
            first: places.first.wrapping_sub(on_32_bits(history_bytes)),
            ..places
        }
    }

    /// Both tables, with room for the positions of `searched`, which follow those searched before.
    pub(crate) fn slots_for(
        &mut self,
        searched: &Range<usize>,
        places: &mut FramePlaces,
    ) -> Option<SmallSlots<'_>> {
        if places.place_of(searched.end) > places.end {
            self.empty();
            *places = FramePlaces {
                first: FIRST_PLACE.wrapping_sub(on_32_bits(searched.start)),
                end: FIRST_PLACE + PLACES_OF_A_FRAME,
            };
        }
        self.next_place = places.place_of(searched.end);
        Some((self.short.first_chunk_mut()?, self.long.first_chunk_mut()?))
    }

    fn empty(&mut self) {
        self.short.clear();
        self.short.resize(SHORT_SLOT_COUNT, 0);
        self.long.clear();
        self.long.resize(LONG_SLOT_COUNT, 0);
        self.next_place = FIRST_PLACE;
    }
}

impl FramePlaces {
    /// The place of `position` in the buffer.
    fn place_of(self, position: usize) -> u32 {
        self.first.wrapping_add(on_32_bits(position))
    }

    /// The place of the first byte of the buffer: added to a position, it gives the position's.
    pub(crate) fn first(self) -> usize {
        usize::try_from(self.first).unwrap_or(0)
    }

    /// Follows a buffer that loses its first `removed_bytes` bytes: the others keep their places.
    pub(crate) fn slide(&mut self, removed_bytes: usize) {
        self.first = self.first.wrapping_add(on_32_bits(removed_bytes));
    }
}

/// One of the tables: `2^SLOT_LOG` slots for the first `KEY_BYTES` bytes of each position.
pub(crate) struct SmallTable<
    'slots,
    const SLOT_COUNT: usize,
    const SLOT_LOG: u32,
    const KEY_BYTES: u32,
> {
    slots: &'slots mut [u32; SLOT_COUNT],
}

pub(crate) type SmallShortTable<'slots, const SLOT_LOG: u32, const KEY_BYTES: u32> =
    SmallTable<'slots, SHORT_SLOT_COUNT, SLOT_LOG, KEY_BYTES>;
pub(crate) type SmallLongTable<'slots> = SmallTable<'slots, LONG_SLOT_COUNT, SMALL_LONG_LOG, 8>;

impl<'slots, const SLOT_COUNT: usize, const SLOT_LOG: u32, const KEY_BYTES: u32>
    SmallTable<'slots, SLOT_COUNT, SLOT_LOG, KEY_BYTES>
{
    /// Multiplies a word whose first bytes only are its key: the product leaves the others out.
    const WORD_MULTIPLIER: u64 = HASH_MULTIPLIER << (u64::BITS - u8::BITS * KEY_BYTES);
    /// The bits of a slot above its place.
    const TAG_MASK: u32 = !(PLACE_COUNT - 1);

    pub(crate) fn new(slots: &'slots mut [u32; SLOT_COUNT]) -> Self {
        SmallTable { slots }
    }
}

impl<const SLOT_COUNT: usize, const SLOT_LOG: u32, const KEY_BYTES: u32> KeyedTable
    for SmallTable<'_, SLOT_COUNT, SLOT_LOG, KEY_BYTES>
{
    #[expect(
        clippy::inline_always,
        reason = "inlined into the search, whose registers it shares"
    )]
    #[inline(always)]
    fn swap(&mut self, key: u64, place: usize) -> Option<usize> {
        let product = key.wrapping_mul(Self::WORD_MULTIPLIER);
        let tag = low_bits(product >> (u32::BITS - SLOT_LOG)) & Self::TAG_MASK;
        let entry = tag | (on_32_bits(place) & !Self::TAG_MASK);
        let index = usize::try_from(product >> (u64::BITS - SLOT_LOG)).unwrap_or(0);
        let slot = self.slots.get_mut(index & (SLOT_COUNT - 1))?;
        let previous = core::mem::replace(slot, entry);
        usize::try_from(entry.wrapping_sub(previous)).ok()
    }

    /// The tables know their key and their size.
    #[expect(
        clippy::inline_always,
        reason = "inlined into the search, whose registers it shares"
    )]
    #[inline(always)]
    fn swap_word(&mut self, word: u64, place: usize, _: Option<u32>) -> Option<usize> {
        self.swap(word, place)
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod tests {
    use super::{
        FramePlaces, LARGEST_SMALL_WINDOW_BYTES, PLACE_COUNT, PLACES_OF_A_FRAME, SmallLongTable,
        SmallTable, SmallTables,
    };
    use crate::position_table::KeyedTable as _;

    /// Well-mixed keys, one per index (`SplitMix64`'s output function).
    fn key(index: usize) -> u64 {
        let mut mixed = (index as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^ (mixed >> 31)
    }

    /// The distances the long table gives for the keys of a frame, each put at its index.
    fn distances(
        tables: &mut SmallTables,
        places: &mut FramePlaces,
        keys: &[(usize, u64)],
    ) -> Vec<usize> {
        let end = keys.iter().map(|(position, _)| position + 1).max().unwrap();
        let (_, long_slots) = tables.slots_for(&(0..end), places).unwrap();
        let mut table: SmallLongTable<'_> = SmallTable::new(long_slots);
        let first_place = places.first();
        let swap = |(position, key): &(usize, u64)| {
            table
                .swap(*key, position.wrapping_add(first_place))
                .unwrap()
        };
        keys.iter().map(swap).collect()
    }

    #[test]
    fn passing_a_position_comes_back_as_its_distance() {
        let mut tables = SmallTables::default();
        for _ in 0..3 {
            let mut places = tables.start_frame();
            let keys = [(100, key(1)), (130, key(1)), (32_000, key(1))];
            let found = distances(&mut tables, &mut places, &keys);
            assert_eq!(found.get(1..), Some(&[30, 31_870][..]));
        }
    }

    /// Another key in the same slot: only the tags tell them apart, but for one in a thousand.
    #[test]
    fn breaking_another_keys_position_is_past_every_window() {
        let mut tables = SmallTables::default();
        let mut places = tables.start_frame();
        let keys: Vec<(usize, u64)> = (0..32_000).map(|index| (index, key(index))).collect();
        let found = distances(&mut tables, &mut places, &keys);
        let reached = found
            .iter()
            .filter(|distance| **distance <= LARGEST_SMALL_WINDOW_BYTES);
        let reached_count = reached.count();
        assert!((1..80).contains(&reached_count), "{reached_count}");
    }

    /// The same keys at the same positions, frame after frame, until the places have started again:
    /// each distance goes past the start of the frame.
    #[test]
    fn breaking_a_position_of_an_earlier_frame_is_before_the_start_of_this_one() {
        let mut tables = SmallTables::default();
        for frame in 0..1_000 {
            let length = 1 + (frame * 997) % 9_000;
            let mut places = tables.start_frame();
            let keys: Vec<(usize, u64)> = (0..length)
                .step_by(1 + length / 40)
                .map(|index| (index, key(index)))
                .collect();
            let found = distances(&mut tables, &mut places, &keys);
            for ((position, _), distance) in keys.iter().zip(found) {
                assert!(distance > *position, "frame {frame}, position {position}");
            }
        }
    }

    /// An empty slot is before the start of the first frame, for a key whose tag is 0 too.
    #[test]
    fn neutral_an_empty_slot_names_no_position() {
        let mut tables = SmallTables::default();
        let mut places = tables.start_frame();
        let found = distances(&mut tables, &mut places, &[(0, 0), (6, 0)]);
        assert_eq!(found, [1, 6]);
    }

    /// A buffer that lost its first bytes: the positions left are as far back as before.
    #[test]
    fn inverse_a_slid_buffer_keeps_its_distances() {
        let mut tables = SmallTables {
            next_place: 1_000,
            ..SmallTables::default()
        };
        let mut places = tables.start_frame();
        distances(&mut tables, &mut places, &[(9_000, key(1))]);
        places.slide(8_500);
        let found = distances(&mut tables, &mut places, &[(700, key(1))]);
        assert_eq!(found, [200]);
    }

    /// Places run out: the next frame, or the next block of a frame too long, starts with empty
    /// tables.
    #[test]
    fn derived_the_tables_are_emptied_before_their_places_run_out() {
        let mut tables = SmallTables::default();
        tables.start_frame();
        tables.next_place = PLACE_COUNT - PLACES_OF_A_FRAME;
        assert_eq!(tables.start_frame().first(), 3 << 20);
        // The next frames are given the places of what the frames before left.
        tables.next_place += 1;
        tables.short.fill(7);
        tables.long.fill(7);
        assert_eq!(tables.start_frame().first(), 1);
        let mut slots = tables.short.iter().chain(&tables.long);
        assert!(slots.all(|slot| *slot == 0));

        tables.next_place = 77;
        let mut places = tables.start_frame();
        let frame_end = 1 << 20;
        tables.slots_for(&(0..frame_end), &mut places).unwrap();
        assert_eq!(places.first(), 77);
        let block = frame_end..frame_end + 10;
        tables.slots_for(&block, &mut places).unwrap();
        assert_eq!(places.place_of(frame_end), 1);
        assert_eq!(tables.next_place, 11);
    }
}
