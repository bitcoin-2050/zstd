// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! A dictionary's positions, looked up beside those of a short message.
//!
//! A message is compressed in a few thousand cycles, and tables that hold a whole dictionary take ten
//! times more to copy. They are therefore never written: a message has the tables of small frames
//! (`small_tables`) for its own positions, and a search asks the dictionary's where the message itself
//! has nothing. The C library does the same for short inputs, which it calls attaching a dictionary
//! (zstd 1.5.7, `lib/compress/zstd_compress.c`, `ZSTD_shouldAttachDict`).

use alloc::vec;
use alloc::vec::Vec;

use crate::bits::on_32_bits;
use crate::match_length::{WORD_BYTES, word_at};
use crate::position_table::{HASH_MULTIPLIER, KeyedTable, low_bits};
use crate::table_search::{LONG_KEY_BYTES, ShortTable};

/// The bits of a position in a slot; ten are left for the tag.
const POSITION_BITS: u32 = 22;
const TAG_MASK: u32 = !((1 << POSITION_BITS) - 1);
/// The largest content attached: its positions and those of a short message have the bits above.
pub(crate) const LARGEST_ATTACHED_BYTES: usize = 1 << (POSITION_BITS - 1);
/// The most slots of a dictionary's only table, in bits of index: 128 KiB, for the first cache. With four
/// times more, messages of 300 to 1 000 bytes take 6 to 12 % more time at levels -7 and 1, to be 2 to 6 %
/// smaller.
pub(crate) const LARGEST_LOG_ALONE: u32 = 15;
/// The most slots of each of two tables: 512 KiB.
pub(crate) const LARGEST_LOG_OF_TWO: u32 = 17;
const SMALLEST_LOG: u32 = 10;

/// The last position of each key in a dictionary's content.
#[derive(Debug)]
pub(crate) struct DictionaryTable {
    slots: Vec<u32>,
    slot_log: u32,
}

/// The tables of one search in a dictionary: by the first bytes of each position, and by eight of them
/// for the searches that have two.
#[derive(Debug)]
pub(crate) struct DictionaryTables {
    pub(crate) short: DictionaryTable,
    pub(crate) long: Option<DictionaryTable>,
}

impl DictionaryTables {
    /// The tables of `content`: the short one, with the key of `short_table` and its slots at most, and a
    /// long one if asked for.
    pub(crate) fn built_from(
        content: &[u8],
        short_table: ShortTable,
        has_long_table: bool,
    ) -> DictionaryTables {
        let ShortTable { log, key_bytes } = short_table;
        let build_long =
            || DictionaryTable::built_from(content, LONG_KEY_BYTES, LARGEST_LOG_OF_TWO);
        DictionaryTables {
            short: DictionaryTable::built_from(content, key_bytes, log),
            long: has_long_table.then(build_long),
        }
    }
}

impl DictionaryTable {
    /// The table of `content`, keyed on `key_bytes` bytes, 1 to 8, of `2^largest_log` slots at most.
    fn built_from(content: &[u8], key_bytes: u32, largest_log: u32) -> DictionaryTable {
        let content_log = content.len().max(1).next_power_of_two().ilog2();
        let slot_log = content_log.clamp(SMALLEST_LOG, largest_log);
        let mut slots = vec![0; 1 << slot_log];
        let word_multiplier = HASH_MULTIPLIER << (u64::BITS - u8::BITS * key_bytes);
        for position in 0..(content.len() + 1).saturating_sub(WORD_BYTES) {
            let Some(word) = word_at(content, position) else {
                break;
            };
            let place = PlaceInSlots::named_by(word.wrapping_mul(word_multiplier), slot_log);
            if let Some(slot) = slots.get_mut(place.index) {
                *slot = place.tag | on_32_bits(position);
            }
        }
        DictionaryTable { slots, slot_log }
    }
}

/// Where the product of a key goes: its highest bits name the slot, the next ones are its tag.
struct PlaceInSlots {
    index: usize,
    tag: u32,
}

impl DictionaryTable {
    /// How many slots it has.
    pub(crate) fn slot_count(&self) -> usize {
        self.slots.len()
    }
}

impl PlaceInSlots {
    #[expect(
        clippy::inline_always,
        reason = "inlined into the search, whose registers it shares"
    )]
    #[inline(always)]
    fn named_by(product: u64, slot_log: u32) -> PlaceInSlots {
        let index = product.wrapping_shr(u64::BITS - slot_log);
        PlaceInSlots {
            index: usize::try_from(index).unwrap_or(0),
            tag: low_bits(product.wrapping_shr(u32::BITS - slot_log)) & TAG_MASK,
        }
    }
}

/// Where the content and the message are, among the places of small frames.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AttachedPlaces {
    /// The place of the first byte of the dictionary's content, modulo `2^32`.
    pub(crate) content: u32,
    /// The place of the first byte of the message.
    pub(crate) message: u32,
}

/// The table of a message, then the dictionary's. The search of a dictionary of the usual length knows how
/// many slots it has when it is compiled, `SLOT_COUNT`: a position takes a fifth fewer instructions.
pub(crate) struct AttachedTable<
    'tables,
    Own,
    const KEY_BYTES: u32,
    const SLOT_COUNT: usize = ANY_SLOT_COUNT,
> {
    own: Own,
    /// The dictionary's slots, and the bits of their index.
    slots: &'tables [u32],
    slot_log: u32,
    /// The same slots, where their count is known.
    counted_slots: &'tables [u32; SLOT_COUNT],
    places: AttachedPlaces,
}

/// In the place of a count known to the compiler.
pub(crate) const ANY_SLOT_COUNT: usize = 0;

#[cfg(test)]
impl<'tables, Own, const KEY_BYTES: u32> AttachedTable<'tables, Own, KEY_BYTES> {
    /// For a dictionary of any number of slots.
    pub(crate) fn new(
        own: Own,
        dictionary: &'tables DictionaryTable,
        places: AttachedPlaces,
    ) -> Self {
        AttachedTable {
            own,
            slots: &dictionary.slots,
            slot_log: dictionary.slot_log,
            counted_slots: &[],
            places,
        }
    }
}

impl<'tables, Own, const KEY_BYTES: u32, const SLOT_COUNT: usize>
    AttachedTable<'tables, Own, KEY_BYTES, SLOT_COUNT>
{
    /// The bits of the index of `SLOT_COUNT` slots, a power of two.
    const SLOT_LOG: u32 = if SLOT_COUNT == ANY_SLOT_COUNT {
        0
    } else {
        SLOT_COUNT.ilog2()
    };

    /// The tables, for a dictionary of `SLOT_COUNT` slots, or of any count; none for another.
    pub(crate) fn of_slot_count(
        own: Own,
        dictionary: &'tables DictionaryTable,
        places: AttachedPlaces,
    ) -> Option<Self> {
        if SLOT_COUNT != ANY_SLOT_COUNT && SLOT_COUNT != dictionary.slots.len() {
            return None;
        }
        Some(AttachedTable {
            own,
            slots: &dictionary.slots,
            slot_log: dictionary.slot_log,
            counted_slots: dictionary.slots.first_chunk()?,
            places,
        })
    }

    /// The dictionary's slot for a key's `product`, and its tag.
    #[expect(
        clippy::inline_always,
        reason = "inlined into the search, whose registers it shares"
    )]
    #[inline(always)]
    fn dictionary_slot(&self, product: u64) -> Option<(u32, u32)> {
        if SLOT_COUNT == ANY_SLOT_COUNT {
            let place = PlaceInSlots::named_by(product, self.slot_log);
            return Some((*self.slots.get(place.index)?, place.tag));
        }
        let place = PlaceInSlots::named_by(product, Self::SLOT_LOG);
        let slot = self.counted_slots.get(place.index & (SLOT_COUNT - 1))?;
        Some((*slot, place.tag))
    }
}

impl<Own: KeyedTable, const KEY_BYTES: u32, const SLOT_COUNT: usize> KeyedTable
    for AttachedTable<'_, Own, KEY_BYTES, SLOT_COUNT>
{
    const IS_IN_REACH: bool = true;

    /// The distance to the last position of the message with this key, or else to the last one of the
    /// dictionary. A slot of the message's table that another message filled is before its start.
    #[expect(
        clippy::inline_always,
        reason = "inlined into the search, whose registers it shares"
    )]
    #[inline(always)]
    fn swap(&mut self, key: u64, place: usize) -> Option<usize> {
        let place_on_32_bits = on_32_bits(place);
        let bytes_before = place_on_32_bits.wrapping_sub(self.places.message);
        let distance = self.own.swap(key, place)?;
        if on_32_bits(distance).wrapping_sub(1) < bytes_before {
            return Some(distance);
        }
        let product = key.wrapping_mul(HASH_MULTIPLIER << (u64::BITS - u8::BITS * KEY_BYTES));
        let (previous, tag) = self.dictionary_slot(product)?;
        let position = place_on_32_bits.wrapping_sub(self.places.content);
        // Another tag makes the distance larger than any window.
        usize::try_from((tag | position).wrapping_sub(previous)).ok()
    }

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
        AttachedPlaces, AttachedTable, DictionaryTable, DictionaryTables, LARGEST_ATTACHED_BYTES,
        LARGEST_LOG_OF_TWO, SMALLEST_LOG,
    };
    use crate::bits::on_32_bits;
    use crate::match_length::word_at;
    use crate::position_table::KeyedTable as _;
    use crate::small_tables::{SmallShortTable, SmallTable, SmallTables};
    use crate::table_search::ShortTable;

    const KEY_BYTES: u32 = 7;

    /// Well-mixed bytes (`SplitMix64`'s output function).
    fn drawn(seed: u64, length: usize) -> Vec<u8> {
        let word = |index: u64| {
            let mut mixed = (seed * 1_000_003 + index + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            (mixed ^ (mixed >> 31)).to_le_bytes()
        };
        (0..).flat_map(word).take(length).collect()
    }

    /// The distances found from each of `positions` of `content` then `message`, in turn, with tables
    /// other messages have used.
    fn distances(
        tables: &mut SmallTables,
        content: &[u8],
        message: &[u8],
        positions: &[usize],
    ) -> Vec<usize> {
        let dictionary = DictionaryTable::built_from(content, KEY_BYTES, LARGEST_LOG_OF_TWO);
        let input = [content, message].concat();
        let mut frame_places = tables.start_frame_after(content.len());
        let first_place = frame_places.first();
        let searched = content.len()..input.len();
        let (short_slots, _) = tables.slots_for(&searched, &mut frame_places).unwrap();
        let own: SmallShortTable<'_, 12, KEY_BYTES> = SmallTable::new(short_slots);
        let places = AttachedPlaces {
            content: on_32_bits(first_place),
            message: on_32_bits(first_place).wrapping_add(on_32_bits(content.len())),
        };
        let mut table: AttachedTable<'_, _, KEY_BYTES> =
            AttachedTable::new(own, &dictionary, places);
        let look = |position: &usize| {
            let word = word_at(&input, *position).unwrap();
            table
                .swap(word, position.wrapping_add(first_place))
                .unwrap()
        };
        positions.iter().map(look).collect()
    }

    /// The last of the two places a key has in the dictionary.
    #[test]
    fn passing_a_message_finds_the_last_position_of_its_key_in_the_dictionary() {
        let word = drawn(1, 8);
        let content = [
            &drawn(2, 500)[..],
            &word,
            &drawn(3, 300),
            &word,
            &drawn(4, 92),
        ]
        .concat();
        let found = distances(
            &mut SmallTables::default(),
            &content,
            &word,
            &[content.len()],
        );
        assert_eq!(found, [100]);
    }

    /// Keys the dictionary does not have: their slots hold others, whose tags differ but for one in a
    /// thousand.
    #[test]
    fn breaking_another_keys_position_is_past_every_window() {
        let content = drawn(5, 100_000);
        let message = drawn(6, 20_000);
        let positions: Vec<usize> = (content.len()..content.len() + 19_990).collect();
        let found = distances(&mut SmallTables::default(), &content, &message, &positions);
        let reached = found.iter().filter(|distance| **distance <= 120_000);
        assert!((1..60).contains(&reached.count()));
    }

    /// The message before had the same key at the same place: the dictionary's is found all the same.
    #[test]
    fn neutral_the_message_before_hides_nothing_of_the_dictionary() {
        let word = drawn(1, 8);
        let content = [&word[..], &drawn(2, 92)].concat();
        let mut tables = SmallTables::default();
        for _ in 0..5 {
            let found = distances(&mut tables, &content, &word, &[content.len()]);
            assert_eq!(found, [100]);
        }
    }

    #[test]
    fn inverse_a_message_finds_itself_before_the_dictionary() {
        let word = drawn(1, 8);
        let content = [&word[..], &drawn(2, 92)].concat();
        let message = [&word[..], &drawn(3, 42), &word].concat();
        let positions = [content.len(), content.len() + 50];
        let found = distances(&mut SmallTables::default(), &content, &message, &positions);
        assert_eq!(found, [100, 50]);
    }

    /// A slot for each position or two, within the level's bounds; a content shorter than a word has no
    /// position to put there.
    #[test]
    fn derived_the_tables_follow_the_size_of_the_content() {
        let slot_log_of = |content_bytes: usize, largest_log: u32| {
            let short_table = ShortTable {
                log: largest_log,
                key_bytes: KEY_BYTES,
            };
            let content = drawn(9, content_bytes);
            let tables = DictionaryTables::built_from(&content, short_table, true);
            let long = tables.long.unwrap();
            assert_eq!(long.slots.len(), 1 << long.slot_log);
            (tables.short.slot_log, long.slot_log)
        };
        assert_eq!(slot_log_of(3, 14), (SMALLEST_LOG, SMALLEST_LOG));
        assert_eq!(slot_log_of(4_096, 14), (12, 12));
        assert_eq!(slot_log_of(4_097, 14), (13, 13));
        assert_eq!(slot_log_of(112_640, 14), (14, 17));
        assert_eq!(slot_log_of(LARGEST_ATTACHED_BYTES, 17), (17, 17));
    }
}
