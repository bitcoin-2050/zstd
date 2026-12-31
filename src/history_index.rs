// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! A dictionary's content indexed once for all the frames compressed with it.
//!
//! A frame starts with the dictionary's content in its finder, and indexing it takes far longer
//! than compressing the short message that follows. What the first frame indexed is therefore kept
//! with the dictionary, and copied for the next ones: each writes the bytes it would have written
//! after indexing the content itself.
//!
//! Only what no byte of a frame can change is kept. The fast finder reads nothing past the block
//! it parses: all its tables are kept. Rows place a position by the few bytes it starts with, a
//! binary tree by the bytes after it, up to its stopping length: the last positions of the content
//! wait for each frame's first bytes.

use alloc::vec::Vec;
use core::fmt;

use crate::dictionary_table::{DictionaryTables, LARGEST_ATTACHED_BYTES};
use crate::fast_match_finder::{FastMatchFinder, FastParameters, HashTables, UsedBuckets};
use crate::level_parameters::LevelParameters;
use crate::match_finder::BlockParse;
use crate::match_length::WORD_BYTES;
use crate::sequences::INITIAL_REPEAT_OFFSETS;
use crate::shared::{Arc, Held, Lock};
use crate::short_matches::short_buckets;
use crate::strategy_parser::{IndexedHistory, StrategyParser, StrategyTables};
use crate::table_search::{
    SearchTables, ShortTable, ShortTableChoice, TableFinder, TableIndex, TableParameters,
};

/// Indexes of a kind kept with a dictionary: the sizes of its messages, and the levels they are
/// compressed at, may ask for tables of several sizes. The oldest leaves first.
const MOST_KEPT_INDEXES: usize = 4;
/// History is indexed by the fast finder one largest block at a time, as its blocks
/// are parsed.
const HISTORY_INDEXING_STEP_BYTES: usize = 128 * 1024;

/// The last indexes made, each with what it was made for.
struct LastMade<Key, Index> {
    entries: Lock<Vec<(Key, Arc<Index>)>>,
}

impl<Key: Copy + PartialEq, Index> LastMade<Key, Index> {
    fn entries(&self) -> Held<'_, Vec<(Key, Arc<Index>)>> {
        self.entries.hold()
    }

    fn find(&self, key: &Key) -> Option<Arc<Index>> {
        let entries = self.entries();
        let (_, index) = entries.iter().find(|(made_for, _)| made_for == key)?;
        Some(Arc::clone(index))
    }

    fn find_or_make(&self, key: Key, make: impl FnOnce() -> Index) -> Arc<Index> {
        if let Some(index) = self.find(&key) {
            return index;
        }
        let index = Arc::new(make());
        self.keep_shared(key, Arc::clone(&index));
        index
    }

    fn keep(&self, key: Key, index: Index) {
        self.keep_shared(key, Arc::new(index));
    }

    fn keep_shared(&self, key: Key, index: Arc<Index>) {
        let mut entries = self.entries();
        let is_kept_already = entries.iter().any(|(made_for, _)| *made_for == key);
        if is_kept_already {
            // Another thread made the same meanwhile.
            return;
        }
        if entries.len() == MOST_KEPT_INDEXES {
            entries.remove(0);
        }
        entries.push((key, index));
    }
}

impl<Key, Index> Default for LastMade<Key, Index> {
    fn default() -> Self {
        LastMade {
            entries: Lock::new(Vec::new()),
        }
    }
}

impl<Key: Copy + PartialEq, Index> Clone for LastMade<Key, Index> {
    fn clone(&self) -> Self {
        LastMade {
            entries: Lock::new(self.entries().clone()),
        }
    }
}

/// What the index of rows or of a tree depends on besides the history: every parameter, and the
/// size of the table of short matches, the only one that follows the window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StrategyKey {
    parameters: LevelParameters,
    short_buckets: usize,
}

/// What tables attached to a short message are made with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AttachedKey {
    short_table: ShortTable,
    has_long_table: bool,
}

/// The indexes kept with a dictionary. They change no byte of what is written: two dictionaries
/// are equal whatever each keeps.
#[derive(Clone, Default)]
pub(crate) struct KeptIndexes {
    /// By their parameters, the window left out.
    hash_tables: LastMade<FastParameters, UsedBuckets>,
    /// Those of levels 1, 3 and 4, by the same.
    tables: LastMade<TableParameters, TableIndex>,
    /// The dictionary's own tables, looked up beside a short message's.
    attached: LastMade<AttachedKey, DictionaryTables>,
    /// Rows and trees, for the levels above the fast ones.
    strategies: LastMade<StrategyKey, IndexedHistory>,
}

impl fmt::Debug for KeptIndexes {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("KeptIndexes")
            .field("hash_tables", &self.hash_tables.entries().len())
            .field("tables", &self.tables.entries().len())
            .field("attached", &self.attached.entries().len())
            .field("strategies", &self.strategies.entries().len())
            .finish()
    }
}

impl PartialEq for KeptIndexes {
    fn eq(&self, _other: &KeptIndexes) -> bool {
        true
    }
}

impl Eq for KeptIndexes {}

/// The history a frame's buffer starts with, and the indexes kept of it.
#[derive(Clone, Copy)]
pub(crate) struct History<'frame> {
    /// The history, then the frame's content.
    pub(crate) buffer: &'frame [u8],
    /// How many bytes at the start of `buffer` are history.
    pub(crate) bytes: usize,
    pub(crate) kept: &'frame KeptIndexes,
}

impl<'frame> History<'frame> {
    /// Whether an index may serve another frame: within a window smaller than the history,
    /// which matches are found depends on the window.
    fn can_be_kept(&self, window_bytes: usize) -> bool {
        self.bytes > 0 && window_bytes >= self.bytes
    }

    /// The fast finder of the frame, its tables as parsing the history leaves them.
    pub(crate) fn fast_finder(
        &self,
        parameters: FastParameters,
        tables: HashTables,
    ) -> FastMatchFinder<'frame> {
        let key = FastParameters {
            window_bytes: 0,
            ..parameters
        };
        let can_be_kept = self.can_be_kept(parameters.window_bytes);
        if can_be_kept && let Some(index) = self.kept.hash_tables.find(&key) {
            return FastMatchFinder::with_buckets(self.buffer, parameters, tables, &index);
        }
        let mut finder = FastMatchFinder::with_tables(self.buffer, parameters, tables);
        self.parse_history(|start, end, offsets, parse| {
            finder.parse_block_into(start, end, offsets, parse);
        });
        if can_be_kept {
            self.kept.hash_tables.keep(key, finder.used_buckets());
        }
        finder
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    /// The search over tables for the frame, as parsing the history leaves them.
    pub(crate) fn table_finder(
        &self,
        parameters: TableParameters,
        tables: SearchTables,
    ) -> TableFinder<'frame> {
        let key = TableParameters {
            window_bytes: 0,
            ..parameters
        };
        let can_be_kept = self.can_be_kept(parameters.window_bytes);
        if can_be_kept && let Some(index) = self.kept.tables.find(&key) {
            return TableFinder::with_index(self.buffer, parameters, tables, &index);
        }
        if self.bytes == 0 {
            // An empty dictionary changes nothing of the frame.
            return TableFinder::with_tables(self.buffer, parameters, tables);
        }
        let mut finder = TableFinder::before_dictionary(self.buffer, parameters, tables);
        self.parse_history(|start, end, offsets, parse| {
            finder.parse_dictionary_into(start, end, offsets, parse);
        });
        if can_be_kept {
            self.kept.tables.keep(key, finder.index());
        }
        finder
    }

    /// The search of a short message beside the tables of the history, which are made once; none when
    /// the history is not a dictionary of a usual size.
    pub(crate) fn attached_finder(
        &self,
        parameters: TableParameters,
        tables: &mut SearchTables,
    ) -> Option<TableFinder<'frame>> {
        let has_usual_size = (WORD_BYTES..=LARGEST_ATTACHED_BYTES).contains(&self.bytes);
        let ShortTableChoice::OfSmallFrame(short_table) = parameters.short_table else {
            return None;
        };
        if !has_usual_size {
            return None;
        }
        let key = AttachedKey {
            short_table,
            has_long_table: parameters.long_log.is_some(),
        };
        let dictionary = self
            .kept
            .attached
            .find_or_make(key, || self.attached_tables(key));
        Some(TableFinder::beside_dictionary(
            self.buffer,
            parameters,
            core::mem::take(tables),
            dictionary,
            self.bytes,
        ))
    }

    fn attached_tables(&self, key: AttachedKey) -> DictionaryTables {
        #[cfg(test)]
        histories_indexed::add_one();
        let content = self.buffer.get(..self.bytes).unwrap_or_default();
        DictionaryTables::built_from(content, key.short_table, key.has_long_table)
    }

    /// Indexes the history as parsing it block by block does, its sequences thrown away.
    fn parse_history(
        &self,
        mut parse_block: impl FnMut(usize, usize, &mut [u32; 3], &mut BlockParse),
    ) {
        #[cfg(test)]
        histories_indexed::add_one();
        let mut discarded_offsets = INITIAL_REPEAT_OFFSETS;
        let mut discarded_parse = BlockParse::default();
        let mut start = 0;
        while start < self.bytes {
            let end = self.bytes.min(start + HISTORY_INDEXING_STEP_BYTES);
            parse_block(start, end, &mut discarded_offsets, &mut discarded_parse);
            start = end;
        }
    }

    /// The parser of the frame above the fast levels, the history indexed.
    pub(crate) fn strategy_parser(
        &self,
        parameters: LevelParameters,
        window_bytes: usize,
        tables: StrategyTables,
    ) -> StrategyParser<'frame> {
        let key = StrategyKey {
            parameters,
            short_buckets: short_buckets(window_bytes),
        };
        let can_be_kept = self.can_be_kept(window_bytes);
        if can_be_kept && let Some(index) = self.kept.strategies.find(&key) {
            let mut parser = StrategyParser::with_indexed_history(
                self.buffer,
                parameters,
                window_bytes,
                tables,
                &index,
            );
            parser.index_history(self.bytes);
            return parser;
        }
        #[cfg(test)]
        histories_indexed::add_one();
        let mut parser = StrategyParser::new(self.buffer, parameters, window_bytes, tables);
        if can_be_kept && let Some(index) = parser.index_settled_history(self.bytes) {
            self.kept.strategies.keep(key, index);
        }
        parser.index_history(self.bytes);
        parser
    }
}

/// How many histories this thread indexed from their first byte, for the tests of what a
/// dictionary keeps.
#[cfg(test)]
pub(crate) mod histories_indexed {
    use core::cell::Cell;

    thread_local! {
        static COUNT: Cell<usize> = const { Cell::new(0) };
    }

    pub(crate) fn add_one() {
        COUNT.set(COUNT.get() + 1);
    }

    pub(crate) fn count() -> usize {
        COUNT.get()
    }
}

/// The search of tables after a dictionary.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "a failure is the test failure, with its location"
)]
mod table_search_tests {
    use super::{History, KeptIndexes};
    use crate::match_finder::BlockParse;
    use crate::sequences::INITIAL_REPEAT_OFFSETS;
    use crate::sequences_encode::EncodedSequence;
    use crate::table_search::{
        LARGEST_SHORT_LOG, LooksOn, SearchTables, ShortTableChoice, SupplyTables, TableParameters,
    };

    const PARAMETERS: TableParameters = TableParameters {
        window_bytes: 1 << 20,
        long_log: Some(18),
        short_table: ShortTableChoice::BySupply {
            tables: &SupplyTables::BESIDE_A_LONG_TABLE,
            largest_log: LARGEST_SHORT_LOG,
        },
        looks_on: LooksOn::FromShortMatches,
    };
    /// Six bytes, that only the short table finds.
    const NAME: &[u8] = b"<name>";
    const DICTIONARY_BYTES: usize = 40_000;

    /// A name, lines full of repeats, then a message that holds the name.
    fn dictionary_then_message() -> Vec<u8> {
        let mut buffer = NAME.to_vec();
        let mut line_number = 0;
        while buffer.len() < DICTIONARY_BYTES {
            buffer.extend_from_slice(format!("line {line_number}, ").as_bytes());
            line_number += 1;
        }
        buffer.truncate(DICTIONARY_BYTES);
        buffer.extend_from_slice(b"\x01\x92\x83\x74\x65");
        buffer.extend_from_slice(NAME);
        buffer.extend_from_slice(b"\x56\x47\x38\x29\x10\xAB\xBC\xCD\xDE\xEF\xF0\x0F");
        buffer
    }

    /// The sequences of the message, with what `kept` holds of the dictionary.
    fn message_sequences(buffer: &[u8], kept: &KeptIndexes) -> Vec<EncodedSequence> {
        let history = History {
            buffer,
            bytes: DICTIONARY_BYTES,
            kept,
        };
        let mut finder = history.table_finder(PARAMETERS, SearchTables::default());
        let mut offsets = INITIAL_REPEAT_OFFSETS;
        let mut parse = BlockParse::default();
        finder.parse_block_into(DICTIONARY_BYTES, buffer.len(), &mut offsets, &mut parse);
        parse.sequences
    }

    /// The dictionary's own repeats do not choose the table of the message: its first bytes are
    /// still there to find.
    #[test]
    fn passing_a_message_finds_the_short_matches_of_the_whole_dictionary() {
        let sequences = message_sequences(&dictionary_then_message(), &KeptIndexes::default());
        let expected = EncodedSequence {
            literals_length: 5,
            match_length: 6,
            offset_value: u32::try_from(DICTIONARY_BYTES + 5 + 3).unwrap(),
        };
        assert_eq!(sequences, [expected]);
    }

    #[test]
    fn neutral_an_index_kept_from_another_frame_changes_nothing() {
        let buffer = dictionary_then_message();
        let kept = KeptIndexes::default();
        let from_the_dictionary = message_sequences(&buffer, &kept);
        assert_eq!(kept.tables.entries().len(), 1);
        assert_eq!(message_sequences(&buffer, &kept), from_the_dictionary);
    }
}
