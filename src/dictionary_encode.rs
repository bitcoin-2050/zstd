// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! A dictionary prepared for the encoder (the role of the C library's `ZSTD_CDict`,
//! `doc/zstd_manual.html` v1.6.0): its content, the history a frame starts from, indexed once
//! for all of them (`history_index`); its identifier, written in the frame header; and, for a formatted dictionary, its entropy
//! tables and repeat offsets turned into the encoder's, so that a frame's first block
//! can repeat them (`Treeless_Literals_Block`, `Repeat_Mode`: RFC 8878, 3.1.1.3.1.1 and
//! 3.1.1.3.2.1) and start from the dictionary's offsets (RFC 8878, 5).
//!
//! A dictionary comes from outside: only the tables an encoder can repeat safely are
//! kept. A literals table deeper than a frame's 11 bits, which a dictionary may have
//! (`doc/decompressor_permissive.md`: zstd v0.7 trained 12-bit codes), is not repeated:
//! our literals streams are written for 11 bits at most. Every other table is kept, and
//! a block repeats one only when it codes all the block's symbols.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::num::NonZeroU32;

use crate::dictionary::{Dictionary, DictionaryError};
use crate::dictionary_format::EntropyCounts;
use crate::encode::{Compressor, EncoderOptions, HistoryFrame};
use crate::fse::FseDecodeTable;
use crate::fse_encode::FseEncodeTable;
use crate::history_index::KeptIndexes;
use crate::huffman_encode::HuffmanEncodeTable;
use crate::optimal_parser::Statistics;
use crate::sequences_encode::{SequenceTablesState, StoredTable};
use crate::shared::Arc;

/// What an encoder keeps of a dictionary's content, at most: its end, which costs a match the least. The
/// tables of a finder number `2^32 - 1` bytes, those of a dictionary and of the frame after it.
pub(crate) const LARGEST_CONTENT_BYTES: usize = 1 << 31;

/// Whether frames name the dictionary they need (`zstd --no-dictID`; the C
/// library's `ZSTD_c_dictIDFlag`, `doc/zstd_manual.html` v1.6.0).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DictionaryIdOption {
    /// The frame header carries the identifier of a formatted dictionary (the
    /// reference's default); a raw-content dictionary has none to write.
    #[default]
    Written,
    /// The header names no dictionary: the decoder must know which one to use.
    Omitted,
}

/// A dictionary ready to compress with. Keep it for all the messages it serves: the first one
/// indexes its content, and the next ones start from what was indexed, a few megabytes kept with
/// the dictionary. Threads may share it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncoderDictionary {
    identifier: u32,
    /// Shared with the copies of the dictionary: a compressor knows by its address what it has
    /// already before its messages (`history_buffer`).
    content: Arc<Vec<u8>>,
    starting: StartingEntropy,
    identifier_in_frames: DictionaryIdOption,
    /// What the frames so far indexed of the content.
    kept_indexes: KeptIndexes,
}

/// What a frame compressed with a dictionary starts from, instead of no table and the
/// offsets 1, 4 and 8.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StartingEntropy {
    /// The literals table a first block may repeat.
    pub(crate) huffman: Option<Arc<HuffmanEncodeTable>>,
    /// The sequence tables a first block may repeat.
    pub(crate) tables: SequenceTablesState,
    /// The repeat offsets of the first sequence.
    pub(crate) repeat_offsets: [u32; 3],
    /// What a parse by prices takes the first block to be like: what these tables code best.
    pub(crate) statistics: Option<Statistics>,
}

impl EncoderDictionary {
    /// Prepares `dictionary` for the encoder.
    #[must_use]
    pub fn new(dictionary: &Dictionary) -> EncoderDictionary {
        let huffman = dictionary
            .huffman()
            .and_then(|table| HuffmanEncodeTable::from_code_lengths(table.code_lengths()))
            .map(Arc::new);
        let decode_tables = dictionary.tables();
        let tables = SequenceTablesState {
            literals_lengths: repeatable_table(decode_tables.literals_lengths.as_ref()),
            offsets: repeatable_table(decode_tables.offsets.as_ref()),
            match_lengths: repeatable_table(decode_tables.match_lengths.as_ref()),
        };
        EncoderDictionary {
            identifier: dictionary.identifier(),
            content: Arc::new(end_of(dictionary.content(), LARGEST_CONTENT_BYTES).to_vec()),
            starting: StartingEntropy {
                statistics: huffman
                    .as_deref()
                    .and_then(|tree| Statistics::of_tables(tree, &tables)),
                huffman,
                tables,
                repeat_offsets: dictionary.repeat_offsets(),
            },
            identifier_in_frames: DictionaryIdOption::Written,
            kept_indexes: KeptIndexes::default(),
        }
    }

    /// The same dictionary, its identifier written in frames or not.
    #[must_use]
    pub fn naming_in_frames(self, identifier_in_frames: DictionaryIdOption) -> EncoderDictionary {
        EncoderDictionary {
            identifier_in_frames,
            ..self
        }
    }

    /// Parses `bytes` (formatted or raw content, as [`Dictionary::parse`]) and prepares
    /// it.
    ///
    /// # Errors
    ///
    /// Any [`DictionaryError`] of a formatted dictionary.
    pub fn parse(bytes: &[u8]) -> Result<EncoderDictionary, DictionaryError> {
        let dictionary = Dictionary::parse(bytes)?;
        Ok(EncoderDictionary::new(&dictionary))
    }

    /// The identifier frames name; 0 for raw content, which frames never name.
    #[must_use]
    pub fn identifier(&self) -> u32 {
        self.identifier
    }

    /// The history placed before a frame's first byte: the dictionary's content, or its last 2 GiB.
    #[must_use]
    pub fn content(&self) -> &[u8] {
        &self.content
    }

    #[cfg(test)]
    pub(crate) fn starting_statistics(&self) -> Option<&Statistics> {
        self.starting.statistics.as_ref()
    }

    /// The identifier a frame header names: the formatted dictionary's, unless omitted.
    fn frame_identifier(&self) -> Option<NonZeroU32> {
        match self.identifier_in_frames {
            DictionaryIdOption::Written => NonZeroU32::new(self.identifier),
            DictionaryIdOption::Omitted => None,
        }
    }

    /// The frame to write in `buffer`: the dictionary's content, then the frame's.
    pub(crate) fn history_frame<'frame>(
        &'frame self,
        buffer: &'frame [u8],
    ) -> HistoryFrame<'frame> {
        HistoryFrame {
            buffer,
            history_bytes: self.content.len(),
            starting: &self.starting,
            dictionary_id: self.frame_identifier(),
            kept_indexes: &self.kept_indexes,
        }
    }
}

/// Compresses `input` into one frame with `dictionary` (the C library's
/// `ZSTD_compress_usingCDict`).
#[must_use]
pub fn compress_with_dictionary(
    input: &[u8],
    options: &EncoderOptions,
    dictionary: &EncoderDictionary,
) -> Vec<u8> {
    let mut frame = Vec::new();
    Compressor::new(*options).compress_with_dictionary_into(input, dictionary, &mut frame);
    frame
}

impl Compressor {
    /// Compresses `input` into one frame written to `frame` (cleared first) with
    /// `dictionary`: its content is the history the frame's matches may reach, its tables
    /// and repeat offsets those the first block starts from, and its identifier is named
    /// in the header unless omitted.
    pub fn compress_with_dictionary_into(
        &mut self,
        input: &[u8],
        dictionary: &EncoderDictionary,
        frame: &mut Vec<u8>,
    ) {
        // No statistics asked for: none given back.
        let _no_statistics = self.compress_message(input, dictionary, frame, None);
    }

    /// Compresses like [`Compressor::compress_with_dictionary_into`], and adds the
    /// frame's literals and sequence codes to `statistics`: what a trained dictionary's
    /// tables are built from (`dictionary_search::finalize`).
    pub(crate) fn compress_counting_into(
        &mut self,
        input: &[u8],
        dictionary: &EncoderDictionary,
        frame: &mut Vec<u8>,
        statistics: Box<EntropyCounts>,
    ) -> Box<EntropyCounts> {
        let given_back = self.compress_message(input, dictionary, frame, Some(statistics));
        given_back.unwrap_or_default()
    }

    fn compress_message(
        &mut self,
        input: &[u8],
        dictionary: &EncoderDictionary,
        frame: &mut Vec<u8>,
        statistics: Option<Box<EntropyCounts>>,
    ) -> Option<Box<EntropyCounts>> {
        let mut history_buffer = self.take_history_buffer();
        let buffer = history_buffer.history_then(&dictionary.content, input);
        let history_frame = dictionary.history_frame(buffer);
        let given_back = self.compress_after_history(&history_frame, frame, statistics);
        self.keep_history_buffer(history_buffer);
        given_back
    }
}

/// The last bytes of `content`, `most_bytes` at most.
fn end_of(content: &[u8], most_bytes: usize) -> &[u8] {
    let start = content.len().saturating_sub(most_bytes);
    content.get(start..).unwrap_or_default()
}

/// The encoder's form of a dictionary's FSE table.
fn repeatable_table(table: Option<&FseDecodeTable>) -> Option<StoredTable> {
    let distribution = table?.distribution()?;
    Some(StoredTable::Fse(Arc::new(
        FseEncodeTable::from_distribution(distribution),
    )))
}

#[cfg(test)]
mod tests {
    use super::{EncoderDictionary, end_of};
    use crate::dictionary::Dictionary;
    use crate::dictionary_format::{
        DictionaryTables, EntropyCounts, TableCoverage, write_formatted_dictionary,
    };
    use crate::sequences::INITIAL_REPEAT_OFFSETS;
    use crate::sequences_encode::SequenceTablesState;
    use std::num::NonZeroU32;

    fn counts() -> EntropyCounts {
        let mut counts = EntropyCounts::default();
        for (index, count) in counts.literals.iter_mut().enumerate().take(128) {
            *count = 10 + u32::try_from(index).unwrap();
        }
        counts.literals_lengths[..5].copy_from_slice(&[50, 40, 30, 20, 10]);
        counts.match_lengths[..5].copy_from_slice(&[50, 40, 30, 20, 10]);
        counts.offsets[..5].copy_from_slice(&[50, 40, 30, 20, 10]);
        counts
    }

    fn formatted(coverage: TableCoverage, repeat_offsets: [u32; 3]) -> Vec<u8> {
        let tables = DictionaryTables::from_counts(&counts(), coverage).unwrap();
        let content = b"formatted dictionary content, long enough for its offsets".to_vec();
        let identifier = NonZeroU32::new(60_000).unwrap();
        write_formatted_dictionary(identifier, &tables, repeat_offsets, &content).unwrap()
    }

    #[test]
    fn passing_a_formatted_dictionary_gives_every_table_and_its_offsets() {
        let prepared =
            EncoderDictionary::parse(&formatted(TableCoverage::EverySymbol, [2, 9, 30])).unwrap();
        let starting = &prepared.starting;
        assert_eq!(prepared.identifier(), 60_000);
        assert!(starting.huffman.is_some());
        assert!(starting.tables.literals_lengths.is_some());
        assert!(starting.tables.offsets.is_some());
        assert!(starting.tables.match_lengths.is_some());
        assert_eq!(starting.repeat_offsets, [2, 9, 30]);
    }

    #[test]
    fn breaking_a_formatted_dictionary_of_identifier_zero_is_refused() {
        let mut bytes = formatted(TableCoverage::EverySymbol, [1, 4, 8]);
        bytes[4..8].fill(0);
        assert_eq!(
            EncoderDictionary::parse(&bytes),
            Err(crate::dictionary::DictionaryError::ZeroId)
        );
    }

    #[test]
    fn neutral_a_raw_dictionary_starts_like_a_frame_without_one() {
        let prepared = EncoderDictionary::parse(b"raw content without the magic number").unwrap();
        let starting = &prepared.starting;
        assert_eq!(prepared.identifier(), 0);
        assert!(starting.huffman.is_none());
        assert_eq!(starting.tables, SequenceTablesState::default());
        assert_eq!(starting.repeat_offsets, INITIAL_REPEAT_OFFSETS);
    }

    #[test]
    fn inverse_the_literals_code_read_back_is_the_code_written() {
        let bytes = formatted(TableCoverage::CountedSymbols, [1, 4, 8]);
        let dictionary = Dictionary::parse(&bytes).unwrap();
        let lengths = dictionary.huffman().unwrap().code_lengths();
        assert!(lengths[..128].iter().all(|length| *length > 0));
        assert!(lengths[128..].iter().all(|length| *length == 0));
        let prepared = EncoderDictionary::new(&dictionary);
        let mut covered = [0_u32; 256];
        covered[..128].fill(1);
        assert!(prepared.starting.huffman.as_ref().unwrap().covers(&covered));
        covered[200] = 1;
        assert!(!prepared.starting.huffman.as_ref().unwrap().covers(&covered));
    }

    #[test]
    fn derived_the_prepared_content_is_the_parsed_dictionarys() {
        let bytes = formatted(TableCoverage::EverySymbol, [1, 4, 8]);
        let dictionary = Dictionary::parse(&bytes).unwrap();
        let prepared = EncoderDictionary::new(&dictionary);
        assert_eq!(prepared.content(), dictionary.content());
        assert!(bytes.ends_with(prepared.content()));
    }

    /// Offsets count from the end of the content: what is left out of a dictionary too large is its start.
    #[test]
    fn neutral_a_content_too_large_keeps_its_end_and_a_smaller_one_is_whole() {
        let content = b"far, near, nearest";
        assert_eq!(end_of(content, 7), b"nearest");
        assert_eq!(end_of(content, content.len()), content);
        assert_eq!(end_of(content, usize::MAX), content);
    }
}
