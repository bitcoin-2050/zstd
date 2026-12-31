// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Writing a formatted dictionary (RFC 8878, 5; `doc/zstd_compression_format.md` v1.6.0,
//! "Dictionary Format"): `Magic_Number`, `Dictionary_ID`, the entropy tables (Huffman for
//! the literals, then FSE for the offsets, the match lengths and the literals lengths),
//! three repeat offsets, then the content. The tables are built from counts of what a
//! frame compressed with the content uses: they are the tables its first block can
//! repeat instead of describing its own.

use alloc::vec::Vec;
use core::fmt;
use core::num::NonZeroU32;

use crate::dictionary::DICTIONARY_MAGIC_NUMBER;
use crate::fse::FseAlphabet;
use crate::fse_encode::{normalize_counts, write_distribution};
use crate::huffman_encode::{HuffmanEncodeTable, SYMBOL_COUNT};
use crate::match_finder::BlockParse;
use crate::sequences_encode::sequence_codes;
use crate::xxhash64::xxh64;

/// Literals length codes 0 to 35 (RFC 8878, 3.1.1.3.2.1.1).
pub(crate) const LITERALS_LENGTH_CODE_COUNT: usize = 36;
/// Match length codes 0 to 52 (RFC 8878, 3.1.1.3.2.1.1).
pub(crate) const MATCH_LENGTH_CODE_COUNT: usize = 53;
/// Offset codes 0 to 31 (the C library's limit, `fse::FseAlphabet::Offsets`).
pub(crate) const OFFSET_CODE_COUNT: usize = 32;
/// The bytes of one repeat offset in the dictionary (doc: "4-bytes little-endian each").
const REPEAT_OFFSET_BYTES: usize = 4;
/// Identifiers a public dictionary may take freely (doc, "Dictionary Format", "Reserved
/// ranges"): at least 32768 and below 2^31.
const FREE_IDENTIFIERS_START: u32 = 32_768;
const FREE_IDENTIFIERS_END: u32 = 1 << 31;

/// How often each symbol is used by frames compressed with a dictionary's content.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EntropyCounts {
    /// Literal bytes.
    pub literals: [u32; SYMBOL_COUNT],
    /// Literals length codes.
    pub literals_lengths: [u32; LITERALS_LENGTH_CODE_COUNT],
    /// Match length codes.
    pub match_lengths: [u32; MATCH_LENGTH_CODE_COUNT],
    /// Offset codes.
    pub offsets: [u32; OFFSET_CODE_COUNT],
}

impl Default for EntropyCounts {
    fn default() -> EntropyCounts {
        EntropyCounts {
            literals: [0; SYMBOL_COUNT],
            literals_lengths: [0; LITERALS_LENGTH_CODE_COUNT],
            match_lengths: [0; MATCH_LENGTH_CODE_COUNT],
            offsets: [0; OFFSET_CODE_COUNT],
        }
    }
}

impl EntropyCounts {
    /// Adds a block's literals and its sequences' codes.
    pub(crate) fn add_block(&mut self, parse: &BlockParse) {
        for byte in parse.literals.iter() {
            increment(&mut self.literals, usize::from(*byte));
        }
        for sequence in &parse.sequences {
            let (literals_length, offset, match_length) = sequence_codes(sequence);
            increment(&mut self.literals_lengths, usize::from(literals_length));
            increment(&mut self.offsets, usize::from(offset));
            increment(&mut self.match_lengths, usize::from(match_length));
        }
    }
}

fn increment(counts: &mut [u32], symbol: usize) {
    if let Some(count) = counts.get_mut(symbol) {
        *count = count.saturating_add(1);
    }
}

/// Which symbols the tables give a code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TableCoverage {
    /// Every symbol of each alphabet, a symbol never counted being counted once: a block
    /// can always repeat the dictionary's tables, whatever it holds.
    EverySymbol,
    /// The symbols counted only (a literals table then covers fewer than 256 bytes, which
    /// zstd accepts since v1.5.6: "accept dictionaries with partial literal tables").
    CountedSymbols,
}

/// Why a formatted dictionary cannot be written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DictionaryFormatError {
    /// An alphabet has fewer than two symbols to code: its table cannot be described.
    TooFewSymbols {
        /// Which table: `None` for the literals' Huffman table.
        alphabet: Option<FseAlphabet>,
    },
    /// The literals' Huffman table has no description of at most 127 bytes.
    HuffmanDescriptionTooLong,
    /// A repeat offset is zero or past the content (doc: "Each recent offset must have a
    /// value <= dictionary content size, and cannot equal 0").
    BadRepeatOffset {
        /// The offset.
        offset: u32,
        /// The content's size.
        content_bytes: usize,
    },
}

impl fmt::Display for DictionaryFormatError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DictionaryFormatError::TooFewSymbols {
                alphabet: Some(alphabet),
            } => write!(
                formatter,
                "dictionary {alphabet:?} table has fewer than two symbols"
            ),
            DictionaryFormatError::TooFewSymbols { alphabet: None } => {
                write!(
                    formatter,
                    "dictionary literals table has fewer than two symbols"
                )
            }
            DictionaryFormatError::HuffmanDescriptionTooLong => {
                write!(
                    formatter,
                    "dictionary literals table has no short description"
                )
            }
            DictionaryFormatError::BadRepeatOffset {
                offset,
                content_bytes,
            } => write!(
                formatter,
                "dictionary repeat offset {offset} is zero or past its {content_bytes}-byte content"
            ),
        }
    }
}

impl core::error::Error for DictionaryFormatError {}

/// The four table descriptions of a formatted dictionary, in the order they are written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DictionaryTables {
    huffman: Vec<u8>,
    offsets: Vec<u8>,
    match_lengths: Vec<u8>,
    literals_lengths: Vec<u8>,
}

impl DictionaryTables {
    /// The tables of `counts`, covering `coverage`.
    ///
    /// # Errors
    ///
    /// [`DictionaryFormatError::TooFewSymbols`] when an alphabet has fewer than two
    /// symbols to code; [`DictionaryFormatError::HuffmanDescriptionTooLong`].
    pub(crate) fn from_counts(
        counts: &EntropyCounts,
        coverage: TableCoverage,
    ) -> Result<DictionaryTables, DictionaryFormatError> {
        let literals = covered(&counts.literals, coverage);
        if present_symbols(&literals) < 2 {
            return Err(DictionaryFormatError::TooFewSymbols { alphabet: None });
        }
        let huffman = literals_description(&literals)?;
        Ok(DictionaryTables {
            huffman,
            offsets: fse_description(&counts.offsets, FseAlphabet::Offsets, coverage)?,
            match_lengths: fse_description(
                &counts.match_lengths,
                FseAlphabet::MatchLengths,
                coverage,
            )?,
            literals_lengths: fse_description(
                &counts.literals_lengths,
                FseAlphabet::LiteralsLengths,
                coverage,
            )?,
        })
    }

    /// The bytes the four descriptions take.
    #[must_use]
    pub(crate) fn byte_count(&self) -> usize {
        self.huffman.len()
            + self.offsets.len()
            + self.match_lengths.len()
            + self.literals_lengths.len()
    }
}

/// The description of the literals' Huffman table. Bytes counted (nearly) alike, as
/// random data gives, make codes all of one length: a single weight, which neither form
/// of description carries (more than 128 direct weights; FSE needs two symbols). The most
/// frequent byte (the first on a tie) is then counted twice as often as any, which gives
/// it a shorter code and two others longer ones: a few hundredths of a bit per literal.
fn literals_description(literals: &[u32; SYMBOL_COUNT]) -> Result<Vec<u8>, DictionaryFormatError> {
    if let Some(description) = HuffmanEncodeTable::from_counts(literals).write_description() {
        return Ok(description);
    }
    let mut skewed = *literals;
    let largest = skewed.iter().copied().max().unwrap_or(0);
    let first_largest = skewed
        .iter()
        .position(|count| *count == largest)
        .unwrap_or(0);
    if let Some(count) = skewed.get_mut(first_largest) {
        *count = largest.saturating_mul(2).saturating_add(1);
    }
    HuffmanEncodeTable::from_counts(&skewed)
        .write_description()
        .ok_or(DictionaryFormatError::HuffmanDescriptionTooLong)
}

/// The bytes a formatted dictionary takes besides its content: magic number,
/// identifier, `tables` and the three repeat offsets.
#[must_use]
pub(crate) fn formatted_overhead_bytes(tables: &DictionaryTables) -> usize {
    let header_bytes = 2 * size_of::<u32>();
    header_bytes + tables.byte_count() + 3 * REPEAT_OFFSET_BYTES
}

/// Writes the formatted dictionary of `identifier`, `tables`, `repeat_offsets` and
/// `content`.
///
/// # Errors
///
/// [`DictionaryFormatError::BadRepeatOffset`] for an offset of zero or past `content`.
pub(crate) fn write_formatted_dictionary(
    identifier: NonZeroU32,
    tables: &DictionaryTables,
    repeat_offsets: [u32; 3],
    content: &[u8],
) -> Result<Vec<u8>, DictionaryFormatError> {
    for offset in repeat_offsets {
        let is_within_content =
            usize::try_from(offset).is_ok_and(|offset_bytes| offset_bytes <= content.len());
        if offset == 0 || !is_within_content {
            return Err(DictionaryFormatError::BadRepeatOffset {
                offset,
                content_bytes: content.len(),
            });
        }
    }
    let mut dictionary = Vec::with_capacity(formatted_overhead_bytes(tables) + content.len());
    dictionary.extend_from_slice(&DICTIONARY_MAGIC_NUMBER.to_le_bytes());
    dictionary.extend_from_slice(&identifier.get().to_le_bytes());
    dictionary.extend_from_slice(&tables.huffman);
    dictionary.extend_from_slice(&tables.offsets);
    dictionary.extend_from_slice(&tables.match_lengths);
    dictionary.extend_from_slice(&tables.literals_lengths);
    for offset in repeat_offsets {
        dictionary.extend_from_slice(&offset.to_le_bytes());
    }
    dictionary.extend_from_slice(content);
    Ok(dictionary)
}

/// The identifier a dictionary gets when none is asked for: derived from its content
/// (XXH64, seed 0), in the range free for public use, so that the same content always
/// gets the same identifier. `zstd --train` draws a random one instead (`zstd.1` v1.6.0,
/// `--dictID`).
#[must_use]
pub(crate) fn content_identifier(content: &[u8]) -> NonZeroU32 {
    let free_count = u64::from(FREE_IDENTIFIERS_END - FREE_IDENTIFIERS_START);
    let offset_in_range = xxh64(content, 0) % free_count;
    let identifier = u64::from(FREE_IDENTIFIERS_START) + offset_in_range;
    let in_range = u32::try_from(identifier).unwrap_or(FREE_IDENTIFIERS_START);
    NonZeroU32::new(in_range).unwrap_or(NonZeroU32::MIN)
}

fn fse_description<const SYMBOLS: usize>(
    counts: &[u32; SYMBOLS],
    alphabet: FseAlphabet,
    coverage: TableCoverage,
) -> Result<Vec<u8>, DictionaryFormatError> {
    let covered_counts = covered(counts, coverage);
    if present_symbols(&covered_counts) < 2 {
        return Err(DictionaryFormatError::TooFewSymbols {
            alphabet: Some(alphabet),
        });
    }
    let distribution = normalize_counts(&covered_counts, alphabet.largest_accuracy_log());
    Ok(write_distribution(&distribution))
}

/// `counts`, each symbol counted at least once when `coverage` asks for every symbol.
fn covered<const SYMBOLS: usize>(
    counts: &[u32; SYMBOLS],
    coverage: TableCoverage,
) -> [u32; SYMBOLS] {
    let mut covered_counts = *counts;
    if coverage == TableCoverage::EverySymbol {
        for count in &mut covered_counts {
            *count = (*count).max(1);
        }
    }
    covered_counts
}

fn present_symbols(counts: &[u32]) -> usize {
    counts.iter().filter(|count| **count > 0).count()
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use super::{
        DictionaryFormatError, DictionaryTables, EntropyCounts, FREE_IDENTIFIERS_END,
        FREE_IDENTIFIERS_START, TableCoverage, content_identifier, formatted_overhead_bytes,
        write_formatted_dictionary,
    };
    use crate::dictionary::Dictionary;
    use crate::fse::FseAlphabet;

    /// Counts skewed as a text's: a few frequent literals and short lengths.
    fn text_counts() -> EntropyCounts {
        let mut counts = EntropyCounts::default();
        for (byte, count) in counts
            .literals
            .iter_mut()
            .enumerate()
            .skip(b'a'.into())
            .take(26)
        {
            *count = 1_000 + u32::try_from(byte).unwrap() * 10;
        }
        counts.literals[usize::from(b' ')] = 5_000;
        counts.literals_lengths[..8].copy_from_slice(&[900, 700, 500, 300, 200, 100, 50, 20]);
        counts.match_lengths[..6].copy_from_slice(&[800, 600, 400, 200, 100, 50]);
        counts.offsets[..12]
            .copy_from_slice(&[400, 300, 200, 150, 120, 100, 90, 80, 70, 60, 50, 40]);
        counts
    }

    fn identifier(value: u32) -> NonZeroU32 {
        NonZeroU32::new(value).unwrap()
    }

    #[test]
    fn passing_a_written_dictionary_is_read_back_whole() {
        let tables =
            DictionaryTables::from_counts(&text_counts(), TableCoverage::EverySymbol).unwrap();
        let content = b"a dictionary content of some length, at least eight bytes".to_vec();
        let bytes =
            write_formatted_dictionary(identifier(40_000), &tables, [1, 4, 8], &content).unwrap();
        assert_eq!(
            bytes.len(),
            formatted_overhead_bytes(&tables) + content.len()
        );
        let dictionary = Dictionary::parse(&bytes).unwrap();
        assert_eq!(dictionary.identifier(), 40_000);
        assert_eq!(dictionary.content(), content.as_slice());
        assert_eq!(dictionary.repeat_offsets(), [1, 4, 8]);
        assert!(dictionary.huffman().is_some());
    }

    #[test]
    fn breaking_a_repeat_offset_past_the_content_or_zero_is_refused() {
        let tables =
            DictionaryTables::from_counts(&text_counts(), TableCoverage::EverySymbol).unwrap();
        let content = b"seven b";
        assert_eq!(
            write_formatted_dictionary(identifier(40_000), &tables, [1, 4, 8], content),
            Err(DictionaryFormatError::BadRepeatOffset {
                offset: 8,
                content_bytes: 7
            })
        );
        assert_eq!(
            write_formatted_dictionary(identifier(40_000), &tables, [0, 4, 7], content),
            Err(DictionaryFormatError::BadRepeatOffset {
                offset: 0,
                content_bytes: 7
            })
        );
        let mut single_offset = EntropyCounts::default();
        single_offset.literals[0] = 3;
        single_offset.literals[1] = 3;
        single_offset.offsets[5] = 10;
        assert_eq!(
            DictionaryTables::from_counts(&single_offset, TableCoverage::CountedSymbols),
            Err(DictionaryFormatError::TooFewSymbols {
                alphabet: Some(FseAlphabet::Offsets)
            })
        );
    }

    /// One literal alone has no code: its tree would give it none.
    #[test]
    fn breaking_a_dictionary_of_a_single_literal_is_refused() {
        let mut single_literal = text_counts();
        single_literal.literals.fill(0);
        single_literal.literals[7] = 10;
        assert_eq!(
            DictionaryTables::from_counts(&single_literal, TableCoverage::CountedSymbols),
            Err(DictionaryFormatError::TooFewSymbols { alphabet: None })
        );
    }

    #[test]
    fn neutral_every_symbol_coverage_changes_nothing_once_all_are_counted() {
        let mut counts = text_counts();
        for count in counts
            .literals
            .iter_mut()
            .chain(counts.literals_lengths.iter_mut())
            .chain(counts.match_lengths.iter_mut())
            .chain(counts.offsets.iter_mut())
        {
            *count = (*count).max(1);
        }
        assert_eq!(
            DictionaryTables::from_counts(&counts, TableCoverage::EverySymbol),
            DictionaryTables::from_counts(&counts, TableCoverage::CountedSymbols)
        );
    }

    #[test]
    fn inverse_a_partial_literals_table_is_written_and_accepted() {
        let tables =
            DictionaryTables::from_counts(&text_counts(), TableCoverage::CountedSymbols).unwrap();
        let every =
            DictionaryTables::from_counts(&text_counts(), TableCoverage::EverySymbol).unwrap();
        assert!(tables.huffman.len() < every.huffman.len());
        let content = b"lowercase words only, the dictionary of a partial table".to_vec();
        let bytes =
            write_formatted_dictionary(identifier(50_000), &tables, [1, 4, 8], &content).unwrap();
        let dictionary = Dictionary::parse(&bytes).unwrap();
        assert_eq!(dictionary.content(), content.as_slice());
    }

    /// Found by `tests/dictionary_compression.rs`: every byte counted alike gave no literals
    /// description.
    #[test]
    fn breaking_bytes_counted_alike_still_get_a_literals_table() {
        let mut flat = EntropyCounts::default();
        flat.literals.fill(1_000);
        flat.literals_lengths.fill(1);
        flat.match_lengths.fill(1);
        flat.offsets.fill(1);
        let tables = DictionaryTables::from_counts(&flat, TableCoverage::EverySymbol).unwrap();
        let content = vec![0x5A; 64];
        let identifier = NonZeroU32::new(40_000).unwrap();
        let bytes = write_formatted_dictionary(identifier, &tables, [1, 4, 8], &content).unwrap();
        let dictionary = Dictionary::parse(&bytes).unwrap();
        assert!(dictionary.huffman().is_some());
    }

    #[test]
    fn derived_content_identifiers_are_fixed_and_in_the_free_range() {
        for content in [&b""[..], b"x", b"some dictionary content", &[0xFF; 300]] {
            let first = content_identifier(content).get();
            assert_eq!(first, content_identifier(content).get());
            assert!(
                (FREE_IDENTIFIERS_START..FREE_IDENTIFIERS_END).contains(&first),
                "{first}"
            );
        }
        assert_ne!(content_identifier(b"one"), content_identifier(b"two"));
    }

    /// The numbers themselves, from the XXH64 of these contents that everybody knows: a dictionary made again by a later
    /// version has to be the one that the messages of today name.
    #[test]
    fn derived_the_identifier_of_a_content_stays_the_same_number() {
        for (content, identifier) in [
            (&b""[..], 475_556_249),
            (&b"a"[..], 1_087_237_723),
            (&b"abc"[..], 522_815_897),
        ] {
            assert_eq!(content_identifier(content).get(), identifier);
        }
    }
}
