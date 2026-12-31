// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Dictionaries (RFC 8878, 5): formatted (`zstd --train`) or raw
//! content. A dictionary comes from outside, so it is parsed with the same bounds as a
//! frame.

use alloc::vec::Vec;
use core::fmt;

#[cfg(feature = "compress")]
pub use crate::dictionary_encode::{
    DictionaryIdOption, EncoderDictionary, compress_with_dictionary,
};
#[cfg(feature = "compress")]
pub use crate::dictionary_format::{DictionaryFormatError, TableCoverage};
#[cfg(feature = "compress")]
pub use crate::dictionary_search::{
    SearchParameters, TrainedDictionary, TrainingMethod, TrainingOptions, train_dictionary,
};
#[cfg(feature = "decompress")]
pub use crate::dictionary_set::{DictionarySet, DictionarySetError, decompress_with_set};
#[cfg(feature = "compress")]
pub use crate::dictionary_training::{
    FastCoverCounting, TrainingError, TrainingParameter, TrainingSamples,
};

use crate::fse::{FseAlphabet, FseDecodeEntry, FseDecodeTable, FseError, read_distribution};
use crate::huffman::{HuffmanDecodeTable, HuffmanError, LASTING_TREE_BYTES, TreeSource, read_tree};
use crate::sequences::{
    INITIAL_REPEAT_OFFSETS, LASTING_TABLE_BYTES, SequenceTables, lasting_table,
};
use crate::shared::Arc;

/// `Magic_Number` of a formatted dictionary, little-endian.
pub const DICTIONARY_MAGIC_NUMBER: u32 = 0xEC30_A437;
/// The magic number and `Dictionary_ID` that start a formatted dictionary; a dictionary
/// shorter than them is always raw content.
const HEADER_BYTES: usize = 8;
const REPEAT_OFFSET_BYTES: usize = 4;

/// Why a formatted dictionary is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DictionaryError {
    /// `Dictionary_ID` is 0, which means "no `Dictionary_ID`".
    ZeroId,
    /// The Huffman table of the literals is refused.
    Huffman(HuffmanError),
    /// One of the three FSE tables is refused.
    Table {
        /// The table's alphabet.
        alphabet: FseAlphabet,
        /// Why.
        error: FseError,
    },
    /// The dictionary ends before its three repeat offsets.
    TruncatedRepeatOffsets,
    /// A repeat offset is zero or larger than the content.
    BadRepeatOffset {
        /// The offset.
        offset: u32,
        /// The content size.
        content_bytes: usize,
    },
    /// The memory a dictionary of this size would take does not fit a `usize` (zstd
    /// v1.6.0 fixed its size estimates on this, facebook/zstd#4912).
    SizeOverflow {
        /// The dictionary's size.
        dictionary_bytes: usize,
    },
}

/// An error value of the standard kind, for callers that box or chain errors (the stable API).
impl core::error::Error for DictionaryError {}

impl fmt::Display for DictionaryError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DictionaryError::ZeroId => write!(formatter, "dictionary identifier is zero"),
            DictionaryError::Huffman(error) => write!(formatter, "dictionary: {error}"),
            DictionaryError::Table { alphabet, error } => {
                write!(formatter, "dictionary {alphabet:?} table: {error}")
            }
            DictionaryError::SizeOverflow { dictionary_bytes } => write!(
                formatter,
                "a dictionary of {dictionary_bytes} bytes takes more memory than can be counted"
            ),
            DictionaryError::TruncatedRepeatOffsets => {
                write!(formatter, "dictionary truncated before its repeat offsets")
            }
            DictionaryError::BadRepeatOffset {
                offset,
                content_bytes,
            } => write!(
                formatter,
                "dictionary repeat offset {offset} is zero or above its {content_bytes}-byte content"
            ),
        }
    }
}

/// The heap a parsed dictionary's tables take at most: the literals tree's rows, and three sequence
/// tables folded for all the frames that will use them, with the plain rows of each once the exact path
/// has read them (`2^9` at the largest accuracy, `FseAlphabet::MatchLengths`).
const LARGEST_TABLES_BYTES: usize =
    LASTING_TREE_BYTES + 3 * (LASTING_TABLE_BYTES + (1 << 9) * size_of::<FseDecodeEntry>());

/// The memory a dictionary of `dictionary_bytes` takes once parsed, at most: its content
/// (never more than the dictionary), its tables and the structure (the role of the
/// reference's `ZSTD_estimateDDictSize`, `doc/zstd_manual.html` v1.6.0). Computed without
/// overflow.
///
/// # Errors
///
/// [`DictionaryError::SizeOverflow`] when the sum does not fit a `usize`.
pub fn estimated_parsed_bytes(dictionary_bytes: usize) -> Result<usize, DictionaryError> {
    let fixed_bytes = size_of::<Dictionary>() + LARGEST_TABLES_BYTES;
    dictionary_bytes
        .checked_add(fixed_bytes)
        .ok_or(DictionaryError::SizeOverflow { dictionary_bytes })
}

/// A parsed dictionary: its identifier (0 for raw content), its content, and, when
/// formatted, the entropy tables and repeat offsets a frame starts from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dictionary {
    identifier: u32,
    /// Shared, for a decoder to know the one it holds a copy of.
    content: Arc<Vec<u8>>,
    huffman: Option<HuffmanDecodeTable>,
    tables: SequenceTables,
    repeat_offsets: [u32; 3],
}

impl Dictionary {
    /// Parses `bytes`: formatted when it starts with the magic number and is at least 8
    /// bytes long, raw content otherwise.
    ///
    /// # Errors
    ///
    /// Any [`DictionaryError`] of a formatted dictionary.
    pub fn parse(bytes: &[u8]) -> Result<Dictionary, DictionaryError> {
        let Some((header, after_header)) = formatted_header(bytes) else {
            return Ok(Dictionary::raw_content(bytes));
        };
        let dictionary_id = header.dictionary_id;
        if dictionary_id == 0 {
            return Err(DictionaryError::ZeroId);
        }
        let (huffman, after_huffman) = read_dictionary_tree(after_header)?;
        let mut tables = SequenceTables::default();
        let mut remaining = after_huffman;
        remaining = read_dictionary_table(remaining, FseAlphabet::Offsets, &mut tables.offsets)?;
        remaining = read_dictionary_table(
            remaining,
            FseAlphabet::MatchLengths,
            &mut tables.match_lengths,
        )?;
        remaining = read_dictionary_table(
            remaining,
            FseAlphabet::LiteralsLengths,
            &mut tables.literals_lengths,
        )?;
        let (repeat_offsets, content) = read_repeat_offsets(remaining)?;
        Ok(Dictionary {
            identifier: dictionary_id,
            content: Arc::new(content.to_vec()),
            huffman: Some(huffman),
            tables,
            repeat_offsets,
        })
    }

    /// A raw-content dictionary: all of `bytes` is history, with no tables.
    ///
    /// The older version of a content is one too: a [`Decoder`](crate::Decoder) that is kept opens, with it, each
    /// newer version that [`compress_against`](crate::compress_against) made from it.
    #[must_use]
    pub fn raw_content(bytes: &[u8]) -> Dictionary {
        Dictionary {
            identifier: 0,
            content: Arc::new(bytes.to_vec()),
            huffman: None,
            tables: SequenceTables::default(),
            repeat_offsets: INITIAL_REPEAT_OFFSETS,
        }
    }

    /// The identifier frames name; 0 for raw content.
    #[must_use]
    pub fn identifier(&self) -> u32 {
        self.identifier
    }

    /// The history placed before the first byte of a frame.
    #[must_use]
    pub fn content(&self) -> &[u8] {
        &self.content
    }

    /// The content, as its copies are known by.
    pub(crate) fn shared_content(&self) -> &Arc<Vec<u8>> {
        &self.content
    }

    /// The Huffman table of a formatted dictionary.
    #[must_use]
    pub(crate) fn huffman(&self) -> Option<&HuffmanDecodeTable> {
        self.huffman.as_ref()
    }

    /// The FSE tables of a formatted dictionary.
    #[must_use]
    pub(crate) fn tables(&self) -> &SequenceTables {
        &self.tables
    }

    /// The repeat offsets a frame starts with.
    #[must_use]
    pub(crate) fn repeat_offsets(&self) -> [u32; 3] {
        self.repeat_offsets
    }
}

struct FormattedHeader {
    dictionary_id: u32,
}

fn formatted_header(bytes: &[u8]) -> Option<(FormattedHeader, &[u8])> {
    if bytes.len() < HEADER_BYTES {
        return None;
    }
    let (header, after_header) = bytes.split_first_chunk::<HEADER_BYTES>()?;
    let [magic_0, magic_1, magic_2, magic_3, id_0, id_1, id_2, id_3] = *header;
    if u32::from_le_bytes([magic_0, magic_1, magic_2, magic_3]) != DICTIONARY_MAGIC_NUMBER {
        return None;
    }
    let dictionary_id = u32::from_le_bytes([id_0, id_1, id_2, id_3]);
    Some((FormattedHeader { dictionary_id }, after_header))
}

fn read_dictionary_tree(bytes: &[u8]) -> Result<(HuffmanDecodeTable, &[u8]), DictionaryError> {
    let (tree, used_bytes) =
        read_tree(bytes, TreeSource::Dictionary).map_err(DictionaryError::Huffman)?;
    let remaining = bytes.get(used_bytes..).unwrap_or_default();
    Ok((tree.with_pairs(), remaining))
}

fn read_dictionary_table<'bytes>(
    bytes: &'bytes [u8],
    alphabet: FseAlphabet,
    table: &mut Option<FseDecodeTable>,
) -> Result<&'bytes [u8], DictionaryError> {
    let (distribution, used_bytes) = read_distribution(bytes, alphabet)
        .map_err(|error| DictionaryError::Table { alphabet, error })?;
    *table = Some(lasting_table(&distribution, alphabet));
    Ok(bytes.get(used_bytes..).unwrap_or_default())
}

fn read_repeat_offsets(bytes: &[u8]) -> Result<([u32; 3], &[u8]), DictionaryError> {
    let Some((offset_bytes, content)) = bytes.split_first_chunk::<{ 3 * REPEAT_OFFSET_BYTES }>()
    else {
        return Err(DictionaryError::TruncatedRepeatOffsets);
    };
    let (words, _) = offset_bytes.as_chunks::<REPEAT_OFFSET_BYTES>();
    let mut repeat_offsets = [0_u32; 3];
    for (repeat_offset, word) in repeat_offsets.iter_mut().zip(words) {
        let offset = u32::from_le_bytes(*word);
        let is_within_content =
            usize::try_from(offset).is_ok_and(|offset_size| offset_size <= content.len());
        if offset == 0 || !is_within_content {
            return Err(DictionaryError::BadRepeatOffset {
                offset,
                content_bytes: content.len(),
            });
        }
        *repeat_offset = offset;
    }
    Ok((repeat_offsets, content))
}
