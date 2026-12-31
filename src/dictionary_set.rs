// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Several dictionaries, each frame decoded with the one its header names: the role of
//! the C library's `ZSTD_d_refMultipleDDicts` (`doc/zstd_manual.html` v1.6.0).
//!
//! zstd v1.6.0 fixed reads and writes out of bounds in the hash table behind that option
//! (facebook/zstd#4731), and made a frame whose identifier the set lacks an error
//! instead of a fall-back to the current dictionary (#4929). Here the dictionaries are a
//! sorted list searched by identifier: no table to overrun; a frame naming an identifier
//! the set lacks is refused with that identifier; a frame naming none is decoded
//! without a dictionary.

use alloc::vec::Vec;
use core::fmt;

use crate::decode::{DecodeError, decompress};
use crate::dictionary::Dictionary;
use crate::frame_info::{FrameHead, frame_compressed_size, frame_head};
use crate::limits::DecoderLimits;

/// Dictionaries chosen by identifier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DictionarySet {
    /// Sorted by identifier, each identifier once.
    dictionaries: Vec<Dictionary>,
}

/// Why dictionaries cannot form a set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DictionarySetError {
    /// A raw-content dictionary has no identifier: no frame can name it.
    RawContent {
        /// Its place in the list given.
        index: usize,
    },
    /// Two dictionaries have one identifier: a frame naming it would be ambiguous.
    DuplicateIdentifier {
        /// The identifier.
        identifier: u32,
    },
}

impl fmt::Display for DictionarySetError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DictionarySetError::RawContent { index } => write!(
                formatter,
                "dictionary {index} is raw content: no frame can name it"
            ),
            DictionarySetError::DuplicateIdentifier { identifier } => write!(
                formatter,
                "two dictionaries have the identifier {identifier}"
            ),
        }
    }
}

impl core::error::Error for DictionarySetError {}

impl DictionarySet {
    /// A set of `dictionaries`, in any order.
    ///
    /// # Errors
    ///
    /// [`DictionarySetError::RawContent`] for a dictionary without identifier;
    /// [`DictionarySetError::DuplicateIdentifier`] for two with one identifier.
    pub fn new(dictionaries: Vec<Dictionary>) -> Result<DictionarySet, DictionarySetError> {
        if let Some(index) = dictionaries
            .iter()
            .position(|dictionary| dictionary.identifier() == 0)
        {
            return Err(DictionarySetError::RawContent { index });
        }
        let mut sorted = dictionaries;
        sorted.sort_by_key(Dictionary::identifier);
        for pair in sorted.windows(2) {
            if let [first, second] = pair
                && first.identifier() == second.identifier()
            {
                return Err(DictionarySetError::DuplicateIdentifier {
                    identifier: first.identifier(),
                });
            }
        }
        Ok(DictionarySet {
            dictionaries: sorted,
        })
    }

    /// The dictionary of `identifier`, if the set holds it.
    #[must_use]
    pub fn get(&self, identifier: u32) -> Option<&Dictionary> {
        let index = self
            .dictionaries
            .binary_search_by_key(&identifier, Dictionary::identifier)
            .ok()?;
        self.dictionaries.get(index)
    }

    /// How many dictionaries the set holds.
    #[must_use]
    pub fn len(&self) -> usize {
        self.dictionaries.len()
    }

    /// Whether the set holds none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.dictionaries.is_empty()
    }

    /// The identifiers held, in increasing order.
    pub fn identifiers(&self) -> impl Iterator<Item = u32> + '_ {
        self.dictionaries.iter().map(Dictionary::identifier)
    }
}

/// Decompresses the frames of `input`, each with the dictionary of `set` its header
/// names, or none when it names none; the output of all frames together stays within
/// `limits`.
///
/// # Errors
///
/// [`DecodeError::DictionaryRequired`] with the identifier a frame names and the set
/// lacks; any other [`DecodeError`] of a frame.
pub fn decompress_with_set(
    input: &[u8],
    limits: &DecoderLimits,
    set: &DictionarySet,
) -> Result<Vec<u8>, DecodeError> {
    if input.is_empty() {
        // Refused, as by every way of opening: nothing is no message.
        return decompress(input, limits, None);
    }
    let mut output = Vec::new();
    let mut remaining = input;
    while !remaining.is_empty() {
        let frame_bytes = frame_compressed_size(remaining)?;
        let (frame, after_frame) = remaining
            .split_at_checked(frame_bytes)
            .unwrap_or((remaining, &[]));
        let dictionary = frame_dictionary(frame, set)?;
        let produced_bytes = u64::try_from(output.len()).unwrap_or(u64::MAX);
        let left_bytes = limits.max_output_bytes().saturating_sub(produced_bytes);
        let frame_limits = DecoderLimits::new(limits.max_window_bytes(), left_bytes);
        output.extend(decompress(frame, &frame_limits, dictionary)?);
        remaining = after_frame;
    }
    Ok(output)
}

/// The dictionary a frame names, none for a frame naming none or a skippable frame.
fn frame_dictionary<'set>(
    frame: &[u8],
    set: &'set DictionarySet,
) -> Result<Option<&'set Dictionary>, DecodeError> {
    let FrameHead::Zstandard(header) = frame_head(frame)? else {
        return Ok(None);
    };
    let Some(identifier) = header.dictionary_id else {
        return Ok(None);
    };
    set.get(identifier)
        .map(Some)
        .ok_or(DecodeError::DictionaryRequired {
            dictionary_id: identifier,
        })
}
