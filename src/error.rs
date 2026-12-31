// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! What can be wrong with compressed data: a [`DecodeError`], and the error of each part of a
//! block that it holds.

pub use crate::bits::BitstreamError;
pub use crate::decode::{DecodeError, Section};
pub use crate::execute::ExecutionError;
pub use crate::fse::{FseAlphabet, FseError};
pub use crate::huffman::HuffmanError;
pub use crate::limits::LimitExceeded;
pub use crate::literals::LiteralsError;
pub use crate::sequences::SequencesError;
