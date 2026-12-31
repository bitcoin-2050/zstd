// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The literals of a block, in memory kept from block to block.
//!
//! The searches over tables copy runs of a fixed width, whatever their length, into room for the
//! whole block. The room is neither emptied for a block nor cut to its literals: both would touch
//! as many bytes again. The other searches make a vector grow.

use alloc::vec::Vec;
use core::fmt;
use core::ops::Deref;

/// The literals a parse gathers.
#[derive(Default)]
pub(crate) struct BlockLiterals {
    bytes: Vec<u8>,
    /// How many of `bytes` are literals, when they were written in the room; all of them
    /// otherwise.
    written_in_room: Option<usize>,
}

impl BlockLiterals {
    /// Forgets the literals, not their room.
    pub(crate) fn clear(&mut self) {
        self.written_in_room = Some(0);
    }

    /// At least `needed_bytes` bytes to write literals in, those of blocks before still there.
    pub(crate) fn room(&mut self, needed_bytes: usize) -> &mut [u8] {
        if self.bytes.len() < needed_bytes {
            self.bytes.resize(needed_bytes, 0);
        }
        self.written_in_room = Some(0);
        &mut self.bytes
    }

    /// Says that the first `count` bytes of the room are the literals.
    pub(crate) fn set_written(&mut self, count: usize) {
        self.written_in_room = Some(count);
    }

    /// The literals as a vector, to add others.
    #[inline]
    pub(crate) fn as_vec(&mut self) -> &mut Vec<u8> {
        if let Some(count) = self.written_in_room.take() {
            self.bytes.truncate(count);
        }
        &mut self.bytes
    }

    /// Adds `literals` after the others.
    pub(crate) fn extend_from_slice(&mut self, literals: &[u8]) {
        self.as_vec().extend_from_slice(literals);
    }

    #[cfg(test)]
    pub(crate) fn push(&mut self, literal: u8) {
        self.as_vec().push(literal);
    }

    #[cfg(test)]
    pub(crate) fn room_bytes(&self) -> usize {
        self.bytes.len()
    }

    pub(crate) fn as_slice(&self) -> &[u8] {
        match self.written_in_room {
            Some(count) => self.bytes.get(..count).unwrap_or_default(),
            None => &self.bytes,
        }
    }
}

#[cfg(test)]
impl Extend<u8> for BlockLiterals {
    fn extend<Bytes: IntoIterator<Item = u8>>(&mut self, literals: Bytes) {
        self.as_vec().extend(literals);
    }
}

impl PartialEq for BlockLiterals {
    /// The same literals, whatever is left in the room.
    fn eq(&self, other: &BlockLiterals) -> bool {
        self.as_slice() == other.as_slice()
    }
}

#[cfg(test)]
impl PartialEq<Vec<u8>> for BlockLiterals {
    fn eq(&self, other: &Vec<u8>) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl fmt::Debug for BlockLiterals {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.as_slice().fmt(formatter)
    }
}

impl Deref for BlockLiterals {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

#[cfg(test)]
mod tests {
    use super::BlockLiterals;

    fn written(literals: &mut BlockLiterals, bytes: &[u8], room_bytes: usize) {
        for (place, byte) in literals.room(room_bytes).iter_mut().zip(bytes) {
            *place = *byte;
        }
        literals.set_written(bytes.len());
    }

    #[test]
    fn passing_the_literals_are_the_first_bytes_of_the_room() {
        let mut literals = BlockLiterals::default();
        written(&mut literals, b"literals", 40);
        assert_eq!(literals.as_slice(), b"literals");
    }

    /// A block with fewer literals than the one before gives none of those back.
    #[test]
    fn breaking_literals_of_the_block_before_do_not_come_back() {
        let mut literals = BlockLiterals::default();
        written(&mut literals, b"a longer block", 40);
        literals.clear();
        assert_eq!(literals.as_slice(), b"");
        written(&mut literals, b"next", 40);
        assert_eq!(literals.as_slice(), b"next");
    }

    #[test]
    fn neutral_what_is_left_in_the_room_does_not_make_literals_differ() {
        let (mut used, mut new) = (BlockLiterals::default(), BlockLiterals::default());
        written(&mut used, b"a longer block", 40);
        written(&mut used, b"next", 20);
        written(&mut new, b"next", 10);
        assert_eq!(used, new);
    }

    /// The two ways of writing, one after the other, as when a far match cuts a block.
    #[test]
    fn inverse_a_vector_grows_from_the_literals_of_the_room() {
        let mut literals = BlockLiterals::default();
        written(&mut literals, b"in the room", 40);
        literals.extend_from_slice(b", then after it");
        assert_eq!(literals.as_slice(), b"in the room, then after it");
        literals.clear();
        literals.extend_from_slice(b"alone");
        assert_eq!(literals.as_slice(), b"alone");
    }

    #[test]
    fn derived_the_room_is_kept_between_blocks() {
        let mut literals = BlockLiterals::default();
        written(&mut literals, b"first", 40);
        literals.clear();
        assert_eq!(literals.room(10).len(), 40);
    }
}
