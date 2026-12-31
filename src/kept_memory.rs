// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Shared values whose memory serves again.
//!
//! A block keeps its tables for the next one to repeat, and lets them go when the next one writes
//! its own: on frames of a few kilobytes, an allocation for each cost as much as a table.

use alloc::vec::Vec;

use crate::shared::Arc;

/// The values built so far, each in the memory of one that no block holds any more.
#[derive(Debug)]
pub(crate) struct KeptMemory<Value> {
    values: Vec<Arc<Value>>,
}

impl<Value> Default for KeptMemory<Value> {
    fn default() -> KeptMemory<Value> {
        KeptMemory { values: Vec::new() }
    }
}

impl<Value> KeptMemory<Value> {
    /// A value that `write` makes of whatever the memory holds, or of `blank` when it is new.
    pub(crate) fn build(
        &mut self,
        blank: impl FnOnce() -> Value,
        write: impl FnOnce(&mut Value),
    ) -> Arc<Value> {
        for shared in &mut self.values {
            if let Some(value) = Arc::get_mut(shared) {
                write(value);
                return Arc::clone(shared);
            }
        }
        let mut value = blank();
        write(&mut value);
        let shared = Arc::new(value);
        self.values.push(Arc::clone(&shared));
        shared
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::KeptMemory;

    fn built(memory: &mut KeptMemory<u32>, number: u32) -> Arc<u32> {
        memory.build(|| 0, |value| *value = number)
    }

    #[test]
    fn passing_a_value_let_go_gives_its_memory_to_the_next() {
        let mut memory = KeptMemory::default();
        let first = built(&mut memory, 1);
        let first_place = Arc::as_ptr(&first);
        drop(first);
        let second = built(&mut memory, 2);
        assert_eq!((*second, Arc::as_ptr(&second)), (2, first_place));
    }

    #[test]
    fn breaking_a_value_still_held_is_not_written_over() {
        let mut memory = KeptMemory::default();
        let held = built(&mut memory, 1);
        let other = built(&mut memory, 2);
        assert_eq!((*held, *other), (1, 2));
    }

    #[test]
    fn neutral_what_the_memory_held_is_given_to_the_writer() {
        let mut memory = KeptMemory::default();
        drop(built(&mut memory, 7));
        let next = memory.build(|| 0, |value| *value += 1);
        assert_eq!(*next, 8);
    }

    #[test]
    fn inverse_a_value_outlives_the_memory() {
        let mut memory = KeptMemory::default();
        let value = built(&mut memory, 5);
        drop(memory);
        assert_eq!(*value, 5);
    }

    /// A block holds one table and writes another: two memories serve for ever.
    #[test]
    fn derived_two_memories_serve_block_after_block() {
        let mut memory = KeptMemory::default();
        let mut previous = built(&mut memory, 0);
        for number in 1..100 {
            let next = built(&mut memory, number);
            assert_eq!(*previous, number - 1);
            previous = next;
        }
        assert_eq!(memory.values.len(), 2);
    }
}
