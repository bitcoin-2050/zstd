// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The buffer a message is searched in after a dictionary, kept from one message to the next.
//!
//! A search reads the dictionary's content and the message as one input. To copy the content before
//! every message took a third of the time of a short one: a compressor that goes on with the same
//! dictionary finds it where the message before left it.

use alloc::vec::Vec;

use crate::shared::{Arc, Weak};

/// The room for a message that is kept: longer ones have little to gain, and give their memory back.
const MOST_KEPT_MESSAGE_BYTES: usize = 256 * 1024;

/// A dictionary's content, then the last message.
#[derive(Debug, Default)]
pub(crate) struct HistoryBuffer {
    bytes: Vec<u8>,
    /// The content `bytes` starts with. It does not keep the dictionary, but its address: no other
    /// content is ever given the same.
    history: Weak<Vec<u8>>,
}

impl HistoryBuffer {
    /// `history`, then `message`.
    pub(crate) fn history_then(&mut self, history: &Arc<Vec<u8>>, message: &[u8]) -> &[u8] {
        if !core::ptr::eq(self.history.as_ptr(), Arc::as_ptr(history)) {
            self.bytes.clear();
            self.bytes.extend_from_slice(history);
            self.history = Arc::downgrade(history);
        }
        self.bytes.truncate(history.len());
        self.bytes.extend_from_slice(message);
        &self.bytes
    }

    /// The buffer to keep for the next message, or an empty one after a long message.
    pub(crate) fn for_next_message(self) -> HistoryBuffer {
        let history_bytes = self.history.upgrade().map_or(0, |history| history.len());
        let message_room = self.bytes.capacity().saturating_sub(history_bytes);
        if message_room > MOST_KEPT_MESSAGE_BYTES {
            return HistoryBuffer::default();
        }
        self
    }
}

#[cfg(test)]
mod tests {
    use super::{HistoryBuffer, MOST_KEPT_MESSAGE_BYTES};
    use std::sync::Arc;

    #[test]
    fn passing_messages_follow_the_history() {
        let history = Arc::new(b"history ".to_vec());
        let mut buffer = HistoryBuffer::default();
        for message in [&b"first"[..], b"the second, longer", b"", b"last"] {
            let expected = [&history[..], message].concat();
            assert_eq!(buffer.history_then(&history, message), expected);
        }
    }

    /// Two histories of one size, the second where the first was if the system gives the place back.
    #[test]
    fn breaking_another_history_takes_the_place_of_the_one_before() {
        let mut buffer = HistoryBuffer::default();
        for name in [b"one ", b"two ", b"six "] {
            let history = Arc::new(name.to_vec());
            let expected = [&name[..], b"message"].concat();
            assert_eq!(buffer.history_then(&history, b"message"), expected);
        }
    }

    #[test]
    fn neutral_the_buffer_does_not_keep_the_history_alive() {
        let history = Arc::new(b"history".to_vec());
        let mut buffer = HistoryBuffer::default();
        buffer.history_then(&history, b"message");
        assert_eq!(Arc::strong_count(&history), 1);
    }

    #[test]
    fn inverse_the_history_is_not_copied_again() {
        let history = Arc::new(b"history".to_vec());
        let mut buffer = HistoryBuffer::default();
        buffer.history_then(&history, b"message");
        if let Some(first) = buffer.bytes.first_mut() {
            *first = b'H';
        }
        let mut kept = buffer.for_next_message();
        assert_eq!(kept.history_then(&history, b", next"), b"History, next");
    }

    #[test]
    fn derived_a_long_message_gives_its_memory_back() {
        let history = Arc::new(vec![7; 1_000]);
        let mut buffer = HistoryBuffer::default();
        buffer.history_then(&history, &vec![1; 2 * MOST_KEPT_MESSAGE_BYTES]);
        let mut kept = buffer.for_next_message();
        assert_eq!(kept.bytes.capacity(), 0);
        assert_eq!(kept.history_then(&history, b"message").len(), 1_007);
    }
}
