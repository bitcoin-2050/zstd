// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Sequence execution and its bounds (RFC 8878, 3.1.1.4): the bytes a block regenerates are
//! counted before anything is written, and every offset is checked against the window and the
//! history.

#![allow(
    clippy::unwrap_used,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

use bitcoin2050_zstd::execute::{ExecutionError, History, execute_sequences, regenerated_size};
use bitcoin2050_zstd::sequences::Sequence;

fn sequence(literals_length: u32, match_length: u32, offset: u32) -> Sequence {
    Sequence {
        literals_length,
        match_length,
        offset,
    }
}

fn history_of(frame_start: usize, window_size_bytes: u64, dictionary: &[u8]) -> History<'_> {
    History {
        frame_start,
        window_size_bytes,
        dictionary,
    }
}

#[test]
fn passing_the_regenerated_size_is_every_literal_plus_every_match() {
    let sequences = [sequence(2, 5, 1), sequence(3, 7, 2), sequence(0, 4, 3)];
    // 10 literals (5 taken by the sequences, 5 left for the end) and 16 matched bytes.
    assert_eq!(regenerated_size(&sequences, 10, 1_000), Ok(26));
}

#[test]
fn passing_execution_copies_literals_then_overlapping_matches() {
    let mut output = Vec::new();
    let sequences = [sequence(2, 6, 2), sequence(1, 3, 4)];
    let history = history_of(0, 1 << 20, &[]);
    execute_sequences(&mut output, b"abcXY", &sequences, &history).unwrap();
    // "ab", then 6 bytes from 2 back ("ababab"), "c", then 3 bytes from 4 back ("bab"),
    // then the 2 literals left ("XY").
    assert_eq!(output, b"ababababcbabXY");
}

#[test]
fn breaking_sequences_taking_more_literals_than_decoded_are_refused() {
    let sequences = [sequence(4, 3, 1), sequence(2, 3, 1)];
    assert_eq!(
        regenerated_size(&sequences, 5, 1_000),
        Err(ExecutionError::LiteralsOverrun {
            needed: 6,
            available: 5
        })
    );
}

#[test]
fn breaking_a_block_regenerating_more_than_its_maximum_is_refused() {
    let sequences = [sequence(1, 60, 1), sequence(1, 40, 1)];
    assert_eq!(
        regenerated_size(&sequences, 3, 100),
        Err(ExecutionError::BlockTooLarge {
            regenerated_bytes: 103,
            block_maximum_bytes: 100
        })
    );
}

#[test]
fn breaking_an_offset_beyond_the_window_is_refused() {
    let mut output = vec![0_u8; 2_000];
    let history = history_of(0, 1_024, &[]);
    let error = execute_sequences(&mut output, &[], &[sequence(0, 3, 1_025)], &history);
    assert_eq!(
        error,
        Err(ExecutionError::OffsetBeyondWindow {
            offset: 1_025,
            window_size_bytes: 1_024
        })
    );
}

#[test]
fn breaking_an_offset_before_the_frame_and_dictionary_is_refused() {
    let mut output = b"previous frame".to_vec();
    let frame_start = output.len();
    let history = history_of(frame_start, 1 << 20, b"dict");
    let error = execute_sequences(&mut output, b"xy", &[sequence(2, 3, 7)], &history);
    assert_eq!(
        error,
        Err(ExecutionError::OffsetBeyondHistory {
            offset: 7,
            available_bytes: 6
        })
    );
}

#[test]
fn breaking_the_dictionary_is_dropped_once_the_window_is_decoded() {
    let mut output = Vec::new();
    let history = history_of(0, 8, b"0123456789");
    // 8 literals fill the window; the match then reaches 2 bytes into the dictionary.
    let error = execute_sequences(&mut output, b"abcdefgh", &[sequence(8, 3, 10)], &history);
    assert_eq!(
        error,
        Err(ExecutionError::DictionaryDropped {
            offset: 10,
            decoded_bytes: 8,
            window_size_bytes: 8
        })
    );
}

#[test]
fn neutral_an_offset_equal_to_the_window_is_accepted() {
    let mut output = b"abcd".to_vec();
    let history = history_of(0, 4, &[]);
    execute_sequences(&mut output, &[], &[sequence(0, 4, 4)], &history).unwrap();
    assert_eq!(output, b"abcdabcd");
}

#[test]
fn inverse_a_match_crossing_from_the_dictionary_into_the_frame_reads_both() {
    let mut output = Vec::new();
    let history = history_of(0, 1 << 20, b"wxyz");
    // One literal "a", then 5 bytes from 3 back: "yz" from the dictionary, then "a", "y", "z".
    execute_sequences(&mut output, b"a", &[sequence(1, 5, 3)], &history).unwrap();
    assert_eq!(output, b"ayzayz");
}

#[test]
fn derived_execution_writes_exactly_the_regenerated_size() {
    let sequences = [sequence(3, 9, 2), sequence(0, 5, 1), sequence(2, 4, 6)];
    let literals = b"abcdefg";
    let expected = regenerated_size(&sequences, literals.len(), 1_000).unwrap();
    let mut output = Vec::new();
    execute_sequences(
        &mut output,
        literals,
        &sequences,
        &history_of(0, 1 << 20, &[]),
    )
    .unwrap();
    assert_eq!(output.len(), expected);
}

#[test]
fn derived_execution_errors_name_their_values_in_their_message() {
    let messages = [
        ExecutionError::LiteralsOverrun {
            needed: 6,
            available: 5,
        }
        .to_string(),
        ExecutionError::BlockTooLarge {
            regenerated_bytes: 103,
            block_maximum_bytes: 100,
        }
        .to_string(),
        ExecutionError::OffsetBeyondWindow {
            offset: 1_025,
            window_size_bytes: 1_024,
        }
        .to_string(),
        ExecutionError::DictionaryDropped {
            offset: 10,
            decoded_bytes: 8,
            window_size_bytes: 9,
        }
        .to_string(),
        ExecutionError::OffsetBeyondHistory {
            offset: 7,
            available_bytes: 6,
        }
        .to_string(),
    ];
    let expected_values = [
        ["6", "5"],
        ["103", "100"],
        ["1025", "1024"],
        ["10", "9"],
        ["7", "6"],
    ];
    for (message, values) in messages.iter().zip(expected_values) {
        for value in values {
            assert!(message.contains(value), "{message} lacks {value}");
        }
    }
}

/// The executor is public, and the sequences section never gives it an offset of 0; a caller
/// that does is refused, not answered with a short output.
#[test]
fn breaking_an_offset_of_zero_given_to_the_executor_is_refused() {
    let mut output = b"abc".to_vec();
    let history = history_of(0, 1_024, &[]);

    let error = execute_sequences(&mut output, b"x", &[sequence(1, 3, 0)], &history);

    assert_eq!(error, Err(ExecutionError::ZeroOffset));
}

/// A caller that skips `regenerated_size` and asks for more literals than given is refused.
#[test]
fn breaking_literals_beyond_the_section_given_to_the_executor_are_refused() {
    let mut output = Vec::new();
    let history = history_of(0, 1_024, &[]);

    let error = execute_sequences(&mut output, b"ab", &[sequence(3, 0, 1)], &history);

    assert_eq!(
        error,
        Err(ExecutionError::LiteralsOverrun {
            needed: 3,
            available: 2
        })
    );
}

/// A history whose frame would start past the output reaches nothing: refused, where a
/// subtraction used to underflow.
#[test]
fn breaking_a_frame_start_past_the_output_reaches_no_history() {
    let mut output = b"ab".to_vec();
    let history = history_of(5, 1_024, &[]);

    let error = execute_sequences(&mut output, &[], &[sequence(0, 1, 1)], &history);

    assert_eq!(
        error,
        Err(ExecutionError::OffsetBeyondHistory {
            offset: 1,
            available_bytes: 0
        })
    );
}
