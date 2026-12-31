// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! What the benchmark of small messages times is the same work on each side: the same messages, the same dictionary, which knows
//! none of them, and no checksum for anyone.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

#[path = "../benches/support/corpus.rs"]
#[allow(dead_code, reason = "the benchmark uses what the tests do not")]
mod corpus;
#[path = "../benches/support/dictionaries.rs"]
mod dictionaries;
#[path = "../benches/support/messages.rs"]
mod messages;
#[path = "../benches/support/sides.rs"]
#[allow(dead_code, reason = "the other benchmark uses what this one does not")]
mod sides;
mod support;

use std::collections::HashSet;

use bitcoin2050_zstd::Dictionary;
use corpus::{Corpus, Frames};
use messages::{MESSAGE_COUNT, Messages, messages_of};
use sides::Side;
use support::headers::header_of;

const MESSAGE_BYTES: usize = 300;
const MEASURED_LEVELS: [i32; 3] = [1, 3, 9];
/// 2^32 divided by the golden ratio: consecutive numbers become far apart.
const GOLDEN_RATIO: u32 = 0x9E37_79B9;

/// Records that look alike, no two the same.
fn file_of_records() -> Vec<u8> {
    let record = |number: u32| {
        let mixed = number.wrapping_mul(GOLDEN_RATIO);
        format!("{{\"record\":{number},\"key\":\"{mixed:08x}\",\"state\":\"accepted\"}}\n")
    };
    (0..12_000).map(record).collect::<String>().into_bytes()
}

fn messages() -> Messages {
    messages_of(&file_of_records(), MESSAGE_BYTES).unwrap()
}

/// The frames of every side at every level that it writes with a dictionary.
fn frames_of_every_side(messages: &Messages) -> Vec<(Side, i32, Frames)> {
    let corpus = Corpus::new(messages.measured.clone());
    let mut written = Vec::new();
    for side in Side::ALL {
        for level in MEASURED_LEVELS {
            let compress = side.compressor_with(level, &messages.dictionary, MESSAGE_BYTES);
            if let Some(mut compress) = compress {
                let mut frames = corpus.empty_frames();
                corpus.compress(&mut compress, &mut frames);
                written.push((side, level, frames));
            }
        }
    }
    written
}

#[test]
fn passing_every_side_opens_the_messages_of_every_side_with_the_dictionary() {
    let messages = messages();
    let mut corpus = Corpus::new(messages.measured.clone());
    for (writer, level, frames) in frames_of_every_side(&messages) {
        for reader in Side::ALL {
            let mut decompress = reader.decompressor_with(&messages.dictionary);
            let is_given_back = corpus.is_given_back(&frames, &mut decompress);
            assert!(
                is_given_back,
                "{reader:?} reads level {level} of {writer:?}"
            );
        }
    }
}

#[test]
fn breaking_a_file_too_short_for_messages_and_a_dictionary_gives_none() {
    let file = file_of_records();
    let shortest_bytes = 2 * MESSAGE_COUNT * MESSAGE_BYTES;
    assert!(messages_of(&file[..shortest_bytes - 1], MESSAGE_BYTES).is_none());
    assert!(messages_of(&file[..shortest_bytes], MESSAGE_BYTES).is_some());
}

/// An empty cell says that the side does not write this level with a dictionary.
#[test]
fn breaking_a_side_has_no_compressor_for_what_it_does_not_write() {
    let dictionary = messages().dictionary;
    let levels_written_by = |side: Side| -> Vec<i32> {
        let is_written = |level: &i32| {
            side.compressor_with(*level, &dictionary, MESSAGE_BYTES)
                .is_some()
        };
        MEASURED_LEVELS.into_iter().filter(is_written).collect()
    };
    assert_eq!(levels_written_by(Side::Zrip), [1, 3]);
    assert_eq!(levels_written_by(Side::Ruzstd), []);
    assert_eq!(levels_written_by(Side::Mzstd), MEASURED_LEVELS);
}

#[test]
fn neutral_no_message_measured_trains_the_dictionary() {
    let file = file_of_records();
    let messages = messages();
    let measured: HashSet<&[u8]> = messages.measured.iter().map(Vec::as_slice).collect();
    assert_eq!(measured.len(), MESSAGE_COUNT);
    // The messages changed, all of them: the dictionary is the same.
    let mut other_file = file;
    for piece in other_file.as_chunks_mut::<MESSAGE_BYTES>().0 {
        if measured.contains(piece.as_slice()) {
            piece.fill(b'?');
        }
    }
    let of_the_other_file = messages_of(&other_file, MESSAGE_BYTES).unwrap();
    assert_ne!(of_the_other_file.measured, messages.measured);
    assert!(of_the_other_file.dictionary == messages.dictionary);
}

#[test]
fn inverse_the_messages_shrink_with_the_dictionary_more_than_alone() {
    let messages = messages();
    let corpus = Corpus::new(messages.measured.clone());
    for (side, level, frames) in frames_of_every_side(&messages) {
        let mut alone = corpus.empty_frames();
        corpus.compress(&mut side.compressor(level).unwrap(), &mut alone);
        assert!(
            frames.total_bytes() < alone.total_bytes(),
            "{side:?} at level {level}"
        );
    }
}

/// The frame names the dictionary, so no side left it out, and the header is of the same length for all.
#[test]
fn derived_every_frame_names_the_dictionary_and_has_no_checksum() {
    let messages = messages();
    let identifier = Dictionary::parse(&messages.dictionary)
        .unwrap()
        .identifier();
    for (side, level, frames) in frames_of_every_side(&messages) {
        for frame in &frames.by_file {
            let header = header_of(frame.bytes());
            assert_eq!(
                header.dictionary_id,
                Some(identifier),
                "{side:?} at level {level}"
            );
            assert!(!header.has_checksum, "{side:?} at level {level}");
        }
    }
}
