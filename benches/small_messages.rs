// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! This crate, the others written in Rust and the C library on small messages, each compressed and opened alone, on one thread:
//!
//! ```text
//! SILESIA=<folder of the files> cargo bench --bench small_messages            messages of 300, 1,000 and 4,000 bytes
//! SILESIA=<folder of the files> cargo bench --bench small_messages -- 16000   of the lengths given
//! LEVEL=1 SILESIA=<folder of the files> cargo bench --bench small_messages    at another level than 3
//! ```
//!
//! A hundred messages are taken from each file, spread over it. They are measured without a dictionary, then with one
//! that other pieces of the same file trained, prepared once before the first message. A file too short for both is
//! left out, and named.

#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "a benchmark whose files do not read must stop, not measure nothing"
)]

#[path = "support/alternated.rs"]
mod alternated;
#[path = "support/contest.rs"]
mod contest;
#[allow(dead_code, reason = "the other benchmarks read the files whole")]
#[path = "support/corpus.rs"]
mod corpus;
#[path = "support/dictionaries.rs"]
mod dictionaries;
#[path = "support/messages.rs"]
mod messages;
#[path = "support/sides.rs"]
mod sides;

use std::fs;
use std::path::PathBuf;

use contest::{Group, compare, print_head};
use corpus::Corpus;
use messages::{Messages, messages_of};
use sides::Side;

/// The lengths measured when the command names none.
const DEFAULT_MESSAGE_BYTES: [usize; 3] = [300, 1_000, 4_000];
const DEFAULT_LEVEL: i32 = 3;

fn main() {
    let Ok(directory) = std::env::var("SILESIA") else {
        panic!("set SILESIA to the folder that holds the files of the Silesia corpus");
    };
    let level = std::env::var("LEVEL").map_or(DEFAULT_LEVEL, |level| level.parse().unwrap());
    let mut lengths: Vec<usize> = std::env::args()
        .filter_map(|argument| argument.parse().ok())
        .collect();
    if lengths.is_empty() {
        lengths.extend(DEFAULT_MESSAGE_BYTES);
    }
    print_head();
    for message_bytes in lengths {
        let messages = messages_of_every_file(&directory, message_bytes);
        let name = format!("level {level}, messages of {message_bytes} bytes");
        let mut alone: Vec<Group> = messages.iter().map(|one| alone(one, level)).collect();
        compare(&mut alone, &name);
        let with_dictionary = |one| with_dictionary(one, level, message_bytes);
        let mut with_dictionary: Vec<Group> = messages.iter().map(with_dictionary).collect();
        compare(&mut with_dictionary, &format!("{name}, with a dictionary"));
    }
}

fn messages_of_every_file(directory: &str, message_bytes: usize) -> Vec<Messages> {
    let entries = fs::read_dir(directory).unwrap();
    let mut paths: Vec<PathBuf> = entries.map(|entry| entry.unwrap().path()).collect();
    paths.sort();
    let mut messages = Vec::new();
    for path in paths {
        match messages_of(&fs::read(&path).unwrap(), message_bytes) {
            Some(of_this_file) => messages.push(of_this_file),
            None => eprintln!("{} is too short, and left out", path.display()),
        }
    }
    messages
}

fn alone(messages: &Messages, level: i32) -> Group {
    Group {
        corpus: Corpus::new(messages.measured.clone()),
        compressors: Side::ALL.map(|side| side.compressor(level)),
        decompressors: sides::decompressors(),
    }
}

fn with_dictionary(messages: &Messages, level: i32, message_bytes: usize) -> Group {
    let dictionary = &messages.dictionary;
    Group {
        corpus: Corpus::new(messages.measured.clone()),
        compressors: Side::ALL.map(|side| side.compressor_with(level, dictionary, message_bytes)),
        decompressors: Side::ALL.map(|side| side.decompressor_with(dictionary)),
    }
}
