// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! This crate and the C library, given the same number of threads, then asked for far matches
//! (`zstd --long`), on the files of a folder put one after the other:
//!
//! ```text
//! SILESIA=<folder> cargo bench --bench threads_and_distance            levels 1, 3 and 9
//! SILESIA=<folder> cargo bench --bench threads_and_distance -- 19      the levels given
//! LONG=27 SILESIA=<folder> cargo bench --bench threads_and_distance    far matches, 2^27 bytes back
//! ```
//!
//! No side writes a checksum. Every frame is read back by both sides before a line is printed.

#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "a benchmark whose files do not read must stop, not measure nothing"
)]

#[path = "support/alternated.rs"]
mod alternated;
#[allow(dead_code, reason = "the other benchmark reads the files one by one")]
#[path = "support/corpus.rs"]
mod corpus;
#[path = "support/sharing.rs"]
mod sharing;
#[allow(dead_code, reason = "the other benchmark has a third side")]
#[path = "support/sides.rs"]
mod sides;

use std::fs;
use std::path::PathBuf;

use alternated::alternate;
use corpus::{Corpus, Frames};
use sharing::Sharing;
use sides::Compress;

/// The levels measured when the command names none.
const DEFAULT_LEVELS: [i32; 3] = [1, 3, 9];
/// None is the calling thread, the frame written whole.
const THREAD_COUNTS: [usize; 5] = [0, 1, 2, 4, 8];
const BYTES_PER_MEGABYTE: f64 = 1e6;

fn main() {
    let Ok(directory) = std::env::var("SILESIA") else {
        panic!("set SILESIA to the folder that holds the files of the corpus, or to any other");
    };
    let long_distance = std::env::var("LONG").ok().map(|log| log.parse().unwrap());
    let mut corpus = Corpus::new(vec![files_as_one(&directory)]);
    let mut levels: Vec<i32> = std::env::args()
        .filter_map(|argument| argument.parse().ok())
        .collect();
    if levels.is_empty() {
        levels.extend(DEFAULT_LEVELS);
    }
    println!("| Level | Threads | This crate | C library |");
    println!("| ---: | ---: | ---: | ---: |");
    for level in levels {
        for threads in THREAD_COUNTS {
            let sharing = Sharing {
                threads,
                long_distance,
            };
            compare(&mut corpus, level, sharing);
        }
    }
}

/// The files of `directory` one after the other, in the order of their names.
fn files_as_one(directory: &str) -> Vec<u8> {
    let entries = fs::read_dir(directory).unwrap();
    let mut paths: Vec<PathBuf> = entries.map(|entry| entry.unwrap().path()).collect();
    paths.sort();
    paths
        .iter()
        .flat_map(|path| fs::read(path).unwrap())
        .collect()
}

/// Times the compression on both sides and prints the speeds and the sizes.
fn compare(corpus: &mut Corpus, level: i32, sharing: Sharing) {
    let mut compressors: [Compress; 2] = [
        sharing::our_compressor(level, sharing),
        sharing::c_compressor(level, sharing),
    ];
    let mut frames_by_side: [Frames; 2] = [corpus.empty_frames(), corpus.empty_frames()];
    let seconds = alternate(compressors.len(), |side| {
        corpus.compress(&mut compressors[side], &mut frames_by_side[side]);
    });
    for frames in &frames_by_side {
        for mut decompress in sharing::decompressors() {
            assert!(corpus.is_given_back(frames, &mut decompress));
        }
    }
    let megabytes = megabytes_of(corpus.content_bytes());
    let cells: Vec<String> = seconds
        .iter()
        .zip(&frames_by_side)
        .map(|(side_seconds, frames)| {
            let speed = megabytes / side_seconds;
            let size = megabytes_of(frames.total_bytes());
            format!("{speed:.0} MB/s, {size:.2} MB")
        })
        .collect();
    println!("| {level} | {} | {} |", sharing.threads, cells.join(" | "));
}

/// A sum of file sizes, exact in an `f64` far above any corpus.
#[expect(clippy::cast_precision_loss, reason = "sizes far below 2^53")]
fn megabytes_of(bytes: usize) -> f64 {
    bytes as f64 / BYTES_PER_MEGABYTE
}
