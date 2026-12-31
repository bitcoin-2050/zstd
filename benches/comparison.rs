// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! This crate, the others written in Rust (`mzstd`, `zrip`, `ruzstd`) and the C library, one thread
//! each, on the twelve files of the Silesia corpus, each compressed whole:
//!
//! ```text
//! SILESIA=<folder of the files> cargo bench --bench comparison         levels 1, 3 and 9, about a minute
//! SILESIA=<folder of the files> cargo bench --bench comparison -- 19   the levels given
//! ```
//!
//! At each level the same files are compressed by each side, then the frames of the C library are
//! decompressed by each side. Every frame is read back by every side before a line is printed.
//! Levels 1, 3, 5 and 6 are measured again on the same files cut into pieces of 64 KB, then of 16 KB, a
//! small frame each. A side that does not write a level has an empty cell on its line. Beside the
//! speed of each other side comes how many times faster this crate is.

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
#[path = "support/corpus.rs"]
mod corpus;
#[path = "support/sides.rs"]
mod sides;

use std::path::Path;

use contest::{Group, compare, print_head};
use corpus::Corpus;
use sides::Side;

/// The levels measured when the command names none.
const DEFAULT_LEVELS: [i32; 3] = [1, 3, 9];
/// The levels and the pieces of the small frames.
const SMALL_FRAME_LEVELS: [i32; 4] = [1, 3, 5, 6];
const SMALL_FRAME_CONTENTS: [(usize, &str); 2] = [
    (64 * 1024, ", pieces of 64 KB"),
    (16 * 1024, ", pieces of 16 KB"),
];

fn main() {
    let Ok(directory) = std::env::var("SILESIA") else {
        panic!("set SILESIA to the folder that holds the files of the Silesia corpus");
    };
    let directory = Path::new(&directory);
    let mut levels: Vec<i32> = std::env::args()
        .filter_map(|argument| argument.parse().ok())
        .collect();
    if levels.is_empty() {
        levels.extend(DEFAULT_LEVELS);
    }
    print_head();
    for level in levels {
        compare_level(Corpus::of_directory(directory), level, "");
        if SMALL_FRAME_LEVELS.contains(&level) {
            for (content_bytes, cut) in SMALL_FRAME_CONTENTS {
                let pieces = Corpus::of_directory(directory).cut_into_pieces(content_bytes);
                compare_level(pieces, level, cut);
            }
        }
    }
}

/// The lines of one level; `cut` says how the files are cut.
fn compare_level(corpus: Corpus, level: i32, cut: &str) {
    let files = Group {
        corpus,
        compressors: Side::ALL.map(|side| side.compressor(level)),
        decompressors: sides::decompressors(),
    };
    compare(&mut [files], &format!("level {level}{cut}"));
}
