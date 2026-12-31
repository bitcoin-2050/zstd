// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! What the benchmark times is the same work on each side: the same files, the same frames, the
//! same bytes given back, and no checksum for anyone.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

#[path = "../benches/support/corpus.rs"]
#[allow(dead_code, reason = "the benchmark uses what the tests do not")]
mod corpus;
#[path = "../benches/support/sides.rs"]
mod sides;
mod support;

use corpus::{Corpus, Frames};
use sides::{Compress, Side, decompressors};
use support::headers::header_of;
use support::inputs::input_named;

const MEASURED_LEVELS: [i32; 4] = [sides::RUZSTD_LEVEL, 3, 9, 19];

fn small_corpus() -> Corpus {
    let names = ["text-150k", "records-40k", "mixed-80k", "random-20k"];
    Corpus::new(names.map(|name| input_named(name).unwrap()).to_vec())
}

fn compressors() -> Vec<Compress> {
    let mut compressors = vec![sides::ruzstd_compressor()];
    for level in MEASURED_LEVELS {
        compressors.push(sides::our_compressor(level));
        compressors.push(sides::c_compressor(level));
    }
    compressors
}

fn frames_of(corpus: &Corpus, compress: &mut Compress) -> Frames {
    let mut frames = corpus.empty_frames();
    corpus.compress(compress, &mut frames);
    frames
}

#[test]
fn passing_every_side_gives_back_the_files_from_the_frames_of_every_side() {
    let mut corpus = small_corpus();
    for mut compress in compressors() {
        let frames = frames_of(&corpus, &mut compress);
        for mut decompress in decompressors() {
            assert!(corpus.is_given_back(&frames, &mut decompress));
        }
    }
}

#[test]
fn breaking_the_check_before_the_measure_sees_one_wrong_byte() {
    let mut corpus = small_corpus();
    let mut frames = frames_of(&corpus, &mut sides::our_compressor(1));
    let mut other_file = input_named("text-150k").unwrap();
    other_file[70_000] ^= 1;
    let other_corpus = Corpus::new(vec![other_file]);
    let mut other_frames = frames_of(&other_corpus, &mut sides::our_compressor(1));
    frames.by_file[0] = other_frames.by_file.remove(0);
    for mut decompress in decompressors() {
        assert!(!corpus.is_given_back(&frames, &mut decompress));
    }
}

#[test]
fn neutral_no_side_writes_a_checksum() {
    let corpus = small_corpus();
    for mut compress in compressors() {
        for frame in frames_of(&corpus, &mut compress).by_file {
            let header = header_of(frame.bytes());
            assert!(!header.has_checksum);
        }
    }
}

/// The buffers of a side are kept from one run to the next: its frames must not change for it.
#[test]
fn inverse_a_second_run_in_the_same_buffers_writes_the_same_frames() {
    let corpus = small_corpus();
    for mut compress in compressors() {
        let first_frames = frames_of(&corpus, &mut compress);
        let mut frames = frames_of(&corpus, &mut compress);
        corpus.compress(&mut compress, &mut frames);
        assert_eq!(frames.total_bytes(), first_frames.total_bytes());
        for (frame, first_frame) in frames.by_file.iter().zip(&first_frames.by_file) {
            assert!(frame.bytes() == first_frame.bytes());
        }
    }
}

#[test]
fn derived_every_side_decompresses_the_whole_corpus_in_a_timed_run() {
    let mut corpus = small_corpus();
    let content_bytes = corpus.content_bytes();
    let frames = frames_of(&corpus, &mut sides::c_compressor(3));
    for mut decompress in decompressors() {
        assert_eq!(corpus.decompress(&frames, &mut decompress), content_bytes);
    }
}

/// Every side beside every level measured that it writes.
fn sides_and_levels() -> impl Iterator<Item = (Side, i32)> {
    let levels = [-5, -1, sides::RUZSTD_LEVEL, 3, 4, 9, 19];
    let writes = |(side, level): &(Side, i32)| side.compressor(*level).is_some();
    Side::ALL
        .into_iter()
        .flat_map(move |side| levels.map(|level| (side, level)))
        .filter(writes)
}

#[test]
fn passing_every_column_is_read_back_by_every_other_at_each_level_it_writes() {
    let mut corpus = small_corpus();
    for (side, level) in sides_and_levels() {
        let frames = frames_of(&corpus, &mut side.compressor(level).unwrap());
        for reader in Side::ALL {
            let is_given_back = corpus.is_given_back(&frames, &mut reader.decompressor());
            assert!(is_given_back, "{reader:?} reads level {level} of {side:?}");
        }
    }
}

/// An empty cell says that the side does not write this level, never that another level was taken.
#[test]
fn breaking_a_side_has_no_compressor_for_a_level_it_does_not_write() {
    let levels_written_by = |side: Side| -> Vec<i32> {
        let levels = [-8, -7, 1, 3, 4, 5, 22];
        let written = levels
            .into_iter()
            .filter(|level| side.compressor(*level).is_some());
        written.collect()
    };
    assert_eq!(levels_written_by(Side::Zrip), [-7, 1, 3, 4]);
    assert_eq!(levels_written_by(Side::Ruzstd), [sides::RUZSTD_LEVEL]);
}

#[test]
fn neutral_no_column_carries_a_checksum() {
    let corpus = small_corpus();
    for (side, level) in sides_and_levels() {
        for frame in frames_of(&corpus, &mut side.compressor(level).unwrap()).by_file {
            let header = header_of(frame.bytes());
            assert!(!header.has_checksum, "{side:?} at level {level}");
        }
    }
}

#[test]
fn inverse_a_column_kept_for_a_second_run_writes_the_same_frames() {
    let corpus = small_corpus();
    for (side, level) in sides_and_levels() {
        let mut compress = side.compressor(level).unwrap();
        let first_frames = frames_of(&corpus, &mut compress);
        let second_frames = frames_of(&corpus, &mut compress);
        for (first, second) in first_frames.by_file.iter().zip(&second_frames.by_file) {
            assert!(first.bytes() == second.bytes(), "{side:?} at level {level}");
        }
    }
}

#[test]
fn derived_the_columns_are_this_crate_then_those_in_rust_then_the_c_library() {
    let names = Side::ALL.map(Side::name);
    assert_eq!(
        names,
        ["This crate", "mzstd", "zrip", "ruzstd", "C library"]
    );
}
