// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! One line of a table for each thing that is measured: every side compresses the same contents, then decompresses the same
//! frames, those of the C library. Every frame is read back by every side before a line is printed.

use std::hint::black_box;

use crate::alternated::alternate;
use crate::corpus::{Corpus, Frames};
use crate::sides::{Compress, Decompress, Side};

const BYTES_PER_MEGABYTE: f64 = 1e6;

/// One value for each column of the table.
type Cells<Value> = [Value; Side::ALL.len()];

/// Contents compressed one after the other by the same compressors.
pub(crate) struct Group {
    pub(crate) corpus: Corpus,
    /// None for a side that does not write the level measured.
    pub(crate) compressors: Cells<Option<Compress>>,
    pub(crate) decompressors: Cells<Decompress>,
}

/// What one side did: its frames, group by group, and the seconds it took.
struct Compressed {
    side: usize,
    frames: Vec<Frames>,
    seconds: f64,
}

pub(crate) fn print_head() {
    let names = Side::ALL.map(Side::name);
    println!("| Operation | {} |", names.join(" | "));
    println!("| --- |{}", " ---: |".repeat(names.len()));
}

/// The lines of one level; `name` ends the first cell of each.
pub(crate) fn compare(groups: &mut [Group], name: &str) {
    let compressed = compress_with_each(groups);
    check_every_frame(groups, &compressed);
    let compression = cells_of(&compressed, |one| one.seconds);
    print_speeds(&format!("Compress, {name}"), groups, compression);
    let sizes = cells_of(&compressed, |one| {
        megabytes_of(one.frames.iter().map(Frames::total_bytes).sum())
    });
    print_sizes(&format!("Size, {name}"), sizes);

    let is_from_the_c_library = |one: &&Compressed| Side::ALL[one.side] == Side::Reference;
    let from_the_c_library = compressed.iter().find(is_from_the_c_library).unwrap();
    let decompression = decompress_with_each(groups, &from_the_c_library.frames);
    print_speeds(
        &format!("Decompress, {name}"),
        groups,
        decompression.map(Some),
    );
}

/// The frames and the time of every side that writes this level.
fn compress_with_each(groups: &mut [Group]) -> Vec<Compressed> {
    let writes = |side: &usize| {
        groups
            .iter()
            .all(|group| group.compressors[*side].is_some())
    };
    let sides: Vec<usize> = (0..Side::ALL.len()).filter(writes).collect();
    let empty_frames = || groups.iter().map(|group| group.corpus.empty_frames());
    let mut frames_by_side: Vec<Vec<Frames>> =
        sides.iter().map(|_| empty_frames().collect()).collect();
    let seconds_by_side = alternate(sides.len(), |index| {
        for (group, frames) in groups.iter_mut().zip(&mut frames_by_side[index]) {
            let compress = group.compressors[sides[index]].as_mut().unwrap();
            group.corpus.compress(compress, frames);
        }
    });
    let measured = sides.into_iter().zip(frames_by_side).zip(seconds_by_side);
    let compressed = measured.map(|((side, frames), seconds)| Compressed {
        side,
        frames,
        seconds,
    });
    compressed.collect()
}

/// The seconds each side takes to read the frames of each group.
fn decompress_with_each(groups: &mut [Group], frames_by_group: &[Frames]) -> Cells<f64> {
    let seconds = alternate(Side::ALL.len(), |side| {
        for (group, frames) in groups.iter_mut().zip(frames_by_group) {
            let decompress = &mut group.decompressors[side];
            black_box(group.corpus.decompress(frames, decompress));
        }
    });
    std::array::from_fn(|side| seconds[side])
}

fn check_every_frame(groups: &mut [Group], compressed: &[Compressed]) {
    for one in compressed {
        for (group, frames) in groups.iter_mut().zip(&one.frames) {
            for decompress in &mut group.decompressors {
                assert!(group.corpus.is_given_back(frames, decompress));
            }
        }
    }
}

/// One value per column, none for a side that does not write the level.
fn cells_of(
    compressed: &[Compressed],
    value_of: impl Fn(&Compressed) -> f64,
) -> Cells<Option<f64>> {
    std::array::from_fn(|side| {
        let written = compressed.iter().find(|one| one.side == side);
        written.map(&value_of)
    })
}

/// Speeds in MB/s and, beside each other side, how many times faster this crate is.
fn print_speeds(operation: &str, groups: &[Group], seconds: Cells<Option<f64>>) {
    let content_bytes = groups
        .iter()
        .map(|group| group.corpus.content_bytes())
        .sum();
    let megabytes = megabytes_of(content_bytes);
    let our_seconds = seconds[0].unwrap();
    let cells = seconds.map(|seconds| {
        seconds.map_or(String::new(), |seconds| {
            let times_faster = seconds / our_seconds;
            format!("{:.0} MB/s ({times_faster:.2}×)", megabytes / seconds)
        })
    });
    println!("| {operation} | {} |", cells.join(" | "));
}

fn print_sizes(operation: &str, megabytes: Cells<Option<f64>>) {
    let cells = megabytes
        .map(|megabytes| megabytes.map_or(String::new(), |value| format!("{value:.2} MB")));
    println!("| {operation} | {} |", cells.join(" | "));
}

/// A sum of file sizes, exact in an `f64` far above any corpus.
#[expect(clippy::cast_precision_loss, reason = "sizes far below 2^53")]
fn megabytes_of(bytes: usize) -> f64 {
    bytes as f64 / BYTES_PER_MEGABYTE
}
