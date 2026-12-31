// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The frames of the inputs of the vectors, at every level, whole and in pieces as small as a message, are held to
//! digests kept in the repository (`tests/vectors/input-digests.tsv`), as those of one fixed input are in
//! `frames_reproducible.rs`. An encoder that makes a worse choice still writes a frame that reads back: these lines
//! alone say that a choice has changed, and whether the frames grew. That the frames are right, the C library says,
//! which opens each of them here.
//!
//! The commit that changes a choice writes them again, from this test's own output.

#![allow(clippy::unwrap_used, reason = "a test stops at the first surprise")]

use std::fmt::Write as _;
use std::path::Path;

use bitcoin2050_zstd::encode::{ChecksumOption, CompressionLevel, EncoderOptions, compress};
use bitcoin2050_zstd::xxhash64::xxh64;

use super::support::inputs::{INPUT_NAMES, input_named};

/// The fastest, then each way to search and each depth of it, up to the slowest.
const LEVELS: [i32; 14] = [-5, 1, 2, 3, 4, 5, 6, 8, 12, 13, 16, 18, 19, 22];
/// A message, a page, a small file: each has its own tables at most levels.
const PIECE_SIZES_BYTES: [usize; 3] = [1_000, 9_000, 60_000];
/// Two pieces of a size say as much as all of them.
const PIECES_OF_A_SIZE: usize = 2;
/// Eight mebibytes of zeros between two copies: too long for every level.
const LEFT_OUT: &str = "far-repeat-8m";

/// The input whole, then its first pieces of each size.
fn pieces_of(input: &[u8]) -> Vec<&[u8]> {
    let mut pieces = vec![input];
    for piece_bytes in PIECE_SIZES_BYTES {
        pieces.extend(input.chunks_exact(piece_bytes).take(PIECES_OF_A_SIZE));
    }
    pieces
}

/// One line for each input and each level: the name, the level, the bytes of the frames and their digest.
fn digest_lines() -> String {
    let mut lines = String::from("input\tlevel\tframes_bytes\txxh64\n");
    for name in INPUT_NAMES.into_iter().filter(|name| *name != LEFT_OUT) {
        let input = input_named(name).unwrap();
        for level in LEVELS {
            let options = EncoderOptions::new(CompressionLevel::new(level).unwrap())
                .with_checksum(ChecksumOption::Omitted);
            let mut frames = Vec::new();
            for piece in pieces_of(&input) {
                let frame = compress(piece, &options);
                let opened = zstd::bulk::decompress(&frame, piece.len()).unwrap();
                assert!(opened == piece, "{name}, level {level}");
                frames.extend(frame);
            }
            let digest = xxh64(&frames, 0);
            writeln!(lines, "{name}\t{level}\t{}\t{digest:016x}", frames.len()).unwrap();
        }
    }
    lines
}

#[test]
fn derived_the_frames_of_every_input_have_their_kept_digests() {
    let kept = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/vectors/input-digests.tsv");
    let expected = std::fs::read_to_string(&kept).unwrap_or_default();

    let found = digest_lines();

    let changed: Vec<_> = found
        .lines()
        .zip(expected.lines())
        .filter(|(now, before)| now != before)
        .collect();
    assert!(
        found == expected,
        "other frames than those of {}: {changed:#?}\n{found}",
        kept.display()
    );
}
