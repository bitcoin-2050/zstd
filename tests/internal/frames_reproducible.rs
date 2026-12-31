// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The same input gives the same frame, to the last byte, on every machine: the frames of a
//! fixed input at every level are compared with digests kept in the repository
//! (`tests/vectors/frame-digests.tsv`, and `dictionary-frame-digests.tsv` for messages
//! compressed with a dictionary), and no computation that a platform may do its own way
//! chooses a byte.
//!
//! The digests change when the encoder makes other choices: the commit that changes it writes
//! them again, from this test's own output. They must never change with the machine. They say that nothing
//! has changed; that the frames are right, the C library says, which opens each of them here.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]

use std::fmt::Write;
use std::path::{Path, PathBuf};

use bitcoin2050_zstd::decode::decompress;
use bitcoin2050_zstd::dictionary_encode::{EncoderDictionary, compress_with_dictionary};
use bitcoin2050_zstd::encode::{ChecksumOption, CompressionLevel, EncoderOptions, compress};
use bitcoin2050_zstd::limits::DecoderLimits;
use bitcoin2050_zstd::xxhash64::xxh64;

use super::support::sources::product_lines;

const LEVELS: [i32; 25] = [
    -100, -5, -1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
];
const INPUT_BYTES: usize = 300_000;
/// Functions of `f64` whose precision the standard library leaves to the platform
/// ("Unspecified precision" in their documentation).
const PLATFORM_FUNCTIONS: [&str; 12] = [
    "log2", "ln", "log10", "log", "ln_1p", "exp", "exp2", "exp_m1", "powf", "powi", "cbrt", "hypot",
];

/// Whether `line` calls one of them, on a value or by its path.
fn calls_a_platform_function(line: &str) -> bool {
    PLATFORM_FUNCTIONS.iter().any(|name| {
        [".", "f64::", "f32::"]
            .iter()
            .any(|before| line.contains(&format!("{before}{name}(")))
    })
}

fn crate_folder() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

/// `SplitMix64`'s output function (Steele, Lea, Flood, OOPSLA 2014): well-mixed words.
fn split_mix(index: u64) -> u64 {
    let mut mixed = index.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    mixed ^ (mixed >> 31)
}

/// Text, records with counters, scripts with random hashes, runs and random bytes, in
/// turn: every section type, table mode and block type has its place.
fn fixed_input() -> Vec<u8> {
    let words: [&[u8]; 6] = [
        b"block ", b"of the ", b"chain, ", b"height ", b"and ", b"node\n",
    ];
    let mut bytes = Vec::with_capacity(INPUT_BYTES + 64);
    let mut index = 0;
    while bytes.len() < INPUT_BYTES {
        let draw = split_mix(index);
        match (bytes.len() / 15_000) % 5 {
            0 => bytes.extend_from_slice(words[usize::try_from(draw % 6).unwrap()]),
            1 => {
                bytes.extend_from_slice(&index.to_le_bytes());
                bytes.extend_from_slice(&(draw % 5_000).to_le_bytes());
            }
            2 => {
                bytes.extend_from_slice(b"\x76\xa9\x14");
                bytes.extend_from_slice(&draw.to_le_bytes());
                bytes.extend_from_slice(&split_mix(draw).to_le_bytes());
                bytes.extend_from_slice(b"\x88\xac");
            }
            3 => bytes.extend(std::iter::repeat_n(draw.to_le_bytes()[0], 200)),
            _ => bytes.extend_from_slice(&draw.to_le_bytes()),
        }
        index += 1;
    }
    bytes.truncate(INPUT_BYTES);
    bytes
}

fn frame_at(input: &[u8], level: i32) -> Vec<u8> {
    let options = EncoderOptions::new(CompressionLevel::new(level).unwrap())
        .with_checksum(ChecksumOption::Included);
    compress(input, &options)
}

/// One line per level: the level, the frame's bytes and their digest.
fn digest_lines(input: &[u8]) -> String {
    let mut lines = String::from("level\tframe_bytes\txxh64\n");
    for level in LEVELS {
        let frame = frame_at(input, level);
        assert_the_c_library_opens(&frame, &[], input);
        let digest = xxh64(&frame, 0);
        writeln!(lines, "{level}\t{}\t{digest:016x}", frame.len()).unwrap();
    }
    lines
}

/// The digests are those of right frames: the C library gives `message` back from `frame`, with the
/// `dictionary` it was made with, or an empty one.
fn assert_the_c_library_opens(frame: &[u8], dictionary: &[u8], message: &[u8]) {
    let mut c_library = zstd::bulk::Decompressor::with_dictionary(dictionary).unwrap();
    let opened = c_library.decompress(frame, message.len()).unwrap();
    assert!(opened == message, "{} bytes", message.len());
}

/// Messages of every size for a dictionary of `content`: the empty one, a few bytes, some that
/// go on from the dictionary's last bytes or start as it does, one of two blocks.
fn messages_after(content: &[u8]) -> Vec<Vec<u8>> {
    let input = fixed_input();
    let last_bytes = &content[content.len() - 600..];
    vec![
        Vec::new(),
        b"block".to_vec(),
        input[31_000..31_700].to_vec(),
        last_bytes.to_vec(),
        [last_bytes, last_bytes, &input[..300]].concat(),
        content[..20_000].to_vec(),
        input[100_000..250_000].to_vec(),
    ]
}

/// One line per level: the level, the bytes of the messages' frames and their digest. One
/// dictionary is the start of the fixed input, the other a short pattern said again and again.
fn dictionary_digest_lines() -> String {
    let contents = [
        fixed_input()[..40_000].to_vec(),
        b"said again, ".repeat(2_000),
    ];
    let mut lines = String::from("level\tframes_bytes\txxh64\n");
    for level in LEVELS {
        let options = EncoderOptions::new(CompressionLevel::new(level).unwrap());
        let mut frames = Vec::new();
        for content in &contents {
            let dictionary = EncoderDictionary::parse(content).unwrap();
            for message in messages_after(content) {
                let frame = compress_with_dictionary(&message, &options, &dictionary);
                assert_the_c_library_opens(&frame, content, &message);
                frames.extend(frame);
            }
        }
        let digest = xxh64(&frames, 0);
        writeln!(lines, "{level}\t{}\t{digest:016x}", frames.len()).unwrap();
    }
    lines
}

fn rust_files(folder: &Path, files: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(folder).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            rust_files(&path, files);
        } else if path.extension().is_some_and(|extension| extension == "rs") {
            files.push(path);
        }
    }
}

#[test]
fn passing_every_levels_frame_has_its_kept_digest() {
    let kept = crate_folder().join("tests/vectors/frame-digests.tsv");
    let expected = std::fs::read_to_string(&kept).unwrap_or_default();
    let found = digest_lines(&fixed_input());
    assert_eq!(
        found,
        expected,
        "this machine writes other frames, or the encoder changed: {}",
        kept.display()
    );
}

#[test]
fn passing_every_levels_frames_with_a_dictionary_have_their_kept_digest() {
    let kept = crate_folder().join("tests/vectors/dictionary-frame-digests.tsv");
    let expected = std::fs::read_to_string(&kept).unwrap_or_default();
    assert_eq!(dictionary_digest_lines(), expected, "{}", kept.display());
}

/// The digest tells two frames apart: another input gives other frames.
#[test]
fn breaking_another_input_has_other_digests() {
    let mut input = fixed_input();
    let one_level = |bytes: &[u8]| xxh64(&frame_at(bytes, 1), 0);
    let before = one_level(&input);
    input[INPUT_BYTES / 2] ^= 1;
    assert_ne!(one_level(&input), before);
}

/// Compressing twice, once on another thread, gives the same frame.
#[test]
fn neutral_another_thread_writes_the_same_frame() {
    let input = fixed_input();
    let here = frame_at(&input, 9);
    let there = std::thread::scope(|scope| scope.spawn(|| frame_at(&input, 9)).join().unwrap());
    assert_eq!(here, there);
}

#[test]
fn inverse_every_frame_reads_back() {
    let input = fixed_input();
    for level in LEVELS {
        let limits = DecoderLimits::new(1 << 27, 1 << 27);
        let read_back = decompress(&frame_at(&input, level), &limits, None).unwrap();
        assert_eq!(read_back, input, "level {level}");
    }
}

/// No function whose result a platform may choose is called outside the tests.
#[test]
fn derived_no_platform_dependent_function_is_called() {
    let mut files = Vec::new();
    rust_files(&crate_folder().join("src"), &mut files);
    assert!(files.len() > 30, "{}", files.len());
    let mut calls = String::new();
    for file in files {
        let source = std::fs::read_to_string(&file).unwrap();
        for (number, line) in product_lines(&source) {
            if calls_a_platform_function(line) {
                writeln!(calls, "{}:{number}: {line}", file.display()).unwrap();
            }
        }
    }
    assert_eq!(calls, "");
}

/// The rule reads what comes after an import made for the tests, and sees a function called by its path.
#[test]
fn breaking_a_platform_function_is_seen_wherever_it_is_called() {
    let source = "\
#[cfg(test)]
use std::vec::Vec;
fn first(value: f64) -> f64 { value.log2() }
#[cfg(test)]
mod tests {
    fn of_the_tests(value: f64) -> f64 { value.exp() }
}
// value.powi(2)
fn second(value: f64) -> f64 { f64::ln(value) }
fn third(value: u64) -> u32 { value.ilog2() }
";
    let seen: Vec<usize> = product_lines(source)
        .into_iter()
        .filter(|(_, line)| calls_a_platform_function(line))
        .map(|(number, _)| number)
        .collect();
    assert_eq!(seen, [3, 9]);
}
