// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The features. `compress` and `decompress`: each half builds alone, does its work, and leaves the other out.
//! `std`: without it the crate takes `alloc` alone, and writes the same frames.
//!
//! These tests call `cargo`, in a folder of their own below `target`.

#![allow(
    clippy::unwrap_used,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

mod support;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use bitcoin2050_zstd::parameters::DEFAULT_LONG_DISTANCE_WINDOW_LOG;
use bitcoin2050_zstd::stream::encode_all;
use bitcoin2050_zstd::{
    CompressionLevel, CompressionParameter, CompressionParameters, compress_with_parameters,
};
use support::inputs::input_named;

const CONTENT: &[u8] = b"written by the whole crate, read by a half of it";

/// A program that has the decompressor alone.
const OPENING_PROGRAM: &str = r"
use std::io::{stdin, stdout};

fn main() -> std::io::Result<()> {
    bitcoin2050_zstd::stream::copy_decode(stdin(), stdout())
}
";

/// A program whose compressor has no standard library: two frames of its input, the second with far matches.
const PACKING_PROGRAM: &str = r"
use std::io::{Read, Write, stdin, stdout};

use bitcoin2050_zstd::parameters::DEFAULT_LONG_DISTANCE_WINDOW_LOG;
use bitcoin2050_zstd::{
    CompressionLevel, CompressionParameter, CompressionParameters, compress_with_parameters,
};

fn main() {
    let mut content = Vec::new();
    stdin().read_to_end(&mut content).unwrap();
    let mut parameters = CompressionParameters::new(CompressionLevel::FASTEST);
    stdout().write_all(&compress_with_parameters(&content, &parameters)).unwrap();
    let window = Some(DEFAULT_LONG_DISTANCE_WINDOW_LOG);
    parameters.set(CompressionParameter::LongDistance(window)).unwrap();
    stdout().write_all(&compress_with_parameters(&content, &parameters)).unwrap();
}
";

/// A library that has no standard library, and says itself what a panic does: the compiler refuses it when anything it
/// is built with brings the standard library, which says so too.
const BARE_LIBRARY: &str = r"
#![no_std]

extern crate alloc;

use alloc::vec::Vec;
use core::panic::PanicInfo;

use bitcoin2050_zstd::{DecoderLimits, EncoderOptions, compress, decompress};

#[panic_handler]
fn stop(_: &PanicInfo) -> ! {
    loop {}
}

pub fn there_and_back(content: &[u8]) -> Option<Vec<u8>> {
    let frame = compress(content, &EncoderOptions::default());
    decompress(&frame, &DecoderLimits::for_output(1 << 20), None).ok()
}
";

/// A folder of this file's own, one per use: two calls of `cargo` in one would wait for each other.
fn scratch(name: &str) -> PathBuf {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("features-{name}"));
    fs::create_dir_all(&folder).unwrap();
    folder
}

/// `cargo <arguments>` in `package`, without the network.
fn cargo(package: &Path, target: &Path, arguments: &[&str]) -> Output {
    let program = std::env::var_os("CARGO").unwrap();
    Command::new(program)
        .args(arguments)
        .args(["--offline", "--target-dir"])
        .arg(target)
        .current_dir(package)
        .output()
        .unwrap()
}

/// Checks the library with `features` alone; what the compiler says of it.
fn check_with(features: &str) -> (bool, String) {
    let crate_folder = Path::new(env!("CARGO_MANIFEST_DIR"));
    let target = scratch(&format!("check-{}", features.replace(',', "-")));
    let arguments = [
        "check",
        "--lib",
        "--no-default-features",
        "--features",
        features,
    ];
    let output = cargo(crate_folder, &target, &arguments);
    let said = String::from_utf8(output.stderr).unwrap();
    (output.status.success(), said)
}

/// The source files that the check of `features` has read, from the list the compiler leaves.
fn files_read_with(features: &str) -> String {
    let dependencies = scratch(&format!("check-{features}")).join("debug");
    let mut folders = vec![dependencies];
    let mut lists = String::new();
    while let Some(folder) = folders.pop() {
        for entry in fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                folders.push(path);
            } else if path.extension().is_some_and(|extension| extension == "d") {
                lists.push_str(&fs::read_to_string(path).unwrap());
            }
        }
    }
    lists
}

/// A package that has the crate with `features` alone, and `source` in `src/<root>`.
fn package_with(name: &str, features: &str, (root, source): (&str, &str)) -> PathBuf {
    let package = scratch(name);
    fs::create_dir_all(package.join("src")).unwrap();
    let manifest = format!(
        "[package]\nname = \"{name}\"\nversion = \"0.0.0\"\nedition = \"2024\"\n\n[dependencies.bitcoin2050-zstd]\n\
         path = '{}'\ndefault-features = false\nfeatures = [{features}]\n\n[workspace]\n",
        env!("CARGO_MANIFEST_DIR")
    );
    fs::write(package.join("Cargo.toml"), manifest).unwrap();
    fs::write(package.join("src").join(root), source).unwrap();
    package
}

/// Builds `package` and returns what the compiler says of it.
fn build(package: &Path) -> (bool, String) {
    let built = cargo(package, &package.join("target"), &["build"]);
    (
        built.status.success(),
        String::from_utf8(built.stderr).unwrap(),
    )
}

/// Builds a program that has the crate with `features` alone, gives it `input` and returns what it writes.
fn run_with(name: &str, features: &str, program: &str, input: &[u8]) -> Vec<u8> {
    let package = package_with(name, features, ("main.rs", program));
    let (is_built, said) = build(&package);
    assert!(is_built, "{said}");
    let input_path = package.join("input");
    fs::write(&input_path, input).unwrap();
    let folder = package.join("target/debug");
    let program_path = folder
        .join(name)
        .with_extension(std::env::consts::EXE_EXTENSION);
    let output = Command::new(program_path)
        .stdin(fs::File::open(input_path).unwrap())
        .output()
        .unwrap();
    assert!(output.status.success());
    output.stdout
}

#[test]
fn passing_each_half_alone_builds_without_a_warning() {
    let halves = ["compress", "decompress", "compress,decompress"];
    let with_std = halves.map(|features| format!("{features},std"));
    for features in halves
        .into_iter()
        .chain(with_std.iter().map(String::as_str))
    {
        let (is_built, said) = check_with(features);
        assert!(is_built, "{features}: {said}");
        assert!(!said.contains("warning"), "{features}: {said}");
    }
}

#[test]
fn passing_a_library_without_std_compresses_and_decompresses() {
    let features = r#""compress", "decompress""#;
    let package = package_with("bare", features, ("lib.rs", BARE_LIBRARY));
    let (is_built, said) = build(&package);
    assert!(is_built, "{said}");
}

/// Without the standard library, the compiler refuses a reader and names the feature that has it.
#[test]
fn breaking_a_reader_asked_for_without_std_is_refused_with_the_feature() {
    let package = package_with("reader", r#""decompress""#, ("main.rs", OPENING_PROGRAM));
    let (is_built, said) = build(&package);
    assert!(!is_built);
    assert!(said.contains("copy_decode"), "{said}");
    assert!(said.contains(r#"feature = "std""#), "{said}");
}

#[test]
fn breaking_neither_half_is_refused_with_what_to_do() {
    let (is_built, said) = check_with("");
    assert!(!is_built);
    let sentence =
        "bitcoin2050-zstd needs the feature `compress`, the feature `decompress`, or both";
    assert!(said.contains(sentence), "{said}");
}

#[test]
fn neutral_whoever_names_no_feature_has_the_whole_crate() {
    let manifest = include_str!("../Cargo.toml");
    let default_line = manifest.lines().find(|line| line.starts_with("default = "));
    let every_feature = r#"default = ["compress", "decompress", "std"]"#;
    assert_eq!(default_line, Some(every_feature));
}

#[test]
fn inverse_the_decompressor_alone_opens_what_the_whole_crate_wrote() {
    let frame = encode_all(CONTENT, CompressionLevel::DEFAULT).unwrap();
    let features = r#""decompress", "std""#;
    assert_eq!(run_with("open", features, OPENING_PROGRAM, &frame), CONTENT);
}

/// The jobs that far matches ask for are then done one after the other by the only thread there is.
#[test]
fn derived_the_frames_are_the_same_without_the_standard_library() {
    let content = input_named("text-150k").unwrap().repeat(40);
    let mut parameters = CompressionParameters::new(CompressionLevel::FASTEST);
    let near = compress_with_parameters(&content, &parameters);
    let window = Some(DEFAULT_LONG_DISTANCE_WINDOW_LOG);
    parameters
        .set(CompressionParameter::LongDistance(window))
        .unwrap();
    let far = compress_with_parameters(&content, &parameters);
    let written = run_with("pack", r#""compress""#, PACKING_PROGRAM, &content);
    assert!(written == [near, far].concat());
}

/// Whoever reviews a program that only opens files has no compressor to read.
#[test]
fn derived_the_decompressor_alone_is_built_without_the_compressor() {
    let features = "decompress";
    assert!(check_with(features).0);
    let files = files_read_with(features);
    assert!(files.contains("decode.rs"), "{files}");
    for of_the_compressor in ["encode.rs", "workers.rs", "dictionary_training.rs"] {
        let path = Path::new("src").join(of_the_compressor);
        assert!(!files.contains(path.to_str().unwrap()), "{files}");
    }
}
