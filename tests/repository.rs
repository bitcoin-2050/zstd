// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! What the repository promises beyond its code: every source file names its author and its
//! license, and the fuzz targets, a Cargo workspace of their own, follow the same rules as
//! the crate.

use std::fs;
use std::path::{Path, PathBuf};

#[path = "support/sources.rs"]
mod sources;

use sources::{code_of, product_lines};

/// The first two lines of every source file.
const SOURCE_HEADER: &str = "\
// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0
";

/// Where the sources are; what a build writes is elsewhere.
const SOURCE_DIRECTORIES: [&str; 6] = [
    "src",
    "tests",
    "benches",
    "examples",
    "fuzz/src",
    "fuzz/fuzz_targets",
];

fn crate_path(relative_path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(relative_path)
}

fn crate_file(relative_path: &str) -> String {
    fs::read_to_string(crate_path(relative_path)).unwrap()
}

/// Every `.rs` file under `directory`, however deep; none when it does not exist.
fn rust_files_under(directory: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    if !directory.exists() {
        return files;
    }
    for entry in fs::read_dir(directory).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            files.extend(rust_files_under(&path));
        } else if path.extension().is_some_and(|extension| extension == "rs") {
            files.push(path);
        }
    }
    files
}

/// The lines of one `[section]` of a TOML file, comments and blank lines left out.
fn toml_section_lines(toml_text: &str, section_header: &str) -> Vec<String> {
    let mut lines = Vec::new();
    let mut is_inside_section = false;
    for line in toml_text.lines() {
        let trimmed = line.trim();
        let is_section_header = trimmed.starts_with('[') && trimmed.ends_with(']');
        if is_section_header {
            is_inside_section = trimmed == section_header;
            continue;
        }
        let is_meaningful = !trimmed.is_empty() && !trimmed.starts_with('#');
        if is_inside_section && is_meaningful {
            lines.push(trimmed.to_owned());
        }
    }
    lines
}

/// A library that asks for one exact version of another stops whoever needs a later one.
#[test]
fn derived_no_dependency_is_held_at_one_version() {
    let is_held = |dependency: &String| dependency.contains("\"=");
    for manifest in ["Cargo.toml", "fuzz/Cargo.toml"] {
        let mut dependencies = toml_section_lines(&crate_file(manifest), "[dependencies]");
        dependencies.retain(is_held);
        assert_eq!(dependencies, Vec::<String>::new(), "{manifest}");
    }
    // The library has no dependency: the libraries it is compared with, held on purpose, show that the rule sees.
    let mut compared = toml_section_lines(&crate_file("Cargo.toml"), "[dev-dependencies]");
    compared.retain(is_held);
    assert_ne!(compared, Vec::<String>::new());
}

#[test]
fn derived_every_source_file_names_its_author_and_its_license() {
    let mut file_count = 0;
    for directory in SOURCE_DIRECTORIES {
        for path in rust_files_under(&crate_path(directory)) {
            let source = fs::read_to_string(&path).unwrap();
            assert!(source.starts_with(SOURCE_HEADER), "{}", path.display());
            file_count += 1;
        }
    }
    assert_ne!(file_count, 0);
}

/// One line of the crate is `unsafe`: nothing else is, no test, no measure and no fuzz target. It is said here, and not
/// beside that line, for its file is compiled for x86-64 alone.
#[test]
fn derived_one_file_alone_does_what_the_compiler_cannot_check() {
    let keyword = concat!("un", "safe");
    let mut with_the_keyword = Vec::new();
    for directory in SOURCE_DIRECTORIES {
        for path in rust_files_under(&crate_path(directory)) {
            let source = fs::read_to_string(&path).unwrap();
            if code_of(&source).contains(keyword) {
                with_the_keyword.push(path);
            }
        }
    }
    assert_eq!(with_the_keyword, [crate_path("src/processor.rs")]);
}

#[test]
fn derived_the_fuzz_targets_are_under_the_lints_of_the_crate() {
    let crate_manifest = crate_file("Cargo.toml");
    let fuzz_manifest = crate_file("fuzz/Cargo.toml");
    for section_header in ["[lints.rust]", "[lints.clippy]"] {
        let crate_lints = toml_section_lines(&crate_manifest, section_header);
        assert_ne!(crate_lints.len(), 0, "{section_header}");
        assert_eq!(
            toml_section_lines(&fuzz_manifest, section_header),
            crate_lints,
            "{section_header}"
        );
    }
}

/// `cargo deny check` runs in both workspaces, each with the policy beside its manifest.
#[test]
fn derived_the_fuzz_targets_have_the_dependency_policy_of_the_crate() {
    let crate_policy = crate_file("deny.toml");
    let fuzz_policy = crate_file("fuzz/deny.toml");
    for section_header in ["[graph]", "[advisories]", "[sources]"] {
        let crate_rules = toml_section_lines(&crate_policy, section_header);
        assert_ne!(crate_rules.len(), 0, "{section_header}");
        assert_eq!(
            toml_section_lines(&fuzz_policy, section_header),
            crate_rules,
            "{section_header}"
        );
    }
    // What one of the two meets twice is allowed there only: the rules are compared.
    let denials = |policy: &str| {
        let mut lines = toml_section_lines(policy, "[bans]");
        lines.retain(|line| line.ends_with("\"deny\""));
        lines
    };
    assert_ne!(denials(&crate_policy).len(), 0);
    assert_eq!(denials(&fuzz_policy), denials(&crate_policy));
}

/// A target its manifest does not declare is never built, and nothing says so.
#[test]
fn derived_every_fuzz_target_is_declared() {
    let manifest = crate_file("fuzz/Cargo.toml");
    for target in rust_files_under(&crate_path("fuzz/fuzz_targets")) {
        let file_name = target.file_name().unwrap().to_str().unwrap();
        let declaration = format!("path = \"fuzz_targets/{file_name}\"");
        assert!(manifest.contains(&declaration), "{file_name}");
    }
}

/// The dictionary paths are compared with the reference program while fuzzing.
#[test]
fn derived_a_differential_fuzz_target_covers_dictionaries() {
    let mut has_dictionary_differential = false;
    for target in rust_files_under(&crate_path("fuzz/fuzz_targets")) {
        let source = code_of(&fs::read_to_string(target).unwrap());
        let parses_a_dictionary = source.contains("Dictionary::parse");
        let runs_the_reference = source.contains("reference_program()");
        has_dictionary_differential |= parses_a_dictionary && runs_the_reference;
    }
    assert!(has_dictionary_differential);
}

#[test]
fn derived_the_library_has_no_dependency() {
    let manifest = crate_file("Cargo.toml");
    let dependencies = toml_section_lines(&manifest, "[dependencies]");
    assert_eq!(dependencies, Vec::<String>::new());
    // The sections are read: that of the tests holds something.
    let of_the_tests = toml_section_lines(&manifest, "[dev-dependencies]");
    assert_ne!(of_the_tests, Vec::<String>::new());
}

/// The smallest microcontrollers have no `alloc::sync`: `src/shared.rs` says what serves there instead.
#[test]
fn derived_the_count_of_owners_is_chosen_in_one_place() {
    let source = crate_path("src");
    let chooser = source.join("shared.rs");
    for file in rust_files_under(&source) {
        let text = fs::read_to_string(&file).unwrap();
        let is_chosen_here = product_lines(&text)
            .iter()
            .any(|(_, line)| line.contains("use alloc::sync::"));
        assert_eq!(is_chosen_here, file == chooser, "{}", file.display());
    }
}
