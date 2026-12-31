// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The reference's vectors committed in `tests/vectors/` and their manifest; the inputs are
//! regenerated from their seeds.

use std::fs;
use std::path::PathBuf;

use super::inputs::input_named;
use bitcoin2050_zstd::Dictionary;

pub(crate) fn vectors_directory() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/vectors")
}

pub(crate) fn read_vector(file_name: &str) -> Vec<u8> {
    fs::read(vectors_directory().join(file_name)).unwrap()
}

/// One line of `manifest.tsv`.
pub(crate) struct ManifestEntry {
    pub(crate) vector: String,
    pub(crate) original: Vec<u8>,
    pub(crate) dictionary: Option<String>,
    pub(crate) command: String,
}

pub(crate) fn manifest() -> Vec<ManifestEntry> {
    let text = fs::read_to_string(vectors_directory().join("manifest.tsv")).unwrap();
    let mut entries = Vec::new();
    for line in text.lines().skip(1) {
        let fields: Vec<&str> = line.split('\t').collect();
        let mut original = Vec::new();
        for input_name in fields[1].split('+') {
            original.extend(input_named(input_name).unwrap());
        }
        let dictionary = (fields[2] != "-").then(|| fields[2].to_owned());
        entries.push(ManifestEntry {
            vector: fields[0].to_owned(),
            original,
            dictionary,
            command: fields[3].to_owned(),
        });
    }
    entries
}

pub(crate) fn load_dictionary(file_name: &str) -> Dictionary {
    Dictionary::parse(&read_vector(file_name)).unwrap()
}
