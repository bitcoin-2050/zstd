// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Inputs of the interoperability vectors, generated from fixed seeds so that only the frames
//! are committed. Shared by the tests and by `examples/write_inputs.rs`.

/// `SplitMix64` (Steele, Lea, Flood, "Fast splittable pseudorandom number generators",
/// OOPSLA 2014): a public-domain generator, enough for reproducible test data.
pub(crate) struct SeededBytes {
    state: u64,
}

const SPLITMIX_INCREMENT: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_MULTIPLIER_1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_MULTIPLIER_2: u64 = 0x94D0_49BB_1331_11EB;

impl SeededBytes {
    pub(crate) fn new(seed: u64) -> SeededBytes {
        SeededBytes { state: seed }
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(SPLITMIX_INCREMENT);
        let mut mixed = self.state;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(SPLITMIX_MULTIPLIER_1);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(SPLITMIX_MULTIPLIER_2);
        mixed ^ (mixed >> 31)
    }

    /// A value in `0..bound` (bound > 0).
    pub(crate) fn below(&mut self, bound: u64) -> u64 {
        self.next_u64() % bound
    }

    pub(crate) fn next_byte(&mut self) -> u8 {
        let [low_byte, ..] = self.next_u64().to_le_bytes();
        low_byte
    }

    /// A value in `0..bound` as an index or a length.
    pub(crate) fn below_usize(&mut self, bound: usize) -> usize {
        let bound_wide = u64::try_from(bound).unwrap_or(u64::MAX);
        usize::try_from(self.below(bound_wide)).unwrap_or(0)
    }

    pub(crate) fn fill(&mut self, output: &mut Vec<u8>, byte_count: usize) {
        for _ in 0..byte_count {
            output.push(self.next_byte());
        }
    }
}

/// A short vocabulary: text made of it compresses like prose.
const WORDS: [&str; 24] = [
    "bloc",
    "chaîne",
    "nœud",
    "pair",
    "transaction",
    "sortie",
    "entrée",
    "script",
    "signature",
    "hachage",
    "fenêtre",
    "zstd",
    "huffman",
    "séquence",
    "littéral",
    "décalage",
    "the",
    "of",
    "and",
    "block",
    "witness",
    "merkle",
    "taproot",
    "mempool",
];

fn text(seed: u64, byte_count: usize) -> Vec<u8> {
    let mut generator = SeededBytes::new(seed);
    let mut output = Vec::with_capacity(byte_count + 16);
    while output.len() < byte_count {
        let word_index = generator.below_usize(WORDS.len());
        let word = WORDS.get(word_index).copied().unwrap_or_default();
        output.extend_from_slice(word.as_bytes());
        let separator = if generator.below(12) == 0 {
            b'\n'
        } else {
            b' '
        };
        output.push(separator);
    }
    output.truncate(byte_count);
    output
}

fn random(seed: u64, byte_count: usize) -> Vec<u8> {
    let mut generator = SeededBytes::new(seed);
    let mut output = Vec::with_capacity(byte_count);
    generator.fill(&mut output, byte_count);
    output
}

/// Long runs of one byte: RLE blocks and long overlapping matches.
fn runs(seed: u64, byte_count: usize) -> Vec<u8> {
    let mut generator = SeededBytes::new(seed);
    let mut output = Vec::with_capacity(byte_count);
    while output.len() < byte_count {
        let run_length = 1 + generator.below_usize(40_000);
        let byte = generator.next_byte();
        output.extend(std::iter::repeat_n(byte, run_length));
    }
    output.truncate(byte_count);
    output
}

/// Fixed-size records with repeated fields and a few random ones, like transactions.
fn records(seed: u64, byte_count: usize) -> Vec<u8> {
    let mut generator = SeededBytes::new(seed);
    let mut output = Vec::with_capacity(byte_count + 64);
    let mut record_number: u32 = 0;
    while output.len() < byte_count {
        output.extend_from_slice(b"{\"version\":2,\"locktime\":0,\"input\":");
        output.extend_from_slice(record_number.to_string().as_bytes());
        output.extend_from_slice(b",\"script\":\"76a914");
        for _ in 0..20 {
            let nibble_pair = generator.next_byte();
            output.extend_from_slice(format!("{nibble_pair:02x}").as_bytes());
        }
        output.extend_from_slice(b"88ac\",\"sequence\":4294967295}\n");
        record_number += 1 + u32::try_from(generator.below(3)).unwrap_or(0);
    }
    output.truncate(byte_count);
    output
}

/// Text and random data alternating, so blocks switch between compressed and raw.
fn mixed(seed: u64, byte_count: usize) -> Vec<u8> {
    let mut generator = SeededBytes::new(seed);
    let mut output = Vec::with_capacity(byte_count);
    let mut part = 0_u64;
    while output.len() < byte_count {
        let part_length = 1_000 + generator.below_usize(30_000);
        if part.is_multiple_of(2) {
            output.extend(text(seed + part, part_length));
        } else {
            output.extend(random(seed + part, part_length));
        }
        part += 1;
    }
    output.truncate(byte_count);
    output
}

/// Bytes of random data repeated at the two ends of [`far_repeat`].
const FAR_REPEAT_PATTERN_BYTES: usize = 65_536;
/// Zeros between the two copies: the copies end up 8 MiB and 64 KiB apart, beyond the 8 MiB
/// window of the reference's level 19 (`windowLog` 23) and within that of level 22, so that
/// only level 22 finds the second copy.
const FAR_REPEAT_GAP_BYTES: usize = 8 * 1024 * 1024;

/// Random data, a long run of zeros, then the same random data again.
fn far_repeat(seed: u64) -> Vec<u8> {
    let pattern = random(seed, FAR_REPEAT_PATTERN_BYTES);
    let mut output = Vec::with_capacity(2 * FAR_REPEAT_PATTERN_BYTES + FAR_REPEAT_GAP_BYTES);
    output.extend_from_slice(&pattern);
    output.resize(FAR_REPEAT_PATTERN_BYTES + FAR_REPEAT_GAP_BYTES, 0);
    output.extend_from_slice(&pattern);
    output
}

/// The inputs of the vectors, by name. The sizes cover the edge cases of the format:
/// empty, one byte, one block exactly (128 KiB) and one byte more, several blocks.
pub(crate) fn input_named(name: &str) -> Option<Vec<u8>> {
    let input = match name {
        "empty" => Vec::new(),
        "one-byte" => vec![0x5A],
        "text-1k" => text(1, 1_000),
        "text-150k" => text(2, 150_000),
        "text-block-exact" => text(3, 131_072),
        "text-block-plus-one" => text(4, 131_073),
        "random-20k" => random(5, 20_000),
        "runs-300k" => runs(6, 300_000),
        "records-40k" => records(7, 40_000),
        "mixed-80k" => mixed(8, 80_000),
        "dictionary-samples" => records(9, 200_000),
        "raw-dictionary" => records(10, 4_000),
        "far-repeat-8m" => far_repeat(11),
        _ => return None,
    };
    Some(input)
}

/// The inputs of the vectors at the size of a file, past every table and window made for less: 6 MB
/// each.
pub(crate) fn large_inputs() -> [(&'static str, Vec<u8>); 4] {
    const LARGE_BYTES: usize = 6_000_000;
    [
        ("text", text(12, LARGE_BYTES)),
        ("runs", runs(13, LARGE_BYTES)),
        ("records", records(14, LARGE_BYTES)),
        ("mixed", mixed(15, LARGE_BYTES)),
    ]
}

/// Every input name, in a fixed order.
pub(crate) const INPUT_NAMES: [&str; 13] = [
    "empty",
    "one-byte",
    "text-1k",
    "text-150k",
    "text-block-exact",
    "text-block-plus-one",
    "random-20k",
    "runs-300k",
    "records-40k",
    "mixed-80k",
    "dictionary-samples",
    "raw-dictionary",
    "far-repeat-8m",
];
