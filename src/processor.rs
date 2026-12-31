// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! What the processor can do beyond every x86-64, asked when the program runs, and the one line of
//! `unsafe` of this crate.
//!
//! The functions of [`Vectors`] are safe code: no pointer, and every access checked. They are only
//! compiled for a processor with more instructions, and Rust lets such a function be called from code
//! that has the same instructions. The first call, from code made for every processor, is the one that
//! has to be promised: it is here, after the question, and what it gives back is ordinary function
//! pointers. Without these instructions, the usual functions give the same bytes.

use crate::shared_streams::{DecodeLanes, decode_lanes_with_bmi2};
use crate::vector_sequences::{ExecuteGroups, JoinTables, execute_groups, join_tables};
#[cfg(feature = "compress")]
use crate::{
    huffman_encode::{WriteStream, write_stream_with_bmi2},
    sequences_encode::{
        CodeSequences, EncodeInRoom, code_sequences_with_bmi2, encode_in_room_with_bmi2,
    },
};

/// The functions made for a processor with AVX2, BMI1, BMI2 and LZCNT. Having them is the proof that
/// the processor was asked.
#[derive(Clone, Copy)]
pub(crate) struct Vectors {
    pub(crate) join_tables: JoinTables,
    pub(crate) execute_groups: ExecuteGroups,
    pub(crate) decode_lanes: DecodeLanes,
    #[cfg(feature = "compress")]
    pub(crate) code_sequences: CodeSequences,
    #[cfg(feature = "compress")]
    pub(crate) encode_sequences: EncodeInRoom,
    #[cfg(feature = "compress")]
    pub(crate) write_stream: WriteStream,
}

/// The functions, taken where the instructions they are made for are allowed.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
fn vectors_of_this_processor() -> Vectors {
    Vectors {
        join_tables,
        execute_groups,
        decode_lanes: decode_lanes_with_bmi2,
        #[cfg(feature = "compress")]
        code_sequences: code_sequences_with_bmi2,
        #[cfg(feature = "compress")]
        encode_sequences: encode_in_room_with_bmi2,
        #[cfg(feature = "compress")]
        write_stream: write_stream_with_bmi2,
    }
}

/// Whether the processor says it has the older groups that the compiler enables along with AVX2. A
/// processor that has AVX2 has them all, but an emulator can be told to announce AVX2 without one of
/// them, and then refuses an instruction of these functions that it files under the older group.
#[inline]
fn has_what_avx2_brings() -> bool {
    std::arch::is_x86_feature_detected!("avx")
        && std::arch::is_x86_feature_detected!("sse4.2")
        && std::arch::is_x86_feature_detected!("sse4.1")
        && std::arch::is_x86_feature_detected!("ssse3")
        && std::arch::is_x86_feature_detected!("sse3")
}

/// The functions for this processor; `None` if it lacks one of the instructions. The answer is kept by
/// the standard library: asking again costs a load for each.
#[inline]
pub(crate) fn vectors() -> Option<Vectors> {
    if !has_what_avx2_brings() {
        return None;
    }
    let has_all = std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("bmi1")
        && std::arch::is_x86_feature_detected!("bmi2")
        && std::arch::is_x86_feature_detected!("lzcnt");
    if !has_all {
        return None;
    }
    #[expect(
        unsafe_code,
        reason = "the only one: safe functions, called after the question their instructions ask for"
    )]
    // SAFETY: the four groups of instructions that the function is compiled for were just found on
    // this processor, and it asks for nothing else.
    let vectors = unsafe { vectors_of_this_processor() };
    Some(vectors)
}

/// The question, and what is taken for its answer.
#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use super::vectors;

    const SOURCE: &str = include_str!("processor.rs");
    /// The folders of the crate that hold code; a package has `src` and `examples` alone.
    const CODE_FOLDERS: [&str; 5] = ["src", "examples", "tests", "benches", "fuzz/fuzz_targets"];
    /// The four groups of instructions, as every function made for them names them.
    const PROMISE: &str = r#"#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]"#;

    /// Every file of Rust code under `folder`, with its text; nothing if the folder is not there.
    fn code_files_under(folder: &Path) -> Vec<(PathBuf, String)> {
        let Ok(entries) = std::fs::read_dir(folder) else {
            return Vec::new();
        };
        let mut files = Vec::new();
        for entry in entries {
            let path = entry.unwrap().path();
            if path.is_dir() {
                files.extend(code_files_under(&path));
            } else if path.extension().is_some_and(|extension| extension == "rs") {
                let text = std::fs::read_to_string(&path).unwrap();
                files.push((path, text));
            }
        }
        files
    }

    /// Every file of Rust code of the crate.
    fn code_files() -> Vec<(PathBuf, String)> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let files: Vec<(PathBuf, String)> = CODE_FOLDERS
            .iter()
            .flat_map(|folder| code_files_under(&root.join(folder)))
            .collect();
        assert!(files.len() > 50, "{} files found", files.len());
        files
    }

    /// The line without its comment.
    fn code_of(line: &str) -> &str {
        line.split("//").next().unwrap_or(line)
    }

    /// The names between quotes in `text`.
    fn quoted(text: &str) -> Vec<&str> {
        text.split('"').skip(1).step_by(2).collect()
    }

    /// The instructions the promised function is compiled for.
    fn promised() -> Vec<&'static str> {
        let attribute = SOURCE
            .lines()
            .find(|line| line.starts_with("#[target_feature(enable = "))
            .unwrap();
        quoted(attribute)[0].split(',').collect()
    }

    /// The instructions the processor is asked for.
    fn asked() -> Vec<&'static str> {
        let question = SOURCE.split("let has_all = ").nth(1).unwrap();
        quoted(question.split(';').next().unwrap())
    }

    #[test]
    fn passing_a_processor_with_every_instruction_gets_the_functions() {
        let has_all = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("bmi1")
            && std::arch::is_x86_feature_detected!("bmi2")
            && std::arch::is_x86_feature_detected!("lzcnt");
        let has_older_groups = super::has_what_avx2_brings();
        assert_eq!(vectors().is_some(), has_all && has_older_groups);
    }

    #[test]
    fn breaking_nothing_is_promised_that_was_not_asked() {
        assert_eq!(promised(), asked());
    }

    #[test]
    fn neutral_asking_again_gives_the_same_answer() {
        assert_eq!(vectors().is_some(), vectors().is_some());
    }

    #[test]
    fn inverse_nothing_is_asked_that_is_not_promised() {
        assert!(asked().iter().all(|name| promised().contains(name)));
        assert_eq!(asked().len(), 4);
    }

    #[test]
    fn derived_the_question_comes_before_the_only_unsafe_line() {
        let code = SOURCE.split("#[cfg(test)]\nmod tests").next().unwrap();
        let keyword = concat!("unsafe", " {");
        assert_eq!(code.matches(keyword).count(), 1);
        let (before, _) = code.split_once(keyword).unwrap();
        assert!(before.contains("if !has_all {\n        return None;"));
    }

    /// The older groups that the compiler enables with AVX2, from the nearest to the farthest: what
    /// `rustc --emit=llvm-ir` writes for a function of these four groups, less SSE and SSE2 that every
    /// x86-64 has, and `crc32`, which is a part of SSE4.2 for the processor.
    const BROUGHT_BY_AVX2: [&str; 5] = ["avx", "sse4.2", "sse4.1", "ssse3", "sse3"];

    /// The groups asked for by the function that says what AVX2 brings.
    fn asked_with_avx2() -> Vec<&'static str> {
        let function = SOURCE
            .split("fn has_what_avx2_brings() -> bool {")
            .nth(1)
            .unwrap();
        quoted(function.split("\n}").next().unwrap())
    }

    #[test]
    fn passing_the_functions_are_given_when_the_older_groups_are_there_too() {
        let has_older_groups = BROUGHT_BY_AVX2.iter().all(|&name| match name {
            "avx" => std::arch::is_x86_feature_detected!("avx"),
            "sse4.2" => std::arch::is_x86_feature_detected!("sse4.2"),
            "sse4.1" => std::arch::is_x86_feature_detected!("sse4.1"),
            "ssse3" => std::arch::is_x86_feature_detected!("ssse3"),
            "sse3" => std::arch::is_x86_feature_detected!("sse3"),
            other => panic!("{other} has no question here"),
        });
        assert_eq!(super::has_what_avx2_brings(), has_older_groups);
        if vectors().is_some() {
            assert!(has_older_groups);
        }
    }

    #[test]
    fn breaking_a_processor_that_lacks_an_older_group_is_told_before_the_four_are_asked() {
        assert_eq!(asked_with_avx2(), BROUGHT_BY_AVX2);
        let code = SOURCE.split("#[cfg(test)]\nmod tests").next().unwrap();
        let (before_the_four, _) = code.split_once("let has_all = ").unwrap();
        assert!(before_the_four.contains("if !has_what_avx2_brings() {\n        return None;"));
        assert_eq!(code.matches("has_what_avx2_brings()").count(), 2);
    }

    /// The text with each question to the processor replaced by one word, and its spaces by one.
    fn shape_of(text: &str) -> String {
        let mut shape = text.to_owned();
        for name in quoted(text) {
            let question = format!(r#"std::arch::is_x86_feature_detected!("{name}")"#);
            shape = shape.replace(&question, "asked");
        }
        shape.split_whitespace().collect::<Vec<&str>>().join(" ")
    }

    #[test]
    fn breaking_one_answer_of_yes_is_not_enough() {
        let four = SOURCE.split("let has_all = ").nth(1).unwrap();
        let four = four.split(';').next().unwrap();
        assert_eq!(shape_of(four), "asked && asked && asked && asked");
        let older = SOURCE
            .split("fn has_what_avx2_brings() -> bool {")
            .nth(1)
            .unwrap();
        let older = older.split("\n}").next().unwrap();
        assert_eq!(shape_of(older), "asked && asked && asked && asked && asked");
    }

    #[test]
    fn derived_the_answer_is_given_once_and_read_once() {
        let code = SOURCE.split("#[cfg(test)]\nmod tests").next().unwrap();
        assert_eq!(code.matches("let has_all = ").count(), 1);
        assert_eq!(code.matches("has_all").count(), 2);
    }

    #[test]
    fn derived_every_function_made_for_more_instructions_names_the_same_four() {
        assert_eq!(promised().join(","), quoted(PROMISE)[0]);
        let mut functions_elsewhere = 0;
        for (path, text) in code_files() {
            for (number, line) in (1..).zip(text.lines()) {
                let code = code_of(line).trim();
                let is_attribute = code.starts_with("#[") || code.starts_with("#![");
                if !is_attribute || !code.contains("target_feature") {
                    continue;
                }
                assert_eq!(code, PROMISE, "{}:{number}", path.display());
                functions_elsewhere += 1;
            }
        }
        // The six that are handed out, and those they call.
        assert!(functions_elsewhere > 6, "{functions_elsewhere}");
    }
}
