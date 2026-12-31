// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The source files of the repository, read by the tests that hold them to a rule.

/// What is compiled for the tests alone starts so, at the margin.
const FOR_THE_TESTS: &str = "#[cfg(test)]";

/// The lines of code of a source file, with their numbers, those of its tests and its comments left out.
///
/// What follows the attribute is an item that ends on the first line at the margin with a `}` or a `;`: rustfmt
/// closes a module or a function so, and an import.
pub(crate) fn product_lines(source: &str) -> Vec<(usize, &str)> {
    let mut lines = Vec::new();
    let mut is_in_tests = false;
    for (index, line) in source.lines().enumerate() {
        is_in_tests |= line == FOR_THE_TESTS;
        let is_at_margin = !line.starts_with(char::is_whitespace);
        let ends_an_item = is_at_margin && (line == "}" || line.ends_with(';'));
        if is_in_tests {
            is_in_tests = !ends_an_item;
        } else if !is_comment(line) {
            lines.push((index + 1, line));
        }
    }
    lines
}

/// The lines of code of a source file, those of its tests included.
pub(crate) fn code_of(source: &str) -> String {
    let code = source.lines().filter(|line| !is_comment(line));
    code.flat_map(|line| [line, "\n"]).collect()
}

fn is_comment(line: &str) -> bool {
    line.trim_start().starts_with("//")
}
