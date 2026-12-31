// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Writes the seeded inputs of the interoperability vectors into a directory, one file
//! per input, and prints each name with its size.
//!
//! ```text
//! write_inputs <output-dir>
//! ```

#[path = "../tests/support/inputs.rs"]
#[allow(
    dead_code,
    reason = "the module is shared with the tests, which use all of it"
)]
mod inputs;

use std::fs;
use std::path::Path;
use std::process::ExitCode;

fn main() -> ExitCode {
    let Some(output_directory) = std::env::args().nth(1) else {
        eprintln!("usage: write_inputs <output-dir>");
        return ExitCode::FAILURE;
    };
    for name in inputs::INPUT_NAMES {
        let Some(bytes) = inputs::input_named(name) else {
            eprintln!("write_inputs: no input named {name}");
            return ExitCode::FAILURE;
        };
        let path = Path::new(&output_directory).join(name);
        if let Err(error) = fs::write(&path, &bytes) {
            eprintln!("write_inputs: {}: {error}", path.display());
            return ExitCode::FAILURE;
        }
        println!("{name}\t{}", bytes.len());
    }
    ExitCode::SUCCESS
}
