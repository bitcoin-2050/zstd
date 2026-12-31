// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Compresses or decompresses standard input to standard output, in a memory that does not grow
//! with the data:
//!
//! ```text
//! zstd_pipe compress 19 < notes.txt > notes.txt.zst
//! zstd_pipe decompress < notes.txt.zst
//! ```

use std::error::Error;
use std::io;

use bitcoin2050_zstd::CompressionLevel;
use bitcoin2050_zstd::stream::{copy_decode, copy_encode};

const USAGE: &str = "usage: zstd_pipe compress [level] | zstd_pipe decompress";

fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();
    let (input, output) = (io::stdin().lock(), io::stdout().lock());
    match arguments.as_slice() {
        ["compress"] => copy_encode(input, output, CompressionLevel::DEFAULT)?,
        ["compress", level] => {
            let level = CompressionLevel::new(level.parse::<i32>()?)?;
            copy_encode(input, output, level)?;
        }
        ["decompress"] => copy_decode(input, output)?,
        _ => return Err(USAGE.into()),
    }
    Ok(())
}
