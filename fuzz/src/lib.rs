// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! What the differential fuzz targets share:
//!
//! - the reference program, run as an external process on the same bytes
//!   ([`run_reference`]), never linked;
//! - an independent check of the window rule, a refusal of ours that zstd 1.6.0 does not
//!   make: an excuse is granted only when the input itself confirms it
//!   ([`is_confirmed_window_rule`]);
//! - the Huffman-coded literals that it accepts against the format
//!   ([`is_known_huffman_permissiveness`]).
//!
//! The window rule is checked against frame headers read here from the specification
//! (RFC 8878, 3.1.1.1), without the decoder's code: a decoder that computed a wrong
//! window, or a wrong count of decoded bytes, would produce refusals whose values the
//! input does not confirm, and the fuzzer stops on them.

#![allow(
    clippy::panic,
    reason = "a fuzz harness reports a broken property by panicking: libFuzzer keeps the input"
)]

pub mod dictionaries;

use std::io::{Read, Write};
use std::process::{Command, Stdio};

use bitcoin2050_zstd::DecodeError;
use bitcoin2050_zstd::error::{
    BitstreamError, ExecutionError, FseError, HuffmanError, LiteralsError,
};

/// What the reference program did with an input.
pub enum ReferenceVerdict {
    /// It decoded the input to these bytes.
    Accepted(Vec<u8>),
    /// It decoded more than the compared limit, and was stopped.
    AcceptedBeyondLimit,
    /// It refused the input.
    Refused,
}

/// The reference program named by `ZSTD_REFERENCE`, or the `zstd` of the system.
#[must_use]
pub fn reference_program() -> String {
    std::env::var("ZSTD_REFERENCE").unwrap_or_else(|_| "zstd".to_owned())
}

/// The reference program's output for `frame` (`-d -c -q`, the frame on its standard
/// input), or `None` when it refuses the frame: the encoder targets' check that the
/// reference accepts our frames and gives the input back.
///
/// # Panics
///
/// When the program cannot be started: the fuzzer must stop, not compare to nothing.
#[must_use]
pub fn reference_decoded(frame: &[u8]) -> Option<Vec<u8>> {
    let program = reference_program();
    let Ok(mut child) = Command::new(program)
        .args(["-d", "-c", "-q"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    else {
        panic!("cannot start the reference program");
    };
    // A writer thread: the frame may be larger than a pipe holds while the child writes
    // its output, so reading and writing must overlap.
    let mut stdin = child.stdin.take()?;
    let frame_copy = frame.to_vec();
    let writer = std::thread::spawn(move || stdin.write_all(&frame_copy));
    let mut output = Vec::new();
    let read = child.stdout.take()?.read_to_end(&mut output);
    let written = writer.join();
    let status = child.wait().ok()?;
    let is_complete = read.is_ok() && matches!(written, Ok(Ok(()))) && status.success();
    is_complete.then_some(output)
}

/// The strict reference named by `ZSTD_STRICT_REFERENCE`: a `zstd` built from the commit
/// `5a241e6` of its repository. It refuses what 1.6.0 still accepts, such as
/// `28b52ffd 2000 0300 0061` (an RLE block in a frame of window 0).
///
/// # Panics
///
/// When the variable is not set: a disagreement that only the strict reference explains would
/// stop the fuzzer as a false finding.
#[must_use]
pub fn strict_reference_program() -> String {
    let Ok(named) = std::env::var("ZSTD_STRICT_REFERENCE") else {
        panic!("set ZSTD_STRICT_REFERENCE to a zstd program built at the commit 5a241e6");
    };
    named
}

/// Runs `program` with `-d -c -q` and `extra_arguments` on `data`; reads at most
/// `output_limit_bytes` plus one of its output.
///
/// # Panics
///
/// When the program cannot be started: the fuzzer must stop, not compare to nothing.
#[must_use]
pub fn run_reference(
    program: &str,
    extra_arguments: &[&str],
    data: &[u8],
    output_limit_bytes: u64,
) -> ReferenceVerdict {
    let spawned = Command::new(program)
        .args(["-d", "-c", "-q"])
        .args(extra_arguments)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn();
    let Ok(mut child) = spawned else {
        panic!("cannot start the reference program {program}");
    };
    // The input is small (libFuzzer's -max_len): writing it whole before reading cannot
    // fill the pipe and block the child.
    if let Some(mut stdin) = child.stdin.take() {
        let written = stdin.write_all(data);
        // The child may exit before reading everything (it refuses early): a broken pipe
        // is then its verdict, read from its exit status below.
        drop(written);
    }
    let mut output = Vec::new();
    let read_limit = output_limit_bytes.saturating_add(1);
    let mut is_beyond_limit = false;
    if let Some(stdout) = child.stdout.take() {
        let read = stdout.take(read_limit).read_to_end(&mut output);
        is_beyond_limit =
            read.is_ok() && u64::try_from(output.len()).unwrap_or(u64::MAX) == read_limit;
    }
    if is_beyond_limit {
        // Stop a reference that would regenerate far more than we compare; its kill
        // result does not matter, the verdict is already known.
        drop(child.kill());
        drop(child.wait());
        return ReferenceVerdict::AcceptedBeyondLimit;
    }
    match child.wait() {
        Ok(status) if status.success() => ReferenceVerdict::Accepted(output),
        _ => ReferenceVerdict::Refused,
    }
}

/// Whether the strict reference ([`strict_reference_program`], zstd built at `5a241e6`)
/// refuses `data` too: a permissiveness of the released reference that its own later
/// code no longer has.
#[must_use]
pub fn is_refused_by_strict_reference(
    extra_arguments: &[&str],
    data: &[u8],
    output_limit_bytes: u64,
) -> bool {
    let strict_program = strict_reference_program();
    let verdict = run_reference(&strict_program, extra_arguments, data, output_limit_bytes);
    matches!(verdict, ReferenceVerdict::Refused)
}

/// Whether `error` refuses Huffman-coded literals that the reference is known to accept against the format
/// (`zstd@5a241e6 lib/decompress/huf_decompress.c`):
///
/// - a last code that starts before its stream, forgiven by the reader of two symbols at a time
///   (`HUF_decodeLastSymbolX2`);
/// - a stream whose last byte is zero, and holds no end mark (`HUF_initFastDStream`);
/// - a weight of 12, for codes one bit longer than a frame may have (RFC 8878, 4.2.1).
#[must_use]
pub fn is_known_huffman_permissiveness(error: &DecodeError) -> bool {
    matches!(
        error,
        DecodeError::Literals(LiteralsError::Huffman(
            HuffmanError::StreamNotExactlyConsumed
                | HuffmanError::Stream(BitstreamError::MissingEndMark)
                | HuffmanError::WeightsTable(FseError::SymbolOutOfRange { .. })
        ))
    )
}

/// Whether the decoder was given a dictionary: only then can one be dropped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DictionaryUse {
    /// No dictionary.
    Without,
    /// A dictionary.
    With,
}

/// Whether `error` is the window rule with values that `data` confirms:
///
/// - `OffsetBeyondWindow`: the window is one that a frame header of `data` announces,
///   and the offset is above it;
/// - `DictionaryDropped`: a dictionary was given, the window is one a frame header
///   announces, at least that many bytes were decoded, and the offset reaches past them.
#[must_use]
pub fn is_confirmed_window_rule(
    error: &DecodeError,
    data: &[u8],
    dictionary_use: DictionaryUse,
) -> bool {
    let DecodeError::Execution(execution_error) = error else {
        return false;
    };
    match *execution_error {
        ExecutionError::OffsetBeyondWindow {
            offset,
            window_size_bytes,
        } => {
            let is_announced = announced_windows(data).contains(&window_size_bytes);
            is_announced && u64::from(offset) > window_size_bytes
        }
        ExecutionError::DictionaryDropped {
            offset,
            decoded_bytes,
            window_size_bytes,
        } => is_confirmed_dictionary_drop(
            DroppedDictionary {
                offset,
                decoded_bytes,
                window_size_bytes,
            },
            data,
            dictionary_use,
        ),
        ExecutionError::LiteralsOverrun { .. }
        | ExecutionError::BlockTooLarge { .. }
        | ExecutionError::OffsetBeyondHistory { .. }
        | ExecutionError::ZeroOffset => false,
    }
}

/// The values of a `DictionaryDropped` refusal.
#[derive(Clone, Copy)]
struct DroppedDictionary {
    offset: u32,
    decoded_bytes: usize,
    window_size_bytes: u64,
}

fn is_confirmed_dictionary_drop(
    dropped: DroppedDictionary,
    data: &[u8],
    dictionary_use: DictionaryUse,
) -> bool {
    if dictionary_use == DictionaryUse::Without {
        return false;
    }
    let decoded_wide = u64::try_from(dropped.decoded_bytes).unwrap_or(u64::MAX);
    let offset_wide = usize::try_from(dropped.offset).unwrap_or(usize::MAX);
    let is_announced = announced_windows(data).contains(&dropped.window_size_bytes);
    let is_past_the_window = decoded_wide >= dropped.window_size_bytes;
    let reaches_the_dictionary = offset_wide > dropped.decoded_bytes;
    is_announced && is_past_the_window && reaches_the_dictionary
}

/// `Magic_Number` of a Zstandard frame, as its four bytes appear in the input.
const FRAME_MAGIC_BYTES: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];
/// `Single_Segment_flag`, bit 5 of `Frame_Header_Descriptor` (RFC 8878, 3.1.1.1.1.2).
const SINGLE_SEGMENT_BIT: u8 = 1 << 5;
/// `Frame_Content_Size_flag`, bits 7-6.
const CONTENT_SIZE_FLAG_SHIFT: u8 = 6;
/// `Dictionary_ID_flag`, bits 1-0.
const DICTIONARY_ID_FLAG_MASK: u8 = 0b11;
/// `Window_Descriptor`: exponent in bits 7-3, mantissa in bits 2-0 (3.1.1.1.2).
const WINDOW_EXPONENT_SHIFT: u8 = 3;
const WINDOW_MANTISSA_MASK: u8 = 0b111;
/// `windowLog = 10 + Exponent`.
const WINDOW_LOG_BASE: u32 = 10;
/// `windowAdd = (windowBase / 8) * Mantissa`.
const WINDOW_MANTISSA_DIVISOR: u64 = 8;
/// A 2-byte `Frame_Content_Size` has 256 added (3.1.1.1.4).
const TWO_BYTE_CONTENT_SIZE_OFFSET: u64 = 256;

/// The window of every frame header that starts after a Zstandard magic number in
/// `data`: every place a frame could start, which includes every frame there is.
#[must_use]
pub fn announced_windows(data: &[u8]) -> Vec<u64> {
    let mut windows = Vec::new();
    for (position, candidate) in data.windows(FRAME_MAGIC_BYTES.len()).enumerate() {
        if candidate != FRAME_MAGIC_BYTES {
            continue;
        }
        let header_start = position.saturating_add(FRAME_MAGIC_BYTES.len());
        let header = data.get(header_start..).unwrap_or_default();
        if let Some(window_size_bytes) = window_of_header(header) {
            windows.push(window_size_bytes);
        }
    }
    windows
}

/// The window a frame header announces, read from the specification; `None` when the
/// header is cut short.
fn window_of_header(header: &[u8]) -> Option<u64> {
    let (&descriptor, after_descriptor) = header.split_first()?;
    if descriptor & SINGLE_SEGMENT_BIT == 0 {
        let window_descriptor = *after_descriptor.first()?;
        return Some(window_of_descriptor(window_descriptor));
    }
    let dictionary_id_bytes = match descriptor & DICTIONARY_ID_FLAG_MASK {
        0 => 0,
        1 => 1,
        2 => 2,
        _ => 4,
    };
    let content_size_bytes = match descriptor >> CONTENT_SIZE_FLAG_SHIFT {
        0 => 1,
        1 => 2,
        2 => 4,
        _ => 8,
    };
    let content_size_field = after_descriptor
        .get(dictionary_id_bytes..)?
        .get(..content_size_bytes)?;
    let mut content_size = 0_u64;
    for (index, byte) in content_size_field.iter().enumerate() {
        let shift_bits = u32::try_from(index).ok()?.checked_mul(8)?;
        content_size |= u64::from(*byte).checked_shl(shift_bits)?;
    }
    if content_size_bytes == 2 {
        content_size = content_size.checked_add(TWO_BYTE_CONTENT_SIZE_OFFSET)?;
    }
    Some(content_size)
}

fn window_of_descriptor(window_descriptor: u8) -> u64 {
    let exponent = u32::from(window_descriptor >> WINDOW_EXPONENT_SHIFT);
    let mantissa = u64::from(window_descriptor & WINDOW_MANTISSA_MASK);
    let window_base = 1_u64 << (WINDOW_LOG_BASE + exponent);
    let window_add = (window_base / WINDOW_MANTISSA_DIVISOR) * mantissa;
    window_base + window_add
}
