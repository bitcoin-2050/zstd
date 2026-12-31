// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! A log flushed line by line: what a flush costs, and what the frame becomes, with threads and far matches
//! as without. Both cut the frame into jobs, and a flush leaves the job it falls in open.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

mod support;

use std::io::Write;
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

use bitcoin2050_zstd::stream::write::Encoder;
use bitcoin2050_zstd::{CompressionLevel, CompressionParameter, CompressionParameters};
use support::inputs::SeededBytes;

/// The content of a job at level 1 (`encode::jobs`, `SMALLEST_JOB_BYTES`).
const JOB_BYTES: usize = 2 << 20;

fn with(level: i32, setting: impl Into<Option<CompressionParameter>>) -> CompressionParameters {
    let mut parameters = CompressionParameters::new(CompressionLevel::new(level).unwrap());
    if let Some(setting) = setting.into() {
        parameters.set(setting).unwrap();
    }
    parameters
}

fn threads(count: usize) -> CompressionParameter {
    CompressionParameter::Threads(NonZeroUsize::new(count))
}

const FAR_MATCHES: CompressionParameter = CompressionParameter::LongDistance(Some(27));

/// Lines of a log, each with numbers of its own.
fn log_lines(byte_count: usize) -> Vec<u8> {
    let mut draws = SeededBytes::new(1);
    let mut log = Vec::with_capacity(byte_count + 100);
    while log.len() < byte_count {
        let (customer, page, time) = (draws.below(1_000), draws.below(500), draws.below(90));
        writeln!(log, "customer {customer} looks at /shop/{page}, {time} ms").unwrap();
    }
    log.truncate(byte_count);
    log
}

/// The frame of `pieces`, a flush after each.
fn flushed(pieces: &[&[u8]], parameters: &CompressionParameters) -> Vec<u8> {
    let mut encoder = Encoder::with_parameters(Vec::new(), parameters);
    for piece in pieces {
        encoder.write_all(piece).unwrap();
        encoder.flush().unwrap();
    }
    encoder.finish().unwrap()
}

/// `content` cut where flushes meet the ends of the jobs: before one, right at one, a byte after, and twice
/// within the same job.
fn cut_around_the_jobs(content: &[u8]) -> Vec<&[u8]> {
    let cuts = [
        0,
        JOB_BYTES - 1,
        JOB_BYTES,
        2 * JOB_BYTES,
        2 * JOB_BYTES + 1,
        2 * JOB_BYTES + 500_000,
        2 * JOB_BYTES + 500_020,
        content.len(),
    ];
    cuts.windows(2)
        .map(|cut| &content[cut[0]..cut[1]])
        .collect()
}

#[test]
fn passing_the_frame_so_far_is_whole_after_each_flush_around_the_jobs() {
    let content = log_lines(4 * JOB_BYTES);
    for setting in [threads(3), FAR_MATCHES] {
        let mut encoder = Encoder::with_parameters(Vec::new(), &with(1, setting));
        let mut given_bytes = 0;
        for piece in cut_around_the_jobs(&content) {
            encoder.write_all(piece).unwrap();
            encoder.flush().unwrap();
            given_bytes += piece.len();
            let mut opened = vec![0; given_bytes];
            let mut decoder =
                zstd::stream::read::Decoder::new(encoder.get_ref().as_slice()).unwrap();
            std::io::Read::read_exact(&mut decoder, &mut opened).unwrap();
            assert!(
                opened == content[..given_bytes],
                "{setting:?}, {given_bytes}"
            );
        }
        let frame = encoder.finish().unwrap();
        assert!(zstd::stream::decode_all(frame.as_slice()).unwrap() == content);
    }
}

/// Each flush ended a job, and the next one indexed again all that it may look back over, half a window or a
/// whole one: half a second for each line at level 19, where the C library takes less than a hundredth of a
/// millisecond.
#[test]
fn breaking_a_flush_costs_what_was_written_and_not_the_window() {
    const BEFORE_BYTES: usize = 9 << 20;
    const FLUSHES: u32 = 10;
    const LONGEST_FLUSH: Duration = Duration::from_millis(20);
    // Noise, which the level goes through at once.
    let mut before = Vec::with_capacity(BEFORE_BYTES);
    SeededBytes::new(1).fill(&mut before, BEFORE_BYTES);
    for setting in [None, Some(threads(1)), Some(FAR_MATCHES)] {
        let mut encoder = Encoder::with_parameters(Vec::new(), &with(19, setting));
        encoder.write_all(&before).unwrap();
        encoder.flush().unwrap();
        let start = Instant::now();
        for _ in 0..FLUSHES {
            encoder.write_all(b"one line of a log\n").unwrap();
            encoder.flush().unwrap();
        }
        let time = start.elapsed();
        assert!(time < LONGEST_FLUSH * FLUSHES, "{setting:?}: {time:?}");
    }
}

#[test]
fn neutral_the_number_of_threads_changes_no_byte_of_a_flushed_frame() {
    let content = log_lines(4 * JOB_BYTES);
    let pieces = cut_around_the_jobs(&content);
    let alone = flushed(&pieces, &with(1, threads(1)));
    for count in [2, 5] {
        assert!(
            flushed(&pieces, &with(1, threads(count))) == alone,
            "{count}"
        );
    }
}

/// Every level has its own tables to set aside at a flush and to take again.
#[test]
fn inverse_a_log_flushed_line_by_line_is_opened_at_every_level() {
    let log = log_lines(60_000);
    let lines: Vec<&[u8]> = log.split_inclusive(|byte| *byte == b'\n').collect();
    for level in (-7..=22).filter(|level| *level != 0) {
        for setting in [threads(1), FAR_MATCHES] {
            let frame = flushed(&lines, &with(level, setting));
            let opened = zstd::stream::decode_all(frame.as_slice()).unwrap();
            assert!(opened == log, "level {level}, {setting:?}");
        }
    }
}

/// A job that goes on keeps its tables of codes and its last offsets: a log flushed line by line is no larger
/// for the threads it asks for.
#[test]
fn derived_the_jobs_cost_a_flushed_log_nothing() {
    let log = log_lines(200_000);
    let lines: Vec<&[u8]> = log.split_inclusive(|byte| *byte == b'\n').collect();
    for level in [1, 3, 9, 19] {
        let usual = flushed(&lines, &with(level, None)).len();
        for setting in [threads(2), FAR_MATCHES] {
            let in_jobs = flushed(&lines, &with(level, setting)).len();
            assert!(
                100 * in_jobs <= 101 * usual,
                "level {level}, {setting:?}: {in_jobs} bytes, {usual} without"
            );
        }
    }
}
