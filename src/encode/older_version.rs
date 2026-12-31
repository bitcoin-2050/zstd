// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! A content compressed from what it shares with an older version of it, which whoever reads the
//! frame has: the `--patch-from` of the `zstd` program.

use alloc::vec::Vec;

use super::parallel::{AfterOlder, FrameSource};
use super::{Compressor, ContentKnowledge, FrameSettings};
use crate::parameters::{
    CompressionParameters, LARGEST_LONG_DISTANCE_WINDOW_LOG, SMALLEST_LONG_DISTANCE_WINDOW_LOG,
};

/// Compresses `newer` into one frame that says what it shares with `older`, however far apart the
/// two copies are: a release after the one before, a copy of a database after that of the day
/// before. The frame holds what is new, and is opened with the same `older`
/// ([`decompress_against`](crate::decompress_against), or `zstd -d --patch-from`).
///
/// ```
/// use bitcoin2050_zstd::{
///     CompressionLevel, CompressionParameters, DecoderLimits, compress_against, decompress_against,
/// };
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let numbers = (0..40_000_u64).map(|line| line.wrapping_mul(0x9E37_79B9_7F4A_7C15));
/// let older: String = numbers.map(|number| format!("{number}\n")).collect();
/// let newer = older.replacen("\n", "\na line added\n", 3);
///
/// let parameters = CompressionParameters::new(CompressionLevel::DEFAULT);
/// let patch = compress_against(newer.as_bytes(), older.as_bytes(), &parameters);
/// assert!(patch.len() < 500);
///
/// let limits = DecoderLimits::for_output(10_000_000);
/// let opened = decompress_against(&patch, older.as_bytes(), &limits)?;
/// assert_eq!(opened, newer.as_bytes());
/// # Ok(())
/// # }
/// ```
///
/// The window of the frame is made to hold `newer` whole, up to 2 GiB, unless
/// [`CompressionParameter::LongDistance`](crate::CompressionParameter::LongDistance) says another. Past
/// 128 MiB, whoever opens it accepts it first, as for any far distance.
#[must_use]
pub fn compress_against(newer: &[u8], older: &[u8], parameters: &CompressionParameters) -> Vec<u8> {
    let settings = FrameSettings {
        long_distance: Some(window_log_for(newer, parameters)),
        ..parameters.settings()
    };
    let mut frame = Vec::new();
    Compressor::with_settings(settings).compress_after_older(newer, older, &mut frame);
    frame
}

/// The window log asked for, or the smallest whose window holds `newer`.
fn window_log_for(newer: &[u8], parameters: &CompressionParameters) -> u32 {
    let holding_newer = newer.len().next_power_of_two().ilog2();
    parameters.long_distance().unwrap_or(holding_newer.clamp(
        SMALLEST_LONG_DISTANCE_WINDOW_LOG,
        LARGEST_LONG_DISTANCE_WINDOW_LOG,
    ))
}

impl Compressor {
    /// The far matches reach the whole of `older`. The tables of the level search the end of it, a
    /// window at most, for what is too short to be found from afar.
    fn compress_after_older(&mut self, newer: &[u8], older: &[u8], frame: &mut Vec<u8>) {
        let newer_bytes = u64::try_from(newer.len()).unwrap_or(u64::MAX);
        let content = ContentKnowledge::Known(newer_bytes);
        let Some(sizes) = self.settings.job_sizes(content) else {
            debug_assert!(false, "a frame with far matches is made of jobs");
            return;
        };
        let near_window_bytes = usize::try_from(self.settings.near_window_bytes());
        let older_end_start = older
            .len()
            .saturating_sub(near_window_bytes.unwrap_or(usize::MAX));
        let older_end = older.get(older_end_start..).unwrap_or_default();
        let first_content = newer
            .get(..sizes.job_bytes.min(newer.len()))
            .unwrap_or_default();
        let source = FrameSource::AfterOlder(AfterOlder {
            older,
            content: newer,
            first_buffer: &[older_end, first_content].concat(),
            older_end_bytes: older_end.len(),
        });
        self.compress_in_jobs(source, sizes, frame);
    }
}
