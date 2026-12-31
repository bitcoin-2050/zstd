// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Times several ways of doing the same work, in turn.
//!
//! Each side runs three times, for a second at least, one after the other: a machine that slows
//! down slows them all. The median of the three passes is kept.

use std::time::{Duration, Instant};

/// How long one pass of one side lasts, at least.
const SHORTEST_PASS: Duration = Duration::from_secs(1);
/// Passes of each side.
const PASS_COUNT: usize = 3;

/// The seconds one run of each of the `side_count` sides takes; `run` does the work of the side
/// it is given, once.
pub(crate) fn alternate(side_count: usize, mut run: impl FnMut(usize)) -> Vec<f64> {
    let mut passes_by_side = vec![[0.0; PASS_COUNT]; side_count];
    for pass in 0..PASS_COUNT {
        for (side, passes) in passes_by_side.iter_mut().enumerate() {
            passes[pass] = seconds_per_run(|| run(side));
        }
    }
    passes_by_side.into_iter().map(median).collect()
}

fn seconds_per_run(mut run: impl FnMut()) -> f64 {
    let started = Instant::now();
    let mut run_count = 0_u32;
    loop {
        run();
        run_count += 1;
        let elapsed = started.elapsed();
        if elapsed >= SHORTEST_PASS {
            return elapsed.as_secs_f64() / f64::from(run_count);
        }
    }
}

fn median(mut passes: [f64; PASS_COUNT]) -> f64 {
    passes.sort_by(f64::total_cmp);
    passes[PASS_COUNT / 2]
}
