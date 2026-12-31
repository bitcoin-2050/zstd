// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Helpers shared by the integration tests.

#[allow(
    dead_code,
    reason = "each test file uses a part of the shared generator"
)]
pub(crate) mod inputs;

#[allow(
    dead_code,
    reason = "each test file uses a part of the vectors' helpers"
)]
pub(crate) mod vectors;

#[allow(
    dead_code,
    reason = "each test file uses a part of the streaming helpers"
)]
pub(crate) mod streams;

#[allow(
    dead_code,
    reason = "each test file uses a part of the flushed streams' helpers"
)]
pub(crate) mod flushed;

#[allow(
    dead_code,
    reason = "each test file uses a part of the repetitive contents"
)]
pub(crate) mod repetitive;

#[allow(dead_code, reason = "each test file uses a part of the helpers")]
pub(crate) mod headers;

#[allow(dead_code, reason = "each test file reads a part of the sources")]
pub(crate) mod sources;
