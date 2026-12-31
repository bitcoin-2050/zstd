// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The tests of the parts the crate keeps private, compiled inside it.

#[path = "../support/mod.rs"]
pub(crate) mod support;

mod appendix_a;
mod decoder_limits;
mod dictionary_compression;
mod dictionary_reference_fixes;
mod dictionary_vectors;
mod entropy_decoding;
mod frames_of_every_input;
mod frames_reproducible;
mod interop_vectors;
mod reference_1_6_0_fixes;
mod reference_examples;
mod refusals;
mod sequence_execution;
mod small_messages;
mod speed_pass;
mod window_and_limits;
