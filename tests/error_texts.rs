// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The error of each part of a block says what went wrong, and is a standard error like the
//! [`DecodeError`] that holds it, so that it goes through `Box<dyn Error>`.

use std::error::Error;

use bitcoin2050_zstd::error::{
    BitstreamError, DecodeError, ExecutionError, FseError, HuffmanError, LiteralsError,
    SequencesError,
};

fn assert_texts(cases: &[(&dyn Error, &str)]) {
    for (error, expected_text) in cases {
        assert_eq!(error.to_string(), *expected_text);
    }
}

#[test]
fn derived_the_error_of_each_part_is_a_standard_error_with_its_text() {
    let single_symbol = FseError::SingleSymbol { symbol: 4 };
    let refused_weights = HuffmanError::WeightsTable(single_symbol);
    let refused_literals = LiteralsError::Huffman(refused_weights);
    let refused_table = SequencesError::Table(single_symbol);
    let too_far_back = ExecutionError::OffsetBeyondHistory {
        offset: 900,
        available_bytes: 800,
    };

    assert_texts(&[
        (&BitstreamError::Empty, "empty bitstream"),
        (&single_symbol, "FSE table has a single symbol (4)"),
        (
            &refused_weights,
            "Huffman weights: FSE table has a single symbol (4)",
        ),
        (
            &refused_literals,
            "literals: Huffman weights: FSE table has a single symbol (4)",
        ),
        (
            &refused_table,
            "sequences: FSE table has a single symbol (4)",
        ),
        (&too_far_back, "offset 900 beyond the 800 bytes of history"),
        (
            &DecodeError::Execution(too_far_back),
            "offset 900 beyond the 800 bytes of history",
        ),
    ]);
}
