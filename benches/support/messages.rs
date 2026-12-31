// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Small messages taken from a file, and the dictionary that the rest of the file trained.

use bitcoin2050_zstd::dictionary::{TrainingMethod, TrainingOptions, TrainingSamples};
use bitcoin2050_zstd::train_dictionary;

/// How many messages of a file are measured.
pub(crate) const MESSAGE_COUNT: usize = 100;
/// As much as the notes of the format advise for a dictionary of 112 KB: a hundred times its size.
const LARGEST_TRAINING_BYTES: usize = 100 * 112_640;

/// Pieces of one length, spread over a file.
pub(crate) struct Messages {
    /// Those that are measured.
    pub(crate) measured: Vec<Vec<u8>>,
    /// Trained on other pieces of the file: a dictionary never knows the messages to come.
    pub(crate) dictionary: Vec<u8>,
}

/// None when the file is too short for a dictionary to be trained beside the messages.
pub(crate) fn messages_of(file: &[u8], message_bytes: usize) -> Option<Messages> {
    let pieces: Vec<&[u8]> = file.chunks_exact(message_bytes).collect();
    let pieces_per_message = pieces.len() / MESSAGE_COUNT;
    if pieces_per_message < 2 {
        return None;
    }
    let is_measured = |index: &usize| index.is_multiple_of(pieces_per_message);
    let measured = (0..pieces.len()).filter(is_measured).take(MESSAGE_COUNT);
    let others: Vec<&[u8]> = (0..pieces.len())
        .filter(|index| !is_measured(index))
        .map(|index| pieces[index])
        .collect();
    Some(Messages {
        measured: measured.map(|index| pieces[index].to_vec()).collect(),
        dictionary: dictionary_from(&others),
    })
}

/// Trained on pieces spread over the whole file, as many as are advised.
fn dictionary_from(pieces: &[&[u8]]) -> Vec<u8> {
    let training_bytes: usize = pieces.iter().map(|piece| piece.len()).sum();
    let step = training_bytes.div_ceil(LARGEST_TRAINING_BYTES).max(1);
    let samples: Vec<&[u8]> = pieces.iter().copied().step_by(step).collect();
    let samples = TrainingSamples::new(&samples).unwrap();
    let options = TrainingOptions::new();
    let trained = train_dictionary(&samples, TrainingMethod::fast_cover(), options);
    trained.unwrap().bytes
}
