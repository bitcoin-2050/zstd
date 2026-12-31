// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! One decoder for many frames, with one dictionary, another or none: what it gives, output or
//! refusal, is what a new decoder gives, whatever it read before.
//!
//! A decoder keeps from one frame to the next its tables, its last tree and the rows of a dictionary.
//! The input is a list of frames: a byte that chooses the dictionary, how the frame is made and at which
//! level, a length on two bytes, then as many bytes. They are the frame itself, or a content that is
//! compressed first; then one byte of the frame is changed, or none.

#![no_main]

use bitcoin2050_zstd::{
    CompressionLevel, Decoder, DecoderLimits, Dictionary, EncoderDictionary, EncoderOptions,
    REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, compress, compress_with_dictionary, decompress,
};
use libfuzzer_sys::fuzz_target;
use std::sync::OnceLock;

const OUTPUT_LIMIT_BYTES: u64 = 1 << 20;
const FORMATTED_DICTIONARY: &[u8] = include_bytes!("../../tests/vectors/records.dict");
const LEVELS: [i32; 8] = [-5, 1, 3, 6, 9, 13, 17, 19];
const DICTIONARY_MASK: u8 = 0b11;
const IS_A_FRAME: u8 = 0b100;
const LEVEL_SHIFT: u32 = 3;

/// A dictionary in the forms the two sides take.
struct BothForms {
    writing: EncoderDictionary,
    reading: Dictionary,
}

/// A formatted dictionary, its content alone, and the start of that content.
fn dictionaries() -> &'static [BothForms] {
    static DICTIONARIES: OnceLock<Vec<BothForms>> = OnceLock::new();
    DICTIONARIES.get_or_init(|| {
        let content = FORMATTED_DICTIONARY.get(400..).unwrap_or_default();
        let start = content.get(..300).unwrap_or_default();
        [FORMATTED_DICTIONARY, content, start]
            .into_iter()
            .filter_map(|bytes| {
                let writing = EncoderDictionary::parse(bytes).ok()?;
                let reading = Dictionary::parse(bytes).ok()?;
                Some(BothForms { writing, reading })
            })
            .collect()
    })
}

fuzz_target!(|data: &[u8]| {
    let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, OUTPUT_LIMIT_BYTES);
    let mut kept = Decoder::new(limits);
    let mut output = Vec::new();
    let mut room = vec![0; 70_000];
    let mut rest = data;
    while let Some((choice, frame, after)) = next_frame(rest) {
        rest = after;
        let chosen = dictionaries().get(usize::from(choice & DICTIONARY_MASK));
        let dictionary = chosen.map(|forms| &forms.reading);
        let by_a_new_one = decompress(&frame, &limits, dictionary);
        let by_the_kept_one = kept.decompress_into(&frame, dictionary, &mut output);
        assert_eq!(by_the_kept_one.as_ref().err(), by_a_new_one.as_ref().err());
        let Ok(expected) = by_a_new_one else {
            continue;
        };
        assert!(output == expected, "a kept decoder gives another output");
        if expected.len() <= room.len() {
            let written = kept.decompress_to_buffer(&frame, dictionary, &mut room);
            let written = written.ok().and_then(|written| room.get(..written));
            assert!(
                written == Some(&expected[..]),
                "a buffer receives another output"
            );
        }
    }
});

/// The choices, the frame they make, and the bytes after them.
fn next_frame(data: &[u8]) -> Option<(u8, Vec<u8>, &[u8])> {
    let (&[choice, low, high, position, change], rest) = data.split_first_chunk()?;
    let length = usize::from(u16::from_le_bytes([low, high])).min(rest.len());
    let (payload, after) = rest.split_at(length);
    let mut frame = if choice & IS_A_FRAME == 0 {
        frame_of(payload, choice)?
    } else {
        payload.to_vec()
    };
    let place = usize::from(position) * frame.len() / 256;
    if let Some(byte) = frame.get_mut(place) {
        *byte ^= change;
    }
    Some((choice, frame, after))
}

fn frame_of(content: &[u8], choice: u8) -> Option<Vec<u8>> {
    let level = LEVELS.get(usize::from(choice >> LEVEL_SHIFT) % LEVELS.len())?;
    let options = EncoderOptions::new(CompressionLevel::new(*level).ok()?);
    let dictionary = dictionaries().get(usize::from(choice & DICTIONARY_MASK));
    Some(match dictionary {
        Some(forms) => compress_with_dictionary(content, &options, &forms.writing),
        None => compress(content, &options),
    })
}
