// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Reading many small messages with one decoder: what serves every message is made once, and nothing of
//! a message is left for the next.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]

use super::support::inputs::input_named;
use bitcoin2050_zstd::decode::{DecodeError, Decoder, decompress};
use bitcoin2050_zstd::dictionary::{
    Dictionary, DictionaryIdOption, EncoderDictionary, TrainingMethod, TrainingOptions,
    TrainingSamples, compress_with_dictionary, train_dictionary,
};
use bitcoin2050_zstd::encode::{CompressionLevel, EncoderOptions, compress};
use bitcoin2050_zstd::execute::ExecutionError;
use bitcoin2050_zstd::limits::{DecoderLimits, LimitExceeded};
use bitcoin2050_zstd::literals::LiteralsError;
use bitcoin2050_zstd::sequences::{FoldingWork, SequencesError};
use bitcoin2050_zstd::stream::write::Encoder;
use std::io::Write as _;

const FORMATTED_DICTIONARY: &[u8] = include_bytes!("../vectors/records.dict");
const MESSAGE_BYTES: usize = 300;
const MAGIC_NUMBER_BYTES: usize = 4;

fn limits() -> DecoderLimits {
    DecoderLimits::new(1 << 20, 1 << 20)
}

fn at_level(value: i32) -> EncoderOptions {
    EncoderOptions::new(CompressionLevel::new(value).unwrap())
}

fn messages() -> Vec<Vec<u8>> {
    let records = input_named("records-40k").unwrap();
    records.chunks(MESSAGE_BYTES).map(<[u8]>::to_vec).collect()
}

/// The tables of a dictionary are folded as it is parsed, and stay in the decoder from one message to
/// the next: a hundred messages that repeat them cost three copies, and no folding at all.
#[test]
fn passing_the_tables_of_a_dictionary_are_never_folded_for_a_message() {
    let prepared = EncoderDictionary::parse(FORMATTED_DICTIONARY).unwrap();
    let dictionary = Dictionary::parse(FORMATTED_DICTIONARY).unwrap();
    let mut decoder = Decoder::new(limits());
    let mut output = Vec::new();
    for message in messages() {
        let frame = compress_with_dictionary(&message, &at_level(3), &prepared);
        decoder
            .decompress_into(&frame, Some(&dictionary), &mut output)
            .unwrap();
        assert_eq!(output, message);
    }
    let three_copies = FoldingWork {
        folded: 0,
        copied: 3,
    };
    assert_eq!(decoder.folding_work(), three_copies);
}

/// An offset past the first byte of the dictionary: the fast path leaves it, and the refusal is exact.
#[test]
fn breaking_a_match_before_the_start_of_the_dictionary_is_refused() {
    // Nothing repeats in it: the only match of the message is the place it was taken from.
    let content = input_named("random-20k").unwrap();
    let whole = &content[..2_000];
    let without_its_start = Dictionary::raw_content(&whole[100..]);
    let prepared = EncoderDictionary::parse(whole).unwrap();
    let message = &whole[..500];
    let frame = compress_with_dictionary(message, &at_level(3), &prepared);

    let read_back = decompress(&frame, &limits(), Some(&Dictionary::raw_content(whole)));
    let refusal = decompress(&frame, &limits(), Some(&without_its_start));

    assert_eq!(read_back.as_deref(), Ok(message));
    let beyond = ExecutionError::OffsetBeyondHistory {
        offset: 2_000,
        available_bytes: 1_900,
    };
    assert_eq!(refusal, Err(DecodeError::Execution(beyond)));
}

/// The tables that stay in the decoder are not the next frame's: one that repeats them without its
/// dictionary is refused, as by a decoder that never saw it.
#[test]
fn breaking_the_tables_of_a_dictionary_are_not_given_to_a_frame_without_it() {
    let prepared = EncoderDictionary::parse(FORMATTED_DICTIONARY)
        .unwrap()
        .naming_in_frames(DictionaryIdOption::Omitted);
    let dictionary = Dictionary::parse(FORMATTED_DICTIONARY).unwrap();
    let mut decoder = Decoder::new(limits());
    let mut output = Vec::new();
    let mut without_a_tree = 0;
    let mut without_a_table = 0;
    // Short ones have raw literals, and repeat the tables alone.
    for message in messages()
        .iter()
        .flat_map(|message| [&message[..40], message])
    {
        let frame = compress_with_dictionary(message, &at_level(1), &prepared);
        decoder
            .decompress_into(&frame, Some(&dictionary), &mut output)
            .unwrap();
        let refusal = decoder.decompress_into(&frame, None, &mut output);
        assert_eq!(refusal, decompress(&frame, &limits(), None).map(|_| ()));
        without_a_tree += usize::from(matches!(
            refusal,
            Err(DecodeError::Literals(LiteralsError::MissingPreviousTree))
        ));
        without_a_table += usize::from(matches!(
            refusal,
            Err(DecodeError::Sequences(
                SequencesError::MissingRepeatTable { .. }
            ))
        ));
    }
    assert!(without_a_tree > 10, "{without_a_tree}");
    assert!(without_a_table > 10, "{without_a_table}");
}

/// Two dictionaries, none, and frames that bring their own tables, in every order: each reads as with a
/// decoder of its own.
#[test]
fn neutral_a_message_leaves_nothing_to_the_next_whatever_its_dictionary() {
    let records = input_named("records-40k").unwrap();
    let text = input_named("text-150k").unwrap();
    let raw_bytes = text[..3_000].to_vec();
    let dictionaries = [FORMATTED_DICTIONARY, &raw_bytes].map(|bytes| {
        (
            EncoderDictionary::parse(bytes).unwrap(),
            Dictionary::parse(bytes).unwrap(),
        )
    });
    let mut cases = Vec::new();
    for (index, level) in [1, 3, 7, 12, 19].into_iter().cycle().take(60).enumerate() {
        let source = if index % 2 == 0 { &records } else { &text };
        let content = &source[index * 311..index * 311 + 40 + 97 * index];
        let options = at_level(level);
        let (frame, dictionary) = match dictionaries.get(index % 3) {
            Some((prepared, dictionary)) => {
                let frame = compress_with_dictionary(content, &options, prepared);
                (frame, Some(dictionary))
            }
            None => (compress(content, &options), None),
        };
        cases.push((frame, dictionary, content));
    }
    let mut decoder = Decoder::new(limits());
    let mut output = Vec::new();
    // Steps that share no factor with the number of cases visit them all, each after one of another dictionary.
    let steps = [1, 7, 11, 13, 17, 19, 23, 29];
    let in_turn = steps.map(|step| (0..cases.len()).map(move |turn| turn * step).collect());
    // Then those of the same dictionary, one after the other: the decoder has its tables at hand.
    let one_dictionary =
        [0, 1, 2].map(|first| (first..cases.len()).step_by(3).collect::<Vec<usize>>());
    for (order, indexes) in in_turn.iter().chain(&one_dictionary).enumerate() {
        for (turn, index) in indexes.iter().enumerate() {
            let (frame, dictionary, content) = &cases[index % cases.len()];
            decoder
                .decompress_into(frame, *dictionary, &mut output)
                .unwrap();
            assert!(output == *content, "order {order}, turn {turn}");
        }
    }
}

/// The other surface, a buffer of the caller's: of the very size of the message, or larger.
#[test]
fn inverse_a_buffer_receives_what_a_vector_does() {
    let prepared = EncoderDictionary::parse(FORMATTED_DICTIONARY).unwrap();
    let dictionary = Dictionary::parse(FORMATTED_DICTIONARY).unwrap();
    let mut decoder = Decoder::new(limits());
    for message in messages() {
        let with = compress_with_dictionary(&message, &at_level(3), &prepared);
        let without = compress(&message, &at_level(3));
        for (frame, given) in [(&with, Some(&dictionary)), (&without, None)] {
            for room_bytes in [message.len(), message.len() + 7, 2 * message.len() + 64] {
                let mut room = vec![0xAA; room_bytes];
                let written = decoder
                    .decompress_to_buffer(frame, given, &mut room)
                    .unwrap();
                assert_eq!(room[..written], message[..], "{room_bytes} bytes of room");
            }
        }
    }
}

/// A frame that brings tables of its own replaces those of the dictionary in the decoder: the next
/// message has them back by a copy.
#[test]
fn derived_tables_replaced_by_a_frame_are_copied_back_and_not_folded() {
    let prepared = EncoderDictionary::parse(FORMATTED_DICTIONARY).unwrap();
    let dictionary = Dictionary::parse(FORMATTED_DICTIONARY).unwrap();
    let message = &messages()[5];
    let with_the_dictionary = compress_with_dictionary(message, &at_level(3), &prepared);
    let text = input_named("text-150k").unwrap();
    let with_its_own_tables = compress(&text[..20_000], &at_level(3));
    let mut decoder = Decoder::new(limits());
    let mut work_after = |frame: &[u8], given: Option<&Dictionary>| {
        let mut output = Vec::new();
        decoder.decompress_into(frame, given, &mut output).unwrap();
        decoder.folding_work()
    };

    let first = work_after(&with_the_dictionary, Some(&dictionary));
    let second = work_after(&with_its_own_tables, None);
    let third = work_after(&with_the_dictionary, Some(&dictionary));

    assert_eq!((first.folded, first.copied), (0, 3));
    assert_eq!((second.folded, second.copied), (3, 3));
    assert_eq!((third.folded, third.copied), (3, 6));
}

/// A dictionary a byte longer than any that is copied.
const TOO_LONG_TO_BE_COPIED: usize = 256 * 1024 + 1;
/// The most a decoder's own room gives, and what its copies write past it.
const LARGEST_SMALL_CONTENT: usize = 4_096;
const ROOM_BYTES: usize = LARGEST_SMALL_CONTENT + 64;

/// In a buffer of the very size of the message, with its dictionary or without, no sequence is left to
/// the exact path.
#[test]
fn passing_a_buffer_of_the_very_size_takes_the_fast_path() {
    let prepared = EncoderDictionary::parse(FORMATTED_DICTIONARY).unwrap();
    let dictionary = Dictionary::parse(FORMATTED_DICTIONARY).unwrap();
    let mut decoder = Decoder::new(limits());
    // The last one, shorter, has no sequence to execute.
    let whole_messages = messages()
        .into_iter()
        .filter(|message| message.len() == MESSAGE_BYTES);
    for message in whole_messages {
        let mut room = vec![0xAA; message.len()];
        let with = compress_with_dictionary(&message, &at_level(3), &prepared);
        let without = compress(&message, &at_level(3));
        for (frame, given) in [(&with, Some(&dictionary)), (&without, None)] {
            let written = decoder.decompress_to_buffer(frame, given, &mut room);
            assert_eq!(written, Ok(message.len()));
            assert_eq!(room, message);
        }
    }
    let paths = decoder.block_paths();
    assert!(paths.fast_tries > 100, "{paths:?}");
    assert_eq!(paths.exact, 0);
}

/// One byte short, whatever the size and the dictionary: the refusal says what it needs.
#[test]
fn breaking_a_buffer_a_byte_short_is_refused() {
    let content = input_named("records-40k").unwrap();
    let prepared = EncoderDictionary::parse(FORMATTED_DICTIONARY).unwrap();
    let dictionary = Dictionary::parse(FORMATTED_DICTIONARY).unwrap();
    let mut decoder = Decoder::new(limits());
    for length in [
        1,
        300,
        LARGEST_SMALL_CONTENT,
        LARGEST_SMALL_CONTENT + 1,
        9_000,
    ] {
        let message = &content[..length];
        let with = compress_with_dictionary(message, &at_level(3), &prepared);
        let without = compress(message, &at_level(3));
        for (frame, given) in [(&with, Some(&dictionary)), (&without, None)] {
            let mut room = vec![0; length - 1];
            let refusal = decoder.decompress_to_buffer(frame, given, &mut room);
            let too_small = DecodeError::DestinationTooSmall {
                capacity_bytes: length - 1,
                needed_bytes: length as u64,
            };
            assert_eq!(refusal, Err(too_small), "{length} bytes");
        }
    }
}

/// A frame that does not tell its size, whose last literals pass the end of the buffer or the limit by a few
/// bytes: the refusal says how many the block needs, as it does far past the end.
#[test]
fn breaking_the_last_literals_of_a_block_never_pass_the_room() {
    let content = input_named("records-40k").unwrap();
    // No match in them: they all come after the last sequence.
    let last_literals: Vec<u8> = (200..=255).collect();
    let message = [&content[..600], &last_literals].concat();
    let mut writer = Encoder::new(Vec::new(), CompressionLevel::new(3).unwrap());
    writer.write_all(&message).unwrap();
    let frame = writer.finish().unwrap();
    let mut decoder = Decoder::new(limits());
    let mut room = vec![0; message.len()];
    let whole = decoder.decompress_to_buffer(&frame, None, &mut room);
    assert_eq!(whole, Ok(message.len()));
    assert_eq!(room, message);
    for missing in [1, 2, 31, 32, 33, 55, 56, 57, 64, 65, 200] {
        let capacity_bytes = message.len() - missing;
        let needed_bytes = message.len() as u64;
        let refusal = decoder.decompress_to_buffer(&frame, None, &mut room[..capacity_bytes]);
        let too_small = DecodeError::DestinationTooSmall {
            capacity_bytes,
            needed_bytes,
        };
        assert_eq!(refusal, Err(too_small), "{missing} bytes short");
        let allowed_bytes = capacity_bytes as u64;
        let mut limited = Decoder::new(DecoderLimits::new(1 << 22, allowed_bytes));
        let past_the_limit = DecodeError::Limit(LimitExceeded::Output {
            requested_bytes: needed_bytes,
            limit_bytes: allowed_bytes,
        });
        let refused = limited.decompress_into(&frame, None, &mut Vec::new());
        assert_eq!(refused, Err(past_the_limit), "{missing} bytes short");
    }
}

/// A frame cut anywhere, or with a byte of it changed, is told of in the same words by a decoder that holds
/// a dictionary and by one that has read nothing.
#[test]
fn breaking_a_damaged_message_is_refused_as_by_a_new_decoder() {
    let prepared = EncoderDictionary::parse(FORMATTED_DICTIONARY).unwrap();
    let dictionary = Dictionary::parse(FORMATTED_DICTIONARY).unwrap();
    let given = Some(&dictionary);
    let mut kept = Decoder::new(limits());
    let mut refused_inside_a_block = 0;
    for message in messages().iter().step_by(9) {
        let frame = compress_with_dictionary(message, &at_level(3), &prepared);
        let mut read_by_both = |damaged: &[u8]| {
            let mut kept_room = vec![0; message.len()];
            let mut new_room = vec![0; message.len()];
            let by_kept = kept.decompress_to_buffer(damaged, given, &mut kept_room);
            let by_new = Decoder::new(limits()).decompress_to_buffer(damaged, given, &mut new_room);
            assert_eq!(by_kept, by_new);
            if let Ok(written) = by_kept {
                assert_eq!(kept_room[..written], new_room[..written]);
            }
            // The message after it is read as if nothing had come before.
            let read_back = kept.decompress_to_buffer(&frame, given, &mut kept_room);
            assert_eq!(read_back, Ok(message.len()));
            assert_eq!(&kept_room, message);
            by_kept
        };
        assert_eq!(read_by_both(&[]), Err(DecodeError::NoFrame));
        for length in 1..frame.len() {
            let refusal = read_by_both(&frame[..length]);
            assert!(
                matches!(refusal, Err(DecodeError::Truncated { .. })),
                "cut at {length}: {refusal:?}"
            );
        }
        for index in MAGIC_NUMBER_BYTES..frame.len() {
            let mut changed = frame.clone();
            changed[index] ^= 0x55;
            refused_inside_a_block += usize::from(matches!(
                read_by_both(&changed),
                Err(DecodeError::Literals(_)
                    | DecodeError::Sequences(_)
                    | DecodeError::Execution(_))
            ));
        }
    }
    // Where the tables of a dictionary, and its content, were in use when the reading stopped.
    assert!(refused_inside_a_block > 100, "{refused_inside_a_block}");
}

/// Dictionaries of one length in turn, and new ones where those let go were: none is taken for another.
#[test]
fn neutral_a_dictionary_is_never_taken_for_another_of_its_length() {
    let text = input_named("text-150k").unwrap();
    let mut decoder = Decoder::new(limits());
    let mut output = Vec::new();
    for turn in 0..60 {
        let start = (turn * 7_919) % 100_000;
        let content = &text[start..start + 5_000];
        let message = &content[1_000 + turn..1_400 + turn];
        let prepared = EncoderDictionary::parse(content).unwrap();
        let frame = compress_with_dictionary(message, &at_level(3), &prepared);
        // Dropped before the next one is made, whose content may then have its address.
        let dictionary = Dictionary::raw_content(content);
        decoder
            .decompress_into(&frame, Some(&dictionary), &mut output)
            .unwrap();
        assert_eq!(output, message, "turn {turn}");
    }
}

/// Two dictionaries that bring tables of their own, in turn: the messages repeat those of theirs.
#[test]
fn neutral_the_tables_of_a_dictionary_are_never_taken_for_those_of_another() {
    let text = input_named("text-150k").unwrap();
    let samples: Vec<&[u8]> = text.chunks(400).collect();
    let trained = train_dictionary(
        &TrainingSamples::new(&samples).unwrap(),
        TrainingMethod::fast_cover(),
        TrainingOptions::new(),
    );
    let trained_bytes = trained.unwrap().bytes;
    let records = messages();
    let texts: Vec<Vec<u8>> = samples.iter().map(|sample| sample.to_vec()).collect();
    let sources = [
        (FORMATTED_DICTIONARY, &records),
        (&trained_bytes[..], &texts),
    ];
    let sides = sources.map(|(bytes, messages)| {
        let prepared = EncoderDictionary::parse(bytes).unwrap();
        (prepared, Dictionary::parse(bytes).unwrap(), messages)
    });
    let mut decoder = Decoder::new(limits());
    let mut output = Vec::new();
    for turn in 0..100 {
        let (prepared, dictionary, messages) = &sides[turn % 2];
        let message = &messages[turn];
        let frame = compress_with_dictionary(message, &at_level(3), prepared);
        decoder
            .decompress_into(&frame, Some(dictionary), &mut output)
            .unwrap();
        assert_eq!(&output, message, "turn {turn}");
    }
}

/// Every way to ask, around the size past which the decoder's own room is not used, for one frame and for
/// several in a row: the bytes are the same.
#[test]
fn inverse_every_way_to_ask_gives_the_same_bytes_around_the_largest_small_content() {
    let content = input_named("records-40k").unwrap();
    let dictionary_bytes = &content[20_000..32_000];
    let prepared = EncoderDictionary::parse(dictionary_bytes).unwrap();
    let dictionary = Dictionary::raw_content(dictionary_bytes);
    let mut decoder = Decoder::new(limits());
    for length in [
        0, 1, 63, 64, 65, 4_031, 4_032, 4_095, 4_096, 4_097, 4_160, 12_000,
    ] {
        let message = &content[..length];
        let with = compress_with_dictionary(message, &at_level(3), &prepared);
        let without = compress(message, &at_level(3));
        for (frame, given) in [(with, Some(&dictionary)), (without, None)] {
            for repeats in [1, 3] {
                let input = frame.repeat(repeats);
                let expected = message.repeat(repeats);
                let mut output = b"what was there".to_vec();
                decoder.decompress_into(&input, given, &mut output).unwrap();
                assert!(output == expected, "{length} bytes, {repeats} times");
                for room_bytes in [expected.len(), expected.len() + 1, 60_000] {
                    let mut room = vec![0xAA; room_bytes];
                    let written = decoder.decompress_to_buffer(&input, given, &mut room);
                    assert_eq!(
                        written,
                        Ok(expected.len()),
                        "{length} bytes, {repeats} times"
                    );
                    assert!(room[..expected.len()] == expected);
                }
            }
        }
    }
}

/// A copy of the dictionary, made when a small message is first read with it, and no more: nothing for a
/// decoder that reads without, nor for a dictionary too long to be copied.
#[test]
fn derived_a_decoder_holds_one_copy_of_the_dictionary_it_reads_with() {
    let text = input_named("text-150k").unwrap();
    let long_content = text.repeat(2)[..TOO_LONG_TO_BE_COPIED].to_vec();
    let message = &text[..700];
    let alone = compress(message, &at_level(3));
    let mut decoder = Decoder::new(limits());
    let mut output = Vec::new();
    assert_eq!(decoder.small_room_bytes(), 0);
    for _ in 0..3 {
        decoder.decompress_into(&alone, None, &mut output).unwrap();
    }
    assert_eq!(decoder.small_room_bytes(), ROOM_BYTES);
    let mut read_with = |content: &[u8]| {
        let prepared = EncoderDictionary::parse(content).unwrap();
        let dictionary = Dictionary::raw_content(content);
        let frame = compress_with_dictionary(message, &at_level(3), &prepared);
        for _ in 0..3 {
            decoder
                .decompress_into(&frame, Some(&dictionary), &mut output)
                .unwrap();
            assert_eq!(output, message);
        }
        decoder.small_room_bytes()
    };
    assert_eq!(read_with(&long_content), ROOM_BYTES);
    assert_eq!(read_with(&text[..50_000]), 50_000 + ROOM_BYTES);
    assert_eq!(read_with(&text[..100_000]), 100_000 + ROOM_BYTES);
    // A shorter one takes the place of the longest so far.
    assert_eq!(read_with(&text[1_000..3_000]), 100_000 + ROOM_BYTES);
    let longest_copied = &long_content[1..];
    assert_eq!(read_with(longest_copied), longest_copied.len() + ROOM_BYTES);
}
