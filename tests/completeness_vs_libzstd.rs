// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! What the library does and does not do, against the reference's C library: each test pins one
//! feature through the public API. A test of a missing feature checks the exact refusal or the
//! exact shape that shows it missing.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

mod support;

use std::fmt::Write as _;
use std::io::{Read, Write as _};

use bitcoin2050_zstd::error::{LimitExceeded, Section};
use bitcoin2050_zstd::frame_info::{FRAME_MAGIC_NUMBER, SKIPPABLE_MAGIC_NUMBER_BASE};
use bitcoin2050_zstd::parameters::{
    CompressionParameter, CompressionParameters, compress_with_parameters,
};
use bitcoin2050_zstd::stream;
use bitcoin2050_zstd::{
    ChecksumOption, CompressionLevel, Compressor, ContentSizeOption, DecodeError, Decoder,
    DecoderLimits, EncoderOptions, LARGEST_LEVEL, LevelOutOfRange,
    REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, SMALLEST_LEVEL, compress, decompress,
};
use support::headers::header_of;
use support::inputs::{INPUT_NAMES, SeededBytes, input_named, large_inputs};
use support::vectors::{load_dictionary, read_vector};

/// The reference's largest regular level (`zstd@5a241e6 lib/compress/clevels.h`,
/// `ZSTD_MAX_CLEVEL`) and its first "ultra" level (`programs/zstd.1.md`, `--ultra`).
const REFERENCE_LARGEST_LEVEL: u8 = 22;
const REFERENCE_FIRST_ULTRA_LEVEL: u8 = 20;
/// The reference's weakest level, `ZSTD_minCLevel()`: the negative of
/// `ZSTD_TARGETLENGTH_MAX`, which is `ZSTD_BLOCKSIZE_MAX` (`lib/zstd.h`, lines 407 and
/// 1517).
const REFERENCE_SMALLEST_LEVEL: i32 = -131_072;
/// The window of our largest levels, 16 to 19: 2^23 bytes (`encode.rs`, `window_log`),
/// the reference's at level 19 on large inputs (`zstd -19 --show-default-cparams`).
const OUR_LARGEST_WINDOW_BYTES: u64 = 1 << 23;
/// A frame starts with its 4-byte magic number (RFC 8878, 3.1.1).
const MAGIC_NUMBER_BYTES: usize = 4;
/// A skippable frame stores its data size on 4 bytes after its magic (RFC 8878, 3.1.2).
const SKIPPABLE_SIZE_BYTES: usize = 4;
/// One megabyte of test input.
const ONE_MEBIBYTE: usize = 1 << 20;
/// The largest block, 128 KiB (RFC 8878, 3.1.1.2).
const ONE_BLOCK_BYTES: usize = 128 * 1024;

fn options(level: u8, checksum: ChecksumOption) -> EncoderOptions {
    EncoderOptions::new(CompressionLevel::new(i32::from(level)).unwrap()).with_checksum(checksum)
}

fn generous_limits() -> DecoderLimits {
    DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, 1 << 30)
}

fn seeded_text(seed: u64, byte_count: usize) -> Vec<u8> {
    let words: [&[u8]; 6] = [
        b"block ", b"chain ", b"zstd ", b"frame ", b"window ", b"match ",
    ];
    let mut generator = SeededBytes::new(seed);
    let mut text = Vec::with_capacity(byte_count);
    while text.len() < byte_count {
        text.extend_from_slice(words[generator.below_usize(words.len())]);
    }
    text.truncate(byte_count);
    text
}

/// A skippable frame (RFC 8878, 3.1.2) carrying `user_data`.
fn skippable_frame(user_data: &[u8]) -> Vec<u8> {
    let mut frame = SKIPPABLE_MAGIC_NUMBER_BASE.to_le_bytes().to_vec();
    let size = u32::try_from(user_data.len()).unwrap();
    frame.extend(size.to_le_bytes());
    frame.extend_from_slice(user_data);
    assert_eq!(
        frame.len(),
        MAGIC_NUMBER_BYTES + SKIPPABLE_SIZE_BYTES + user_data.len()
    );
    frame
}

/// Present: several frames, skippable frames between them, and the checksum, as the
/// reference's `ZSTD_decompress` reads them (`lib/zstd.h`, "multiple successive frames").
#[test]
fn passing_our_frames_concatenated_around_a_skippable_frame_decode_as_one_output() {
    let first = seeded_text(1, 70_000);
    let second = seeded_text(2, 30_000);
    let mut input = compress(&first, &options(3, ChecksumOption::Included));
    input.extend(skippable_frame(b"metadata the decoder ignores"));
    input.extend(compress(&second, &options(19, ChecksumOption::Omitted)));
    let output = decompress(&input, &generous_limits(), None).unwrap();
    assert_eq!(output.len(), first.len() + second.len());
    assert_eq!(&output[..first.len()], first.as_slice());
    assert_eq!(&output[first.len()..], second.as_slice());
}

/// Level 0 (the reference's "default", level 3), 20 to 22 ("ultra"), and the negative "fast"
/// levels down to `ZSTD_minCLevel()`, -131072; refused past the reference's range, with the
/// level.
#[test]
fn breaking_levels_past_the_references_range_are_refused_with_the_level() {
    assert_eq!(LARGEST_LEVEL, i32::from(REFERENCE_LARGEST_LEVEL));
    assert_eq!(SMALLEST_LEVEL, REFERENCE_SMALLEST_LEVEL);
    assert_eq!(CompressionLevel::new(0), CompressionLevel::new(3));
    for level in REFERENCE_FIRST_ULTRA_LEVEL..=REFERENCE_LARGEST_LEVEL {
        assert_eq!(
            CompressionLevel::new(i32::from(level)).map(CompressionLevel::value),
            Ok(i32::from(level))
        );
    }
    for level in [-1, -5, REFERENCE_SMALLEST_LEVEL] {
        assert_eq!(
            CompressionLevel::new(level).map(CompressionLevel::value),
            Ok(level)
        );
    }
    let below = REFERENCE_SMALLEST_LEVEL - 1;
    assert_eq!(
        CompressionLevel::new(below),
        Err(LevelOutOfRange { level: below })
    );
}

/// Streaming decompression. The one-shot decoder still takes a whole input and gives nothing of
/// a frame cut short; the streaming reader (`stream::read::Decoder`, the reference's
/// `ZSTD_decompressStream`) gives every block decoded before the cut, then the same truncation.
#[test]
fn breaking_a_frame_cut_short_gives_its_decoded_blocks_through_the_stream_then_its_truncation() {
    let content = seeded_text(3, 400_000);
    let frame = compress(&content, &options(1, ChecksumOption::Omitted));
    let cut = &frame[..frame.len() / 2];
    let mut decoder = Decoder::new(generous_limits());
    let mut output = Vec::new();
    let refused = decoder.decompress_into(cut, None, &mut output).unwrap_err();
    assert!(
        matches!(
            refused,
            DecodeError::Truncated {
                section: Section::BlockContent,
                ..
            }
        ),
        "{refused:?}"
    );
    assert_eq!(output, Vec::<u8>::new());
    let mut reader = stream::read::Decoder::new(cut);
    let mut streamed = Vec::new();
    let stream_refusal = reader.read_to_end(&mut streamed).unwrap_err();
    assert_eq!(stream::refusal_of(&stream_refusal), Some(&refused));
    assert!(streamed.len() >= ONE_BLOCK_BYTES);
    assert!(content.starts_with(&streamed));
}

/// Memory bounded by the window. The one-shot decoder keeps the whole output, so its output
/// limit is what bounds its memory; the streaming reader reads the same frame, whose window is
/// 2^19 bytes, holding far less than its 2 MiB.
#[test]
fn derived_the_streaming_reader_holds_a_window_where_the_one_shot_path_holds_the_output() {
    let content = seeded_text(4, 2 * ONE_MEBIBYTE);
    let frame = compress(&content, &options(1, ChecksumOption::Omitted));
    let header = header_of(&frame);
    assert_eq!(header.window_size_bytes, 1 << 19);
    let output_limit_bytes = u64::try_from(ONE_MEBIBYTE).unwrap();
    let limits = DecoderLimits::new(REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES, output_limit_bytes);
    let refused = decompress(&frame, &limits, None).unwrap_err();
    assert_eq!(
        refused,
        DecodeError::Limit(LimitExceeded::Output {
            requested_bytes: u64::try_from(content.len()).unwrap(),
            limit_bytes: output_limit_bytes,
        })
    );
    let mut reader = stream::read::Decoder::new(frame.as_slice());
    let mut piece = vec![0_u8; 65_536];
    let mut streamed = Vec::new();
    let mut largest_buffer_bytes = 0;
    loop {
        let read_bytes = reader.read(&mut piece).unwrap();
        largest_buffer_bytes = largest_buffer_bytes.max(reader.buffer_capacity_bytes());
        if read_bytes == 0 {
            break;
        }
        streamed.extend_from_slice(&piece[..read_bytes]);
    }
    assert!(streamed == content);
    let window_bytes = usize::try_from(header.window_size_bytes).unwrap();
    assert!(largest_buffer_bytes <= 2 * window_bytes + 8 * ONE_BLOCK_BYTES);
    assert!(largest_buffer_bytes < content.len());
}

/// Without far matches asked for (`tests/long_distance.rs`), an input one byte past 8 MiB gets a
/// window of 2^23 at level 19, as the reference's. Levels 20 to 22 open larger windows (next
/// test).
#[test]
fn neutral_level_nineteen_window_stays_eight_mebibytes_past_eight_mebibytes() {
    let content = vec![0_u8; usize::try_from(OUR_LARGEST_WINDOW_BYTES).unwrap() + 1];
    let frame = compress(&content, &options(19, ChecksumOption::Omitted));
    let header = header_of(&frame);
    assert_eq!(header.window_size_bytes, OUR_LARGEST_WINDOW_BYTES);
    assert_eq!(header.content_size, Some(OUR_LARGEST_WINDOW_BYTES + 1));
}

/// The "ultra" levels open windows past 2^23, the reference's (`zstd --ultra -22
/// --show-default-cparams`: 2^27), held to the input's size: an input one byte past 8 MiB is
/// one segment at level 22.
#[test]
fn passing_level_twenty_two_opens_a_window_past_eight_mebibytes() {
    let content = vec![0_u8; usize::try_from(OUR_LARGEST_WINDOW_BYTES).unwrap() + 1];
    let frame = compress(&content, &options(22, ChecksumOption::Omitted));
    let header = header_of(&frame);
    assert_eq!(header.window_size_bytes, OUR_LARGEST_WINDOW_BYTES + 1);
    assert_eq!(
        decompress(&frame, &generous_limits(), None).unwrap(),
        content
    );
}

/// Present on the decoder side, missing on the encoder side: a dictionary frame of the
/// reference (trained by `zstd --train`) decodes with its dictionary, and our encoder's
/// options are a level and a checksum only. The struct literal below lists every field:
/// a dictionary option added later breaks this test on purpose.
#[test]
fn inverse_a_dictionary_is_read_but_never_written() {
    let dictionary = load_dictionary("records.dict");
    let frame = read_vector("records-40k.l3-dict.zst");
    let original = input_named("records-40k").unwrap();
    let decoded = decompress(&frame, &generous_limits(), Some(&dictionary)).unwrap();
    assert_eq!(decoded, original);
    let every_option = EncoderOptions::new(CompressionLevel::new(3).unwrap());
    let ours = compress(&original, &every_option);
    let header = header_of(&ours);
    assert_eq!(header.dictionary_id, None);
    let round_trip = decompress(&ours, &generous_limits(), None).unwrap();
    assert_eq!(round_trip, original);
}

/// The content size is an option, as `ZSTD_c_contentSizeFlag` (and the checksum, as before).
/// With the default options every frame announces its size; with `ContentSizeOption::Omitted`
/// none does, and the frame still decodes.
#[test]
fn derived_the_content_size_and_the_checksum_are_options_of_every_frame() {
    for byte_count in [0, 1, 255, 256, 65_791, 65_792, 300_000] {
        let content = seeded_text(5, byte_count);
        for checksum in [ChecksumOption::Included, ChecksumOption::Omitted] {
            let frame = compress(&content, &options(1, checksum));
            assert_eq!(
                &frame[..MAGIC_NUMBER_BYTES],
                FRAME_MAGIC_NUMBER.to_le_bytes()
            );
            let header = header_of(&frame);
            let expected_size = u64::try_from(byte_count).unwrap();
            assert_eq!(header.content_size, Some(expected_size));
            assert_eq!(header.has_checksum, checksum == ChecksumOption::Included);
            let mut omitted = CompressionParameters::from(options(1, checksum));
            omitted
                .set(CompressionParameter::ContentSize(
                    ContentSizeOption::Omitted,
                ))
                .unwrap();
            let without_size = compress_with_parameters(&content, &omitted);
            let omitted_header = header_of(&without_size);
            assert_eq!(omitted_header.content_size, None);
            assert_eq!(
                omitted_header.has_checksum,
                checksum == ChecksumOption::Included
            );
            let decoded = decompress(&without_size, &generous_limits(), None).unwrap();
            assert_eq!(decoded, content);
        }
    }
}

/// The compressor and the decoder move across threads, so that a caller can compress independent
/// frames side by side itself; one frame shared by threads is in `tests/threads.rs`.
#[test]
fn derived_the_compressor_and_the_decoder_can_be_sent_to_other_threads() {
    fn assert_send_and_sync<Value: Send + Sync>() {}
    assert_send_and_sync::<Compressor>();
    assert_send_and_sync::<Decoder>();
    let inputs: Vec<Vec<u8>> = (0..4).map(|seed| seeded_text(seed, 50_000)).collect();
    let frames: Vec<Vec<u8>> = std::thread::scope(|scope| {
        let workers: Vec<_> = inputs
            .iter()
            .map(|input| scope.spawn(|| compress(input, &options(3, ChecksumOption::Omitted))))
            .collect();
        workers
            .into_iter()
            .map(|worker| worker.join().unwrap())
            .collect()
    });
    let joined: Vec<u8> = frames.concat();
    let decoded = decompress(&joined, &generous_limits(), None).unwrap();
    assert_eq!(decoded, inputs.concat());
}

/// What our frame of level 9 has more than the C library's, at most, for each input: the
/// difference measured, less than nothing for nearly all. The 40 bytes of the short input of runs
/// are the headers of the blocks it is cut into.
const LARGEST_LEVEL_NINE_EXCESS_BYTES: [(&str, i64); 17] = [
    ("empty", 0),
    ("one-byte", 0),
    ("text-1k", -1),
    ("text-150k", -1_683),
    ("text-block-exact", -1_280),
    ("text-block-plus-one", -1_518),
    ("random-20k", 0),
    ("runs-300k", 40),
    ("records-40k", -55),
    ("mixed-80k", -750),
    ("dictionary-samples", -312),
    ("raw-dictionary", -11),
    ("far-repeat-8m", -31),
    ("text", -101_189),
    ("runs", -151),
    ("records", -22_558),
    ("mixed", -47_791),
];

/// Level 9 has half the reference's rows on large inputs: its frames stay under the C library's.
#[test]
fn derived_level_nine_writes_no_more_than_the_c_library() {
    let named = INPUT_NAMES.map(|name| (name, input_named(name).unwrap()));
    let inputs = named.into_iter().chain(large_inputs());
    let mut c_compressor = zstd::bulk::Compressor::new(9).unwrap();
    c_compressor.include_checksum(false).unwrap();
    let mut larger = Vec::new();
    for ((name, input), (bound_name, largest_excess)) in inputs.zip(LARGEST_LEVEL_NINE_EXCESS_BYTES)
    {
        assert_eq!(name, bound_name);
        let ours = compress(&input, &options(9, ChecksumOption::Omitted));
        let theirs = c_compressor.compress(&input).unwrap();
        let excess = i64::try_from(ours.len()).unwrap() - i64::try_from(theirs.len()).unwrap();
        if excess > largest_excess {
            larger.push((name, excess));
        }
    }
    assert_eq!(larger, []);
}

/// The largest frames of two blocks, and those of the smallest tables.
const PIECE_OF_TWO_BLOCKS_BYTES: usize = 256 * 1024;
const PIECE_OF_HALF_A_BLOCK_BYTES: usize = 64 * 1024;
const SMALL_PIECE_BYTES: usize = 16 * 1024;
const SMALLEST_PIECE_BYTES: usize = 4 * 1024;
/// No input is as large: each is one frame.
const WHOLE: usize = usize::MAX;

/// What the frames of every input, cut into pieces of the size given, have more in all than the C
/// library's at the level given: the difference measured, less than nothing where ours are smaller. The
/// bounds come from our own frames: they say that none has grown since.
/// The words of these inputs are drawn from a few, which one table finds less well than those of a
/// language.
const LARGEST_EXCESS_BYTES: [(u8, usize, i64); 19] = [
    (1, WHOLE, 18_559),
    (1, PIECE_OF_TWO_BLOCKS_BYTES, -36_162),
    (1, SMALL_PIECE_BYTES, -46_657),
    (2, WHOLE, 12_180),
    (2, PIECE_OF_TWO_BLOCKS_BYTES, -31_748),
    (2, PIECE_OF_HALF_A_BLOCK_BYTES, -100_218),
    (2, SMALL_PIECE_BYTES, -59_313),
    (4, WHOLE, -127_144),
    (7, WHOLE, -141_235),
    (7, PIECE_OF_TWO_BLOCKS_BYTES, -179_294),
    (7, PIECE_OF_HALF_A_BLOCK_BYTES, -204_843),
    (7, SMALL_PIECE_BYTES, -4_188),
    (9, SMALL_PIECE_BYTES, 11_581),
    (9, SMALLEST_PIECE_BYTES, -34_219),
    (10, WHOLE, -136_788),
    (10, SMALL_PIECE_BYTES, 11_272),
    (10, SMALLEST_PIECE_BYTES, -34_214),
    (11, WHOLE, -114_599),
    (12, WHOLE, -98_520),
];
/// The levels held input by input: in frames of two blocks, and level 7, whose tables are the same
/// for every larger input, in whole frames too.
const LEVELS_HELD_BY_INPUT: [(u8, usize); 4] = [
    (1, PIECE_OF_TWO_BLOCKS_BYTES),
    (2, PIECE_OF_TWO_BLOCKS_BYTES),
    (7, PIECE_OF_TWO_BLOCKS_BYTES),
    (7, WHOLE),
];
/// There, no input may be larger than with the C library by more than this share, or by more than a
/// few block headers where next to nothing is left to write.
const LARGEST_EXCESS_PERCENT: i64 = 3;
const FEW_BLOCK_HEADERS_BYTES: i64 = 32;

/// The bytes of all the frames of `input` cut into pieces: ours, then the C library's, which opens ours.
fn sizes_of_all_frames(input: &[u8], level: u8, piece_bytes: usize) -> (i64, i64) {
    let mut c_compressor = zstd::bulk::Compressor::new(i32::from(level)).unwrap();
    c_compressor.include_checksum(false).unwrap();
    let (mut ours_bytes, mut theirs_bytes) = (0, 0);
    for piece in input.chunks(piece_bytes) {
        let ours = compress(piece, &options(level, ChecksumOption::Omitted));
        let theirs = c_compressor.compress(piece).unwrap();
        assert_the_c_library_opens(&ours, piece);
        ours_bytes += i64::try_from(ours.len()).unwrap();
        theirs_bytes += i64::try_from(theirs.len()).unwrap();
    }
    (ours_bytes, theirs_bytes)
}

/// The largest inputs go past the windows of the levels, where a table must forget what it holds.
fn assert_the_c_library_opens(frame: &[u8], content: &[u8]) {
    let opened = zstd::bulk::decompress(frame, content.len()).unwrap();
    assert!(opened == content, "{} bytes", content.len());
}

fn every_input() -> Vec<(&'static str, Vec<u8>)> {
    let named = INPUT_NAMES.map(|name| (name, input_named(name).unwrap()));
    named.into_iter().chain(large_inputs()).collect()
}

/// The settings that are our own at these levels keep their frames where they were measured against
/// the C library's.
#[test]
fn derived_our_own_settings_keep_their_size_against_the_c_library() {
    let inputs = every_input();
    for (level, piece_bytes, largest_excess) in LARGEST_EXCESS_BYTES {
        let mut excess = 0;
        for (_, input) in &inputs {
            let (ours, theirs) = sizes_of_all_frames(input, level, piece_bytes);
            excess += ours - theirs;
        }
        assert!(
            excess <= largest_excess,
            "level {level}, pieces of {piece_bytes} bytes: {excess} bytes more, not {largest_excess}"
        );
    }
}

/// The same for the negative levels, which write their literals as the C library does. Their key is
/// longer than its own, and misses more of the words these inputs repeat than of a language's.
const LARGEST_NEGATIVE_LEVELS_EXCESS_BYTES: [(i32, usize, i64); 9] = [
    (-1, WHOLE, -14_422),
    (-1, PIECE_OF_HALF_A_BLOCK_BYTES, 182_840),
    (-1, SMALL_PIECE_BYTES, 145_363),
    (-5, WHOLE, 128_197),
    (-5, PIECE_OF_HALF_A_BLOCK_BYTES, 195_444),
    (-5, SMALL_PIECE_BYTES, 82_337),
    (-7, WHOLE, 376_659),
    (-7, PIECE_OF_HALF_A_BLOCK_BYTES, 395_451),
    (-7, SMALL_PIECE_BYTES, 1_276_349),
];

#[test]
fn derived_the_negative_levels_keep_their_size_against_the_c_library() {
    let inputs = every_input();
    for (level, piece_bytes, largest_excess) in LARGEST_NEGATIVE_LEVELS_EXCESS_BYTES {
        let mut c_compressor = zstd::bulk::Compressor::new(level).unwrap();
        c_compressor.include_checksum(false).unwrap();
        let level = CompressionLevel::new(level).unwrap();
        let options = EncoderOptions::new(level).with_checksum(ChecksumOption::Omitted);
        let mut excess = 0;
        for piece in inputs
            .iter()
            .flat_map(|(_, input)| input.chunks(piece_bytes))
        {
            let theirs = c_compressor.compress(piece).unwrap().len();
            let ours = compress(piece, &options);
            assert_the_c_library_opens(&ours, piece);
            excess += i64::try_from(ours.len()).unwrap() - i64::try_from(theirs).unwrap();
        }
        assert!(
            excess <= largest_excess,
            "{level:?}, pieces of {piece_bytes} bytes: {excess} bytes more, not {largest_excess}"
        );
    }
}

/// A total can hide one input that does badly: none does, at the two levels that search one table
/// and at the one that follows links in two.
#[test]
fn breaking_no_input_is_left_far_larger_than_with_the_c_library() {
    let mut larger = Vec::new();
    for (level, piece_bytes) in LEVELS_HELD_BY_INPUT {
        for (name, input) in every_input() {
            let (ours, theirs) = sizes_of_all_frames(&input, level, piece_bytes);
            let largest_excess = theirs * LARGEST_EXCESS_PERCENT / 100 + FEW_BLOCK_HEADERS_BYTES;
            if ours - theirs > largest_excess {
                larger.push((level, piece_bytes, name, ours, theirs));
            }
        }
    }
    assert_eq!(larger, []);
}

/// What one program writes each time it runs: the same lines, a few of them moved, and times that
/// change.
fn log_of_many_runs() -> Vec<u8> {
    const RUNS: u64 = 60;
    const LINES: u64 = 300;
    let mut log = Vec::new();
    let mut draws = SeededBytes::new(26);
    for run in 0..RUNS {
        writeln!(log, "run {run} started").unwrap();
        for line in 0..LINES {
            let draw = draws.next_byte();
            let step = if draw < 8 { u64::from(draw) } else { line };
            write!(log, "step {} of module {} ", step * 7_919, step % 13).unwrap();
            match draw {
                0..=40 => writeln!(log, "done in {} ms", draws.below(1_000)).unwrap(),
                _ => writeln!(log, "done").unwrap(),
            }
        }
    }
    log
}

/// At the levels that price matches, how much larger than with the C library the frame of such a log
/// may be, in percent. Levels 13 to 17 search less than it does, for their speed.
const LARGEST_LOG_EXCESS_PERCENT: [(u8, i64); 7] = [
    (13, 20),
    (14, 20),
    (15, 20),
    (16, 6),
    (17, 6),
    (18, 0),
    (19, 3),
];

/// Long copies follow each other there, and the search jumps from one to the next. When it landed
/// inside one, it found nothing: these frames were 80 % larger at levels 13 to 15, and 25 % at 16.
#[test]
fn breaking_a_log_of_many_runs_is_not_left_larger_at_the_levels_that_price_matches() {
    let log = log_of_many_runs();
    for (level, largest_excess_percent) in LARGEST_LOG_EXCESS_PERCENT {
        let (ours, theirs) = sizes_of_all_frames(&log, level, WHOLE);
        let largest = theirs + theirs * largest_excess_percent / 100;
        assert!(
            ours <= largest,
            "level {level}: {ours} bytes, {theirs} with the C library"
        );
    }
}

/// Texts of few letters, where a short copy costs more than what it copies: numbers, hashes, rows.
fn texts_of_few_letters() -> [(&'static str, String); 3] {
    const LINES: u64 = 2_500;
    let mut draws = SeededBytes::new(16);
    let mut hashes = String::new();
    let mut numbers = String::new();
    let mut rows = String::new();
    for line in 0..LINES {
        writeln!(hashes, "{:016x}{:016x}", draws.next_u64(), draws.next_u64()).unwrap();
        writeln!(numbers, "{}", draws.below(1_000_000)).unwrap();
        let city = ["Lyon", "Lille", "Nantes"][draws.below_usize(3)];
        writeln!(rows, "{line},{city},{}", draws.below(100_000)).unwrap();
    }
    [("hashes", hashes), ("numbers", numbers), ("rows", rows)]
}

/// The first estimate of the prices counted every copy it saw. On these texts it led the search to
/// frames up to 18 % larger than those of level 11, and of the C library.
#[test]
fn breaking_texts_of_few_letters_are_no_larger_than_with_the_c_library() {
    for (name, text) in texts_of_few_letters() {
        for level in 11..=19 {
            let (ours, theirs) = sizes_of_all_frames(text.as_bytes(), level, WHOLE);
            let largest = theirs + theirs / 200;
            assert!(
                ours <= largest,
                "{name}, level {level}: {ours} bytes, not {theirs}"
            );
        }
    }
}
