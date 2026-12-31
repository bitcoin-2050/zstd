// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Compression shared between threads ([`CompressionParameter::Threads`]): one ordinary frame,
//! the same whatever the number of threads and the way the content is given, read by both
//! libraries, in a memory that follows the number of threads.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

mod support;

use std::io::Write;
use std::num::NonZeroUsize;

use bitcoin2050_zstd::dictionary::EncoderDictionary;
use bitcoin2050_zstd::frame_info::compress_bound;
use bitcoin2050_zstd::parameters::{
    LARGEST_THREAD_COUNT, ParameterError, compress_with_parameters,
};
use bitcoin2050_zstd::stream::{PledgeError, pledge_refusal_of, write};
use bitcoin2050_zstd::{
    ChecksumOption, CompressionLevel, CompressionParameter, CompressionParameters, Compressor,
    ContentSizeOption, DecoderLimits, Dictionary, decompress,
};
use support::headers::header_of;
use support::inputs::SeededBytes;
use support::streams::{Flushing, Pieces, read_through_encoder, write_through_encoder};

/// The jobs of level 1: two windows of 2^19 bytes, and at least 2^21 bytes.
const JOB_BYTES: usize = 1 << 21;
/// What a job of level 1 looks back over: half a window.
const OVERLAP_BYTES: usize = 1 << 18;

fn level_one(threads: usize) -> CompressionParameters {
    let mut parameters = CompressionParameters::new(CompressionLevel::FASTEST);
    parameters
        .set(CompressionParameter::Threads(NonZeroUsize::new(threads)))
        .unwrap();
    parameters
}

fn without_content_size(parameters: &CompressionParameters) -> CompressionParameters {
    let mut omitted = *parameters;
    let option = CompressionParameter::ContentSize(ContentSizeOption::Omitted);
    omitted.set(option).unwrap();
    omitted
}

/// Lines of words and numbers, with random bytes and runs between them.
fn varied_content(seed: u64, byte_count: usize) -> Vec<u8> {
    let mut generator = SeededBytes::new(seed);
    let mut content = Vec::with_capacity(byte_count + 5_000);
    while content.len() < byte_count {
        match generator.below(40) {
            0 => generator.fill(&mut content, 3_000),
            1 => content.resize(content.len() + 5_000, generator.next_byte()),
            _ => {
                let line = format!("{} of the height {}\n", generator.below(900), content.len());
                for _ in 0..20 {
                    content.extend_from_slice(line.as_bytes());
                    content.push(generator.next_byte());
                }
            }
        }
    }
    content.truncate(byte_count);
    content
}

fn assert_both_libraries_read(frame: &[u8], content: &[u8]) {
    let limits = DecoderLimits::for_output(1 << 28);
    assert!(decompress(frame, &limits, None).unwrap() == content);
    assert!(zstd::bulk::decompress(frame, content.len()).unwrap() == content);
}

#[test]
fn passing_a_frame_shared_by_threads_is_read_by_both_libraries() {
    let content = varied_content(1, 3 * JOB_BYTES + 77);
    for level in [-5, 1, 2, 3, 5] {
        let mut parameters = level_one(4);
        let level = CompressionLevel::new(level).unwrap();
        parameters.set(CompressionParameter::Level(level)).unwrap();
        let frame = compress_with_parameters(&content, &parameters);
        assert_both_libraries_read(&frame, &content);
        let whole = compress_with_parameters(&content, &CompressionParameters::new(level));
        assert_ne!(frame, whole, "level {level:?} was not cut into jobs");
    }
}

#[test]
fn breaking_too_many_threads_are_refused_and_nothing_changes() {
    let mut parameters = level_one(3);
    let refusal = parameters
        .set(CompressionParameter::Threads(NonZeroUsize::new(257)))
        .unwrap_err();
    assert_eq!(
        refusal,
        ParameterError::TooManyThreads {
            threads: 257,
            largest: 256,
        }
    );
    assert_eq!(refusal.to_string(), "257 threads, 256 at most");
    assert_eq!(parameters.threads(), NonZeroUsize::new(3));
    let most = NonZeroUsize::new(LARGEST_THREAD_COUNT);
    parameters.set(CompressionParameter::Threads(most)).unwrap();
    assert_eq!(parameters.threads(), most);
}

/// A promise broken after several jobs is refused with both sizes, and the number of threads does
/// not change once a frame has begun.
#[test]
fn breaking_a_stream_with_threads_refuses_what_one_without_refuses() {
    let content = varied_content(2, 2 * JOB_BYTES + 9);
    let pledged_bytes = u64::try_from(content.len()).unwrap();
    let mut encoder = write::Encoder::with_parameters(Vec::new(), &level_one(2));
    encoder
        .set_pledged_source_size(Some(pledged_bytes))
        .unwrap();
    encoder.write_all(&content).unwrap();
    let change = CompressionParameter::Threads(NonZeroUsize::new(4));
    assert_eq!(
        encoder.set_parameter(change),
        Err(ParameterError::FrameInProgress)
    );
    let exceeded = encoder.write(b"!").unwrap_err();
    assert_eq!(
        pledge_refusal_of(&exceeded),
        Some(&PledgeError::Exceeded {
            pledged_bytes,
            given_bytes: pledged_bytes + 1,
        })
    );
    assert_both_libraries_read(&encoder.finish().unwrap(), &content);

    let mut short_encoder = write::Encoder::with_parameters(Vec::new(), &level_one(2));
    short_encoder
        .set_pledged_source_size(Some(pledged_bytes))
        .unwrap();
    short_encoder.write_all(&content[1..]).unwrap();
    let not_reached = short_encoder.finish().unwrap_err();
    assert_eq!(
        pledge_refusal_of(&not_reached),
        Some(&PledgeError::NotReached {
            pledged_bytes,
            given_bytes: pledged_bytes - 1,
        })
    );
}

/// The same bytes from one thread to sixteen, in one call, into the caller's buffer, and as a
/// stream whatever the sizes of its writes and reads.
#[test]
fn neutral_the_threads_and_the_calls_change_no_byte() {
    let content = varied_content(3, 4 * JOB_BYTES + 1);
    let expected = compress_with_parameters(&content, &level_one(1));
    let expected_stream = compress_with_parameters(&content, &without_content_size(&level_one(1)));
    for threads in [2, 5, 16] {
        let parameters = level_one(threads);
        let frame = compress_with_parameters(&content, &parameters);
        assert!(frame == expected, "{threads} threads");
        let mut buffer = vec![0; compress_bound(content.len())];
        let frame_bytes = Compressor::with_parameters(&parameters)
            .compress_to_buffer(&content, &mut buffer)
            .unwrap();
        assert!(buffer[..frame_bytes] == expected);
        for write_bytes in [70_001, usize::MAX] {
            let (streamed, _) =
                write_through_encoder(&content, write_bytes, &parameters, None, Flushing::Never);
            assert!(
                streamed == expected_stream,
                "{threads} threads, {write_bytes}"
            );
        }
        let pieces = Pieces {
            source_bytes: 131_073,
            call_bytes: 10_000,
        };
        assert!(read_through_encoder(&content, pieces, &parameters) == expected_stream);
    }
}

/// A content of one job is not cut: its frame is the one written without threads.
#[test]
fn neutral_a_content_of_one_job_gives_the_frame_of_one_thread() {
    let content = varied_content(4, JOB_BYTES + 1);
    let alone = CompressionParameters::new(CompressionLevel::FASTEST);
    for byte_count in [0, 1, 1_000, JOB_BYTES] {
        let expected = compress_with_parameters(&content[..byte_count], &alone);
        let frame = compress_with_parameters(&content[..byte_count], &level_one(8));
        assert!(frame == expected, "{byte_count} bytes");
    }
    let cut = compress_with_parameters(&content, &level_one(8));
    assert!(cut != compress_with_parameters(&content, &alone));
}

/// A stream ended on a cut or a byte beside it, whatever its size was said to be.
#[test]
fn inverse_every_size_beside_a_cut_comes_back() {
    let content = varied_content(5, 2 * JOB_BYTES + 1);
    for byte_count in [
        JOB_BYTES - 1,
        JOB_BYTES,
        JOB_BYTES + 1,
        2 * JOB_BYTES - 1,
        2 * JOB_BYTES,
        2 * JOB_BYTES + 1,
    ] {
        let content = &content[..byte_count];
        let pledged_bytes = u64::try_from(byte_count).unwrap();
        for pledge in [None, Some(pledged_bytes)] {
            let parameters = level_one(3);
            let (frame, _) =
                write_through_encoder(content, 100_000, &parameters, pledge, Flushing::Never);
            assert_both_libraries_read(&frame, content);
            let is_size_known = pledge.is_some() || byte_count <= JOB_BYTES;
            assert_eq!(header_of(&frame).content_size.is_some(), is_size_known);
        }
    }
}

/// Everything written before a flush can be read after it, from the first byte on; and a frame
/// that ends right after one ends with an empty block.
#[test]
fn inverse_what_was_written_before_a_flush_is_readable_after_it() {
    let content = varied_content(6, JOB_BYTES + 400_000);
    let mut encoder = write::Encoder::with_parameters(Vec::new(), &level_one(3));
    let mut written = 0;
    for piece_bytes in [1, 300_000, 0, 7, JOB_BYTES, 99_992] {
        encoder
            .write_all(&content[written..written + piece_bytes])
            .unwrap();
        written += piece_bytes;
        encoder.flush().unwrap();
        let mut decoder = zstd::stream::write::Decoder::new(Vec::new()).unwrap();
        decoder.write_all(encoder.get_ref()).unwrap();
        decoder.flush().unwrap();
        assert!(
            decoder.get_ref().as_slice() == &content[..written],
            "{written} bytes"
        );
    }
    assert_eq!(written, content.len());
    assert_both_libraries_read(&encoder.finish().unwrap(), &content);
}

#[test]
fn inverse_a_dictionary_serves_the_start_of_a_shared_frame() {
    let content = varied_content(7, 2 * JOB_BYTES + 5);
    let dictionary_bytes = &content[..50_000];
    let prepared = EncoderDictionary::parse(dictionary_bytes).unwrap();
    let parameters = level_one(3);
    let mut in_one_call = Vec::new();
    Compressor::with_parameters(&without_content_size(&parameters)).compress_with_dictionary_into(
        &content,
        &prepared,
        &mut in_one_call,
    );
    let mut encoder = write::Encoder::with_dictionary(Vec::new(), &parameters, &prepared);
    encoder.write_all(&content).unwrap();
    assert!(encoder.finish().unwrap() == in_one_call);
    let limits = DecoderLimits::for_output(1 << 28);
    let dictionary = Dictionary::parse(dictionary_bytes).unwrap();
    let given_back = decompress(&in_one_call, &limits, Some(&dictionary)).unwrap();
    assert!(given_back == content);
    let mut c_reader = zstd::bulk::Decompressor::with_dictionary(dictionary_bytes).unwrap();
    assert!(c_reader.decompress(&in_one_call, content.len()).unwrap() == content);
}

/// A stream holds two inputs more than it has threads, one that waits and one that fills, each with
/// what it looks back over, and as many outputs, whichever side goes faster. A stream twice as long
/// holds the same.
#[test]
fn derived_the_memory_follows_the_threads_and_not_the_stream() {
    let content = varied_content(8, 16 * JOB_BYTES);
    for threads in [1, 3, 8] {
        let parameters = level_one(threads);
        let input_bytes = (threads + 2) * (JOB_BYTES + OVERLAP_BYTES);
        let output_bytes = (threads + 2) * compress_bound(JOB_BYTES);
        let most_bytes = input_bytes + output_bytes;
        for job_count in [8, 16] {
            let content = &content[..job_count * JOB_BYTES];
            let (_, largest_buffer_bytes) =
                write_through_encoder(content, 500_000, &parameters, None, Flushing::Never);
            // Two inputs and an output: more than the encoder's own buffers.
            assert!(largest_buffer_bytes > 3 * JOB_BYTES);
            assert!(
                largest_buffer_bytes <= most_bytes,
                "{threads} threads, {job_count} jobs: {largest_buffer_bytes} above {most_bytes}"
            );
        }
    }
}

/// The checksum is that of the whole content, and leaving it out takes nothing else away.
#[test]
fn derived_the_checksum_covers_every_job() {
    let content = varied_content(9, 2 * JOB_BYTES + 1);
    let with_checksum = compress_with_parameters(&content, &level_one(4));
    let mut parameters = level_one(4);
    let omitted = CompressionParameter::Checksum(ChecksumOption::Omitted);
    parameters.set(omitted).unwrap();
    let without = compress_with_parameters(&content, &parameters);
    assert_eq!(with_checksum.len(), without.len() + 4);
    // The first difference is the flag in the frame header descriptor, after the magic number.
    let blocks = 5..without.len();
    assert!(with_checksum[blocks.clone()] == without[blocks]);
    let mut damaged = with_checksum.clone();
    *damaged.last_mut().unwrap() ^= 1;
    let limits = DecoderLimits::for_output(1 << 28);
    assert!(decompress(&with_checksum, &limits, None).is_ok());
    assert!(matches!(
        decompress(&damaged, &limits, None),
        Err(bitcoin2050_zstd::DecodeError::ChecksumMismatch { .. })
    ));
}
