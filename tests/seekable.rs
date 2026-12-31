// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Files that open in the middle: what is asked for comes back, the C library opens ours and we open its own, and a table that
//! does not fit its file is refused.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "helpers of this test file: a failure is the test failure, with its location"
)]

mod support;

use std::io::{self, Cursor, ErrorKind, Read, Seek, SeekFrom, Write};
use std::num::NonZeroUsize;

use bitcoin2050_zstd::error::{LimitExceeded, Section};
use bitcoin2050_zstd::seekable::{
    LARGEST_FRAME_CONTENT_BYTES, Reader, SeekTable, SeekTableError, Writer, table_refusal_of,
};
use bitcoin2050_zstd::stream::refusal_of;
use bitcoin2050_zstd::{
    CompressionLevel, CompressionParameter, CompressionParameters, DecodeError, DecoderLimits,
    EncoderOptions, compress, compress_with_parameters, decompress,
};
use support::inputs::SeededBytes;
use zstd::zstd_safe::seekable::{Seekable, SeekableCStream};
use zstd::zstd_safe::{InBuffer, OutBuffer};

const FRAME_BYTES: u32 = 10_000;
const CONTENT_BYTES: usize = 95_000;
/// Nine whole frames and a half.
const FRAME_COUNT: usize = 10;
/// The footer of a table: the number of its frames, its descriptor, and the magic number.
const FOOTER_BYTES: usize = 9;

/// Lines that each say their own number: no part of the content is that of another place.
fn content() -> Vec<u8> {
    let lines: String = (0..)
        .map(|line| format!("line {line}\n"))
        .take(10_000)
        .collect();
    lines.into_bytes()[..CONTENT_BYTES].to_vec()
}

fn writer_into<W: Write>(destination: W, level: i32) -> Writer<W> {
    let parameters = CompressionParameters::new(CompressionLevel::new(level).unwrap());
    Writer::with_parameters(destination, &parameters, FRAME_BYTES).unwrap()
}

fn parameters_with(level: i32, threads: usize) -> CompressionParameters {
    let mut parameters = CompressionParameters::new(CompressionLevel::new(level).unwrap());
    let threads = CompressionParameter::Threads(NonZeroUsize::new(threads));
    parameters.set(threads).unwrap();
    parameters
}

fn seekable(content: &[u8]) -> Vec<u8> {
    let mut writer = writer_into(Vec::new(), 3);
    writer.write_all(content).unwrap();
    writer.finish().unwrap()
}

/// A file as other programs write it: the format has no checksum of the table.
fn without_the_checksum_of_its_table(file: &[u8]) -> Vec<u8> {
    let table = SeekTable::of_file(file).unwrap();
    let frames_end = table.frames().last().map_or(0, |frame| {
        frame.compressed_start + u64::from(frame.compressed_bytes)
    });
    let frames = &file[..usize::try_from(frames_end).unwrap()];
    [frames, &table.to_bytes()].concat()
}

fn reader(file: &[u8]) -> Reader<Cursor<&[u8]>> {
    Reader::new(Cursor::new(file)).unwrap()
}

fn read_at<R: Read + Seek>(reader: &mut Reader<R>, start: usize, byte_count: usize) -> Vec<u8> {
    let position = SeekFrom::Start(u64::try_from(start).unwrap());
    reader.seek(position).unwrap();
    let mut read = vec![0; byte_count];
    reader.read_exact(&mut read).unwrap();
    read
}

/// A file that counts what is read of it.
struct CountedFile<'file> {
    file: Cursor<&'file [u8]>,
    read_bytes: usize,
}

impl Read for CountedFile<'_> {
    fn read(&mut self, destination: &mut [u8]) -> io::Result<usize> {
        let read_bytes = self.file.read(destination)?;
        self.read_bytes += read_bytes;
        Ok(read_bytes)
    }
}

impl Seek for CountedFile<'_> {
    fn seek(&mut self, target: SeekFrom) -> io::Result<u64> {
        self.file.seek(target)
    }
}

#[test]
fn passing_any_part_of_the_content_comes_back() {
    let content = content();
    for level in [-5, 1, 3, 19] {
        let mut writer = writer_into(Vec::new(), level);
        writer.write_all(&content).unwrap();
        let file = writer.finish().unwrap();
        let mut reader = reader(&file);
        assert_eq!(reader.table().frame_count(), FRAME_COUNT);
        // In a frame, over the end of one, over three, and the last byte.
        for (start, byte_count) in [(25_000, 100), (9_990, 20), (15_000, 25_000), (94_999, 1)] {
            let part = read_at(&mut reader, start, byte_count);
            assert!(
                part == content[start..start + byte_count],
                "level {level}, {start}"
            );
        }
        let mut whole = Vec::new();
        reader.rewind().unwrap();
        reader.read_to_end(&mut whole).unwrap();
        assert!(whole == content, "level {level}");
    }
}

#[test]
fn passing_only_the_frame_that_holds_what_is_asked_is_read() {
    let content = content();
    let file = seekable(&content);
    let source = CountedFile {
        file: Cursor::new(&file),
        read_bytes: 0,
    };
    let mut reader = Reader::new(source).unwrap();
    let frame = reader.table().frame(4).unwrap();
    // The footer is read first, for the length of the table; then the table and its checksum.
    let table = SeekTable::of_file(&file).unwrap().to_checked_bytes();
    let table_bytes = FOOTER_BYTES + table.len();
    for start in [40_000, 45_000, 49_900] {
        assert!(read_at(&mut reader, start, 100) == content[start..start + 100]);
    }
    let frame_bytes = usize::try_from(frame.compressed_bytes).unwrap();
    assert_eq!(reader.into_inner().read_bytes, table_bytes + frame_bytes);
}

/// `file` with its last frame, the table, changed by `change`.
fn with_table(file: &[u8], change: impl Fn(&mut Vec<u8>)) -> Vec<u8> {
    let table = SeekTable::of_file(file).unwrap().to_bytes();
    let (frames, _) = file.split_at(file.len() - table.len());
    let mut changed = table;
    change(&mut changed);
    [frames, &changed].concat()
}

#[test]
fn breaking_a_table_that_does_not_fit_its_file_is_refused_with_the_reason() {
    let file = without_the_checksum_of_its_table(&seekable(&content()));
    let table_bytes = 8 + 8 * FRAME_COUNT + FOOTER_BYTES;
    let frames_bytes = file.len() - table_bytes;
    let to_u64 = |bytes: usize| u64::try_from(bytes).unwrap();
    let frame = compress(b"one frame, and no table", &EncoderOptions::default());
    let cases = [
        (Vec::new(), SeekTableError::NoTable),
        (frame, SeekTableError::NoTable),
        (file[..file.len() - 1].to_vec(), SeekTableError::NoTable),
        (
            with_table(&file, |table| table[table_bytes - 5] = 0b0000_0100),
            SeekTableError::ReservedBits { descriptor: 4 },
        ),
        (
            with_table(&file, |table| table[table_bytes - 6] = 0x10),
            SeekTableError::TooManyFrames {
                frame_count: 0x1000_000a,
            },
        ),
        (
            file[frames_bytes + 1..].to_vec(),
            SeekTableError::TableLargerThanFile {
                table_bytes: to_u64(table_bytes),
                file_bytes: to_u64(table_bytes - 1),
            },
        ),
        (
            with_table(&file, |table| table[0] = 0x50),
            SeekTableError::WrongHeader {
                magic_number: 0x184D_2A50,
                frame_size: 89,
            },
        ),
        (
            with_table(&file, |table| table[4] = 88),
            SeekTableError::WrongHeader {
                magic_number: 0x184D_2A5E,
                frame_size: 88,
            },
        ),
        (
            [b"?".as_slice(), &file].concat(),
            SeekTableError::FramesDoNotFillTheFile {
                frames_bytes: to_u64(frames_bytes),
                bytes_before_table: to_u64(frames_bytes + 1),
            },
        ),
    ];
    for (refused_file, reason) in cases {
        assert_eq!(SeekTable::of_file(&refused_file), Err(reason));
        let Err(error) = Reader::new(Cursor::new(&refused_file)) else {
            panic!("accepted: {reason}");
        };
        assert_eq!(error.kind(), ErrorKind::InvalidData, "{reason}");
        assert_eq!(table_refusal_of(&error), Some(&reason));
    }
}

#[test]
fn breaking_a_frame_that_is_not_what_the_table_says_is_refused_and_the_others_open() {
    let content = content();
    let file = without_the_checksum_of_its_table(&seekable(&content));
    // The length of the content of frame 2, one byte less; frame 3 is then said to start one byte sooner.
    let shorter = with_table(&file, |table| {
        table[8 + 2 * 8 + 4..][..4].copy_from_slice(&(FRAME_BYTES - 1).to_le_bytes());
    });
    let mut reader = reader(&shorter);
    let error = reader.frame_content(2).unwrap_err();
    let reason = SeekTableError::WrongContentSize {
        index: 2,
        stored_bytes: FRAME_BYTES - 1,
        found_bytes: 10_000,
    };
    assert_eq!(table_refusal_of(&error), Some(&reason));
    assert!(reader.frame_content(3).unwrap() == &content[30_000..40_000]);
}

/// One bit of the table moves all that comes after it: the line asked for would be another line, without a word.
#[test]
fn breaking_every_bit_of_the_table_is_seen() {
    let content = content();
    let file = seekable(&content);
    let end_bytes = SeekTable::of_file(&file).unwrap().to_checked_bytes().len();
    let end_start = file.len() - end_bytes;
    let mut given_as_it_was = 0;
    for bit in 0..end_bytes * 8 {
        let mut damaged = file.clone();
        damaged[end_start + bit / 8] ^= 1 << (bit % 8);
        let Ok(mut reader) = Reader::new(Cursor::new(&damaged)) else {
            continue;
        };
        // The mark of the checksum is damaged, and not the table: nobody can tell, and nothing false is given.
        given_as_it_was += 1;
        assert!(bit < 12 * 8, "bit {bit}");
        assert!(read_at(&mut reader, 70_000, 50) == content[70_000..70_050]);
    }
    assert!(given_as_it_was <= 12 * 8);
    let mut damaged = file.clone();
    damaged[file.len() - 20] ^= 1;
    let error = Reader::new(Cursor::new(&damaged)).err().unwrap();
    let reason = table_refusal_of(&error).unwrap();
    assert!(
        matches!(reason, SeekTableError::WrongTableChecksum { .. }),
        "{reason}"
    );
    assert_eq!(SeekTable::of_file(&damaged), Err(*reason));
}

/// The magic number or the length of the frame that holds the checksum is damaged: whoever opens the whole file stops there, and so does
/// the reader. Its mark alone may change: the frame is then as good as one of another program.
#[test]
fn breaking_a_damaged_start_of_the_check_frame_is_named() {
    let content = content();
    let file = seekable(&content);
    let table_bytes = SeekTable::of_file(&file).unwrap().to_bytes().len() + 8;
    let check_start = file.len() - table_bytes - 20;
    assert_eq!(file[check_start + 8..check_start + 12], *b"seek");
    let refusal = SeekTable::of_file(&with_byte_changed(&file, check_start + 4, 4));
    assert_eq!(refusal, Err(SeekTableError::DamagedCheckFrame));
    let in_one_call = |place: usize| {
        let damaged = with_byte_changed(&file, place, 1);
        decompress(&damaged, &DecoderLimits::for_output(1 << 24), None).unwrap_err()
    };
    let (magic_number, length) = (check_start + 1, check_start + 5);
    // One more in the second byte of the number is 256 more: that of no frame (RFC 8878, 3.1).
    let start_of_the_frame = file[check_start..check_start + 4].try_into().unwrap();
    assert_eq!(
        in_one_call(magic_number),
        DecodeError::UnknownMagicNumber {
            magic_number: u32::from_le_bytes(start_of_the_frame) + 256
        }
    );
    // One more in the second byte of the length asks for 256 bytes more than the file has after the frame and
    // the table (RFC 8878, 3.1.2): the check frame is 20 bytes, 4 of them its magic number.
    let left_bytes = file.len() - check_start - 4;
    assert!(left_bytes < 16 + 256);
    assert_eq!(
        in_one_call(length),
        DecodeError::Truncated {
            section: Section::SkippableFrame,
            needed_bytes: 16 + 256,
            available_bytes: left_bytes,
        }
    );
    for place in [magic_number, length] {
        let damaged = with_byte_changed(&file, place, 1);
        assert_eq!(
            SeekTable::of_file(&damaged),
            Err(SeekTableError::DamagedCheckFrame)
        );
    }
    let without_its_mark = with_byte_changed(&file, check_start + 8, 1);
    assert!(SeekTable::of_file(&without_its_mark).is_ok());
    let limits = DecoderLimits::for_output(1 << 24);
    assert!(decompress(&without_its_mark, &limits, None).unwrap() == content);
}

fn with_byte_changed(file: &[u8], place: usize, change: u8) -> Vec<u8> {
    let mut damaged = file.to_vec();
    damaged[place] = damaged[place].wrapping_add(change);
    damaged
}

/// The files of others have no checksum of their table. Asked to, the reader compares it with what each frame says.
#[test]
fn breaking_a_damaged_table_of_another_program_is_seen_when_it_is_checked() {
    let content = content();
    for has_checksums in [false, true] {
        let file = seekable_by_the_c_library(&content, has_checksums);
        let mut sound = reader(&file);
        sound.seek(SeekFrom::Start(5)).unwrap();
        sound.check_table().unwrap();
        let mut next = [0; 5];
        sound.read_exact(&mut next).unwrap();
        assert_eq!(next, content[5..10]);

        // Frame 2 is said to hold nothing: the content would be shorter, without an error.
        let entry_bytes = if has_checksums { 12 } else { 8 };
        let damaged = with_table(&file, |table| {
            table[8 + 2 * entry_bytes + 4..][..4].fill(0);
        });
        let error = reader(&damaged).check_table().unwrap_err();
        let reason = SeekTableError::WrongContentSize {
            index: 2,
            stored_bytes: 0,
            found_bytes: 10_000,
        };
        assert_eq!(table_refusal_of(&error), Some(&reason));
    }
}

#[test]
fn breaking_a_damaged_frame_is_refused_and_the_one_before_is_read_again() {
    let content = content();
    let mut damaged = seekable(&content);
    let frame = SeekTable::of_file(&damaged).unwrap().frame(2).unwrap();
    // The first byte of the frame that follows its magic number.
    damaged[usize::try_from(frame.compressed_start).unwrap() + 4] |= 0b0000_1000;
    let mut reader = Reader::new(Cursor::new(&damaged)).unwrap();
    assert!(reader.frame_content(1).unwrap() == &content[10_000..20_000]);
    let error = reader.frame_content(2).unwrap_err();
    assert_eq!(refusal_of(&error), Some(&DecodeError::ReservedBitSet));
    assert!(reader.frame_content(1).unwrap() == &content[10_000..20_000]);
}

#[test]
fn breaking_what_is_asked_out_of_range_is_refused() {
    let file = seekable(&content());
    let mut reader = reader(&file);
    let error = reader.frame_content(FRAME_COUNT).unwrap_err();
    let reason = SeekTableError::NoSuchFrame {
        index: FRAME_COUNT,
        frame_count: FRAME_COUNT,
    };
    assert_eq!(table_refusal_of(&error), Some(&reason));

    reader.seek(SeekFrom::Start(10)).unwrap();
    let before_the_start = reader.seek(SeekFrom::Current(-11)).unwrap_err();
    assert_eq!(before_the_start.kind(), ErrorKind::InvalidInput);
    assert_eq!(reader.stream_position().unwrap(), 10, "the position moved");
}

#[test]
fn breaking_frames_too_small_or_too_large_are_refused_by_the_writer() {
    let parameters = CompressionParameters::new(CompressionLevel::DEFAULT);
    for content_bytes in [0, LARGEST_FRAME_CONTENT_BYTES + 1] {
        let refused = Writer::with_parameters(Vec::new(), &parameters, content_bytes);
        let reason = SeekTableError::FrameContentOutOfRange { content_bytes };
        assert_eq!(refused.err(), Some(reason));
    }
}

/// A frame is no larger than the limit, whatever the table says.
#[test]
fn breaking_a_frame_above_the_limit_is_refused() {
    let file = seekable(&content());
    let limits = DecoderLimits::for_output(9_999);
    let mut reader = Reader::with_limits(Cursor::new(&file), limits).unwrap();
    let error = reader.read(&mut [0]).unwrap_err();
    let reason = DecodeError::Limit(LimitExceeded::Output {
        requested_bytes: 10_000,
        limit_bytes: 9_999,
    });
    assert_eq!(refusal_of(&error), Some(&reason));
    // The last frame holds half of the others.
    assert_eq!(reader.frame_content(FRAME_COUNT - 1).unwrap().len(), 5_000);
}

/// Whoever does not know the table skips it.
#[test]
fn neutral_the_file_is_an_ordinary_one_for_whoever_reads_it_whole() {
    let content = content();
    let file = seekable(&content);
    let limits = DecoderLimits::for_output(1 << 20);
    assert!(decompress(&file, &limits, None).unwrap() == content);
    assert!(zstd::stream::decode_all(file.as_slice()).unwrap() == content);
}

#[test]
fn neutral_the_sizes_of_the_writes_and_an_end_with_nothing_to_end_change_nothing() {
    let content = content();
    let expected = seekable(&content);
    for piece_bytes in [1, 777, 10_000, 30_001] {
        let mut writer = writer_into(Vec::new(), 3);
        for piece in content.chunks(piece_bytes) {
            writer.write_all(piece).unwrap();
        }
        writer.end_frame().unwrap();
        writer.end_frame().unwrap();
        writer.flush().unwrap();
        let file = writer.finish().unwrap();
        assert!(file == expected, "pieces of {piece_bytes}");
    }
}

/// Each frame is what the compressor of one thread makes of its content, in its place, whether a thread has it to itself or
/// several share it.
#[test]
fn neutral_the_threads_change_no_byte_of_the_file() {
    let content: Vec<u8> = content().into_iter().cycle().take(7_300_000).collect();
    for (level, frame_bytes) in [(1, 100_000), (3, 1 << 20), (1, 3 << 20), (1, 6 << 20)] {
        let alone = parameters_with(level, 1);
        let mut expected = Vec::new();
        let mut table = SeekTable::new();
        for part in content.chunks(usize::try_from(frame_bytes).unwrap()) {
            let frame = compress_with_parameters(part, &alone);
            let sizes = [frame.len(), part.len()].map(|bytes| u32::try_from(bytes).unwrap());
            table.add_frame(sizes[0], sizes[1]).unwrap();
            expected.extend(frame);
        }
        expected.extend(table.to_checked_bytes());
        for threads in [1, 2, 3, 8, 40] {
            let parameters = parameters_with(level, threads);
            let mut writer = Writer::with_parameters(Vec::new(), &parameters, frame_bytes).unwrap();
            for piece in content.chunks(77_777) {
                writer.write_all(piece).unwrap();
            }
            let file = writer.finish().unwrap();
            assert!(
                file == expected,
                "level {level}, {frame_bytes}, {threads} threads"
            );

            // The caller ends the frames, far shorter than what is allowed.
            let largest = LARGEST_FRAME_CONTENT_BYTES;
            let mut ended_by_us =
                Writer::with_parameters(Vec::new(), &parameters, largest).unwrap();
            for part in content.chunks(usize::try_from(frame_bytes).unwrap()) {
                ended_by_us.write_all(part).unwrap();
                ended_by_us.end_frame().unwrap();
            }
            assert!(ended_by_us.finish().unwrap() == expected);
        }
    }
}

/// Between two files that go into one, nothing waits. After `flush`, everything is in the destination.
#[test]
fn neutral_the_place_of_what_comes_next_counts_what_threads_are_at() {
    let content = content();
    let parameters = parameters_with(3, 4);
    let mut writer = Writer::with_parameters(Vec::new(), &parameters, FRAME_BYTES).unwrap();
    let mut written_bytes = 0;
    for part in content.chunks(3_333) {
        writer.write_all(part).unwrap();
        writer.end_frame().unwrap();
        written_bytes += u64::try_from(part.len()).unwrap();
        assert_eq!(writer.position(), written_bytes);
    }
    writer.flush().unwrap();
    let limits = DecoderLimits::for_output(1 << 20);
    assert!(decompress(writer.get_ref(), &limits, None).unwrap() == content);
    let file = writer.finish().unwrap();
    assert_eq!(
        reader(&file).table().frame_count(),
        content.len().div_ceil(3_333)
    );
}

#[test]
fn inverse_the_c_library_opens_any_part_of_our_files() {
    let content = content();
    let file = seekable(&content);
    let mut theirs = Seekable::create();
    theirs.init_buff(&file).unwrap();
    // Ten of content, and the one that holds the checksum of the table.
    assert_eq!(theirs.num_frames(), 11);
    for (start, byte_count) in [
        (25_000_u32, 100),
        (9_990, 20),
        (15_000, 25_000),
        (0, 95_000),
    ] {
        let mut part = vec![0; byte_count];
        let read_bytes = theirs.decompress(part.as_mut_slice(), u64::from(start));
        assert_eq!(read_bytes.ok(), Some(byte_count));
        let start = usize::try_from(start).unwrap();
        assert!(part == content[start..start + byte_count], "{start}");
    }
}

/// A program that writes the frames by itself ends its file as `Writer` does.
#[test]
fn derived_the_end_of_a_file_is_the_same_whoever_writes_it() {
    let file = seekable(&content());
    let table = SeekTable::of_file(&file).unwrap();
    assert!(file.ends_with(&table.to_checked_bytes()));
    assert_eq!(table.frame_count(), FRAME_COUNT);

    // With a checksum for each frame, the one more has that of no content.
    let other = seekable_by_the_c_library(&content(), true);
    let its_table = SeekTable::of_file(&other).unwrap();
    let frames = &other[..other.len() - its_table.to_bytes().len()];
    let checked = [frames, &its_table.to_checked_bytes()].concat();
    assert_eq!(SeekTable::of_file(&checked), Ok(its_table));
    let mut whole = Vec::new();
    reader(&checked).read_to_end(&mut whole).unwrap();
    assert!(whole == content());
}

/// A seekable file of the C library.
fn seekable_by_the_c_library(content: &[u8], has_checksums: bool) -> Vec<u8> {
    let mut stream = SeekableCStream::create();
    stream.init(3, has_checksums, FRAME_BYTES).unwrap();
    let mut file = Vec::with_capacity(content.len() * 2);
    let mut output = OutBuffer::around_pos(&mut file, 0);
    let mut input = InBuffer::around(content);
    while input.pos() < content.len() {
        stream.compress_stream(&mut output, &mut input).unwrap();
    }
    while stream.end_stream(&mut output).unwrap() > 0 {}
    file
}

#[test]
fn inverse_we_open_any_part_of_the_files_of_the_c_library() {
    let content = content();
    for has_checksums in [false, true] {
        let file = seekable_by_the_c_library(&content, has_checksums);
        let mut reader = reader(&file);
        let frame = reader.table().frame(1).unwrap();
        assert_eq!(frame.checksum.is_some(), has_checksums);
        assert!(read_at(&mut reader, 9_990, 50_000) == content[9_990..59_990]);

        let table = reader.table().to_bytes();
        assert!(file.ends_with(&table), "the table written is the one read");
    }
}

#[test]
fn inverse_a_checksum_of_the_table_that_is_wrong_refuses_its_frame() {
    let file = seekable_by_the_c_library(&content(), true);
    let stored = SeekTable::of_file(&file)
        .unwrap()
        .frame(1)
        .unwrap()
        .checksum;
    let checksum_start = 8 + 12 + 8;
    let changed = with_table(&file, |table| table[checksum_start] ^= 1);
    let error = reader(&changed).frame_content(1).unwrap_err();
    let reason = SeekTableError::WrongChecksum {
        index: 1,
        stored: stored.unwrap() ^ 1,
        computed: stored.unwrap(),
    };
    assert_eq!(table_refusal_of(&error), Some(&reason));
}

/// Two files put one after the other in one: each is read without the other.
#[test]
fn derived_what_starts_a_frame_opens_without_what_came_before() {
    let first = b"the first file".as_slice();
    let second = content();
    let mut writer = writer_into(Vec::new(), 3);
    writer.write_all(first).unwrap();
    writer.end_frame().unwrap();
    assert_eq!(writer.position(), 14);
    writer.write_all(&second[..5_000]).unwrap();
    assert_eq!(writer.position(), 5_014);
    let file = writer.finish().unwrap();

    let mut reader = reader(&file);
    assert_eq!(reader.table().frame_at(13), Some(0));
    assert_eq!(reader.table().frame_at(14), Some(1));
    assert_eq!(reader.table().frame_at(5_014), None);
    assert!(reader.frame_content(1).unwrap() == &second[..5_000]);
    // Past the end there is nothing, and that is no error.
    reader.seek(SeekFrom::End(1)).unwrap();
    assert_eq!(reader.read(&mut [0; 4]).unwrap(), 0);
}

/// A destination that takes a few bytes at a time and fails one time out of two.
struct Unreliable {
    file: Vec<u8>,
    choices: SeededBytes,
}

impl Write for Unreliable {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if self.choices.below(2) == 0 {
            return Err(ErrorKind::WouldBlock.into());
        }
        let taken_bytes = bytes.len().min(1 + self.choices.below_usize(700));
        self.file.extend_from_slice(&bytes[..taken_bytes]);
        Ok(taken_bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn derived_a_write_that_failed_goes_on_where_it_stopped() {
    let unreliable = || Unreliable {
        file: Vec::new(),
        choices: SeededBytes::new(7),
    };
    goes_on_where_it_stopped(writer_into(unreliable(), 3));
    let parameters = parameters_with(3, 4);
    goes_on_where_it_stopped(
        Writer::with_parameters(unreliable(), &parameters, FRAME_BYTES).unwrap(),
    );
}

fn goes_on_where_it_stopped(mut writer: Writer<Unreliable>) {
    let content = content();
    let mut rest = content.as_slice();
    while !rest.is_empty() {
        match writer.write(rest) {
            Ok(taken_bytes) => rest = &rest[taken_bytes..],
            Err(error) => assert_eq!(error.kind(), ErrorKind::WouldBlock),
        }
    }
    while let Err(error) = writer.flush() {
        assert_eq!(error.kind(), ErrorKind::WouldBlock);
    }
    let expected = seekable(&content);
    let written = &writer.get_ref().file;
    assert!(expected.starts_with(written));
    let table = SeekTable::of_file(&expected).unwrap().to_checked_bytes();
    assert_eq!(written.len(), expected.len() - table.len());
}
