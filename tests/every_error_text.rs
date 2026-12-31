// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! What each error of the crate says, with its values: whoever reads it in a log knows which part of a file, of a
//! dictionary or of a setting is refused.

use std::error::Error;

use bitcoin2050_zstd::dictionary::{
    DictionaryError, DictionaryFormatError, DictionarySetError, TrainingError, TrainingParameter,
};
use bitcoin2050_zstd::error::{
    BitstreamError, DecodeError, ExecutionError, FseAlphabet, FseError, HuffmanError,
    LimitExceeded, LiteralsError, Section, SequencesError,
};
use bitcoin2050_zstd::frame_info::{
    FrameInfoError, SkippableFrameError, SkippableVariantOutOfRange,
};
use bitcoin2050_zstd::parameters::ParameterError;
use bitcoin2050_zstd::seekable::SeekTableError;
use bitcoin2050_zstd::stream::{PledgeError, ThreadPanicked};
use bitcoin2050_zstd::{BufferTooSmall, DecoderLimits, LevelOutOfRange, decompress};

const EMPTY: BitstreamError = BitstreamError::Empty;

fn assert_texts(cases: &[(&dyn Error, &str)]) {
    for (error, expected_text) in cases {
        assert_eq!(error.to_string(), *expected_text);
    }
}

/// A file of another program, given by mistake: its name says more than a number.
#[test]
fn breaking_a_file_of_another_format_is_named() {
    let starts: [(&[u8; 4], &str); 6] = [
        (b"\x1f\x8b\x08\x00", "0x00088b1f, that of gzip"),
        (b"BZh9", "0x39685a42, that of bzip2"),
        (b"\xfd7zX", "0x587a37fd, that of xz"),
        (b"\x04\x22\x4d\x18", "0x184d2204, that of lz4"),
        (b"PK\x03\x04", "0x04034b50, that of zip"),
        (b"BZip", "0x70695a42"),
    ];
    for (start, number) in starts {
        let refusal = decompress(start, &DecoderLimits::for_output(1), None).unwrap_err();
        let expected = format!("this is no zstd frame: unknown magic number {number}");
        assert_eq!(refusal.to_string(), expected);
    }
}

#[test]
fn derived_a_frame_refused_at_its_header_says_why() {
    assert_texts(&[
        (&DecodeError::NoFrame, "input holds no frame"),
        (
            &DecodeError::Truncated {
                section: Section::FrameHeader,
                needed_bytes: 9,
                available_bytes: 8,
            },
            "the input is cut: FrameHeader needs 9 bytes, 8 left",
        ),
        (
            &DecodeError::UnknownMagicNumber { magic_number: 0xab },
            "this is no zstd frame: unknown magic number 0x000000ab",
        ),
        (
            &DecodeError::ReservedBitSet,
            "frame header reserved bit set",
        ),
        (
            &DecodeError::ReservedContentSize { content_size: 9 },
            "reserved frame content size 9",
        ),
        (
            &DecodeError::DictionaryRequired { dictionary_id: 9 },
            "frame needs dictionary 9",
        ),
        (
            &DecodeError::DictionaryMismatch {
                frame_dictionary_id: 9,
                given_dictionary_id: 8,
            },
            "frame needs dictionary 9, given 8",
        ),
        (
            &DecodeError::Limit(LimitExceeded::Window {
                window_size_bytes: 9,
                limit_bytes: 8,
            }),
            "frame window of 9 bytes is above the limit of 8 bytes",
        ),
        (
            &LimitExceeded::Output {
                requested_bytes: 9,
                limit_bytes: 8,
            },
            "output of 9 bytes would be above the limit of 8 bytes",
        ),
    ]);
}

#[test]
fn derived_a_frame_refused_at_a_block_or_at_its_end_says_why() {
    assert_texts(&[
        (&DecodeError::ReservedBlockType, "reserved block type"),
        (
            &DecodeError::BlockTooLarge {
                block_size_bytes: 9,
                block_maximum_bytes: 8,
            },
            "block of 9 bytes above the maximum of 8",
        ),
        (
            &DecodeError::EmptyCompressedBlock,
            "compressed block with no content",
        ),
        (
            &DecodeError::ContentSizeMismatch {
                announced_bytes: 9,
                regenerated_bytes: 8,
            },
            "frame announced 9 bytes and regenerated 8",
        ),
        (
            &DecodeError::ChecksumMismatch {
                stored: 1,
                computed: 0xff,
            },
            "content checksum 0x00000001 stored, 0x000000ff computed",
        ),
        (
            &DecodeError::Literals(LiteralsError::BadJumpTable),
            "jump table leaves no fourth stream",
        ),
        (
            &DecodeError::Sequences(SequencesError::ReservedModeBits),
            "reserved mode bits set",
        ),
        (
            &DecodeError::StreamRoomExceeded { planned_bytes: 9 },
            "a block wrote past the 9 bytes the stream planned for it (a defect of this library)",
        ),
        (
            &DecodeError::DestinationTooSmall {
                capacity_bytes: 8,
                needed_bytes: 9,
            },
            "output of 9 bytes does not fit the buffer of 8 bytes",
        ),
    ]);
}

#[test]
fn derived_literals_and_their_codes_refused_say_why() {
    assert_texts(&[
        (
            &LiteralsError::Truncated {
                needed_bytes: 9,
                available_bytes: 8,
            },
            "literals section needs 9 bytes, block holds 8",
        ),
        (
            &LiteralsError::TooManyLiterals {
                literal_count: 9,
                block_maximum_bytes: 8,
            },
            "9 literals above the block maximum of 8",
        ),
        (
            &LiteralsError::TooFewLiteralsForFourStreams { literal_count: 5 },
            "four streams for only 5 literals",
        ),
        (
            &LiteralsError::MissingPreviousTree,
            "treeless literals without a previous Huffman tree",
        ),
        (
            &LiteralsError::TreeLongerThanSection,
            "Huffman tree longer than the compressed literals",
        ),
        (
            &BitstreamError::MissingEndMark,
            "bitstream's last byte is zero: no end mark",
        ),
        (
            &BitstreamError::ForwardOverrun {
                needed_bits: 9,
                available_bits: 8,
            },
            "table description needs 9 bits but its input holds 8",
        ),
    ]);
}

#[test]
fn derived_a_huffman_tree_refused_says_why() {
    assert_texts(&[
        (
            &HuffmanError::TruncatedDescription {
                needed_bytes: 9,
                available_bytes: 8,
            },
            "Huffman tree description needs 9 bytes, 8 available",
        ),
        (
            &HuffmanError::WeightsStream(EMPTY),
            "Huffman weights stream: empty bitstream",
        ),
        (
            &HuffmanError::TruncatedInitialStates,
            "Huffman weights: initial states truncated",
        ),
        (
            &HuffmanError::TooManyWeights,
            "more than 255 Huffman weights",
        ),
        (
            &HuffmanError::WeightTooLarge {
                symbol: 65,
                weight: 12,
            },
            "Huffman weight 12 of symbol 65 too large",
        ),
        (
            &HuffmanError::AllWeightsZero,
            "all Huffman weights are zero",
        ),
        (
            &HuffmanError::CodeTooLong {
                code_bits: 12,
                largest: 11,
            },
            "Huffman codes of 12 bits, above 11",
        ),
        (
            &HuffmanError::IncompleteTree,
            "Huffman weights do not complete to a power of two",
        ),
        (&HuffmanError::MissingWeightOne, "no Huffman weight of 1"),
        (
            &HuffmanError::Stream(EMPTY),
            "Huffman stream: empty bitstream",
        ),
        (
            &HuffmanError::StreamNotExactlyConsumed,
            "Huffman stream not consumed exactly",
        ),
    ]);
}

#[test]
fn derived_sequences_refused_say_why() {
    let alphabet = FseAlphabet::Offsets;
    assert_texts(&[
        (&SequencesError::Truncated, "sequences section truncated"),
        (
            &SequencesError::BytesAfterZeroSequences,
            "bytes after a sequence count of zero",
        ),
        (
            &SequencesError::TooManySequences {
                sequence_count: 9,
                largest: 8,
            },
            "9 sequences, a block holds at most 8",
        ),
        (
            &SequencesError::RleSymbolOutOfRange {
                alphabet,
                symbol: 40,
            },
            "RLE symbol 40 out of the Offsets alphabet",
        ),
        (
            &SequencesError::MissingRepeatTable { alphabet },
            "repeat mode without a previous Offsets table",
        ),
        (
            &SequencesError::Bitstream(EMPTY),
            "sequences bitstream: empty bitstream",
        ),
        (
            &SequencesError::BitstreamNotExactlyConsumed,
            "sequences bitstream not consumed exactly",
        ),
        (
            &SequencesError::CodeOutOfRange,
            "sequence code out of range",
        ),
        (
            &SequencesError::ZeroOffset,
            "repeat offset resolves to zero",
        ),
    ]);
}

#[test]
fn derived_sequences_that_do_not_execute_say_why() {
    assert_texts(&[
        (
            &ExecutionError::LiteralsOverrun {
                needed: 9,
                available: 8,
            },
            "sequences take 9 literals, 8 decoded",
        ),
        (
            &ExecutionError::BlockTooLarge {
                regenerated_bytes: 9,
                block_maximum_bytes: 8,
            },
            "block regenerates 9 bytes, above 8",
        ),
        (
            &ExecutionError::OffsetBeyondWindow {
                offset: 9,
                window_size_bytes: 8,
            },
            "offset 9 beyond the window of 8 bytes",
        ),
        (
            &ExecutionError::DictionaryDropped {
                offset: 9,
                decoded_bytes: 8,
                window_size_bytes: 7,
            },
            "offset 9 into the dictionary after 8 bytes, past the window of 7",
        ),
        (&ExecutionError::ZeroOffset, "offset 0"),
    ]);
}

#[test]
fn derived_a_table_or_a_dictionary_refused_says_why() {
    let (offset, content_bytes) = (9, 8);
    let error = FseError::Bitstream(EMPTY);
    assert_texts(&[
        (
            &FseError::AccuracyLogTooLarge {
                accuracy_log: 10,
                largest: 9,
            },
            "FSE accuracy log 10 above 9",
        ),
        (
            &FseError::SymbolOutOfRange {
                symbol: 40,
                largest: 31,
            },
            "FSE table gives a probability to symbol 40, above 31",
        ),
        (&error, "FSE table description: empty bitstream"),
        (&DictionaryError::ZeroId, "dictionary identifier is zero"),
        (
            &DictionaryError::Huffman(HuffmanError::MissingWeightOne),
            "dictionary: no Huffman weight of 1",
        ),
        (
            &DictionaryError::Table {
                alphabet: FseAlphabet::MatchLengths,
                error,
            },
            "dictionary MatchLengths table: FSE table description: empty bitstream",
        ),
        (
            &DictionaryError::TruncatedRepeatOffsets,
            "dictionary truncated before its repeat offsets",
        ),
        (
            &DictionaryError::BadRepeatOffset {
                offset,
                content_bytes,
            },
            "dictionary repeat offset 9 is zero or above its 8-byte content",
        ),
        (
            &DictionaryError::SizeOverflow {
                dictionary_bytes: 9,
            },
            "a dictionary of 9 bytes takes more memory than can be counted",
        ),
    ]);
}

#[test]
fn derived_a_dictionary_that_is_not_written_or_not_kept_says_why() {
    let (offset, content_bytes) = (9, 8);
    let alphabet = Some(FseAlphabet::Offsets);
    assert_texts(&[
        (
            &DictionaryFormatError::TooFewSymbols { alphabet },
            "dictionary Offsets table has fewer than two symbols",
        ),
        (
            &DictionaryFormatError::TooFewSymbols { alphabet: None },
            "dictionary literals table has fewer than two symbols",
        ),
        (
            &DictionaryFormatError::HuffmanDescriptionTooLong,
            "dictionary literals table has no short description",
        ),
        (
            &DictionaryFormatError::BadRepeatOffset {
                offset,
                content_bytes,
            },
            "dictionary repeat offset 9 is zero or past its 8-byte content",
        ),
        (
            &DictionarySetError::RawContent { index: 3 },
            "dictionary 3 is raw content: no frame can name it",
        ),
        (
            &DictionarySetError::DuplicateIdentifier { identifier: 9 },
            "two dictionaries have the identifier 9",
        ),
    ]);
}

#[test]
fn derived_a_training_refused_says_why() {
    let format_error = DictionaryFormatError::HuffmanDescriptionTooLong;
    assert_texts(&[
        (&TrainingError::NoSamples, "no training sample"),
        (
            &TrainingError::TrainingSetTooLarge {
                sample_bytes: 9,
                limit_bytes: 8,
            },
            "training samples hold 9 bytes, above the limit of 8",
        ),
        (
            &TrainingError::ParameterOutOfRange {
                parameter: TrainingParameter::DmerBytes,
                value: 5,
                smallest: 6,
                largest: 8,
            },
            "training parameter DmerBytes is 5, outside 6 to 8",
        ),
        (
            &TrainingError::NoDmer {
                dmer_bytes: 8,
                longest_sample_bytes: 7,
            },
            "the samples are too short to learn from: the longest has 7 bytes, and 8 are the least",
        ),
        (
            &TrainingError::DictionaryTooSmall {
                requested_bytes: 8,
                needed_bytes: 9,
            },
            "a dictionary of 8 bytes cannot hold its header and tables: 9 needed",
        ),
        (
            &TrainingError::ContentTooShort { content_bytes: 7 },
            "the selected content has 7 bytes, too short for a dictionary",
        ),
        (
            &TrainingError::Format(format_error),
            "dictionary format: dictionary literals table has no short description",
        ),
    ]);
}

#[test]
fn derived_what_is_asked_out_of_range_is_told_with_the_range() {
    assert_texts(&[
        (
            &LevelOutOfRange { level: 23 },
            "compression level 23 outside -131072 to 22",
        ),
        (
            &BufferTooSmall {
                capacity_bytes: 8,
                frame_bytes: 9,
            },
            "a frame of 9 bytes does not fit a buffer of 8 bytes",
        ),
        (
            &PledgeError::Exceeded {
                pledged_bytes: 8,
                given_bytes: 9,
            },
            "9 bytes given for a frame promised 8",
        ),
        (
            &PledgeError::NotReached {
                pledged_bytes: 9,
                given_bytes: 8,
            },
            "frame ended at 8 bytes, 9 promised",
        ),
        (
            &ThreadPanicked {
                job: 3,
                message: "no room".to_owned(),
            },
            "a compressing thread panicked at job 3: no room",
        ),
        (
            &SkippableVariantOutOfRange { variant: 16 },
            "skippable variant 16 above 15",
        ),
        (
            &SkippableFrameError::UserDataTooLarge { user_data_bytes: 9 },
            "9 bytes of user data, above the 4294967295 a skippable frame announces",
        ),
    ]);
}

#[test]
fn derived_a_parameter_out_of_range_is_named() {
    let (smallest, largest) = (1, 8);
    let window_log = ParameterError::WindowLogOutOfRange {
        window_log: 9,
        smallest,
        largest,
    };
    let hash_log = ParameterError::HashLogOutOfRange {
        hash_log: 9,
        smallest,
        largest,
    };
    let min_match = ParameterError::MinMatchOutOfRange {
        min_match: 9,
        smallest,
        largest,
    };
    let chain_log = ParameterError::ChainLogOutOfRange {
        chain_log: 9,
        smallest,
        largest,
    };
    let search_log = ParameterError::SearchLogOutOfRange {
        search_log: 9,
        smallest,
        largest,
    };
    let target_length = ParameterError::TargetLengthOutOfRange {
        target_length: 9,
        smallest,
        largest,
    };
    let strategy = ParameterError::StrategyOutOfRange {
        value: 9,
        smallest,
        largest,
    };
    assert_texts(&[
        (&window_log, "window log 9 outside 1 to 8"),
        (&hash_log, "hash log 9 outside 1 to 8"),
        (&min_match, "shortest match 9 outside 1 to 8"),
        (&chain_log, "chain log 9 outside 1 to 8"),
        (&search_log, "search log 9 outside 1 to 8"),
        (&target_length, "target length 9 outside 1 to 8"),
        (&strategy, "strategy 9 outside 1 to 8"),
    ]);
}

#[test]
fn derived_a_setting_that_cannot_change_and_a_frame_not_read_say_why() {
    assert_texts(&[
        (
            &ParameterError::TooManyThreads {
                threads: 300,
                largest: 200,
            },
            "300 threads, 200 at most",
        ),
        (
            &ParameterError::FrameInProgress,
            "a frame is in progress: its parameters are fixed",
        ),
        (
            &FrameInfoError::Frame(DecodeError::NoFrame),
            "input holds no frame",
        ),
        (
            &FrameInfoError::NotSkippable { magic_number: 0xab },
            "magic number 0x000000ab is not a skippable frame's",
        ),
        (
            &FrameInfoError::TotalOverflow { frames_counted: 3 },
            "the content sizes overflow 64 bits after 3 frames",
        ),
    ]);
}

#[test]
fn derived_a_seek_table_refused_says_why() {
    assert_texts(&[
        (
            &SeekTableError::NoTable,
            "the file does not end with a seek table",
        ),
        (
            &SeekTableError::ReservedBits { descriptor: 4 },
            "the seek table is of a later format: its descriptor is 0x04",
        ),
        (
            &SeekTableError::WrongTableChecksum {
                stored: 1,
                computed: 0x0123_4567_89ab_cdef,
            },
            "the seek table is damaged: it has the checksum 0x0123456789abcdef, and the file says 0x0000000000000001",
        ),
        (
            &SeekTableError::DamagedCheckFrame,
            "the frame before the seek table is damaged: it holds the checksum of the table",
        ),
        (
            &SeekTableError::TooManyFrames {
                frame_count: 134_217_729,
            },
            "134217729 frames in the seek table, above the limit of 134217728",
        ),
        (
            &SeekTableError::TableLargerThanFile {
                table_bytes: 25,
                file_bytes: 20,
            },
            "a seek table of 25 bytes in a file of 20 bytes",
        ),
        (
            &SeekTableError::WrongHeader {
                magic_number: 0xab,
                frame_size: 9,
            },
            "the seek table starts with 0x000000ab and a size of 9, which are not its own",
        ),
        (
            &SeekTableError::FramesDoNotFillTheFile {
                frames_bytes: 9,
                bytes_before_table: 8,
            },
            "the seek table counts 9 bytes of frames, and 8 bytes come before it",
        ),
    ]);
}

#[test]
fn derived_a_seekable_frame_refused_says_why() {
    assert_texts(&[
        (
            &SeekTableError::FrameContentOutOfRange { content_bytes: 0 },
            "frames of 0 bytes of content: from 1 to 1073741824 are accepted",
        ),
        (
            &SeekTableError::NoSuchFrame {
                index: 3,
                frame_count: 3,
            },
            "frame 3 of a file of 3 frames",
        ),
        (
            &SeekTableError::WrongContentSize {
                index: 1,
                stored_bytes: 9,
                found_bytes: 8,
            },
            "frame 1 holds 8 bytes, and the seek table says 9",
        ),
        (
            &SeekTableError::WrongChecksum {
                index: 1,
                stored: 0xab,
                computed: 0xcd,
            },
            "frame 1 has the checksum 0x000000cd, and the seek table says 0x000000ab",
        ),
    ]);
}
