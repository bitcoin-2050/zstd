# Changelog

Versions follow [semantic versioning](https://semver.org).

## 1.0.0

First version. Compresses and opens data in the zstd format, in plain Rust, without a C library.

### In one call

- Compress bytes in memory with `compress`, or into a buffer of yours with `compress_to_buffer`.
- Decompress them with `decompress` or `decompress_to_buffer`, under limits that you set.
- Choose between fast and small with `CompressionLevel`: from -131072 to 22, where 0 is level 3, with `FASTEST` and `DEFAULT` at hand.
- Keep the memory from one call to the next with `Compressor` and `Decoder`, for many messages.
- End a frame with a checksum, there by default, or leave it out with `ChecksumOption::Omitted`.
- Open the first frame alone, and know where it ends: `decompress_first_frame_into`, `decompress_first_frame_to_buffer`.
- Know the largest size a result may have, before you compress: `frame_info::compress_bound`.

### Streams

- Compress as you write with `stream::write::Encoder`, or as you read with `stream::read::Encoder`: memory follows the level, not the file.
- Open as you read with `stream::read::Decoder`, line by line if you like, or as you write with `stream::write::Decoder`.
- Compress or open a whole source in one line: `encode_all`, `decode_all`, `copy_encode`, `copy_decode`.
- Open a file of several frames, one after the other, as a single content.
- Send out what was written so far with `flush`, and end the frame with `finish`: without it, the end of the file is missing.
- Give an encoder to code that drops it, and learn how the frame ended: `on_finish`, which makes an `AutoFinishEncoder`.
- Try the end again when the disk is full or the connection never blocks: `try_finish` gives the encoder or the decoder back.
- Announce the size of a content before you write it, and be told if it is not kept: `set_pledged_source_size`, `PledgeError`.
- Stop where the first frame ends, to read what follows it: `single_frame`, with `has_ended` or `compressed_bytes`.
- Change a setting between two frames with `set_parameter`, and follow the memory held with `buffer_capacity_bytes`.
- Bring your own buffers, in an asynchronous program for example: `stream::raw`, and `stream::slices` without `std::io`.

### Threads, settings and patches

- Compress one file with several threads, `CompressionParameter::Threads`: the result does not depend on how many you set.
- Find what repeats far apart, as `zstd --long` does: `CompressionParameter::LongDistance`.
- Set the window, the tables, the search and the `CompressionStrategy` one by one, over those of the level: `CompressionParameters`.
- Compress with these settings: `compress_with_parameters`, or `with_parameters` on a `Compressor` and on the streams.
- Write the size of the content in the frame, or leave it out: `ContentSizeOption`.
- Start from settings chosen for the blocks of Bitcoin: `CompressionParameters::for_bitcoin_blocks`.
- Learn which value is out of range as soon as you set it: `ParameterError`.
- Send only what changed since an older version with `compress_against`, and open it with `decompress_against` or the `zstd` program.

### Dictionaries

- Compress small messages that look alike with an `EncoderDictionary`: `compress_with_dictionary`, `compress_with_dictionary_into`.
- Open them with the same `Dictionary`, trained or any bytes (`raw_content`); the streams take one too, `with_dictionary`.
- Train a dictionary on samples of your messages: `train_dictionary`, `TrainingSamples`, `TrainingMethod`.
- Choose its size, its number, its level, its `TableCoverage` and the threads that look for it, with `TrainingOptions`.
- Change the dictionary without stopping: `DictionarySet` and `decompress_with_set` take the one that each message names.
- Leave the number of the dictionary out of each message: `naming_in_frames` with `DictionaryIdOption::Omitted`.

### Files that open in the middle

- Write a file cut into frames, with a table at its end, with `seekable::Writer`: the `zstd` program opens it whole.
- Choose how much a frame holds, and compress several at once, with `Writer::with_parameters`.
- Seek in it and read a part, without opening the rest, with `seekable::Reader`.
- Put several files in one with `end_frame`, and read one frame by its number with `frame_content`.
- Compare the table of a file from another program with its frames: `check_table`.
- Make or read the table alone, when you write the frames yourself: `SeekTable`.

### What a frame says

- Read the header of a frame with `frame_head`, and the bytes it takes with `frame_compressed_size`, without opening it.
- Know what a frame opens to before you open it, as it announces it: `frame_content_size`, or `decompressed_size` for all of them.
- Carry data of your own between frames, which any reader skips: `write_skippable_frame`, `read_skippable_frame`, `is_skippable_frame`.

### Files from strangers

- Bound the output and the window of what you open with `DecoderLimits`: a small file that opens to gigabytes is refused.
- Give such limits to a stream: `Decoder::with_limits`, or `DecompressionParameters` with `WindowLogMax` and `MaxOutputBytes`.
- Without limits of yours, a stream refuses a window above 128 MB, and does not bound what it gives.
- Learn why a file is refused from `DecodeError`: damaged bytes give an error, and not a panic.
- Find the reason in the `io::Error` of a stream: `refusal_of`, `pledge_refusal_of`, `thread_panic_of`, `table_refusal_of`.
- Match on the part that is wrong with the module `error`: `LiteralsError`, `SequencesError`, `HuffmanError`, `FseError` and more.
- A damaged file that was written without a checksum may open without an error, and give something else.

### Where it runs

- Take one half of the crate, `compress` or `decompress`: both features are on by default, with `std`.
- Build without the standard library, on `alloc` alone, by leaving the feature `std` out: every level, dictionaries and `stream::slices`.
- Build for WebAssembly or for another machine without a C compiler: it depends on no other crate.
- Come from the crate `zstd` with few changes: the functions, readers and writers of `stream` have the same names.
- Read the files of the `zstd` program, and write files that it reads.
- Get the same frame from the same input on every machine; it is not, byte for byte, the frame that the C library writes.
- The formats from before zstd 0.8 are not read.
- Rust 1.89 or later, on Linux, macOS and Windows.
- One line is `unsafe`: on x86-64, it asks for the functions made for AVX2 and BMI2, if the processor has them.
