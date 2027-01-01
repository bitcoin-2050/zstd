# bitcoin2050-zstd

[![tests](https://github.com/bitcoin-2050/zstd/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/bitcoin-2050/zstd/actions/workflows/tests.yml) [![crates.io](https://img.shields.io/crates/v/bitcoin2050-zstd)](https://crates.io/crates/bitcoin2050-zstd) [![docs.rs](https://img.shields.io/docsrs/bitcoin2050-zstd)](https://docs.rs/bitcoin2050-zstd) [![license](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/bitcoin-2050/zstd/blob/main/LICENSE)

![bitcoin2050-zstd packs a log of 928 KB into a file of 167 KB, and opens it again: in Rust alone, no C library and no dependency.](https://bitcoin2050.org/pictures/zstd/cover.svg)

zstd makes files smaller, and opens them again very fast. This crate is zstd written in Rust, with no C library and no dependency: it reads the files of the `zstd` program, and the program reads its files.

```sh
cargo add bitcoin2050-zstd
```

Paste this in `src/main.rs`, then `cargo run --release`:

```rust,no_run
use std::fs::{File, metadata};
use std::io::Write;

use bitcoin2050_zstd::CompressionLevel;
use bitcoin2050_zstd::stream::write::Encoder;

fn main() -> std::io::Result<()> {
    let mut log = Encoder::new(File::create("today.log.zst")?, CompressionLevel::DEFAULT);
    for request in 1..=100_000 {
        writeln!(log, "request {request}: 200 OK")?;
    }
    log.finish()?; // without it, the end of the file is missing
    println!("100,000 lines in {} bytes", metadata("today.log.zst")?.len());
    Ok(())
}
```

```text
100,000 lines in 54478 bytes
```

`zstd -dc today.log.zst` shows the lines again.

| You want to | Look at |
| --- | --- |
| compress what you have in memory | [some bytes](#compress-some-bytes) |
| write a log, line after line | [a file that grows](#write-a-file-that-grows) |
| compress a file larger than your memory | [a large file](#compress-a-file-larger-than-your-memory) |
| choose between fast and small | [the levels](#choose-between-fast-and-small) |
| send many short messages | [small messages](#compress-many-small-messages) |
| use all your cores | [several threads](#use-several-threads) |
| open what a stranger sent | [a limit](#open-a-file-sent-by-a-stranger) |
| read a part of a large file | [the middle of a file](#read-the-middle-of-a-file) |
| send only what changed since yesterday | [two versions of a file](#send-only-what-changed) |
| change from the crate `zstd` | [what has another name](#if-you-come-from-the-crate-zstd) |
| compare it with the other crates | [its speed](#speed) and [what each does](#beside-the-other-crates) |

**Want a whole program?** The [cookbook](https://bitcoin2050.org/cookbook/zstd/) has whole programs made with this crate, to run as they are and to take in your project: [recipes](#recipes).

Use it when a C compiler is in the way: to build for another machine, or for WebAssembly, where it takes 140 KB to open files and 610 KB to write them too when it is built for size (`opt-level = "s"`). Or because you open files sent by strangers: the compiler checks each access to memory in the code that reads them. One line is `unsafe`, and the compiler is told to refuse any other: on x86-64, it asks for the functions made for processors with AVX2 and BMI2, after making sure that yours has them. Those functions are safe code too.

At level 3, on one thread of a 64-bit ARM processor and on the twelve files of the Silesia corpus, it compresses 1.13× faster than `mzstd`, 1.11× faster than `zrip` and 1.08× faster than the C library, and opens them 1.11× to 1.2× faster than the three. On x86-64, it opens them 1.03× faster than the C library, and compresses them 1.17× slower. [All the measures](#speed).

## Compress some bytes

`encode_all` makes them smaller, `decode_all` gives them back:

```rust
use bitcoin2050_zstd::CompressionLevel;
use bitcoin2050_zstd::stream::{decode_all, encode_all};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let text = "the same words, again and again. ".repeat(1_000);

    let packed = encode_all(text.as_bytes(), CompressionLevel::DEFAULT)?;
    println!("{} bytes became {}", text.len(), packed.len());

    assert_eq!(decode_all(packed.as_slice())?, text.as_bytes());
    Ok(())
}
```

It prints:

```text
33000 bytes became 52
```

## Write a file that grows

To compress a log while your program writes it, write to an encoder in the place of the file. The encoder holds the last part of what you write, so there are three rules:

- **call `finish`** when you stop. Dropped without it, an encoder leaves a file cut before its end, without an error;
- `flush` sends to the file what was written so far: it can be read at once, and `zstd` says that the end is missing;
- after a crash, **start a new file**. What is written after a cut frame cannot be read.

What an encoder writes from its creation to `finish` is a frame: a whole compressed file by itself, that still opens when what follows it is cut. A file may hold several, one after the other, and the `zstd` program and this crate open them as one. So a server ends a frame from time to time, and starts another in the same file:

```rust
use std::io::{Read, Result, Write};

use bitcoin2050_zstd::CompressionLevel;
use bitcoin2050_zstd::stream::read::Decoder;
use bitcoin2050_zstd::stream::write::Encoder;

const LINES_PER_FRAME: u32 = 1_000;

struct Log<File: Write> {
    frame: Encoder<'static, File>, // 'static: it borrows no dictionary
    lines: u32,
}

impl<File: Write> Log<File> {
    fn new(file: File) -> Log<File> {
        Log { frame: Encoder::new(file, CompressionLevel::DEFAULT), lines: 0 }
    }

    /// Every full frame opens again after a crash of the program.
    fn write_line(mut self, line: &str) -> Result<Log<File>> {
        writeln!(self.frame, "{line}")?;
        self.lines += 1;
        if self.lines == LINES_PER_FRAME {
            return Ok(Log::new(self.frame.finish()?));
        }
        Ok(self)
    }

    fn close(self) -> Result<File> {
        self.frame.finish()
    }
}

fn main() -> Result<()> {
    let mut log = Log::new(Vec::new()); // a `File` in a real program
    for line in 0..2_500 {
        log = log.write_line(&format!("line {line}"))?;
    }
    let file = log.close()?;

    let mut text = String::new();
    Decoder::new(file.as_slice()).read_to_string(&mut text)?;
    assert_eq!(text.lines().count(), 2_500);
    Ok(())
}
```

To search a compressed log, read it line by line, a little at a time, with `Decoder::new(file).lines()`.

When you give the encoder to a library that drops it itself, as `tar` or `serde_json` do, `on_finish` ends the frame for you and tells you how it went. When you read an archive with `tar`, read what is left of the decoder after it, with `io::copy(&mut archive.into_inner(), &mut io::sink())?`: `tar` stops at a mark of its own, and the checksum comes after it. Without that, a damaged archive is unpacked without an error.

## Compress a file larger than your memory

The file goes through piece by piece. The memory used depends on the level, not on the file: 9 MB at level 3, 17 MB at level 9, 51 MB at level 16, 110 MB at level 19 and 950 MB at level 22.

```rust,no_run
use std::fs::File;

use bitcoin2050_zstd::CompressionLevel;
use bitcoin2050_zstd::stream::{copy_decode, copy_encode};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let level = CompressionLevel::DEFAULT;
    copy_encode(File::open("backup.tar")?, File::create("backup.tar.zst")?, level)?;
    copy_decode(File::open("backup.tar.zst")?, File::create("restored.tar")?)?;
    Ok(())
}
```

## Choose between fast and small

Take level 3, `CompressionLevel::DEFAULT`, unless you have a reason. Level 1, `CompressionLevel::FASTEST`, is faster, and 22 makes the smallest files, slowly. Below 0, at -1 or at -7, it gets faster still, and packs much less: `CompressionLevel::new(-5)`. The one who opens the file has no level to give.

Three ways to do the same work. `encode_all` takes the bytes and a level, and is enough most of the time. `compress` cannot fail, so there is no error to handle, and lets you leave the checksum out. `Compressor` keeps its memory from one call to the next, and takes a dictionary: for [many small messages](#compress-many-small-messages).

```rust
use bitcoin2050_zstd::{CompressionLevel, EncoderOptions, compress};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // The log of a shop: a time, a customer, what the customer looks at, how long the page took.
    let line = |number: u64| {
        let (minute, second) = (number / 600 % 60, number / 10 % 60);
        let (customer, item, delay) = (number * 7_919 % 1_013, number * number % 211, number * 31 % 87);
        format!("10:{minute:02}:{second:02} customer {customer} looks at /shop/{item}, {delay} ms\n")
    };
    let log: String = (0..20_000).map(line).collect();
    for level in [-5, 1, 3, 19] {
        let options = EncoderOptions::new(CompressionLevel::new(level)?);
        println!("level {level}: {} bytes", compress(log.as_bytes(), &options).len());
    }
    assert!(CompressionLevel::new(23).is_err());
    Ok(())
}
```

It prints:

```text
level -5: 196313 bytes
level 1: 145525 bytes
level 3: 135929 bytes
level 19: 96985 bytes
```

## Use several threads

One setting, `CompressionParameter::Threads`, and a large file is compressed on as many cores as you say:

```rust
use std::thread::available_parallelism;

use bitcoin2050_zstd::{
    CompressionLevel, CompressionParameter, CompressionParameters, compress_with_parameters,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let log: String = (0..200_000).map(|line| format!("line {line} of the log\n")).collect();
    let mut parameters = CompressionParameters::new(CompressionLevel::FASTEST);
    parameters.set(CompressionParameter::Threads(available_parallelism().ok()))?;
    let packed = compress_with_parameters(log.as_bytes(), &parameters);
    println!("{} bytes became {}", log.len(), packed.len());
    Ok(())
}
```

It prints:

```text
4488890 bytes became 77475
```

The result is one ordinary file, the same to the byte whatever the number of threads that you set. To share the work, the content is cut into pieces, 2 MB each at level 1, 4 MB at level 3, 8 MB at level 9, 16 MB at level 19, and a content of one piece stays with one thread. The cuts make the Silesia corpus at most 0.3 % larger than without this setting.

| Silesia, eight threads | **This crate** | C library | |
| --- | ---: | ---: | ---: |
| Level 1 | **5,450 MB/s** | 5,201 MB/s | 1.04× faster |
| Level 3 | **2,991 MB/s** | 2,440 MB/s | 1.2× faster |
| Level 6 | **1,241 MB/s** | 1,022 MB/s | 1.2× faster |
| Level 9 | **736 MB/s** | 509 MB/s | 1.4× faster |

With one to four threads, level 3 is as fast as the C library and the others are faster. The file counts too: on 180 MB of raw images and sound, eight threads are 1.3× faster than the C library at level 1, and 1.1× slower at levels 3 and 9, for files 4 to 5 % smaller. Measure it with `SILESIA=<folder> cargo bench --bench threads_and_distance -- 1 3 6 9`.

A stream takes the same parameters. This one compresses what another program writes, `tar` here, with a thread for each processor:

```rust,no_run
use std::fs::File;
use std::io;
use std::process::{Command, Stdio};
use std::thread::available_parallelism;

use bitcoin2050_zstd::stream::write::Encoder;
use bitcoin2050_zstd::{CompressionLevel, CompressionParameter, CompressionParameters};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut parameters = CompressionParameters::new(CompressionLevel::FASTEST);
    parameters.set(CompressionParameter::Threads(available_parallelism().ok()))?;
    let mut tar = Command::new("tar").args(["-cf", "-", "photos"]).stdout(Stdio::piped()).spawn()?;
    let mut archive = tar.stdout.take().ok_or("tar gives nothing")?;

    let file = File::create("photos.tar.zst")?;
    let mut encoder = Encoder::with_parameters(file, &parameters);
    io::copy(&mut archive, &mut encoder)?;
    encoder.finish()?.sync_all()?;
    if !tar.wait()?.success() {
        return Err("tar failed: the archive is not whole".into());
    }
    Ok(())
}
```

It holds two pieces more than it has threads, and what they become.

## Compress what repeats far apart

Three versions of a source tree in one archive say nearly the same thing three times, fifty megabytes apart. A level looks a few megabytes back and misses it. Ask for long distances:

```rust
use bitcoin2050_zstd::parameters::DEFAULT_LONG_DISTANCE_WINDOW_LOG;
use bitcoin2050_zstd::{
    CompressionLevel, CompressionParameter, CompressionParameters, compress_with_parameters,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let numbers = (0..150_000_u64).map(|line| line.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let version: String = numbers.map(|number| format!("{number}\n")).collect();
    let archive = version.repeat(3);
    let mut parameters = CompressionParameters::new(CompressionLevel::FASTEST);
    let near = compress_with_parameters(archive.as_bytes(), &parameters);
    let window = Some(DEFAULT_LONG_DISTANCE_WINDOW_LOG);
    parameters.set(CompressionParameter::LongDistance(window))?;
    let far = compress_with_parameters(archive.as_bytes(), &parameters);
    println!("{} bytes, then {}", near.len(), far.len());
    assert!(far.len() < near.len() / 2);
    Ok(())
}
```

It prints:

```text
4053021 bytes, then 1351495
```

| Three versions of a source tree, 164 MB | **This crate** | C library | |
| --- | ---: | ---: | ---: |
| Level 1, eight threads | **4,729 MB/s, 16.1 MB** | 1,947 MB/s, 16.4 MB | 2.4× faster |
| Level 6, one thread | **592 MB/s, 14.6 MB** | 436 MB/s, 14.8 MB | 1.4× faster |
| Level 1, one thread | **1,210 MB/s, 16.1 MB** | 1,053 MB/s, 16.3 MB | 1.15× faster |
| Level 3, one thread | **895 MB/s, 15.5 MB** | 786 MB/s, 15.4 MB | 1.14× faster |

Measure it on your own files: `LONG=27 SILESIA=<folder> cargo bench --bench threads_and_distance -- 1 3 6`.

This is `zstd --long`: matches reach 128 MB back, or up to 2 GB when you ask for it. Whoever opens the file holds that much of it in memory. Above 128 MB they must accept it first, here with `DecompressionParameter::WindowLogMax`, and get an error otherwise.

## Send only what changed

![Yesterday's file, that both sides have, and what changed make today's file again.](https://bitcoin2050.org/pictures/zstd/two-versions.svg)

Whoever has yesterday's version needs only what is new since. You compress the new version against the older one, they open it with the same older one, and both ends have the same file:

```rust
use bitcoin2050_zstd::{
    CompressionLevel, CompressionParameters, DecoderLimits, compress_against, decompress_against,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let numbers = (0..150_000_u64).map(|line| line.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let older: String = numbers.map(|number| format!("{number}\n")).collect();
    let newer = older.replacen("\n", "\na line added\n", 5);

    let parameters = CompressionParameters::new(CompressionLevel::DEFAULT);
    let patch = compress_against(newer.as_bytes(), older.as_bytes(), &parameters);
    println!("{} bytes for {}", patch.len(), newer.len());

    let limits = DecoderLimits::for_output(10_000_000);
    let opened = decompress_against(&patch, older.as_bytes(), &limits)?;
    assert_eq!(opened, newer.as_bytes());
    Ok(())
}
```

It prints:

```text
317 bytes for 3059700
```

This is `zstd --patch-from`, and the program opens the result. The frame cannot be opened without the older version. With another one, the checksum of the frame gives an error; a frame written without it, `ChecksumOption::Omitted`, opens to something else. The changes may point anywhere in the newer version, and whoever opens them holds all of it in memory. Above 128 MB, `for_output` refuses, as the `zstd` program does without `--long=31`: say that you accept it, with `DecoderLimits::new(most_bytes, most_bytes)`.

## Read the middle of a file

![A table at the end of the file says where each frame is, and one frame alone is opened.](https://bitcoin2050.org/pictures/zstd/middle-of-a-file.svg)

An ordinary file is opened from its start. This one is cut into frames, and ends with a table that says where each one is: a part of a large log is read without the rest.

```rust
use std::io::{Cursor, Read, Seek, SeekFrom, Write};

use bitcoin2050_zstd::CompressionLevel;
use bitcoin2050_zstd::seekable::{Reader, Writer};

fn main() -> std::io::Result<()> {
    let mut writer = Writer::new(Vec::new(), CompressionLevel::DEFAULT);
    for line in 0..1_000_000 {
        writeln!(writer, "line {line:07} of the log")?;
    }
    let file = writer.finish()?;

    let mut reader = Reader::new(Cursor::new(file))?;
    reader.seek(SeekFrom::Start(24 * 700_000))?;
    let mut line = [0; 23];
    reader.read_exact(&mut line)?;
    assert_eq!(&line, b"line 0700000 of the log");
    Ok(())
}
```

A frame holds 1 MiB, or what you ask with `Writer::with_parameters`. With `CompressionParameter::Threads` in these parameters, each thread compresses a frame of its own, and the file is the same to the byte whatever their number: the Silesia corpus, at level 3 on a 64-bit ARM processor, takes 7.3× less time with eight threads than with one. To put several files in one, call `end_frame` after each: any of them opens alone. The `zstd` program opens the whole file as any other, and the seekable reader of the C library opens its parts.

The format gives its table no checksum, and one changed bit there would give you another line than the one you ask for. So the files of `Writer` hold one, in a frame that other programs skip, and `Reader` compares it when it opens them. For a file of another program, call `check_table` once: it compares the table with the frames. A program that writes the frames by itself makes the table with `SeekTable`.

## Open a file sent by a stranger

![A file that opens to more than your limit is refused, and nothing of it is kept.](https://bitcoin2050.org/pictures/zstd/stranger.svg)

A few bytes can unpack into gigabytes and fill your disk or your memory. Say how much you accept. This takes a file as it comes, from a connection for instance, and keeps nothing of one that it refuses:

```rust,no_run
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use bitcoin2050_zstd::stream::{read::Decoder, refusal_of};
use bitcoin2050_zstd::{DecodeError, DecoderLimits};

const LARGEST_FILE_BYTES: u64 = 200_000_000;

fn receive(source: impl Read, path: &Path) -> Result<u64, String> {
    // The output comes before the refusal: it goes in a file that has its name only at the end.
    let unfinished = PathBuf::from(format!("{}.unfinished", path.display()));
    let written = write(source, &unfinished).and_then(|size| {
        fs::rename(&unfinished, path)?;
        Ok(size)
    });
    written.map_err(|error| {
        fs::remove_file(&unfinished).ok();
        match refusal_of(&error) {
            Some(DecodeError::Limit(_)) => "this file is too large once opened".to_owned(),
            Some(refusal) => format!("this file is damaged: {refusal}"),
            None => format!("the connection or the disk failed: {error}"),
        }
    })
}

fn write(source: impl Read, path: &Path) -> io::Result<u64> {
    let mut decoder = Decoder::with_limits(source, DecoderLimits::for_output(LARGEST_FILE_BYTES));
    let mut file = File::create(path)?;
    let size = io::copy(&mut decoder, &mut file)?;
    file.sync_all()?;
    Ok(size)
}
```

The limit counts everything that the input opens to, all its frames together. When you receive many files at once, bound their memory too. A file may copy from far back, and the reader keeps all that is between in memory: that is its window. `DecoderLimits::new` takes the largest window first; 8 MiB is enough for the files of the `zstd` program up to level 19.

In memory, you get the whole content or an error, and nothing in between:

```rust
use bitcoin2050_zstd::{CompressionLevel, DecodeError, DecoderLimits, decompress, stream};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bomb = stream::encode_all(vec![0; 50_000_000].as_slice(), CompressionLevel::DEFAULT)?;
    println!("{} bytes that hide 50 million", bomb.len());

    let limits = DecoderLimits::for_output(1 << 20);
    let error = decompress(&bomb, &limits, None).unwrap_err();

    assert!(matches!(error, DecodeError::Limit(_)));
    println!("{error}");
    Ok(())
}
```

It prints:

```text
1547 bytes that hide 50 million
output of 1179648 bytes would be above the limit of 1048576 bytes
```

A damaged file does not make it panic. What this crate compresses ends with a checksum of 4 bytes, unless you leave it out: a damage gives an error, but for one chance in four billion that it matches. Other programs may leave it out, as the C library does unless it is told: a damaged file of theirs may open without an error, and give something else than what was compressed.

If you already keep a checksum of your own, you can leave this one out:

```rust
use bitcoin2050_zstd::{ChecksumOption, EncoderOptions, compress};

fn main() {
    let options = EncoderOptions::default();
    let without_checksum = options.with_checksum(ChecksumOption::Omitted);
    let (safe, short) = (compress(b"hello", &options), compress(b"hello", &without_checksum));
    assert_eq!(safe.len(), short.len() + 4);
}
```

## Compress many small messages

![A thousand past messages make a dictionary, and a new message of 49 bytes becomes 36.](https://bitcoin2050.org/pictures/zstd/dictionary.svg)

A short message has nothing to repeat, so it hardly shrinks alone. Show the crate a thousand of your messages: it learns what they share, and keeps it in a dictionary that both sides hold. With ten the gain is small; past a few thousand there is none left.

```rust
use std::error::Error;

use bitcoin2050_zstd::dictionary::{TrainingMethod, TrainingOptions, TrainingSamples};
use bitcoin2050_zstd::{
    Compressor, DecodeError, Decoder, DecoderLimits, Dictionary, EncoderDictionary, EncoderOptions,
    train_dictionary,
};

/// Keep one for the whole life of your program: it reads the dictionary once.
struct Sender {
    compressor: Compressor,
    dictionary: EncoderDictionary,
}

impl Sender {
    fn pack(&mut self, message: &[u8]) -> Vec<u8> {
        let mut packed = Vec::new();
        self.compressor.compress_with_dictionary_into(message, &self.dictionary, &mut packed);
        packed
    }
}

struct Receiver {
    decoder: Decoder,
    dictionary: Dictionary,
}

impl Receiver {
    fn open(&mut self, packed: &[u8]) -> Result<Vec<u8>, DecodeError> {
        let mut message = Vec::new();
        self.decoder.decompress_into(packed, Some(&self.dictionary), &mut message)?;
        Ok(message)
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    // Messages of the past.
    let messages: Vec<String> = (0..1_000)
        .map(|user| format!(r#"{{"user":{user},"action":"login","status":"accepted"}}"#))
        .collect();
    let samples: Vec<&[u8]> = messages.iter().map(String::as_bytes).collect();
    let samples = TrainingSamples::new(&samples)?;
    let trained = train_dictionary(&samples, TrainingMethod::fast_cover(), TrainingOptions::new())?;
    // Keep `trained.bytes` in a file, and give the same file to both sides.

    let mut sender = Sender {
        compressor: Compressor::new(EncoderOptions::default()),
        dictionary: EncoderDictionary::parse(&trained.bytes)?,
    };
    let mut receiver = Receiver {
        decoder: Decoder::new(DecoderLimits::for_output(64 * 1024)), // the largest you accept
        dictionary: Dictionary::parse(&trained.bytes)?,
    };
    let message = br#"{"user":4242,"action":"login","status":"refused"}"#;
    let packed = sender.pack(message);
    println!("{} bytes became {}", message.len(), packed.len());
    assert!(packed.len() < message.len());
    assert_eq!(receiver.open(&packed)?, message);
    Ok(())
}
```

It prints:

```text
49 bytes became 36
```

**Change the dictionary without stopping.** Each has a number, that its messages carry. Give the new one to every receiver first, in a `DictionarySet` with the old one: `decompress_with_set` takes the right one for each message. Then let the senders change. Remove the old one when none of its messages can come any more.

**The last bytes.** On a message of 50 bytes, two things count: the checksum, 4 bytes, that `with_checksum` leaves out when your connection already checks what it carries, and the number of the dictionary, 4 bytes, that `EncoderDictionary::naming_in_frames` leaves out. Without that number, a receiver with another dictionary gets an error, or another message: keep it as long as you may change.

| | **This crate** | `mzstd` | `zrip` | `ruzstd` | C library |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compress, level 3, messages of 300 bytes | **205 MB/s**<br>212 bytes | 103 MB/s, **1.9×**<br>215 bytes | 129 MB/s, **1.5×**<br>216 bytes |  | 101 MB/s, **2.0×**<br>215 bytes |
| Compress, level 3, messages of 1,000 bytes | **293 MB/s**<br>585 bytes | 192 MB/s, **1.5×**<br>588 bytes | 233 MB/s, **1.2×**<br>606 bytes |  | 218 MB/s, **1.3×**<br>588 bytes |
| Compress, level 3, messages of 4,000 bytes | **376 MB/s**<br>1,977 bytes | 302 MB/s, **1.2×**<br>1,983 bytes | 380 MB/s, **as fast**<br>2,135 bytes |  | 354 MB/s, **1.06×**<br>1,983 bytes |
| Decompress, level 3, messages of 300 bytes | **457 MB/s** | 301 MB/s, **1.5×** | 416 MB/s, **1.09×** | 172 MB/s, **2.6×** | 323 MB/s, **1.4×** |
| Decompress, level 3, messages of 1,000 bytes | **724 MB/s** | 549 MB/s, **1.3×** | 683 MB/s, **1.05×** | 216 MB/s, **3.3×** | 615 MB/s, **1.17×** |
| Decompress, level 3, messages of 4,000 bytes | **1,098 MB/s** | 924 MB/s, **1.18×** | 988 MB/s, **1.11×** | 266 MB/s, **4.1×** | 955 MB/s, **1.14×** |
| Compress, level 3, messages of 300 bytes, with a dictionary | **362 MB/s**<br>147 bytes | 253 MB/s, **1.4×**<br>153 bytes | 322 MB/s, **1.12×**<br>148 bytes |  | 302 MB/s, **1.2×**<br>153 bytes |
| Compress, level 3, messages of 1,000 bytes, with a dictionary | **374 MB/s**<br>431 bytes | 306 MB/s, **1.2×**<br>448 bytes | 321 MB/s, **1.16×**<br>436 bytes |  | 321 MB/s, **1.16×**<br>448 bytes |
| Compress, level 3, messages of 4,000 bytes, with a dictionary | **341 MB/s**<br>1,594 bytes | 256 MB/s, **1.3×**<br>1,659 bytes | 262 MB/s, **1.3×**<br>1,620 bytes |  | 261 MB/s, **1.3×**<br>1,659 bytes |
| Decompress, level 3, messages of 300 bytes, with a dictionary | **1,053 MB/s** | 802 MB/s, **1.3×** | 965 MB/s, **1.09×** | 141 MB/s, **7.4×** | 811 MB/s, **1.2×** |
| Decompress, level 3, messages of 1,000 bytes, with a dictionary | **1,145 MB/s** | 774 MB/s, **1.4×** | 969 MB/s, **1.18×** | 243 MB/s, **4.7×** | 776 MB/s, **1.4×** |
| Decompress, level 3, messages of 4,000 bytes, with a dictionary | **1,641 MB/s** | 1,022 MB/s, **1.6×** | 1,341 MB/s, **1.2×** | 298 MB/s, **5.5×** | 933 MB/s, **1.7×** |

A hundred messages from each file of the same corpus, one at a time, on one thread. The dictionary is of 112 KB at most, trained on the rest of the file and prepared once. Under the speed comes the size of a compressed message, on average. Measure it again: `SILESIA=<folder> cargo bench --bench small_messages`.

A stream takes a dictionary too: `stream::write::Encoder::with_dictionary` to compress, and `stream::read::Decoder::with_dictionary` to read it back.

## Take only what you use

`default-features = false`, then the parts you want: `compress`, `decompress`, and `std` for the readers, the writers and the threads. Without `std` the crate needs `alloc` alone, and writes the same frames: `stream::slices` takes the place of the readers and writers.

## Speed

| | **This crate** | `mzstd` | `zrip` | `ruzstd` | C library |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compress, level -7 | **1,339 MB/s**<br>108.3 MB | 1,025 MB/s, **1.3×**<br>109.4 MB | 1,390 MB/s, **0.96×**<br>111.1 MB |  | 1,125 MB/s, **1.19×**<br>109.4 MB |
| Compress, level 1 | **768 MB/s**<br>73.0 MB | 680 MB/s, **1.13×**<br>73.2 MB | 759 MB/s, **as fast**<br>75.1 MB | 140 MB/s, **5.4×**<br>90.8 MB | 752 MB/s, **1.02×**<br>73.2 MB |
| Compress, level 1, pieces of 64 KB | **711 MB/s**<br>76.1 MB | 589 MB/s, **1.2×**<br>76.7 MB | 780 MB/s, **0.91×**<br>82.4 MB | 133 MB/s, **5.3×**<br>92.3 MB | 701 MB/s, **as fast**<br>76.7 MB |
| Compress, level 3 | **464 MB/s**<br>65.4 MB | 408 MB/s, **1.13×**<br>66.1 MB | 417 MB/s, **1.11×**<br>67.2 MB |  | 428 MB/s, **1.08×**<br>66.1 MB |
| Compress, level 3, pieces of 64 KB | **543 MB/s**<br>73.4 MB | 483 MB/s, **1.12×**<br>73.5 MB | 484 MB/s, **1.12×**<br>75.9 MB |  | 522 MB/s, **1.04×**<br>73.5 MB |
| Compress, level 3, pieces of 16 KB | **473 MB/s**<br>79.2 MB | 385 MB/s, **1.2×**<br>79.2 MB | 444 MB/s, **1.06×**<br>84.4 MB |  | 444 MB/s, **1.06×**<br>79.2 MB |
| Compress, level 5 | **268 MB/s**<br>62.0 MB | 227 MB/s, **1.18×**<br>62.8 MB |  |  | 233 MB/s, **1.14×**<br>62.8 MB |
| Compress, level 5, pieces of 64 KB | **295 MB/s**<br>70.4 MB | 214 MB/s, **1.3×**<br>71.1 MB |  |  | 223 MB/s, **1.3×**<br>71.1 MB |
| Compress, level 5, pieces of 16 KB | **255 MB/s**<br>76.9 MB | 159 MB/s, **1.6×**<br>76.5 MB |  |  | 179 MB/s, **1.4×**<br>76.5 MB |
| Compress, level 6 | **216 MB/s**<br>60.8 MB | 164 MB/s, **1.3×**<br>61.2 MB |  |  | 169 MB/s, **1.2×**<br>61.2 MB |
| Compress, level 6, pieces of 64 KB | **197 MB/s**<br>69.4 MB | 148 MB/s, **1.3×**<br>69.7 MB |  |  | 163 MB/s, **1.2×**<br>69.7 MB |
| Compress, level 6, pieces of 16 KB | **222 MB/s**<br>76.6 MB | 121 MB/s, **1.8×**<br>75.9 MB |  |  | 136 MB/s, **1.6×**<br>75.9 MB |
| Compress, level 9 | **122 MB/s**<br>59.1 MB | 105 MB/s, **1.15×**<br>59.1 MB |  |  | 113 MB/s, **1.08×**<br>59.1 MB |
| Compress, level 13 | **29 MB/s**<br>57.3 MB | 23 MB/s, **1.2×**<br>57.7 MB |  |  | 22 MB/s, **1.3×**<br>57.7 MB |
| Compress, level 16 | **11.7 MB/s**<br>54.5 MB | 10.7 MB/s, **1.09×**<br>55.3 MB |  |  | 9.1 MB/s, **1.2×**<br>55.3 MB |
| Compress, level 19 | **6.3 MB/s**<br>52.9 MB | 5.3 MB/s, **1.19×**<br>52.9 MB |  |  | 4.8 MB/s, **1.3×**<br>52.9 MB |
| Decompress, level 1 | **2,406 MB/s** | 2,145 MB/s, **1.12×** | 1,978 MB/s, **1.2×** | 458 MB/s, **5.2×** | 2,011 MB/s, **1.19×** |
| Decompress, level 3 | **2,206 MB/s** | 1,974 MB/s, **1.11×** | 1,776 MB/s, **1.2×** | 513 MB/s, **4.3×** | 1,808 MB/s, **1.2×** |
| Decompress, level 3, pieces of 16 KB | **1,547 MB/s** | 1,350 MB/s, **1.14×** | 1,293 MB/s, **1.19×** | 360 MB/s, **4.2×** | 1,299 MB/s, **1.19×** |
| Decompress, level 19 | **2,294 MB/s** | 2,047 MB/s, **1.12×** | 1,828 MB/s, **1.2×** | 623 MB/s, **3.6×** | 1,877 MB/s, **1.2×** |

The twelve files of the [Silesia corpus](https://sun.aei.polsl.pl/~sdeor/index.php?page=silesia), 212 MB, on one thread of a 64-bit ARM processor, against `mzstd` 0.2.19, `zrip` 0.8.38, `ruzstd` 0.9.1 and zstd 1.6.0 (crate `zstd` 0.13.6). The multiplier says how many times faster this crate is; under the speed comes the size of the compressed files. None of the five writes a checksum, and all of them open the same frames, those of the C library. An empty cell is a level that the crate does not write. In pieces of 64 or 16 KB, each piece is compressed and opened on its own. All are built with `lto = "fat"` and `codegen-units = 1`: put both in the `[profile.release]` of your program to get these times.

`zrip` compresses faster at levels -7 and -6, at level 1 when the files are cut into pieces, at level 2 in pieces of 64 KB, and on some messages: those of 4,000 bytes or more at level 1, those of 16,000 bytes at level 3, and some short ones at levels 2 and -1. From level 1 up, the files of this crate are 2 to 8 % smaller than its own. Those of `zrip` are 6 to 9 % smaller at levels -6 to -1.

What shrinks a lot opens faster still: a log ten times smaller, or JSON, at 3,500 to 5,000 MB/s, 1.05× to 1.2× faster than the C library. Past twelve times, the C library is ahead: all the pages of a site, by 1.05× to 1.12×, and one line that repeats without end, by 1.9×, at 24,000 MB/s here.

On this corpus, the files are no larger than those of the C library, with three exceptions: up to 2.4 % larger at level 2, 0.7 % at level -1, and less than 1 % in pieces of 16 KB. On other files it goes both ways. Texts of few letters, such as hexadecimal, numbers and tables, are up to 15 % smaller at levels 11 and 12. Reads of DNA, four letters, are 1 % larger at levels 9 to 12, and 6 % at level 13. Sources and programs are up to 15 % larger at level 2, a table 6 % at level 3, a list of words 12 % at level -1 and 26 % at level -7. A log goes both ways too, from 12 % smaller to 16 % larger. The time depends on the file too: at level 19, an archive of sources of 2.3 MB took 1.8× the time of the C library. Where the lines differ by a number alone, the files are a third to a half smaller than its own at levels 8 to 12, and a quarter to three quarters smaller from level 16 on. Try your own files: a program of the [cookbook](https://bitcoin2050.org/cookbook/zstd/choose-level/) prints the table. Measure it again: `SILESIA=<folder> cargo bench --bench comparison -- -7 1 3 5 6 9 13 16 19`.

### On x86-64

| | **This crate** | `zstd-native` | `zstd-highway` | C library |
| --- | ---: | ---: | ---: | ---: |
| Compress, level 1 | **347 MB/s**<br>73.0 MB | 425 MB/s, **0.82×**<br>73.2 MB | 704 MB/s, **0.49×**<br>70.8 MB | 415 MB/s, **0.84×**<br>73.2 MB |
| Compress, level 3 | **204 MB/s**<br>65.4 MB | 260 MB/s, **0.78×**<br>66.1 MB | 484 MB/s, **0.42×**<br>65.3 MB | 239 MB/s, **0.85×**<br>66.1 MB |
| Compress, level 3, messages of 300 bytes | **74 MB/s**<br>212 bytes | 73 MB/s, **1.01×**<br>215 bytes | 119 MB/s, **0.62×**<br>215 bytes | 55 MB/s, **1.3×**<br>215 bytes |
| Compress, level 3, messages of 1,000 bytes | **106 MB/s**<br>585 bytes | 119 MB/s, **0.89×**<br>588 bytes | 207 MB/s, **0.51×**<br>586 bytes | 105 MB/s, **as fast**<br>588 bytes |
| Compress, level 3, messages of 4,000 bytes | **159 MB/s**<br>1,977 bytes | 192 MB/s, **0.83×**<br>1,983 bytes | 333 MB/s, **0.48×**<br>1,981 bytes | 179 MB/s, **0.89×**<br>1,983 bytes |
| Decompress, level 1 | **1,174 MB/s** | 1,302 MB/s, **0.90×** | 2,145 MB/s, **0.55×** | 1,206 MB/s, **0.97×** |
| Decompress, level 3 | **995 MB/s** | 1,102 MB/s, **0.90×** | 1,912 MB/s, **0.52×** | 966 MB/s, **1.03×** |
| Decompress, level 3, messages of 300 bytes | **205 MB/s** | 232 MB/s, **0.88×** | 326 MB/s, **0.63×** | 217 MB/s, **0.95×** |
| Decompress, level 3, messages of 1,000 bytes | **276 MB/s** | 366 MB/s, **0.76×** | 500 MB/s, **0.55×** | 367 MB/s, **0.75×** |
| Decompress, level 3, messages of 4,000 bytes | **448 MB/s** | 593 MB/s, **0.75×** | 866 MB/s, **0.52×** | 586 MB/s, **0.76×** |

The same files and the same messages, on one thread of a 64-bit x86 processor with AVX2 and BMI2 (Haswell), against `zstd-native` 0.5.1, `zstd-highway` 0.1.1 and zstd 1.6.0. All open the same frames, those of the C library, and none is compiled for that processor in particular. Below 1×, the other is ahead:

- **On every such line**, the three others read and write memory without a check, and `zstd-highway` has its loops in assembly and in C++. Here the compiler checks every access. That is our choice, and a part of the gap.
- **To compress**, the search for matches takes six tenths of the time at level 1, and is the same code for every processor. `zstd-highway` has another one, made of vector instructions: files as small, in less than half the time.
- **To open short messages**, each one brings its tables. At 1,000 bytes, they take four tenths of the time before the first byte is written. With a [dictionary](#compress-many-small-messages), such messages open twice as fast.

The two benchmarks named on this page give the column of the C library on your own processor.

## If you come from the crate `zstd`

`stream` has the same names: `encode_all`, `decode_all`, `copy_encode`, `copy_decode`, `read::Decoder`, `write::Encoder`. Each crate opens the files of the other. The rest changes:

| `zstd` | Here |
| --- | --- |
| a level is an `i32` | `CompressionLevel::new(3)?`, or `CompressionLevel::DEFAULT` |
| `Encoder::new(file, 3)?`, `Decoder::new(file)?` | the same without the `?`: neither can fail |
| `bulk::compress(data, 3)` | `compress(data, &EncoderOptions::new(level))` |
| `bulk::decompress(data, capacity)` | `decompress(data, &DecoderLimits::for_output(capacity), None)` |
| `dict::from_samples(samples, size)` | `train_dictionary`, with `TrainingSamples`, `TrainingMethod` and `TrainingOptions` |
| `encoder.auto_finish()` | `encoder.on_finish(\|result\| …)`, which tells you how it went |
| `encoder.multithread(n)` | `CompressionParameter::Threads`, in `CompressionParameters` |
| `encoder.long_distance_matching(true)` | `CompressionParameter::LongDistance` |
| `encoder.include_checksum(true)` | there unless you leave it out |

The errors become `io::Error` with `?`, and `stream::refusal_of` finds what was wrong in one.

## Beside the other crates

| | **This crate** | `mzstd` | `zrip` | `ruzstd` | C library |
| --- | --- | --- | --- | --- | --- |
| Levels it writes | -131072 to 22 | -131072 to 22 | -7 to 4 | one, close to 1 | -131072 to 22 |
| Streams | reader, writer, buffers | reader, writer, buffers | reader, writer, buffers | reader to open; one call compresses | reader, writer, buffers |
| Dictionaries | open, compress, train | open, compress | open, compress, train | open, train (content alone) | open, compress, train |
| Several threads for one file | yes | yes, on threads you start | no | no | yes |
| Long distances | yes | yes | yes | no | yes |
| A file against its older version | yes | in part, as a dictionary | no | no | yes |
| Opening alone, without the compressor | yes | yes | yes | no | no |
| Limits set on a stream | window, output | window, input, output | window, output | window | window |
| `unsafe` code | one line, in `src/processor.rs` | none of its own, some in its dependencies | none of its own, some in a dependency you can leave out | some of its own | written in C |
| Dependencies | none | `fearless_simd`, `borrowed-buf`, `branches`, `thiserror` | `fearless_simd` | `twox-hash` | the library in C, and a C compiler |
| WebAssembly | yes | yes | yes | yes | yes, with a C compiler for it |
| Without the standard library | yes | yes | yes | yes | yes, with `zstd-safe` |
| The same bytes as the C library | no | yes | no | no | yes |
| Reading the middle of a file | yes | yes | no | no | yes, with `zstd-safe` |
| Several files in one, with their names | no | yes | no | no | no |
| Formats from before zstd 0.8 | no | no | no | no | yes |
| Rust | 1.89 | 1.89 | 1.89 | 1.87 | 1.64 |
| License | Apache-2.0 | MIT or Apache-2.0 | MIT | MIT | BSD-3-Clause |

What this crate does more than each:

- **`mzstd`** writes every level too, and the same bytes as the C library. This crate has no dependency: all the code that comes with it is in it. It also trains dictionaries, and starts the threads itself.
- **`zrip`** is made for transfers and short messages: it can change its level as it sends. This crate adds the levels from 5 to 22, and several threads for one file.
- **`ruzstd`** opens every frame, and compresses at one level. This crate adds the other levels, compression with a dictionary, several threads, long distances and a limit on the output.
- **The C library** also reads the formats from before zstd 0.8. This crate needs no C compiler, and the Rust compiler checks every access to memory.

## Recipes

Whole programs made with this crate, to run as they are and to take in your project: `cookbook play backup-folder` shows the first one at work, once you have [the command](https://bitcoin2050.org/cookbook/#play-one).

| You want to | Take |
| --- | --- |
| save a folder every night, on a disk that is not yours | [backup-folder](https://bitcoin2050.org/cookbook/zstd/backup-folder/) |
| change the dictionary, keep the old records | [change-dictionary](https://bitcoin2050.org/cookbook/zstd/change-dictionary/) |
| choose the level with your own file | [choose-level](https://bitcoin2050.org/cookbook/zstd/choose-level/) |
| make files smaller, and open them again | [compress-files](https://bitcoin2050.org/cookbook/zstd/compress-files/) |
| compress a log while it is written | [compressed-log](https://bitcoin2050.org/cookbook/zstd/compressed-log/) |
| write a table of millions of rows | [export-table](https://bitcoin2050.org/cookbook/zstd/export-table/) |
| find an hour in the log of a year | [hour-of-a-log](https://bitcoin2050.org/cookbook/zstd/hour-of-a-log/) |
| keep several times more in memory | [keep-in-memory](https://bitcoin2050.org/cookbook/zstd/keep-in-memory/) |
| send messages as they come, to those that you chose | [live-prices](https://bitcoin2050.org/cookbook/zstd/live-prices/) |
| put thousands of files in one | [many-files-in-one](https://bitcoin2050.org/cookbook/zstd/many-files-in-one/) |
| pack the old logs, every night | [pack-old-logs](https://bitcoin2050.org/cookbook/zstd/pack-old-logs/) |
| send a smaller site from the server that you have | [pack-site](https://bitcoin2050.org/cookbook/zstd/pack-site/) |
| take files from strangers | [receive-uploads](https://bitcoin2050.org/cookbook/zstd/receive-uploads/) |
| find a word in compressed logs | [search-logs](https://bitcoin2050.org/cookbook/zstd/search-logs/) |
| send only what changed | [send-update](https://bitcoin2050.org/cookbook/zstd/send-update/) |
| answer with smaller pages, from your own server | [serve-pages](https://bitcoin2050.org/cookbook/zstd/serve-pages/) |
| shrink messages of a few hundred bytes | [small-messages](https://bitcoin2050.org/cookbook/zstd/small-messages/) |
| make and open an archive, without the tar program | [tar-archive](https://bitcoin2050.org/cookbook/zstd/tar-archive/) |
| compress what your PHP, Python or Node server says | [zstd-proxy](https://bitcoin2050.org/cookbook/zstd/zstd-proxy/) |

It is also in [safe-backup](https://bitcoin2050.org/cookbook/together/safe-backup/), [weather-stations](https://bitcoin2050.org/cookbook/together/weather-stations/), [account-statements](https://bitcoin2050.org/cookbook/trades/account-statements/), [flight-vault](https://bitcoin2050.org/cookbook/trades/flight-vault/), [rushes-shuttle](https://bitcoin2050.org/cookbook/trades/rushes-shuttle/), [satellite-pass](https://bitcoin2050.org/cookbook/trades/satellite-pass/) and others. [Every recipe](https://bitcoin2050.org/cookbook/all/), by trade or by a word.

## Check it yourself

The tests take a few minutes. The fuzzing goes on until you stop it with Ctrl-C.

```sh
git clone https://github.com/bitcoin-2050/zstd && cd zstd
cargo test
(cd wasm && cargo build --release --target wasm32-unknown-unknown && node check.mjs)
(cd fuzz && cargo +nightly fuzz run --fuzz-dir . round_trip)
```

- Frames exchanged with the C library in both directions, at every level: in one call, as streams, with dictionaries.
- Frames written by the reference program, kept in the repository, and the examples of its own notes on what decoders got wrong.
- Every refusal of the decoder with its exact error, and memory bounded before it is taken: a file of a few bytes that announces a terabyte costs nothing.
- The same input gives the same frame on every machine: a digest is kept for each level. Any number of threads writes the same bytes.
- Every level and every way of writing, in a WebAssembly machine too, where an address has 32 bits.
- Twenty-seven fuzz targets, several of them against the C library.

To read the code, start with `src/decode.rs`; for the other way, `src/encode.rs`, then `src/strategy_parser.rs`, which picks how each level searches. `src/encode/jobs.rs` cuts a file for several threads, and `src/long_distance.rs` finds what repeats far apart.

## Limits

It does not read the formats from before zstd 0.8.

Rust 1.89 or later, on Linux, macOS and Windows.

## License

Copyright 2026 Mounir R'Quiba. Apache License 2.0: keep the LICENSE and NOTICE files if you reuse this code.

To report a bug or send a change, read [CONTRIBUTING.md](CONTRIBUTING.md) first. Part of [Bitcoin 2050](https://bitcoin2050.org).
