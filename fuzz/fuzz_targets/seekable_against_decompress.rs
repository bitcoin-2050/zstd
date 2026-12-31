// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! A file that opens in the middle, written from the input then damaged as the input says: what the reader gives is what
//! `decompress` gives of the whole file, at any place, or an error; and with no damage, it is the content.
//!
//! The first bytes choose the length of the frames, how many bytes are damaged and where a part is read. The damages come next, four
//! bytes each: a place counted from the end of the file, and what is added to the byte there. The rest is the content.

#![no_main]
#![allow(
    clippy::panic,
    reason = "a fuzz target reports a broken property by panicking: libFuzzer keeps the input"
)]

use std::io::{Cursor, Read, Seek, SeekFrom, Write};
use std::num::NonZeroUsize;

use bitcoin2050_zstd::seekable::{Reader, SeekTable, Writer};
use bitcoin2050_zstd::{
    CompressionLevel, CompressionParameter, CompressionParameters, DecoderLimits, decompress,
};
use libfuzzer_sys::fuzz_target;

const HEAD_BYTES: usize = 5;
const DAMAGE_BYTES: usize = 4;
const MOST_DAMAGES: u8 = 4;
const LIMIT_BYTES: u64 = 1 << 24;

fuzz_target!(|data: &[u8]| {
    let Some((&[frame_low, frame_high, damage_count, place_low, place_high], rest)) =
        data.split_first_chunk::<HEAD_BYTES>()
    else {
        return;
    };
    let damages_bytes = usize::from(damage_count % MOST_DAMAGES) * DAMAGE_BYTES;
    let Some((damages, content)) = rest.split_at_checked(damages_bytes) else {
        return;
    };
    let frame_bytes = u32::from(u16::from_le_bytes([frame_low, frame_high])) + 1;
    let mut file = written(content, frame_bytes);
    if damages.is_empty() {
        assert!(
            whole_content(&file).as_deref() == Some(content),
            "the content does not come back"
        );
    }
    for damage in damages.as_chunks::<DAMAGE_BYTES>().0 {
        add_damage(&mut file, *damage);
    }
    // The bytes of the input as they are: refused or not, they do no harm.
    drop(whole_content(data));

    let Some(read) = whole_content(&file) else {
        return;
    };
    let limits = DecoderLimits::for_output(LIMIT_BYTES);
    let expected = decompress(&file, &limits, None);
    assert!(
        expected.as_ref() == Ok(&read),
        "not what `decompress` gives"
    );
    let place = usize::from(u16::from_le_bytes([place_low, place_high]));
    assert!(
        content_from(&file, place).as_deref() == read.get(place..),
        "another part at {place}"
    );
});

fn written(content: &[u8], frame_bytes: u32) -> Vec<u8> {
    let mut parameters = CompressionParameters::new(CompressionLevel::FASTEST);
    // None, one, two or three: the length of the frames says how many.
    let threads = NonZeroUsize::new(usize::try_from(frame_bytes % 4).unwrap_or(0));
    if let Err(error) = parameters.set(CompressionParameter::Threads(threads)) {
        panic!("three threads refused: {error}");
    }
    let Ok(mut writer) = Writer::with_parameters(Vec::new(), &parameters, frame_bytes) else {
        panic!("frames of {frame_bytes} bytes refused");
    };
    match writer.write_all(content).and_then(|()| writer.finish()) {
        Ok(file) => file,
        Err(error) => panic!("a vector refuses nothing: {error}"),
    }
}

fn add_damage(file: &mut [u8], damage: [u8; DAMAGE_BYTES]) {
    let [place_low, place_middle, place_high, change] = damage;
    let place = u32::from_le_bytes([place_low, place_middle, place_high, 0]);
    let from_the_end = usize::try_from(place).unwrap_or(usize::MAX);
    if let Some(byte) = file.iter_mut().rev().nth(from_the_end) {
        *byte = byte.wrapping_add(change);
    }
}

fn reader_of(file: &[u8]) -> Option<Reader<Cursor<&[u8]>>> {
    let limits = DecoderLimits::for_output(LIMIT_BYTES);
    let reader = Reader::with_limits(Cursor::new(file), limits).ok();
    assert!(
        reader.as_ref().map(Reader::table) == SeekTable::of_file(file).ok().as_ref(),
        "the reader and `of_file` do not agree on the table"
    );
    reader
}

/// None when the file is refused, at its table or at one of its frames.
fn whole_content(file: &[u8]) -> Option<Vec<u8>> {
    let mut reader = reader_of(file)?;
    if reader.table().content_bytes() > LIMIT_BYTES {
        return None;
    }
    let mut content = Vec::new();
    reader.read_to_end(&mut content).ok()?;
    Some(content)
}

fn content_from(file: &[u8], place: usize) -> Option<Vec<u8>> {
    let mut reader = reader_of(file)?;
    let position = u64::try_from(place).unwrap_or(u64::MAX);
    if position > reader.table().content_bytes() {
        return None;
    }
    reader.seek(SeekFrom::Start(position)).ok()?;
    let mut content = Vec::new();
    reader.read_to_end(&mut content).ok()?;
    Some(content)
}
