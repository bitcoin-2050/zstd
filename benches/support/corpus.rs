// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The files compressed, and their frames.

use std::fs;
use std::path::Path;

use bitcoin2050_zstd::frame_info::compress_bound;

use crate::sides::{Compress, Decompress};

/// Files kept in memory, and a buffer that holds the largest of them.
pub(crate) struct Corpus {
    files: Vec<Vec<u8>>,
    content: Vec<u8>,
}

/// One frame per file, each in a buffer that holds the largest frame its file can give.
pub(crate) struct Frames {
    pub(crate) by_file: Vec<Frame>,
}

pub(crate) struct Frame {
    buffer: Vec<u8>,
    length: usize,
}

impl Corpus {
    pub(crate) fn new(files: Vec<Vec<u8>>) -> Corpus {
        let largest_file_bytes = files.iter().map(Vec::len).max().unwrap_or(0);
        Corpus {
            files,
            content: vec![0; largest_file_bytes],
        }
    }

    /// Every file of `directory`, in the order of their names.
    pub(crate) fn of_directory(directory: &Path) -> Corpus {
        let mut paths: Vec<_> = fs::read_dir(directory)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect();
        paths.sort();
        Corpus::new(paths.iter().map(|path| fs::read(path).unwrap()).collect())
    }

    /// Every file cut into pieces of `piece_bytes`, the last one of each file shorter, each compressed
    /// apart: what a program that reads its data a little at a time does.
    pub(crate) fn cut_into_pieces(&self, piece_bytes: usize) -> Corpus {
        let pieces = self.files.iter().flat_map(|file| file.chunks(piece_bytes));
        Corpus::new(pieces.map(<[u8]>::to_vec).collect())
    }

    pub(crate) fn content_bytes(&self) -> usize {
        self.files.iter().map(Vec::len).sum()
    }

    /// Room for a frame of every file.
    pub(crate) fn empty_frames(&self) -> Frames {
        let empty_frame = |file: &Vec<u8>| Frame {
            buffer: vec![0; compress_bound(file.len())],
            length: 0,
        };
        Frames {
            by_file: self.files.iter().map(empty_frame).collect(),
        }
    }

    /// Compresses every file into its frame, one after the other.
    pub(crate) fn compress(&self, compress: &mut Compress, frames: &mut Frames) {
        for (file, frame) in self.files.iter().zip(&mut frames.by_file) {
            frame.length = compress(file, &mut frame.buffer);
        }
    }

    /// Decompresses every frame, one after the other, and returns the bytes of all the contents.
    pub(crate) fn decompress(&mut self, frames: &Frames, decompress: &mut Decompress) -> usize {
        let mut content_bytes = 0;
        for frame in &frames.by_file {
            content_bytes += decompress(frame.bytes(), &mut self.content);
        }
        content_bytes
    }

    /// Whether `decompress` gives every file back from its frame.
    pub(crate) fn is_given_back(&mut self, frames: &Frames, decompress: &mut Decompress) -> bool {
        self.files.iter().zip(&frames.by_file).all(|(file, frame)| {
            let content_bytes = decompress(frame.bytes(), &mut self.content);
            self.content[..content_bytes] == **file
        })
    }
}

impl Frames {
    pub(crate) fn total_bytes(&self) -> usize {
        self.by_file.iter().map(|frame| frame.length).sum()
    }
}

impl Frame {
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.buffer[..self.length]
    }
}
