// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Where the block decoder writes a frame's output (the decoder's ring): the one-shot path's
//! growing vector, an area inside the streaming reader's ring buffer, or a caller's initialised
//! buffer (`Decoder::decompress_to_buffer`).
//!
//! The block decoder appends to its output, grows a zero-filled area ahead of it, writes that
//! area by index and cuts it back (`execute`, `fused_sequences`, `output_area`). The one-shot
//! path does it in a `Vec<u8>`, whose implementation below only forwards to the vector's own
//! methods: once monomorphized, the one-shot code is the vector code it was. The streaming
//! reader does it in [`SliceArea`], a slice of its ring buffer ahead of the history it still
//! needs, which never grows: the reader plans the room of a block before the block, and a write
//! past the area is refused and reported, never performed. A caller's buffer is a [`SliceArea`]
//! too. Neither zero-fills the area it grows: the block decoder writes every byte of it before
//! reading it, and the bytes past the real output are never given (0.4 to 1.6 % fewer cycles
//! for the streaming reader, whose ring is reused).

use alloc::vec::Vec;

/// The output of a frame's blocks: the operations of a `Vec<u8>` the block decoder uses.
pub(crate) trait BlockOutput {
    /// Bytes written, including a grown area not yet cut back.
    fn len(&self) -> usize;

    /// Bytes that can be held without growing: wide copies and the area may use the room
    /// between [`BlockOutput::len`] and this.
    fn capacity(&self) -> usize;

    /// The bytes written.
    fn as_slice(&self) -> &[u8];

    /// The bytes written, mutably.
    fn as_mut_slice(&mut self) -> &mut [u8];

    /// Appends `bytes`.
    fn extend_from_slice(&mut self, bytes: &[u8]);

    /// Cuts the output back to `length` bytes (no effect when longer).
    fn truncate(&mut self, length: usize);

    /// Sets the length to `length`, the new bytes `value`.
    fn resize(&mut self, length: usize, value: u8);

    /// Makes room for `additional` bytes past the length.
    fn reserve_exact(&mut self, additional: usize);

    /// Appends a copy of the written bytes in `source`.
    fn extend_from_within(&mut self, source: core::ops::Range<usize>);

    /// Sets the length to `length` for an area the block decoder writes before it reads any of
    /// it (`output_area::grow_area`): the new bytes' values do not matter. A vector must
    /// initialise them, with zeros; a caller's initialised buffer need not (the zero-fill was
    /// 6.7 % of the samples on the Bitcoin blocks at `zstd -3`, and the C library writes each
    /// output byte once).
    fn grow_unread_area(&mut self, length: usize);

    /// The bytes of a dictionary that lie just before the output, 0 where none do.
    #[inline]
    fn history_before(&self) -> usize {
        0
    }

    /// Has `write` go on with the output as if it started with the bytes before it
    /// ([`BlockOutput::history_before`]): their positions are then before those written. Nothing is
    /// written where there are none.
    #[inline]
    fn with_history(&mut self, _write: impl FnOnce(&mut SliceArea<'_>)) {}
}

// Forced inline: with `#[inline]` alone, the forwarding calls changed the fused loop's register
// allocation in the one-shot path (by disassembly, 33 stack loads and 10 stores per turn
// instead of 31 and 9; 1.3 to 1.8 % more cycles on two of the four sets measured). Forced, the
// loop is the very code it was before this trait.
#[expect(
    clippy::inline_always,
    reason = "the one-shot path's fused loop compiles to its code from before the trait only so"
)]
impl BlockOutput for Vec<u8> {
    #[inline(always)]
    fn len(&self) -> usize {
        Vec::len(self)
    }

    #[inline(always)]
    fn capacity(&self) -> usize {
        Vec::capacity(self)
    }

    #[inline(always)]
    fn as_slice(&self) -> &[u8] {
        Vec::as_slice(self)
    }

    #[inline(always)]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        Vec::as_mut_slice(self)
    }

    #[inline(always)]
    fn extend_from_slice(&mut self, bytes: &[u8]) {
        Vec::extend_from_slice(self, bytes);
    }

    #[inline(always)]
    fn truncate(&mut self, length: usize) {
        Vec::truncate(self, length);
    }

    #[inline(always)]
    fn resize(&mut self, length: usize, value: u8) {
        Vec::resize(self, length, value);
    }

    #[inline(always)]
    fn reserve_exact(&mut self, additional: usize) {
        Vec::reserve_exact(self, additional);
    }

    #[inline(always)]
    fn extend_from_within(&mut self, source: core::ops::Range<usize>) {
        Vec::extend_from_within(self, source);
    }

    #[inline(always)]
    fn grow_unread_area(&mut self, length: usize) {
        Vec::resize(self, length, 0);
    }
}

/// The streaming reader's area: the part of its ring buffer from the newer history
/// segment's start to the older segment it still needs. The bytes past the length are
/// earlier contents of the ring, never read as output: the block decoder only reads
/// bytes it wrote (its copies read their source behind their destination). A write past
/// the area is not performed and marks the area as overflowed, which the reader turns
/// into an error: its plan of the block's room guarantees it never happens.
#[derive(Debug)]
pub(crate) struct SliceArea<'ring> {
    /// The history before the area, if it has some, then the area.
    bytes: &'ring mut [u8],
    /// Where the area starts in `bytes`.
    start: usize,
    length: usize,
    has_overflowed: bool,
}

impl<'ring> SliceArea<'ring> {
    /// An area over `bytes`, of which the first `length` are written.
    pub(crate) fn new(bytes: &'ring mut [u8], length: usize) -> SliceArea<'ring> {
        let length = length.min(bytes.len());
        SliceArea {
            bytes,
            start: 0,
            length,
            has_overflowed: false,
        }
    }

    /// An empty area over a caller's initialised `buffer`.
    pub(crate) fn over_buffer(buffer: &'ring mut [u8]) -> SliceArea<'ring> {
        SliceArea::new(buffer, 0)
    }

    /// An empty area over `bytes` past its first `history_bytes`: a dictionary's content, just before
    /// the output, as if the frame had written it.
    pub(crate) fn after_history(bytes: &'ring mut [u8], history_bytes: usize) -> SliceArea<'ring> {
        let start = history_bytes.min(bytes.len());
        SliceArea {
            start,
            ..SliceArea::new(bytes, 0)
        }
    }

    /// Whether a write went past the area (and was not performed).
    pub(crate) fn has_overflowed(&self) -> bool {
        self.has_overflowed
    }

    /// Where a length of the area falls in `bytes`.
    #[inline]
    fn end_of(&self, length: usize) -> usize {
        self.start.saturating_add(length)
    }
}

impl BlockOutput for SliceArea<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.length
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.bytes.len() - self.start
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        let written = self.start..self.end_of(self.length);
        self.bytes.get(written).unwrap_or_default()
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        let written = self.start..self.end_of(self.length);
        self.bytes.get_mut(written).unwrap_or_default()
    }

    #[inline]
    fn extend_from_slice(&mut self, appended: &[u8]) {
        let length = self.length.saturating_add(appended.len());
        let place = self.end_of(self.length)..self.end_of(length);
        let Some(slot) = self.bytes.get_mut(place) else {
            self.has_overflowed = true;
            return;
        };
        slot.copy_from_slice(appended);
        self.length = length;
    }

    #[inline]
    fn truncate(&mut self, length: usize) {
        self.length = self.length.min(length);
    }

    #[inline]
    fn resize(&mut self, length: usize, value: u8) {
        if length <= self.length {
            self.length = length;
            return;
        }
        let place = self.end_of(self.length)..self.end_of(length);
        let Some(slot) = self.bytes.get_mut(place) else {
            self.has_overflowed = true;
            return;
        };
        slot.fill(value);
        self.length = length;
    }

    /// The area cannot grow: the reader planned a block's room before the block, and a
    /// write that would need more is refused by the write itself, which marks the area
    /// overflowed. A reservation alone, generous by design, changes nothing.
    #[inline]
    fn reserve_exact(&mut self, _additional: usize) {}

    #[inline]
    fn extend_from_within(&mut self, source: core::ops::Range<usize>) {
        let copied_bytes = source.end.saturating_sub(source.start);
        let length = self.length.saturating_add(copied_bytes);
        let is_written_source = source.start <= source.end && source.end <= self.length;
        if !is_written_source || length > self.capacity() {
            self.has_overflowed = true;
            return;
        }
        let source = self.end_of(source.start)..self.end_of(source.end);
        self.bytes.copy_within(source, self.end_of(self.length));
        self.length = length;
    }

    #[inline]
    fn grow_unread_area(&mut self, length: usize) {
        if length > self.capacity() {
            self.has_overflowed = true;
            return;
        }
        self.length = length;
    }

    #[inline]
    fn history_before(&self) -> usize {
        self.start
    }

    #[inline]
    fn with_history(&mut self, write: impl FnOnce(&mut SliceArea<'_>)) {
        let mut whole = SliceArea {
            bytes: &mut *self.bytes,
            start: 0,
            length: self.start + self.length,
            has_overflowed: self.has_overflowed,
        };
        write(&mut whole);
        let (length, has_overflowed) = (whole.length, whole.has_overflowed);
        self.length = length.saturating_sub(self.start);
        self.has_overflowed = has_overflowed;
    }
}
