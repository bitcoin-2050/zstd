// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Block boundaries chosen from the content.
//!
//! A full block of 128 KiB that mixes regions of different statistics (random bytes next to
//! structured fields) codes worse as one block: one literals table and one set of sequence
//! tables for both regions, and the near-random region keeps the compressible one's literals
//! raw. The C library cuts such blocks since zstd 1.5.7 ("slight compression ratio improvement
//! thanks to better block boundaries", `zstd@5a241e6 CHANGELOG`, #4136, #4176, #4178): on such
//! data its level 3 writes about eight blocks per 128 KiB, half of them raw, where one block
//! per 128 KiB left our level 3 0.7 % behind it.
//!
//! The method is the C library's (`lib/compress/zstd_preSplit.c`), written again for this
//! encoder: walk the block in chunks, keep a fingerprint (a histogram of hashed byte pairs,
//! sampled) of the chunks taken so far, and end the block before the first chunk whose
//! fingerprint is too far from it. Distances are compared without division: the L1 distance
//! between the two histograms, each scaled by the other's total, against a fraction of the
//! product of the totals. The first comparisons ask for a larger distance, so that one odd
//! chunk at the start does not cut a block. The parameters are this encoder's own, chosen by
//! measuring exact sizes on four samples of Bitcoin blocks.

/// Bytes of a chunk: the unit the block is walked in and cut at.
pub(crate) const CHUNK_BYTES: usize = 8 * 1024;
/// A fingerprint counts hashed byte pairs in this many bins.
const EVENT_HASH_LOG: u32 = 8;
const EVENT_BINS: usize = 1 << EVENT_HASH_LOG;
/// A 32-bit odd multiplier with well-mixed bits (Knuth's multiplicative hashing).
const PAIR_HASH_MULTIPLIER: u32 = 0x9E37_79B9;
/// One byte pair in this many is counted. One in 11, in twice as many bins, made the frames of
/// level 3 0.03 % smaller on the Silesia corpus, for 1 % more cycles.
const SAMPLING_STEP: usize = 23;
/// A chunk is too different when the distance reaches `(base + penalty) / rate` of the product
/// of the totals: the L1 distance of the two distributions, at most 2, against `13/16` once the
/// penalty is spent.
const THRESHOLD_RATE: u64 = 16;
/// The penalty of the first chunk, and what each chunk taken removes from it. A block has its own
/// tables, which cost bytes and which the reader builds before its first byte: a cut after a few
/// chunks must save more than one after many.
///
/// Chosen with [`CutThreshold::Sensitive`] by measuring exact sizes and block counts at levels 3 to
/// 6. Against a threshold of `11/16` and a penalty of 4 falling by one, the Silesia corpus takes
/// 48 % fewer blocks and is 0.07 % larger.
const FIRST_PENALTY: u64 = 8;
const PENALTY_STEP: u64 = 2;

/// How far apart two chunks must be for a block to be cut between them before its parse.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CutThreshold {
    /// `13/16`: the double fast levels, whose blocks are cut here only.
    Sensitive,
    /// `14/16`: the levels whose blocks are cut again after their parse (`block_partition`),
    /// where their cost is known.
    Coarse,
}

impl CutThreshold {
    fn base(self) -> u64 {
        match self {
            CutThreshold::Sensitive => 13,
            CutThreshold::Coarse => 14,
        }
    }
}

/// A histogram of sampled, hashed byte pairs.
///
/// On 32 bits, where the processor works on several counts at once: a block of 128 KiB has at most
/// 5 699 samples and a chunk 357, so that the product of the two totals, which bounds every scaled
/// count, and twice it, which bounds the distance, stay far below 2^32.
struct Fingerprint {
    events: [u32; EVENT_BINS],
    total: u32,
}

impl Fingerprint {
    fn from_chunk(chunk: &[u8]) -> Fingerprint {
        let mut fingerprint = Fingerprint {
            events: [0; EVENT_BINS],
            total: 0,
        };
        let (steps, rest) = chunk.as_chunks::<SAMPLING_STEP>();
        for [first, second, ..] in steps {
            fingerprint.count_pair(*first, *second);
        }
        if let [first, second, ..] = rest {
            fingerprint.count_pair(*first, *second);
        }
        fingerprint
    }

    #[inline]
    fn count_pair(&mut self, first: u8, second: u8) {
        let pair_value = u32::from(u16::from_le_bytes([first, second]));
        let bin = pair_value.wrapping_mul(PAIR_HASH_MULTIPLIER) >> (u32::BITS - EVENT_HASH_LOG);
        // Always found: a bin is on `EVENT_HASH_LOG` bits.
        if let Some(count) = self.events.get_mut(usize::try_from(bin).unwrap_or(0)) {
            *count += 1;
            self.total += 1;
        }
    }

    /// Whether `next` is too far from this fingerprint to share its block.
    fn is_far_from(&self, next: &Fingerprint, base_and_penalty: u64) -> bool {
        if self.total == 0 || next.total == 0 {
            return false;
        }
        let mut distance = 0_u32;
        for (taken, coming) in self.events.iter().zip(&next.events) {
            let taken_scaled = taken * next.total;
            let coming_scaled = coming * self.total;
            distance += taken_scaled.abs_diff(coming_scaled);
        }
        let product_of_totals = u64::from(self.total) * u64::from(next.total);
        u64::from(distance) >= product_of_totals * base_and_penalty / THRESHOLD_RATE
    }

    fn absorb(&mut self, next: &Fingerprint) {
        for (taken, coming) in self.events.iter_mut().zip(&next.events) {
            *taken += *coming;
        }
        self.total += next.total;
    }
}

/// The size of the first block to cut from `block` at the sensitive threshold (the form of
/// the tests).
#[cfg(test)]
fn first_block_size(block: &[u8]) -> usize {
    first_block_size_at(block, CutThreshold::Sensitive)
}

/// The size of the first block to cut from `block` (at most 128 KiB): the start of the
/// first chunk too far from the chunks before it, or the whole block.
pub(crate) fn first_block_size_at(block: &[u8], threshold: CutThreshold) -> usize {
    let mut chunks = block.chunks(CHUNK_BYTES);
    let Some(first_chunk) = chunks.next() else {
        return block.len();
    };
    let mut taken = Fingerprint::from_chunk(first_chunk);
    let mut taken_bytes = first_chunk.len();
    let mut penalty = FIRST_PENALTY;
    for chunk in chunks {
        let next = Fingerprint::from_chunk(chunk);
        if taken.is_far_from(&next, threshold.base() + penalty) {
            return taken_bytes;
        }
        taken.absorb(&next);
        taken_bytes += chunk.len();
        penalty = penalty.saturating_sub(PENALTY_STEP);
    }
    block.len()
}

/// The bytes compared at a full block's borders and middle.
const BORDER_SEGMENT_BYTES: usize = 512;
/// A full block: only these are cut at their borders.
const FULL_BLOCK_BYTES: usize = 128 * 1024;
/// The borders differ when their byte counts' L1 distance, scaled by the segment, reaches
/// `14/16` of the segment's square: the C library's threshold for this cheap split
/// (`zstd_preSplit.c`: base 14 over 16, no penalty).
const BORDER_THRESHOLD_SIXTEENTHS: u64 = 14;
const THRESHOLD_SIXTEENTHS_DIVISOR: u64 = 16;
/// The middle is as far from both borders when the two distances differ by less than a
/// third of the segment's square (the same source).
const BORDER_TIE_DIVISOR: u64 = 3;

/// The byte counts of a segment, on two bytes each: a segment is short, and as many counts are
/// compared at once as fit a register.
fn byte_counts(segment: &[u8]) -> [u16; 256] {
    let mut counts = [0_u16; 256];
    for byte in segment {
        if let Some(count) = counts.get_mut(usize::from(*byte)) {
            *count += 1;
        }
    }
    counts
}

/// The L1 distance of two segments' byte counts, scaled by the segment size (both
/// segments hold `BORDER_SEGMENT_BYTES`, so the scaled distance compares with its square).
fn scaled_distance(first: &[u16; 256], second: &[u16; 256]) -> u64 {
    // At most twice a segment's bytes.
    let mut distance = 0_u16;
    for (first_count, second_count) in first.iter().zip(second) {
        distance += first_count.abs_diff(*second_count);
    }
    u64::from(distance) * BORDER_SEGMENT_BYTES as u64
}

/// The size of the first block to cut from a full block at the fast levels: the byte counts of
/// its first and last 512 bytes; if they differ, of its middle 512 bytes too, and the cut at a
/// quarter, the half or three quarters, on the side of the border the middle differs from. The
/// method is the C library's split of its fastest levels (zstd 1.5.7,
/// `lib/compress/zstd_preSplit.c`, `ZSTD_splitBlock_fromBorders`), written again here: three
/// small counts per 128 KiB, a cost the fast levels can pay, where the chunk walk of
/// [`first_block_size_at`] cost 4.5 instructions per byte. A block shorter than a full one is
/// never cut.
pub(crate) fn border_block_size(block: &[u8]) -> usize {
    let block_bytes = block.len();
    if block_bytes < FULL_BLOCK_BYTES {
        return block_bytes;
    }
    let begin = byte_counts(block.get(..BORDER_SEGMENT_BYTES).unwrap_or_default());
    let end_segment = block
        .get(block_bytes - BORDER_SEGMENT_BYTES..)
        .unwrap_or_default();
    let end = byte_counts(end_segment);
    let segment_square = (BORDER_SEGMENT_BYTES * BORDER_SEGMENT_BYTES) as u64;
    let threshold = segment_square * BORDER_THRESHOLD_SIXTEENTHS / THRESHOLD_SIXTEENTHS_DIVISOR;
    if scaled_distance(&begin, &end) < threshold {
        return block_bytes;
    }
    let middle_start = block_bytes / 2 - BORDER_SEGMENT_BYTES / 2;
    let middle_segment = block
        .get(middle_start..middle_start + BORDER_SEGMENT_BYTES)
        .unwrap_or_default();
    let middle = byte_counts(middle_segment);
    let from_begin = scaled_distance(&begin, &middle);
    let from_end = scaled_distance(&end, &middle);
    let quarter = block_bytes / 4;
    if from_begin.abs_diff(from_end) < segment_square / BORDER_TIE_DIVISOR {
        return 2 * quarter;
    }
    if from_begin > from_end {
        quarter
    } else {
        3 * quarter
    }
}

/// Block boundaries from the content.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod tests {
    use super::{CHUNK_BYTES, CutThreshold, first_block_size, first_block_size_at};
    use crate::decode::decompress;
    use crate::encode::{ChecksumOption, CompressionLevel, EncoderOptions, compress};
    use crate::limits::{DecoderLimits, REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES};

    const FULL_BLOCK_BYTES: usize = 128 * 1024;
    const HALF_BLOCK_BYTES: usize = FULL_BLOCK_BYTES / 2;
    const TEST_OUTPUT_LIMIT_BYTES: u64 = 1 << 24;

    /// `SplitMix64`'s output function (Steele, Lea, Flood, OOPSLA 2014): well-mixed words.
    fn split_mix(index: u64) -> u64 {
        let mut mixed = index.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^ (mixed >> 31)
    }

    fn random_bytes(length: usize, seed: u64) -> Vec<u8> {
        (0..length)
            .map(|index| split_mix(seed * 1_000_003 + index as u64).to_le_bytes()[0])
            .collect()
    }

    /// Text-like bytes: lower-case letters and spaces drawn with a skew.
    fn text_bytes(length: usize, seed: u64) -> Vec<u8> {
        (0..length)
            .map(|index| {
                let draw = split_mix(seed * 1_000_003 + index as u64) % 64;
                if draw < 12 {
                    b' '
                } else {
                    b'a' + u8::try_from(draw % 13).unwrap()
                }
            })
            .collect()
    }

    /// Half a block of text, then half a block of random bytes, then more random bytes.
    fn mixed_input() -> Vec<u8> {
        let mut input = text_bytes(HALF_BLOCK_BYTES, 1);
        input.extend(random_bytes(HALF_BLOCK_BYTES + FULL_BLOCK_BYTES, 2));
        input
    }

    fn frame_at(input: &[u8], level: u8) -> Vec<u8> {
        let options = EncoderOptions {
            level: CompressionLevel::new(i32::from(level)).unwrap(),
            checksum: ChecksumOption::Omitted,
        };
        compress(input, &options)
    }

    /// The regenerated size of each block of one of our frames (single segment, content
    /// size on 4 bytes: inputs of 64 KiB to 4 GiB).
    fn block_sizes(frame: &[u8]) -> Vec<usize> {
        let mut position = 4 + 1 + 4;
        let mut sizes = Vec::new();
        loop {
            let header =
                u32::from_le_bytes([frame[position], frame[position + 1], frame[position + 2], 0]);
            let block_type = (header >> 1) & 3;
            let size = (header >> 3) as usize;
            let content_bytes = if block_type == 1 { 1 } else { size };
            let regenerated = if block_type == 2 { 0 } else { size };
            sizes.push(regenerated);
            position += 3 + content_bytes;
            if header & 1 == 1 {
                return sizes;
            }
        }
    }

    #[test]
    fn passing_a_block_whose_content_changes_is_cut_at_the_change() {
        let input = mixed_input();
        assert_eq!(
            first_block_size(&input[..FULL_BLOCK_BYTES]),
            HALF_BLOCK_BYTES
        );
    }

    #[test]
    fn breaking_a_block_of_one_chunk_or_less_is_never_cut() {
        let input = mixed_input();
        for length in [0, 1, CHUNK_BYTES - 1, CHUNK_BYTES] {
            assert_eq!(first_block_size(&input[..length]), length);
        }
    }

    /// Records of one layout, as transaction outputs repeat theirs, and text: blocks of one
    /// kind of content are not cut. (Near-random bytes may be cut anywhere: 357 sampled pairs
    /// per chunk over 256 bins differ by chance; such blocks are stored raw, and a cut costs a
    /// 3-byte header.)
    #[test]
    fn neutral_a_block_of_one_kind_of_content_is_not_cut() {
        let mut records = Vec::new();
        for index in 0..=u64::try_from(FULL_BLOCK_BYTES / 40).unwrap() {
            records.extend_from_slice(b"\x76\xa9\x14template-of-a-script!");
            records.extend_from_slice(&(index % 97).to_le_bytes());
            records.extend_from_slice(&index.to_be_bytes());
        }
        assert_eq!(
            first_block_size(&records[..FULL_BLOCK_BYTES]),
            FULL_BLOCK_BYTES
        );
        let text = text_bytes(FULL_BLOCK_BYTES, 4);
        assert_eq!(first_block_size(&text), FULL_BLOCK_BYTES);
    }

    /// The coarse threshold asks for a larger distance at every chunk: it never cuts before
    /// the sensitive one, and still cuts between text and random bytes.
    #[test]
    fn derived_the_coarse_threshold_never_cuts_first() {
        let input = mixed_input();
        assert_eq!(
            first_block_size_at(&input[..FULL_BLOCK_BYTES], CutThreshold::Coarse),
            HALF_BLOCK_BYTES
        );
        for start in (0..input.len()).step_by(3_001) {
            let end = (start + FULL_BLOCK_BYTES).min(input.len());
            let sensitive = first_block_size_at(&input[start..end], CutThreshold::Sensitive);
            let coarse = first_block_size_at(&input[start..end], CutThreshold::Coarse);
            assert!(coarse >= sensitive, "from {start}: {coarse} < {sensitive}");
        }
    }

    #[test]
    fn inverse_a_frame_cut_at_content_changes_decodes_back() {
        let input = mixed_input();
        let frame = frame_at(&input, 3);
        let limits = DecoderLimits::new(
            REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES,
            TEST_OUTPUT_LIMIT_BYTES,
        );
        assert_eq!(decompress(&frame, &limits, None).unwrap(), input);
    }

    /// Level 3 ends its first block where the text ends; level 1 keeps full blocks. The
    /// compressed text block has no regenerated size in its header: its size is the
    /// input minus the raw blocks after it (the random bytes, however they are cut).
    #[test]
    fn derived_level_three_cuts_where_the_content_changes_and_level_one_does_not() {
        let input = mixed_input();
        let level_one = block_sizes(&frame_at(&input, 1));
        assert_eq!(level_one.len(), 2);
        let level_three = block_sizes(&frame_at(&input, 3));
        assert!(level_three.len() >= 3, "{level_three:?}");
        let raw_bytes_after_the_text: usize = level_three[1..].iter().sum();
        assert_eq!(raw_bytes_after_the_text, input.len() - HALF_BLOCK_BYTES);
    }
}

/// The fast levels' cut at a full block's borders.
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod border_tests {
    use super::{FULL_BLOCK_BYTES, border_block_size};
    use crate::decode::decompress;
    use crate::encode::{ChecksumOption, CompressionLevel, EncoderOptions, compress};
    use crate::limits::{DecoderLimits, REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES};

    const QUARTER_BYTES: usize = FULL_BLOCK_BYTES / 4;
    const TEST_OUTPUT_LIMIT_BYTES: u64 = 1 << 24;

    /// `SplitMix64`'s output function (Steele, Lea, Flood, OOPSLA 2014).
    fn split_mix(index: u64) -> u64 {
        let mut mixed = index.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^ (mixed >> 31)
    }

    fn random_bytes(length: usize, seed: u64) -> Vec<u8> {
        (0..length)
            .map(|index| split_mix(seed * 1_000_003 + index as u64).to_le_bytes()[0])
            .collect()
    }

    /// Lower-case letters and spaces.
    fn text_bytes(length: usize, seed: u64) -> Vec<u8> {
        (0..length)
            .map(|index| {
                let draw = split_mix(seed * 1_000_003 + index as u64) % 64;
                if draw < 12 {
                    b' '
                } else {
                    b'a' + u8::try_from(draw % 13).unwrap()
                }
            })
            .collect()
    }

    /// `text_quarters` quarters of text, then random bytes up to a full block.
    fn text_then_random(text_quarters: usize) -> Vec<u8> {
        let mut block = text_bytes(text_quarters * QUARTER_BYTES, 1);
        block.extend(random_bytes(FULL_BLOCK_BYTES - block.len(), 2));
        block
    }

    #[test]
    fn passing_a_block_is_cut_on_the_side_its_middle_differs_from() {
        assert_eq!(border_block_size(&text_then_random(1)), QUARTER_BYTES);
        assert_eq!(border_block_size(&text_then_random(3)), 3 * QUARTER_BYTES);
    }

    #[test]
    fn breaking_a_block_shorter_than_a_full_one_is_never_cut() {
        let block = text_then_random(2);
        for length in [0, 1, 4_096, FULL_BLOCK_BYTES - 1] {
            assert_eq!(border_block_size(&block[..length]), length);
        }
    }

    /// Borders of one kind of content: no cut, whatever the middle holds.
    #[test]
    fn neutral_a_block_whose_borders_agree_is_kept_whole() {
        let text = text_bytes(FULL_BLOCK_BYTES, 3);
        assert_eq!(border_block_size(&text), FULL_BLOCK_BYTES);
        let mut text_around_random = text.clone();
        text_around_random[QUARTER_BYTES..3 * QUARTER_BYTES]
            .copy_from_slice(&random_bytes(2 * QUARTER_BYTES, 4));
        assert_eq!(border_block_size(&text_around_random), FULL_BLOCK_BYTES);
    }

    /// Level 1 cuts the second block of text then random bytes, never the first, and the
    /// frame decodes back.
    #[test]
    fn inverse_a_frame_cut_at_its_borders_decodes_back() {
        let mut input = text_then_random(1);
        input.extend(text_then_random(1));
        let options = EncoderOptions {
            level: CompressionLevel::new(1).unwrap(),
            checksum: ChecksumOption::Omitted,
        };
        let frame = compress(&input, &options);
        let limits = DecoderLimits::new(
            REFERENCE_DEFAULT_WINDOW_LIMIT_BYTES,
            TEST_OUTPUT_LIMIT_BYTES,
        );
        assert_eq!(decompress(&frame, &limits, None).unwrap(), input);
    }

    /// Whatever the content, the cut is a quarter, the half, three quarters or the whole.
    #[test]
    fn derived_the_cut_is_always_a_quarter_boundary_or_the_whole_block() {
        for seed in 0..12 {
            let mut block = random_bytes(FULL_BLOCK_BYTES, seed);
            let text_start = usize::try_from(split_mix(seed) % 4).unwrap() * QUARTER_BYTES;
            block[text_start..text_start + QUARTER_BYTES]
                .copy_from_slice(&text_bytes(QUARTER_BYTES, seed));
            let cut = border_block_size(&block);
            assert!(
                [
                    QUARTER_BYTES,
                    2 * QUARTER_BYTES,
                    3 * QUARTER_BYTES,
                    FULL_BLOCK_BYTES
                ]
                .contains(&cut),
                "seed {seed}: {cut}"
            );
        }
    }
}
