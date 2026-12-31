// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! The four Huffman streams of a literals section, each read by two lanes at once, for x86-64
//! processors with BMI2.
//!
//! In a stream each symbol waits for the length of the one before it: four streams keep a processor
//! with cheap shifts waiting. A second lane starts further on in each, at a bit that is only a guess.
//! Huffman codes put themselves right: after a few symbols the lane is on the bounds of the true ones,
//! and stays there. The first lane decodes up to where the second started, and a little more: the place
//! where it ends is found among the bounds of the second, whose symbols count from there on.
//!
//! Nothing is taken on trust: a lane that is not met is thrown away, and a section whose four streams do
//! not end exactly at their first bit is left to the usual decoder, which says why.

use crate::huffman::{FOUR_STREAMS, LARGEST_SYMBOL_COUNT, TABLE_ROWS};

const LANES: usize = 2 * FOUR_STREAMS;
/// The symbols a lane decodes in a round, at most: the eight stay in the first cache with the rows.
const STAGE_BYTES: usize = 1280;
/// The rows are indexed by the next 11 bits: five codes are within one load.
pub(crate) const PEEK_BITS: u32 = 11;
const SYMBOLS_PER_LOAD: usize = 5;
const LOAD_BYTES: usize = 8;
const BITS_PER_BYTE: usize = 8;
/// Fewer symbols left in a stream are not shared out: the margin would be most of them.
const FEWEST_TO_SHARE: usize = 160;
/// Rounds where a second lane was not met, before the streams are no longer shared out.
const MOST_WASTED_ROUNDS: usize = 3;
/// How far the second lane starts before where the first should end: so many symbols, and one in
/// [`MARGIN_DIVISOR`] of what they decode, for codes longer or shorter than those of the stream so far.
const LEAST_MARGIN: usize = 24;
const MARGIN_DIVISOR: usize = 32;

type Rows = [u16; TABLE_ROWS];
type CodeLengths = [u8; LARGEST_SYMBOL_COUNT];
type Stages = [[u8; STAGE_BYTES]; LANES];

/// Decodes as many symbols of each lane as asked for, a multiple of five, from its bit of the section
/// downwards. Those read in the first eight bytes of the section mean nothing; the place of a lane is
/// always less by the bits of the symbols it decoded, and wraps.
pub(crate) type DecodeLanes = fn(&Rows, &[u8], &mut [u32; LANES], &mut Stages, usize);

/// The four streams of a section.
pub(crate) struct SharedStreams<'section> {
    pub(crate) rows: &'section Rows,
    /// The bits of each symbol's code.
    pub(crate) code_lengths: &'section CodeLengths,
    /// The whole section, from its header.
    pub(crate) section: &'section [u8],
    /// Where the streams start in it, then where the last one ends.
    pub(crate) bounds: [usize; FOUR_STREAMS + 1],
}

/// Where the decoding of a stream stands.
struct StreamPlace<'literals> {
    segment: &'literals mut [u8],
    written_bytes: usize,
    /// The bits of the section below the next one to read.
    unread_bits: u32,
    /// Those below the stream's first one.
    first_bit: u32,
}

impl<'literals> StreamPlace<'literals> {
    /// The stream that ends `section` below its end mark. `None` without a mark, or too near the start
    /// of the section for whole loads down to its first bit.
    fn at_end(
        section: &[u8],
        (start, end): (usize, usize),
        segment: &'literals mut [u8],
    ) -> Option<StreamPlace<'literals>> {
        let last_byte = *section.get(start..end)?.last()?;
        if last_byte == 0 || start < LOAD_BYTES {
            return None;
        }
        let end_bit = u32::try_from(end * BITS_PER_BYTE).ok()?;
        Some(StreamPlace {
            segment,
            written_bytes: 0,
            unread_bits: end_bit - last_byte.leading_zeros() - 1,
            first_bit: u32::try_from(start * BITS_PER_BYTE).ok()?,
        })
    }

    fn left(&self) -> usize {
        self.segment.len() - self.written_bytes
    }

    /// Takes `symbols`, or as many as are left, from a lane that stands at `lane_end` after them all.
    fn take(&mut self, symbols: &[u8], lane_end: u32, code_lengths: &CodeLengths) -> Option<()> {
        let (taken, too_many) = symbols.split_at(symbols.len().min(self.left()));
        let end = self.written_bytes + taken.len();
        self.segment
            .get_mut(self.written_bytes..end)?
            .copy_from_slice(taken);
        self.written_bytes = end;
        let bits_given_back = too_many
            .iter()
            .fold(0, |bits, symbol| bits + length_of(*symbol, code_lengths));
        self.unread_bits = lane_end.wrapping_add(bits_given_back);
        Some(())
    }
}

fn length_of(symbol: u8, code_lengths: &CodeLengths) -> u32 {
    let length = code_lengths.get(usize::from(symbol));
    u32::from(length.copied().unwrap_or(0))
}

/// What the lanes of a round do.
#[derive(Clone, Copy)]
struct Round {
    /// Symbols each lane decodes.
    symbol_count: usize,
    /// Symbols from the first lane's start to the second's, about; `None` when only the first counts.
    symbols_ahead: Option<usize>,
}

impl Round {
    fn next(streams: &[StreamPlace<'_>; FOUR_STREAMS], wasted_rounds: usize) -> Round {
        let left = || streams.iter().map(StreamPlace::left);
        let most_left = left().max().unwrap_or(0);
        let fewest_left = left().min().unwrap_or(0);
        let is_shared = fewest_left >= FEWEST_TO_SHARE && wasted_rounds < MOST_WASTED_ROUNDS;
        // Half of what is left, less what keeps the second lane from the end of its stream.
        let wanted = if is_shared {
            fewest_left / 2 - fewest_left / 64 - 10
        } else {
            most_left
        };
        let symbol_count = wanted.next_multiple_of(SYMBOLS_PER_LOAD).min(STAGE_BYTES);
        let margin = LEAST_MARGIN + symbol_count / MARGIN_DIVISOR;
        Round {
            symbol_count,
            symbols_ahead: is_shared.then(|| symbol_count.saturating_sub(margin)),
        }
    }

    /// Where the lanes start: the first of each stream, then the second of each.
    fn starts(self, streams: &[StreamPlace<'_>; FOUR_STREAMS]) -> Option<[u32; LANES]> {
        let mut starts = [0; LANES];
        let (first_lanes, second_lanes) = starts.split_at_mut(FOUR_STREAMS);
        for ((first, second), stream) in first_lanes.iter_mut().zip(second_lanes).zip(streams) {
            let bits_left = u64::from(stream.unread_bits.checked_sub(stream.first_bit)?);
            let ahead = u64::try_from(self.symbols_ahead.unwrap_or(0)).ok()?;
            let symbols_left = u64::try_from(stream.left().max(1)).ok()?;
            *first = stream.unread_bits;
            *second = first.checked_sub(u32::try_from(bits_left * ahead / symbols_left).ok()?)?;
        }
        Some(starts)
    }
}

impl SharedStreams<'_> {
    /// Decodes the four streams into `literals`, `segment_bytes` each but the last. `None` for a section
    /// to leave to the usual decoder, with the literals in any state.
    pub(crate) fn decode(
        &self,
        decode_lanes: DecodeLanes,
        literals: &mut [u8],
        segment_bytes: usize,
    ) -> Option<()> {
        let mut streams = self.streams(literals, segment_bytes)?;
        let mut stages = [[0; STAGE_BYTES]; LANES];
        let mut wasted_rounds = 0;
        while streams.iter().any(|stream| stream.left() > 0) {
            let round = Round::next(&streams, wasted_rounds);
            let starts = round.starts(&streams)?;
            let mut ends = starts;
            decode_lanes(
                self.rows,
                self.section,
                &mut ends,
                &mut stages,
                round.symbol_count,
            );
            let met_count = self.take_round(&mut streams, round, &stages, [starts, ends])?;
            let is_wasted = round.symbols_ahead.is_some() && met_count < FOUR_STREAMS;
            wasted_rounds += usize::from(is_wasted);
        }
        let ends_exactly = |stream: &StreamPlace<'_>| stream.unread_bits == stream.first_bit;
        streams.iter().all(ends_exactly).then_some(())
    }

    fn streams<'literals>(
        &self,
        literals: &'literals mut [u8],
        segment_bytes: usize,
    ) -> Option<[StreamPlace<'literals>; FOUR_STREAMS]> {
        let [first, second, third, fourth, end] = self.bounds;
        let (first_segment, rest) = literals.split_at_mut_checked(segment_bytes)?;
        let (second_segment, rest) = rest.split_at_mut_checked(segment_bytes)?;
        let (third_segment, fourth_segment) = rest.split_at_mut_checked(segment_bytes)?;
        Some([
            StreamPlace::at_end(self.section, (first, second), first_segment)?,
            StreamPlace::at_end(self.section, (second, third), second_segment)?,
            StreamPlace::at_end(self.section, (third, fourth), third_segment)?,
            StreamPlace::at_end(self.section, (fourth, end), fourth_segment)?,
        ])
    }

    /// Takes the symbols of the first lanes, and those of the second ones that they meet; returns how
    /// many are met.
    fn take_round(
        &self,
        streams: &mut [StreamPlace<'_>; FOUR_STREAMS],
        round: Round,
        stages: &Stages,
        [starts, ends]: [[u32; LANES]; 2],
    ) -> Option<usize> {
        let (first_stages, second_stages) = stages.split_at(FOUR_STREAMS);
        let (first_ends, second_ends) = ends.split_at(FOUR_STREAMS);
        let first_lanes = first_stages.iter().zip(first_ends);
        for (stream, (stage, end)) in streams.iter_mut().zip(first_lanes) {
            stream.take(stage.get(..round.symbol_count)?, *end, self.code_lengths)?;
        }
        if round.symbols_ahead.is_none() {
            return Some(0);
        }
        let second_starts = starts.iter().skip(FOUR_STREAMS);
        let second_lanes = second_stages.iter().zip(second_starts.zip(second_ends));
        let mut met_count = 0;
        for (stream, (stage, (start, end))) in streams.iter_mut().zip(second_lanes) {
            let symbols = stage.get(..round.symbol_count)?;
            if let Some(met) = self.symbols_from(symbols, *start, stream.unread_bits) {
                stream.take(met, *end, self.code_lengths)?;
                met_count += 1;
            }
        }
        Some(met_count)
    }

    /// The symbols of a lane from the one that starts at `place` on, the first starting at `start`;
    /// `None` if none starts there.
    fn symbols_from<'stage>(
        &self,
        symbols: &'stage [u8],
        start: u32,
        place: u32,
    ) -> Option<&'stage [u8]> {
        let mut unread_bits = start;
        for (index, symbol) in symbols.iter().enumerate() {
            if unread_bits <= place {
                return (unread_bits == place).then(|| symbols.get(index..))?;
            }
            unread_bits = unread_bits.saturating_sub(length_of(*symbol, self.code_lengths));
        }
        None
    }
}

/// The next bits of a lane from the top of its word; under them a one, and under it as many zeros as
/// bits of the load were read: the length of each code need not be counted.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
#[inline]
fn load_marked(section: &[u8], start: u32) -> u64 {
    let start = start as usize;
    let bytes = section.get(start..start + LOAD_BYTES);
    let loaded = bytes.and_then(<[u8]>::first_chunk::<LOAD_BYTES>);
    loaded.map_or(0, |loaded| u64::from_le_bytes(*loaded)) | 1
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "a load has 8 bytes, a byte 8 bits"
)]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
pub(crate) fn decode_lanes_with_bmi2(
    rows: &Rows,
    section: &[u8],
    lanes: &mut [u32; LANES],
    stages: &mut Stages,
    symbol_count: usize,
) {
    const LOADED: u32 = LOAD_BYTES as u32;
    let mut words = [0_u64; LANES];
    let mut starts = [0_u32; LANES];
    for ((bits, start), place) in words.iter_mut().zip(&mut starts).zip(lanes.iter()) {
        let end = place.div_ceil(u8::BITS);
        *start = end.wrapping_sub(LOADED);
        // The bits of the last byte that are above the lane, none when it ends with a byte. A damaged stream can take a lane before
        // the start of the section, where its place goes round: the count is right there too, and nothing is read.
        *bits = load_marked(section, *start) << (place.wrapping_neg() % u8::BITS);
    }
    let mut written = 0;
    while written + SYMBOLS_PER_LOAD <= symbol_count.min(STAGE_BYTES) {
        for symbol_index in written..written + SYMBOLS_PER_LOAD {
            for (bits, stage) in words.iter_mut().zip(stages.iter_mut()) {
                let peeked = (*bits >> (u64::BITS - PEEK_BITS)) as usize;
                let row = rows.get(peeked).copied().unwrap_or(0);
                // A shift reads six bits of its count: those of the code's length.
                *bits = bits.wrapping_shl(u32::from(row));
                let [_, symbol] = row.to_le_bytes();
                if let Some(slot) = stage.get_mut(symbol_index) {
                    *slot = symbol;
                }
            }
        }
        for (bits, start) in words.iter_mut().zip(&mut starts) {
            let read_bits = bits.trailing_zeros();
            *start = start.wrapping_sub(read_bits / u8::BITS);
            *bits = load_marked(section, *start) << (read_bits % u8::BITS);
        }
        written += SYMBOLS_PER_LOAD;
    }
    for ((place, start), bits) in lanes.iter_mut().zip(starts).zip(words) {
        let end_bit = start.wrapping_add(LOADED).wrapping_mul(u8::BITS);
        *place = end_bit.wrapping_sub(bits.trailing_zeros());
    }
}

/// Two lanes to a stream against the usual decoder, one stream after the other.
#[cfg(all(test, feature = "compress"))]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod tests {
    use super::FOUR_STREAMS;
    use crate::huffman::{
        HuffmanDecodeTable, MOST_LITERALS_OF_NARROW_ROWS, TreeSource, decode_stream, read_tree,
        read_tree_for_literals,
    };
    use crate::huffman_encode::{HuffmanEncodeTable, SYMBOL_COUNT};

    /// More bytes than a load before the first stream, as the headers of a section are.
    const HEADER_BYTES: usize = 11;

    /// A section of four streams and what cuts it.
    struct Section {
        description: Vec<u8>,
        tree: HuffmanDecodeTable,
        bytes: Vec<u8>,
        bounds: [usize; FOUR_STREAMS + 1],
        literals: Vec<u8>,
        segment_bytes: usize,
    }

    /// Bytes drawn with a seed, the low ones far more often than the high: codes of 1 to 11 bits.
    fn skewed(length: usize, seed: u64) -> Vec<u8> {
        let mut state = seed | 1;
        let mut draw = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        (0..length)
            .map(|_| {
                let symbol = (draw() % 200).min(draw() % 200).min(draw() % 200);
                u8::try_from(symbol).unwrap()
            })
            .collect()
    }

    fn section_of(literals: Vec<u8>) -> Section {
        let mut counts = [0_u32; SYMBOL_COUNT];
        for literal in &literals {
            counts[usize::from(*literal)] += 1;
        }
        let encoder = HuffmanEncodeTable::from_counts(&counts);
        let description = encoder.write_description().unwrap();
        let (tree, _) = read_tree(&description, TreeSource::Frame).unwrap();
        let segment_bytes = literals.len().div_ceil(FOUR_STREAMS);
        let mut bytes = vec![0xA5; HEADER_BYTES];
        let mut bounds = [HEADER_BYTES; FOUR_STREAMS + 1];
        for (segment, end) in literals.chunks(segment_bytes).zip(&mut bounds[1..]) {
            bytes.extend(encoder.write_stream(segment));
            *end = bytes.len();
        }
        Section {
            description,
            tree,
            bytes,
            bounds,
            literals,
            segment_bytes,
        }
    }

    impl Section {
        /// Reads the tree as the head of a section of `literal_count` literals does, over the one before.
        fn read_its_tree_for(&mut self, literal_count: usize) {
            let mut tree = Some(self.tree.clone());
            read_tree_for_literals(&self.description, literal_count, &mut tree).unwrap();
            self.tree = tree.unwrap();
        }

        /// What the lanes decode; `None` for a section they leave, as every one is without BMI2.
        fn by_lanes(&self) -> Option<Vec<u8>> {
            let mut decoded = vec![0xEE; self.literals.len()];
            self.tree
                .decode_shared(&self.bytes, self.bounds, &mut decoded, self.segment_bytes)
                .map(|()| decoded)
        }

        /// What the usual decoder decodes; `None` if it refuses a stream.
        fn one_by_one(&self) -> Option<Vec<u8>> {
            let mut decoded = vec![0; self.literals.len()];
            let segments = decoded.chunks_mut(self.segment_bytes);
            for (segment, bound) in segments.zip(self.bounds.windows(2)) {
                let stream = self.bytes.get(bound[0]..bound[1])?;
                decode_stream(&self.tree, stream, segment).ok()?;
            }
            Some(decoded)
        }
    }

    fn has_lanes() -> bool {
        crate::processor::vectors().is_some()
    }

    #[test]
    fn passing_sections_of_every_size_are_decoded_by_the_lanes() {
        for (seed, length) in (1_u64..).zip([800, 801, 802, 803, 2_500, 20_000, 65_536, 131_072]) {
            let section = section_of(skewed(length, seed));
            assert!(section.one_by_one().unwrap() == section.literals);
            match section.by_lanes() {
                Some(decoded) => assert!(decoded == section.literals, "{length}"),
                None => assert!(!has_lanes(), "{length}"),
            }
        }
    }

    /// A bit changed anywhere: what the lanes accept is what the usual decoder accepts, with the same
    /// literals, and they never accept more.
    #[test]
    fn breaking_a_changed_section_is_refused_or_read_as_the_usual_decoder_does() {
        let sound = section_of(skewed(6_000, 7));
        let mut refused_count = 0;
        for changed_bit in (HEADER_BYTES * 8..sound.bytes.len() * 8).step_by(53) {
            let mut section = section_of(sound.literals.clone());
            section.bytes[changed_bit / 8] ^= 1 << (changed_bit % 8);
            match section.by_lanes() {
                Some(decoded) => assert!(section.one_by_one() == Some(decoded), "{changed_bit}"),
                None => refused_count += 1,
            }
        }
        assert!(refused_count > 0);
    }

    #[test]
    fn breaking_bounds_out_of_the_section_or_near_its_start_are_left_to_the_usual_decoder() {
        let mut section = section_of(skewed(4_000, 3));
        let sound_bounds = section.bounds;
        section.bounds[4] = section.bytes.len() + 1;
        assert!(section.by_lanes().is_none());
        section.bounds = sound_bounds;
        section.bounds[0] = 7;
        assert!(section.by_lanes().is_none());
        section.bounds = [HEADER_BYTES; FOUR_STREAMS + 1];
        assert!(section.by_lanes().is_none());
    }

    #[test]
    fn neutral_short_segments_are_left_to_the_usual_decoder() {
        let section = section_of(skewed(4 * 199, 5));
        assert!(section.by_lanes().is_none());
        assert!(section.one_by_one().unwrap() == section.literals);
    }

    /// The tree of a small message, whose list of code lengths would cost more than the lanes give back.
    #[test]
    fn neutral_a_tree_read_for_few_literals_leaves_its_sections_to_the_usual_decoder() {
        let mut section = section_of(skewed(MOST_LITERALS_OF_NARROW_ROWS, 5));
        section.read_its_tree_for(MOST_LITERALS_OF_NARROW_ROWS);
        assert!(section.by_lanes().is_none());
        assert!(section.one_by_one().unwrap() == section.literals);
    }

    /// In the storage of a tree of few literals, then of many, then of few again.
    #[test]
    fn inverse_a_tree_read_again_for_more_literals_goes_back_to_the_lanes() {
        let mut section = section_of(skewed(MOST_LITERALS_OF_NARROW_ROWS + 1, 5));
        for _ in 0..2 {
            section.read_its_tree_for(MOST_LITERALS_OF_NARROW_ROWS);
            assert!(section.by_lanes().is_none());
            section.read_its_tree_for(MOST_LITERALS_OF_NARROW_ROWS + 1);
            assert_eq!(section.by_lanes().is_some(), has_lanes());
            if let Some(decoded) = section.by_lanes() {
                assert!(decoded == section.literals);
            }
        }
    }

    /// Codes of one length: a lane that starts beside their bounds never falls on them. The rounds are
    /// wasted, and the literals are right.
    #[test]
    fn inverse_lanes_that_never_meet_change_nothing_but_the_time() {
        let literals: Vec<u8> = (0..40_000_u32)
            .map(|index| u8::try_from(index.wrapping_mul(2_654_435_761) >> 25).unwrap())
            .collect();
        let section = section_of(literals);
        if let Some(decoded) = section.by_lanes() {
            assert!(decoded == section.literals);
        }
    }

    #[test]
    fn derived_the_lanes_decode_the_same_twice_and_leave_the_section_as_it_was() {
        let section = section_of(skewed(30_000, 9));
        let bytes_before = section.bytes.clone();
        assert_eq!(section.by_lanes(), section.by_lanes());
        assert!(section.bytes == bytes_before);
    }
}
