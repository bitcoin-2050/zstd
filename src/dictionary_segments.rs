// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! COVER's segment selection (Liao, Petri, Moffat and Wirth, "Effective Construction of
//! Relative Lempel-Ziv Dictionaries", WWW 2016, section 3, Algorithm 4).
//!
//! The training bytes are cut into epochs, as many as segments fit the content. Each
//! epoch gives its best segment: the one whose distinct d-mers have the highest total
//! frequency (their l1 norm; a d-mer met twice in a segment counts once). The d-mers of a
//! chosen segment are then covered: their frequency becomes zero, so that later segments
//! are scored on what the dictionary does not hold yet. The epochs are visited in a fixed
//! shuffled order, the paper's better order ("Epoch Access Order", Table 2: random order
//! compresses better than sequential), the shuffle fixed so that the result depends on
//! the samples only.
//!
//! Each segment is scored in constant time from the previous one: the window slides by
//! one position, adding the d-mer that enters and removing the one that leaves, with a
//! count per key so that a d-mer adds its frequency when it first enters the window and
//! removes it when its last copy leaves.

use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

use crate::dictionary_dmers::{DmerKeys, split_mix};

/// The passes over the epochs: one fills the content when every segment keeps its full
/// size; segments shortened by the trimming leave room that a second pass fills. Past a
/// few passes what is left scores little, and each pass costs a scan of the samples.
const LARGEST_SELECTION_PASSES: usize = 4;

/// What a selection is asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::struct_field_names,
    reason = "each size carries its unit in its name, by the project's naming rule"
)]
pub(crate) struct SegmentParameters {
    /// `k`: the bytes of a segment.
    pub(crate) segment_bytes: usize,
    /// `d`: the bytes of a d-mer (at most `segment_bytes`).
    pub(crate) dmer_bytes: usize,
    /// The most bytes of content to select.
    pub(crate) content_bytes: usize,
}

/// A segment chosen from the training bytes, and its score when it was chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Segment {
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) score: u64,
}

impl Segment {
    fn byte_count(&self) -> usize {
        self.end - self.start
    }
}

/// The content selected from `bytes`: the chosen segments, the best last (nearest the
/// data a frame compresses, where offsets cost least), cut from the front to
/// `content_bytes`. `frequencies` ends with the chosen d-mers covered.
pub(crate) fn select_content(
    bytes: &[u8],
    dmers: &impl DmerKeys,
    frequencies: &mut [u32],
    parameters: SegmentParameters,
) -> Vec<u8> {
    let segments = select_segments(bytes.len(), dmers, frequencies, parameters);
    assemble_content(bytes, &segments, parameters.content_bytes)
}

/// The segments of every epoch, pass after pass, until the content is full or a pass
/// finds nothing left to cover.
pub(crate) fn select_segments(
    total_bytes: usize,
    dmers: &impl DmerKeys,
    frequencies: &mut [u32],
    parameters: SegmentParameters,
) -> Vec<Segment> {
    let epochs = epoch_ranges(total_bytes, parameters);
    let mut window = SegmentWindow::new(dmers.key_count());
    let mut segments = Vec::new();
    let mut selected_bytes: usize = 0;
    for _ in 0..LARGEST_SELECTION_PASSES {
        let segments_before_pass = segments.len();
        for epoch in &epochs {
            if selected_bytes >= parameters.content_bytes {
                return segments;
            }
            let search = EpochSearch {
                dmers,
                frequencies,
                parameters,
            };
            let Some(segment) = search.best_segment(epoch.clone(), &mut window) else {
                continue;
            };
            cover(dmers, frequencies, segment, parameters.dmer_bytes);
            selected_bytes = selected_bytes.saturating_add(segment.byte_count());
            segments.push(segment);
        }
        if segments.len() == segments_before_pass {
            break;
        }
    }
    segments
}

/// The epochs: as many as segments fit the content (at least one, and no more than
/// segments fit the bytes), of equal size but the last, which takes the remainder; in a
/// fixed shuffled order.
fn epoch_ranges(total_bytes: usize, parameters: SegmentParameters) -> Vec<Range<usize>> {
    let segment_bytes = parameters.segment_bytes.max(1);
    let segments_in_content = parameters.content_bytes / segment_bytes;
    let segments_in_bytes = total_bytes / segment_bytes;
    let epoch_count = segments_in_content.min(segments_in_bytes).max(1);
    let epoch_bytes = total_bytes / epoch_count;
    let mut epochs = Vec::with_capacity(epoch_count);
    for index in 0..epoch_count {
        let start = index * epoch_bytes;
        let is_last = index + 1 == epoch_count;
        let end = if is_last {
            total_bytes
        } else {
            start + epoch_bytes
        };
        epochs.push(start..end);
    }
    epochs.sort_by_key(|epoch| {
        (
            split_mix(u64::try_from(epoch.start).unwrap_or(0)),
            epoch.start,
        )
    });
    epochs
}

/// The d-mers in the segment being scored: how many copies of each key, and the total
/// frequency of the keys present.
struct SegmentWindow {
    copies: Vec<u32>,
    score: u64,
}

impl SegmentWindow {
    fn new(key_count: usize) -> SegmentWindow {
        SegmentWindow {
            copies: vec![0; key_count],
            score: 0,
        }
    }

    fn add(&mut self, key: Option<usize>, frequencies: &[u32]) {
        let Some(key) = key else {
            return;
        };
        let Some(copies) = self.copies.get_mut(key) else {
            return;
        };
        if *copies == 0 {
            let frequency = frequencies.get(key).copied().unwrap_or(0);
            self.score += u64::from(frequency);
        }
        *copies += 1;
    }

    fn remove(&mut self, key: Option<usize>, frequencies: &[u32]) {
        let Some(key) = key else {
            return;
        };
        let Some(copies) = self.copies.get_mut(key) else {
            return;
        };
        *copies = copies.saturating_sub(1);
        if *copies == 0 {
            let frequency = frequencies.get(key).copied().unwrap_or(0);
            self.score = self.score.saturating_sub(u64::from(frequency));
        }
    }
}

/// The search of one epoch's best segment.
struct EpochSearch<'search, Keys: DmerKeys> {
    dmers: &'search Keys,
    frequencies: &'search [u32],
    parameters: SegmentParameters,
}

impl<Keys: DmerKeys> EpochSearch<'_, Keys> {
    /// The highest-scoring segment of `epoch` (the first on a tie), trimmed of the
    /// d-mers worth nothing at its ends; none when every segment scores zero. `window`
    /// is left empty.
    fn best_segment(&self, epoch: Range<usize>, window: &mut SegmentWindow) -> Option<Segment> {
        let segment_bytes = self.parameters.segment_bytes.min(epoch.len());
        let dmers_per_segment = segment_bytes.checked_sub(self.parameters.dmer_bytes)? + 1;
        let last_start = epoch.end - segment_bytes;
        for position in epoch.start..epoch.start + dmers_per_segment {
            window.add(self.dmers.key_at(position), self.frequencies);
        }
        let mut best_score = window.score;
        let mut best_start = epoch.start;
        for start in epoch.start + 1..=last_start {
            window.remove(self.dmers.key_at(start - 1), self.frequencies);
            let entering = start + dmers_per_segment - 1;
            window.add(self.dmers.key_at(entering), self.frequencies);
            if window.score > best_score {
                best_score = window.score;
                best_start = start;
            }
        }
        for position in last_start..last_start + dmers_per_segment {
            window.remove(self.dmers.key_at(position), self.frequencies);
        }
        if best_score == 0 {
            return None;
        }
        Some(self.trimmed(best_start, dmers_per_segment, best_score))
    }

    /// The segment of `dmer_count` d-mers from `start`, without its leading and trailing
    /// d-mers of frequency zero (at least one d-mer is worth something: the score is not
    /// zero).
    fn trimmed(&self, start: usize, dmer_count: usize, score: u64) -> Segment {
        let dmer_starts = start..start + dmer_count;
        let is_worth = |position: &usize| self.frequency_at(*position) > 0;
        let first_worth = dmer_starts.clone().find(is_worth).unwrap_or(start);
        let last_worth = dmer_starts.rev().find(is_worth).unwrap_or(start);
        Segment {
            start: first_worth,
            end: last_worth + self.parameters.dmer_bytes,
            score,
        }
    }

    fn frequency_at(&self, position: usize) -> u32 {
        let Some(key) = self.dmers.key_at(position) else {
            return 0;
        };
        self.frequencies.get(key).copied().unwrap_or(0)
    }
}

/// Sets the frequency of every d-mer of `segment` to zero.
fn cover(dmers: &impl DmerKeys, frequencies: &mut [u32], segment: Segment, dmer_bytes: usize) {
    let dmer_starts_end = (segment.end + 1).saturating_sub(dmer_bytes);
    for position in segment.start..dmer_starts_end {
        let Some(key) = dmers.key_at(position) else {
            continue;
        };
        if let Some(frequency) = frequencies.get_mut(key) {
            *frequency = 0;
        }
    }
}

/// The segments' bytes, by increasing score (on a tie, by position), the content cut
/// from its front to `content_bytes`.
fn assemble_content(bytes: &[u8], segments: &[Segment], content_bytes: usize) -> Vec<u8> {
    let mut ordered = segments.to_vec();
    ordered.sort_by_key(|segment| (segment.score, segment.start));
    let mut content = Vec::new();
    for segment in &ordered {
        content.extend_from_slice(bytes.get(segment.start..segment.end).unwrap_or_default());
    }
    let excess_bytes = content.len().saturating_sub(content_bytes);
    content.drain(..excess_bytes);
    content
}

#[cfg(test)]
mod tests {
    use super::{
        Segment, SegmentParameters, SegmentWindow, assemble_content, epoch_ranges, select_segments,
    };
    use crate::dictionary_dmers::{DmerStarts, ExactDmers, sample_frequencies};

    fn parameters(
        segment_bytes: usize,
        dmer_bytes: usize,
        content_bytes: usize,
    ) -> SegmentParameters {
        SegmentParameters {
            segment_bytes,
            dmer_bytes,
            content_bytes,
        }
    }

    #[test]
    fn passing_the_phrase_shared_by_the_samples_is_the_segment_chosen() {
        let mut bytes = Vec::new();
        let mut sample_ends = Vec::new();
        for index in 0..50_u32 {
            bytes.extend_from_slice(format!("noise{index:03}#").as_bytes());
            bytes.extend_from_slice(b"the shared phrase|");
            sample_ends.push(bytes.len());
        }
        let starts = DmerStarts::new(bytes.len(), &sample_ends, 6);
        let dmers = ExactDmers::number(&bytes, &starts, 6);
        let mut frequencies = sample_frequencies(&dmers, &sample_ends, 1);
        let segments =
            select_segments(bytes.len(), &dmers, &mut frequencies, parameters(18, 6, 18));
        let first = segments.first().unwrap();
        let chosen = String::from_utf8_lossy(&bytes[first.start..first.end]);
        assert!(chosen.contains("shared phrase"), "{chosen}");
    }

    #[test]
    fn breaking_a_segment_is_never_chosen_twice_once_covered() {
        let bytes = b"abcdefgh".repeat(64);
        let starts = DmerStarts::new(bytes.len(), &[bytes.len()], 6);
        let dmers = ExactDmers::number(&bytes, &starts, 6);
        let mut frequencies = sample_frequencies(&dmers, &[bytes.len()], 1);
        let segments = select_segments(
            bytes.len(),
            &dmers,
            &mut frequencies,
            parameters(16, 6, 256),
        );
        // Eight distinct d-mers: once one segment holds them all, nothing scores.
        assert_eq!(segments.len(), 1);
        assert!(frequencies.iter().all(|frequency| *frequency == 0));
    }

    #[test]
    fn neutral_an_empty_window_scores_zero_after_add_and_remove() {
        let frequencies = [5, 7];
        let mut window = SegmentWindow::new(2);
        window.add(Some(0), &frequencies);
        window.add(Some(0), &frequencies);
        window.add(Some(1), &frequencies);
        assert_eq!(window.score, 12);
        window.remove(Some(0), &frequencies);
        assert_eq!(window.score, 12);
        window.remove(Some(0), &frequencies);
        window.remove(Some(1), &frequencies);
        window.add(None, &frequencies);
        assert_eq!(window.score, 0);
        assert_eq!(window.copies, vec![0, 0]);
    }

    #[test]
    fn inverse_assembly_puts_the_best_segment_last_and_cuts_the_front() {
        let bytes = b"AAAABBBBCCCC";
        let segments = [
            Segment {
                start: 0,
                end: 4,
                score: 9,
            },
            Segment {
                start: 4,
                end: 8,
                score: 1,
            },
            Segment {
                start: 8,
                end: 12,
                score: 5,
            },
        ];
        assert_eq!(assemble_content(bytes, &segments, 12), b"BBBBCCCCAAAA");
        assert_eq!(assemble_content(bytes, &segments, 6), b"CCAAAA");
    }

    #[test]
    fn derived_epochs_cover_the_bytes_once_in_a_fixed_order() {
        let epochs = epoch_ranges(1_000, parameters(50, 8, 400));
        assert_eq!(epochs.len(), 8);
        let mut sorted = epochs.clone();
        sorted.sort_by_key(|epoch| epoch.start);
        let mut next_start = 0;
        for epoch in &sorted {
            assert_eq!(epoch.start, next_start);
            next_start = epoch.end;
        }
        assert_eq!(next_start, 1_000);
        assert_ne!(epochs, sorted, "the order is shuffled");
        assert_eq!(epochs, epoch_ranges(1_000, parameters(50, 8, 400)));
    }
}
