// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! XXH64, the hash whose low 32 bits are a frame's `Content_Checksum` (RFC 8878,
//! 3.1.1; `Cyan4973/xxHash@2ec67ca doc/xxhash_spec.md`, "XXH64 Algorithm Description").
//!
//! Rewritten from the description of the algorithm, step by step; no code of the xxHash
//! library is used. Checked against checksums written by the C library `zstd` program.

/// The five 64-bit primes of the algorithm (specification, "Overview").
const PRIME_1: u64 = 0x9E37_79B1_85EB_CA87;
const PRIME_2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const PRIME_3: u64 = 0x1656_67B1_9E37_79F9;
const PRIME_4: u64 = 0x85EB_CA77_C2B2_AE63;
const PRIME_5: u64 = 0x27D4_EB2F_1656_67C5;

/// A stripe is 32 bytes: four lanes of 8 bytes, one per accumulator.
const STRIPE_SIZE_BYTES: usize = 32;
const LANE_SIZE_BYTES: usize = 8;
const WORD_SIZE_BYTES: usize = 4;

/// Rotations of the specification, in bits.
const ROUND_ROTATION_BITS: u32 = 31;
const LANE_TAIL_ROTATION_BITS: u32 = 27;
const WORD_TAIL_ROTATION_BITS: u32 = 23;
const BYTE_TAIL_ROTATION_BITS: u32 = 11;
const CONVERGENCE_ROTATIONS_BITS: [u32; 4] = [1, 7, 12, 18];

/// Shifts of the final mix (avalanche), in bits.
const AVALANCHE_SHIFTS_BITS: [u32; 3] = [33, 29, 32];

/// XXH64 of `bytes` with `seed` (zstd uses seed 0).
#[must_use]
pub(crate) fn xxh64(bytes: &[u8], seed: u64) -> u64 {
    let (stripes, tail) = bytes.as_chunks::<STRIPE_SIZE_BYTES>();
    let mut accumulator = if stripes.is_empty() {
        seed.wrapping_add(PRIME_5)
    } else {
        converge_accumulators(&process_stripes(stripes, seed))
    };
    // The length enters the mix modulo 2^64, as the specification's 64-bit arithmetic.
    let length_bytes = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    accumulator = accumulator.wrapping_add(length_bytes);
    accumulator = consume_tail(accumulator, tail);
    avalanche(accumulator)
}

/// Step 1 and step 2: four accumulators, one round per lane of every full stripe.
fn process_stripes(stripes: &[[u8; STRIPE_SIZE_BYTES]], seed: u64) -> [u64; 4] {
    let mut accumulators = initial_accumulators(seed);
    add_stripes(&mut accumulators, stripes);
    accumulators
}

/// Step 1: the four accumulators before the first stripe.
fn initial_accumulators(seed: u64) -> [u64; 4] {
    [
        seed.wrapping_add(PRIME_1).wrapping_add(PRIME_2),
        seed.wrapping_add(PRIME_2),
        seed,
        seed.wrapping_sub(PRIME_1),
    ]
}

/// Step 2: one round per lane of each stripe.
fn add_stripes(accumulators: &mut [u64; 4], stripes: &[[u8; STRIPE_SIZE_BYTES]]) {
    for stripe in stripes {
        let (lanes, _) = stripe.as_chunks::<LANE_SIZE_BYTES>();
        for (accumulator, lane) in accumulators.iter_mut().zip(lanes) {
            *accumulator = round(*accumulator, u64::from_le_bytes(*lane));
        }
    }
}

/// `round(acc, lane)`: add the lane times `PRIME_2`, rotate by 31, multiply by `PRIME_1`.
fn round(accumulator: u64, lane: u64) -> u64 {
    let mixed = accumulator.wrapping_add(lane.wrapping_mul(PRIME_2));
    mixed.rotate_left(ROUND_ROTATION_BITS).wrapping_mul(PRIME_1)
}

/// Step 3: the four accumulators rotated and summed, then each merged in.
fn converge_accumulators(accumulators: &[u64; 4]) -> u64 {
    let mut converged = 0_u64;
    for (accumulator, rotation_bits) in accumulators.iter().zip(CONVERGENCE_ROTATIONS_BITS) {
        converged = converged.wrapping_add(accumulator.rotate_left(rotation_bits));
    }
    for accumulator in accumulators {
        converged = merge_accumulator(converged, *accumulator);
    }
    converged
}

/// `mergeAccumulator(acc, accN)` of the specification.
fn merge_accumulator(converged: u64, accumulator: u64) -> u64 {
    let merged = converged ^ round(0, accumulator);
    merged.wrapping_mul(PRIME_1).wrapping_add(PRIME_4)
}

/// Step 5: the last bytes that do not fill a stripe, by 8, then 4, then 1.
fn consume_tail(accumulator: u64, tail: &[u8]) -> u64 {
    let mut mixed = accumulator;
    let (lanes, after_lanes) = tail.as_chunks::<LANE_SIZE_BYTES>();
    for lane in lanes {
        mixed ^= round(0, u64::from_le_bytes(*lane));
        mixed = mixed
            .rotate_left(LANE_TAIL_ROTATION_BITS)
            .wrapping_mul(PRIME_1)
            .wrapping_add(PRIME_4);
    }
    let (words, last_bytes) = after_lanes.as_chunks::<WORD_SIZE_BYTES>();
    // At most one word remains after the lanes (fewer than 8 bytes are left).
    for word in words {
        mixed ^= u64::from(u32::from_le_bytes(*word)).wrapping_mul(PRIME_1);
        mixed = mixed
            .rotate_left(WORD_TAIL_ROTATION_BITS)
            .wrapping_mul(PRIME_2)
            .wrapping_add(PRIME_3);
    }
    for byte in last_bytes {
        mixed ^= u64::from(*byte).wrapping_mul(PRIME_5);
        mixed = mixed
            .rotate_left(BYTE_TAIL_ROTATION_BITS)
            .wrapping_mul(PRIME_1);
    }
    mixed
}

/// Step 6: the final mix, so that every input bit can reach every output bit.
fn avalanche(accumulator: u64) -> u64 {
    let [first_shift, second_shift, third_shift] = AVALANCHE_SHIFTS_BITS;
    let mut mixed = accumulator ^ (accumulator >> first_shift);
    mixed = mixed.wrapping_mul(PRIME_2);
    mixed ^= mixed >> second_shift;
    mixed = mixed.wrapping_mul(PRIME_3);
    mixed ^ (mixed >> third_shift)
}

/// XXH64 of bytes given in pieces (the streaming reader and writer hash a frame's content
/// as it passes): the same value as [`xxh64`] over the pieces joined, whatever the cuts.
/// The specification describes the algorithm over whole stripes and a tail
/// (`Cyan4973/xxHash@2ec67ca doc/xxhash_spec.md`, steps 1 to 6): a stripe cut by a piece
/// boundary waits in `pending` until it is whole.
#[derive(Debug, Clone)]
pub(crate) struct Xxh64 {
    seed: u64,
    accumulators: [u64; 4],
    pending: [u8; STRIPE_SIZE_BYTES],
    pending_bytes: usize,
    total_bytes: u64,
}

impl Xxh64 {
    /// A hash of nothing yet, with `seed` (zstd uses seed 0).
    #[must_use]
    pub(crate) fn new(seed: u64) -> Xxh64 {
        Xxh64 {
            seed,
            accumulators: initial_accumulators(seed),
            pending: [0; STRIPE_SIZE_BYTES],
            pending_bytes: 0,
            total_bytes: 0,
        }
    }

    /// Adds the next piece.
    pub(crate) fn update(&mut self, bytes: &[u8]) {
        let piece_bytes = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        // Modulo 2^64, as the length enters the mix in the one-shot form.
        self.total_bytes = self.total_bytes.wrapping_add(piece_bytes);
        let after_pending = self.complete_pending_stripe(bytes);
        // A piece too short to complete the waiting stripe has gone into it whole.
        if self.pending_bytes > 0 {
            return;
        }
        let (stripes, tail) = after_pending.as_chunks::<STRIPE_SIZE_BYTES>();
        add_stripes(&mut self.accumulators, stripes);
        if let Some(slot) = self.pending.get_mut(..tail.len()) {
            slot.copy_from_slice(tail);
            self.pending_bytes = tail.len();
        }
    }

    /// Fills the stripe waiting in `pending` from the start of `bytes`, adds it once
    /// whole, and returns the bytes left.
    fn complete_pending_stripe<'bytes>(&mut self, bytes: &'bytes [u8]) -> &'bytes [u8] {
        if self.pending_bytes == 0 {
            return bytes;
        }
        let missing_bytes = STRIPE_SIZE_BYTES - self.pending_bytes;
        let taken_bytes = missing_bytes.min(bytes.len());
        let (taken, rest) = bytes.split_at(taken_bytes);
        let pending_end = self.pending_bytes + taken_bytes;
        if let Some(slot) = self.pending.get_mut(self.pending_bytes..pending_end) {
            slot.copy_from_slice(taken);
        }
        self.pending_bytes = pending_end;
        if self.pending_bytes == STRIPE_SIZE_BYTES {
            add_stripes(&mut self.accumulators, &[self.pending]);
            self.pending_bytes = 0;
        }
        rest
    }

    /// The hash of every piece given so far (the hasher can still take more).
    #[must_use]
    pub(crate) fn digest(&self) -> u64 {
        let stripe_bytes = u64::try_from(STRIPE_SIZE_BYTES).unwrap_or(u64::MAX);
        let has_whole_stripe = self.total_bytes >= stripe_bytes;
        let mut accumulator = if has_whole_stripe {
            converge_accumulators(&self.accumulators)
        } else {
            self.seed.wrapping_add(PRIME_5)
        };
        accumulator = accumulator.wrapping_add(self.total_bytes);
        let tail = self.pending.get(..self.pending_bytes).unwrap_or_default();
        accumulator = consume_tail(accumulator, tail);
        avalanche(accumulator)
    }
}

/// The hash of pieces is the hash of the whole (the streaming reader and writer rely on
/// it for the frames' checksums).
#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a failure is the test failure, with its location"
)]
mod piecewise_tests {
    use super::{STRIPE_SIZE_BYTES, Xxh64, xxh64};

    fn bytes_of_length(length: usize) -> Vec<u8> {
        (0..length)
            .map(|index| u8::try_from((index * 131 + 7) % 251).unwrap())
            .collect()
    }

    fn hash_in_pieces(bytes: &[u8], piece_bytes: usize, seed: u64) -> u64 {
        let mut hasher = Xxh64::new(seed);
        for piece in bytes.chunks(piece_bytes) {
            hasher.update(piece);
        }
        hasher.digest()
    }

    #[test]
    fn passing_pieces_of_every_size_hash_as_the_whole() {
        let bytes = bytes_of_length(10_000);
        for piece_bytes in [1, 3, 31, 32, 33, 64, 1_000, 10_000] {
            assert_eq!(
                hash_in_pieces(&bytes, piece_bytes, 0),
                xxh64(&bytes, 0),
                "pieces of {piece_bytes}"
            );
        }
    }

    /// The C library values of the specification's test (`xxhsum` on an empty input):
    /// `0xEF46DB3751D8E999` for seed 0.
    #[test]
    fn breaking_nothing_hashed_is_the_empty_input_hash() {
        assert_eq!(Xxh64::new(0).digest(), 0xEF46_DB37_51D8_E999);
        assert_eq!(Xxh64::new(0).digest(), xxh64(&[], 0));
    }

    #[test]
    fn neutral_empty_pieces_change_nothing() {
        let bytes = bytes_of_length(100);
        let mut hasher = Xxh64::new(5);
        hasher.update(&[]);
        hasher.update(&bytes[..40]);
        hasher.update(&[]);
        hasher.update(&bytes[40..]);
        assert_eq!(hasher.digest(), xxh64(&bytes, 5));
    }

    /// The digest can be read and the hashing continued: the stream reads it at the end
    /// of a frame only, but nothing in the hasher depends on that.
    #[test]
    fn inverse_a_digest_read_midway_leaves_the_hash_to_continue() {
        let bytes = bytes_of_length(200);
        let mut hasher = Xxh64::new(0);
        hasher.update(&bytes[..77]);
        assert_eq!(hasher.digest(), xxh64(&bytes[..77], 0));
        hasher.update(&bytes[77..]);
        assert_eq!(hasher.digest(), xxh64(&bytes, 0));
    }

    /// Every cut of every length up to three stripes: the pending stripe is filled and
    /// emptied at each place it can be.
    #[test]
    fn derived_every_cut_of_every_short_length_gives_the_one_shot_hash() {
        for length in 0..=3 * STRIPE_SIZE_BYTES {
            let bytes = bytes_of_length(length);
            for cut in 0..=length {
                let mut hasher = Xxh64::new(9);
                hasher.update(&bytes[..cut]);
                hasher.update(&bytes[cut..]);
                assert_eq!(hasher.digest(), xxh64(&bytes, 9), "{length} cut at {cut}");
            }
        }
    }
}
