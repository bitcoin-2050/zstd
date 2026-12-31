// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Costs in fractions of a bit, shared by the table choices of the entropy coders, by the
//! prices of the optimal parser and by the cuts of the blocks, and the logarithms they are
//! computed with.
//!
//! A frame's bytes depend on these logarithms, and two machines must write the same frame:
//! `f64::log2` promises no precision and may differ from one platform's library to another's
//! (one of them does not give the exact logarithm rounded for `log2(448/449)`, a value of the
//! FSE tables' rebalance). None is called here: [`fixed_log2`] counts in integers, [`log2`] uses
//! the four operations only.

/// Costs are counted in 1/256 of a bit, so that choices compare fractional costs.
pub(crate) const COST_UNITS_PER_BIT: u32 = 256;

/// `log2(total / count)` bits, the cost of a symbol seen `count` times in `total`, in
/// [`COST_UNITS_PER_BIT`]; a count of zero or above the total costs nothing.
pub(crate) const fn cost_of_frequency(count: f64, total: f64) -> u32 {
    if count <= 0.0 || count >= total {
        return 0;
    }
    let cost = log2(total / count) * COST_UNITS_PER_BIT as f64;
    let bounded = cost.clamp(0.0, u32::MAX as f64);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the value is clamped to [0, u32::MAX] just above, and its fraction is meant to be dropped"
    )]
    let units = bounded as u32;
    units
}

/// Fractional bits of [`fixed_log2`].
const LOG2_FRACTION_BITS: u32 = 16;
/// Fractional bits of the mantissa it squares, between 1 and 2.
const MANTISSA_FRACTION_BITS: u32 = 31;
/// Values below this have their logarithm in [`FIXED_LOGARITHMS`].
const TABULATED_VALUES: usize = 4_096;
static FIXED_LOGARITHMS: [u32; TABULATED_VALUES] = fixed_logarithms();

/// `log2(value)` with [`LOG2_FRACTION_BITS`] fractional bits, rounded down; 0 for 0.
#[inline]
fn fixed_log2(value: u32) -> u64 {
    match FIXED_LOGARITHMS.get(value as usize) {
        Some(logarithm) => u64::from(*logarithm),
        None => u64::from(computed_fixed_log2(value)),
    }
}

/// Each squaring of the mantissa gives the next bit of its logarithm.
const fn computed_fixed_log2(value: u32) -> u32 {
    if value == 0 {
        return 0;
    }
    let whole_part = value.ilog2();
    let mut mantissa = (value as u64) << (MANTISSA_FRACTION_BITS - whole_part);
    let mut logarithm = whole_part;
    let mut bits_done = 0;
    while bits_done < LOG2_FRACTION_BITS {
        // Below 2^32, so its square fits.
        mantissa = (mantissa * mantissa) >> MANTISSA_FRACTION_BITS;
        let next_bit = mantissa >> (MANTISSA_FRACTION_BITS + 1);
        mantissa >>= next_bit;
        logarithm = (logarithm << 1) | next_bit as u32;
        bits_done += 1;
    }
    logarithm
}

#[expect(
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    reason = "evaluated at compile time, where an index out of bounds fails the build; an index below 4 096"
)]
const fn fixed_logarithms() -> [u32; TABULATED_VALUES] {
    let mut logarithms = [0; TABULATED_VALUES];
    let mut value = 0;
    while value < TABULATED_VALUES {
        logarithms[value] = computed_fixed_log2(value as u32);
        value += 1;
    }
    logarithms
}

/// `count * log2(count)`, in [`COST_UNITS_PER_BIT`], rounded down: the entropy of `total`
/// symbols is `entropy_term(total)` minus the sum of the terms of each symbol's count.
#[inline]
pub(crate) fn entropy_term(count: u32) -> u64 {
    // Below 2^32 times 2^21: it fits.
    (u64::from(count) * fixed_log2(count)) >> (LOG2_FRACTION_BITS - COST_UNITS_PER_BIT.ilog2())
}

/// The bits a symbol seen `count` times in `total` costs, in [`COST_UNITS_PER_BIT`], rounded
/// down: [`cost_of_frequency`] from the integer logarithms.
#[inline]
pub(crate) fn cost_of_count(count: u32, total: u32) -> u32 {
    let bits = fixed_log2(total).saturating_sub(fixed_log2(count));
    let units = bits >> (LOG2_FRACTION_BITS - COST_UNITS_PER_BIT.ilog2());
    u32::try_from(units).unwrap_or(u32::MAX)
}

const MANTISSA_BITS: u32 = f64::MANTISSA_DIGITS - 1;
const EXPONENT_BIAS: i64 = 1_023;
/// A number's mantissa field.
const MANTISSA_MASK: u64 = (1 << MANTISSA_BITS) - 1;
/// The bits of 1.0: its exponent field alone.
const ONE_BITS: u64 = (EXPONENT_BIAS as u64) << MANTISSA_BITS;
/// `2^54` brings the smallest numbers, which have no exponent of their own, among the
/// others.
const SUBNORMAL_SCALE_LOG: i32 = 54;
const SUBNORMAL_SCALE: f64 = 18_014_398_509_481_984.0;
/// `2 / ln 2`.
const TWO_OVER_LN_TWO: TwoPartNumber = TwoPartNumber {
    high: 2.885_390_081_777_926_8,
    low: 4.071_054_748_186_206_6e-17,
};
const ONE_THIRD: TwoPartNumber = TwoPartNumber {
    high: 0.333_333_333_333_333_3,
    low: 1.850_371_707_708_594e-17,
};
const ONE_FIFTH: TwoPartNumber = TwoPartNumber {
    high: 0.2,
    low: -1.110_223_024_625_156_6e-17,
};
/// Terms of the series past the two above, in single numbers: the first is below `2^-18`
/// of the sum, the one after the last below `2^-70`.
const LAST_SINGLE_TERM: u32 = 13;
const FIRST_SINGLE_TERM: u32 = 3;

/// The base-two logarithm of `value`, the same to the last bit on every machine, for the
/// tables computed once: it costs far more than [`fixed_log2`]. The four operations it
/// is made of have one result each (IEEE 754: the exact one, rounded); no `std` is needed.
///
/// `value = 2^exponent * mantissa`, the mantissa taken within `sqrt(1/2)..sqrt(2)`. With `ratio
/// = (mantissa - 1) / (mantissa + 1)`, `ln(mantissa) = 2 * (ratio + ratio^3 / 3 + ratio^5 / 5 +
/// ...)` (the inverse hyperbolic tangent's series), its main terms in numbers of two parts: the
/// result is the exact logarithm, rounded (150 000 ratios of counts drawn at random, against 45
/// decimal digits, without one difference).
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "an exponent field holds 11 bits"
)]
pub(crate) const fn log2(value: f64) -> f64 {
    if value.is_nan() || value < 0.0 {
        return f64::NAN;
    }
    if value == 0.0 {
        return f64::NEG_INFINITY;
    }
    if value == f64::INFINITY {
        return f64::INFINITY;
    }
    if value < f64::MIN_POSITIVE {
        return log2(value * SUBNORMAL_SCALE) - SUBNORMAL_SCALE_LOG as f64;
    }
    let bits = value.to_bits();
    let mut exponent = (bits >> MANTISSA_BITS) as i64 - EXPONENT_BIAS;
    let mut mantissa = f64::from_bits((bits & MANTISSA_MASK) | ONE_BITS);
    if mantissa > core::f64::consts::SQRT_2 {
        mantissa *= 0.5;
        exponent += 1;
    }
    let ratio = TwoPartNumber::quotient(mantissa - 1.0, TwoPartNumber::sum(mantissa, 1.0));
    let square = ratio.times(ratio);
    let tail = ONE_FIFTH.plus_small(series_tail(square.high)).times(square);
    let series = ONE_THIRD.plus(tail).times(square);
    let half_logarithm = ratio.plus(ratio.times(series));
    let fraction = half_logarithm.times(TWO_OVER_LN_TWO);
    let whole = TwoPartNumber::sum(exponent as i32 as f64, fraction.high);
    whole.high + (whole.low + fraction.low)
}

/// `square / 7 + square^2 / 9 + ...`: the series past its terms in two parts.
const fn series_tail(square: f64) -> f64 {
    let mut sum = 0.0;
    let mut term = LAST_SINGLE_TERM;
    while term >= FIRST_SINGLE_TERM {
        sum = (sum + 1.0 / (2 * term + 1) as f64) * square;
        term -= 1;
    }
    sum
}

/// A number as the sum of two, the second below the rounding of the first: twice the
/// precision (T. Dekker, "A floating-point technique for extending the available
/// precision", Numerische Mathematik 18, 1971; D. Knuth, "The Art of Computer Programming",
/// volume 2, 4.2.2).
#[derive(Debug, Clone, Copy)]
struct TwoPartNumber {
    high: f64,
    low: f64,
}

impl TwoPartNumber {
    /// `2^27 + 1`: a number times it, less the product less the number, is its high half.
    const HALVING_FACTOR: f64 = 134_217_729.0;

    /// The exact sum of two numbers.
    const fn sum(first: f64, second: f64) -> TwoPartNumber {
        let high = first + second;
        let second_kept = high - first;
        let first_kept = high - second_kept;
        TwoPartNumber {
            high,
            low: (first - first_kept) + (second - second_kept),
        }
    }

    /// The exact product of two numbers.
    const fn product(first: f64, second: f64) -> TwoPartNumber {
        let high = first * second;
        let (first_high, first_low) = TwoPartNumber::halves(first);
        let (second_high, second_low) = TwoPartNumber::halves(second);
        let left_by_the_high = first_high * second_high - high;
        let crossed = left_by_the_high + first_high * second_low + first_low * second_high;
        TwoPartNumber {
            high,
            low: crossed + first_low * second_low,
        }
    }

    /// A number as the exact sum of two of 26 bits, whose products are exact.
    const fn halves(number: f64) -> (f64, f64) {
        let scaled = TwoPartNumber::HALVING_FACTOR * number;
        let high = scaled - (scaled - number);
        (high, number - high)
    }

    const fn quotient(dividend: f64, divisor: TwoPartNumber) -> TwoPartNumber {
        let high = dividend / divisor.high;
        let taken = TwoPartNumber::product(high, divisor.high);
        let left = (dividend - taken.high) - taken.low - high * divisor.low;
        TwoPartNumber {
            high,
            low: left / divisor.high,
        }
    }

    const fn times(self, other: TwoPartNumber) -> TwoPartNumber {
        let product = TwoPartNumber::product(self.high, other.high);
        let low = product.low + (self.high * other.low + self.low * other.high);
        TwoPartNumber::sum(product.high, low)
    }

    const fn plus(self, other: TwoPartNumber) -> TwoPartNumber {
        let sum = TwoPartNumber::sum(self.high, other.high);
        TwoPartNumber::sum(sum.high, sum.low + (self.low + other.low))
    }

    const fn plus_small(self, small: f64) -> TwoPartNumber {
        self.plus(TwoPartNumber {
            high: small,
            low: 0.0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{
        LOG2_FRACTION_BITS, TABULATED_VALUES, computed_fixed_log2, cost_of_count,
        cost_of_frequency, entropy_term, fixed_log2,
    };

    #[test]
    fn passing_the_logarithm_of_a_power_of_two_is_exact() {
        for exponent in 0..32_u32 {
            let expected = u64::from(exponent) << LOG2_FRACTION_BITS;
            assert_eq!(fixed_log2(1 << exponent), expected, "2^{exponent}");
        }
    }

    /// No symbol, no logarithm: 0, not a panic.
    #[test]
    fn breaking_the_logarithm_of_zero_is_zero() {
        assert_eq!(fixed_log2(0), 0);
        assert_eq!(entropy_term(0), 0);
        assert_eq!(entropy_term(1), 0);
    }

    /// Doubling a value adds one bit and changes no fraction, in the table and past it.
    #[test]
    fn neutral_doubling_a_value_keeps_the_fraction() {
        for value in (1..100_000).step_by(7) {
            let one_bit = 1 << LOG2_FRACTION_BITS;
            assert_eq!(fixed_log2(2 * value), fixed_log2(value) + one_bit);
        }
    }

    /// The other way round: two to the power of the logarithm is the value.
    #[test]
    fn inverse_the_logarithm_raised_back_is_the_value() {
        let scale = f64::from(1_u32 << LOG2_FRACTION_BITS);
        for value in (1..2_000_000_u32).step_by(977).chain([u32::MAX]) {
            let raised = (f64::from(computed_fixed_log2(value)) / scale).exp2();
            // One unit of the last bit kept is a factor of 2^(1/65536), 1.06e-5.
            let is_close = (raised / f64::from(value) - 1.0).abs() < 2.2e-5;
            assert!(is_close, "{value}: {raised}");
        }
    }

    #[test]
    fn derived_the_table_is_the_computation_and_the_entropy_term_grows() {
        for value in 0..2 * u32::try_from(TABULATED_VALUES).unwrap_or(0) {
            assert_eq!(fixed_log2(value), u64::from(computed_fixed_log2(value)));
        }
        assert_eq!(entropy_term(256), 256 * 8 * 256);
        for count in 2..200_000 {
            assert!(entropy_term(count) > entropy_term(count - 1), "{count}");
        }
    }

    /// The integer cost is the exact one, within a unit.
    #[test]
    fn neutral_the_cost_of_a_count_is_the_cost_of_its_frequency() {
        for total in [1, 2, 500, 4_095, 4_096, 131_072, 1_000_003] {
            for count in (1..=total).step_by(1 + total as usize / 700) {
                let exact = cost_of_frequency(f64::from(count), f64::from(total));
                let ours = cost_of_count(count, total);
                assert!(
                    ours.abs_diff(exact) <= 1,
                    "{count} of {total}: {ours} {exact}"
                );
            }
        }
    }
}

/// The logarithm of the tables computed once.
#[cfg(test)]
#[allow(
    clippy::float_cmp,
    reason = "exact values are the point: the logarithm must be the same to the last bit"
)]
mod exact_logarithm_tests {
    use super::log2;
    use crate::xxhash64::Xxh64;

    /// Ratios such as the encoder takes the logarithm of: counts over totals.
    fn ratios() -> impl Iterator<Item = f64> {
        let totals = (1..=600_u32).chain((601..200_000).step_by(1_237));
        totals.flat_map(|total| {
            let counts = (1..=40_u32).chain([255, 256, 1_023, 65_535]);
            counts.map(move |count| f64::from(total) / f64::from(count))
        })
    }

    #[test]
    fn passing_the_logarithm_of_a_power_of_two_is_exact() {
        let mut power = f64::MIN_POSITIVE;
        for exponent in -1_022..=1_023 {
            assert_eq!(log2(power), f64::from(exponent));
            power *= 2.0;
        }
        assert_eq!(log2(f64::MIN_POSITIVE / 4.0), -1_024.0);
    }

    /// What has no finite logarithm: the limits and the "not a number" of IEEE 754.
    #[test]
    fn breaking_a_value_without_a_logarithm_gives_the_limit_or_nan() {
        assert_eq!(log2(0.0), f64::NEG_INFINITY);
        assert_eq!(log2(f64::INFINITY), f64::INFINITY);
        assert!(log2(-1.0).is_nan());
        assert!(log2(f64::NAN).is_nan());
    }

    /// Taking the place of the platform's logarithm changes nothing but its last bits.
    #[test]
    fn neutral_the_logarithm_is_the_platforms_within_two_units_of_the_last_place() {
        for ratio in ratios() {
            let (ours, platform) = (log2(ratio), ratio.log2());
            let unit = platform.abs().max(f64::MIN_POSITIVE) * f64::EPSILON;
            assert!(
                (ours - platform).abs() <= 2.0 * unit,
                "{ratio}: {ours} {platform}"
            );
        }
    }

    #[test]
    fn inverse_the_logarithm_raised_back_is_the_value() {
        for ratio in ratios() {
            let raised = log2(ratio).exp2();
            assert!((raised / ratio - 1.0).abs() < 1e-14, "{ratio}: {raised}");
        }
    }

    /// The bits themselves, frozen: a machine that computes one of them otherwise would
    /// write other frames.
    #[test]
    fn derived_the_logarithms_bits_are_the_frozen_ones() {
        let mut hasher = Xxh64::new(0);
        for ratio in ratios() {
            hasher.update(&log2(ratio).to_bits().to_le_bytes());
        }
        assert_eq!(hasher.digest(), 3_664_714_834_067_121_739);
    }
}
