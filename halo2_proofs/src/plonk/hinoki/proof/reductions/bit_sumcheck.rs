//! Packed witness bit sumcheck kernels for the fp64 proof.

use crate::multicore::prelude::*;
use alloc::{vec, vec::Vec};
#[cfg(test)]
use ff::PrimeField;
#[cfg(test)]
use pasta_curves::pallas::Base as Fp;

use super::sumcheck::{eq_table, eval_round, prove_dot_with, prove_round, Sumcheck, SumcheckField};
use crate::{
    multicore::TheBestReduce,
    plonk::hinoki::{
        circuit::relation::{Packed, WordShape},
        fp64_field::Fq2,
        pcs::MAX_WITNESS_LOG,
        transcript::Blake3Transcript,
    },
};

const CHUNK_LOG: usize = 18;
const CHUNK_BITS: usize = 1 << CHUNK_LOG;
// Fold at most 32 bits per group before building the dense tables, or 64 on a paged
// device, where a packed round is one pass over the weights and the dense tables it
// halves are written out and read back twice.
const MAX_PACKED_ROUNDS: usize = if cfg!(hinoki_paged) { 6 } else { 5 };

/// The witness grid fits in 25 address bits. The remaining bits hold a word width.
#[derive(Clone, Copy)]
#[cfg_attr(
    any(feature = "device-key", feature = "device-prover"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub(super) struct Interval(u32);

impl Interval {
    const ADDRESS_MASK: u32 = (1 << MAX_WITNESS_LOG) - 1;

    pub(super) fn new(word: WordShape) -> Option<Self> {
        (word.bit <= Self::ADDRESS_MASK as usize && (1..=64).contains(&word.width)).then_some(Self(
            (word.bit as u32) | (u32::from(word.width) << MAX_WITNESS_LOG),
        ))
    }

    fn bit(self) -> usize {
        (self.0 & Self::ADDRESS_MASK) as usize
    }

    fn word(self) -> WordShape {
        WordShape {
            bit: self.bit(),
            width: (self.0 >> MAX_WITNESS_LOG) as u8,
        }
    }
}

/// Run the early rounds over packed words, then materialize the smaller
/// folded tables in independent chunks.
#[cfg_attr(
    any(feature = "device-key", feature = "device-prover"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub(super) struct BitChunks {
    words: Vec<Interval>,
    order: Vec<u32>,
    offsets: Vec<core::ops::Range<usize>>,
    log: usize,
}

impl BitChunks {
    pub(super) fn from_intervals(mut words: Vec<Interval>, bits: usize, log: usize) -> Self {
        let live = bits.max(1 + (1 << (log - 1)));
        words.shrink_to_fit();
        let mut order: Vec<_> = (0..words.len() as u32).collect();
        #[cfg(feature = "multicore")]
        order.par_sort_unstable_by_key(|&i| words[i as usize].bit());
        #[cfg(not(feature = "multicore"))]
        order.sort_unstable_by_key(|&i| words[i as usize].bit());
        let offsets = (0..live.div_ceil(CHUNK_BITS))
            .map(|chunk| {
                let start = chunk * CHUNK_BITS;
                let end = start + CHUNK_BITS;
                let preceding = start.saturating_sub(63);
                let first = order.partition_point(|&i| words[i as usize].bit() < preceding);
                let last = order.partition_point(|&i| words[i as usize].bit() < end);
                first..last
            })
            .collect();
        Self {
            words,
            order,
            offsets,
            log,
        }
    }

    pub(super) fn intervals(&self) -> impl ExactSizeIterator<Item = WordShape> + '_ {
        self.words.iter().copied().map(Interval::word)
    }

    fn first_round<S: PackedField>(&self, coefficients: &[S], witness: &Packed) -> [S; 2] {
        const EVEN: u64 = 0x5555_5555_5555_5555;
        // For the quadratic term, each weight at i is multiplied by
        // b_i - b_(i xor 1). Word reads batch these sums on the packed bits.
        (&self.words)
            .into_par_iter()
            .zip(coefficients)
            .map(|(&interval, &weight)| {
                if S::SKIP_ZERO && weight == S::SC_ZERO {
                    return [S::SC_ZERO; 2];
                }
                let word = interval.word();
                if word.width == 1 {
                    // Ledger: masked, with no branch on a witness bit. See `PackedField::masked`.
                    let bit = weight.masked(u64::from(witness.bit(word.bit)));
                    let adjacent = weight.masked(u64::from(witness.bit(word.bit ^ 1)));
                    let constant = if word.bit.is_multiple_of(2) {
                        bit
                    } else {
                        S::SC_ZERO
                    };
                    return [constant, bit - adjacent];
                }
                let value = witness.read(word);
                let adjacent = read_swapped(witness, word);
                let even = if word.bit.is_multiple_of(2) {
                    EVEN
                } else {
                    !EVEN
                };
                [
                    scale(weight, i128::from(value & even)),
                    scale(weight, i128::from(value) - i128::from(adjacent)),
                ]
            })
            .the_best_reduce(|| [S::SC_ZERO; 2], |a, b| [a[0] + b[0], a[1] + b[1]])
            .unwrap_or([S::SC_ZERO; 2])
    }

    fn packed_round<S: PackedField>(
        &self,
        coefficients: &[S],
        witness: &Packed,
        fold: &ChunkFold<S>,
    ) -> [S; 2] {
        let width = fold.width;
        let pair_width = 2 * width;
        let aligned = fold.aligned_round_entries();
        // Ledger: always the direct product. The original looked narrow pairs up in a table
        // indexed by the witness bits.
        let pair_round = |word, start| fold.pair_round(word, start, witness);

        // Add each word's weight contribution independently. The round
        // coefficients are linear in these weights, including overlapping views.
        (&self.words)
            .into_par_iter()
            .zip(coefficients)
            .map(|(&interval, &coefficient)| {
                if S::SKIP_ZERO && coefficient == S::SC_ZERO {
                    return [S::SC_ZERO; 2];
                }
                let word = interval.word();
                if word.width == 1 {
                    let bits = witness.read(WordShape {
                        bit: word.bit & !(pair_width - 1),
                        width: pair_width as u8,
                    });
                    let left = fold.value(bits & ((1 << width) - 1));
                    let right = fold.value(bits >> width);
                    let weight = coefficient * fold.eq[word.bit & (width - 1)];
                    return if word.bit & width == 0 {
                        [weight * left, weight * (left - right)]
                    } else {
                        [S::SC_ZERO, weight * (right - left)]
                    };
                }
                let end = word.bit + usize::from(word.width);
                let first = word.bit / pair_width;
                let last = (end - 1) / pair_width;
                let aligned_start = word.bit.next_multiple_of(pair_width);
                let aligned_end = end - end % pair_width;
                let mut constant = S::SC_ZERO;
                let mut quadratic = S::SC_ZERO;
                if aligned_start < aligned_end {
                    let width = aligned_end - aligned_start;
                    let bits = witness.read(WordShape {
                        bit: aligned_start,
                        width: width as u8,
                    });
                    for (bit, &[a, b]) in aligned[..width].iter().enumerate() {
                        constant = constant + a.masked(bits >> bit & 1);
                        quadratic = quadratic + b.masked(bits >> bit & 1);
                    }
                    if aligned_start != word.bit {
                        let shift = 1 << (aligned_start - word.bit);
                        constant = scale(constant, shift);
                        quadratic = scale(quadratic, shift);
                    }
                }
                // Boundary pairs use only the bits in the word for the weights
                // and the whole pair for the witness evaluations.
                if word.bit != aligned_start {
                    let [a, b] = pair_round(word, first * pair_width);
                    constant = constant + a;
                    quadratic = quadratic + b;
                }
                if end != aligned_end && (first != last || word.bit == aligned_start) {
                    let [a, b] = pair_round(word, last * pair_width);
                    constant = constant + a;
                    quadratic = quadratic + b;
                }
                [coefficient * constant, coefficient * quadratic]
            })
            .the_best_reduce(|| [S::SC_ZERO; 2], |a, b| [a[0] + b[0], a[1] + b[1]])
            .unwrap_or([S::SC_ZERO; 2])
    }

    /// The tables the dense rounds start from, which hold a weight and a value for each group
    /// of `fold.width` bits of every chunk, and the coefficients of the first round over them.
    ///
    /// Ledger: both tables are written once, from start to end, and the round is summed from
    /// each pair of groups as it is written. Zeroing the tables, adding each word's weights
    /// into them and reading them back for the round each took every page of them through a
    /// device's page cache again. The words reach a chunk in the order of their bits, so a
    /// group's weight is whole once a word starts past it.
    fn fold_tables<S: PackedField>(
        &self,
        coefficients: &[S],
        witness: &Packed,
        fold: &ChunkFold<S>,
    ) -> (Vec<S>, Vec<S>, [S; 2]) {
        // More groups than one word reaches, and a power of two.
        const WINDOW: usize = 64;
        let width = fold.width;
        let len = CHUNK_BITS / width;
        let mask = u64::MAX >> (64 - width);
        let mut left: Vec<S> = Vec::with_capacity(len * self.offsets.len());
        let mut right: Vec<S> = Vec::with_capacity(left.capacity());
        let mut round = [S::SC_ZERO; 2];
        for (chunk, offsets) in self.offsets.iter().enumerate() {
            let start = chunk * CHUNK_BITS;
            let end = start + CHUNK_BITS;
            let mut push = |group: usize, weight: S| {
                let bit = start + group * width;
                let value = fold.value((witness.words[bit / 64] >> (bit % 64)) & mask);
                if left.len() % 2 == 1 {
                    let (a, b) = (left[left.len() - 1], right[right.len() - 1]);
                    round[0] = round[0] + a * b;
                    round[1] = round[1] + (weight - a) * (value - b);
                }
                left.push(weight);
                right.push(value);
            };
            // The weights so far of the groups from `next` on, group `i` at `i % WINDOW`.
            let mut window = [S::SC_ZERO; WINDOW];
            let mut next = 0;
            for &index in &self.order[offsets.clone()] {
                let index = index as usize;
                let word = self.words[index].word();
                let lo = word.bit.max(start);
                let hi = (word.bit + usize::from(word.width)).min(end);
                if lo >= hi {
                    continue;
                }
                let coefficient = coefficients[index];
                if S::SKIP_ZERO && coefficient == S::SC_ZERO {
                    continue;
                }
                let first = (lo - start) / width;
                let last = (hi - 1 - start) / width;
                while next < first {
                    push(
                        next,
                        core::mem::replace(&mut window[next % WINDOW], S::SC_ZERO),
                    );
                    next += 1;
                }
                for group in first..=last {
                    let weight = &mut window[group % WINDOW];
                    *weight =
                        *weight + coefficient * fold.group_weight(word, start + group * width);
                }
            }
            while next < len {
                push(next, window[next % WINDOW]);
                window[next % WINDOW] = S::SC_ZERO;
                next += 1;
            }
        }
        (left, right, round)
    }

    pub(super) fn prove<S: PackedField>(
        &self,
        coefficients: &[S],
        witness: &Packed,
        mut claim: S,
        transcript: &mut Blake3Transcript,
        masks: &[[S; 2]],
    ) -> Result<Sumcheck<S>, &'static str> {
        assert!(masks.is_empty() || masks.len() == self.log);
        let message = |round: usize, [constant, quadratic]: [S; 2]| {
            let [a, b] = masks.get(round).copied().unwrap_or([S::SC_ZERO; 2]);
            [constant + a, quadratic + b]
        };
        let low_rounds = if crate::plonk::hinoki::lowmem::active() {
            MAX_PACKED_ROUNDS.min(self.log)
        } else {
            self.log
                .saturating_sub(S::DENSE_LOG)
                .clamp(1, MAX_PACKED_ROUNDS)
        };
        let first = self.first_round(coefficients, witness);
        let (round, at) = prove_round(message(0, first), transcript);
        claim = eval_round(claim, first, at);
        let mut rounds = vec![round];
        let mut point = vec![at];
        for i in 1..low_rounds {
            let fold = ChunkFold::new(&point);
            let coefficients = self.packed_round(coefficients, witness, &fold);
            let (round, at) = prove_round(message(i, coefficients), transcript);
            claim = eval_round(claim, coefficients, at);
            rounds.push(round);
            point.push(at);
        }
        let fold = ChunkFold::new(&point);
        let (left, right, first) = self.fold_tables(coefficients, witness, &fold);
        let (tail, coordinates, values) = prove_dot_with(
            left,
            right,
            first,
            claim,
            transcript,
            |round, coefficients| message(low_rounds + round, coefficients),
        )?;
        rounds.extend(tail);
        point.extend(coordinates);
        Ok((rounds, point, values))
    }
}

/// The bits beside each of the word's bits: what `Packed::read` gives for the word on the
/// witness with the bits of every pair swapped.
///
/// Ledger: read from the witness itself. A swapped copy of the witness is that much more
/// memory for a device to page out and back in.
fn read_swapped(witness: &Packed, word: WordShape) -> u64 {
    const EVEN: u64 = 0x5555_5555_5555_5555;
    let swap = |bits: u64| (bits & EVEN) << 1 | (bits & !EVEN) >> 1;
    // The pairs the word reaches into, which are at most 66 bits.
    let start = word.bit & !1;
    let end = (word.bit + usize::from(word.width) + 1) & !1;
    let shift = word.bit - start;
    let low = swap(witness.read(WordShape {
        bit: start,
        width: (end - start).min(64) as u8,
    })) >> shift;
    let high = if end - start > 64 {
        swap(witness.read(WordShape {
            bit: start + 64,
            width: 2,
        })) << (64 - shift)
    } else {
        0
    };
    (low | high) & (u64::MAX >> (64 - word.width))
}

/// Evaluate the announced claim and the coefficients of its secret round
/// pads. The incoming claim at each round is multiplied by the challenge,
/// so the later challenges scale the contribution of each earlier pad.

/// With the low coordinates fixed, a packed group is evaluated
/// directly from its bits and each word interval from its geometric weights.
///
/// Ledger: the weight of an interval is worked out from `suffix` when it is wanted. The
/// original tabulated every interval and every shift of the prefixes, 51 KB for groups of 32
/// bits, and looked them up in an order that kept a device's page cache missing.
struct ChunkFold<S> {
    width: usize,
    /// `suffix[i]` is the sum over `j >= i` of `eq[j] * 2^(j - i)`.
    suffix: Vec<S>,
    eq: Vec<S>,
}

impl<S: PackedField> ChunkFold<S> {
    fn new(point: &[S]) -> Self {
        assert!((1..=MAX_PACKED_ROUNDS).contains(&point.len()));
        let eq = eq_table(point);
        let width = eq.len();
        let mut suffix = vec![S::SC_ZERO; width + 1];
        for (i, &weight) in eq.iter().enumerate().rev() {
            suffix[i] = weight + suffix[i + 1] + suffix[i + 1];
        }
        Self { width, suffix, eq }
    }

    /// The sum over `i < len` of `eq[start + i] * 2^i`.
    #[inline]
    fn interval(&self, start: usize, len: usize) -> S {
        self.suffix[start] - scale(self.suffix[start + len], 1 << len)
    }

    /// Within an aligned pair the folded weights are `a` and `2^width * a`.
    /// Both round coefficients are then linear in the witness bits. Give
    /// the contribution of each bit of a word of aligned pairs.
    ///
    /// Ledger: one entry for each bit, summed under a mask, where the original tabulated each
    /// byte. See `PackedField::masked`.
    fn aligned_round_entries(&self) -> [[S; 2]; 64] {
        let width = self.width;
        let pair_width = 2 * width;
        let step = S::from_word((1u64 << width) - 1);
        core::array::from_fn(|index| {
            let offset = index % pair_width;
            let start = index - offset;
            let geometric = scale(self.interval(0, width), 1 << start);
            let value = geometric * self.eq[index % width];
            let delta = value * step;
            if offset < width {
                [value, S::SC_ZERO - delta]
            } else {
                [S::SC_ZERO, delta]
            }
        })
    }

    fn pair_round(&self, word: WordShape, start: usize, witness: &Packed) -> [S; 2] {
        let width = self.width;
        let bits = witness.read(WordShape {
            bit: start,
            width: (2 * width) as u8,
        });
        let a = self.group_weight(word, start);
        let b = self.group_weight(word, start + width);
        let left = self.value(bits & ((1 << width) - 1));
        let right = self.value(bits >> width);
        [a * left, (b - a) * (right - left)]
    }

    /// The fold of a group of witness bits.
    ///
    /// Ledger: summed bit by bit under a mask, with no table of bit patterns. See
    /// `PackedField::masked`.
    #[inline]
    fn value(&self, bits: u64) -> S {
        self.eq
            .iter()
            .enumerate()
            .fold(S::SC_ZERO, |sum, (bit, &weight)| {
                sum + weight.masked(bits >> bit & 1)
            })
    }

    #[inline]
    fn group_weight(&self, word: WordShape, start: usize) -> S {
        let lo = start.max(word.bit);
        let hi = (start + self.width).min(word.bit + usize::from(word.width));
        if lo >= hi {
            S::SC_ZERO
        } else if start <= word.bit {
            self.interval(lo - start, hi - lo)
        } else {
            scale(self.interval(0, hi - lo), 1 << (lo - word.bit))
        }
    }
}

pub(super) trait PackedField: SumcheckField {
    const DENSE_LOG: usize;
    const SKIP_ZERO: bool;
    fn from_word(value: u64) -> Self;
    fn scale_integer(self, factor: i128) -> Self;
    /// `self` when `bit` is 1 and zero when it is 0, without a branch or a lookup that follows
    /// `bit`.
    ///
    /// Ledger: the witness bits pass through here. A device that pages its memory out shows
    /// its host which pages it reads, so no table may be indexed by them, and a branch on them
    /// moves the stack accesses.
    fn masked(self, bit: u64) -> Self;
}

#[cfg(test)]
impl PackedField for Fp {
    const DENSE_LOG: usize = 17;
    const SKIP_ZERO: bool = false;

    fn from_word(value: u64) -> Self {
        Self::from(value)
    }

    fn scale_integer(self, factor: i128) -> Self {
        let magnitude = Self::from_u128(factor.unsigned_abs());
        self * if factor < 0 { -magnitude } else { magnitude }
    }

    fn masked(self, bit: u64) -> Self {
        self * Self::from(bit)
    }
}

impl PackedField for Fq2 {
    // Use the dense fold sooner for the cheaper two-coordinate field.
    const DENSE_LOG: usize = 18;
    const SKIP_ZERO: bool = true;

    fn from_word(value: u64) -> Self {
        Self::from_coordinates([u128::from(value), 0])
    }

    fn scale_integer(self, factor: i128) -> Self {
        // Ledger: both signs computed and one kept under a mask. See `masked`.
        let value = self.scale(factor.unsigned_abs());
        let negative = (factor >> 127) as u64 & 1;
        (Self::ZERO - value).masked(negative) + value.masked(negative ^ 1)
    }

    fn masked(self, bit: u64) -> Self {
        Fq2::masked(self, bit)
    }
}

fn scale<S: PackedField>(value: S, factor: i128) -> S {
    value.scale_integer(factor)
}

#[cfg(test)]
mod tests {
    use super::super::sumcheck::{dot_round, fold};
    use super::*;

    #[test]
    fn packed_rounds_match_dense_rounds() {
        let seeds = [3u64, 17, 41, 71, 101];
        check_packed_rounds(seeds.map(Fp::from));
        check_packed_rounds(
            seeds.map(|seed| Fq2::from_coordinates([u128::from(seed), u128::from(seed + 11)])),
        );
    }

    fn check_packed_rounds<S: PackedField + core::fmt::Debug>(point: [S; MAX_PACKED_ROUNDS]) {
        let witness = Packed {
            words: vec![0xf051_8752_9c65_70fb, 0x82bb_e67a_a4dc_125e],
        };
        let mut words = Vec::new();
        let mut coefficients = Vec::new();
        let mut weights = vec![S::SC_ZERO; 128];

        // Check every start alignment and limb width, including overlapping
        // views and words that cross a packed u64 boundary.
        for bit in 0..64 {
            for width in 1..=64 {
                let coefficient = S::from_word((bit * 13 + width * 19) as u64);
                words.push(
                    Interval::new(WordShape {
                        bit,
                        width: width as u8,
                    })
                    .unwrap(),
                );
                coefficients.push(coefficient);
                let mut weight = coefficient;
                for entry in &mut weights[bit..bit + width] {
                    *entry = *entry + weight;
                    weight = weight + weight;
                }
            }
        }
        let chunks = BitChunks {
            words,
            order: Vec::new(),
            offsets: Vec::new(),
            log: 7,
        };
        let mut values: Vec<_> = (0..128)
            .map(|bit| S::from_word(u64::from(witness.bit(bit))))
            .collect();
        assert_eq!(
            chunks.first_round(&coefficients, &witness),
            dot_round(&weights, &values),
        );
        for (i, &at) in point.iter().enumerate() {
            weights = fold(weights, at);
            values = fold(values, at);
            let fold = ChunkFold::new(&point[..=i]);
            assert_eq!(
                chunks.packed_round(&coefficients, &witness, &fold),
                dot_round(&weights, &values),
            );
        }
    }
}
