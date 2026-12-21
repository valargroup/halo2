//! Additional product trees whose leaves occupy the otherwise unit lanes of
//! the witness forest. The lane index includes a witness/auxiliary coordinate.
//! Store only the prefix of each lane that differs from one.

use super::{equality_table, interpolate, ProductSum, F};
use crate::plonk::hinoki::zeros;
use alloc::{vec, vec::Vec};

pub(in crate::plonk::hinoki::pcs) struct Tree<'a> {
    lane: usize,
    levels: Vec<Vec<F>>,
    lazy: Option<Lazy<'a>>,
}

/// A tree that stores only its small upper levels and computes the others
/// from its leaves when the reduction reaches them.
struct Lazy<'a> {
    leaf: usize,
    len: usize,
    leaves: &'a (dyn Fn(usize) -> F + Sync),
}

impl Lazy<'_> {
    /// Products of the leaves congruent modulo the level width, before the
    /// stored offset by one. The leaf level omits the unit padding.
    fn products(&self, level: usize) -> Vec<F> {
        if level >= self.leaf {
            return (0..self.len).map(|i| (self.leaves)(i)).collect();
        }
        let width = 1 << level;
        let mut values = vec![F::ONE; width];
        for i in 0..self.len {
            values[i & (width - 1)] *= (self.leaves)(i);
        }
        values
    }
}

impl<'a> Tree<'a> {
    /// Largest stored level of a lazy tree.
    const STORED_LEVEL: usize = 8;

    /// [`Tree::new`] for `count` leaves read from `leaves`, storing only
    /// the levels of at most `2^STORED_LEVEL` entries.
    pub(in crate::plonk::hinoki::pcs) fn lazy(
        lane: usize,
        count: usize,
        leaves: &'a (dyn Fn(usize) -> F + Sync),
    ) -> Self {
        #[cfg(not(hinoki_paged))]
        let len = (0..count)
            .rev()
            .find(|&i| leaves(i) != F::ONE)
            .map_or(1, |i| i + 1);
        // A paged device keeps every leaf. A leaf is a unit when its witness bit is clear,
        // so dropping the unit leaves at the end makes the tree's size, and with it the work
        // and the memory touched, follow secret bits.
        #[cfg(hinoki_paged)]
        let len = count.max(1);
        let leaf = len.next_power_of_two().trailing_zeros() as usize;
        let lazy = Lazy { leaf, len, leaves };
        let base = leaf.min(Self::STORED_LEVEL);
        let mut stored = lazy.products(base);
        stored.resize(1 << base, F::ONE);
        let mut levels = vec![stored];
        while levels.last().unwrap().len() > 1 {
            let layer = levels.last().unwrap();
            let (lo, hi) = layer.split_at(layer.len() / 2);
            levels.push(lo.iter().zip(hi).map(|(&lo, &hi)| lo * hi).collect());
        }
        levels.reverse();
        for value in levels.iter_mut().flatten() {
            *value += F::ONE;
        }
        Self {
            lane,
            levels,
            lazy: (leaf > Self::STORED_LEVEL).then_some(lazy),
        }
    }

    pub(in crate::plonk::hinoki::pcs) fn new(lane: usize, mut leaves: Vec<F>) -> Self {
        let len = leaves
            .iter()
            .rposition(|&v| v != F::ONE)
            .map_or(1, |i| i + 1);
        leaves.resize(len.next_power_of_two(), F::ONE);
        let mut levels = vec![leaves];
        while levels.last().unwrap().len() > 1 {
            let layer = levels.last().unwrap();
            let (lo, hi) = layer.split_at(layer.len() / 2);
            levels.push(lo.iter().zip(hi).map(|(&lo, &hi)| lo * hi).collect());
        }
        levels.reverse();
        for value in levels.iter_mut().flatten() {
            *value += F::ONE;
        }
        Self {
            lane,
            levels,
            lazy: None,
        }
    }

    /// A tree over `count` leaves for a paged device, where `leaf` gives a leaf's value plus
    /// one, which is how every level is stored.
    pub(in crate::plonk::hinoki::pcs) fn stored(
        lane: usize,
        count: usize,
        leaf: impl Fn(usize) -> F,
    ) -> Self {
        // Every leaf is kept, as in `lazy`, and as there the leaf level is not padded with
        // units to a power of two: the layers read a missing entry as a unit. Each level is
        // written once, already offset by one. Padding the leaves, and offsetting every level
        // in a pass of its own, would each go over paged memory again.
        //
        // The large levels are also written in one pass, and none is read back to make the
        // next: an entry is the product of the leaves a power of two apart, so the pass takes
        // `FAN` such runs of leaves at a time and writes each level's entries for them.
        const FAN: usize = 2;
        let leaf = |i: usize| if i < count { leaf(i) } else { F::ZERO };
        let join = |lo: F, hi: F| (lo + F::ONE) * (hi + F::ONE) + F::ONE;
        let mut levels: Vec<Vec<F>> = vec![zeros(count.max(1))];
        while levels.last().unwrap().len() > 1 {
            levels.push(zeros(levels.last().unwrap().len().next_power_of_two() / 2));
        }
        if levels.len() == 1 {
            levels[0][0] = leaf(0);
        } else {
            let len = levels[1].len();
            let block = len / FAN.min(len);
            let mut nodes = vec![F::ZERO; len / block];
            for first in 0..block {
                for (m, node) in nodes.iter_mut().enumerate() {
                    let at = first + m * block;
                    let lo = leaf(at);
                    levels[0][at] = lo;
                    *node = if at + len < levels[0].len() {
                        let hi = leaf(at + len);
                        levels[0][at + len] = hi;
                        join(lo, hi)
                    } else {
                        lo
                    };
                    levels[1][at] = *node;
                }
                let mut fan = nodes.len() / 2;
                let mut level = 2;
                while fan > 0 {
                    for m in 0..fan {
                        nodes[m] = join(nodes[m], nodes[m + fan]);
                        levels[level][first + m * block] = nodes[m];
                    }
                    fan /= 2;
                    level += 1;
                }
            }
            // The levels above a block's are small.
            let done = 1 + (len / block).trailing_zeros() as usize;
            for level in done + 1..levels.len() {
                let (children, parents) = levels.split_at_mut(level);
                let (lo, hi) = children[level - 1].split_at(parents[0].len());
                for ((parent, &lo), &hi) in parents[0].iter_mut().zip(lo).zip(hi) {
                    *parent = join(lo, hi);
                }
            }
        }
        levels.reverse();
        Self {
            lane,
            levels,
            lazy: None,
        }
    }

    pub(super) fn root(&self, values: &mut [F]) {
        values[self.lane] = self.levels[0][0] + F::ONE;
    }

    fn take_layer(&mut self, depth: usize, last: bool) -> (Vec<F>, usize) {
        let leaf = self
            .lazy
            .as_ref()
            .map_or(self.levels.len() - 1, |lazy| lazy.leaf);
        let level = (depth + 1).min(leaf);
        let values = if let Some(lazy) = self.lazy.as_ref().filter(|_| level >= self.levels.len()) {
            let mut values = lazy.products(level);
            for value in &mut values {
                *value += F::ONE;
            }
            values
        } else if level < leaf || last {
            core::mem::take(&mut self.levels[level])
        } else {
            // The leaf prefix is reused at larger depths with a unit sibling.
            self.levels[level].clone()
        };
        let split = if depth < leaf {
            (1 << level) / 2
        } else {
            values.len()
        };
        (values, split)
    }
}

/// The equality table of a point as two factors, so that a row round over a long lane on a
/// paged device does not also page through a table of the lane's length. Entry `i` is
/// `low[i & (low.len() - 1)] * high[i >> split]`.
#[cfg(hinoki_paged)]
struct RowWeights {
    low: Vec<F>,
    high: Vec<F>,
    split: usize,
}

#[cfg(hinoki_paged)]
impl RowWeights {
    /// The two factors of the equality table of `point`.
    fn new(point: &[F]) -> Self {
        let split = point.len().div_ceil(2);
        let (low, high) = point.split_at(split);
        Self {
            low: equality_table(low),
            high: equality_table(high),
            split,
        }
    }

    /// The table's length.
    fn len(&self) -> usize {
        self.low.len() * self.high.len()
    }

    /// Entry `i` of the table.
    fn at(&self, i: usize) -> F {
        self.low[i & (self.low.len() - 1)] * self.high[i >> self.split]
    }
}

struct Lane {
    index: usize,
    weight: F,
    values: Vec<F>,
    split: usize,
    active: usize,
}

impl Lane {
    fn children(&self) -> (&[F], &[F]) {
        let (left, right) = self.values.split_at(self.split);
        (&left[..self.active], &right[..right.len().min(self.active)])
    }

    /// The lane's terms of a row round's two coefficients, as [`Layer::correction`] describes
    /// them. With `fold`, the lane is first bound at that challenge, as [`Lane::bind`] does
    /// with twice the weights' length. The bind and the terms share one pass, where a pass
    /// each reads every page of the lane twice.
    #[cfg(hinoki_paged)]
    fn round(&mut self, fold: Option<F>, weights: &RowWeights, send_one: bool) -> [F; 2] {
        let half = weights.len();
        let before = self.active;
        if fold.is_some() {
            self.active = before.min(2 * half);
        }
        let active = self.active;
        let (left, right) = self.values.split_at_mut(self.split);
        let kept = right.len().min(before);
        let (left, right) = (&mut left[..before], &mut right[..kept]);
        // The right child's entries this round. A lazy tree's leaf level, and any tree's here,
        // omits its unit padding, which is stored as zero.
        let stored = right.len().min(active);
        let entry = |values: &[F], len: usize, i: usize| if i < len { values[i] } else { F::ZERO };
        let mut terms = [ProductSum::default(), ProductSum::default()];
        for i in 0..half.min(active) {
            if let Some(at) = fold {
                // The entries this step reads, each folded with the entry a table above it.
                for values in [&mut *left, &mut *right] {
                    for x in [i, i + half] {
                        if x < values.len().min(2 * half) {
                            let above = values.get(x + 2 * half).copied().unwrap_or(F::ZERO);
                            values[x] = interpolate(values[x], above, at);
                        }
                    }
                }
            }
            let w = weights.at(i);
            if stored == 0 {
                // A unit child leaves a linear polynomial.
                let x = if send_one { i + half } else { i };
                if x < active {
                    terms[0].add(w, left[x]);
                }
            } else {
                let (a, a_hi) = (left[i], entry(left, active, i + half));
                let (b, b_hi) = (entry(right, stored, i), entry(right, stored, i + half));
                let (end_a, end_b) = if send_one { (a_hi, b_hi) } else { (a, b) };
                terms[0].add(w, end_a + end_b + end_a * end_b);
                terms[1].add(w, (a + a_hi) * (b + b_hi));
            }
        }
        terms.map(ProductSum::sum)
    }

    fn bind(&mut self, half: usize, at: F) {
        let (left, right) = self.values.split_at_mut(self.split);
        for values in [left, right] {
            let len = values.len().min(self.active);
            let split = half.min(len);
            let (lo, hi) = values[..len].split_at_mut(split);
            let paired = hi.len();
            for (lo, hi) in lo.iter_mut().zip(hi) {
                *lo = interpolate(*lo, *hi, at);
            }
            for value in &mut lo[paired..] {
                *value *= F::ONE + at;
            }
        }
        self.active = self.active.min(half);
    }
}

/// For a lane whose padded entries are one, prefix entries store the
/// difference from one. Folding a missing upper half only scales the prefix.
pub(super) struct Layer {
    lanes: Vec<Lane>,
    /// The next row round's correction, when the last bind worked it out, with that round's
    /// count of row coordinates and its `send_one`.
    #[cfg(hinoki_paged)]
    next: Option<(usize, bool, [F; 2])>,
}

impl Layer {
    pub(super) fn new(trees: &mut [Tree<'_>], depth: usize, last: bool, point: &[F]) -> Self {
        let weights = equality_table(point);
        let lanes = trees
            .iter_mut()
            .map(|tree| {
                let (values, split) = tree.take_layer(depth, last);
                Lane {
                    index: tree.lane,
                    weight: weights[tree.lane],
                    values,
                    split,
                    active: split,
                }
            })
            .collect();
        Self {
            lanes,
            #[cfg(hinoki_paged)]
            next: None,
        }
    }

    /// Add the change to the row-round coefficients from the auxiliary
    /// lanes. With only unit entries those lanes contribute one at the
    /// endpoint and zero to the quadratic coefficient.
    #[cfg(not(hinoki_paged))]
    pub(super) fn correction(&self, tail: &[F], send_one: bool) -> [F; 2] {
        let row_weights = equality_table(tail);
        let half = row_weights.len();
        let mut total = [ProductSum::default(), ProductSum::default()];
        for lane in &self.lanes {
            let (left, right) = lane.children();
            let (lo_l, hi_l) = left.split_at(half.min(left.len()));
            let (lo_r, hi_r) = right.split_at(half.min(right.len()));
            let mut terms = [ProductSum::default(), ProductSum::default()];
            if right.is_empty() {
                // A unit child leaves a linear polynomial.
                let endpoint = if send_one { hi_l } else { lo_l };
                for (&w, &a) in row_weights.iter().zip(endpoint) {
                    terms[0].add(w, a);
                }
            } else {
                // A lazy tree's leaf level omits the right child's unit
                // padding, which is stored as zero.
                for (i, (&w, &a)) in row_weights.iter().zip(lo_l).enumerate() {
                    let b = lo_r.get(i).copied().unwrap_or(F::ZERO);
                    let a_hi = hi_l.get(i).copied().unwrap_or(F::ZERO);
                    let b_hi = hi_r.get(i).copied().unwrap_or(F::ZERO);
                    let (end_a, end_b) = if send_one { (a_hi, b_hi) } else { (a, b) };
                    terms[0].add(w, end_a + end_b + end_a * end_b);
                    terms[1].add(w, (a + a_hi) * (b + b_hi));
                }
            }
            for (sum, term) in total.iter_mut().zip(terms) {
                sum.add(lane.weight, term.sum());
            }
        }
        total.map(ProductSum::sum)
    }

    /// The same correction on a paged device, which may have it from the last bind: see
    /// [`Layer::bind_ahead`].
    #[cfg(hinoki_paged)]
    pub(super) fn correction(&mut self, tail: &[F], send_one: bool) -> [F; 2] {
        match self.next.take() {
            Some((bits, end, correction)) if bits == tail.len() && end == send_one => correction,
            _ => self.round(None, tail, send_one),
        }
    }

    /// The correction for the row round with these row coordinates, after binding every lane
    /// at `fold` if there is one.
    #[cfg(hinoki_paged)]
    fn round(&mut self, fold: Option<F>, tail: &[F], send_one: bool) -> [F; 2] {
        let weights = RowWeights::new(tail);
        let mut total = [ProductSum::default(), ProductSum::default()];
        for lane in &mut self.lanes {
            let terms = lane.round(fold, &weights, send_one);
            for (sum, term) in total.iter_mut().zip(terms) {
                sum.add(lane.weight, term);
            }
        }
        total.map(ProductSum::sum)
    }

    /// [`Layer::bind`] of row coordinate `row_bits` at `at`. `next` is the tail and
    /// `send_one` of the row round that follows, if one does. Its correction then comes out
    /// of the same pass over the lanes, and [`Layer::correction`] hands it over.
    #[cfg(hinoki_paged)]
    pub(super) fn bind_ahead(&mut self, row_bits: usize, at: F, next: Option<(&[F], bool)>) {
        if let Some((tail, send_one)) = next.filter(|(tail, _)| tail.len() + 1 == row_bits) {
            self.next = Some((tail.len(), send_one, self.round(Some(at), tail, send_one)));
            return;
        }
        self.bind(row_bits, at);
    }

    pub(super) fn bind(&mut self, row_bits: usize, at: F) {
        let half = 1 << row_bits;
        for lane in &mut self.lanes {
            lane.bind(half, at);
        }
    }

    pub(super) fn add_to_children(self, left: &mut [F], right: &mut [F]) {
        for lane in self.lanes {
            let (lo, hi) = lane.children();
            left[lane.index] += lo.first().copied().unwrap_or(F::ZERO);
            right[lane.index] += hi.first().copied().unwrap_or(F::ZERO);
        }
    }
}
