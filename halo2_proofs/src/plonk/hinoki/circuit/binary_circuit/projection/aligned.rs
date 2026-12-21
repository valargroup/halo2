//! Interleave repeated blocks over the low coordinates of both sumchecks.
//! Only the index assignments are part of the key. All weights are proof-local.

pub(super) mod slots;
use super::{execute::Components, Plan, ProjectedSlots};
use crate::plonk::hinoki::{
    binary_field::{ProductSum, F128 as F},
    transcript::BufferedHasher,
};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, Default)]
struct Position {
    gate: usize,
    product: usize,
    width: usize,
    lane: usize,
    group: usize,
    hidden: usize,
}

#[derive(Debug)]
pub(super) struct Layout {
    positions: Vec<Position>,
    groups: Vec<usize>,
    gates: usize,
    products: usize,
}

impl Plan {
    pub(super) fn grouped(&self, i: usize) -> bool {
        self.alignment
            .as_ref()
            .is_some_and(|a| a.positions[i].width > 1)
    }

    pub(in crate::plonk::hinoki::circuit::binary_circuit) fn aligned_counts(
        &self,
    ) -> Option<(usize, usize)> {
        self.alignment
            .as_ref()
            .map(|layout| (layout.gates, layout.products))
    }

    pub(in crate::plonk::hinoki) fn is_aligned(&self) -> bool {
        self.alignment.is_some()
    }

    /// Groups formed, blocks in them, and the witness slots of those blocks.
    pub(in crate::plonk::hinoki::circuit::binary_circuit) fn alignment_counts(&self) -> [usize; 3] {
        let Some(layout) = &self.alignment else {
            return [0; 3];
        };
        let (mut blocks, mut slots) = (0, 0);
        for (b, p) in self.blocks.iter().zip(&layout.positions) {
            if p.width > 1 {
                blocks += 1;
                slots += b.slots.len();
            }
        }
        [layout.groups.len(), blocks, slots]
    }

    pub(in crate::plonk::hinoki::circuit::binary_circuit) fn align(
        &mut self,
        gates: usize,
        products: usize,
    ) {
        // A shared block must have no incoming derived contributions.
        // Writes to its final witness slots can still arrive independently.
        let mut candidates = HashMap::<_, Vec<usize>>::new();
        let incoming = self.incoming();
        for (i, b) in self.blocks.iter().enumerate() {
            let end = self.blocks.get(i + 1);
            let ng = end.map_or(gates, |b| b.gate) - b.gate;
            let np = end.map_or(products, |b| b.product) - b.product;
            if ng < 64 || np < 64 || !incoming[i].derived.is_empty() {
                continue;
            }
            // Program identity determines equality, never the order of blocks.
            let key = (
                ng,
                np,
                b.slots.len(),
                b.derived.len(),
                b.imports.len(),
                b.layered.as_ptr(),
                b.gates.as_ptr(),
                b.definitions.as_ptr(),
            );
            candidates.entry(key).or_default().push(i);
        }
        let hidden_count: usize = self.blocks.iter().map(|b| b.hidden_len).sum();
        let mut runs = vec![];
        for members in candidates.values() {
            let mut rest = &members[..];
            // A lane must fit the low half of each factored equality table.
            // Keep the original layout for circuits without temporary products.
            let limit = if self.blocks[members[0]].hidden_len == 0 {
                64
            } else {
                let low = |n: usize| 1usize << n.next_power_of_two().ilog2().div_ceil(2);
                256.min(low(gates))
                    .min(low(products))
                    .min(low(hidden_count))
            };
            while rest.len() >= 8 && limit >= 8 {
                let width = 1 << rest.len().min(limit).ilog2();
                runs.push(&rest[..width]);
                rest = &rest[width..];
            }
        }
        if runs.is_empty() {
            return;
        }
        // Descending powers of two make every base a multiple of its width.
        runs.sort_unstable_by_key(|ids| (std::cmp::Reverse(ids.len()), ids[0]));
        let mut positions = vec![Position::default(); self.blocks.len()];
        let mut groups = vec![];
        let (mut gate, mut product) = (0, 0);
        let mut hidden = 0usize;
        let mut place = |ids: &[usize], group: usize, positions: &mut [Position]| {
            let first = ids[0];
            let b = &self.blocks[first];
            let end = self.blocks.get(first + 1);
            let width = ids.len();
            for (lane, &id) in ids.iter().enumerate() {
                positions[id] = Position {
                    gate,
                    product,
                    width,
                    lane,
                    group,
                    hidden,
                };
            }
            hidden += width * b.hidden_len;
            gate += width * (end.map_or(gates, |b| b.gate) - b.gate);
            product += width * (end.map_or(products, |b| b.product) - b.product);
        };
        for ids in runs {
            place(ids, groups.len(), &mut positions);
            groups.push(ids[0]);
        }
        for i in 0..positions.len() {
            if positions[i].width == 0 {
                place(&[i], 0, &mut positions)
            }
        }
        assert_eq!((gate, product), (gates, products));
        // Aligned execution routes imports directly. The reverse index is
        // needed only to determine eligibility and can be rebuilt on demand.
        self.incoming.take();
        self.alignment = Some(Layout {
            positions,
            groups,
            gates,
            products,
        });
    }

    pub(in crate::plonk::hinoki::circuit::binary_circuit) fn absorb_alignment(
        &self,
        hash: &mut BufferedHasher<'_>,
    ) {
        if let Some(layout) = &self.alignment {
            hash.update(b"hinoki-interleaved-projections-v1");
            hash.update(&(self.blocks.len() as u64).to_le_bytes());
            for (b, p) in self.blocks.iter().zip(&layout.positions) {
                if b.hidden_len != 0 {
                    hash.update(b"hidden-order-v1");
                    for x in [p.hidden, b.hidden_start, b.hidden_len] {
                        hash.update(&(x as u64).to_le_bytes());
                    }
                }
                for value in [b.gate, b.product, p.gate, p.product, p.width, p.lane] {
                    hash.update(&(value as u64).to_le_bytes());
                }
            }
        }
    }

    // Only the prover needs dense maps, from construction order to
    // sumcheck order. The verifier uses the compact positions directly.
    pub(in crate::plonk::hinoki) fn permutations(&self) -> Option<[Vec<u32>; 2]> {
        let layout = self.alignment.as_ref()?;
        let mut g = Vec::with_capacity(layout.gates);
        let mut l = Vec::with_capacity(layout.products);
        for (i, (b, p)) in self.blocks.iter().zip(&layout.positions).enumerate() {
            let next = self.blocks.get(i + 1);
            let indices = |start: usize, len: usize| {
                (0..len).map(move |j| (start + p.lane + j * p.width) as u32)
            };
            g.extend(indices(
                p.gate,
                next.map_or(layout.gates, |b| b.gate) - b.gate,
            ));
            l.extend(indices(
                p.product,
                next.map_or(layout.products, |b| b.product) - b.product,
            ));
        }
        Some([g, l])
    }
}

// Factored equality weights with an optional common scale on the high side.
#[derive(Clone, Copy)]
struct Table<'a>(&'a [F], &'a [F]);
impl Table<'_> {
    #[inline]
    fn at(self, i: usize) -> F {
        let width = self.0.len();
        debug_assert!(width.is_power_of_two());
        self.0[i & (width - 1)] * self.1[i >> width.trailing_zeros()]
    }
    // Four adjacent weights usually share the same high factor. A run
    // straddling a row boundary must use each index's own high factor.
    #[inline]
    fn four(self, i: usize) -> [F; 4] {
        let width = self.0.len();
        debug_assert!(width.is_power_of_two());
        let start = i & (width - 1);
        if let Some(row) = self.0[start..].first_chunk::<4>() {
            let scale = self.1[i >> width.trailing_zeros()];
            crate::plonk::hinoki::binary_field::independent_products(*row, [scale; 4])
        } else {
            std::array::from_fn(|k| self.at(i + k))
        }
    }
    // Summing equality weights over a coordinate eliminates that coordinate.
    // This also works at Boolean challenges, with no divisions.
    fn split(self, width: usize) -> (Vec<F>, Vec<F>) {
        assert!(width <= self.0.len());
        let mut lanes = vec![F::ZERO; width];
        let mut low = Vec::new();
        for chunk in self.0.chunks_exact(width) {
            let mut sum = F::ZERO;
            for (lane, &x) in lanes.iter_mut().zip(chunk) {
                *lane += x;
                sum += x
            }
            low.push(sum);
        }
        (lanes, low)
    }
}

struct Template {
    components: Vec<Components>,
    scales: Vec<[F; 7]>,
}

impl Plan {
    pub(in crate::plonk::hinoki) fn aligned_project(
        &self,
        g: (&[F], &[F]),
        l: (&[F], &[F]),
        order: Option<&slots::SlotOrder>,
    ) -> Option<(ProjectedSlots<'_>, F)> {
        self.layer_project(g, l, order, None)
    }

    pub(in crate::plonk::hinoki) fn hidden_order(&self) -> Vec<u32> {
        let layout = self.alignment.as_ref().unwrap();
        let mut order = vec![u32::MAX; self.blocks.iter().map(|b| b.hidden_len).sum()];
        for (b, p) in self.blocks.iter().zip(&layout.positions) {
            for i in 0..b.hidden_len {
                let dst = &mut order[p.hidden + p.lane + i * p.width];
                assert_eq!(*dst, u32::MAX);
                *dst = (b.hidden_start + i) as u32;
            }
        }
        order
    }

    pub(in crate::plonk::hinoki) fn layer_project(
        &self,
        g: (&[F], &[F]),
        l: (&[F], &[F]),
        order: Option<&slots::SlotOrder>,
        hidden: Option<(&[F], &[F], F, F)>,
    ) -> Option<(ProjectedSlots<'_>, F)> {
        let layout = self.alignment.as_ref()?;
        let gates = Table(g.0, g.1);
        let products = Table(l.0, l.1);
        let templates: Vec<_> = layout
            .groups
            .iter()
            .map(|&i| {
                let b = &self.blocks[i];
                let p = layout.positions[i];
                let (gs, gl) = gates.split(p.width);
                let (ls, ll) = products.split(p.width);
                let (hs, hl) = if b.hidden_len > 0 {
                    let (lo, hi, _, _) = hidden?;
                    Table(lo, hi).split(p.width)
                } else {
                    (vec![F::ZERO; p.width], vec![])
                };
                let scales = gs
                    .into_iter()
                    .zip(ls)
                    .zip(hs)
                    .map(|((x, y), z)| [x, y, x * y, z, z * x, z * y, z * x * y])
                    .collect();
                let gates = Table(&gl, g.1);
                let products = Table(&ll, l.1);
                let gate_index = |j| p.gate / p.width + (j - b.gate);
                let product_index = |j| p.product / p.width + (j - b.product);
                // Gates seed x, y and x*y. A single layer of products adds
                // z and its products with each of those three scales.
                let mut work = vec![Components([F::ZERO; 7]); b.work_len()];
                b.evaluate_with(
                    &mut work,
                    &|j| gates.at(gate_index(j)),
                    &|j| products.at(product_index(j)),
                    &|j| gates.four(gate_index(j)),
                    &|j| products.four(product_index(j)),
                );
                if b.hidden_len == 0 {
                    b.propagate(&mut work);
                } else {
                    let (_, hi, left, right) = hidden?;
                    b.layer_propagate(&mut work, |k, w| {
                        let q = Table(&hl, hi).at(p.hidden / p.width + k);
                        let [x, y, z, ..] = w.0;
                        let a = q * left;
                        let b = q * right;
                        let o = F::ZERO;
                        [
                            Components([o, o, o, a, o, o, o]),
                            Components([o, o, o, o, x * b, y * b, z * b]),
                        ]
                    });
                }
                work.copy_within(b.imports_start().., 1 + b.slots.len());
                work.truncate(1 + b.slots.len() + b.imports.len());
                Some(Template {
                    components: work,
                    scales,
                })
            })
            .collect::<Option<_>>()?;

        let prefix = order.map_or(0, |o| o.prefix);
        let bits = self.blocks.last()?.slots.end - prefix;
        // Finalized slots grow from the front. The tail holds the current
        // block's temporary registers and can be reused by the next block.
        let mut retained = 0;
        let mut capacity = bits;
        for (b, p) in self.blocks.iter().zip(&layout.positions).rev() {
            if p.width == 1 {
                capacity = capacity.max(retained + b.work_len());
            }
            if p.width == 1 || order.is_none() {
                retained += b.slots.len();
            }
        }
        let mut buffer = Vec::with_capacity(capacity);
        let mut offsets = vec![0; self.blocks.len()];
        let mut updates = Vec::new();
        let mut pending = vec![vec![]; self.blocks.len()];
        let mut constant = F::ZERO;
        for (i, b) in self.blocks.iter().enumerate().rev() {
            let p = layout.positions[i];
            let n = b.slots.len();
            let start = buffer.len();
            offsets[i] = start;
            if p.width == 1 {
                // Register zero holds the constant. Borrow the last finished
                // slot for it, or shift just the initial block into place.
                let base = start.saturating_sub(1);
                buffer.resize(base + b.work_len(), F::ZERO);
                let work = &mut buffer[base..];
                let saved = std::mem::replace(&mut work[0], F::ZERO);
                b.evaluate_with(
                    work,
                    &|j| gates.at(p.gate + (j - b.gate)),
                    &|j| products.at(p.product + (j - b.product)),
                    &|j| gates.four(p.gate + (j - b.gate)),
                    &|j| products.four(p.product + (j - b.product)),
                );
                if b.hidden_len == 0 {
                    constant += b.finish(i, work, &mut pending);
                } else {
                    for (reg, w) in std::mem::take(&mut pending[i]) {
                        work[reg] += w;
                    }
                    let (lo, hi, left, right) = hidden?;
                    b.layer_propagate(work, |k, w| {
                        let q = Table(lo, hi).at(p.hidden + k);
                        [q * left, q * right * w]
                    });
                    for (&(owner, r), &w) in b.imports.iter().zip(&work[b.imports_start()..]) {
                        pending[owner].push((r, w));
                    }
                    constant += work[0];
                }
                if start == 0 {
                    work.copy_within(1..1 + n, 0);
                } else {
                    work[0] = saved;
                }
                buffer.truncate(start + n);
                continue;
            }
            let t = &templates[p.group];
            let factors = t.scales[p.lane];
            let combine = |j: usize| {
                let mut sum = ProductSum::default();
                for (v, s) in t.components[j].0.into_iter().zip(factors) {
                    sum.add(v, s);
                }
                sum.sum()
            };
            constant += combine(0);
            if order.is_some() {
                if !pending[i].is_empty() {
                    updates.push((i, std::mem::take(&mut pending[i])));
                }
            } else {
                buffer.resize(start + n, F::ZERO);
                let output = &mut buffer[start..];
                for (j, w) in output.iter_mut().enumerate() {
                    *w = combine(j + 1)
                }
                for (register, weight) in std::mem::take(&mut pending[i]) {
                    output[register - 1] += weight;
                }
            }
            for (j, &(owner, r)) in b.imports.iter().enumerate() {
                pending[owner].push((r, combine(1 + n + j)));
            }
        }
        assert_eq!(buffer.len(), bits);
        Some((
            ProjectedSlots {
                plan: self,
                buffer,
                offsets: Some(offsets),
                shared: order.map(|_| slots::Shared { templates, updates }),
            },
            constant,
        ))
    }
}

impl super::Block {
    fn layer_propagate<C: super::execute::Coefficient>(
        &self,
        work: &mut [C],
        weights: impl Fn(usize, C) -> [C; 2],
    ) {
        let mut code = &*self.layered;
        let mut cursor = self.hidden_len;
        for j in (1 + self.slots.len()..self.imports_start()).rev() {
            let w = work[j];
            let nonlinear = code[0] & super::PRODUCT != 0;
            let mut send = |v: C| {
                let n = (code[0] & !super::PRODUCT) as usize;
                for &idx in &code[1..1 + n] {
                    work[idx as usize] += v;
                }
                code = &code[1 + n..];
            };
            send(w);
            if nonlinear {
                cursor -= 1;
                for v in weights(cursor, w) {
                    send(v);
                }
            }
        }
        assert!(code.is_empty() && cursor == 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batched_weights_match_individual_lookups_across_rows() {
        let high = [F::ONE, F::ZERO, F::from_bits(u128::MAX), F::from_bits(7)];
        let low = std::array::from_fn::<_, 8, _>(|i| F::from_bits((i as u128 + 1) << 120));
        for width in [1, 2, 4, 8] {
            let table = Table(&low[..width], &high);
            for i in 0..=width * high.len() - 4 {
                assert_eq!(table.four(i), std::array::from_fn(|k| table.at(i + k)));
            }
        }
    }
}
