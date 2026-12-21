//! Put the repeated, binary-only slots first. All remaining slots retain
//! their relative order, including every arithmetic word-addition interval.
use super::{Plan, ProductSum, Table, Template, F};
use std::ops::Range;

struct Segment {
    source: Range<usize>,
    first: usize,
    stride: usize,
}

pub(in crate::plonk::hinoki) struct SlotOrder {
    segments: Vec<Segment>,
    pub(in crate::plonk::hinoki) prefix: usize,
}

impl Plan {
    pub(in crate::plonk::hinoki) fn slot_order(
        &self,
        rows: usize,
        binary_only: impl Fn(Range<usize>) -> bool,
    ) -> Option<SlotOrder> {
        let layout = self.alignment.as_ref()?;
        let mut prefix = 0;
        let mut starts = Vec::new();
        for &id in &layout.groups {
            let width = layout.positions[id].width;
            if width > rows {
                return None;
            }
            starts.push(prefix);
            prefix += width * self.blocks[id].slots.len();
        }
        let mut next = prefix;
        let mut segments = Vec::new();
        for (b, p) in self.blocks.iter().zip(&layout.positions) {
            if b.slots.is_empty() {
                continue;
            }
            let first = if p.width == 1 {
                let start = next;
                next += b.slots.len();
                start
            } else {
                if !binary_only(b.slots.clone()) {
                    return None;
                }
                starts[p.group] + p.lane
            };
            segments.push(Segment {
                source: b.slots.clone(),
                first,
                stride: p.width,
            });
        }
        assert_eq!(next, self.blocks.last()?.slots.end);
        Some(SlotOrder { segments, prefix })
    }
}

impl SlotOrder {
    pub(in crate::plonk::hinoki) fn index(&self, i: usize) -> usize {
        let seg = &self.segments[self.segments.partition_point(|s| s.source.end <= i)];
        seg.first + (i - seg.source.start) * seg.stride
    }

    pub(in crate::plonk::hinoki) fn reorder<T: Copy + Default>(&self, input: &[T]) -> Vec<T> {
        let mut dst = vec![T::default(); input.len()];
        for s in &self.segments {
            let src = &input[s.source.clone()];
            if s.stride == 1 {
                dst[s.first..s.first + src.len()].copy_from_slice(src);
            } else {
                for (i, &x) in src.iter().enumerate() {
                    dst[s.first + i * s.stride] = x;
                }
            }
        }
        dst
    }
}

pub(in crate::plonk::hinoki::circuit::binary_circuit::projection) struct Shared {
    pub(super) templates: Vec<Template>,
    pub(super) updates: Vec<(usize, Vec<(usize, F)>)>,
}

impl Shared {
    // Packed address = base + width * local_slot + lane. The low row
    // coordinates select the lane for every slot in this group. Contract
    // those coordinates with each of the three lane scales just once.
    pub(in crate::plonk::hinoki::circuit::binary_circuit::projection) fn evaluate(
        &self,
        plan: &Plan,
        rows: &[F],
        columns: &[F],
        address: impl Fn(usize) -> usize,
    ) -> F {
        let layout = plan.alignment.as_ref().unwrap();
        let mut result = ProductSum::default();
        let mut lanes = vec![];
        let mut high = vec![];
        for (&id, t) in layout.groups.iter().zip(&self.templates) {
            let slots = &plan.blocks[id].slots;
            let width = t.scales.len();
            if lanes.len() != width {
                (lanes, high) = Table(rows, columns).split(width);
            }
            let base = address(slots.start);
            debug_assert_eq!(base % width, 0);
            let mut scales = [F::ZERO; 3];
            for (scale, &lane) in t.scales.iter().zip(&lanes) {
                for (out, &x) in scales.iter_mut().zip(scale) {
                    *out += lane * x;
                }
            }
            let mut pos = base / width;
            let mut offset = 0;
            while offset < slots.len() {
                let row = pos % high.len();
                let count = (slots.len() - offset).min(high.len() - row);
                let mut part = ProductSum::default();
                let mut terms: [ProductSum; 3] = Default::default();
                let coefficients = &t.components[1 + offset..1 + offset + count];
                for (entry, &weight) in coefficients.iter().zip(&high[row..row + count]) {
                    for (term, x) in terms.iter_mut().zip(entry.0) {
                        term.add(x, weight);
                    }
                }
                for (term, scale) in terms.into_iter().zip(scales) {
                    part.add(term.sum(), scale);
                }
                result.add(part.sum(), columns[pos / high.len()]);
                offset += count;
                pos += count;
            }
        }
        for (id, updates) in &self.updates {
            let first = address(plan.blocks[*id].slots.start);
            let stride = layout.positions[*id].width;
            for &(register, weight) in updates {
                result.add(
                    weight,
                    Table(rows, columns).at(first + (register - 1) * stride),
                );
            }
        }
        result.sum()
    }
}
