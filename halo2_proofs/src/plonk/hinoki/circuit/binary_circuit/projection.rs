//! Optional reverse evaluation of the binary projection.
//!
//! Each block numbers its constant, witness slots, derived forms and imports
//! in that order. Only the builder can create block boundaries. Every import
//! targets an earlier block, so one reverse pass suffices. Keep the plan local
//! to the circuit: no proof or key bytes are parsed as instructions.

use super::{Affine, BinaryCircuit, Wire};
use crate::plonk::hinoki::binary_field::F128 as F;
use std::{
    collections::{HashMap, HashSet},
    ops::Range,
    sync::Arc,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Boundary {
    bits: usize,
    gates: usize,
    derived: usize,
    products: usize,
}

impl Boundary {
    pub(super) fn at(c: &BinaryCircuit) -> Self {
        Self {
            bits: c.bits,
            gates: c.gates.len(),
            derived: c.derived.len(),
            products: c.products.len(),
        }
    }
}

#[derive(Debug)]
pub(in crate::plonk::hinoki) struct Plan(Vec<Block>);

#[derive(Debug)]
struct Block {
    slots: Range<usize>,
    derived: Range<usize>,
    gate: usize,
    product: usize,
    // Each entry names the block and local register receiving this weight.
    imports: Vec<(usize, usize)>,
    gates: Vec<Arc<[u32]>>,
    definitions: Vec<Arc<[u32]>>,
}

// A change to one gate need not duplicate the whole program.
const PAGE: usize = 64;
const PRODUCT: u32 = 1 << 31;

fn intern(pool: &mut HashSet<Arc<[u32]>>, code: &mut Vec<u32>) -> Arc<[u32]> {
    let page = pool.get(code.as_slice()).cloned().unwrap_or_else(|| {
        let page: Arc<[u32]> = code.as_slice().into();
        pool.insert(page.clone());
        page
    });
    code.clear();
    page
}

// For y = a + (a+b)(a+c), the five input references reduce to three.
// Mark the output instead of the length so the evaluator can distinguish
// this four-word encoding from a general affine or product gate.
fn compact(gate: &[u32]) -> Option<[u32; 4]> {
    let &[out, header, a, 2, x, y, 2, u, v] = gate else {
        return None;
    };
    if header != PRODUCT | 1 {
        return None;
    }
    let other = |x, y| {
        if x == a {
            Some(y)
        } else if y == a {
            Some(x)
        } else {
            None
        }
    };
    Some([out | PRODUCT, a, other(x, y)?, other(u, v)?])
}

impl Plan {
    // Leave exceptionally wide circuits on the original evaluator if a local
    // register or form length cannot be represented in the compact format.
    pub(super) fn compile(c: &BinaryCircuit, cuts: Vec<Boundary>) -> Option<Self> {
        let mut pool = HashSet::new();
        let mut blocks: Vec<Block> = Vec::new();
        let mut from = Boundary::default();
        for to in cuts.into_iter().chain([Boundary::at(c)]) {
            if to == from {
                continue;
            }
            let slots = from.bits..to.bits;
            let derived = from.derived..to.derived;
            let base = 1 + slots.len();
            if slots.len() >= PRODUCT as usize {
                return None;
            }
            let mut imports = Vec::new();
            let mut indices = HashMap::new();
            let mut form = |code: &mut Vec<u32>, f: &Affine, flag| {
                let wires = c.wires(f);
                let len = u32::try_from(wires.len() + usize::from(f.constant())).ok()?;
                if len >= PRODUCT {
                    return None;
                }
                code.push(len | flag);
                if f.constant() {
                    code.push(0);
                }
                for wire in wires {
                    let register = match wire {
                        Wire::Witness(i) if slots.contains(&(i as usize)) => {
                            1 + (i as usize - slots.start)
                        }
                        Wire::Derived(i) if derived.contains(&(i as usize)) => {
                            base + (i as usize - derived.start)
                        }
                        _ => *indices.entry(wire).or_insert_with(|| {
                            let index = base + derived.len() + imports.len();
                            imports.push(match wire {
                                Wire::Witness(i) => {
                                    let i = i as usize;
                                    let b = blocks.partition_point(|block| block.slots.end <= i);
                                    (b, 1 + (i - blocks[b].slots.start))
                                }
                                Wire::Derived(i) => {
                                    let i = i as usize;
                                    let b = blocks.partition_point(|block| block.derived.end <= i);
                                    (b, 1 + blocks[b].slots.len() + (i - blocks[b].derived.start))
                                }
                            });
                            index
                        }),
                    };
                    code.push(u32::try_from(register).ok()?);
                }
                Some(())
            };

            let mut code = Vec::new();
            let mut gates = Vec::new();
            let range = from.gates..to.gates;
            for (i, (g, factors)) in c.gates_in(range.clone()).1.enumerate() {
                let start = code.len();
                code.push((1 + (g.output as usize - slots.start)) as u32);
                form(
                    &mut code,
                    &g.linear,
                    if factors.is_some() { PRODUCT } else { 0 },
                )?;
                if let Some([a, b]) = factors {
                    form(&mut code, a, 0)?;
                    form(&mut code, b, 0)?;
                    if let Some(short) = compact(&code[start..]) {
                        code.truncate(start);
                        code.extend(short);
                    }
                }
                if (i + 1) % PAGE == 0 || i + 1 == range.len() {
                    gates.push(intern(&mut pool, &mut code));
                }
            }
            let mut definitions = Vec::new();
            for (i, f) in c.derived[derived.clone()].iter().rev().enumerate() {
                form(&mut code, f, 0)?;
                if (i + 1) % PAGE == 0 || i + 1 == derived.len() {
                    definitions.push(intern(&mut pool, &mut code));
                }
            }
            blocks.push(Block {
                slots,
                derived,
                gate: from.gates,
                product: from.products,
                imports,
                gates,
                definitions,
            });
            from = to;
        }
        Some(Self(blocks))
    }

    pub(in crate::plonk::hinoki) fn project(
        &self,
        gate: impl Fn(usize) -> F + Sync,
        product: impl Fn(usize) -> F + Sync,
    ) -> (Vec<F>, F) {
        let workers = crate::multicore::current_num_threads();
        if workers > 1 && self.0.len() > 1 {
            return self.parallel(&gate, &product, workers);
        }
        let bits = self.0.last().map_or(0, |b| b.slots.end);
        let mut slots = vec![F::ZERO; bits];
        let mut pending = vec![Vec::new(); self.0.len()];
        let mut work = Vec::new();
        let mut constant = F::ZERO;
        for (i, block) in self.0.iter().enumerate().rev() {
            let end = 1 + block.slots.len() + block.derived.len();
            work.clear();
            work.resize(end + block.imports.len(), F::ZERO);
            for (index, weight) in std::mem::take(&mut pending[i]) {
                work[index] += weight;
            }
            block.evaluate(&mut work, &gate, &product);
            block.propagate(&mut work);
            constant += work[0];
            slots[block.slots.clone()].copy_from_slice(&work[1..1 + block.slots.len()]);
            for (&(owner, index), &weight) in block.imports.iter().zip(&work[end..]) {
                pending[owner].push((index, weight));
            }
        }
        (slots, constant)
    }

    // Each gate depends only on public weights. Only the reverse substitution
    // has to wait for contributions from later blocks.
    fn parallel(
        &self,
        gate: &(impl Fn(usize) -> F + Sync),
        product: &(impl Fn(usize) -> F + Sync),
        workers: usize,
    ) -> (Vec<F>, F) {
        use maybe_rayon::prelude::*;
        let mut slots = vec![F::ZERO; self.0.last().unwrap().slots.end];
        let mut pending = vec![Vec::new(); self.0.len()];
        let width = workers.min(8).min(self.0.len());
        let mut buffers = vec![Vec::new(); width];
        let mut next = vec![Vec::new(); width];
        let mut constant = F::ZERO;
        let mut stop = self.0.len();
        let evaluate = |blocks: &[Block], buffers: &mut [Vec<F>]| {
            buffers[..blocks.len()]
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, work)| {
                    let block = &blocks[i];
                    work.clear();
                    work.resize(
                        1 + block.slots.len() + block.derived.len() + block.imports.len(),
                        F::ZERO,
                    );
                    block.evaluate(work, gate, product);
                });
        };
        let mut finish = |blocks: &[Block], buffers: &mut [Vec<F>]| {
            stop -= blocks.len();
            for (i, block) in blocks.iter().enumerate().rev() {
                let work = &mut buffers[i];
                for (index, weight) in std::mem::take(&mut pending[stop + i]) {
                    work[index] += weight;
                }
                block.propagate(work);
                constant += work[0];
                slots[block.slots.clone()].copy_from_slice(&work[1..1 + block.slots.len()]);
                let end = 1 + block.slots.len() + block.derived.len();
                for (&(owner, index), &weight) in block.imports.iter().zip(&work[end..]) {
                    pending[owner].push((index, weight));
                }
            }
        };
        // All workers may prepare the next batch, but only the consumer
        // updates pending imports and writes the final slot vector.
        let mut chunks = self.0.rchunks(width);
        let mut ready = chunks.next().unwrap();
        evaluate(ready, &mut buffers);
        for blocks in chunks {
            crate::multicore::join(
                || finish(ready, &mut buffers),
                || evaluate(blocks, &mut next),
            );
            std::mem::swap(&mut buffers, &mut next);
            ready = blocks;
        }
        finish(ready, &mut buffers);
        (slots, constant)
    }
}

// A form is its length followed by that many destinations. Only a gate's
// linear form can have the product flag and two additional forms.
#[inline]
fn scatter(code: &mut &[u32], work: &mut [F], weight: F) -> bool {
    let header = code[0];
    let (indices, rest) = code[1..].split_at((header & !PRODUCT) as usize);
    *code = rest;
    for &i in indices {
        work[i as usize] += weight;
    }
    header & PRODUCT != 0
}

impl Block {
    fn evaluate(&self, work: &mut [F], gate: &impl Fn(usize) -> F, product: &impl Fn(usize) -> F) {
        let mut p = self.product;
        let mut i = self.gate;
        for page in &self.gates {
            let mut code = &page[..];
            while !code.is_empty() {
                let g = gate(i);
                i += 1;
                if code[0] & PRODUCT != 0 {
                    let l = product(p);
                    p += 1;
                    let r = l * g;
                    let (short, rest) = code.split_at(4);
                    work[(short[0] & !PRODUCT) as usize] += g;
                    work[short[1] as usize] += g + l + r;
                    work[short[2] as usize] += l;
                    work[short[3] as usize] += r;
                    code = rest;
                    continue;
                }
                work[code[0] as usize] += g;
                code = &code[1..];
                if scatter(&mut code, work, g) {
                    let l = product(p);
                    p += 1;
                    scatter(&mut code, work, l);
                    scatter(&mut code, work, l * g);
                }
            }
        }
    }

    fn propagate(&self, work: &mut [F]) {
        let mut j = 1 + self.slots.len() + self.derived.len();
        for page in &self.definitions {
            let mut code = &page[..];
            while !code.is_empty() {
                j -= 1;
                scatter(&mut code, work, work[j]);
            }
        }
    }
}
