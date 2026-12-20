//! Evaluate gate weights independently, then substitute derived forms in reverse order.

use super::{Block, Plan, PRODUCT};
use crate::plonk::hinoki::binary_field::F128 as F;

impl Plan {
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
            work.clear();
            work.resize(block.work_len(), F::ZERO);
            block.evaluate(&mut work, &gate, &product);
            constant += block.finish(i, &mut work, &mut pending);
            slots[block.slots.clone()].copy_from_slice(&work[1..1 + block.slots.len()]);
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
                    work.resize(block.work_len(), F::ZERO);
                    block.evaluate(work, gate, product);
                });
        };
        let mut finish = |blocks: &[Block], buffers: &mut [Vec<F>]| {
            stop -= blocks.len();
            for (i, block) in blocks.iter().enumerate().rev() {
                let work = &mut buffers[i];
                constant += block.finish(stop + i, work, &mut pending);
                slots[block.slots.clone()].copy_from_slice(&work[1..1 + block.slots.len()]);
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
    fn imports_start(&self) -> usize {
        1 + self.slots.len() + self.derived.len()
    }

    fn work_len(&self) -> usize {
        self.imports_start() + self.imports.len()
    }

    // Gate evaluation only adds public weights, so it can run before the
    // later blocks finish. Substitution must see all their contributions.
    fn finish(&self, index: usize, work: &mut [F], pending: &mut [Vec<(usize, F)>]) -> F {
        for (register, weight) in std::mem::take(&mut pending[index]) {
            work[register] += weight;
        }
        self.propagate(work);
        let imports = &work[self.imports_start()..];
        for (&(owner, register), &weight) in self.imports.iter().zip(imports) {
            pending[owner].push((register, weight));
        }
        work[0]
    }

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
        let mut j = self.imports_start();
        for page in &self.definitions {
            let mut code = &page[..];
            while !code.is_empty() {
                j -= 1;
                scatter(&mut code, work, work[j]);
            }
        }
    }
}
