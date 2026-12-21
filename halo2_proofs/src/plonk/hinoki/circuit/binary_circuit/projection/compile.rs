//! Translate the checked circuit into shared pages of block-local instructions.

use super::super::{Affine, BinaryCircuit, Wire};
use super::{
    Block, Boundary, Plan, COMPACT_FEEDBACK, LEFT_FEEDBACK, LEFT_SUM, PRODUCT, RIGHT_FEEDBACK, RUN,
};
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

impl Boundary {
    pub(in crate::plonk::hinoki::circuit::binary_circuit) fn at(c: &BinaryCircuit) -> Self {
        Self {
            bits: c.bits,
            gates: c.gates.len(),
            derived: c.derived.len(),
            products: c.products.len(),
        }
    }
}

// A change to one gate need not duplicate the whole program.
const PAGE: usize = 64;

// All pages are already interned by value. The pool owns every page until
// compilation ends, so a sequence of page addresses identifies one program.
#[derive(Default)]
struct Programs(HashMap<Vec<*const u32>, super::Program>);

impl Programs {
    fn intern(&mut self, pages: Vec<Arc<[u32]>>) -> super::Program {
        let key = pages.iter().map(|page| page.as_ptr()).collect();
        self.0.entry(key).or_insert_with(|| pages.into()).clone()
    }
}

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
    if header != PRODUCT | 1 || a & PRODUCT != 0 {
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

// A carry gate often shares a long XOR with a sum in the same block.
// For y = a + left * (a+c) and s = left+c, use left = s+c.
// The sum may instead be on the right. Keep the order of the factors
// because their weights differ. Always match the entire XOR, constants
// included. The two high bits mark a shared sum and its side.
fn shared_sum(
    gate: &[u32],
    sums: &HashMap<&[u32], u32>,
    lookup: &mut Vec<u32>,
) -> Option<[u32; 4]> {
    let &[out, header, a, len, ref rest @ ..] = gate else {
        return None;
    };
    if header != PRODUCT | 1 || a & PRODUCT != 0 {
        return None;
    }
    let (left, right) = rest.split_at(len as usize);
    lookup.clear();
    let (terms, side, carry) = match (left, right) {
        (_, &[2, first, c]) if first == a && c != u32::MAX => {
            lookup.extend_from_slice(left);
            lookup.push(c);
            // A sum built as rest + c + a also represents (a + rest) + c.
            // Try the original order first and keep a leading constant fixed.
            if let Some(&sum) = sums.get(lookup.as_slice()) {
                return (sum & PRODUCT == 0).then_some([out | PRODUCT, a | PRODUCT, sum, c]);
            }
            let start = usize::from(left.first() == Some(&0));
            if left.get(start) != Some(&a) {
                return None;
            }
            lookup[start..].rotate_left(1);
            (lookup.as_slice(), 0, c)
        }
        // The first bit has no incoming carry.
        (_, &[1, first]) if first == a => (left, 0, u32::MAX),
        (&[first, c], &[_, ref rhs @ ..]) if first == a && c != u32::MAX => {
            // The right factor is a + rest. Its sum was defined as
            // c + rest + a, with the optional constant stored first.
            let start = usize::from(rhs.first() == Some(&0));
            if rhs.get(start) != Some(&a) {
                return None;
            }
            lookup.extend_from_slice(&rhs[..start]);
            lookup.push(c);
            lookup.extend_from_slice(&rhs[start + 1..]);
            lookup.push(a);
            (lookup.as_slice(), PRODUCT, c)
        }
        _ => return None,
    };
    let sum = *sums.get(terms)?;
    (sum & PRODUCT == 0).then_some([out | PRODUCT, a | PRODUCT, sum | side, carry])
}

// Reuse a previous definition whose interior matches the current XOR.
// If old = a + shared + b, the same shared terms can be read as old+a+b.
// Retain both endpoints. Equal constant bits cancel each other.
fn shorten(
    code: &mut Vec<u32>,
    form: &[u32],
    register: u32,
    shared: &HashMap<&[u32], (u32, &[u32])>,
) {
    if form.len() >= 7 {
        let start = 1 + usize::from(form[0] == 0);
        for tail in [2, 1, 3, 4] {
            let end = form.len() - tail;
            let Some(&(old, previous)) = shared.get(&form[start..end]) else {
                continue;
            };
            let head = 1 + usize::from(previous[0] == 0);
            let constant = start != head;
            let len = 4 + tail + usize::from(constant);
            if old >= register || len >= form.len() {
                continue;
            }
            code.push(len as u32);
            if constant {
                code.push(0);
            }
            code.push(form[start - 1]);
            code.push(old);
            code.push(previous[head - 1]);
            code.push(previous[previous.len() - 1]);
            code.extend_from_slice(&form[end..]);
            return;
        }
    }
    // Some wide XORs concatenate two sums, each with its own endpoints.
    // Only try the more expensive search when the simple match failed.
    if form.len() >= 64 {
        let start = code.len();
        code.push(0);
        let skip = usize::from(form[0] == 0);
        code.extend_from_slice(&form[..skip]);
        let terms = &form[skip..];
        let (left, right) = terms.split_at(terms.len() / 2);
        if reuse_half(code, left, register, shared) && reuse_half(code, right, register, shared) {
            code[start] = (code.len() - start - 1) as u32;
            return;
        }
        code.truncate(start);
    }
    code.push(form.len() as u32);
    code.extend_from_slice(form);
}

// Replace a matching interior by its earlier register and the terms
// outside that interior in the earlier definition. Keep the unmatched
// edges of this half too. Each half emits at most eleven terms.
fn reuse_half(
    code: &mut Vec<u32>,
    half: &[u32],
    register: u32,
    shared: &HashMap<&[u32], (u32, &[u32])>,
) -> bool {
    for start in 0..=3 {
        for tail in 0..=4 {
            let end = half.len() - tail;
            let Some(&(old, previous)) = shared.get(&half[start..end]) else {
                continue;
            };
            if old >= register {
                continue;
            }
            let head = 1 + usize::from(previous[0] == 0);
            code.extend_from_slice(&half[..start]);
            code.push(old);
            code.extend_from_slice(&previous[..head]);
            code.push(previous[previous.len() - 1]);
            code.extend_from_slice(&half[end..]);
            return true;
        }
    }
    false
}

// Consecutive definitions often target the same columns, each shifted
// down by one register. Transpose the run only if none of those writes
// can change another source in the run. Destinations can overlap.
pub(super) fn encode_runs(mut page: &[u32], mut end: usize, code: &mut Vec<u32>) {
    while !page.is_empty() {
        let width = page[0] as usize;
        let stride = 1 + width;
        let first = &page[1..stride];
        let mut count = 1;
        for row in page[stride..].chunks_exact(stride) {
            if row[0] != page[0]
                || !first.iter().zip(&row[1..]).all(|(&high, &low)| {
                    high.checked_sub(count as u32) == Some(low)
                        && ((high as usize) < end - count - 1 || low as usize >= end)
                })
            {
                break;
            }
            count += 1;
        }
        let (run, rest) = page.split_at(count * stride);
        if count >= 4 && width != 0 {
            code.extend([RUN | width as u32, count as u32]);
            code.extend_from_slice(first);
        } else {
            code.extend_from_slice(run);
        }
        end -= count;
        page = rest;
    }
}

// Preserve all four words of each compact gate implicitly. The output
// advances by one, and the feedback register is always output minus one.
fn run_step([out, a, sum, c]: [u32; 4]) -> Option<[u32; 4]> {
    let out = out & !PRODUCT;
    let prev = out - 1;
    if a & PRODUCT == 0 {
        return (c == prev).then_some([COMPACT_FEEDBACK, out, a, sum]);
    }
    let a = a & !PRODUCT;
    if c == prev && sum & PRODUCT == 0 {
        return Some([LEFT_SUM, out, a, sum]);
    }
    if a != prev || c == u32::MAX {
        return None;
    }
    let kind = if sum & PRODUCT == 0 {
        LEFT_FEEDBACK
    } else {
        RIGHT_FEEDBACK
    };
    Some([kind, out, c, sum & !PRODUCT])
}

fn append_short(code: &mut Vec<u32>, previous: Option<usize>, short: [u32; 4]) -> Option<usize> {
    let Some([kind, out, x, s]) = run_step(short) else {
        code.extend(short);
        return None;
    };
    if let Some(start) = previous {
        let (count, [k, first, a, b]) = match code[start..] {
            [PRODUCT, n, k, y, a, b] => (n, [k, y, a, b]),
            [y, a, b, c] => (1, run_step([y, a, b, c]).unwrap()),
            _ => unreachable!("previous carry ends at the next instruction"),
        };
        if k == kind
            && first + count == out
            && a.checked_add(count) == Some(x)
            && b.checked_add(count) == Some(s)
        {
            code.truncate(start);
            code.extend([PRODUCT, count + 1, kind, first, a, b]);
            return Some(start);
        }
    }
    let start = code.len();
    code.extend(short);
    Some(start)
}

impl Plan {
    // Leave exceptionally wide circuits on the original evaluator if a local
    // register or form length cannot be represented in the compact format.
    pub(in crate::plonk::hinoki::circuit::binary_circuit) fn compile(
        c: &BinaryCircuit,
        cuts: Vec<Boundary>,
    ) -> Option<Self> {
        let mut pool = HashSet::new();
        let mut programs = Programs::default();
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

            // Assign local register numbers once. The two lookup tables borrow
            // the original definitions only while compiling this block.
            let mut raw = Vec::new();
            let mut ranges = Vec::with_capacity(derived.len());
            for f in &c.derived[derived.clone()] {
                let start = raw.len();
                form(&mut raw, f, 0)?;
                ranges.push(start + 1..raw.len());
            }
            let mut sums = HashMap::new();
            let mut shared = HashMap::new();
            for (i, range) in ranges.iter().enumerate() {
                let terms = &raw[range.clone()];
                let register = u32::try_from(base + i).ok()?;
                sums.insert(terms, register);
                if terms.len() >= 5 {
                    let start = 1 + usize::from(terms[0] == 0);
                    shared
                        .entry(&terms[start..terms.len() - 1])
                        .or_insert((register, terms));
                }
            }
            let mut lookup = Vec::new();
            let mut code = Vec::new();
            let mut gates = Vec::new();
            let mut previous = None;
            let range = from.gates..to.gates;
            for (i, (g, factors)) in c.gates_in(range.clone()).1.enumerate() {
                let start = code.len();
                code.push((1 + (g.output as usize - slots.start)) as u32);
                form(
                    &mut code,
                    &g.linear,
                    if factors.is_some() { PRODUCT } else { 0 },
                )?;
                let last = previous.take();
                if let Some([a, b]) = factors {
                    form(&mut code, a, 0)?;
                    form(&mut code, b, 0)?;
                    if let Some(short) = compact(&code[start..])
                        .or_else(|| shared_sum(&code[start..], &sums, &mut lookup))
                    {
                        code.truncate(start);
                        previous = append_short(&mut code, last, short);
                    }
                }
                if (i + 1) % PAGE == 0 || i + 1 == range.len() {
                    gates.push(intern(&mut pool, &mut code));
                    previous = None;
                }
            }
            let mut definitions = Vec::new();
            let mut page = Vec::new();
            let mut end = base + derived.len();
            for (i, range) in ranges.into_iter().rev().enumerate() {
                let register = (base + derived.len() - 1 - i) as u32;
                shorten(&mut page, &raw[range], register, &shared);
                if (i + 1) % PAGE == 0 || i + 1 == derived.len() {
                    encode_runs(&page, end, &mut code);
                    page.clear();
                    end = register as usize;
                    definitions.push(intern(&mut pool, &mut code));
                }
            }
            blocks.push(Block {
                slots,
                derived,
                gate: from.gates,
                product: from.products,
                imports,
                gates: programs.intern(gates),
                definitions: programs.intern(definitions),
            });
            from = to;
        }
        Some(Self {
            blocks,
            alignment: None,
            schedules: Default::default(),
            incoming: Default::default(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plonk::hinoki::binary_field::F128 as F;

    #[test]
    fn feedback_runs_match_individual_gates_on_both_sides() {
        for n in 2..=PAGE as u32 {
            for (kind, first) in [
                (LEFT_SUM, [PRODUCT | 65, PRODUCT | 1, 130, 64]),
                (LEFT_FEEDBACK, [PRODUCT | 65, PRODUCT | 64, 130, 1]),
                (
                    RIGHT_FEEDBACK,
                    [PRODUCT | 65, PRODUCT | 64, PRODUCT | 130, 1],
                ),
                (COMPACT_FEEDBACK, [PRODUCT | 65, 1, 130, 64]),
            ] {
                let mut packed = Vec::new();
                let mut plain = Vec::new();
                let mut previous = None;
                for i in 0..n {
                    let gate = first.map(|r| r + i);
                    plain.extend(gate);
                    previous = append_short(&mut packed, previous, gate);
                }
                assert_eq!(packed.len(), 6);
                assert_eq!(&packed[..3], &[PRODUCT, n, kind]);
                let eval = |page: Vec<u32>| {
                    let block = Block {
                        slots: 0..193,
                        derived: 0..0,
                        gate: 3,
                        product: 7,
                        imports: vec![],
                        gates: Arc::from([Arc::from(page)]),
                        definitions: Arc::from([]),
                    };
                    let mut work = vec![F::ONE; block.work_len()];
                    block.evaluate(&mut work, &|i| F::from_bits(i as u128 + 5), &|i| {
                        F::from_bits(i as u128 * 17)
                    });
                    work
                };
                assert_eq!(eval(packed), eval(plain));
            }
        }
    }
}
