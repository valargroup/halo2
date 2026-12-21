//! Interleaved Reed–Solomon encoding on binary subspaces and BLAKE3
//! multiproofs. A Merkle leaf contains all lanes at a single evaluation point.

#[cfg(hinoki_paged)]
use crate::plonk::hinoki::zeros;
use alloc::{vec, vec::Vec};
#[cfg(feature = "std")]
use std::sync::Mutex;

#[cfg(not(feature = "std"))]
use spin::Mutex;

use crate::plonk::hinoki::LazyLock;

use crate::multicore::prelude::*;

use crate::plonk::hinoki::binary_field::{ProductSum, F128 as F};

pub(in crate::plonk::hinoki) type Hash = [u8; 32];

/// Locks `mutex`, which no holder panics while holding.
#[cfg(feature = "std")]
fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap()
}

/// Locks `mutex`.
#[cfg(not(feature = "std"))]
fn lock<T>(mutex: &Mutex<T>) -> spin::MutexGuard<'_, T> {
    mutex.lock()
}

#[derive(Clone, Copy)]
pub(super) struct Code {
    pub(super) message_log: usize,
    pub(super) lanes_log: usize,
    pub(super) log_inv_rate: usize,
}

impl Code {
    pub(super) fn positions(self) -> usize {
        1 << (self.message_log - self.lanes_log + self.log_inv_rate)
    }

    pub(super) fn lanes(self) -> usize {
        1 << self.lanes_log
    }

    #[cfg(test)]
    fn commit(self, message: &[F]) -> Oracle {
        assert_eq!(message.len(), 1 << self.message_log);
        let log = self.message_log - self.lanes_log;
        let basis = NovelBasis::new(log);
        let twiddles = basis.twiddles(log);
        let mut codeword = vec![F::ZERO; self.positions() * self.lanes()];
        let transform = |coset: usize, block: &mut [F]| {
            block.copy_from_slice(message);
            let offset = F::from_bits((coset * (message.len() / self.lanes())) as u128);
            basis.evaluate_coset(block, self.lanes(), offset, &twiddles);
        };
        #[cfg(feature = "multicore")]
        codeword
            .par_chunks_mut(message.len())
            .enumerate()
            .for_each(|(i, block)| transform(i, block));
        #[cfg(not(feature = "multicore"))]
        codeword
            .chunks_mut(message.len())
            .enumerate()
            .for_each(|(i, block)| transform(i, block));

        let leaves = hash_leaves(&codeword, self.lanes());
        Oracle::new(self, RowSource::Encoded(codeword), leaves)
    }

    /// Hash each coset as it is encoded. Keep the message and salt seed so
    /// sampled rows can be regenerated after the root is bound.
    pub(super) fn commit_salted(self, message: &[F], seed: Hash) -> Oracle {
        assert_eq!(message.len(), 1 << self.message_log);
        let log = self.message_log - self.lanes_log;
        if crate::plonk::hinoki::lowmem::active() && log > 0 {
            return self.commit_salted_roots(message, seed);
        }
        let rows_per_coset = 1 << log;
        let basis = NovelBasis::new(log);
        let twiddles = basis.twiddles(log);
        let mut leaves = vec![[0; 32]; self.positions()];
        let scratch = || (vec![F::ZERO; message.len()], vec![[0; 32]; rows_per_coset]);
        let hash_coset = |(block, salts): &mut (Vec<F>, Vec<Hash>),
                          (coset, leaves): (usize, &mut [Hash])| {
            let first_row = coset * rows_per_coset;
            block.copy_from_slice(message);
            basis.evaluate_coset(
                block,
                self.lanes(),
                F::from_bits(first_row as u128),
                &twiddles,
            );

            let mut stream = blake3::Hasher::new_keyed(&seed).finalize_xof();
            stream.set_position((first_row * size_of::<Hash>()) as u64);
            stream.fill(salts.as_flattened_mut());
            hash_salted_leaves(block, salts, self.lanes(), leaves);
        };
        #[cfg(feature = "multicore")]
        leaves
            .par_chunks_mut(rows_per_coset)
            .enumerate()
            .for_each_init(scratch, hash_coset);
        #[cfg(not(feature = "multicore"))]
        {
            let mut scratch = scratch();
            for coset in leaves.chunks_mut(rows_per_coset).enumerate() {
                hash_coset(&mut scratch, coset);
            }
        }

        Oracle::new(
            self,
            RowSource::Salted {
                message: message.to_vec(),
                seed,
            },
            leaves,
        )
    }

    /// [`Self::commit_salted`] keeping only the tree above the coset roots.
    /// Queried cosets are encoded and hashed again when opened.
    #[cfg(not(hinoki_paged))]
    fn commit_salted_roots(self, message: &[F], seed: Hash) -> Oracle {
        let log = self.message_log - self.lanes_log;
        let cosets = self.positions() >> log;
        let source = RowSource::Salted {
            message: message.to_vec(),
            seed,
        };
        let mut roots = Vec::with_capacity(cosets);
        for coset in 0..cosets {
            let (_, levels) = coset_subtree(self, &source, coset);
            roots.push(levels.last().unwrap()[0]);
        }
        let mut levels = vec![Vec::new(); log];
        levels.push(roots);
        while levels.last().unwrap().len() > 1 {
            levels.push(hash_parents(levels.last().unwrap()));
        }
        Oracle {
            code: self,
            source,
            levels,
            lower: log,
            opened: Mutex::new(None),
        }
    }

    /// The same commitment on a paged device, where a message the page cache can't hold
    /// keeps its cosets instead. Encoding one again costs two page reads for each of its
    /// pages, and keeping it costs nothing more: its pages were written out while it was
    /// encoded.
    #[cfg(hinoki_paged)]
    fn commit_salted_roots(self, message: &[F], seed: Hash) -> Oracle {
        let log = self.message_log - self.lanes_log;
        let cosets = self.positions() >> log;
        let keep = size_of_val(message) > CACHE_BYTES / 2;
        let mut roots = Vec::with_capacity(cosets);
        let mut kept = Vec::new();
        for coset in 0..cosets {
            let (rows, levels) = coset_subtree(self, message, &seed, coset, keep);
            roots.push(levels.last().unwrap()[0]);
            if keep {
                kept.push((rows, levels));
            }
        }
        let mut levels = vec![Vec::new(); log];
        levels.push(roots);
        while levels.last().unwrap().len() > 1 {
            levels.push(hash_parents(levels.last().unwrap()));
        }
        Oracle {
            code: self,
            source: RowSource::Salted {
                message: if keep { Vec::new() } else { message.to_vec() },
                seed,
            },
            levels,
            lower: log,
            cosets: kept,
            opened: Mutex::new(None),
        }
    }

    fn evaluate_rows(self, message: &[F], positions: &[usize]) -> Vec<F> {
        let lanes = self.lanes();
        let log = self.message_log - self.lanes_log;
        let basis = NovelBasis::new(log);
        let evaluate = |position: usize, log, coefficients: &[F], output: &mut [F]| {
            let weights = basis.at(log, F::from_bits(position as u128));
            let mut sums: Vec<_> = (0..lanes).map(|_| ProductSum::default()).collect();
            for (words, weight) in coefficients.chunks_exact(lanes).zip(weights) {
                for (sum, &word) in sums.iter_mut().zip(words) {
                    sum.add(word, weight);
                }
            }
            for (value, sum) in output.iter_mut().zip(sums) {
                *value = sum.sum();
            }
        };
        let mut ordered: Vec<_> = positions.iter().copied().zip(0..positions.len()).collect();
        ordered.sort_unstable();
        let mut values = vec![F::ZERO; positions.len() * lanes];
        let mut folded = Vec::new();
        for queries in ordered.chunk_by(|a, b| a.0 >> log == b.0 >> log) {
            if log == 0 || queries.len() == 1 {
                for &(position, index) in queries {
                    evaluate(
                        position,
                        log,
                        message,
                        &mut values[index * lanes..][..lanes],
                    );
                }
                continue;
            }
            // The highest basis coordinate is constant on each half of
            // this coset. Share its contraction across the queried rows.
            let half = 1 << (log - 1);
            let mut upper_half = queries[0].0 & half != 0;
            let at = basis.subspace(log - 1, F::from_bits(queries[0].0 as u128));
            let (lo, hi) = message.split_at(message.len() / 2);
            folded.clear();
            folded.extend(lo.iter().zip(hi).map(|(&a, &b)| a + b * at));
            for &(position, index) in queries {
                if (position & half != 0) != upper_half {
                    for (value, &coefficient) in folded.iter_mut().zip(hi) {
                        *value += coefficient;
                    }
                    upper_half = !upper_half;
                }
                evaluate(
                    position,
                    log - 1,
                    &folded,
                    &mut values[index * lanes..][..lanes],
                );
            }
        }
        values
    }
}

/// The normalized subspace polynomial S_i is zero on the span of
/// 1, X, ..., X^(i-1), and S_i(X^i) is one. The basis polynomial with index j
/// is the product of S_i over the set bits i of j.
pub(super) struct NovelBasis {
    normalizers: Vec<F>,
    inverses: Vec<F>,
}

impl NovelBasis {
    pub(super) fn new(log: usize) -> Self {
        let mut normalizers = Vec::with_capacity(log);
        for i in 0..log {
            let mut value = F::from_bits(1 << i);
            for &norm in &normalizers {
                value *= value + norm;
            }
            normalizers.push(value);
        }
        let inverses = normalizers.iter().map(|v| v.inverse()).collect();
        Self {
            normalizers,
            inverses,
        }
    }

    pub(super) fn at(&self, log: usize, point: F) -> Vec<F> {
        self.scaled_at(log, point, F::ONE)
    }

    pub(super) fn scaled_at(&self, log: usize, point: F, weight: F) -> Vec<F> {
        let mut output = Vec::with_capacity(1 << log);
        output.push(weight);
        let mut value = point;
        for i in 0..log {
            let normalized = value * self.inverses[i];
            for j in 0..output.len() {
                output.push(output[j] * normalized);
            }
            value *= value + self.normalizers[i];
        }
        output
    }

    fn subspace(&self, i: usize, mut point: F) -> F {
        for &norm in &self.normalizers[..i] {
            point *= point + norm;
        }
        point * self.inverses[i]
    }

    fn twiddles(&self, log: usize) -> Vec<Vec<F>> {
        (0..log)
            .map(|i| {
                let mut values = Vec::with_capacity(1 << (log - i - 1));
                values.push(F::ZERO);
                for bit in i + 1..log {
                    let delta = self.subspace(i, F::from_bits(1 << bit));
                    for j in 0..values.len() {
                        values.push(values[j] + delta);
                    }
                }
                values
            })
            .collect()
    }

    #[cfg(not(hinoki_paged))]
    fn evaluate_coset(&self, values: &mut [F], lanes: usize, mut offset: F, twiddles: &[Vec<F>]) {
        let shifts: Vec<_> = self
            .normalizers
            .iter()
            .zip(&self.inverses)
            .map(|(&norm, &inverse)| {
                let shift = offset * inverse;
                offset *= offset + norm;
                shift
            })
            .collect();

        // Combine consecutive butterflies so each four-lane group is read
        // once per two stages. The cosets share the twiddles by linearity.
        let mut stages = (0..twiddles.len()).rev();
        while let Some(i) = stages.next() {
            let block_width = lanes << (i + 1);
            if let Some(j) = stages.next() {
                let n = block_width / 4;
                for (k, block) in values.chunks_exact_mut(block_width).enumerate() {
                    let high = twiddles[i][k] + shifts[i];
                    let low_left = twiddles[j][2 * k] + shifts[j];
                    let low_right = twiddles[j][2 * k + 1] + shifts[j];
                    let (left, right) = block.split_at_mut(2 * n);
                    let (a, b) = left.split_at_mut(n);
                    let (c, d) = right.split_at_mut(n);
                    for k in 0..n {
                        let upper_a = a[k] + c[k] * high;
                        let upper_b = b[k] + d[k] * high;
                        let upper_c = upper_a + c[k];
                        let upper_d = upper_b + d[k];
                        a[k] = upper_a + upper_b * low_left;
                        b[k] = a[k] + upper_b;
                        c[k] = upper_c + upper_d * low_right;
                        d[k] = c[k] + upper_d;
                    }
                }
            } else {
                for (block, &twiddle) in values.chunks_exact_mut(block_width).zip(&twiddles[i]) {
                    let (low, high) = block.split_at_mut(block_width / 2);
                    let twiddle = twiddle + shifts[i];
                    for (a, b) in low.iter_mut().zip(high) {
                        *a += *b * twiddle;
                        *b += *a;
                    }
                }
            }
        }
    }

    /// The entries of [`Self::scaled_at`] in order, each worked out when it is asked for, in
    /// place of a table that a paged device pages out as it is built and back in for each
    /// use. An entry costs one multiplication either way.
    #[cfg(hinoki_paged)]
    pub(super) fn walk(&self, log: usize, point: F, weight: F) -> BasisWalk {
        let mut factors = Vec::with_capacity(log);
        let mut value = point;
        for i in 0..log {
            factors.push(value * self.inverses[i]);
            value *= value + self.normalizers[i];
        }
        BasisWalk {
            factors,
            products: vec![weight; log + 1],
            index: 0,
        }
    }

    /// What a coset's offset adds to each stage's twiddles.
    #[cfg(hinoki_paged)]
    fn shifts(&self, mut offset: F) -> Vec<F> {
        self.normalizers
            .iter()
            .zip(&self.inverses)
            .map(|(&norm, &inverse)| {
                let shift = offset * inverse;
                offset *= offset + norm;
                shift
            })
            .collect()
    }

    /// [`Self::stages`] for every stage of a coset at `offset`.
    #[cfg(hinoki_paged)]
    fn evaluate_coset(&self, values: &mut [F], lanes: usize, offset: F, twiddles: &[Vec<F>]) {
        Self::stages(
            values,
            lanes,
            &self.shifts(offset),
            twiddles,
            twiddles.len(),
            0,
        );
    }

    /// The stages below `top` on `values`, which are block `index` of the blocks stage
    /// `top - 1` works in.
    #[cfg(hinoki_paged)]
    fn stages(
        values: &mut [F],
        lanes: usize,
        shifts: &[F],
        twiddles: &[Vec<F>],
        top: usize,
        index: usize,
    ) {
        // Combine consecutive butterflies so each four-lane group is read
        // once per two stages. The cosets share the twiddles by linearity.
        let mut stages = (0..top).rev();
        while let Some(i) = stages.next() {
            let block_width = lanes << (i + 1);
            let first = index << (top - 1 - i);
            if let Some(j) = stages.next() {
                let n = block_width / 4;
                for (k, block) in values.chunks_exact_mut(block_width).enumerate() {
                    let k = first + k;
                    let high = twiddles[i][k] + shifts[i];
                    let low_left = twiddles[j][2 * k] + shifts[j];
                    let low_right = twiddles[j][2 * k + 1] + shifts[j];
                    let (left, right) = block.split_at_mut(2 * n);
                    let (a, b) = left.split_at_mut(n);
                    let (c, d) = right.split_at_mut(n);
                    for k in 0..n {
                        let upper_a = a[k] + c[k] * high;
                        let upper_b = b[k] + d[k] * high;
                        let upper_c = upper_a + c[k];
                        let upper_d = upper_b + d[k];
                        a[k] = upper_a + upper_b * low_left;
                        b[k] = a[k] + upper_b;
                        c[k] = upper_c + upper_d * low_right;
                        d[k] = c[k] + upper_d;
                    }
                }
            } else {
                for (block, &twiddle) in values
                    .chunks_exact_mut(block_width)
                    .zip(&twiddles[i][first..])
                {
                    let (low, high) = block.split_at_mut(block_width / 2);
                    let twiddle = twiddle + shifts[i];
                    for (a, b) in low.iter_mut().zip(high) {
                        *a += *b * twiddle;
                        *b += *a;
                    }
                }
            }
        }
    }

    /// [`Self::evaluate_coset`] of `message`, handing `visit` runs of finished rows in order,
    /// each with its first row. Returns the rows, unless the message is small and `keep` does
    /// not ask for them.
    ///
    /// Ordered for a device that pages its memory through a cache of `CACHE_BYTES`.
    /// Copying the message and running every stage over all of it is some six passes over
    /// memory the cache can't hold. Here the top stages are one pass, which takes a column of
    /// the message at a time and writes it to its places in the coset. The stages below them
    /// run on one block at a time while it is in the cache, where `visit` can hash it. A
    /// message of half the cache or less stays in it, so each block is worked out from it in
    /// a buffer, and the coset is stored only on request.
    #[cfg(hinoki_paged)]
    fn encode_coset(
        &self,
        message: &[F],
        lanes: usize,
        offset: F,
        twiddles: &[Vec<F>],
        keep: bool,
        mut visit: impl FnMut(usize, &[F]),
    ) -> Vec<F> {
        let log = twiddles.len();
        let shifts = self.shifts(offset);
        let resident = size_of_val(message) <= CACHE_BYTES / 2;
        let budget = if resident {
            CACHE_BYTES / 8
        } else {
            CACHE_BYTES / 2
        };
        // Blocks of at least four rows, which is what the leaf hash takes.
        let fit = (budget / size_of::<F>() / lanes).max(4).ilog2() as usize;
        let top = fit.max(log.saturating_sub(TOP_RADIX_LOG)).min(log);
        let len = lanes << top;
        let mut local = [F::ZERO; 1 << TOP_RADIX_LOG];
        let local = &mut local[..1 << (log - top)];
        // The top stages on column `k`: on the element of each block that is `k` into it.
        let column = |k: usize, local: &mut [F]| {
            for (value, block) in local.iter_mut().zip(message.chunks_exact(len)) {
                *value = block[k];
            }
            for i in (top..log).rev() {
                let width = 2 << (i - top);
                for (block, &twiddle) in local.chunks_exact_mut(width).zip(&twiddles[i]) {
                    let (low, high) = block.split_at_mut(width / 2);
                    let twiddle = twiddle + shifts[i];
                    for (a, b) in low.iter_mut().zip(high) {
                        *a += *b * twiddle;
                        *b += *a;
                    }
                }
            }
        };
        if resident {
            let mut rows = Vec::with_capacity(if keep { message.len() } else { 0 });
            let mut block = zeros(len);
            for index in 0..local.len() {
                for (k, value) in block.iter_mut().enumerate() {
                    column(k, local);
                    *value = local[index];
                }
                Self::stages(&mut block, lanes, &shifts, twiddles, top, index);
                visit(index << top, &block);
                if keep {
                    rows.extend_from_slice(&block);
                }
            }
            return rows;
        }
        // Not zeroed first: that would write every page out once more. And written a page of
        // each block at a time, which the device does without reading the page first.
        const RUN: usize = PAGE_BYTES / size_of::<F>();
        let mut rows: Vec<F> = Vec::with_capacity(message.len());
        let mut runs = [[F::ZERO; RUN]; 1 << TOP_RADIX_LOG];
        let mut k = 0;
        while k < len {
            let run = (RUN - (rows.as_ptr() as usize / size_of::<F>() + k) % RUN).min(len - k);
            for at in 0..run {
                column(k + at, local);
                for (values, &value) in runs.iter_mut().zip(local.iter()) {
                    values[at] = value;
                }
            }
            for (index, values) in runs[..local.len()].iter().enumerate() {
                // SAFETY: `index * len + k + run` is at most the capacity, since `k + run` is
                // at most the block length and there are `local.len()` blocks.
                #[allow(unsafe_code)]
                unsafe {
                    rows.as_mut_ptr()
                        .add(index * len + k)
                        .copy_from_nonoverlapping(values.as_ptr(), run);
                }
            }
            k += run;
        }
        // SAFETY: the loop wrote elements `index * len..(index + 1) * len` of every block,
        // which is all of them.
        #[allow(unsafe_code)]
        unsafe {
            rows.set_len(message.len())
        };
        for (index, block) in rows.chunks_exact_mut(len).enumerate() {
            Self::stages(block, lanes, &shifts, twiddles, top, index);
            visit(index << top, block);
        }
        rows
    }
}

/// See [`NovelBasis::walk`].
#[cfg(hinoki_paged)]
pub(super) struct BasisWalk {
    /// What bit `i` of an entry's index multiplies the entry by.
    factors: Vec<F>,
    /// `products[i]` is the weight times the factors of the last entry's index bits from `i`
    /// up, so `products[0]` is the last entry.
    products: Vec<F>,
    index: usize,
}

#[cfg(hinoki_paged)]
impl Iterator for BasisWalk {
    type Item = F;

    fn next(&mut self) -> Option<F> {
        if self.index >> self.factors.len() != 0 {
            return None;
        }
        if self.index != 0 {
            // The bits below the lowest set bit are clear and the ones above it are the last
            // entry's.
            let bit = self.index.trailing_zeros() as usize;
            let value = self.products[bit + 1] * self.factors[bit];
            self.products[..=bit].fill(value);
        }
        self.index += 1;
        Some(self.products[0])
    }
}

// The page cache `encode_coset` plans for and the size of its pages, and the most blocks its
// top pass takes a column from at once. The pass reads a page of each and writes a page of
// each. Other sizes on the device cost speed, not correctness.
#[cfg(hinoki_paged)]
const CACHE_BYTES: usize = 16 << 10;
#[cfg(hinoki_paged)]
const PAGE_BYTES: usize = 256;
#[cfg(hinoki_paged)]
const TOP_RADIX_LOG: usize = 4;

const NODE_DOMAIN: &str = "Halo2 BitZ codeword Merkle node v1";
#[cfg(test)]
const LEAF_DOMAIN: &str = "Halo2 BitZ codeword Merkle leaf v1";
const SALTED_LEAF_DOMAIN: &str = "Halo2 BitZ salted codeword Merkle leaf v1";
static NODE_HASHER: LazyLock<blake3::Hasher> =
    LazyLock::new(|| blake3::Hasher::new_derive_key(NODE_DOMAIN));
#[cfg(test)]
static LEAF_HASHER: LazyLock<blake3::Hasher> =
    LazyLock::new(|| blake3::Hasher::new_derive_key(LEAF_DOMAIN));
static SALTED_LEAF_HASHER: LazyLock<blake3::Hasher> =
    LazyLock::new(|| blake3::Hasher::new_derive_key(SALTED_LEAF_DOMAIN));

#[cfg(test)]
fn hash_leaves(codeword: &[F], lanes: usize) -> Vec<Hash> {
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    if matches!(lanes, 8 | 16) && codeword.len().is_multiple_of(4 * lanes) {
        return batch::leaves(codeword, lanes);
    }
    codeword.par_chunks_exact(lanes).map(hash_leaf).collect()
}

fn hash_salted_leaves(codeword: &[F], salts: &[Hash], lanes: usize, leaves: &mut [Hash]) {
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    if matches!(lanes, 4 | 8 | 16) && salts.len().is_multiple_of(4) {
        batch::salted_leaves(codeword, salts, lanes, leaves);
        return;
    }
    #[cfg(not(hinoki_paged))]
    codeword
        .par_chunks_exact(lanes)
        .zip(salts.into_par_iter())
        .zip(leaves.par_iter_mut())
        .for_each(|((row, salt), leaf)| *leaf = hash_salted_leaf(row, salt));
    // A paged device: one hasher, made here and reset for each row. A clone of the shared one
    // for each row copies its 2 KB, which is more pages than the row it hashes.
    #[cfg(hinoki_paged)]
    {
        let mut hash = blake3::Hasher::new_derive_key(SALTED_LEAF_DOMAIN);
        for ((row, salt), leaf) in codeword.chunks_exact(lanes).zip(salts).zip(leaves) {
            hash.reset();
            hash.update(salt);
            *leaf = hash_row(&mut hash, row);
        }
    }
}

fn hash_parents(children: &[Hash]) -> Vec<Hash> {
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    if children.len().is_multiple_of(8) {
        return batch::parents(children);
    }
    // A paged device: one hasher for all the pairs, as in `hash_salted_leaves`.
    if cfg!(hinoki_paged) {
        let mut hash = blake3::Hasher::new_derive_key(NODE_DOMAIN);
        return children
            .chunks_exact(2)
            .map(|pair| {
                hash.reset();
                hash.update(&pair[0]);
                *hash.update(&pair[1]).finalize().as_bytes()
            })
            .collect();
    }
    children
        .par_chunks_exact(2)
        .map(|pair| hash_node(&pair[0], &pair[1]))
        .collect()
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
mod batch {
    #[cfg(test)]
    use super::LEAF_DOMAIN;
    use super::{Hash, LazyLock, F, NODE_DOMAIN, SALTED_LEAF_DOMAIN};
    use crate::multicore::prelude::*;
    use crate::plonk::hinoki::transcript::blake3_neon::DerivedKey;
    use alloc::vec::Vec;

    static NODE_KEY: LazyLock<DerivedKey> = LazyLock::new(|| DerivedKey::new(NODE_DOMAIN));
    #[cfg(test)]
    static LEAF_KEY: LazyLock<DerivedKey> = LazyLock::new(|| DerivedKey::new(LEAF_DOMAIN));
    static SALTED_LEAF_KEY: LazyLock<DerivedKey> =
        LazyLock::new(|| DerivedKey::new(SALTED_LEAF_DOMAIN));

    #[cfg(test)]
    pub(super) fn leaves(codeword: &[F], lanes: usize) -> Vec<Hash> {
        let batches: Vec<_> = codeword
            .par_chunks_exact(4 * lanes)
            .map(|rows| {
                LEAF_KEY.hash_four(lanes / 4, |word| {
                    core::array::from_fn(|row| rows[row * lanes + word].bits())
                })
            })
            .collect();
        batches.into_flattened()
    }

    pub(super) fn salted_leaves(codeword: &[F], salts: &[Hash], lanes: usize, leaves: &mut [Hash]) {
        codeword
            .par_chunks_exact(4 * lanes)
            .zip(salts.par_chunks_exact(4))
            .zip(leaves.as_chunks_mut::<4>().0.par_iter_mut())
            .for_each(|((rows, salts), leaves)| {
                leaves.copy_from_slice(&SALTED_LEAF_KEY.hash_four_words(lanes + 2, |word| {
                    core::array::from_fn(|row| {
                        if word < 2 {
                            let start = 16 * word;
                            u128::from_le_bytes(salts[row][start..start + 16].try_into().unwrap())
                        } else {
                            rows[row * lanes + word - 2].bits()
                        }
                    })
                }));
            });
    }

    pub(super) fn parents(children: &[Hash]) -> Vec<Hash> {
        let batches: Vec<_> = children
            .par_chunks_exact(8)
            .map(|pairs| {
                NODE_KEY.hash_four(1, |word| {
                    let start = (word % 2) * 16;
                    core::array::from_fn(|i| {
                        let child = &pairs[2 * i + word / 2];
                        u128::from_le_bytes(child[start..start + 16].try_into().unwrap())
                    })
                })
            })
            .collect();
        batches.into_flattened()
    }
}

fn hash_node(left: &Hash, right: &Hash) -> Hash {
    let mut block = [0; 64];
    block[..32].copy_from_slice(left);
    block[32..].copy_from_slice(right);
    *NODE_HASHER.clone().update(&block).finalize().as_bytes()
}

#[cfg(test)]
fn hash_leaf(row: &[F]) -> Hash {
    hash_row(&mut LEAF_HASHER.clone(), row)
}

pub(super) fn hash_salted_leaf(row: &[F], salt: &Hash) -> Hash {
    let mut hash = SALTED_LEAF_HASHER.clone();
    hash.update(salt);
    hash_row(&mut hash, row)
}

/// The hash of what `hash` has taken so far, followed by `row`.
fn hash_row(hash: &mut blake3::Hasher, row: &[F]) -> Hash {
    let mut bytes = [0; 256];
    for fields in row.chunks(16) {
        for (&value, dst) in fields.iter().zip(bytes.chunks_exact_mut(16)) {
            dst.copy_from_slice(&value.to_bytes());
        }
        hash.update(&bytes[..16 * fields.len()]);
    }
    *hash.finalize().as_bytes()
}

enum RowSource {
    #[cfg(test)]
    Encoded(Vec<F>),
    Salted {
        message: Vec<F>,
        seed: Hash,
    },
}

pub(super) struct Oracle {
    code: Code,
    source: RowSource,
    levels: Vec<Vec<Hash>>,
    // Levels below this one are not stored. Openings encode their cosets again.
    lower: usize,
    // Siblings found while regenerating rows, for the following `open`.
    opened: Mutex<Option<(Vec<usize>, Vec<Hash>)>>,
    // Each coset's rows and tree, where `commit_salted_roots` kept them.
    #[cfg(hinoki_paged)]
    cosets: Vec<(Vec<F>, Vec<Vec<Hash>>)>,
}

/// Encode one coset of a salted commitment and hash its subtree, returning
/// the coset's rows and every tree level from its leaves to its root.
#[cfg(not(hinoki_paged))]
fn coset_subtree(code: Code, source: &RowSource, coset: usize) -> (Vec<F>, Vec<Vec<Hash>>) {
    let (message, seed) = match source {
        RowSource::Salted { message, seed } => (message, seed),
        #[cfg(test)]
        RowSource::Encoded(_) => unreachable!("salted commitment"),
    };
    let log = code.message_log - code.lanes_log;
    let rows_per_coset = 1 << log;
    let basis = NovelBasis::new(log);
    let twiddles = basis.twiddles(log);
    let first_row = coset * rows_per_coset;
    let mut block = message.clone();
    basis.evaluate_coset(
        &mut block,
        code.lanes(),
        F::from_bits(first_row as u128),
        &twiddles,
    );
    let mut salts = vec![[0; 32]; rows_per_coset];
    let mut stream = blake3::Hasher::new_keyed(seed).finalize_xof();
    stream.set_position((first_row * size_of::<Hash>()) as u64);
    stream.fill(salts.as_flattened_mut());
    let mut leaves = vec![[0; 32]; rows_per_coset];
    hash_salted_leaves(&block, &salts, code.lanes(), &mut leaves);
    let mut levels = vec![leaves];
    while levels.last().unwrap().len() > 1 {
        levels.push(hash_parents(levels.last().unwrap()));
    }
    (block, levels)
}

/// Encode one coset of a salted commitment and hash its subtree, returning
/// the coset's rows and every tree level from its leaves to its root. The rows
/// are as [`NovelBasis::encode_coset`] returns them for `keep`.
#[cfg(hinoki_paged)]
fn coset_subtree(
    code: Code,
    message: &[F],
    seed: &Hash,
    coset: usize,
    keep: bool,
) -> (Vec<F>, Vec<Vec<Hash>>) {
    let log = code.message_log - code.lanes_log;
    let rows_per_coset = 1 << log;
    let lanes = code.lanes();
    let basis = NovelBasis::new(log);
    let twiddles = basis.twiddles(log);
    let first_row = coset * rows_per_coset;
    let mut salts = Vec::new();
    let mut stream = blake3::Hasher::new_keyed(seed).finalize_xof();
    let mut leaves = Vec::with_capacity(rows_per_coset);
    let mut hashed = Vec::new();
    let offset = F::from_bits(first_row as u128);
    let block = basis.encode_coset(message, lanes, offset, &twiddles, keep, |row, rows| {
        salts.resize(rows.len() / lanes, [0; 32]);
        stream.set_position(((first_row + row) * size_of::<Hash>()) as u64);
        stream.fill(salts.as_flattened_mut());
        hashed.resize(salts.len(), [0; 32]);
        hash_salted_leaves(rows, &salts, lanes, &mut hashed);
        leaves.extend_from_slice(&hashed);
    });
    let mut levels = vec![leaves];
    while levels.last().unwrap().len() > 1 {
        levels.push(hash_parents(levels.last().unwrap()));
    }
    (block, levels)
}

impl Oracle {
    fn new(code: Code, source: RowSource, leaves: Vec<Hash>) -> Self {
        let mut levels = vec![leaves];
        while levels.last().unwrap().len() > 1 {
            levels.push(hash_parents(levels.last().unwrap()));
        }
        Self {
            code,
            source,
            levels,
            lower: 0,
            opened: Mutex::new(None),
            #[cfg(hinoki_paged)]
            cosets: Vec::new(),
        }
    }

    /// Encode the cosets holding sorted distinct `positions` again, returning
    /// their rows and the multiproof siblings in `open` order.
    fn regenerate(&self, positions: &[usize]) -> (Vec<F>, Vec<Hash>) {
        let log = self.lower;
        let lanes = self.code.lanes();
        let mut needed = Vec::new();
        walk(
            positions,
            self.levels.len() - 1,
            |level, position, paired| {
                if !paired {
                    needed.push((level, position ^ 1));
                }
            },
        );
        let mut siblings: Vec<Hash> = needed
            .iter()
            .map(|&(level, position)| {
                if level >= log {
                    self.levels[level][position]
                } else {
                    [0; 32]
                }
            })
            .collect();
        let mut rows = vec![F::ZERO; positions.len() * lanes];
        let mut cosets: Vec<usize> = positions.iter().map(|&p| p >> log).collect();
        cosets.dedup();
        #[cfg(hinoki_paged)]
        let (message, seed) = match &self.source {
            RowSource::Salted { message, seed } => (message, seed),
            #[cfg(test)]
            RowSource::Encoded(_) => unreachable!("salted commitment"),
        };
        for coset in cosets {
            #[cfg(not(hinoki_paged))]
            let (block, levels) = coset_subtree(self.code, &self.source, coset);
            #[cfg(hinoki_paged)]
            let encoded;
            #[cfg(hinoki_paged)]
            let (block, levels) = match self.cosets.get(coset) {
                Some(kept) => kept,
                None => {
                    encoded = coset_subtree(self.code, message, seed, coset, true);
                    &encoded
                }
            };
            for (i, &position) in positions.iter().enumerate() {
                if position >> log == coset {
                    let row = position & ((1 << log) - 1);
                    rows[i * lanes..][..lanes].copy_from_slice(&block[row * lanes..][..lanes]);
                }
            }
            for (sibling, &(level, position)) in siblings.iter_mut().zip(&needed) {
                if level < log && position >> (log - level) == coset {
                    *sibling = levels[level][position & ((1 << (log - level)) - 1)];
                }
            }
        }
        (rows, siblings)
    }

    pub(super) fn rows(&self, positions: &[usize]) -> Vec<F> {
        if self.lower > 0 {
            let (rows, siblings) = self.regenerate(positions);
            *lock(&self.opened) = Some((positions.to_vec(), siblings));
            return rows;
        }
        match &self.source {
            #[cfg(test)]
            RowSource::Encoded(codeword) => {
                let lanes = self.code.lanes();
                positions
                    .iter()
                    .flat_map(|&position| {
                        codeword[position * lanes..(position + 1) * lanes]
                            .iter()
                            .copied()
                    })
                    .collect()
            }
            RowSource::Salted { message, .. } => self.code.evaluate_rows(message, positions),
        }
    }

    pub(super) fn salts(&self, positions: &[usize]) -> Vec<Hash> {
        let seed = match &self.source {
            RowSource::Salted { seed, .. } => seed,
            #[cfg(test)]
            RowSource::Encoded(_) => unreachable!("salted commitment"),
        };
        let mut stream = blake3::Hasher::new_keyed(seed).finalize_xof();
        positions
            .iter()
            .map(|&position| {
                let mut salt = [0; 32];
                stream.set_position((position * size_of::<Hash>()) as u64);
                stream.fill(&mut salt);
                salt
            })
            .collect()
    }

    pub(super) fn root(&self) -> Hash {
        self.levels.last().unwrap()[0]
    }

    pub(super) fn open(&self, positions: &[usize]) -> Vec<Hash> {
        if self.lower > 0 {
            let cached = lock(&self.opened).take();
            return match cached {
                Some((opened, siblings)) if opened == positions => siblings,
                _ => self.regenerate(positions).1,
            };
        }
        let mut siblings = Vec::new();
        walk(
            positions,
            self.levels.len() - 1,
            |level, position, paired| {
                if !paired {
                    siblings.push(self.levels[level][position ^ 1]);
                }
            },
        );
        siblings
    }
}

/// Traverse sorted distinct positions from the leaves up. Each visited
/// sibling pair contributes one parent, with the left child first if both
/// children are present.
fn walk(positions: &[usize], height: usize, mut visit: impl FnMut(usize, usize, bool)) {
    let mut active = positions.to_vec();
    for level in 0..height {
        let mut i = 0;
        let mut parents = Vec::with_capacity(active.len());
        while let Some(&position) = active.get(i) {
            let paired = position & 1 == 0 && active.get(i + 1) == Some(&(position + 1));
            visit(level, position, paired);
            parents.push(position / 2);
            i += 1 + usize::from(paired);
        }
        active = parents;
    }
}

pub(super) fn sibling_count(positions: &[usize], leaves: usize) -> usize {
    let mut count = 0;
    walk(positions, leaves.ilog2() as usize, |_, _, paired| {
        count += usize::from(!paired);
    });
    count
}

/// Bounds for distinct queries before their positions are known. If
/// `A[i]` nodes at height `i` cover queries, the proof supplies
/// `2 * A[i+1] - A[i]` siblings there. Summing over heights gives
/// `2 + sum(A[1..height]) - queries` since the root count is one.
pub(super) fn sibling_bounds(queries: usize, leaves: usize) -> (usize, usize) {
    debug_assert!(leaves.is_power_of_two() && leaves > 1 && (1..=leaves).contains(&queries));
    let mut min = 2;
    let mut max = 2;
    for i in 1..leaves.ilog2() {
        // Each active node covers at most 2^i queries.
        min += queries.div_ceil(1 << i);
        max += queries.min(leaves >> i);
    }
    (min - queries, max - queries)
}

pub(super) fn verify(
    root: Hash,
    leaves: usize,
    positions: &[usize],
    hashes: &[Hash],
    siblings: &[Hash],
) -> bool {
    if positions.is_empty()
        || positions.len() != hashes.len()
        || positions.last().is_some_and(|&pos| pos >= leaves)
        || !positions.windows(2).all(|w| w[0] < w[1])
        || siblings.len() != sibling_count(positions, leaves)
    {
        return false;
    }
    let mut input: alloc::collections::VecDeque<_> = hashes.iter().copied().collect();
    let mut siblings = siblings.iter();
    walk(positions, leaves.ilog2() as usize, |_, position, paired| {
        let hash = input.pop_front().unwrap();
        let sibling = if paired {
            input.pop_front().unwrap()
        } else {
            *siblings.next().unwrap()
        };
        let parent = if position & 1 == 0 {
            hash_node(&hash, &sibling)
        } else {
            hash_node(&sibling, &hash)
        };
        input.push_back(parent);
    });
    input.front() == Some(&root)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plonk::hinoki::binary_field::dot;

    #[test]
    fn sibling_bounds_match_all_small_multiproofs() {
        for leaves in [2, 4, 8] {
            let mut bounds = vec![(usize::MAX, 0); leaves + 1];
            for mask in 1..(1usize << leaves) {
                let positions: Vec<_> = (0..leaves).filter(|i| mask >> i & 1 == 1).collect();
                let count = sibling_count(&positions, leaves);
                let (min, max) = &mut bounds[positions.len()];
                *min = (*min).min(count);
                *max = (*max).max(count);
            }
            for (queries, observed) in bounds.into_iter().enumerate().skip(1) {
                assert_eq!(sibling_bounds(queries, leaves), observed);
            }
        }
    }

    #[test]
    fn encoding_and_multiproofs() {
        let code = Code {
            message_log: 6,
            lanes_log: 2,
            log_inv_rate: 2,
        };
        let message: Vec<_> = (0..64).map(|i| F::from_bits(i * 193 + 71)).collect();
        let oracle = code.commit(&message);
        let all_positions: Vec<_> = (0..code.positions()).collect();
        let codeword = oracle.rows(&all_positions);
        let basis = NovelBasis::new(4);
        for position in 0..code.positions() {
            let weights = basis.at(4, F::from_bits(position as u128));
            for lane in 0..code.lanes() {
                let coefficients: Vec<_> = message
                    .iter()
                    .skip(lane)
                    .step_by(code.lanes())
                    .copied()
                    .collect();
                assert_eq!(
                    codeword[position * code.lanes() + lane],
                    dot(&coefficients, &weights)
                );
            }
        }
        let positions = [0, 1, 3, 5, 17, 18, 19, 63];
        let opened: Vec<_> = positions
            .iter()
            .map(|&pos| hash_leaf(&codeword[pos * 4..][..4]))
            .collect();
        let mut proof = oracle.open(&positions);
        assert!(verify(
            oracle.root(),
            code.positions(),
            &positions,
            &opened,
            &proof
        ));
        proof[0][0] ^= 1;
        assert!(!verify(
            oracle.root(),
            code.positions(),
            &positions,
            &opened,
            &proof
        ));
    }

    #[test]
    fn salted_streaming_matches_materialized_rows_and_leaves() {
        for lanes_log in 0..=4 {
            for rows_log in [0, 3] {
                let code = Code {
                    message_log: rows_log + lanes_log,
                    lanes_log,
                    log_inv_rate: 2,
                };
                let positions: Vec<_> = (0..code.positions()).collect();
                let message: Vec<_> = (0..1 << code.message_log)
                    .map(|i: u128| F::from_bits((i + 1) * 0x9912_ab43_dc67_8fc2_aa52_1829))
                    .collect();
                let encoded = code.commit(&message).rows(&positions);
                let seed = [0x49; 32];
                let mut stream = blake3::Hasher::new_keyed(&seed).finalize_xof();
                let salts: Vec<_> = positions
                    .iter()
                    .map(|_| {
                        let mut salt = [0; 32];
                        stream.fill(&mut salt);
                        salt
                    })
                    .collect();
                let expected_leaves: Vec<_> = encoded
                    .chunks_exact(code.lanes())
                    .zip(&salts)
                    .map(|(row, salt)| hash_salted_leaf(row, salt))
                    .collect();

                let streamed = code.commit_salted(&message, seed);
                assert_eq!(streamed.levels[0], expected_leaves);
                assert_eq!(streamed.rows(&positions), encoded);
                let scattered = [1, 0, code.positions() - 1, 1, code.positions() / 2];
                let expected: Vec<_> = scattered
                    .iter()
                    .flat_map(|&position| &encoded[position * code.lanes()..][..code.lanes()])
                    .copied()
                    .collect();
                assert_eq!(streamed.rows(&scattered), expected);
                assert_eq!(streamed.salts(&positions), salts);

                let queried = [0, code.positions() / 2, code.positions() - 1];
                let leaves: Vec<_> = queried.iter().map(|&i| expected_leaves[i]).collect();
                assert!(verify(
                    streamed.root(),
                    code.positions(),
                    &queried,
                    &leaves,
                    &streamed.open(&queried),
                ));
            }
        }
    }
}
#[test]
fn batched_merkle_hashes_match_individual_hashes() {
    let salts: Vec<Hash> = (0u8..16)
        .map(|i| core::array::from_fn(|j| i.wrapping_mul(29).wrapping_add(j as u8)))
        .collect();
    for lanes in [4, 8, 16] {
        let codeword: Vec<_> = (0..16 * lanes)
            .map(|i| F::from_bits((1 + i) as u128 * 0x9912_ab43_dc67_8fc2_aa52_1829))
            .collect();
        let leaves = hash_leaves(&codeword, lanes);
        let expected: Vec<_> = codeword.chunks_exact(lanes).map(hash_leaf).collect();
        assert_eq!(leaves, expected);
        let expected: Vec<_> = codeword
            .chunks_exact(lanes)
            .zip(&salts)
            .map(|(row, salt)| hash_salted_leaf(row, salt))
            .collect();
        let mut actual = vec![[0; 32]; salts.len()];
        hash_salted_leaves(&codeword, &salts, lanes, &mut actual);
        assert_eq!(actual, expected);
        let parents: Vec<_> = leaves
            .chunks_exact(2)
            .map(|pair| hash_node(&pair[0], &pair[1]))
            .collect();
        assert_eq!(hash_parents(&leaves), parents);
    }
}
