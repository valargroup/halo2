//! A small-space Hinoki prover for devices with a few megabytes of RAM.
//!
//! [`DeviceKey`] keeps only what the prover needs and regenerates the rest,
//! and its proofs are byte-identical to [`HinokiKey`]'s given the same
//! randomness, so the unmodified verifier accepts them.

pub(in crate::plonk::hinoki) mod compact;
pub(in crate::plonk::hinoki) use compact::CompactBinary;

use pasta_curves::pallas::Base as Fp;

use crate::plonk::Circuit;

use super::{binary_field::F128, HinokiKey, HinokiProof};

thread_local! {
    static LOWMEM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the current thread is proving with a [`DeviceKey`].
pub(in crate::plonk::hinoki) fn active() -> bool {
    LOWMEM.with(|flag| flag.get())
}

/// Field accumulators for the slots and derived wires that are live during a
/// reverse walk, in an open-addressed table with backward-shift deletion.
pub(in crate::plonk::hinoki) struct LiveMap {
    keys: Vec<u32>,
    values: Vec<F128>,
    len: usize,
}

impl LiveMap {
    const EMPTY: u32 = u32::MAX;

    /// An empty table with `1 << log` buckets.
    pub(in crate::plonk::hinoki) fn new(log: u32) -> Self {
        Self {
            keys: vec![Self::EMPTY; 1 << log],
            values: vec![F128::ZERO; 1 << log],
            len: 0,
        }
    }

    #[inline]
    fn home(&self, key: u32) -> usize {
        (key.wrapping_mul(0x9E37_79B1) as usize) & (self.keys.len() - 1)
    }

    /// Add `value` to the accumulator for `key`.
    #[inline]
    pub(in crate::plonk::hinoki) fn add(&mut self, key: u32, value: F128) {
        let mask = self.keys.len() - 1;
        let mut i = self.home(key);
        loop {
            let k = self.keys[i];
            if k == key {
                self.values[i] += value;
                return;
            }
            if k == Self::EMPTY {
                self.keys[i] = key;
                self.values[i] = value;
                self.len += 1;
                if 4 * self.len > 3 * self.keys.len() {
                    self.grow();
                }
                return;
            }
            i = (i + 1) & mask;
        }
    }

    fn grow(&mut self) {
        let keys = std::mem::take(&mut self.keys);
        let values = std::mem::take(&mut self.values);
        *self = Self::new((keys.len() * 2).trailing_zeros());
        for (k, v) in keys.into_iter().zip(values) {
            if k != Self::EMPTY {
                self.add(k, v);
            }
        }
    }

    /// Remove and return the accumulator for `key`, or zero.
    #[inline]
    pub(in crate::plonk::hinoki) fn take(&mut self, key: u32) -> F128 {
        let mask = self.keys.len() - 1;
        let mut i = self.home(key);
        loop {
            let k = self.keys[i];
            if k == Self::EMPTY {
                return F128::ZERO;
            }
            if k == key {
                break;
            }
            i = (i + 1) & mask;
        }
        let value = self.values[i];
        self.len -= 1;
        // Shift later members of the probe run back into the hole.
        let mut hole = i;
        let mut j = i;
        loop {
            j = (j + 1) & mask;
            let k = self.keys[j];
            if k == Self::EMPTY {
                break;
            }
            let home = self.home(k);
            let distance_hole = hole.wrapping_sub(home) & mask;
            let distance_j = j.wrapping_sub(home) & mask;
            if distance_hole <= distance_j {
                self.keys[hole] = k;
                self.values[hole] = self.values[j];
                hole = j;
            }
        }
        self.keys[hole] = Self::EMPTY;
        value
    }

    /// Remove every remaining entry.
    pub(in crate::plonk::hinoki) fn drain(&mut self, mut visit: impl FnMut(u32, F128)) {
        for (k, v) in self.keys.iter_mut().zip(&self.values) {
            if *k != Self::EMPTY {
                visit(*k, *v);
                *k = Self::EMPTY;
            }
        }
        self.len = 0;
    }
}

/// The prover's key in device form.
pub struct DeviceKey {
    key: HinokiKey,
}

impl std::fmt::Debug for DeviceKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceKey").finish_non_exhaustive()
    }
}

impl HinokiKey {
    /// Convert a compiled key into its device form.
    pub fn into_device(self) -> DeviceKey {
        let mut key = self;
        key.relation.binary.compact();
        DeviceKey { key }
    }
}

impl DeviceKey {
    /// Prove as [`HinokiKey::prove_circuit_with_binary`] does, in small space.
    pub fn prove_circuit_with_binary<C: Circuit<Fp>>(
        &self,
        circuit: &C,
        instance: &[&[Fp]],
        inputs: &[bool],
    ) -> Result<HinokiProof, String> {
        LOWMEM.with(|flag| flag.set(true));
        let proof = self
            .key
            .prove_circuit_with_binary(circuit, instance, inputs);
        LOWMEM.with(|flag| flag.set(false));
        proof
    }
}
