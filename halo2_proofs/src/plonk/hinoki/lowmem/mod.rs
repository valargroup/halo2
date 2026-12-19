//! A small-space Hinoki prover for devices with a few megabytes of RAM.
//!
//! [`DeviceKey`] keeps only what the prover needs and regenerates the rest,
//! and its proofs are byte-identical to [`HinokiKey`]'s given the same
//! randomness, so the unmodified verifier accepts them.

pub(in crate::plonk::hinoki) mod compact;
pub(in crate::plonk::hinoki) use compact::CompactBinary;

use pasta_curves::pallas::Base as Fp;

#[cfg(not(hinoki_device))]
use crate::plonk::Circuit;

use super::{binary_field::F128, HinokiKey, HinokiProof};

thread_local! {
    static LOWMEM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the current thread is proving with a [`DeviceKey`].
pub(in crate::plonk::hinoki) fn active() -> bool {
    LOWMEM.with(|flag| flag.get())
}

/// Lines in [`LiveMap`]'s cache.
const CACHE_LINES: usize = 256;

/// Field accumulators for the slots and derived wires that are live during a
/// reverse walk, in an open-addressed table with backward-shift deletion.
///
/// A small direct-mapped cache sits in front of the table. It is held inline,
/// so on a device it lives on the on-chip stack while the table is in PSRAM,
/// and it takes about a third of the binding proof's adds. A key's sum can be
/// split between the cache and the table.
pub(in crate::plonk::hinoki) struct LiveMap {
    keys: Vec<u32>,
    values: Vec<F128>,
    len: usize,
    cache_keys: [u32; CACHE_LINES],
    cache_values: [F128; CACHE_LINES],
}

impl LiveMap {
    const EMPTY: u32 = u32::MAX;

    /// An empty table with `1 << log` buckets.
    pub(in crate::plonk::hinoki) fn new(log: u32) -> Self {
        Self {
            keys: vec![Self::EMPTY; 1 << log],
            values: vec![F128::ZERO; 1 << log],
            len: 0,
            cache_keys: [Self::EMPTY; CACHE_LINES],
            cache_values: [F128::ZERO; CACHE_LINES],
        }
    }

    #[inline]
    fn line(key: u32) -> usize {
        (key ^ key >> 16) as usize & (CACHE_LINES - 1)
    }

    #[inline]
    fn home(&self, key: u32) -> usize {
        (key.wrapping_mul(0x9E37_79B1) as usize) & (self.keys.len() - 1)
    }

    /// Add `value` to the accumulator for `key`.
    #[inline]
    pub(in crate::plonk::hinoki) fn add(&mut self, key: u32, value: F128) {
        let line = Self::line(key);
        let cached = self.cache_keys[line];
        if cached == key {
            self.cache_values[line] += value;
            return;
        }
        let evicted = std::mem::replace(&mut self.cache_values[line], value);
        self.cache_keys[line] = key;
        if cached != Self::EMPTY {
            self.table_add(cached, evicted);
        }
    }

    /// Add `value` to `key`'s entry in the table.
    fn table_add(&mut self, key: u32, value: F128) {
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
        let size = 2 * self.keys.len();
        let keys = std::mem::replace(&mut self.keys, vec![Self::EMPTY; size]);
        let values = std::mem::replace(&mut self.values, vec![F128::ZERO; size]);
        self.len = 0;
        for (k, v) in keys.into_iter().zip(values) {
            if k != Self::EMPTY {
                self.table_add(k, v);
            }
        }
    }

    /// Remove and return the accumulator for `key`, or zero.
    #[inline]
    pub(in crate::plonk::hinoki) fn take(&mut self, key: u32) -> F128 {
        let line = Self::line(key);
        let mut value = F128::ZERO;
        if self.cache_keys[line] == key {
            self.cache_keys[line] = Self::EMPTY;
            value = self.cache_values[line];
        }
        value + self.table_take(key)
    }

    /// Remove and return `key`'s entry in the table, or zero.
    fn table_take(&mut self, key: u32) -> F128 {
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

    /// Remove every remaining entry, visiting each key once.
    pub(in crate::plonk::hinoki) fn drain(&mut self, mut visit: impl FnMut(u32, F128)) {
        for line in 0..CACHE_LINES {
            let key = std::mem::replace(&mut self.cache_keys[line], Self::EMPTY);
            if key != Self::EMPTY {
                self.table_add(key, self.cache_values[line]);
            }
        }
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

#[cfg(not(hinoki_device))]
impl HinokiKey {
    /// Convert a compiled key into its device form.
    pub fn into_device(self) -> DeviceKey {
        if std::env::var_os("HINOKI_LOWMEM_DEBUG").is_some() {
            self.describe();
        }
        let mut key = self;
        key.relation.binary.compact();
        if std::env::var_os("HINOKI_LOWMEM_DEBUG").is_some() {
            let compact = key.relation.binary.compact.as_ref().unwrap();
            let (chunks, raw, packed) = compact.stream_sizes();
            eprintln!(
                "compact binary: {chunks} chunks, raw {raw} bytes, zstd {packed} bytes, heap {}, largest chunk {:?}",
                compact.heap_bytes(),
                compact.largest_chunk()
            );
            for (part, entries, bytes) in key.relation.memory_report() {
                eprintln!("  key part {part:<32} {entries:>9} entries {bytes:>10} bytes");
            }
        }
        DeviceKey { key }
    }

    fn describe(&self) {
        let r = &self.relation;
        let b = &r.binary;
        b.lifetime_report();
        if let Some(path) = std::env::var_os("HINOKI_LOWMEM_DUMP") {
            std::fs::write(path, b.schedule_bytes()).unwrap();
        }
        eprintln!(
            "shape rows 2^{} cols {} bits 2^{}; relation bits {} binary_start {} slots {} eqs {} products {} bit_products {} selections {} public {}",
            self.shape.log_rows(),
            self.shape.columns(),
            self.shape.log_bits(),
            r.bits,
            r.binary_start,
            r.slots.len(),
            r.equations.len(),
            r.products.len(),
            r.bit_products.len(),
            r.selections.len(),
            r.public.len()
        );
        eprintln!(
            "binary bits {} inputs {} gates {} products {} derived {} additions {} bindings {}",
            b.bits,
            b.inputs.len(),
            b.gates.len(),
            b.products.len(),
            b.derived.len(),
            b.additions.len(),
            b.bindings.len()
        );
        if let Some(sep) = &r.separated_binary {
            eprintln!(
                "separated arithmetic_bits {} projection_start {} end {} bindings {}",
                sep.arithmetic_bits,
                sep.projection_start,
                sep.end,
                sep.bindings.len()
            );
        }
        eprintln!(
            "opening active_columns {} column_start {} packed_words {} final_log {} committed_words {}",
            self.opening.active_columns(),
            self.opening.column_start(),
            self.beep.packed_words(),
            self.beep.final_log(),
            self.binary_masks.committed_words()
        );
    }
}

impl DeviceKey {
    /// Prove as [`HinokiKey::prove_circuit_with_binary`] does, in small space.
    #[cfg(not(hinoki_device))]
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

    /// The advice values the prover reads for this circuit, in the order it
    /// reads them, so a device without the circuit's synthesizer can prove
    /// from them with [`DeviceKey::prove_with_tape`].
    #[cfg(not(hinoki_device))]
    pub fn witness_tape<C: Circuit<Fp>>(
        &self,
        circuit: &C,
        instance: &[&[Fp]],
        inputs: &[bool],
    ) -> Result<Vec<Fp>, String> {
        let advice = self.key.circuit_advice(circuit, instance)?;
        let tape = std::cell::RefCell::new(Vec::new());
        self.key
            .relation
            .witness_from_advice(instance, inputs, |cell| {
                let value = advice[self
                    .key
                    .advice_selection
                    .rank(cell)
                    .expect("compiled advice read")];
                tape.borrow_mut().push(value);
                value
            })?;
        Ok(tape.into_inner())
    }

    /// Prove from a [`DeviceKey::witness_tape`]. The proof is the one
    /// [`DeviceKey::prove_circuit_with_binary`] makes with the same randomness.
    pub fn prove_with_tape(
        &self,
        instance: &[&[Fp]],
        inputs: &[bool],
        tape: Vec<Fp>,
    ) -> Result<HinokiProof, String> {
        let next = std::cell::Cell::new(0);
        LOWMEM.with(|flag| flag.set(true));
        let proof = self.key.prove_with_advice(instance, inputs, move |_| {
            let value = tape[next.get()];
            next.set(next.get() + 1);
            value
        });
        LOWMEM.with(|flag| flag.set(false));
        proof
    }

    /// The key in the form [`DeviceKey::from_bytes`] reads, without the
    /// transcript domain.
    #[cfg(feature = "device-key")]
    pub fn to_bytes(&self) -> Vec<u8> {
        postcard::to_allocvec(&self.key).expect("the key serializes")
    }

    /// Moves the binary schedule's zstd frames out of the key, in the form a
    /// device build reads them back in from: the frame count, each frame's
    /// length and the frames, lengths as little-endian `u32`. A device build
    /// takes the frames from its own store rather than the key, so it can
    /// drop them while the prover isn't walking the schedule.
    #[cfg(all(feature = "device-key", not(hinoki_device)))]
    pub fn take_schedule_frames(&mut self) -> Vec<u8> {
        self.key
            .relation
            .binary
            .compact
            .as_mut()
            .expect("a device key's schedule is compact")
            .take_frames()
    }

    /// The transcript domain the key's proofs bind.
    pub fn domain(&self) -> &'static [u8] {
        self.key.domain
    }

    /// Read a key [`DeviceKey::to_bytes`] wrote, with its transcript domain.
    #[cfg(hinoki_device)]
    pub fn from_bytes(bytes: &[u8], domain: &'static [u8]) -> Option<Self> {
        let mut key: HinokiKey = postcard::from_bytes(bytes).ok()?;
        key.domain = domain;
        Some(Self { key })
    }
}
