//! Hinoki proves Pallas circuits with a packed bit witness and a BitZ + BEEP opening.
//!
//! The prover checks the compiled relation with sumcheck and opens the packed witness
//! using the BitZ GKR reduction and BEEP. This implementation is experimental
//! and needs a complete soundness and zero-knowledge analysis.

mod binary_field;
mod circuit;
mod fp64_field;
mod instance;
mod lowmem;
mod pcs;
mod proof;
mod transcript;

pub use circuit::binary_circuit::{BinaryCircuit, BinaryCircuitBuilder, BinaryWire};
pub use circuit::layout::CellAddress;
#[cfg(not(hinoki_device))]
pub use circuit::synthesis::{advice_column_index, CircuitLayout};
pub use instance::{InstanceShape, InstanceValue};
pub use lowmem::DeviceKey;
pub use proof::{HinokiKey, HinokiProof, OpeningProfile};

/// 64-by-64-bit carryless multiplications, for operation counts.
pub static CARRYLESS_MULS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// 64-by-64-bit integer multiplications in fp64 and its extension, for operation counts.
pub static INTEGER_MULS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Unreduced 128-by-128-bit carry-less products (three 64-bit multiplies each), for operation counts.
pub static F128_PRODUCTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Reductions of a 256-bit carry-less product modulo the field polynomial, for operation counts.
pub static F128_REDUCTIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Salted Merkle leaves hashed, for operation counts.
pub static BLAKE3_LEAVES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Merkle parent nodes hashed, for operation counts.
pub static BLAKE3_NODES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Other bytes absorbed into or squeezed from BLAKE3, for operation counts.
pub static BLAKE3_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Bytes of the low-memory key's schedule decompressed, for operation counts.
pub static KEY_BYTES_DECODED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Proof-of-work nonces tried, for operation counts.
pub static GRIND_TRIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Add `n` to an operation counter.
pub(crate) fn count(counter: &std::sync::atomic::AtomicU64, n: usize) {
    counter.fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
}

/// Called with a stage name at each prover and key-build stage, for memory probes.
pub static STAGE_HOOK: std::sync::OnceLock<fn(&str)> = std::sync::OnceLock::new();

/// When set, every random seed the prover draws is derived from this seed and
/// a counter instead of the system generator, so that two provers given the
/// same seed can be compared byte for byte. For measurements and tests only.
pub static FIXED_RANDOMNESS: std::sync::Mutex<Option<([u8; 32], u64)>> =
    std::sync::Mutex::new(None);

/// Report a stage to [`STAGE_HOOK`], if one is set.
pub(crate) fn probe(name: &str) {
    if let Some(hook) = STAGE_HOOK.get() {
        hook(name);
    }
}
