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

#[cfg(not(feature = "std"))]
use spin::Lazy as LazyLock;
/// `std`'s lazily built statics, or `spin`'s without `std`.
#[cfg(feature = "std")]
use std::sync::LazyLock;

pub use circuit::binary_circuit::BinaryCircuit;
#[cfg(feature = "std")]
pub use circuit::binary_circuit::{BinaryCircuitBuilder, BinaryWire};
pub use circuit::layout::CellAddress;
#[cfg(feature = "std")]
pub use circuit::synthesis::{advice_column_index, CircuitLayout};
pub use instance::{InstanceShape, InstanceValue};
pub use lowmem::DeviceKey;
#[cfg(hinoki_paged)]
pub use lowmem::PagedDevice;
#[cfg(feature = "device-prover")]
pub use lowmem::{Device, DeviceAdvice};
pub use proof::{HinokiKey, HinokiProof, OpeningProfile};

/// `len` zeros of a field, whose default value is its zero.
#[cfg(not(hinoki_paged))]
pub(in crate::plonk::hinoki) fn zeros<T: Clone + Default>(len: usize) -> alloc::vec::Vec<T> {
    alloc::vec![T::default(); len]
}

/// A type whose zero is all zero bytes, with no padding.
///
/// # Safety
/// Memory of the type's size that holds only zero bytes must be a value of it.
#[cfg(hinoki_paged)]
#[allow(unsafe_code)]
pub(in crate::plonk::hinoki) unsafe trait ZeroBytes: Copy {}

// SAFETY: four `u64` limbs, all zero for the field's zero.
#[cfg(hinoki_paged)]
#[allow(unsafe_code)]
unsafe impl ZeroBytes for pasta_curves::pallas::Base {}

/// `len` zeros, as `vec![zero; len]` gives, from memory the allocator hands out
/// cleared. A paged device's allocator clears a large block without writing to it,
/// where writing the zeros would send each page of the table to its host and bring it
/// back when the table is filled.
#[cfg(hinoki_paged)]
#[allow(unsafe_code)]
pub(in crate::plonk::hinoki) fn zeros<T: ZeroBytes>(len: usize) -> alloc::vec::Vec<T> {
    let layout = core::alloc::Layout::array::<T>(len).expect("a table fits in memory");
    if layout.size() == 0 {
        return alloc::vec::Vec::new();
    }
    // SAFETY: the block is laid out as `len` values of `T`, and zero bytes are a `T`.
    unsafe {
        let ptr = alloc::alloc::alloc_zeroed(layout);
        if ptr.is_null() {
            alloc::alloc::handle_alloc_error(layout);
        }
        alloc::vec::Vec::from_raw_parts(ptr.cast(), len, len)
    }
}
