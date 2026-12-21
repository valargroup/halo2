//! # halo2_proofs
//!
//! Without the default `std` feature the crate builds on `core` and `alloc`
//! with the circuit API and witness synthesis, and with `device-prover`
//! Hinoki's low-memory prover.

#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(docsrs, feature(doc_cfg))]
// The actual lints we want to disable.
#![allow(clippy::op_ref, clippy::many_single_char_names)]
#![deny(rustdoc::broken_intra_doc_links)]
#![deny(missing_debug_implementations)]
#![deny(missing_docs)]
#![deny(unsafe_code)]
// Without `std` only the device prover is built, so code it shares with key
// generation is partly dead there. `std` builds keep these lints.
#![cfg_attr(
    not(feature = "std"),
    allow(dead_code, unused_imports, unused_variables)
)]

extern crate alloc;

#[cfg(all(
    feature = "unstable-hinoki",
    not(feature = "std"),
    not(feature = "device-prover")
))]
compile_error!("Hinoki without `std` proves on a device: enable `device-prover`.");

pub mod arithmetic;
pub mod circuit;
pub use pasta_curves as pasta;
mod multicore;
pub mod plonk;
pub mod poly;
#[cfg(feature = "std")]
pub mod transcript;

#[cfg(feature = "std")]
pub mod dev;
#[cfg(feature = "std")]
mod helpers;
