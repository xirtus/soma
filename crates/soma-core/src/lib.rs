// SPDX-License-Identifier: Apache-2.0
//! Soma's runtime half: read a `.soma` bundle and check it is exactly what its
//! documents say, as the shared contract (CONTRACT.md, v0.1) defines.
//!
//! `no_std` over `alloc`, no dependencies by default, so an app can link it anywhere
//! (Vegavis on SexOS included). Files come through the [`bundle::Fs`] trait.
//!
//! - [`blake3`] is BLAKE3-256.
//! - [`value`] has the value documents parse to, a JSON reader, RFC 8785 canonical JSON.
//! - [`toml`] is the TOML reader for contract documents.
//! - [`bundle`] has hashes, the live epoch, its crafts, handbooks and receipts.
//! - [`epoch`] lists every epoch, reads the journal, and rolls back or forward.
//! - [`route`] picks the crafts to mount for a prompt, as the Python harness does.
//! - [`experience`] appends to and reads the experience log.
//! - [`sig`] checks Ed25519 signatures on documents; with the `sign` feature
//!   (on with `std`) it signs them, using ed25519-dalek.
//! - [`gate`] is the receipt gate: the rule, the receipt, the run.
//! - [`verifier`] runs the eval suite as an external command.
//! - [`handbook`] looks up and searches handbooks.
//! - [`promote`] stages a craft, proposes an epoch and flips to it behind the gate.
//! - [`contract`] validates a document in full against the contract's JSON Schemas
//!   (v0.1, and the v0.2 draft with its rules), as the Python `soma_contract.check` does;
//!   [`pattern`] is the regular-expression matcher its schemas need.
//!
//! The bundle reader checks the fields it reads; [`contract::validate`] checks all of them.
#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod backend;
pub mod blake3;
pub mod bundle;
pub mod capsule;
pub mod contract;
pub mod egm_port;
pub mod epoch;
pub mod experience;
pub mod gate;
pub mod handbook;
pub mod lineage;
pub mod pattern;
pub mod policy;
pub mod promote;
pub mod route;
pub mod sig;
pub mod strata_pager;
pub mod toml;
pub mod value;
pub mod verifier;

#[cfg(feature = "std")]
pub mod host;
