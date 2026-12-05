// SPDX-License-Identifier: Apache-2.0
//! Soma's runtime half: read a `.soma` bundle and check it is exactly what its
//! documents say, as the shared contract (CONTRACT.md, v0.1) defines.
//!
//! `no_std` over `alloc`, no dependencies, so an app can link it anywhere
//! (Vegavis on SexOS included). Files come through the [`bundle::Fs`] trait.
//!
//! - [`blake3`] is BLAKE3-256.
//! - [`value`] has the value documents parse to, a JSON reader, RFC 8785 canonical JSON.
//! - [`toml`] is the TOML reader for contract documents.
//! - [`bundle`] has hashes, the live epoch, its crafts, handbooks and receipts.
//! - [`epoch`] lists every epoch, reads the journal, and rolls back or forward.
//! - [`route`] picks the crafts to mount for a prompt, as the Python harness does.
//! - [`experience`] appends to and reads the experience log.
//!
//! What it does not do yet: check Ed25519 signatures, validate every field of
//! the JSON Schemas (it checks the fields it reads), promote a new epoch
//! through the receipt gate, or read handbooks.
#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod blake3;
pub mod bundle;
pub mod epoch;
pub mod experience;
pub mod route;
pub mod toml;
pub mod value;

#[cfg(feature = "std")]
pub mod host;
