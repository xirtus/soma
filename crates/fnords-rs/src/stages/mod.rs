//! Stage implementations. `registry()` is what the `fnords` binary runs with.
//!
//! Each port adds its stages here with one `r.insert(...)` line, behind its
//! own cargo feature if it pulls in an ML stack.

use crate::stage::Registry;

pub mod gate;
pub mod package;
pub mod reap;

pub fn registry() -> Registry {
    let mut r = Registry::new();
    r.insert("validate_gate", gate::Gate::default());
    r.insert("package", package::PackageStage);
    r.insert("reap_prune", reap::Reap::default());
    r
}
