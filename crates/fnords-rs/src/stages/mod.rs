//! Stage implementations. `registry()` is what the `fnords` binary runs with.
//!
//! Each port adds its stages here with one `r.insert(...)` line, behind its
//! own cargo feature if it pulls in an ML stack.

use crate::stage::Registry;

pub fn registry() -> Registry {
    #[allow(unused_mut)]
    let mut r = Registry::new();
    r
}
