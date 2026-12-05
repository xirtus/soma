//! Stage implementations. `registry()` is what the `fnords` binary runs with.
//!
//! Each port adds its stages here with one `r.insert(...)` line, behind its
//! own cargo feature if it pulls in an ML stack.

use crate::stage::Registry;

pub mod plan_bits;
pub mod quantize_mixed;

pub fn registry() -> Registry {
    #[allow(unused_mut)]
    let mut r = Registry::new();
    r.insert("quantize_mixed", quantize_mixed::QuantizeMixedStage);
    // plan_bits: r.insert("plan_bits", plan_bits::PlanBitsStage(<a DistillGrads backend>));
    r
}
