//! Stage implementations. `registry()` is what the `fnords` binary runs with.
//!
//! Each port adds its stages here with one `r.insert(...)` line, behind its
//! own cargo feature if it pulls in an ML stack.

use crate::stage::Registry;

pub mod gate;
pub mod package;
pub mod reap;
pub mod rotate;
pub mod plan_bits;
pub mod quantize_mixed;
#[cfg(feature = "mlx")]
pub mod recover_dwq;
#[cfg(feature = "mlx")]
pub mod recover_lora;
#[cfg(feature = "mlx")]
pub mod teacher_dump;

pub fn registry() -> Registry {
    let mut r = Registry::new();
    #[cfg(not(feature = "mlx"))]
    r.insert("validate_gate", gate::Gate::default());
    r.insert("package", package::PackageStage);
    #[cfg(not(feature = "mlx"))]
    r.insert("reap_prune", reap::Reap::default());
    r.insert("quantize_mixed", quantize_mixed::QuantizeMixedStage);
    r.insert("rotate", rotate::RotateStage);
    #[cfg(feature = "mlx")]
    {
        r.insert("teacher_dump", teacher_dump::TeacherDump);
        r.insert("reap_prune", reap::Reap { probe: Some(Box::new(crate::mlx::moe::MlxExpertProbe)) });
        r.insert("recover_dwq", recover_dwq::RecoverDwq);
        r.insert("plan_bits", plan_bits::PlanBitsStage(crate::mlx::grads::MlxGrads));
        r.insert("recover_lora", recover_lora::RecoverLora);
        r.insert("validate_gate", gate::Gate { measure: Some(Box::new(crate::mlx::measure::MlxMeasure)) });
    }
    r
}
