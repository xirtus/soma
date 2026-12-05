//! Stage implementations. `registry()` is what the `fnords` binary runs with.
//!
//! Each port adds its stages here with one `r.insert(...)` line, behind its
//! own cargo feature if it pulls in an ML stack.

use crate::stage::Registry;

#[cfg(feature = "mlx")]
pub mod recover_dwq;
#[cfg(feature = "mlx")]
pub mod teacher_dump;

pub fn registry() -> Registry {
    #[allow(unused_mut)]
    let mut r = Registry::new();
    #[cfg(feature = "mlx")]
    {
        r.insert("teacher_dump", teacher_dump::TeacherDump);
        r.insert("recover_dwq", recover_dwq::RecoverDwq);
    }
    r
}
