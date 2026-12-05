// SPDX-License-Identifier: Apache-2.0
//! `fnords distillery`: split a teacher into a verified `.handbook` (facts) and `.craft`
//! training data (skill). Rust port of `mlx_recover.distillery`; see `docs/distillery.md`
//! in `packages/mlx-recover`. Given the same teacher replies it writes the same bytes.

pub mod cli;
pub mod craft;
pub mod handbook;
pub mod py;
pub mod teacher;

pub use py::Py;
pub use teacher::{Ask, PolicyError, Teacher, TeacherSpec};
