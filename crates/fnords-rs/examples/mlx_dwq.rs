// SPDX-License-Identifier: Apache-2.0
//! Drive the Rust MLX stages until the `fnords` CLI exists.
//!
//!   mlx_dwq run <recipe.yaml> [--workdir DIR] [--redo id,id]   run a recipe; --redo forgets those stages first
//!                                                              (so a Python run can be re-done in Rust)
//!   mlx_dwq logits <model_dir> <out.safetensors> <id> <id>...  forward one row, save logits (parity checks)

use anyhow::{bail, Result};
use fnords::mlx::model::{Model, Overrides};
use fnords::runner::{self, RunOptions};
use fnords::Recipe;
use mlx_rs::Array;
use std::path::PathBuf;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match a.first().map(|s| s.as_str()) {
        Some("run") => {
            let recipe = Recipe::from_yaml(&std::fs::read_to_string(&a[1])?)?;
            let mut workdir = None;
            let mut redo: Vec<String> = vec![];
            let mut i = 2;
            while i < a.len() {
                match a[i].as_str() {
                    "--workdir" => workdir = Some(PathBuf::from(&a[i + 1])),
                    "--redo" => redo = a[i + 1].split(',').map(String::from).collect(),
                    x => bail!("unknown argument {x}"),
                }
                i += 2;
            }
            let wd = runner::workdir_of(&recipe, workdir.as_deref());
            if !redo.is_empty() {
                let f = wd.join("state.json");
                let mut st: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&f)?)?;
                for id in &redo {
                    st["stages"].as_object_mut().map(|m| m.remove(id));
                }
                std::fs::write(&f, serde_json::to_string_pretty(&st)?)?;
            }
            let reg = fnords::stages::registry();
            let ctx = runner::run(&recipe, &reg, RunOptions { workdir: Some(&wd), ..Default::default() })?;
            println!("{}", serde_json::to_string_pretty(&ctx.state["stages"])?);
        }
        Some("logits") => {
            let m = Model::load(std::path::Path::new(&a[1]))?;
            let ids: Vec<i32> = a[3..].iter().map(|s| s.parse()).collect::<Result<_, _>>()?;
            let x = Array::from_slice(&ids, &[1, ids.len() as i32]);
            let y = m.forward(&Overrides::new(), &x)?.as_dtype(mlx_rs::Dtype::Float32)?;
            Array::save_safetensors([("logits", &y)], None, &a[2]).map_err(|e| anyhow::anyhow!("{e}"))?;
        }
        _ => bail!("usage: mlx_dwq run <recipe.yaml> [--workdir DIR] [--redo ids] | mlx_dwq logits <model> <out> <ids...>"),
    }
    Ok(())
}
