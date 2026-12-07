// SPDX-License-Identifier: Apache-2.0
//! Drive the Rust MLX stages until the `fnords` CLI exists.
//!
//!   mlx_dwq run <recipe.yaml> [--workdir DIR] [--redo id,id] [--until id]   run a recipe; --redo forgets those stages first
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
            let mut until: Option<String> = None;
            let mut i = 2;
            while i < a.len() {
                match a[i].as_str() {
                    "--workdir" => workdir = Some(PathBuf::from(&a[i + 1])),
                    "--redo" => redo = a[i + 1].split(',').map(String::from).collect(),
                    "--until" => until = Some(a[i + 1].clone()),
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
            let ctx = runner::run(&recipe, &reg, RunOptions { workdir: Some(&wd), until: until.as_deref(), ..Default::default() })?;
            println!("{}", serde_json::to_string_pretty(&ctx.state["stages"])?);
        }
        Some("bench") => bench(&a[1..])?,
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

/// `mlx_dwq bench <model_dir> [batch] [seq] [iters]`: ms per step for forward, DWQ grad, DWQ step,
/// LoRA grad, LoRA step on a fixed random batch. `scripts/bench_step.py` is the Python twin.
fn bench(a: &[String]) -> Result<()> {
    use fnords::mlx::{dwq, lora};
    use mlx_rs::Dtype;
    use std::time::Instant;
    fnords::mlx::limit_cache();
    let mut m = Model::load(std::path::Path::new(&a[0]))?;
    let b: i32 = a.get(1).map(|s| s.parse()).transpose()?.unwrap_or(4);
    let t: i32 = a.get(2).map(|s| s.parse()).transpose()?.unwrap_or(256);
    let iters: usize = a.get(3).map(|s| s.parse()).transpose()?.unwrap_or(10);
    mlx_rs::random::seed(0)?;
    let vocab = m.weights["model.embed_tokens.weight"].shape()[0];
    let x = mlx_rs::random::randint::<_, i32>(0, vocab, &[b, t], None)?;
    let none = Overrides::new();
    let logits = m.forward(&none, &x)?;
    let (tl, ids) = fnords::mlx::teacher::top_k(&logits, 256)?;
    let tl = tl.as_dtype(Dtype::Float16)?;
    let mask = mlx_rs::ops::ones::<f32>(&[b, t])?;
    mlx_rs::transforms::eval([&tl, &ids, &mask])?;
    let time = |name: &str, f: &mut dyn FnMut() -> Result<()>| -> Result<()> {
        for _ in 0..3 {
            f()?;
        }
        let _ = mlx_rs::memory::reset_peak_memory();
        let t0 = Instant::now();
        for _ in 0..iters {
            f()?;
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        let peak = mlx_rs::memory::peak_memory().unwrap_or(0) as f64 / 1e9;
        println!("{name:<10} {ms:8.1} ms/step  {:8.0} tok/s  peak {peak:.2} GB", (b * t) as f64 / ms * 1000.0);
        Ok(())
    };
    time("forward", &mut || {
        let y = m.forward(&none, &x)?;
        mlx_rs::transforms::eval([&y])?;
        Ok(())
    })?;
    // DWQ
    let skip = std::env::var("FNORDS_BENCH_SKIP").ok().map(|r| regex::Regex::new(&r)).transpose()?;
    let keep = std::env::var("FNORDS_BENCH_KEEP").ok().map(|r| regex::Regex::new(&r)).transpose()?;
    let keys: Vec<String> = m
        .dwq_trainable()
        .into_iter()
        .filter(|k| skip.as_ref().is_none_or(|r| !r.is_match(k)) && keep.as_ref().is_none_or(|r| r.is_match(k)))
        .collect();
    let mut keys = keys;
    if std::env::var_os("FNORDS_BENCH_REVERSE").is_some() {
        keys.reverse();
    }
    let n = keys.len();
    let mut params: Vec<Array> = keys.iter().map(|k| m.weights[k].as_dtype(Dtype::Float32)).collect::<Result<_, _>>()?;
    {
        let mref = &m;
        let keys = &keys;
        let loss_fn = move |args: &[Array]| -> Result<Vec<Array>, mlx_rs::error::Exception> {
            let cast: Vec<Array> = args[..n].iter().map(|p| p.as_dtype(Dtype::Bfloat16)).collect::<Result<_, _>>()?;
            let o: Overrides = keys.iter().map(|k| k.as_str()).zip(cast.iter()).collect();
            let lg = mref.forward(&o, &args[n]).map_err(|e| mlx_rs::error::Exception::custom(e.to_string()))?;
            Ok(vec![dwq::distill_loss(&lg, &args[n + 1], &args[n + 2], &args[n + 3], 2.0)?])
        };
        let argnums: Vec<i32> = (0..n as i32).collect();
        let mut vg = mlx_rs::transforms::value_and_grad_with_argnums(loss_fn, &argnums[..]);
        let mut args_of = |p: &[Array]| { let mut v = p.to_vec(); v.extend([x.clone(), tl.clone(), ids.clone(), mask.clone()]); v };
        time("dwq_grad", &mut || {
            let (v, g) = vg(&args_of(&params))?;
            let mut e: Vec<&Array> = g.iter().collect();
            e.push(&v[0]);
            mlx_rs::transforms::eval(e)?;
            Ok(())
        })?;
        let mut opt = dwq::Adam::new(1e-6, true, &params)?;
        time("dwq_step", &mut || {
            let (v, g) = vg(&args_of(&params))?;
            opt.update(&mut params, &g)?;
            let mut e: Vec<&Array> = params.iter().chain(opt.m.iter()).chain(opt.v.iter()).collect();
            e.push(&v[0]);
            mlx_rs::transforms::eval(e)?;
            Ok(())
        })?;
    }
    // LoRA on every quantized layer in the blocks, rank 8
    let targets = lora::select_targets(&m, 8, &["model.layers.*".to_string()])?;
    m.lora_scale = 2.0;
    let init = lora::init_params(&m, &targets, 8, 0)?;
    let lkeys: Vec<String> = init.iter().map(|(k, _)| k.clone()).collect();
    let mut lp: Vec<Array> = init.into_iter().map(|(_, a)| a).collect();
    let ln = lkeys.len();
    let mref = &m;
    let lkr = &lkeys;
    let loss_fn = move |args: &[Array]| -> Result<Vec<Array>, mlx_rs::error::Exception> {
        let o: Overrides = lkr.iter().map(|k| k.as_str()).zip(args[..ln].iter()).collect();
        let lg = mref.forward(&o, &args[ln]).map_err(|e| mlx_rs::error::Exception::custom(e.to_string()))?;
        Ok(vec![dwq::distill_loss(&lg, &args[ln + 1], &args[ln + 2], &args[ln + 3], 2.0)?])
    };
    let argnums: Vec<i32> = (0..ln as i32).collect();
    let mut vg = mlx_rs::transforms::value_and_grad_with_argnums(loss_fn, &argnums[..]);
    let args_of = |p: &[Array]| { let mut v = p.to_vec(); v.extend([x.clone(), tl.clone(), ids.clone(), mask.clone()]); v };
    time("lora_grad", &mut || {
        let (v, g) = vg(&args_of(&lp))?;
        let mut e: Vec<&Array> = g.iter().collect();
        e.push(&v[0]);
        mlx_rs::transforms::eval(e)?;
        Ok(())
    })?;
    let mut opt = dwq::Adam::new(1e-5, false, &lp)?;
    time("lora_step", &mut || {
        let (v, g) = vg(&args_of(&lp))?;
        opt.update(&mut lp, &g)?;
        let mut e: Vec<&Array> = lp.iter().chain(opt.m.iter()).chain(opt.v.iter()).collect();
        e.push(&v[0]);
        mlx_rs::transforms::eval(e)?;
        Ok(())
    })?;
    println!("dwq tensors {n}, lora targets {}", targets.len());
    Ok(())
}
