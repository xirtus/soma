//! Standalone quantization tools (the same code the pipeline's stages run):
//!
//!   fnords-quant quantize --model DIR --out DIR [--config stage.json] [--bit-plan bit_plan.json]
//!   fnords-quant plan     --model DIR --grads DIR_WITH_ONE_SAFETENSORS --batches N --out bit_plan.json [--config stage.json]
//!   fnords-quant allocate --sensitivity bit_plan.json --out bit_plan.json [--config stage.json]
//!
//! `--config` is the recipe's stage as JSON, with the recipe's field names (quantize_mixed:
//! default_bits, group_size, rules, requantize; plan_bits: low_bits, high_bits, low_group_size,
//! high_group_size, target_bpw, pinned). `plan` takes gradients summed over N batches, keyed
//! `<path>.weight`, computed at the low-bit weights.

use anyhow::{bail, Context, Result};
use fnords::mlxq::{io, plan};
use fnords::recipe::{PlanBits, QuantizeMixed};
use fnords::stages::{plan_bits, quantize_mixed};
use serde_json::Value;
use std::path::{Path, PathBuf};

fn arg(a: &[String], k: &str) -> Option<String> {
    a.iter().position(|x| x == &format!("--{k}")).and_then(|i| a.get(i + 1).cloned())
}

fn req(a: &[String], k: &str) -> Result<String> {
    arg(a, k).with_context(|| format!("missing --{k}"))
}

fn stage<T: serde::de::DeserializeOwned>(a: &[String]) -> Result<T> {
    let v: Value = match arg(a, "config") {
        Some(p) => serde_json::from_str(&std::fs::read_to_string(p)?)?,
        None => Value::Object(Default::default()),
    };
    Ok(serde_json::from_value(v)?)
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    if matches!(a.get(1).map(String::as_str), Some("-h" | "--help" | "help")) {
        println!(
            "fnords-quant — Standalone mixed-bit quantization and sensitivity tools\n\n\
             USAGE:\n\
             \tfnords-quant quantize --model DIR --out DIR [--config stage.json] [--bit-plan bit_plan.json]\n\
             \tfnords-quant plan     --model DIR --grads DIR --batches N --out bit_plan.json [--config stage.json]\n\
             \tfnords-quant allocate --sensitivity bit_plan.json --out bit_plan.json [--config stage.json]\n\n\
             OPTIONS:\n\
             \t-h, --help  Print this help message and exit"
        );
        return Ok(());
    }
    let out = |v: Value| println!("{}", serde_json::to_string_pretty(&v).unwrap());
    match a.get(1).map(String::as_str) {
        Some("quantize") => {
            let mut cfg: QuantizeMixed = stage(&a)?;
            let bp = match arg(&a, "bit-plan") {
                Some(p) => {
                    cfg.bit_plan = Some(p.clone());
                    Some(quantize_mixed::read_bit_plan(Path::new(&p))?)
                }
                None => None,
            };
            out(quantize_mixed::quantize_dir(&cfg, Path::new(&req(&a, "model")?), Path::new(&req(&a, "out")?), bp)?);
        }
        Some("plan") => {
            let cfg: PlanBits = stage(&a)?;
            let model = PathBuf::from(req(&a, "model")?);
            let (w, config) = io::load_model(&model)?;
            if config.contains_key("quantization") {
                bail!("plan needs a float model (run it before quantize)");
            }
            let n: usize = req(&a, "batches")?.parse()?;
            let pc = plan_bits::plan_cfg(&cfg);
            let rows = plan::sensitivity(&w, &io::load_dir(Path::new(&req(&a, "grads")?))?, n, &pc)?;
            out(plan_bits::write_plan(Path::new(&req(&a, "out")?), &rows, &pc, n)?);
        }
        Some("allocate") => {
            let cfg: PlanBits = stage(&a)?;
            let v: Value = serde_json::from_str(&std::fs::read_to_string(req(&a, "sensitivity")?)?)?;
            let rows: Vec<plan::Row> = serde_json::from_value(v["sensitivity"].clone())?;
            out(plan_bits::write_plan(Path::new(&req(&a, "out")?), &rows, &plan_bits::plan_cfg(&cfg), 0)?);
        }
        _ => bail!("usage: fnords-quant quantize|plan|allocate ... (see the top of src/bin/fnords-quant.rs)"),
    }
    Ok(())
}
