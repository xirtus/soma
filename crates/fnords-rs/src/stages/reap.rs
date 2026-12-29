//! REAP expert pruning (Router-weighted Expert Activation Pruning, Lasby et al. 2025).
//!
//! An expert's saliency is the mean, over the calibration tokens routed to it, of
//! `gate_value * ||expert_output||`. Measuring it needs forward passes, so it comes from an
//! [`ExpertProbe`] backend. Everything else is here and needs no ML stack: choosing the
//! experts to keep, slicing every expert tensor and the router's rows along the expert axis
//! (float or MLX-quantized: `weight`, `scales`, `biases` alike), and fixing `config.json`.
//!
//! Supports MLX layouts of Qwen3-MoE (`<block>.gate`) and Granite-MoE (`<block>.router.layer`),
//! with experts in `<block>.switch_mlp.{gate,up,down}_proj`. The same number of experts is
//! removed from every layer because the config has a single expert count.

use crate::backend::{ExpertProbe, MoeLayer};
use crate::stage::{Context, Plan, Stage};
use crate::StageConfig;
use anyhow::{anyhow, bail, Context as _, Result};
use regex::Regex;
use safetensors::{SafeTensors, View};
use serde_json::{json, Value};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::LazyLock;

pub const CONFIG_KEYS: [&str; 2] = ["num_experts", "num_local_experts"];

/// Experts to keep: the `n_keep` highest saliencies (ties keep the lower index), sorted.
pub fn choose(saliency: &[f64], n_keep: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..saliency.len()).collect();
    idx.sort_by(|&a, &b| saliency[b].partial_cmp(&saliency[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    let mut keep = idx[..n_keep.min(idx.len())].to_vec();
    keep.sort();
    keep
}

/// Experts kept per layer for a config with `n` experts routed top-`top_k`.
pub fn keep_count(n: usize, top_k: usize, ratio: f64) -> Result<usize> {
    if !ratio.is_finite() || !(0.0..=1.0).contains(&ratio) {
        bail!("reap_prune: prune_ratio must be a finite number in [0, 1]");
    }
    // Python's round() is round-half-to-even.
    let r = (n as f64 * ratio).round_ties_even();
    let keep = n.saturating_sub(r as usize);
    if keep < top_k {
        bail!("reap_prune: keeping {keep} experts but the router picks top-{top_k}");
    }
    Ok(keep)
}

static LAYER_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\.layers\.(\d+)\.").unwrap());

fn layer_index(name: &str) -> i64 {
    LAYER_RE.captures(name).and_then(|c| c[1].parse().ok()).unwrap_or(-1)
}

/// MoE blocks found by tensor name, in layer order: (router prefix, expert prefixes).
pub fn discover(names: &[String]) -> Vec<(String, Vec<String>)> {
    static DISCOVER_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(.*)\.switch_mlp\.(gate|up|down)_proj\.weight$").unwrap());
    let re = &*DISCOVER_RE;
    let mut blocks: BTreeMap<(i64, String), Vec<String>> = BTreeMap::new();
    for n in names {
        if let Some(c) = re.captures(n) {
            let block = c[1].to_string();
            blocks.entry((layer_index(n), block.clone())).or_default().push(format!("{block}.switch_mlp.{}_proj", &c[2]));
        }
    }
    let has = |p: &str| names.iter().any(|n| n == &format!("{p}.weight"));
    blocks
        .into_iter()
        .filter_map(|((_, block), mut experts)| {
            experts.sort();
            let router = [format!("{block}.gate"), format!("{block}.router.layer")].into_iter().find(|r| has(r))?;
            Some((router, experts))
        })
        .collect()
}

struct Shard {
    file: String,
    map: memmap2::Mmap,
}

fn shards(dir: &Path) -> Result<Vec<Shard>> {
    let mut files: Vec<String> = std::fs::read_dir(dir)?
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|f| f.ends_with(".safetensors"))
        .collect();
    files.sort();
    if files.is_empty() {
        bail!("{}: no *.safetensors", dir.display());
    }
    files
        .into_iter()
        .map(|f| {
            let fh = std::fs::File::open(dir.join(&f))?;
            // SAFETY: read-only map of a file this process does not modify while mapped.
            let map = unsafe { memmap2::Mmap::map(&fh)? };
            Ok(Shard { file: f, map })
        })
        .collect()
}

/// Tensor names in every shard of a model folder.
pub fn tensor_names(dir: &Path) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for s in shards(dir)? {
        out.extend(SafeTensors::deserialize(&s.map)?.names().into_iter().cloned());
    }
    Ok(out)
}

/// One tensor of the output, read from the source file only when it is written. The map is
/// used for the header alone: plain reads are much faster than page faults on macOS, where
/// writing a 2 GB pruned model through the map took 6 s against 1.7 s for mlx-lm.
struct Lazy<'a> {
    file: &'a std::fs::File,
    dtype: safetensors::Dtype,
    shape: Vec<usize>,
    offset: u64,
    len: usize,
    /// (experts to keep, bytes per expert) when the tensor is sliced on the expert axis.
    rows: Option<(&'a [usize], usize)>,
}

impl safetensors::View for Lazy<'_> {
    fn dtype(&self) -> safetensors::Dtype {
        self.dtype
    }
    fn shape(&self) -> &[usize] {
        &self.shape
    }
    fn data(&self) -> Cow<'_, [u8]> {
        use std::os::unix::fs::FileExt;
        let mut d = vec![0u8; self.data_len()];
        let read = match self.rows {
            Some((keep, row)) => keep.iter().zip(d.chunks_exact_mut(row.max(1))).try_for_each(|(&i, out)| self.file.read_exact_at(out, self.offset + (i * row) as u64)),
            None => self.file.read_exact_at(&mut d, self.offset),
        };
        // `View::data` cannot return an error; a short read here means the source changed under us.
        read.expect("reap_prune: reading the source model failed");
        Cow::Owned(d)
    }
    fn data_len(&self) -> usize {
        match self.rows {
            Some((keep, row)) => keep.len() * row,
            None => self.len,
        }
    }
}

/// Writes a copy of the model in `src` to `dst` keeping only `keep[i]` experts of block `i`.
/// Returns the new expert count.
pub fn prune_model(src: &Path, dst: &Path, blocks: &[(String, Vec<String>)], keep: &[Vec<usize>], n: usize) -> Result<usize> {
    if n == 0 {
        bail!("reap_prune: expert count must be > 0");
    }
    let n_keep = keep.first().map(|k| k.len()).ok_or_else(|| anyhow!("no MoE blocks"))?;
    if keep.iter().any(|k| k.len() != n_keep) {
        bail!("every MoE layer must keep the same number of experts");
    }
    if keep.iter().any(|k| k.iter().any(|&i| i >= n)) {
        bail!("reap_prune: kept expert index out of range for {n} experts");
    }
    // Tensor prefix -> experts to keep.
    let mut plan: HashMap<String, &Vec<usize>> = HashMap::new();
    for ((router, experts), k) in blocks.iter().zip(keep) {
        plan.insert(router.clone(), k);
        for e in experts {
            plan.insert(e.clone(), k);
        }
    }
    std::fs::create_dir_all(dst)?;
    let mut total = 0u64;
    let mut sliced = 0usize;
    for sh in shards(src)? {
        let st = SafeTensors::deserialize(&sh.map)?;
        let (_, meta) = SafeTensors::read_metadata(&sh.map)?;
        let file = std::fs::File::open(src.join(&sh.file))?;
        let base = sh.map.as_ptr() as usize;
        let mut views: Vec<(String, Lazy)> = Vec::new();
        for name in st.names() {
            let t = st.tensor(name)?;
            let prefix = name.rsplit_once('.').map(|x| x.0).unwrap_or("");
            let mut shape = t.shape().to_vec();
            let rows = match plan.get(prefix) {
                Some(k) if shape.first() == Some(&n) => {
                    shape[0] = k.len();
                    sliced += 1;
                    Some((k.as_slice(), t.data().len() / n))
                }
                _ => None,
            };
            let v = Lazy { file: &file, dtype: t.dtype(), shape, offset: (t.data().as_ptr() as usize - base) as u64, len: t.data().len(), rows };
            total += v.data_len() as u64;
            views.push((name.clone(), v));
        }
        safetensors::serialize_to_file(views, &meta.metadata().clone(), &dst.join(&sh.file))?;
    }
    if sliced == 0 {
        bail!("reap_prune: no tensor had {n} experts on its first axis");
    }
    for e in std::fs::read_dir(src)?.flatten() {
        let f = e.file_name().to_string_lossy().into_owned();
        if f.ends_with(".safetensors") || f == "config.json" || !e.file_type()?.is_file() {
            continue;
        }
        let mut bytes = std::fs::read(e.path())?;
        if f == "model.safetensors.index.json" {
            let mut idx: Value = serde_json::from_slice(&bytes)?;
            idx["metadata"]["total_size"] = json!(total);
            bytes = serde_json::to_vec_pretty(&idx)?;
        }
        std::fs::write(dst.join(&f), bytes)?;
    }
    let mut config: Value = serde_json::from_str(&std::fs::read_to_string(src.join("config.json"))?)?;
    let key = CONFIG_KEYS.iter().find(|k| config.get(**k).is_some()).ok_or_else(|| anyhow!("config.json has no expert count"))?;
    config[*key] = json!(n_keep);
    std::fs::write(dst.join("config.json"), serde_json::to_string_pretty(&config)?)?;
    Ok(n_keep)
}

/// Match the probe's layers to the blocks found in the weights (by name, or by order if unnamed).
fn align(blocks: &[(String, Vec<String>)], probe: Vec<MoeLayer>) -> Result<Vec<Vec<f64>>> {
    if probe.len() != blocks.len() {
        bail!("probe measured {} MoE layers, the weights have {}", probe.len(), blocks.len());
    }
    if probe.iter().all(|l| l.router.is_empty()) {
        return Ok(probe.into_iter().map(|l| l.saliency).collect());
    }
    blocks
        .iter()
        .map(|(router, _)| probe.iter().find(|l| &l.router == router).map(|l| l.saliency.clone()).ok_or_else(|| anyhow!("probe has no layer {router}")))
        .collect()
}

/// The `reap_prune` stage.
#[derive(Default)]
pub struct Reap {
    pub probe: Option<Box<dyn ExpertProbe>>,
}

impl Stage for Reap {
    fn run(&self, ctx: &mut Context, plan: &Plan) -> Result<Value> {
        let StageConfig::ReapPrune(cfg) = &plan.stage else { bail!("not a reap_prune stage") };
        if cfg.num_batches == Some(0) {
            bail!("reap_prune: num_batches must be > 0");
        }
        let src = ctx.local_model_path(&plan.model)?;
        if !src.is_dir() {
            bail!("reap_prune: {} is not a local model folder (download it first)", src.display());
        }
        let config: Value = serde_json::from_str(&std::fs::read_to_string(src.join("config.json"))?)?;
        let key = CONFIG_KEYS.iter().find(|k| config.get(**k).is_some()).ok_or_else(|| anyhow!("reap_prune: config.json has no expert count"))?;
        let n = config[*key].as_u64().context("expert count")? as usize;
        let top_k = config["num_experts_per_tok"].as_u64().context("num_experts_per_tok")? as usize;
        let n_keep = keep_count(n, top_k, cfg.prune_ratio)?;
        let blocks = discover(&tensor_names(&src)?);
        if blocks.is_empty() {
            bail!("reap_prune: no supported MoE blocks found (Qwen3-MoE or Granite-MoE MLX layouts)");
        }
        let probe = self.probe.as_ref().ok_or_else(|| anyhow!("reap_prune: needs an ML backend to measure saliency; this build has none"))?;
        let layers = probe.probe(ctx, &src, cfg.num_batches)?;
        let counts: u64 = layers.iter().flat_map(|l| l.counts.iter()).filter(|c| **c == 0).count() as u64;
        let saliency = align(&blocks, layers)?;
        let kept: Vec<Vec<usize>> = saliency.iter().map(|s| choose(s, n_keep)).collect();
        let out = ctx.stage_dir(&plan.id)?;
        let t0 = std::time::Instant::now();
        prune_model(&src, &out.join("model"), &blocks, &kept, n)?;
        ctx.log(&format!("reap_prune: pruned model written in {:.1}s", t0.elapsed().as_secs_f64()));
        std::fs::write(out.join("reap.json"), serde_json::to_string(&json!({"kept": kept, "saliency": saliency}))?)?;
        Ok(json!({
            "experts_before": n,
            "experts_after": n_keep,
            "moe_layers": blocks.len(),
            "experts_never_routed": counts,
            "model": out.join("model").to_string_lossy(),
        }))
    }
}
