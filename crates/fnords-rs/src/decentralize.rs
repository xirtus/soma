// SPDX-License-Identifier: Apache-2.0
//! Qwen4-inspired Weight Decentralizer for Fnords.
//!
//! Decouples a monolithic `.safetensors` checkpoint (dense Transformer, MoE
//! `switch_mlp` / indexed `experts.<i>`, or Qwen4-style Per-Layer N-gram /
//! Engram lookup tables) into Soma's 3-tier memory hierarchy without discarding
//! parameters:
//!
//! - **Tier 0 (`vram_spine/`)**: Active attention, linear-attention (GDN/QSA),
//!   norms, routers, shared experts, `lm_head`, and hot experts kept resident
//!   in GPU VRAM / unified memory.
//! - **Tier 1 (`ram_offload/`)**: Static factual storage (`embed_tokens`,
//!   Per-Layer N-gram / PLE / Engram tables) and warm MoE experts packed into
//!   a 4 KiB-aligned binary shard for zero-copy `mmap` O(1) row lookup in host
//!   RAM.
//! - **Tier 2 (`nvme_lobes/`)**: Cold MoE experts and overflow MLP blocks
//!   extracted into 4 KiB-aligned `.lobe` cartridges (`soma.lobe/1.0`) whose
//!   byte extents plug directly into `soma_core::strata_pager::plan_coalesced_reads`.

use anyhow::{anyhow, bail, Context as _, Result};
use memmap2::Mmap;
use regex::Regex;
use safetensors::tensor::{Dtype, TensorView};
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};
use soma_core::blake3;
use soma_core::strata_pager::{align_up_4k, PAGE_BYTES};
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

/// Master manifest schema written to `decentralize.toml`.
pub const DECENTRALIZED_SCHEMA: &str = "soma.decentralized/0.1";

/// `.lobe` cartridge format version matching `soma-runtime::engram`.
pub const LOBE_FORMAT_VERSION: &str = "soma.lobe/1.0";

/// Target storage tier for a tensor or sliced expert block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryTier {
    /// Tier 0: GPU VRAM / active unified memory (always resident).
    VramSpine,
    /// Tier 1: Host System RAM (zero-copy mmap, O(1) deterministic row/expert lookup).
    RamOffload,
    /// Tier 2: NVMe SSD `.lobe` cartridges (4 KiB-aligned demand paging via StrataPager).
    NvmeLobe,
}

/// Architectural role inferred from tensor names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorRole {
    AttentionOrRecurrent,
    NormOrRouter,
    OutputHead,
    StaticLookupTable,
    MoeExpertStacked,
    MoeExpertIndexed,
    DenseMlp,
    Other,
}

/// Configuration for `plan_decentralization` and `decentralize_model`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecentralizeConfig {
    /// Optional VRAM budget in MiB for Tier 0 (`VramSpine`).
    /// When set, dense MLPs or excess hot experts spill to Tier 1 / Tier 2 to fit.
    pub vram_budget_mb: Option<u64>,
    /// Optional Host RAM budget in MiB for Tier 1 (`RamOffload`).
    /// When set, excess warm experts/MLPs spill to Tier 2 (`NvmeLobe`).
    pub ram_budget_mb: Option<u64>,
    /// Number of hottest MoE experts per layer to keep in Tier 0 VRAM.
    /// `None` uses an automatic heuristic (25% of experts, capped by VRAM budget).
    pub hot_experts_per_layer: Option<usize>,
    /// Number of warm MoE experts per layer to place in Tier 1 Host RAM.
    /// `None` uses an automatic heuristic (25% of experts, capped by RAM budget).
    pub warm_experts_per_layer: Option<usize>,
    /// Offload static lookup tables (`embed_tokens`, PLE/n-gram/engram tables) to Tier 1 RAM.
    pub offload_lookup_tables: bool,
    /// Force offloading dense MLP layers (from deepest layer upward) even without a tight VRAM budget.
    pub offload_dense_mlp_ratio: f64,
    /// Optional Randomized SVD rank for splitting dense 2D MLP weights into a tiny Tier-0 VRAM
    /// low-rank core (`svd_a`, `svd_b`) plus an offloaded Tier-1/2 factual residual (`svd_residual`).
    pub svd_rank: Option<usize>,
    /// Bit-width for offloaded SVD residuals: `4` (`Q4_GROUP64`), `8` (`Q8_ROW`), or `16` (native FP).
    pub svd_residual_bits: u8,
    /// Optional per-layer REAP saliency scores (`layer_idx -> [score_per_expert]`).
    /// Higher score = hotter expert (placed in VRAM first, then RAM, then NVMe).
    pub expert_saliency: HashMap<usize, Vec<f64>>,
}

impl Default for DecentralizeConfig {
    fn default() -> Self {
        Self {
            vram_budget_mb: None,
            ram_budget_mb: None,
            hot_experts_per_layer: None,
            warm_experts_per_layer: None,
            offload_lookup_tables: true,
            offload_dense_mlp_ratio: 0.0,
            svd_rank: None,
            svd_residual_bits: 4,
            expert_saliency: HashMap::new(),
        }
    }
}

impl DecentralizeConfig {
    pub fn check(&self) -> Result<()> {
        if let Some(rank) = self.svd_rank {
            if rank == 0 {
                bail!("svd_rank must be > 0");
            }
        }
        if !matches!(self.svd_residual_bits, 4 | 8 | 16) {
            bail!("svd_residual_bits must be 4 (Q4_GROUP64), 8 (Q8_ROW) or 16 (F32)");
        }
        if !self.offload_dense_mlp_ratio.is_finite() || !(0.0..=1.0).contains(&self.offload_dense_mlp_ratio) {
            bail!("offload_dense_mlp_ratio must be a finite number in [0, 1]");
        }
        for (layer, scores) in &self.expert_saliency {
            if scores.iter().any(|s| !s.is_finite()) {
                bail!("expert_saliency layer {layer} contains a non-finite score");
            }
        }
        Ok(())
    }
}

/// Summary of one tensor discovered in the source checkpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorInfo {
    pub name: String,
    pub shard_file: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub byte_len: u64,
    pub layer_index: Option<usize>,
    pub expert_id: Option<usize>,
    pub role: TensorRole,
}

/// Assignment of one tensor (or sliced expert subset) to a memory tier.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TierAssignment {
    pub tensor_name: String,
    pub role: TensorRole,
    pub layer_index: Option<usize>,
    pub tier: MemoryTier,
    /// For `MoeExpertStacked` tensors split along axis 0, the specific expert indices
    /// placed into this tier. `None` means the whole tensor goes to this tier.
    pub expert_indices: Option<Vec<usize>>,
    pub byte_len: u64,
}

/// Aggregate byte and ratio breakdown of a decentralization plan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TierBreakdown {
    pub total_bytes: u64,
    pub vram_spine_bytes: u64,
    pub ram_offload_bytes: u64,
    pub nvme_lobe_bytes: u64,
    pub vram_fraction: f64,
    pub ram_fraction: f64,
    pub nvme_fraction: f64,
    pub tensor_count: usize,
    pub moe_layers: usize,
    pub total_experts_per_layer: Option<usize>,
    pub hot_experts_per_layer: Option<usize>,
    pub warm_experts_per_layer: Option<usize>,
    pub cold_experts_per_layer: Option<usize>,
}

/// Complete decentralization plan (can be inspected in `--dry-run` before writing).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecentralizePlan {
    pub source_model: String,
    pub breakdown: TierBreakdown,
    pub assignments: Vec<TierAssignment>,
}

/// Byte extent entry written into `ram_index.json` and `nvme_lobes/<lobe>/offsets.json`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct OffloadBlockEntry {
    pub name: String,
    pub role: TensorRole,
    pub layer_index: Option<usize>,
    pub expert_id: Option<usize>,
    pub dtype: String,
    pub shape: Vec<usize>,
    /// 4 KiB-aligned byte offset into the backing `.bin` shard.
    pub offset_bytes: u64,
    /// Exact payload length in bytes (unpadded).
    pub len_bytes: u64,
    /// Padded length in bytes (multiple of 4096).
    pub aligned_len_bytes: u64,
    /// BLAKE3-256 hex digest (`blake3:...`) of the exact payload bytes.
    pub blake3: String,
}

/// Index file written to `ram_offload/ram_index.json` and `nvme_lobes/<name>.lobe/offsets.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OffloadShardIndex {
    pub schema: String,
    pub tier: MemoryTier,
    pub backing_file: String,
    pub page_bytes: u64,
    pub total_payload_bytes: u64,
    pub total_file_bytes: u64,
    pub backing_blake3: String,
    pub entries: Vec<OffloadBlockEntry>,
}

/// Metadata written to `nvme_lobes/<name>.lobe/lobe.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OffloadLobeMetadata {
    pub format: String,
    pub kind: String,
    pub name: String,
    pub layer_index: Option<usize>,
    pub backing_file: String,
    pub offsets_file: String,
    pub block_count: usize,
    pub payload_bytes: u64,
    pub aligned_bytes: u64,
    pub backing_blake3: String,
}

/// Master manifest written to `<out>/decentralize.toml`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecentralizedManifest {
    pub schema: String,
    pub source_model: String,
    pub total_bytes: u64,
    pub vram_spine_bytes: u64,
    pub ram_offload_bytes: u64,
    pub nvme_lobe_bytes: u64,
    pub vram_spine_file: String,
    pub vram_spine_blake3: String,
    pub ram_index_file: Option<String>,
    pub ram_backing_file: Option<String>,
    pub ram_backing_blake3: Option<String>,
    pub nvme_lobes: Vec<LobeRef>,
}

/// Reference to one Tier-2 `.lobe` cartridge in `decentralize.toml`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LobeRef {
    pub name: String,
    pub layer_index: Option<usize>,
    pub lobe_dir: String,
    pub offsets_file: String,
    pub backing_file: String,
    pub backing_blake3: String,
    pub payload_bytes: u64,
    pub block_count: usize,
}

struct MappedShard {
    file_name: String,
    mmap: Mmap,
}

fn open_shards(model_dir: &Path) -> Result<Vec<MappedShard>> {
    let mut files: Vec<String> = fs::read_dir(model_dir)
        .with_context(|| format!("failed to read model directory {}", model_dir.display()))?
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".safetensors"))
        .collect();
    files.sort();
    if files.is_empty() {
        bail!("no .safetensors files found in {}", model_dir.display());
    }
    let mut out = Vec::with_capacity(files.len());
    for file_name in files {
        let p = model_dir.join(&file_name);
        let f = File::open(&p).with_context(|| format!("open {}", p.display()))?;
        let mmap = unsafe { Mmap::map(&f) }.with_context(|| format!("mmap {}", p.display()))?;
        out.push(MappedShard { file_name, mmap });
    }
    Ok(out)
}

/// Extract layer index from common HuggingFace/MLX tensor names (e.g. `model.layers.12.*`).
pub fn parse_layer_index(name: &str) -> Option<usize> {
    let re = Regex::new(r"(?:^|\.)(?:layers|blocks|h)\.(\d+)\.").unwrap();
    re.captures(name).and_then(|c| c[1].parse().ok())
}

/// Extract individual expert index from unfused MoE tensor names (e.g. `experts.7.up_proj.weight`).
pub fn parse_expert_index(name: &str) -> Option<usize> {
    let re = Regex::new(r"(?:^|\.)experts\.(\d+)\.").unwrap();
    re.captures(name).and_then(|c| c[1].parse().ok())
}

/// Classify a tensor name and shape into its architectural [`TensorRole`].
pub fn classify_tensor(name: &str, shape: &[usize]) -> TensorRole {
    let lower = name.to_ascii_lowercase();

    // 1. Static factual lookup tables (Qwen4 PLE / n-gram / engram + vocab embeddings)
    if lower.contains("ngram")
        || lower.contains("per_layer_embed")
        || lower.contains("ple_")
        || lower.contains(".ple.")
        || lower.contains("engram")
        || lower.contains("factual_table")
        || lower.contains("embed_tokens")
        || lower.contains("word_embeddings")
        || lower.ends_with(".wte.weight")
        || lower == "wte.weight"
    {
        return TensorRole::StaticLookupTable;
    }

    // 2. Output head (always needed on every decode step)
    if lower.contains("lm_head") || lower.contains("output_head") {
        return TensorRole::OutputHead;
    }

    // 3. Shared experts, routers, and norms stay hot in Tier 0
    if lower.contains("shared_expert")
        || lower.contains("layernorm")
        || lower.contains("rms_norm")
        || lower.ends_with(".norm.weight")
        || lower.ends_with(".norm.bias")
        || lower.contains("router")
        || lower.ends_with(".mlp.gate.weight")
        || lower.ends_with(".mlp.gate.bias")
        || lower.ends_with(".block_sparse_moe.gate.weight")
        || lower.ends_with(".moe.gate.weight")
    {
        return TensorRole::NormOrRouter;
    }

    // 4. Active attention & linear-attention (GDN / QSA / DeltaNet / Mamba)
    if lower.contains("self_attn")
        || lower.contains("linear_attn")
        || lower.contains("deltanet")
        || lower.contains(".gdn.")
        || lower.contains(".qsa.")
        || lower.contains(".attn.")
        || lower.contains("q_proj")
        || lower.contains("k_proj")
        || lower.contains("v_proj")
        || lower.contains("o_proj")
        || lower.contains("q_norm")
        || lower.contains("k_norm")
        || lower.contains("qkv_proj")
    {
        return TensorRole::AttentionOrRecurrent;
    }

    // 5. Stacked 3D MoE experts (`switch_mlp.{gate,up,down}_proj.{weight,scales,biases}`)
    if lower.contains("switch_mlp.") && shape.len() >= 3 {
        return TensorRole::MoeExpertStacked;
    }

    // 6. Unfused indexed MoE experts (`experts.<id>.*`)
    if parse_expert_index(name).is_some() {
        return TensorRole::MoeExpertIndexed;
    }

    // 7. Dense MLPs (`mlp.{gate,up,down}_proj`, `feed_forward`, `w1/w2/w3`)
    if lower.contains(".mlp.")
        || lower.contains("feed_forward")
        || lower.contains("gate_proj")
        || lower.contains("up_proj")
        || lower.contains("down_proj")
        || lower.contains("fc1")
        || lower.contains("fc2")
    {
        return TensorRole::DenseMlp;
    }

    TensorRole::Other
}

fn dtype_name(dt: Dtype) -> String {
    format!("{dt:?}")
}

fn blake3_prefixed(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let digest = blake3::hash(bytes);
    let mut s = String::with_capacity(7 + 64);
    s.push_str("blake3:");
    for b in digest {
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

/// Inspect a safetensors directory and return metadata for every tensor.
pub fn inspect_checkpoint(model_dir: &Path) -> Result<Vec<TensorInfo>> {
    let shards = open_shards(model_dir)?;
    let mut infos = Vec::new();
    for shard in &shards {
        let st = SafeTensors::deserialize(&shard.mmap)
            .with_context(|| format!("invalid safetensors header in {}", shard.file_name))?;
        for (name, view) in st.tensors() {
            let shape = view.shape().to_vec();
            let role = classify_tensor(&name, &shape);
            infos.push(TensorInfo {
                layer_index: parse_layer_index(&name),
                expert_id: parse_expert_index(&name),
                name,
                shard_file: shard.file_name.clone(),
                dtype: dtype_name(view.dtype()),
                shape,
                byte_len: view.data().len() as u64,
                role,
            });
        }
    }
    infos.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(infos)
}

/// Rank expert indices `0..n_experts` from hottest to coldest using optional REAP saliency.
fn rank_experts(layer_idx: Option<usize>, n_experts: usize, cfg: &DecentralizeConfig) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..n_experts).collect();
    if let Some(layer) = layer_idx {
        if let Some(scores) = cfg.expert_saliency.get(&layer) {
            if scores.len() == n_experts {
                idx.sort_by(|&a, &b| {
                    scores[b]
                        .partial_cmp(&scores[a])
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(a.cmp(&b))
                });
            }
        }
    }
    idx
}

/// Compute a 3-tier VRAM / RAM / NVMe decentralization plan for a checkpoint.
pub fn plan_decentralization(
    model_dir: &Path,
    cfg: &DecentralizeConfig,
) -> Result<DecentralizePlan> {
    cfg.check()?;
    let infos = inspect_checkpoint(model_dir)?;
    let total_bytes: u64 = infos.iter().map(|t| t.byte_len).sum();

    // Detect MoE expert count across stacked or indexed MoE tensors.
    let mut moe_layers_set = std::collections::BTreeSet::new();
    let mut detected_experts: Option<usize> = None;
    for t in &infos {
        match t.role {
            TensorRole::MoeExpertStacked => {
                if let Some(l) = t.layer_index {
                    moe_layers_set.insert(l);
                }
                if let Some(&n) = t.shape.first() {
                    detected_experts = Some(detected_experts.map_or(n, |cur| cur.max(n)));
                }
            }
            TensorRole::MoeExpertIndexed => {
                if let Some(l) = t.layer_index {
                    moe_layers_set.insert(l);
                }
                if let Some(eid) = t.expert_id {
                    let n = eid + 1;
                    detected_experts = Some(detected_experts.map_or(n, |cur| cur.max(n)));
                }
            }
            _ => {}
        }
    }

    // Calculate fixed Tier-0 VRAM spine baseline (attention, norms, routers, lm_head, other).
    let mut fixed_vram_bytes: u64 = 0;
    let mut lookup_bytes: u64 = 0;
    let mut moe_total_bytes: u64 = 0;
    for t in &infos {
        match t.role {
            TensorRole::AttentionOrRecurrent
            | TensorRole::NormOrRouter
            | TensorRole::OutputHead
            | TensorRole::Other => fixed_vram_bytes += t.byte_len,
            TensorRole::StaticLookupTable => {
                if cfg.offload_lookup_tables {
                    lookup_bytes += t.byte_len;
                } else {
                    fixed_vram_bytes += t.byte_len;
                }
            }
            TensorRole::MoeExpertStacked | TensorRole::MoeExpertIndexed => {
                moe_total_bytes += t.byte_len;
            }
            TensorRole::DenseMlp => {}
        }
    }

    // Determine hot / warm / cold expert counts per layer if this is an MoE model.
    let (hot_k, warm_k, cold_k) = if let Some(n_exp) = detected_experts {
        let bytes_per_expert_all_layers = if n_exp > 0 {
            moe_total_bytes / n_exp as u64
        } else {
            0
        };

        let mut hot = cfg.hot_experts_per_layer.unwrap_or_else(|| {
            if let Some(vram_mb) = cfg.vram_budget_mb {
                let budget_bytes = vram_mb * 1024 * 1024;
                let avail = budget_bytes.saturating_sub(fixed_vram_bytes);
                if bytes_per_expert_all_layers == 0 {
                    0
                } else {
                    ((avail / bytes_per_expert_all_layers) as usize).min(n_exp)
                }
            } else {
                // Default Qwen4-style split: 25% hot in VRAM, 25% warm in RAM, 50% cold on NVMe
                (n_exp / 4).max(1).min(n_exp)
            }
        });
        hot = hot.min(n_exp);

        let rem_after_hot = n_exp - hot;
        let mut warm = cfg.warm_experts_per_layer.unwrap_or_else(|| {
            if let Some(ram_mb) = cfg.ram_budget_mb {
                let budget_bytes = ram_mb * 1024 * 1024;
                let avail = budget_bytes.saturating_sub(lookup_bytes);
                if bytes_per_expert_all_layers == 0 {
                    0
                } else {
                    ((avail / bytes_per_expert_all_layers) as usize).min(rem_after_hot)
                }
            } else {
                (n_exp / 4).min(rem_after_hot)
            }
        });
        warm = warm.min(rem_after_hot);
        let cold = n_exp - hot - warm;
        (Some(hot), Some(warm), Some(cold))
    } else {
        (None, None, None)
    };

    // Determine dense MLP tiering by layer (deeper layers offload first when VRAM is constrained
    // or when `offload_dense_mlp_ratio > 0`).
    let mut dense_mlp_layers: Vec<usize> = infos
        .iter()
        .filter(|t| t.role == TensorRole::DenseMlp)
        .filter_map(|t| t.layer_index)
        .collect();
    dense_mlp_layers.sort_unstable();
    dense_mlp_layers.dedup();

    let mut dense_mlp_bytes_by_layer: BTreeMap<usize, u64> = BTreeMap::new();
    for t in &infos {
        if t.role == TensorRole::DenseMlp {
            if let Some(l) = t.layer_index {
                *dense_mlp_bytes_by_layer.entry(l).or_default() += t.byte_len;
            }
        }
    }

    let mut dense_layer_tier: HashMap<usize, MemoryTier> = HashMap::new();
    for &l in &dense_mlp_layers {
        dense_layer_tier.insert(l, MemoryTier::VramSpine);
    }

    let vram_budget_bytes = cfg.vram_budget_mb.map(|mb| mb * 1024 * 1024);
    let ram_budget_bytes = cfg.ram_budget_mb.map(|mb| mb * 1024 * 1024);
    let mut running_vram = fixed_vram_bytes
        + dense_mlp_bytes_by_layer.values().sum::<u64>()
        + if let (Some(n), Some(h)) = (detected_experts, hot_k) {
            if n > 0 {
                (moe_total_bytes / n as u64) * h as u64
            } else {
                0
            }
        } else {
            0
        };
    let mut running_ram = lookup_bytes
        + if let (Some(n), Some(w)) = (detected_experts, warm_k) {
            if n > 0 {
                (moe_total_bytes / n as u64) * w as u64
            } else {
                0
            }
        } else {
            0
        };

    let forced_offload_count = if cfg.offload_dense_mlp_ratio > 0.0 && !dense_mlp_layers.is_empty()
    {
        ((dense_mlp_layers.len() as f64) * cfg.offload_dense_mlp_ratio.clamp(0.0, 1.0)).round()
            as usize
    } else {
        0
    };

    // Walk dense MLP layers from deepest (highest index) to shallowest.
    for (idx_from_top, &layer) in dense_mlp_layers.iter().rev().enumerate() {
        let layer_bytes = dense_mlp_bytes_by_layer[&layer];
        let over_vram = vram_budget_bytes.is_some_and(|b| running_vram > b);
        let force_this = idx_from_top < forced_offload_count;
        if over_vram || force_this {
            running_vram = running_vram.saturating_sub(layer_bytes);
            let fits_ram = ram_budget_bytes.map_or(true, |b| running_ram + layer_bytes <= b);
            if fits_ram {
                dense_layer_tier.insert(layer, MemoryTier::RamOffload);
                running_ram += layer_bytes;
            } else {
                dense_layer_tier.insert(layer, MemoryTier::NvmeLobe);
            }
        }
    }

    // Build concrete assignments.
    let mut assignments = Vec::new();
    let mut vram_spine_bytes: u64 = 0;
    let mut ram_offload_bytes: u64 = 0;
    let mut nvme_lobe_bytes: u64 = 0;

    let mut add_bytes = |tier: MemoryTier, n: u64| match tier {
        MemoryTier::VramSpine => vram_spine_bytes += n,
        MemoryTier::RamOffload => ram_offload_bytes += n,
        MemoryTier::NvmeLobe => nvme_lobe_bytes += n,
    };

    for t in &infos {
        match t.role {
            TensorRole::AttentionOrRecurrent
            | TensorRole::NormOrRouter
            | TensorRole::OutputHead
            | TensorRole::Other => {
                add_bytes(MemoryTier::VramSpine, t.byte_len);
                assignments.push(TierAssignment {
                    tensor_name: t.name.clone(),
                    role: t.role,
                    layer_index: t.layer_index,
                    tier: MemoryTier::VramSpine,
                    expert_indices: None,
                    byte_len: t.byte_len,
                });
            }
            TensorRole::StaticLookupTable => {
                let tier = if cfg.offload_lookup_tables {
                    MemoryTier::RamOffload
                } else {
                    MemoryTier::VramSpine
                };
                add_bytes(tier, t.byte_len);
                assignments.push(TierAssignment {
                    tensor_name: t.name.clone(),
                    role: t.role,
                    layer_index: t.layer_index,
                    tier,
                    expert_indices: None,
                    byte_len: t.byte_len,
                });
            }
            TensorRole::DenseMlp => {
                let tier = t
                    .layer_index
                    .and_then(|l| dense_layer_tier.get(&l).copied())
                    .unwrap_or(MemoryTier::VramSpine);
                add_bytes(tier, t.byte_len);
                assignments.push(TierAssignment {
                    tensor_name: t.name.clone(),
                    role: t.role,
                    layer_index: t.layer_index,
                    tier,
                    expert_indices: None,
                    byte_len: t.byte_len,
                });
            }
            TensorRole::MoeExpertStacked => {
                let n_exp = t.shape[0];
                let row_bytes = if n_exp > 0 {
                    t.byte_len / n_exp as u64
                } else {
                    0
                };
                let ranked = rank_experts(t.layer_index, n_exp, cfg);
                let h = hot_k.unwrap_or(n_exp).min(n_exp);
                let w = warm_k.unwrap_or(0).min(n_exp - h);

                let mut hot_idx = ranked[..h].to_vec();
                hot_idx.sort_unstable();
                let mut warm_idx = ranked[h..h + w].to_vec();
                warm_idx.sort_unstable();
                let mut cold_idx = ranked[h + w..].to_vec();
                cold_idx.sort_unstable();

                for (tier, idxs) in [
                    (MemoryTier::VramSpine, hot_idx),
                    (MemoryTier::RamOffload, warm_idx),
                    (MemoryTier::NvmeLobe, cold_idx),
                ] {
                    if !idxs.is_empty() {
                        let bytes = row_bytes * idxs.len() as u64;
                        add_bytes(tier, bytes);
                        assignments.push(TierAssignment {
                            tensor_name: t.name.clone(),
                            role: t.role,
                            layer_index: t.layer_index,
                            tier,
                            expert_indices: Some(idxs),
                            byte_len: bytes,
                        });
                    }
                }
            }
            TensorRole::MoeExpertIndexed => {
                let n_exp = detected_experts.unwrap_or(1);
                let ranked = rank_experts(t.layer_index, n_exp, cfg);
                let h = hot_k.unwrap_or(n_exp).min(n_exp);
                let w = warm_k.unwrap_or(0).min(n_exp - h);
                let eid = t.expert_id.unwrap_or(0);
                let rank_pos = ranked.iter().position(|&x| x == eid).unwrap_or(n_exp);
                let tier = if rank_pos < h {
                    MemoryTier::VramSpine
                } else if rank_pos < h + w {
                    MemoryTier::RamOffload
                } else {
                    MemoryTier::NvmeLobe
                };
                add_bytes(tier, t.byte_len);
                assignments.push(TierAssignment {
                    tensor_name: t.name.clone(),
                    role: t.role,
                    layer_index: t.layer_index,
                    tier,
                    expert_indices: Some(vec![eid]),
                    byte_len: t.byte_len,
                });
            }
        }
    }

    let denom = total_bytes.max(1) as f64;
    let breakdown = TierBreakdown {
        total_bytes,
        vram_spine_bytes,
        ram_offload_bytes,
        nvme_lobe_bytes,
        vram_fraction: vram_spine_bytes as f64 / denom,
        ram_fraction: ram_offload_bytes as f64 / denom,
        nvme_fraction: nvme_lobe_bytes as f64 / denom,
        tensor_count: infos.len(),
        moe_layers: moe_layers_set.len(),
        total_experts_per_layer: detected_experts,
        hot_experts_per_layer: hot_k,
        warm_experts_per_layer: warm_k,
        cold_experts_per_layer: cold_k,
    };

    Ok(DecentralizePlan {
        source_model: model_dir.display().to_string(),
        breakdown,
        assignments,
    })
}

/// Write a 4 KiB-aligned binary block into `file` and return its [`OffloadBlockEntry`].
fn append_aligned_block(
    file: &mut File,
    cursor: &mut u64,
    name: String,
    role: TensorRole,
    layer_index: Option<usize>,
    expert_id: Option<usize>,
    dtype: String,
    shape: Vec<usize>,
    payload: &[u8],
) -> Result<OffloadBlockEntry> {
    debug_assert_eq!(*cursor % PAGE_BYTES, 0);
    let offset_bytes = *cursor;
    let len_bytes = payload.len() as u64;
    let aligned_len_bytes = align_up_4k(len_bytes).max(PAGE_BYTES);
    let pad = (aligned_len_bytes - len_bytes) as usize;

    file.write_all(payload)?;
    if pad > 0 {
        let zeros = vec![0u8; pad];
        file.write_all(&zeros)?;
    }
    *cursor += aligned_len_bytes;

    Ok(OffloadBlockEntry {
        name,
        role,
        layer_index,
        expert_id,
        dtype,
        shape,
        offset_bytes,
        len_bytes,
        aligned_len_bytes,
        blake3: blake3_prefixed(payload),
    })
}

/// Slice specific expert indices along axis 0 from a stacked 3D+ tensor view.
fn slice_axis0(data: &[u8], shape: &[usize], indices: &[usize]) -> Result<(Vec<usize>, Vec<u8>)> {
    if shape.is_empty() || shape[0] == 0 {
        bail!("cannot slice axis 0 of empty shape {:?}", shape);
    }
    let n0 = shape[0];
    let slice_bytes = data.len() / n0;
    if slice_bytes * n0 != data.len() {
        bail!("tensor byte length {} not divisible by axis 0 ({n0})", data.len());
    }
    let mut out = Vec::with_capacity(slice_bytes * indices.len());
    for &i in indices {
        if i >= n0 {
            bail!("expert index {i} out of bounds for axis 0 ({n0})");
        }
        let start = i * slice_bytes;
        out.extend_from_slice(&data[start..start + slice_bytes]);
    }
    let mut new_shape = shape.to_vec();
    new_shape[0] = indices.len();
    Ok((new_shape, out))
}

/// Execute the decentralization plan: extract and write Tier-0 VRAM spine,
/// Tier-1 4 KiB-aligned Host RAM offload shard, Tier-2 4 KiB-aligned NVMe `.lobe`
/// cartridges, and the BLAKE3-verified `decentralize.toml` manifest.
pub fn decentralize_model(
    model_dir: &Path,
    out_dir: &Path,
    cfg: &DecentralizeConfig,
) -> Result<(DecentralizePlan, DecentralizedManifest)> {
    cfg.check()?;
    let mut plan = plan_decentralization(model_dir, cfg)?;
    let shards = open_shards(model_dir)?;

    // Deserialize all shard headers zero-copy.
    let mut parsed_shards: Vec<SafeTensors<'_>> = Vec::with_capacity(shards.len());
    let mut tensor_to_shard: HashMap<String, usize> = HashMap::new();
    for (idx, shard) in shards.iter().enumerate() {
        let st = SafeTensors::deserialize(&shard.mmap)
            .with_context(|| format!("deserialize {}", shard.file_name))?;
        for name in st.names() {
            tensor_to_shard.insert(name.clone(), idx);
        }
        parsed_shards.push(st);
    }

    let vram_dir = out_dir.join("vram_spine");
    let ram_dir = out_dir.join("ram_offload");
    let nvme_dir = out_dir.join("nvme_lobes");
    fs::create_dir_all(&vram_dir)?;
    fs::create_dir_all(&ram_dir)?;
    fs::create_dir_all(&nvme_dir)?;

    // Copy config.json (and tokenizer metadata if present) into vram_spine/.
    for extra in ["config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json"]
    {
        let src = model_dir.join(extra);
        if src.exists() {
            let dst = vram_dir.join(extra);
            fs::copy(&src, &dst)?;
        }
    }

    // 1. Collect Tier-0 VRAM Spine tensors (either zero-copy borrowed or sliced owned buffers).
    let mut vram_owned: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut vram_borrowed: Vec<(String, Dtype, Vec<usize>, &[u8])> = Vec::new();
    let mut vram_payload_bytes: u64 = 0;

    // 2. Prepare Tier-1 Host RAM 4 KiB-aligned backing file.
    let ram_bin_path = ram_dir.join("ram_tables.bin");
    let mut ram_file = File::create(&ram_bin_path)?;
    let mut ram_cursor: u64 = 0;
    let mut ram_entries: Vec<OffloadBlockEntry> = Vec::new();

    // 3. Group Tier-2 NVMe assignments by layer (so each layer becomes a clean `.lobe` cartridge).
    // SVD residuals assigned to NVMe are owned buffers instead of slices of a source tensor.
    enum PendingNvme {
        Assign(TierAssignment),
        Owned {
            name: String,
            dtype: String,
            shape: Vec<usize>,
            data: Vec<u8>,
            role: TensorRole,
            layer_index: Option<usize>,
            expert_id: Option<usize>,
        },
    }
    let mut nvme_by_group: BTreeMap<String, (Option<usize>, Vec<PendingNvme>)> =
        BTreeMap::new();

    for assign in &plan.assignments {
        let shard_idx = *tensor_to_shard
            .get(&assign.tensor_name)
            .ok_or_else(|| anyhow!("missing tensor {} in shards", assign.tensor_name))?;
        let view = parsed_shards[shard_idx].tensor(&assign.tensor_name)?;
        let dtype = view.dtype();
        let shape = view.shape().to_vec();
        let data = view.data();

        if assign.role == TensorRole::DenseMlp
            && cfg.svd_rank.is_some()
            && shape.len() == 2
            && matches!(dtype, Dtype::F32 | Dtype::F16 | Dtype::BF16)
        {
            // Randomized SVD split: low-rank structural core (A, B) stays in Tier-0 VRAM,
            // residual R = W - A*B goes to the tier the dense MLP was assigned to.
            let rank = cfg.svd_rank.unwrap();
            let w_f32 = crate::svd_split::decode_to_f32(data, dtype)?;
            let split = crate::svd_split::svd_split_matrix(
                &w_f32,
                shape[0],
                shape[1],
                rank,
                4,
                1,
                assign.layer_index.unwrap_or(0) as u64 + 77,
            )?;
            let stem = assign
                .tensor_name
                .strip_suffix(".weight")
                .unwrap_or(&assign.tensor_name);
            let a_bytes = crate::svd_split::encode_from_f32(&split.factor_a, dtype)?;
            let b_bytes = crate::svd_split::encode_from_f32(&split.factor_b, dtype)?;
            vram_payload_bytes += (a_bytes.len() + b_bytes.len()) as u64;
            vram_owned.push((
                format!("{stem}.svd_a"),
                dtype,
                vec![split.rows, split.rank],
                a_bytes,
            ));
            vram_owned.push((
                format!("{stem}.svd_b"),
                dtype,
                vec![split.rank, split.cols],
                b_bytes,
            ));

            let (res_name, res_dtype, res_bytes) = match cfg.svd_residual_bits {
                4 => {
                    let q4 = crate::svd_split::Q4Residual::quantize(&split.residual, split.rows, split.cols);
                    (format!("{stem}.svd_residual_q4"), "Q4_GROUP64".to_string(), q4.to_bytes())
                }
                8 => {
                    let q8 = crate::svd_split::Q8Residual::quantize(&split.residual, split.rows, split.cols);
                    (format!("{stem}.svd_residual_q8"), "Q8_ROW".to_string(), q8.to_bytes())
                }
                16 => (
                    format!("{stem}.svd_residual"),
                    "F32".to_string(),
                    crate::svd_split::encode_from_f32(&split.residual, Dtype::F32)?,
                ),
                other => bail!("unsupported svd_residual_bits {other}"),
            };
            match assign.tier {
                MemoryTier::NvmeLobe => {
                    let group_name = assign.layer_index.map(|l| format!("layer_{l:03}")).unwrap_or_else(|| "global".to_string());
                    nvme_by_group
                        .entry(group_name)
                        .or_insert_with(|| (assign.layer_index, Vec::new()))
                        .1
                        .push(PendingNvme::Owned {
                            name: res_name,
                            dtype: res_dtype,
                            shape: vec![split.rows, split.cols],
                            data: res_bytes,
                            role: assign.role,
                            layer_index: assign.layer_index,
                            expert_id: None,
                        });
                }
                _ => {
                    let entry = append_aligned_block(
                        &mut ram_file,
                        &mut ram_cursor,
                        res_name,
                        assign.role,
                        assign.layer_index,
                        None,
                        res_dtype,
                        vec![split.rows, split.cols],
                        &res_bytes,
                    )?;
                    ram_entries.push(entry);
                }
            }
            continue;
        }

        match assign.tier {
            MemoryTier::VramSpine => {
                if assign.role == TensorRole::MoeExpertStacked {
                    let idxs = assign.expert_indices.as_deref().unwrap_or(&[]);
                    let (new_shape, buf) = slice_axis0(data, &shape, idxs)?;
                    vram_payload_bytes += buf.len() as u64;
                    vram_owned.push((assign.tensor_name.clone(), dtype, new_shape, buf));
                } else {
                    vram_payload_bytes += data.len() as u64;
                    vram_borrowed.push((assign.tensor_name.clone(), dtype, shape, data));
                }
            }
            MemoryTier::RamOffload => {
                if assign.role == TensorRole::MoeExpertStacked {
                    // Store each warm expert as its own 4 KiB-aligned block so StrataPager / RAM
                    // prefetch can fetch a single expert without touching siblings!
                    let idxs = assign.expert_indices.as_deref().unwrap_or(&[]);
                    let n0 = shape[0];
                    let slice_bytes = data.len() / n0;
                    let mut single_shape = shape.clone();
                    single_shape[0] = 1;
                    for &eid in idxs {
                        let start = eid * slice_bytes;
                        let slice = &data[start..start + slice_bytes];
                        let block_name = format!("{}#expert_{eid}", assign.tensor_name);
                        let entry = append_aligned_block(
                            &mut ram_file,
                            &mut ram_cursor,
                            block_name,
                            assign.role,
                            assign.layer_index,
                            Some(eid),
                            dtype_name(dtype),
                            single_shape.clone(),
                            slice,
                        )?;
                        ram_entries.push(entry);
                    }
                } else {
                    let eid = parse_expert_index(&assign.tensor_name);
                    let entry = append_aligned_block(
                        &mut ram_file,
                        &mut ram_cursor,
                        assign.tensor_name.clone(),
                        assign.role,
                        assign.layer_index,
                        eid,
                        dtype_name(dtype),
                        shape,
                        data,
                    )?;
                    ram_entries.push(entry);
                }
            }
            MemoryTier::NvmeLobe => {
                let group_name = match assign.layer_index {
                    Some(l) => format!("layer_{l:03}"),
                    None => "global".to_string(),
                };
                nvme_by_group
                    .entry(group_name)
                    .or_insert_with(|| (assign.layer_index, Vec::new()))
                    .1
                    .push(PendingNvme::Assign(assign.clone()));
            }
        }
    }

    // Write Tier-0 `vram_spine/spine.safetensors`.
    let vram_spine_path = vram_dir.join("spine.safetensors");
    {
        let mut views: Vec<(String, TensorView<'_>)> =
            Vec::with_capacity(vram_borrowed.len() + vram_owned.len());
        for (name, dt, shape, slice) in &vram_borrowed {
            views.push((name.clone(), TensorView::new(*dt, shape.clone(), slice)?));
        }
        for (name, dt, shape, buf) in &vram_owned {
            views.push((name.clone(), TensorView::new(*dt, shape.clone(), buf)?));
        }
        let meta = HashMap::from([(
            "soma_tier".to_string(),
            "vram_spine".to_string(),
        )]);
        safetensors::serialize_to_file(views, &Some(meta), &vram_spine_path)?;
    }
    let vram_spine_blake3 = hash_file_blake3(&vram_spine_path)?;

    // Finalize Tier-1 `ram_offload/`.
    ram_file.flush()?;
    drop(ram_file);

    let ram_payload_bytes: u64 = ram_entries.iter().map(|e| e.len_bytes).sum();
    let (ram_index_file, ram_backing_file, ram_backing_blake3) = if ram_entries.is_empty() {
        let _ = fs::remove_file(&ram_bin_path);
        (None, None, None)
    } else {
        let backing_hash = hash_file_blake3(&ram_bin_path)?;
        let total_payload = ram_payload_bytes;
        let ram_idx = OffloadShardIndex {
            schema: DECENTRALIZED_SCHEMA.to_string(),
            tier: MemoryTier::RamOffload,
            backing_file: "ram_tables.bin".to_string(),
            page_bytes: PAGE_BYTES,
            total_payload_bytes: total_payload,
            total_file_bytes: ram_cursor,
            backing_blake3: backing_hash.clone(),
            entries: ram_entries,
        };
        let idx_path = ram_dir.join("ram_index.json");
        fs::write(&idx_path, serde_json::to_vec_pretty(&ram_idx)?)?;
        (
            Some("ram_offload/ram_index.json".to_string()),
            Some("ram_offload/ram_tables.bin".to_string()),
            Some(backing_hash),
        )
    };

    // Finalize Tier-2 `nvme_lobes/<group>.lobe/`.
    let mut nvme_lobes = Vec::new();
    for (group_name, (layer_index, group_assigns)) in nvme_by_group {
        let lobe_dir_name = format!("{group_name}.lobe");
        let lobe_dir = nvme_dir.join(&lobe_dir_name);
        fs::create_dir_all(&lobe_dir)?;

        let blocks_path = lobe_dir.join("blocks.bin");
        let mut blocks_file = File::create(&blocks_path)?;
        let mut cursor: u64 = 0;
        let mut entries: Vec<OffloadBlockEntry> = Vec::new();

        for pending in group_assigns {
            match pending {
                PendingNvme::Assign(assign) => {
                    let shard_idx = tensor_to_shard[&assign.tensor_name];
                    let view = parsed_shards[shard_idx].tensor(&assign.tensor_name)?;
                    let dtype = view.dtype();
                    let shape = view.shape().to_vec();
                    let data = view.data();

                    if assign.role == TensorRole::MoeExpertStacked {
                        let idxs = assign.expert_indices.as_deref().unwrap_or(&[]);
                        let n0 = shape[0];
                        let slice_bytes = data.len() / n0;
                        let mut single_shape = shape.clone();
                        single_shape[0] = 1;
                        for &eid in idxs {
                            let start = eid * slice_bytes;
                            let slice = &data[start..start + slice_bytes];
                            let block_name = format!("{}#expert_{eid}", assign.tensor_name);
                            let entry = append_aligned_block(
                                &mut blocks_file,
                                &mut cursor,
                                block_name,
                                assign.role,
                                assign.layer_index,
                                Some(eid),
                                dtype_name(dtype),
                                single_shape.clone(),
                                slice,
                            )?;
                            entries.push(entry);
                        }
                    } else {
                        let eid = parse_expert_index(&assign.tensor_name);
                        let entry = append_aligned_block(
                            &mut blocks_file,
                            &mut cursor,
                            assign.tensor_name.clone(),
                            assign.role,
                            assign.layer_index,
                            eid,
                            dtype_name(dtype),
                            shape,
                            data,
                        )?;
                        entries.push(entry);
                    }
                }
                PendingNvme::Owned { name, dtype, shape, data, role, layer_index, expert_id } => {
                    let entry = append_aligned_block(
                        &mut blocks_file,
                        &mut cursor,
                        name,
                        role,
                        layer_index,
                        expert_id,
                        dtype,
                        shape,
                        &data,
                    )?;
                    entries.push(entry);
                }
            }
        }

        blocks_file.flush()?;
        drop(blocks_file);

        let backing_hash = hash_file_blake3(&blocks_path)?;
        let payload_bytes: u64 = entries.iter().map(|e| e.len_bytes).sum();
        let block_count = entries.len();

        let offsets_idx = OffloadShardIndex {
            schema: DECENTRALIZED_SCHEMA.to_string(),
            tier: MemoryTier::NvmeLobe,
            backing_file: "blocks.bin".to_string(),
            page_bytes: PAGE_BYTES,
            total_payload_bytes: payload_bytes,
            total_file_bytes: cursor,
            backing_blake3: backing_hash.clone(),
            entries,
        };
        fs::write(
            lobe_dir.join("offsets.json"),
            serde_json::to_vec_pretty(&offsets_idx)?,
        )?;

        let lobe_meta = OffloadLobeMetadata {
            format: LOBE_FORMAT_VERSION.to_string(),
            kind: "offload_shard".to_string(),
            name: group_name.clone(),
            layer_index,
            backing_file: "blocks.bin".to_string(),
            offsets_file: "offsets.json".to_string(),
            block_count,
            payload_bytes,
            aligned_bytes: cursor,
            backing_blake3: backing_hash.clone(),
        };
        fs::write(
            lobe_dir.join("lobe.json"),
            serde_json::to_vec_pretty(&lobe_meta)?,
        )?;

        nvme_lobes.push(LobeRef {
            name: group_name,
            layer_index,
            lobe_dir: format!("nvme_lobes/{lobe_dir_name}"),
            offsets_file: format!("nvme_lobes/{lobe_dir_name}/offsets.json"),
            backing_file: format!("nvme_lobes/{lobe_dir_name}/blocks.bin"),
            backing_blake3: backing_hash,
            payload_bytes,
            block_count,
        });
    }

    let nvme_payload_bytes: u64 = nvme_lobes.iter().map(|l| l.payload_bytes).sum();
    let total_written = vram_payload_bytes + ram_payload_bytes + nvme_payload_bytes;
    let denom = total_written.max(1) as f64;
    plan.breakdown.total_bytes = total_written;
    plan.breakdown.vram_spine_bytes = vram_payload_bytes;
    plan.breakdown.ram_offload_bytes = ram_payload_bytes;
    plan.breakdown.nvme_lobe_bytes = nvme_payload_bytes;
    plan.breakdown.vram_fraction = vram_payload_bytes as f64 / denom;
    plan.breakdown.ram_fraction = ram_payload_bytes as f64 / denom;
    plan.breakdown.nvme_fraction = nvme_payload_bytes as f64 / denom;
    let manifest = DecentralizedManifest {
        schema: DECENTRALIZED_SCHEMA.to_string(),
        source_model: model_dir.display().to_string(),
        total_bytes: total_written,
        vram_spine_bytes: vram_payload_bytes,
        ram_offload_bytes: ram_payload_bytes,
        nvme_lobe_bytes: nvme_payload_bytes,
        vram_spine_file: "vram_spine/spine.safetensors".to_string(),
        vram_spine_blake3,
        ram_index_file,
        ram_backing_file,
        ram_backing_blake3,
        nvme_lobes,
    };

    let manifest_toml = toml::to_string_pretty(&manifest)?;
    fs::write(out_dir.join("decentralize.toml"), manifest_toml)?;

    Ok((plan, manifest))
}

fn hash_file_blake3(path: &Path) -> Result<String> {
    let f = File::open(path).with_context(|| format!("open for hashing {}", path.display()))?;
    let meta = f.metadata()?;
    if meta.len() == 0 {
        return Ok(blake3_prefixed(&[]));
    }
    let mmap = unsafe { Mmap::map(&f) }.with_context(|| format!("mmap {}", path.display()))?;
    Ok(blake3_prefixed(&mmap))
}

/// Format a human-readable summary table of a [`DecentralizePlan`].
pub fn format_plan_summary(plan: &DecentralizePlan) -> String {
    let b = &plan.breakdown;
    let mb = |n: u64| n as f64 / (1024.0 * 1024.0);
    let mut s = String::new();
    s.push_str(&format!("Model: {}\n", plan.source_model));
    s.push_str(&format!(
        "Tensors: {}  |  Total: {:.2} MiB ({} bytes)\n",
        b.tensor_count,
        mb(b.total_bytes),
        b.total_bytes
    ));
    if b.moe_layers > 0 {
        s.push_str(&format!(
            "MoE: {} layers × {} experts -> {} hot (VRAM) / {} warm (RAM) / {} cold (NVMe .lobe)\n",
            b.moe_layers,
            b.total_experts_per_layer.unwrap_or(0),
            b.hot_experts_per_layer.unwrap_or(0),
            b.warm_experts_per_layer.unwrap_or(0),
            b.cold_experts_per_layer.unwrap_or(0),
        ));
    }
    s.push_str("Tier            |      Size (MiB) |  Share | Role\n");
    s.push_str("----------------+-----------------+--------+-------------------------------------------\n");
    s.push_str(&format!(
        "Tier 0 VRAM     | {:15.2} | {:5.1}% | Active attention, norms, routers, hot experts\n",
        mb(b.vram_spine_bytes),
        b.vram_fraction * 100.0
    ));
    s.push_str(&format!(
        "Tier 1 Host RAM | {:15.2} | {:5.1}% | Static lookup/PLE/embed tables, warm experts\n",
        mb(b.ram_offload_bytes),
        b.ram_fraction * 100.0
    ));
    s.push_str(&format!(
        "Tier 2 NVMe     | {:15.2} | {:5.1}% | Cold demand-paged .lobe cartridges (4 KiB DMA)\n",
        mb(b.nvme_lobe_bytes),
        b.nvme_fraction * 100.0
    ));
    s
}

/// Load optional REAP saliency JSON (`{"0": [0.9, 0.1, ...], ...}` or `{"layers": ...}`).
pub fn load_saliency_file(path: &Path) -> Result<HashMap<usize, Vec<f64>>> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed to read saliency file {}", path.display()))?;
    let val: serde_json::Value = serde_json::from_str(&raw)?;
    let obj = val
        .get("layers")
        .and_then(|v| v.as_object())
        .or_else(|| val.as_object())
        .ok_or_else(|| anyhow!("saliency JSON must be an object mapping layer_id -> [f64]"))?;
    let mut out = HashMap::new();
    for (k, v) in obj {
        if let (Ok(layer), Some(arr)) = (k.parse::<usize>(), v.as_array()) {
            let scores: Vec<f64> = arr.iter().filter_map(|x| x.as_f64()).collect();
            if !scores.is_empty() {
                out.insert(layer, scores);
            }
        }
    }
    Ok(out)
}

/// Surgical Unlearning / Fact Patching: mask (zero out) a specific cold `(layer, expert_id)`
/// cluster inside a decentralized bundle's Tier-2 `.lobe` cartridge and atomically re-hash
/// `offsets.json`, `lobe.json`, and `decentralize.toml`.
pub fn patch_lobe_mask_expert(
    bundle_dir: &Path,
    layer: usize,
    expert_id: usize,
) -> Result<usize> {
    let manifest_path = bundle_dir.join("decentralize.toml");
    let mut manifest: DecentralizedManifest =
        toml::from_str(&fs::read_to_string(&manifest_path)?)?;

    let lobe_ref = manifest
        .nvme_lobes
        .iter_mut()
        .find(|l| l.layer_index == Some(layer))
        .ok_or_else(|| anyhow!("no Tier-2 .lobe found for layer {layer}"))?;

    let offsets_path = bundle_dir.join(&lobe_ref.offsets_file);
    let backing_path = bundle_dir.join(&lobe_ref.backing_file);
    let mut idx: OffloadShardIndex = serde_json::from_slice(&fs::read(&offsets_path)?)?;
    let mut backing = fs::read(&backing_path)?;

    let mut masked_blocks = 0usize;
    for entry in &mut idx.entries {
        if entry.expert_id == Some(expert_id) {
            let start = entry.offset_bytes as usize;
            let end = start + entry.len_bytes as usize;
            if end > backing.len() {
                bail!("corrupt block extent {start}..{end} > {}", backing.len());
            }
            backing[start..end].fill(0);
            entry.blake3 = blake3_prefixed(&backing[start..end]);
            masked_blocks += 1;
        }
    }
    if masked_blocks == 0 {
        bail!("expert {expert_id} not found in layer {layer} Tier-2 .lobe");
    }

    let new_backing_hash = blake3_prefixed(&backing);
    // Atomic write-temp + rename for blocks.bin, offsets.json, and decentralize.toml.
    let tmp_bin = backing_path.with_extension("bin.tmp");
    fs::write(&tmp_bin, &backing)?;
    fs::rename(&tmp_bin, &backing_path)?;

    idx.backing_blake3 = new_backing_hash.clone();
    let lobe_json_path = bundle_dir.join(&lobe_ref.lobe_dir).join("lobe.json");
    let mut lobe_meta: OffloadLobeMetadata =
        serde_json::from_slice(&fs::read(&lobe_json_path)?)?;
    lobe_meta.backing_blake3 = new_backing_hash.clone();
    lobe_meta.block_count = idx.entries.len();
    lobe_meta.payload_bytes = idx.entries.iter().map(|e| e.len_bytes).sum();
    lobe_meta.aligned_bytes = idx.total_file_bytes;
    let tmp_off = offsets_path.with_extension("json.tmp");
    fs::write(&tmp_off, serde_json::to_vec_pretty(&idx)?)?;
    fs::rename(&tmp_off, &offsets_path)?;
    let tmp_lobe = lobe_json_path.with_extension("json.tmp");
    fs::write(&tmp_lobe, serde_json::to_vec_pretty(&lobe_meta)?)?;
    fs::rename(&tmp_lobe, &lobe_json_path)?;

    lobe_ref.backing_blake3 = new_backing_hash;
    lobe_ref.payload_bytes = lobe_meta.payload_bytes;
    lobe_ref.block_count = lobe_meta.block_count;
    let tmp_man = manifest_path.with_extension("toml.tmp");
    fs::write(&tmp_man, toml::to_string_pretty(&manifest)?)?;
    fs::rename(&tmp_man, &manifest_path)?;

    Ok(masked_blocks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn write_test_safetensors(path: &Path, tensors: Vec<(&str, Dtype, Vec<usize>, Vec<u8>)>) {
        let views: Vec<(String, TensorView<'_>)> = tensors
            .iter()
            .map(|(n, dt, sh, buf)| ((*n).to_string(), TensorView::new(*dt, sh.clone(), buf).unwrap()))
            .collect();
        safetensors::serialize_to_file(views, &None, path).unwrap();
    }

    #[test]
    fn classify_qwen4_ple_moe_and_dense_tensors() {
        assert_eq!(
            classify_tensor("model.embed_tokens.weight", &[32000, 1024]),
            TensorRole::StaticLookupTable
        );
        assert_eq!(
            classify_tensor("model.layers.0.per_layer_embed.ngram_table.weight", &[65536, 256]),
            TensorRole::StaticLookupTable
        );
        assert_eq!(
            classify_tensor("model.layers.0.self_attn.q_proj.weight", &[1024, 1024]),
            TensorRole::AttentionOrRecurrent
        );
        assert_eq!(
            classify_tensor("model.layers.0.linear_attn.gdn.proj.weight", &[1024, 1024]),
            TensorRole::AttentionOrRecurrent
        );
        assert_eq!(
            classify_tensor("model.layers.0.block_sparse_moe.router.layer.weight", &[32, 1024]),
            TensorRole::NormOrRouter
        );
        assert_eq!(
            classify_tensor(
                "model.layers.0.block_sparse_moe.switch_mlp.up_proj.weight",
                &[32, 512, 1024]
            ),
            TensorRole::MoeExpertStacked
        );
        assert_eq!(
            classify_tensor("model.layers.0.mlp.experts.7.down_proj.weight", &[1024, 512]),
            TensorRole::MoeExpertIndexed
        );
        assert_eq!(
            classify_tensor("model.layers.0.mlp.gate_proj.weight", &[2048, 1024]),
            TensorRole::DenseMlp
        );
        assert_eq!(
            classify_tensor("lm_head.weight", &[32000, 1024]),
            TensorRole::OutputHead
        );
    }

    #[test]
    fn decentralize_moe_and_ple_roundtrip_is_lossless_and_4k_aligned() {
        let src_dir = tempdir().unwrap();
        let out_dir = tempdir().unwrap();

        // Build a synthetic Qwen4-like hybrid checkpoint:
        // - embed_tokens (lookup -> RAM)
        // - per_layer_embed (Qwen4 PLE n-gram table -> RAM)
        // - self_attn.q_proj (attention -> VRAM)
        // - router.layer (router -> VRAM)
        // - switch_mlp.up_proj with 4 experts (1 hot VRAM, 1 warm RAM, 2 cold NVMe)
        let embed_data: Vec<u8> = (0..128u8).collect();
        let ple_data: Vec<u8> = (0..=255u8).map(|x| x.wrapping_mul(3)).collect();
        let attn_data: Vec<u8> = vec![42u8; 64];
        let router_data: Vec<u8> = vec![7u8; 32];
        // 4 experts, each 16 bytes (shape [4, 2, 2] of f32 = 4 * 16 = 64 bytes)
        let mut experts_data = Vec::new();
        for e in 0..4u8 {
            experts_data.extend(vec![e + 10; 16]);
        }

        write_test_safetensors(
            &src_dir.path().join("model.safetensors"),
            vec![
                ("model.embed_tokens.weight", Dtype::U8, vec![16, 8], embed_data.clone()),
                (
                    "model.layers.0.per_layer_embed.ngram.weight",
                    Dtype::U8,
                    vec![32, 8],
                    ple_data.clone(),
                ),
                ("model.layers.0.self_attn.q_proj.weight", Dtype::U8, vec![8, 8], attn_data.clone()),
                (
                    "model.layers.0.block_sparse_moe.router.layer.weight",
                    Dtype::U8,
                    vec![4, 8],
                    router_data.clone(),
                ),
                (
                    "model.layers.0.block_sparse_moe.switch_mlp.up_proj.weight",
                    Dtype::F32,
                    vec![4, 2, 2],
                    experts_data.clone(),
                ),
            ],
        );

        // Give expert 2 highest saliency (VRAM), expert 0 second (RAM), experts 1 & 3 cold (NVMe).
        let mut saliency = HashMap::new();
        saliency.insert(0, vec![0.7, 0.1, 0.99, 0.2]);

        let cfg = DecentralizeConfig {
            hot_experts_per_layer: Some(1),
            warm_experts_per_layer: Some(1),
            offload_lookup_tables: true,
            expert_saliency: saliency,
            ..Default::default()
        };

        let (plan, manifest) = decentralize_model(src_dir.path(), out_dir.path(), &cfg).unwrap();

        // Check total bytes conservation (lossless!).
        assert_eq!(
            manifest.vram_spine_bytes + manifest.ram_offload_bytes + manifest.nvme_lobe_bytes,
            manifest.total_bytes
        );
        assert_eq!(manifest.vram_spine_bytes, 64 + 32 + 16); // attn + router + 1 hot expert
        assert_eq!(manifest.ram_offload_bytes, 128 + 256 + 16); // embed + ple + 1 warm expert
        assert_eq!(manifest.nvme_lobe_bytes, 32); // 2 cold experts
        assert_eq!(plan.breakdown.hot_experts_per_layer, Some(1));
        assert_eq!(plan.breakdown.warm_experts_per_layer, Some(1));
        assert_eq!(plan.breakdown.cold_experts_per_layer, Some(2));

        // Verify Tier 0 spine has exact hot expert (expert 2 filled with byte 12).
        let spine_bytes = fs::read(out_dir.path().join(&manifest.vram_spine_file)).unwrap();
        let st = SafeTensors::deserialize(&spine_bytes).unwrap();
        let hot_up = st
            .tensor("model.layers.0.block_sparse_moe.switch_mlp.up_proj.weight")
            .unwrap();
        assert_eq!(hot_up.shape(), &[1, 2, 2]);
        assert_eq!(hot_up.data(), &vec![12u8; 16][..]);

        // Verify Tier 1 RAM shard is 4 KiB-aligned and has exact embed + PLE + warm expert 0 (byte 10).
        let ram_idx: OffloadShardIndex = serde_json::from_slice(
            &fs::read(out_dir.path().join(manifest.ram_index_file.as_ref().unwrap())).unwrap(),
        )
        .unwrap();
        let ram_bin = fs::read(out_dir.path().join(manifest.ram_backing_file.as_ref().unwrap())).unwrap();
        assert_eq!(ram_idx.entries.len(), 3);
        for entry in &ram_idx.entries {
            assert_eq!(entry.offset_bytes % PAGE_BYTES, 0);
            assert_eq!(entry.aligned_len_bytes % PAGE_BYTES, 0);
            let slice = &ram_bin[entry.offset_bytes as usize..(entry.offset_bytes + entry.len_bytes) as usize];
            assert_eq!(blake3_prefixed(slice), entry.blake3);
            if entry.expert_id == Some(0) {
                assert_eq!(slice, &vec![10u8; 16][..]);
            }
        }

        // Verify Tier 2 NVMe .lobe cartridge has experts 1 (byte 11) and 3 (byte 13), 4 KiB-aligned.
        assert_eq!(manifest.nvme_lobes.len(), 1);
        let lobe = &manifest.nvme_lobes[0];
        let nvme_idx: OffloadShardIndex =
            serde_json::from_slice(&fs::read(out_dir.path().join(&lobe.offsets_file)).unwrap())
                .unwrap();
        let nvme_bin = fs::read(out_dir.path().join(&lobe.backing_file)).unwrap();
        assert_eq!(nvme_idx.entries.len(), 2);
        let cold_eids: Vec<Option<usize>> = nvme_idx.entries.iter().map(|e| e.expert_id).collect();
        assert_eq!(cold_eids, vec![Some(1), Some(3)]);
        for entry in &nvme_idx.entries {
            assert_eq!(entry.offset_bytes % PAGE_BYTES, 0);
            let slice = &nvme_bin[entry.offset_bytes as usize..(entry.offset_bytes + entry.len_bytes) as usize];
            assert_eq!(blake3_prefixed(slice), entry.blake3);
        }
    }

    #[test]
    fn decentralize_dense_model_spills_deep_mlps_to_ram_and_nvme() {
        let src_dir = tempdir().unwrap();
        let out_dir = tempdir().unwrap();

        // 4-layer dense model: each MLP is 256 bytes, attention is 32 bytes.
        let mut tensors = vec![("model.embed_tokens.weight", Dtype::U8, vec![16, 16], vec![1u8; 256])];
        let mut owned_names = Vec::new();
        for l in 0..4 {
            owned_names.push(format!("model.layers.{l}.self_attn.q_proj.weight"));
            owned_names.push(format!("model.layers.{l}.mlp.down_proj.weight"));
        }
        for name in &owned_names {
            if name.contains("self_attn") {
                tensors.push((name.as_str(), Dtype::U8, vec![4, 8], vec![2u8; 32]));
            } else {
                tensors.push((name.as_str(), Dtype::U8, vec![16, 16], vec![3u8; 256]));
            }
        }
        write_test_safetensors(&src_dir.path().join("model.safetensors"), tensors);

        let cfg = DecentralizeConfig {
            offload_lookup_tables: true,
            offload_dense_mlp_ratio: 0.5, // offload top 2 deepest layers (layers 2 & 3)
            ..Default::default()
        };

        let (plan, manifest) = decentralize_model(src_dir.path(), out_dir.path(), &cfg).unwrap();
        assert_eq!(manifest.vram_spine_bytes, 4 * 32 + 2 * 256); // 4 attn + layers 0,1 MLP
        assert_eq!(manifest.ram_offload_bytes, 256 + 2 * 256); // embed + layers 2,3 MLP
        assert_eq!(manifest.nvme_lobe_bytes, 0);
        assert!(format_plan_summary(&plan).contains("Tier 0 VRAM"));
    }

    #[test]
    fn decentralize_svd_splits_offloaded_dense_mlp_for_ram_and_nvme() {
        let src_dir = tempdir().unwrap();
        let weight: Vec<f32> = (0..64).map(|i| (i as f32) * 0.03 - 1.0).collect();
        let bytes = crate::svd_split::encode_from_f32(&weight, Dtype::F32).unwrap();
        write_test_safetensors(
            &src_dir.path().join("model.safetensors"),
            vec![("model.layers.0.mlp.down_proj.weight", Dtype::F32, vec![8, 8], bytes)],
        );

        for (ram_mb, expect_lobe) in [(None::<u64>, false), (Some(0u64), true)] {
            let out_dir = tempdir().unwrap();
            let cfg = DecentralizeConfig {
                ram_budget_mb: ram_mb,
                offload_dense_mlp_ratio: 1.0,
                svd_rank: Some(2),
                svd_residual_bits: 16,
                ..Default::default()
            };
            let (plan, manifest) = decentralize_model(src_dir.path(), out_dir.path(), &cfg).unwrap();
            // A [8,2] and B [2,8] as F32; residual [8,8] as F32.
            assert_eq!(manifest.vram_spine_bytes, 8 * 2 * 4 + 2 * 8 * 4);
            if expect_lobe {
                assert_eq!(manifest.ram_offload_bytes, 0);
                assert_eq!(manifest.nvme_lobe_bytes, 8 * 8 * 4);
                let lobe = &manifest.nvme_lobes[0];
                let idx: OffloadShardIndex = serde_json::from_slice(&fs::read(out_dir.path().join(&lobe.offsets_file)).unwrap()).unwrap();
                assert_eq!(idx.entries.len(), 1);
                assert_eq!(idx.entries[0].dtype, "F32");
                assert_eq!(idx.entries[0].shape, vec![8, 8]);
                assert!(idx.entries[0].name.ends_with(".svd_residual"));
            } else {
                assert_eq!(manifest.ram_offload_bytes, 8 * 8 * 4);
                assert_eq!(manifest.nvme_lobe_bytes, 0);
                let ram: OffloadShardIndex = serde_json::from_slice(&fs::read(out_dir.path().join(manifest.ram_index_file.as_ref().unwrap())).unwrap()).unwrap();
                assert_eq!(ram.entries.len(), 1);
                assert_eq!(ram.entries[0].dtype, "F32");
                assert!(ram.entries[0].name.ends_with(".svd_residual"));
            }
            assert_eq!(
                manifest.vram_spine_bytes + manifest.ram_offload_bytes + manifest.nvme_lobe_bytes,
                manifest.total_bytes
            );
            assert_eq!(plan.breakdown.vram_spine_bytes, manifest.vram_spine_bytes);
            let spine_bytes = fs::read(out_dir.path().join(&manifest.vram_spine_file)).unwrap();
            let spine = SafeTensors::deserialize(&spine_bytes).unwrap();
            assert_eq!(spine.tensor("model.layers.0.mlp.down_proj.svd_a").unwrap().shape(), &[8, 2]);
            assert_eq!(spine.tensor("model.layers.0.mlp.down_proj.svd_b").unwrap().shape(), &[2, 8]);
        }
    }

    #[test]
    fn patch_lobe_updates_lobe_json_atomically() {
        let src_dir = tempdir().unwrap();
        let mut experts = Vec::new();
        for e in 0..4u8 {
            experts.extend(vec![e + 1; 16]);
        }
        write_test_safetensors(
            &src_dir.path().join("model.safetensors"),
            vec![(
                "model.layers.0.block_sparse_moe.switch_mlp.up_proj.weight",
                Dtype::U8,
                vec![4, 2, 8],
                experts,
            )],
        );
        let out_dir = tempdir().unwrap();
        let cfg = DecentralizeConfig {
            hot_experts_per_layer: Some(1),
            warm_experts_per_layer: Some(1),
            ..Default::default()
        };
        let (_, manifest) = decentralize_model(src_dir.path(), out_dir.path(), &cfg).unwrap();
        let lobe = &manifest.nvme_lobes[0];
        let offsets_path = out_dir.path().join(&lobe.offsets_file);
        let lobe_json_path = out_dir.path().join(&lobe.lobe_dir).join("lobe.json");
        let before_idx: OffloadShardIndex = serde_json::from_slice(&fs::read(&offsets_path).unwrap()).unwrap();
        let before_meta: OffloadLobeMetadata = serde_json::from_slice(&fs::read(&lobe_json_path).unwrap()).unwrap();
        let expert = before_idx.entries[0].expert_id.unwrap();

        let masked = patch_lobe_mask_expert(out_dir.path(), 0, expert).unwrap();
        assert_eq!(masked, 1);
        let after_idx: OffloadShardIndex = serde_json::from_slice(&fs::read(&offsets_path).unwrap()).unwrap();
        let after_meta: OffloadLobeMetadata = serde_json::from_slice(&fs::read(&lobe_json_path).unwrap()).unwrap();
        let backing = fs::read(out_dir.path().join(&lobe.backing_file)).unwrap();
        let actual_hash = blake3_prefixed(&backing);
        assert_eq!(after_idx.backing_blake3, actual_hash);
        assert_eq!(after_meta.backing_blake3, actual_hash);
        assert_ne!(before_meta.backing_blake3, actual_hash);
        let manifest_after: DecentralizedManifest = toml::from_str(&fs::read_to_string(out_dir.path().join("decentralize.toml")).unwrap()).unwrap();
        assert_eq!(manifest_after.nvme_lobes[0].backing_blake3, actual_hash);
    }
}
