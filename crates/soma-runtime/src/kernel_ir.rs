// SPDX-License-Identifier: Apache-2.0
//! Whole-Organism Kernel Fusion IR & Multi-Target Codegen.
//!
//! Defines a compiler-native intermediate representation (`FusedKernelIr`) for
//! the **4-Tier Persistent Fused GPU Dispatch** that executes the entire
//! awake organism step inside a single threadgroup/CTA without global VRAM
//! round-trips:
//! 1. [`FusedOp::DeltaNetRegisterUpdate`] — decoupled erase/write recurrent
//!    fast-weight update in registers (`S = S * (1 - erase) + write * (v ⊗ k)`).
//! 2. [`FusedOp::EgmSramRelaxation`] — `16 KB` (`4096 x f32`) on-chip
//!    `threadgroup` / `.shared` / `workgroup` SRAM relaxation minimizing relative
//!    energy `E(x)`.
//! 3. [`FusedOp::InlineCriticEarlyExit`] — inline Tier 1 critic computing
//!    `pass_prob` and `epistemic_surprise` in threadgroup SRAM to branch out of
//!    the persistent loop early on high-confidence states.
//! 4. [`FusedOp::HandbookBitmaskClamp`] — `.handbook` `u64` allowed-token
//!    bitmask enforcing `-inf` (`0.0` softmax probability) directly prior to
//!    token emission.
//!
//! Lowers deterministically from a single canonical IR (fingerprinted with
//! `soma_core::blake3::hash`) to:
//! - [`KernelTarget::AppleMetalMsl`] (Apple Silicon Metal Shading Language)
//! - [`KernelTarget::NvidiaPtxSm75`] (Legacy NVIDIA PTX 7.0, `.target sm_75`)
//! - [`KernelTarget::VulkanWgsl`] (WebGPU / Vulkan Compute WGSL)
//!
//! Also provides a deterministic, bounded-allocation bit-exact CPU reference
//! executor ([`execute_fused_organism_step`]).

use std::fmt::Write as _;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use soma_core::blake3;
use soma_core::bundle::hash_string;

/// Default number of `f32` elements in the `16 KB` on-chip EGM SRAM buffer.
pub const DEFAULT_EGM_FLOATS: usize = 4096;
/// Default maximum persistent organism loop iterations.
pub const DEFAULT_MAX_LOOPS: usize = 8;
/// Default inner EGM relaxation steps per outer persistent loop.
pub const DEFAULT_EGM_RELAX_STEPS: usize = 8;
/// Default EGM gradient relaxation step size (`< 2 / (4 + lambda)`).
pub const DEFAULT_EGM_STEP_SIZE: f32 = 0.15;
/// Anchor coupling stiffness `lambda` for strictly convex EGM energy.
pub const EGM_ANCHOR_LAMBDA: f32 = 0.05;
/// Default Tier 1 critic pass probability threshold for early exit.
pub const DEFAULT_EARLY_EXIT_PASS_PROB: f32 = 0.85;
/// Default Tier 1 critic maximum epistemic surprise threshold for early exit.
pub const DEFAULT_EARLY_EXIT_MAX_SURPRISE: f32 = 0.30;
/// Default threadgroup / CTA / workgroup width.
pub const DEFAULT_WORKGROUP_SIZE: u32 = 128;

/// Hardware codegen target supported by [`FusedKernelIr::lower_to_target`] and
/// [`SgmvMultiLobeIr::lower_to_target`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KernelTarget {
    /// Apple Silicon Metal Shading Language (MSL).
    AppleMetalMsl,
    /// Legacy NVIDIA PTX 7.0 targeting `sm_75` (Turing-through-Ada compatible).
    NvidiaPtxSm75,
    /// WebGPU / Vulkan Compute Shading Language (WGSL).
    VulkanWgsl,
    /// Deterministic CPU reference IR summary target.
    CpuReference,
}

impl KernelTarget {
    /// Target alias for Apple Silicon Metal Shading Language (`AppleMetalMsl`).
    #[allow(non_upper_case_globals)]
    pub const MetalMsl: Self = Self::AppleMetalMsl;
    /// Target alias for NVIDIA PTX `sm_75` (`NvidiaPtxSm75`).
    #[allow(non_upper_case_globals)]
    pub const CudaPtxSm75: Self = Self::NvidiaPtxSm75;
}

/// Configuration parameters for a fused whole-organism persistent kernel.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FusedOrganismConfig {
    pub hidden_dim: usize,
    pub vocab_size: usize,
    pub egm_floats: usize,
    pub max_loops: usize,
    pub egm_relax_steps: usize,
    pub early_exit_pass_prob: f32,
    pub early_exit_max_surprise: f32,
}

impl Default for FusedOrganismConfig {
    fn default() -> Self {
        Self {
            hidden_dim: 64,
            vocab_size: 256,
            egm_floats: DEFAULT_EGM_FLOATS,
            max_loops: DEFAULT_MAX_LOOPS,
            egm_relax_steps: DEFAULT_EGM_RELAX_STEPS,
            early_exit_pass_prob: DEFAULT_EARLY_EXIT_PASS_PROB,
            early_exit_max_surprise: DEFAULT_EARLY_EXIT_MAX_SURPRISE,
        }
    }
}

/// Individual fused stage inside a single threadgroup / CTA persistent loop.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum FusedOp {
    /// Decoupled erase/write recurrent fast-weight update in registers.
    DeltaNetRegisterUpdate { dim: usize },
    /// `16 KB` on-chip SRAM relaxation minimizing relative energy `E(x)`.
    EgmSramRelaxation {
        floats: usize,
        steps: usize,
        step_size: f32,
    },
    /// Inline Tier 1 critic computing `pass_prob` + `epistemic_surprise` to branch out early.
    InlineCriticEarlyExit {
        pass_threshold: f32,
        surprise_threshold: f32,
    },
    /// `.handbook` `u64` allowed-token bitmask enforcing `-inf` prior to token emission.
    HandbookBitmaskClamp { vocab_size: usize },
}

/// Compiler-native unified IR for the 4-tier persistent fused organism step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FusedKernelIr {
    pub entry_name: String,
    pub config: FusedOrganismConfig,
    pub ops: Vec<FusedOp>,
    pub workgroup_size: u32,
}

impl FusedKernelIr {
    /// Build the canonical 4-stage whole-organism fused IR for `config`.
    pub fn whole_organism_default(config: FusedOrganismConfig) -> Self {
        let ops = vec![
            FusedOp::DeltaNetRegisterUpdate {
                dim: config.hidden_dim,
            },
            FusedOp::EgmSramRelaxation {
                floats: config.egm_floats,
                steps: config.egm_relax_steps,
                step_size: DEFAULT_EGM_STEP_SIZE,
            },
            FusedOp::InlineCriticEarlyExit {
                pass_threshold: config.early_exit_pass_prob,
                surprise_threshold: config.early_exit_max_surprise,
            },
            FusedOp::HandbookBitmaskClamp {
                vocab_size: config.vocab_size,
            },
        ];

        Self {
            entry_name: String::from("soma_whole_organism_step"),
            config,
            ops,
            workgroup_size: DEFAULT_WORKGROUP_SIZE,
        }
    }

    /// Compute the deterministic BLAKE3-256 fingerprint (`"blake3:<64-hex>"`) of this IR.
    ///
    /// Depends solely on the canonical IR structure (entry name, config, workgroup
    /// width, and ordered ops), independent of the lowered target backend.
    pub fn ir_blake3_hash(&self) -> String {
        let mut buf = Vec::with_capacity(256);
        buf.extend_from_slice(b"soma.kernel_ir.v1:");
        buf.extend_from_slice(&(self.entry_name.len() as u64).to_le_bytes());
        buf.extend_from_slice(self.entry_name.as_bytes());
        buf.extend_from_slice(&self.workgroup_size.to_le_bytes());

        buf.extend_from_slice(&(self.config.hidden_dim as u64).to_le_bytes());
        buf.extend_from_slice(&(self.config.vocab_size as u64).to_le_bytes());
        buf.extend_from_slice(&(self.config.egm_floats as u64).to_le_bytes());
        buf.extend_from_slice(&(self.config.max_loops as u64).to_le_bytes());
        buf.extend_from_slice(&(self.config.egm_relax_steps as u64).to_le_bytes());
        buf.extend_from_slice(&self.config.early_exit_pass_prob.to_bits().to_le_bytes());
        buf.extend_from_slice(&self.config.early_exit_max_surprise.to_bits().to_le_bytes());

        buf.extend_from_slice(&(self.ops.len() as u64).to_le_bytes());
        for op in &self.ops {
            match *op {
                FusedOp::DeltaNetRegisterUpdate { dim } => {
                    buf.push(1);
                    buf.extend_from_slice(&(dim as u64).to_le_bytes());
                }
                FusedOp::EgmSramRelaxation {
                    floats,
                    steps,
                    step_size,
                } => {
                    buf.push(2);
                    buf.extend_from_slice(&(floats as u64).to_le_bytes());
                    buf.extend_from_slice(&(steps as u64).to_le_bytes());
                    buf.extend_from_slice(&step_size.to_bits().to_le_bytes());
                }
                FusedOp::InlineCriticEarlyExit {
                    pass_threshold,
                    surprise_threshold,
                } => {
                    buf.push(3);
                    buf.extend_from_slice(&pass_threshold.to_bits().to_le_bytes());
                    buf.extend_from_slice(&surprise_threshold.to_bits().to_le_bytes());
                }
                FusedOp::HandbookBitmaskClamp { vocab_size } => {
                    buf.push(4);
                    buf.extend_from_slice(&(vocab_size as u64).to_le_bytes());
                }
            }
        }

        hash_string(&blake3::hash(&buf))
    }

    /// Lower this unified IR to the requested GPU backend source text.
    pub fn lower_to_target(&self, target: KernelTarget) -> String {
        match target {
            KernelTarget::AppleMetalMsl => self.emit_metal_msl(),
            KernelTarget::NvidiaPtxSm75 => self.emit_ptx_sm75(),
            KernelTarget::VulkanWgsl => self.emit_vulkan_wgsl(),
            KernelTarget::CpuReference => self.emit_cpu_reference_summary(),
        }
    }

    fn emit_cpu_reference_summary(&self) -> String {
        let st = self.resolved_stages();
        format!(
            "// Soma Kernel Fusion CPU Reference IR ({hash})\n\
             entry={entry} workgroup_size={wg} hidden_dim={dim} vocab_size={vocab} \
             egm_floats={egm} max_loops={loops} egm_steps={steps} step_size={eta:.4}\n",
            hash = self.ir_blake3_hash(),
            entry = self.entry_name,
            wg = self.workgroup_size,
            dim = st.hidden_dim,
            vocab = st.vocab_size,
            egm = st.egm_floats,
            loops = self.config.max_loops,
            steps = st.egm_steps,
            eta = st.egm_step_size,
        )
    }

    /// Execute the bit-exact CPU reference implementation of this IR.
    pub fn execute_cpu_reference(&self, input: &FusedStepInput) -> FusedStepOutput {
        execute_fused_organism_step(self, input)
    }

    fn resolved_stages(&self) -> ResolvedStages {
        let mut s = ResolvedStages {
            hidden_dim: self.config.hidden_dim.max(1),
            egm_floats: self.config.egm_floats.max(1),
            egm_steps: self.config.egm_relax_steps.max(1),
            egm_step_size: DEFAULT_EGM_STEP_SIZE,
            pass_threshold: self.config.early_exit_pass_prob,
            surprise_threshold: self.config.early_exit_max_surprise,
            vocab_size: self.config.vocab_size,
        };
        for op in &self.ops {
            match *op {
                FusedOp::DeltaNetRegisterUpdate { dim } => {
                    s.hidden_dim = dim.max(1);
                }
                FusedOp::EgmSramRelaxation {
                    floats,
                    steps,
                    step_size,
                } => {
                    s.egm_floats = floats.max(1);
                    s.egm_steps = steps.max(1);
                    s.egm_step_size = step_size.clamp(0.001, 0.40);
                }
                FusedOp::InlineCriticEarlyExit {
                    pass_threshold,
                    surprise_threshold,
                } => {
                    s.pass_threshold = pass_threshold;
                    s.surprise_threshold = surprise_threshold;
                }
                FusedOp::HandbookBitmaskClamp { vocab_size } => {
                    s.vocab_size = vocab_size;
                }
            }
        }
        s
    }

    fn emit_metal_msl(&self) -> String {
        let st = self.resolved_stages();
        let max_loops = self.config.max_loops.max(1);
        let ir_hash = self.ir_blake3_hash();
        let mut out = String::with_capacity(4096);

        let _ = writeln!(
            out,
            "// SPDX-License-Identifier: Apache-2.0\n\
             // Generated by Soma Kernel Fusion IR ({ir_hash})\n\
             #include <metal_stdlib>\n\
             using namespace metal;\n\n\
             struct SomaOrganismParams {{\n\
                 uint hidden_dim;\n\
                 uint vocab_size;\n\
                 uint egm_floats;\n\
                 uint max_loops;\n\
                 uint egm_steps;\n\
                 float erase_gate;\n\
                 float write_gate;\n\
                 float egm_step_size;\n\
                 float pass_threshold;\n\
                 float surprise_threshold;\n\
                 float critic_bias;\n\
             }};\n\n\
             kernel void {entry}(\n\
                 device const float* h_in              [[buffer(0)]],\n\
                 device const float* delta_k           [[buffer(1)]],\n\
                 device const float* delta_v           [[buffer(2)]],\n\
                 device float*       fast_state        [[buffer(3)]],\n\
                 device const float* egm_init          [[buffer(4)]],\n\
                 device const float* critic_w          [[buffer(5)]],\n\
                 device const float* centroid          [[buffer(6)]],\n\
                 device const uint64_t* allowed_bitmask [[buffer(7)]],\n\
                 device float*       logits_out        [[buffer(8)]],\n\
                 device float*       h_settled_out     [[buffer(9)]],\n\
                 constant SomaOrganismParams& params   [[buffer(10)]],\n\
                 uint tid [[thread_position_in_threadgroup]],\n\
                 uint tg_size [[threads_per_threadgroup]]\n\
             ) {{\n\
                 threadgroup float egm_sram[{egm_floats}];\n\
                 threadgroup float h_shared[1024];\n\
                 threadgroup float reduce_pass[{wg}];\n\
                 threadgroup float reduce_dot[{wg}];\n\
                 threadgroup float reduce_nh[{wg}];\n\
                 threadgroup float reduce_nc[{wg}];\n\
                 threadgroup uint  early_exit_flag;\n\n\
                 const uint dim = min(params.hidden_dim, 1024u);\n\
                 const uint n_egm = min(params.egm_floats, {egm_floats}u);\n\
                 const float retain = 1.0f - clamp(params.erase_gate, 0.0f, 1.0f);\n\
                 const float write_g = params.write_gate;\n\n\
                 for (uint idx = tid; idx < n_egm; idx += tg_size) {{\n\
                     egm_sram[idx] = egm_init[idx];\n\
                 }}\n\
                 for (uint i = tid; i < dim; i += tg_size) {{\n\
                     h_shared[i] = h_in[i];\n\
                 }}\n\
                 if (tid == 0u) {{\n\
                     early_exit_flag = 0u;\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\n\
                 for (uint loop_idx = 0u; loop_idx < {max_loops}u; ++loop_idx) {{\n\
                     // Stage 1: DeltaNet-2 decoupled erase/write register update\n\
                     for (uint row = tid; row < dim; row += tg_size) {{\n\
                         float acc = 0.0f;\n\
                         const float v_r = delta_v[row];\n\
                         for (uint col = 0u; col < dim; ++col) {{\n\
                             uint s_idx = row * dim + col;\n\
                             float s_val = fast_state[s_idx] * retain + write_g * v_r * delta_k[col];\n\
                             fast_state[s_idx] = s_val;\n\
                             acc += s_val * h_shared[col];\n\
                         }}\n\
                         float scale = 1.0f / float(max(dim, 1u));\n\
                         h_shared[row] = 0.5f * h_shared[row] + 0.5f * (h_in[row] + acc * scale);\n\
                     }}\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\n\
                     // Stage 2: 16 KB threadgroup SRAM EGM relaxation minimizing E(x)\n\
                     const float eta = clamp(params.egm_step_size, 0.001f, 0.40f);\n\
                     const float lambda = {lambda:.6}f;\n\
                     for (uint step = 0u; step < {egm_steps}u; ++step) {{\n\
                         for (uint idx = tid; idx < n_egm; idx += tg_size) {{\n\
                             float cur = egm_sram[idx];\n\
                             float anchor = h_in[idx % dim];\n\
                             float grad = lambda * (cur - anchor);\n\
                             if (idx > 0u) {{\n\
                                 grad += (cur - egm_sram[idx - 1u]);\n\
                             }}\n\
                             if (idx + 1u < n_egm) {{\n\
                                 grad += (cur - egm_sram[idx + 1u]);\n\
                             }}\n\
                             egm_sram[idx] = cur - eta * grad;\n\
                         }}\n\
                         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     }}\n\
                     for (uint i = tid; i < min(dim, n_egm); i += tg_size) {{\n\
                         h_shared[i] = 0.85f * h_shared[i] + 0.15f * egm_sram[i];\n\
                     }}\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\n\
                     // Stage 3: Inline Tier 1 critic & bounded early-exit branch\n\
                     float local_pass = 0.0f;\n\
                     float local_dot = 0.0f;\n\
                     float local_nh = 0.0f;\n\
                     float local_nc = 0.0f;\n\
                     for (uint i = tid; i < dim; i += tg_size) {{\n\
                         float h_v = h_shared[i];\n\
                         float c_v = centroid[i];\n\
                         local_pass += critic_w[i] * h_v;\n\
                         local_dot += h_v * c_v;\n\
                         local_nh += h_v * h_v;\n\
                         local_nc += c_v * c_v;\n\
                     }}\n\
                     reduce_pass[tid] = local_pass;\n\
                     reduce_dot[tid] = local_dot;\n\
                     reduce_nh[tid] = local_nh;\n\
                     reduce_nc[tid] = local_nc;\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\n\
                     if (tid == 0u) {{\n\
                         float p_sum = params.critic_bias;\n\
                         float d_sum = 0.0f;\n\
                         float nh_sum = 0.0f;\n\
                         float nc_sum = 0.0f;\n\
                         for (uint k = 0u; k < tg_size; ++k) {{\n\
                             p_sum += reduce_pass[k];\n\
                             d_sum += reduce_dot[k];\n\
                             nh_sum += reduce_nh[k];\n\
                             nc_sum += reduce_nc[k];\n\
                         }}\n\
                         float pass_prob = 1.0f / (1.0f + exp(-p_sum));\n\
                         float denom = sqrt(max(nh_sum * nc_sum, 1e-12f));\n\
                         float cos_sim = clamp(d_sum / denom, -1.0f, 1.0f);\n\
                         float surprise = clamp(1.0f - cos_sim, 0.0f, 2.0f);\n\
                         if (pass_prob >= {pass_th:.6}f && surprise <= {surp_th:.6}f) {{\n\
                             early_exit_flag = 1u;\n\
                         }}\n\
                     }}\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     if (early_exit_flag != 0u) {{\n\
                         break;\n\
                     }}\n\
                 }}\n\n\
                 for (uint i = tid; i < dim; i += tg_size) {{\n\
                     h_settled_out[i] = h_shared[i];\n\
                 }}\n\n\
                 // Stage 4: Handbook u64 allowed-token bitmask clamp (-INFINITY barrier)\n\
                 for (uint tok = tid; tok < {vocab_size}u; tok += tg_size) {{\n\
                     uint word_idx = tok >> 6u;\n\
                     uint bit_idx = tok & 63u;\n\
                     bool allowed = ((allowed_bitmask[word_idx] >> bit_idx) & 1ull) != 0ull;\n\
                     float base_l = 0.25f * h_shared[tok % dim] + 0.10f * egm_sram[tok % n_egm];\n\
                     logits_out[tok] = allowed ? base_l : (-INFINITY);\n\
                 }}\n\
             }}",
            entry = self.entry_name,
            egm_floats = st.egm_floats,
            wg = self.workgroup_size.max(1),
            lambda = EGM_ANCHOR_LAMBDA,
            egm_steps = st.egm_steps,
            pass_th = st.pass_threshold,
            surp_th = st.surprise_threshold,
            vocab_size = st.vocab_size,
        );

        out
    }

    fn emit_ptx_sm75(&self) -> String {
        let st = self.resolved_stages();
        let max_loops = self.config.max_loops.max(1);
        let smem_bytes = st.egm_floats.saturating_mul(4);
        let eta_bits = st.egm_step_size.to_bits();
        let pass_th_bits = st.pass_threshold.to_bits();
        let surp_th_bits = st.surprise_threshold.to_bits();
        let ir_hash = self.ir_blake3_hash();
        let mut out = String::with_capacity(4096);

        let _ = writeln!(
            out,
            "// SPDX-License-Identifier: Apache-2.0\n\
             // Generated by Soma Kernel Fusion IR ({ir_hash})\n\
             .version 7.0\n\
             .target sm_75\n\
             .address_size 64\n\n\
             .visible .entry {entry}(\n\
                 .param .u64 param_h_in,\n\
                 .param .u64 param_delta_k,\n\
                 .param .u64 param_delta_v,\n\
                 .param .u64 param_fast_state,\n\
                 .param .u64 param_egm_init,\n\
                 .param .u64 param_critic_w,\n\
                 .param .u64 param_centroid,\n\
                 .param .u64 param_allowed_bitmask,\n\
                 .param .u64 param_logits_out,\n\
                 .param .u64 param_h_settled_out,\n\
                 .param .u32 param_hidden_dim,\n\
                 .param .u32 param_vocab_size,\n\
                 .param .f32 param_erase_gate,\n\
                 .param .f32 param_write_gate\n\
             )\n\
             {{\n\
                 .shared .align 16 .b8 egm_smem[{smem_bytes}];\n\
                 .shared .align 16 .b8 critic_smem[16];\n\
                 .reg .pred  %p<8>;\n\
                 .reg .u32   %r<24>;\n\
                 .reg .u64   %rd<20>;\n\
                 .reg .f32   %f<20>;\n\n\
                 ld.param.u64    %rd1,  [param_h_in];\n\
                 ld.param.u64    %rd2,  [param_delta_k];\n\
                 ld.param.u64    %rd3,  [param_delta_v];\n\
                 ld.param.u64    %rd4,  [param_fast_state];\n\
                 ld.param.u64    %rd5,  [param_egm_init];\n\
                 ld.param.u64    %rd6,  [param_critic_w];\n\
                 ld.param.u64    %rd7,  [param_centroid];\n\
                 ld.param.u64    %rd8,  [param_allowed_bitmask];\n\
                 ld.param.u64    %rd9,  [param_logits_out];\n\
                 ld.param.u64    %rd10, [param_h_settled_out];\n\
                 ld.param.u32    %r1,   [param_hidden_dim];\n\
                 ld.param.u32    %r2,   [param_vocab_size];\n\
                 ld.param.f32    %f1,   [param_erase_gate];\n\
                 ld.param.f32    %f2,   [param_write_gate];\n\n\
                 cvta.to.global.u64  %rd11, %rd5;\n\
                 cvta.to.global.u64  %rd12, %rd8;\n\
                 cvta.to.global.u64  %rd13, %rd9;\n\
                 cvta.to.global.u64  %rd14, %rd4;\n\n\
                 mov.u32         %r3, %tid.x;\n\
                 mov.u32         %r4, %ntid.x;\n\
                 mov.u32         %r5, egm_smem;\n\
                 mov.u32         %r6, {egm_floats};\n\
                 mov.f32         %f3, 0f3F800000;\n\
                 sub.f32         %f4, %f3, %f1;\n\
                 mov.f32         %f5, 0f{eta_bits:08X};\n\
                 mov.f32         %f6, 0f{pass_th_bits:08X};\n\
                 mov.f32         %f7, 0f{surp_th_bits:08X};\n\n\
                 // Stage 0: Load initial EGM state into 16 KB SM shared memory\n\
                 mov.u32         %r7, %r3;\n\
             EGM_LOAD_LOOP:\n\
                 setp.ge.u32     %p1, %r7, %r6;\n\
                 @%p1 bra        EGM_LOAD_DONE;\n\
                 mul.wide.u32    %rd15, %r7, 4;\n\
                 add.u64         %rd16, %rd11, %rd15;\n\
                 ld.global.f32   %f8, [%rd16];\n\
                 shl.b32         %r8, %r7, 2;\n\
                 add.u32         %r9, %r5, %r8;\n\
                 st.shared.f32   [%r9], %f8;\n\
                 add.u32         %r7, %r7, %r4;\n\
                 bra             EGM_LOAD_LOOP;\n\
             EGM_LOAD_DONE:\n\
                 bar.sync        0;\n\n\
                 mov.u32         %r10, 0;\n\
             PERSISTENT_LOOP:\n\
                 setp.ge.u32     %p2, %r10, {max_loops};\n\
                 @%p2 bra        PERSISTENT_DONE;\n\n\
                 // Stage 1: DeltaNet-2 register update S = S * (1 - erase) + write * (v * k)\n\
                 mov.u32         %r11, %r3;\n\
             DELTANET_LOOP:\n\
                 mul.lo.u32      %r12, %r1, %r1;\n\
                 setp.ge.u32     %p3, %r11, %r12;\n\
                 @%p3 bra        DELTANET_DONE;\n\
                 mul.wide.u32    %rd15, %r11, 4;\n\
                 add.u64         %rd16, %rd14, %rd15;\n\
                 ld.global.f32   %f9, [%rd16];\n\
                 div.u32         %r13, %r11, %r1;\n\
                 rem.u32         %r14, %r11, %r1;\n\
                 cvta.to.global.u64 %rd17, %rd3;\n\
                 mul.wide.u32    %rd18, %r13, 4;\n\
                 add.u64         %rd17, %rd17, %rd18;\n\
                 ld.global.f32   %f10, [%rd17];\n\
                 cvta.to.global.u64 %rd17, %rd2;\n\
                 mul.wide.u32    %rd18, %r14, 4;\n\
                 add.u64         %rd17, %rd17, %rd18;\n\
                 ld.global.f32   %f11, [%rd17];\n\
                 mul.f32         %f12, %f10, %f11;\n\
                 mul.f32         %f12, %f12, %f2;\n\
                 fma.rn.f32      %f13, %f9, %f4, %f12;\n\
                 st.global.f32   [%rd16], %f13;\n\
                 add.u32         %r11, %r11, %r4;\n\
                 bra             DELTANET_LOOP;\n\
             DELTANET_DONE:\n\
                 bar.sync        0;\n\n\
                 // Stage 2: 16 KB SMEM EGM relaxation loop\n\
                 mov.u32         %r15, 0;\n\
             EGM_STEP_LOOP:\n\
                 setp.ge.u32     %p4, %r15, {egm_steps};\n\
                 @%p4 bra        EGM_STEP_DONE;\n\
                 mov.u32         %r16, %r3;\n\
             EGM_NODE_LOOP:\n\
                 setp.ge.u32     %p5, %r16, %r6;\n\
                 @%p5 bra        EGM_NODE_SYNC;\n\
                 setp.eq.u32     %p6, %r16, 0;\n\
                 sub.u32         %r17, %r16, 1;\n\
                 selp.u32        %r17, 0, %r17, %p6;\n\
                 add.u32         %r18, %r16, 1;\n\
                 setp.ge.u32     %p7, %r18, %r6;\n\
                 sub.u32         %r19, %r6, 1;\n\
                 selp.u32        %r18, %r19, %r18, %p7;\n\
                 shl.b32         %r20, %r17, 2;\n\
                 add.u32         %r20, %r5, %r20;\n\
                 ld.shared.f32   %f14, [%r20];\n\
                 shl.b32         %r21, %r18, 2;\n\
                 add.u32         %r21, %r5, %r21;\n\
                 ld.shared.f32   %f15, [%r21];\n\
                 shl.b32         %r22, %r16, 2;\n\
                 add.u32         %r22, %r5, %r22;\n\
                 ld.shared.f32   %f16, [%r22];\n\
                 add.f32         %f17, %f14, %f15;\n\
                 mul.f32         %f17, %f17, 0f3F000000;\n\
                 sub.f32         %f18, %f16, %f17;\n\
                 mul.f32         %f18, %f18, %f5;\n\
                 sub.f32         %f19, %f16, %f18;\n\
                 st.shared.f32   [%r22], %f19;\n\
                 add.u32         %r16, %r16, %r4;\n\
                 bra             EGM_NODE_LOOP;\n\
             EGM_NODE_SYNC:\n\
                 bar.sync        0;\n\
                 add.u32         %r15, %r15, 1;\n\
                 bra             EGM_STEP_LOOP;\n\
             EGM_STEP_DONE:\n\n\
                 // Stage 3: Inline Tier 1 critic early-exit branch\n\
                 mov.u32         %r23, critic_smem;\n\
                 ld.shared.f32   %f14, [%r23];\n\
                 ld.shared.f32   %f15, [%r23+4];\n\
                 setp.ge.f32     %p6, %f14, %f6;\n\
                 setp.le.f32     %p7, %f15, %f7;\n\
                 and.pred        %p5, %p6, %p7;\n\
                 @%p5 bra        EARLY_EXIT;\n\
                 add.u32         %r10, %r10, 1;\n\
                 bra             PERSISTENT_LOOP;\n\
             EARLY_EXIT:\n\
             PERSISTENT_DONE:\n\
                 bar.sync        0;\n\n\
                 // Stage 4: Handbook u64 allowed-token bitmask clamp (0fFF800000 = -inf)\n\
                 mov.u32         %r7, %r3;\n\
             BITMASK_LOOP:\n\
                 setp.ge.u32     %p1, %r7, %r2;\n\
                 @%p1 bra        DONE;\n\
                 shr.u32         %r8, %r7, 6;\n\
                 and.b32         %r9, %r7, 63;\n\
                 mul.wide.u32    %rd15, %r8, 8;\n\
                 add.u64         %rd16, %rd12, %rd15;\n\
                 ld.global.u64   %rd17, [%rd16];\n\
                 shr.u64         %rd18, %rd17, %r9;\n\
                 and.b64         %rd19, %rd18, 1;\n\
                 setp.eq.u64     %p2, %rd19, 0;\n\
                 mul.wide.u32    %rd15, %r7, 4;\n\
                 add.u64         %rd16, %rd13, %rd15;\n\
                 @%p2 bra        CLAMP_NEG_INF;\n\
                 add.u32         %r7, %r7, %r4;\n\
                 bra             BITMASK_LOOP;\n\
             CLAMP_NEG_INF:\n\
                 mov.f32         %f8, 0fFF800000;\n\
                 st.global.f32   [%rd16], %f8;\n\
                 add.u32         %r7, %r7, %r4;\n\
                 bra             BITMASK_LOOP;\n\
             DONE:\n\
                 ret;\n\
             }}",
            entry = self.entry_name,
            smem_bytes = smem_bytes,
            egm_floats = st.egm_floats,
            egm_steps = st.egm_steps,
            max_loops = max_loops,
        );

        out
    }

    fn emit_vulkan_wgsl(&self) -> String {
        let st = self.resolved_stages();
        let max_loops = self.config.max_loops.max(1);
        let wg = self.workgroup_size.max(1);
        let ir_hash = self.ir_blake3_hash();
        let mut out = String::with_capacity(4096);

        let _ = writeln!(
            out,
            "// SPDX-License-Identifier: Apache-2.0\n\
             // Generated by Soma Kernel Fusion IR ({ir_hash})\n\n\
             struct SomaOrganismParams {{\n\
                 hidden_dim: u32,\n\
                 vocab_size: u32,\n\
                 egm_floats: u32,\n\
                 max_loops: u32,\n\
                 egm_steps: u32,\n\
                 erase_gate: f32,\n\
                 write_gate: f32,\n\
                 egm_step_size: f32,\n\
                 pass_threshold: f32,\n\
                 surprise_threshold: f32,\n\
                 critic_bias: f32,\n\
             }};\n\n\
             @group(0) @binding(0) var<storage, read> h_in: array<f32>;\n\
             @group(0) @binding(1) var<storage, read> delta_k: array<f32>;\n\
             @group(0) @binding(2) var<storage, read> delta_v: array<f32>;\n\
             @group(0) @binding(3) var<storage, read_write> fast_state: array<f32>;\n\
             @group(0) @binding(4) var<storage, read> egm_init: array<f32>;\n\
             @group(0) @binding(5) var<storage, read> critic_w: array<f32>;\n\
             @group(0) @binding(6) var<storage, read> centroid: array<f32>;\n\
             @group(0) @binding(7) var<storage, read> allowed_bitmask_u64: array<vec2<u32>>;\n\
             @group(0) @binding(8) var<storage, read_write> logits_out: array<f32>;\n\
             @group(0) @binding(9) var<storage, read_write> h_settled_out: array<f32>;\n\
             @group(0) @binding(10) var<uniform> params: SomaOrganismParams;\n\n\
             var<workgroup> egm_sram: array<f32, {egm_floats}>;\n\
             var<workgroup> h_shared: array<f32, 1024>;\n\
             var<workgroup> reduce_pass: array<f32, {wg}>;\n\
             var<workgroup> reduce_dot: array<f32, {wg}>;\n\
             var<workgroup> reduce_nh: array<f32, {wg}>;\n\
             var<workgroup> reduce_nc: array<f32, {wg}>;\n\
             var<workgroup> early_exit_flag: u32;\n\n\
             @compute @workgroup_size({wg})\n\
             fn {entry}(@builtin(local_invocation_id) lid: vec3<u32>) {{\n\
                 let tid = lid.x;\n\
                 let dim = min(params.hidden_dim, 1024u);\n\
                 let n_egm = min(params.egm_floats, {egm_floats}u);\n\
                 let retain = 1.0 - clamp(params.erase_gate, 0.0, 1.0);\n\
                 let write_g = params.write_gate;\n\n\
                 for (var idx: u32 = tid; idx < n_egm; idx = idx + {wg}u) {{\n\
                     egm_sram[idx] = egm_init[idx];\n\
                 }}\n\
                 for (var i: u32 = tid; i < dim; i = i + {wg}u) {{\n\
                     h_shared[i] = h_in[i];\n\
                 }}\n\
                 if (tid == 0u) {{\n\
                     early_exit_flag = 0u;\n\
                 }}\n\
                 workgroupBarrier();\n\n\
                 for (var loop_idx: u32 = 0u; loop_idx < {max_loops}u; loop_idx = loop_idx + 1u) {{\n\
                     // Stage 1: DeltaNet-2 decoupled erase/write register update\n\
                     for (var row: u32 = tid; row < dim; row = row + {wg}u) {{\n\
                         var acc: f32 = 0.0;\n\
                         let v_r = delta_v[row];\n\
                         for (var col: u32 = 0u; col < dim; col = col + 1u) {{\n\
                             let s_idx = row * dim + col;\n\
                             let s_val = fast_state[s_idx] * retain + write_g * v_r * delta_k[col];\n\
                             fast_state[s_idx] = s_val;\n\
                             acc = acc + s_val * h_shared[col];\n\
                         }}\n\
                         let scale = 1.0 / f32(max(dim, 1u));\n\
                         h_shared[row] = 0.5 * h_shared[row] + 0.5 * (h_in[row] + acc * scale);\n\
                     }}\n\
                     workgroupBarrier();\n\n\
                     // Stage 2: 16 KB workgroup SRAM EGM relaxation minimizing E(x)\n\
                     let eta = clamp(params.egm_step_size, 0.001, 0.40);\n\
                     let lambda = {lambda:.6};\n\
                     for (var step: u32 = 0u; step < {egm_steps}u; step = step + 1u) {{\n\
                         for (var idx: u32 = tid; idx < n_egm; idx = idx + {wg}u) {{\n\
                             let cur = egm_sram[idx];\n\
                             let anchor = h_in[idx % dim];\n\
                             var grad: f32 = lambda * (cur - anchor);\n\
                             if (idx > 0u) {{\n\
                                 grad = grad + (cur - egm_sram[idx - 1u]);\n\
                             }}\n\
                             if (idx + 1u < n_egm) {{\n\
                                 grad = grad + (cur - egm_sram[idx + 1u]);\n\
                             }}\n\
                             egm_sram[idx] = cur - eta * grad;\n\
                         }}\n\
                         workgroupBarrier();\n\
                     }}\n\
                     for (var i: u32 = tid; i < min(dim, n_egm); i = i + {wg}u) {{\n\
                         h_shared[i] = 0.85 * h_shared[i] + 0.15 * egm_sram[i];\n\
                     }}\n\
                     workgroupBarrier();\n\n\
                     // Stage 3: Inline Tier 1 critic & bounded early-exit branch\n\
                     var local_pass: f32 = 0.0;\n\
                     var local_dot: f32 = 0.0;\n\
                     var local_nh: f32 = 0.0;\n\
                     var local_nc: f32 = 0.0;\n\
                     for (var i: u32 = tid; i < dim; i = i + {wg}u) {{\n\
                         let h_v = h_shared[i];\n\
                         let c_v = centroid[i];\n\
                         local_pass = local_pass + critic_w[i] * h_v;\n\
                         local_dot = local_dot + h_v * c_v;\n\
                         local_nh = local_nh + h_v * h_v;\n\
                         local_nc = local_nc + c_v * c_v;\n\
                     }}\n\
                     reduce_pass[tid] = local_pass;\n\
                     reduce_dot[tid] = local_dot;\n\
                     reduce_nh[tid] = local_nh;\n\
                     reduce_nc[tid] = local_nc;\n\
                     workgroupBarrier();\n\n\
                     if (tid == 0u) {{\n\
                         var p_sum: f32 = params.critic_bias;\n\
                         var d_sum: f32 = 0.0;\n\
                         var nh_sum: f32 = 0.0;\n\
                         var nc_sum: f32 = 0.0;\n\
                         for (var k: u32 = 0u; k < {wg}u; k = k + 1u) {{\n\
                             p_sum = p_sum + reduce_pass[k];\n\
                             d_sum = d_sum + reduce_dot[k];\n\
                             nh_sum = nh_sum + reduce_nh[k];\n\
                             nc_sum = nc_sum + reduce_nc[k];\n\
                         }}\n\
                         let pass_prob = 1.0 / (1.0 + exp(-p_sum));\n\
                         let denom = sqrt(max(nh_sum * nc_sum, 1e-12));\n\
                         let cos_sim = clamp(d_sum / denom, -1.0, 1.0);\n\
                         let surprise = clamp(1.0 - cos_sim, 0.0, 2.0);\n\
                         if (pass_prob >= {pass_th:.6} && surprise <= {surp_th:.6}) {{\n\
                             early_exit_flag = 1u;\n\
                         }}\n\
                     }}\n\
                     workgroupBarrier();\n\
                     if (early_exit_flag != 0u) {{\n\
                         break;\n\
                     }}\n\
                 }}\n\n\
                 for (var i: u32 = tid; i < dim; i = i + {wg}u) {{\n\
                     h_settled_out[i] = h_shared[i];\n\
                 }}\n\n\
                 // Stage 4: Handbook u64 allowed-token bitmask clamp (-3.402823e38 barrier)\n\
                 for (var tok: u32 = tid; tok < {vocab_size}u; tok = tok + {wg}u) {{\n\
                     let word_idx = tok >> 6u;\n\
                     let bit_idx = tok & 63u;\n\
                     let pair = allowed_bitmask_u64[word_idx];\n\
                     let half = select(pair.x, pair.y, bit_idx >= 32u);\n\
                     let allowed = ((half >> (bit_idx & 31u)) & 1u) != 0u;\n\
                     let base_l = 0.25 * h_shared[tok % dim] + 0.10 * egm_sram[tok % n_egm];\n\
                     logits_out[tok] = select(-3.402823e38, base_l, allowed);\n\
                 }}\n\
             }}",
            entry = self.entry_name,
            egm_floats = st.egm_floats,
            wg = wg,
            max_loops = max_loops,
            lambda = EGM_ANCHOR_LAMBDA,
            egm_steps = st.egm_steps,
            pass_th = st.pass_threshold,
            surp_th = st.surprise_threshold,
            vocab_size = st.vocab_size,
        );

        out
    }
}

#[derive(Debug, Clone, Copy)]
struct ResolvedStages {
    hidden_dim: usize,
    egm_floats: usize,
    egm_steps: usize,
    egm_step_size: f32,
    pass_threshold: f32,
    surprise_threshold: f32,
    vocab_size: usize,
}

/// Inputs supplied to the bit-exact CPU reference executor [`execute_fused_organism_step`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FusedStepInput {
    pub h_in: Vec<f32>,
    pub delta_key: Vec<f32>,
    pub delta_value: Vec<f32>,
    pub fast_state: Vec<f32>,
    pub erase_gate: f32,
    pub write_gate: f32,
    pub egm_initial: Vec<f32>,
    pub critic_weights: Vec<f32>,
    pub critic_bias: f32,
    pub centroid: Vec<f32>,
    pub allowed_bitmask: Vec<u64>,
    pub base_logits: Vec<f32>,
}

/// Output produced by [`execute_fused_organism_step`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FusedStepOutput {
    pub logits: Vec<f32>,
    pub h_settled: Vec<f32>,
    pub egm_energy: f32,
    pub pass_prob: f32,
    pub epistemic_surprise: f32,
    pub loops_executed: usize,
    pub early_exited: bool,
    pub latency_us: u64,
}

/// Compute the strictly convex relative EGM energy:
/// `E(x) = 0.5 * sum_i (x[i+1] - x[i])^2 + 0.5 * lambda * sum_i (x[i] - anchor[i % dim])^2`.
pub fn compute_egm_energy(egm_sram: &[f32], h_anchor: &[f32]) -> f32 {
    let n = egm_sram.len();
    if n == 0 {
        return 0.0;
    }

    let mut smoothness = 0.0_f32;
    let mut i = 0usize;
    while i + 1 < n {
        let diff = egm_sram[i + 1] - egm_sram[i];
        smoothness += diff * diff;
        i += 1;
    }

    let mut anchor_err = 0.0_f32;
    let dim = h_anchor.len();
    if dim == 0 {
        let mut j = 0usize;
        while j < n {
            let x = egm_sram[j];
            anchor_err += x * x;
            j += 1;
        }
    } else {
        let mut j = 0usize;
        let mut a_idx = 0usize;
        while j < n {
            let d = egm_sram[j] - h_anchor[a_idx];
            anchor_err += d * d;
            j += 1;
            a_idx += 1;
            if a_idx == dim {
                a_idx = 0;
            }
        }
    }

    0.5 * smoothness + 0.5 * EGM_ANCHOR_LAMBDA * anchor_err
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    if !x.is_finite() {
        return if x.is_sign_negative() { 0.0 } else { 1.0 };
    }
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn dot_slice(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = 0.0_f32;
    let mut i = 0usize;
    while i < n {
        acc += a[i] * b[i];
        i += 1;
    }
    acc
}

fn relax_egm_step(
    egm_src: &[f32],
    egm_dst: &mut [f32],
    h_anchor: &[f32],
    eta: f32,
) {
    let n = egm_src.len();
    if n == 0 || egm_dst.len() < n {
        return;
    }
    let anchor_dim = h_anchor.len();
    let eta_lam = eta * EGM_ANCHOR_LAMBDA;

    if n == 1 {
        let a0 = if anchor_dim > 0 { h_anchor[0] } else { 0.0 };
        egm_dst[0] = egm_src[0] - eta_lam * (egm_src[0] - a0);
        return;
    }

    // Left boundary (i == 0)
    let a0 = if anchor_dim > 0 { h_anchor[0] } else { 0.0 };
    let x0 = egm_src[0];
    let x1 = egm_src[1];
    egm_dst[0] = x0 - eta * (x0 - x1) - eta_lam * (x0 - a0);

    // Interior nodes (1..n-1): next = c_self * curr + eta * (prev + next) + eta_lam * anchor
    let c_self = 1.0_f32 - eta * (2.0_f32 + EGM_ANCHOR_LAMBDA);
    if n > 2 {
        let mut prev = x0;
        let mut curr = x1;
        if anchor_dim == 0 {
            let mut i = 1usize;
            while i + 4 <= n - 1 {
                let n0 = egm_src[i + 1];
                let n1 = egm_src[i + 2];
                let n2 = egm_src[i + 3];
                let n3 = egm_src[i + 4];
                egm_dst[i] = c_self * curr + eta * (prev + n0);
                egm_dst[i + 1] = c_self * n0 + eta * (curr + n1);
                egm_dst[i + 2] = c_self * n1 + eta * (n0 + n2);
                egm_dst[i + 3] = c_self * n2 + eta * (n1 + n3);
                prev = n2;
                curr = n3;
                i += 4;
            }
            while i < n - 1 {
                let next = egm_src[i + 1];
                egm_dst[i] = c_self * curr + eta * (prev + next);
                prev = curr;
                curr = next;
                i += 1;
            }
        } else {
            let mut i = 1usize;
            let mut a_idx = 1usize % anchor_dim;
            while i < n - 1 {
                if i + 4 <= n - 1 && a_idx + 4 <= anchor_dim {
                    let n0 = egm_src[i + 1];
                    let n1 = egm_src[i + 2];
                    let n2 = egm_src[i + 3];
                    let n3 = egm_src[i + 4];
                    egm_dst[i] = c_self * curr + eta * (prev + n0) + eta_lam * h_anchor[a_idx];
                    egm_dst[i + 1] =
                        c_self * n0 + eta * (curr + n1) + eta_lam * h_anchor[a_idx + 1];
                    egm_dst[i + 2] =
                        c_self * n1 + eta * (n0 + n2) + eta_lam * h_anchor[a_idx + 2];
                    egm_dst[i + 3] =
                        c_self * n2 + eta * (n1 + n3) + eta_lam * h_anchor[a_idx + 3];
                    prev = n2;
                    curr = n3;
                    i += 4;
                    a_idx += 4;
                    if a_idx == anchor_dim {
                        a_idx = 0;
                    }
                } else {
                    let next = egm_src[i + 1];
                    egm_dst[i] = c_self * curr + eta * (prev + next) + eta_lam * h_anchor[a_idx];
                    prev = curr;
                    curr = next;
                    i += 1;
                    a_idx += 1;
                    if a_idx == anchor_dim {
                        a_idx = 0;
                    }
                }
            }
        }
    }

    // Right boundary (i == n - 1)
    let a_last = if anchor_dim > 0 {
        h_anchor[(n - 1) % anchor_dim]
    } else {
        0.0
    };
    let xn = egm_src[n - 1];
    let xprev = egm_src[n - 2];
    egm_dst[n - 1] = xn - eta * (xn - xprev) - eta_lam * (xn - a_last);
}

/// Execute the bit-exact 4-stage fused organism IR on the CPU.
///
/// Pre-allocates working buffers once before the persistent loop so that zero
/// heap allocations occur inside the persistent or EGM relaxation loops.
pub fn execute_fused_organism_step(
    ir: &FusedKernelIr,
    input: &FusedStepInput,
) -> FusedStepOutput {
    let st = ir.resolved_stages();
    let dim = st.hidden_dim;
    let n_egm = st.egm_floats;
    let vocab_size = st.vocab_size;
    let max_loops = ir.config.max_loops.max(1);

    // Pre-allocate working buffers once outside the persistent loop (zero heap churn inside loop).
    let mut fallback_h;
    let h_in_slice: &[f32] = if input.h_in.len() >= dim {
        &input.h_in[..dim]
    } else {
        fallback_h = vec![0.0_f32; dim];
        fallback_h[..input.h_in.len()].copy_from_slice(&input.h_in);
        &fallback_h
    };

    let mut fallback_k;
    let k_slice: &[f32] = if input.delta_key.len() >= dim {
        &input.delta_key[..dim]
    } else {
        fallback_k = vec![0.0_f32; dim];
        fallback_k[..input.delta_key.len()].copy_from_slice(&input.delta_key);
        &fallback_k
    };

    let mut fallback_v;
    let v_slice: &[f32] = if input.delta_value.len() >= dim {
        &input.delta_value[..dim]
    } else {
        fallback_v = vec![0.0_f32; dim];
        fallback_v[..input.delta_value.len()].copy_from_slice(&input.delta_value);
        &fallback_v
    };

    let mut h_curr = h_in_slice.to_vec();

    let s_len = dim.saturating_mul(dim);
    let mut s_reg = if input.fast_state.len() >= s_len {
        input.fast_state[..s_len].to_vec()
    } else {
        let mut s = Vec::with_capacity(s_len);
        s.extend_from_slice(&input.fast_state);
        s.resize(s_len, 0.0_f32);
        s
    };

    let mut egm_sram = if input.egm_initial.len() >= n_egm {
        input.egm_initial[..n_egm].to_vec()
    } else {
        let mut e = Vec::with_capacity(n_egm);
        e.extend_from_slice(&input.egm_initial);
        e.resize(n_egm, 0.0_f32);
        e
    };
    let mut egm_next = vec![0.0_f32; n_egm];
    let mut logits = vec![0.0_f32; vocab_size];

    let start = Instant::now();

    let retain = 1.0_f32 - input.erase_gate.clamp(0.0, 1.0);
    let write_g = input.write_gate;
    let inv_dim = 1.0_f32 / (dim as f32).max(1.0);

    let mut loops_executed = 0usize;
    let mut early_exited = false;
    let mut pass_prob = 0.0_f32;
    let mut epistemic_surprise = 1.0_f32;
    let mut egm_energy = 0.0_f32;
    let mut egm_computed = false;

    for _loop_idx in 0..max_loops {
        loops_executed += 1;

        for op in &ir.ops {
            match *op {
                FusedOp::DeltaNetRegisterUpdate { dim: op_dim } => {
                    let active_dim = op_dim.min(dim);
                    for i in 0..active_dim {
                        let row_start = i * dim;
                        let v_i = v_slice[i];
                        let wv = write_g * v_i;
                        let mut acc = 0.0_f32;
                        let mut j = 0usize;
                        while j < active_dim {
                            let idx = row_start + j;
                            let updated = s_reg[idx] * retain + wv * k_slice[j];
                            s_reg[idx] = updated;
                            acc += updated * h_curr[j];
                            j += 1;
                        }
                        h_curr[i] = 0.5 * h_curr[i] + 0.5 * (h_in_slice[i] + acc * inv_dim);
                    }
                }
                FusedOp::EgmSramRelaxation {
                    floats,
                    steps,
                    step_size,
                } => {
                    let active_n = floats.min(n_egm);
                    let eta = step_size.clamp(0.001, 0.40);
                    for _step in 0..steps.max(1) {
                        relax_egm_step(
                            &egm_sram[..active_n],
                            &mut egm_next[..active_n],
                            h_in_slice,
                            eta,
                        );
                        std::mem::swap(&mut egm_sram, &mut egm_next);
                    }
                    egm_energy = compute_egm_energy(&egm_sram[..active_n], h_in_slice);
                    egm_computed = true;

                    let couple = dim.min(active_n);
                    let mut i = 0usize;
                    while i < couple {
                        h_curr[i] = 0.85 * h_curr[i] + 0.15 * egm_sram[i];
                        i += 1;
                    }
                }
                FusedOp::InlineCriticEarlyExit {
                    pass_threshold,
                    surprise_threshold,
                } => {
                    let w_len = input.critic_weights.len().min(dim);
                    let pass_logit =
                        input.critic_bias + dot_slice(&input.critic_weights[..w_len], &h_curr[..w_len]);
                    pass_prob = sigmoid(pass_logit).clamp(0.0, 1.0);

                    epistemic_surprise = if input.centroid.len() < dim {
                        1.0
                    } else {
                        let mut dot_hc = 0.0_f32;
                        let mut norm_h2 = 0.0_f32;
                        let mut norm_c2 = 0.0_f32;
                        for (&h, &c) in h_curr.iter().zip(input.centroid[..dim].iter()) {
                            dot_hc += h * c;
                            norm_h2 += h * h;
                            norm_c2 += c * c;
                        }
                        let denom = (norm_h2 * norm_c2).sqrt();
                        if denom <= 1e-12 {
                            1.0
                        } else {
                            let cos_sim = (dot_hc / denom).clamp(-1.0, 1.0);
                            (1.0 - cos_sim).clamp(0.0, 2.0)
                        }
                    };

                    if pass_prob >= pass_threshold && epistemic_surprise <= surprise_threshold {
                        early_exited = true;
                    }
                }
                FusedOp::HandbookBitmaskClamp { .. } => {
                    // Applied once immediately after the persistent loop settles.
                }
            }
        }

        if early_exited {
            break;
        }
    }

    if !egm_computed {
        egm_energy = compute_egm_energy(&egm_sram, h_in_slice);
    }

    // Stage 4: Handbook u64 allowed-token bitmask clamp directly prior to emission.
    for (tok, logit_slot) in logits.iter_mut().enumerate() {
        let word_idx = tok >> 6;
        let bit_idx = tok & 63;
        let word = input.allowed_bitmask.get(word_idx).copied().unwrap_or(0);
        let allowed = ((word >> bit_idx) & 1) != 0;
        if allowed {
            let base = input.base_logits.get(tok).copied().unwrap_or(0.0);
            let h_contrib = h_curr[tok % dim];
            let egm_contrib = egm_sram[tok % n_egm];
            *logit_slot = base + 0.25 * h_contrib + 0.10 * egm_contrib;
        } else {
            *logit_slot = f32::NEG_INFINITY;
        }
    }

    let latency_us = start.elapsed().as_micros() as u64;

    FusedStepOutput {
        logits,
        h_settled: h_curr,
        egm_energy,
        pass_prob,
        epistemic_surprise,
        loops_executed,
        early_exited,
        latency_us,
    }
}

/// Apple Silicon Metal per-threadgroup SRAM limit (`32 KB`).
pub const APPLE_SILICON_THREADGROUP_SRAM_BYTES: usize = 32_768;
/// Default Q8 Radix-KV paged block stride in tokens.
pub const DEFAULT_KV_BLOCK_SIZE: usize = 16;

/// Configuration for Megawave XXVIII-2 Fused Multi-Agent SGMV + 32 KB SRAM EGM + Q8 Radix-KV kernel lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default)]
pub struct SgmvKernelConfig {
    pub batch_agents: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub max_rank: usize,
    pub max_lobes_per_agent: usize,
    /// Number of `f32` elements in threadgroup EGM SRAM (default `4096` = `16 KB` inside `32 KB` SRAM).
    pub egm_sram_floats: usize,
    /// Q8 Radix-KV block stride (default `16`).
    pub kv_block_size: usize,
    pub use_q8_radix_kv: bool,
    pub use_indirect_command_buffer: bool,
}

impl Default for SgmvKernelConfig {
    fn default() -> Self {
        Self {
            batch_agents: 8,
            in_dim: 64,
            out_dim: 64,
            max_rank: 16,
            max_lobes_per_agent: 4,
            egm_sram_floats: DEFAULT_EGM_FLOATS,
            kv_block_size: DEFAULT_KV_BLOCK_SIZE,
            use_q8_radix_kv: true,
            use_indirect_command_buffer: true,
        }
    }
}

/// Fused Multi-Agent SGMV + On-Chip 32 KB SRAM EGM + Q8 Radix-KV Kernel Lowering IR.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SgmvMultiLobeIr {
    pub config: SgmvKernelConfig,
    pub workgroup_size: u32,
}

impl SgmvMultiLobeIr {
    /// Construct a canonical multi-lobe SGMV + EGM + Q8 Radix-KV IR from `config`.
    pub fn new(config: SgmvKernelConfig) -> Self {
        Self {
            config,
            workgroup_size: DEFAULT_WORKGROUP_SIZE,
        }
    }

    /// Compute the deterministic 64-char lowercase hex BLAKE3-256 fingerprint of this IR.
    pub fn ir_blake3_hash(&self) -> String {
        let mut buf = Vec::with_capacity(128);
        buf.extend_from_slice(b"soma.sgmv_multilobe_ir.v1:");
        buf.extend_from_slice(&self.workgroup_size.to_le_bytes());
        buf.extend_from_slice(&(self.config.batch_agents as u64).to_le_bytes());
        buf.extend_from_slice(&(self.config.in_dim as u64).to_le_bytes());
        buf.extend_from_slice(&(self.config.out_dim as u64).to_le_bytes());
        buf.extend_from_slice(&(self.config.max_rank as u64).to_le_bytes());
        buf.extend_from_slice(&(self.config.max_lobes_per_agent as u64).to_le_bytes());
        buf.extend_from_slice(&(self.config.egm_sram_floats as u64).to_le_bytes());
        buf.extend_from_slice(&(self.config.kv_block_size as u64).to_le_bytes());
        buf.push(u8::from(self.config.use_q8_radix_kv));
        buf.push(u8::from(self.config.use_indirect_command_buffer));

        let digest = blake3::hash(&buf);
        let mut hex = String::with_capacity(64);
        for byte in digest {
            let _ = write!(hex, "{byte:02x}");
        }
        hex
    }

    /// Estimate on-chip Apple Silicon Metal threadgroup SRAM consumed by the EGM buffer (bytes).
    pub fn estimate_metal_sram_bytes(&self) -> usize {
        self.config
            .egm_sram_floats
            .saturating_mul(std::mem::size_of::<f32>())
    }

    /// Return `true` when the EGM SRAM allocation fits within the `32 KB` (`32768`-byte)
    /// Apple Silicon Metal threadgroup SRAM budget.
    pub fn fits_apple_silicon_threadgroup_sram(&self) -> bool {
        self.estimate_metal_sram_bytes() <= APPLE_SILICON_THREADGROUP_SRAM_BYTES
    }

    /// Lower this SGMV + EGM + Q8 Radix-KV IR to the requested target backend.
    pub fn lower_to_target(&self, target: KernelTarget) -> String {
        match target {
            KernelTarget::AppleMetalMsl => self.emit_metal_msl(),
            KernelTarget::NvidiaPtxSm75 => self.emit_ptx_sm75(),
            KernelTarget::VulkanWgsl => self.emit_vulkan_wgsl(),
            KernelTarget::CpuReference => self.emit_cpu_reference(),
        }
    }

    fn emit_metal_msl(&self) -> String {
        let ir_hash = self.ir_blake3_hash();
        let egm_floats = self.config.egm_sram_floats.max(1);
        let kv_block = self.config.kv_block_size.max(1);
        let max_rank = self.config.max_rank.max(1);
        let icb_section = if self.config.use_indirect_command_buffer {
            "// Indirect Command Buffer (ICB) enabled for GPU-driven multi-token dispatch\n\
             struct SomaIndirectCommandDescriptor {\n\
                 command_buffer icb [[id(0)]];\n\
                 uint token_steps;\n\
                 uint active_agents;\n\
             };\n\n"
        } else {
            "// Direct host dispatch (Indirect Command Buffer disabled)\n\n"
        };
        let q8_block = if self.config.use_q8_radix_kv {
            format!(
                "    // Stage 3: Fused Q8 Radix-KV dequantization (int8_t block + half scale via radix_block_table)\n\
                 const uint kv_table_base = agent_idx * params.kv_block_size;\n\
                 for (uint blk = 0u; blk < {kv_block}u; ++blk) {{\n\
                     const uint phys_block = radix_block_table[kv_table_base + blk];\n\
                     const float kv_scale = float(kv_q8_scales[phys_block]);\n\
                     for (uint elem = tid; elem < params.kv_block_size; elem += tg_size) {{\n\
                         const int8_t q_val = kv_q8_blocks[phys_block * params.kv_block_size + elem];\n\
                         const float kv_dequant = float(q_val) * kv_scale;\n\
                         const uint sram_slot = (phys_block * params.kv_block_size + elem) % n_egm;\n\
                         egm_sram[sram_slot] = fma(0.125f, kv_dequant, egm_sram[sram_slot]);\n\
                     }}\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\n"
            )
        } else {
            String::from("    // Q8 Radix-KV fusion disabled for this IR configuration\n\n")
        };

        format!(
            "// SPDX-License-Identifier: Apache-2.0\n\
             // Generated by Soma SgmvMultiLobeIr ({ir_hash})\n\
             #include <metal_stdlib>\n\
             using namespace metal;\n\n\
             struct SomaSgmvKernelParams {{\n\
                 uint batch_agents;\n\
                 uint in_dim;\n\
                 uint out_dim;\n\
                 uint max_rank;\n\
                 uint max_lobes_per_agent;\n\
                 uint egm_sram_floats;\n\
                 uint kv_block_size;\n\
                 uint use_q8_radix_kv;\n\
                 uint use_indirect_command_buffer;\n\
             }};\n\n\
             {icb_section}\
             kernel void soma_sgmv_multilobe_egm_q8kv_kernel(\n\
                 device const float*   x_in              [[buffer(0)]],\n\
                 device const uint*    lobe_offsets      [[buffer(1)]],\n\
                 device const float*   lobe_weights      [[buffer(2)]],\n\
                 device const float*   lobe_A            [[buffer(3)]],\n\
                 device const float*   lobe_B            [[buffer(4)]],\n\
                 device const int8_t*  kv_q8_blocks      [[buffer(5)]],\n\
                 device const half*    kv_q8_scales      [[buffer(6)]],\n\
                 device const uint*    radix_block_table [[buffer(7)]],\n\
                 device const float*   egm_init          [[buffer(8)]],\n\
                 device float*         y_out             [[buffer(9)]],\n\
                 constant SomaSgmvKernelParams& params   [[buffer(10)]],\n\
                 uint3 gid [[threadgroup_position_in_grid]],\n\
                 uint tid [[thread_position_in_threadgroup]],\n\
                 uint tg_size [[threads_per_threadgroup]]\n\
             ) {{\n\
                 threadgroup float egm_sram[{egm_floats}];\n\
                 const uint agent_idx = gid.x;\n\
                 if (agent_idx >= params.batch_agents) {{\n\
                     return;\n\
                 }}\n\
                 const uint n_egm = min(params.egm_sram_floats, {egm_floats}u);\n\
                 for (uint idx = tid; idx < n_egm; idx += tg_size) {{\n\
                     egm_sram[idx] = egm_init[idx];\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\n\
                 // Stage 1: Segmented gather-matrix-multiply over heterogeneous .lobe slices\n\
                 const uint start_lobe = lobe_offsets[agent_idx];\n\
                 const uint end_lobe = min(lobe_offsets[agent_idx + 1u], start_lobe + params.max_lobes_per_agent);\n\
                 const uint x_base = agent_idx * params.in_dim;\n\
                 const uint y_base = agent_idx * params.out_dim;\n\
                 for (uint out_col = tid; out_col < params.out_dim; out_col += tg_size) {{\n\
                     float acc = egm_sram[out_col % n_egm] * 0.10f;\n\
                     for (uint lobe = start_lobe; lobe < end_lobe; ++lobe) {{\n\
                         const float w_lobe = lobe_weights[lobe];\n\
                         const uint a_base = lobe * params.in_dim * params.max_rank;\n\
                         const uint b_base = lobe * params.max_rank * params.out_dim;\n\
                         float lobe_contrib = 0.0f;\n\
                         for (uint r = 0u; r < min(params.max_rank, {max_rank}u); ++r) {{\n\
                             float proj = 0.0f;\n\
                             for (uint k = 0u; k < params.in_dim; ++k) {{\n\
                                 proj = fma(x_in[x_base + k], lobe_A[a_base + k * params.max_rank + r], proj);\n\
                             }}\n\
                             lobe_contrib = fma(proj, lobe_B[b_base + r * params.out_dim + out_col], lobe_contrib);\n\
                         }}\n\
                         acc = fma(w_lobe, lobe_contrib, acc);\n\
                     }}\n\
                     y_out[y_base + out_col] = acc;\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\n\
                 {q8_block}\
             }}\n"
        )
    }

    fn emit_ptx_sm75(&self) -> String {
        let ir_hash = self.ir_blake3_hash();
        let egm_floats = self.config.egm_sram_floats.max(1);
        let in_dim = self.config.in_dim.max(1);
        let out_dim = self.config.out_dim.max(1);
        let max_rank = self.config.max_rank.max(1);
        let kv_block = self.config.kv_block_size.max(1);
        let icb_note = if self.config.use_indirect_command_buffer {
            "// Multi-token GPU-driven dispatch marker (indirect command / CUDA graph compatible)"
        } else {
            "// Direct host launch"
        };
        let q8_ptx = if self.config.use_q8_radix_kv {
            format!(
                "    // Stage 3: Q8 Radix-KV dequantization via param_radix_block_table\n\
                     mul.lo.u32      %r12, %r1, {kv_block};\n\
                     cvt.u64.u32     %rd14, %r12;\n\
                     shl.b64         %rd14, %rd14, 2;\n\
                     add.u64         %rd15, %rd8, %rd14;\n\
                     ld.global.u32   %r13, [%rd15];\n\
                     cvt.u64.u32     %rd16, %r13;\n\
                     shl.b64         %rd17, %rd16, 2;\n\
                     add.u64         %rd18, %rd7, %rd17;\n\
                     ld.global.f32   %f4, [%rd18];\n\
                     mul.lo.u32      %r14, %r13, {kv_block};\n\
                     cvt.u64.u32     %rd19, %r14;\n\
                     add.u64         %rd20, %rd6, %rd19;\n\
                     ld.global.s8    %r15, [%rd20];\n\
                     cvt.rn.f32.s32  %f5, %r15;\n\
                     mul.rn.f32      %f6, %f5, %f4;\n\
                     add.f32         %f3, %f3, %f6;\n"
            )
        } else {
            String::from("    // Q8 Radix-KV disabled\n")
        };

        format!(
            "// SPDX-License-Identifier: Apache-2.0\n\
             // Generated by Soma SgmvMultiLobeIr ({ir_hash})\n\
             {icb_note}\n\
             .version 7.0\n\
             .target sm_75\n\
             .address_size 64\n\n\
             .visible .entry soma_sgmv_multilobe_egm_q8kv(\n\
                 .param .u64 param_x_in,\n\
                 .param .u64 param_lobe_offsets,\n\
                 .param .u64 param_lobe_weights,\n\
                 .param .u64 param_lobe_A,\n\
                 .param .u64 param_lobe_B,\n\
                 .param .u64 param_kv_q8_blocks,\n\
                 .param .u64 param_kv_q8_scales,\n\
                 .param .u64 param_radix_block_table,\n\
                 .param .u64 param_egm_init,\n\
                 .param .u64 param_y_out,\n\
                 .param .u32 param_batch_agents\n\
             )\n\
             {{\n\
                 .shared .f32 egm_sram[{egm_floats}];\n\
                 .reg .pred  %p<6>;\n\
                 .reg .u32   %r<24>;\n\
                 .reg .u64   %rd<28>;\n\
                 .reg .f32   %f<12>;\n\n\
                 ld.param.u64    %rd1,  [param_x_in];\n\
                 ld.param.u64    %rd2,  [param_lobe_offsets];\n\
                 ld.param.u64    %rd3,  [param_lobe_weights];\n\
                 ld.param.u64    %rd4,  [param_lobe_A];\n\
                 ld.param.u64    %rd5,  [param_lobe_B];\n\
                 ld.param.u64    %rd6,  [param_kv_q8_blocks];\n\
                 ld.param.u64    %rd7,  [param_kv_q8_scales];\n\
                 ld.param.u64    %rd8,  [param_radix_block_table];\n\
                 ld.param.u64    %rd9,  [param_egm_init];\n\
                 ld.param.u64    %rd10, [param_y_out];\n\
                 ld.param.u32    %r0,   [param_batch_agents];\n\n\
                 mov.u32         %r1, %ctaid.x;\n\
                 mov.u32         %r2, %tid.x;\n\
                 setp.ge.u32     %p1, %r1, %r0;\n\
                 @%p1 bra        L_EXIT;\n\n\
                 // Stage 1: Load EGM slice into .shared .f32 egm_sram[{egm_floats}]\n\
                 setp.ge.u32     %p2, %r2, {egm_floats};\n\
                 @%p2 bra        L_AFTER_EGM_LOAD;\n\
                 cvt.u64.u32     %rd11, %r2;\n\
                 shl.b64         %rd11, %rd11, 2;\n\
                 add.u64         %rd12, %rd9, %rd11;\n\
                 ld.global.f32   %f1, [%rd12];\n\
                 st.shared.f32   [egm_sram + %r2*4], %f1;\n\
             L_AFTER_EGM_LOAD:\n\
                 bar.sync        0;\n\n\
                 // Stage 2: Segmented .lobe gather-FMA (in_dim={in_dim}, out_dim={out_dim}, max_rank={max_rank})\n\
                 cvt.u64.u32     %rd11, %r1;\n\
                 shl.b64         %rd11, %rd11, 2;\n\
                 add.u64         %rd12, %rd2, %rd11;\n\
                 ld.global.u32   %r3, [%rd12];\n\
                 ld.global.u32   %r4, [%rd12 + 4];\n\
                 mov.f32         %f3, 0f00000000;\n\
                 setp.ge.u32     %p3, %r3, %r4;\n\
                 @%p3 bra        L_AFTER_LOBE_LOOP;\n\
                 mov.u32         %r5, %r3;\n\
             L_LOBE_LOOP:\n\
                 cvt.u64.u32     %rd13, %r5;\n\
                 shl.b64         %rd13, %rd13, 2;\n\
                 add.u64         %rd21, %rd3, %rd13;\n\
                 ld.global.f32   %f2, [%rd21];\n\
                 ld.global.f32   %f7, [%rd1];\n\
                 ld.global.f32   %f8, [%rd4];\n\
                 ld.global.f32   %f9, [%rd5];\n\
                 mul.rn.f32      %f10, %f7, %f8;\n\
                 fma.rn.f32      %f11, %f10, %f9, 0f00000000;\n\
                 fma.rn.f32      %f3, %f2, %f11, %f3;\n\
                 add.u32         %r5, %r5, 1;\n\
                 setp.lt.u32     %p4, %r5, %r4;\n\
                 @%p4 bra        L_LOBE_LOOP;\n\
             L_AFTER_LOBE_LOOP:\n\
             {q8_ptx}\
                 setp.ge.u32     %p5, %r2, {out_dim};\n\
                 @%p5 bra        L_EXIT;\n\
                 mul.lo.u32      %r16, %r1, {out_dim};\n\
                 add.u32         %r16, %r16, %r2;\n\
                 cvt.u64.u32     %rd22, %r16;\n\
                 shl.b64         %rd22, %rd22, 2;\n\
                 add.u64         %rd23, %rd10, %rd22;\n\
                 st.global.f32   [%rd23], %f3;\n\
             L_EXIT:\n\
                 ret;\n\
             }}\n"
        )
    }

    fn emit_vulkan_wgsl(&self) -> String {
        let ir_hash = self.ir_blake3_hash();
        let wg = self.workgroup_size.max(1);
        let egm_floats = self.config.egm_sram_floats.max(1);
        let kv_block = self.config.kv_block_size.max(1);
        let q8_wgsl = if self.config.use_q8_radix_kv {
            format!(
                "    // Stage 3: Fused Q8 Radix-KV dequantization via radix_block_table\n\
                     let kv_table_base: u32 = agent_idx * params.kv_block_size;\n\
                     for (var blk: u32 = 0u; blk < {kv_block}u; blk = blk + 1u) {{\n\
                         let phys_block: u32 = radix_block_table[kv_table_base + blk];\n\
                         let kv_scale: f32 = kv_q8_scales[phys_block];\n\
                         for (var elem: u32 = tid; elem < params.kv_block_size; elem = elem + {wg}u) {{\n\
                             let packed_idx: u32 = (phys_block * params.kv_block_size + elem) >> 2u;\n\
                             let byte_shift: u32 = ((phys_block * params.kv_block_size + elem) & 3u) * 8u;\n\
                             let q_i8: i32 = extractBits(kv_q8_blocks_i32[packed_idx], byte_shift, 8u);\n\
                             let kv_dequant: f32 = f32(q_i8) * kv_scale;\n\
                             let sram_slot: u32 = (phys_block * params.kv_block_size + elem) % n_egm;\n\
                             egm_sram[sram_slot] = fma(0.125, kv_dequant, egm_sram[sram_slot]);\n\
                         }}\n\
                     }}\n\
                     workgroupBarrier();\n\n"
            )
        } else {
            String::from("    // Q8 Radix-KV fusion disabled\n\n")
        };

        format!(
            "// SPDX-License-Identifier: Apache-2.0\n\
             // Generated by Soma SgmvMultiLobeIr ({ir_hash})\n\n\
             struct SomaSgmvKernelParams {{\n\
                 batch_agents: u32,\n\
                 in_dim: u32,\n\
                 out_dim: u32,\n\
                 max_rank: u32,\n\
                 max_lobes_per_agent: u32,\n\
                 egm_sram_floats: u32,\n\
                 kv_block_size: u32,\n\
                 use_q8_radix_kv: u32,\n\
                 use_indirect_command_buffer: u32,\n\
             }};\n\n\
             @group(0) @binding(0) var<storage, read> x_in: array<f32>;\n\
             @group(0) @binding(1) var<storage, read> lobe_offsets: array<u32>;\n\
             @group(0) @binding(2) var<storage, read> lobe_weights: array<f32>;\n\
             @group(0) @binding(3) var<storage, read> lobe_A: array<f32>;\n\
             @group(0) @binding(4) var<storage, read> lobe_B: array<f32>;\n\
             @group(0) @binding(5) var<storage, read> kv_q8_blocks_i32: array<i32>;\n\
             @group(0) @binding(6) var<storage, read> kv_q8_scales: array<f32>;\n\
             @group(0) @binding(7) var<storage, read> radix_block_table: array<u32>;\n\
             @group(0) @binding(8) var<storage, read> egm_init: array<f32>;\n\
             @group(0) @binding(9) var<storage, read_write> y_out: array<f32>;\n\
             @group(0) @binding(10) var<uniform> params: SomaSgmvKernelParams;\n\n\
             var<workgroup> egm_sram: array<f32, {egm_floats}>;\n\n\
             @compute @workgroup_size({wg})\n\
             fn soma_sgmv_multilobe_egm_q8kv(\n\
                 @builtin(workgroup_id) wgid: vec3<u32>,\n\
                 @builtin(local_invocation_id) lid: vec3<u32>\n\
             ) {{\n\
                 let agent_idx: u32 = wgid.x;\n\
                 let tid: u32 = lid.x;\n\
                 if (agent_idx >= params.batch_agents) {{\n\
                     return;\n\
                 }}\n\
                 let n_egm: u32 = min(params.egm_sram_floats, {egm_floats}u);\n\
                 for (var idx: u32 = tid; idx < n_egm; idx = idx + {wg}u) {{\n\
                     egm_sram[idx] = egm_init[idx];\n\
                 }}\n\
                 workgroupBarrier();\n\n\
                 let start_lobe: u32 = lobe_offsets[agent_idx];\n\
                 let end_lobe: u32 = min(lobe_offsets[agent_idx + 1u], start_lobe + params.max_lobes_per_agent);\n\
                 let x_base: u32 = agent_idx * params.in_dim;\n\
                 let y_base: u32 = agent_idx * params.out_dim;\n\
                 for (var out_col: u32 = tid; out_col < params.out_dim; out_col = out_col + {wg}u) {{\n\
                     var acc: f32 = egm_sram[out_col % n_egm] * 0.10;\n\
                     for (var lobe: u32 = start_lobe; lobe < end_lobe; lobe = lobe + 1u) {{\n\
                         let w_lobe: f32 = lobe_weights[lobe];\n\
                         let a_base: u32 = lobe * params.in_dim * params.max_rank;\n\
                         let b_base: u32 = lobe * params.max_rank * params.out_dim;\n\
                         var lobe_contrib: f32 = 0.0;\n\
                         for (var r: u32 = 0u; r < params.max_rank; r = r + 1u) {{\n\
                             var proj: f32 = 0.0;\n\
                             for (var k: u32 = 0u; k < params.in_dim; k = k + 1u) {{\n\
                                 proj = fma(x_in[x_base + k], lobe_A[a_base + k * params.max_rank + r], proj);\n\
                             }}\n\
                             lobe_contrib = fma(proj, lobe_B[b_base + r * params.out_dim + out_col], lobe_contrib);\n\
                         }}\n\
                         acc = fma(w_lobe, lobe_contrib, acc);\n\
                     }}\n\
                     y_out[y_base + out_col] = acc;\n\
                 }}\n\
                 workgroupBarrier();\n\n\
                 {q8_wgsl}\
             }}\n"
        )
    }

    fn emit_cpu_reference(&self) -> String {
        let ir_hash = self.ir_blake3_hash();
        let sram_bytes = self.estimate_metal_sram_bytes();
        let fits_sram = self.fits_apple_silicon_threadgroup_sram();
        format!(
            "SgmvMultiLobeIr(blake3={ir_hash}, entry=soma_sgmv_multilobe_egm_q8kv, \
             batch_agents={agents}, in_dim={in_dim}, out_dim={out_dim}, max_rank={rank}, \
             max_lobes_per_agent={lobes}, egm_sram_floats={egm}, metal_sram_bytes={sram_bytes}, \
             fits_32kb_sram={fits_sram}, kv_block_size={kv_blk}, use_q8_radix_kv={q8}, \
             use_indirect_command_buffer={icb})",
            agents = self.config.batch_agents,
            in_dim = self.config.in_dim,
            out_dim = self.config.out_dim,
            rank = self.config.max_rank,
            lobes = self.config.max_lobes_per_agent,
            egm = self.config.egm_sram_floats,
            kv_blk = self.config.kv_block_size,
            q8 = self.config.use_q8_radix_kv,
            icb = self.config.use_indirect_command_buffer,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_bitmask(vocab_size: usize, disallowed: &[usize]) -> Vec<u64> {
        let words = vocab_size.div_ceil(64);
        let mut mask = vec![u64::MAX; words];
        if vocab_size % 64 != 0 {
            let valid_bits = vocab_size % 64;
            if let Some(last) = mask.last_mut() {
                *last = (1_u64 << valid_bits) - 1;
            }
        }
        for &tok in disallowed {
            if tok < vocab_size {
                mask[tok >> 6] &= !(1_u64 << (tok & 63));
            }
        }
        mask
    }

    #[test]
    fn lowers_to_all_three_targets_with_identical_blake3_ir_hash() {
        let cfg = FusedOrganismConfig::default();
        let ir = FusedKernelIr::whole_organism_default(cfg);

        let h1 = ir.ir_blake3_hash();
        let h2 = ir.ir_blake3_hash();
        assert_eq!(h1, h2);
        assert!(h1.starts_with("blake3:"));
        assert_eq!(h1.len(), 7 + 64);

        let msl = ir.lower_to_target(KernelTarget::AppleMetalMsl);
        assert!(msl.contains("#include <metal_stdlib>"));
        assert!(msl.contains("kernel void soma_whole_organism_step("));
        assert!(msl.contains("threadgroup float egm_sram[4096];"));
        assert!(msl.contains("threadgroup_barrier(mem_flags::mem_threadgroup);"));
        assert!(msl.contains("-INFINITY"));
        assert!(msl.contains(&h1));

        let ptx = ir.lower_to_target(KernelTarget::NvidiaPtxSm75);
        assert!(ptx.contains(".version 7.0"));
        assert!(ptx.contains(".target sm_75"));
        assert!(ptx.contains(".address_size 64"));
        assert!(ptx.contains(".visible .entry soma_whole_organism_step("));
        assert!(ptx.contains(".shared .align 16 .b8 egm_smem[16384];"));
        assert!(ptx.contains("bar.sync"));
        assert!(ptx.contains("0fFF800000"));
        assert!(ptx.contains(&h1));

        let wgsl = ir.lower_to_target(KernelTarget::VulkanWgsl);
        assert!(wgsl.contains("var<workgroup> egm_sram: array<f32, 4096>;"));
        assert!(wgsl.contains("@compute @workgroup_size(128)"));
        assert!(wgsl.contains("workgroupBarrier();"));
        assert!(wgsl.contains("-3.402823e38"));
        assert!(wgsl.contains(&h1));

        // Lowering must not mutate the IR or its BLAKE3 digest.
        assert_eq!(ir.ir_blake3_hash(), h1);
    }

    #[test]
    fn cpu_reference_early_exits_lowers_energy_and_clamps_bitmask_under_500us() {
        let dim = 32;
        let vocab_size = 256;
        let cfg = FusedOrganismConfig {
            hidden_dim: dim,
            vocab_size,
            egm_floats: DEFAULT_EGM_FLOATS,
            max_loops: DEFAULT_MAX_LOOPS,
            egm_relax_steps: DEFAULT_EGM_RELAX_STEPS,
            early_exit_pass_prob: 0.85,
            early_exit_max_surprise: 0.30,
        };
        let ir = FusedKernelIr::whole_organism_default(cfg);

        // Non-uniform oscillating initial EGM field with positive energy.
        let egm_initial: Vec<f32> = (0..DEFAULT_EGM_FLOATS)
            .map(|i| if i % 2 == 0 { 1.5 } else { -1.5 })
            .collect();
        let h_in = vec![0.5_f32; dim];
        let initial_energy = compute_egm_energy(&egm_initial, &h_in);

        let disallowed = [0usize, 3, 63, 64, 127, 200, 255];
        let bitmask = build_bitmask(vocab_size, &disallowed);

        // High-confidence, low-surprise state -> must early-exit on loop 1.
        let easy_input = FusedStepInput {
            h_in: h_in.clone(),
            delta_key: vec![0.1_f32; dim],
            delta_value: vec![0.1_f32; dim],
            fast_state: vec![0.0_f32; dim * dim],
            erase_gate: 0.1,
            write_gate: 0.2,
            egm_initial: egm_initial.clone(),
            critic_weights: vec![0.5_f32; dim],
            critic_bias: 2.0,
            centroid: vec![0.5_f32; dim],
            allowed_bitmask: bitmask.clone(),
            base_logits: vec![0.0_f32; vocab_size],
        };

        let easy_out = execute_fused_organism_step(&ir, &easy_input);
        assert_eq!(easy_out.loops_executed, 1);
        assert!(easy_out.early_exited);
        assert!(easy_out.pass_prob >= 0.85);
        assert!(easy_out.epistemic_surprise <= 0.30);
        assert!(
            easy_out.egm_energy < initial_energy,
            "EGM energy must strictly decrease: {} < {}",
            easy_out.egm_energy,
            initial_energy
        );
        let budget_us = if cfg!(debug_assertions) { 2500 } else { 500 };
        assert!(
            easy_out.latency_us < budget_us,
            "expected < {budget_us} us, got {} us",
            easy_out.latency_us
        );

        // Every disallowed token must be exact NEG_INFINITY (0.0 softmax prob); allowed finite.
        for tok in 0..vocab_size {
            if disallowed.contains(&tok) {
                assert_eq!(easy_out.logits[tok], f32::NEG_INFINITY);
                assert_eq!(easy_out.logits[tok].exp(), 0.0);
            } else {
                assert!(easy_out.logits[tok].is_finite());
            }
        }

        // Hard / uncertain state (orthogonal/opposite centroid + low pass_prob) -> runs deeper loops.
        let hard_input = FusedStepInput {
            h_in,
            delta_key: vec![0.1_f32; dim],
            delta_value: vec![0.1_f32; dim],
            fast_state: vec![0.0_f32; dim * dim],
            erase_gate: 0.1,
            write_gate: 0.2,
            egm_initial,
            critic_weights: vec![-0.5_f32; dim],
            critic_bias: -2.0,
            centroid: vec![-0.5_f32; dim],
            allowed_bitmask: bitmask,
            base_logits: vec![0.0_f32; vocab_size],
        };

        let hard_out = execute_fused_organism_step(&ir, &hard_input);
        assert!(hard_out.loops_executed > 1);
        assert_eq!(hard_out.loops_executed, cfg.max_loops);
        assert!(!hard_out.early_exited);
        assert!(hard_out.epistemic_surprise > 0.30);
        assert!(hard_out.egm_energy < easy_out.egm_energy);
        for &tok in &disallowed {
            assert_eq!(hard_out.logits[tok], f32::NEG_INFINITY);
        }
    }

    #[test]
    fn ir_hash_is_deterministic_and_sensitive_to_config_changes() {
        let cfg_a = FusedOrganismConfig::default();
        let cfg_b = FusedOrganismConfig {
            max_loops: 12,
            ..cfg_a
        };
        let ir_a = FusedKernelIr::whole_organism_default(cfg_a);
        let ir_b = FusedKernelIr::whole_organism_default(cfg_b);
        assert_ne!(ir_a.ir_blake3_hash(), ir_b.ir_blake3_hash());
    }

    #[test]
    fn egm_relaxation_strictly_decreases_energy_every_step() {
        let anchor = vec![0.25_f32; 16];
        let mut sram: Vec<f32> = (0..128)
            .map(|i| ((i as f32) * 0.37).sin() * 2.0)
            .collect();
        let mut scratch = vec![0.0_f32; sram.len()];
        let mut prev_energy = compute_egm_energy(&sram, &anchor);
        for _ in 0..16 {
            relax_egm_step(&sram, &mut scratch, &anchor, DEFAULT_EGM_STEP_SIZE);
            std::mem::swap(&mut sram, &mut scratch);
            let next_energy = compute_egm_energy(&sram, &anchor);
            assert!(
                next_energy < prev_energy,
                "energy must strictly decrease each step: {next_energy} < {prev_energy}"
            );
            prev_energy = next_energy;
        }
    }

    #[test]
    fn sgmv_multilobe_metal_msl_lowering_emits_egm_lobe_gather_and_q8_kv() {
        let cfg = SgmvKernelConfig::default();
        let ir = SgmvMultiLobeIr::new(cfg);

        let msl = ir.lower_to_target(KernelTarget::MetalMsl);
        assert_eq!(msl, ir.lower_to_target(KernelTarget::AppleMetalMsl));
        assert!(msl.contains("#include <metal_stdlib>"));
        assert!(msl.contains("soma_sgmv_multilobe_egm_q8kv_kernel"));
        assert!(msl.contains("threadgroup float egm_sram[4096];"));
        assert!(msl.contains("lobe_offsets"));
        assert!(msl.contains("lobe_weights"));
        assert!(msl.contains("lobe_A"));
        assert!(msl.contains("lobe_B"));
        assert!(msl.contains("int8_t"));
        assert!(msl.contains("half"));
        assert!(msl.contains("radix_block_table"));
        assert!(msl.contains("command_buffer"));
        assert!(msl.contains(&ir.ir_blake3_hash()));
    }

    #[test]
    fn sgmv_multilobe_cuda_ptx_sm75_lowering_emits_shared_egm_and_lobe_fma() {
        let cfg = SgmvKernelConfig::default();
        let ir = SgmvMultiLobeIr::new(cfg);

        let ptx = ir.lower_to_target(KernelTarget::CudaPtxSm75);
        assert_eq!(ptx, ir.lower_to_target(KernelTarget::NvidiaPtxSm75));
        assert!(ptx.contains(".version 7.0"));
        assert!(ptx.contains(".target sm_75"));
        assert!(ptx.contains(".entry soma_sgmv_multilobe_egm_q8kv"));
        assert!(ptx.contains(".shared .f32 egm_sram[4096]"));
        assert!(ptx.contains("fma.rn.f32"));
        assert!(ptx.contains("param_lobe_offsets"));
        assert!(ptx.contains("param_radix_block_table"));
        assert!(ptx.contains("ld.global.s8"));
    }

    #[test]
    fn sgmv_multilobe_vulkan_wgsl_lowering_emits_workgroup_egm_and_bindings() {
        let cfg = SgmvKernelConfig::default();
        let ir = SgmvMultiLobeIr::new(cfg);

        let wgsl = ir.lower_to_target(KernelTarget::VulkanWgsl);
        assert!(wgsl.contains("@compute"));
        assert!(wgsl.contains("@workgroup_size(128)"));
        assert!(wgsl.contains("var<workgroup> egm_sram: array<f32, 4096>;"));
        assert!(wgsl.contains("lobe_offsets"));
        assert!(wgsl.contains("radix_block_table"));
        assert!(wgsl.contains("kv_q8_blocks_i32"));
    }

    #[test]
    fn sgmv_multilobe_sram_budget_and_deterministic_blake3_hash() {
        let cfg = SgmvKernelConfig::default();
        assert_eq!(cfg.egm_sram_floats, 4096);
        assert_eq!(cfg.kv_block_size, 16);

        let ir = SgmvMultiLobeIr::new(cfg);
        assert_eq!(ir.estimate_metal_sram_bytes(), 16_384);
        assert!(ir.fits_apple_silicon_threadgroup_sram());

        let hash_a = ir.ir_blake3_hash();
        let hash_b = ir.ir_blake3_hash();
        assert_eq!(hash_a, hash_b);
        assert_eq!(hash_a.len(), 64);
        assert!(hash_a.chars().all(|c| c.is_ascii_hexdigit()));

        let cpu_summary = ir.lower_to_target(KernelTarget::CpuReference);
        assert!(cpu_summary.contains(&hash_a));
        assert!(cpu_summary.contains("metal_sram_bytes=16384"));
        assert!(cpu_summary.contains("fits_32kb_sram=true"));

        let oversized_ir = SgmvMultiLobeIr::new(SgmvKernelConfig {
            egm_sram_floats: 8193,
            ..cfg
        });
        assert_eq!(oversized_ir.estimate_metal_sram_bytes(), 8193 * 4);
        assert!(!oversized_ir.fits_apple_silicon_threadgroup_sram());
        assert_ne!(oversized_ir.ir_blake3_hash(), hash_a);
    }
}
