// SPDX-License-Identifier: Apache-2.0
//! Hardware-agnostic inference spine and Tier-2 craft paging backend trait.
//!
//! `no_std` over `alloc`, zero external dependencies, deterministic memory
//! planning across discrete CUDA GPUs (Turing `sm_75` through Ada `sm_89`),
//! Apple Silicon unified memory, and CPU fallback targets.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

/// Default organ slot granularity in megabytes used when sizing the Tier-2
/// resident craft arena.
const ORGAN_SLOT_MB: usize = 16;

/// Opaque handle to a paged Tier-2 craft/organ resident in the device arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CraftHandle {
    pub slot_id: u32,
    pub hash_prefix: [u8; 8],
    pub byte_len: usize,
}

/// Errors returned by [`SpineBackend`] operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackendError {
    OutOfVram {
        requested_bytes: usize,
        available_bytes: usize,
    },
    InvalidCraft(String),
    InvalidLayer(usize),
    ShapeMismatch {
        expected: usize,
        got: usize,
    },
    UnsupportedPrecision,
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfVram {
                requested_bytes,
                available_bytes,
            } => write!(
                f,
                "out of device memory: requested {requested_bytes} bytes, available {available_bytes} bytes"
            ),
            Self::InvalidCraft(reason) => write!(f, "invalid craft payload: {reason}"),
            Self::InvalidLayer(layer) => write!(f, "invalid layer index: {layer}"),
            Self::ShapeMismatch { expected, got } => {
                write!(f, "tensor shape mismatch: expected {expected}, got {got}")
            }
            Self::UnsupportedPrecision => {
                write!(f, "weight precision unsupported by target compute architecture")
            }
        }
    }
}

impl core::error::Error for BackendError {}

/// Supported compute target architectures for spine execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeArch {
    AppleMetalUnified,
    /// RTX 2060/2080 — FP16 + INT4, no native BF16/FP8.
    CudaSm75Turing,
    /// RTX 3060/3070/3080 — FP16/BF16 + INT4.
    CudaSm86Ampere,
    /// RTX 40-series.
    CudaSm89Ada,
    CpuFallback,
}

/// Quantization and activation precision mode selected for spine weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightPrecision {
    /// Universal `sm_75+` / Metal INT4 weights with FP16 activations.
    Int4Fp16,
    Int4Bf16,
    Fp8E4M3,
}

/// Deterministic device memory budget and capability profile for a [`SpineBackend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceProfile {
    pub arch: ComputeArch,
    pub vram_mb: usize,
    pub unified_memory: bool,
    pub bandwidth_gb_s: u32,
    pub precision: WeightPrecision,
    pub spine_budget_mb: usize,
    pub kv_budget_mb: usize,
    pub organ_arena_mb: usize,
    pub organ_arena_slots: usize,
    pub egm_sm_resident: bool,
    pub headroom_mb: usize,
}

impl DeviceProfile {
    /// Build a bounded, deterministic memory and precision plan for `arch` and
    /// total capacity `vram_mb`.
    ///
    /// Guarantees:
    /// - `CudaSm75Turing` always selects [`WeightPrecision::Int4Fp16`] (never
    ///   requiring BF16/FP8).
    /// - `egm_sm_resident` is `true` because the 16 KiB EGM fits inside CUDA SM
    ///   shared memory and Apple Silicon L1/threadgroup memory.
    /// - `spine_budget_mb + kv_budget_mb + organ_arena_mb + headroom_mb <= vram_mb`.
    pub fn auto_plan(arch: ComputeArch, vram_mb: usize) -> Self {
        let unified_memory = matches!(
            arch,
            ComputeArch::AppleMetalUnified | ComputeArch::CpuFallback
        );

        let bandwidth_gb_s = match arch {
            ComputeArch::AppleMetalUnified => {
                if vram_mb >= 131_072 {
                    819
                } else if vram_mb >= 49_152 {
                    400
                } else {
                    150
                }
            }
            ComputeArch::CudaSm75Turing => 448,
            ComputeArch::CudaSm86Ampere => {
                if vram_mb >= 20_480 {
                    936
                } else {
                    448
                }
            }
            ComputeArch::CudaSm89Ada => {
                if vram_mb >= 20_480 {
                    1008
                } else {
                    504
                }
            }
            ComputeArch::CpuFallback => 64,
        };

        let precision = match arch {
            ComputeArch::CudaSm75Turing
            | ComputeArch::AppleMetalUnified
            | ComputeArch::CpuFallback => WeightPrecision::Int4Fp16,
            ComputeArch::CudaSm86Ampere => WeightPrecision::Int4Bf16,
            ComputeArch::CudaSm89Ada => WeightPrecision::Fp8E4M3,
        };

        let headroom_mb = if unified_memory {
            if vram_mb >= 1024 {
                (vram_mb / 8).max(512).min(vram_mb)
            } else {
                vram_mb / 4
            }
        } else if vram_mb >= 512 {
            (vram_mb / 16).max(512).min(vram_mb)
        } else {
            vram_mb / 4
        };

        let usable_mb = vram_mb.saturating_sub(headroom_mb);

        let raw_arena_mb = if unified_memory {
            (usable_mb / 12).min(16_384)
        } else {
            usable_mb / 60
        };
        let aligned_arena_mb = (raw_arena_mb / ORGAN_SLOT_MB) * ORGAN_SLOT_MB;
        let organ_arena_mb = if aligned_arena_mb > 0 {
            aligned_arena_mb.min(usable_mb)
        } else if usable_mb >= ORGAN_SLOT_MB {
            ORGAN_SLOT_MB
        } else {
            0
        };
        let organ_arena_slots = organ_arena_mb / ORGAN_SLOT_MB;

        let spine_and_kv_mb = usable_mb.saturating_sub(organ_arena_mb);
        let spine_budget_mb = (spine_and_kv_mb * 65) / 100;
        let kv_budget_mb = spine_and_kv_mb.saturating_sub(spine_budget_mb);

        Self {
            arch,
            vram_mb,
            unified_memory,
            bandwidth_gb_s,
            precision,
            spine_budget_mb,
            kv_budget_mb,
            organ_arena_mb,
            organ_arena_slots,
            egm_sm_resident: true,
            headroom_mb,
        }
    }
}

/// Per-sequence routing tag carried through batched spine execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchSequenceTag {
    pub agent_id: u32,
    pub craft_handles: Vec<CraftHandle>,
    pub egm_id: u32,
    pub fast_weight_slot: u32,
}

/// Hardware execution backend for a Soma spine and its paged Tier-2 crafts.
pub trait SpineBackend: Send + Sync {
    type Tensor;

    fn profile(&self) -> &DeviceProfile;

    fn forward_with_tap(
        &mut self,
        tokens: &[u32],
        tap_layer: usize,
        active_crafts: &[CraftHandle],
        fast_weight_delta: Option<&Self::Tensor>,
    ) -> Result<(Self::Tensor, Self::Tensor), BackendError>;

    fn apply_logit_clamps(
        &self,
        logits: &mut Self::Tensor,
        allowed_token_bitset: &[u64],
        egm_bias: Option<&Self::Tensor>,
    ) -> Result<(), BackendError>;

    fn page_craft(&mut self, craft_bytes: &[u8]) -> Result<CraftHandle, BackendError>;

    fn evict_craft(&mut self, handle: CraftHandle) -> Result<(), BackendError>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    struct DummyBackend {
        profile: DeviceProfile,
        next_slot: u32,
        used_bytes: usize,
    }

    impl DummyBackend {
        fn new(profile: DeviceProfile) -> Self {
            Self {
                profile,
                next_slot: 0,
                used_bytes: 0,
            }
        }
    }

    impl SpineBackend for DummyBackend {
        type Tensor = Vec<f32>;

        fn profile(&self) -> &DeviceProfile {
            &self.profile
        }

        fn forward_with_tap(
            &mut self,
            tokens: &[u32],
            tap_layer: usize,
            _active_crafts: &[CraftHandle],
            _fast_weight_delta: Option<&Self::Tensor>,
        ) -> Result<(Self::Tensor, Self::Tensor), BackendError> {
            if tap_layer >= 32 {
                return Err(BackendError::InvalidLayer(tap_layer));
            }
            let logits = vec![0.0; tokens.len().max(1) * 4];
            let hidden = vec![1.0; 8];
            Ok((logits, hidden))
        }

        fn apply_logit_clamps(
            &self,
            logits: &mut Self::Tensor,
            allowed_token_bitset: &[u64],
            egm_bias: Option<&Self::Tensor>,
        ) -> Result<(), BackendError> {
            if let Some(bias) = egm_bias {
                if bias.len() != logits.len() {
                    return Err(BackendError::ShapeMismatch {
                        expected: logits.len(),
                        got: bias.len(),
                    });
                }
                for (l, b) in logits.iter_mut().zip(bias.iter()) {
                    *l += *b;
                }
            }
            for (idx, val) in logits.iter_mut().enumerate() {
                let word = idx / 64;
                let bit = idx % 64;
                let allowed = allowed_token_bitset
                    .get(word)
                    .is_some_and(|w| ((w >> bit) & 1) == 1);
                if !allowed {
                    *val = f32::NEG_INFINITY;
                }
            }
            Ok(())
        }

        fn page_craft(&mut self, craft_bytes: &[u8]) -> Result<CraftHandle, BackendError> {
            if craft_bytes.is_empty() {
                return Err(BackendError::InvalidCraft(String::from("empty craft")));
            }
            let capacity = self.profile.organ_arena_mb * 1024 * 1024;
            if self.used_bytes + craft_bytes.len() > capacity {
                return Err(BackendError::OutOfVram {
                    requested_bytes: craft_bytes.len(),
                    available_bytes: capacity.saturating_sub(self.used_bytes),
                });
            }
            let mut hash_prefix = [0u8; 8];
            for (dst, src) in hash_prefix.iter_mut().zip(craft_bytes.iter()) {
                *dst = *src;
            }
            let handle = CraftHandle {
                slot_id: self.next_slot,
                hash_prefix,
                byte_len: craft_bytes.len(),
            };
            self.next_slot += 1;
            self.used_bytes += craft_bytes.len();
            Ok(handle)
        }

        fn evict_craft(&mut self, handle: CraftHandle) -> Result<(), BackendError> {
            self.used_bytes = self.used_bytes.saturating_sub(handle.byte_len);
            Ok(())
        }
    }

    #[test]
    fn turing_8gb_auto_plan_uses_int4_fp16_and_leaves_headroom() {
        let profile = DeviceProfile::auto_plan(ComputeArch::CudaSm75Turing, 8192);
        assert_eq!(profile.arch, ComputeArch::CudaSm75Turing);
        assert!(!profile.unified_memory);
        assert_eq!(profile.precision, WeightPrecision::Int4Fp16);
        assert!(profile.egm_sm_resident);
        assert!(profile.headroom_mb >= 512);
        assert_eq!(profile.organ_arena_mb, 128);
        assert_eq!(profile.organ_arena_slots, 8);

        let total = profile.spine_budget_mb
            + profile.kv_budget_mb
            + profile.organ_arena_mb
            + profile.headroom_mb;
        assert!(total <= 8192);
        assert!(profile.spine_budget_mb > 0);
        assert!(profile.kv_budget_mb > 0);
    }

    #[test]
    fn apple_m5_ultra_256gb_auto_plan_unified_zero_copy_headroom() {
        let profile = DeviceProfile::auto_plan(ComputeArch::AppleMetalUnified, 262_144);
        assert_eq!(profile.arch, ComputeArch::AppleMetalUnified);
        assert!(profile.unified_memory);
        assert_eq!(profile.precision, WeightPrecision::Int4Fp16);
        assert!(profile.egm_sm_resident);
        assert!(profile.headroom_mb >= 16_384);
        assert!(profile.organ_arena_mb >= 4096);
        assert!(profile.organ_arena_slots >= 256);

        let total = profile.spine_budget_mb
            + profile.kv_budget_mb
            + profile.organ_arena_mb
            + profile.headroom_mb;
        assert!(total <= 262_144);
        assert!(profile.spine_budget_mb > 0);
        assert!(profile.kv_budget_mb > 0);
    }

    #[test]
    fn spine_backend_trait_paging_and_clamps() {
        let profile = DeviceProfile::auto_plan(ComputeArch::CudaSm86Ampere, 8192);
        assert_eq!(profile.precision, WeightPrecision::Int4Bf16);

        let mut backend = DummyBackend::new(profile);
        let handle = backend.page_craft(&[1, 2, 3, 4]).unwrap();
        let tag = BatchSequenceTag {
            agent_id: 7,
            craft_handles: vec![handle],
            egm_id: 1,
            fast_weight_slot: 0,
        };
        assert_eq!(tag.craft_handles[0], handle);

        let (mut logits, hidden) = backend
            .forward_with_tap(&[10, 20], 4, &tag.craft_handles, None)
            .unwrap();
        assert_eq!(hidden.len(), 8);
        backend
            .apply_logit_clamps(&mut logits, &[0b0101], None)
            .unwrap();
        assert!(logits[0].is_finite());
        assert!(logits[1].is_infinite());
        assert!(logits[2].is_finite());

        backend.evict_craft(handle).unwrap();
    }
}
