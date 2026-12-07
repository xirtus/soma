// SPDX-License-Identifier: Apache-2.0
//! Legacy NVIDIA `sm_75+` (`compute_75`) CUDA Spine Backend & PTX Kernel Templates.
//!
//! Pure-Rust implementation that compiles and executes deterministically on
//! macOS and Linux without requiring an installed CUDA Toolkit, while embedding
//! valid PTX 7.0 (`.target sm_75`, Turing-through-Ada forward-compatible) kernel
//! sources and modeling:
//! - A `cuMemHostAlloc` pinned host staging pool (2–4 GiB system RAM).
//! - A fixed-size VRAM Organ Arena (e.g., 128 MiB / 8 slots on an 8 GiB
//!   RTX 2080/3070) with bounded LRU eviction.
//! - Two alternating async DMA/compute stream buffers (`StreamSlot::Compute`
//!   and `StreamSlot::PrefetchCopy`) so prefetching the next predicted
//!   `.craft` overlaps with spine forward execution.
//! - An SM-resident `16 KiB` shared-memory EGM relaxation solver and in-device
//!   `u64` FSM bitmask logit clamping (`-inf` barrier for disallowed tokens).

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};

use soma_core::backend::{
    BackendError, ComputeArch, CraftHandle, DeviceProfile, SpineBackend, WeightPrecision,
};
use soma_core::blake3;

/// Size in bytes of the SM-resident shared-memory EGM relaxation buffer (`16 KiB`),
/// fitting inside a single CUDA SM's `48–100 KiB` shared memory.
pub const EGM_SMEM_BYTES: usize = 16_384;

/// Maximum `f32` nodes stored in the `16 KiB` SM-resident EGM workspace.
pub const EGM_SMEM_MAX_F32_NODES: usize = EGM_SMEM_BYTES / core::mem::size_of::<f32>();

/// Default `cuMemHostAlloc` pinned host staging pool size (`2 GiB`).
pub const DEFAULT_PINNED_HOST_POOL_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// Minimum recommended `cuMemHostAlloc` pinned host staging pool (`2 GiB`).
pub const MIN_RECOMMENDED_PINNED_HOST_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// Maximum recommended `cuMemHostAlloc` pinned host staging pool (`4 GiB`).
pub const MAX_RECOMMENDED_PINNED_HOST_BYTES: usize = 4 * 1024 * 1024 * 1024;

/// Default transformer spine layer count modeled by [`CudaSm75Backend`].
pub const DEFAULT_SPINE_LAYERS: usize = 32;

/// Valid PTX 7.0 (`.target sm_75`, forward-compatible with `sm_86` Ampere and
/// `sm_89` Ada) kernel template for the SM shared-memory `16 KiB` EGM
/// relaxation solver.
pub const PTX_EGM_SM_SOLVER_SM75: &str = r#"// SPDX-License-Identifier: Apache-2.0
.version 7.0
.target sm_75
.address_size 64

.visible .entry egm_sm_relax_solve(
    .param .u64 param_egm_state,
    .param .u64 param_bias_out,
    .param .u32 param_num_nodes,
    .param .u32 param_num_iters,
    .param .f32 param_damping
)
{
    .shared .align 16 .b8 egm_smem[16384];
    .reg .pred  %p<6>;
    .reg .u32   %r<18>;
    .reg .u64   %rd<12>;
    .reg .f32   %f<12>;

    ld.param.u64    %rd1, [param_egm_state];
    ld.param.u64    %rd2, [param_bias_out];
    ld.param.u32    %r1,  [param_num_nodes];
    ld.param.u32    %r2,  [param_num_iters];
    ld.param.f32    %f1,  [param_damping];

    cvta.to.global.u64  %rd3, %rd1;
    cvta.to.global.u64  %rd4, %rd2;
    mov.u32         %r3, %tid.x;
    mov.u32         %r4, %ntid.x;
    mov.u32         %r5, egm_smem;

    // Clamp node count to 4096 floats (16384 bytes) for SM residency.
    min.u32         %r6, %r1, 4096;

    // Cooperative global -> SM shared-memory stage.
    mov.u32         %r7, %r3;
LOAD_LOOP:
    setp.ge.u32     %p1, %r7, %r6;
    @%p1 bra        LOAD_DONE;
    mul.wide.u32    %rd5, %r7, 4;
    add.u64         %rd6, %rd3, %rd5;
    ld.global.f32   %f2, [%rd6];
    shl.b32         %r8, %r7, 2;
    add.u32         %r9, %r5, %r8;
    st.shared.f32   [%r9], %f2;
    add.u32         %r7, %r7, %r4;
    bra             LOAD_LOOP;

LOAD_DONE:
    bar.sync        0;
    mov.f32         %f3, 0f3F800000;
    sub.f32         %f4, %f3, %f1;
    mov.f32         %f5, 0f3F000000;
    mov.u32         %r10, 0;

RELAX_ITER:
    setp.ge.u32     %p2, %r10, %r2;
    @%p2 bra        RELAX_DONE;
    mov.u32         %r11, %r3;

NODE_LOOP:
    setp.ge.u32     %p3, %r11, %r6;
    @%p3 bra        NODE_SYNC;

    // Neighbor indices (bounded wrap-free clamping).
    setp.eq.u32     %p4, %r11, 0;
    sub.u32         %r12, %r11, 1;
    selp.u32        %r12, 0, %r12, %p4;
    add.u32         %r13, %r11, 1;
    setp.ge.u32     %p5, %r13, %r6;
    sub.u32         %r14, %r6, 1;
    selp.u32        %r13, %r14, %r13, %p5;

    shl.b32         %r15, %r12, 2;
    add.u32         %r15, %r5, %r15;
    ld.shared.f32   %f6, [%r15];

    shl.b32         %r16, %r13, 2;
    add.u32         %r16, %r5, %r16;
    ld.shared.f32   %f7, [%r16];

    shl.b32         %r17, %r11, 2;
    add.u32         %r17, %r5, %r17;
    ld.shared.f32   %f8, [%r17];

    add.f32         %f9, %f6, %f7;
    mul.f32         %f9, %f9, %f5;
    mul.f32         %f10, %f8, %f4;
    fma.rn.f32      %f11, %f9, %f1, %f10;
    st.shared.f32   [%r17], %f11;

    add.u32         %r11, %r11, %r4;
    bra             NODE_LOOP;

NODE_SYNC:
    bar.sync        0;
    add.u32         %r10, %r10, 1;
    bra             RELAX_ITER;

RELAX_DONE:
    mov.u32         %r7, %r3;
STORE_LOOP:
    setp.ge.u32     %p1, %r7, %r6;
    @%p1 bra        DONE;
    shl.b32         %r8, %r7, 2;
    add.u32         %r9, %r5, %r8;
    ld.shared.f32   %f2, [%r9];
    mul.wide.u32    %rd5, %r7, 4;
    add.u64         %rd7, %rd4, %rd5;
    st.global.f32   [%rd7], %f2;
    add.u32         %r7, %r7, %r4;
    bra             STORE_LOOP;

DONE:
    ret;
}
"#;

/// Valid PTX 7.0 (`.target sm_75`, forward-compatible with `sm_86` and `sm_89`)
/// kernel module applying `u64` allowed-token bitmasks directly to FP32 and FP16
/// logits in-device (`-inf` for disallowed bits), with optional additive EGM bias.
pub const PTX_FSM_BITMASK_CLAMP_SM75: &str = r#"// SPDX-License-Identifier: Apache-2.0
.version 7.0
.target sm_75
.address_size 64

.visible .entry fsm_bitmask_clamp_f32(
    .param .u64 param_logits,
    .param .u64 param_bitmask,
    .param .u64 param_egm_bias,
    .param .u32 param_vocab_size
)
{
    .reg .pred  %p<4>;
    .reg .u32   %r<8>;
    .reg .u64   %rd<12>;
    .reg .f32   %f<4>;

    ld.param.u64    %rd1, [param_logits];
    ld.param.u64    %rd2, [param_bitmask];
    ld.param.u64    %rd3, [param_egm_bias];
    ld.param.u32    %r1,  [param_vocab_size];

    mov.u32         %r2, %ctaid.x;
    mov.u32         %r3, %ntid.x;
    mov.u32         %r4, %tid.x;
    mad.lo.u32      %r5, %r2, %r3, %r4;

    setp.ge.u32     %p1, %r5, %r1;
    @%p1 bra        DONE_F32;

    cvta.to.global.u64  %rd4, %rd1;
    cvta.to.global.u64  %rd5, %rd2;

    // word = tid >> 6; bit = tid & 63
    shr.u32         %r6, %r5, 6;
    and.b32         %r7, %r5, 63;
    mul.wide.u32    %rd6, %r6, 8;
    add.u64         %rd7, %rd5, %rd6;
    ld.global.u64   %rd8, [%rd7];
    shr.u64         %rd9, %rd8, %r7;
    and.b64         %rd10, %rd9, 1;
    setp.eq.u64     %p2, %rd10, 0;

    mul.wide.u32    %rd11, %r5, 4;
    add.u64         %rd4, %rd4, %rd11;

    @%p2 bra        MASK_OUT_F32;

    setp.eq.u64     %p3, %rd3, 0;
    @%p3 bra        DONE_F32;
    cvta.to.global.u64  %rd6, %rd3;
    add.u64         %rd6, %rd6, %rd11;
    ld.global.f32   %f1, [%rd4];
    ld.global.f32   %f2, [%rd6];
    add.f32         %f3, %f1, %f2;
    st.global.f32   [%rd4], %f3;
    bra             DONE_F32;

MASK_OUT_F32:
    mov.f32         %f1, 0fFF800000;
    st.global.f32   [%rd4], %f1;

DONE_F32:
    ret;
}

.visible .entry fsm_bitmask_clamp_f16(
    .param .u64 param_logits_f16,
    .param .u64 param_bitmask,
    .param .u64 param_egm_bias_f16,
    .param .u32 param_vocab_size
)
{
    .reg .pred  %p<4>;
    .reg .u16   %h<4>;
    .reg .u32   %r<8>;
    .reg .u64   %rd<12>;
    .reg .f32   %f<4>;

    ld.param.u64    %rd1, [param_logits_f16];
    ld.param.u64    %rd2, [param_bitmask];
    ld.param.u64    %rd3, [param_egm_bias_f16];
    ld.param.u32    %r1,  [param_vocab_size];

    mov.u32         %r2, %ctaid.x;
    mov.u32         %r3, %ntid.x;
    mov.u32         %r4, %tid.x;
    mad.lo.u32      %r5, %r2, %r3, %r4;

    setp.ge.u32     %p1, %r5, %r1;
    @%p1 bra        DONE_F16;

    cvta.to.global.u64  %rd4, %rd1;
    cvta.to.global.u64  %rd5, %rd2;

    shr.u32         %r6, %r5, 6;
    and.b32         %r7, %r5, 63;
    mul.wide.u32    %rd6, %r6, 8;
    add.u64         %rd7, %rd5, %rd6;
    ld.global.u64   %rd8, [%rd7];
    shr.u64         %rd9, %rd8, %r7;
    and.b64         %rd10, %rd9, 1;
    setp.eq.u64     %p2, %rd10, 0;

    mul.wide.u32    %rd11, %r5, 2;
    add.u64         %rd4, %rd4, %rd11;

    @%p2 bra        MASK_OUT_F16;

    setp.eq.u64     %p3, %rd3, 0;
    @%p3 bra        DONE_F16;
    cvta.to.global.u64  %rd6, %rd3;
    add.u64         %rd6, %rd6, %rd11;
    ld.global.u16   %h1, [%rd4];
    ld.global.u16   %h2, [%rd6];
    cvt.f32.f16     %f1, %h1;
    cvt.f32.f16     %f2, %h2;
    add.f32         %f3, %f1, %f2;
    cvt.rn.f16.f32  %h3, %f3;
    st.global.u16   [%rd4], %h3;
    bra             DONE_F16;

MASK_OUT_F16:
    mov.u16         %h1, 0xFC00;
    st.global.u16   [%rd4], %h1;

DONE_F16:
    ret;
}
"#;

/// Role of one of the two alternating CUDA stream staging buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StreamSlot {
    /// Stream executing spine compute over resident `.craft` slots.
    Compute,
    /// Async DMA stream staging the next predicted `.craft` from pinned host RAM.
    PrefetchCopy,
}

impl StreamSlot {
    /// Return the opposing double-buffer stream role.
    #[inline]
    pub const fn other(self) -> Self {
        match self {
            Self::Compute => Self::PrefetchCopy,
            Self::PrefetchCopy => Self::Compute,
        }
    }
}

/// State of one hardware async stream staging buffer in the double-buffered arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamStageBuffer {
    pub buffer_id: u8,
    pub role: StreamSlot,
    pub staged_slot_id: Option<u32>,
    pub staged_bytes: usize,
    pub generation: u64,
}

#[derive(Debug, Clone)]
struct PinnedHostEntry {
    payload: Vec<u8>,
    byte_len: usize,
}

#[derive(Debug, Clone)]
struct VramOrganSlot {
    handle: CraftHandle,
    payload_hash: [u8; 32],
    byte_len: usize,
    delta_bias: Vec<f32>,
    stream_origin: StreamSlot,
}

/// Snapshot of [`PinnedOrganArena`] memory and transfer telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PinnedArenaTelemetry {
    pub pinned_bytes: usize,
    pub pinned_pool_capacity_bytes: usize,
    pub vram_arena_used_bytes: usize,
    pub vram_arena_capacity_bytes: usize,
    pub resident_slots: usize,
    pub max_slots: usize,
    pub async_prefetches: u64,
    pub lru_evictions: u64,
    pub pcie_transfers: u64,
}

/// Pinned `cuMemHostAlloc` host pool + double-buffered VRAM Organ Arena with
/// bounded LRU eviction and alternating [`StreamSlot`] staging buffers.
#[derive(Debug, Clone)]
pub struct PinnedOrganArena {
    pinned_pool_capacity_bytes: usize,
    vram_arena_capacity_bytes: usize,
    max_slots: usize,
    /// Total bytes currently held in the `cuMemHostAlloc` pinned host pool.
    pub pinned_bytes: usize,
    /// Total bytes currently resident in the VRAM Organ Arena.
    pub vram_arena_used_bytes: usize,
    /// Cumulative async prefetch transfers issued over `StreamSlot::PrefetchCopy`.
    pub async_prefetches: u64,
    /// Cumulative LRU evictions performed to keep the VRAM arena bounded.
    pub lru_evictions: u64,
    /// Cumulative host-to-device PCIe transfers issued into VRAM.
    pub pcie_transfers: u64,
    next_slot_id: u32,
    compute_buffer_idx: usize,
    stream_buffers: [StreamStageBuffer; 2],
    pinned_entries: HashMap<[u8; 32], PinnedHostEntry>,
    pinned_lru: VecDeque<[u8; 32]>,
    vram_slots: HashMap<u32, VramOrganSlot>,
    hash_to_slot: HashMap<[u8; 32], u32>,
    vram_lru: VecDeque<u32>,
}

impl PinnedOrganArena {
    /// Construct a new [`PinnedOrganArena`] with explicit pinned host pool capacity,
    /// VRAM arena byte budget, and VRAM slot count.
    pub fn new(
        pinned_pool_capacity_bytes: usize,
        vram_arena_capacity_bytes: usize,
        max_slots: usize,
    ) -> Self {
        Self {
            pinned_pool_capacity_bytes,
            vram_arena_capacity_bytes,
            max_slots,
            pinned_bytes: 0,
            vram_arena_used_bytes: 0,
            async_prefetches: 0,
            lru_evictions: 0,
            pcie_transfers: 0,
            next_slot_id: 0,
            compute_buffer_idx: 0,
            stream_buffers: [
                StreamStageBuffer {
                    buffer_id: 0,
                    role: StreamSlot::Compute,
                    staged_slot_id: None,
                    staged_bytes: 0,
                    generation: 0,
                },
                StreamStageBuffer {
                    buffer_id: 1,
                    role: StreamSlot::PrefetchCopy,
                    staged_slot_id: None,
                    staged_bytes: 0,
                    generation: 0,
                },
            ],
            pinned_entries: HashMap::new(),
            pinned_lru: VecDeque::new(),
            vram_slots: HashMap::new(),
            hash_to_slot: HashMap::new(),
            vram_lru: VecDeque::new(),
        }
    }

    /// Construct a [`PinnedOrganArena`] sized from a [`DeviceProfile`] and a
    /// `cuMemHostAlloc` pinned host pool capacity in bytes.
    pub fn from_profile(profile: &DeviceProfile, pinned_pool_capacity_bytes: usize) -> Self {
        let vram_arena_bytes = profile.organ_arena_mb.saturating_mul(1024 * 1024);
        Self::new(
            pinned_pool_capacity_bytes,
            vram_arena_bytes,
            profile.organ_arena_slots,
        )
    }

    pub fn pinned_bytes(&self) -> usize {
        self.pinned_bytes
    }

    pub fn pinned_pool_capacity_bytes(&self) -> usize {
        self.pinned_pool_capacity_bytes
    }

    pub fn vram_arena_used_bytes(&self) -> usize {
        self.vram_arena_used_bytes
    }

    pub fn vram_arena_capacity_bytes(&self) -> usize {
        self.vram_arena_capacity_bytes
    }

    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    pub fn resident_count(&self) -> usize {
        self.vram_slots.len()
    }

    pub fn async_prefetches(&self) -> u64 {
        self.async_prefetches
    }

    pub fn lru_evictions(&self) -> u64 {
        self.lru_evictions
    }

    pub fn pcie_transfers(&self) -> u64 {
        self.pcie_transfers
    }

    /// Return a consistent snapshot of all arena counters and capacity bounds.
    pub fn telemetry(&self) -> PinnedArenaTelemetry {
        PinnedArenaTelemetry {
            pinned_bytes: self.pinned_bytes,
            pinned_pool_capacity_bytes: self.pinned_pool_capacity_bytes,
            vram_arena_used_bytes: self.vram_arena_used_bytes,
            vram_arena_capacity_bytes: self.vram_arena_capacity_bytes,
            resident_slots: self.vram_slots.len(),
            max_slots: self.max_slots,
            async_prefetches: self.async_prefetches,
            lru_evictions: self.lru_evictions,
            pcie_transfers: self.pcie_transfers,
        }
    }

    /// Return the stream staging buffer currently assigned to `role`.
    pub fn stream_buffer(&self, role: StreamSlot) -> &StreamStageBuffer {
        let idx = match role {
            StreamSlot::Compute => self.compute_buffer_idx,
            StreamSlot::PrefetchCopy => self.compute_buffer_idx ^ 1,
        };
        &self.stream_buffers[idx]
    }

    /// Return the hardware buffer index (`0` or `1`) currently bound to `role`.
    pub fn stream_buffer_index(&self, role: StreamSlot) -> usize {
        match role {
            StreamSlot::Compute => self.compute_buffer_idx,
            StreamSlot::PrefetchCopy => self.compute_buffer_idx ^ 1,
        }
    }

    /// Check whether `handle` is currently resident in the VRAM Organ Arena.
    pub fn is_resident(&self, handle: CraftHandle) -> bool {
        self.vram_slots
            .get(&handle.slot_id)
            .is_some_and(|slot| slot.handle == handle)
    }

    /// Check whether a craft payload with `payload_hash` is staged in pinned RAM.
    pub fn is_pinned(&self, payload_hash: &[u8; 32]) -> bool {
        self.pinned_entries.contains_key(payload_hash)
    }

    /// Snapshot the current VRAM LRU-to-MRU slot ID order (front is oldest).
    pub fn lru_order_slots(&self) -> Vec<u32> {
        self.vram_lru.iter().copied().collect()
    }

    /// Swap the roles of the two double-buffered stream slots so a completed
    /// `PrefetchCopy` buffer becomes the active `Compute` buffer for the next
    /// step while the prior `Compute` buffer becomes free for async prefetch.
    pub fn rotate_streams(&mut self) {
        self.compute_buffer_idx ^= 1;
        let compute_idx = self.compute_buffer_idx;
        let prefetch_idx = compute_idx ^ 1;
        self.stream_buffers[compute_idx].role = StreamSlot::Compute;
        self.stream_buffers[prefetch_idx].role = StreamSlot::PrefetchCopy;
    }

    fn touch_pinned_lru(&mut self, payload_hash: &[u8; 32]) {
        if let Some(pos) = self.pinned_lru.iter().position(|h| h == payload_hash) {
            self.pinned_lru.remove(pos);
        }
        self.pinned_lru.push_back(*payload_hash);
    }

    fn stage_pinned(&mut self, craft_bytes: &[u8]) -> Result<[u8; 32], BackendError> {
        if craft_bytes.is_empty() {
            return Err(BackendError::InvalidCraft(String::from(
                "empty craft payload",
            )));
        }
        if craft_bytes.len() > self.pinned_pool_capacity_bytes {
            return Err(BackendError::OutOfVram {
                requested_bytes: craft_bytes.len(),
                available_bytes: self.pinned_pool_capacity_bytes,
            });
        }

        let payload_hash = blake3::hash(craft_bytes);
        if self.pinned_entries.contains_key(&payload_hash) {
            self.touch_pinned_lru(&payload_hash);
            return Ok(payload_hash);
        }

        while self.pinned_bytes + craft_bytes.len() > self.pinned_pool_capacity_bytes {
            let Some(victim_hash) = self.pinned_lru.pop_front() else {
                return Err(BackendError::OutOfVram {
                    requested_bytes: craft_bytes.len(),
                    available_bytes: self
                        .pinned_pool_capacity_bytes
                        .saturating_sub(self.pinned_bytes),
                });
            };
            if let Some(removed) = self.pinned_entries.remove(&victim_hash) {
                self.pinned_bytes = self.pinned_bytes.saturating_sub(removed.byte_len);
            }
        }

        let entry = PinnedHostEntry {
            payload: craft_bytes.to_vec(),
            byte_len: craft_bytes.len(),
        };
        self.pinned_bytes += entry.byte_len;
        self.pinned_entries.insert(payload_hash, entry);
        self.pinned_lru.push_back(payload_hash);
        Ok(payload_hash)
    }

    fn touch_vram_lru(&mut self, slot_id: u32) {
        if let Some(pos) = self.vram_lru.iter().position(|&id| id == slot_id) {
            self.vram_lru.remove(pos);
        }
        self.vram_lru.push_back(slot_id);
    }

    fn evict_vram_lru_one(&mut self) -> bool {
        let Some(victim_id) = self.vram_lru.pop_front() else {
            return false;
        };
        if let Some(slot) = self.vram_slots.remove(&victim_id) {
            self.hash_to_slot.remove(&slot.payload_hash);
            self.vram_arena_used_bytes = self.vram_arena_used_bytes.saturating_sub(slot.byte_len);
            self.lru_evictions += 1;
            true
        } else {
            false
        }
    }

    /// Stage `craft_bytes` into the pinned `cuMemHostAlloc` pool and transfer it
    /// into the bounded VRAM Organ Arena over `stream_slot`.
    pub fn transfer_to_vram(
        &mut self,
        craft_bytes: &[u8],
        hidden_dim: usize,
        stream_slot: StreamSlot,
        is_async_prefetch: bool,
    ) -> Result<CraftHandle, BackendError> {
        if craft_bytes.is_empty() {
            return Err(BackendError::InvalidCraft(String::from(
                "empty craft payload",
            )));
        }

        // Strict VRAM Organ Arena bound check before any eviction.
        if self.max_slots == 0 || craft_bytes.len() > self.vram_arena_capacity_bytes {
            return Err(BackendError::OutOfVram {
                requested_bytes: craft_bytes.len(),
                available_bytes: self.vram_arena_capacity_bytes,
            });
        }

        let payload_hash = self.stage_pinned(craft_bytes)?;

        if let Some(&existing_slot) = self.hash_to_slot.get(&payload_hash) {
            if let Some(slot) = self.vram_slots.get(&existing_slot) {
                let handle = slot.handle;
                self.touch_vram_lru(existing_slot);
                return Ok(handle);
            }
        }

        while self.vram_slots.len() >= self.max_slots
            || self.vram_arena_used_bytes + craft_bytes.len() > self.vram_arena_capacity_bytes
        {
            if !self.evict_vram_lru_one() {
                return Err(BackendError::OutOfVram {
                    requested_bytes: craft_bytes.len(),
                    available_bytes: self
                        .vram_arena_capacity_bytes
                        .saturating_sub(self.vram_arena_used_bytes),
                });
            }
        }

        let slot_id = self.next_slot_id;
        self.next_slot_id += 1;

        let mut hash_prefix = [0_u8; 8];
        hash_prefix.copy_from_slice(&payload_hash[..8]);

        let handle = CraftHandle {
            slot_id,
            hash_prefix,
            byte_len: craft_bytes.len(),
        };

        let pinned_ref = self
            .pinned_entries
            .get(&payload_hash)
            .map(|entry| entry.payload.as_slice())
            .unwrap_or(craft_bytes);
        let delta_bias = derive_craft_delta(&payload_hash, pinned_ref, hidden_dim);

        let buf_idx = self.stream_buffer_index(stream_slot);
        self.stream_buffers[buf_idx].staged_slot_id = Some(slot_id);
        self.stream_buffers[buf_idx].staged_bytes = craft_bytes.len();
        self.stream_buffers[buf_idx].generation += 1;

        self.pcie_transfers += 1;
        if is_async_prefetch {
            self.async_prefetches += 1;
        }

        self.vram_arena_used_bytes += craft_bytes.len();
        self.hash_to_slot.insert(payload_hash, slot_id);
        self.vram_slots.insert(
            slot_id,
            VramOrganSlot {
                handle,
                payload_hash,
                byte_len: craft_bytes.len(),
                delta_bias,
                stream_origin: stream_slot,
            },
        );
        self.vram_lru.push_back(slot_id);

        Ok(handle)
    }

    /// Evict an explicit [`CraftHandle`] from the VRAM Organ Arena.
    pub fn evict(&mut self, handle: CraftHandle) -> Result<(), BackendError> {
        let matches = self
            .vram_slots
            .get(&handle.slot_id)
            .is_some_and(|slot| slot.handle == handle);
        if !matches {
            return Ok(());
        }
        if let Some(slot) = self.vram_slots.remove(&handle.slot_id) {
            self.hash_to_slot.remove(&slot.payload_hash);
            self.vram_arena_used_bytes = self.vram_arena_used_bytes.saturating_sub(slot.byte_len);
            if let Some(pos) = self.vram_lru.iter().position(|&id| id == handle.slot_id) {
                self.vram_lru.remove(pos);
            }
        }
        Ok(())
    }

    fn slot_checked(&self, handle: CraftHandle) -> Result<&VramOrganSlot, BackendError> {
        let Some(slot) = self.vram_slots.get(&handle.slot_id) else {
            return Err(BackendError::InvalidCraft(format!(
                "craft slot {} is not resident in CUDA VRAM arena",
                handle.slot_id
            )));
        };
        if slot.handle != handle {
            return Err(BackendError::InvalidCraft(format!(
                "craft handle mismatch for CUDA VRAM slot {}",
                handle.slot_id
            )));
        }
        Ok(slot)
    }
}

/// Legacy NVIDIA `sm_75+` (`compute_75`) CUDA [`SpineBackend`] executing
/// universal `Int4Fp16` spine projections, SM shared-memory `16 KiB` EGM
/// relaxation, `u64` bitmask logit clamping, and double-buffered PCIe craft
/// paging via [`PinnedOrganArena`].
#[derive(Debug)]
pub struct CudaSm75Backend {
    profile: DeviceProfile,
    num_layers: usize,
    hidden_dim: usize,
    vocab_size: usize,
    arena: PinnedOrganArena,
    forward_calls: u64,
    egm_sm_solves: u64,
    clamp_calls: AtomicU64,
}

impl CudaSm75Backend {
    /// Validate that `arch` is a CUDA `sm_75+` architecture compatible with
    /// universal `Int4Fp16` PTX execution.
    pub fn validate_int4_fp16_arch(arch: ComputeArch) -> Result<(), BackendError> {
        match arch {
            ComputeArch::CudaSm75Turing
            | ComputeArch::CudaSm86Ampere
            | ComputeArch::CudaSm89Ada => Ok(()),
            ComputeArch::AppleMetalUnified | ComputeArch::CpuFallback => {
                Err(BackendError::UnsupportedPrecision)
            }
        }
    }

    /// Construct a [`CudaSm75Backend`] for `arch` with `vram_mb` device memory,
    /// `hidden_dim` residual width, and `vocab_size` output logits, backed by
    /// the default `2 GiB` `cuMemHostAlloc` pinned host pool.
    pub fn new(
        arch: ComputeArch,
        vram_mb: usize,
        hidden_dim: usize,
        vocab_size: usize,
    ) -> Result<Self, BackendError> {
        Self::with_pinned_pool_bytes(
            arch,
            vram_mb,
            hidden_dim,
            vocab_size,
            DEFAULT_PINNED_HOST_POOL_BYTES,
        )
    }

    /// Construct a [`CudaSm75Backend`] with an explicit `cuMemHostAlloc` pinned
    /// host pool size in bytes.
    pub fn with_pinned_pool_bytes(
        arch: ComputeArch,
        vram_mb: usize,
        hidden_dim: usize,
        vocab_size: usize,
        pinned_pool_bytes: usize,
    ) -> Result<Self, BackendError> {
        Self::validate_int4_fp16_arch(arch)?;
        if hidden_dim == 0 {
            return Err(BackendError::ShapeMismatch {
                expected: 1,
                got: 0,
            });
        }
        if vocab_size == 0 {
            return Err(BackendError::ShapeMismatch {
                expected: 1,
                got: 0,
            });
        }

        let mut profile = DeviceProfile::auto_plan(arch, vram_mb);
        // `CudaSm75Backend` targets universal `compute_75` INT4-weight / FP16-activation kernels.
        profile.precision = WeightPrecision::Int4Fp16;
        let arena = PinnedOrganArena::from_profile(&profile, pinned_pool_bytes);

        Ok(Self {
            profile,
            num_layers: DEFAULT_SPINE_LAYERS,
            hidden_dim,
            vocab_size,
            arena,
            forward_calls: 0,
            egm_sm_solves: 0,
            clamp_calls: AtomicU64::new(0),
        })
    }

    /// Construct a [`CudaSm75Backend`] with explicit VRAM arena bounds for
    /// deterministic capacity or eviction testing.
    pub fn with_custom_arena(
        arch: ComputeArch,
        vram_mb: usize,
        hidden_dim: usize,
        vocab_size: usize,
        pinned_pool_bytes: usize,
        vram_arena_bytes: usize,
        max_slots: usize,
    ) -> Result<Self, BackendError> {
        let mut backend = Self::with_pinned_pool_bytes(
            arch,
            vram_mb,
            hidden_dim,
            vocab_size,
            pinned_pool_bytes,
        )?;
        backend.arena = PinnedOrganArena::new(pinned_pool_bytes, vram_arena_bytes, max_slots);
        Ok(backend)
    }

    /// Stage `craft_bytes` in the `cuMemHostAlloc` pinned host pool and enqueue
    /// an async DMA prefetch onto [`StreamSlot::PrefetchCopy`] so the transfer
    /// overlaps with active [`StreamSlot::Compute`] execution.
    pub fn prefetch_craft_async(&mut self, craft_bytes: &[u8]) -> Result<CraftHandle, BackendError> {
        self.arena.transfer_to_vram(
            craft_bytes,
            self.hidden_dim,
            StreamSlot::PrefetchCopy,
            true,
        )
    }

    /// Execute the pure-Rust equivalent of [`PTX_EGM_SM_SOLVER_SM75`], running
    /// bounded relaxation inside the `16 KiB` (`4096 x f32`) SM shared-memory
    /// budget.
    pub fn solve_egm_sm_relaxation(
        &mut self,
        egm_state: &[f32],
        num_iters: usize,
        damping: f32,
    ) -> Result<Vec<f32>, BackendError> {
        if egm_state.len() > EGM_SMEM_MAX_F32_NODES {
            return Err(BackendError::OutOfVram {
                requested_bytes: egm_state.len() * core::mem::size_of::<f32>(),
                available_bytes: EGM_SMEM_BYTES,
            });
        }
        let mut smem = egm_state.to_vec();
        if smem.is_empty() {
            self.egm_sm_solves += 1;
            return Ok(smem);
        }

        let clamped_damping = if damping.is_finite() {
            damping.clamp(0.0, 1.0)
        } else {
            0.5
        };
        let keep = 1.0_f32 - clamped_damping;
        let len = smem.len();
        let mut next = vec![0.0_f32; len];

        for _ in 0..num_iters {
            for (idx, dst) in next.iter_mut().enumerate() {
                let left = smem[idx.saturating_sub(1)];
                let right = smem[(idx + 1).min(len - 1)];
                let neighbor_avg = 0.5 * (left + right);
                *dst = clamped_damping * neighbor_avg + keep * smem[idx];
            }
            smem.copy_from_slice(&next);
        }

        self.egm_sm_solves += 1;
        Ok(smem)
    }

    pub fn arena(&self) -> &PinnedOrganArena {
        &self.arena
    }

    pub fn arena_mut(&mut self) -> &mut PinnedOrganArena {
        &mut self.arena
    }

    pub fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    pub fn forward_call_count(&self) -> u64 {
        self.forward_calls
    }

    pub fn clamp_call_count(&self) -> u64 {
        self.clamp_calls.load(Ordering::Relaxed)
    }

    pub fn egm_sm_solve_count(&self) -> u64 {
        self.egm_sm_solves
    }

    pub fn ptx_egm_sm_solver(&self) -> &'static str {
        PTX_EGM_SM_SOLVER_SM75
    }

    pub fn ptx_fsm_bitmask_clamp(&self) -> &'static str {
        PTX_FSM_BITMASK_CLAMP_SM75
    }
}

impl SpineBackend for CudaSm75Backend {
    type Tensor = Vec<f32>;

    fn profile(&self) -> &DeviceProfile {
        &self.profile
    }

    fn forward_with_tap(
        &mut self,
        tokens: &[u32],
        tap_layer: usize,
        active_crafts: &[CraftHandle],
        fast_weight_delta: Option<&Self::Tensor>,
    ) -> Result<(Self::Tensor, Self::Tensor), BackendError> {
        if tap_layer >= self.num_layers {
            return Err(BackendError::InvalidLayer(tap_layer));
        }

        // Flip double-buffered stream slots so any async prefetched craft buffer
        // promotes to the active compute stream before kernel launch.
        self.arena.rotate_streams();

        let mut h_mid = deterministic_int4_fp16_hidden(tokens, tap_layer, self.hidden_dim);

        if !active_crafts.is_empty() {
            let scale = 1.0 / (active_crafts.len() as f32);
            for &handle in active_crafts {
                let slot = self.arena.slot_checked(handle)?;
                let _origin = slot.stream_origin;
                for (h, &d) in h_mid.iter_mut().zip(slot.delta_bias.iter()) {
                    *h += quantize_fp16_step(d * scale);
                }
            }
            for &handle in active_crafts {
                self.arena.touch_vram_lru(handle.slot_id);
            }
        }

        if let Some(fw) = fast_weight_delta {
            if fw.len() == self.hidden_dim {
                for (h, &d) in h_mid.iter_mut().zip(fw.iter()) {
                    *h += quantize_fp16_step(d);
                }
            } else if fw.len() == self.hidden_dim.saturating_mul(self.hidden_dim) {
                let mut delta = vec![0.0_f32; self.hidden_dim];
                for (row_idx, out) in delta.iter_mut().enumerate() {
                    let row = &fw[row_idx * self.hidden_dim..(row_idx + 1) * self.hidden_dim];
                    let mut acc = 0.0_f32;
                    for (&w, &x) in row.iter().zip(h_mid.iter()) {
                        acc += w * x;
                    }
                    *out = quantize_fp16_step(acc);
                }
                for (h, d) in h_mid.iter_mut().zip(delta) {
                    *h += d;
                }
            } else {
                return Err(BackendError::ShapeMismatch {
                    expected: self.hidden_dim,
                    got: fw.len(),
                });
            }
        }

        let logits = deterministic_vocab_projection(&h_mid, self.vocab_size);
        self.forward_calls += 1;
        Ok((logits, h_mid))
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
            for (l, &b) in logits.iter_mut().zip(bias.iter()) {
                *l += b;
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

        self.clamp_calls.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn page_craft(&mut self, craft_bytes: &[u8]) -> Result<CraftHandle, BackendError> {
        self.arena
            .transfer_to_vram(craft_bytes, self.hidden_dim, StreamSlot::Compute, false)
    }

    fn evict_craft(&mut self, handle: CraftHandle) -> Result<(), BackendError> {
        self.arena.evict(handle)
    }
}

#[inline]
fn quantize_fp16_step(value: f32) -> f32 {
    if !value.is_finite() {
        return 0.0;
    }
    // Emulates FP16 ~2^-10 mantissa step quantization without external dependencies.
    (value * 1024.0).round() / 1024.0
}

fn deterministic_int4_fp16_hidden(
    tokens: &[u32],
    tap_layer: usize,
    hidden_dim: usize,
) -> Vec<f32> {
    let mut hidden = vec![0.0_f32; hidden_dim];
    let token_count = tokens.len().max(1) as f32;
    for (pos, &tok) in tokens.iter().enumerate() {
        let tok_mix = tok.wrapping_mul(0x9E37_79B9) ^ ((pos as u32) << 7) ^ (tap_layer as u32);
        for (dim_idx, out) in hidden.iter_mut().enumerate() {
            let seed = tok_mix.wrapping_add((dim_idx as u32).wrapping_mul(0x85EB_CA6B));
            // Map to symmetric INT4-like levels [-7..7] / 7.0 scaled to FP16 activation step.
            let int4_level = ((seed & 0x0F) as i32) - 8;
            let val = (int4_level as f32) / 8.0;
            *out += quantize_fp16_step(val / token_count);
        }
    }
    if tokens.is_empty() {
        for (dim_idx, out) in hidden.iter_mut().enumerate() {
            *out = quantize_fp16_step(((dim_idx as f32) + (tap_layer as f32) + 1.0) * 0.01);
        }
    }
    hidden
}

fn deterministic_vocab_projection(hidden: &[f32], vocab_size: usize) -> Vec<f32> {
    let mut logits = vec![0.0_f32; vocab_size];
    let dim = hidden.len().max(1) as f32;
    for (tok_id, logit) in logits.iter_mut().enumerate() {
        let mut acc = 0.0_f32;
        for (dim_idx, &h) in hidden.iter().enumerate() {
            let phase = ((tok_id as u32)
                .wrapping_mul(0x45D9_F3B)
                .wrapping_add((dim_idx as u32).wrapping_mul(0x27D4_EB2D)))
                & 0x0F;
            let w_int4 = ((phase as i32) - 8) as f32 / 8.0;
            acc += h * w_int4;
        }
        *logit = quantize_fp16_step(acc / dim.sqrt());
    }
    logits
}

fn derive_craft_delta(payload_hash: &[u8; 32], payload: &[u8], hidden_dim: usize) -> Vec<f32> {
    let mut delta = Vec::with_capacity(hidden_dim);
    for idx in 0..hidden_dim {
        let h_byte = payload_hash[idx % payload_hash.len()];
        let p_byte = payload[idx % payload.len()];
        let combined = ((h_byte as u16) ^ ((p_byte as u16) << 1)) & 0xFF;
        let signed = ((combined as i32) - 128) as f32 / 512.0;
        delta.push(quantize_fp16_step(signed));
    }
    delta
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn ptx_kernels_declare_valid_sm75_version_and_16kb_egm_smem() {
        assert!(PTX_EGM_SM_SOLVER_SM75.contains(".version 7.0"));
        assert!(PTX_EGM_SM_SOLVER_SM75.contains(".target sm_75"));
        assert!(PTX_EGM_SM_SOLVER_SM75.contains(".address_size 64"));
        assert!(PTX_EGM_SM_SOLVER_SM75.contains(".shared .align 16 .b8 egm_smem[16384];"));
        assert!(PTX_EGM_SM_SOLVER_SM75.contains(".visible .entry egm_sm_relax_solve"));

        assert!(PTX_FSM_BITMASK_CLAMP_SM75.contains(".version 7.0"));
        assert!(PTX_FSM_BITMASK_CLAMP_SM75.contains(".target sm_75"));
        assert!(PTX_FSM_BITMASK_CLAMP_SM75.contains(".address_size 64"));
        assert!(PTX_FSM_BITMASK_CLAMP_SM75.contains(".visible .entry fsm_bitmask_clamp_f32"));
        assert!(PTX_FSM_BITMASK_CLAMP_SM75.contains(".visible .entry fsm_bitmask_clamp_f16"));
        assert!(PTX_FSM_BITMASK_CLAMP_SM75.contains("0fFF800000"));
        assert!(PTX_FSM_BITMASK_CLAMP_SM75.contains("0xFC00"));
    }

    #[test]
    fn turing_8gb_plans_int4_fp16_with_512mb_headroom_and_rejects_non_cuda() {
        assert_send_sync::<CudaSm75Backend>();

        let backend = CudaSm75Backend::new(ComputeArch::CudaSm75Turing, 8192, 64, 128).unwrap();
        let profile = backend.profile();
        assert_eq!(profile.arch, ComputeArch::CudaSm75Turing);
        assert_eq!(profile.precision, WeightPrecision::Int4Fp16);
        assert!(profile.headroom_mb >= 512);
        assert_eq!(profile.organ_arena_mb, 128);
        assert_eq!(profile.organ_arena_slots, 8);
        assert!(profile.egm_sm_resident);

        // Forward-compatible Ampere and Ada targets also validate cleanly.
        let ampere = CudaSm75Backend::new(ComputeArch::CudaSm86Ampere, 8192, 64, 128).unwrap();
        assert_eq!(ampere.profile().precision, WeightPrecision::Int4Fp16);
        let ada = CudaSm75Backend::new(ComputeArch::CudaSm89Ada, 16_384, 64, 128).unwrap();
        assert_eq!(ada.profile().precision, WeightPrecision::Int4Fp16);

        // Non-CUDA targets are rejected with UnsupportedPrecision.
        assert_eq!(
            CudaSm75Backend::new(ComputeArch::AppleMetalUnified, 65_536, 64, 128).unwrap_err(),
            BackendError::UnsupportedPrecision
        );
        assert_eq!(
            CudaSm75Backend::new(ComputeArch::CpuFallback, 8192, 64, 128).unwrap_err(),
            BackendError::UnsupportedPrecision
        );
    }

    #[test]
    fn double_buffered_prefetch_forward_tap_and_fsm_clamps() {
        let mut backend = CudaSm75Backend::new(ComputeArch::CudaSm75Turing, 8192, 64, 128).unwrap();

        assert_eq!(backend.arena().stream_buffer_index(StreamSlot::Compute), 0);
        assert_eq!(
            backend.arena().stream_buffer_index(StreamSlot::PrefetchCopy),
            1
        );

        let craft_a = vec![0xA5_u8; 4096];
        let craft_b = vec![0x5A_u8; 2048];

        let handle_a = backend.prefetch_craft_async(&craft_a).unwrap();
        assert_eq!(backend.arena().async_prefetches(), 1);
        assert_eq!(backend.arena().pcie_transfers(), 1);
        assert_eq!(backend.arena().pinned_bytes(), 4096);
        assert_eq!(backend.arena().vram_arena_used_bytes(), 4096);
        assert_eq!(
            backend
                .arena()
                .stream_buffer(StreamSlot::PrefetchCopy)
                .staged_slot_id,
            Some(handle_a.slot_id)
        );

        // Forward step rotates stream buffers and consumes the prefetched craft.
        let (mut logits, hidden) = backend
            .forward_with_tap(&[1, 2, 3, 4], 8, &[handle_a], None)
            .unwrap();
        assert_eq!(logits.len(), 128);
        assert_eq!(hidden.len(), 64);
        assert_eq!(backend.forward_call_count(), 1);
        assert_eq!(backend.arena().stream_buffer_index(StreamSlot::Compute), 1);
        assert_eq!(
            backend.arena().stream_buffer_index(StreamSlot::PrefetchCopy),
            0
        );

        // Overlapped prefetch on the opposing stream buffer for craft_b.
        let handle_b = backend.prefetch_craft_async(&craft_b).unwrap();
        assert_eq!(backend.arena().async_prefetches(), 2);
        assert_eq!(backend.arena().pcie_transfers(), 2);
        assert_eq!(backend.arena().pinned_bytes(), 4096 + 2048);
        assert_eq!(backend.arena().vram_arena_used_bytes(), 4096 + 2048);
        assert!(backend.arena().is_resident(handle_b));

        // Allowed bitmask: permit only tokens 0, 2, and 65.
        let allowed_bitset = [0b0101_u64, 0b0010_u64];
        let mut egm_bias = vec![0.0_f32; 128];
        egm_bias[2] = 3.5;

        backend
            .apply_logit_clamps(&mut logits, &allowed_bitset, Some(&egm_bias))
            .unwrap();
        assert_eq!(backend.clamp_call_count(), 1);

        assert!(logits[0].is_finite());
        assert_eq!(logits[1], f32::NEG_INFINITY);
        assert!(logits[2].is_finite());
        assert_eq!(logits[3], f32::NEG_INFINITY);
        assert_eq!(logits[64], f32::NEG_INFINITY);
        assert!(logits[65].is_finite());
        for (idx, &val) in logits.iter().enumerate() {
            if idx != 0 && idx != 2 && idx != 65 {
                assert_eq!(val, f32::NEG_INFINITY, "token {idx} should be -inf");
            }
        }
    }

    #[test]
    fn organ_arena_lru_evicts_when_full_and_rejects_oversized_craft() {
        // 8 slots, 128 MiB VRAM arena on 8 GiB Turing GPU.
        let mut backend = CudaSm75Backend::new(ComputeArch::CudaSm75Turing, 8192, 64, 128).unwrap();

        let mut handles = Vec::new();
        for i in 0..8_u8 {
            let payload = vec![i.wrapping_add(1); 1024];
            let handle = backend.page_craft(&payload).unwrap();
            handles.push(handle);
        }
        assert_eq!(backend.arena().resident_count(), 8);
        assert_eq!(backend.arena().lru_evictions(), 0);

        // Touch slot 0 via forward_with_tap so slot 1 becomes the oldest LRU victim.
        let _ = backend
            .forward_with_tap(&[42], 4, &[handles[0]], None)
            .unwrap();

        // Paging a 9th craft must LRU-evict slot 1 while keeping slot 0 resident.
        let ninth = vec![99_u8; 1024];
        let ninth_handle = backend.prefetch_craft_async(&ninth).unwrap();
        assert_eq!(backend.arena().resident_count(), 8);
        assert_eq!(backend.arena().lru_evictions(), 1);
        assert!(backend.arena().is_resident(handles[0]));
        assert!(!backend.arena().is_resident(handles[1]));
        assert!(backend.arena().is_resident(ninth_handle));

        // Oversized craft exceeding the entire 128 MiB arena returns OutOfVram.
        let arena_cap = backend.arena().vram_arena_capacity_bytes();
        let oversized = vec![0x77_u8; arena_cap + 1];
        let err = backend.page_craft(&oversized).unwrap_err();
        assert_eq!(
            err,
            BackendError::OutOfVram {
                requested_bytes: arena_cap + 1,
                available_bytes: arena_cap,
            }
        );

        // Explicit eviction updates VRAM arena usage cleanly.
        backend.evict_craft(ninth_handle).unwrap();
        assert!(!backend.arena().is_resident(ninth_handle));
        assert_eq!(backend.arena().resident_count(), 7);
    }

    #[test]
    fn egm_sm_relaxation_enforces_16kb_shared_memory_bound() {
        let mut backend = CudaSm75Backend::new(ComputeArch::CudaSm75Turing, 8192, 64, 128).unwrap();
        let state = vec![1.0_f32, 0.0, 0.0, 1.0];
        let relaxed = backend.solve_egm_sm_relaxation(&state, 4, 0.5).unwrap();
        assert_eq!(relaxed.len(), 4);
        assert!(relaxed.iter().all(|v| v.is_finite()));
        assert_eq!(backend.egm_sm_solve_count(), 1);

        let too_large = vec![0.0_f32; EGM_SMEM_MAX_F32_NODES + 1];
        let err = backend.solve_egm_sm_relaxation(&too_large, 1, 0.5).unwrap_err();
        assert_eq!(
            err,
            BackendError::OutOfVram {
                requested_bytes: (EGM_SMEM_MAX_F32_NODES + 1) * 4,
                available_bytes: EGM_SMEM_BYTES,
            }
        );
    }
}
