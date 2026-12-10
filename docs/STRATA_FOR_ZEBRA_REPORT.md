# Strata-for-Zebra Architecture & Pager Engineering Report

## 1. Executive Summary

Zebra (`github.com/xirtus/Zebra`, inspected read-only at `/Users/xmacbookm5/Projects/Sex/sexwork/zebra-serve`) already contains the structural hooks for sparse Mixture-of-Experts (MoE) execution and tiering—most notably per-expert weight views in `Ffn::Moe` and per-layer routing counters in `State::expert_hits`—but currently executes MoE models as if all experts were memory-resident and runs prompt prefill token-by-token. Meanwhile, Soma's Tier 2 runtime (`soma-core` and `soma-harness`, linked into Vegavis at `/Users/xmacbookm5/Projects/Sex/apps/vegavis`) manages hot-swappable `.craft` LoRA/ΔW overlays and `.organ` / `.egm.safetensors` modules under strict `no_std` and bounded-memory constraints.

Applying Strata's five paging mechanisms unifies MoE expert tiering in Zebra with Tier 2 `.craft`/`.organ` demand-paging across all three deployment targets:

1. **SexOS x86_64 + RTX 3070 (8 GB VRAM) + NVMe (`sex-satin` / `sex-bobbin` / `sext`):** Enables 30B-A3B-class MoE models (Stage Z6) via 4 KiB-aligned NVMe DMA bursts and TinyLFU VRAM residency.
2. **Apple Silicon M5 / M5 Ultra Unified Memory + SSD Spill (`zebra-metal` / `Blob`):** Prevents page-fault thrashing and unaligned 32-byte GGUF reads when active expert/organ footprints exceed unified RAM budget.
3. **Soma Tier 2 `.craft` / `.organ` Paging (`soma-core` + Vegavis):** Extends `soma-core::route` (`MAX_ON_DEMAND = 4`) with deterministic co-activation placement, TinyLFU eviction, and coalesced prefetching.

Both reference implementations are now implemented and verified in:
- `no_std` Rust: [strata_pager.rs](file:///Users/xmacbookm5/Projects/soma/macq-src/crates/soma-core/src/strata_pager.rs) (exported as `soma_core::strata_pager` in [lib.rs](file:///Users/xmacbookm5/Projects/soma/macq-src/crates/soma-core/src/lib.rs))
- Python: [strata_pager.py](file:///Users/xmacbookm5/Projects/soma/macq-src/packages/soma-harness/soma/strata_pager.py) with unit tests in [test_strata_pager.py](file:///Users/xmacbookm5/Projects/soma/macq-src/packages/soma-harness/tests/test_strata_pager.py)

---

## 2. Current Zebra Serving & Placement Architecture (Read-Only Audit)

### 2.1 Model Representation & MoE State (`crates/zebra/src/model.rs`)
- **Per-expert matrix views already exist:** `Model::load` parses `qwen3moe` and Mixtral-style MoE GGUFs into `Ffn::Moe { router: Mat<'a>, gate: Vec<Mat<'a>>, up: Vec<Mat<'a>>, down: Vec<Mat<'a>> }` (lines 42, 169–176). Each expert tensor is an independent `Mat<'a>` slice into the underlying file bytes.
- **Dense-only packing & page release:** `Model::pack` (lines 208–235) and `Model::file_views` (lines 248–269) only pack and mark dense attention/MLP matrices for `Blob::release`. MoE experts are excluded from both panel packing and page reclamation.
- **Token-by-token MoE prefill bottleneck:** In `Model::prefill_chunk` (lines 796–805), dense FFN layers execute batched `ops::matmat` over `n` prompt tokens, whereas `Ffn::Moe` falls back to:
  ```rust
  // Experts differ per token: run the routed FFN token by token.
  for t in 0..n {
      s.a_dim.set(&xb[t * d..(t + 1) * d]);
      let add = self.moe_ffn(pool, s, li, l);
      ...
  }
  ```
  Each token runs `swiglu` via three `ops::matvec` calls (`gate[e]`, `up[e]`, `down[e]`) without grouping tokens that share `(layer, expert_id)`. For a 16-token chunk with top-2 routing over 8 experts, an expert loaded from SSD/RAM is re-read up to 16 times per layer instead of once.
- **Existing telemetry hook:** `State::expert_hits: Vec<u32>` (line 336, size `layers * experts`) increments on every routed expert in `moe_ffn` (line 844). However, it is a raw cumulative counter with no recency decay, no capacity-bounded eviction policy, and no admission filter against cold one-hit-wonder experts.

### 2.2 Storage Mapping & Paging (`crates/zebra/src/gguf.rs`, `crates/zebra-cli/src/blob.rs`, `apps/zebra`)
- **Unaligned GGUF tensor offsets:** `gguf.rs` uses `DEFAULT_ALIGNMENT = 32` bytes (line 10). Tensor `start` offsets are packed tightly at 32-byte boundaries rather than 4096-byte OS/NVMe pages, causing cross-page split reads and false sharing when paging individual experts via `mmap` or `O_DIRECT`.
- **Host `Blob` vs SexOS heap load:** On Linux/macOS, `Blob::open` (`blob.rs`, lines 42–58) uses `mmap(PROT_READ, MAP_PRIVATE)` and `Blob::release` issues `madvise(..., MADV_DONTNEED)` aligned to `PAGE = 16384`. On SexOS (`docs/handoff/ledger/2026-11-29-zebra-program.md`), Zebra currently reads the entire model into heap with `std::fs::read` in `IO_MAX` chunks until Stage Z4 zero-copy `sexfiles` mapping lands.
- **OS paging boundary (`servers/sext/src/pager.rs`):** SexOS's `sext` pager operates strictly on `PAGE_BYTES = 4096` with `FrameAllocator<N>`, `PagingInfo`, and deterministic fault/commit/reclaim custody. Any direct NVMe-to-VRAM or NVMe-to-arena paging in Zebra must align to 4 KiB pages.

### 2.3 Speculative Decoding, GPU Backends & Placement (`session.rs`, `gpu.rs`, `sex-bobbin`, `zebra_worker_placement_bench.py`)
- **Adaptive prompt-lookup drafting:** `session.rs` enables `Params.draft = 8` by default (`want = p.draft.min(4)` growing to `p.draft`, lines 33, 179, 269) and executes batched verification via `Model::verify` (lines 648–660).
- **Metal unified memory (`crates/zebra-metal/src/gpu.rs`):** Allocates shared `MTLBuffer`s (`options: 0`) for dense `LayerW` weights (`q, k, v, o, gate, up, down`) and achieves 58–64 tok/s decode / 1.1–1.6k tok/s prefill on M5 (`MAC_M5_2026_12.md`), plus `--parallel 4` batched steps (`137–150 tok/s`). MoE `Ffn::Moe` is not yet wired into `LayerW`.
- **SexOS GPU ABI (`crates/sex-bobbin/src/lib.rs`, `docs/PLAN.md`):** `sex-satin` + `sex-bobbin` target Ampere `sm_86` (RTX 3070 Laptop 8 GB VRAM) using a `0x280`-byte root table (`cb0`), `MAX_BINDINGS = 32` storage buffers (`0x100 + 8n`), and `PUSH_MAX = 128` bytes. Stage Z6 explicitly calls for placing experts across VRAM / RAM / NVMe via `State::expert_hits` and `sexdrive` pinned DMA lanes.
- **CPU placement sensitivity (`scripts/zebra_worker_placement_bench.py`):** Benchmarks Linux host affinity (`os.sched_setaffinity`) comparing a request thread sharing a pool worker CPU (`shared`) vs running on a dedicated `free` CPU (`--threads`, `--tokens`, `--repeats`, `draft=0`). Isolating I/O/request scheduling threads from compute workers directly reduces tail jitter—critical once async NVMe prefetching runs concurrently with MatVec/GEMM workers.

### 2.4 Vegavis & Soma Tier 2 Integration (`apps/vegavis/src/soma.rs`, `docs/soma-weights-v0.3-proposal.md`)
- Vegavis verifies `.soma` bundles via `soma-core` (`no_std` + `alloc`), selects crafts using `soma_core::route::route` (`MAX_ON_DEMAND = 4`), and passes `crafts: [{id, scale}]` per request to Zebra (`serve.rs`).
- Soma Tier 2 comprises Holographic VSA `.organ` files (16 KB factor slices), `.egm.safetensors` organs (460 KB `struct_layout`), and Weight Surgeon `.craft` ΔW patches. As the library of domain organs and crafts grows beyond resident RAM/VRAM, Tier 2 requires the same demand-paging discipline as MoE experts.

---

## 3. Mapping Strata's Five Mechanisms to Zebra & Soma

| Strata Mechanism | SexOS Discrete GPU (`sex-bobbin` / RTX 3070 + NVMe) | Apple Silicon M5 / M5 Ultra (Unified RAM + SSD) | Soma Tier 2 (`.craft` / `.organ` Paging) |
|---|---|---|---|
| **1. 4 KiB Co-Activation Layout (`strata-layout`)** | Repack MoE experts into 4 KiB-aligned slabs ordered by greedy chain-merging of `(layer, expert_id)` co-firing traces; aligns directly with `sext` `PAGE_BYTES = 4096`. | Align expert/slab boundaries to 4 KiB (sub-multiple of macOS 16 KiB pages) so `mmap` page-ins pull co-firing experts in sequential cluster faults instead of scattered 4K/16K faults. | Pack co-routed `.craft` adapters and `.organ` factor tables into contiguous 4 KiB-aligned bundle extents per domain cluster. |
| **2. Direct Async NVMe DMA Read-Planner** | `plan_coalesced_reads` merges adjacent/within-gap expert blocks into sequential 4 KiB-aligned bursts dispatched over `sexdrive` / `O_DIRECT` DMA rings into pinned staging buffers before `sex-satin` upload. | Bypass page-cache thrashing on SSD spill via `F_NOCACHE` `pread` / `io_uring`-style coalesced `ReadCoalescer` bursts when model + KV exceeds unified memory. | Prefetch missing `.organ`/`.craft` extents in a single coalesced read upon `soma_core::route` selection instead of per-file synchronous reads. |
| **3. TinyLFU Expert/Organ Cache (`strata-cache`)** | `TinyLfuExpertCache` (4-bit Count-Min Sketch + Window LRU + SLRU) manages the 8 GB VRAM resident expert slots, replacing raw `State::expert_hits` and preventing one-hit-wonder experts from evicting hot spine experts. | Bounds resident expert/panel working set within a target unified-memory ceiling (leaving headroom for Metal KV cache and `Blob::release`). | Replaces naive LRU in Tier 2 `.craft`/`.organ` slot management so always-hot structural organs stay pinned against rare one-off skill queries. |
| **4. Expert-Centric Prefill Scheduling** | `schedule_expert_centric_prefill` groups `Model::prefill_chunk` routes by `(layer, expert_id)`, reading each active expert once per layer per batch and dispatching batched rows through `sex-bobbin` SPIR-V kernels. | Eliminates redundant expert weight walks across `n` prompt tokens in `Model::prefill_chunk`, unlocking Metal 4 `matmul2d` / SME2 tile efficiency on `Ffn::Moe`. | Groups batched multi-turn or `--parallel N` requests sharing the same `.craft`/`.organ` overlays so each Tier 2 module is applied once per batch. |
| **5. Speculative Decoding Amortization** | Pairs `Session::complete` (`Params.draft = 8`) and `Model::verify` with expert-centric batching: 4–8 drafted tokens share a single `(layer, expert_id)` DMA fetch per pass, amortizing NVMe/PCIe latency by 4–8×. | On M5 Ultra SSD-spilled 70B+ MoE, `verify()` checks up to 8 drafted tokens per expert load, converting bandwidth-bound SSD stalls into compute-amortized verification passes. | Draft-verify passes over active `.craft` adapters keep the same mounted Tier 2 craft set across the entire verification window with zero re-paging. |

---

## 4. Implemented Modules & Observed Verification

### 4.1 `no_std` Rust Implementation (`crates/soma-core/src/strata_pager.rs`)
- **Zero `std`, pure Rust, bounded memory:** Compiles cleanly under `#![cfg_attr(not(feature = "std"), no_std)]` using only `alloc`.
- **Coalesced DMA planner:** `plan_coalesced_reads(requests: &[ExpertBlockRequest], max_gap_bytes: u64) -> Vec<CoalescedRead>` normalizes every request to `[align_down_4k(off), align_up_4k(off + len))`, sorts deterministically, and merges adjacent or within-gap requests into contiguous 4 KiB-aligned bursts.
- **W-TinyLFU expert cache:** `TinyLfuExpertCache` combines a 4-bit Count-Min Sketch (with periodic counter halving on `reset_threshold`) with a Window LRU and Segmented LRU (probation + protected), exposing `access(layer, expert_id)`, `admit(layer, expert_id)`, `select_victim()`, and `hit_rate()`.
- **Expert-centric prefill scheduler:** `schedule_expert_centric_prefill(routes: &[TokenExpertRoute]) -> Vec<ExpertPrefillGroup>` groups token routing assignments by `(layer, expert_id)` with deterministic `(layer, expert_id, token_idx)` ordering.

### 4.2 Python Implementation (`packages/soma-harness/soma/strata_pager.py`)
- **`CoActivationLayoutPlanner`:** Greedy chain-merging over the empirical co-activation graph (`record_traces`, `build_plan`), placing co-firing experts or `.organ`/`.craft` modules physically adjacent on 4096-byte boundaries (`LayoutPlan.estimate_seeks`).
- **`TinyLfuCache` + `LruCache`:** Deterministic cross-run hashing (`blake2b`) with W-TinyLFU admission and eviction.
- **`ReadCoalescer` & `ExpertCentricPrefillScheduler`:** Mirror the Rust `no_std` planner and support `StrataPrefetchPlanner` for unified MoE + Tier 2 `.organ`/`.craft` benchmarking.

---

## 5. Drop-In Integration Checklist (Zebra & Vegavis)

### 5.1 Zebra (`crates/zebra`, `crates/zebra-cli`, `crates/zebra-metal`)
1. **Replace token-by-token `Ffn::Moe` prefill loop (`crates/zebra/src/model.rs:796–805`):**
   - Compute router logits for all `n` tokens in the chunk via `ops::matmat(pool, router, ...)`.
   - Collect `Vec<TokenExpertRoute>` for the layer and call `soma_core::strata_pager::schedule_expert_centric_prefill(&routes)`.
   - Iterate over the deduplicated `ExpertPrefillGroup` list, loading/executing each expert once for all its assigned tokens.
2. **Replace `State::expert_hits` tiering heuristic with `TinyLfuExpertCache` (`crates/zebra/src/model.rs:336, 844`):**
   - Instantiate `TinyLfuExpertCache::new(vram_expert_slots)` inside the `Accel` / tiering manager.
   - On miss, query `select_victim()` / `admit(layer, expert_id)` to decide VRAM residency vs streaming execution, avoiding cold-expert thrashing.
3. **Wire `plan_coalesced_reads` into `Blob` & SexOS Stage Z4/Z6 (`crates/zebra-cli/src/blob.rs`, `sexdrive`):**
   - Add an offline/import-time `CoActivationLayoutPlanner` pass to `zebra import` so MoE expert tensors are emitted on 4096-byte boundaries in co-activation chain order.
   - Feed cache-miss `(offset_bytes, len_bytes, expert_id)` extents through `plan_coalesced_reads(&reqs, DEFAULT_MAX_GAP_BYTES)` before submitting `O_DIRECT` / `sexdrive` DMA reads.
4. **Couple `Session::complete` speculative verify with expert prefetch (`crates/zebra/src/session.rs:235–270`):**
   - Keep `Params.draft = 8` active on MoE models; run `Model::verify` through the expert-centric prefill path so 4–8 draft tokens share one coalesced expert fetch per layer.
5. **Pin async I/O prefetch thread away from compute pool (`scripts/zebra_worker_placement_bench.py`):**
   - Dedicate a non-pool CPU core to the NVMe/DMA coalescer ring (mirroring the `free` CPU placement in `zebra_worker_placement_bench.py`) so compute workers never stall on page-in syscalls.

### 5.2 Vegavis & Soma Tier 2 (`apps/vegavis/src/soma.rs`, `packages/soma-harness`)
1. **Tier 2 `.craft` / `.organ` cache:** Wrap mounted `.craft` adapters and `.egm.safetensors` / Holographic VSA `.organ` slots in `TinyLfuCache` alongside `soma_core::route::route` (`MAX_ON_DEMAND = 4`).
2. **Co-activation layout for bundles:** Run `CoActivationLayoutPlanner` over `experience.jsonl` craft co-occurrence logs during nightly `soma learn` compaction so co-mounted `.craft` + `.organ` assets sit contiguously on 4 KiB boundaries.
3. **Batch prefetch before Zebra `/v1/chat/completions`:** Invoke `StrataPrefetchPlanner.plan_prefill_step` before dispatching requests with `crafts: [{id, scale}]` to Zebra so missing Tier 2 payloads arrive in a single coalesced 4 KiB-aligned read burst.
