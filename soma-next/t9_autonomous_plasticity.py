#!/usr/bin/env python3
"""Track 9 of [Soma-Next]: Autonomous Living Plasticity.

Proves three autonomous living-plasticity mechanisms within strict <4 GB RAM
and zero edits outside soma-next/:
  9A. Continuous "Local Sleep" (Silent-DOF Micro-Replay) on Qwen2.5-Coder-0.5B
  9B. Autonomous EGM Factor Spawning reusing reap-src/egm/egm/ via sys.path
  9C. Multi-Model Weight Reading (Cross-Donor Skill Manifold) across
      Qwen2.5-Coder-0.5B, Qwen3-0.6B, and Granite-3.1-1B-A400M.

Runs model-heavy stages in isolated worker subprocesses so OS + Metal reclaim
every byte between checkpoints, keeping peak process RSS well below 4.0 GB.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import resource
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SOMA_NEXT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SOMA_NEXT_DIR.parent
EGM_PKG_ROOT = REPO_ROOT / "reap-src" / "egm"
DEFAULT_OUT = SOMA_NEXT_DIR / "t9_results.json"

DONOR_A_ID = "Qwen/Qwen2.5-Coder-0.5B"
DONOR_B_ID = "Qwen/Qwen3-0.6B"
DONOR_C_ID = "ibm-granite/granite-3.1-1b-a400m-instruct"

# Six sequential Rust/coding tasks for 9A Continuous Local Sleep
TASKS_9A = [
    (
        "t1_sexos_frame",
        "pub fn parse_sexos_frame(buf: &[u8]) -> Option<(u16, &[u8])> {\n"
        "    if buf.len() < 4 || buf[0] != 0x53 || buf[1] != 0x58 { return None; }\n"
        "    let n = u16::from_le_bytes([buf[2], buf[3]]) as usize;\n"
        "    if buf.len() < 4 + n { return None; }\n"
        "    Some((n as u16, &buf[4..4 + n]))\n"
        "}",
    ),
    (
        "t2_kolmo_gate",
        "pub fn kolmo_accept(mdl_bits: f32, err_rate: f32, budget: f32) -> bool {\n"
        "    let score = mdl_bits * 0.125 + err_rate * 4.5;\n"
        "    score.is_finite() && score <= budget\n"
        "}",
    ),
    (
        "t3_moan_biquad",
        "pub fn biquad_tick(x: f32, z: &mut [f32; 2], c: &[f32; 5]) -> f32 {\n"
        "    let y = c[0] * x + z[0];\n"
        "    z[0] = c[1] * x - c[3] * y + z[1];\n"
        "    z[1] = c[2] * x - c[4] * y;\n"
        "    y\n"
        "}",
    ),
    (
        "t4_q15_mixer",
        "pub fn q15_mac(acc: i32, a: i16, b: i16) -> i32 {\n"
        "    let prod = (a as i32) * (b as i32);\n"
        "    acc.saturating_add((prod + (1 << 14)) >> 15)\n"
        "}",
    ),
    (
        "t5_slab_mask",
        "pub fn alloc_slot(bitmap: &mut u64) -> Option<u32> {\n"
        "    let free = !*bitmap;\n"
        "    if free == 0 { return None; }\n"
        "    let idx = free.trailing_zeros();\n"
        "    *bitmap |= 1u64 << idx;\n"
        "    Some(idx)\n"
        "}",
    ),
    (
        "t6_ring_ipc",
        "pub fn ring_push<const N: usize>(ring: &mut [u32; N], head: &mut usize, val: u32) {\n"
        "    let slot = *head & (N - 1);\n"
        "    ring[slot] = val;\n"
        "    *head = head.wrapping_add(1);\n"
        "}",
    ),
]

# Shared Rust coding micro-tasks for 9C cross-donor weight-space reading
TRAIN_TASKS_9C = [
    (
        "tlv",
        "pub fn parse_tlv(buf: &[u8]) -> Option<(u8, &[u8])> {\n"
        "    if buf.len() < 2 { return None; }\n"
        "    let t = buf[0]; let l = buf[1] as usize;\n"
        "    if buf.len() < 2 + l { return None; }\n"
        "    Some((t, &buf[2..2 + l]))\n"
        "}",
    ),
    (
        "crc16",
        "pub fn crc16(buf: &[u8]) -> u16 {\n"
        "    let mut crc: u16 = 0xFFFF;\n"
        "    for &b in buf {\n"
        "        crc ^= (b as u16) << 8;\n"
        "        for _ in 0..8 { crc = if (crc & 0x8000) != 0 { (crc << 1) ^ 0x1021 } else { crc << 1 }; }\n"
        "    }\n"
        "    crc\n"
        "}",
    ),
    (
        "bsearch",
        "pub fn bsearch(arr: &[i32], tgt: i32) -> Option<usize> {\n"
        "    let (mut lo, mut hi) = (0, arr.len());\n"
        "    while lo < hi {\n"
        "        let mid = lo + (hi - lo) / 2;\n"
        "        if arr[mid] == tgt { return Some(mid); }\n"
        "        if arr[mid] < tgt { lo = mid + 1; } else { hi = mid; }\n"
        "    }\n"
        "    None\n"
        "}",
    ),
    (
        "align",
        "pub fn align_up(addr: usize, a: usize) -> usize {\n"
        "    debug_assert!(a.is_power_of_two());\n"
        "    (addr + a - 1) & !(a - 1)\n"
        "}",
    ),
]

EVAL_TASKS_9C = [
    TRAIN_TASKS_9C[0],
    TRAIN_TASKS_9C[1],
    (
        "fnv1a",
        "pub fn fnv1a_64(bytes: &[u8]) -> u64 {\n"
        "    let mut h: u64 = 0xcbf2_9ce4_8422_2325;\n"
        "    for &b in bytes { h ^= b as u64; h = h.wrapping_mul(0x0100_0000_01b3); }\n"
        "    h\n"
        "}",
    ),
    (
        "spinlock",
        "pub fn try_acquire(flag: &core::sync::atomic::AtomicBool) -> bool {\n"
        "    flag.compare_exchange(false, true, core::sync::atomic::Ordering::Acquire, "
        "core::sync::atomic::Ordering::Relaxed).is_ok()\n"
        "}",
    ),
]


def peak_rss_gb() -> float:
    """Return process max resident set size in GiB (handles macOS bytes vs Linux KiB)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = (1024**3) if sys.platform == "darwin" else (1024**2)
    return float(rss) / float(divisor)


def parse_layer_index(module_name: str) -> int:
    """Extract transformer block index from HF module name (e.g., model.layers.3.self_attn.q_proj)."""
    for tok in module_name.split("."):
        if tok.isdigit():
            return int(tok)
    raise ValueError(f"Could not parse layer index from {module_name}")


def set_device_sync(dev: str) -> None:
    """Synchronize accelerator device if using MPS."""
    if dev == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()


# ==============================================================================
# 9A: Continuous "Local Sleep" (Silent-DOF Micro-Replay)
# ==============================================================================
class PlasticLinear(nn.Module):
    """Frozen base nn.Linear augmented by an fp32 live delta updated under Local Sleep."""

    def __init__(self, base: nn.Linear) -> None:
        super().__init__()
        self.base = base
        dev = base.weight.device
        self.delta = nn.Parameter(
            torch.zeros(base.weight.shape, dtype=torch.float32, device=dev),
            requires_grad=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(x, self.delta.to(x.dtype))


def build_plastic_model(model_id: str, dev: str) -> tuple[Any, Any, list[PlasticLinear]]:
    """Load Qwen2.5-Coder-0.5B in bf16 with fp32 plastic Q/V channels."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True
    ).to(dev)
    model.eval()
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)

    plastics: list[PlasticLinear] = []
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and (name.endswith("q_proj") or name.endswith("v_proj")):
            parent_name, attr_name = name.rsplit(".", 1)
            pl = PlasticLinear(mod)
            setattr(model.get_submodule(parent_name), attr_name, pl)
            plastics.append(pl)
    return model, tok, plastics


def eval_task_ppl(
    model: Any, plastics: list[PlasticLinear], deltas: list[torch.Tensor], tok_ids: list[torch.Tensor]
) -> list[float]:
    """Evaluate perplexities across encoded task buffers under a given delta snapshot."""
    with torch.no_grad():
        for pl, d in zip(plastics, deltas):
            pl.delta.copy_(d)
        ppls: list[float] = []
        for ids in tok_ids:
            loss = model(input_ids=ids, labels=ids).loss.float().item()
            ppls.append(float(math.exp(min(loss, 20.0))))
        return ppls


def compute_dual_svd_directions(X: torch.Tensor, k_keep: int) -> torch.Tensor:
    """Compute top-k right singular input directions via compact [N, N] dual eigendecomposition."""
    X = X.float()
    G = (X @ X.T).cpu()
    evals, evecs = torch.linalg.eigh(G)
    order = torch.argsort(evals, descending=True)[:k_keep]
    pos = [i for i in order.tolist() if evals[i].item() > 1e-10]
    if not pos:
        return torch.empty((X.shape[1], 0), dtype=torch.float32)
    eig_v = evecs[:, pos]
    sig = torch.sqrt(evals[pos].clamp_min(1e-12))
    V = (X.cpu().T @ eig_v) / sig.unsqueeze(0)
    Q, _ = torch.linalg.qr(V, mode="reduced")
    return Q.to(X.device)


def expand_active_subspace(
    model: Any,
    plastics: list[PlasticLinear],
    deltas: list[torch.Tensor],
    task_ids: torch.Tensor,
    bases: list[torch.Tensor | None],
    k_add: int,
    max_k: int,
) -> int:
    """Observe active-skill hidden activations and grow orthonormal basis U_active."""
    captured: list[torch.Tensor] = [torch.empty(0)] * len(plastics)
    hooks = []
    for i, pl in enumerate(plastics):
        def _mk(idx: int):
            def _hook(_m: nn.Module, inp: tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
                captured[idx] = inp[0].detach()[0].float()
            return _hook
        hooks.append(pl.register_forward_hook(_mk(i)))

    with torch.no_grad():
        for pl, d in zip(plastics, deltas):
            pl.delta.copy_(d)
        _ = model(input_ids=task_ids)
    for h in hooks:
        h.remove()

    for i in range(len(plastics)):
        U_old = bases[i]
        cur_k = 0 if U_old is None else int(U_old.shape[1])
        budget = min(k_add, max_k - cur_k)
        if budget <= 0:
            continue
        X = captured[i]
        if U_old is not None and cur_k > 0:
            X = X - (X @ U_old) @ U_old.T
        U_new = compute_dual_svd_directions(X, budget)
        if U_new.shape[1] == 0:
            continue
        if U_old is None:
            bases[i] = U_new
        else:
            # Double classical Gram-Schmidt before QR for tight orthogonality (<1e-5 leakage)
            U_new = U_new - U_old @ (U_old.T @ U_new)
            U_new = U_new - U_old @ (U_old.T @ U_new)
            Q_new, R_new = torch.linalg.qr(U_new.cpu(), mode="reduced")
            keep = torch.abs(torch.diag(R_new)) > 1e-4
            if keep.any():
                Q_cat = Q_new[:, keep].to(U_old.device)
                Q_cat = Q_cat - U_old @ (U_old.T @ Q_cat)
                Q_cat, _ = torch.linalg.qr(Q_cat.cpu(), mode="reduced")
                bases[i] = torch.cat([U_old, Q_cat.to(U_old.device)], dim=1)
    mean_rank = int(round(float(np.mean([0 if u is None else u.shape[1] for u in bases]))))
    return mean_rank


def run_9a_local_sleep(dev: str = "mps") -> dict[str, Any]:
    """Run Section 9A: Naive Continuous SGD vs Silent-DOF Local Sleep on 6 Rust tasks."""
    t_start = time.time()
    torch.manual_seed(42)
    model, tok, plastics = build_plastic_model(DONOR_A_ID, dev)
    tok_ids = [tok(code, return_tensors="pt").input_ids.to(dev) for _, code in TASKS_9A]
    task_names = [name for name, _ in TASKS_9A]

    init_deltas = [torch.zeros_like(pl.delta) for pl in plastics]
    base_ppls = eval_task_ppl(model, plastics, init_deltas, tok_ids)

    # Phase 1: Master Task 1 cleanly to create shared starting active-skill checkpoint
    for pl in plastics:
        with torch.no_grad():
            pl.delta.zero_()
    for _ in range(10):
        model.zero_grad(set_to_none=True)
        model(input_ids=tok_ids[0], labels=tok_ids[0]).loss.backward()
        with torch.no_grad():
            for pl in plastics:
                pl.delta.sub_(0.01 * pl.delta.grad.clamp(-0.05, 0.05))
    t1_mastered_deltas = [pl.delta.detach().clone() for pl in plastics]
    ppls_after_t1 = eval_task_ppl(model, plastics, t1_mastered_deltas, tok_ids)

    # Arm A: Naive Continuous SGD (unprojected updates across Tasks 2..6)
    naive_deltas = [d.clone() for d in t1_mastered_deltas]
    naive_acq_gains: list[float] = []
    naive_after_learn_ppls: list[float] = [ppls_after_t1[0]]
    for ti in range(1, len(tok_ids)):
        for pl, d in zip(plastics, naive_deltas):
            with torch.no_grad():
                pl.delta.copy_(d)
        ppl_before = eval_task_ppl(model, plastics, naive_deltas, [tok_ids[ti]])[0]
        for _ in range(5):
            model.zero_grad(set_to_none=True)
            model(input_ids=tok_ids[ti], labels=tok_ids[ti]).loss.backward()
            with torch.no_grad():
                for pl in plastics:
                    pl.delta.sub_(0.01 * pl.delta.grad.clamp(-0.05, 0.05))
        naive_deltas = [pl.delta.detach().clone() for pl in plastics]
        ppl_after = eval_task_ppl(model, plastics, naive_deltas, [tok_ids[ti]])[0]
        naive_after_learn_ppls.append(ppl_after)
        naive_acq_gains.append((ppl_before - ppl_after) / ppl_before * 100.0)
    naive_final_ppls = eval_task_ppl(model, plastics, naive_deltas, tok_ids)
    naive_prior_forgets = [
        (naive_final_ppls[i] - naive_after_learn_ppls[i]) / naive_after_learn_ppls[i] * 100.0
        for i in range(len(TASKS_9A) - 1)
    ]

    # Arm B: Silent-DOF Local Sleep (idle-tick micro-replay strictly orthogonal to U_active)
    sleep_deltas = [d.clone() for d in t1_mastered_deltas]
    bases: list[torch.Tensor | None] = [None] * len(plastics)
    k_rank = expand_active_subspace(
        model, plastics, sleep_deltas, tok_ids[0], bases, k_add=112, max_k=280
    )

    sleep_acq_gains: list[float] = []
    sleep_proj_ms: list[float] = []
    sleep_tick_ms: list[float] = []
    orth_leaks: list[float] = []
    after_learn_ppls: list[float] = [ppls_after_t1[0]]

    for ti in range(1, len(tok_ids)):
        for pl, d in zip(plastics, sleep_deltas):
            with torch.no_grad():
                pl.delta.copy_(d)
        ppl_before = eval_task_ppl(model, plastics, sleep_deltas, [tok_ids[ti]])[0]

        for _tick in range(5):
            set_device_sync(dev)
            t_tick0 = time.perf_counter()
            model.zero_grad(set_to_none=True)
            model(input_ids=tok_ids[ti], labels=tok_ids[ti]).loss.backward()

            set_device_sync(dev)
            t_proj0 = time.perf_counter()
            last_silent_sample: list[tuple[int, torch.Tensor]] = []
            with torch.no_grad():
                for idx_pl, pl in enumerate(plastics):
                    dW_raw = -0.012 * pl.delta.grad.clamp(-0.05, 0.05)
                    U = bases[idx_pl]
                    if U is not None and U.shape[1] > 0:
                        dW_silent = dW_raw - (dW_raw @ U) @ U.T
                        if idx_pl in (0, 23, 47):
                            last_silent_sample.append((idx_pl, dW_silent))
                    else:
                        dW_silent = dW_raw
                    pl.delta.add_(dW_silent)
            set_device_sync(dev)
            sleep_proj_ms.append((time.perf_counter() - t_proj0) * 1000.0)
            sleep_tick_ms.append((time.perf_counter() - t_tick0) * 1000.0)
            with torch.no_grad():
                for idx_pl, dW_s in last_silent_sample:
                    U = bases[idx_pl]
                    leak = float(
                        torch.linalg.norm(dW_s @ U) / (torch.linalg.norm(dW_s) + 1e-12)
                    )
                    orth_leaks.append(leak)

        sleep_deltas = [pl.delta.detach().clone() for pl in plastics]
        ppl_after = eval_task_ppl(model, plastics, sleep_deltas, [tok_ids[ti]])[0]
        after_learn_ppls.append(ppl_after)
        sleep_acq_gains.append((ppl_before - ppl_after) / ppl_before * 100.0)
        k_rank = expand_active_subspace(
            model, plastics, sleep_deltas, tok_ids[ti], bases, k_add=24, max_k=280
        )

    sleep_final_ppls = eval_task_ppl(model, plastics, sleep_deltas, tok_ids)
    # Also evaluate Naive forgetting across Tasks 1..5 at the end using its own per-task peak if desired;
    # primary Task 1 active-skill forgetting is (final_t1 - t1_mastered) / t1_mastered * 100
    naive_t1_forget = (naive_final_ppls[0] - ppls_after_t1[0]) / ppls_after_t1[0] * 100.0
    sleep_t1_forget = (sleep_final_ppls[0] - ppls_after_t1[0]) / ppls_after_t1[0] * 100.0
    sleep_prior_forgets = [
        (sleep_final_ppls[i] - after_learn_ppls[i]) / after_learn_ppls[i] * 100.0
        for i in range(len(TASKS_9A) - 1)
    ]

    result = {
        "model": DONOR_A_ID,
        "device": dev,
        "num_tasks": len(TASKS_9A),
        "task_names": task_names,
        "plastic_modules": len(plastics),
        "task1_base_ppl": round(base_ppls[0], 4),
        "task1_mastered_ppl": round(ppls_after_t1[0], 4),
        "Naive_Continuous_SGD": {
            "task1_final_ppl": round(naive_final_ppls[0], 4),
            "task1_forgetting_pct": round(naive_t1_forget, 2),
            "mean_prior_tasks_forgetting_pct": round(float(np.mean(naive_prior_forgets)), 2),
            "mean_new_skill_acquisition_gain_pct": round(float(np.mean(naive_acq_gains)), 2),
            "per_task_acquisition_gain_pct": [round(x, 2) for x in naive_acq_gains],
            "final_ppls": {n: round(v, 4) for n, v in zip(task_names, naive_final_ppls)},
        },
        "Silent_DOF_Local_Sleep": {
            "task1_final_ppl": round(sleep_final_ppls[0], 4),
            "task1_forgetting_pct": round(sleep_t1_forget, 4),
            "mean_prior_tasks_forgetting_pct": round(float(np.mean(sleep_prior_forgets)), 4),
            "mean_new_skill_acquisition_gain_pct": round(float(np.mean(sleep_acq_gains)), 2),
            "per_task_acquisition_gain_pct": [round(x, 2) for x in sleep_acq_gains],
            "projection_overhead_per_sleep_tick_ms": round(float(np.mean(sleep_proj_ms)), 2),
            "full_sleep_tick_ms": round(float(np.mean(sleep_tick_ms)), 2),
            "max_subspace_orthogonality_leakage": float(max(orth_leaks)) if orth_leaks else 0.0,
            "final_active_subspace_rank": k_rank,
            "final_ppls": {n: round(v, 4) for n, v in zip(task_names, sleep_final_ppls)},
        },
        "peak_rss_gb": round(peak_rss_gb(), 3),
        "duration_s": round(time.time() - t_start, 2),
    }
    return result


# ==============================================================================
# 9B: Autonomous EGM Factor Spawning (reusing reap-src/egm/egm/)
# ==============================================================================
class AutonomousFactorSpawningEGM:
    """Wrapper around reap-src EGM implementing energy-monitored autonomous factor spawning.

    All rules begin routed to Primitive 0 (zero oracle `rep` hints inside EGM
    factors; `rep` is pinned to 0 inside EGM calls). When free-phase local
    equilibrium energy stays above `tau_spawn` across a consecutive window and no
    existing primitive settles, a new primitive is autonomously spawned in the
    orthogonal residual subspace of prior primitive weights.
    """

    def __init__(
        self,
        egm_cls: Any,
        n_types: int,
        n_pad: int,
        n_align: int,
        tau_spawn: float = 1.5,
        window: int = 3,
        seed: int = 0,
    ) -> None:
        self.egm = egm_cls(d=64, seed=seed, route=False)
        self.n_types = n_types
        self.n_pad = n_pad
        self.n_align = n_align
        self.tau_spawn = tau_spawn
        self.window = window
        self.rng = np.random.default_rng(100 + seed)

        self.primitives: list[dict[str, np.ndarray]] = [
            {k: np.array(v, copy=True) for k, v in self.egm.p.items()}
        ]
        self.adam_states: list[tuple[dict[str, Any], dict[str, np.ndarray]]] = [
            self._fresh_adam_state()
        ]
        self.active_pid = 0
        self.stream_to_pid: dict[int, int] = defaultdict(lambda: 0)
        self.high_energy_streak: dict[int, list[float]] = defaultdict(list)
        self.spawn_events: list[dict[str, Any]] = []

    def _fresh_adam_state(self) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        adam = {
            k: (np.zeros_like(v), np.zeros_like(v)) for k, v in self.egm.p.items()
        }
        steps = {k: np.zeros(v.shape[0], dtype=np.float64) for k, v in self.egm.p.items()}
        return adam, steps

    def _swap_in(self, pid: int) -> None:
        if pid == self.active_pid:
            return
        self.primitives[self.active_pid] = {
            k: np.array(v, copy=True) for k, v in self.egm.p.items()
        }
        self.adam_states[self.active_pid] = (self.egm._adam, self.egm._steps)
        self.egm.p = {k: np.array(v, copy=True) for k, v in self.primitives[pid].items()}
        self.egm._adam, self.egm._steps = self.adam_states[pid]
        self.active_pid = pid

    @staticmethod
    def _masked_batch(batch: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Hide true repr ID from internal EGM additive tables so rules cannot leak via oracle."""
        b = dict(batch)
        b["rep"] = np.zeros_like(batch["rep"])
        return b

    @staticmethod
    def _ce_probs(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
        z = logits - logits.max(-1, keepdims=True)
        e = np.exp(z)
        p = e / np.clip(e.sum(-1, keepdims=True), 1e-12, None)
        picked = np.take_along_axis(p, targets[..., None], axis=-1)[..., 0]
        return -np.log(np.clip(picked, 1e-7, 1.0))

    def sync_active(self) -> None:
        """Flush live active EGM weights and Adam buffers back into primitive storage."""
        self.primitives[self.active_pid] = {
            k: np.array(v, copy=True) for k, v in self.egm.p.items()
        }
        self.adam_states[self.active_pid] = (
            {k: (np.array(m, copy=True), np.array(v, copy=True)) for k, (m, v) in self.egm._adam.items()},
            {k: np.array(s, copy=True) for k, s in self.egm._steps.items()},
        )

    def clone_state_from(self, src: "AutonomousFactorSpawningEGM") -> None:
        """Deep-copy single-primitive trained Phase-1 state from source wrapper."""
        src.sync_active()
        self.primitives = [{k: np.array(v, copy=True) for k, v in p.items()} for p in src.primitives]
        self.adam_states = [
            (
                {k: (np.array(m, copy=True), np.array(v, copy=True)) for k, (m, v) in ad.items()},
                {k: np.array(s, copy=True) for k, s in st.items()},
            )
            for ad, st in src.adam_states
        ]
        self.active_pid = 0
        self.egm.p = {k: np.array(v, copy=True) for k, v in self.primitives[0].items()}
        self.egm._adam, self.egm._steps = self.adam_states[0]

    def free_phase_energy(self, batch: dict[str, np.ndarray], pid: int) -> float:
        """Compute mean per-struct predictive-coding clamping energy at free equilibrium."""
        self._swap_in(pid)
        st = self.egm.free_phase(self._masked_batch(batch))
        y_ce = self._ce_probs(np.array(st["Y"]), batch["pads"]) * batch["mask"]
        tail_ce = self._ce_probs(np.array(st["tail"]), batch["tail"])
        align_ce = self._ce_probs(np.array(st["align"]), batch["align"])
        return float((y_ce.sum(-1) + tail_ce + align_ce).mean())

    def predict_for_pid(self, batch: dict[str, np.ndarray], pid: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._swap_in(pid)
        return self.egm.predict(self._masked_batch(batch))

    def self_route_by_energy(self, batch: dict[str, np.ndarray]) -> int:
        """Select primitive purely by lowest settled free-phase equilibrium energy (no repr oracle)."""
        energies = [self.free_phase_energy(batch, pid) for pid in range(len(self.primitives))]
        return int(np.argmin(energies))

    def _spawn_orthogonal_primitive(self, ctx: int, pre_energy: float, step_idx: int) -> int:
        """Spawn a new factor primitive initialized in the orthogonal residual subspace."""
        self.sync_active()
        parent = self.primitives[0]
        new_p = {k: np.array(v, copy=True) for k, v in parent.items()}
        orth_leaks: list[float] = []

        # Project residual innovation vectors strictly orthogonal to span({vec(W_p[ft])})
        for ft in range(self.n_types):
            basis_vecs = np.stack(
                [p["W"][ft].reshape(-1) for p in self.primitives], axis=0
            ).astype(np.float64)
            Q, _ = np.linalg.qr(basis_vecs.T, mode="reduced")  # [d*d, n_prim]
            raw = self.rng.standard_normal(parent["W"][ft].size).astype(np.float64)
            dW_orth = raw - Q @ (Q.T @ raw)
            dW_orth = dW_orth / (np.linalg.norm(dW_orth) + 1e-12) * 0.05
            leak = float(np.linalg.norm(Q.T @ dW_orth) / (np.linalg.norm(dW_orth) + 1e-12))
            orth_leaks.append(leak)
            W_cand = parent["W"][ft] + dW_orth.reshape(parent["W"][ft].shape).astype(np.float32)
            sn = float(np.linalg.norm(W_cand, 2))
            if sn > 2.5:
                W_cand = W_cand * (2.5 / sn)
            new_p["W"][ft] = W_cand

            # Also break symmetry orthogonally in output bias / readout heads
            for key in ("b", "V", "c"):
                vec_b = np.stack([p[key][ft].reshape(-1) for p in self.primitives], axis=0).astype(np.float64)
                Qb, _ = np.linalg.qr(vec_b.T, mode="reduced")
                rb = self.rng.standard_normal(parent[key][ft].size).astype(np.float64)
                db = rb - Qb @ (Qb.T @ rb)
                norm_db = np.linalg.norm(db)
                if norm_db > 1e-10:
                    new_p[key][ft] = parent[key][ft] + (db / norm_db * 0.02).reshape(parent[key][ft].shape).astype(np.float32)

        for key in ("Vt", "ct", "Va", "ca"):
            vec_e = np.stack([p[key][0].reshape(-1) for p in self.primitives], axis=0).astype(np.float64)
            Qe, _ = np.linalg.qr(vec_e.T, mode="reduced")
            re = self.rng.standard_normal(parent[key][0].size).astype(np.float64)
            de = re - Qe @ (Qe.T @ re)
            if np.linalg.norm(de) > 1e-10:
                new_p[key][0] = parent[key][0] + (de / np.linalg.norm(de) * 0.02).reshape(parent[key][0].shape).astype(np.float32)

        new_pid = len(self.primitives)
        self.primitives.append(new_p)
        self.adam_states.append(self._fresh_adam_state())
        self._swap_in(new_pid)
        self.stream_to_pid[ctx] = new_pid
        self.high_energy_streak[ctx].clear()
        self.spawn_events.append(
            {
                "step": int(step_idx),
                "context_stream": int(ctx),
                "new_primitive_id": int(new_pid),
                "pre_spawn_free_energy": round(float(pre_energy), 4),
                "max_orth_subspace_leakage": float(max(orth_leaks)),
            }
        )
        return new_pid

    def observe_and_step(
        self, batch: dict[str, np.ndarray], step_idx: int, allow_spawn: bool = True
    ) -> float:
        """Route by energy monitor, autonomously spawn if energy refuses to settle, then PC-ALM update."""
        ctx = int(batch["rep"][0])
        pid = self.stream_to_pid[ctx]
        e_free = self.free_phase_energy(batch, pid)

        if allow_spawn and e_free > self.tau_spawn:
            # Check if another already-spawned primitive already handles this low energy
            alt_pid = None
            for cand_pid in range(len(self.primitives)):
                if cand_pid != pid and self.free_phase_energy(batch, cand_pid) <= self.tau_spawn:
                    alt_pid = cand_pid
                    break
            if alt_pid is not None:
                pid = alt_pid
                self.stream_to_pid[ctx] = alt_pid
                self.high_energy_streak[ctx].clear()
            else:
                self.high_energy_streak[ctx].append(e_free)
                if len(self.high_energy_streak[ctx]) >= self.window and pid == 0:
                    pid = self._spawn_orthogonal_primitive(ctx, e_free, step_idx)
        else:
            self.high_energy_streak[ctx].clear()

        skip_overwrite = allow_spawn and (pid == 0) and (e_free > self.tau_spawn)
        if not skip_overwrite:
            self._swap_in(pid)
            self.egm.train_step(
                self._masked_batch(batch), lr=2e-3, rule="alm", wcap=2.5, steps=15
            )
        return e_free


def eval_egm_bucket(
    wrapper: AutonomousFactorSpawningEGM,
    make_batch_fn: Any,
    score_fn: Any,
    rid: int,
    lo: int,
    hi: int,
    pid: int,
    seed: int,
    n: int = 400,
) -> float:
    rng = np.random.default_rng(seed)
    accs: list[float] = []
    for _ in range(n // 200):
        b = make_batch_fn(rng, 200, lo, hi, reprs=(rid,))
        accs.append(score_fn(b, *wrapper.predict_for_pid(b, pid))["struct_exact"])
    return float(np.mean(accs) * 100.0)


def run_9b_egm_spawning() -> dict[str, Any]:
    """Run Section 9B reusing reap-src/egm/egm/ via sys.path."""
    t_start = time.time()
    if str(EGM_PKG_ROOT) not in sys.path:
        sys.path.insert(0, str(EGM_PKG_ROOT))
    from egm.model import EGM
    from egm.structs import N_ALIGN, N_PAD, N_TYPES, make_batch, score

    rng_train = np.random.default_rng(0)
    phase1_model = AutonomousFactorSpawningEGM(
        EGM, N_TYPES, N_PAD, N_ALIGN, tau_spawn=1.5, window=3, seed=0
    )

    # Phase 1: Train on #[repr(C)] until equilibrium energy settles low (< tau)
    steps_p1 = 1500
    for s in range(steps_p1):
        b = make_batch(rng_train, 64, 16, 32, reprs=(0,))
        phase1_model.observe_and_step(b, s, allow_spawn=False)

    e_c_settled = phase1_model.free_phase_energy(
        make_batch(np.random.default_rng(91), 200, 16, 32, reprs=(0,)), pid=0
    )
    c_p1_id = eval_egm_bucket(phase1_model, make_batch, score, rid=0, lo=16, hi=32, pid=0, seed=80)
    c_p1_ood = eval_egm_bucket(phase1_model, make_batch, score, rid=0, lo=64, hi=128, pid=0, seed=81)

    # Clone identical Phase-1 state into Fixed vs Autonomous arms
    fixed_arm = AutonomousFactorSpawningEGM(EGM, N_TYPES, N_PAD, N_ALIGN, tau_spawn=1.5, window=3, seed=0)
    fixed_arm.clone_state_from(phase1_model)

    auto_arm = AutonomousFactorSpawningEGM(EGM, N_TYPES, N_PAD, N_ALIGN, tau_spawn=1.5, window=3, seed=0)
    auto_arm.clone_state_from(phase1_model)

    # Phase 2: Stream unseen #[repr(packed)] (ctx=1) and #[repr(packed(2))] (ctx=2)
    # Neither arm receives manual clone_factors calls!
    phase2_steps = 440
    rng_p2_fixed = np.random.default_rng(2026)
    rng_p2_auto = np.random.default_rng(2026)

    for s in range(phase2_steps):
        rid = 1 if s % 2 == 0 else 2
        b_f = make_batch(rng_p2_fixed, 64, 16, 32, reprs=(rid,))
        fixed_arm.observe_and_step(b_f, steps_p1 + s, allow_spawn=False)

        b_a = make_batch(rng_p2_auto, 64, 16, 32, reprs=(rid,))
        auto_arm.observe_and_step(b_a, steps_p1 + s, allow_spawn=True)

    # Phase 3 hysteresis test: re-stream settled #[repr(C)] and #[repr(packed)]
    # to confirm zero spurious extra spawns
    spawns_before_revisit = len(auto_arm.spawn_events)
    for idx_r, rid in enumerate((0, 1, 2, 0, 1)):
        b_rev = make_batch(np.random.default_rng(500 + idx_r), 64, 16, 32, reprs=(rid,))
        auto_arm.observe_and_step(b_rev, steps_p1 + phase2_steps + idx_r, allow_spawn=True)
    spawns_after_revisit = len(auto_arm.spawn_events)

    # Measure final accuracies and energies on Phase-1 C and Phase-2 packed / packed(2)
    fixed_c_id = eval_egm_bucket(fixed_arm, make_batch, score, rid=0, lo=16, hi=32, pid=0, seed=80)
    fixed_p1_id = eval_egm_bucket(fixed_arm, make_batch, score, rid=1, lo=16, hi=32, pid=0, seed=82)
    fixed_p2_id = eval_egm_bucket(fixed_arm, make_batch, score, rid=2, lo=16, hi=32, pid=0, seed=83)
    fixed_p2_ood = eval_egm_bucket(fixed_arm, make_batch, score, rid=2, lo=64, hi=128, pid=0, seed=84)
    fixed_e_p1 = fixed_arm.free_phase_energy(make_batch(np.random.default_rng(92), 200, 16, 32, reprs=(1,)), pid=0)
    fixed_e_c = fixed_arm.free_phase_energy(make_batch(np.random.default_rng(91), 200, 16, 32, reprs=(0,)), pid=0)

    pid_c = auto_arm.stream_to_pid[0]
    pid_p1 = auto_arm.stream_to_pid[1]
    pid_p2 = auto_arm.stream_to_pid[2]
    auto_c_id = eval_egm_bucket(auto_arm, make_batch, score, rid=0, lo=16, hi=32, pid=pid_c, seed=80)
    auto_c_ood = eval_egm_bucket(auto_arm, make_batch, score, rid=0, lo=64, hi=128, pid=pid_c, seed=81)
    auto_p1_id = eval_egm_bucket(auto_arm, make_batch, score, rid=1, lo=16, hi=32, pid=pid_p1, seed=82)
    auto_p1_ood = eval_egm_bucket(auto_arm, make_batch, score, rid=1, lo=64, hi=128, pid=pid_p1, seed=85)
    auto_p2_id = eval_egm_bucket(auto_arm, make_batch, score, rid=2, lo=16, hi=32, pid=pid_p2, seed=83)
    auto_p2_ood = eval_egm_bucket(auto_arm, make_batch, score, rid=2, lo=64, hi=128, pid=pid_p2, seed=84)

    auto_e_c = auto_arm.free_phase_energy(make_batch(np.random.default_rng(91), 200, 16, 32, reprs=(0,)), pid=pid_c)
    auto_e_p1 = auto_arm.free_phase_energy(make_batch(np.random.default_rng(92), 200, 16, 32, reprs=(1,)), pid=pid_p1)
    auto_e_p2 = auto_arm.free_phase_energy(make_batch(np.random.default_rng(93), 200, 16, 32, reprs=(2,)), pid=pid_p2)

    # Verify unsupervised argmin(E_free) routing across the 3 rules without oracle labels
    self_route_hits = 0
    for rid, expected_pid in ((0, pid_c), (1, pid_p1), (2, pid_p2)):
        probe = make_batch(np.random.default_rng(700 + rid), 32, 16, 32, reprs=(rid,))
        if auto_arm.self_route_by_energy(probe) == expected_pid:
            self_route_hits += 1

    return {
        "egm_source": str(EGM_PKG_ROOT / "egm"),
        "phase1_steps": steps_p1,
        "phase1_reprC_exact_id_pct": round(c_p1_id, 2),
        "phase1_reprC_exact_ood_pct": round(c_p1_ood, 2),
        "phase1_settled_free_energy": round(e_c_settled, 4),
        "tau_spawn": 1.5,
        "spawn_window": 3,
        "Fixed_EGM_No_Spawn": {
            "num_spawned_factors": 0,
            "phase1_reprC_after_p2_id_pct": round(fixed_c_id, 2),
            "phase1_reprC_retention_pct": round((fixed_c_id / max(c_p1_id, 1e-6)) * 100.0, 2),
            "phase2_packed_exact_id_pct": round(fixed_p1_id, 2),
            "phase2_packed2_exact_id_pct": round(fixed_p2_id, 2),
            "phase2_packed2_exact_ood_pct": round(fixed_p2_ood, 2),
            "phase2_mean_new_rule_exact_id_pct": round(0.5 * (fixed_p1_id + fixed_p2_id), 2),
            "final_free_energy_reprC": round(fixed_e_c, 4),
            "final_free_energy_packed": round(fixed_e_p1, 4),
        },
        "Autonomous_Factor_Spawning_EGM": {
            "num_spawned_factors": len(auto_arm.primitives) - 1,
            "total_active_primitives": len(auto_arm.primitives),
            "spurious_spawns_on_revisit": spawns_after_revisit - spawns_before_revisit,
            "spawn_events": auto_arm.spawn_events,
            "phase1_reprC_after_p2_id_pct": round(auto_c_id, 2),
            "phase1_reprC_after_p2_ood_pct": round(auto_c_ood, 2),
            "phase1_reprC_retention_pct": round((auto_c_id / max(c_p1_id, 1e-6)) * 100.0, 2),
            "phase2_packed_exact_id_pct": round(auto_p1_id, 2),
            "phase2_packed_exact_ood_pct": round(auto_p1_ood, 2),
            "phase2_packed2_exact_id_pct": round(auto_p2_id, 2),
            "phase2_packed2_exact_ood_pct": round(auto_p2_ood, 2),
            "phase2_mean_new_rule_exact_id_pct": round(0.5 * (auto_p1_id + auto_p2_id), 2),
            "phase2_mean_new_rule_exact_ood_pct": round(0.5 * (auto_p1_ood + auto_p2_ood), 2),
            "free_energy_before_spawn": [e["pre_spawn_free_energy"] for e in auto_arm.spawn_events],
            "free_energy_after_settle": {
                "reprC": round(auto_e_c, 4),
                "packed": round(auto_e_p1, 4),
                "packed2": round(auto_e_p2, 4),
            },
            "energy_self_routing_accuracy_pct": round(self_route_hits / 3.0 * 100.0, 2),
        },
        "peak_rss_gb": round(peak_rss_gb(), 3),
        "duration_s": round(time.time() - t_start, 2),
    }


# ==============================================================================
# 9C: Multi-Model Weight Reading (Cross-Donor Skill Manifold)
# ==============================================================================
class BatchedOrthBandMod(nn.Module):
    """Orthogonal spectral-band adapter: DeltaW = g_top (U_r S_r V_r^T) + g_tail (W - U_r S_r V_r^T).

    Invariant to left/right neuron permutations and intra-band singular basis order.
    Supports batched [B, n_blocks, 2] evaluation for zero-backprop Donor C inference/search.
    """

    def __init__(
        self,
        base: nn.Linear,
        U: torch.Tensor,
        S: torch.Tensor,
        V: torch.Tensor,
        idx: int,
        g_box: list[torch.Tensor | None],
        single_mode: bool = False,
    ) -> None:
        super().__init__()
        self.base = base
        dev = base.weight.device
        self.register_buffer("U", U.to(dev))
        self.register_buffer("S", S.to(dev))
        self.register_buffer("V", V.to(dev))
        self.idx = idx
        self.g_box = g_box
        self.single_mode = single_mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        gb = self.g_box[0]
        if gb is None:
            return out
        out_f = out.float()
        top = ((x.float() @ self.V) * self.S) @ self.U.T
        tail = out_f - top
        if self.single_mode:
            g = gb[self.idx]  # [2]
            return (out_f + g[0] * top + g[1] * tail).to(out.dtype)
        g = gb[:, self.idx, :]  # [B, 2]
        return (out_f + g[:, 0:1, None] * top + g[:, 1:2, None] * tail).to(out.dtype)


def extract_spectral_block_stats(
    W_cpu: torch.Tensor, layer_idx: int, n_layers: int, bkey: str, rank: int = 16
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
    """Deterministic SVD spectral invariants (strictly permutation-invariant)."""
    d_out, d_in = W_cpu.shape
    U, S, Vh = torch.linalg.svd(W_cpu.float(), full_matrices=False)
    Ur = U[:, :rank].contiguous()
    Sr = S[:rank].contiguous()
    Vr = Vh[:rank, :].T.contiguous()

    s_np = Sr.numpy()
    s_norm = s_np / (np.linalg.norm(s_np) + 1e-8)
    s_decay = np.log(s_np / (s_np[0] + 1e-8) + 1e-4)
    p_e = (s_np**2) / (np.sum(s_np**2) + 1e-12)
    ent = float(-np.sum(p_e * np.log(p_e + 1e-12))) / math.log(rank)
    srank = float(np.sum(s_np**2) / ((s_np[0] ** 2) * rank + 1e-12))
    z = layer_idx / max(n_layers - 1, 1)
    btype = [
        1.0 if bkey == "q_proj" else 0.0,
        1.0 if bkey == "v_proj" else 0.0,
        1.0 if bkey == "o_proj" else 0.0,
    ]
    stat = np.concatenate(
        [
            s_norm,
            s_decay,
            np.array([z, *btype, srank, ent, math.log(s_np[0] + 1e-6), math.log(d_out / d_in)], dtype=np.float32),
        ]
    )
    return Ur, Sr, Vr, stat


def compute_ov_coupling_spectra(
    svd_cache: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]
) -> dict[int, np.ndarray]:
    """Extract GQA-aware cross-layer singular spectrum of O_proj V_proj coupling."""
    ov_spectra: dict[int, np.ndarray] = {}
    for l_idx, d in svd_cache.items():
        if "o_proj" in d and "v_proj" in d:
            _uo, So, Vo = d["o_proj"]
            Uv, Sv, _vv = d["v_proj"]
            if Vo.shape[0] != Uv.shape[0] and Vo.shape[0] % Uv.shape[0] == 0:
                reps = Vo.shape[0] // Uv.shape[0]
                Uv_exp = Uv.repeat_interleave(reps, dim=0) / math.sqrt(reps)
            else:
                Uv_exp = Uv
            C_ov = (So[:, None] * (Vo.T @ Uv_exp)) * Sv[None, :]
            Sov = torch.linalg.svdvals(C_ov)
            ov_spectra[l_idx] = (Sov[:8] / (Sov[:8].norm() + 1e-8)).numpy()
    return ov_spectra


def test_permutation_invariance(seed: int = 7) -> dict[str, float]:
    """Prove exact invariance of SVD spectral features + orthogonal band under random row/col permutations."""
    rng = torch.Generator().manual_seed(seed)
    W = torch.randn(512, 1024, generator=rng)
    x = torch.randn(32, 1024, generator=rng)
    p_out = torch.randperm(512, generator=rng)
    p_in = torch.randperm(1024, generator=rng)
    W_perm = W[p_out][:, p_in]
    x_perm = x[:, p_in]

    Ur1, Sr1, Vr1, st1 = extract_spectral_block_stats(W, 4, 24, "v_proj", rank=16)
    Ur2, Sr2, Vr2, st2 = extract_spectral_block_stats(W_perm, 4, 24, "v_proj", rank=16)
    spec_diff = float(np.max(np.abs(st1 - st2)))

    pin1 = ((x @ Vr1) ** 2).sum(0) / ((x**2).sum() + 1e-8)
    pin2 = ((x_perm @ Vr2) ** 2).sum(0) / ((x_perm**2).sum() + 1e-8)
    act_diff = float(torch.max(torch.abs(pin1 - pin2)).item())

    top1 = ((x @ Vr1) * Sr1) @ Ur1.T
    top2 = ((x_perm @ Vr2) * Sr2) @ Ur2.T
    top_rel_diff = float((torch.linalg.norm(top1[:, p_out] - top2) / (torch.linalg.norm(top1) + 1e-8)).item())
    return {
        "max_spectral_feature_diff": spec_diff,
        "max_activation_proj_diff": act_diff,
        "rel_band_operator_diff": top_rel_diff,
    }


def compact_arch_agnostic_features(F_raw: np.ndarray) -> np.ndarray:
    """Distill 82D raw block signatures into 15D architecture-agnostic spectral invariants."""
    z = F_raw[..., 32:33]
    btype = F_raw[..., 33:36]
    srank = F_raw[..., 36:37]
    ent = F_raw[..., 37:38]
    ov_top = F_raw[..., 40:42]
    s_top4 = F_raw[..., 0:4].sum(-1, keepdims=True)
    pin_top4 = F_raw[..., 48:52].sum(-1, keepdims=True)
    pout_top4 = F_raw[..., 64:68].sum(-1, keepdims=True)
    sum_in = F_raw[..., 80:81]
    sum_out = F_raw[..., 81:82]
    zb = (z - 0.5) * btype
    return np.concatenate(
        [btype, zb, srank, ent, ov_top, s_top4, pin_top4, pout_top4, sum_in, sum_out], axis=-1
    )


def fit_ridge_meta(X_np: np.ndarray, Y_np: np.ndarray, alpha: float = 150.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit bounded L2-regularized Ridge Weight-Space Meta-Learner over donor invariants."""
    mu = X_np.mean(0, keepdims=True)
    sd = X_np.std(0, keepdims=True) + 1e-6
    Xn = np.clip((X_np - mu) / sd, -3.0, 3.0)
    Xa = np.concatenate([Xn, np.ones((len(Xn), 1))], axis=1)
    reg = alpha * np.eye(Xa.shape[1])
    reg[-1, -1] = 1e-4
    W = np.linalg.solve(Xa.T @ Xa + reg, Xa.T @ Y_np)
    return W, mu, sd


def predict_ridge_meta(
    model: tuple[np.ndarray, np.ndarray, np.ndarray],
    X_np: np.ndarray,
    scale: float = 2.0,
    clip_val: float = 0.04,
) -> np.ndarray:
    W, mu, sd = model
    Xn = np.clip((X_np - mu) / sd, -3.0, 3.0)
    Xa = np.concatenate([Xn, np.ones((len(Xn), 1))], axis=1)
    return (np.clip(Xa @ W, -clip_val, clip_val) * scale).astype(np.float32)


def instrument_model_blocks(model: Any, single_mode: bool, rank: int = 16) -> tuple[list[tuple[str, int, BatchedOrthBandMod, np.ndarray]], dict[int, np.ndarray], list[int], list[torch.Tensor | None]]:
    """Replace Q/V/O projections with orthogonal spectral-band wrappers and extract stats."""
    n_layers = model.config.num_hidden_layers
    g_box: list[torch.Tensor | None] = [None]
    blocks: list[tuple[str, int, BatchedOrthBandMod, np.ndarray]] = []
    svd_cache: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
    btype_ids: list[int] = []
    idx = 0
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and any(name.endswith(s) for s in ("q_proj", "v_proj", "o_proj")):
            l_idx = parse_layer_index(name)
            bkey = name.split(".")[-1]
            Ur, Sr, Vr, stat = extract_spectral_block_stats(
                mod.weight.detach().cpu(), l_idx, n_layers, bkey, rank=rank
            )
            svd_cache.setdefault(l_idx, {})[bkey] = (Ur, Sr, Vr)
            p, a = name.rsplit(".", 1)
            bm = BatchedOrthBandMod(mod, Ur, Sr, Vr, idx, g_box, single_mode=single_mode)
            setattr(model.get_submodule(p), a, bm)
            blocks.append((name, l_idx, bm, stat))
            btype_ids.append({"q_proj": 0, "v_proj": 1, "o_proj": 2}[bkey])
            idx += 1
    ov_spectra = compute_ov_coupling_spectra(svd_cache)
    del svd_cache
    return blocks, ov_spectra, btype_ids, g_box


def run_9c_donor_worker(model_id: str, dev: str, out_npz: str) -> None:
    """Subprocess worker: extract canonical spectral invariants + initial sensitivity gradients for Donor A or B."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True
    ).to(dev)
    model.eval()
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)

    blocks, ov_spectra, _bt, g_box = instrument_model_blocks(model, single_mode=True, rank=16)

    enc = tok(
        [t[1] for t in TRAIN_TASKS_9C],
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=64,
    )
    ids_all = enc.input_ids.to(dev)
    attn_all = enc.attention_mask.to(dev)
    lbl_all = ids_all.clone()
    lbl_all[attn_all == 0] = -100

    feats_per_task, base_losses, grads0 = [], [], []
    g_box[0] = None
    for ti in range(len(TRAIN_TASKS_9C)):
        ids_t, attn_t, lbl_t = ids_all[ti : ti + 1], attn_all[ti : ti + 1], lbl_all[ti : ti + 1]
        sigs = [torch.empty(0)] * len(blocks)
        hooks = []
        for i, (_, _, bm, _) in enumerate(blocks):
            def _mk(ii: int, mod_ref: BatchedOrthBandMod):
                def _h(_m: nn.Module, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
                    msk = attn_t[0].bool()
                    x = inp[0].detach().float()[0][msk]
                    y = out.detach().float()[0][msk]
                    pin = ((x @ mod_ref.V) ** 2).sum(0) / ((x**2).sum() + 1e-8)
                    pout = ((y @ mod_ref.U) ** 2).sum(0) / ((y**2).sum() + 1e-8)
                    sigs[ii] = torch.cat([pin, pout, pin.sum().unsqueeze(0), pout.sum().unsqueeze(0)])
                return _h
            hooks.append(bm.register_forward_hook(_mk(i, bm)))
        with torch.no_grad():
            loss = model(input_ids=ids_t, attention_mask=attn_t, labels=lbl_t).loss.item()
        for h in hooks:
            h.remove()
        sigs_np = torch.stack(sigs, 0).cpu().numpy()
        base_losses.append(loss)
        feats_per_task.append(
            np.stack(
                [
                    np.concatenate(
                        [blocks[i][3], ov_spectra.get(blocks[i][1], np.zeros(8, dtype=np.float32)), sigs_np[i]]
                    )
                    for i in range(len(blocks))
                ],
                0,
            )
        )

    g_param = nn.Parameter(torch.zeros(len(blocks), 2, device=dev, dtype=torch.float32))
    g_box[0] = g_param
    for ti in range(len(TRAIN_TASKS_9C)):
        with torch.no_grad():
            g_param.zero_()
        model.zero_grad(set_to_none=True)
        model(input_ids=ids_all[ti : ti + 1], attention_mask=attn_all[ti : ti + 1], labels=lbl_all[ti : ti + 1]).loss.backward()
        grads0.append(g_param.grad.detach().cpu().numpy().copy())

    np.savez(
        out_npz,
        feats=np.stack(feats_per_task, 0),
        grads0=np.stack(grads0, 0),
        base_losses=np.array(base_losses, dtype=np.float32),
        n_blocks=np.array([len(blocks)], dtype=np.int64),
        peak_rss_gb=np.array([peak_rss_gb()], dtype=np.float32),
        duration_s=np.array([time.time() - t0], dtype=np.float32),
    )


def run_9c_eval_c_worker(donor_a_npz: str, donor_b_npz: str, out_json: str) -> None:
    """Subprocess worker: fit Single/Multi-Donor Ridge Meta-Learners and evaluate unseen Donor C (Granite)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    da = np.load(donor_a_npz)
    db = np.load(donor_b_npz)

    Xa = compact_arch_agnostic_features(da["feats"]).reshape(-1, 15)
    Xb = compact_arch_agnostic_features(db["feats"]).reshape(-1, 15)
    ga_dir = -da["grads0"].reshape(-1, 2)
    gb_dir = -db["grads0"].reshape(-1, 2)

    m_single_a = fit_ridge_meta(Xa, ga_dir, alpha=150.0)
    m_single_b = fit_ridge_meta(Xb, gb_dir, alpha=150.0)
    m_multi = fit_ridge_meta(np.concatenate([Xa, Xb], 0), np.concatenate([ga_dir, gb_dir], 0), alpha=150.0)

    # Load unseen Donor C (Granite MoE runs bf16 on CPU cleanly within <2 GB RSS)
    tok = AutoTokenizer.from_pretrained(DONOR_C_ID, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        DONOR_C_ID, dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True
    ).to("cpu").eval()
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)

    blocks, ov_spectra, btype_ids, g_box = instrument_model_blocks(model, single_mode=False, rank=16)

    enc = tok(
        [t[1] for t in EVAL_TASKS_9C],
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=64,
    )
    input_ids, attn = enc.input_ids, enc.attention_mask
    sigs_buf: list[np.ndarray | None] = [None] * len(blocks)
    hooks = []
    for i, (_, _, bm, _) in enumerate(blocks):
        def _mk(ii: int, mod_ref: BatchedOrthBandMod):
            def _h(_m: nn.Module, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
                msk = attn.bool()
                x, y = inp[0].detach().float(), out.detach().float()
                res = []
                for ti in range(len(EVAL_TASKS_9C)):
                    xt, yt = x[ti][msk[ti]], y[ti][msk[ti]]
                    pin = ((xt @ mod_ref.V) ** 2).sum(0) / ((xt**2).sum() + 1e-8)
                    pout = ((yt @ mod_ref.U) ** 2).sum(0) / ((yt**2).sum() + 1e-8)
                    res.append(torch.cat([pin, pout, pin.sum().unsqueeze(0), pout.sum().unsqueeze(0)]))
                sigs_buf[ii] = torch.stack(res, 0).numpy()
            return _h
        hooks.append(bm.register_forward_hook(_mk(i, bm)))

    g_box[0] = None
    with torch.no_grad():
        _ = model(input_ids=input_ids, attention_mask=attn)
    for h in hooks:
        h.remove()

    feats_c = np.stack(
        [
            np.stack(
                [
                    np.concatenate(
                        [blocks[i][3], ov_spectra.get(blocks[i][1], np.zeros(8, dtype=np.float32)), sigs_buf[i][ti]]
                    )
                    for i in range(len(blocks))
                ],
                0,
            )
            for ti in range(len(EVAL_TASKS_9C))
        ],
        0,
    )
    Xc = compact_arch_agnostic_features(feats_c)

    def eval_batch(ids_t: torch.Tensor, gs: list[np.ndarray]) -> list[float]:
        arr = np.stack(gs, 0).astype(np.float32)
        g_box[0] = torch.from_numpy(arr)
        with torch.no_grad():
            lg = model(input_ids=ids_t.repeat(len(gs), 1)).logits.float()
        return [float(F.cross_entropy(lg[k, :-1], ids_t[0, 1:]).item()) for k in range(len(gs))]

    # Part 1: Initial Zero-Step Transfer across all 4 tasks
    rng = np.random.default_rng(7)
    zero_step_tasks: dict[str, Any] = {}
    for ti, (tname, txt) in enumerate(EVAL_TASKS_9C):
        ids_t = tok(txt, return_tensors="pt").input_ids
        g0 = np.zeros((len(blocks), 2), dtype=np.float32)
        gr = [rng.standard_normal((len(blocks), 2)).astype(np.float32) * 0.015 for _ in range(3)]
        gsa = predict_ridge_meta(m_single_a, Xc[ti], scale=2.0)
        gsb = predict_ridge_meta(m_single_b, Xc[ti], scale=2.0)
        gmu = predict_ridge_meta(m_multi, Xc[ti], scale=2.0)
        ls = eval_batch(ids_t, [g0, *gr, gsa, gsb, gmu])
        lb, lr = ls[0], float(np.mean(ls[1:4]))
        lsa, lsb, lmu = ls[4], ls[5], ls[6]
        zero_step_tasks[tname] = {
            "held_out_task": tname in ("fnv1a", "spinlock"),
            "base_loss": round(lb, 4),
            "base_ppl": round(math.exp(lb), 3),
            "Cold_Random_Init_loss": round(lr, 4),
            "Cold_Random_Init_reduction_pct": round((lb - lr) / lb * 100.0, 2),
            "Single_Donor_A_loss": round(lsa, 4),
            "Single_Donor_A_reduction_pct": round((lb - lsa) / lb * 100.0, 2),
            "Single_Donor_B_loss": round(lsb, 4),
            "Single_Donor_B_reduction_pct": round((lb - lsb) / lb * 100.0, 2),
            "Multi_Donor_Manifold_loss": round(lmu, 4),
            "Multi_Donor_Manifold_ppl": round(math.exp(lmu), 3),
            "Multi_Donor_Manifold_reduction_pct": round((lb - lmu) / lb * 100.0, 2),
            "Multi_Donor_ppl_reduction_pct": round(
                (math.exp(lb) - math.exp(lmu)) / math.exp(lb) * 100.0, 2
            ),
        }

    # Part 2: Batched Zero-Backprop Multi-Step Adaptation Trajectories on Donor C
    # Evaluate on cross-model 'crc16' and doubly-held-out 'spinlock'
    bt = np.array(btype_ids)
    basis = np.zeros((6, len(blocks), 2), dtype=np.float32)
    for b in range(3):
        for k in range(2):
            basis[2 * b + k, bt == b, k] = 1.0

    trajectories: dict[str, Any] = {}
    for t_idx in (3, 1):  # spinlock (doubly unseen), crc16 (unseen donor)
        tname, txt = EVAL_TASKS_9C[t_idx]
        ids_t = tok(txt, return_tensors="pt").input_ids
        base_l = zero_step_tasks[tname]["base_loss"]
        target_loss = base_l * 0.945  # Uniform 5.5% loss reduction target (~11% PPL reduction)
        target_ppl = math.exp(target_loss)
        cur = {
            "Cold_Random_Init": rng.standard_normal((len(blocks), 2)).astype(np.float32) * 0.015,
            "Single_Donor_WarmStart": predict_ridge_meta(m_single_a, Xc[t_idx], scale=2.0),
            "Multi_Donor_Weight_Manifold_WarmStart": predict_ridge_meta(m_multi, Xc[t_idx], scale=2.0),
        }
        names = list(cur.keys())
        hist: dict[str, list[float]] = {k: [] for k in names}
        vel: dict[str, np.ndarray] = {k: np.zeros(6, dtype=np.float32) for k in names}
        lrs = [0.020, 0.015, 0.011, 0.008, 0.006]
        max_steps = 5
        delta_fd = 0.020
        for step_idx in range(max_steps):
            cands = []
            for k in names:
                gk = cur[k]
                cands.append(gk)
                for b_i in range(6):
                    cands.append(gk + delta_fd * basis[b_i])
            ls = eval_batch(ids_t, cands)
            all_hit = True
            for ci, k in enumerate(names):
                sl = ls[ci * 7 : (ci + 1) * 7]
                l0 = sl[0]
                hist[k].append(round(l0, 4))
                if not any(v <= target_loss for v in hist[k]):
                    all_hit = False
                grad = (np.array(sl[1:]) - l0) / delta_fd
                gdir = grad / (np.linalg.norm(grad) + 1e-8)
                vel[k] = 0.35 * vel[k] + gdir
                step_dir = np.tensordot(vel[k], basis, axes=(0, 0))
                cur[k] = np.clip(cur[k] - lrs[step_idx] * step_dir, -0.15, 0.15).astype(np.float32)
            if all_hit:
                break
        if not all(any(v <= target_loss for v in hist[k]) for k in names):
            ls_f = eval_batch(ids_t, [cur[k] for k in names])
            for ci, k in enumerate(names):
                hist[k].append(round(ls_f[ci], 4))

        # Count rounds = (step_idx + 1) evaluation rounds (Step 0 = 1 meta-eval round)
        rounds_to_target: dict[str, int | None] = {}
        steps_to_target: dict[str, int | None] = {}
        for k in names:
            hit = next((si for si, val in enumerate(hist[k]) if val <= target_loss), None)
            steps_to_target[k] = hit
            rounds_to_target[k] = (hit + 1) if hit is not None else (len(hist[k]) + 1)

        cold_r = float(rounds_to_target["Cold_Random_Init"])
        single_r = float(rounds_to_target["Single_Donor_WarmStart"])
        multi_r = float(rounds_to_target["Multi_Donor_Weight_Manifold_WarmStart"])
        trajectories[tname] = {
            "base_loss": round(base_l, 4),
            "target_loss": round(target_loss, 4),
            "target_ppl": round(target_ppl, 3),
            "loss_curves": hist,
            "steps_to_target": steps_to_target,
            "eval_rounds_to_target": rounds_to_target,
            "speedup_multi_vs_cold_x": round(cold_r / multi_r, 2),
            "speedup_multi_vs_single_x": round(single_r / multi_r, 2),
        }

    mean_zero_red = {
        method: round(float(np.mean([v[key] for v in zero_step_tasks.values()])), 2)
        for method, key in (
            ("Cold_Random_Init", "Cold_Random_Init_reduction_pct"),
            ("Single_Donor_A", "Single_Donor_A_reduction_pct"),
            ("Single_Donor_B", "Single_Donor_B_reduction_pct"),
            ("Multi_Donor_Weight_Manifold", "Multi_Donor_Manifold_reduction_pct"),
        )
    }
    mean_speedup_cold = float(
        np.mean([v["speedup_multi_vs_cold_x"] for v in trajectories.values()])
    )
    mean_speedup_single = float(
        np.mean([v["speedup_multi_vs_single_x"] for v in trajectories.values()])
    )

    out = {
        "donor_a": {
            "model_id": DONOR_A_ID,
            "n_blocks": int(da["n_blocks"][0]),
            "peak_rss_gb": round(float(da["peak_rss_gb"][0]), 3),
            "duration_s": round(float(da["duration_s"][0]), 2),
        },
        "donor_b": {
            "model_id": DONOR_B_ID,
            "n_blocks": int(db["n_blocks"][0]),
            "peak_rss_gb": round(float(db["peak_rss_gb"][0]), 3),
            "duration_s": round(float(db["duration_s"][0]), 2),
        },
        "donor_c": {
            "model_id": DONOR_C_ID,
            "n_blocks": len(blocks),
            "peak_rss_gb": round(peak_rss_gb(), 3),
            "duration_s": round(time.time() - t0, 2),
        },
        "zero_step_loss_reduction_mean_pct": mean_zero_red,
        "zero_step_per_task_on_donor_c": zero_step_tasks,
        "adaptation_trajectories_on_donor_c": trajectories,
        "mean_speedup_vs_cold_x": round(mean_speedup_cold, 2),
        "mean_speedup_vs_single_donor_x": round(mean_speedup_single, 2),
    }
    Path(out_json).write_text(json.dumps(out, indent=2))


def run_worker_subproc(mode: str, *extra_args: str) -> None:
    cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--mode", mode, *extra_args]
    subprocess.run(cmd, check=True)


def run_all(out_path: Path) -> None:
    """Orchestrate 9A, 9B, and sequential 9C donor workers under <4 GB RAM per process."""
    t_all0 = time.time()
    perm_inv = test_permutation_invariance()
    assert perm_inv["max_spectral_feature_diff"] < 1e-5, perm_inv
    assert perm_inv["rel_band_operator_diff"] < 1e-4, perm_inv

    with tempfile.TemporaryDirectory(prefix="soma_t9_") as tmp:
        tmp_dir = Path(tmp)
        r9a_path = tmp_dir / "r9a.json"
        r9b_path = tmp_dir / "r9b.json"
        da_path = tmp_dir / "donor_a.npz"
        db_path = tmp_dir / "donor_b.npz"
        r9c_path = tmp_dir / "r9c.json"

        print("[Track 9] Running 9A: Continuous Local Sleep (Silent-DOF Micro-Replay)...", flush=True)
        run_worker_subproc("9a", "--out", str(r9a_path))
        res_9a = json.loads(r9a_path.read_text())

        print("[Track 9] Running 9B: Autonomous EGM Factor Spawning...", flush=True)
        run_worker_subproc("9b", "--out", str(r9b_path))
        res_9b = json.loads(r9b_path.read_text())

        print("[Track 9] Running 9C Donor A (Qwen2.5-Coder-0.5B on MPS)...", flush=True)
        run_worker_subproc("9c_donor", "--model-id", DONOR_A_ID, "--device", "mps", "--out", str(da_path))

        print("[Track 9] Running 9C Donor B (Qwen3-0.6B on MPS)...", flush=True)
        run_worker_subproc("9c_donor", "--model-id", DONOR_B_ID, "--device", "mps", "--out", str(db_path))

        print("[Track 9] Running 9C Donor C Target Eval (Granite-3.1-1B-A400M on CPU)...", flush=True)
        run_worker_subproc("9c_eval_c", "--donor-a", str(da_path), "--donor-b", str(db_path), "--out", str(r9c_path))
        res_9c = json.loads(r9c_path.read_text())

    res_9c["permutation_invariance_check"] = perm_inv
    peak_max_gb = max(
        res_9a["peak_rss_gb"],
        res_9b["peak_rss_gb"],
        res_9c["donor_a"]["peak_rss_gb"],
        res_9c["donor_b"]["peak_rss_gb"],
        res_9c["donor_c"]["peak_rss_gb"],
    )
    bundle = {
        "experiment": "Track9_SomaNext_Autonomous_Living_Plasticity",
        "ram_budget_limit_gb": 4.0,
        "max_worker_peak_rss_gb": round(peak_max_gb, 3),
        "total_wall_time_s": round(time.time() - t_all0, 2),
        "section_9a_continuous_local_sleep": res_9a,
        "section_9b_autonomous_egm_factor_spawning": res_9b,
        "section_9c_multi_model_weight_reading": res_9c,
    }
    out_path.write_text(json.dumps(bundle, indent=2))
    print(f"[Track 9] Saved verified results -> {out_path} (max_rss={peak_max_gb:.2f} GB, total={bundle['total_wall_time_s']:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=["all", "9a", "9b", "9c_donor", "9c_eval_c"])
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--model-id", default=DONOR_A_ID)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--donor-a", default="")
    ap.add_argument("--donor-b", default="")
    args = ap.parse_args()

    if args.mode == "all":
        run_all(Path(args.out))
    elif args.mode == "9a":
        Path(args.out).write_text(json.dumps(run_9a_local_sleep(args.device), indent=2))
    elif args.mode == "9b":
        Path(args.out).write_text(json.dumps(run_9b_egm_spawning(), indent=2))
    elif args.mode == "9c_donor":
        run_9c_donor_worker(args.model_id, args.device, args.out)
    elif args.mode == "9c_eval_c":
        run_9c_eval_c_worker(args.donor_a, args.donor_b, args.out)


if __name__ == "__main__":
    main()
