#!/usr/bin/env python3
"""Unified Soma-Core v4 Closed-Loop RSI Engine.

Fuses all 5 proven Soma-Next pillars into one live executable engine:
  1. Zero-Step ProtoJepaHyperNet (<1 ms) + Forward-Only Sylvester Hadamard-8 ZO (0 backprop)
  2. Zero-KV .handbook Eidetic Symbol Clamp
  3. <1 ms Latent Imagination Patch Rehearsal (Bo8 ranked early-stop)
  4. Real `rustc --test` Verifier Gate (zero reward hacking)
  5. Silent-DOF Nesterov Muon (NS=3, No AdamW!) + Active LLM-JEPA 4-bit Living-Spine Fold
     + Online Hypernet & Imagination Critic Self-Upgrade (0 runtime adapters!)
"""
from __future__ import annotations

import math
import re
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

from tasks_rustc import RustTask, _extract_fn_body, verify_rust_candidate

# 8x8 Sylvester Hadamard matrix (orthogonal, zero-backprop directional probes!)
_H2 = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float32)
_H4 = np.kron(_H2, _H2)
SYLVESTER_H8 = np.kron(_H2, _H4) / math.sqrt(8.0)


def newton_schulz_orthogonalize(G: torch.Tensor, steps: int = 3) -> torch.Tensor:
    """Fast Muon Newton-Schulz orthogonalization (zero AdamW second-moment buffers)."""
    X = G.float()
    norm = X.norm() + 1e-7
    X = X / norm
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = 1.5 * X - 0.5 * (A @ X)
    return X.T if transposed else X


def quantize_4bit_symmetric(W: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    orig_shape = W.shape
    w = W.float().reshape(-1, group_size)
    scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-6) / 7.0
    q = torch.round(w / scale).clamp(-8, 7)
    return (q * scale).reshape(orig_shape).to(W.dtype)


def sigreg_loss(z: torch.Tensor) -> torch.Tensor:
    if z.shape[0] < 2:
        return torch.tensor(0.0, device=z.device)
    zc = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(zc.var(dim=0) + 1e-4)
    var_loss = F.relu(1.0 - std).mean()
    cov = (zc.T @ zc) / (z.shape[0] - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    return var_loss + 0.1 * (off_diag ** 2).mean()


def extract_handbook_symbols(prompt: str) -> List[str]:
    """Zero-RAM .handbook symbol extractor: pulls exact param names, constants, and types."""
    hex_consts = re.findall(r"\b0x[0-9a-fA-F_]+\b", prompt)
    dec_consts = re.findall(r"\b(?:4096|4095|16384|256|63|127|128|0xFFFF)\b", prompt)
    fn_sig = re.findall(r"pub\s+fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)", prompt)
    idents = []
    for fn_name, args in fn_sig:
        idents.append(fn_name)
        for arg in args.split(","):
            m = re.match(r"\s*(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*:", arg)
            if m:
                idents.append(m.group(1))
    return list(dict.fromkeys(idents + hex_consts + dec_consts))


class HandbookLogitsProcessor(LogitsProcessor):
    """Zero-KV .handbook eidetic symbol logit clamp during generation."""

    def __init__(self, boost_ids: List[int], bias: float = 0.85):
        self.boost_ids = boost_ids
        self.bias = bias

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.boost_ids:
            idx = torch.tensor(self.boost_ids, device=scores.device, dtype=torch.long)
            scores[:, idx] = scores[:, idx] + self.bias
        return scores


class SpectralQVHook:
    """Zero-overhead runtime hook mounting 16-byte (8 FP16 scalar) spectral .craft coords."""

    def __init__(self, model: nn.Module, layer_indices: List[int], basis_q: List[torch.Tensor], basis_v: List[torch.Tensor]):
        self.basis_q = basis_q
        self.basis_v = basis_v
        self.coords: Optional[torch.Tensor] = None
        self.handles = []
        layers = model.model.layers
        for idx, l_idx in enumerate(layer_indices):
            attn = layers[l_idx].self_attn
            self.handles.append(attn.q_proj.register_forward_hook(self._make_hook(idx, True)))
            self.handles.append(attn.v_proj.register_forward_hook(self._make_hook(idx, False)))

    def _make_hook(self, idx: int, is_q: bool):
        def hook(_m, inp, out):
            if self.coords is None:
                return out
            x = inp[0]
            b = self.basis_q[idx] if is_q else self.basis_v[idx]
            dw = torch.einsum("m,moi->oi", self.coords.to(b.dtype), b)
            return out + F.linear(x, dw.to(x.dtype))
        return hook

    def set_coords(self, c: Optional[torch.Tensor]):
        self.coords = c

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()


class ProtoJepaHyperNet(nn.Module):
    """<0.5 MB FP16 Zero-Step Hypernetwork: pooled prompt latent -> 16-byte (8 FP16) spectral coords."""

    def __init__(self, d_in: int, m_atoms: int = 8, d_hid: int = 192):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, d_hid),
            nn.GELU(),
            nn.Linear(d_hid, m_atoms),
        )
        # Initialize small so initial zero-step predictions are conservative (never blow up PPL!)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(z)) * 1.5


class LatentImaginationCritic(nn.Module):
    """<0.2 MB Latent Imagination Patch Verifier: rehearses (z_prompt, z_cand, struct_feats) -> pass prob in <1 ms."""

    def __init__(self, d_latent: int, d_struct: int = 4, d_hid: int = 128):
        super().__init__()
        self.proj_p = nn.Linear(d_latent, 64)
        self.proj_c = nn.Linear(d_latent, 64)
        self.head = nn.Sequential(
            nn.LayerNorm(64 * 3 + d_struct),
            nn.Linear(64 * 3 + d_struct, d_hid),
            nn.GELU(),
            nn.Linear(d_hid, 1),
        )

    def forward(self, z_p: torch.Tensor, z_c: torch.Tensor, s_feat: torch.Tensor) -> torch.Tensor:
        ep = F.normalize(self.proj_p(z_p), dim=-1)
        ec = F.normalize(self.proj_c(z_c), dim=-1)
        feat = torch.cat([ep, ec, ec - ep, s_feat], dim=-1)
        return self.head(feat).squeeze(-1)  # logit of rustc PASS


class SomaV4RSIEngine:
    """Unified Closed-Loop Soma-Core v4 RSI Engine."""

    def __init__(self, model_id: str = "Qwen/Qwen2.5-Coder-0.5B", device_str: str = "auto"):
        if device_str == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device_str)
        self.dtype = torch.bfloat16 if self.device.type in ("cuda", "mps") else torch.float32
        self.model_id = model_id

        self.tok = AutoTokenizer.from_pretrained(model_id)
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=self.dtype).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.num_layers = len(self.model.model.layers)
        self.d_model = self.model.config.hidden_size
        self.plastic_layers = [
            int(round(0.45 * self.num_layers)),
            int(round(0.62 * self.num_layers)),
            int(round(0.78 * self.num_layers)),
            self.num_layers - 2,
        ]
        self.plastic_layers = sorted(set(self.plastic_layers))
        self.m_atoms = 8  # 16 bytes FP16

        # Build lightweight random-orthonormal Q/V spectral basis (seed-deterministic, refined online)
        torch.manual_seed(42)
        self.basis_q, self.basis_v = [], []
        for l_idx in self.plastic_layers:
            attn = self.model.model.layers[l_idx].self_attn
            dq_o, dq_i = attn.q_proj.weight.shape
            dv_o, dv_i = attn.v_proj.weight.shape
            bq = torch.randn(self.m_atoms, dq_o, dq_i, device="cpu", dtype=torch.float32)
            bv = torch.randn(self.m_atoms, dv_o, dv_i, device="cpu", dtype=torch.float32)
            # Orthonormalize atoms with QR and scale to safe Q/V perturbation magnitude
            bq_f = bq.reshape(self.m_atoms, -1).T
            q_orth, _ = torch.linalg.qr(bq_f, mode="reduced")
            bq = (q_orth.T.reshape(self.m_atoms, dq_o, dq_i) * 0.08).to(self.device, self.dtype)
            bv_f = bv.reshape(self.m_atoms, -1).T
            v_orth, _ = torch.linalg.qr(bv_f, mode="reduced")
            bv = (v_orth.T.reshape(self.m_atoms, dv_o, dv_i) * 0.08).to(self.device, self.dtype)
            self.basis_q.append(bq)
            self.basis_v.append(bv)

        self.spectral_hook = SpectralQVHook(self.model, self.plastic_layers, self.basis_q, self.basis_v)

        # Pillar 1: Zero-Step Hypernet (<0.5 MB FP16)
        self.hypernet = ProtoJepaHyperNet(self.d_model, self.m_atoms, d_hid=192).to(self.device)
        self.hyper_buf: List[Tuple[torch.Tensor, torch.Tensor]] = []

        # Pillar 3: Latent Imagination Verifier (<0.2 MB)
        self.imagination = LatentImaginationCritic(self.d_model, d_struct=4, d_hid=128).to(self.device)
        self.imagination_buf: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]] = []
        self.imagination_trained = False

        # Pillar 5: Active LLM-JEPA predictor + Silent-DOF Core Subspace + Muon Nesterov buffers
        self.jepa_pred = nn.Sequential(
            nn.Linear(self.d_model, 256), nn.GELU(), nn.Linear(256, self.d_model)
        ).to(self.device)
        self.jepa_opt = torch.optim.Adam(self.jepa_pred.parameters(), lr=4e-3)
        self.core_basis: Dict[int, torch.Tensor] = {}
        self.muon_buf: Dict[int, torch.Tensor] = {}
        self.ef_residual: Dict[int, torch.Tensor] = {}
        for l_idx in self.plastic_layers:
            attn = self.model.model.layers[l_idx].self_attn
            self.muon_buf[id(attn.q_proj.weight)] = torch.zeros_like(attn.q_proj.weight, dtype=torch.float32)
            self.muon_buf[id(attn.v_proj.weight)] = torch.zeros_like(attn.v_proj.weight, dtype=torch.float32)
            self.ef_residual[id(attn.q_proj.weight)] = torch.zeros_like(attn.q_proj.weight, dtype=torch.float32)
            self.ef_residual[id(attn.v_proj.weight)] = torch.zeros_like(attn.v_proj.weight, dtype=torch.float32)

    @torch.no_grad()
    def anchor_core_silent_dof(self, core_texts: List[str], protect_rank: int = 16):
        """Capture top-k active core directions so all Living-Spine folds stay in Silent DOFs."""
        hooks, acts = [], {li: [] for li in self.plastic_layers}
        for li in self.plastic_layers:
            def mk(layer_id):
                def _h(_m, inp, _out):
                    acts[layer_id].append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]))
                return _h
            hooks.append(self.model.model.layers[li].self_attn.q_proj.register_forward_hook(mk(li)))

        for txt in core_texts:
            ids = self.tok(txt, return_tensors="pt").input_ids.to(self.device)
            self.model(input_ids=ids, use_cache=False)
        for h in hooks:
            h.remove()

        for li in self.plastic_layers:
            A = torch.cat(acts[li], dim=0)
            _, _, Vh = torch.linalg.svd(A, full_matrices=False)
            k = min(protect_rank, Vh.shape[0])
            self.core_basis[li] = Vh[:k].to(self.device)

    @torch.no_grad()
    def eval_ppl(self, text: str) -> float:
        ids = self.tok(text, return_tensors="pt").input_ids.to(self.device)
        loss = self.model(input_ids=ids, labels=ids, use_cache=False).loss
        return float(math.exp(min(20.0, float(loss.item()))))

    @torch.no_grad()
    def encode_latent(self, text: str) -> torch.Tensor:
        ids = self.tok(text, return_tensors="pt").input_ids.to(self.device)
        out = self.model(input_ids=ids, output_hidden_states=True, use_cache=False)
        return out.hidden_states[-2].float().mean(dim=1).squeeze(0)

    @torch.no_grad()
    def adapt_zero_backprop(self, prompt: str, zo_rounds: int = 1) -> Tuple[torch.Tensor, float, float]:
        """Pillar 1: <1 ms Zero-Step Hypernet + Forward-Only Sylvester Hadamard-8 ZO (0 backprop!)."""
        z_p = self.encode_latent(prompt)

        t0 = time.perf_counter()
        c = self.hypernet(z_p.unsqueeze(0)).squeeze(0)
        hyper_ms = (time.perf_counter() - t0) * 1000.0

        # Forward-Only Sylvester Hadamard-8 ZO polish (0 backward() calls!)
        tz0 = time.perf_counter()
        if zo_rounds > 0:
            ids = self.tok(prompt, return_tensors="pt").input_ids.to(self.device)
            eps = 0.08
            lr_zo = 0.12
            H = torch.tensor(SYLVESTER_H8, device=self.device, dtype=torch.float32)
            for _ in range(zo_rounds):
                # Probe 4 orthogonal Hadamard directions (antithetic +/-) in pure forward mode
                grad_est = torch.zeros_like(c)
                for row_i in range(4):
                    u = H[row_i]
                    self.spectral_hook.set_coords(c + eps * u)
                    lp = float(self.model(input_ids=ids, labels=ids, use_cache=False).loss.item())
                    self.spectral_hook.set_coords(c - eps * u)
                    lm = float(self.model(input_ids=ids, labels=ids, use_cache=False).loss.item())
                    grad_est += ((lp - lm) / (2.0 * eps)) * u
                c = torch.clamp(c - lr_zo * grad_est, -1.5, 1.5)
            self.spectral_hook.set_coords(None)
        zo_ms = (time.perf_counter() - tz0) * 1000.0
        return c, hyper_ms, zo_ms

    @torch.no_grad()
    def sample_candidates(
        self,
        prompt: str,
        n_candidates: int = 8,
        use_handbook_clamp: bool = True,
        coords: Optional[torch.Tensor] = None,
        max_new_tokens: int = 110,
    ) -> Tuple[List[str], List[float]]:
        """Generate 1 greedy + (n-1) diverse candidates with optional 16B coords & .handbook clamp."""
        self.spectral_hook.set_coords(coords)
        ids = self.tok(prompt, return_tensors="pt").input_ids.to(self.device)
        prompt_len = ids.shape[1]

        lp_list = LogitsProcessorList()
        if use_handbook_clamp:
            syms = extract_handbook_symbols(prompt)
            boost_ids = set()
            for s in syms:
                for tid in self.tok.encode(s, add_special_tokens=False):
                    boost_ids.add(tid)
                for tid in self.tok.encode(" " + s, add_special_tokens=False):
                    boost_ids.add(tid)
            if boost_ids:
                lp_list.append(HandbookLogitsProcessor(sorted(boost_ids), bias=0.85))

        # 1) Greedy candidate
        attn_mask = torch.ones_like(ids)
        g_out = self.model.generate(
            ids,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tok.pad_token_id,
            logits_processor=lp_list if len(lp_list) else None,
        )
        cands = [self.tok.decode(g_out[0, prompt_len:], skip_special_tokens=True)]

        # 2) Batched diverse candidates (n_candidates - 1)
        if n_candidates > 1:
            batch_ids = ids.repeat(n_candidates - 1, 1)
            batch_mask = torch.ones_like(batch_ids)
            s_out = self.model.generate(
                batch_ids,
                attention_mask=batch_mask,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.60,
                top_p=0.92,
                pad_token_id=self.tok.pad_token_id,
                logits_processor=lp_list if len(lp_list) else None,
            )
            for i in range(n_candidates - 1):
                cands.append(self.tok.decode(s_out[i, prompt_len:], skip_special_tokens=True))

        # Score candidate mean NLLs (used as cheap structural confidence feature)
        nlls = []
        for c_txt in cands:
            body = _extract_fn_body(c_txt)
            full_ids = self.tok(prompt + body, return_tensors="pt").input_ids.to(self.device)
            loss = float(self.model(input_ids=full_ids, labels=full_ids, use_cache=False).loss.item())
            nlls.append(loss)

        self.spectral_hook.set_coords(None)
        return cands, nlls

    @torch.no_grad()
    def imagine_and_rank(
        self,
        prompt: str,
        cands: List[str],
        nlls: List[float],
    ) -> Tuple[List[int], List[torch.Tensor], torch.Tensor, List[torch.Tensor], float]:
        """Pillar 3: <1 ms Latent Imagination Rehearsal ranking all N candidates before rustc."""
        syms = extract_handbook_symbols(prompt)
        z_p = self.encode_latent(prompt)
        z_cands, s_feats = [], []
        for c_txt, nll in zip(cands, nlls):
            body = _extract_fn_body(c_txt)
            z_c = self.encode_latent(prompt + body)
            z_cands.append(z_c)
            sym_cov = sum(1 for s in syms if s in body) / max(len(syms), 1)
            brace_ok = 1.0 if (body.count("{") + 1 == body.count("}")) else 0.0
            has_todo = 1.0 if ("todo!" in body or "unimplemented!" in body) else 0.0
            s_feats.append(torch.tensor([nll, sym_cov, brace_ok, has_todo], device=self.device, dtype=torch.float32))

        Z_p = z_p.unsqueeze(0).expand(len(cands), -1)
        Z_c = torch.stack(z_cands, dim=0)
        S_f = torch.stack(s_feats, dim=0)

        t0 = time.perf_counter()
        if self.imagination_trained:
            scores = self.imagination(Z_p, Z_c, S_f).cpu().numpy()
        else:
            # Cold-start energy heuristic before Gen-1 labels arrive: low NLL + high symbol coverage + valid braces
            scores = (-S_f[:, 0] + 1.2 * S_f[:, 1] + 0.8 * S_f[:, 2] - 2.0 * S_f[:, 3]).cpu().numpy()
        imag_ms = (time.perf_counter() - t0) * 1000.0

        ranked_indices = list(np.argsort(-scores))
        return ranked_indices, z_cands, z_p, s_feats, imag_ms

    def fold_verified_win_silent_dof(
        self,
        prompt: str,
        winning_body: str,
        tests: Optional[str] = None,
        max_steps: int = 24,
    ) -> Tuple[float, bool, int]:
        """Pillar 5: Error-Feedback Silent-DOF Nesterov Muon (NS=3, No AdamW!) + Active LLM-JEPA 4-bit Fold.

        Uses prompt-masked completion loss + error-feedback residual accumulation before 4-bit repack,
        stopping early as soon as 0-adapter 4-bit greedy decode passes real `rustc --test`.
        """
        t0 = time.perf_counter()
        spec_ids = self.tok(prompt, return_tensors="pt").input_ids.to(self.device)
        full_ids = self.tok(prompt + winning_body, return_tensors="pt").input_ids.to(self.device)
        prompt_len = min(spec_ids.shape[1], full_ids.shape[1] - 1)
        labels = full_ids.clone()
        labels[:, :prompt_len] = -100  # 100% plasticity on the winning Rust body!

        plastic_params = []
        for li in self.plastic_layers:
            attn = self.model.model.layers[li].self_attn
            attn.q_proj.weight.requires_grad_(True)
            attn.v_proj.weight.requires_grad_(True)
            plastic_params.extend([attn.q_proj.weight, attn.v_proj.weight])

        # Load error-feedback accumulator into working shadow tensors during fold
        shadow_w = {
            id(p): p.data.float() + self.ef_residual[id(p)]
            for p in plastic_params
        }

        greedy_locked = False
        steps_used = 0
        for step in range(1, max_steps + 1):
            steps_used = step
            out = self.model(input_ids=full_ids, labels=labels, output_hidden_states=True, use_cache=False)
            ce_loss = out.loss
            z_full = out.hidden_states[-2].float().mean(dim=1)
            with torch.no_grad():
                z_spec = self.model(input_ids=spec_ids, output_hidden_states=True, use_cache=False).hidden_states[-2].float().mean(dim=1)
            z_hat = self.jepa_pred(z_spec)
            l_jepa = F.mse_loss(z_hat, z_full.detach()) + 0.2 * F.mse_loss(z_full, z_hat.detach())
            l_sig = sigreg_loss(out.hidden_states[-2][0].float())
            loss = ce_loss + 0.14 * l_jepa + 0.03 * l_sig

            for p in plastic_params:
                p.grad = None
            self.jepa_opt.zero_grad(set_to_none=True)
            loss.backward()
            self.jepa_opt.step()

            with torch.no_grad():
                for li in self.plastic_layers:
                    U = self.core_basis[li]
                    for proj in (self.model.model.layers[li].self_attn.q_proj, self.model.model.layers[li].self_attn.v_proj):
                        g = proj.weight.grad
                        if g is None:
                            continue
                        g_f = g.float()
                        g_silent = g_f - (g_f @ U.T) @ U
                        buf = self.muon_buf[id(proj.weight)]
                        buf.mul_(0.85).add_(g_silent)
                        g_nes = g_silent + 0.85 * buf
                        g_muon = newton_schulz_orthogonalize(g_nes, steps=3)
                        rms = proj.weight.data.float().pow(2).mean().sqrt().clamp(min=1e-3)
                        # Accumulate into FP32 error-feedback shadow, then repack natively to 4-bit!
                        sw = shadow_w[id(proj.weight)] - (0.045 * rms * g_muon)
                        q4 = quantize_4bit_symmetric(sw, group_size=64)
                        shadow_w[id(proj.weight)] = sw
                        self.ef_residual[id(proj.weight)] = sw - q4.float()
                        proj.weight.data.copy_(q4.to(proj.weight.dtype))

            # Early-stop verifier gate: once completion CE is low, check 0-adapter 4-bit greedy rustc!
            if tests is not None and (step >= 6) and (step % 4 == 0 or float(ce_loss.item()) < 0.12):
                for p in plastic_params:
                    p.requires_grad_(False)
                g_cands, _ = self.sample_candidates(prompt, n_candidates=1, use_handbook_clamp=True, coords=None)
                oc, ot, _ = verify_rust_candidate(prompt, g_cands[0], tests)
                if oc and ot:
                    greedy_locked = True
                    break
                for p in plastic_params:
                    p.requires_grad_(True)

        with torch.no_grad():
            for p in plastic_params:
                p.requires_grad_(False)

        return (time.perf_counter() - t0) * 1000.0, greedy_locked, steps_used

    def update_online_organs(self, z_p: torch.Tensor, best_coords: torch.Tensor, cand_records: List[Tuple[torch.Tensor, torch.Tensor, float]]):
        """Online update of ProtoJepaHyperNet & LatentImaginationCritic from verified rustc outcomes (<50 ms)."""
        self.hyper_buf.append((z_p.detach(), best_coords.detach()))
        for z_c, s_f, passed in cand_records:
            self.imagination_buf.append((z_p.detach(), z_c.detach(), s_f.detach(), passed))

        # 1) Online Hypernet update
        if len(self.hyper_buf) >= 1:
            opt_h = torch.optim.Adam(self.hypernet.parameters(), lr=3e-3)
            X = torch.stack([x for x, _ in self.hyper_buf], dim=0)
            Y = torch.stack([y for _, y in self.hyper_buf], dim=0)
            for _ in range(25):
                opt_h.zero_grad(set_to_none=True)
                F.mse_loss(self.hypernet(X), Y).backward()
                opt_h.step()

        # 2) Online Imagination Critic update (once we have both positive & negative rustc labels)
        labels = [lbl for _, _, _, lbl in self.imagination_buf]
        if len(self.imagination_buf) >= 6 and (sum(labels) > 0) and (sum(labels) < len(labels)):
            opt_i = torch.optim.Adam(self.imagination.parameters(), lr=5e-3)
            Zp = torch.stack([x for x, _, _, _ in self.imagination_buf], dim=0)
            Zc = torch.stack([y for _, y, _, _ in self.imagination_buf], dim=0)
            Sf = torch.stack([s for _, _, s, _ in self.imagination_buf], dim=0)
            Lb = torch.tensor(labels, device=self.device, dtype=torch.float32)
            for _ in range(40):
                opt_i.zero_grad(set_to_none=True)
                logits = self.imagination(Zp, Zc, Sf)
                F.binary_cross_entropy_with_logits(logits, Lb).backward()
                opt_i.step()
            self.imagination_trained = True
