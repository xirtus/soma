# SPDX-License-Identifier: GPL-3.0-or-later
"""Tier 1 Resident World-Model Critic (RSI-JEPA-lite / Latent Outcome Predictor).

Pure Python + NumPy latent predictor that estimates whether a deterministic
verifier will accept a candidate response/patch, classifies its likely failure
mode, and tracks epistemic surprise via distance from seen training latents.

Designed for low-latency inline reranking (<5 ms per prediction), deterministic
behavior, and atomic serialization to ``<bundle>/world_model/critic.npz`` plus
``world.toml``.
"""
from __future__ import annotations

import hashlib
import io
import math
import re
import tomllib
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tomli_w

from .util import atomic_write, now

SCHEMA = "soma.world_model/0.1"

FAILURE_MODES: tuple[str, ...] = (
    "clean",
    "compile_error",
    "test_failed",
    "timeout",
    "invariant_violation",
)
FAILURE_MODE_TO_IDX: dict[str, int] = {m: i for i, m in enumerate(FAILURE_MODES)}

_TOKEN_RE = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*|->|=>|::|==|!=|<=|>=|&&|\|\||#[A-Za-z_\[]+|[{}\[\]();,<>+\-*/&|^!~?:=]"
)

_RUST_CUES = frozenset({
    "fn", "pub", "let", "mut", "impl", "struct", "enum", "trait", "match",
    "Result", "Option", "Ok", "Err", "Some", "None", "use", "mod", "where",
    "async", "await", "crate", "self", "Self", "cargo", "rustc", "->", "=>", "::",
})
_C_CUES = frozenset({
    "#include", "malloc", "free", "sizeof", "NULL", "nullptr", "typedef",
    "static", "const", "return", "void", "int", "char", "uint32_t", "size_t",
})
_TEST_CUES = frozenset({
    "test", "assert", "assert_eq", "assert_ne", "verify", "compile", "bench", "check",
})
_TIMEOUT_CUES = frozenset({
    "timeout", "deadlock", "loop", "sleep", "infinite", "hang", "latency", "spin",
})
_INVARIANT_CUES = frozenset({
    "invariant", "unsafe", "panic", "unwrap", "expect", "overflow", "bounds", "null", "oob",
})
_RISKY_CUES = frozenset({
    "unwrap", "expect", "panic", "todo", "unimplemented", "unsafe", "FIXME", "TODO", "XXX",
})

_CTX_STRUCT_DIM = 16
_ACT_STRUCT_DIM = 24
_MAX_SCAN_CHARS = 8192


@dataclass(frozen=True)
class CriticPrediction:
    """Prediction from the Tier 1 Resident World-Model Critic."""

    pass_prob: float
    failure_mode: str
    epistemic_surprise: float
    latent_norm: float
    score: float


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    x_arr = np.asarray(x, dtype=np.float64)
    pos = x_arr >= 0
    out = np.empty_like(x_arr, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-x_arr[pos]))
    exp_x = np.exp(x_arr[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return float(out) if np.ndim(x) == 0 else out


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def _truncate_text(text: str) -> str:
    if len(text) <= _MAX_SCAN_CHARS:
        return text
    half = _MAX_SCAN_CHARS // 2
    return text[:half] + "\n" + text[-half:]


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text)


def _hash_tokens(tokens: list[str], lines: list[str], n_buckets: int) -> np.ndarray:
    """Deterministic signed feature hashing of unigrams, bigrams, and line prefixes."""
    vec = np.zeros(n_buckets, dtype=np.float64)
    if n_buckets <= 0:
        return vec

    prev = ""
    for tok in tokens:
        h = zlib.crc32(tok.encode("utf-8"))
        idx = h % n_buckets
        sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
        vec[idx] += sign

        if prev:
            bg = f"{prev}|{tok}".encode("utf-8")
            hb = zlib.crc32(bg)
            vec[hb % n_buckets] += 0.7 if ((hb >> 16) & 1) == 0 else -0.7
        prev = tok

    # Line-level structural prefixes (diff markers, attributes, signatures)
    for line in lines[:256]:
        stripped = line.lstrip()
        if not stripped:
            continue
        prefix = None
        if line.startswith(("+++", "---", "@@")):
            prefix = "diff:" + line[:3]
        elif line.startswith("+") and not line.startswith("+++"):
            prefix = "diff:add"
        elif line.startswith("-") and not line.startswith("---"):
            prefix = "diff:del"
        elif stripped.startswith("#["):
            prefix = "attr:" + stripped[:12]
        elif stripped.startswith(("pub fn ", "fn ", "impl ", "struct ", "enum ", "trait ")):
            prefix = "decl:" + stripped.split()[0]
        if prefix is not None:
            hp = zlib.crc32(prefix.encode("utf-8"))
            vec[hp % n_buckets] += 0.5 if ((hp >> 16) & 1) == 0 else -0.5

    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        vec /= norm
    return vec


def _encode_context(prompt: str, handbook_hits: int, feat_dim: int) -> tuple[np.ndarray, set[str], int]:
    """Encode prompt + handbook context into a fixed-size feature vector."""
    text = _truncate_text(prompt or "")
    lines = text.splitlines()
    tokens = _tokenize(text)
    tok_set = set(tokens)
    n_tok = max(len(tokens), 1)

    n_hash = max(feat_dim - _CTX_STRUCT_DIM, 0)
    out = np.zeros(feat_dim, dtype=np.float64)
    if n_hash > 0:
        out[:n_hash] = _hash_tokens(tokens, lines, n_hash)

    rust_hits = sum(1 for t in tokens if t in _RUST_CUES)
    c_hits = sum(1 for t in tokens if t in _C_CUES)
    test_hits = sum(1 for t in tokens if t.lower() in _TEST_CUES)
    timeout_hits = sum(1 for t in tokens if t.lower() in _TIMEOUT_CUES)
    inv_hits = sum(1 for t in tokens if t.lower() in _INVARIANT_CUES)
    patch_cue = 1.0 if ("@@" in text or "+++" in text or "diff" in tok_set or "patch" in tok_set) else 0.0
    upper_ratio = sum(1 for ch in text if ch.isupper()) / max(len(text), 1)
    digit_ratio = sum(1 for ch in text if ch.isdigit()) / max(len(text), 1)

    struct = np.array([
        math.log1p(len(text)) / 10.0,
        math.log1p(len(lines)) / 6.0,
        math.log1p(len(tokens)) / 8.0,
        math.log1p(max(handbook_hits, 0)) / 4.0,
        1.0 if handbook_hits > 0 else 0.0,
        min(rust_hits / n_tok * 4.0, 1.0),
        min(c_hits / n_tok * 4.0, 1.0),
        patch_cue,
        min(test_hits / 4.0, 1.0),
        min(timeout_hits / 3.0, 1.0),
        min(inv_hits / 3.0, 1.0),
        min(text.count("```") / 4.0, 1.0),
        min(abs(text.count("{") - text.count("}")) / 5.0, 1.0),
        min(text.count(";") / 10.0, 1.0),
        upper_ratio,
        digit_ratio,
    ], dtype=np.float64)

    tail = min(feat_dim, _CTX_STRUCT_DIM)
    out[feat_dim - tail:] = struct[:tail]
    return out, tok_set, len(lines)


def _encode_action(
    prompt: str,
    candidate: str,
    handbook_hits: int,
    feat_dim: int,
    prompt_toks: set[str],
    prompt_lines: int,
) -> np.ndarray:
    """Encode candidate response/patch + prompt-candidate interaction features."""
    text = _truncate_text(candidate or "")
    lines = text.splitlines()
    tokens = _tokenize(text)
    tok_set = set(tokens)
    n_tok = max(len(tokens), 1)
    n_lines = max(len(lines), 1)

    n_hash = max(feat_dim - _ACT_STRUCT_DIM, 0)
    out = np.zeros(feat_dim, dtype=np.float64)
    if n_hash > 0:
        out[:n_hash] = _hash_tokens(tokens, lines, n_hash)

    overlap = len(tok_set & prompt_toks) / (len(prompt_toks) + 1.0)
    len_ratio = min(len(text) / (len(prompt or "") + 1.0), 5.0) / 5.0
    line_ratio = min(len(lines) / (prompt_lines + 1.0), 5.0) / 5.0
    is_empty = 1.0 if not text.strip() else 0.0

    brace_err = min(abs(text.count("{") - text.count("}")), 10) / 10.0
    paren_err = min(abs(text.count("(") - text.count(")")), 10) / 10.0
    bracket_err = min(abs(text.count("[") - text.count("]")), 10) / 10.0
    quote_parity = float(text.count('"') % 2)

    rust_hits = sum(1 for t in tokens if t in _RUST_CUES)
    risky_hits = sum(1 for t in tokens if t in _RISKY_CUES)
    timeout_patterns = (
        text.count("loop {")
        + text.count("while true")
        + text.count("while (1)")
        + text.count("sleep(")
    )
    add_lines = sum(1 for ln in lines if ln.startswith("+") and not ln.startswith("+++"))
    del_lines = sum(1 for ln in lines if ln.startswith("-") and not ln.startswith("---"))
    has_diff_hdr = 1.0 if ("@@" in text or "+++" in text or "---" in text) else 0.0
    has_test = 1.0 if ("#[test]" in text or "assert!" in text or "assert_eq!" in text) else 0.0
    comment_lines = sum(1 for ln in lines if ln.lstrip().startswith(("//", "/*", "*")))
    non_ascii = 1.0 if any(ord(ch) > 127 or (ord(ch) < 32 and ch not in "\n\r\t") for ch in text[:512]) else 0.0
    incomplete = 1.0 if ("..." in text or "???" in text or "todo!()" in text or "unimplemented!()" in text) else 0.0

    struct = np.array([
        math.log1p(len(text)) / 10.0,
        math.log1p(len(lines)) / 6.0,
        math.log1p(len(tokens)) / 8.0,
        len_ratio,
        line_ratio,
        overlap,
        is_empty,
        brace_err,
        paren_err,
        bracket_err,
        quote_parity,
        math.log1p(text.count(";")) / 5.0,
        min(rust_hits / n_tok * 4.0, 1.0),
        min(risky_hits / 5.0, 1.0),
        min(timeout_patterns / 3.0, 1.0),
        add_lines / n_lines,
        del_lines / n_lines,
        has_diff_hdr,
        has_test,
        math.log1p(max(handbook_hits, 0)) / 4.0,
        1.0 if handbook_hits > 0 else 0.0,
        comment_lines / n_lines,
        non_ascii,
        incomplete,
    ], dtype=np.float64)

    tail = min(feat_dim, _ACT_STRUCT_DIM)
    out[feat_dim - tail:] = struct[:tail]
    return out


class WorldModelCritic:
    """Compact JEPA-style dual-encoder world-model critic in pure NumPy.

    Architecture:
      - Context encoder: ``z_ctx = tanh(x_ctx @ W_ctx + b_ctx)`` in R^d
      - Action encoder:  ``z_act = tanh(x_act @ W_act + b_act)`` in R^d
      - Latent predictor: 2-layer ReLU/tanh MLP with residual connection
        ``z_outcome = 0.5 * (z_ctx + z_act) + tanh(relu([z_ctx, z_act] @ W_p1 + b_p1) @ W_p2 + b_p2)``
      - Outcome heads: binary ``pass_logit`` and 5-class ``failure_mode_logits``
      - Epistemic surprise: running centroid & diagonal variance tracker over
        joint latents ``[z_ctx, z_act]`` combining cosine and Mahalanobis distance.
    """

    def __init__(
        self,
        *,
        feat_dim: int = 256,
        latent_dim: int = 64,
        hidden_dim: int = 128,
        seed: int = 0,
    ) -> None:
        if feat_dim < 32:
            raise ValueError(f"feat_dim must be >= 32, got {feat_dim}")
        if latent_dim < 8:
            raise ValueError(f"latent_dim must be >= 8, got {latent_dim}")
        if hidden_dim < 8:
            raise ValueError(f"hidden_dim must be >= 8, got {hidden_dim}")

        self.feat_dim = int(feat_dim)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.seed = int(seed)

        rng = np.random.default_rng(self.seed)

        def _xavier(fan_in: int, fan_out: int) -> np.ndarray:
            scale = math.sqrt(2.0 / (fan_in + fan_out))
            return rng.normal(0.0, scale, size=(fan_in, fan_out)).astype(np.float64)

        def _he(fan_in: int, fan_out: int) -> np.ndarray:
            scale = math.sqrt(2.0 / fan_in)
            return rng.normal(0.0, scale, size=(fan_in, fan_out)).astype(np.float64)

        # Dual encoders
        self.W_ctx = _xavier(self.feat_dim, self.latent_dim)
        self.b_ctx = np.zeros(self.latent_dim, dtype=np.float64)
        self.W_act = _xavier(self.feat_dim, self.latent_dim)
        self.b_act = np.zeros(self.latent_dim, dtype=np.float64)

        # Latent predictor P(z_ctx, z_act) -> z_outcome
        self.W_p1 = _he(2 * self.latent_dim, self.hidden_dim)
        self.b_p1 = np.zeros(self.hidden_dim, dtype=np.float64)
        self.W_p2 = _xavier(self.hidden_dim, self.latent_dim)
        self.b_p2 = np.zeros(self.latent_dim, dtype=np.float64)

        # Outcome heads
        self.w_pass = rng.normal(0.0, math.sqrt(1.0 / self.latent_dim), size=(self.latent_dim,)).astype(np.float64)
        self.b_pass = np.float64(0.0)
        self.W_fm = _xavier(self.latent_dim, len(FAILURE_MODES))
        self.b_fm = np.zeros(len(FAILURE_MODES), dtype=np.float64)
        self.b_fm[0] = 0.1  # slight prior toward "clean" before calibration

        # Running latent centroid & diagonal covariance tracker (Welford) on z_joint
        self.latent_count: int = 0
        self.latent_mean = np.zeros(2 * self.latent_dim, dtype=np.float64)
        self.latent_m2 = np.zeros(2 * self.latent_dim, dtype=np.float64)

        # Online calibration / observation stats
        self.observations: int = 0
        self.observed_passes: int = 0
        self.mean_surprise: float = 0.0
        self.brier_sum: float = 0.0
        self.calibration_samples: int = 0
        self.calibration_runs: int = 0

    # ------------------------------------------------------------ internals

    def _forward_batch(
        self,
        X_ctx: np.ndarray,
        X_act: np.ndarray,
    ) -> dict[str, np.ndarray]:
        pre_ctx = X_ctx @ self.W_ctx + self.b_ctx
        z_ctx = np.tanh(pre_ctx)

        pre_act = X_act @ self.W_act + self.b_act
        z_act = np.tanh(pre_act)

        z_in = np.concatenate([z_ctx, z_act], axis=-1)
        pre_h1 = z_in @ self.W_p1 + self.b_p1
        h1 = np.maximum(pre_h1, 0.0)

        pre_delta = h1 @ self.W_p2 + self.b_p2
        delta = np.tanh(pre_delta)
        z_out = 0.5 * (z_ctx + z_act) + delta

        pass_logit = z_out @ self.w_pass + self.b_pass
        pass_prob = _sigmoid(pass_logit)
        fm_logits = z_out @ self.W_fm + self.b_fm
        fm_probs = _softmax(fm_logits)

        return {
            "z_ctx": z_ctx,
            "z_act": z_act,
            "z_in": z_in,
            "pre_h1": pre_h1,
            "h1": h1,
            "delta": delta,
            "z_out": z_out,
            "pass_logit": pass_logit,
            "pass_prob": pass_prob,
            "fm_logits": fm_logits,
            "fm_probs": fm_probs,
        }

    def _epistemic_surprise(self, z_joint: np.ndarray) -> float:
        """Compute [0, 1] out-of-distribution epistemic surprise from tracked latents."""
        if self.latent_count < 2:
            return 0.5

        diff = z_joint - self.latent_mean
        var = self.latent_m2 / max(self.latent_count - 1, 1) + 1e-2
        maha = math.sqrt(float(np.mean((diff * diff) / var)))
        maha_term = maha / (maha + 2.0)

        norm_z = float(np.linalg.norm(z_joint))
        norm_mu = float(np.linalg.norm(self.latent_mean))
        if norm_z > 1e-12 and norm_mu > 1e-12:
            cos_sim = float(np.dot(z_joint, self.latent_mean) / (norm_z * norm_mu))
            cos_dist = 0.5 * (1.0 - max(-1.0, min(1.0, cos_sim)))
        else:
            cos_dist = 0.5

        return float(np.clip(0.45 * cos_dist + 0.55 * maha_term, 0.0, 1.0))

    def _update_latent_stats(self, z_joint: np.ndarray) -> None:
        """Welford online update for latent centroid and diagonal second moment."""
        self.latent_count += 1
        delta = z_joint - self.latent_mean
        self.latent_mean += delta / self.latent_count
        delta2 = z_joint - self.latent_mean
        self.latent_m2 += delta * delta2

    def _reset_latent_stats_from_batch(self, Z_joint: np.ndarray) -> None:
        n = int(Z_joint.shape[0])
        if n == 0:
            return
        self.latent_count = n
        self.latent_mean = np.mean(Z_joint, axis=0).astype(np.float64)
        diff = Z_joint - self.latent_mean
        self.latent_m2 = np.sum(diff * diff, axis=0).astype(np.float64)

    def _merge_latent_stats_from_batch(self, Z_joint: np.ndarray) -> None:
        """Combine a calibration batch with existing online Welford latent stats."""
        n2 = int(Z_joint.shape[0])
        if n2 == 0:
            return
        mean2 = np.mean(Z_joint, axis=0).astype(np.float64)
        diff2 = Z_joint - mean2
        m2 = np.sum(diff2 * diff2, axis=0).astype(np.float64)
        n1 = int(self.latent_count)
        if n1 <= 0:
            self.latent_count = n2
            self.latent_mean = mean2
            self.latent_m2 = m2
            return
        n = n1 + n2
        delta = mean2 - self.latent_mean
        self.latent_mean = self.latent_mean + delta * (n2 / n)
        self.latent_m2 = self.latent_m2 + m2 + delta * delta * (n1 * n2 / n)
        self.latent_count = n

    def _predict_from_ctx(
        self,
        prompt: str,
        candidate: str,
        handbook_hits: int,
        z_ctx: np.ndarray,
        prompt_toks: set[str],
        prompt_lines: int,
    ) -> tuple[CriticPrediction, np.ndarray]:
        x_act = _encode_action(prompt, candidate, handbook_hits, self.feat_dim, prompt_toks, prompt_lines)
        z_act = np.tanh(x_act @ self.W_act + self.b_act)

        z_in = np.concatenate([z_ctx, z_act])
        h1 = np.maximum(z_in @ self.W_p1 + self.b_p1, 0.0)
        delta = np.tanh(h1 @ self.W_p2 + self.b_p2)
        z_out = 0.5 * (z_ctx + z_act) + delta

        pass_logit = float(z_out @ self.w_pass + self.b_pass)
        pass_prob = float(_sigmoid(pass_logit))
        fm_logits = z_out @ self.W_fm + self.b_fm
        failure_mode = FAILURE_MODES[int(np.argmax(fm_logits))]

        epistemic = self._epistemic_surprise(z_in)
        latent_norm = float(np.linalg.norm(z_out))
        score = pass_prob - 0.25 * epistemic

        return (
            CriticPrediction(
                pass_prob=pass_prob,
                failure_mode=failure_mode,
                epistemic_surprise=epistemic,
                latent_norm=latent_norm,
                score=score,
            ),
            z_in,
        )

    # ------------------------------------------------------------ public API

    def predict(
        self,
        prompt: str,
        candidate: str,
        *,
        handbook_hits: int = 0,
    ) -> CriticPrediction:
        """Predict verifier pass probability, failure mode, and epistemic surprise."""
        x_ctx, prompt_toks, prompt_lines = _encode_context(prompt, handbook_hits, self.feat_dim)
        z_ctx = np.tanh(x_ctx @ self.W_ctx + self.b_ctx)
        pred, _ = self._predict_from_ctx(prompt, candidate, handbook_hits, z_ctx, prompt_toks, prompt_lines)
        return pred

    def rerank(
        self,
        prompt: str,
        candidates: list[str],
        *,
        handbook_hits: int = 0,
    ) -> list[tuple[int, CriticPrediction]]:
        """Score and rank candidate responses/patches best-first."""
        if not candidates:
            return []
        x_ctx, prompt_toks, prompt_lines = _encode_context(prompt, handbook_hits, self.feat_dim)
        z_ctx = np.tanh(x_ctx @ self.W_ctx + self.b_ctx)
        scored: list[tuple[int, CriticPrediction]] = []
        for idx, cand in enumerate(candidates):
            pred, _ = self._predict_from_ctx(prompt, cand, handbook_hits, z_ctx, prompt_toks, prompt_lines)
            scored.append((idx, pred))
        scored.sort(key=lambda item: (-item[1].score, -item[1].pass_prob, item[0]))
        return scored

    def observe(
        self,
        prompt: str,
        candidate: str,
        passed: bool,
        *,
        failure_mode: str = "",
        handbook_hits: int = 0,
    ) -> float:
        """Record a verified outcome, returning actual surprise ``|int(passed) - pass_prob|``."""
        x_ctx, prompt_toks, prompt_lines = _encode_context(prompt, handbook_hits, self.feat_dim)
        z_ctx = np.tanh(x_ctx @ self.W_ctx + self.b_ctx)
        pred, z_in = self._predict_from_ctx(prompt, candidate, handbook_hits, z_ctx, prompt_toks, prompt_lines)

        y = 1.0 if passed else 0.0
        actual_surprise = abs(y - pred.pass_prob)

        self.observations += 1
        if passed:
            self.observed_passes += 1
        self.mean_surprise += (actual_surprise - self.mean_surprise) / self.observations
        self.brier_sum += (y - pred.pass_prob) ** 2
        self._update_latent_stats(z_in)
        return float(actual_surprise)

    def calibrate(
        self,
        examples: list[dict[str, Any]],
        *,
        epochs: int = 20,
        lr: float = 0.05,
        seed: int = 0,
    ) -> dict[str, float | int]:
        """Train/calibrate the critic via mini-batch gradient descent on verified examples.

        Each example dict should contain ``prompt``, ``candidate``, ``passed``, and
        optionally ``failure_mode`` and ``handbook_hits``.
        """
        n = len(examples)
        if n == 0:
            return {
                "loss_before": 0.0,
                "loss_after": 0.0,
                "accuracy": 0.0,
                "n_samples": 0,
            }

        X_ctx = np.zeros((n, self.feat_dim), dtype=np.float64)
        X_act = np.zeros((n, self.feat_dim), dtype=np.float64)
        y_pass = np.zeros(n, dtype=np.float64)
        y_fm = np.zeros(n, dtype=np.int64)

        for i, ex in enumerate(examples):
            prompt = str(ex.get("prompt") or ex.get("user_prompt") or ex.get("query") or "")
            candidate = str(
                ex.get("candidate")
                or ex.get("response")
                or ex.get("patch")
                or ex.get("completion")
                or ex.get("output")
                or ""
            )
            passed = bool(ex.get("passed", False))
            hits = int(ex.get("handbook_hits", 0) or 0)
            fm_raw = str(ex.get("failure_mode") or "")
            if fm_raw in FAILURE_MODE_TO_IDX:
                fm_idx = FAILURE_MODE_TO_IDX[fm_raw]
            else:
                fm_idx = 0 if passed else FAILURE_MODE_TO_IDX["test_failed"]

            xc, p_toks, p_lines = _encode_context(prompt, hits, self.feat_dim)
            xa = _encode_action(prompt, candidate, hits, self.feat_dim, p_toks, p_lines)
            X_ctx[i] = xc
            X_act[i] = xa
            y_pass[i] = 1.0 if passed else 0.0
            y_fm[i] = fm_idx

        fm_weight = 0.4
        weight_decay = 1e-4
        momentum = 0.85
        rng = np.random.default_rng(seed)
        if n >= 10:
            target_val = max(1, n // 5)
            val_parts: list[np.ndarray] = []
            train_parts: list[np.ndarray] = []
            for group in (np.where(y_pass >= 0.5)[0], np.where(y_pass < 0.5)[0]):
                if group.size == 0:
                    continue
                perm = group[rng.permutation(group.size)]
                if group.size <= 1:
                    # Keep a singleton class in training so the critic can learn it.
                    take = 0
                else:
                    take = int(round(target_val * group.size / n))
                    take = max(1, min(group.size - 1, take))
                val_parts.append(perm[:take])
                train_parts.append(perm[take:])
            val_idx = (
                np.sort(np.concatenate(val_parts))
                if val_parts
                else np.array([], dtype=np.int64)
            )
            train_idx = np.sort(np.concatenate(train_parts))
            if train_idx.size == 0:
                train_idx = np.arange(n)
                val_idx = np.array([], dtype=np.int64)
        else:
            train_idx = np.arange(n)
            val_idx = np.array([], dtype=np.int64)
        n_train = int(train_idx.shape[0])
        target_batches = max(1, math.ceil(n / 16))
        batch_size = max(1, math.ceil(n_train / target_batches))

        def _eval_arrays(
            Xc: np.ndarray,
            Xa: np.ndarray,
            yp: np.ndarray,
            yfm: np.ndarray,
        ) -> tuple[float, float, np.ndarray]:
            m = int(yp.shape[0])
            if m == 0:
                return 0.0, 0.0, np.zeros((0, 2 * self.latent_dim), dtype=np.float64)
            fwd = self._forward_batch(Xc, Xa)
            bce = float(np.mean(_softplus(fwd["pass_logit"]) - yp * fwd["pass_logit"]))
            ce = float(-np.mean(np.log(fwd["fm_probs"][np.arange(m), yfm] + 1e-12)))
            loss = bce + fm_weight * ce
            preds = (fwd["pass_prob"] >= 0.5).astype(np.float64)
            acc = float(np.mean(preds == yp))
            return loss, acc, fwd["z_in"]

        def _eval_loss_acc() -> tuple[float, float, np.ndarray]:
            return _eval_arrays(X_ctx, X_act, y_pass, y_fm)

        loss_before, _, _ = _eval_loss_acc()

        # Momentum buffers
        param_names = (
            "W_ctx", "b_ctx", "W_act", "b_act",
            "W_p1", "b_p1", "W_p2", "b_p2",
            "w_pass", "b_pass", "W_fm", "b_fm",
        )
        vel: dict[str, np.ndarray | np.float64] = {
            name: np.zeros_like(getattr(self, name)) for name in param_names
        }
        matrix_names = frozenset({"W_ctx", "W_act", "W_p1", "W_p2", "w_pass", "W_fm"})

        D = self.latent_dim

        for _ in range(max(int(epochs), 0)):
            perm = rng.permutation(n_train)
            for start in range(0, n_train, batch_size):
                idx = train_idx[perm[start:start + batch_size]]
                B = len(idx)
                xc_b = X_ctx[idx]
                xa_b = X_act[idx]
                yp_b = y_pass[idx]
                yfm_b = y_fm[idx]

                fwd = self._forward_batch(xc_b, xa_b)
                z_ctx = fwd["z_ctx"]
                z_act = fwd["z_act"]
                z_in = fwd["z_in"]
                pre_h1 = fwd["pre_h1"]
                h1 = fwd["h1"]
                delta = fwd["delta"]
                z_out = fwd["z_out"]

                # Gradients: outcome heads
                d_pass_logit = (fwd["pass_prob"] - yp_b) / B
                g_w_pass = z_out.T @ d_pass_logit
                g_b_pass = np.float64(np.sum(d_pass_logit))

                d_fm_logits = fwd["fm_probs"].copy()
                d_fm_logits[np.arange(B), yfm_b] -= 1.0
                d_fm_logits *= (fm_weight / B)
                g_W_fm = z_out.T @ d_fm_logits
                g_b_fm = np.sum(d_fm_logits, axis=0)

                d_z_out = np.outer(d_pass_logit, self.w_pass) + d_fm_logits @ self.W_fm.T

                # Gradients: predictor MLP + residual
                d_pre_delta = d_z_out * (1.0 - delta * delta)
                g_W_p2 = h1.T @ d_pre_delta
                g_b_p2 = np.sum(d_pre_delta, axis=0)

                d_h1 = d_pre_delta @ self.W_p2.T
                d_pre_h1 = d_h1 * (pre_h1 > 0.0)
                g_W_p1 = z_in.T @ d_pre_h1
                g_b_p1 = np.sum(d_pre_h1, axis=0)

                d_z_in = d_pre_h1 @ self.W_p1.T

                # Gradients: dual encoders
                d_z_ctx = 0.5 * d_z_out + d_z_in[:, :D]
                d_z_act = 0.5 * d_z_out + d_z_in[:, D:]

                d_pre_ctx = d_z_ctx * (1.0 - z_ctx * z_ctx)
                g_W_ctx = xc_b.T @ d_pre_ctx
                g_b_ctx = np.sum(d_pre_ctx, axis=0)

                d_pre_act = d_z_act * (1.0 - z_act * z_act)
                g_W_act = xa_b.T @ d_pre_act
                g_b_act = np.sum(d_pre_act, axis=0)

                grads = {
                    "W_ctx": g_W_ctx, "b_ctx": g_b_ctx,
                    "W_act": g_W_act, "b_act": g_b_act,
                    "W_p1": g_W_p1, "b_p1": g_b_p1,
                    "W_p2": g_W_p2, "b_p2": g_b_p2,
                    "w_pass": g_w_pass, "b_pass": g_b_pass,
                    "W_fm": g_W_fm, "b_fm": g_b_fm,
                }

                # Global norm clipping for stability
                total_sq = sum(float(np.sum(g * g)) for g in grads.values())
                total_norm = math.sqrt(total_sq)
                clip_scale = 5.0 / total_norm if total_norm > 5.0 else 1.0

                for name in param_names:
                    g = grads[name] * clip_scale
                    param = getattr(self, name)
                    if name in matrix_names:
                        g = g + weight_decay * param
                    v = momentum * vel[name] + g
                    vel[name] = v
                    if name == "b_pass":
                        self.b_pass = np.float64(param - lr * v)
                    else:
                        setattr(self, name, param - lr * v)

        loss_after, accuracy, Z_joint = _eval_loss_acc()
        train_loss, train_accuracy, _ = _eval_arrays(
            X_ctx[train_idx], X_act[train_idx], y_pass[train_idx], y_fm[train_idx]
        )
        if val_idx.size > 0:
            val_loss, val_accuracy, _ = _eval_arrays(
                X_ctx[val_idx], X_act[val_idx], y_pass[val_idx], y_fm[val_idx]
            )
        else:
            val_loss, val_accuracy = loss_after, accuracy
        self._merge_latent_stats_from_batch(Z_joint)
        self.calibration_samples += n
        self.calibration_runs += 1

        return {
            "loss_before": float(loss_before),
            "loss_after": float(loss_after),
            "accuracy": float(accuracy),
            "train_loss": float(train_loss),
            "train_accuracy": float(train_accuracy),
            "val_loss": float(val_loss),
            "val_accuracy": float(val_accuracy),
            "n_samples": int(n),
            "n_train": int(n_train),
            "n_val": int(val_idx.size),
        }

    # ------------------------------------------------------------ persistence

    def save(self, world_model_dir: str | Path) -> Path:
        """Atomically persist critic weights (``critic.npz``) and metadata (``world.toml``)."""
        out_dir = Path(world_model_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        buf = io.BytesIO()
        np.savez(
            buf,
            W_ctx=self.W_ctx,
            b_ctx=self.b_ctx,
            W_act=self.W_act,
            b_act=self.b_act,
            W_p1=self.W_p1,
            b_p1=self.b_p1,
            W_p2=self.W_p2,
            b_p2=self.b_p2,
            w_pass=self.w_pass,
            b_pass=np.asarray(self.b_pass, dtype=np.float64),
            W_fm=self.W_fm,
            b_fm=self.b_fm,
            latent_mean=self.latent_mean,
            latent_m2=self.latent_m2,
        )
        npz_bytes = buf.getvalue()
        atomic_write(out_dir / "critic.npz", npz_bytes)

        meta = {
            "schema": SCHEMA,
            "architecture": "rsi-jepa-lite",
            "feat_dim": self.feat_dim,
            "latent_dim": self.latent_dim,
            "hidden_dim": self.hidden_dim,
            "seed": self.seed,
            "latent_count": self.latent_count,
            "observations": self.observations,
            "observed_passes": self.observed_passes,
            "mean_surprise": float(self.mean_surprise),
            "brier_sum": float(self.brier_sum),
            "calibration_samples": self.calibration_samples,
            "calibration_runs": self.calibration_runs,
            "weights_file": "critic.npz",
            "weights_sha256": hashlib.sha256(npz_bytes).hexdigest(),
            "updated_at": now(),
        }
        atomic_write(out_dir / "world.toml", tomli_w.dumps(meta))
        return out_dir

    @classmethod
    def load(cls, world_model_dir: str | Path) -> "WorldModelCritic":
        """Load a previously saved critic from ``world_model_dir``."""
        src_dir = Path(world_model_dir)
        meta_path = src_dir / "world.toml"
        if not meta_path.is_file():
            raise FileNotFoundError(f"world model metadata not found: {meta_path}")

        meta = tomllib.loads(meta_path.read_text("utf-8"))
        weights_file = meta.get("weights_file", "critic.npz")
        if not isinstance(weights_file, str) or not weights_file:
            raise ValueError(f"world model metadata has invalid weights_file: {weights_file!r}")
        if (
            weights_file.startswith("/")
            or "\\" in weights_file
            or any(part in ("", ".", "..") for part in weights_file.split("/"))
        ):
            raise ValueError(f"world model weights_file must be a plain relative path: {weights_file!r}")
        npz_path = src_dir / weights_file
        if npz_path.is_symlink():
            raise ValueError(f"world model weights_file must not be a symlink: {npz_path}")
        resolved_weights = npz_path.resolve()
        resolved_dir = src_dir.resolve()
        if resolved_weights != resolved_dir and resolved_dir not in resolved_weights.parents:
            raise ValueError(f"world model weights_file escapes {src_dir}: {weights_file!r}")
        if not npz_path.is_file():
            raise FileNotFoundError(f"world model weights not found: {npz_path}")

        npz_bytes = npz_path.read_bytes()
        expected_sha = meta.get("weights_sha256")
        if not isinstance(expected_sha, str) or not expected_sha.strip():
            raise ValueError(f"world model metadata is missing mandatory weights_sha256: {meta_path}")
        actual_sha = hashlib.sha256(npz_bytes).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(f"world model weights checksum mismatch for {npz_path}")

        critic = cls(
            feat_dim=int(meta["feat_dim"]),
            latent_dim=int(meta["latent_dim"]),
            hidden_dim=int(meta["hidden_dim"]),
            seed=int(meta.get("seed", 0)),
        )
        expected_shapes: dict[str, tuple[int, ...]] = {
            "W_ctx": (critic.feat_dim, critic.latent_dim),
            "b_ctx": (critic.latent_dim,),
            "W_act": (critic.feat_dim, critic.latent_dim),
            "b_act": (critic.latent_dim,),
            "W_p1": (2 * critic.latent_dim, critic.hidden_dim),
            "b_p1": (critic.hidden_dim,),
            "W_p2": (critic.hidden_dim, critic.latent_dim),
            "b_p2": (critic.latent_dim,),
            "w_pass": (critic.latent_dim,),
            "b_pass": (),
            "W_fm": (critic.latent_dim, len(FAILURE_MODES)),
            "b_fm": (len(FAILURE_MODES),),
            "latent_mean": (2 * critic.latent_dim,),
            "latent_m2": (2 * critic.latent_dim,),
        }
        loaded: dict[str, np.ndarray] = {}
        with np.load(io.BytesIO(npz_bytes), allow_pickle=False) as data:
            for key, shape in expected_shapes.items():
                if key not in data:
                    raise ValueError(f"world model weights are missing tensor {key!r}")
                arr = np.asarray(data[key], dtype=np.float64)
                if arr.shape != shape:
                    raise ValueError(
                        f"world model tensor {key!r} has shape {arr.shape}, expected {shape}"
                    )
                if not np.all(np.isfinite(arr)):
                    raise ValueError(f"world model tensor {key!r} contains non-finite values")
                loaded[key] = arr
        critic.W_ctx = loaded["W_ctx"]
        critic.b_ctx = loaded["b_ctx"]
        critic.W_act = loaded["W_act"]
        critic.b_act = loaded["b_act"]
        critic.W_p1 = loaded["W_p1"]
        critic.b_p1 = loaded["b_p1"]
        critic.W_p2 = loaded["W_p2"]
        critic.b_p2 = loaded["b_p2"]
        critic.w_pass = loaded["w_pass"]
        critic.b_pass = np.float64(loaded["b_pass"].item())
        critic.W_fm = loaded["W_fm"]
        critic.b_fm = loaded["b_fm"]
        critic.latent_mean = loaded["latent_mean"]
        critic.latent_m2 = loaded["latent_m2"]

        critic.latent_count = int(meta.get("latent_count", 0))
        critic.observations = int(meta.get("observations", 0))
        critic.observed_passes = int(meta.get("observed_passes", 0))
        critic.mean_surprise = float(meta.get("mean_surprise", 0.0))
        critic.brier_sum = float(meta.get("brier_sum", 0.0))
        critic.calibration_samples = int(meta.get("calibration_samples", 0))
        critic.calibration_runs = int(meta.get("calibration_runs", 0))
        return critic
