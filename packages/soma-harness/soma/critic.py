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
        batch_size = min(16, n)

        def _eval_loss_acc() -> tuple[float, float, np.ndarray]:
            fwd = self._forward_batch(X_ctx, X_act)
            bce = float(np.mean(_softplus(fwd["pass_logit"]) - y_pass * fwd["pass_logit"]))
            ce = float(-np.mean(np.log(fwd["fm_probs"][np.arange(n), y_fm] + 1e-12)))
            loss = bce + fm_weight * ce
            preds = (fwd["pass_prob"] >= 0.5).astype(np.float64)
            acc = float(np.mean(preds == y_pass))
            return loss, acc, fwd["z_in"]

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

        rng = np.random.default_rng(seed)
        D = self.latent_dim

        for _ in range(max(int(epochs), 0)):
            perm = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = perm[start:start + batch_size]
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
        self._reset_latent_stats_from_batch(Z_joint)
        self.calibration_samples += n
        self.calibration_runs += 1

        return {
            "loss_before": float(loss_before),
            "loss_after": float(loss_after),
            "accuracy": float(accuracy),
            "n_samples": int(n),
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
        npz_path = src_dir / weights_file
        if not npz_path.is_file():
            raise FileNotFoundError(f"world model weights not found: {npz_path}")

        npz_bytes = npz_path.read_bytes()
        expected_sha = meta.get("weights_sha256")
        if expected_sha and hashlib.sha256(npz_bytes).hexdigest() != expected_sha:
            raise ValueError(f"world model weights checksum mismatch for {npz_path}")

        critic = cls(
            feat_dim=int(meta["feat_dim"]),
            latent_dim=int(meta["latent_dim"]),
            hidden_dim=int(meta["hidden_dim"]),
            seed=int(meta.get("seed", 0)),
        )
        with np.load(io.BytesIO(npz_bytes), allow_pickle=False) as data:
            critic.W_ctx = np.asarray(data["W_ctx"], dtype=np.float64)
            critic.b_ctx = np.asarray(data["b_ctx"], dtype=np.float64)
            critic.W_act = np.asarray(data["W_act"], dtype=np.float64)
            critic.b_act = np.asarray(data["b_act"], dtype=np.float64)
            critic.W_p1 = np.asarray(data["W_p1"], dtype=np.float64)
            critic.b_p1 = np.asarray(data["b_p1"], dtype=np.float64)
            critic.W_p2 = np.asarray(data["W_p2"], dtype=np.float64)
            critic.b_p2 = np.asarray(data["b_p2"], dtype=np.float64)
            critic.w_pass = np.asarray(data["w_pass"], dtype=np.float64)
            critic.b_pass = np.float64(data["b_pass"].item())
            critic.W_fm = np.asarray(data["W_fm"], dtype=np.float64)
            critic.b_fm = np.asarray(data["b_fm"], dtype=np.float64)
            critic.latent_mean = np.asarray(data["latent_mean"], dtype=np.float64)
            critic.latent_m2 = np.asarray(data["latent_m2"], dtype=np.float64)

        critic.latent_count = int(meta.get("latent_count", 0))
        critic.observations = int(meta.get("observations", 0))
        critic.observed_passes = int(meta.get("observed_passes", 0))
        critic.mean_surprise = float(meta.get("mean_surprise", 0.0))
        critic.brier_sum = float(meta.get("brier_sum", 0.0))
        critic.calibration_samples = int(meta.get("calibration_samples", 0))
        critic.calibration_runs = int(meta.get("calibration_runs", 0))
        return critic


@dataclass(frozen=True)
class TapFailureDecision:
    """A governed, deterministic escalation decision from a tap-failure head."""

    probability: float
    threshold: float
    should_escalate: bool
    rule_id: str
    budget: str


class TapFailureHead:
    """Deterministic PCA + logistic failure-prediction head for a mid-layer tap.

    M-S2 consumes the hidden-state residual tap (for example a ``h_mid`` vector)
    together with the logit-lens Jensen-Shannon surprise.  The head is kept
    deliberately small and NumPy-only so that its training, serialization, and
    decision boundary are inspectable and deterministic.
    """

    def __init__(self, pca_dim: int = 12, l2: float = 1.0, lr: float = 0.25,
                 steps: int = 800, seed: int = 0) -> None:
        if pca_dim < 1:
            raise ValueError("pca_dim must be >= 1")
        self.pca_dim = int(pca_dim)
        self.l2 = float(l2)
        self.lr = float(lr)
        self.steps = int(steps)
        self.seed = int(seed)
        self.feature_dim: int = 0
        self.pca_components_: np.ndarray | None = None
        self.feature_mean: np.ndarray | None = None
        self.feature_scale: np.ndarray | None = None
        self.weights: np.ndarray | None = None
        self.bias: float = 0.0
        self.train_n: int = 0
        self.train_positives: int = 0

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        out = np.empty_like(x)
        pos = x >= 0
        out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
        ex = np.exp(x[~pos])
        out[~pos] = ex / (1.0 + ex)
        return out

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TapFailureHead":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if X.ndim != 2 or X.shape[0] != y.shape[0] or X.shape[0] < 2:
            raise ValueError("X must be 2D and aligned with at least two labels")
        if len(set(y.astype(int).tolist())) < 2:
            raise ValueError("TapFailureHead requires both pass and fail examples")
        self.feature_dim = int(X.shape[1])
        self.feature_mean = X.mean(axis=0)
        scale = X.std(axis=0)
        self.feature_scale = np.where(scale > 1e-12, scale, 1.0)
        Z = (X - self.feature_mean) / self.feature_scale
        # Keep the strongest deterministic signal components.  Center again in
        # case the caller supplied an uncentered feature block.
        Zc = Z - Z.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(Zc, full_matrices=False)
        k = max(1, min(self.pca_dim, vt.shape[0], X.shape[0] - 1))
        self.pca_components_ = np.asarray(vt[:k], dtype=np.float64)
        F = Z @ self.pca_components_.T
        # Deterministic full-batch L2 logistic regression.
        self.weights = np.zeros(k, dtype=np.float64)
        mean_p = float(np.clip(y.mean(), 1e-4, 1.0 - 1e-4))
        self.bias = float(np.log(mean_p / (1.0 - mean_p)))
        for _ in range(self.steps):
            p = self._sigmoid(F @ self.weights + self.bias)
            err = p - y
            grad_w = (F.T @ err) / float(len(y)) + self.l2 * self.weights
            grad_b = float(err.mean())
            self.weights -= self.lr * grad_w
            self.bias -= self.lr * grad_b
        self.train_n = int(len(y))
        self.train_positives = int(y.sum())
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.feature_mean is None or self.feature_scale is None or self.pca_components_ is None:
            raise RuntimeError("TapFailureHead is not fitted")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[None, :]
        if X.shape[1] != self.feature_dim:
            raise ValueError(f"expected feature_dim {self.feature_dim}, got {X.shape[1]}")
        Z = (X - self.feature_mean) / self.feature_scale
        return Z @ self.pca_components_.T

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("TapFailureHead is not fitted")
        F = self.transform(X)
        return self._sigmoid(F @ self.weights + self.bias)

    def to_dict(self) -> dict[str, Any]:
        if self.weights is None:
            raise RuntimeError("TapFailureHead is not fitted")
        return {
            "schema": "soma.tap_failure_head/0.1",
            "pca_dim": self.pca_dim,
            "l2": self.l2,
            "lr": self.lr,
            "steps": self.steps,
            "seed": self.seed,
            "feature_dim": self.feature_dim,
            "feature_mean": self.feature_mean.tolist(),
            "feature_scale": self.feature_scale.tolist(),
            "pca_components": self.pca_components_.tolist(),
            "weights": self.weights.tolist(),
            "bias": self.bias,
            "train_n": self.train_n,
            "train_positives": self.train_positives,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TapFailureHead":
        head = cls(
            pca_dim=int(data["pca_dim"]),
            l2=float(data.get("l2", 1.0)),
            lr=float(data.get("lr", 0.25)),
            steps=int(data.get("steps", 800)),
            seed=int(data.get("seed", 0)),
        )
        head.feature_dim = int(data["feature_dim"])
        head.feature_mean = np.asarray(data["feature_mean"], dtype=np.float64)
        head.feature_scale = np.asarray(data["feature_scale"], dtype=np.float64)
        head.pca_components_ = np.asarray(data["pca_components"], dtype=np.float64)
        head.weights = np.asarray(data["weights"], dtype=np.float64)
        head.bias = float(data["bias"])
        head.train_n = int(data.get("train_n", 0))
        head.train_positives = int(data.get("train_positives", 0))
        return head


def tap_failure_decision(
    probability: float,
    *,
    threshold: float,
    rule_id: str = "M-S2-TAP-1",
    budget: str = "one verifier/cartridge escalation per flagged output",
) -> TapFailureDecision:
    """Return the deterministic governed policy output for a tap-failure score."""
    prob = float(probability)
    thr = float(threshold)
    return TapFailureDecision(
        probability=prob,
        threshold=thr,
        should_escalate=bool(prob >= thr),
        rule_id=rule_id,
        budget=budget,
    )
