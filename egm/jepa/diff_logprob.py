#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Diff-only contrastive logprob scoring (zero-training Best-of-N critic).

Why does `mean(logprob)` perform weakly on Best-of-N coding tasks? Because 80-95% of
tokens are shared boilerplate syntax across candidates, so boilerplate variance drowns
out the few disagreeing decision tokens.

This module aligns candidate token sequences with `difflib.SequenceMatcher`
(`autojunk=False`) and scores candidates strictly over disagreeing positions:

  mean_logprob           baseline mean token logprob across all tokens
  sum_logprob            baseline sum token logprob across all tokens
  diff_mean_logprob      mean logprob strictly on disagreeing token positions
  diff_sum_logprob       sum logprob strictly on disagreeing token positions
  diff_vs_base_logprob   mean (logp_craft - logp_base) on disagreeing positions
                         (reduces to diff_mean_logprob when base_logprobs_list is None)
  pairwise_diff_borda    antisymmetric Copeland/Borda score using exact pairwise
                         diff-mean margins with tanh saturation (outlier & length robust)

Usage:
    python3 egm/jepa/diff_logprob.py --bench \
        --out /Users/xmacbookm5/Projects/soma/amok-artifacts/m2_result.json
"""
import argparse
import difflib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    from fit import sign_test
except ImportError:  # pragma: no cover - package import fallback
    from egm.jepa.fit import sign_test

SCORE_NAMES = (
    "mean_logprob",
    "sum_logprob",
    "diff_mean_logprob",
    "diff_sum_logprob",
    "diff_vs_base_logprob",
    "pairwise_diff_borda",
)

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]")


def tokenize_text(text: str) -> list[str]:
    """Deterministic lightweight code/text tokenizer for overlap audits."""
    return _TOKEN_RE.findall(text or "")


def pairwise_diff_indices(seq_a, seq_b) -> tuple[list[int], list[int]]:
    """Return sorted disagreeing token indices (idx_a, idx_b) via SequenceMatcher.

    Uses `autojunk=False` so repeated syntax tokens (`;`, `}`, `let`, etc.) are
    never silently discarded by difflib's heuristic junk detector.
    """
    sm = difflib.SequenceMatcher(None, seq_a, seq_b, autojunk=False)
    diff_a: list[int] = []
    diff_b: list[int] = []
    for tag, a1, a2, b1, b2 in sm.get_opcodes():
        if tag == "equal":
            continue
        diff_a.extend(range(a1, a2))
        diff_b.extend(range(b1, b2))
    return diff_a, diff_b


def diff_token_mask(seqs) -> list[list[bool]]:
    """Per-candidate boolean masks marking token positions that disagree with >=1 peer."""
    n = len(seqs)
    masks = [[False] * len(s) for s in seqs]
    for i in range(n):
        seq_i = seqs[i]
        for j in range(i + 1, n):
            diff_i, diff_j = pairwise_diff_indices(seq_i, seqs[j])
            mask_i, mask_j = masks[i], masks[j]
            for idx in diff_i:
                mask_i[idx] = True
            for idx in diff_j:
                mask_j[idx] = True
    return masks


def diff_overlap_stats(seqs) -> dict:
    """Measure pairwise token overlap and global shared/diff token fractions."""
    n = len(seqs)
    if n == 0:
        return {
            "mean_pairwise_overlap": 1.0,
            "min_pairwise_overlap": 1.0,
            "max_pairwise_overlap": 1.0,
            "shared_token_fraction": 1.0,
            "diff_token_fraction": 0.0,
            "all_identical": True,
        }
    all_identical = len({tuple(s) for s in seqs}) <= 1
    if n == 1:
        return {
            "mean_pairwise_overlap": 1.0,
            "min_pairwise_overlap": 1.0,
            "max_pairwise_overlap": 1.0,
            "shared_token_fraction": 1.0,
            "diff_token_fraction": 0.0,
            "all_identical": True,
        }
    pair_overlaps = []
    for i in range(n):
        si = seqs[i]
        for j in range(i + 1, n):
            sj = seqs[j]
            denom = (len(si) + len(sj)) / 2.0
            if denom == 0.0:
                pair_overlaps.append(1.0)
            else:
                sm = difflib.SequenceMatcher(None, si, sj, autojunk=False)
                eq = sum(b.size for b in sm.get_matching_blocks())
                pair_overlaps.append(eq / denom)
    masks = diff_token_mask(seqs)
    total_tokens = sum(len(m) for m in masks)
    diff_tokens = sum(sum(m) for m in masks)
    diff_frac = (diff_tokens / total_tokens) if total_tokens else 0.0
    return {
        "mean_pairwise_overlap": float(np.mean(pair_overlaps)),
        "min_pairwise_overlap": float(np.min(pair_overlaps)),
        "max_pairwise_overlap": float(np.max(pair_overlaps)),
        "shared_token_fraction": float(1.0 - diff_frac),
        "diff_token_fraction": float(diff_frac),
        "all_identical": bool(all_identical),
    }


def _safe_mean(vals) -> float:
    return float(sum(vals) / len(vals)) if vals else 0.0


def score_candidates_diff_logprob(
    tokens_list,
    token_logprobs_list,
    base_logprobs_list=None,
) -> dict[str, list[float]]:
    """Score candidate answers using full-sequence and diff-only logprob metrics.

    Args:
        tokens_list: list of candidate token sequences (each a sequence of hashable tokens).
        token_logprobs_list: per-token logprobs aligned with `tokens_list`.
        base_logprobs_list: optional bare-base model per-token logprobs aligned with
            `tokens_list`, enabling craft-delta `Δlogp_t = logp_craft(t) - logp_base(t)`.

    Returns:
        Dict mapping each name in `SCORE_NAMES` to a list of floats (length == len(tokens_list)).
    """
    n = len(tokens_list)
    if len(token_logprobs_list) != n:
        raise ValueError(
            f"tokens_list length ({n}) != token_logprobs_list length ({len(token_logprobs_list)})"
        )
    if base_logprobs_list is not None and len(base_logprobs_list) != n:
        raise ValueError(
            f"tokens_list length ({n}) != base_logprobs_list length ({len(base_logprobs_list)})"
        )
    if n == 0:
        return {k: [] for k in SCORE_NAMES}

    for i in range(n):
        if len(tokens_list[i]) != len(token_logprobs_list[i]):
            raise ValueError(
                f"candidate {i}: token count ({len(tokens_list[i])}) != "
                f"logprob count ({len(token_logprobs_list[i])})"
            )
        if base_logprobs_list is not None and len(base_logprobs_list[i]) != len(tokens_list[i]):
            raise ValueError(
                f"candidate {i}: token count ({len(tokens_list[i])}) != "
                f"base_logprob count ({len(base_logprobs_list[i])})"
            )

    masks = diff_token_mask(tokens_list)
    out = {k: [] for k in SCORE_NAMES}

    for i in range(n):
        lps = [float(x) for x in token_logprobs_list[i]]
        mask = masks[i]
        m_all = _safe_mean(lps)
        s_all = float(sum(lps)) if lps else 0.0
        diff_lps = [lps[t] for t, flag in enumerate(mask) if flag]
        if diff_lps:
            d_mean = _safe_mean(diff_lps)
            d_sum = float(sum(diff_lps))
        else:
            d_mean = m_all
            d_sum = 0.0

        if base_logprobs_list is not None:
            base = [float(x) for x in base_logprobs_list[i]]
            deltas = [lps[t] - base[t] for t in range(len(lps))]
            diff_deltas = [deltas[t] for t, flag in enumerate(mask) if flag]
            d_base = _safe_mean(diff_deltas) if diff_deltas else _safe_mean(deltas)
        else:
            d_base = d_mean

        out["mean_logprob"].append(m_all)
        out["sum_logprob"].append(s_all)
        out["diff_mean_logprob"].append(d_mean)
        out["diff_sum_logprob"].append(d_sum)
        out["diff_vs_base_logprob"].append(d_base)

    # Antisymmetric pairwise Borda / soft-Condorcet ranking over exact pairwise diffs.
    if n == 1:
        out["pairwise_diff_borda"] = [0.5]
    else:
        win_totals = [0.0] * n
        for i in range(n):
            seq_i = tokens_list[i]
            lp_i = token_logprobs_list[i]
            for j in range(i + 1, n):
                diff_i, diff_j = pairwise_diff_indices(seq_i, tokens_list[j])
                if diff_i and diff_j:
                    vals_i = [float(lp_i[t]) for t in diff_i]
                    vals_j = [float(token_logprobs_list[j][t]) for t in diff_j]
                    if all(math.isfinite(v) for v in vals_i) and all(math.isfinite(v) for v in vals_j):
                        mi = sum(vals_i) / len(vals_i)
                        mj = sum(vals_j) / len(vals_j)
                        w_ij = 0.5 + 0.5 * math.tanh(mi - mj)
                    else:
                        w_ij = 0.5
                else:
                    # Identical pair or pure insertion/deletion: abstain (no length penalty).
                    w_ij = 0.5
                win_totals[i] += w_ij
                win_totals[j] += 1.0 - w_ij
        denom = float(n - 1)
        out["pairwise_diff_borda"] = [float(w / denom) for w in win_totals]

    return out


def _pair_auc(scores, labels) -> tuple[float, int]:
    """(good_pairs, total_pairs) inside one task, matching fit.py's tie handling."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return 0.0, 0
    d = pos[:, None] - neg[None, :]
    good = float((d > 0).sum() + 0.5 * (d == 0).sum())
    return good, int(d.size)


def _evaluate_tasks(task_records: list[dict], baseline: str = "mean_logprob") -> dict:
    """Evaluate all scorers across synthetic Best-of-N task records."""
    mixed_count = 0
    accept_all = []
    shared_fracs = []
    pairwise_ovs = []
    picks = {k: [] for k in SCORE_NAMES}
    picks_mixed = {k: [] for k in SCORE_NAMES}
    auc_good = {k: 0.0 for k in SCORE_NAMES}
    auc_tot = {k: 0 for k in SCORE_NAMES}
    task_aucs = {k: [] for k in SCORE_NAMES}

    for rec in task_records:
        y = np.asarray(rec["labels"], dtype=np.float64)
        accept_all.extend(y.tolist())
        stats = diff_overlap_stats(rec["tokens"])
        shared_fracs.append(stats["shared_token_fraction"])
        pairwise_ovs.append(stats["mean_pairwise_overlap"])
        sc = score_candidates_diff_logprob(
            rec["tokens"],
            rec["logprobs"],
            rec.get("base_logprobs"),
        )
        is_mixed = 0 < y.sum() < y.size
        if is_mixed:
            mixed_count += 1
        for k in SCORE_NAMES:
            arr = np.asarray(sc[k], dtype=np.float64)
            pick_y = float(y[int(np.argmax(arr))])
            picks[k].append(pick_y)
            if is_mixed:
                picks_mixed[k].append(pick_y)
                g, tot = _pair_auc(arr, y)
                auc_good[k] += g
                auc_tot[k] += tot
                task_aucs[k].append(g / tot if tot else 0.5)

    scorers = {}
    base_picks = np.asarray(picks[baseline], dtype=np.float64)
    base_aucs = np.asarray(task_aucs[baseline], dtype=np.float64)
    base_global_auc = (auc_good[baseline] / auc_tot[baseline]) if auc_tot[baseline] else None

    for k in SCORE_NAMES:
        global_auc = (auc_good[k] / auc_tot[k]) if auc_tot[k] else None
        k_picks = np.asarray(picks[k], dtype=np.float64)
        k_aucs = np.asarray(task_aucs[k], dtype=np.float64)
        pw, pl, pp = sign_test(k_picks, base_picks)
        aw, al, ap = sign_test(k_aucs, base_aucs)
        scorers[k] = {
            "within_task_auc": float(global_auc) if global_auc is not None else None,
            "mean_task_auc": float(np.mean(k_aucs)) if k_aucs.size else None,
            "pick_accept": float(np.mean(k_picks)) if k_picks.size else None,
            "pick_accept_on_mixed": float(np.mean(picks_mixed[k])) if picks_mixed[k] else None,
            "delta_within_task_auc_vs_mean": (
                float(global_auc - base_global_auc)
                if (global_auc is not None and base_global_auc is not None)
                else None
            ),
            "pick_sign_test_vs_mean": {"wins": pw, "losses": pl, "p": float(pp)},
            "task_auc_sign_test_vs_mean": {"wins": aw, "losses": al, "p": float(ap)},
        }

    return {
        "tasks": len(task_records),
        "rows": len(accept_all),
        "mixed_tasks": mixed_count,
        "accept_rate": float(np.mean(accept_all)) if accept_all else 0.0,
        "mean_shared_token_fraction": float(np.mean(shared_fracs)) if shared_fracs else 0.0,
        "mean_pairwise_overlap": float(np.mean(pairwise_ovs)) if pairwise_ovs else 0.0,
        "scorers": scorers,
    }


def _generate_boilerplate_trap(n_tasks: int, k: int, rng: np.random.Generator) -> list[dict]:
    """Regime (a): 90% noisy shared boilerplate + 10% decision tokens carrying signal."""
    records = []
    for t in range(n_tasks):
        shared = [f"bp_{t}_{i}" for i in range(90)]
        labels = []
        tokens_list, lp_list, base_list = [], [], []
        p_pass = 0.45
        for c in range(k):
            ok = int(rng.random() < p_pass)
            labels.append(ok)
            dec = [f"dec_{t}_{c}_{i}" for i in range(10)]
            bp_lp = rng.normal(-0.08, 0.25, size=90)
            bp_base = bp_lp + rng.normal(0.0, 0.05, size=90)
            # Modest per-token decision signal (~1.7σ over 10 tokens), drowned by 90 boilerplate tokens.
            dec_mu = -0.30 if ok else -0.44
            dec_lp = rng.normal(dec_mu, 0.22, size=10)
            # Bare base favors the common buggy idiom slightly over the passing fix.
            base_mu = -0.42 if ok else -0.32
            dec_base = rng.normal(base_mu, 0.14, size=10)
            tokens_list.append(shared + dec)
            lp_list.append(np.concatenate([bp_lp, dec_lp]).tolist())
            base_list.append(np.concatenate([bp_base, dec_base]).tolist())
        records.append(
            {"tokens": tokens_list, "logprobs": lp_list, "base_logprobs": base_list, "labels": labels}
        )
    return records


def _generate_adversarial_length_bias(n_tasks: int, k: int, rng: np.random.Generator) -> list[dict]:
    """Regime (b): longer passing answers (extra guards) vs shorter failing answers."""
    records = []
    for t in range(n_tasks):
        shared = [f"bp_{t}_{i}" for i in range(80)]
        labels, tokens_list, lp_list, base_list = [], [], [], []
        for c in range(k):
            ok = int(rng.random() < 0.45)
            labels.append(ok)
            n_dec = int(rng.integers(25, 41) if ok else rng.integers(5, 11))
            dec = [f"dec_{t}_{c}_{i}" for i in range(n_dec)]
            bp_lp = rng.normal(-0.08, 0.22, size=80)
            bp_base = bp_lp + rng.normal(0.0, 0.05, size=80)
            dec_mu = -0.26 if ok else -0.38
            dec_lp = rng.normal(dec_mu, 0.20, size=n_dec)
            base_mu = -0.40 if ok else -0.32
            dec_base = rng.normal(base_mu, 0.14, size=n_dec)
            tokens_list.append(shared + dec)
            lp_list.append(np.concatenate([bp_lp, dec_lp]).tolist())
            base_list.append(np.concatenate([bp_base, dec_base]).tolist())
        records.append(
            {"tokens": tokens_list, "logprobs": lp_list, "base_logprobs": base_list, "labels": labels}
        )
    return records


def _generate_uniform_noise_control(n_tasks: int, k: int, rng: np.random.Generator) -> list[dict]:
    """Regime (c): negative control — labels independent of all token & base logprobs."""
    records = []
    for t in range(n_tasks):
        shared = [f"bp_{t}_{i}" for i in range(90)]
        labels, tokens_list, lp_list, base_list = [], [], [], []
        for c in range(k):
            ok = int(rng.random() < 0.45)
            labels.append(ok)
            n_dec = int(rng.integers(10, 16))
            dec = [f"dec_{t}_{c}_{i}" for i in range(n_dec)]
            bp_lp = rng.normal(-0.08, 0.20, size=90)
            bp_base = rng.normal(-0.08, 0.20, size=90)
            dec_lp = rng.normal(-0.35, 0.20, size=n_dec)
            dec_base = rng.normal(-0.35, 0.20, size=n_dec)
            tokens_list.append(shared + dec)
            lp_list.append(np.concatenate([bp_lp, dec_lp]).tolist())
            base_list.append(np.concatenate([bp_base, dec_base]).tolist())
        records.append(
            {"tokens": tokens_list, "logprobs": lp_list, "base_logprobs": base_list, "labels": labels}
        )
    return records


def inspect_saved_runs(repo_root: Path) -> dict:
    """Audit real saved rows.jsonl artifacts for per-token logprobs & boilerplate overlap."""
    out = {}
    for run_name in ("struct-run", "evals-run"):
        path = repo_root / "docs" / "macq" / "jepa-first" / run_name / "rows.jsonl"
        if not path.exists():
            out[run_name] = {"exists": False, "path": str(path)}
            continue
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        keys = sorted({k for r in rows for k in r.keys()})
        logprob_keys = [k for k in keys if "logprob" in k.lower() or "lp" in k.lower()]
        has_per_token = any(
            isinstance(r.get(k), (list, dict)) for r in rows for k in logprob_keys
        )
        by_task = defaultdict(list)
        for r in rows:
            by_task[r["task"]].append(r)
        pair_ovs, shared_fracs = [], []
        mixed_ovs, mixed_shared = [], []
        exact_dup_tasks = 0
        auc_good, auc_tot = 0.0, 0
        for _, rs in sorted(by_task.items()):
            seqs = [tokenize_text(r.get("answer", "")) for r in rs]
            stats = diff_overlap_stats(seqs)
            if stats["all_identical"]:
                exact_dup_tasks += 1
            pair_ovs.append(stats["mean_pairwise_overlap"])
            shared_fracs.append(stats["shared_token_fraction"])
            ys = [1 if r["level"] >= 2 else 0 for r in rs]
            if 0 < sum(ys) < len(ys):
                mixed_ovs.append(stats["mean_pairwise_overlap"])
                mixed_shared.append(stats["shared_token_fraction"])
                lps = [r["logprob"] if r.get("logprob") is not None else -math.inf for r in rs]
                g, tot = _pair_auc(lps, ys)
                auc_good += g
                auc_tot += tot
        out[run_name] = {
            "exists": True,
            "path": str(path),
            "rows": len(rows),
            "tasks": len(by_task),
            "mixed_tasks": len(mixed_ovs),
            "exact_dup_tasks": exact_dup_tasks,
            "logprob_keys_present": logprob_keys,
            "has_per_token_logprobs": bool(has_per_token),
            "mean_pairwise_overlap": float(np.mean(pair_ovs)) if pair_ovs else 0.0,
            "min_pairwise_overlap": float(np.min(pair_ovs)) if pair_ovs else 0.0,
            "max_pairwise_overlap": float(np.max(pair_ovs)) if pair_ovs else 0.0,
            "mean_shared_token_fraction": float(np.mean(shared_fracs)) if shared_fracs else 0.0,
            "mixed_mean_pairwise_overlap": float(np.mean(mixed_ovs)) if mixed_ovs else None,
            "mixed_mean_shared_token_fraction": (
                float(np.mean(mixed_shared)) if mixed_shared else None
            ),
            "aggregate_logprob_within_task_auc": (
                float(auc_good / auc_tot) if auc_tot else None
            ),
            "mean_tokens_field": float(np.mean([r["tokens"] for r in rows if r.get("tokens") is not None]))
            if rows
            else 0.0,
        }
    return out


def run_benchmark(n_tasks: int = 300, k: int = 4, seed: int = 42, repo_root: Path | None = None) -> dict:
    """Run deterministic 3-regime benchmark + real-data audit and apply kill criterion."""
    ss = np.random.SeedSequence(seed)
    seeds = ss.spawn(3)
    regimes = {
        "boilerplate_trap": _evaluate_tasks(
            _generate_boilerplate_trap(n_tasks, k, np.random.default_rng(seeds[0]))
        ),
        "adversarial_length_bias": _evaluate_tasks(
            _generate_adversarial_length_bias(n_tasks, k, np.random.default_rng(seeds[1]))
        ),
        "uniform_noise_control": _evaluate_tasks(
            _generate_uniform_noise_control(n_tasks, k, np.random.default_rng(seeds[2]))
        ),
    }

    bp_sc = regimes["boilerplate_trap"]["scorers"]
    nc_sc = regimes["uniform_noise_control"]["scorers"]

    def _passes_bp(name: str) -> bool:
        d = bp_sc[name]["delta_within_task_auc_vs_mean"]
        st = bp_sc[name]["task_auc_sign_test_vs_mean"]
        return d is not None and d >= 0.05 and st["wins"] > st["losses"] and st["p"] < 0.05

    def _safe_nc(name: str) -> bool:
        auc = nc_sc[name]["within_task_auc"]
        d = nc_sc[name]["delta_within_task_auc_vs_mean"]
        st = nc_sc[name]["task_auc_sign_test_vs_mean"]
        # Under uniform noise, true AUC is 0.50: reject only if systematically worse than mean
        # or strongly above 0.50 chance (avoiding false trips when mean_logprob dips on one seed).
        no_loss = not (st["losses"] > st["wins"] and st["p"] < 0.05) and (d is None or d > -0.05)
        no_bias_above_chance = auc is None or abs(auc - 0.5) < 0.06
        return no_loss and no_bias_above_chance

    bp_win = _passes_bp("diff_mean_logprob") or _passes_bp("pairwise_diff_borda")
    nc_ok = (
        _safe_nc("diff_mean_logprob")
        and _safe_nc("pairwise_diff_borda")
        and _safe_nc("diff_vs_base_logprob")
    )
    verdict = "KEEP" if (bp_win and nc_ok) else "KILL"

    if repo_root is None:
        repo_root = Path(__file__).resolve().parents[2]
    real_data = inspect_saved_runs(repo_root)

    return {
        "bet": "M2",
        "name": "diff_only_contrastive_logprob",
        "seed": seed,
        "n_tasks": n_tasks,
        "k": k,
        "kill_criterion": {
            "target": "diff_mean_logprob or pairwise_diff_borda beats mean_logprob by >= +0.05 within_task_auc (p < 0.05 exact sign test) on boilerplate_trap without losing on uniform_noise_control",
            "boilerplate_diff_mean_pass": bool(_passes_bp("diff_mean_logprob")),
            "boilerplate_borda_pass": bool(_passes_bp("pairwise_diff_borda")),
            "negative_control_diff_mean_ok": bool(_safe_nc("diff_mean_logprob")),
            "negative_control_borda_ok": bool(_safe_nc("pairwise_diff_borda")),
            "verdict": verdict,
        },
        "regimes": regimes,
        "real_data_audit": real_data,
        "real_data_caveat": (
            "Saved docs/macq/jepa-first/{struct-run,evals-run}/rows.jsonl store only scalar "
            "aggregate mean `logprob` (collect.py:46), NOT per-token logprobs. Retroactive "
            "diff-only scoring on real runs requires extending collect.py to persist "
            "token_logprobs (and optionally bare-base token_logprobs)."
        ),
    }


def _format_summary(res: dict) -> str:
    lines = [
        f"M2 diff_logprob benchmark (N={res['n_tasks']}, k={res['k']}, seed={res['seed']})",
        f"VERDICT: {res['kill_criterion']['verdict']}",
    ]
    for rname, rdata in res["regimes"].items():
        lines.append(
            f"\n[{rname}] mixed={rdata['mixed_tasks']}/{rdata['tasks']} "
            f"shared={100 * rdata['mean_shared_token_fraction']:.1f}% "
            f"pair_ov={100 * rdata['mean_pairwise_overlap']:.1f}%"
        )
        for sname in SCORE_NAMES:
            s = rdata["scorers"][sname]
            st = s["task_auc_sign_test_vs_mean"]
            lines.append(
                f"  {sname:22s} auc={s['within_task_auc']:.4f} "
                f"d={s['delta_within_task_auc_vs_mean']:+.4f} "
                f"pick={100 * s['pick_accept']:.1f}% "
                f"sign=({st['wins']}/{st['losses']}, p={st['p']:.4g})"
            )
    lines.append("\n[real_data_audit]")
    for rname, rdata in res["real_data_audit"].items():
        if not rdata.get("exists"):
            lines.append(f"  {rname}: missing")
            continue
        lines.append(
            f"  {rname}: rows={rdata['rows']} tasks={rdata['tasks']} "
            f"mixed={rdata['mixed_tasks']} per_tok_lp={rdata['has_per_token_logprobs']} "
            f"pair_ov={100 * rdata['mean_pairwise_overlap']:.1f}% "
            f"shared={100 * rdata['mean_shared_token_fraction']:.1f}% "
            f"agg_lp_auc={rdata['aggregate_logprob_within_task_auc']}"
        )
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench", action="store_true", help="Run 3-regime deterministic benchmark + real-data audit")
    ap.add_argument("--n-tasks", type=int, default=300)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None, help="Path to write JSON results")
    args = ap.parse_args()
    if not args.bench:
        ap.error("pass --bench")
    res = run_benchmark(n_tasks=args.n_tasks, k=args.k, seed=args.seed)
    print(_format_summary(res))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2) + "\n")
        print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
