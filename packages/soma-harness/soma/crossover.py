# SPDX-License-Identifier: GPL-3.0-or-later
"""Phylogenetic craft crossover: LoRA tensor merging (Linear, TIES, Orthogonal) & Pareto gating."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import tomli_w
from safetensors.numpy import load_file as load_safetensors
from safetensors.numpy import save_file as save_safetensors

import soma_contract as sc
from soma_contract.rules import LORA_TARGETS

from .util import now


# ------------------------------------------------------------------ tensor merges


def _union_keys(dicts: Sequence[dict[str, np.ndarray]]) -> list[str]:
    keys: set[str] = set()
    for d in dicts:
        keys.update(d.keys())
    return sorted(keys)


def _reference_spec(dicts: Sequence[dict[str, np.ndarray]], key: str) -> tuple[tuple[int, ...], np.dtype]:
    ref = next(d[key] for d in dicts if key in d)
    for d in dicts:
        if key in d and d[key].shape != ref.shape:
            raise ValueError(f"tensor {key!r} shape mismatch: {d[key].shape} != {ref.shape}")
    return ref.shape, ref.dtype


def merge_tensors_linear(
    dicts: Sequence[dict[str, np.ndarray]],
    weights: Sequence[float] | None = None,
) -> dict[str, np.ndarray]:
    """Weighted linear average of LoRA tensor dictionaries."""
    if not dicts:
        raise ValueError("dicts must be non-empty")
    if weights is None:
        w = [1.0 / len(dicts)] * len(dicts)
    else:
        if len(weights) != len(dicts):
            raise ValueError("weights length must match dicts length")
        total = float(sum(weights))
        if total <= 0.0:
            raise ValueError("sum of weights must be positive")
        w = [float(x) / total for x in weights]

    out: dict[str, np.ndarray] = {}
    for key in _union_keys(dicts):
        shape, dtype = _reference_spec(dicts, key)
        acc = np.zeros(shape, dtype=np.float32)
        for weight, d in zip(w, dicts):
            if key in d:
                acc += weight * d[key].astype(np.float32)
        out[key] = acc.astype(dtype)
    return out


def _trim_tensor(arr: np.ndarray, density: float) -> np.ndarray:
    """Keep only the top ``density`` fraction of entries by magnitude; zero out the rest."""
    flat = arr.astype(np.float32).ravel()
    n = flat.size
    if n == 0 or density <= 0.0:
        return np.zeros_like(arr, dtype=np.float32)
    if density >= 1.0:
        return arr.astype(np.float32).copy()

    k = max(1, min(n, int(round(density * n))))
    abs_flat = np.abs(flat)
    if k == n:
        return arr.astype(np.float32).copy()
    # Select exact top-k indices by magnitude
    top_idx = np.argpartition(-abs_flat, k - 1)[:k]
    trimmed = np.zeros_like(flat, dtype=np.float32)
    trimmed[top_idx] = flat[top_idx]
    return trimmed.reshape(arr.shape)


def merge_tensors_ties(
    dicts: Sequence[dict[str, np.ndarray]],
    *,
    density: float = 0.6,
    weights: Sequence[float] | None = None,
) -> dict[str, np.ndarray]:
    """True TIES-Merging: Trim low-magnitude deltas, Elect majority sign, Disjoint mean."""
    if not dicts:
        raise ValueError("dicts must be non-empty")
    if not (0.0 <= density <= 1.0):
        raise ValueError("density must be in [0.0, 1.0]")
    if weights is None:
        w = [1.0] * len(dicts)
    else:
        if len(weights) != len(dicts):
            raise ValueError("weights length must match dicts length")
        if any(x < 0.0 for x in weights) or sum(weights) <= 0.0:
            raise ValueError("weights must be non-negative with positive sum")
        w = [float(x) for x in weights]

    out: dict[str, np.ndarray] = {}
    for key in _union_keys(dicts):
        shape, dtype = _reference_spec(dicts, key)

        # 1. Trim
        trimmed_list = [
            _trim_tensor(d[key], density) if key in d else np.zeros(shape, dtype=np.float32)
            for d in dicts
        ]

        # 2. Elect Sign (weighted aggregate signed mass)
        signed_mass = np.zeros(shape, dtype=np.float32)
        for weight, t in zip(w, trimmed_list):
            signed_mass += weight * t
        elected_sign = np.sign(signed_mass)

        # 3. Disjoint Mean (average only non-zero trimmed entries agreeing with elected sign)
        num = np.zeros(shape, dtype=np.float32)
        den = np.zeros(shape, dtype=np.float32)
        for weight, t in zip(w, trimmed_list):
            agree = (t != 0.0) & (elected_sign != 0.0) & (np.sign(t) == elected_sign)
            num += np.where(agree, weight * t, 0.0)
            den += np.where(agree, weight, 0.0)

        merged = np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), 0.0)
        out[key] = merged.astype(dtype)
    return out


def merge_tensors_orthogonal(
    dict_a: dict[str, np.ndarray],
    dict_b: dict[str, np.ndarray],
    *,
    alpha: float = 0.5,
) -> dict[str, np.ndarray]:
    """Project ``dict_b`` onto the orthogonal complement of ``dict_a`` per tensor:

        b_perp = b - (<b, a> / <a, a>) * a
        merged = a + alpha * b_perp

    Preserves ``dict_a``'s signal without destructive interference while grafting ``dict_b``'s
    orthogonal component scaled by ``alpha``.
    """
    out: dict[str, np.ndarray] = {}
    for key in _union_keys([dict_a, dict_b]):
        in_a = key in dict_a
        in_b = key in dict_b
        if in_a and not in_b:
            out[key] = dict_a[key].copy()
            continue
        if in_b and not in_a:
            out[key] = (float(alpha) * dict_b[key].astype(np.float32)).astype(dict_b[key].dtype)
            continue

        a_raw, b_raw = dict_a[key], dict_b[key]
        if a_raw.shape != b_raw.shape:
            raise ValueError(f"tensor {key!r} shape mismatch: {a_raw.shape} != {b_raw.shape}")
        a = a_raw.astype(np.float32)
        b = b_raw.astype(np.float32)
        denom = float(np.dot(a.ravel(), a.ravel()))
        if denom > 1e-12:
            proj_coeff = float(np.dot(b.ravel(), a.ravel())) / denom
            b_perp = b - proj_coeff * a
        else:
            b_perp = b
        merged = a + float(alpha) * b_perp
        out[key] = merged.astype(a_raw.dtype)
    return out


# ------------------------------------------------------------------ Pareto gate


def pareto_gate(
    parent_a_scores: dict[str, float],
    parent_b_scores: dict[str, float],
    offspring_scores: dict[str, float],
    *,
    max_regression: float = 0.02,
) -> tuple[bool, list[str]]:
    """Gate a merged craft against both parents across all evaluated domains.

    Passes iff:
    1. Every domain present in either parent is present in ``offspring_scores``.
    2. For every domain ``k``, ``offspring[k] >= max(parent_a[k], parent_b[k]) - max_regression``.
    3. The offspring's joint mean strictly improves over ``max(mean(parent_a), mean(parent_b))``.
    """
    domains = sorted(set(parent_a_scores) | set(parent_b_scores))
    if not domains:
        return False, ["no domains provided in parent scores"]

    eps = 1e-12
    reasons: list[str] = []
    missing = False
    for k in domains:
        if k not in offspring_scores:
            reasons.append(f"{k}: missing from offspring scores")
            missing = True
            continue
        best_parent = max(
            parent_a_scores.get(k, float("-inf")),
            parent_b_scores.get(k, float("-inf")),
        )
        drop = best_parent - float(offspring_scores[k])
        if drop > max_regression + eps:
            reasons.append(
                f"{k}: regressed by {drop:.4f} below best parent ({best_parent:.4f}), limit {max_regression:.4f}"
            )

    if not missing:
        mean_off = sum(float(offspring_scores[k]) for k in domains) / len(domains)
        mean_a = sum(float(parent_a_scores.get(k, 0.0)) for k in domains) / len(domains)
        mean_b = sum(float(parent_b_scores.get(k, 0.0)) for k in domains) / len(domains)
        best_mean = max(mean_a, mean_b)
        if mean_off <= best_mean + eps:
            reasons.append(
                f"joint mean {mean_off:.4f} did not improve over best parent mean {best_mean:.4f}"
            )

    return not reasons, reasons


# ------------------------------------------------------------------ craft crossover


def _load_craft_tensors(craft_dir: Path, doc: dict[str, Any]) -> dict[str, np.ndarray]:
    weight_files = [
        craft_dir / f["path"]
        for f in doc["files"]
        if f["path"].endswith(".safetensors")
    ]
    if not weight_files:
        raise ValueError(f"{craft_dir}: no .safetensors weight files declared in craft.toml")
    merged: dict[str, np.ndarray] = {}
    for wf in sorted(weight_files):
        tensors = load_safetensors(str(wf))
        for k, v in tensors.items():
            merged[k] = v
    return merged


def _valid_lora_targets(modules: Sequence[str]) -> list[str]:
    seen: list[str] = []
    for m in modules:
        if m.rsplit(".", 1)[-1] in LORA_TARGETS and m not in seen:
            seen.append(m)
    if not seen:
        raise ValueError("no valid v0.2 LoRA target_modules found in parent crafts")
    return seen


def crossover_crafts(
    craft_a_dir: Path,
    craft_b_dir: Path,
    out_dir: Path,
    *,
    name: str,
    version: str,
    method: str = "ties",
    density: float = 0.6,
    alpha: float = 0.5,
    weights: Sequence[float] | None = None,
) -> Path:
    """Merge two verified LoRA crafts into a new contract-verified ``soma.craft/0.2`` craft.

    Enforces:
    - Both parent crafts pass ``soma_contract.verify_craft_dir``.
    - Identical ``base.hash`` (base pinning).
    - Both parents have ``kind == "lora"``.
    - Output craft conforms to ``soma.craft/0.2`` with ``provenance.method = "merge"`` and
      ``provenance.parents`` listing both parents, verified via ``soma_contract.verify_craft_dir``.
    """
    craft_a_dir = Path(craft_a_dir)
    craft_b_dir = Path(craft_b_dir)
    out_dir = Path(out_dir)

    doc_a = sc.verify_craft_dir(craft_a_dir)
    doc_b = sc.verify_craft_dir(craft_b_dir)

    base_hash = doc_a["base"]["hash"]
    if doc_b["base"]["hash"] != base_hash:
        raise sc.ContractError(
            f"base.hash mismatch: {doc_a['name']} uses {base_hash}, {doc_b['name']} uses {doc_b['base']['hash']}"
        )
    if doc_a["kind"] != "lora" or doc_b["kind"] != "lora":
        raise ValueError("crossover_crafts only supports kind = 'lora' crafts")

    hash_a = sc.content_hash(doc_a)
    hash_b = sc.content_hash(doc_b)

    tensors_a = _load_craft_tensors(craft_a_dir, doc_a)
    tensors_b = _load_craft_tensors(craft_b_dir, doc_b)

    if method == "linear":
        merged_tensors = merge_tensors_linear([tensors_a, tensors_b], weights=weights)
    elif method == "ties":
        merged_tensors = merge_tensors_ties([tensors_a, tensors_b], density=density, weights=weights)
    elif method == "orthogonal":
        merged_tensors = merge_tensors_orthogonal(tensors_a, tensors_b, alpha=alpha)
    else:
        raise ValueError(f"unsupported crossover method: {method!r} (expected 'linear', 'ties', or 'orthogonal')")

    adapters_dir = out_dir / "adapters"
    adapters_dir.mkdir(parents=True, exist_ok=True)
    weights_path = adapters_dir / "adapters.safetensors"
    save_safetensors(merged_tensors, str(weights_path))

    # Build file inventory with BLAKE3 hashes
    files = sc.build_craft_files(out_dir)
    for f in files:
        if f["path"].endswith(".safetensors"):
            f["role"] = "weights"

    # Combine adapter metadata
    ad_a = doc_a["adapter"]
    ad_b = doc_b["adapter"]
    target_modules = _valid_lora_targets(list(ad_a["target_modules"]) + list(ad_b["target_modules"]))
    adapter: dict[str, Any] = {
        "format": ad_a["format"],
        "rank": max(int(ad_a["rank"]), int(ad_b["rank"])),
        "alpha": float(ad_a["alpha"]),
        "target_modules": target_modules,
        "fused": False,
    }
    if "scaling" in ad_a:
        adapter["scaling"] = ad_a["scaling"]
    if "layers" in ad_a and ad_a.get("layers") == ad_b.get("layers"):
        adapter["layers"] = ad_a["layers"]

    # Combine router domains & keywords
    router_a = doc_a.get("router", {})
    router_b = doc_b.get("router", {})
    domains = sorted(set(router_a.get("domains", [])) | set(router_b.get("domains", [])))
    keywords = sorted(set(router_a.get("keywords", [])) | set(router_b.get("keywords", [])))
    router: dict[str, Any] = {}
    if domains:
        router["domains"] = domains
    if keywords:
        router["keywords"] = keywords

    craft_doc: dict[str, Any] = {
        "schema": "soma.craft/0.2",
        "name": name,
        "version": version,
        "kind": "lora",
        "description": f"Phylogenetic crossover ({method}) of {doc_a['name']}@{doc_a['version']} and {doc_b['name']}@{doc_b['version']}",
        "license": doc_a.get("license", "Apache-2.0"),
        "created_at": now(),
        "base": dict(doc_a["base"]),
        "adapter": adapter,
        "files": files,
        "provenance": {
            "method": "merge",
            "parents": [
                {"name": doc_a["name"], "version": doc_a["version"], "hash": hash_a},
                {"name": doc_b["name"], "version": doc_b["version"], "hash": hash_b},
            ],
            "tool": "soma-crossover 0.1.0",
        },
        "ext": {
            "crossover": {
                "method": method,
                "density": float(density),
                "alpha": float(alpha),
            }
        },
    }
    if router:
        craft_doc["router"] = router

    (out_dir / "craft.toml").write_text(tomli_w.dumps(craft_doc), encoding="utf-8")

    # Self-verify against soma.craft/0.2 schema, rules (merge-parents, lora-targets), and BLAKE3 hashes
    sc.verify_craft_dir(out_dir, base_hash=base_hash)
    return out_dir
