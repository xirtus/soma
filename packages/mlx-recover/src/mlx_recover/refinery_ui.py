"""Fnord's Model Refinery Live Web UI & Studio (`fnords ui`).

Zero-dependency Python stdlib local web server (`ThreadingHTTPServer`) serving a
self-contained dark-mode SPA and JSON REST API for inspecting host hardware,
planning recipes, monitoring forge runs, and verifying `.craft` bundles.
"""

from __future__ import annotations

import hmac
import json
import os
import platform
import secrets
import subprocess
import sys
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, unquote, urlparse

import yaml

from . import runner
from .recipe import load_recipe


def _default_recipes_dir() -> Path:
    cwd_recipes = Path.cwd() / "recipes"
    if cwd_recipes.is_dir():
        return cwd_recipes
    pkg_recipes = Path(__file__).resolve().parents[2] / "recipes"
    if pkg_recipes.is_dir():
        return pkg_recipes
    return cwd_recipes


def _default_runs_dir() -> Path:
    return Path.cwd() / "runs"


def _detect_total_ram_bytes() -> Optional[int]:
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            ).strip()
            return int(out)
        except (OSError, ValueError, subprocess.SubprocessError):
            return None
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text("utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
        except (OSError, ValueError):
            return None
    return None


def get_system_info() -> dict[str, Any]:
    total_bytes = _detect_total_ram_bytes()
    total_gb = round(total_bytes / (1024**3), 2) if total_bytes else None
    if total_gb is not None:
        if total_gb >= 64:
            ratio = 0.75
        elif total_gb >= 24:
            ratio = 0.70
        else:
            ratio = 0.65
        wired_ceiling_gb: Optional[float] = round(total_gb * ratio, 2)
    else:
        wired_ceiling_gb = None

    arch = platform.machine()
    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "arch": arch,
        "cpu_count": os.cpu_count() or 1,
        "total_ram_bytes": total_bytes,
        "total_ram_gb": total_gb,
        "recommended_wired_ceiling_gb": wired_ceiling_gb,
        "unified_memory": sys.platform == "darwin" and arch in ("arm64", "aarch64"),
        "python_version": platform.python_version(),
    }


def _safe_child_path(base_dir: Path, raw_name: str, *, allow_nested: bool = False) -> Optional[Path]:
    """Resolve `raw_name` strictly inside `base_dir`, rejecting traversal attempts."""
    if not raw_name or "\x00" in raw_name:
        return None
    if raw_name.startswith(("/", "\\")) or "\\" in raw_name:
        return None
    parts = Path(raw_name).parts
    if not parts or any(p in ("..", ".") for p in parts):
        return None
    if not allow_nested and len(parts) != 1:
        return None
    root = base_dir.resolve()
    candidate = (root / raw_name).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        return None
    if candidate == root:
        return None
    return candidate


def list_recipes(recipes_dir: Path) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    if recipes_dir.is_dir():
        for path in sorted(recipes_dir.glob("*.yaml")):
            if not path.is_file():
                continue
            try:
                raw = yaml.safe_load(path.read_text("utf-8"))
                if not isinstance(raw, dict):
                    raise ValueError("top-level YAML must be a mapping")
                stages = raw.get("stages") or []
                stage_types = [
                    s.get("stage", "unknown") if isinstance(s, dict) else str(s)
                    for s in stages
                ]
                name = str(raw.get("name") or path.stem)
                items.append(
                    {
                        "file": path.name,
                        "name": name,
                        "model": str(raw.get("base", "")),
                        "base": str(raw.get("base", "")),
                        "workdir": str(raw.get("workdir") or f"runs/{name}"),
                        "stage_count": len(stages),
                        "stage_types": stage_types,
                        "valid": True,
                    }
                )
            except Exception as exc:
                items.append(
                    {
                        "file": path.name,
                        "name": path.stem,
                        "model": "",
                        "base": "",
                        "workdir": "",
                        "stage_count": 0,
                        "stage_types": [],
                        "valid": False,
                        "error": str(exc),
                    }
                )
    return {"recipes_dir": str(recipes_dir), "recipes": items}


def plan_recipe(recipes_dir: Path, recipe_name: str) -> tuple[int, dict[str, Any]]:
    candidate = _safe_child_path(recipes_dir, recipe_name, allow_nested=False)
    if candidate is None:
        return HTTPStatus.BAD_REQUEST, {"error": f"invalid recipe name: {recipe_name!r}"}
    if not candidate.is_file() and not recipe_name.endswith(".yaml"):
        alt = _safe_child_path(recipes_dir, f"{recipe_name}.yaml", allow_nested=False)
        if alt is not None and alt.is_file():
            candidate = alt
    if not candidate.is_file() or candidate.suffix not in (".yaml", ".yml"):
        return HTTPStatus.NOT_FOUND, {"error": f"recipe not found: {recipe_name!r}"}

    try:
        recipe = load_recipe(candidate)
        plans = runner.plan(recipe)
    except Exception as exc:
        return HTTPStatus.BAD_REQUEST, {"error": f"failed to plan recipe: {exc}"}

    stages = []
    for p in plans:
        stages.append(
            {
                "id": p.id,
                "stage": p.stage.stage,
                "model": p.model,
                "teacher": p.teacher,
                "adapter": p.adapter,
                "baseline": p.baseline,
                "bit_plan": getattr(p.stage, "bit_plan", None),
                "digest": p.digest,
                "config": p.stage.model_dump(mode="json"),
            }
        )
    return HTTPStatus.OK, {
        "file": candidate.name,
        "name": recipe.name,
        "base": recipe.base,
        "seed": recipe.seed,
        "workdir": recipe.workdir or f"runs/{recipe.name}",
        "recipe_digest": recipe.digest(),
        "stages": stages,
    }


def _extract_stage_metrics(entry: dict[str, Any]) -> dict[str, Any]:
    result = entry.get("result")
    metrics = result.get("metrics") if isinstance(result, dict) else None
    if not isinstance(metrics, dict):
        metrics = {}
    return {
        "bits_per_weight": metrics.get("bits_per_weight"),
        "weights_mb": metrics.get("weights_mb"),
        "ppl_ratio": metrics.get("ppl_ratio"),
        "kl": metrics.get("kl"),
        "top1_agreement": metrics.get("top1_agreement"),
        "heldout_kl": metrics.get("heldout_kl"),
        "heldout_ppl": metrics.get("heldout_ppl"),
        "heldout_top1_agreement": metrics.get("heldout_top1_agreement"),
        "peak_memory_gb": entry.get("peak_memory_gb"),
    }


def _parse_run_state(run_id: str, state_file: Path) -> dict[str, Any]:
    raw = json.loads(state_file.read_text("utf-8"))
    raw_stages = raw.get("stages") if isinstance(raw, dict) else {}
    if not isinstance(raw_stages, dict):
        raw_stages = {}

    stages_list: list[dict[str, Any]] = []
    done_count = 0
    failed_count = 0
    running_count = 0
    total_seconds = 0.0
    peak_memory_gb: Optional[float] = None
    latest_metrics: dict[str, Any] = {}

    for stage_id, entry in raw_stages.items():
        if not isinstance(entry, dict):
            continue
        status = str(entry.get("status", "unknown"))
        if status == "done":
            done_count += 1
        elif status == "running":
            running_count += 1
        elif status in ("error", "gate_failed", "failed"):
            failed_count += 1

        sec = entry.get("seconds")
        if isinstance(sec, (int, float)):
            total_seconds += float(sec)

        pm = entry.get("peak_memory_gb")
        if isinstance(pm, (int, float)):
            peak_memory_gb = float(pm) if peak_memory_gb is None else max(peak_memory_gb, float(pm))

        metrics = _extract_stage_metrics(entry)
        if any(v is not None for k, v in metrics.items() if k != "peak_memory_gb"):
            latest_metrics = {k: v for k, v in metrics.items() if v is not None}

        stages_list.append(
            {
                "id": stage_id,
                "stage": entry.get("stage", "unknown"),
                "status": status,
                "model": entry.get("model"),
                "digest": entry.get("digest"),
                "seconds": sec,
                "peak_memory_gb": pm,
                "max_rss_gb": entry.get("max_rss_gb"),
                "footprint_gb": entry.get("footprint_gb"),
                "max_footprint_gb": entry.get("max_footprint_gb"),
                "error": entry.get("error"),
                "metrics": metrics,
                "result": entry.get("result"),
            }
        )

    if running_count > 0:
        overall = "running"
    elif failed_count > 0:
        overall = "failed"
    elif done_count > 0 and done_count == len(stages_list):
        overall = "done"
    elif stages_list:
        overall = "partial"
    else:
        overall = "empty"

    mtime = datetime.fromtimestamp(state_file.stat().st_mtime, tz=timezone.utc).isoformat()
    return {
        "id": run_id,
        "name": run_id,
        "recipe": raw.get("recipe", run_id) if isinstance(raw, dict) else run_id,
        "recipe_digest": raw.get("recipe_digest") if isinstance(raw, dict) else None,
        "status": overall,
        "stage_count": len(stages_list),
        "done_count": done_count,
        "failed_count": failed_count,
        "running_count": running_count,
        "total_seconds": round(total_seconds, 2),
        "peak_memory_gb": round(peak_memory_gb, 2) if peak_memory_gb is not None else None,
        "latest_metrics": latest_metrics,
        "updated_at": mtime,
        "stages": stages_list,
    }


def list_runs(runs_dir: Path) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    if runs_dir.is_dir():
        for entry in sorted(runs_dir.iterdir()):
            if not entry.is_dir():
                continue
            state_file = entry / "state.json"
            if not state_file.is_file():
                continue
            try:
                parsed = _parse_run_state(entry.name, state_file)
                items.append({k: v for k, v in parsed.items() if k != "stages"})
            except Exception as exc:
                items.append(
                    {
                        "id": entry.name,
                        "name": entry.name,
                        "recipe": entry.name,
                        "status": "corrupt",
                        "stage_count": 0,
                        "done_count": 0,
                        "failed_count": 0,
                        "running_count": 0,
                        "error": str(exc),
                    }
                )
    return {"runs_dir": str(runs_dir), "runs": items}


def get_run(runs_dir: Path, run_name: str) -> tuple[int, dict[str, Any]]:
    candidate = _safe_child_path(runs_dir, run_name, allow_nested=False)
    if candidate is None:
        return HTTPStatus.BAD_REQUEST, {"error": f"invalid run name: {run_name!r}"}
    state_file = candidate / "state.json"
    if not state_file.is_file():
        return HTTPStatus.NOT_FOUND, {"error": f"run not found: {run_name!r}"}
    try:
        return HTTPStatus.OK, _parse_run_state(candidate.name, state_file)
    except Exception as exc:
        return HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"failed to read state.json: {exc}"}


def _collect_receipts(craft_dir: Path) -> list[dict[str, Any]]:
    receipts_dir = craft_dir / "receipts"
    out: list[dict[str, Any]] = []
    if not receipts_dir.is_dir():
        return out
    for p in sorted(receipts_dir.iterdir()):
        if not p.is_file():
            continue
        item: dict[str, Any] = {"file": p.name, "size": p.stat().st_size}
        if p.suffix == ".json":
            try:
                doc = json.loads(p.read_text("utf-8"))
                if isinstance(doc, dict):
                    item["schema"] = doc.get("schema")
                    item["suite"] = doc.get("suite")
                    item["verdict"] = doc.get("verdict")
            except Exception:
                pass
        out.append(item)
    return out


def _resolve_craft_path(craft_path_str: str, root: Path) -> tuple[Path | None, str | None]:
    """Resolve a user-supplied craft path strictly inside the configured root."""
    if not craft_path_str or not isinstance(craft_path_str, str) or "\x00" in craft_path_str:
        return None, "missing craft directory path"
    raw = Path(craft_path_str).expanduser()
    root_resolved = root.resolve()
    if not raw.is_absolute():
        if any(part in ("..", ".") for part in raw.parts):
            return None, "craft path must stay inside the configured root"
        candidate = root_resolved / raw
    else:
        candidate = raw
    try:
        resolved = candidate.resolve()
        resolved.relative_to(root_resolved)
    except (OSError, ValueError):
        return None, f"craft path is outside the configured root {root_resolved}"
    if resolved == root_resolved:
        return None, "craft path must name a directory below the configured root"
    return resolved, None


def verify_craft(
    craft_path_str: str,
    *,
    root: Path | str | None = None,
) -> dict[str, Any]:
    empty = {
        "ok": False,
        "path": craft_path_str,
        "name": None,
        "version": None,
        "kind": None,
        "hash": None,
        "base_hash": None,
        "base_model_id": None,
        "license": None,
        "files": [],
        "receipts": [],
        "signed": False,
        "error": None,
    }
    if not craft_path_str or not isinstance(craft_path_str, str):
        empty["error"] = "missing craft directory path"
        return empty

    craft_dir, path_error = _resolve_craft_path(
        craft_path_str, Path(root) if root is not None else Path.cwd()
    )
    if craft_dir is None:
        empty["error"] = path_error
        return empty
    if not craft_dir.is_dir():
        empty["error"] = f"craft directory does not exist: {craft_dir}"
        return empty

    try:
        import soma_contract

        doc = soma_contract.verify_craft_dir(craft_dir)
        c_hash = soma_contract.content_hash(doc)
        base = doc.get("base") if isinstance(doc.get("base"), dict) else {}
        return {
            "ok": True,
            "path": str(craft_dir),
            "name": doc.get("name"),
            "version": doc.get("version"),
            "kind": doc.get("kind"),
            "schema": doc.get("schema"),
            "hash": c_hash,
            "base_hash": base.get("hash"),
            "base_model_id": base.get("model_id"),
            "license": doc.get("license"),
            "files": doc.get("files", []),
            "receipts": _collect_receipts(craft_dir),
            "signed": "signature" in doc,
            "error": None,
        }
    except Exception as exc:
        empty["receipts"] = _collect_receipts(craft_dir)
        empty["error"] = str(exc)
        return empty


DEFAULT_TOKENIZER_SAMPLES: dict[str, str] = {
    "rust": (
        "fn sum_u32(xs: &[u32]) -> u32 {\n"
        "    xs.iter().copied().fold(0u32, |acc, x| acc.wrapping_add(x))\n"
        "}\n"
    ),
    "math": (
        "Let f(x) = x^2 + 3x - 10. Solve f(x) = 0 => (x + 5)(x - 2) = 0, so x in {-5, 2}.\n"
    ),
    "blender_bpy": (
        "import bpy\n"
        "bpy.ops.mesh.primitive_cube_add(size=2.0, location=(1.0, 2.0, 0.5))\n"
    ),
}


def _estimate_muon_adamw_savings(cfg: Any, total_params: int) -> dict[str, Any]:
    """Compute analytical Muon+AdamW optimizer state breakdown for a SomaScratchConfig."""
    d = int(cfg.hidden_size)
    head_dim = int(cfg.head_dim)
    kv_dim = int(cfg.num_key_value_heads) * head_dim

    embed_params = int(cfg.vocab_size) * d
    head_params = 0 if cfg.tie_word_embeddings else embed_params
    norm_per_layer = 2 * d + (2 * head_dim if cfg.qk_norm else 0)
    router_per_layer = d * int(cfg.num_experts) if cfg.is_moe else 0

    adamw_params = embed_params + head_params + d + int(cfg.num_layers) * (norm_per_layer + router_per_layer)
    muon_params = max(0, total_params - adamw_params)

    # float32 optimizer state: Muon keeps 1 buffer (4 B/param), AdamW keeps 2 (8 B/param).
    muon_state_bytes = 4 * muon_params
    adamw_state_bytes = 8 * adamw_params
    hybrid_state_bytes = muon_state_bytes + adamw_state_bytes
    pure_adamw_state_bytes = 8 * total_params
    saved_bytes = pure_adamw_state_bytes - hybrid_state_bytes
    savings_pct = (100.0 * saved_bytes / pure_adamw_state_bytes) if pure_adamw_state_bytes > 0 else 0.0

    mib = 1024.0 * 1024.0
    return {
        "muon_params": muon_params,
        "adamw_params": adamw_params,
        "total_params": total_params,
        "muon_state_bytes": muon_state_bytes,
        "adamw_state_bytes": adamw_state_bytes,
        "hybrid_state_bytes": hybrid_state_bytes,
        "pure_adamw_state_bytes": pure_adamw_state_bytes,
        "saved_bytes": saved_bytes,
        "muon_state_mb": round(muon_state_bytes / mib, 3),
        "adamw_state_mb": round(adamw_state_bytes / mib, 3),
        "hybrid_state_mb": round(hybrid_state_bytes / mib, 3),
        "pure_adamw_state_mb": round(pure_adamw_state_bytes / mib, 3),
        "saved_mb": round(saved_bytes / mib, 3),
        "savings_pct": round(savings_pct, 2),
    }


def get_agency_presets() -> dict[str, Any]:
    """Return scratch presets, fp16/4-bit memory footprints, ceiling fit, and Muon+AdamW savings."""
    from .scratch_arch import PRESETS, estimate_config_params, estimate_memory_mb

    sys_info = get_system_info()
    wired_ceiling_gb = sys_info.get("recommended_wired_ceiling_gb")

    presets: list[dict[str, Any]] = []
    for name, cfg in PRESETS.items():
        total_params, active_params = estimate_config_params(cfg)
        fp16_mb = round(estimate_memory_mb(cfg, bytes_per_param=2.0), 3)
        int4_mb = round(estimate_memory_mb(cfg, bytes_per_param=0.5), 3)
        fp16_gb = round(fp16_mb / 1024.0, 4)
        int4_gb = round(int4_mb / 1024.0, 4)

        if wired_ceiling_gb is not None:
            fits_fp16: Optional[bool] = fp16_gb <= float(wired_ceiling_gb)
            fits_4bit: Optional[bool] = int4_gb <= float(wired_ceiling_gb)
        else:
            fits_fp16 = None
            fits_4bit = None

        opt_savings = _estimate_muon_adamw_savings(cfg, total_params)
        presets.append(
            {
                "name": name,
                "is_moe": cfg.is_moe,
                "total_params": total_params,
                "active_params": active_params,
                "fp16_mb": fp16_mb,
                "int4_mb": int4_mb,
                "fp16_gb": fp16_gb,
                "int4_gb": int4_gb,
                "fits_wired_ceiling": fits_fp16,
                "fits_wired_ceiling_fp16": fits_fp16,
                "fits_wired_ceiling_4bit": fits_4bit,
                "optimizer_savings": opt_savings,
                "config": cfg.to_dict(),
            }
        )

    avg_savings_pct = (
        round(sum(p["optimizer_savings"]["savings_pct"] for p in presets) / len(presets), 2)
        if presets
        else 0.0
    )
    return {
        "recommended_wired_ceiling_gb": wired_ceiling_gb,
        "total_ram_gb": sys_info.get("total_ram_gb"),
        "optimizer_summary": {
            "strategy": "Muon+AdamW",
            "muon_buffers": 1,
            "adamw_buffers": 2,
            "mean_savings_pct": avg_savings_pct,
        },
        "presets": presets,
    }


def get_agency_datasets(domain: Optional[str] = None) -> tuple[int, dict[str, Any]]:
    """Return offline curated domain profiles and ranked dataset candidates."""
    from dataclasses import asdict
    from .dataset_scout import DOMAIN_PROFILES, DatasetScout

    scout = DatasetScout()
    available_domains = list(DOMAIN_PROFILES.keys())

    def _profile_summary(key: str) -> dict[str, Any]:
        prof = DOMAIN_PROFILES[key]
        return {
            "description": prof.get("description", ""),
            "modalities": list(prof.get("modalities") or []),
            "queries": list(prof.get("queries") or []),
            "preferred_licenses": list(prof.get("preferred_licenses") or []),
        }

    if domain:
        if domain not in DOMAIN_PROFILES:
            return HTTPStatus.BAD_REQUEST, {
                "error": f"unknown domain {domain!r}",
                "available_domains": available_domains,
            }
        ranked = [asdict(c) for c in scout.scout_domain(domain, live_query=False)]
        return HTTPStatus.OK, {
            "domain": domain,
            "domains": available_domains,
            "profiles": {domain: _profile_summary(domain)},
            "candidates": ranked,
            "datasets_by_domain": {domain: ranked},
        }

    datasets_by_domain = {
        key: [asdict(c) for c in scout.scout_domain(key, live_query=False)]
        for key in available_domains
    }
    return HTTPStatus.OK, {
        "domain": None,
        "domains": available_domains,
        "profiles": {key: _profile_summary(key) for key in available_domains},
        "datasets_by_domain": datasets_by_domain,
    }


def run_tokenizer_bench(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Train a SomaBpeTokenizer on provided or default samples and benchmark compression."""
    from .tokenizer_lab import SOMA_CONTROL_TOKENS, SomaBpeTokenizer

    raw_samples = body.get("samples")
    if raw_samples is None:
        samples = dict(DEFAULT_TOKENIZER_SAMPLES)
    else:
        if not isinstance(raw_samples, dict) or not raw_samples:
            return HTTPStatus.BAD_REQUEST, {
                "error": "'samples' must be a non-empty mapping of domain -> text"
            }
        samples = {str(k): str(v) for k, v in raw_samples.items()}

    raw_vocab = body.get("vocab_size", 512)
    try:
        vocab_size = int(raw_vocab)
    except (TypeError, ValueError):
        return HTTPStatus.BAD_REQUEST, {"error": "'vocab_size' must be an integer"}
    min_vocab = 256 + len(SOMA_CONTROL_TOKENS)
    vocab_size = max(min_vocab, min(4096, vocab_size))

    tok = SomaBpeTokenizer.train_from_texts(list(samples.values()), vocab_size=vocab_size)
    ratios = tok.benchmark_compression(samples)
    return HTTPStatus.OK, {
        "backend": tok.backend,
        "vocab_size": tok.vocab_size,
        "control_tokens": list(tok.control_tokens),
        "chars_per_token": {k: round(float(v), 4) for k, v in ratios.items()},
        "samples_used": list(samples.keys()),
    }


def eval_blender_script(
    body: dict[str, Any], *, allow_live_blender: bool = False
) -> tuple[int, dict[str, Any]]:
    """Evaluate a bpy script in HeadlessBlenderSandbox (defaulting to isolated dry-run)."""
    from .blender_sandbox import HeadlessBlenderSandbox

    script = body.get("script")
    if not isinstance(script, str):
        return HTTPStatus.BAD_REQUEST, {"error": "missing 'script' string field"}

    raw_targets = body.get("target_objects", [])
    if raw_targets is None:
        target_objects: list[str] = []
    elif isinstance(raw_targets, (list, tuple)):
        target_objects = [str(item) for item in raw_targets]
    else:
        return HTTPStatus.BAD_REQUEST, {"error": "'target_objects' must be a list of strings"}

    raw_dry = body.get("force_dry_run", True)
    if not isinstance(raw_dry, bool):
        return HTTPStatus.BAD_REQUEST, {"error": "'force_dry_run' must be a boolean"}
    if not raw_dry and not allow_live_blender:
        return HTTPStatus.FORBIDDEN, {
            "error": "live Blender execution is disabled; use force_dry_run=true "
            "or start the studio with --allow-live-blender"
        }

    target_bbox_bounds = body.get("target_bbox_bounds")
    sandbox = HeadlessBlenderSandbox()
    result = sandbox.evaluate_script(
        script,
        target_objects=target_objects,
        target_bbox_bounds=target_bbox_bounds,
        force_dry_run=raw_dry,
    )
    return HTTPStatus.OK, {
        "execution_ok": result.execution_ok,
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "scene_graph": result.scene_graph.to_dict() if result.scene_graph is not None else None,
        "scene_graph_reward": result.scene_graph_reward,
        "bbox_reward": result.bbox_reward,
        "visual_diff_reward": result.visual_diff_reward,
        "total_reward": result.total_reward,
        "duration_ms": result.duration_ms,
        "mode": result.mode,
        "blender_binary_found": sandbox.blender_bin is not None,
    }


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Fnord's Model Refinery — Live Studio</title>
<style>
  :root {
    --bg: #090b10;
    --bg-elev: #111520;
    --bg-card: #161c2b;
    --bg-hover: #1d2538;
    --border: #263046;
    --text: #e6ebf5;
    --muted: #8b97b0;
    --accent: #f59e0b;
    --accent-dim: rgba(245, 158, 11, 0.14);
    --cyan: #38bdf8;
    --green: #10b981;
    --green-dim: rgba(16, 185, 129, 0.15);
    --red: #f43f5e;
    --red-dim: rgba(244, 63, 94, 0.15);
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: radial-gradient(circle at top right, #141c2e 0%, var(--bg) 52%);
    color: var(--text);
    font-family: var(--sans);
    min-height: 100vh;
    line-height: 1.5;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 16px 28px;
    border-bottom: 1px solid var(--border);
    background: rgba(9, 11, 16, 0.85);
    backdrop-filter: blur(10px);
    position: sticky;
    top: 0;
    z-index: 20;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .logo {
    width: 34px; height: 34px; border-radius: 8px;
    background: linear-gradient(135deg, var(--accent), #d97706);
    display: grid; place-items: center;
    font-family: var(--mono); font-weight: 800; color: #090b10; font-size: 16px;
    box-shadow: 0 0 18px rgba(245, 158, 11, 0.35);
  }
  .brand h1 { margin: 0; font-size: 16px; letter-spacing: 0.04em; text-transform: uppercase; }
  .brand small { display: block; color: var(--muted); font-size: 11px; letter-spacing: 0.08em; text-transform: uppercase; }
  .status-pill {
    font-family: var(--mono); font-size: 12px; padding: 5px 11px; border-radius: 999px;
    background: var(--green-dim); color: var(--green); border: 1px solid rgba(16,185,129,0.3);
  }
  nav.tabs {
    display: flex; gap: 6px; padding: 12px 28px 0; border-bottom: 1px solid var(--border);
    background: rgba(17, 21, 32, 0.65); overflow-x: auto;
  }
  nav.tabs button {
    background: transparent; color: var(--muted); border: none; border-bottom: 2px solid transparent;
    padding: 10px 16px; font-size: 13px; font-weight: 600; cursor: pointer; white-space: nowrap;
    transition: color 0.15s, border-color 0.15s;
  }
  nav.tabs button:hover { color: var(--text); }
  nav.tabs button.active { color: var(--accent); border-bottom-color: var(--accent); }
  main { max-width: 1260px; margin: 0 auto; padding: 24px 28px 56px; }
  section.panel { display: none; }
  section.panel.active { display: block; }
  .grid { display: grid; gap: 16px; }
  .grid-4 { grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); }
  .grid-2 { grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); }
  .split { display: grid; grid-template-columns: 330px 1fr; gap: 18px; align-items: start; }
  @media (max-width: 860px) { .split { grid-template-columns: 1fr; } }
  .card {
    background: var(--bg-card); border: 1px solid var(--border); border-radius: 12px; padding: 18px;
  }
  .card h2, .card h3 { margin: 0 0 12px; font-size: 14px; letter-spacing: 0.04em; text-transform: uppercase; color: var(--muted); }
  .stat-value { font-size: 26px; font-weight: 700; font-family: var(--mono); color: var(--text); }
  .stat-sub { font-size: 12px; color: var(--muted); margin-top: 4px; }
  .mono { font-family: var(--mono); }
  .muted { color: var(--muted); }
  .badge {
    display: inline-block; padding: 2px 8px; border-radius: 6px; font-family: var(--mono); font-size: 11px;
    background: rgba(56, 189, 248, 0.12); color: var(--cyan); border: 1px solid rgba(56, 189, 248, 0.25);
  }
  .badge.ok, .badge.done { background: var(--green-dim); color: var(--green); border-color: rgba(16,185,129,0.3); }
  .badge.warn, .badge.running, .badge.partial { background: var(--accent-dim); color: var(--accent); border-color: rgba(245,158,11,0.3); }
  .badge.err, .badge.failed, .badge.error, .badge.gate_failed { background: var(--red-dim); color: var(--red); border-color: rgba(244,63,94,0.3); }
  .list-item {
    padding: 12px 14px; border: 1px solid var(--border); border-radius: 10px; background: var(--bg-elev);
    cursor: pointer; margin-bottom: 10px; transition: border-color 0.15s, background 0.15s;
  }
  .list-item:hover, .list-item.selected { border-color: var(--accent); background: var(--bg-hover); }
  .list-item .title { font-weight: 600; font-size: 14px; display: flex; justify-content: space-between; align-items: center; gap: 8px; }
  .list-item .sub { font-size: 12px; color: var(--muted); margin-top: 4px; font-family: var(--mono); word-break: break-all; }
  .chips { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 8px; }
  label.ctrl { display: block; margin-bottom: 14px; font-size: 13px; color: var(--muted); }
  label.ctrl span.val { float: right; color: var(--accent); font-family: var(--mono); font-weight: 600; }
  input[type="range"] { width: 100%; accent-color: var(--accent); margin-top: 6px; }
  input[type="text"], select, textarea {
    width: 100%; padding: 10px 12px; border-radius: 8px; border: 1px solid var(--border);
    background: var(--bg-elev); color: var(--text); font-family: var(--mono); font-size: 13px;
  }
  textarea { resize: vertical; font-size: 12px; line-height: 1.45; }
  button.btn {
    background: var(--accent); color: #090b10; border: none; border-radius: 8px;
    padding: 10px 16px; font-weight: 700; font-size: 13px; cursor: pointer;
  }
  button.btn:hover { filter: brightness(1.08); }
  button.btn-ghost {
    background: var(--bg-elev); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 12px; font-size: 12px; cursor: pointer;
  }
  .bar-wrap { height: 26px; background: var(--bg-elev); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; display: flex; margin: 14px 0; }
  .bar-seg { height: 100%; transition: width 0.2s; }
  .bar-w { background: var(--accent); }
  .bar-kv { background: var(--cyan); }
  .bar-ov { background: #a78bfa; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; }
  td.mono { font-size: 12px; }
  .stage-node {
    border: 1px solid var(--border); border-left: 3px solid var(--accent); border-radius: 10px;
    padding: 12px 14px; background: var(--bg-elev); margin-bottom: 10px;
  }
  .stage-head { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; }
  .stage-meta { font-family: var(--mono); font-size: 12px; color: var(--muted); margin-top: 6px; display: flex; flex-wrap: wrap; gap: 12px; }
  pre.json {
    background: #07090d; border: 1px solid var(--border); border-radius: 8px; padding: 10px;
    overflow-x: auto; font-size: 11px; font-family: var(--mono); color: #cbd5e1; margin: 8px 0 0;
  }
  .row { display: flex; gap: 10px; align-items: center; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="logo">F</div>
    <div>
      <h1>Fnord's Model Refinery</h1>
      <small>Fnord's Model Agency &middot; Local MLX Studio</small>
    </div>
  </div>
  <div id="hdr-status" class="status-pill">connecting...</div>
</header>

<nav class="tabs" role="tablist">
  <button class="active" data-tab="hardware">1. Hardware &amp; Memory Lab</button>
  <button data-tab="recipes">2. Recipes &amp; Planner</button>
  <button data-tab="runs">3. Live Forge Runs</button>
  <button data-tab="craft">4. Craft Verifier</button>
  <button data-tab="agency">5. Model Agency</button>
</nav>

<main>
  <!-- TAB 1: HARDWARE -->
  <section id="tab-hardware" class="panel active">
    <div class="grid grid-4" id="sys-cards" style="margin-bottom:18px;"></div>
    <div class="grid grid-2">
      <div class="card">
        <h2>Unified RAM &amp; Bit-Width Simulator</h2>
        <label class="ctrl">Model Parameters (Billions) <span class="val" id="sim-params-v">7.0 B</span>
          <input type="range" id="sim-params" min="0.5" max="72" step="0.5" value="7" />
        </label>
        <label class="ctrl">Quantization Bit-Width <span class="val" id="sim-bits-v">4.0 bpw</span>
          <input type="range" id="sim-bits" min="2" max="16" step="0.5" value="4" />
        </label>
        <label class="ctrl">Context Length (Tokens) <span class="val" id="sim-ctx-v">8192</span>
          <input type="range" id="sim-ctx" min="1024" max="65536" step="1024" value="8192" />
        </label>
        <label class="ctrl">Recovery / LoRA Overhead (%) <span class="val" id="sim-ov-v">15%</span>
          <input type="range" id="sim-ov" min="0" max="50" step="5" value="15" />
        </label>
      </div>
      <div class="card">
        <h2>Estimated Memory Envelope</h2>
        <div id="sim-verdict" style="margin-bottom:8px;"></div>
        <div class="bar-wrap">
          <div id="bar-w" class="bar-seg bar-w" style="width:0%"></div>
          <div id="bar-kv" class="bar-seg bar-kv" style="width:0%"></div>
          <div id="bar-ov" class="bar-seg bar-ov" style="width:0%"></div>
        </div>
        <table>
          <tbody>
            <tr><td>Quantized Weights</td><td class="mono" id="sim-w-gb">-</td></tr>
            <tr><td>KV Cache (fp16 est.)</td><td class="mono" id="sim-kv-gb">-</td></tr>
            <tr><td>Activations &amp; Overhead</td><td class="mono" id="sim-ov-gb">-</td></tr>
            <tr><td><strong>Total Footprint</strong></td><td class="mono"><strong id="sim-tot-gb">-</strong></td></tr>
            <tr><td>Recommended Wired Ceiling</td><td class="mono" id="sim-ceil-gb">-</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- TAB 2: RECIPES -->
  <section id="tab-recipes" class="panel">
    <div class="split">
      <div class="card">
        <div class="row" style="justify-content:space-between; margin-bottom:10px;">
          <h2 style="margin:0;">Recipes</h2>
          <button class="btn-ghost" data-action="load-recipes">Refresh</button>
        </div>
        <div id="recipes-list" class="muted">Loading recipes...</div>
      </div>
      <div class="card">
        <h2>Stage DAG &amp; Digests</h2>
        <div id="plan-detail" class="muted">Select a recipe on the left to inspect its planned DAG and stage digests.</div>
      </div>
    </div>
  </section>

  <!-- TAB 3: RUNS -->
  <section id="tab-runs" class="panel">
    <div class="split">
      <div class="card">
        <div class="row" style="justify-content:space-between; margin-bottom:10px;">
          <h2 style="margin:0;">Forge Runs</h2>
          <button class="btn-ghost" data-action="load-runs">Refresh</button>
        </div>
        <div id="runs-list" class="muted">Loading runs...</div>
      </div>
      <div class="card">
        <h2>Run Metrics &amp; Stage Telemetry</h2>
        <div id="run-detail" class="muted">Select a run to inspect stage metrics (bpw, ppl_ratio, KL, top-1 agreement, peak GB).</div>
      </div>
    </div>
  </section>

  <!-- TAB 4: CRAFT VERIFIER -->
  <section id="tab-craft" class="panel">
    <div class="card" style="margin-bottom:16px;">
      <h2>Verify .craft Bundle (soma-contract)</h2>
      <div class="row">
        <input type="text" id="craft-path" placeholder="/path/to/my-model.craft" />
        <button class="btn" data-action="verify-craft">Verify Craft</button>
      </div>
    </div>
    <div id="craft-result"></div>
  </section>

  <!-- TAB 5: MODEL AGENCY -->
  <section id="tab-agency" class="panel">
    <div class="card" style="margin-bottom:16px;">
      <div class="row" style="justify-content:space-between; margin-bottom:10px; flex-wrap:wrap;">
        <div>
          <h2 style="margin:0;">Scratch Presets &amp; Muon+AdamW Savings</h2>
          <div id="agency-presets-meta" class="muted mono" style="font-size:12px; margin-top:4px;">Loading scratch presets...</div>
        </div>
        <button class="btn-ghost" data-action="load-presets">Refresh Presets</button>
      </div>
      <div id="agency-presets-table" class="muted">Loading...</div>
    </div>

    <div class="card" style="margin-bottom:16px;">
      <div class="row" style="justify-content:space-between; margin-bottom:10px; flex-wrap:wrap;">
        <h2 style="margin:0;">Domain Dataset Scout</h2>
        <div class="row" style="flex-wrap:wrap;">
          <div id="agency-domain-buttons" class="chips" style="margin-top:0;"></div>
          <button class="btn-ghost" data-action="load-datasets">Refresh</button>
        </div>
      </div>
      <div id="agency-datasets-view" class="muted">Loading domain dataset profiles...</div>
    </div>

    <div class="grid grid-2">
      <div class="card">
        <h2>Tokenizer Lab Compression Benchmark</h2>
        <label class="ctrl">Rust Sample
          <textarea id="tok-rust" rows="3">fn sum_u32(xs: &amp;[u32]) -&gt; u32 {
    xs.iter().copied().fold(0u32, |acc, x| acc.wrapping_add(x))
}</textarea>
        </label>
        <label class="ctrl">Math Sample
          <textarea id="tok-math" rows="2">Let f(x) = x^2 + 3x - 10. Solve f(x) = 0 =&gt; (x + 5)(x - 2) = 0, so x in {-5, 2}.</textarea>
        </label>
        <label class="ctrl">Blender bpy Sample
          <textarea id="tok-bpy" rows="2">import bpy
bpy.ops.mesh.primitive_cube_add(size=2.0, location=(1.0, 2.0, 0.5))</textarea>
        </label>
        <button class="btn" data-action="tokenizer-bench">Run Tokenizer Benchmark</button>
        <div id="tok-bench-result" style="margin-top:12px;"></div>
      </div>

      <div class="card">
        <h2>Isolated Headless Blender (bpy) Sandbox</h2>
        <label class="ctrl">bpy Scene Script
          <textarea id="bpy-script" rows="6">import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add(size=2.0, location=(1.0, 2.0, 0.5))
bpy.ops.object.camera_add(location=(6.0, -6.0, 4.0))
bpy.ops.object.light_add(type="POINT", location=(3.0, 3.0, 5.0))</textarea>
        </label>
        <label class="ctrl">Target Objects (comma-separated)
          <input type="text" id="bpy-targets" value="Cube, Camera, LIGHT" />
        </label>
        <div class="row" style="justify-content:space-between; margin-bottom:12px; flex-wrap:wrap;">
          <label style="font-size:12px; color:var(--muted); display:flex; align-items:center; gap:6px; cursor:pointer;">
            <input type="checkbox" id="bpy-dry-run" checked />
            Dry-run AST simulator (bounded, isolated)
          </label>
          <button class="btn" data-action="eval-blender">Evaluate bpy Script</button>
        </div>
        <div id="bpy-eval-result"></div>
      </div>
    </div>
  </section>
</main>

<script>
let SYS = { total_ram_gb: 32, recommended_wired_ceiling_gb: 22.4 };

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
}

const FNORDS_TOKEN = __FNORDS_TOKEN_JSON__;

async function apiPost(url, payload) {
  return fetch(url, {
    method: "POST",
    headers: {"Content-Type": "application/json", "X-Fnords-Token": FNORDS_TOKEN},
    body: JSON.stringify(payload),
  });
}

document.querySelectorAll("nav.tabs button").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("nav.tabs button").forEach(b => b.classList.remove("active"));
    document.querySelectorAll("section.panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
  });
});

async function loadSystem() {
  const res = await fetch("/api/system");
  SYS = await res.json();
  document.getElementById("hdr-status").textContent =
    `${SYS.os} ${SYS.arch} · ${SYS.total_ram_gb ?? "?"} GB`;
  document.getElementById("sys-cards").innerHTML = `
    <div class="card"><h3>Host OS / Arch</h3><div class="stat-value">${esc(SYS.os)}</div><div class="stat-sub mono">${esc(SYS.arch)} · ${esc(SYS.os_release)}</div></div>
    <div class="card"><h3>Total Memory</h3><div class="stat-value">${SYS.total_ram_gb ?? "—"} GB</div><div class="stat-sub">${SYS.unified_memory ? "Apple Silicon Unified" : "System RAM"}</div></div>
    <div class="card"><h3>Wired Ceiling</h3><div class="stat-value">${SYS.recommended_wired_ceiling_gb ?? "—"} GB</div><div class="stat-sub">Recommended MLX budget</div></div>
    <div class="card"><h3>CPU Cores</h3><div class="stat-value">${SYS.cpu_count}</div><div class="stat-sub mono">Python ${esc(SYS.python_version)}</div></div>
  `;
  updateSim();
}

function updateSim() {
  const paramsB = parseFloat(document.getElementById("sim-params").value);
  const bits = parseFloat(document.getElementById("sim-bits").value);
  const ctx = parseInt(document.getElementById("sim-ctx").value, 10);
  const ovPct = parseFloat(document.getElementById("sim-ov").value);

  document.getElementById("sim-params-v").textContent = paramsB.toFixed(1) + " B";
  document.getElementById("sim-bits-v").textContent = bits.toFixed(1) + " bpw";
  document.getElementById("sim-ctx-v").textContent = String(ctx);
  document.getElementById("sim-ov-v").textContent = ovPct.toFixed(0) + "%";

  const weightsGb = (paramsB * 1e9 * (bits / 8)) / (1024 ** 3);
  const kvGb = (ctx / 8192) * (0.12 * Math.sqrt(paramsB));
  const ovGb = (weightsGb + kvGb) * (ovPct / 100);
  const totalGb = weightsGb + kvGb + ovGb;
  const ceilGb = SYS.recommended_wired_ceiling_gb || SYS.total_ram_gb || 32;
  const denom = Math.max(SYS.total_ram_gb || 32, totalGb);

  document.getElementById("bar-w").style.width = ((weightsGb / denom) * 100).toFixed(1) + "%";
  document.getElementById("bar-kv").style.width = ((kvGb / denom) * 100).toFixed(1) + "%";
  document.getElementById("bar-ov").style.width = ((ovGb / denom) * 100).toFixed(1) + "%";

  document.getElementById("sim-w-gb").textContent = weightsGb.toFixed(2) + " GB";
  document.getElementById("sim-kv-gb").textContent = kvGb.toFixed(2) + " GB";
  document.getElementById("sim-ov-gb").textContent = ovGb.toFixed(2) + " GB";
  document.getElementById("sim-tot-gb").textContent = totalGb.toFixed(2) + " GB";
  document.getElementById("sim-ceil-gb").textContent = ceilGb.toFixed(2) + " GB";

  let badge = '<span class="badge ok">FITS COMFORTABLY</span>';
  if (totalGb > (SYS.total_ram_gb || 32)) {
    badge = '<span class="badge err">EXCEEDS TOTAL RAM</span>';
  } else if (totalGb > ceilGb) {
    badge = '<span class="badge warn">ABOVE WIRED CEILING (SWAP RISK)</span>';
  }
  document.getElementById("sim-verdict").innerHTML = badge;
}

["sim-params", "sim-bits", "sim-ctx", "sim-ov"].forEach(id => {
  document.getElementById(id).addEventListener("input", updateSim);
});

async function loadRecipes() {
  const el = document.getElementById("recipes-list");
  const res = await fetch("/api/recipes");
  const data = await res.json();
  if (!data.recipes.length) {
    el.innerHTML = `<div class="muted">No *.yaml recipes found in <span class="mono">${esc(data.recipes_dir)}</span>.</div>`;
    return;
  }
  el.innerHTML = data.recipes.map(r => `
    <div class="list-item" data-recipe-file="${esc(r.file)}">
      <div class="title"><span>${esc(r.name)}</span><span class="badge">${r.stage_count} stages</span></div>
      <div class="sub">${esc(r.base || r.file)}</div>
      <div class="chips">${r.stage_types.map(t => `<span class="badge">${esc(t)}</span>`).join("")}</div>
    </div>
  `).join("");
  el.querySelectorAll(".list-item[data-recipe-file]").forEach(node => {
    node.addEventListener("click", () => selectRecipe(node.dataset.recipeFile, node));
  });
}

async function selectRecipe(file, node) {
  document.querySelectorAll("#recipes-list .list-item").forEach(n => n.classList.remove("selected"));
  if (node) node.classList.add("selected");
  const out = document.getElementById("plan-detail");
  out.innerHTML = "Planning...";
  const res = await fetch("/api/plan?recipe=" + encodeURIComponent(file));
  const data = await res.json();
  if (!res.ok) {
    out.innerHTML = `<div class="badge err">${esc(data.error || "Failed to plan")}</div>`;
    return;
  }
  out.innerHTML = `
    <div style="margin-bottom:14px;">
      <div style="font-size:18px;font-weight:700;">${esc(data.name)}</div>
      <div class="muted mono" style="font-size:12px;">base: ${esc(data.base)} &middot; seed: ${esc(data.seed)} &middot; digest: ${esc(data.recipe_digest.slice(0,16))}</div>
    </div>
    ${data.stages.map((s, idx) => `
      <div class="stage-node">
        <div class="stage-head">
          <div><strong>${idx + 1}. ${esc(s.id)}</strong> <span class="badge">${esc(s.stage)}</span></div>
          <span class="mono muted" style="font-size:11px;">digest ${esc(s.digest.slice(0, 12))}</span>
        </div>
        <div class="stage-meta">
          <span>model=${esc(s.model)}</span>
          ${s.teacher ? `<span>teacher=${esc(s.teacher)}</span>` : ""}
          ${s.adapter ? `<span>adapter=${esc(s.adapter)}</span>` : ""}
          ${s.baseline ? `<span>baseline=${esc(s.baseline)}</span>` : ""}
          ${s.bit_plan ? `<span>bit_plan=${esc(s.bit_plan)}</span>` : ""}
        </div>
        <details style="margin-top:6px;"><summary class="muted" style="cursor:pointer;font-size:12px;">Stage config</summary>
          <pre class="json">${esc(JSON.stringify(s.config, null, 2))}</pre>
        </details>
      </div>
    `).join("")}
  `;
}

async function loadRuns() {
  const el = document.getElementById("runs-list");
  const res = await fetch("/api/runs");
  const data = await res.json();
  if (!data.runs.length) {
    el.innerHTML = `<div class="muted">No runs with state.json found in <span class="mono">${esc(data.runs_dir)}</span>.</div>`;
    return;
  }
  el.innerHTML = data.runs.map(r => `
    <div class="list-item" data-run-id="${esc(r.id)}">
      <div class="title"><span>${esc(r.id)}</span><span class="badge ${esc(r.status)}">${esc(r.status)}</span></div>
      <div class="sub">${r.done_count}/${r.stage_count} done · peak ${r.peak_memory_gb ?? "—"} GB · ${r.total_seconds ?? 0}s</div>
    </div>
  `).join("");
  el.querySelectorAll(".list-item[data-run-id]").forEach(node => {
    node.addEventListener("click", () => selectRun(node.dataset.runId, node));
  });
}

function fmtNum(v, d) { return (v === null || v === undefined) ? "—" : Number(v).toFixed(d); }

async function selectRun(id, node) {
  document.querySelectorAll("#runs-list .list-item").forEach(n => n.classList.remove("selected"));
  if (node) node.classList.add("selected");
  const out = document.getElementById("run-detail");
  out.innerHTML = "Loading run...";
  const res = await fetch("/api/runs/" + encodeURIComponent(id));
  const data = await res.json();
  if (!res.ok) {
    out.innerHTML = `<div class="badge err">${esc(data.error || "Failed to load run")}</div>`;
    return;
  }
  out.innerHTML = `
    <div class="row" style="justify-content:space-between;margin-bottom:14px;">
      <div>
        <div style="font-size:18px;font-weight:700;">${esc(data.recipe)}</div>
        <div class="muted mono" style="font-size:12px;">run=${esc(data.id)} &middot; ${data.done_count}/${data.stage_count} stages &middot; peak ${data.peak_memory_gb ?? "—"} GB</div>
      </div>
      <span class="badge ${esc(data.status)}">${esc(data.status)}</span>
    </div>
    <table>
      <thead>
        <tr><th>Stage</th><th>Status</th><th>bpw</th><th>ppl_ratio</th><th>KL</th><th>top-1</th><th>peak GB</th><th>sec</th></tr>
      </thead>
      <tbody>
        ${data.stages.map(s => `
          <tr>
            <td class="mono">${esc(s.id)}<div class="muted" style="font-size:11px;">${esc(s.stage)}</div></td>
            <td><span class="badge ${esc(s.status)}">${esc(s.status)}</span></td>
            <td class="mono">${fmtNum(s.metrics.bits_per_weight, 2)}</td>
            <td class="mono">${fmtNum(s.metrics.ppl_ratio, 3)}</td>
            <td class="mono">${fmtNum(s.metrics.kl, 4)}</td>
            <td class="mono">${fmtNum(s.metrics.top1_agreement, 3)}</td>
            <td class="mono">${fmtNum(s.peak_memory_gb, 2)}</td>
            <td class="mono">${fmtNum(s.seconds, 1)}</td>
          </tr>
        `).join("")}
      </tbody>
    </table>
  `;
}

async function verifyCraft() {
  const path = document.getElementById("craft-path").value.trim();
  const out = document.getElementById("craft-result");
  out.innerHTML = '<div class="card muted">Verifying craft bundle...</div>';
  const res = await apiPost("/api/verify-craft", {path});
  const d = await res.json();
  if (!d.ok) {
    out.innerHTML = `
      <div class="card">
        <span class="badge err">VERIFICATION FAILED</span>
        <p class="mono" style="color:var(--red);margin-top:12px;">${esc(d.error)}</p>
      </div>`;
    return;
  }
  out.innerHTML = `
    <div class="card">
      <div class="row" style="justify-content:space-between;margin-bottom:14px;">
        <div>
          <div style="font-size:18px;font-weight:700;">${esc(d.name)} <span class="muted mono">v${esc(d.version)}</span></div>
          <div class="muted mono" style="font-size:12px;">kind=${esc(d.kind)} &middot; license=${esc(d.license)} &middot; signed=${d.signed ? "yes" : "no"}</div>
        </div>
        <span class="badge ok">VERIFIED</span>
      </div>
      <table style="margin-bottom:16px;">
        <tbody>
          <tr><td>BLAKE3 Craft Hash</td><td class="mono">${esc(d.hash)}</td></tr>
          <tr><td>Base Model Pin</td><td class="mono">${esc(d.base_model_id || "—")} (${esc(d.base_hash)})</td></tr>
        </tbody>
      </table>
      <h3>Files (${d.files.length})</h3>
      <table style="margin-bottom:16px;">
        <thead><tr><th>Path</th><th>Size</th><th>Hash</th></tr></thead>
        <tbody>
          ${d.files.map(f => `<tr><td class="mono">${esc(f.path)}</td><td class="mono">${f.size} B</td><td class="mono">${esc(f.hash)}</td></tr>`).join("")}
        </tbody>
      </table>
      <h3>Receipts (${d.receipts.length})</h3>
      ${d.receipts.length ? `<table><thead><tr><th>File</th><th>Suite</th><th>Verdict</th></tr></thead><tbody>${d.receipts.map(r => `<tr><td class="mono">${esc(r.file)}</td><td class="mono">${esc(r.suite || "—")}</td><td class="mono">${esc(r.verdict || "—")}</td></tr>`).join("")}</tbody></table>` : '<div class="muted">No receipts found in receipts/.</div>'}
    </div>
  `;
}

let AGENCY_DATASETS_CACHE = null;
let ACTIVE_AGENCY_DOMAIN = "blender_3d";

function fmtParams(n) {
  if (n >= 1e9) return (n / 1e9).toFixed(2) + " B";
  if (n >= 1e6) return (n / 1e6).toFixed(1) + " M";
  if (n >= 1e3) return (n / 1e3).toFixed(1) + " K";
  return String(n);
}

async function loadAgencyPresets() {
  const metaEl = document.getElementById("agency-presets-meta");
  const tblEl = document.getElementById("agency-presets-table");
  try {
    const res = await fetch("/api/agency/presets");
    const d = await res.json();
    const ceilStr = d.recommended_wired_ceiling_gb != null ? d.recommended_wired_ceiling_gb + " GB" : "unknown";
    metaEl.textContent = `Wired ceiling: ${ceilStr} · Optimizer: ${d.optimizer_summary.strategy} (mean ${d.optimizer_summary.savings_pct}% state savings)`;
    tblEl.innerHTML = `
      <table>
        <thead>
          <tr>
            <th>Preset</th>
            <th>Topology</th>
            <th>Total Params</th>
            <th>Active Params</th>
            <th>FP16 MiB</th>
            <th>4-bit MiB</th>
            <th>Ceiling Fit</th>
            <th>Muon+AdamW State Savings</th>
          </tr>
        </thead>
        <tbody>
          ${d.presets.map(p => {
            const fitBadge = p.fits_wired_ceiling_fp16 === null
              ? '<span class="badge">UNKNOWN</span>'
              : (p.fits_wired_ceiling_fp16
                ? '<span class="badge ok">FITS FP16</span>'
                : (p.fits_wired_ceiling_4bit
                  ? '<span class="badge warn">FITS 4-BIT</span>'
                  : '<span class="badge err">OVER CEILING</span>'));
            const topo = p.is_moe
              ? `<span class="badge">MoE ${p.config.num_experts}e/top${p.config.num_experts_per_tok}</span>`
              : '<span class="badge ok">Dense</span>';
            const opt = p.optimizer_savings;
            return `
              <tr>
                <td class="mono"><strong>${esc(p.name)}</strong></td>
                <td>${topo}</td>
                <td class="mono">${fmtParams(p.total_params)}</td>
                <td class="mono">${fmtParams(p.active_params)}</td>
                <td class="mono">${fmtNum(p.fp16_mb, 1)}</td>
                <td class="mono">${fmtNum(p.int4_mb, 1)}</td>
                <td>${fitBadge}</td>
                <td class="mono">${fmtNum(opt.hybrid_state_mb, 1)} vs ${fmtNum(opt.pure_adamw_state_mb, 1)} MiB (<span style="color:var(--green);">-${fmtNum(opt.savings_pct, 1)}%</span>)</td>
              </tr>
            `;
          }).join("")}
        </tbody>
      </table>
    `;
  } catch (err) {
    tblEl.innerHTML = `<div class="badge err">Failed to load presets: ${esc(err)}</div>`;
  }
}

function renderAgencyDomain(domain) {
  ACTIVE_AGENCY_DOMAIN = domain;
  if (!AGENCY_DATASETS_CACHE) return;
  const btns = document.getElementById("agency-domain-buttons");
  btns.innerHTML = AGENCY_DATASETS_CACHE.domains.map(dom => `
    <button class="${dom === domain ? "btn" : "btn-ghost"}" style="padding:6px 10px;font-size:12px;" data-domain="${esc(dom)}">${esc(dom)}</button>
  `).join("");
  btns.querySelectorAll("button[data-domain]").forEach(btn => {
    btn.addEventListener("click", () => renderAgencyDomain(btn.dataset.domain));
  });

  const prof = (AGENCY_DATASETS_CACHE.profiles || {})[domain] || {};
  const cands = (AGENCY_DATASETS_CACHE.datasets_by_domain || {})[domain] || [];
  const view = document.getElementById("agency-datasets-view");
  view.innerHTML = `
    <div style="margin-bottom:10px;">
      <div style="font-size:13px; color:var(--text); margin-bottom:4px;">${esc(prof.description || "")}</div>
      <div class="chips">
        ${(prof.modalities || []).map(m => `<span class="badge">${esc(m)}</span>`).join("")}
        ${(prof.preferred_licenses || []).map(l => `<span class="badge ok">${esc(l)}</span>`).join("")}
      </div>
    </div>
    <table>
      <thead><tr><th>Source</th><th>Dataset ID</th><th>Modality</th><th>License</th><th>Downloads</th><th>Score</th></tr></thead>
      <tbody>
        ${cands.map(c => `
          <tr>
            <td class="mono">${esc(c.source)}</td>
            <td class="mono">${/^https?:\/\//i.test(String(c.url || "")) ? `<a href="${esc(c.url)}" target="_blank" rel="noopener noreferrer" style="color:var(--cyan);text-decoration:none;">${esc(c.dataset_id)}</a>` : esc(c.dataset_id)}</td>
            <td class="mono">${esc(c.modality)}</td>
            <td class="mono">${esc(c.license)}</td>
            <td class="mono">${Number(c.downloads || 0).toLocaleString()}</td>
            <td class="mono"><strong>${fmtNum(c.score, 3)}</strong></td>
          </tr>
        `).join("")}
      </tbody>
    </table>
  `;
}

async function loadAgencyDatasets(selectedDomain) {
  const view = document.getElementById("agency-datasets-view");
  try {
    const res = await fetch("/api/agency/datasets");
    AGENCY_DATASETS_CACHE = await res.json();
    const target = (selectedDomain && AGENCY_DATASETS_CACHE.domains.includes(selectedDomain))
      ? selectedDomain
      : (AGENCY_DATASETS_CACHE.domains[0] || "blender_3d");
    renderAgencyDomain(target);
  } catch (err) {
    view.innerHTML = `<div class="badge err">Failed to load domain datasets: ${esc(err)}</div>`;
  }
}

async function runTokenizerBench() {
  const out = document.getElementById("tok-bench-result");
  out.innerHTML = '<div class="muted">Training BPE &amp; benchmarking compression...</div>';
  const samples = {
    rust: document.getElementById("tok-rust").value,
    math: document.getElementById("tok-math").value,
    blender_bpy: document.getElementById("tok-bpy").value,
  };
  const res = await apiPost("/api/agency/tokenizer/bench", {samples});
  const d = await res.json();
  if (!res.ok) {
    out.innerHTML = `<div class="badge err">${esc(d.error || "Benchmark failed")}</div>`;
    return;
  }
  const rows = Object.entries(d.chars_per_token || {}).map(([k, v]) => `
    <tr><td class="mono">${esc(k)}</td><td class="mono"><strong>${fmtNum(v, 3)} chars/tok</strong></td></tr>
  `).join("");
  out.innerHTML = `
    <div style="margin-bottom:8px;">
      <span class="badge ok">backend: ${esc(d.backend)}</span>
      <span class="badge">vocab: ${d.vocab_size}</span>
      <span class="badge">${(d.control_tokens || []).length} control tokens</span>
    </div>
    <table><thead><tr><th>Sample</th><th>Compression</th></tr></thead><tbody>${rows}</tbody></table>
  `;
}

async function evalBlenderScript() {
  const out = document.getElementById("bpy-eval-result");
  out.innerHTML = '<div class="muted">Evaluating bpy script...</div>';
  const script = document.getElementById("bpy-script").value;
  const targetObjects = document.getElementById("bpy-targets").value
    .split(",").map(s => s.trim()).filter(Boolean);
  const forceDryRun = document.getElementById("bpy-dry-run").checked;

  const res = await apiPost("/api/agency/blender/eval", {
    script,
    target_objects: targetObjects,
    force_dry_run: forceDryRun,
  });
  const d = await res.json();
  if (!res.ok) {
    out.innerHTML = `<div class="badge err">${esc(d.error || "Evaluation failed")}</div>`;
    return;
  }
  const objs = (d.scene_graph && d.scene_graph.objects) ? d.scene_graph.objects : [];
  out.innerHTML = `
    <div class="chips" style="margin-bottom:8px;">
      <span class="badge ${d.execution_ok ? "ok" : "err"}">${d.execution_ok ? "EXECUTION OK" : "BLOCKED / ERROR"}</span>
      <span class="badge">${esc(d.mode)}</span>
      <span class="badge">blender_bin: ${d.blender_binary_found ? "found" : "none"}</span>
      <span class="badge">reward: ${fmtNum(d.total_reward, 3)}</span>
      <span class="badge">sg: ${fmtNum(d.scene_graph_reward, 3)}</span>
      <span class="badge">${fmtNum(d.duration_ms, 1)} ms</span>
    </div>
    ${d.stderr ? `<pre class="json" style="color:var(--red);">${esc(d.stderr)}</pre>` : ""}
    ${objs.length ? `
      <table>
        <thead><tr><th>Object</th><th>Type</th><th>Location</th><th>Material</th></tr></thead>
        <tbody>
          ${objs.map(o => `
            <tr>
              <td class="mono">${esc(o.name)}</td>
              <td class="mono">${esc(o.obj_type)}</td>
              <td class="mono">[${(o.location || []).map(x => Number(x).toFixed(2)).join(", ")}]</td>
              <td class="mono">${esc(o.material || "—")}</td>
            </tr>
          `).join("")}
        </tbody>
      </table>
    ` : '<div class="muted">No scene objects produced.</div>'}
  `;
}

const ACTIONS = {
  "load-recipes": () => loadRecipes(),
  "load-runs": () => loadRuns(),
  "verify-craft": () => verifyCraft(),
  "load-presets": () => loadAgencyPresets(),
  "load-datasets": () => loadAgencyDatasets(ACTIVE_AGENCY_DOMAIN),
  "tokenizer-bench": () => runTokenizerBench(),
  "eval-blender": () => evalBlenderScript(),
};
document.querySelectorAll("[data-action]").forEach(btn => {
  const fn = ACTIONS[btn.dataset.action];
  if (fn) btn.addEventListener("click", fn);
});

loadSystem();
loadRecipes();
loadRuns();
loadAgencyPresets();
loadAgencyDatasets("blender_3d");
</script>
</body>
</html>
"""


class RefineryServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        recipes_dir: Path,
        runs_dir: Path,
        crafts_dir: Path | None = None,
        auth_token: str | None = None,
        allow_live_blender: bool = False,
    ) -> None:
        self.recipes_dir = recipes_dir
        self.runs_dir = runs_dir
        self.crafts_dir = (crafts_dir if crafts_dir is not None else Path.cwd()).resolve()
        self.auth_token = auth_token or secrets.token_urlsafe(32)
        self.allow_live_blender = bool(allow_live_blender)
        super().__init__(server_address, _RefineryHandler)


class _RefineryHandler(BaseHTTPRequestHandler):
    server: RefineryServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep test output and CLI quiet unless overridden.
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, status: int, html: str) -> None:
        body = html.encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(body)

    def _loopback_hosts(self) -> set[str]:
        host = str(self.server.server_address[0] or "127.0.0.1")
        return {h.lower() for h in ("127.0.0.1", "localhost", "::1", host)}

    def _request_authorized(self) -> bool:
        token = self.headers.get("X-Fnords-Token", "")
        if not token:
            auth = self.headers.get("Authorization", "")
            if auth.lower().startswith("bearer "):
                token = auth[7:].strip()
        if not token or not hmac.compare_digest(token, self.server.auth_token):
            self._send_json(HTTPStatus.UNAUTHORIZED, {"ok": False, "error": "missing or invalid auth token"})
            return False

        host_header = self.headers.get("Host", "")
        host_name = host_header.split(":", 1)[0].strip("[]").lower() if host_header else ""
        if host_name and host_name not in self._loopback_hosts():
            self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "host is not loopback"})
            return False

        origin = self.headers.get("Origin")
        if origin is not None:
            parsed_origin = urlparse(origin)
            origin_host = (parsed_origin.hostname or "").lower()
            if parsed_origin.scheme != "http" or origin_host not in self._loopback_hosts():
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "cross-origin request rejected"})
                return False
            if host_header and parsed_origin.netloc.lower() != host_header.lower():
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "origin does not match host"})
                return False
        return True

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            html = INDEX_HTML.replace(
                "__FNORDS_TOKEN_JSON__", json.dumps(self.server.auth_token)
            )
            self._send_html(HTTPStatus.OK, html)
            return

        if path == "/api/system":
            self._send_json(HTTPStatus.OK, get_system_info())
            return

        if path == "/api/recipes":
            self._send_json(HTTPStatus.OK, list_recipes(self.server.recipes_dir))
            return

        if path == "/api/plan":
            qs = parse_qs(parsed.query)
            recipe_name = (qs.get("recipe") or [""])[0]
            if not recipe_name:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "missing query parameter 'recipe'"})
                return
            status, payload = plan_recipe(self.server.recipes_dir, recipe_name)
            self._send_json(status, payload)
            return

        if path == "/api/runs":
            self._send_json(HTTPStatus.OK, list_runs(self.server.runs_dir))
            return

        if path.startswith("/api/runs/"):
            run_name = unquote(path[len("/api/runs/") :])
            status, payload = get_run(self.server.runs_dir, run_name)
            self._send_json(status, payload)
            return

        if path == "/api/agency/presets":
            self._send_json(HTTPStatus.OK, get_agency_presets())
            return

        if path == "/api/agency/datasets":
            qs = parse_qs(parsed.query)
            domain = (qs.get("domain") or [None])[0]
            status, payload = get_agency_datasets(domain)
            self._send_json(status, payload)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"not found: {path}"})

    def _read_json_body(self, *, max_bytes: int = 262144) -> Optional[dict[str, Any]]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid Content-Length"})
            return None
        if length < 0 or length > max_bytes:
            self._send_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {"ok": False, "error": "request body too large"},
            )
            return None

        raw_body = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"invalid JSON: {exc}"})
            return None

        if not isinstance(body, dict):
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "JSON body must be an object"})
            return None
        return body

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if not self._request_authorized():
            return

        if path == "/api/verify-craft":
            body = self._read_json_body(max_bytes=65536)
            if body is None:
                return
            if not body.get("path"):
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "missing 'path' field"})
                return
            self._send_json(
                HTTPStatus.OK,
                verify_craft(str(body["path"]), root=self.server.crafts_dir),
            )
            return

        if path == "/api/agency/tokenizer/bench":
            body = self._read_json_body()
            if body is None:
                return
            status, payload = run_tokenizer_bench(body)
            self._send_json(status, payload)
            return

        if path == "/api/agency/blender/eval":
            body = self._read_json_body()
            if body is None:
                return
            status, payload = eval_blender_script(
                body, allow_live_blender=self.server.allow_live_blender
            )
            self._send_json(status, payload)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"not found: {path}"})


def make_server(
    host: str = "127.0.0.1",
    port: int = 7890,
    *,
    recipes_dir: Optional[str | Path] = None,
    runs_dir: Optional[str | Path] = None,
    crafts_dir: Optional[str | Path] = None,
    auth_token: str | None = None,
    allow_live_blender: bool = False,
) -> RefineryServer:
    r_dir = Path(recipes_dir) if recipes_dir is not None else _default_recipes_dir()
    u_dir = Path(runs_dir) if runs_dir is not None else _default_runs_dir()
    c_dir = Path(crafts_dir) if crafts_dir is not None else Path.cwd()
    return RefineryServer(
        (host, port),
        recipes_dir=r_dir,
        runs_dir=u_dir,
        crafts_dir=c_dir,
        auth_token=auth_token,
        allow_live_blender=allow_live_blender,
    )


def serve(
    host: str = "127.0.0.1",
    port: int = 7890,
    *,
    recipes_dir: Optional[str | Path] = None,
    runs_dir: Optional[str | Path] = None,
    crafts_dir: Optional[str | Path] = None,
    auth_token: str | None = None,
    allow_live_blender: bool = False,
) -> int:
    httpd = make_server(
        host,
        port,
        recipes_dir=recipes_dir,
        runs_dir=runs_dir,
        crafts_dir=crafts_dir,
        auth_token=auth_token,
        allow_live_blender=allow_live_blender,
    )
    actual_host, actual_port = httpd.server_address[:2]
    print(f"Fnord's Model Refinery Studio listening on http://{actual_host}:{actual_port}")
    print(f"  recipes: {httpd.recipes_dir}")
    print(f"  runs:    {httpd.runs_dir}")
    print(f"  crafts:  {httpd.crafts_dir}")
    print(f"  auth token: {httpd.auth_token}")
    print("  send Authorization: Bearer <token> or X-Fnords-Token: <token> on POST")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down refinery studio.")
    finally:
        httpd.server_close()
    return 0
