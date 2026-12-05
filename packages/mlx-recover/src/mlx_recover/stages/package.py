"""Emit a `<name>.craft/` bundle (soma.craft/0.1, see CONTRACT.md at the repo root).

A craft is the unfused adapter pinned to the exact quantized base it was trained on. The quantized
base itself is not a craft: this stage reports its tree hash in `base.json` so it can be published
and referenced. Receipts are composed by the Soma harness from eval reports, not written here.

No MLX needed, only `soma-contract` and `tomli-w`.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from .. import __version__


def _gate_check(ctx, plan, adapter_path) -> list[dict]:
    """Every gate must have passed, and one of them must have measured exactly what we ship."""
    gates = []
    covered = False
    for p in ctx.plans:
        if p.stage.stage != "validate_gate":
            continue
        entry = ctx.state["stages"].get(p.id, {})
        res = entry.get("result", {})
        gates.append({"id": p.id, "model": p.model, "passed": res.get("passed", False), **res.get("metrics", {})})
        if res.get("passed") and p.model == plan.model and res.get("adapter") == adapter_path:
            covered = True
    if plan.stage.allow_failed_gates:
        return gates
    failed = [g["id"] for g in gates if not g["passed"]]
    if failed:
        raise ValueError(f"package: gates did not pass: {failed}")
    if not covered:
        raise ValueError(
            "package: no validate_gate ran on the final model + adapter; "
            "add a validate_gate as the last stage before package"
        )
    return gates


def run(ctx, plan) -> dict:
    import soma_contract as sc
    import tomli_w

    cfg, recipe = plan.stage, ctx.recipe
    model_dir = Path(ctx.model_path(plan.model))
    if plan.model == "base" or not model_dir.is_dir():
        raise ValueError("package: needs a model produced by this recipe (quantize_mixed or later)")
    adapter_path = ctx.result(plan.adapter).get("adapter") if plan.adapter else None
    gates = _gate_check(ctx, plan, adapter_path)

    config = json.loads((model_dir / "config.json").read_text())
    stages = ctx.state["stages"]
    bpw = next(
        (stages[p.id]["result"]["bits_per_weight"] for p in reversed(ctx.plans)
         if p.stage.stage == "quantize_mixed" and p.id in stages),
        None,
    )
    base = {
        "model_id": cfg.base_id or f"local/{recipe.name}-{plan.model}",
        "hash": sc.tree_hash(model_dir),
        "quantization": f"mlx-mixed-{bpw:.2f}bpw" if bpw else "mlx",
    }
    base_report = {**base, "path": str(model_dir), "upstream": recipe.base, "has_craft": bool(adapter_path)}
    (ctx.workdir / "base.json").write_text(json.dumps(base_report, indent=1))
    if not adapter_path:
        ctx.log(f"[info] {plan.id}: no adapter survived recovery, so there is no craft; wrote base.json only")
        return {"craft": None, "base": base}

    out = Path(cfg.out) if cfg.out else ctx.workdir / f"{cfg.name}.craft"
    shutil.rmtree(out, ignore_errors=True)
    (out / "adapters").mkdir(parents=True)
    for f in ("adapters.safetensors", "adapter_config.json"):
        shutil.copy(Path(adapter_path) / f, out / "adapters" / f)
    recipe_doc = recipe.model_dump(mode="json")
    (out / "recipe.json").write_text(json.dumps(recipe_doc, indent=1))

    lora = json.loads((out / "adapters" / "adapter_config.json").read_text())["lora_parameters"]
    roles = {"adapters/adapters.safetensors": "weights", "adapters/adapter_config.json": "config"}
    files = [dict(f, role=roles.get(f["path"], "doc")) for f in sc.build_craft_files(out)]
    per_stage = {
        p.id: {k: v for k, v in stages[p.id]["result"].items() if isinstance(v, (int, float, bool))}
        for p in ctx.plans
        if p.id in stages and p.stage.stage not in ("validate_gate", "package")
    }
    doc = {
        "schema": "soma.craft/0.1",
        "name": cfg.name,
        "version": cfg.version,
        "kind": "lora",
        "description": cfg.description or f"Low-bit recovery adapter for {recipe.base} ({base['quantization']})",
        "license": cfg.license,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base": base,
        "adapter": {
            "format": "mlx-lora",
            "rank": lora["rank"],
            # mlx-lm multiplies the update by `scale`; alpha is the PEFT-style equivalent.
            "alpha": float(lora["scale"] * lora["rank"]),
            "target_modules": lora["keys"],
            "layers": "selective",
            "fused": False,
        },
        "files": files,
        "provenance": {
            "method": "fnords-distill-recovery",
            "recipe_hash": sc.hash_bytes(sc.canonical_json(recipe_doc)),
            "data": recipe.data.hf or "local calibration text (not included)",
            "tool": f"mlx-recover {__version__}",
        },
        "ext": {
            "fnords": {
                "upstream_base": recipe.base,
                "model_type": config.get("model_type", ""),
                "stages": per_stage,
                "gates": gates,
            }
        },
    }
    if cfg.author:
        doc["provenance"]["author"] = cfg.author
    if cfg.domains:
        doc["router"] = {"domains": cfg.domains}
    sc.validate(doc, "craft")
    (out / "craft.toml").write_text(tomli_w.dumps(doc))
    sc.verify_craft_dir(out, base_hash=base["hash"])
    return {"craft": str(out), "craft_hash": sc.craft_hash(out), "base": base}
