"""Emit a `<name>.craft/` bundle (soma.craft/0.2, see CONTRACT.md at the repo root).

A craft is the unfused adapter pinned to the exact quantized base it was trained on. The quantized
base itself is not a craft: this stage reports its tree hash in `base.json` so it can be published
and referenced. When the covering gate ran the eval suite against a baseline gate that also ran it,
a self-attested receipt naming both reports' hashes goes into the craft's `receipts/`.

No MLX needed, only `soma-contract` and `tomli-w`.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from .. import __version__


def _gate_check(ctx, plan, adapter_path) -> tuple[list[dict], str | None]:
    """Every gate must have passed, and one of them must have measured exactly what we ship.
    Returns the gates' summaries and the id of the covering gate."""
    gates = []
    covered = None
    for p in ctx.plans:
        if p.stage.stage != "validate_gate":
            continue
        entry = ctx.state["stages"].get(p.id, {})
        res = entry.get("result", {})
        gates.append({"id": p.id, "model": p.model, "passed": res.get("passed", False), **res.get("metrics", {})})
        if res.get("passed") and p.model == plan.model and res.get("adapter") == adapter_path:
            covered = p.id
    if plan.stage.allow_failed_gates:
        return gates, covered
    failed = [g["id"] for g in gates if not g["passed"]]
    if failed:
        raise ValueError(f"package: gates did not pass: {failed}")
    if not covered:
        raise ValueError(
            "package: no validate_gate ran on the final model + adapter; "
            "add a validate_gate as the last stage before package"
        )
    return gates, covered


def craft_targets(keys: list[str]) -> list[str]:
    """The adapter's modules, checked against contract v0.2 rule `lora-targets`: a craft may adapt
    only the seven projections, so every runtime can serve it (Zebra refuses anything else)."""
    from ..recipe import CRAFT_LORA_TARGETS, non_projection

    bad = non_projection(keys)
    if bad:
        more = f" and {len(bad) - 4} more" if len(bad) > 4 else ""
        raise ValueError(
            f"package: the adapter targets {bad[:4]}{more}; a soma.craft/0.2 may only adapt "
            f"{', '.join(CRAFT_LORA_TARGETS)} (CONTRACT.md v0.2 F). Keep recover_lora on the transformer "
            'blocks, e.g. `match: ["*_proj"]`, and run it again'
        )
    return list(keys)


def _self_receipt(ctx, gate_id: str, doc: dict, craft_hash: str) -> dict | None:
    """A self-attested receipt from the covering gate's suite report and its baseline gate's report."""
    import soma_contract as sc

    gp = next((p for p in ctx.plans if p.id == gate_id), None)
    if gp is None or gp.stage.suite is None or not gp.baseline:
        return None

    def read(gid):
        f = ctx.workdir / "stages" / gid / "eval_report.json"
        return json.loads(f.read_text()) if f.exists() else None

    cand, base_rep = read(gate_id), read(gp.baseline)
    if cand is None or base_rep is None:
        return None
    # A receipt carries the reports' own metrics; if they are all 0 it attests nothing.
    if not any(v > 0 for r in (cand, base_rep) for v in r["metrics"].values() if isinstance(v, (int, float))):
        ctx.log(f"[info] package: no receipt: {gate_id} and its baseline scored 0 on every report metric")
        return None
    suite = gp.stage.suite
    return sc.build_receipt(
        subject={"kind": "craft", "name": doc["name"], "version": doc["version"], "hash": craft_hash},
        base=doc["base"],
        baseline_report=base_rep,
        candidate_report=cand,
        primary_metric=suite.primary_metric,
        min_delta=suite.min_delta,
        max_regression=suite.max_regression,
        verifier_id=f"mlx-recover {__version__}",
        level="self",
        issued_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        reproduce={"command": f"mlx-recover run recipe.json  # from this craft; recipe_hash {doc['provenance']['recipe_hash']}"},
    )


def run(ctx, plan) -> dict:
    import soma_contract as sc
    import tomli_w

    cfg, recipe = plan.stage, ctx.recipe
    model_dir = Path(ctx.model_path(plan.model))
    if plan.model == "base" or not model_dir.is_dir():
        raise ValueError("package: needs a model produced by this recipe (quantize_mixed or later)")
    adapter_path = ctx.result(plan.adapter).get("adapter") if plan.adapter else None
    gates, covering = _gate_check(ctx, plan, adapter_path)

    config = json.loads((model_dir / "config.json").read_text())
    stages = ctx.state["stages"]
    bpw = next(
        (stages[p.id]["result"]["bits_per_weight"] for p in reversed(ctx.plans)
         if p.stage.stage == "quantize_mixed" and p.id in stages),
        None,
    )
    base = {
        "model_id": cfg.base_id or f"local/{recipe.name}-{plan.model}",
        "hash": sc.base_hash(model_dir),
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
    targets = craft_targets(lora["keys"])
    roles = {"adapters/adapters.safetensors": "weights", "adapters/adapter_config.json": "config"}
    files = [dict(f, role=roles.get(f["path"], "doc")) for f in sc.build_craft_files(out)]
    per_stage = {
        p.id: {k: v for k, v in stages[p.id]["result"].items() if isinstance(v, (int, float, bool))}
        for p in ctx.plans
        if p.id in stages and p.stage.stage not in ("validate_gate", "package")
    }
    doc = {
        "schema": "soma.craft/0.2",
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
            "target_modules": targets,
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
    craft_hash = sc.craft_hash(out)
    receipts = []
    if covering and (r := _self_receipt(ctx, covering, doc, craft_hash)):
        # receipts/ sits outside the craft hash (CONTRACT.md), so adding one does not change the craft.
        (out / "receipts").mkdir(exist_ok=True)
        f = out / "receipts" / f"{r['suite']['id']}.self.json"
        f.write_text(json.dumps(r, indent=2))
        receipts.append(str(f))
    return {"craft": str(out), "craft_hash": craft_hash, "base": base, "receipts": receipts}
