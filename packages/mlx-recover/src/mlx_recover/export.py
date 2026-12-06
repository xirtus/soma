"""`fnords export`: turn a finished run into two folders ready to publish.

    <out>/<model name>/            the quantized base: the model files plus README.md (a model card)
    <out>/<model name>-craft/      README.md and <craft name>.craft/, the adapter pinned to that base

A craft names its base by tree hash, and the tree hash covers every file of the base folder, the
model card included. So the card has to exist before the craft is pinned: export writes the card,
hashes the folder as it will be published, and rewrites the craft's `[base]` (id and hash) to match.
That gives the craft a new craft hash; receipts issued for the old one are not carried over.

No MLX needed, only `soma-contract` and `tomli-w`.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from . import runner
from .recipe import Recipe


def _link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)  # weights are large; a hard link costs nothing on the same disk
    except OSError:
        shutil.copy2(src, dst)


def _fmt(v, spec):
    return "" if v is None else format(v, spec)


def _gate_rows(plans, stages, craft_repo: str | None) -> list[str]:
    rows = ["| | bits/weight | MB | perplexity ratio | KL | top-1 agreement |", "|---|---|---|---|---|---|"]
    for p in plans:
        e = stages.get(p.id)
        if p.stage.stage != "validate_gate" or not e or "result" not in e:
            continue
        m = e["result"]["metrics"]
        if p.model == "base":
            name = "float model (reference)"
        else:
            quant = next((q for q in plans if q.id == p.model), None)
            name = {"quantize_mixed": "quantized only", "recover_dwq": "**this model** (quantized + DWQ)"}.get(
                quant.stage.stage if quant else "", p.model)
            if e["result"].get("adapter"):
                name = "this model + the craft" + (f" ([{craft_repo}](https://huggingface.co/{craft_repo}))" if craft_repo else "")
        ratio = 1.0 if p.model == "base" else m.get("ppl_ratio")
        mb = m.get("weights_mb") or None
        rows.append(f"| {name} | {_fmt(m.get('bits_per_weight'), '.2f')} | {_fmt(mb, '.0f')} | {_fmt(ratio, '.3f')} "
                    f"| {_fmt(m.get('kl'), '.3f')} | {_fmt(m.get('top1_agreement'), '.3f')} |")
    return rows


def _front_matter(license_: str, upstream: str, relation: str, extra_tags=()) -> str:
    tags = ["mlx", "fnords", "soma", *extra_tags]
    return "\n".join([
        "---", f"license: {license_.lower()}", f"base_model: {upstream}", f"base_model_relation: {relation}",
        "library_name: mlx", "pipeline_tag: text-generation", "tags:", *[f"- {t}" for t in tags], "---", "",
    ])


def export(recipe: Recipe, workdir: Path, out: Path, repo_id: str, craft_repo_id: str | None = None,
           source_url: str = "https://github.com/xirtus/soma") -> dict:
    import soma_contract as sc
    import tomli_w
    import tomllib

    plans = runner.plan(recipe)
    stages = runner._load_state(workdir)["stages"]
    pkg = next((p for p in plans if p.stage.stage == "package"), None)
    if pkg is None or stages.get(pkg.id, {}).get("status") != "done":
        raise ValueError("export: the recipe needs a finished `package` stage (run `fnords run` first)")
    result = stages[pkg.id]["result"]
    model_src = workdir / "stages" / pkg.model / "model"
    if not model_src.is_dir():
        raise ValueError(f"export: {model_src} is missing (was the run folder cleaned?)")
    craft_src = Path(result["craft"]) if result.get("craft") else None
    if craft_src is not None and not craft_src.is_dir():
        craft_src = workdir / craft_src.name  # the run folder may have moved since
    name = repo_id.split("/")[-1]
    craft_repo_id = craft_repo_id or f"{repo_id}-craft"
    has_craft = craft_src is not None and craft_src.is_dir()

    # 1. The base: model files, then the card, then its hash.
    model_out = out / name
    shutil.rmtree(model_out, ignore_errors=True)
    model_out.mkdir(parents=True)
    for f in sorted(model_src.iterdir()):
        if f.is_file() and not f.name.startswith(".") and f.name != "README.md":
            _link_or_copy(f, model_out / f.name)
    gate = "\n".join(_gate_rows(plans, stages, craft_repo_id if has_craft else None))
    data = recipe.data.hf or "local calibration text (not published)"
    recipe_file = f"packages/mlx-recover/recipes/{recipe.name}.yaml"
    card = _front_matter(pkg.stage.license, recipe.base, "quantized") + f"""# {name}

[{recipe.base}](https://huggingface.co/{recipe.base}) at 4 bits per weight for Apple's MLX, with the
quantization scales tuned against the float model's outputs (DWQ). Built with
[Fnords]({source_url}/tree/main/packages/mlx-recover), from open weights and public data only.

```sh
pip install mlx-lm
mlx_lm.generate --model {repo_id} --prompt "Explain what a mutex is in two sentences."
```

## Measured

Against the float model on held-out calibration text ({data}); 1.000 is no loss.

{gate}

Perplexity ratio measures closeness to the float model on text, not task quality.

## The craft

{"A small adapter trained against the same float outputs closes more of the gap. It is published apart from the weights, as a `.craft` pinned to exactly this model's files: [" + craft_repo_id + "](https://huggingface.co/" + craft_repo_id + "). The weights here stay unchanged whether you use it or not." if has_craft else "No adapter survived the recovery gate for this build."}

## Reproduce

```sh
git clone {source_url} && cd soma
pip install -e packages/soma-contract -e "packages/mlx-recover[mlx,hf,soma]"
cd packages/mlx-recover && fnords run recipes/{recipe.name}.yaml
```

The recipe is [`{recipe_file}`]({source_url}/blob/main/{recipe_file}) (digest `{runner._load_state(workdir).get("recipe_digest", "")}`).
Quantized weights differ in a few low bits between machines, so a rebuild matches these numbers,
not necessarily these bytes.

## Identity

Soma crafts name their base by the tree hash of this folder (every file except dotfiles, this card
included). Compute it with `soma-contract hash <folder>` after downloading; the craft's `craft.toml`
states the value it expects.

Licence: {pkg.stage.license}, the same as the upstream model.
"""
    (model_out / "README.md").write_text(card)
    base_hash = sc.tree_hash(model_out)
    report = {"model": str(model_out), "repo_id": repo_id, "base_hash": base_hash, "craft": None}

    # 2. The craft, re-pinned to the base as published.
    if has_craft:
        craft_out = out / f"{name}-craft"
        shutil.rmtree(craft_out, ignore_errors=True)
        inner = craft_out / craft_src.name
        shutil.copytree(craft_src, inner, ignore=shutil.ignore_patterns("receipts"))
        doc = tomllib.loads((inner / "craft.toml").read_text())
        dropped = sorted(p.name for p in (craft_src / "receipts").glob("*")) if (craft_src / "receipts").is_dir() else []
        doc["base"]["model_id"] = repo_id
        doc["base"]["hash"] = base_hash
        doc.pop("signature", None)
        sc.validate(doc, "craft")
        (inner / "craft.toml").write_text(tomli_w.dumps(doc))
        sc.verify_craft_dir(inner, base_hash=base_hash)
        craft_hash = sc.craft_hash(inner)
        with_craft = next((stages[p.id]["result"]["metrics"] for p in plans
                           if p.stage.stage == "validate_gate" and stages.get(p.id, {}).get("result", {}).get("adapter")), {})
        lora = doc["adapter"]
        (craft_out / "README.md").write_text(
            _front_matter(doc["license"], repo_id, "adapter", ("lora", "craft")) + f"""# {name}-craft

A recovery adapter for [{repo_id}](https://huggingface.co/{repo_id}): a rank-{lora["rank"]} LoRA trained
to match the float [{recipe.base}](https://huggingface.co/{recipe.base}) on the layers that were
quantized. It is not merged into the weights. With it, the 4-bit model's perplexity ratio to the float
model is {_fmt(with_craft.get("ppl_ratio"), ".3f")} (see the model's card for the full table).

The folder `{craft_src.name}/` is a Soma `.craft` ([format]({source_url}/blob/main/CONTRACT.md)):
`craft.toml` lists every file with its hash, the recipe and each gate's numbers, and names the one
base it was built for.

| | |
|---|---|
| Craft hash | `{craft_hash}` |
| Base | [{repo_id}](https://huggingface.co/{repo_id}), tree hash `{base_hash}` |

## Use

```sh
pip install mlx-lm huggingface_hub
hf download {craft_repo_id} --local-dir craft
mlx_lm.generate --model {repo_id} --adapter-path craft/{craft_src.name}/adapters --prompt "Explain what a mutex is in two sentences."
```

With [Zebra](https://github.com/xirtus/Zebra) the craft is mounted beside the model and each request
chooses whether to use it: `zebra serve MODEL.gguf --craft recover=craft/{craft_src.name}`, then
`"crafts": ["recover"]` in the request.

## Verify

```sh
pip install "git+{source_url}#subdirectory=packages/soma-contract"
soma-contract verify-craft craft/{craft_src.name}
```

This is a self-published craft: its numbers are the author's own measurements. No hub has
re-measured it yet.

Licence: {doc["license"]}.
""")
        report["craft"] = {"dir": str(craft_out), "repo_id": craft_repo_id, "craft_hash": craft_hash, "receipts_dropped": dropped}
    (out / f"{name}.export.json").write_text(json.dumps(report, indent=1))
    return report
