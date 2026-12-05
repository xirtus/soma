# SPDX-License-Identifier: Apache-2.0
"""Regenerates examples/demo.soma. Run: python examples/make_example.py"""
import json
import shutil
from pathlib import Path

import tomli_w

import soma_contract as sc

root = Path(__file__).parent / "demo.soma"
shutil.rmtree(root, ignore_errors=True)
craft = root / "crafts" / "rust-nostd.craft"
(craft / "adapters").mkdir(parents=True)
(craft / "receipts").mkdir()
(root / "epochs").mkdir()

# Stand-in payload. A real craft holds mlx-lm LoRA weights here.
(craft / "adapters" / "adapters.safetensors").write_bytes(b"\x00" * 64)
(craft / "adapters" / "adapter_config.json").write_text(json.dumps({"rank": 16, "alpha": 32.0}) + "\n")

base = {
    "model_id": "example/base-model-mlx-4bit",
    "hash": sc.hash_bytes(b"stand-in for tree_hash(<base model dir>)"),
    "quantization": "mlx-4bit",
}
files = sc.build_craft_files(craft)
for f in files:
    f["role"] = "weights" if f["path"].endswith(".safetensors") else "config"
craft_doc = {
    "schema": "soma.craft/0.1",
    "name": "rust-nostd",
    "version": "0.1.0",
    "kind": "lora",
    "description": "no_std Rust: allocator-free idioms, panic handlers, linker errors",
    "license": "Apache-2.0",
    "created_at": "2026-12-05T17:00:00Z",
    "base": base,
    "adapter": {"format": "mlx-lora", "rank": 16, "alpha": 32.0, "target_modules": ["q_proj", "v_proj"], "layers": "all", "fused": False},
    "files": files,
    "router": {"domains": ["rust"], "keywords": ["no_std", "panic_handler", "alloc"], "exclusive_group": "lang"},
    "provenance": {"author": "example", "method": "lora-sft", "data": "private repo history, stays local", "tool": "mlx-recover 0.1.0"},
}
sc.validate(craft_doc)
(craft / "craft.toml").write_text(tomli_w.dumps(craft_doc))
chash = sc.content_hash(craft_doc)

suite = {"id": "soma-coding", "version": "0.1.0", "hash": sc.hash_bytes(b"stand-in suite"), "visibility": "public", "tasks": 8}
env = {"runner": "evals 0.1.0", "os": "macos", "arch": "arm64", "tools": {"rustc": "1.91.0"}, "sandbox": {"kind": "none", "network": False}}


def report(crafts, passed, general):
    return {
        "schema": "soma.eval_report/0.1",
        "suite": suite,
        "target": {"model": "default", "base_hash": base["hash"], "crafts": crafts, "sampling": {"temperature": 0.0, "seed": 0, "max_tokens": 2048, "samples": 1}},
        "environment": env,
        "metrics": {"pass_rate": passed / 8, "general_pass_rate": general},
        "tasks": [{"id": f"task-{i:03d}", "score": 1.0 if i < passed else 0.0, "kind": "compile", "failure": None if i < passed else "test_failed"} for i in range(8)],
        "started_at": "2026-12-05T17:01:00Z",
        "finished_at": "2026-12-05T17:04:00Z",
    }


baseline, candidate = report([], 4, 0.81), report([chash], 5, 0.81)
(Path(__file__).parent / "eval_report.baseline.json").write_text(json.dumps(baseline, indent=2) + "\n")
(Path(__file__).parent / "eval_report.candidate.json").write_text(json.dumps(candidate, indent=2) + "\n")
receipt = sc.build_receipt(
    subject={"kind": "craft", "name": "rust-nostd", "version": "0.1.0", "hash": chash},
    base=base,
    baseline_report=baseline,
    candidate_report=candidate,
    primary_metric="pass_rate",
    min_delta=0.02,
    max_regression=0.01,
    verifier_id="example-local-rig",
    issued_at="2026-12-05T17:05:00Z",
    reproduce={"command": "python -m evals.run --endpoint {endpoint} --out {out}"},
)
sc.check_receipt_matches(receipt, subject_hash=chash, base_hash=base["hash"])
(craft / "receipts" / "self.json").write_text(json.dumps(receipt, indent=2) + "\n")

e0 = {"schema": "soma.epoch/0.1", "epoch": 0, "created_at": "2026-12-05T16:00:00Z", "reason": "genesis: base only", "spine": base}
e1 = {
    "schema": "soma.epoch/0.1",
    "epoch": 1,
    "parent": 0,
    "parent_hash": sc.content_hash(e0),
    "created_at": "2026-12-05T17:06:00Z",
    "reason": "mount rust-nostd 0.1.0",
    "spine": base,
    "crafts": [{"name": "rust-nostd", "version": "0.1.0", "hash": chash, "mount": "on_demand"}],
    "receipts": [{"hash": sc.content_hash(receipt), "path": "crafts/rust-nostd.craft/receipts/self.json", "suite": "soma-coding@0.1.0", "level": "self"}],
    "scores": {"pass_rate": 0.625, "general_pass_rate": 0.81},
}
for e in (e0, e1):
    sc.validate(e)
    (root / "epochs" / f"epoch_{e['epoch']:04d}.toml").write_text(tomli_w.dumps(e))
m = {
    "schema": "soma.manifest/0.1",
    "bundle": "demo",
    "active_epoch": 1,
    "active_epoch_hash": sc.content_hash(e1),
    "previous_epoch": 0,
    "updated_at": "2026-12-05T17:06:01Z",
}
sc.validate(m)
(root / "manifest.toml").write_text(tomli_w.dumps(m))

print("wrote", root)
