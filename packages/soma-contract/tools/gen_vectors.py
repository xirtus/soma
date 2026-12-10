# SPDX-License-Identifier: Apache-2.0
"""Writes the contract test vectors (vectors/) and the v0.2 organ example craft (examples/struct-layout.craft).

Each vector is {description, expect, allow_draft, doc, rules}: expect is 'valid', 'schema' (the schema rejects it),
'version' (the reader refuses its version) or a v0.2 rule id (the schema passes, that rule fires).
rules lists every rule id the reference finds ('schema' for schema errors). Python (tests/test_vectors.py) and Rust (crates/soma-core/tests/contract.rs) must both agree with every one.
Every vector is built from the demo bundle's real documents, so its hashes are real. Run from anywhere."""
import copy
import json
import shutil
import sys
from pathlib import Path

import tomli_w

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import soma_contract as sc  # noqa: E402

EX = ROOT / "examples"
DEMO = EX / "demo.soma"
CRAFT_DIR = DEMO / "crafts" / "rust-nostd.craft"
OUT = ROOT / "vectors"
HUB_KEY = "22" * 32  # test key only

manifest = sc.load(DEMO / "manifest.toml")
epoch0 = sc.load(DEMO / "epochs" / "epoch_0000.toml")
epoch1 = sc.load(DEMO / "epochs" / "epoch_0001.toml")
craft = sc.load(CRAFT_DIR / "craft.toml")
receipt = sc.load(CRAFT_DIR / "receipts" / "self.json")
base_report = sc.load(EX / "eval_report.baseline.json")
cand_report = sc.load(EX / "eval_report.candidate.json")

FAMILY = sc.hash_bytes(b"example/base-model full precision release")
BF16 = sc.hash_bytes(b"example/base-model bf16 weights")
NEXT = sc.hash_bytes(b"community/base-model-2027.01 weights")
RECIPE = sc.hash_bytes(b"merge recipe")


def v2(doc, **changes):
    d = copy.deepcopy(doc)
    d["schema"] = d["schema"].replace("/0.1", "/0.2")
    d.update(changes)
    return d


def with_(doc, path, value):
    d = copy.deepcopy(doc)
    *head, last = path.split(".")
    t = d
    for k in head:
        t = t[int(k)] if isinstance(t, list) else t[k]
    if value is DEL:
        del t[last]
    elif isinstance(t, list):
        t[int(last)] = value
    else:
        t[last] = value
    return d


DEL = object()
VECTORS = []


def vec(name, expect, doc, description, allow_draft=True):
    VECTORS.append((name, {"description": description, "expect": expect, "allow_draft": allow_draft, "doc": doc}))


# ------------------------------------------------------------------ the organ example craft (v0.2)
ORGAN_DIR = EX / "struct-layout.craft"
if ORGAN_DIR.exists():
    shutil.rmtree(ORGAN_DIR)
(ORGAN_DIR / "organ").mkdir(parents=True)
# A stand-in for Zebra's assets/organs/struct_layout.gguf: GGUF magic, version 3, no tensors, no metadata.
(ORGAN_DIR / "organ" / "struct_layout.gguf").write_bytes(b"GGUF" + (3).to_bytes(4, "little") + bytes(16))
organ = {
    "schema": "soma.craft/0.2",
    "name": "struct-layout",
    "version": "0.1.0",
    "kind": "organ",
    "description": "EGM organ: settles C/Rust struct field types against repr(C) layout rules (zebra serve --organ)",
    "license": "Apache-2.0",
    "created_at": "2026-12-05T18:00:00Z",
    "base": {**craft["base"], "family": FAMILY},
    "compatible": [{"hash": BF16, "model_id": "example/base-model-bf16", "quantization": "none"}],
    "runtime": {"id": "zebra-organ", "version": "1"},
    "organ": {"name": "struct_layout", "format": "gguf", "architecture": "egm", "weights": "organ/struct_layout.gguf",
              "verifier": "repr_c_layout", "domains": ["rust", "c"]},
    "files": [{**f, "role": "weights"} for f in sc.build_craft_files(ORGAN_DIR)],
    "router": {"domains": ["rust", "c"], "keywords": ["repr(C)", "offset_of", "struct layout"]},
    "provenance": {"author": "example", "method": "egm-train", "tool": "soma egm/organ export"},
}
(ORGAN_DIR / "craft.toml").write_text(tomli_w.dumps(organ))
sc.verify_craft_dir(ORGAN_DIR)
organ = sc.load(ORGAN_DIR / "craft.toml")

# ------------------------------------------------------------------ valid
for name, d in [("v01-manifest", manifest), ("v01-epoch", epoch1), ("v01-craft", craft), ("v01-receipt", receipt), ("v01-eval-report", cand_report)]:
    vec(name, "valid", d, "v0.1 document from the demo bundle: stays valid, read without allow_draft", allow_draft=False)

vec("v02-manifest", "valid", v2(manifest), "v0.2 manifest")
lora2 = v2(craft, base={**craft["base"], "family": FAMILY}, compatible=[{"hash": BF16, "quantization": "none"}])
vec("v02-craft-lora-compatible", "valid", lora2, "LoRA craft naming its family and one compatible base (A1)")
vec("v02-craft-organ", "valid", organ, "organ craft (examples/struct-layout.craft)")
rebased = v2(craft, base={"model_id": "community/base-model-2027.01", "hash": NEXT, "family": NEXT},
             provenance={"method": "rebase", "rebased_from": {"craft": sc.content_hash(craft), "base": craft["base"]["hash"]}})
vec("v02-craft-rebase", "valid", rebased, "craft moved to a new base (A3)")
p = {"name": "rust-nostd", "version": "0.1.0", "hash": sc.content_hash(craft)}
merged = v2(craft, provenance={"method": "merge", "parents": [p, {**p, "name": "rust-embedded", "hash": sc.hash_bytes(b"other craft")}]})
vec("v02-craft-merge", "valid", merged, "merge of two crafts")
hub_receipt_hash = sc.hash_bytes(b"a hub receipt for rust-nostd")
base_merge = {
    "schema": "soma.base/0.2", "model_id": "community/base-model-2027.01", "hash": NEXT, "family": NEXT, "method": "merge",
    "recipe_hash": RECIPE, "created_at": "2027-01-01T00:00:00Z", "license": "Apache-2.0",
    "parent": {"model_id": "example/base-model", "hash": BF16, "family": FAMILY},
    "absorbed": [{"name": "rust-nostd", "version": "0.1.0", "hash": sc.content_hash(craft), "receipts": [hub_receipt_hash]}],
}
vec("v02-base-merge", "valid", base_merge, "base.toml of a base that absorbed one craft (A2)")
vec("v02-base-upstream", "valid", {"schema": "soma.base/0.2", "model_id": "example/base-model", "hash": BF16, "family": FAMILY, "method": "upstream"},
    "an original release: no parent")
vec("v02-base-quantize", "valid", {"schema": "soma.base/0.2", "model_id": "example/base-model-mlx-4bit", "hash": craft["base"]["hash"], "family": FAMILY,
                                   "method": "quantize", "quantization": "mlx-4bit", "parent": {"model_id": "example/base-model", "hash": BF16}},
    "a quantized base: parent, no absorbed")
suite2 = {**cand_report["suite"], "tier": "smoke", "shard": {"index": 1, "count": 4},
          "budget": {"max_tokens": 1024, "max_tool_calls": 8, "timeout_multiple": 10, "timeout_floor_s": 5}}
report2 = v2(cand_report, suite=suite2, ext={"tok_per_s": 31.5})
vec("v02-eval-report-shard", "valid", report2, "tiered shard report with budgets; speed under ext (B2, B3, B7, B8)")
r2 = v2(receipt, base={**receipt["base"], "family": FAMILY})
r2["gate"]["paired"] = {"test": "sign-exact", "wins": 2, "losses": 1, "ties": 5, "p_value": sc.sign_test_p(2, 1), "alpha": 0.5}
vec("v02-receipt-paired", "valid", r2, "self receipt with a paired sign test (B6)")
tol = max(2 * (0.625 * 0.375 / 8) ** 0.5, 1 / 8)
hub = v2(receipt, attestation={"level": "hub", "verifier_id": "example-hub", "sandbox": {"kind": "container", "network": False},
                               "hub": {"id": "example-hub", "role": "public", "channel": "canary", "k": 2,
                                       "reproduced": [{"claim": sc.content_hash(receipt), "metric": "pass_rate", "claimed": 0.625,
                                                       "measured": 0.625, "n": 8, "tolerance": tol, "agrees": True}]}})
vec("v02-receipt-hub", "valid", sc.sign(hub, HUB_KEY), "signed hub attestation that reproduced the author's claim")
hub_fail = with_(with_(hub, "attestation.hub.reproduced.0.measured", 0.25), "gate.passed", False)
hub_fail["attestation"]["hub"]["reproduced"][0].update(tolerance=max(2 * (0.25 * 0.75 / 8) ** 0.5, 1 / 8), agrees=False)
vec("v02-receipt-hub-not-reproduced", "valid", sc.sign(hub_fail, HUB_KEY), "hub could not reproduce the claim and failed the gate")
ep2 = v2(epoch1, spine={**epoch1["spine"], "hash": BF16, "quantization": "none", "family": FAMILY})
compat_receipt = sc.hash_bytes(b"receipt of rust-nostd measured on the bf16 base")
ep2["crafts"][0]["receipt"] = compat_receipt
ep2["receipts"].append({"hash": compat_receipt, "suite": "soma-coding@0.1.0", "level": "self"})
vec("v02-epoch-compatible", "valid", ep2, "craft mounted on a compatible base, with the receipt measured there (A1)")

# ------------------------------------------------------------------ refused versions
vec("v02-read-without-draft", "valid", lora2, "0.2 is frozen: read without allow_draft", allow_draft=False)
vec("version-unknown", "version", {**manifest, "schema": "soma.manifest/0.9"}, "unknown version")
vec("version-base-in-v01", "version", {**base_merge, "schema": "soma.base/0.1"}, "base.toml does not exist in 0.1")

# ------------------------------------------------------------------ schema errors
vec("v01-craft-organ-kind", "schema", with_(craft, "kind", "organ"), "kind organ is new in 0.2; a 0.1 craft cannot use it", allow_draft=False)
vec("v01-unknown-key", "schema", {**manifest, "surprise": 1}, "unknown top-level key", allow_draft=False)
vec("organ-missing-table", "schema", with_(organ, "organ", DEL), "kind organ needs [organ]")
vec("organ-bad-format", "schema", with_(organ, "organ.format", "onnx"), "organ files are GGUF")
vec("organ-missing-runtime", "schema", with_(organ, "runtime", DEL), "an organ names its runtime")
vec("compatible-extra-key", "schema", with_(lora2, "compatible", [{"hash": BF16, "verified": True}]), "compatible entries are closed")
vec("base-merge-no-absorbed", "schema", with_(base_merge, "absorbed", DEL), "a merge base lists what it absorbed")
vec("base-quantize-absorbed", "schema", {**base_merge, "method": "quantize"}, "a quantized base absorbs nothing")
vec("base-no-parent", "schema", with_(base_merge, "parent", DEL), "only upstream bases have no parent")
vec("base-absorbed-no-receipts", "schema", with_(base_merge, "absorbed.0.receipts", []), "absorbed crafts carry hub receipts")
vec("report-bad-timestamp", "schema", with_(report2, "started_at", "2026-12-05 17:00"), "v0.2 timestamps are RFC 3339")
vec("report-shard-count-zero", "schema", with_(report2, "suite.shard", {"index": 0, "count": 0}), "a suite has at least one shard")
vec("receipt-paired-ttest", "schema", with_(r2, "gate.paired.test", "t-test"), "the paired test is the exact sign test")
vec("receipt-hub-unsigned", "schema", hub, "a hub receipt must be signed")
vec("receipt-hub-no-table", "schema", sc.sign(with_(hub, "attestation.hub", DEL), HUB_KEY), "level hub needs the hub attestation")
vec("receipt-hub-bad-role", "schema", sc.sign(with_(hub, "attestation.hub.role", "trusted"), HUB_KEY), "role is public, hidden or regression")

# ------------------------------------------------------------------ rule errors
vec("lora-targets", "lora-targets", with_(lora2, "adapter.target_modules", ["q_proj", "lm_head"]), "LoRA on lm_head")
vec("v02-craft-moe-experts", "valid", with_(with_(lora2, "adapter.target_modules", ["self_attn.q_proj", "mlp.switch_mlp.gate_proj"]),
                                             "adapter.expert_layout", "fused"), "MoE expert LoRA, fused layout, dotted module paths")
vec("organ-kind", "organ-kind", {**lora2, "organ": organ["organ"]}, "a LoRA craft with an [organ] table")
vec("organ-weights", "organ-weights", with_(organ, "organ.weights", "organ/missing.gguf"), "organ weights not listed in files")
vec("compatible-distinct", "compatible-distinct", with_(lora2, "compatible", [{"hash": craft["base"]["hash"]}]), "compatible repeats base.hash")
vec("trigger-in-files", "trigger-in-files", with_(lora2, "router.trigger_vec", "router/trigger.safetensors"), "trigger_vec not listed")
vec("rebase-source", "rebase-source", with_(rebased, "provenance.rebased_from.base", NEXT), "rebase onto the same base")
vec("rebase-missing", "rebase-source", with_(rebased, "provenance.rebased_from", DEL), "rebase without rebased_from")
vec("merge-parents", "merge-parents", with_(merged, "provenance.parents", [p]), "merge of one craft")
vec("base-parent", "base-parent", with_(base_merge, "parent.hash", NEXT), "a base that is its own parent")
vec("absorbed-unique", "absorbed-unique", with_(base_merge, "absorbed", base_merge["absorbed"] * 2), "the same craft absorbed twice")
vec("epoch-receipt-listed", "epoch-receipt-listed", with_(ep2, "receipts", ep2["receipts"][:1]), "mounted via a receipt the epoch does not list")
vec("no-speed-metric", "no-speed-metric", with_(report2, "metrics", {**report2["metrics"], "tokens_per_second": 31.5}), "speed in metrics")
vec("no-speed-metric-receipt", "no-speed-metric", with_(r2, "results.candidate", {**r2["results"]["candidate"], "latency_ms": -120}), "speed in receipt results")
vec("shard-range", "shard-range", with_(report2, "suite.shard", {"index": 4, "count": 4}), "shard index past the count")
vec("gate-consistent", "gate-consistent", with_(r2, "results.candidate.pass_rate", 0.5), "says passed, numbers say no")
vec("paired-pvalue", "paired-pvalue", with_(r2, "gate.paired.p_value", 0.01), "p-value that the counts do not give")
r_strict = with_(r2, "gate.paired.alpha", 0.05)
vec("paired-gate", "paired-gate", r_strict, "passed with the paired test above alpha")
vec("paired-count", "paired-count", with_(r2, "gate.paired.ties", 50), "more paired tasks than the suite has")
vec("hub-level", "hub-level", with_(r2, "attestation.hub", hub["attestation"]["hub"]), "a self receipt carrying a hub attestation")
vec("hub-hidden", "hub-hidden", sc.sign(with_(hub, "attestation.hub.role", "hidden"), HUB_KEY), "hidden role on a public suite")
vec("reproduce-tolerance", "reproduce-tolerance", sc.sign(with_(hub, "attestation.hub.reproduced.0.tolerance", 0.5), HUB_KEY), "made-up tolerance")
vec("reproduce-agrees", "reproduce-tolerance", sc.sign(with_(hub_fail, "attestation.hub.reproduced.0.agrees", True), HUB_KEY), "agrees contradicts the numbers")
vec("reproduce-gate", "reproduce-gate", sc.sign(with_(hub_fail, "gate.passed", True), HUB_KEY), "passed although a claim did not reproduce")

# ------------------------------------------------------------------ v0.3 draft: weights inside .soma
def v3(doc, **changes):
    d = copy.deepcopy(doc)
    d["schema"] = d["schema"].rsplit("/", 1)[0] + "/0.3"
    d.update(changes)
    return d


# The graph egm/egm/format.py writes for the struct-layout organ (Zebra assets/organs/struct_layout.egm.safetensors).
egm = {
    "schema": "soma.egm/0.3",
    "task": "struct_layout",
    "topology": "chain",
    "nodes": [
        {"type": "STATE", "space": "real", "dim": 64, "activation": "tanh"},
        {"type": "PAD", "space": "categorical", "dim": 8, "unit": "bytes"},
        {"type": "TAIL", "space": "categorical", "dim": 8, "unit": "bytes"},
        {"type": "ALIGN", "space": "categorical", "dim": 4, "unit": "log2 bytes"},
    ],
    "factors": [
        {"type": "FIELD", "index": ["repr", "field_type"], "count": 24, "energy": "pc_affine",
         "ports": [{"name": "prev", "node": "STATE"}, {"name": "next", "node": "STATE", "weight": "W", "bias": "b"},
                   {"name": "pad", "node": "PAD", "weight": "V", "bias": "c"}]},
        {"type": "END", "index": ["repr"], "count": 3, "energy": "pc_affine",
         "ports": [{"name": "state", "node": "STATE"}, {"name": "tail", "node": "TAIL", "weight": "Vt", "bias": "ct"},
                   {"name": "align", "node": "ALIGN", "weight": "Va", "bias": "ca"}]},
    ],
    "settle": {"hidden": "sweep", "free": "coordinate_descent", "restarts": 3, "rounds": 4},
    "verifier": {"id": "repr_c_layout"},
    "vocab": {"field_type": {"names": ["u8", "u16"], "sizes": [1, 2], "aligns": [1, 2]}, "repr": {"names": ["C"], "align_caps": [8]}},
    "precision": {"role": "master", "dtype": "F32"},
    "train": {"history": [{"rule": "sweep", "steps": 3000, "data": "repr(C) only, 16-32B"}]},
    "receipt": {"forward_exact_64_128": 0.886},
}
vec("v03-egm-struct-layout", "valid", egm, "graph document of the struct-layout organ (metadata of its .egm.safetensors file)")
vec("v03-egm-runtime-copy", "valid", with_(egm, "precision", {"role": "runtime", "dtype": "F16", "master": BF16}), "a smaller runtime copy names its master")
organ3 = v3(organ)
organ3["organ"] = {**organ["organ"], "format": "egm-safetensors", "weights": "organ/struct_layout.egm.safetensors"}
organ3["files"] = [{**organ["files"][0], "path": "organ/struct_layout.egm.safetensors"}]
vec("v03-craft-organ-egm", "valid", organ3, "organ craft whose weights are the trainable .egm.safetensors file")
vec("v03-craft-organ-gguf", "valid", v3(organ), "GGUF organs stay valid in 0.3")
pred = v3(lora2, kind="predictor", runtime={"id": "soma-predictor", "version": "0"})
del pred["adapter"]
vec("v03-craft-predictor", "valid", pred, "the reserved world-model kind: names a runtime, nothing else specified yet")
ep3 = v3(ep2)
ep3["spine"] = {**ep3["spine"], "path": "weights/example-base-mlx-4bit"}
vec("v03-epoch-packed-spine", "valid", ep3, "the spine's weights are packed inside the bundle")
vec("v03-base-masters", "valid", v3({"schema": "soma.base/0.2", "model_id": "example/base-model-mlx-4bit", "hash": craft["base"]["hash"], "family": FAMILY,
                                     "method": "quantize", "quantization": "mlx-mixed-3-4", "parent": {"model_id": "example/base-model", "hash": BF16}},
                                    masters=[{"uri": "hf://example/base-model", "revision": "main"}]),
    "a quantized base says where its full-precision masters can be fetched")
T1, T2 = sc.hash_bytes(b"tensor one bytes"), sc.hash_bytes(b"tensor two bytes")
weights = {
    "schema": "soma.weights/0.3",
    "base": craft["base"]["hash"],
    "family": FAMILY,
    "calibration": {"data_hash": RECIPE, "tokens": 1280000, "note": "public calibration set"},
    "tensors": [
        {"name": "model.layers.0.mlp.down_proj.weight", "shard": "model.safetensors", "offset": 4096, "size": 1024, "hash": T1,
         "scheme": "affine", "bits": 3, "group": 64, "master": T2, "sensitivity": 0.12, "kl": 0.004},
        {"name": "model.layers.0.mlp.down_proj.scales", "shard": "model.safetensors", "offset": 5120, "size": 64, "hash": T2,
         "scheme": "bf16", "part_of": "model.layers.0.mlp.down_proj.weight"},
        {"name": "lm_head.weight", "shard": "model-00002-of-00002.safetensors", "offset": 4096, "size": 2048, "hash": T1, "scheme": "bf16", "master": T1},
    ],
}
vec("v03-weights-index", "valid", weights, "weights.toml: per-tensor index with scheme, hashes and what the quantizer measured")
vec("v03-unread-without-draft", "version", organ3, "0.3 is a draft: refused unless the caller allows drafts", allow_draft=False)
vec("version-egm-in-v02", "version", {**egm, "schema": "soma.egm/0.2"}, "soma.egm does not exist in 0.2")
vec("v02-organ-egm-format", "schema", with_(organ, "organ.format", "egm-safetensors"), "a 0.2 organ is GGUF only; .egm.safetensors needs 0.3")
vec("v03-predictor-no-runtime", "schema", with_(pred, "runtime", DEL), "a predictor names its runtime")
vec("v03-egm-runtime-no-master", "schema", with_(egm, "precision", {"role": "runtime", "dtype": "F16"}), "a runtime copy must name its master")
vec("v03-egm-one-port", "schema", with_(egm, "factors.0.ports", egm["factors"][0]["ports"][:1]), "a factor has a source and at least one more port")
vec("v03-egm-code", "schema", {**egm, "code": "import os"}, "unknown top-level key: a graph document is closed")
vec("v03-weights-negative-offset", "schema", with_(weights, "tensors.0.offset", -1), "offsets are byte positions")
vec("v03-organ-weights-ext", "organ-weights", with_(organ3, "organ.format", "gguf"), "format gguf with an .egm.safetensors file")
vec("v03-organ-weights-ext-egm", "organ-weights", with_(v3(organ), "organ.format", "egm-safetensors"), "format egm-safetensors with a .gguf file")
vec("spine-path", "spine-path", with_(ep3, "spine.path", "../outside"), "a packed spine stays inside the bundle")
vec("spine-path-absolute", "spine-path", with_(ep3, "spine.path", "/models/base"), "a packed spine path is relative")
vec("egm-ports-unknown-node", "egm-ports", with_(egm, "factors.0.ports.2.node", "PADDING"), "a port on an undeclared node type")
vec("egm-ports-shared-tensor", "egm-ports", with_(egm, "factors.1.ports.1.weight", "W"), "two ports naming one tensor")
vec("egm-ports-source-weight", "egm-ports", with_(egm, "factors.0.ports.0", {"name": "prev", "node": "STATE", "weight": "W0"}), "the source port reads no tensor")
vec("egm-ports-no-weight", "egm-ports", with_(egm, "factors.0.ports.2", {"name": "pad", "node": "PAD"}), "a later port without a weight")
vec("egm-ports-duplicate-type", "egm-ports", with_(egm, "nodes", egm["nodes"] + [egm["nodes"][1]]), "a node type declared twice")
vec("weights-unique", "weights-unique", with_(weights, "tensors.2.name", weights["tensors"][0]["name"]), "one tensor name twice")
vec("weights-ranges", "weights-ranges", with_(weights, "tensors.1.offset", 5000), "two tensors overlapping in one shard")

# ------------------------------------------------------------------ write
if OUT.exists():
    shutil.rmtree(OUT)
for sub in ("valid", "invalid"):
    (OUT / sub).mkdir(parents=True)
names = set()
for name, v in VECTORS:
    assert name not in names, name
    names.add(name)
    sub = "valid" if v["expect"] == "valid" else "invalid"
    if v["expect"] != "version":  # every rule the reference finds, so Rust must find exactly these
        v["rules"] = sorted({r for r, _, _ in sc.check(v["doc"], allow_draft=v["allow_draft"])[1]})
    (OUT / sub / f"{name}.json").write_text(json.dumps(v, indent=2, ensure_ascii=False) + "\n")
shutil.copy(ORGAN_DIR / "craft.toml", OUT / "valid" / "v02-craft-organ.toml")
from soma_contract.v1_types import write_v1_golden_vectors  # noqa: E402
write_v1_golden_vectors(OUT / "v1_golden.json")
print(f"wrote {len(VECTORS)} vectors ({sum(v['expect'] == 'valid' for _, v in VECTORS)} valid) and {ORGAN_DIR.relative_to(ROOT)}")
