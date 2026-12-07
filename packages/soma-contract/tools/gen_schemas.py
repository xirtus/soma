# SPDX-License-Identifier: Apache-2.0
"""Writes soma_contract/schemas/*.schema.json (v0.1, frozen) and soma_contract/schemas/v0.2/*.schema.json
(v0.2, frozen) and soma_contract/schemas/v0.3/*.schema.json (v0.3, a draft). The JSON files are the contract; this script only keeps their shared
pieces (hash, timestamp, base, signature) identical. Rerunning it must leave the v0.1 files byte-for-byte unchanged.
Run from anywhere."""
import json
from pathlib import Path

OUT = Path(__file__).parent.parent / "soma_contract" / "schemas"
H = {"type": "string", "pattern": "^blake3:[0-9a-f]{64}$", "description": "BLAKE3-256 digest, lowercase hex"}
TS = {"type": "string", "format": "date-time", "description": "RFC 3339 UTC timestamp, as a string (not a TOML datetime)"}
NAME = {"type": "string", "pattern": "^[a-z0-9][a-z0-9._-]{0,63}$"}
SEMVER = {"type": "string", "pattern": "^[0-9]+\\.[0-9]+\\.[0-9]+(-[0-9A-Za-z.-]+)?$"}
SIG = {
    "type": "object",
    "description": "Ed25519 signature over the document's content hash (CONTRACT.md, Hashing and signing)",
    "required": ["alg", "public_key", "value"],
    "additionalProperties": False,
    "properties": {
        "alg": {"const": "ed25519"},
        "public_key": {"type": "string", "pattern": "^ed25519:[0-9a-f]{64}$"},
        "value": {"type": "string", "pattern": "^[0-9a-f]{128}$"},
    },
}
EXT = {"type": "object", "description": "Free-form extension table. Readers ignore keys they do not know. Covered by the content hash."}
METRICS = {"type": "object", "description": "Flat map: metric name -> number, higher is better", "additionalProperties": {"type": "number"}}
BASE = {
    "type": "object",
    "required": ["model_id", "hash"],
    "additionalProperties": False,
    "description": "The exact frozen base model. A craft is never mounted on a base with a different hash.",
    "properties": {
        "model_id": {"type": "string", "description": "Human-readable id, e.g. a Hugging Face repo id"},
        "hash": {**H, "description": "Tree hash of the weight directory exactly as loaded (after quantization)"},
        "quantization": {"type": "string", "description": "e.g. 'mlx-4bit', 'mlx-mixed-2-4', 'none'"},
        "revision": {"type": "string", "description": "Upstream revision/commit, informational"},
    },
}
SANDBOX = {
    "type": "object",
    "required": ["kind", "network"],
    "additionalProperties": False,
    "properties": {"kind": {"type": "string", "description": "'none', 'sandbox-exec', 'container', 'vm', ..."}, "network": {"type": "boolean"}},
}
SUITE = {
    "type": "object",
    "required": ["id", "version", "hash", "visibility"],
    "additionalProperties": False,
    "properties": {
        "id": {"type": "string"},
        "version": {"type": "string"},
        "hash": {**H, "description": "Hash of the exact task set and verifier code that ran"},
        "visibility": {"enum": ["public", "hidden"], "description": "hidden = held-out tasks only the verifier has seen"},
        "tasks": {"type": "integer", "minimum": 0},
        "rotation": {"type": "string", "description": "Rotation id of a hidden split, e.g. '2026-W49'"},
    },
}
SUBJECT = {
    "type": "object",
    "required": ["kind", "name", "hash"],
    "additionalProperties": False,
    "properties": {"kind": {"enum": ["craft", "epoch", "base"]}, "name": {"type": "string"}, "version": {"type": "string"}, "hash": H},
}
REF = {
    "type": "object",
    "required": ["name", "version", "hash"],
    "additionalProperties": False,
    "properties": {
        "name": NAME,
        "version": SEMVER,
        "hash": H,
        "path": {"type": "string", "description": "Relative to the bundle root. Default crafts/<name>.craft or handbooks/<name>.handbook"},
        "mount": {"enum": ["always", "on_demand"], "default": "on_demand"},
    },
}


def doc(id_, title, body, version="0.1"):
    d = {"$schema": "https://json-schema.org/draft/2020-12/schema", "$id": f"https://github.com/xirtus/soma/contract/v{version}/{id_}.schema.json", "title": title}
    d.update(body)
    out = OUT if version == "0.1" else OUT / f"v{version}"
    out.mkdir(exist_ok=True)
    (out / f"{id_}.schema.json").write_text(json.dumps(d, indent=2) + "\n")


doc("manifest", "manifest.toml (soma.manifest/0.1)", {
    "type": "object",
    "additionalProperties": False,
    "required": ["schema", "bundle", "active_epoch", "active_epoch_hash", "updated_at"],
    "properties": {
        "schema": {"const": "soma.manifest/0.1"},
        "bundle": NAME,
        "active_epoch": {"type": "integer", "minimum": 0, "description": "N of the active epochs/epoch_NNNN.toml"},
        "active_epoch_hash": {**H, "description": "Content hash of that epoch file. Readers must verify it."},
        "previous_epoch": {"type": "integer", "minimum": 0, "description": "Epoch that was active before the last flip"},
        "updated_at": TS,
        "signature": SIG,
        "ext": EXT,
    },
})

doc("epoch", "epochs/epoch_NNNN.toml (soma.epoch/0.1)", {
    "type": "object",
    "additionalProperties": False,
    "required": ["schema", "epoch", "created_at", "spine"],
    "dependentRequired": {"parent": ["parent_hash"]},
    "properties": {
        "schema": {"const": "soma.epoch/0.1"},
        "epoch": {"type": "integer", "minimum": 0},
        "parent": {"type": "integer", "minimum": 0, "description": "The epoch this one was derived from. Absent only for a genesis epoch."},
        "parent_hash": H,
        "created_at": TS,
        "reason": {"type": "string", "description": "e.g. 'nightly lora: rust-nostd 0.3.1'"},
        "spine": BASE,
        "world_model": {"type": "object", "required": ["name", "hash"], "additionalProperties": False, "properties": {"name": NAME, "hash": H}},
        "crafts": {"type": "array", "items": REF},
        "handbooks": {"type": "array", "items": REF},
        "receipts": {
            "type": "array",
            "description": "Receipts that justified promoting this epoch",
            "items": {
                "type": "object",
                "required": ["hash"],
                "additionalProperties": False,
                "properties": {"hash": H, "path": {"type": "string"}, "suite": {"type": "string"}, "level": {"enum": ["self", "hub", "third_party"]}},
            },
        },
        "scores": METRICS,
        "signature": SIG,
        "ext": EXT,
    },
})

doc("craft", "<name>.craft/craft.toml (soma.craft/0.1)", {
    "type": "object",
    "additionalProperties": False,
    "required": ["schema", "name", "version", "kind", "base", "files", "license"],
    "allOf": [{"if": {"properties": {"kind": {"const": "lora"}}}, "then": {"required": ["adapter"]}, "else": {"required": ["runtime"]}}],
    "properties": {
        "schema": {"const": "soma.craft/0.1"},
        "name": NAME,
        "version": SEMVER,
        "kind": {"enum": ["lora", "egm_solver", "ssm_memory", "other"], "description": "v0.1 loaders must support 'lora'; others are optional"},
        "description": {"type": "string"},
        "license": {"type": "string", "description": "SPDX identifier"},
        "created_at": TS,
        "base": BASE,
        "adapter": {
            "type": "object",
            "description": "Required when kind = 'lora'",
            "additionalProperties": False,
            "required": ["format", "rank", "alpha", "target_modules"],
            "properties": {
                "format": {"enum": ["mlx-lora", "peft-lora"]},
                "rank": {"type": "integer", "minimum": 1},
                "alpha": {"type": "number"},
                "target_modules": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                "layers": {"type": "string", "description": "e.g. 'all' or '16-31'"},
                "fused": {"const": False, "description": "Crafts are always unfused deltas"},
            },
        },
        "runtime": {
            "type": "object",
            "description": "Required for non-lora kinds: the runtime that interprets the weights. Crafts never ship executable code.",
            "additionalProperties": False,
            "required": ["id", "version"],
            "properties": {"id": {"type": "string"}, "version": {"type": "string"}},
        },
        "files": {
            "type": "array",
            "minItems": 1,
            "description": "Every file in the craft directory except craft.toml and receipts/",
            "items": {
                "type": "object",
                "required": ["path", "size", "hash"],
                "additionalProperties": False,
                "properties": {
                    "path": {"type": "string", "pattern": "^(?!/)(?!.*\\.\\.)[A-Za-z0-9._/-]+$"},
                    "size": {"type": "integer", "minimum": 0},
                    "hash": H,
                    "role": {"enum": ["weights", "router_trigger", "config", "doc", "other"]},
                },
            },
        },
        "router": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "domains": {"type": "array", "items": {"type": "string"}},
                "keywords": {"type": "array", "items": {"type": "string"}},
                "trigger_vec": {"type": "string", "description": "Path of an embedding file listed in files"},
                "embedding_model": {"type": "string"},
                "exclusive_group": {"type": "string", "description": "Hard routing: at most one craft per group is mounted at a time"},
            },
        },
        "provenance": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "author": {"type": "string"},
                "parents": {
                    "type": "array",
                    "description": "Crafts this one was continued or merged from",
                    "items": {"type": "object", "required": ["name", "version", "hash"], "additionalProperties": False, "properties": {"name": NAME, "version": SEMVER, "hash": H}},
                },
                "method": {"type": "string", "description": "e.g. 'lora-sft', 'lora-dpo', 'lora-es', 'recover-dwq', 'merge'"},
                "recipe_hash": {**H, "description": "Hash of the training recipe, so a verifier can rerun it"},
                "data": {"type": "string", "description": "Description of the training data. The data itself stays local."},
                "data_hash": H,
                "tool": {"type": "string", "description": "e.g. 'mlx-recover 0.1.0'"},
            },
        },
        "signature": SIG,
        "ext": EXT,
    },
})

doc("eval_report", "eval report (soma.eval_report/0.1): one suite run against one model endpoint", {
    "type": "object",
    "additionalProperties": False,
    "required": ["schema", "suite", "target", "environment", "metrics", "started_at", "finished_at"],
    "properties": {
        "schema": {"const": "soma.eval_report/0.1"},
        "suite": SUITE,
        "target": {
            "type": "object",
            "required": ["model"],
            "additionalProperties": False,
            "properties": {
                "model": {"type": "string", "description": "Model name as reported by the endpoint"},
                "base_hash": {**H, "description": "Filled in by the harness that served the model"},
                "crafts": {"type": "array", "items": H, "description": "Hashes of mounted crafts; filled in by the harness. Empty or absent = bare base."},
                "sampling": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {"temperature": {"type": "number"}, "seed": {"type": "integer"}, "max_tokens": {"type": "integer"}, "samples": {"type": "integer", "minimum": 1}},
                },
            },
        },
        "environment": {
            "type": "object",
            "required": ["runner", "sandbox"],
            "additionalProperties": False,
            "properties": {
                "runner": {"type": "string", "description": "Runner name and version"},
                "prompt_format": {"type": "string"},
                "os": {"type": "string"},
                "arch": {"type": "string"},
                "hardware": {"type": "string"},
                "tools": {"type": "object", "description": "Toolchain versions, e.g. rustc, cargo, qemu", "additionalProperties": {"type": "string"}},
                "sandbox": SANDBOX,
            },
        },
        "metrics": {**METRICS, "description": "Flat map, higher is better. Nested breakdowns use '/' in the name, e.g. 'pass_rate/compile'."},
        "tasks": {
            "type": "array",
            "description": "Per-task outcomes. Omit when publishing a hidden-split report.",
            "items": {
                "type": "object",
                "required": ["id", "score"],
                "additionalProperties": False,
                "properties": {
                    "id": {"type": "string"},
                    "score": {"type": "number", "minimum": 0, "maximum": 1, "description": "1 = pass, 0 = fail"},
                    "hash": H,
                    "kind": {"type": "string"},
                    "failure": {"type": ["string", "null"]},
                    "duration_s": {"type": "number", "minimum": 0},
                },
            },
        },
        "started_at": TS,
        "finished_at": TS,
        "signature": SIG,
        "ext": EXT,
    },
})

doc("receipt", "receipt.json (soma.receipt/0.1): a gate decision comparing a candidate with its baseline", {
    "type": "object",
    "additionalProperties": False,
    "required": ["schema", "subject", "base", "suite", "attestation", "results", "gate", "issued_at"],
    "properties": {
        "schema": {"const": "soma.receipt/0.1"},
        "subject": SUBJECT,
        "base": BASE,
        "suite": SUITE,
        "attestation": {
            "type": "object",
            "required": ["level", "verifier_id"],
            "additionalProperties": False,
            "properties": {
                "level": {"enum": ["self", "hub", "third_party"], "description": "self = the author's own claim. Only hub and third_party count as verification."},
                "verifier_id": {"type": "string"},
                "sandbox": SANDBOX,
            },
        },
        "results": {
            "type": "object",
            "required": ["primary_metric", "baseline", "candidate"],
            "additionalProperties": False,
            "properties": {
                "primary_metric": {"type": "string"},
                "baseline": {**METRICS, "description": "Same suite, same base, without the subject"},
                "candidate": METRICS,
                "baseline_report": {**H, "description": "Content hash of the baseline eval report"},
                "candidate_report": {**H, "description": "Content hash of the candidate eval report"},
            },
        },
        "gate": {
            "type": "object",
            "required": ["passed", "policy"],
            "additionalProperties": False,
            "properties": {
                "passed": {"type": "boolean"},
                "policy": {
                    "type": "object",
                    "required": ["min_delta", "max_regression"],
                    "additionalProperties": False,
                    "properties": {
                        "min_delta": {"type": "number", "description": "Required gain on primary_metric"},
                        "max_regression": {"type": "number", "minimum": 0, "description": "Largest tolerated drop on any other shared metric"},
                    },
                },
                "reasons": {"type": "array", "items": {"type": "string"}},
            },
        },
        "reproduce": {
            "type": "object",
            "additionalProperties": False,
            "properties": {"command": {"type": "string"}, "eval_repo": {"type": "string"}, "eval_commit": {"type": "string"}},
        },
        "issued_at": TS,
        "signature": SIG,
        "ext": EXT,
    },
})

# ================================================================ v0.2 (draft)
# Every v0.2 schema is its v0.1 schema plus the changes below, so a reader can see that 0.2 only adds.
# CONTRACT.md "v0.2" explains each change; the rule ids in comments are checked by soma_contract.rules
# and soma_core::contract, beyond what JSON Schema can say.
import copy  # noqa: E402

V1 = {k: json.loads((OUT / f"{k}.schema.json").read_text()) for k in ("manifest", "epoch", "craft", "eval_report", "receipt")}
TS2 = {**TS, "pattern": "^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(\\.[0-9]+)?(Z|[+-][0-9]{2}:[0-9]{2})$"}
FAMILY = {**H, "description": "Tree hash of the upstream full-precision release this base was derived from (A1). Bases of one family can share crafts, each use backed by its own receipt."}
BASE2 = copy.deepcopy(BASE)
BASE2["properties"]["family"] = FAMILY
SUITE2 = copy.deepcopy(SUITE)
SUITE2["properties"].update({
    "tier": {"type": "string", "pattern": NAME["pattern"], "description": "B7: nested subsets of one suite id (e.g. smoke, standard, full), each with its own hash"},
    "shard": {
        "type": "object",
        "description": "B8: this report covers one shard of the suite named by hash. Rule shard-range: index < count.",
        "required": ["index", "count"],
        "additionalProperties": False,
        "properties": {"index": {"type": "integer", "minimum": 0}, "count": {"type": "integer", "minimum": 1}},
    },
    "budget": {
        "type": "object",
        "description": "B3: counted budgets, plus the timeout rule for running model-written code",
        "additionalProperties": False,
        "properties": {
            "max_tokens": {"type": "integer", "minimum": 1},
            "max_steps": {"type": "integer", "minimum": 1},
            "max_tool_calls": {"type": "integer", "minimum": 0},
            "timeout_multiple": {"type": "number", "exclusiveMinimum": 0, "description": "Wall-clock limit as a multiple of the reference solution's time on the same machine"},
            "timeout_floor_s": {"type": "number", "minimum": 0},
        },
    },
})
NO_SPEED = "Correctness only (B2): rule no-speed-metric rejects names that measure time, speed or memory; those go under ext."


def v2(kind, title):
    d = copy.deepcopy(V1[kind])
    d.pop("$schema"), d.pop("$id"), d.pop("title")
    d["properties"]["schema"] = {"const": f"soma.{kind}/0.2"}
    for k, v in d["properties"].items():
        if v == TS:
            d["properties"][k] = TS2
    return d


def put(kind, title, d):
    doc(kind, title, d, version="0.2")


# manifest: only the version and the stricter timestamp.
put("manifest", "manifest.toml (soma.manifest/0.2)", v2("manifest", ""))

# epoch: the spine names its family; a craft mounted on a compatible base names its receipt (A1).
e = v2("epoch", "")
e["properties"]["spine"] = BASE2
e["properties"]["crafts"]["items"]["properties"]["receipt"] = {
    **H, "description": "A1: content hash of the passing receipt that lets this craft mount on this spine when the spine is not the craft's own base. The same receipt is listed under receipts."}
put("epoch", "epochs/epoch_NNNN.toml (soma.epoch/0.2)", e)

# craft: organ kind, family + compatible bases, rebase provenance.
c = v2("craft", "")
c["properties"]["kind"] = {"enum": ["lora", "organ", "egm_solver", "ssm_memory", "other"],
                           "description": "Loaders must support 'lora'. 'organ' is an energy model that runs beside the LLM and settles its answers (Zebra --organ); others are optional."}
c["properties"]["base"] = BASE2
c["allOf"].append({"if": {"properties": {"kind": {"const": "organ"}}}, "then": {"required": ["organ", "runtime"]}})
c["properties"]["organ"] = {
    "type": "object",
    "description": "Required when kind = 'organ'. Rules organ-weights (weights is a .gguf listed in files with role weights) and organ-kind (only organ crafts have this table).",
    "required": ["name", "format", "architecture", "weights", "verifier"],
    "additionalProperties": False,
    "properties": {
        "name": {**NAME, "description": "Organ id the runtime knows, e.g. 'struct_layout' (zebra serve --organ NAME=PATH)"},
        "format": {"const": "gguf"},
        "architecture": {"enum": ["egm"], "description": "general.architecture inside the GGUF file"},
        "weights": {"type": "string", "description": "Path of the organ file, listed in files"},
        "verifier": {"type": "string", "description": "The hard verifier the runtime checks settled answers with, e.g. 'repr_c_layout'. An organ never ships its own verifier."},
        "domains": {"type": "array", "items": {"type": "string"}},
        "settle": {"type": "object", "description": "Runtime settings for settling (restarts, steps); readers ignore keys they do not know"},
    },
}
c["properties"]["compatible"] = {
    "type": "array",
    "description": "A1: other members of base.family the author claims this craft works on. A claim, not a receipt: mounting on one needs a passing receipt measured on that hash. Rule compatible-distinct: no entry repeats base.hash or another entry.",
    "items": {"type": "object", "required": ["hash"], "additionalProperties": False,
              "properties": {"hash": H, "model_id": {"type": "string"}, "quantization": {"type": "string"}}},
}
c["dependentRequired"] = {"compatible": ["base"]}
ad = c["properties"]["adapter"]
ad["description"] = ("Required when kind = 'lora'. The delta is y = W x + s * B (A x) with s = alpha / rank, or alpha / sqrt(rank) when "
                     "scaling = 'rslora'. Plain LoRA only: DoRA and other variants are new kinds. Rule lora-targets: every target_modules "
                     "entry ends in one of the seven projections q_proj k_proj v_proj o_proj gate_proj up_proj down_proj (no lm_head, "
                     "no embeddings), so any runtime can serve it with prompt logprobs on.")
ad["properties"]["alpha"] = {"type": "number", "description": "Scale numerator: s = alpha / rank (mlx-lm's 'scale' times rank)"}
ad["properties"]["scaling"] = {"enum": ["standard", "rslora"], "default": "standard"}
ad["properties"]["expert_layout"] = {"enum": ["per-expert", "fused"],
                                     "description": "MoE expert LoRA only: one 2D A/B pair per expert, or one 3D tensor per projection with the expert index first"}
prov = c["properties"]["provenance"]["properties"]
prov["method"]["description"] += "; 'rebase' or 'retrain' for a craft moved to a new base (A3). Rules: rebase-source (rebase needs rebased_from, on a different base), merge-parents (merge needs two or more parents)."
prov["rebased_from"] = {"type": "object", "required": ["craft", "base"], "additionalProperties": False,
                        "properties": {"craft": {**H, "description": "The craft on the old base"}, "base": {**H, "description": "The old base hash"}}}
put("craft", "<name>.craft/craft.toml (soma.craft/0.2)", c)

# base.toml (A2): new document.
put("base", "base.toml (soma.base/0.2): a base model's lineage, next to its weights and outside their tree hash", {
    "type": "object",
    "additionalProperties": False,
    "required": ["schema", "model_id", "hash", "family", "method"],
    "allOf": [
        {"if": {"not": {"properties": {"method": {"const": "upstream"}}}}, "then": {"required": ["parent"]}},
        {"if": {"properties": {"method": {"enum": ["merge", "fuse"]}}}, "then": {"required": ["absorbed", "recipe_hash"]}},
        {"if": {"properties": {"method": {"const": "quantize"}}}, "then": {"not": {"required": ["absorbed"]}}},
    ],
    "properties": {
        "schema": {"const": "soma.base/0.2"},
        "model_id": {"type": "string"},
        "hash": {**H, "description": "Tree hash of this base's weights (base.toml itself excluded)"},
        "family": FAMILY,
        "method": {"enum": ["upstream", "merge", "fuse", "distill", "retrain", "quantize"],
                   "description": "upstream = an original release (no parent). quantize keeps the family and absorbs nothing."},
        "quantization": {"type": "string"},
        "recipe_hash": H,
        "created_at": TS2,
        "license": {"type": "string", "description": "SPDX identifier"},
        "parent": {"type": "object", "required": ["model_id", "hash"], "additionalProperties": False,
                   "description": "Rule base-parent: a base is not its own parent",
                   "properties": {"model_id": {"type": "string"}, "hash": H, "family": FAMILY}},
        "absorbed": {
            "type": "array",
            "minItems": 1,
            "description": "Every craft folded into the weights, with the hub receipts that qualified it. Rule absorbed-unique: no craft hash twice.",
            "items": {"type": "object", "required": ["name", "version", "hash", "receipts"], "additionalProperties": False,
                      "properties": {"name": NAME, "version": SEMVER, "hash": H, "receipts": {"type": "array", "minItems": 1, "items": H}}},
        },
        "signature": SIG,
        "ext": EXT,
    },
})

# eval report: tier, shard, budgets; metrics are correctness only.
r = v2("eval_report", "")
r["properties"]["suite"] = SUITE2
r["properties"]["metrics"]["description"] += " " + NO_SPEED
r["properties"]["tasks"]["items"]["properties"]["failure"]["description"] = "Why the task failed; 'timeout' is the model's failure, not the run's (B3)"
put("eval_report", "eval report (soma.eval_report/0.2): one suite run (or one shard) against one model endpoint", r)

# receipt: paired test, hub attestation.
rc = v2("receipt", "")
rc["properties"]["base"] = BASE2
rc["properties"]["suite"] = SUITE2
rc["properties"]["results"]["properties"]["baseline"]["description"] += ". " + NO_SPEED
g = rc["properties"]["gate"]
g["description"] = "Rule gate-consistent: passed = true needs the numbers to satisfy policy (the v0.1 rule) and, when present, the paired test."
g["properties"]["paired"] = {
    "type": "object",
    "description": "B6: one-sided exact sign test over tasks scored by both runs. wins = candidate passed and baseline failed, losses = the reverse. "
                   "p_value = P(X >= wins), X ~ Binomial(wins + losses, 1/2). Rule paired-pvalue: p_value matches that within 1e-9. "
                   "Rule paired-gate: passed = true needs p_value <= alpha.",
    "required": ["test", "wins", "losses", "ties", "p_value", "alpha"],
    "additionalProperties": False,
    "properties": {
        "test": {"const": "sign-exact"},
        "wins": {"type": "integer", "minimum": 0},
        "losses": {"type": "integer", "minimum": 0},
        "ties": {"type": "integer", "minimum": 0},
        "p_value": {"type": "number", "minimum": 0, "maximum": 1},
        "alpha": {"type": "number", "exclusiveMinimum": 0, "maximum": 0.5},
    },
}
att = rc["properties"]["attestation"]
att["allOf"] = [{"if": {"properties": {"level": {"const": "hub"}}}, "then": {"required": ["hub"]}}]
att["properties"]["hub"] = {
    "type": "object",
    "description": "Hub attestation (CONTRACT.md 'Community sharing' and C). Required when level = 'hub'; such a receipt must also be signed. "
                   "Rules: hub-hidden (role hidden needs suite.visibility hidden), reproduce-tolerance, reproduce-gate.",
    "required": ["id", "role", "reproduced"],
    "additionalProperties": False,
    "properties": {
        "id": {"type": "string", "description": "The hub's id, as in its hub.json"},
        "role": {"enum": ["public", "hidden", "regression"]},
        "channel": {"enum": ["canary", "beta", "stable"]},
        "k": {"type": "number", "exclusiveMinimum": 0, "default": 2, "description": "B5: standard errors of tolerance"},
        "reproduced": {
            "type": "array",
            "description": "Each author claim the hub compared. tolerance = max(k * sqrt(p (1 - p) / n), 1 / n) with p = measured (B5); "
                           "agrees = |claimed - measured| <= tolerance. Any disagreement fails the gate.",
            "items": {"type": "object", "required": ["claim", "metric", "claimed", "measured", "n", "tolerance", "agrees"], "additionalProperties": False,
                      "properties": {
                          "claim": {**H, "description": "Content hash of the author's receipt"},
                          "metric": {"type": "string"},
                          "claimed": {"type": "number"},
                          "measured": {"type": "number", "minimum": 0, "maximum": 1},
                          "n": {"type": "integer", "minimum": 1, "description": "Tasks behind measured"},
                          "tolerance": {"type": "number", "minimum": 0},
                          "agrees": {"type": "boolean"},
                      }},
        },
    },
}
rc["allOf"] = [{"if": {"properties": {"attestation": {"properties": {"level": {"const": "hub"}}}}}, "then": {"required": ["signature"]}}]
put("receipt", "receipt.json (soma.receipt/0.2): a gate decision comparing a candidate with its baseline", rc)

# ================================================================ v0.3 (draft)
# Weights inside .soma (docs/soma-weights-v0.3-proposal.md, CONTRACT.md "v0.3 draft"). Every schema that
# exists in v0.2 is that schema plus the changes below; soma.egm and soma.weights are new documents.
V2 = {k: json.loads((OUT / "v0.2" / f"{k}.schema.json").read_text()) for k in ("manifest", "epoch", "craft", "eval_report", "receipt", "base")}
IDENT = {"type": "string", "pattern": "^[A-Za-z][A-Za-z0-9_]{0,63}$"}
TENSOR = {"type": "string", "pattern": "^[A-Za-z0-9_][A-Za-z0-9_./-]{0,255}$"}


def v3(kind):
    d = copy.deepcopy(V2[kind])
    d.pop("$schema"), d.pop("$id"), d.pop("title")
    d["properties"]["schema"] = {"const": f"soma.{kind}/0.3"}
    return d


def put3(kind, title, d):
    doc(kind, title, d, version="0.3")


put3("manifest", "manifest.toml (soma.manifest/0.3)", v3("manifest"))
put3("eval_report", "eval report (soma.eval_report/0.3): one suite run (or one shard) against one model endpoint", v3("eval_report"))
put3("receipt", "receipt.json (soma.receipt/0.3): a gate decision comparing a candidate with its baseline", v3("receipt"))

# epoch: the spine may be packed inside the bundle.
e3 = v3("epoch")
e3["properties"]["spine"]["properties"]["path"] = {
    "type": "string",
    "description": "Folder of the spine's weights inside the bundle, relative to its root (e.g. weights/qwen3-0.6b-fnords). Absent: the spine "
                   "lives outside the bundle and is found by hash, as in 0.2. Rule spine-path: relative, no '..' or empty parts."}
put3("epoch", "epochs/epoch_NNNN.toml (soma.epoch/0.3)", e3)

# craft: organs may be .egm.safetensors; the predictor kind is reserved for a world model.
c3 = v3("craft")
c3["properties"]["kind"] = {"enum": ["lora", "organ", "predictor", "egm_solver", "ssm_memory", "other"],
                            "description": "Loaders must support 'lora'. 'organ' is an energy model that runs beside the LLM and settles its answers. "
                                           "'predictor' is reserved for a world model (it names a [runtime]; its own table is not specified yet)."}
c3["allOf"].append({"if": {"properties": {"kind": {"const": "predictor"}}}, "then": {"required": ["runtime"]}})
o3 = c3["properties"]["organ"]
o3["description"] = ("Required when kind = 'organ'. Rules organ-weights (weights is listed in files with role weights and its name ends in "
                     ".gguf for format gguf, .egm.safetensors for format egm-safetensors) and organ-kind (only organ crafts have this table).")
o3["properties"]["format"] = {"enum": ["gguf", "egm-safetensors"],
                              "description": "egm-safetensors: a safetensors file of full-precision tensors whose __metadata__.egm is a soma.egm document. "
                                             "It is the file a trainer reads and writes, so the organ needs no export step. gguf: as in 0.2."}
o3["properties"]["architecture"]["description"] = "general.architecture inside a GGUF organ; 'egm' for both formats"
put3("craft", "<name>.craft/craft.toml (soma.craft/0.3)", c3)

# base.toml: where the full-precision release named by family can be fetched.
b3 = v3("base")
b3["properties"]["masters"] = {
    "type": "array",
    "minItems": 1,
    "description": "Where the full-precision weights named by family can be fetched. Hints only: what is fetched must tree-hash to family.",
    "items": {"type": "object", "required": ["uri"], "additionalProperties": False,
              "properties": {"uri": {"type": "string"}, "revision": {"type": "string"}}},
}
put3("base", "base.toml (soma.base/0.3): a base model's lineage, next to its weights and outside their tree hash", b3)

# soma.egm: the graph document inside an .egm.safetensors file (its __metadata__.egm string).
put3("egm", "soma.egm/0.3: the graph of an Equilibrium Graph Machine, stored in the metadata of its .egm.safetensors file", {
    "type": "object",
    "additionalProperties": False,
    "required": ["schema", "task", "topology", "nodes", "factors", "settle", "verifier", "precision"],
    "properties": {
        "schema": {"const": "soma.egm/0.3"},
        "task": {**NAME, "description": "What the graph models; a runtime uses it to pick its implementation, e.g. 'struct_layout'"},
        "topology": {"type": "string", "description": "How instances are wired: 'chain', 'tree', 'grid', 'general'"},
        "nodes": {
            "type": "array",
            "minItems": 1,
            "description": "Node types. Rule egm-ports: type names are unique.",
            "items": {"type": "object", "required": ["type", "space", "dim"], "additionalProperties": False,
                      "properties": {
                          "type": IDENT,
                          "space": {"enum": ["real", "categorical"]},
                          "dim": {"type": "integer", "minimum": 1, "description": "Vector size (real) or number of classes (categorical)"},
                          "activation": {"type": "string"},
                          "unit": {"type": "string"},
                      }},
        },
        "factors": {
            "type": "array",
            "minItems": 1,
            "description": "Factor types. A tensor's first axis runs over the 'count' instances of its factor type, so every place the type "
                           "appears in a graph shares the same weights. Rule egm-ports: factor types are unique, every port's node is a declared "
                           "node type, the first port (the source) reads no tensor and every later port names a weight, and no tensor is named twice.",
            "items": {"type": "object", "required": ["type", "count", "energy", "ports"], "additionalProperties": False,
                      "properties": {
                          "type": IDENT,
                          "index": {"type": "array", "items": {"type": "string"}, "description": "The vocabularies whose product numbers the instances"},
                          "count": {"type": "integer", "minimum": 1},
                          "energy": {**NAME, "description": "The energy function, by a name the runtime implements, e.g. 'pc_affine': "
                                                             "1/2 |x_port - W act(x_source) - b|^2 summed over the ports after the first"},
                          "ports": {"type": "array", "minItems": 2,
                                    "items": {"type": "object", "required": ["name", "node"], "additionalProperties": False,
                                              "properties": {"name": IDENT, "node": IDENT, "weight": TENSOR, "bias": TENSOR}}},
                      }},
        },
        "settle": {"type": "object", "description": "How a runtime reaches the energy minimum and searches free variables, by method names it implements. "
                                                     "Data, never code; readers ignore keys they do not know."},
        "verifier": {"type": "object", "required": ["id"], "additionalProperties": False,
                     "description": "The hard rule checker the runtime owns. A file never ships one.",
                     "properties": {"id": {"type": "string"}}},
        "vocab": {"type": "object", "description": "The names behind categorical values and factor indexes"},
        "precision": {
            "type": "object",
            "required": ["role", "dtype"],
            "additionalProperties": False,
            "description": "master: the full-precision tensors training reads and writes. runtime: a smaller copy derived from a master, which it names.",
            "allOf": [{"if": {"properties": {"role": {"const": "runtime"}}}, "then": {"required": ["master"]}}],
            "properties": {"role": {"enum": ["master", "runtime"]}, "dtype": {"type": "string"},
                           "master": {**H, "description": "File hash of the master this copy was derived from"}},
        },
        "train": {"type": "object", "description": "How the weights were learned, enough to continue: free-form, with 'history' as a list of training runs"},
        "receipt": {**METRICS, "description": "What the writer measured. A claim, like a self receipt."},
        "ext": EXT,
    },
})

# soma.weights: weights.toml, a per-tensor index beside a base's shards.
put3("weights", "weights.toml (soma.weights/0.3): a per-tensor index of a base model's shards, outside their tree hash", {
    "type": "object",
    "additionalProperties": False,
    "required": ["schema", "base", "tensors"],
    "properties": {
        "schema": {"const": "soma.weights/0.3"},
        "base": {**H, "description": "Tree hash of the weights this index describes ([base].hash)"},
        "family": FAMILY,
        "calibration": {"type": "object", "additionalProperties": False,
                        "description": "The data the quantizer measured sensitivity on",
                        "properties": {"data_hash": H, "tokens": {"type": "integer", "minimum": 1}, "note": {"type": "string"}}},
        "tensors": {
            "type": "array",
            "minItems": 1,
            "description": "Rule weights-unique: no tensor name twice. Rule weights-ranges: byte ranges inside one shard do not overlap.",
            "items": {"type": "object", "required": ["name", "shard", "offset", "size", "hash", "scheme"], "additionalProperties": False,
                      "properties": {
                          "name": TENSOR,
                          "shard": {"type": "string", "description": "File name of the safetensors shard, relative to the weights folder"},
                          "offset": {"type": "integer", "minimum": 0, "description": "Byte offset of the tensor's data in the shard file"},
                          "size": {"type": "integer", "minimum": 1, "description": "Bytes"},
                          "hash": {**H, "description": "BLAKE3 of those bytes, so a reader can verify each tensor as it arrives"},
                          "scheme": {"type": "string", "description": "How the values are stored: 'f32', 'bf16', 'f16', 'fp8', 'affine' (MLX packed "
                                                                       "integers with scales and biases), 'gguf:<type>', ..."},
                          "bits": {"type": "integer", "minimum": 1, "maximum": 64},
                          "group": {"type": "integer", "minimum": 1, "description": "Affine group size"},
                          "part_of": {**TENSOR, "description": "For a companion tensor (scales, biases): the weight it belongs to"},
                          "master": {**H, "description": "Hash of the same tensor's bytes in the full-precision release named by family"},
                          "sensitivity": {"type": "number", "description": "What the quantizer measured for this tensor; higher means more damage when coarsened"},
                          "kl": {"type": "number", "minimum": 0, "description": "Output KL divergence against the master attributed to this tensor, if measured"},
                      }},
        },
        "ext": EXT,
    },
})

print("wrote", sorted(str(p.relative_to(OUT)) for p in OUT.rglob("*.json")))
