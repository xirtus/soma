# SPDX-License-Identifier: Apache-2.0
"""Writes soma_contract/schemas/*.schema.json. The JSON files are the frozen contract; this script only keeps
their shared pieces (hash, timestamp, base, signature) identical. Run from packages/soma-contract."""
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


def doc(id_, title, body):
    d = {"$schema": "https://json-schema.org/draft/2020-12/schema", "$id": f"https://github.com/xirtus/soma/contract/v0.1/{id_}.schema.json", "title": title}
    d.update(body)
    (OUT / f"{id_}.schema.json").write_text(json.dumps(d, indent=2) + "\n")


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
print("wrote", sorted(p.name for p in OUT.glob("*.json")))
