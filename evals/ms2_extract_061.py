#!/usr/bin/env python3
"""Extract M-S2 features for sealed 061 Qwen2.5 outputs (no regeneration).

The 061 panel has 24 Rust tasks x 2 matched prompt arms (focus, repair) with
sealed labels.  We replay the exact prompts and generated token ids through the
same pinned Qwen2.5-Coder-14B checkpoint, collecting the mid-layer residual tap
and logit-lens Jensen-Shannon features.  No 061 label is used during feature
extraction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import ms2_generate as gen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--model-revision", required=True)
    ap.add_argument("--per-type", type=int, default=8)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=False
    )
    model.eval()
    fp = gen.model_fingerprint(pathlib.Path(args.model_dir))
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                pass
    with out.open("a") as f:
        for n, line in enumerate(pathlib.Path(args.requests).read_text().splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row["id"] in done:
                continue
            prompt = tok.apply_chat_template(
                row["messages"], add_generation_prompt=True, tokenize=False
            )
            prompt_ids = tok(prompt, add_special_tokens=False).input_ids
            output_ids = [int(x) for x in row["output_ids"]]
            full_ids = torch.tensor([prompt_ids + output_ids], dtype=torch.long, device="cuda")
            pieces = [tok.decode([tid], skip_special_tokens=False) for tid in output_ids]
            selected, features, tap = gen._features(
                model, full_ids, output_ids, pieces, args.per_type
            )
            token_total = sum(x["token_count"] for x in features)
            jsd_token_mean = (
                sum(x["mean_jsd"] * x["token_count"] for x in features) / token_total
                if token_total else 0.0
            )
            rec = {
                "schema": "soma.ms2.generation/0.1",
                "id": row["id"],
                "task_id": row.get("task_id"),
                "arm": row.get("arm"),
                "split": row.get("split"),
                "domain": row.get("domain"),
                "role": row.get("role"),
                "messages_sha256": hashlib.sha256(
                    json.dumps(row["messages"], sort_keys=True).encode()
                ).hexdigest(),
                "model": args.model_name,
                "model_dir": args.model_dir,
                "model_revision": args.model_revision,
                "model_fingerprint_sha256": fp["fingerprint_sha256"],
                "model_file_count": fp["file_count"],
                "model_bytes": fp["total_bytes"],
                "source_result": row.get("source_result"),
                "prompt_tokens": len(prompt_ids),
                "expected_prompt_tokens": row.get("expected_prompt_tokens"),
                "prompt_token_match": len(prompt_ids) == int(row.get("expected_prompt_tokens", -1)),
                "generated_tokens": len(output_ids),
                "output_text": row["output_text"],
                "output_ids": output_ids,
                "output_token_types": {
                    k: sum(1 for p in pieces if gen.token_kind(p) == k)
                    for k in gen.TOKEN_KINDS
                },
                "selected_positions": selected,
                "features": features,
                "jsd_token_mean": jsd_token_mean,
                **tap,
                "gpu": torch.cuda.get_device_name(0),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(
                f"DONE {n}/{len(done)+1} {row['id']} prompt={len(prompt_ids)} "
                f"expected={row.get('expected_prompt_tokens')} out={len(output_ids)} "
                f"match={rec['prompt_token_match']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
