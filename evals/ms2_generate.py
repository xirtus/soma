#!/usr/bin/env python3
"""M-S2 Disagreement Organ: remote generation + h_mid tap and logit-lens data.

This file is deliberately self-contained (torch/transformers + stdlib) so it can
be uploaded to a GPU runtime without the Soma repo. The deterministic prompt and
verification are handled by the local ``ms1_spine_error_atlas.py`` tool.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import re
import time
from collections import defaultdict

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


TOKEN_KINDS = ("keyword", "identifier", "number", "string", "punctuation",
               "whitespace", "text", "other")
RUST_KEYWORDS = {
    "as", "async", "await", "break", "const", "continue", "crate", "dyn",
    "else", "enum", "extern", "false", "fn", "for", "if", "impl", "in",
    "let", "loop", "match", "mod", "move", "mut", "pub", "ref", "return",
    "self", "Self", "static", "struct", "super", "trait", "true", "type",
    "unsafe", "use", "where", "while", "abstract", "become", "box", "do",
    "final", "macro", "override", "priv", "typeof", "unsized", "virtual",
    "yield", "try",
}
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NUMBER = re.compile(r"(?:0[xX][0-9a-fA-F_]+|0[bB][01_]+|0[oO][0-7_]+|[0-9][0-9_]*(?:\.[0-9_]+)?)(?:[iuf](?:8|16|32|64|128|size))?")
_PUNCT = re.compile(r"[{}()\[\]<>.,;:!?+\-*/%&|^=~@#$?'\"`\\]+")
_STRING = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')


def token_kind(piece: str) -> str:
    """A deterministic, human-readable token taxonomy for the atlas."""
    text = piece.strip()
    if not text:
        return "whitespace"
    if text in RUST_KEYWORDS:
        return "keyword"
    if _NUMBER.fullmatch(text):
        return "number"
    if _STRING.fullmatch(text):
        return "string"
    if _IDENT.fullmatch(text):
        return "identifier"
    if _PUNCT.fullmatch(text):
        return "punctuation"
    if any(ch.isalnum() for ch in text):
        return "text"
    return "other"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def model_fingerprint(root: pathlib.Path) -> dict:
    """Stable model-directory fingerprint; large shards use size + edges."""
    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            p = pathlib.Path(dirpath) / name
            rel = str(p.relative_to(root))
            if rel.startswith(".cache/huggingface/"):
                continue
            st = p.stat()
            if st.st_size <= 16 * 1024 * 1024:
                entry = {"path": rel, "bytes": st.st_size, "sha256": sha256_file(p)}
            else:
                h = hashlib.sha256()
                h.update(str(st.st_size).encode())
                with p.open("rb") as f:
                    h.update(f.read(1024 * 1024))
                    f.seek(max(0, st.st_size - 1024 * 1024))
                    h.update(f.read(1024 * 1024))
                entry = {"path": rel, "bytes": st.st_size, "sha256": h.hexdigest()}
            files.append(entry)
    payload = json.dumps(files, sort_keys=True, ensure_ascii=False).encode()
    return {
        "root": str(root),
        "file_count": len(files),
        "total_bytes": sum(x["bytes"] for x in files),
        "fingerprint_sha256": hashlib.sha256(payload).hexdigest(),
        "files": files,
    }


def jsd_vectors(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Symmetric Jensen-Shannon divergence in [0,1] for two [N,V] logits."""
    log_p = F.log_softmax(a.float(), dim=-1)
    log_q = F.log_softmax(b.float(), dim=-1)
    p = log_p.exp()
    q = log_q.exp()
    log_m = torch.logsumexp(torch.stack([log_p, log_q], dim=0), dim=0) - math.log(2.0)
    kl_pm = torch.where(p > 0, p * (log_p - log_m), torch.zeros_like(p)).sum(dim=-1)
    kl_qm = torch.where(q > 0, q * (log_q - log_m), torch.zeros_like(q)).sum(dim=-1)
    return (0.5 * (kl_pm + kl_qm) / math.log(2.0)).clamp(0.0, 1.0)


def _select_positions(kinds: list[str], per_type: int) -> dict[str, list[int]]:
    by_type: dict[str, list[int]] = defaultdict(list)
    for pos, kind in enumerate(kinds):
        by_type[kind].append(pos)
    out: dict[str, list[int]] = {}
    for kind, positions in sorted(by_type.items()):
        if len(positions) <= per_type:
            out[kind] = positions
        elif per_type <= 1:
            out[kind] = [positions[0]]
        else:
            # evenly spaced, including both ends; deterministic
            picks = sorted({round(i * (len(positions) - 1) / (per_type - 1))
                            for i in range(per_type)})
            out[kind] = [positions[i] for i in picks]
    return out


def _load(args):
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=False,
    )
    model.eval()
    return tok, model


def _prompt(tokenizer, messages) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
        )
    except TypeError:
        # Older templates do not know enable_thinking; record it in the result.
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def _features(model, full_ids: torch.Tensor, output_ids: list[int], output_texts: list[str],
              per_type: int) -> tuple[dict, list[dict], dict]:
    """Compute all-layer logit-lens JSD plus a mid-layer residual tap."""
    selected = _select_positions([token_kind(x) for x in output_texts], per_type)
    if not selected:
        return selected, [], {}
    positions = sorted({p for ps in selected.values() for p in ps})
    pos_to_sel = {p: i for i, p in enumerate(positions)}
    prompt_len = full_ids.shape[1] - len(output_ids)
    abs_positions = torch.tensor([prompt_len + p for p in positions], device=full_ids.device)

    backbone = getattr(model, "model", model)
    norm = getattr(backbone, "norm", None)
    if norm is None:
        norm = getattr(getattr(backbone, "model", None), "norm", None)
    output_emb = model.get_output_embeddings()
    if output_emb is None:
        output_emb = getattr(model, "lm_head", None)
    if norm is None or output_emb is None:
        raise RuntimeError("cannot resolve final norm / lm_head for logit lens")

    # Use layer hooks instead of ``output_hidden_states=True``.  The latter
    # retains every layer's full sequence and OOMs a 14B BF16 spine on long
    # prompts.  We only retain the selected positions and the two mid-tap
    # vectors, so the forward peak is much smaller while the logit lens remains
    # exactly the selected-layer lens.
    layers = getattr(backbone, "layers", None)
    if layers is None:
        layers = getattr(getattr(backbone, "model", None), "layers", None)
    if layers is None or len(layers) == 0:
        raise RuntimeError("cannot resolve decoder layers for the residual tap")
    n_layers = len(layers)
    mid_layer_1based = max(1, n_layers // 2)
    mid_hook_idx = mid_layer_1based - 1
    selected_by_layer: list[torch.Tensor | None] = [None] * n_layers
    mid_state: dict[str, torch.Tensor | int] = {}
    handles = []

    def _make_hook(idx: int):
        def _hook(_module, _args, output):
            out = output[0] if isinstance(output, (tuple, list)) else output
            if not isinstance(out, torch.Tensor):
                return
            selected_by_layer[idx] = out[0, abs_positions, :].detach().to("cpu")
            if idx == mid_hook_idx:
                mid_state["mid_layer"] = mid_layer_1based
                mid_state["hidden_size"] = int(out.shape[-1])
                mid_state["prompt"] = out[0, prompt_len - 1, :].detach().float().cpu()
                if out.shape[1] > prompt_len:
                    mid_state["output"] = out[0, prompt_len:, :].detach().float().mean(dim=0).cpu()
                else:
                    mid_state["output"] = torch.zeros(out.shape[-1], dtype=torch.float32)
        return _hook

    for idx, layer in enumerate(layers):
        handles.append(layer.register_forward_hook(_make_hook(idx)))
    try:
        with torch.no_grad():
            torch.cuda.empty_cache()
            base = backbone(input_ids=full_ids, use_cache=False, return_dict=True)
            del base
    finally:
        for h in handles:
            h.remove()
    if not mid_state or any(selected_by_layer[i] is None for i in range(n_layers)):
        raise RuntimeError("residual tap hooks did not capture every decoder layer")
    mid_size = int(mid_state["hidden_size"])
    prompt_vec = mid_state["prompt"].float()
    output_vec = mid_state["output"].float()
    tap = {
        "mid_layer": int(mid_state["mid_layer"]),
        "hidden_size": mid_size,
        "h_mid_prompt": [round(float(x), 7) for x in prompt_vec.tolist()],
        "h_mid_output_mean": [round(float(x), 7) for x in output_vec.tolist()],
    }
    with torch.no_grad():
        def lens(h: torch.Tensor) -> torch.Tensor:
            # The hook captured only the selected positions: [P, D], not the
            # full batch/sequence tensor.  norm/lm_head accept that 2-D shape,
            # and jsd_vectors accepts the resulting [P, V] logits.
            y = h.to(full_ids.device, dtype=torch.bfloat16)
            y = norm(y)
            return output_emb(y).float()
        final = lens(selected_by_layer[-1])
        layer_jsd = []
        for h in selected_by_layer:
            layer_jsd.append(jsd_vectors(lens(h), final))
        # layer_jsd is [layers, positions].
        layer_jsd = torch.stack(layer_jsd)

    records = []
    for kind, ps in selected.items():
        idx = torch.tensor([pos_to_sel[p] for p in ps], device=full_ids.device)
        for li in range(layer_jsd.shape[0]):
            vals = layer_jsd[li, idx]
            vals_sorted, _ = torch.sort(vals)
            n = int(vals.numel())
            p90_idx = min(n - 1, max(0, math.ceil(0.9 * n) - 1))
            records.append({
                "layer": li + 1,
                "token_type": kind,
                "token_count": n,
                "mean_jsd": float(vals.mean().item()),
                "max_jsd": float(vals.max().item()),
                "p90_jsd": float(vals_sorted[p90_idx].item()),
            })
    return selected, records, tap


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--model-revision", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-type", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    requests = []
    with open(args.requests) as f:
        for line in f:
            if line.strip():
                requests.append(json.loads(line))

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                pass
    if args.limit:
        requests = requests[:args.limit]

    tok, model = _load(args)
    fp = model_fingerprint(pathlib.Path(args.model_dir))
    config_sha = sha256_file(pathlib.Path(args.model_dir) / "config.json")
    tokenizer_config_sha = sha256_file(pathlib.Path(args.model_dir) / "tokenizer_config.json")
    generation_config_sha = sha256_file(pathlib.Path(args.model_dir) / "generation_config.json") if (pathlib.Path(args.model_dir) / "generation_config.json").exists() else None
    model_max = int(getattr(model.config, "max_position_embeddings", 32768))
    print(f"MODEL {args.model_name} {args.model_revision} fp={fp['fingerprint_sha256']} files={fp['file_count']} bytes={fp['total_bytes']} max_pos={model_max}", flush=True)

    with out_path.open("a") as fout:
        for i, req in enumerate(requests, 1):
            if req["id"] in done:
                print(f"SKIP {i}/{len(requests)} {req['id']}", flush=True)
                continue
            t0 = time.monotonic()
            prompt_text = _prompt(tok, req["messages"])
            inputs = tok(prompt_text, return_tensors="pt")
            input_ids = inputs["input_ids"].to("cuda")
            prompt_tokens = int(input_ids.shape[1])
            max_new = min(args.max_new_tokens, max(1, model_max - prompt_tokens - 1))
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)
            tic = time.monotonic()
            with torch.no_grad():
                generated = model.generate(
                    input_ids=input_ids,
                    attention_mask=inputs["attention_mask"].to("cuda"),
                    max_new_tokens=max_new,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
                )
            gen_s = time.monotonic() - tic
            output_ids = generated[0, prompt_tokens:].tolist()
            output_text = tok.decode(output_ids, skip_special_tokens=True)
            pieces = [tok.decode([int(tid)], skip_special_tokens=False) for tid in output_ids]
            tic = time.monotonic()
            selected, features, tap = _features(model, generated, output_ids, pieces, args.per_type)
            feature_s = time.monotonic() - tic
            token_total = sum(x["token_count"] for x in features)
            jsd_token_mean = (
                sum(x["mean_jsd"] * x["token_count"] for x in features) / token_total
                if token_total else 0.0
            )
            rec = {
                "schema": "soma.ms2.generation/0.1",
                "id": req["id"],
                "split": req.get("split"),
                "domain": req.get("domain"),
                "kind": req.get("kind"),
                "family": req.get("family"),
                "messages_sha256": req.get("messages_sha256"),
                "model": args.model_name,
                "model_dir": args.model_dir,
                "model_revision": args.model_revision,
                "model_fingerprint_sha256": fp["fingerprint_sha256"],
                "model_file_count": fp["file_count"],
                "model_bytes": fp["total_bytes"],
                "config_sha256": config_sha,
                "tokenizer_config_sha256": tokenizer_config_sha,
                "generation_config_sha256": generation_config_sha,
                "thinking_enabled": False,
                "seed": args.seed,
                "max_new_tokens": args.max_new_tokens,
                "prompt_tokens": prompt_tokens,
                "generated_tokens": len(output_ids),
                "prompt_truncated": False,
                "output_text": output_text,
                "output_ids": output_ids,
                "output_token_types": {
                    k: sum(1 for p in pieces if token_kind(p) == k) for k in TOKEN_KINDS
                },
                "selected_positions": selected,
                "features": features,
                "jsd_token_mean": jsd_token_mean,
                **tap,
                "gpu": torch.cuda.get_device_name(0),
                "generated_s": round(gen_s, 3),
                "feature_s": round(feature_s, 3),
                "elapsed_s": round(time.monotonic() - t0, 3),
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            os.fsync(fout.fileno())
            print(f"DONE {i}/{len(requests)} {req['id']} prompt={prompt_tokens} out={len(output_ids)} gen={gen_s:.1f}s feat={feature_s:.1f}s", flush=True)


if __name__ == "__main__":
    main()
