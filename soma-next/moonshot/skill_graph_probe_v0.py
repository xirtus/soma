#!/usr/bin/env python3
"""skill_graph_probe_v0.py — first shot at the Autocatalytic Skill Graph.

Question: do v4.7 skill cartridges have causal, pairwise zero-shot transfer?

For each prior skill A, mount only A's 1.5B cartridge (at its assigned
per-skill DoRA alpha from the v4.7 map) on the same Q4_1/O(1)-KV 1.5B host,
then evaluate every *other* skill B on its 10-task panel.  This is an
exploratory adjacency matrix, not yet the full "tuition" experiment (which
requires re-training B with and without A).  A positive off-diagonal edge means
the A delta helps B without any B-specific training.  Reciprocal positive
edges are candidate two-cycles for the next, more expensive teaching-gain run.

Writes /tmp/skill_graph_v0_results.json.  Run with --bo4 only for follow-up
candidate edges; the all-pairs first pass uses deterministic greedy decoding.
"""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import O1MaskWrapper, quantize_spine_asym_4bit_inplace  # noqa: E402
from experiment_wave127_ternary_batched_15skill_cascade import pack_ternary_bytes  # noqa: E402
from experiment_wave295_soma_v47_ternary_44skill import ALPHA_15_MAP, verify as verify_44  # noqa: E402
from experiment_wave299_super_cart_16skill import ARMS_16  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from soma_v2_engine import apply_dora_weights, compute_row_norms  # noqa: E402

HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
CASCADE = "/tmp/soma_v47_ternary_44skill.soma_cascade"
DEFAULT_SKILLS = [
    "queue_stack_c99",
    "dsu_graph_c99",
    "sparse_csr_c99",
    "matrix_c99",
    "vec_c99",
    "fixed_q16_c99",
    "physics_sim_c99",
    "dsp_filter_c99",
]
SEED = 20261218


def unpack_ternary_bytes(raw: bytes, device: torch.device) -> dict:
    """Decode the ternary .tcart payload used in v4.7 (see Wave 317)."""
    import io
    import numpy as np

    payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
    out = {}
    for k_str, items_ab in payload.items():
        li_s, pname = k_str.split(":")
        ab = []
        for shape, sc, packed in items_ab:
            arr = np.frombuffer(packed, dtype=np.uint8)
            q = np.stack([arr & 3, (arr >> 2) & 3, (arr >> 4) & 3, (arr >> 6) & 3], axis=-1).reshape(-1)
            numel = 1
            for d in shape:
                numel *= d
            q = q[:numel]
            vals = np.where(q == 2, 1.0, np.where(q == 1, -1.0, 0.0)).astype(np.float32) * float(sc)
            ab.append(torch.from_numpy(vals.reshape(shape)).to(device=device, dtype=torch.float32))
        out[(int(li_s), pname)] = (ab[0], ab[1])
    return out


def resolve_cart(skill: str, device: torch.device):
    """Load one v4.7 1.5B cartridge directly from the cascade."""
    with tarfile.open(CASCADE, "r:gz") as tf:
        for ext, loader in [(f"1p5b_{skill}.soma_cart", "fp16"), (f"1p5b_{skill}.tcart", "tern")]:
            try:
                raw = tf.extractfile(ext).read()
            except KeyError:
                continue
            if loader == "fp16":
                tmp = Path(f"/tmp/skillgraph_{skill}.soma_cart")
                tmp.write_bytes(raw)
                return load_soma_cart(str(tmp), device)[0]
            return unpack_ternary_bytes(raw, device=device)
    raise FileNotFoundError(f"No 1.5B v4.7 cartridge for {skill}")


def reset_weights(host, base_weights) -> None:
    for k, w in base_weights.items():
        getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w)


def prompt_for(tok, system: str, user: str) -> str:
    return tok.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
    )


@torch.no_grad()
def eval_skill_segments(model, tok, device, arm_name: str, system: str, items: list, max_t: int, bo4: bool):
    """Return per-task greedy and (optionally) pass@4 booleans for a C99 arm."""
    prompts = [prompt_for(tok, system, it[0]) for it in items]
    targets = [it[1] for it in items]
    old_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    enc = tok(prompts, return_tensors="pt", padding=True).to(device)
    in_len = enc["input_ids"].shape[1]
    out_g = model.generate(**enc, max_new_tokens=max_t, do_sample=False, pad_token_id=tok.eos_token_id)
    greedy = []
    for i in range(len(items)):
        ok, _ = verify_44(arm_name, tok.decode(out_g[i, in_len:], skip_special_tokens=True), targets[i])
        greedy.append(bool(ok))
    bo4_out = list(greedy)
    if bo4:
        rem = [i for i, ok in enumerate(greedy) if not ok]
        if rem:
            enc_r = tok([prompts[i] for i in rem], return_tensors="pt", padding=True).to(device)
            in_len_r = enc_r["input_ids"].shape[1]
            out_s = model.generate(
                **enc_r,
                max_new_tokens=max_t,
                do_sample=True,
                temperature=0.72,
                top_p=0.92,
                num_return_sequences=3,
                pad_token_id=tok.eos_token_id,
            )
            for j, idx in enumerate(rem):
                for k in range(3):
                    ok, _ = verify_44(
                        arm_name,
                        tok.decode(out_s[j * 3 + k][in_len_r:], skip_special_tokens=True),
                        targets[idx],
                    )
                    if ok:
                        bo4_out[idx] = True
                        break
    tok.padding_side = old_side
    return greedy, bo4_out


def cart_cosines(carts: dict, skills: list) -> list:
    """Frobenius cosine between the full A@B weight deltas (cheap sanity feature)."""
    with torch.no_grad():
        dots = [[0.0] * len(skills) for _ in skills]
        norms = [0.0] * len(skills)
        for k in next(iter(carts.values())).keys():
            ds = [carts[s][k][0].float() @ carts[s][k][1].float() for s in skills]
            for i in range(len(skills)):
                norms[i] += float((ds[i] * ds[i]).sum().item())
                for j in range(i, len(skills)):
                    v = float((ds[i] * ds[j]).sum().item())
                    dots[i][j] = dots[j][i] = v
        for i in range(len(skills)):
            for j in range(len(skills)):
                denom = (norms[i] * norms[j]) ** 0.5
                dots[i][j] = dots[i][j] / denom if denom > 0 else 0.0
    return [[round(v, 5) for v in row] for row in dots]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skills", default=",".join(DEFAULT_SKILLS))
    ap.add_argument("--limit", type=int, default=10, help="tasks per target skill (max 10)")
    ap.add_argument("--bo4", action="store_true", help="also run the extra 3 stochastic samples")
    ap.add_argument("--out", default="/tmp/skill_graph_v0_results.json")
    args = ap.parse_args()
    skills = [s.strip() for s in args.skills.split(",") if s.strip()]
    if len(skills) < 2:
        raise SystemExit("need at least two skills")

    arm_by_name = {a[0]: a for a in ARMS_16}
    missing = [s for s in skills if s not in arm_by_name]
    if missing:
        raise KeyError(missing)

    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    print(f"=== Skill Graph Probe v0: {len(skills)} skills, limit={args.limit}, bo4={args.bo4} on {torch.cuda.get_device_name(0)} ===", flush=True)
    print("skills:", " ".join(skills), flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    host = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n = len(host.model.layers)
    full = {0, 4, 8, 12, 16, 20, 24, n - 1}
    for i in range(n):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full))

    carts = {s: resolve_cart(s, device) for s in skills}
    keys = sorted(carts[skills[0]].keys())
    missing_keys = {s: len(set(carts[s].keys()) ^ set(keys)) for s in skills}
    print("cart keys", len(keys), "key mismatches", missing_keys, flush=True)
    if any(missing_keys.values()):
        raise RuntimeError("cartridge key mismatch")
    base_weights = {
        k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone()
        for k in keys
    }
    row_norms = compute_row_norms(base_weights)
    cos = cart_cosines(carts, skills)
    print("delta cosine ready", flush=True)

    def eval_targets():
        block = {}
        for s in skills:
            _name, _fb, sys_p, unseen, *rest = arm_by_name[s]
            max_t = rest[0] if rest else 220
            items = unseen[: args.limit]
            gg, bb = eval_skill_segments(host, tok, device, s, sys_p, items, max_t, args.bo4)
            block[s] = {"greedy": gg, "bo4": bb}
        return block

    torch.manual_seed(SEED)
    print("[baseline] evaluating bare Q4_1 1.5B ...", flush=True)
    baseline = eval_targets()
    print(f"[baseline] greedy={sum(sum(v['greedy']) for v in baseline.values())}/{len(skills)*args.limit}", flush=True)

    matrices = {s: {} for s in skills}
    for ai, a in enumerate(skills):
        reset_weights(host, base_weights)
        apply_svd_guarded_hive(host, base_weights, [carts[a]], orthogonal=True)
        orth = {
            k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k]
            for k in keys
        }
        prior_alpha = ALPHA_15_MAP.get(a, 0.65)
        apply_dora_weights(host, base_weights, row_norms, orth, alpha=prior_alpha)
        torch.manual_seed(SEED)
        cells = eval_targets()
        matrices[a] = cells
        g_total = sum(sum(v["greedy"]) for v in cells.values())
        g_diag = sum(cells[a]["greedy"])
        print(
            f"[{ai+1}/{len(skills)}] prior={a:20s} alpha={prior_alpha:.2f} "
            f"total_greedy={g_total:2d}/{len(skills)*args.limit} self={g_diag}/{args.limit} "
            f"elapsed={time.time()-t0:.1f}s",
            flush=True,
        )
        reset_weights(host, base_weights)

    out = {
        "probe": "skill_graph_probe_v0_zero_shot_adjacency",
        "note": "rows are prior cartridges; cols are target skills; zero-shot, no target training",
        "skills": skills,
        "limit": args.limit,
        "bo4": args.bo4,
        "alpha_mode": "per-skill v4.7 DoRA alpha map",
        "alphas": {s: ALPHA_15_MAP.get(s) for s in skills},
        "seed": SEED,
        "host": HOST_1P5B,
        "baseline": baseline,
        "matrix": matrices,
        "delta_cosine": cos,
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"WROTE {args.out} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
