#!/usr/bin/env python3
"""T1-03 pilot: #336 graph_bfs_c99 truncation-aware repair.

Loads the v4.12 graph_bfs_c99 1.5B arm, reproduces T1-02R seed 20261555
baseline on GRAPH_UNSEEN_10[8], then tests:
  - longer cap diagnostic (max_new_tokens=420, greedy)
  - shorter-solution repair prompt at original cap 220 (4 samples T=.55)
  - error-feedback with explicit "shorten" and no markdown.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/content")
from experiment_t1_02r_roster_v2 import ALPHA_15_MAP  # noqa: E402
from experiment_wave220_graph_bfs_c99_rsi import GRAPH_SYS, GRAPH_UNSEEN_10  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import O1MaskWrapper, quantize_spine_asym_4bit_inplace  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from soma_v2_engine import verify_c99_fenced, compute_row_norms  # noqa: E402

HOST = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
CART = "/tmp/t1_03_graph_v412_1p5b.soma_cart"
TASK_IDX = 8
SEED = 20261555
OUT = Path("/content/t1_03_graph_bfs_truncation_results.json")


def main():
    t0 = time.time()
    device = torch.device("cuda")
    prompt, harness = GRAPH_UNSEEN_10[TASK_IDX]
    assert "dijkstra_shortest" in prompt
    tok = AutoTokenizer.from_pretrained(HOST)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    fmt = lambda u: tok.apply_chat_template(
        [{"role": "system", "content": GRAPH_SYS}, {"role": "user", "content": u}],
        tokenize=False, add_generation_prompt=True)
    ev_txt = fmt(prompt)

    m15 = AutoModelForCausalLM.from_pretrained(HOST, dtype=torch.bfloat16,
                                                low_cpu_mem_usage=True, device_map={"": 0})
    m15.eval()
    for p in m15.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(m15, 64)
    n = len(m15.model.layers)
    full = {0, 4, 8, 12, 16, 20, 24, n - 1}
    for i in range(n):
        m15.model.layers[i] = O1MaskWrapper(m15.model.layers[i], sink=4, win=128, enabled=(i not in full))

    # v4.12 cascade's 1.5B graph_bfs_c99 cart (not the 3B gen1 file).
    import tarfile
    with tarfile.open("/tmp/soma_v412_ternary_44skill.soma_cascade") as tf:
        Path(CART).write_bytes(tf.extractfile("1p5b_graph_bfs_c99.soma_cart").read())
    cart = load_soma_cart(CART, device)[0]
    assert max(k[0] for k in cart) <= 27, max(k[0] for k in cart)
    keys = sorted(cart.keys())
    bw = {k: getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys}
    rn = compute_row_norms(bw)
    apply_svd_guarded_hive(m15, bw, [cart], orthogonal=True)
    alpha = ALPHA_15_MAP.get("graph_bfs_c99", 1.0)
    dora = {k: (rn[k] * F.normalize(
        bw[k].float() + alpha * (getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().float() - bw[k].float()),
        dim=1, eps=1e-8)).to(bw[k].dtype) for k in keys}
    for k, w in dora.items():
        getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w)
    print("loaded graph arm alpha", alpha, "keys", len(keys), flush=True)

    def gen(text, max_t, nseq=1, sample=False, seed=SEED):
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        enc = tok([text], return_tensors="pt").to(device)
        in_len = enc["input_ids"].shape[1]
        kw = dict(max_new_tokens=max_t, pad_token_id=tok.eos_token_id)
        if sample:
            kw.update(do_sample=True, temperature=0.55, top_p=0.92, num_return_sequences=nseq)
        else:
            kw.update(do_sample=False)
        with torch.no_grad():
            out = m15.generate(**enc, **kw)
        return [tok.decode(out[i][in_len:], skip_special_tokens=True) for i in range(out.shape[0])]

    results = {"task_id": 336, "task_idx": TASK_IDX, "seed": SEED, "alpha": alpha}

    # 1) baseline at the T1-02R cap
    base = gen(ev_txt, 280, seed=SEED)[0]
    ok, err = verify_c99_fenced(base, harness)
    results["baseline_280"] = {"pass": ok, "err": err, "text": base}
    print("baseline220", ok, err[:100], "len", len(base), flush=True)

    # 2) cap diagnostic 420
    long = gen(ev_txt, 420, seed=SEED)[0]
    ok2, err2 = verify_c99_fenced(long, harness)
    results["long_cap_420_greedy"] = {"pass": ok2, "err": err2, "text": long}
    print("long420", ok2, err2[:100], "len", len(long), flush=True)

    # 3) shorter-solution repair at original cap
    fb = (fmt(prompt + "\n\nYour previous attempt was cut off by the 280-token cap before the C code was complete. "
                        "Rewrite a complete but much shorter C99 solution now. Use a compact O(n^2) Dijkstra, "
                        "no long comments, no explanation. Output ONLY the C code, with no markdown fences."))
    short_samples = gen(fb, 280, nseq=4, sample=True, seed=20261556)
    sp = []
    for i, s in enumerate(short_samples):
        okk, errk = verify_c99_fenced(s, harness)
        sp.append({"index": i, "pass": okk, "err": errk, "text": s})
    results["short_repair_280_samples"] = sp
    print("short_repair", [x["pass"] for x in sp], "n", len(sp), flush=True)

    # 4) error-feedback + shorten at original cap (one sample path)
    fb2 = fmt(prompt + "\n\nPrevious error: " + err[:300] +
              "\nThe answer must be a complete short C99 function. Never output markdown fences. "
              "Keep it under 60 lines and finish all braces.")
    errs = gen(fb2, 280, nseq=2, sample=True, seed=20261557)
    ep = []
    for i, s in enumerate(errs):
        okk, errk = verify_c99_fenced(s, harness)
        ep.append({"index": i, "pass": okk, "err": errk, "text": s})
    results["error_feedback_short_280"] = ep
    print("error_feedback", [x["pass"] for x in ep], flush=True)

    results["elapsed_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(results, indent=2))
    print("WROTE", OUT, results["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
