#!/usr/bin/env python3
"""J0-01 — attribution controls for the 360°-JEPA-derived visible-token transport.

Question: does the Wave-280-style DPO + visible-token transport beat DPO-only
and a shuffled-correspondence control at matched steps, for the same task
pairs and seeds? No champion claim; no manifest edit.

Arms (all start from the same QERA-healed Qwen2.5-Coder-1.5B base, same
harvested triples/teacher states, 64 steps, same seed):
  dpo_only        -- lambda_jepa = 0 (null-space DPO only)
  vis_surprisal   -- Wave 280 objective: L1(proj(student_h), teacher_h) with
                     clamped normalized token-CE weights (original)
  vis_uniform     -- same, but all visible-token weights = 1/n
  shuffled_shift1 -- same as vis_surprisal but teacher states are cyclically
                     shifted by one token (next-token misalignment)
  masked_50       -- auxiliary transport computed on a masked view: 50% of
                     solution token inputs are replaced by the EOS placeholder
                     (fixed per example & seed), the teacher target stays the
                     clean hidden state, and the student state one position
                     before each masked token must predict it. The DPO term
                     uses the full clean sequence, identical to the others.

Screen configuration is at the bottom: SKILLS_TO_RUN and SEEDS. The first
call is a 1-seed str_c99 screen; expand to all four skills x two seeds only
after confirming the recipe/cost.
"""
from __future__ import annotations

import json
import math
import random
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import pack_soma_cart  # noqa: E402
from experiment_mb043_mb039_r002_dpo_drift_repair import collect_wide_core_basis  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_wave118_qera_batched_15skill_cascade import qera_heal_attn  # noqa: E402
from experiment_wave158_str_c99_rsi import STR_SYS, STR_TRAIN_8, STR_UNSEEN_10  # noqa: E402
from experiment_wave161_sort_c99_rsi import SORT_SYS, SORT_TRAIN_8, SORT_UNSEEN_10  # noqa: E402
from experiment_wave147_bit_c99_rsi import BIT_SYS, BIT_TRAIN_8, BIT_UNSEEN_10  # noqa: E402
from experiment_wave289_sparse_csr_c99_rsi import CSR_SYS, CSR_TRAIN_8, CSR_UNSEEN_10  # noqa: E402
from soma_v2_engine import (  # noqa: E402
    apply_dora_weights, compute_row_norms, eval_ppl_batched, harvest_with_witness_batched,
    load_or_build_3b_cache, verify_c99_fenced,
)

HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
BUNDLE = "/tmp/soma_v412_ternary_44skill.soma_cascade"
ARMS = ["dpo_only", "vis_surprisal", "vis_uniform", "shuffled_shift1", "masked_50"]
# Fixed alpha per skill from the prior Wave 280/281/284/290 best-DoRA values.
ALPHA_BY_SKILL = {"str_c99": 0.95, "sparse_csr_c99": 0.35, "bit_c99": 0.55, "sort_c99": 0.95}
SKILLS_TO_RUN = ["sparse_csr_c99", "bit_c99", "sort_c99"]
SEEDS = [101, 202]              # two seeds per skill


def eval_tasks_per_task(model, tok, device, sys_prompt, tasks, verifier, max_new_tokens=220):
    """Same algorithm as eval_tasks_batched, plus per-task greedy/bo4 arrays."""
    old_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    prompts = [tok.apply_chat_template([{"role": "system", "content": sys_prompt},
                                        {"role": "user", "content": p}], tokenize=False,
                                       add_generation_prompt=True) for p, _ in tasks]
    enc = tok(prompts, return_tensors="pt", padding=True).to(device)
    in_len = enc["input_ids"].shape[1]
    out_g = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
    cands_g = [tok.decode(row[in_len:], skip_special_tokens=True) for row in out_g]
    with ThreadPoolExecutor(max_workers=8) as ex:
        res_g = list(ex.map(lambda iv: verifier(iv[0], iv[1]), [(cands_g[i], tasks[i][1]) for i in range(len(tasks))]))
    greedy = [bool(ok) for ok, _ in res_g]
    bo4 = list(greedy)
    rem = [i for i, ok in enumerate(greedy) if not ok]
    if rem:
        enc_s = tok([prompts[i] for i in rem], return_tensors="pt", padding=True).to(device)
        in_s = enc_s["input_ids"].shape[1]
        out_s = model.generate(**enc_s, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.55,
                               top_p=0.92, num_return_sequences=3, pad_token_id=tok.eos_token_id)
        cands_s = [tok.decode(row[in_s:], skip_special_tokens=True) for row in out_s]
        tasks_s = [(cands_s[j * 3 + k], tasks[rem[j]][1]) for j in range(len(rem)) for k in range(3)]
        with ThreadPoolExecutor(max_workers=8) as ex:
            res_s = list(ex.map(lambda iv: verifier(iv[0], iv[1]), tasks_s))
        for j in range(len(rem)):
            if any(res_s[j * 3 + k][0] for k in range(3)):
                bo4[rem[j]] = True
    tok.padding_side = old_side
    return {"greedy": greedy, "bo4": bo4, "greedy_ok": int(sum(greedy)), "bo4_ok": int(sum(bo4))}


def train_j0_arm(host, tok, device, triples, teacher_h_list, target_layers, core_basis,
                 arm, seed, rank=4, steps=64, lr=3.2e-3, beta_neg=0.55, margin=1.60, lambda_jepa=0.35):
    """One J0 arm. Uses the Wave 280 forward hook/DPO/transport code except for the controlled change."""
    torch.manual_seed(int(seed)); torch.cuda.manual_seed_all(int(seed))
    params = {}
    hooks = []
    for l in target_layers:
        attn = host.model.layers[l].layer.self_attn
        for pn in ("q_proj", "v_proj", "o_proj"):
            mod = getattr(attn, pn)
            d_out, d_in = mod.weight.shape
            A = nn.Parameter(torch.zeros((d_out, rank), device=device, dtype=torch.float32))
            B = nn.Parameter(torch.randn((rank, d_in), device=device, dtype=torch.float32) * 0.015)
            with torch.no_grad():
                Q = core_basis[(l, pn)]
                B.sub_((B @ Q) @ Q.T)
            params[(l, pn)] = (A, B)

            def make_hook(key):
                def fn(_m, inp, out):
                    A_p, B_p = params[key]
                    x = inp[0].float()
                    delta = (x @ B_p.T) @ A_p.T
                    return out + delta.to(out.dtype)
                return fn
            hooks.append(mod.register_forward_hook(make_hook((l, pn))))

    d_stu = host.config.hidden_size
    d_tea = teacher_h_list[0].shape[-1]
    jepa_proj = nn.Linear(d_stu, d_tea, bias=False, device=device, dtype=torch.float32)
    nn.init.orthogonal_(jepa_proj.weight)
    all_params = [p for pair in params.values() for p in pair] + list(jepa_proj.parameters())
    opt = torch.optim.AdamW(all_params, lr=lr, weight_decay=1e-4)

    encoded = []
    for ex_i, ((p_txt, y_pos, y_neg), tea_h) in enumerate(zip(triples, teacher_h_list)):
        p_ids = tok(p_txt, add_special_tokens=False).input_ids
        pos_ids = tok(y_pos + tok.eos_token, add_special_tokens=False).input_ids
        neg_ids = tok(y_neg + tok.eos_token, add_special_tokens=False).input_ids
        n_tok = min(len(pos_ids) - 1, tea_h.shape[0])
        mask = []
        if arm == "masked_50" and n_tok > 0:
            rng = random.Random(int(seed) * 100000 + ex_i)
            k = max(1, int(round(0.5 * n_tok)))
            mask = sorted(rng.sample(range(n_tok), k))
        encoded.append((p_ids, pos_ids, neg_ids, tea_h, mask))

    try:
        for st in range(steps):
            opt.zero_grad()
            start = (st * 4) % len(encoded)
            batch = encoded[start:start + 4] or encoded[:4]
            for p_ids, pos_ids, neg_ids, tea_h, mask in batch:
                ids_p = torch.tensor([p_ids + pos_ids], dtype=torch.long, device=device)
                lbl_p = torch.tensor([[-100] * len(p_ids) + pos_ids], dtype=torch.long, device=device)
                out_p = host(input_ids=ids_p, labels=lbl_p, use_cache=False, output_hidden_states=True)
                loss_pos = out_p.loss

                p_len = len(p_ids)
                c_len = len(pos_ids) - 1
                n_tok = min(c_len, tea_h.shape[0])
                l_jepa = torch.tensor(0.0, device=device)
                if n_tok > 0 and arm != "dpo_only":
                    with torch.no_grad():
                        comp_logits = out_p.logits[:, p_len - 1:p_len - 1 + n_tok, :].float()
                        comp_tgts = ids_p[:, p_len:p_len + n_tok]
                        ce = (-F.log_softmax(comp_logits, dim=-1).gather(-1, comp_tgts.unsqueeze(-1)).squeeze(-1))[0]
                        w_i = torch.clamp(ce / (ce.mean() + 1e-6), 0.25, 2.5)
                        w_i = w_i / (w_i.sum() + 1e-6)
                    if arm in ("vis_surprisal", "vis_uniform", "shuffled_shift1"):
                        stu_h = out_p.hidden_states[-1][0, p_len:p_len + n_tok, :].float()
                        s_norm = F.layer_norm(jepa_proj(stu_h), (d_tea,))
                        t_norm = F.layer_norm(tea_h[:n_tok].to(device), (d_tea,))
                        if arm == "shuffled_shift1":
                            t_norm = torch.roll(t_norm, shifts=1, dims=0)
                        ww = torch.full_like(w_i, 1.0 / n_tok) if arm == "vis_uniform" else w_i
                        l_jepa = (ww * (s_norm - t_norm).abs().mean(dim=-1)).sum()
                    elif arm == "masked_50":
                        mi = torch.tensor(mask, dtype=torch.long, device=device)
                        ids_m = ids_p.clone()
                        ids_m[0, p_len + mi] = tok.eos_token_id
                        out_m = host(input_ids=ids_m, use_cache=False, output_hidden_states=True)
                        prev_pos = (p_len - 1) + mi
                        stu_h = out_m.hidden_states[-1][0, prev_pos, :].float()
                        s_norm = F.layer_norm(jepa_proj(stu_h), (d_tea,))
                        t_norm = F.layer_norm(tea_h[mi.cpu()].to(device), (d_tea,))
                        ww = w_i[mi] / (w_i[mi].sum() + 1e-6)
                        l_jepa = (ww * (s_norm - t_norm).abs().mean(dim=-1)).sum()
                    else:
                        raise ValueError(arm)

                ids_n = torch.tensor([p_ids + neg_ids], dtype=torch.long, device=device)
                lbl_n = torch.tensor([[-100] * len(p_ids) + neg_ids], dtype=torch.long, device=device)
                loss_neg = host(input_ids=ids_n, labels=lbl_n, use_cache=False).loss
                dpo_hinge = F.relu(margin - (loss_neg - loss_pos))
                loss = (loss_pos + beta_neg * dpo_hinge + lambda_jepa * l_jepa) / len(batch)
                loss.backward()
            opt.step()
            with torch.no_grad():
                for key, (_, B_p) in params.items():
                    Q = core_basis[key]
                    B_p.sub_((B_p @ Q) @ Q.T)
    finally:
        for h in hooks:
            h.remove()
    return {k: (A.detach().clone(), B.detach().clone()) for k, (A, B) in params.items()}


def restore_base(host, base_weights):
    with torch.no_grad():
        for k, w in base_weights.items():
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w)


def get_cart(skill, kind):
    """Extract a v4.12 3b/1p5b skill cart from BUNDLE if missing."""
    p = Path(f"/tmp/j0_{kind}_{skill}.soma_cart")
    if not p.exists():
        with tarfile.open(BUNDLE, "r:gz") as tf:
            p.write_bytes(tf.extractfile(f"{kind}_{skill}.soma_cart").read())
    return str(p)


def main():
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    print("J0-01 start", SKILLS_TO_RUN, SEEDS, "on", torch.cuda.get_device_name(0), flush=True)

    skill_specs = {
        "str_c99": (STR_SYS, STR_TRAIN_8, STR_UNSEEN_10),
        "sparse_csr_c99": (CSR_SYS, CSR_TRAIN_8, CSR_UNSEEN_10),
        "bit_c99": (BIT_SYS, BIT_TRAIN_8, BIT_UNSEEN_10),
        "sort_c99": (SORT_SYS, SORT_TRAIN_8, SORT_UNSEEN_10),
    }
    out = {"schema": "soma.j0_01.jepa_controls/0.1", "wave": "J0-01",
           "base_bundle": BUNDLE, "arms": ARMS, "skills": {}, "seeds": SEEDS,
           "alpha_by_skill": ALPHA_BY_SKILL,
           "note": "Attribution controls; not a champion candidate. v4.12 3B teacher carts; fresh 1.5B adapter from QERA base."}
    PROGRESS = "/tmp/j0_01_jepa_controls_results.json"

    for skill in SKILLS_TO_RUN:
        SYS, TRAIN8, UNSEEN10 = skill_specs[skill]
        alpha = ALPHA_BY_SKILL[skill]
        print(f"\n=== J0-01 skill={skill} alpha={alpha} ===", flush=True)
        t_sk = time.time()

        # 3B teacher states from the v4.12 3B skill cart
        tok3 = AutoTokenizer.from_pretrained(HOST_3B)
        cart3p = get_cart(skill, "3b")
        m3, _bp3, _tl3, bw3, _rn3, _wb3 = load_or_build_3b_cache(
            HOST_3B, tok3, device, dtype, cart3p, eval_gate.HELD_OUT_DOMAINS)
        c3 = load_soma_cart(cart3p, device)[0]
        apply_svd_guarded_hive(m3, bw3, [c3], orthogonal=True)
        torch.manual_seed(424242)
        triples, n_harv = harvest_with_witness_batched(m3, tok3, device, SYS, TRAIN8, verify_c99_fenced,
                                                       max_new_tokens=220, fence_lang="c")
        print(f"  harvested {n_harv}/{len(TRAIN8)}", flush=True)
        teacher_h_list = []
        with torch.no_grad():
            for p, w_txt, _l_txt in triples:
                p_ids = tok3(p, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
                c_ids = tok3(w_txt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
                full_ids = torch.cat([p_ids, c_ids], dim=1)
                out3 = m3(input_ids=full_ids, output_hidden_states=True)
                teacher_h_list.append(out3.hidden_states[-1][0, p_ids.shape[1]:, :].float().cpu())
        del m3, bw3, c3
        torch.cuda.empty_cache()
        print(f"  teacher hidden built, elapsed={time.time()-t_sk:.0f}s", flush=True)

        tok = AutoTokenizer.from_pretrained(HOST_1P5B)
        host = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
        host.eval()
        for p in host.parameters():
            p.requires_grad_(False)
        qera_heal_attn(host, tok, device)
        base_ppl = eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        refp = get_cart(skill, "1p5b")
        ref_cart = load_soma_cart(refp, device)[0]
        target_layers = sorted({k[0] for k in ref_cart.keys()})
        base_weights = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone()
                        for k in ref_cart.keys()}
        row_norms = compute_row_norms(base_weights)
        wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)
        torch.manual_seed(714000); torch.cuda.manual_seed_all(714000)
        base_eval = eval_tasks_per_task(host, tok, device, SYS, UNSEEN10, verify_c99_fenced, max_new_tokens=220)
        print(f"  base greedy={base_eval['greedy_ok']}/10 bo4={base_eval['bo4_ok']}/10 ppl={base_ppl:.4f}", flush=True)

        sk_out = {"sys": "see module", "alpha": alpha, "harvested": n_harv,
                  "teacher_chars": [len(t[1]) for t in triples], "base_ppl": base_ppl,
                  "base_greedy": base_eval["greedy_ok"], "base_bo4": base_eval["bo4_ok"],
                  "base_per_task": base_eval, "seeds": {}}
        for seed in SEEDS:
            seed_out = {}
            for arm in ARMS:
                t_arm = time.time()
                restore_base(host, base_weights)
                raw = train_j0_arm(host, tok, device, triples, teacher_h_list, target_layers, wide_basis,
                                   arm=arm, seed=seed)
                cart_path = f"/tmp/j0_01_{skill}_{arm}_{seed}.soma_cart"
                nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in raw.items()}, cart_path)
                fresh = load_soma_cart(cart_path, device)[0]
                restore_base(host, base_weights)
                apply_svd_guarded_hive(host, base_weights, [fresh], orthogonal=True)
                orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k]
                               for k in fresh.keys()}
                apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
                torch.manual_seed(715000 + int(seed)); torch.cuda.manual_seed_all(715000 + int(seed))
                ev = eval_tasks_per_task(host, tok, device, SYS, UNSEEN10, verify_c99_fenced, max_new_tokens=220)
                seed_out[arm] = {"seed": seed, "arm": arm, "alpha": alpha, "greedy_ok": ev["greedy_ok"],
                                 "bo4_ok": ev["bo4_ok"], "greedy": ev["greedy"], "bo4": ev["bo4"],
                                 "elapsed_s": round(time.time() - t_arm, 1)}
                print(f"  seed={seed} arm={arm}: greedy={ev['greedy_ok']}/10 bo4={ev['bo4_ok']}/10 ({time.time()-t_arm:.0f}s)", flush=True)
                out["skills"].setdefault(skill, sk_out)["seeds"] = {str(k): v for k, v in out["skills"].get(skill, sk_out).get("seeds", {}).items()}
                # write progressively; always include all completed arms
                sk_out["seeds"][str(seed)] = seed_out
                out["skills"][skill] = sk_out
                Path(PROGRESS).write_text(json.dumps(out, indent=2))
                restore_base(host, base_weights)
        out["skills"][skill] = sk_out
        out["skill_elapsed_s"] = round(time.time() - t_sk, 1)
        Path(PROGRESS).write_text(json.dumps(out, indent=2))
        del host, base_weights, row_norms, wide_basis, ref_cart, teacher_h_list
        torch.cuda.empty_cache()

    out["elapsed_s"] = round(time.time() - t0, 1)
    Path(PROGRESS).write_text(json.dumps(out, indent=2))
    print("J0-01 SCREEN DONE", json.dumps({s: out["skills"][s]["seeds"] for s in out["skills"]})[:500], flush=True)


if __name__ == "__main__":
    main()
