#!/usr/bin/env python3
"""experiment_wave222_neural_chord_fusion.py — Wave 222 (Moonshot #2):

**Top-K Softmax Orthogonal Neural Chord Multi-Cartridge Fusion**:
  - Unpacks 1.5B coding/math/regex/graph cartridges from `/tmp/soma_v32_32skill.soma_cascade`
    or `/tmp/soma_v31_31skill.soma_cascade` (with fallback to v30/v24 cascades).
  - Builds the `Dual-View TF-IDF Ridge` router (`W15`) across the coding/math/regex/graph
    skills present in the cascade.
  - Compares on `0.80 GB Q4 1.5B` Best-of-4 (`openai/openai_humaneval`, 164 tasks):
      1. `argmax`: Hard Top-1 cartridge routing
      2. `chord_top2`: Top-2 Softmax Orthogonal Chord (`w1 * orth_delta_1 + w2 * orth_delta_2`)
      3. `chord_top3`: Top-3 Softmax Orthogonal Chord (`sum_{i=1..3} w_i * orth_delta_i`)
  - Writes results to `/tmp/wave222_chord_results.json` with `argmax_ok`, `chord_ok`,
    `delta_tasks`, `elapsed_s`, and `verdict`.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import tarfile
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    quantize_asym_q4_g64,
    quantize_spine_asym_4bit_inplace,
)
from experiment_wave29_hard_rust_algorithms_and_3b_to_1p5b_rsi import ALGO_SYS, ALGO_TRAIN_8  # noqa: E402
from experiment_wave35_cross_lang_python_rust_rsi import PY_SYS, PY_TRAIN_8  # noqa: E402
from experiment_wave39_sqlite_sql_zero_teacher_rsi import SQL_SYS, SQL_TRAIN_8  # noqa: E402
from experiment_wave48_json_tooluse_rsi import JSON_SYS, JSON_TRAIN_8  # noqa: E402
from experiment_wave51_concise_math_rsi import MATH_SYS, MATH_TRAIN_8  # noqa: E402
from experiment_wave60_regex_zero_teacher_rsi import REGEX_SYS, REGEX_TRAIN_8  # noqa: E402
from experiment_wave64_bash_cli_zero_teacher_rsi import BASH_SYS, BASH_TRAIN_8  # noqa: E402
from experiment_wave68_c99_systems_rsi import C_SYS, C_TRAIN_8  # noqa: E402
from experiment_wave72_router_self_repair_and_hive_pack import fit_ridge  # noqa: E402
from experiment_wave90_graph_dp_python_rsi import GDP_SYS, GDP_TRAIN_8  # noqa: E402
from experiment_wave95_numeric_dsp_c99_rsi import NUM_SYS, NUM_TRAIN_8  # noqa: E402
from experiment_wave106_embedded_ds_c99_rsi import DSC_SYS, DSC_TRAIN_8  # noqa: E402
from experiment_wave133_r002_multifile_fileblock import FILE_SYS  # noqa: E402
from experiment_wave134_multifile_repo_rsi import REPO_TRAIN_8  # noqa: E402
from experiment_wave136_16skill_ternary_cascade import fmt_repo_usr  # noqa: E402
from experiment_wave146_toml_parser_rsi import CFG_SYS, CFG_TRAIN_8  # noqa: E402
from experiment_wave147_bit_c99_rsi import BIT_SYS, BIT_TRAIN_8  # noqa: E402
from experiment_wave161_sort_c99_rsi import SORT_SYS, SORT_TRAIN_8  # noqa: E402
from experiment_wave188_humaneval_showdown import HE_SYS, verify_humaneval  # noqa: E402
from experiment_wave213_math_int_c99_rsi import MI_SYS, MI_TRAIN_8  # noqa: E402

HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

DEFAULT_CASCADES = [
    Path("/tmp/soma_v32_32skill.soma_cascade"),
    Path("/tmp/soma_v31_31skill.soma_cascade"),
    Path("/tmp/soma_v30_30skill.soma_cascade"),
    Path("/tmp/soma_v24_25skill.soma_cascade"),
]

# Skill training bank for coding/math/regex/graph skills in the cascade.
SKILL_TRAIN_BANK: Dict[str, Tuple[str, List[str]]] = {
    "py_alg": (PY_SYS, [p for p, _h in PY_TRAIN_8]),
    "graph_dp": (GDP_SYS, [p for p, _h in GDP_TRAIN_8]),
    "math": (MATH_SYS, [p for p, _v in MATH_TRAIN_8]),
    "regex": (REGEX_SYS, [p for p, _p, _n in REGEX_TRAIN_8]),
    "rs_alg": (ALGO_SYS, [p for p, _h in ALGO_TRAIN_8]),
    "dsc": (DSC_SYS, [p for p, _h in DSC_TRAIN_8]),
    "toml_py": (CFG_SYS, [p for p, _tc in CFG_TRAIN_8]),
    "repo_edit": (FILE_SYS, [fmt_repo_usr(files, hint) for files, _tc, hint in REPO_TRAIN_8]),
    "c99": (C_SYS, [p for p, _h in C_TRAIN_8]),
    "num_c": (NUM_SYS, [p for p, _h in NUM_TRAIN_8]),
    "bit_c99": (BIT_SYS, [p for p, _tc in BIT_TRAIN_8]),
    "sort_c99": (SORT_SYS, [p for p, _tc in SORT_TRAIN_8]),
    "math_int_c99": (MI_SYS, [p for p, _tc in MI_TRAIN_8]),
    "sql": (SQL_SYS, [p for p, _e in SQL_TRAIN_8]),
    "json": (JSON_SYS, [p for p, _c in JSON_TRAIN_8]),
    "bash": (BASH_SYS, [p for p, _f, _e in BASH_TRAIN_8]),
}

CartTensorMap = Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]


def resolve_cascade_path(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"Cascade file not found: {p}")
        return p
    for cand in DEFAULT_CASCADES:
        if cand.exists():
            return cand
    raise FileNotFoundError(
        "No .soma_cascade archive found in /tmp "
        f"(checked: {', '.join(str(c) for c in DEFAULT_CASCADES)})"
    )


def _decode_tcart_bytes(raw_bytes: bytes, device: torch.device) -> CartTensorMap:
    payload = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=False)
    out: CartTensorMap = {}
    for k_str, items_ab in payload.items():
        layer_s, proj = k_str.split(":")
        mats = []
        for shape, sc, packed in items_ab:
            numel = 1
            for d in shape:
                numel *= d
            arr = torch.from_numpy(np.frombuffer(packed, dtype=np.uint8).copy())
            c0 = arr & 3
            c1 = (arr >> 2) & 3
            c2 = (arr >> 4) & 3
            c3 = (arr >> 6) & 3
            codes = torch.stack([c0, c1, c2, c3], dim=1).reshape(-1)[:numel]
            vals = torch.zeros(numel, dtype=torch.float32)
            vals[codes == 2] = float(sc)
            vals[codes == 1] = -float(sc)
            mats.append(vals.reshape(shape).to(device=device, dtype=torch.float32))
        out[(int(layer_s), proj)] = (mats[0], mats[1])
    return out


def unpack_1p5b_carts(
    cascade_path: Path,
    allowed_arms: Sequence[str],
    device: torch.device,
) -> Dict[str, CartTensorMap]:
    """Unpack available 1.5B `.tcart` and `.soma_cart` entries from a `.soma_cascade`."""
    carts: Dict[str, CartTensorMap] = {}
    allowed_set = set(allowed_arms)
    with tarfile.open(cascade_path, "r:gz") as tf:
        members = {m.name: m for m in tf.getmembers() if m.isfile()}
        for arm in allowed_arms:
            if arm not in allowed_set:
                continue
            tcart_name = f"1p5b_{arm}.tcart"
            scart_name = f"1p5b_{arm}.soma_cart"
            if tcart_name in members:
                raw_b = tf.extractfile(members[tcart_name]).read()
                carts[arm] = _decode_tcart_bytes(raw_b, device)
            elif scart_name in members:
                raw_b = tf.extractfile(members[scart_name]).read()
                with tempfile.NamedTemporaryFile(suffix=".soma_cart") as tmp_f:
                    tmp_f.write(raw_b)
                    tmp_f.flush()
                    carts[arm] = load_soma_cart(tmp_f.name, device)[0]
    return carts


@torch.no_grad()
def build_dual_view_ridge_router(
    tok,
    emb_layer,
    router_arms: Sequence[str],
    eval_prompts_raw: Sequence[str],
    device: torch.device,
    lam: float = 0.005,
) -> torch.Tensor:
    """Build Dual-View TF-IDF + Embedding Ridge router (`W15`) and return eval logits."""

    def fmt_chat(sys_p: str, usr_p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            tokenize=False,
            add_generation_prompt=True,
        )

    tr_items: List[Tuple[int, str, str]] = []
    for arm_idx, arm in enumerate(router_arms):
        sys_p, usr_list = SKILL_TRAIN_BANK[arm]
        for usr_p in usr_list:
            tr_items.append((arm_idx, sys_p, usr_p))

    tr_txt = [fmt_chat(s, u) for _c, s, u in tr_items]
    ev_txt = [fmt_chat(HE_SYS, p) for p in eval_prompts_raw]
    tr_sys = [s for _c, s, _u in tr_items]
    ev_sys = [HE_SYS for _ in eval_prompts_raw]
    tr_usr = [u for _c, _s, u in tr_items]
    ev_usr = list(eval_prompts_raw)
    ytr = torch.tensor([c for c, _s, _u in tr_items], device=device)

    vec_sys = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    Xtr_sys = torch.tensor(vec_sys.fit_transform(tr_sys).toarray(), device=device, dtype=torch.float32)
    Xev_sys = torch.tensor(vec_sys.transform(ev_sys).toarray(), device=device, dtype=torch.float32)

    vec_uw = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"[A-Za-z0-9_]+")
    Xtr_uw = torch.tensor(vec_uw.fit_transform(tr_usr).toarray(), device=device, dtype=torch.float32)
    Xev_uw = torch.tensor(vec_uw.transform(ev_usr).toarray(), device=device, dtype=torch.float32)

    vec_uc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    Xtr_uc = torch.tensor(vec_uc.fit_transform(tr_usr).toarray(), device=device, dtype=torch.float32)
    Xev_uc = torch.tensor(vec_uc.transform(ev_usr).toarray(), device=device, dtype=torch.float32)

    Etr = torch.stack(
        [F.normalize(emb_layer(tok(t, return_tensors="pt").input_ids.to(device)).float().mean(dim=1).squeeze(0), dim=0) for t in tr_txt]
    )
    Eev = torch.stack(
        [F.normalize(emb_layer(tok(t, return_tensors="pt").input_ids.to(device)).float().mean(dim=1).squeeze(0), dim=0) for t in ev_txt]
    )
    Xtr = F.normalize(torch.cat([Etr, 1.5 * Xtr_sys, 1.5 * Xtr_uw, 1.2 * Xtr_uc], dim=1), dim=1)
    Xev = F.normalize(torch.cat([Eev, 1.5 * Xev_sys, 1.5 * Xev_uw, 1.2 * Xev_uc], dim=1), dim=1)

    W15 = fit_ridge(Xtr, ytr, len(router_arms), lam=lam)
    return Xev @ W15


@torch.no_grad()
def apply_orthogonal_chord(
    model,
    base_weights: Dict[Tuple[int, str], torch.Tensor],
    row_norms: Dict[Tuple[int, str], torch.Tensor],
    carts: Dict[str, CartTensorMap],
    chord_arms: Sequence[str],
    chord_weights: Sequence[float],
    dora_alpha: float = 0.85,
    svd_rel_thresh: float = 1e-2,
) -> None:
    """Compose `sum_i w_i * orth_delta_i` via SVD-guarded Gram-Schmidt + DoRA onto Q4 1.5B."""
    for key, w0 in base_weights.items():
        layer_idx, proj_name = key
        param = getattr(model.model.layers[layer_idx].layer.self_attn, proj_name).weight
        w_acc = w0.float().clone()
        q_basis = None
        for arm, w_arm in zip(chord_arms, chord_weights):
            if key not in carts[arm]:
                continue
            A, B = carts[arm][key]
            dW = A.float() @ B.float()
            if q_basis is not None:
                dW = dW - (dW @ q_basis) @ q_basis.T
            w_acc.add_(float(w_arm) * dW)

            bt = B.float().T
            if q_basis is not None:
                bt = bt - q_basis @ (q_basis.T @ bt)
            U, S, _ = torch.linalg.svd(bt, full_matrices=False)
            if S.numel() > 0 and float(S[0].item()) > 1e-5:
                keep = S > (svd_rel_thresh * S[0])
                if bool(keep.any().item()):
                    q_new = U[:, keep]
                    q_basis = q_new if q_basis is None else torch.cat([q_basis, q_new], dim=1)

        w_dora = row_norms[key] * F.normalize(
            w0.float() + dora_alpha * (w_acc - w0.float()),
            dim=1,
            eps=1e-8,
        )
        param.copy_(quantize_asym_q4_g64(w_dora, 64).to(param.dtype))


def build_chord_schedule(
    logits: torch.Tensor,
    router_arms: Sequence[str],
    top_k: int,
    temperature: float,
    quant_step: float = 0.05,
) -> Dict[Tuple[Tuple[str, ...], Tuple[float, ...]], List[int]]:
    """Compute Top-K softmax chord weights and group task indices by quantized chord for batching."""
    groups: Dict[Tuple[Tuple[str, ...], Tuple[float, ...]], List[int]] = defaultdict(list)
    probs = F.softmax(logits / max(temperature, 1e-4), dim=-1)
    k_eff = min(top_k, len(router_arms))
    top_vals, top_idxs = torch.topk(probs, k=k_eff, dim=-1)

    for task_idx in range(logits.shape[0]):
        idxs = top_idxs[task_idx].tolist()
        vals = top_vals[task_idx]
        vals = vals / vals.sum().clamp_min(1e-8)
        arms_t = tuple(router_arms[i] for i in idxs)
        if k_eff == 1:
            weights_t = (1.0,)
        else:
            q_vals = [round(float(v) / quant_step) * quant_step for v in vals.tolist()]
            s_q = sum(q_vals)
            if s_q <= 0:
                q_vals = [round(1.0 / k_eff, 4) for _ in range(k_eff)]
            else:
                q_vals = [round(v / s_q, 4) for v in q_vals]
            weights_t = tuple(q_vals)
        groups[(arms_t, weights_t)].append(task_idx)
    return groups


@torch.no_grad()
def evaluate_bo4_schedule(
    model,
    tok,
    device: torch.device,
    tasks: Sequence[Tuple[str, str, str, str]],
    prompts: Sequence[str],
    fmt_fn,
    base_weights: Dict[Tuple[int, str], torch.Tensor],
    row_norms: Dict[Tuple[int, str], torch.Tensor],
    carts: Dict[str, CartTensorMap],
    schedule: Dict[Tuple[Tuple[str, ...], Tuple[float, ...]], List[int]],
    bs: int = 28,
) -> Tuple[int, int, float]:
    """Evaluate a chord schedule on `1.5B` Bo4 (Greedy Pass@1 + 3 feedback retries)."""
    t0 = time.time()
    greedy_ok = 0
    bo4_ok = 0

    for (chord_arms, chord_weights), idxs in schedule.items():
        apply_orthogonal_chord(model, base_weights, row_norms, carts, chord_arms, chord_weights)

        retry: List[Tuple[int, str]] = []
        for i in range(0, len(idxs), bs):
            batch_idxs = idxs[i : i + bs]
            enc = tok([prompts[k] for k in batch_idxs], return_tensors="pt", padding=True).to(device)
            in_len = enc["input_ids"].shape[1]
            out = model.generate(**enc, max_new_tokens=384, do_sample=False, pad_token_id=tok.eos_token_id)
            for j, row in enumerate(out):
                t_idx = batch_idxs[j]
                _tid, pr, tc, ep = tasks[t_idx]
                ok, err = verify_humaneval(tok.decode(row[in_len:], skip_special_tokens=True), pr, tc, ep)
                if ok:
                    greedy_ok += 1
                    bo4_ok += 1
                else:
                    retry.append((t_idx, err))

        for i in range(0, len(retry), 14):
            batch_r = retry[i : i + 14]
            fb = [
                fmt_fn(
                    f"Complete the following Python function:\n\n{tasks[t_idx][1]}\n\n"
                    f"Previous attempt failed with:\n{err}\n\nFix it. Output ONLY valid Python code."
                )
                for t_idx, err in batch_r
            ]
            enc2 = tok(fb, return_tensors="pt", padding=True).to(device)
            in_len2 = enc2["input_ids"].shape[1]
            out_s = model.generate(
                **enc2,
                max_new_tokens=384,
                do_sample=True,
                temperature=0.55,
                top_p=0.92,
                num_return_sequences=3,
                pad_token_id=tok.eos_token_id,
            )
            for j, (t_idx, _e) in enumerate(batch_r):
                _tid, pr, tc, ep = tasks[t_idx]
                for r_k in range(3):
                    ok_k, _ = verify_humaneval(
                        tok.decode(out_s[j * 3 + r_k][in_len2:], skip_special_tokens=True), pr, tc, ep
                    )
                    if ok_k:
                        bo4_ok += 1
                        break

    return greedy_ok, bo4_ok, time.time() - t0


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 222: Top-K Softmax Orthogonal Neural Chord Fusion")
    parser.add_argument("--cascade", type=str, default=None, help="Path to .soma_cascade archive")
    parser.add_argument("--max-tasks", type=int, default=164, help="Number of HumanEval tasks (default: 164)")
    parser.add_argument("--temperature", type=float, default=0.15, help="Softmax temperature for chord blending")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    cascade_path = resolve_cascade_path(args.cascade)

    print("=" * 94)
    print(f"WAVE 222 (MOONSHOT #2): TOP-K SOFTMAX ORTHOGONAL NEURAL CHORD FUSION on {hw}")
    print(f"Cascade: {cascade_path} | Temp: {args.temperature}")
    print("=" * 94, flush=True)

    ds = load_dataset("openai/openai_humaneval", split="test")
    tasks = [(row["task_id"], row["prompt"], row["test"], row["entry_point"]) for row in ds][: args.max_tasks]
    n_total = len(tasks)

    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    def fmt(usr_p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": HE_SYS}, {"role": "user", "content": usr_p}],
            tokenize=False,
            add_generation_prompt=True,
        )

    raw_user_prompts = [f"Complete the following Python function:\n\n{p}" for _tid, p, _tc, _ep in tasks]
    prompts = [fmt(up) for up in raw_user_prompts]

    carts15 = unpack_1p5b_carts(cascade_path, list(SKILL_TRAIN_BANK.keys()), device)
    router_arms = [arm for arm in SKILL_TRAIN_BANK if arm in carts15]
    if not router_arms:
        raise RuntimeError(f"No matching coding/math/regex/graph 1.5B cartridges found in {cascade_path}")
    print(f"  [Router] Active arms ({len(router_arms)}): {router_arms}", flush=True)

    m15 = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m15.eval()
    quantize_spine_asym_4bit_inplace(m15, 64)
    n15 = len(m15.model.layers)
    full15 = {0, 4, 8, 12, 16, 20, 24, n15 - 1}
    for i in range(n15):
        m15.model.layers[i] = O1MaskWrapper(m15.model.layers[i], sink=4, win=128, enabled=(i not in full15))

    logits = build_dual_view_ridge_router(
        tok, m15.get_input_embeddings(), router_arms, raw_user_prompts, device, lam=0.005
    )

    keys15 = sorted(set().union(*[c.keys() for c in carts15.values()]))
    bw15 = {k: getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys15}
    rn15 = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in bw15.items()}

    sched_argmax = build_chord_schedule(logits, router_arms, top_k=1, temperature=args.temperature)
    sched_top2 = build_chord_schedule(logits, router_arms, top_k=2, temperature=args.temperature)
    sched_top3 = build_chord_schedule(logits, router_arms, top_k=3, temperature=args.temperature)

    print(
        f"  [Schedules] argmax={len(sched_argmax)} groups | chord_top2={len(sched_top2)} groups | chord_top3={len(sched_top3)} groups",
        flush=True,
    )

    arg_g, arg_bo4, arg_s = evaluate_bo4_schedule(
        m15, tok, device, tasks, prompts, fmt, bw15, rn15, carts15, sched_argmax
    )
    print(f"  [1. argmax (Top-1)]     Greedy={arg_g}/{n_total} | Bo4={arg_bo4}/{n_total} ({arg_bo4/n_total*100:.1f}%) | {arg_s:.1f}s", flush=True)

    c2_g, c2_bo4, c2_s = evaluate_bo4_schedule(
        m15, tok, device, tasks, prompts, fmt, bw15, rn15, carts15, sched_top2
    )
    print(f"  [2. chord_top2 (Top-2)] Greedy={c2_g}/{n_total} | Bo4={c2_bo4}/{n_total} ({c2_bo4/n_total*100:.1f}%) | {c2_s:.1f}s", flush=True)

    c3_g, c3_bo4, c3_s = evaluate_bo4_schedule(
        m15, tok, device, tasks, prompts, fmt, bw15, rn15, carts15, sched_top3
    )
    print(f"  [3. chord_top3 (Top-3)] Greedy={c3_g}/{n_total} | Bo4={c3_bo4}/{n_total} ({c3_bo4/n_total*100:.1f}%) | {c3_s:.1f}s", flush=True)

    if c2_bo4 >= c3_bo4:
        chord_ok, best_chord_arm = c2_bo4, "chord_top2"
    else:
        chord_ok, best_chord_arm = c3_bo4, "chord_top3"

    delta_tasks = chord_ok - arg_bo4
    verdict = "KEEP" if delta_tasks > 0 else "KILL"
    elapsed_s = round(time.time() - t0, 2)

    out_obj = {
        "wave": "wave222_neural_chord_fusion",
        "hardware": hw,
        "cascade_path": str(cascade_path),
        "benchmark": "openai/openai_humaneval",
        "n_total": n_total,
        "router_arms": router_arms,
        "temperature": args.temperature,
        "argmax_greedy_ok": arg_g,
        "argmax_ok": arg_bo4,
        "argmax_pct": round(arg_bo4 / n_total * 100.0, 2),
        "chord_top2_greedy_ok": c2_g,
        "chord_top2_ok": c2_bo4,
        "chord_top2_pct": round(c2_bo4 / n_total * 100.0, 2),
        "chord_top3_greedy_ok": c3_g,
        "chord_top3_ok": c3_bo4,
        "chord_top3_pct": round(c3_bo4 / n_total * 100.0, 2),
        "best_chord_arm": best_chord_arm,
        "chord_ok": chord_ok,
        "delta_tasks": delta_tasks,
        "elapsed_s": elapsed_s,
        "verdict": verdict,
    }
    Path("/tmp/wave222_chord_results.json").write_text(json.dumps(out_obj, indent=2))
    print(
        f"\nWAVE 222 VERDICT: {verdict} | argmax={arg_bo4}/{n_total} vs {best_chord_arm}={chord_ok}/{n_total} | delta={delta_tasks:+d} tasks | {elapsed_s:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
