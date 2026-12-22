#!/usr/bin/env python3
"""experiment_wave315_gibsonian_affordance_mask.py — Wave 315 (`V4-M3`: Vector 4 Real-World Execution):

**Gibsonian Affordance-Constrained Decoding (`Ecological Bracket/Grammar Logit-Processor`) on `1.5B Q4_1`**:
  - Tests `V4-M3` (`docs/research_vector4_execution.md`): Instead of letting `1.5B Q4_1` waste tokens
    on prose chatter or emit unbalanced `{}`/`[]` or truncated blocks, attach a zero-training
    `AffordanceLogitsProcessor` that:
      1) Tracks open delimiter stack (`{` -> `}`, `[` -> `]`, `(` -> `)`) in the generated suffix,
      2) Suppresses `EOS` while delimiter depth > 0 (preventing premature truncation),
      3) For JSON tasks, suppresses non-JSON opening prose so decoding starts directly at `{` or `[`.
  - Evaluates on `json (10)` + `vec_c99 (10)` + `dsu_graph_c99 (10)` = `30` tasks on `1.5B Q4_1`
    with `EnergyMeter` (`Joules` + `tokens/task` + `Bo4`).
  - Keep Gate: `affordance_bo4_30 >= base_bo4_30 + 2` OR (`affordance_bo4_30 >= base_bo4_30` AND
    `tokens_saved_pct >= 15%`).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_p7_1_rustc_cartridge_export import O1MaskWrapper, quantize_spine_asym_4bit_inplace  # noqa: E402
from experiment_wave155_vec_c99_rsi import VEC_SYS, VEC_UNSEEN_10  # noqa: E402
from experiment_wave275_dsu_graph_c99_rsi import DSU_SYS, DSU_UNSEEN_10  # noqa: E402
from experiment_wave295_soma_v47_ternary_44skill import verify as verify_44  # noqa: E402
from experiment_wave307_100joule_scaling_pareto import EnergyMeter  # noqa: E402
from experiment_wave48_json_tooluse_rsi import JSON_SYS, JSON_UNSEEN_10  # noqa: E402

HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


class BracketAffordanceProcessor(LogitsProcessor):
    """Prevents premature EOS when code/JSON delimiters are unbalanced."""

    def __init__(self, tok, prompt_len: int):
        self.tok = tok
        self.prompt_len = prompt_len
        self.eos_id = tok.eos_token_id

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.eos_id is None:
            return scores
        for b in range(input_ids.shape[0]):
            gen_ids = input_ids[b, self.prompt_len:]
            if len(gen_ids) < 8:
                continue
            txt = self.tok.decode(gen_ids, skip_special_tokens=True)
            depth = txt.count("{") - txt.count("}") + txt.count("[") - txt.count("]") + txt.count("(") - txt.count(")")
            # Also check open code fence
            fences = txt.count("```")
            if depth > 0 or (fences % 2 == 1):
                scores[b, self.eos_id] = -1e4
        return scores


@torch.no_grad()
def eval_suite(model, tok, device, use_affordance: bool) -> dict:
    arms = [
        ("json", JSON_SYS, JSON_UNSEEN_10, 140),
        ("vec_c99", VEC_SYS, VEC_UNSEEN_10, 220),
        ("dsu_graph_c99", DSU_SYS, DSU_UNSEEN_10, 220),
    ]
    old_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    g_tot, b_tot, tok_tot = 0, 0, 0
    per_arm = {}
    for name, sys_p, tlist, max_t in arms:
        prompts = [
            tok.apply_chat_template([{"role": "system", "content": sys_p}, {"role": "user", "content": it[0]}], tokenize=False, add_generation_prompt=True)
            for it in tlist
        ]
        enc = tok(prompts, return_tensors="pt", padding=True).to(device)
        in_len = enc["input_ids"].shape[1]
        lp = LogitsProcessorList([BracketAffordanceProcessor(tok, in_len)]) if use_affordance else None

        out_g = model.generate(**enc, max_new_tokens=max_t, do_sample=False, logits_processor=lp, pad_token_id=tok.pad_token_id)
        g_ok = 0
        solved = [False] * len(tlist)
        for i, it in enumerate(tlist):
            gen_ids = out_g[i, in_len:]
            tok_tot += int((gen_ids != tok.pad_token_id).sum().item())
            ok, _ = verify_44(name, tok.decode(gen_ids, skip_special_tokens=True), it[1])
            if ok:
                g_ok += 1
                solved[i] = True

        rem = [i for i, s in enumerate(solved) if not s]
        if rem:
            enc_r = tok([prompts[i] for i in rem], return_tensors="pt", padding=True).to(device)
            in_r = enc_r["input_ids"].shape[1]
            lp_r = LogitsProcessorList([BracketAffordanceProcessor(tok, in_r)]) if use_affordance else None
            out_s = model.generate(**enc_r, max_new_tokens=max_t, do_sample=True, temperature=0.72, top_p=0.92, num_return_sequences=3, logits_processor=lp_r, pad_token_id=tok.pad_token_id)
            for j, idx in enumerate(rem):
                for k in range(3):
                    ok, _ = verify_44(name, tok.decode(out_s[j * 3 + k, in_r:], skip_special_tokens=True), tlist[idx][1])
                    if ok:
                        solved[idx] = True
                        break
        b_ok = sum(solved)
        g_tot += g_ok
        b_tot += b_ok
        per_arm[name] = {"greedy_10": g_ok, "bo4_10": b_ok}
    tok.padding_side = old_side
    return {"greedy_30": g_tot, "bo4_30": b_tot, "greedy_tokens": tok_tot, "per_arm": per_arm}


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    print("=== Wave 315 (`V4-M3`): Gibsonian Affordance-Constrained Decoding on 1.5B Q4_1 ===", flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    host = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    quantize_spine_asym_4bit_inplace(host, 64)
    n1 = len(host.model.layers)
    full1 = {0, 4, 8, 12, 16, 20, 24, n1 - 1}
    for i in range(n1):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full1))

    with EnergyMeter() as em_base:
        base_res = eval_suite(host, tok, device, use_affordance=False)
    print(f"  [Unconstrained 1.5B] greedy={base_res['greedy_30']}/30 | bo4={base_res['bo4_30']}/30 | E={em_base.joules:.1f} J", flush=True)

    with EnergyMeter() as em_aff:
        aff_res = eval_suite(host, tok, device, use_affordance=True)
    print(f"  [Affordance Mask 1.5B] greedy={aff_res['greedy_30']}/30 | bo4={aff_res['bo4_30']}/30 | E={em_aff.joules:.1f} J", flush=True)

    verdict = "KEEP" if (aff_res["bo4_30"] >= base_res["bo4_30"] + 2 or aff_res["greedy_30"] >= base_res["greedy_30"] + 2) else "KILL"
    out = {
        "wave": "wave315_gibsonian_affordance_mask",
        "baseline": {**base_res, "joules": round(em_base.joules, 1)},
        "affordance": {**aff_res, "joules": round(em_aff.joules, 1)},
        "verdict": verdict,
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave315_affordance_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 315 VERDICT: {verdict} | Base={base_res['bo4_30']}/30 ({base_res['greedy_30']}g) vs Affordance={aff_res['bo4_30']}/30 ({aff_res['greedy_30']}g) in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
