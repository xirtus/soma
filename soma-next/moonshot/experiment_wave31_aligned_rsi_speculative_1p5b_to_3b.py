#!/usr/bin/env python3
"""experiment_wave31_aligned_rsi_speculative_1p5b_to_3b.py — Wave 31 Colab Fast Local RSI Breakthrough:

Tests **MB-191: Co-Evolved `0.80 GB 1.5B-RSI` -> `1.55 GB 3B-RSI` Aligned Speculative Draft-Verify**:
  - Hypothesis: Standard `1.5B -> 3B` speculative decoding suffers low acceptance when `3B` has an
    RSI cartridge (`11/16`) that `1.5B` lacks (`0/16`). Because **Wave 30 (`MB-189`)** distilled `3B`'s
    exact self-play distribution into `0.80 GB 1.5B` (`94.4 KB` `rsi-3b-to-1p5b-r4.soma_cart`, `11/16`),
    both models now share the same zero-fence Rust RSI distribution!
  - Compares on `RSI_UNSEEN_16`:
      1. `3B-RSI` Standard Greedy AR (baseline `1x` forward passes)
      2. `Unaligned 1.5B-Base -> 3B-RSI` Speculative (`K=5` draft tokens/step)
      3. `Aligned 1.5B-RSI -> 3B-RSI` Speculative (`K=5` draft tokens/step, `100%` bit-exact `3B-RSI` output!)
  - Keep Gate: `Aligned 1.5B-RSI -> 3B-RSI` achieves `16/16 (100%)` bit-exact match with `3B-RSI`,
    raises draft token acceptance `>= +15.0 pp` over `Unaligned 1.5B-Base`, and cuts `3B` forward passes `>= 60.0%`!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    quantize_spine_asym_4bit_inplace,
)
from experiment_wave24_rsi_3gen_and_fast_m5_target import (  # noqa: E402
    RSI_RUST_SYS,
    RSI_UNSEEN_16,
)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 31 CO-EVOLVED `0.80 GB 1.5B-RSI -> 1.55 GB 3B-RSI` ALIGNED SPECULATIVE DECODE on {hw}")
    print("=" * 94, flush=True)

    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tk = AutoTokenizer.from_pretrained(HOST_3B)

    md3 = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    md3.eval()
    for p in md3.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(md3, 64)
    nl3 = len(md3.model.layers)
    fs3 = {0, 4, 8, 12, 16, 20, 24, 28, nl3 - 1}
    for i in range(nl3):
        md3.model.layers[i] = O1MaskWrapper(md3.model.layers[i], sink=4, win=128, enabled=(i not in fs3))

    md15 = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    md15.eval()
    for p in md15.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(md15, 64)
    nl15 = len(md15.model.layers)
    fs15 = {0, 4, 8, 12, 16, 20, 24, nl15 - 1}
    for i in range(nl15):
        md15.model.layers[i] = O1MaskWrapper(md15.model.layers[i], sink=4, win=128, enabled=(i not in fs15))

    # Load Wave 27/24 kept 3B RSI cart + Wave 30 kept 1.5B RSI cart!
    p3 = Path("/tmp/rsi-monotone-gen1-r4.soma_cart")
    if not p3.exists():
        p3 = Path("/tmp/rsi-rust-gen3-r4.soma_cart")
    c3 = load_soma_cart(str(p3), device)[0]
    bw3 = {k: getattr(md3.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in c3.keys()}
    apply_svd_guarded_hive(md3, bw3, [c3], orthogonal=True)

    p15 = Path("/tmp/rsi-3b-to-1p5b-r4.soma_cart")
    c15 = load_soma_cart(str(p15), device)[0]
    bw15 = {k: getattr(md15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in c15.keys()}

    def fmt(usr_p: str) -> str:
        return tk.apply_chat_template([{"role": "system", "content": RSI_RUST_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    # 1. Exact 3B-RSI Greedy Reference Sequences
    ref_seqs: List[List[int]] = []
    ref_fwds = 0
    with torch.no_grad():
        for _tid, buggy, _harn in RSI_UNSEEN_16:
            p_ids = tk(fmt(buggy), return_tensors="pt").input_ids.to(device)
            o = md3(input_ids=p_ids, use_cache=True)
            ref_fwds += 1
            kv = o.past_key_values
            seq = [int(o.logits[0, -1, :].argmax().item())]
            while len(seq) < 96 and seq[-1] != tk.eos_token_id:
                o = md3(input_ids=torch.tensor([[seq[-1]]], device=device), past_key_values=kv, use_cache=True)
                ref_fwds += 1
                seq.append(int(o.logits[0, -1, :].argmax().item()))
                kv = o.past_key_values
            ref_seqs.append(seq)

    @torch.no_grad()
    def run_spec_arm(arm_name: str, align_1p5b: bool) -> dict:
        if align_1p5b:
            apply_svd_guarded_hive(md15, bw15, [c15], orthogonal=True)
        else:
            apply_svd_guarded_hive(md15, bw15, [], orthogonal=True)

        K_DRAFT = 5
        tgt_fwds = 0
        proposed_tot = 0
        accepted_tot = 0
        bit_exact = 0
        t_a0 = time.perf_counter()

        for idx_t, (_tid, buggy, _harn) in enumerate(RSI_UNSEEN_16):
            p_ids = tk(fmt(buggy), return_tensors="pt").input_ids.to(device)
            ctx = p_ids[0].tolist()
            o0 = md3(input_ids=p_ids, use_cache=False)
            tgt_fwds += 1
            out_seq = [int(o0.logits[0, -1, :].argmax().item())]
            ctx.append(out_seq[-1])

            while len(out_seq) < 96 and out_seq[-1] != tk.eos_token_id:
                # 1.5B drafts K_DRAFT tokens fast
                d_ids = torch.tensor([ctx], device=device)
                od = md15(input_ids=d_ids, use_cache=True)
                kvd = od.past_key_values
                nxt_d = int(od.logits[0, -1, :].argmax().item())
                draft = [nxt_d]
                for _ in range(K_DRAFT - 1):
                    if nxt_d == tk.eos_token_id or len(out_seq) + len(draft) >= 96:
                        break
                    od = md15(input_ids=torch.tensor([[nxt_d]], device=device), past_key_values=kvd, use_cache=True)
                    nxt_d = int(od.logits[0, -1, :].argmax().item())
                    draft.append(nxt_d)
                    kvd = od.past_key_values

                # 3B verifies all draft tokens in 1 single parallel pass!
                ov = md3(input_ids=torch.tensor([ctx + draft], device=device), use_cache=False)
                tgt_fwds += 1
                bp = len(ctx) - 1
                preds = ov.logits[0, bp : bp + len(draft) + 1, :].argmax(dim=-1).tolist()

                proposed_tot += len(draft)
                acc_all = True
                for j, dt in enumerate(draft):
                    tt = preds[j]
                    out_seq.append(tt)
                    ctx.append(tt)
                    if tt == dt:
                        accepted_tot += 1
                    if tt != dt or len(out_seq) >= 96 or tt == tk.eos_token_id:
                        acc_all = False
                        break
                if acc_all and len(out_seq) < 96 and out_seq[-1] != tk.eos_token_id:
                    bt = preds[len(draft)]
                    out_seq.append(bt)
                    ctx.append(bt)

            if out_seq[: len(ref_seqs[idx_t])] == ref_seqs[idx_t]:
                bit_exact += 1

        wall = time.perf_counter() - t_a0
        acc_rate = accepted_tot / max(proposed_tot, 1) * 100.0
        fwd_cut = (1.0 - tgt_fwds / max(ref_fwds, 1)) * 100.0
        print(
            f"  [{arm_name}] BitExact={bit_exact}/16 | AcceptRate={acc_rate:.1f}% ({accepted_tot}/{proposed_tot}) | "
            f"3B Forwards={ref_fwds}->{tgt_fwds} (-{fwd_cut:.1f}%) | Wall={wall:.1f}s",
            flush=True,
        )
        return {
            "arm": arm_name,
            "bit_exact_16": bit_exact,
            "accept_rate_pct": round(acc_rate, 2),
            "target_forwards": tgt_fwds,
            "forward_cut_pct": round(fwd_cut, 2),
            "wall_s": round(wall, 2),
        }

    unaligned = run_spec_arm("Unaligned_1p5B_Base->3B_RSI", align_1p5b=False)
    aligned = run_spec_arm("Aligned_1p5B_RSI->3B_RSI", align_1p5b=True)

    acc_lift = aligned["accept_rate_pct"] - unaligned["accept_rate_pct"]
    keep = (aligned["bit_exact_16"] == 16) and (acc_lift >= 15.0) and (aligned["forward_cut_pct"] >= 60.0)
    out = {
        "wave": "Wave31_CoEvolved_Aligned_Speculative_1p5B_to_3B",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "ref_3b_forwards": ref_fwds,
        "unaligned": unaligned,
        "aligned": aligned,
        "accept_rate_lift_pp": round(acc_lift, 2),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/wave31_aligned_spec_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== [MB-191 VERDICT: {out['verdict']} | Accept {unaligned['accept_rate_pct']}% -> {aligned['accept_rate_pct']}% ({acc_lift:+.1f} pp!) | 3B Forwards -{aligned['forward_cut_pct']}%] ===", flush=True)


if __name__ == "__main__":
    main()
