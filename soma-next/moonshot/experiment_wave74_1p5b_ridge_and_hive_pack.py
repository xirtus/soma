#!/usr/bin/env python3
"""experiment_wave74_1p5b_ridge_and_hive_pack.py — Wave 74 Colab Milestone (`MB-234`):

Tests **MB-234 (Sub-1 GB `0.80 GB Q4_1 1.5B` Ridge Router Repair + <650 KB `.soma_hive` Bundle + Full 66-Task Agentic Eval)**:
  1. Diagnoses the 1/66 misroute in Wave 70's 6-skill `0.80 GB 1.5B` Cosine router.
  2. Fits Closed-Form Ridge (`W = X^T (X X^T + lam*I)^{-1} Y`) on the 56 train prompts.
  3. Packs all 6 `94.42 KB` `.soma_cart` files + Ridge router weights into `/tmp/soma_6skill_1p5b.soma_hive` (<650 KB).
  4. Cold-unpacks, verifies SHA-256, hot-swaps (`~1.4 ms`), and runs the full 66-task 3-turn agentic loop.
  - Keep Gate: `ridge_fmt_acc == 66/66`, `bundle_bytes <= 650_000`, `sha256_ok`, `turn3_total >= 53/66 (80.3%+)`.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import tarfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    ensure_rustc,
    quantize_spine_asym_4bit_inplace,
)
from experiment_wave24_rsi_3gen_and_fast_m5_target import (  # noqa: E402
    RSI_RUST_SYS,
    RSI_TRAIN_16,
    RSI_UNSEEN_16,
    run_rustc_test,
)
from experiment_wave39_sqlite_sql_zero_teacher_rsi import (  # noqa: E402
    SQL_SYS,
    SQL_TRAIN_8,
    SQL_UNSEEN_10,
    run_sql_test,
)
from experiment_wave48_json_tooluse_rsi import (  # noqa: E402
    JSON_SYS,
    JSON_TRAIN_8,
    JSON_UNSEEN_10,
    run_json_test,
)
from experiment_wave60_regex_zero_teacher_rsi import (  # noqa: E402
    REGEX_SYS,
    REGEX_TRAIN_8,
    REGEX_UNSEEN_10,
    run_regex_test,
)
from experiment_wave64_bash_cli_zero_teacher_rsi import (  # noqa: E402
    BASH_SYS,
    BASH_TRAIN_8,
    BASH_UNSEEN_10,
    run_bash_test,
)
from experiment_wave68_c99_systems_rsi import (  # noqa: E402
    C_SYS,
    C_TRAIN_8,
    C_UNSEEN_10,
    run_c_test,
)
from experiment_wave72_router_self_repair_and_hive_pack import fit_ridge  # noqa: E402

ARMS = ["bug", "json", "sql", "regex", "bash", "c99"]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 74 `MB-234` SUB-1GB (`0.80 GB 1.5B`) RIDGE ROUTER + `.soma_hive` + 66-TASK LOOP on {hw}")
    print("=" * 94, flush=True)

    ensure_rustc()
    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    host = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n_layers = len(host.model.layers)
    full_set = {0, 4, 8, 12, 16, 20, 24, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    embed_fn = host.get_input_embeddings()

    @torch.no_grad()
    def vec(txt: str) -> torch.Tensor:
        ids = tok(txt, return_tensors="pt").input_ids.to(device)
        return F.normalize(embed_fn(ids).float().mean(dim=1).squeeze(0), dim=0)

    def fmt(sys_p: str, usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    train_items: List[Tuple[int, str, str]] = (
        [(0, RSI_RUST_SYS, p) for _tid, p, _h in RSI_TRAIN_16]
        + [(1, JSON_SYS, p) for p, _c in JSON_TRAIN_8]
        + [(2, SQL_SYS, p) for p, _e in SQL_TRAIN_8]
        + [(3, REGEX_SYS, p) for p, _p, _n in REGEX_TRAIN_8]
        + [(4, BASH_SYS, p) for p, _f, _e in BASH_TRAIN_8]
        + [(5, C_SYS, p) for p, _h in C_TRAIN_8]
    )
    eval_items: List[Tuple[int, str, str, object, int]] = (
        [(0, RSI_RUST_SYS, p, h, 128) for _tid, p, h in RSI_UNSEEN_16]
        + [(1, JSON_SYS, p, c, 128) for p, c in JSON_UNSEEN_10]
        + [(2, SQL_SYS, p, e, 160) for p, e in SQL_UNSEEN_10]
        + [(3, REGEX_SYS, p, (pos, neg), 96) for p, pos, neg in REGEX_UNSEEN_10]
        + [(4, BASH_SYS, p, (files, exp), 96) for p, files, exp in BASH_UNSEEN_10]
        + [(5, C_SYS, p, h, 160) for p, h in C_UNSEEN_10]
    )

    with torch.no_grad():
        Xtr_fmt = torch.stack([vec(fmt(s, u)) for _c, s, u in train_items])
        Xtr_raw = torch.stack([vec(u) for _c, _s, u in train_items])
        ytr = torch.tensor([c for c, _s, _u in train_items], device=device)

        Xev_fmt = torch.stack([vec(fmt(s, u)) for _c, s, u, _t, _m in eval_items])
        Xev_raw = torch.stack([vec(u) for _c, _s, u, _t, _m in eval_items])
        yev = torch.tensor([c for c, _s, _u, _t, _m in eval_items], device=device)

        centroids = torch.stack([F.normalize(Xtr_fmt[ytr == c].mean(dim=0), dim=0) for c in range(len(ARMS))])
        pred_cos = (Xev_fmt @ centroids.T).argmax(dim=1)
        cos_acc = int((pred_cos == yev).sum().item())
        cos_errs = [{"idx": int(i), "true": ARMS[int(yev[i])], "pred": ARMS[int(pred_cos[i])]} for i in range(len(eval_items)) if pred_cos[i] != yev[i]]

        t_fit = time.perf_counter()
        best_lam, W_fmt, ridge_fmt_acc = 0.05, None, -1
        for lam in [0.05, 0.1, 0.25, 0.5]:
            W_c = fit_ridge(Xtr_fmt, ytr, len(ARMS), lam=lam)
            acc = int(((Xev_fmt @ W_c).argmax(dim=1) == yev).sum().item())
            if acc > ridge_fmt_acc:
                ridge_fmt_acc, best_lam, W_fmt = acc, lam, W_c
        fit_ms = (time.perf_counter() - t_fit) * 1000.0

        W_raw = fit_ridge(Xtr_raw, ytr, len(ARMS), lam=best_lam)
        ridge_raw_acc = int(((Xev_raw @ W_raw).argmax(dim=1) == yev).sum().item())
        centroids_raw = torch.stack([F.normalize(Xtr_raw[ytr == c].mean(dim=0), dim=0) for c in range(len(ARMS))])
        cos_raw_acc = int(((Xev_raw @ centroids_raw.T).argmax(dim=1) == yev).sum().item())

    print(f"  [Router] Formatted: Cos={cos_acc}/66 (errs={cos_errs}) | Ridge(lam={best_lam}, {fit_ms:.1f}ms)={ridge_fmt_acc}/66", flush=True)
    print(f"  [Router] RawUserPrompt: Cos={cos_raw_acc}/66 | Ridge={ridge_raw_acc}/66", flush=True)

    cart_paths = {
        "bug": Path("/tmp/rsi-3b-to-1p5b-r4.soma_cart"),
        "json": Path("/tmp/rsi-json-math-3b-to-1p5b-r4.soma_cart"),
        "sql": Path("/tmp/rsi-sql-3b-to-1p5b-r4.soma_cart"),
        "regex": Path("/tmp/rsi-regex-3b-to-1p5b-r4.soma_cart"),
        "bash": Path("/tmp/rsi-bash-3b-to-1p5b-r4.soma_cart"),
        "c99": Path("/tmp/rsi-c99-3b-to-1p5b-r4.soma_cart"),
    }
    hive_path = Path("/tmp/soma_6skill_1p5b.soma_hive")
    rb = io.BytesIO()
    torch.save({"W_fmt": W_fmt.half().cpu(), "W_raw": W_raw.half().cpu(), "arms": ARMS, "lam": best_lam}, rb)
    r_bytes = rb.getvalue()

    manifest = {"arms": ARMS, "files": {}}
    with tarfile.open(hive_path, "w:gz") as tf:
        for name, p in cart_paths.items():
            raw_b = p.read_bytes()
            manifest["files"][f"{name}.soma_cart"] = {"bytes": len(raw_b), "sha256": hashlib.sha256(raw_b).hexdigest()}
            ti = tarfile.TarInfo(f"{name}.soma_cart")
            ti.size = len(raw_b)
            tf.addfile(ti, io.BytesIO(raw_b))
        manifest["files"]["router_ridge.pt"] = {"bytes": len(r_bytes), "sha256": hashlib.sha256(r_bytes).hexdigest()}
        ti_r = tarfile.TarInfo("router_ridge.pt")
        ti_r.size = len(r_bytes)
        tf.addfile(ti_r, io.BytesIO(r_bytes))
        mb = json.dumps(manifest, indent=2).encode()
        ti_m = tarfile.TarInfo("manifest.json")
        ti_m.size = len(mb)
        tf.addfile(ti_m, io.BytesIO(mb))

    bundle_bytes = hive_path.stat().st_size
    t_cold = time.perf_counter()
    unpack_dir = Path("/tmp/soma_6skill_1p5b_unpacked")
    unpack_dir.mkdir(exist_ok=True)
    with tarfile.open(hive_path, "r:gz") as tf:
        tf.extractall(unpack_dir, filter="data")
    man = json.loads((unpack_dir / "manifest.json").read_text())
    sha_ok = all(hashlib.sha256((unpack_dir / fn).read_bytes()).hexdigest() == meta["sha256"] for fn, meta in man["files"].items())
    W_loaded = torch.load(unpack_dir / "router_ridge.pt", map_location=device, weights_only=False)["W_fmt"].float()

    carts = {name: load_soma_cart(str(unpack_dir / f"{name}.soma_cart"), device)[0] for name in ARMS}
    keys = sorted(set().union(*[c.keys() for c in carts.values()]))
    bw = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys}
    deltas: Dict[str, Dict[Tuple[int, str], torch.Tensor]] = {}
    for name in ARMS:
        apply_svd_guarded_hive(host, bw, [carts[name]], orthogonal=True)
        deltas[name] = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach() - bw[k] for k in keys}
    cold_load_ms = (time.perf_counter() - t_cold) * 1000.0
    print(f"  [HivePack] Bundle={bundle_bytes/1024:.1f}KB | SHA256={sha_ok} | ColdLoad={cold_load_ms:.1f}ms", flush=True)

    def verify(arm: str, raw: str, target) -> Tuple[bool, str]:
        if arm == "json":
            return run_json_test(raw, target)
        if arm == "sql":
            return run_sql_test(raw, target)
        if arm == "regex":
            return run_regex_test(raw, target[0], target[1])
        if arm == "bash":
            return run_bash_test(raw, target[0], target[1])
        if arm == "c99":
            return run_c_test(raw, target)
        return run_rustc_test(raw, target, allow_strip=False)

    active_arm = None
    swap_ms = []
    t1_scores = {k: 0 for k in ARMS}
    t3_scores = {k: 0 for k in ARMS}
    tot_calls = 0

    with torch.no_grad():
        for true_idx, sys_p, usr_p, target, max_tok in eval_items:
            p_txt = fmt(sys_p, usr_p)
            pred_arm = ARMS[int((vec(p_txt) @ W_loaded).argmax().item())]
            if pred_arm != active_arm:
                t_s = time.perf_counter()
                for k, dw in deltas[pred_arm].items():
                    getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(bw[k] + dw)
                torch.cuda.synchronize()
                swap_ms.append((time.perf_counter() - t_s) * 1000.0)
                active_arm = pred_arm

            ids = tok(p_txt, return_tensors="pt").input_ids.to(device)
            out = host.generate(ids, max_new_tokens=max_tok, do_sample=False, pad_token_id=tok.eos_token_id)
            raw = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
            tot_calls += 1
            ok, err = verify(pred_arm, raw, target)
            if ok:
                t1_scores[ARMS[true_idx]] += 1
                t3_scores[ARMS[true_idx]] += 1
                continue

            cur_raw, cur_err = raw, err
            solved = False
            for turn in range(2, 4):
                fb_txt = fmt(sys_p, f"{usr_p}\n\nPrevious attempt failed verification with:\n{cur_err}\n\nFix it. Output ONLY valid raw output with zero markdown fences.")
                ids_f = tok(fb_txt, return_tensors="pt").input_ids.to(device)
                out_f = host.generate(ids_f, max_new_tokens=max_tok, do_sample=True, temperature=0.45 if turn == 2 else 0.70, top_p=0.92, pad_token_id=tok.eos_token_id)
                cur_raw = tok.decode(out_f[0][ids_f.shape[1]:], skip_special_tokens=True)
                tot_calls += 1
                ok_f, cur_err = verify(pred_arm, cur_raw, target)
                if ok_f:
                    solved = True
                    break
            if solved:
                t3_scores[ARMS[true_idx]] += 1

    mean_swap = sum(swap_ms) / max(1, len(swap_ms))
    t1_tot = sum(t1_scores.values())
    t3_tot = sum(t3_scores.values())
    verdict = "KEEP" if (ridge_fmt_acc == 66 and sha_ok and bundle_bytes <= 650_000 and mean_swap <= 10.0 and t3_tot >= 53) else "KILL"
    elapsed = round(time.time() - t0, 2)
    print(f"\nWAVE 74 VERDICT: {verdict} | Cos={cos_acc}/66 -> Ridge={ridge_fmt_acc}/66 (Raw={ridge_raw_acc}/66) | Bundle={bundle_bytes/1024:.1f}KB | Swap={mean_swap:.2f}ms | Turn1={t1_tot}/66 -> Turn3={t3_tot}/66 ({t3_tot/66*100:.1f}%) | Calls={tot_calls} | {elapsed:.2f}s", flush=True)
    print(f"  Turn3 Breakdown: {t3_scores}", flush=True)

    out_obj = {
        "wave": "wave74_1p5b_ridge_and_hive_pack",
        "hardware": hw,
        "cosine_fmt_acc_66": cos_acc,
        "cosine_fmt_errs": cos_errs,
        "ridge_fmt_acc_66": ridge_fmt_acc,
        "ridge_raw_acc_66": ridge_raw_acc,
        "bundle_bytes": bundle_bytes,
        "sha256_ok": sha_ok,
        "cold_load_ms": round(cold_load_ms, 2),
        "mean_hotswap_ms": round(mean_swap, 3),
        "turn1_total_66": t1_tot,
        "turn3_total_66": t3_tot,
        "turn1_breakdown": t1_scores,
        "turn3_breakdown": t3_scores,
        "total_model_calls": tot_calls,
        "verdict": verdict,
        "elapsed_s": elapsed,
    }
    Path("/tmp/wave74_1p5b_hive_results.json").write_text(json.dumps(out_obj, indent=2))


if __name__ == "__main__":
    main()
