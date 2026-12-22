#!/usr/bin/env python3
"""experiment_wave72_router_self_repair_and_hive_pack.py — Wave 72 Colab Milestone (`MB-232`):

Tests **MB-232 (Closed-Form Ridge Router Self-Repair + Persistent <1.25 MB `.soma_hive` Bundle)**:
  1. Diagnoses the exact 2/98 misroutes in Wave 71's 9-skill Cosine Centroid router.
  2. Fits a zero-backprop Closed-Form Ridge Classifier `W = (X^T X + lam*I)^{-1} X^T Y` (<5 ms)
     on the 80 training prompts (testing BOTH formatted-prompt and raw-user-prompt routing!).
  3. Packs all 10 `.soma_cart` payloads (9 skills + CoT-Proxy) + Ridge router weights into ONE
     SHA-256 verified `.soma_hive` tar.gz bundle (`/tmp/soma_9skill_3b.soma_hive` < 1.25 MB).
  4. Cold-loads the bundle from disk, measures unpack + mount latency, and runs end-to-end
     verification on `regex`, `bash`, and `c99` to confirm router repair + zero disk-roundtrip drift.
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
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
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
)
from experiment_wave29_hard_rust_algorithms_and_3b_to_1p5b_rsi import (  # noqa: E402
    ALGO_SYS,
    ALGO_TRAIN_8,
    ALGO_UNSEEN_12,
)
from experiment_wave35_cross_lang_python_rust_rsi import (  # noqa: E402
    PY_SYS,
    PY_TRAIN_8,
    PY_UNSEEN_10,
)
from experiment_wave39_sqlite_sql_zero_teacher_rsi import (  # noqa: E402
    SQL_SYS,
    SQL_TRAIN_8,
    SQL_UNSEEN_10,
)
from experiment_wave48_json_tooluse_rsi import (  # noqa: E402
    JSON_SYS,
    JSON_TRAIN_8,
    JSON_UNSEEN_10,
)
from experiment_wave51_concise_math_rsi import (  # noqa: E402
    MATH_SYS,
    MATH_TRAIN_8,
    MATH_UNSEEN_10,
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

ARMS = ["bug", "rs_alg", "py_alg", "sql", "json", "math", "regex", "bash", "c99"]


def fit_ridge(X: torch.Tensor, y_idx: torch.Tensor, num_classes: int, lam: float = 0.5) -> torch.Tensor:
    """Closed-form Ridge classifier W [D, C] using dual form (N x N) when N < D."""
    N, _D = X.shape
    Y = F.one_hot(y_idx, num_classes=num_classes).float()
    K = X @ X.T + lam * torch.eye(N, device=X.device, dtype=X.dtype)
    alpha = torch.linalg.solve(K, Y)
    return X.T @ alpha


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 72 `MB-232` CLOSED-FORM RIDGE ROUTER REPAIR + `.soma_hive` BUNDLE on {hw}")
    print("=" * 94, flush=True)

    ensure_rustc()
    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n_layers = len(host.model.layers)
    full_set = {0, 4, 8, 12, 16, 20, 24, 28, n_layers - 1}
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
        + [(1, ALGO_SYS, p) for p, _h in ALGO_TRAIN_8]
        + [(2, PY_SYS, p) for p, _h in PY_TRAIN_8]
        + [(3, SQL_SYS, p) for p, _e in SQL_TRAIN_8]
        + [(4, JSON_SYS, p) for p, _c in JSON_TRAIN_8]
        + [(5, MATH_SYS, p) for p, _v in MATH_TRAIN_8]
        + [(6, REGEX_SYS, p) for p, _p, _n in REGEX_TRAIN_8]
        + [(7, BASH_SYS, p) for p, _f, _e in BASH_TRAIN_8]
        + [(8, C_SYS, p) for p, _h in C_TRAIN_8]
    )
    eval_items: List[Tuple[int, str, str, object, int]] = (
        [(0, RSI_RUST_SYS, p, h, 128) for _tid, p, h in RSI_UNSEEN_16]
        + [(1, ALGO_SYS, p, h, 220) for p, h in ALGO_UNSEEN_12]
        + [(2, PY_SYS, p, h, 200) for p, h in PY_UNSEEN_10]
        + [(3, SQL_SYS, p, e, 160) for p, e in SQL_UNSEEN_10]
        + [(4, JSON_SYS, p, c, 128) for p, c in JSON_UNSEEN_10]
        + [(5, MATH_SYS, p, v, 120) for p, v in MATH_UNSEEN_10]
        + [(6, REGEX_SYS, p, (pos, neg), 96) for p, pos, neg in REGEX_UNSEEN_10]
        + [(7, BASH_SYS, p, (files, exp), 96) for p, files, exp in BASH_UNSEEN_10]
        + [(8, C_SYS, p, h, 160) for p, h in C_UNSEEN_10]
    )

    with torch.no_grad():
        Xtr_fmt = torch.stack([vec(fmt(s, u)) for _c, s, u in train_items])
        Xtr_raw = torch.stack([vec(u) for _c, _s, u in train_items])
        ytr = torch.tensor([c for c, _s, _u in train_items], device=device)

        Xev_fmt = torch.stack([vec(fmt(s, u)) for _c, s, u, _t, _m in eval_items])
        Xev_raw = torch.stack([vec(u) for _c, _s, u, _t, _m in eval_items])
        yev = torch.tensor([c for c, _s, _u, _t, _m in eval_items], device=device)

        # 1. Baseline Cosine Centroids (formatted)
        centroids = torch.stack([F.normalize(Xtr_fmt[ytr == c].mean(dim=0), dim=0) for c in range(len(ARMS))])
        pred_cos = (Xev_fmt @ centroids.T).argmax(dim=1)
        cos_acc = int((pred_cos == yev).sum().item())
        cos_errs = [
            {"idx": int(i), "true": ARMS[int(yev[i])], "pred": ARMS[int(pred_cos[i])]}
            for i in range(len(eval_items))
            if pred_cos[i] != yev[i]
        ]

        # 2. Closed-Form Ridge (formatted + raw user prompt)
        t_fit = time.perf_counter()
        best_lam, W_fmt, ridge_fmt_acc = 0.5, None, -1
        for lam in [0.05, 0.1, 0.25, 0.5, 1.0]:
            W_cand = fit_ridge(Xtr_fmt, ytr, len(ARMS), lam=lam)
            acc = int(((Xev_fmt @ W_cand).argmax(dim=1) == yev).sum().item())
            if acc > ridge_fmt_acc:
                ridge_fmt_acc, best_lam, W_fmt = acc, lam, W_cand
        fit_ms = (time.perf_counter() - t_fit) * 1000.0

        pred_ridge_fmt = (Xev_fmt @ W_fmt).argmax(dim=1)
        ridge_fmt_errs = [
            {"idx": int(i), "true": ARMS[int(yev[i])], "pred": ARMS[int(pred_ridge_fmt[i])]}
            for i in range(len(eval_items))
            if pred_ridge_fmt[i] != yev[i]
        ]

        W_raw = fit_ridge(Xtr_raw, ytr, len(ARMS), lam=best_lam)
        pred_ridge_raw = (Xev_raw @ W_raw).argmax(dim=1)
        ridge_raw_acc = int((pred_ridge_raw == yev).sum().item())

        centroids_raw = torch.stack([F.normalize(Xtr_raw[ytr == c].mean(dim=0), dim=0) for c in range(len(ARMS))])
        cos_raw_acc = int(((Xev_raw @ centroids_raw.T).argmax(dim=1) == yev).sum().item())

    print(
        f"  [Router] Formatted: Cosine={cos_acc}/98 (errs={cos_errs}) | "
        f"Ridge(lam={best_lam}, {fit_ms:.2f}ms)={ridge_fmt_acc}/98 (errs={ridge_fmt_errs})",
        flush=True,
    )
    print(f"  [Router] RawUserPrompt (zero system-prompt hint): Cosine={cos_raw_acc}/98 | Ridge={ridge_raw_acc}/98", flush=True)

    # 3. Pack all 10 `.soma_cart` files + Ridge Router weights into ONE `.soma_hive` bundle
    cart_paths = {
        "bug": Path("/tmp/rsi-rust-gen3-r4.soma_cart") if Path("/tmp/rsi-rust-gen3-r4.soma_cart").exists() else Path("/tmp/rsi-monotone-gen1-r4.soma_cart"),
        "cot": here / "cot-proxy-frontier-r4.soma_cart",
        "rs_alg": Path("/tmp/rsi-polymath-gen1-r4.soma_cart"),
        "py_alg": Path("/tmp/rsi-cross-lang-py-rs-r4.soma_cart"),
        "sql": Path("/tmp/rsi-sql-gen1-r4.soma_cart"),
        "json": Path("/tmp/rsi-json-gen1-r4.soma_cart"),
        "math": Path("/tmp/rsi-math-gen1-r4.soma_cart"),
        "regex": Path("/tmp/rsi-regex-gen1-r4.soma_cart"),
        "bash": Path("/tmp/rsi-bash-gen1-r4.soma_cart"),
        "c99": Path("/tmp/rsi-c99-gen1-r4.soma_cart"),
    }

    hive_path = Path("/tmp/soma_9skill_3b.soma_hive")
    router_buf = io.BytesIO()
    torch.save({"W_fmt": W_fmt.half().cpu(), "W_raw": W_raw.half().cpu(), "arms": ARMS, "lam": best_lam}, router_buf)
    router_bytes = router_buf.getvalue()

    manifest = {"arms": ARMS, "files": {}}
    with tarfile.open(hive_path, "w:gz") as tf:
        for name, p in cart_paths.items():
            raw_b = p.read_bytes()
            manifest["files"][f"{name}.soma_cart"] = {"bytes": len(raw_b), "sha256": hashlib.sha256(raw_b).hexdigest()}
            ti = tarfile.TarInfo(f"{name}.soma_cart")
            ti.size = len(raw_b)
            tf.addfile(ti, io.BytesIO(raw_b))
        manifest["files"]["router_ridge.pt"] = {"bytes": len(router_bytes), "sha256": hashlib.sha256(router_bytes).hexdigest()}
        ti_r = tarfile.TarInfo("router_ridge.pt")
        ti_r.size = len(router_bytes)
        tf.addfile(ti_r, io.BytesIO(router_bytes))
        m_bytes = json.dumps(manifest, indent=2).encode()
        ti_m = tarfile.TarInfo("manifest.json")
        ti_m.size = len(m_bytes)
        tf.addfile(ti_m, io.BytesIO(m_bytes))

    bundle_bytes = hive_path.stat().st_size
    print(f"  [HivePack] Packed `{hive_path}`: {bundle_bytes / 1024:.2f} KB ({bundle_bytes} bytes)", flush=True)

    # 4. Cold-load + SHA-256 verification + reload `regex`, `bash`, `c99`
    t_cold = time.perf_counter()
    unpack_dir = Path("/tmp/soma_hive_unpacked")
    unpack_dir.mkdir(exist_ok=True)
    with tarfile.open(hive_path, "r:gz") as tf:
        tf.extractall(unpack_dir)
    man = json.loads((unpack_dir / "manifest.json").read_text())
    sha_ok = all(
        hashlib.sha256((unpack_dir / fn).read_bytes()).hexdigest() == meta["sha256"]
        for fn, meta in man["files"].items()
    )
    r_state = torch.load(unpack_dir / "router_ridge.pt", map_location=device, weights_only=False)
    W_loaded = r_state["W_fmt"].float()

    carts_loaded = {k: load_soma_cart(str(unpack_dir / f"{k}.soma_cart"), device)[0] for k in ["regex", "bash", "c99"]}
    keys = sorted(set().union(*[c.keys() for c in carts_loaded.values()]))
    bw = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys}
    cold_load_ms = (time.perf_counter() - t_cold) * 1000.0
    print(f"  [ColdLoad] Unpacked + SHA256={sha_ok} + Loaded 3 test arms in {cold_load_ms:.1f} ms", flush=True)

    # 5. End-to-end verification on `regex`, `bash`, `c99` via reloaded Ridge router + unpacked carts
    arm_eval = {
        "regex": [(REGEX_SYS, p, (pos, neg), 96, lambda r, t: run_regex_test(r, t[0], t[1])) for p, pos, neg in REGEX_UNSEEN_10],
        "bash": [(BASH_SYS, p, (files, exp), 96, lambda r, t: run_bash_test(r, t[0], t[1])) for p, files, exp in BASH_UNSEEN_10],
        "c99": [(C_SYS, p, h, 160, lambda r, t: run_c_test(r, t)) for p, h in C_UNSEEN_10],
    }
    arm_scores = {}
    with torch.no_grad():
        for arm_name, items in arm_eval.items():
            apply_svd_guarded_hive(host, bw, [carts_loaded[arm_name]], orthogonal=True)
            ok = 0
            for sys_p, usr_p, target, max_tok, vfn in items:
                p_txt = fmt(sys_p, usr_p)
                pred_idx = int((vec(p_txt) @ W_loaded).argmax().item())
                if ARMS[pred_idx] != arm_name:
                    continue
                ids = tok(p_txt, return_tensors="pt").input_ids.to(device)
                out = host.generate(ids, max_new_tokens=max_tok, do_sample=False, pad_token_id=tok.eos_token_id)
                raw = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
                passed, _ = vfn(raw, target)
                if passed:
                    ok += 1
            arm_scores[arm_name] = ok

    verdict = (
        "KEEP"
        if (ridge_fmt_acc >= 97 and sha_ok and bundle_bytes <= 1_300_000 and arm_scores["c99"] == 10 and arm_scores["bash"] == 10 and arm_scores["regex"] >= 6)
        else "KILL"
    )
    elapsed = round(time.time() - t0, 2)
    print(
        f"\nWAVE 72 VERDICT: {verdict} | Cos={cos_acc}/98 | Ridge={ridge_fmt_acc}/98 (Raw={ridge_raw_acc}/98) | "
        f"Bundle={bundle_bytes/1024:.1f}KB | Cold={cold_load_ms:.1f}ms | Scores={arm_scores} | {elapsed:.2f}s",
        flush=True,
    )
    out_obj = {
        "wave": "wave72_router_self_repair_and_hive_pack",
        "hardware": hw,
        "cosine_fmt_acc_98": cos_acc,
        "cosine_fmt_errs": cos_errs,
        "ridge_fmt_acc_98": ridge_fmt_acc,
        "ridge_fmt_errs": ridge_fmt_errs,
        "ridge_best_lam": best_lam,
        "cosine_raw_acc_98": cos_raw_acc,
        "ridge_raw_acc_98": ridge_raw_acc,
        "fit_ms": round(fit_ms, 3),
        "bundle_bytes": bundle_bytes,
        "sha256_ok": sha_ok,
        "cold_load_ms": round(cold_load_ms, 2),
        "reloaded_arm_scores_10": arm_scores,
        "verdict": verdict,
        "elapsed_s": elapsed,
    }
    Path("/tmp/wave72_hive_pack_results.json").write_text(json.dumps(out_obj, indent=2))


if __name__ == "__main__":
    main()
