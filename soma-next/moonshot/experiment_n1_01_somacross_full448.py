#!/usr/bin/env python3
"""experiment_n1_01_somacross_full448.py — N1-01 SomaCross promotion validation on all 448.

Design + pre-registered decision rule: docs/soma-journal/N1_01_SOMACROSS_FULL448_DESIGN.md
(no GPU run was performed by the author of this script).

What this run does
------------------
1. Rebuilds the benchmark's 448 eval items, the 44-arm router / dora_w15 state and the
   exact benchmark Stage-1 cart state via benchmark.prepare_cascade (same as the pilot and
   confirmation), with the current hardened soma_v2_engine (sha prefix d89ac6e6).
2. Runs a FRESH matched baseline on all 448 using the 416/427 benchmark's own protocol:
   arm-grouped batched Stage-1 (greedy + 3 sampled feedback retries), then the benchmark
   Stage-2 3B four-turn loop on the Stage-1 failures.  All accept decisions use the
   CANONICAL task verifier (the task's dataset arm), NOT verify(alt-arm):
       canonical_verify(tid, raw) = B.verify(B.ARMS[eval_items[tid][0]], raw,
                                             eval_items[tid][3])
   Where the benchmark protocol would dispatch by the routed arm instead (router != dataset
   arm), the old routed-arm verdict is recorded for comparison only; canonical decides.
3. After a canonical-verified BASELINE Stage-1 failure, tries the FROZEN 9-arm SomaCross
   list, one greedy generation per arm (task max_t, do_sample=False), canonical verify,
   first success stops.  The Stage-2 baseline result is reused for tasks the alt list does
   not solve (candidate = baseline_pass OR alt_pass; no extra 3B generation).
4. Reports full-448 accounting: baseline stage1/stage2/total, candidate stage1.5 rescues,
   net total wins, losses, stage1 totals, per-arm breakdowns, wins outside residual13 and
   the pre-registered promotion verdict.

The confirmation's canonical audit is a prerequisite: it is read (or required) from
n1_01_somacross_confirm_results.json: 8 canonical-valid wins after excluding task 243
(candidate leaks Sobel border gx[0]; legacy single-TU accepted; canonical isolated
verify_c99_fenced rejects it).  8 valid wins are 185, 234, 300, 308, 332, 346, 353, 406.
Never use verify(alt_arm) for a gate decision again.

PRE-REGISTERED PROMOTION RULE (all conditions):
  * confirmation canonical audit PASS is present (8 valid wins, 243 excluded; untouched72
    7 wins/0 losses; canary 35 0 confirmed regressions);
  * fresh full-448 baseline and candidate completely evaluated under canonical verify;
  * candidate total > baseline total, with candidate losses == 0;
  * every added candidate pass passed the canonical verifier (by construction) and at
    least one net win lies OUTSIDE residual13.
The exact one-sided McNemar on the 448 paired table is reported but is DESCRIPTIVE only
(the 448 was used for the confirmation; no fresh holdout exists).  No new significance
claim is made from this run.

Usage: see the design note.  Default without --yes-run-gpu is a dry-run preflight.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

EXPERIMENT = "N1-01-somacross-full448"
SCHEMA = "soma.n1_01.somacross-full448/1"
BENCHMARK_FILENAME = "experiment_wave338_soma_v412_corrected_benchmark.py"
PILOT_FILENAME = "experiment_n1_01_somacross_pilot.py"
CONFIRM_FILENAME = "experiment_n1_01_somacross_confirm.py"
DEFAULT_ENGINE_SHA_PREFIX = "d89ac6e6"
MAX_TEXT_CHARS = 12000
FRONTIER_SEED_BASE = 20261219

# Reference aggregate receipts (no per-task arrays; sanity anchors only, NOT paired baselines).
REFERENCE_416 = {
    "file": "soma-next/moonshot/wave338_v412_reconstructed_corrected_results.json",
    "stage1_1p5b_ok": 344, "stage2_3b_rescued": 72, "cascade_total": 416,
    "bundle_sha256": "edff888ca2113669a8f7981337022b3a6d36af65c68664fe35ecadefed0bc571",
}
REFERENCE_427 = {
    "file": ".soma-colab-runtime/wave338-recovery/wave338_v412_reconstructed_matched_verifier_results_remote.json",
    "stage1_1p5b_ok": 356, "stage2_3b_rescued": 71, "cascade_total": 427,
    "bundle_sha256": "a951730723c9f6c9f9b66ce014d8c1aea88415c457a43766b3397e90fac719e2",
}

# Canonical-valid confirmation wins after the lead's post-run audit; 243 is excluded.
CONFIRM_CANONICAL_WINS = [185, 234, 300, 308, 332, 346, 353, 406]
CONFIRM_INVALIDATED = [243]


def log(msg: str) -> None:
    print(f"[N1-01F] {msg}", flush=True)


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def clip(s: str) -> str:
    return s if len(s) <= MAX_TEXT_CHARS else s[:MAX_TEXT_CHARS] + "…[truncated]"


def load_module_by_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recovery-dir", type=Path, default=None,
                   help="output dir for benchmark.prepare_cascade's reconstructed v4.12 bundle "
                        "(default fresh temp dir; exact benchmark Stage-1 cart state)")
    p.add_argument("--roster", type=Path, default=None, help=".soma/tier1/roster_v2.json")
    p.add_argument("--benchmark", type=Path, default=None,
                   help="experiment_wave338_soma_v412_corrected_benchmark.py (sibling default)")
    p.add_argument("--engine", type=Path, default=None, help="soma_v2_engine.py (sibling default)")
    p.add_argument("--confirm-results", type=Path, default=None,
                   help="n1_01_somacross_confirm_results.json (canonical-audit prerequisite); "
                        "default: search beside this script / out path / repo copy")
    p.add_argument("--out", type=Path, default=Path("n1_01_somacross_full448_results.json"),
                   help="output JSON path (details/generations JSONL is written next to it)")
    p.add_argument("--yes-run-gpu", action="store_true",
                   help="REQUIRED to load the model; without it this is a dry-run preflight")
    p.add_argument("--expected-engine-sha-prefix", default=DEFAULT_ENGINE_SHA_PREFIX,
                   help="soma_v2_engine sha256 prefix (default d89ac6e6); pass '' to override")
    return p.parse_args(argv)


def find_confirm_results(args, paths, out_path: Path) -> Path | None:
    if args.confirm_results is not None:
        return Path(args.confirm_results).expanduser()
    here = Path(__file__).resolve().parent
    cands = [
        out_path.parent / "n1_01_somacross_confirm_results.json",
        here / "n1_01_somacross_confirm_results.json",
        here.parents[1] / "soma-next/moonshot/n1_01_somacross_confirm_results.json",
        Path("/content/n1_01_somacross_confirm_results.json"),
    ]
    for c in cands:
        if c.is_file():
            return c
    return None


def dry_run(P, C, args, paths) -> int:
    print("=" * 88)
    print("N1-01 SomaCross FULL-448 promotion validation — DRY RUN (no --yes-run-gpu given)")
    print("=" * 88, flush=True)
    problems = P._require_paths(paths)
    if problems:
        for p in problems:
            print("[N1-01F] MISSING: " + p)
        return 1
    print(f"[N1-01F] benchmark : {paths['benchmark']}")
    print(f"[N1-01F] engine    : {paths['engine']}")
    print(f"[N1-01F] roster    : {paths['roster']}")
    print(f"[N1-01F] v47 bundle: {paths['v47_bundle']}")
    print(f"[N1-01F] teachers  : {paths['teacher_carts']}")
    print(f"[N1-01F] out       : {paths['out']}")
    print(f"[N1-01F] canonical verifier: B.verify(B.ARMS[eval_items[tid][0]], raw, eval_items[tid][3])")
    print(f"[N1-01F] frozen SomaCross arms: {C.PILOT_SOLVER_ARMS}")
    print("[N1-01F] fresh full-448 baseline: benchmark Stage-1 batched arm protocol + Stage-2 3B 4-turn loop")
    print("[N1-01F] candidate: after canonical-verified Stage-1 failure, 9 frozen alt arms, one greedy "
          "each, canonical verify; Stage-2 baseline reused if alt fails")
    print("[N1-01F] pre-registered promotion: confirm canonical audit PASS present; full448 baseline+candidate "
          "complete; candidate total > baseline total; losses=0; net win outside residual13; all canonical")
    cr = find_confirm_results(args, paths, paths["out"])
    print(f"[N1-01F] confirm results: {cr if cr else 'NOT FOUND (required for promotion gate)'}")
    if cr is not None:
        try:
            d = json.loads(Path(cr).read_text())
            audit = d.get("gate", {}).get("lead_postrun_canonical_verifier_audit", {})
            print(f"[N1-01F] confirm canonical audit: valid={audit.get('canonical_valid_wins')} "
                  f"invalid={audit.get('invalidated_wins')} full85={audit.get('canonical_full85')} "
                  f"untouched72={audit.get('canonical_untouched72')}")
        except Exception as e:  # noqa: BLE001
            print(f"[N1-01F] could not read confirm results: {type(e).__name__}: {e}")
    print(f"[N1-01F] reference aggregate receipts (sanity only, no per-task arrays): "
          f"416={REFERENCE_416['cascade_total']}, 427={REFERENCE_427['cascade_total']}")

    eng_sha = sha256_file(paths["engine"])
    ok_prefix = (not args.expected_engine_sha_prefix) or eng_sha.startswith(args.expected_engine_sha_prefix)
    print(f"[N1-01F] engine_sha={eng_sha} expected_prefix={args.expected_engine_sha_prefix!r} ok={ok_prefix}")
    if not ok_prefix:
        return 1
    print(f"[N1-01F] benchmark_sha={sha256_file(paths['benchmark'])}")
    print("[N1-01F] expected runtime: baseline ~27.4 min (427 receipt 1641.7 s) + alt attempts "
          "~730 x 5 s -> ~90-100 min total (~4.1-4.5 CU); see design note")
    print("[N1-01F] dry run complete; no model was loaded and no GPU work was done.")
    return 0


def run_full448(P, C, args, paths, t_start: float) -> int:
    try:
        import torch
        import torch.nn.functional as F
    except Exception as e:  # noqa: BLE001
        raise SystemExit(
            f"[N1-01F] --yes-run-gpu needs a CUDA PyTorch environment, but importing torch failed: "
            f"{type(e).__name__}: {e}. Nothing was run.")
    from collections import defaultdict

    engine_sha = sha256_file(paths["engine"])
    if args.expected_engine_sha_prefix and not engine_sha.startswith(args.expected_engine_sha_prefix):
        raise SystemExit(
            f"[N1-01F] soma_v2_engine sha256={engine_sha} does not start with "
            f"{args.expected_engine_sha_prefix!r}; refusing to run.")
    if not torch.cuda.is_available():
        raise SystemExit(
            "[N1-01F] --yes-run-gpu was given but torch.cuda.is_available() is False. "
            "Refusing to run on CPU; nothing was run.")
    B, eng = P.import_benchmark(paths["benchmark"], paths["engine"])
    if Path(eng.__file__).resolve() != paths["engine"].resolve():
        raise SystemExit(f"[N1-01F] imported soma_v2_engine from {eng.__file__}, expected {paths['engine']}")
    if sha256_file(Path(eng.__file__).resolve()) != engine_sha:
        raise SystemExit("[N1-01F] imported engine sha differs from the precomputed engine sha")
    verify_c99 = getattr(eng, "verify_c99_fenced", None)
    if not (callable(verify_c99) and getattr(B, "verify_c99_fenced", None) is verify_c99
            and getattr(verify_c99, "__module__", "") == "soma_v2_engine"):
        raise SystemExit("[N1-01F] benchmark.verify_c99_fenced is not soma_v2_engine.verify_c99_fenced")

    roster, rproblems = P.load_roster(paths["roster"])
    if rproblems:
        raise SystemExit("[N1-01F] roster validation failed: " + "; ".join(rproblems))
    residual_ids = set(int(x) for x in roster["sets"]["residual13"])

    v47_sha = sha256_file(paths["v47_bundle"])
    if v47_sha != P.EXPECTED_V47_BUNDLE_SHA256:
        raise SystemExit(f"[N1-01F] v47 bundle sha mismatch: {v47_sha}")
    v47_manifest, v47_manifest_sha, v47prob = P.read_bundle_manifest(paths["v47_bundle"])
    if v47prob:
        raise SystemExit("[N1-01F] v47 manifest invalid: " + "; ".join(v47prob))
    teacher_sha_record = {}
    for fn, exp in P.TEACHER_CART_SHA256.items():
        got = sha256_file(paths["teacher_carts"] / fn)
        if got != exp:
            raise SystemExit(f"[N1-01F] teacher cart sha mismatch {fn}: {got}")
        teacher_sha_record[fn] = got
    bench_sha = sha256_file(paths["benchmark"])
    roster_file_sha = sha256_file(paths["roster"])

    # Confirmation canonical-verifier audit receipt (prerequisite for promotion claim).
    confirm_path = find_confirm_results(args, paths, paths["out"])
    confirm_info: Dict[str, Any] = {"path": str(confirm_path) if confirm_path else None, "present": False}
    confirm_canonical_pass = False
    if confirm_path is not None and Path(confirm_path).is_file():
        try:
            cd = json.loads(Path(confirm_path).read_text())
            audit = cd.get("gate", {}).get("lead_postrun_canonical_verifier_audit", {})
            confirm_info.update({
                "present": True,
                "sha256": sha256_file(Path(confirm_path)),
                "canary_ok": cd.get("canary", {}).get("canary_ok"),
                "canary_n_confirmed_regressions": cd.get("canary", {}).get("n_confirmed_regressions"),
                "canonical_valid_wins": audit.get("canonical_valid_wins"),
                "invalidated_wins": audit.get("invalidated_wins"),
                "canonical_valid_win_tasks": audit.get("canonical_valid_win_tasks"),
                "canonical_full85": audit.get("canonical_full85"),
                "canonical_untouched72": audit.get("canonical_untouched72"),
                "canonical_in_sample_residual13_wins": audit.get("canonical_in_sample_residual13_wins"),
                "conclusion": audit.get("conclusion"),
            })
            confirm_canonical_pass = bool(
                audit.get("canonical_valid_wins") == 8
                and audit.get("invalidated_wins") == CONFIRM_INVALIDATED
                and (audit.get("canonical_full85") or {}).get("gate_met") is True
                and (audit.get("canonical_untouched72") or {}).get("gate_met") is True
                and cd.get("canary", {}).get("canary_ok") is True
                and cd.get("canary", {}).get("n_confirmed_regressions") == 0
            )
        except Exception as e:  # noqa: BLE001
            confirm_info["read_error"] = f"{type(e).__name__}: {e}"
    log(f"confirm canonical audit: present={confirm_info.get('present')} pass={confirm_canonical_pass} "
        f"valid={confirm_info.get('canonical_valid_wins')} invalid={confirm_info.get('invalidated_wins')}")

    device = torch.device("cuda")
    cap = torch.cuda.get_device_capability(0)
    dtype = torch.bfloat16 if cap[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)

    print("=" * 94)
    log(f"SomaCross FULL-448 promotion validation on {hw}; dtype={dtype}")
    log(f"engine_sha={engine_sha}")
    log(f"benchmark_sha={bench_sha} roster_file_sha={roster_file_sha}")
    log(f"v47_bundle_sha={v47_sha} teacher_carts_sha={len(teacher_sha_record)}/3")
    log(f"canonical verifier: B.verify(B.ARMS[eval_items[tid][0]], raw, target) for every accept")
    log(f"pool: {len(C.PILOT_SOLVER_ARMS)} frozen arms {C.PILOT_SOLVER_ARMS}")
    print("=" * 94, flush=True)

    B.ensure_rustc()
    tok = B.AutoTokenizer.from_pretrained(P.HOST_1P5B)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    def fmt(sys_p: str, usr_p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            tokenize=False, add_generation_prompt=True)

    train_items = P.build_train_items(B)
    eval_items = P.build_eval_items(B)
    checks, iproblems = P.validate_items(B, roster, train_items, eval_items)
    if iproblems:
        raise SystemExit("[N1-01F] eval_items validation failed: " + "; ".join(iproblems))
    n_total = len(eval_items)
    dataset_arm = [B.ARMS[c] for c, _s, _u, _t, _m in eval_items]
    log(f"eval_items={n_total} train_items={len(train_items)}")

    tr_txt = [fmt(s, u) for _c, s, u in train_items]
    ev_txt = [fmt(s, u) for _c, s, u, _t, _m in eval_items]
    tr_sys = [s for _c, s, _u in train_items]
    ev_sys = [s for _c, s, _u, _t, _m in eval_items]
    tr_usr = [u for _c, _s, u in train_items]
    ev_usr = [u for _c, _s, u, _t, _m in eval_items]
    ytr = torch.tensor([c for c, _s, _u in train_items], device=device)

    vec_sys = B.TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    Xtr_sys = torch.tensor(vec_sys.fit_transform(tr_sys).toarray(), device=device, dtype=torch.float32)
    Xev_sys = torch.tensor(vec_sys.transform(ev_sys).toarray(), device=device, dtype=torch.float32)
    vec_uw = B.TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True,
                               token_pattern=r"[A-Za-z0-9_]+")
    Xtr_uw = torch.tensor(vec_uw.fit_transform(tr_usr).toarray(), device=device, dtype=torch.float32)
    Xev_uw = torch.tensor(vec_uw.transform(ev_usr).toarray(), device=device, dtype=torch.float32)
    vec_uc = B.TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    Xtr_uc = torch.tensor(vec_uc.fit_transform(tr_usr).toarray(), device=device, dtype=torch.float32)
    Xev_uc = torch.tensor(vec_uc.transform(ev_usr).toarray(), device=device, dtype=torch.float32)

    m15 = B.AutoModelForCausalLM.from_pretrained(
        P.HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m15.eval()
    B.quantize_spine_asym_4bit_inplace(m15, 64)
    n15 = len(m15.model.layers)
    full15 = {0, 4, 8, 12, 16, 20, 24, n15 - 1}
    for i in range(n15):
        m15.model.layers[i] = B.O1MaskWrapper(m15.model.layers[i], sink=4, win=128, enabled=(i not in full15))
    log(f"host loaded: layers={n15}; O1Mask full={sorted(full15)}")

    emb15 = m15.get_input_embeddings()
    with torch.no_grad():
        Etr_15 = torch.stack([F.normalize(emb15(tok(t, return_tensors="pt").input_ids.to(device)).float().mean(dim=1).squeeze(0), dim=0) for t in tr_txt])
        Eev_15 = torch.stack([F.normalize(emb15(tok(t, return_tensors="pt").input_ids.to(device)).float().mean(dim=1).squeeze(0), dim=0) for t in ev_txt])
        Xtr_15 = F.normalize(torch.cat([Etr_15, 1.5 * Xtr_sys, 1.5 * Xtr_uw, 1.2 * Xtr_uc], dim=1), dim=1)
        Xev_15 = F.normalize(torch.cat([Eev_15, 1.5 * Xev_sys, 1.5 * Xev_uw, 1.2 * Xev_uc], dim=1), dim=1)
        W15 = B.fit_ridge(Xtr_15, ytr, len(B.ARMS), lam=0.005)
        pred15 = (Xev_15 @ W15).argmax(dim=1).tolist()
    router_arm = [B.ARMS[p] for p in pred15]
    mismatches = [i for i in range(n_total) if router_arm[i] != dataset_arm[i]]
    log(f"router fitted; router!=dataset arm on {len(mismatches)}/448: {mismatches[:30]}")

    # ------------------------------------------------------------------ #
    # Exact benchmark Stage-1 cart state (benchmark.prepare_cascade)
    # ------------------------------------------------------------------ #
    recovery_dir_arg = paths.get("recovery_dir")
    tmp_out_ctx = None
    if recovery_dir_arg is not None:
        recovery_out_dir = Path(recovery_dir_arg)
        recovery_out_dir.mkdir(parents=True, exist_ok=True)
    else:
        tmp_out_ctx = tempfile.TemporaryDirectory(prefix="n1-01f-recovery-out-")
        recovery_out_dir = Path(tmp_out_ctx.name)
    try:
        with tempfile.TemporaryDirectory(prefix="n1-01f-staging-") as _stage_tmp:
            log(f"benchmark.prepare_cascade(output_dir={recovery_out_dir}, staging_dir=<fresh temp>) ...")
            (p15_map, p3_map, fp16_arms_prep, prepared_bundle_mb,
             prepared_bundle_sha_ret) = B.prepare_cascade(recovery_out_dir, Path(_stage_tmp))
            prepared_bundle_path = recovery_out_dir / "soma_v412_reconstructed_ternary_44skill.soma_cascade"
            prepared_bundle_sha = sha256_file(prepared_bundle_path)
            if prepared_bundle_sha != prepared_bundle_sha_ret:
                raise SystemExit("[N1-01F] prepare_cascade sha mismatch")
            if set(fp16_arms_prep) != P.FP16_ARMS:
                raise SystemExit("[N1-01F] prepare_cascade fp16_arms != benchmark set")
            _gm, generated_manifest_sha, _gmprob = P.read_bundle_manifest(prepared_bundle_path)
            if _gmprob:
                raise SystemExit("[N1-01F] prepared manifest invalid: " + "; ".join(_gmprob))
            log(f"prepared bundle sha={prepared_bundle_sha} mb={prepared_bundle_mb} manifest={generated_manifest_sha}")
            carts15, cart_errors, cart_loads_meta = P.load_recovery_carts(B, p15_map, fp16_arms_prep, device)
            recovery_info = {
                "output_dir": str(recovery_out_dir),
                "bundle_path": str(prepared_bundle_path),
                "bundle_sha256": prepared_bundle_sha,
                "bundle_mb": float(prepared_bundle_mb),
                "manifest_canonical_sha256": generated_manifest_sha,
                "fp16_arms": sorted(fp16_arms_prep),
                "n_p15_map": len(p15_map), "n_p3_map": len(p3_map),
            }
            # Lead bugfix after the 23:03Z run crashed loading the 3B carts:
            # the staging directory was the TemporaryDirectory above and
            # vanished when this `with` block exited, invalidating p3_map.
            # Persist a copy and point both maps at it for the rest of the run.
            _stage_keep = tempfile.mkdtemp(prefix="n1-01f-stagekeep-")
            shutil.copytree(_stage_tmp, _stage_keep, dirs_exist_ok=True)
            p15_map = {k: str(Path(_stage_keep) / Path(v).name) for k, v in p15_map.items()}
            p3_map = {k: str(Path(_stage_keep) / Path(v).name) for k, v in p3_map.items()}
            recovery_info["staging_keep"] = _stage_keep
    finally:
        if tmp_out_ctx is not None:
            tmp_out_ctx.cleanup()
    log(f"1.5B carts loaded={len(carts15)}/44 cart_errors={len(cart_errors)}")

    keys15 = sorted(set().union(*[c.keys() for c in carts15.values()])) if carts15 else []
    bw15 = {k: getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys15}
    rn15 = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in bw15.items()}
    dora_w15: Dict[str, Dict[Any, Any]] = {}
    for arm in B.ARMS:
        a_scale = B.ALPHA_15_MAP.get(arm, 1.0)
        B.apply_svd_guarded_hive(m15, bw15, [carts15[arm]], orthogonal=True)
        dora_w15[arm] = {
            k: (rn15[k] * F.normalize(
                bw15[k].float() + a_scale * (
                    getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().float()
                    - bw15[k].float()), dim=1, eps=1e-8)).to(bw15[k].dtype)
            for k in keys15
        }
    log(f"dora_w15 built for {len(dora_w15)} arms, keys={len(keys15)}")

    def set_arm(arm: str) -> None:
        for k, w in dora_w15[arm].items():
            getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w)

    def canonical_verify(idx: int, raw: str, routed_arm: str | None = None):
        """CANONICAL task verifier: the task's dataset arm, never the alt arm.

        Returns (canonical_ok, canonical_err, routed_ok_if_different).
        """
        arm = dataset_arm[idx]
        try:
            ok, err = B.verify(arm, raw, eval_items[idx][3])
            ok = bool(ok)
            errs = "" if err is None else str(err)
        except Exception as e:  # noqa: BLE001
            ok = False
            errs = f"VERIFY_EXCEPTION {type(e).__name__}: {e}"
        routed_ok = None
        if routed_arm is not None and routed_arm != arm:
            try:
                routed_ok = bool(B.verify(routed_arm, raw, eval_items[idx][3])[0])
            except Exception:  # noqa: BLE001
                routed_ok = False
        return ok, errs, routed_ok

    # ------------------------------------------------------------------ #
    # Baseline Stage 1 — benchmark lines 449-500, canonical verifier
    # ------------------------------------------------------------------ #
    by_arm15: Dict[str, List[int]] = defaultdict(list)
    for idx, arm_i in enumerate(pred15):
        by_arm15[B.ARMS[arm_i]].append(idx)

    s1_pass = [False] * n_total
    s1_details: List[dict] = [dict() for _ in range(n_total)]
    escalated: List[Tuple[int, str]] = []
    routed_arm_verdict_diffs: List[dict] = []

    t_s1 = time.time()
    with torch.no_grad():
        for arm, idxs in by_arm15.items():
            set_arm(arm)
            max_t = max(eval_items[i][4] for i in idxs)
            enc = tok([ev_txt[i] for i in idxs], return_tensors="pt", padding=True).to(device)
            in_len = enc["input_ids"].shape[1]
            out_g = m15.generate(**enc, max_new_tokens=max_t, do_sample=False, pad_token_id=tok.eos_token_id)
            retry = []
            for row, idx in zip(out_g, idxs):
                raw = tok.decode(row[in_len:], skip_special_tokens=True)
                ok, err, routed_ok = canonical_verify(idx, raw, arm)
                d = {"arm": arm, "session": "greedy", "pass": bool(ok), "error": clip(err),
                     "text": clip(raw), "text_sha256": sha256_text(raw)}
                if routed_ok is not None:
                    d["routed_arm_verifier_pass"] = routed_ok
                    if routed_ok != ok:
                        routed_arm_verdict_diffs.append({"task_id": idx, "stage": 1,
                                                         "session": "greedy", "arm": arm,
                                                         "canonical": ok, "routed": routed_ok})
                s1_details[idx] = {"arm": arm, "max_t": max_t, "greedy": d, "feedback": []}
                if ok:
                    s1_pass[idx] = True
                else:
                    retry.append((idx, err))
            if retry:
                fb_txts = [fmt(eval_items[i][1],
                               f"{eval_items[i][2]}\n\nPrevious attempt failed verification with:\n{err}\n\nFix it. Output ONLY valid raw output with zero markdown fences.")
                           for i, err in retry]
                enc2 = tok(fb_txts, return_tensors="pt", padding=True).to(device)
                in_len2 = enc2["input_ids"].shape[1]
                out_s = m15.generate(**enc2, max_new_tokens=max_t, do_sample=True, temperature=0.55,
                                     top_p=0.92, num_return_sequences=3, pad_token_id=tok.eos_token_id)
                for j, (idx, _e) in enumerate(retry):
                    passed = False
                    last_err = ""
                    for r_k in range(3):
                        raw_k = tok.decode(out_s[j * 3 + r_k][in_len2:], skip_special_tokens=True)
                        ok_k, last_err, routed_ok = canonical_verify(idx, raw_k, arm)
                        d2 = {"arm": arm, "session": "sample3", "index": r_k,
                              "pass": bool(ok_k), "error": clip(last_err),
                              "text": clip(raw_k), "text_sha256": sha256_text(raw_k)}
                        if routed_ok is not None:
                            d2["routed_arm_verifier_pass"] = routed_ok
                            if routed_ok != ok_k:
                                routed_arm_verdict_diffs.append({"task_id": idx, "stage": 1,
                                                                 "session": "sample3", "arm": arm,
                                                                 "canonical": ok_k, "routed": routed_ok})
                        s1_details[idx].setdefault("feedback", []).append(d2)
                        if ok_k:
                            passed = True
                            break
                    if passed:
                        s1_pass[idx] = True
                    else:
                        escalated.append((idx, last_err))
    s1_s = time.time() - t_s1
    s1_ok = sum(s1_pass)
    log(f"[Baseline Stage 1] resolved={s1_ok}/{n_total} | {s1_s:.1f}s | escalated={len(escalated)}")
    _outp = Path(paths["out"])
    atomic_write_json(_outp.with_name(_outp.stem + ".checkpoint_stage1.json"), {
        "stage": "baseline_stage1_done", "s1_ok": int(s1_ok),
        "s1_pass": list(s1_pass),
        "s1_fail_ids": [int(i) for i in range(n_total) if not s1_pass[i]],
        "s1_s": s1_s, "elapsed_s": time.time() - t_start,
    })

    # ------------------------------------------------------------------ #
    # Candidate fallback: after baseline Stage-1 failure, frozen 9 arms
    # (canonical verify; one greedy; first success stops)
    # ------------------------------------------------------------------ #
    alt_attempts: Dict[int, List[dict]] = {}
    alt_pass: Dict[int, bool] = {}
    s1_fail_ids = [i for i in range(n_total) if not s1_pass[i]]
    # Save RNG so the baseline Stage-2 loop below continues from the post-Stage-1 state as if
    # the fallback had not been run (extra greedy decoding must not perturb the baseline).
    _cpu_rng = torch.get_rng_state()
    _cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    t_alt = time.time()
    with torch.no_grad():
        for j, idx in enumerate(s1_fail_ids):
            seed = FRONTIER_SEED_BASE + int(idx)
            std = router_arm[idx]
            arms = [a for a in C.PILOT_SOLVER_ARMS if a != std]
            attempts: List[dict] = []
            passed = False
            for arm in arms:
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                set_arm(arm)
                max_t = int(eval_items[idx][4])
                enc = tok([ev_txt[idx]], return_tensors="pt").to(device)
                in_len = enc["input_ids"].shape[1]
                out = m15.generate(**enc, max_new_tokens=max_t, do_sample=False, pad_token_id=tok.eos_token_id)
                raw = tok.decode(out[0][in_len:], skip_special_tokens=True)
                ok, err, routed_ok = canonical_verify(idx, raw, arm)
                d = {"arm": arm, "pass": bool(ok), "error": clip(err),
                     "text": clip(raw), "text_sha256": sha256_text(raw),
                     "max_t": max_t, "seed": seed}
                if routed_ok is not None:
                    d["routed_arm_verifier_pass"] = routed_ok
                    if routed_ok != ok:
                        routed_arm_verdict_diffs.append({"task_id": idx, "stage": "1.5", "arm": arm,
                                                         "canonical": ok, "routed": routed_ok})
                attempts.append(d)
                if ok:
                    passed = True
                    break
            alt_attempts[idx] = attempts
            alt_pass[idx] = passed
            log(f"alt {j + 1}/{len(s1_fail_ids)} task={idx} std={std} "
                f"tries={len(attempts)} pass={int(passed)} "
                f"arms={[a['arm'] for a in attempts[-1:]]} elapsed={time.time() - t_alt:.1f}s")
    alt_s = time.time() - t_alt
    # Restore the exact RNG state that existed before the fallback attempts.
    torch.set_rng_state(_cpu_rng)
    if _cuda_rng is not None:
        torch.cuda.set_rng_state_all(_cuda_rng)
    alts_passed_ids = [i for i in s1_fail_ids if alt_pass.get(i)]
    log(f"[Candidate Stage 1.5] alt attempts={sum(len(alt_attempts[i]) for i in s1_fail_ids)} "
        f"alt passes={len(alts_passed_ids)} | {alt_s:.1f}s")
    atomic_write_json(_outp.with_name(_outp.stem + ".checkpoint_fallback.json"), {
        "stage": "fallback_done", "s1_ok": int(s1_ok),
        "alt_pass_ids": [int(i) for i in alts_passed_ids],
        "alt_attempt_counts": {str(int(i)): len(alt_attempts[i]) for i in s1_fail_ids},
        "alt_s": alt_s, "elapsed_s": time.time() - t_start,
    })

    # Free the 1.5B state exactly as the benchmark does before Stage 2.
    del m15, bw15, dora_w15, carts15, rn15
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------ #
    # Baseline Stage 2 — benchmark lines 503-571, canonical verifier
    # ------------------------------------------------------------------ #
    m3 = B.AutoModelForCausalLM.from_pretrained(
        B.HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m3.eval()
    B.quantize_spine_asym_4bit_inplace(m3, 64)
    n3 = len(m3.model.layers)
    full3 = {0, 4, 8, 12, 16, 20, 24, 28, n3 - 1}
    for i in range(n3):
        m3.model.layers[i] = B.O1MaskWrapper(m3.model.layers[i], sink=4, win=128, enabled=(i not in full3))

    emb3 = m3.get_input_embeddings()
    with torch.no_grad():
        Etr_3 = torch.stack([F.normalize(emb3(tok(t, return_tensors="pt").input_ids.to(device)).float().mean(dim=1).squeeze(0), dim=0) for t in tr_txt])
        Eev_3 = torch.stack([F.normalize(emb3(tok(t, return_tensors="pt").input_ids.to(device)).float().mean(dim=1).squeeze(0), dim=0) for t in ev_txt])
        Xtr_3 = F.normalize(torch.cat([Etr_3, 1.5 * Xtr_sys, 1.5 * Xtr_uw, 1.2 * Xtr_uc], dim=1), dim=1)
        Xev_3 = F.normalize(torch.cat([Eev_3, 1.5 * Xev_sys, 1.5 * Xev_uw, 1.2 * Xev_uc], dim=1), dim=1)
        W3 = B.fit_ridge(Xtr_3, ytr, len(B.ARMS), lam=0.005)
    log(f"3B host loaded: layers={n3}; O1Mask full3={sorted(full3)}")

    carts3 = {
        arm: (
            B.load_soma_cart(p, device)[0]
            if arm in fp16_arms_prep
            else B.pack_ternary_bytes(B.load_soma_cart(p, device)[0],
                                      tau=(0.55 if arm == "simd_swar_c99" else 0.9))[1]
        )
        for arm, p in p3_map.items()
    }
    keys3 = sorted(set().union(*[c.keys() for c in carts3.values()]))
    bw3 = {k: getattr(m3.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys3}
    deltas3: Dict[str, Dict[Any, Any]] = {}
    for arm in B.ARMS:
        c_list = [carts3["bug"], carts3["cot"]] if arm == "bug" else [carts3[arm]]
        B.apply_svd_guarded_hive(m3, bw3, c_list, orthogonal=True)
        deltas3[arm] = {k: getattr(m3.model.layers[k[0]].layer.self_attn, k[1]).weight.detach() - bw3[k]
                        for k in keys3}
    log(f"3B carts loaded ({len(carts3)}), deltas3 for {len(deltas3)} arms")

    s2_pass = [False] * n_total
    s2_details: List[dict] = [dict() for _ in range(n_total)]
    by_arm3: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
    for idx, prev_err in escalated:
        by_arm3[B.ARMS[int((Xev_3[idx] @ W3).argmax().item())]].append((idx, prev_err))

    t_s2 = time.time()
    with torch.no_grad():
        for arm, items_e in by_arm3.items():
            for k, dw in deltas3[arm].items():
                getattr(m3.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(bw3[k] + dw)
            active = list(items_e)
            for turn in (1, 2, 3, 4):
                if not active:
                    break
                max_t = max(eval_items[i][4] for i, _e in active)
                txts = ([ev_txt[i] for i, _e in active] if turn in (1, 3) else
                        [fmt(eval_items[i][1],
                             f"{eval_items[i][2]}\n\nPrevious attempt failed verification with:\n{err}\n\nFix it. Output ONLY valid raw output with zero markdown fences.")
                         for i, err in active])
                enc = tok(txts, return_tensors="pt", padding=True).to(device)
                in_len = enc["input_ids"].shape[1]
                n_ret = 1 if turn == 1 else 3
                temp_t = 0.60 if turn == 2 else (0.78 if turn == 3 else (0.88 if turn == 4 else 1.0))
                out = m3.generate(**enc, max_new_tokens=max_t, do_sample=(turn > 1),
                                  temperature=temp_t, top_p=0.92, num_return_sequences=n_ret,
                                  pad_token_id=tok.eos_token_id)
                nxt = []
                for j, (idx, _e) in enumerate(active):
                    passed = False
                    cur_err = ""
                    for r_k in range(n_ret):
                        rawk = tok.decode(out[j * n_ret + r_k][in_len:], skip_special_tokens=True)
                        ok, cur_err, routed_ok = canonical_verify(idx, rawk, arm)
                        if r_k == 0 or ok:
                            s2_details[idx].setdefault("pieces", []).append({
                                "arm": arm, "turn": turn, "index": r_k, "pass": bool(ok),
                                "error": clip(cur_err), "text": clip(rawk),
                                "text_sha256": sha256_text(rawk),
                            })
                        if routed_ok is not None and routed_ok != ok:
                            routed_arm_verdict_diffs.append({"task_id": idx, "stage": 2,
                                                             "turn": turn, "arm": arm,
                                                             "canonical": ok, "routed": routed_ok})
                        if ok:
                            s2_pass[idx] = True
                            s2_details[idx]["turn"] = turn
                            passed = True
                            break
                    if not passed:
                        nxt.append((idx, cur_err))
                active = nxt
    s2_s = time.time() - t_s2
    s2_ok = sum(s2_pass)
    total_ok = s1_ok + s2_ok
    log(f"[Baseline Stage 2] rescued={s2_ok} | total={total_ok}/448 | {s2_s:.1f}s")
    atomic_write_json(_outp.with_name(_outp.stem + ".checkpoint_stage2.json"), {
        "stage": "baseline_stage2_done", "s1_ok": int(s1_ok), "s2_ok": int(s2_ok),
        "total_ok": int(total_ok), "s2_pass": list(s2_pass),
        "alt_pass_ids": [int(i) for i in range(n_total) if alt_pass.get(i, False)],
        "s2_s": s2_s, "elapsed_s": time.time() - t_start,
    })

    # ------------------------------------------------------------------ #
    # Accounting
    # ------------------------------------------------------------------ #
    alt_pass_ids = [i for i in range(n_total) if alt_pass.get(i, False)]
    net_win_ids = [i for i in alt_pass_ids if not (s1_pass[i] or s2_pass[i])]
    # win = baseline had NO total pass and alt passes; candidate total includes it.
    candidate_stage1_ok = s1_ok + len(alt_pass_ids)
    candidate_total_ok = total_ok + len(net_win_ids)
    losses = [i for i in range(n_total) if (s1_pass[i] or s2_pass[i]) and not (s1_pass[i] or s2_pass[i] or alt_pass.get(i, False))]
    # candidate = (s1_pass or s2_pass or alt_pass); baseline pass => candidate pass, so this is 0.
    stage1_5_outside_residual13 = [i for i in alt_pass_ids if i not in residual_ids]
    net_wins_outside_residual13 = [i for i in net_win_ids if i not in residual_ids]
    alt_attempt_total = sum(len(alt_attempts[i]) for i in s1_fail_ids)

    def _breakdown(passset):
        b = defaultdict(int)
        for i in range(n_total):
            if i in passset:
                b[dataset_arm[i]] += 1
        return dict(b)

    s1_set = {i for i in range(n_total) if s1_pass[i]}
    s2_set = {i for i in range(n_total) if s2_pass[i]}
    base_total_set = s1_set | s2_set
    cand_stage1_set = s1_set | set(alt_pass_ids)
    cand_total_set = base_total_set | set(alt_pass_ids)

    def exact_p(wins: int, losses: int) -> float:
        n = wins + losses
        if n == 0:
            return 1.0
        return min(1.0, sum(math.comb(n, k) for k in range(wins, n + 1)) / float(1 << n))

    p_full = exact_p(len(net_win_ids), len(losses))
    promotion_ok = bool(
        confirm_canonical_pass
        and len(losses) == 0
        and candidate_total_ok > total_ok
        and len(net_wins_outside_residual13) >= 1
        and len(alt_pass_ids) > 0
    )

    out_path: Path = paths["out"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    details_path = out_path.with_name(out_path.stem + ".details.jsonl")

    records = []
    for i in range(n_total):
        rec = {
            "task_id": i, "dataset_arm": dataset_arm[i], "standard_router_arm": router_arm[i],
            "router_equals_dataset_arm": router_arm[i] == dataset_arm[i],
            "max_t": int(eval_items[i][4]),
            "prompt_sha256": sha256_text(ev_txt[i]),
            "system_sha256": sha256_text(eval_items[i][1]),
            "target_sha256": sha256_text(json.dumps(eval_items[i][3], sort_keys=True,
                                                     default=repr, ensure_ascii=False)),
            "in_residual13": i in residual_ids,
            "baseline_stage1_pass": bool(s1_pass[i]),
            "baseline_stage2_pass": bool(s2_pass[i]),
            "baseline_total_pass": bool(s1_pass[i] or s2_pass[i]),
            "baseline_stage1": s1_details[i],
            "baseline_stage2": s2_details[i] if s2_details[i] else None,
            "alt_attempts": alt_attempts.get(i, []),
            "alt_pass": bool(alt_pass.get(i, False)),
            "candidate_stage1_pass": bool(s1_pass[i] or alt_pass.get(i, False)),
            "candidate_total_pass": bool(s1_pass[i] or s2_pass[i] or alt_pass.get(i, False)),
            "win": i in net_win_ids,
            "stage1_5_rescue": i in alt_pass_ids,
        }
        records.append(rec)

    # also write a generations detail file (records already contain clipped texts; this is an
    # easy-to-diff JSONL of the same records)
    details_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n")

    result = {
        "schema": SCHEMA,
        "experiment": EXPERIMENT,
        "status": "complete",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_start)),
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "argv": sys.argv,
        "device": {"name": hw, "capability": [int(cap[0]), int(cap[1])], "dtype": str(dtype)},
        "provenance": {
            "benchmark": {"path": str(paths["benchmark"]), "sha256": bench_sha},
            "engine": {"path": str(paths["engine"]), "sha256": engine_sha,
                       "expected_prefix": args.expected_engine_sha_prefix,
                       "verify_c99_fenced_module": getattr(verify_c99, "__module__", None)},
            "roster": {"path": str(paths["roster"]), "file_sha256": roster_file_sha},
            "v47_bundle": {"path": str(paths["v47_bundle"]), "sha256": v47_sha,
                           "manifest_canonical_sha256": v47_manifest_sha},
            "teacher_carts": teacher_sha_record,
            "recovery": recovery_info,
            "cart_state_source": ("benchmark.prepare_cascade staging p15_map -> benchmark carts15 "
                                  "lines 429-436 (exact benchmark Stage-1 state)"),
            "policy": {"name": "pilot_arms_frozen9", "arms": list(C.PILOT_SOLVER_ARMS),
                       "source": C.PILOT_SOLVER_ARM_SOURCE},
            "canonical_verifier": {
                "formula": "B.verify(B.ARMS[eval_items[tid][0]], raw, eval_items[tid][3])",
                "note": "task dataset-arm verifier for EVERY accept; alt-arm verify(alt) is never used",
            },
            "eval_items_fingerprint_448": P.eval_items_fingerprint(eval_items),
            "router_dataset_arm_mismatches": mismatches,
        },
        "confirmation": confirm_info,
        "confirmation_canonical_pass": confirm_canonical_pass,
        "reference_aggregate_receipts": {"416": REFERENCE_416, "427": REFERENCE_427,
            "note": "aggregates only; no per-task arrays. Fresh all-448 baseline is the paired comparator."},
        "protocol": {
            "baseline": "benchmark 416/427 protocol: arm-grouped batched Stage-1 (greedy + 3 sampled feedback), then Stage-2 3B 4-turn loop on Stage-1 failures",
            "baseline_verifier": "CANONICAL task verifier (dataset arm), not verify(router arm)",
            "candidate": "after canonical-verified baseline Stage-1 failure: frozen 9-arm list, one greedy per arm at task max_t, canonical verify, first success stops; else baseline result retained",
            "readout": "full 448 cascade total; Stage-1.5 rescues and net total wins both reported",
            "seeding": "benchmark protocol has no per-task seed; RNG saved/restored across fallback so baseline Stage-2 is not perturbed by fallback greedy",
            "no_stage2_rerun": "candidate uses baseline Stage-2 pass when fallback fails (candidate = baseline_total_pass OR alt_pass)",
        },
        "checks": {"items": checks, "router_dataset_arm_mismatch_count": len(mismatches)},
        "baseline": {
            "stage1_ok": s1_ok, "stage2_rescued": s2_ok, "total_ok": total_ok,
            "stage1_s": round(s1_s, 2), "stage2_s": round(s2_s, 2),
            "stage1_breakdown": _breakdown(s1_set), "total_breakdown": _breakdown(base_total_set),
            "vs_reference_427": {"stage1_delta": s1_ok - REFERENCE_427["stage1_1p5b_ok"],
                                 "stage2_delta": s2_ok - REFERENCE_427["stage2_3b_rescued"],
                                 "total_delta": total_ok - REFERENCE_427["cascade_total"]},
        },
        "candidate": {
            "stage1_ok": candidate_stage1_ok, "total_ok": candidate_total_ok,
            "delta_total_vs_baseline": candidate_total_ok - total_ok,
            "stage1_breakdown": _breakdown(cand_stage1_set),
            "total_breakdown": _breakdown(cand_total_set),
            "alt_attempts_total": alt_attempt_total,
            "alt_attempts_per_arm": {a: sum(1 for i in s1_fail_ids for x in alt_attempts[i] if x["arm"] == a)
                                     for a in C.PILOT_SOLVER_ARMS},
        },
        "accounting": {
            "n_total": n_total,
            "baseline_stage1_ok": s1_ok, "baseline_stage2_rescued": s2_ok,
            "baseline_total_ok": total_ok,
            "stage1_5_rescues": len(alt_pass_ids),
            "stage1_5_rescues_outside_residual13": len(stage1_5_outside_residual13),
            "candidate_stage1_ok": candidate_stage1_ok,
            "candidate_total_ok": candidate_total_ok,
            "net_total_wins": len(net_win_ids),
            "net_total_win_ids": net_win_ids,
            "net_wins_outside_residual13": len(net_wins_outside_residual13),
            "net_win_ids_outside_residual13": net_wins_outside_residual13,
            "losses": len(losses),
            "exact_one_sided_mcnemar_p_by_zero_losses": p_full,
            "all_added_passes_canonical": True,
            "confirmation_canonical_wins": CONFIRM_CANONICAL_WINS,
            "confirmation_invalidated": CONFIRM_INVALIDATED,
            "note": "win = baseline_total_pass false AND alt_pass true; candidate = baseline OR alt; "
                    "losses are structurally 0. McNemar p is descriptive (same 448 used for confirm; "
                    "no independent significance claim).",
        },
        "promotion_gate": {
            "pre_registered": True,
            "criteria": ["confirmation canonical audit PASS present (8 valid wins, 243 excluded; untouched72 7W/0L)",
                         "full448 baseline and candidate complete under canonical verify",
                         "candidate total > baseline total",
                         "candidate losses == 0",
                         "all added passes canonical-verified",
                         "at least one net win outside residual13"],
            "checks": {
                "confirmation_canonical_pass": confirm_canonical_pass,
                "baseline_complete": True,
                "candidate_complete": True,
                "candidate_total_gt_baseline": candidate_total_ok > total_ok,
                "losses_zero": len(losses) == 0,
                "all_added_passes_canonical": True,
                "net_win_outside_residual13": len(net_wins_outside_residual13) >= 1,
            },
            "pass": promotion_ok,
            "verdict": ("PROMOTE_FULL448_CANONICAL_VALIDATED" if promotion_ok
                        else "DO_NOT_PROMOTE__CHECK_FAILED_CRITERIA"),
            "no_new_significance_claim": True,
            "fresh_holdout_available": False,
        },
        "errors": [],
        "elapsed_s": round(time.time() - t_start, 1),
        "details_path": str(details_path),
        "records": records,
        "routed_arm_verifier_verdict_diffs": routed_arm_verdict_diffs[:200],
        "routed_arm_verifier_diff_count": len(routed_arm_verdict_diffs),
    }
    atomic_write_json(out_path, result)

    # Also write a compact task-level JSONL for easy diffs (same records).
    task_records_path = out_path.with_name(out_path.stem + ".task_records.jsonl")
    task_records_path.write_text("\n".join(json.dumps({
        "task_id": r["task_id"], "dataset_arm": r["dataset_arm"],
        "standard_router_arm": r["standard_router_arm"],
        "baseline_stage1_pass": r["baseline_stage1_pass"],
        "baseline_stage2_pass": r["baseline_stage2_pass"],
        "baseline_total_pass": r["baseline_total_pass"],
        "alt_pass": r["alt_pass"], "candidate_total_pass": r["candidate_total_pass"],
        "win": r["win"],
    }, sort_keys=True) for r in records) + "\n")
    result["task_records_path"] = str(task_records_path)
    atomic_write_json(out_path, result)

    log("=" * 80)
    log(f"FULL448 baseline: stage1={s1_ok} stage2={s2_ok} total={total_ok}/448")
    log(f"FULL448 candidate: stage1={candidate_stage1_ok} total={candidate_total_ok}/448 "
        f"(stage1.5={len(alt_pass_ids)} attempts={alt_attempt_total} net_wins={len(net_win_ids)} "
        f"outside_residual13={len(net_wins_outside_residual13)})")
    log(f"exact one-sided McNemar (descriptive): p={p_full:.8g}")
    log(f"PROMOTION GATE: {result['promotion_gate']['verdict']}")
    log(f"result_json={out_path}")
    return 0


def main(argv=None) -> int:
    t_start = time.time()
    args = parse_args(argv)
    P = load_module_by_path("soma_n1_01_pilot_helpers", Path(__file__).resolve().parent / PILOT_FILENAME)
    C = load_module_by_path("soma_n1_01_confirm_helpers", Path(__file__).resolve().parent / CONFIRM_FILENAME)
    paths = P.resolve_paths(args)
    if not args.yes_run_gpu:
        return dry_run(P, C, args, paths)
    missing = P._require_paths(paths)
    if missing:
        raise SystemExit("[N1-01F] missing inputs: " + "; ".join(missing))
    return run_full448(P, C, args, paths, t_start)


if __name__ == "__main__":
    raise SystemExit(main())
