#!/usr/bin/env python3
"""experiment_n1_01_somacross_confirm.py — N1-01 SomaCross frontier85 paired confirmation.

Pre-registered follow-up to the 13 x 44 pilot: evaluate a FIXED cross-arm fallback policy on
the canary35 + frontier85 roster (from .soma/tier1/roster_v2.json) against a fresh,
same-run matched baseline, with the benchmark's exact Stage-1 cart state and the current
hardened soma_v2_engine.  Design + gate: docs/soma-journal/N1_01_SOMACROSS_CONFIRM_DESIGN.md.

WHAT IS PAIRED
  baseline  = the T1-02R Stage-1 protocol for the standard router arm (seed formula below):
              greedy, then if it fails, 3 sampled feedback retries at T=0.55 top-p=0.92;
              pass = any of those verifies.
  candidate = baseline_pass OR (after a verified baseline failure) one greedy generation for
              each arm in the fixed policy list, with that arm's DoRA state, verified by the
              existing benchmark verify(arm, ...).  Fixed first-success stops.
  readout   = STAGE-1-ONLY, exactly like T1-02R's champion/candidate Stage-1 pass readout.
              No 3B / Stage-2 call is made.  Stage-2 is unchanged in production, so this
              additive Stage-1 policy cannot remove a later standard Stage-2 rescue.

PRE-REGISTERED GATE (N1-01 card, stricter than shadow_gate's legacy 0.10):
  * canary35: 0 confirmed regressions under evaluate_canary 2-of-3;
  * frontier85: wins - losses >= 3 AND exact one-sided McNemar p <= 0.05;
  * frontier85 must be complete (or the shadow_gate early-futility abort fires).
  In addition we report the leakage-free subset frontier85 \\ residual13 (72 tasks) and
  require at least 2 wins from outside residual13 before calling a PASS independent.

The candidate policy is fixed from the PILOT (residual13) only; see
PILOT_SOLVER_ARMS below and the design note for the pilot-evidence negative result on
TF-IDF top-k similarity.  Use --policy tfidf_topk for that (non-default) alternative.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

EXPERIMENT = "N1-01-somacross-confirm"
SCHEMA = "soma.n1_01.somacross-confirm/1"
BENCHMARK_FILENAME = "experiment_wave338_soma_v412_corrected_benchmark.py"
PILOT_FILENAME = "experiment_n1_01_somacross_pilot.py"
DEFAULT_ENGINE_SHA_PREFIX = "d89ac6e6"
CANARY_SEED_BASE = 910000
FRONTIER_SEED_BASE = 20261219
CARD_MCNEMAR_ALPHA = 0.05
CARD_MIN_WINS_MINUS_LOSSES = 3
MAX_TEXT_CHARS = 12000

# Candidate policy selected from the completed pilot 13x44 matrix (residual13 only).
# Filled from the pilot log's pass=1 cells: arms (other than the standard router arm of
# that task) that verified at least one residual13 task.  Keep in ARM_ORDER order.
PILOT_SOLVER_ARMS: List[str] = [
    "proto", "dsc", "bit_c99", "vec_c99", "crypto_c99", "endian_pack_c99",
    "simd_swar_c99", "parse_lex_c99", "pid_ctrl_c99",
]
PILOT_SOLVER_TASKS: Dict[str, List[int]] = {
    "proto": [176], "dsc": [176], "bit_c99": [243], "vec_c99": [308],
    "crypto_c99": [308], "endian_pack_c99": [308], "simd_swar_c99": [176],
    "parse_lex_c99": [176], "pid_ctrl_c99": [308],
}
PILOT_SOLVER_ARM_SOURCE = (
    "final N1-01 pilot 13x44 matrix: non-standard arms with arm_pass=True on >=1 residual13 task "
    "(lead-confirmed final list: 176 proto,dsc,simd_swar_c99,parse_lex_c99; 243 bit_c99; "
    "308 vec_c99,crypto_c99,endian_pack_c99,pid_ctrl_c99); frozen before any frontier/canary label use"
)
PILOT_ERRATUM = (
    "pilot task 336 was a ROUTED-ARM pass (graph_bfs_c99, nonrouted=0), not a new solve; "
    "residual13 is not a clean baseline-fail set in the fresh exact-state greedy. "
    "The confirm uses a fresh baseline, so any such task is a tie (or loss), never a win."
)

# The default policy is the fixed pilot-solver arm set above.  The TF-IDF top-k alternative is
# implemented for completeness but is NOT the default (pilot-evidence negative result).
DEFAULT_POLICY = "pilot_arms"
DEFAULT_TFIDF_K = 3


def log(msg: str) -> None:
    print(f"[N1-01C] {msg}", flush=True)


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


def load_pilot_module():
    here = Path(__file__).resolve().parent
    name = "soma_n1_01_pilot_helpers"
    spec = importlib.util.spec_from_file_location(name, str(here / PILOT_FILENAME))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load pilot helpers from {here / PILOT_FILENAME}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_shadow_gate(benchmark_path: Path):
    """Import the canonical shadow_gate (canary / FrontierTracker / McNemar / determinism)."""
    d = str(benchmark_path.parent)
    if d not in sys.path:
        sys.path.insert(0, d)
    import shadow_gate  # noqa: PLC0415
    return shadow_gate


def exact_mcnemar_one_sided_p(wins: int, losses: int) -> float:
    """Same definition as shadow_gate.mcnemar_one_sided_p (exact binomial tail)."""
    if wins < 0 or losses < 0:
        raise ValueError("wins/losses must be nonnegative")
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(wins, n + 1))
    return min(1.0, tail / float(1 << n))


def gate_met(wins: int, losses: int) -> bool:
    """N1-01 card gate: wins-losses >=3 AND exact one-sided McNemar p<=0.05."""
    return (wins - losses >= CARD_MIN_WINS_MINUS_LOSSES) and (
        exact_mcnemar_one_sided_p(wins, losses) <= CARD_MCNEMAR_ALPHA)


def gate_attainable(wins: int, losses: int, remaining: int) -> bool:
    """Best case: all remaining tasks are wins (no more losses)."""
    return gate_met(wins + remaining, losses)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recovery-dir", type=Path, default=None,
                   help="output dir for benchmark.prepare_cascade's reconstructed v4.12 bundle "
                        "(default fresh temp dir); exact benchmark Stage-1 cart state")
    p.add_argument("--roster", type=Path, default=None, help=".soma/tier1/roster_v2.json")
    p.add_argument("--benchmark", type=Path, default=None,
                   help="experiment_wave338_soma_v412_corrected_benchmark.py (sibling default)")
    p.add_argument("--engine", type=Path, default=None, help="soma_v2_engine.py (sibling default)")
    p.add_argument("--out", type=Path, default=Path("n1_01_somacross_confirm_results.json"),
                   help="output JSON path (a .task_records.jsonl is written next to it)")
    p.add_argument("--yes-run-gpu", action="store_true",
                   help="REQUIRED to load the model; without it this is a dry-run preflight")
    p.add_argument("--expected-engine-sha-prefix", default=DEFAULT_ENGINE_SHA_PREFIX,
                   help="soma_v2_engine sha256 prefix (default d89ac6e6); pass '' to override")
    p.add_argument("--policy", choices=["pilot_arms", "tfidf_topk"], default=DEFAULT_POLICY,
                   help="candidate fallback arm ordering (default: pilot_arms, frozen from pilot)")
    p.add_argument("--tfidf-k", type=int, default=DEFAULT_TFIDF_K,
                   help="k for --policy tfidf_topk (default 3; not the pre-registered primary)")
    p.add_argument("--t1-02r-records", type=Path, default=None,
                   help="optional .soma/tier1/t1_02r_task_records.jsonl for BASELINE DIFF ONLY "
                        "(never used as the baseline; it was an older verifier)")
    p.add_argument("--seed", type=int, default=0, help="unused for greedy; recorded provenance seed")
    return p.parse_args(argv)


def resolve_paths(P, args) -> Dict[str, Path]:
    paths = P.resolve_paths(args)
    return paths


# --------------------------------------------------------------------------- #
# Dry run
# --------------------------------------------------------------------------- #
def dry_run(P, args, paths) -> int:
    print("=" * 88)
    print("N1-01 SomaCross CONFIRM — DRY RUN (no --yes-run-gpu given)")
    print("=" * 88, flush=True)
    problems = P._require_paths(paths)
    if problems:
        for p in problems:
            print("[N1-01C] MISSING: " + p)
        return 1
    print(f"[N1-01C] benchmark : {paths['benchmark']}")
    print(f"[N1-01C] engine    : {paths['engine']}")
    print(f"[N1-01C] roster    : {paths['roster']}")
    print(f"[N1-01C] v47 bundle: {paths['v47_bundle']}")
    print(f"[N1-01C] teachers  : {paths['teacher_carts']}")
    print(f"[N1-01C] out       : {paths['out']}")
    print(f"[N1-01C] policy    : {args.policy} "
          f"(pilot_arms={PILOT_SOLVER_ARMS}; tfidf_k={args.tfidf_k})")

    roster, rprobs = P.load_roster(paths["roster"])
    print(f"[N1-01C] roster sha256={roster.get('roster_sha256')} file_sha={sha256_file(paths['roster'])}")
    if rprobs:
        for x in rprobs:
            print("[N1-01C] ROSTER PROBLEM: " + x)
        return 1
    canary = list(roster["sets"]["canary35"])
    frontier = list(roster["sets"]["frontier85"])
    residual = set(roster["sets"]["residual13"])
    print(f"[N1-01C] canary35 n={len(canary)} frontier85 n={len(frontier)} "
          f"residual13 n={len(residual)} overlap={len(set(canary) & set(frontier))} "
          f"residual13_subset_frontier={residual <= set(frontier)}")
    print(f"[N1-01C] leakage-free subset frontier85\\residual13 n={len(set(frontier) - residual)}")
    print("[N1-01C] PRE-REGISTERED GATE: canary 0 confirmed regressions; frontier wins-losses>=3; "
          "exact one-sided McNemar p<=0.05; also report untouched-72 subset and require >=2 "
          "wins from outside residual13 for an independent PASS")
    print(f"[N1-01C] baseline  = T1-02R Stage-1 protocol (greedy + 3 feedback samples at T=.55) on the "
          f"standard router arm, seed=20261219+idx for frontier / 910000+idx*10+attempt for canary")
    print(f"[N1-01C] candidate = baseline_pass OR one greedy generation per arm in the fixed policy list "
          f"after a verified baseline failure; Stage-1-only readout (no 3B/Stage-2)")

    eng_sha = sha256_file(paths["engine"])
    ok_prefix = (not args.expected_engine_sha_prefix) or eng_sha.startswith(args.expected_engine_sha_prefix)
    print(f"[N1-01C] engine_sha={eng_sha} expected_prefix={args.expected_engine_sha_prefix!r} ok={ok_prefix}")
    if not ok_prefix:
        return 1
    print(f"[N1-01C] benchmark_sha={sha256_file(paths['benchmark'])}")

    # If torch/sklearn exist (e.g. on the GPU host), validate the benchmark item constructors too.
    try:
        B, eng = P.import_benchmark(paths["benchmark"], paths["engine"])
    except Exception as e:  # noqa: BLE001
        print(f"[N1-01C] dry-run benchmark import SKIPPED: {type(e).__name__}: {e}")
        print("[N1-01C] static preflight done; no model loaded, no GPU work performed.")
        return 0
    try:
        train_items = P.build_train_items(B)
        eval_items = P.build_eval_items(B)
        checks, iprobs = P.validate_items(B, roster, train_items, eval_items)
        print(f"[N1-01C] eval_items={len(eval_items)} train_items={len(train_items)} "
              f"alpha_default_arms={len(checks['alpha_arms_missing_from_map_default_1.0'])}")
        if iprobs:
            print("[N1-01C] ITEM PROBLEM: " + "; ".join(iprobs))
            return 1
    except Exception as e:  # noqa: BLE001
        print(f"[N1-01C] dry-run item validation skipped: {type(e).__name__}: {e}")
    print("[N1-01C] dry run OK. Exact L4 command is in docs/soma-journal/N1_01_SOMACROSS_CONFIRM_DESIGN.md")
    return 0


# --------------------------------------------------------------------------- #
# GPU confirmation run
# --------------------------------------------------------------------------- #
def run_confirm(P, args, paths, t_start: float) -> int:
    try:
        import torch
        import torch.nn.functional as F
    except Exception as e:  # noqa: BLE001
        raise SystemExit(
            f"[N1-01C] --yes-run-gpu needs a CUDA PyTorch environment, but importing torch failed: "
            f"{type(e).__name__}: {e}. Nothing was run. Omit --yes-run-gpu for the CPU dry run.")

    # The pilot wraps its eval in torch.no_grad(); this script calls set_arm()
    # (in-place weight.copy_ into leaf weights) and generate() directly.  Without
    # disabling grad the first set_arm raises "a leaf Variable that requires grad
    # is being used in an in-place operation" (first launch failed here at 21:53Z).
    torch.set_grad_enabled(False)

    engine_sha = sha256_file(paths["engine"])
    if args.expected_engine_sha_prefix and not engine_sha.startswith(args.expected_engine_sha_prefix):
        raise SystemExit(
            f"[N1-01C] soma_v2_engine sha256={engine_sha} does not start with "
            f"{args.expected_engine_sha_prefix!r}; refusing to run.")
    if not torch.cuda.is_available():
        raise SystemExit(
            "[N1-01C] --yes-run-gpu was given but torch.cuda.is_available() is False. "
            "Refusing to run on CPU; nothing was run.")
    B, eng = P.import_benchmark(paths["benchmark"], paths["engine"])
    if Path(eng.__file__).resolve() != paths["engine"].resolve():
        raise SystemExit(f"[N1-01C] imported soma_v2_engine from {eng.__file__}, expected {paths['engine']}")
    if sha256_file(Path(eng.__file__).resolve()) != engine_sha:
        raise SystemExit("[N1-01C] imported engine sha differs from the precomputed engine sha")
    verify_c99 = getattr(eng, "verify_c99_fenced", None)
    if not (callable(verify_c99) and getattr(B, "verify_c99_fenced", None) is verify_c99
            and getattr(verify_c99, "__module__", "") == "soma_v2_engine"):
        raise SystemExit("[N1-01C] benchmark.verify_c99_fenced is not soma_v2_engine.verify_c99_fenced")

    SG = load_shadow_gate(paths["benchmark"])
    import tier1_eval_log as t1log

    roster, rproblems = P.load_roster(paths["roster"])
    if rproblems:
        raise SystemExit("[N1-01C] roster validation failed: " + "; ".join(rproblems))
    canary_ids = [int(x) for x in roster["sets"]["canary35"]]
    frontier_ids = [int(x) for x in roster["sets"]["frontier85"]]
    residual_ids = [int(x) for x in roster["sets"]["residual13"]]
    if len(canary_ids) != 35 or len(frontier_ids) != 85:
        raise SystemExit("[N1-01C] unexpected canary35/frontier85 sizes")
    if set(canary_ids) & set(frontier_ids):
        raise SystemExit("[N1-01C] canary35 and frontier85 overlap")
    if not set(residual_ids) <= set(frontier_ids):
        raise SystemExit("[N1-01C] residual13 is not a subset of frontier85")

    v47_sha = sha256_file(paths["v47_bundle"])
    if v47_sha != P.EXPECTED_V47_BUNDLE_SHA256:
        raise SystemExit(f"[N1-01C] v47 bundle sha mismatch: {v47_sha}")
    v47_manifest, v47_manifest_sha, v47prob = P.read_bundle_manifest(paths["v47_bundle"])
    if v47prob:
        raise SystemExit("[N1-01C] v47 manifest invalid: " + "; ".join(v47prob))
    teacher_sha_record = {}
    for fn, exp in P.TEACHER_CART_SHA256.items():
        got = sha256_file(paths["teacher_carts"] / fn)
        if got != exp:
            raise SystemExit(f"[N1-01C] teacher cart sha mismatch {fn}: {got}")
        teacher_sha_record[fn] = got
    bench_sha = sha256_file(paths["benchmark"])
    roster_file_sha = sha256_file(paths["roster"])

    device = torch.device("cuda")
    cap = torch.cuda.get_device_capability(0)
    dtype = torch.bfloat16 if cap[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    print("=" * 94)
    log(f"SomaCross CONFIRM: canary35+frontier85 paired Stage-1 confirmation on {hw}; dtype={dtype}")
    log(f"policy={args.policy} pilot_solver_arms={PILOT_SOLVER_ARMS} tfidf_k={args.tfidf_k}")
    log(f"engine_sha={engine_sha}")
    log(f"benchmark_sha={bench_sha} roster_file_sha={roster_file_sha}")
    log(f"v47_bundle_sha={v47_sha} teacher_carts_sha={len(teacher_sha_record)}/3")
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
        raise SystemExit("[N1-01C] eval_items validation failed: " + "; ".join(iproblems))
    log(f"eval_items={len(eval_items)} train_items={len(train_items)}")
    log(f"eval_items[residual13] fingerprint={P.eval_items_fingerprint(eval_items, residual_ids)}")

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

    arm_map = roster.get("arm_map", {})
    n_match = sum(1 for k, v in arm_map.items() if B.ARMS[pred15[int(k)]] == v)
    log(f"router fitted; arm_map agreement {n_match}/{len(arm_map)}; "
        f"router arm differs from gold for {sum(1 for i in frontier_ids if router_arm[i] != arm_map.get(str(i)))} frontier tasks")

    # Optional TF-IDF top-k score (the lead-suggested variant; NOT the default).
    tfidf_scores = None
    if args.policy == "tfidf_topk":
        with torch.no_grad():
            Tn = F.normalize(torch.cat([1.5 * Xtr_sys, 1.5 * Xtr_uw, 1.2 * Xtr_uc], dim=1), dim=1)
            En = F.normalize(torch.cat([1.5 * Xev_sys, 1.5 * Xev_uw, 1.2 * Xev_uc], dim=1), dim=1)
            S = En @ Tn.T
            tr_arm_idx = torch.tensor([c for c, _s, _u in train_items], device=device)
            tfidf_scores = torch.zeros((len(eval_items), len(B.ARMS)), device=device)
            for a in range(len(B.ARMS)):
                mask = (tr_arm_idx == a)
                tfidf_scores[:, a] = S[:, mask].mean(dim=1)
        log("tfidf_topk scores computed: mean cosine over each arm's training prompts, "
            "F.normalize(concat(1.5*sys_char, 1.5*usr_word, 1.2*usr_char))")

    # ------------------------------------------------------------------ #
    # Exact benchmark Stage-1 cart state (same as pilot; prepare_cascade)
    # ------------------------------------------------------------------ #
    recovery_dir_arg = paths.get("recovery_dir")
    _tmp_out_ctx = None
    if recovery_dir_arg is not None:
        recovery_out_dir = Path(recovery_dir_arg)
        recovery_out_dir.mkdir(parents=True, exist_ok=True)
    else:
        _tmp_out_ctx = tempfile.TemporaryDirectory(prefix="n1-01c-recovery-out-")
        recovery_out_dir = Path(_tmp_out_ctx.name)
    try:
        with tempfile.TemporaryDirectory(prefix="n1-01c-staging-") as _stage_tmp:
            log(f"benchmark.prepare_cascade(output_dir={recovery_out_dir}, staging_dir=<fresh temp>) ...")
            (p15_map, p3_map, fp16_arms_prep, prepared_bundle_mb,
             prepared_bundle_sha_ret) = B.prepare_cascade(recovery_out_dir, Path(_stage_tmp))
            prepared_bundle_path = recovery_out_dir / "soma_v412_reconstructed_ternary_44skill.soma_cascade"
            prepared_bundle_sha = sha256_file(prepared_bundle_path)
            if prepared_bundle_sha != prepared_bundle_sha_ret:
                raise SystemExit("[N1-01C] prepare_cascade sha mismatch")
            if set(fp16_arms_prep) != P.FP16_ARMS:
                raise SystemExit("[N1-01C] prepare_cascade fp16_arms != benchmark set")
            _gm, generated_manifest_sha, _gmprob = P.read_bundle_manifest(prepared_bundle_path)
            if _gmprob:
                raise SystemExit("[N1-01C] prepared manifest invalid: " + "; ".join(_gmprob))
            log(f"prepared bundle sha={prepared_bundle_sha} mb={prepared_bundle_mb} "
                f"manifest={generated_manifest_sha}")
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
    finally:
        if _tmp_out_ctx is not None:
            _tmp_out_ctx.cleanup()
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
    del carts15

    # ------------------------------------------------------------------ #
    # Phase 0 determinism (two 5-prompt logit checksum passes; T1-02R protocol)
    # ------------------------------------------------------------------ #
    det0 = SG.run_determinism_checksum_from_model(m15, tok, device=device)
    det1 = SG.run_determinism_checksum_from_model(m15, tok, device=device)
    det = SG.compare_checksums(det0, det1, expected_prompts=5)
    log(f"determinism ok={det.get('ok')} checksum={det.get('baseline_checksum')} reasons={det.get('reasons')}")

    # ------------------------------------------------------------------ #
    # Policy (fixed from pilot only) and task evaluation helpers
    # ------------------------------------------------------------------ #
    def alt_arms_for(idx: int) -> List[str]:
        std = router_arm[idx]
        if args.policy == "pilot_arms":
            return [a for a in PILOT_SOLVER_ARMS if a != std]
        # tfidf_topk
        order = torch.argsort(tfidf_scores[idx], descending=True).tolist()
        out = [B.ARMS[j] for j in order if B.ARMS[j] != std][: int(args.tfidf_k)]
        return out

    def set_arm(arm: str) -> None:
        for k, w in dora_w15[arm].items():
            getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w)

    def safe_verify(arm: str, raw: str, target) -> Tuple[bool, str]:
        try:
            ok, err = B.verify(arm, raw, target)
            return bool(ok), ("" if err is None else str(err))
        except Exception as e:  # noqa: BLE001
            return False, f"VERIFY_EXCEPTION {type(e).__name__}: {e}"

    def clip(s: str) -> str:
        return s if len(s) <= MAX_TEXT_CHARS else s[:MAX_TEXT_CHARS] + "…[truncated]"

    def standard_stage1(idx: int, seed: int) -> Tuple[bool, dict]:
        """Exact T1-02R stage1_one: greedy then 3 feedback samples at T=.55 top-p .92."""
        torch.manual_seed(int(seed))
        torch.cuda.manual_seed_all(int(seed))
        arm = router_arm[idx]
        set_arm(arm)
        max_t = int(eval_items[idx][4])
        enc = tok([ev_txt[idx]], return_tensors="pt").to(device)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = m15.generate(**enc, max_new_tokens=max_t, do_sample=False, pad_token_id=tok.eos_token_id)
            raw = tok.decode(out[0][in_len:], skip_special_tokens=True)
            ok, err = safe_verify(arm, raw, eval_items[idx][3])
        pieces = [{"phase": "greedy", "pass": bool(ok), "error": clip(err), "text": clip(raw),
                   "text_sha256": sha256_text(raw)}]
        if not ok:
            fb = fmt(eval_items[idx][1],
                     f"{eval_items[idx][2]}\n\nPrevious attempt failed verification with:\n{err}\n\nFix it. Output ONLY valid raw output with zero markdown fences.")
            enc2 = tok([fb], return_tensors="pt").to(device)
            in_len2 = enc2["input_ids"].shape[1]
            with torch.no_grad():
                out2 = m15.generate(**enc2, max_new_tokens=max_t, do_sample=True, temperature=0.55,
                                    top_p=0.92, num_return_sequences=3, pad_token_id=tok.eos_token_id)
                for rk in range(3):
                    rawk = tok.decode(out2[rk][in_len2:], skip_special_tokens=True)
                    okk, errk = safe_verify(arm, rawk, eval_items[idx][3])
                    pieces.append({"phase": "sample3", "index": rk, "pass": bool(okk),
                                   "error": clip(errk), "text": clip(rawk),
                                   "text_sha256": sha256_text(rawk)})
                    if okk:
                        ok = True
                        break
        return bool(ok), {"arm": arm, "seed": int(seed), "max_t": max_t, "pieces": pieces}

    def greedy_alt(idx: int, arm: str, seed: int) -> dict:
        """One greedy generation for an alternative arm (no feedback, no retries)."""
        max_t = int(eval_items[idx][4])
        torch.manual_seed(int(seed))
        torch.cuda.manual_seed_all(int(seed))
        set_arm(arm)
        enc = tok([ev_txt[idx]], return_tensors="pt").to(device)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = m15.generate(**enc, max_new_tokens=max_t, do_sample=False, pad_token_id=tok.eos_token_id)
            raw = tok.decode(out[0][in_len:], skip_special_tokens=True)
            ok, err = safe_verify(arm, raw, eval_items[idx][3])
        return {"arm": arm, "pass": bool(ok), "error": clip(err), "text": clip(raw),
                "text_sha256": sha256_text(raw), "max_t": max_t, "seed": int(seed)}

    def evaluate_task(idx: int, seed: int) -> dict:
        bpass, bdetail = standard_stage1(idx, seed)
        details = {"alt_attempts": []}
        cpass = bool(bpass)
        if not bpass:
            for arm in alt_arms_for(idx):
                d = greedy_alt(idx, arm, seed)
                details["alt_attempts"].append(d)
                if d["pass"]:
                    cpass = True
                    break
        return {
            "task_id": int(idx), "seed": int(seed), "standard_router_arm": router_arm[idx],
            "gold_arm": arm_map.get(str(idx)), "max_t": int(eval_items[idx][4]),
            "baseline_pass": bool(bpass), "candidate_pass": bool(cpass),
            "baseline_detail": bdetail, "alt_attempts": details["alt_attempts"],
            "delta_lp": 0.0,
        }

    # ------------------------------------------------------------------ #
    # Output scaffolding
    # ------------------------------------------------------------------ #
    out_path: Path = paths["out"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    task_records_path = out_path.with_name(out_path.stem + ".task_records.jsonl")
    result: Dict[str, Any] = {
        "schema": SCHEMA, "experiment": EXPERIMENT, "status": "running",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_start)),
        "argv": sys.argv,
        "device": {"name": hw, "capability": [int(cap[0]), int(cap[1])], "dtype": str(dtype)},
        "provenance": {
            "benchmark": {"path": str(paths["benchmark"]), "sha256": bench_sha},
            "engine": {"path": str(paths["engine"]), "sha256": engine_sha,
                       "expected_prefix": args.expected_engine_sha_prefix,
                       "verify_c99_fenced_module": getattr(verify_c99, "__module__", None)},
            "roster": {"path": str(paths["roster"]), "file_sha256": roster_file_sha,
                       "roster_sha256_field": roster.get("roster_sha256")},
            "v47_bundle": {"path": str(paths["v47_bundle"]), "sha256": v47_sha,
                           "manifest_canonical_sha256": v47_manifest_sha},
            "teacher_carts": teacher_sha_record,
            "recovery": recovery_info,
            "cart_state_source": ("benchmark.prepare_cascade staging p15_map -> benchmark carts15 "
                                  "lines 429-436 (fp16 load_soma_cart; ternary pack_ternary_bytes "
                                  "tau=0.9 except simd_swar_c99 tau=0.55) = exact benchmark Stage-1 state"),
            "policy": {
                "name": args.policy,
                "pilot_solver_arms": list(PILOT_SOLVER_ARMS),
                "pilot_solver_tasks": PILOT_SOLVER_TASKS,
                "pilot_solver_arm_source": PILOT_SOLVER_ARM_SOURCE,
                "pilot_erratum_task336": PILOT_ERRATUM,
                "tfidf_k": int(args.tfidf_k),
                "definition": ("after verified baseline Stage-1 failure: one greedy generation for "
                               "each arm in the fixed pilot-solver list (excluding that task's standard "
                               "router arm), first success stops; else candidate fails") if args.policy == "pilot_arms"
                              else ("after verified baseline Stage-1 failure: top-k (mean cosine) TF-IDF "
                                    "similarity-ranked non-routed arms, one greedy each; NOT the default"),
            },
            "eval_items_fingerprint_448": P.eval_items_fingerprint(eval_items),
            "router_arm_map_agreement": {"n": len(arm_map), "match": n_match},
        },
        "gate_definition": {
            "canary35": "0 confirmed regressions (shadow_gate.evaluate_canary, 2-of-3 retry)",
            "frontier85": f"wins-losses >= {CARD_MIN_WINS_MINUS_LOSSES} AND exact one-sided McNemar p <= {CARD_MCNEMAR_ALPHA}",
            "early_abort": ("shadow_gate FrontierTracker defaults: (losses>=4 and wins==0) or "
                            "(evaluated>=25 and losses-wins>=5); plus an impossibility stop when "
                            "wins+remaining cannot reach the card gate"),
            "readout": "STAGE-1-ONLY (T1-02R stage1_one); no Stage-2 / 3B in this gate",
            "baseline": "fresh same-run T1-02R Stage-1 protocol; NOT T1-02R champion_pass (older verifier)",
            "leakage_note": ("frontier85 includes residual13 (3 pilot-known wins). Full-85 card gate is the "
                             "formal gate; frontier85\\residual13 (72) and wins outside residual13 are reported separately"),
        },
        "determinism": det,
        "policy": {"name": args.policy, "pilot_solver_arms": list(PILOT_SOLVER_ARMS),
                   "tfidf_k": int(args.tfidf_k)},
        "checks": {"checks": checks,
                   "canary_overlap_frontier": 0, "residual13_subset_frontier": True},
        "canary": None, "canary_details": None,
        "frontier": None, "frontier_records": [], "task_records_sha256": None,
        "status_detail": {},
    }

    def checkpoint():
        result["elapsed_s"] = round(time.time() - t_start, 1)
        atomic_write_json(out_path, result)

    checkpoint()

    if not det.get("ok"):
        result["status"] = "aborted_determinism"
        result["gate"] = {"card_gate_met": False, "verdict": "ABORT_DETERMINISM"}
        checkpoint()
        log("DETERMINISM FAILED -> abort before canary; nothing science-relevant was run")
        return 2

    task_records: List[dict] = []
    canary_task_details: Dict[str, Any] = {}

    # ------------------------------------------------------------------ #
    # Canary35 (candidate evaluate_canary; 2-of-3 retry on a candidate miss)
    # ------------------------------------------------------------------ #
    def canary_run(tid, attempt):
        idx = int(tid)
        seed = CANARY_SEED_BASE + idx * 10 + int(attempt)
        r = evaluate_task(idx, seed)
        canary_task_details.setdefault(str(idx), []).append(r)
        log(f"canary task={idx} attempt={attempt} seed={seed} baseline={int(r['baseline_pass'])} "
            f"candidate={int(r['candidate_pass'])} alt_tries={len(r['alt_attempts'])}")
        return bool(r["candidate_pass"])

    canary_res = SG.evaluate_canary(canary_ids, canary_run)
    result["canary"] = {k: v for k, v in canary_res.items() if k != "records"}
    result["canary"]["records"] = canary_res.get("records")
    result["canary_details"] = canary_task_details
    checkpoint()
    log(f"canary ok={canary_res['canary_ok']} regressions={canary_res['n_confirmed_regressions']} "
        f"retried={canary_res['retried_tasks']} attempts={canary_res['attempts_total']}")

    if not canary_res["canary_ok"]:
        result["status"] = "complete_canary_failed"
        result["gate"] = {"card_gate_met": False, "verdict": "KILL_CANARY_REGRESSION",
                          "canary_ok": False}
        checkpoint()
        log("CANARY CONFIRMED REGRESSION -> KILL before frontier (T1-02R protocol)")
        return 3

    # ------------------------------------------------------------------ #
    # Frontier85 paired (fresh baseline vs candidate; same seed)
    # ------------------------------------------------------------------ #
    ft = SG.FrontierTracker()
    frontier_records: List[dict] = []
    extra_abort = None
    for i, idx in enumerate(frontier_ids):
        seed = FRONTIER_SEED_BASE + idx
        r = evaluate_task(idx, seed)
        rec = ft.add(idx, champion_pass=bool(r["baseline_pass"]),
                     candidate_pass=bool(r["candidate_pass"]), delta_lp=0.0)
        r["outcome"] = rec["outcome"]
        r["evaluated"] = rec["evaluated"]
        frontier_records.append(r)
        result["frontier_records"] = frontier_records
        # small task record for tier1_eval_log
        task_records.append(t1log.make_task_record(
            task_id=idx, arm=router_arm[idx], seed=seed,
            gold_arm=arm_map.get(str(idx)), stage1_pass=bool(r["candidate_pass"]),
            stage2_pass=False, champion_pass=bool(r["baseline_pass"]),
            candidate_pass=bool(r["candidate_pass"]), delta_lp=0.0,
            causal_flip_if_lost=bool(r["baseline_pass"] and not r["candidate_pass"]),
            champion_stage1_pass=bool(r["baseline_pass"]),
            candidate_stage1_pass=bool(r["candidate_pass"]),
            alt_arms_tried=[a["arm"] for a in r["alt_attempts"]],
            alt_arms_passed=[a["arm"] for a in r["alt_attempts"] if a["pass"]],
        ))
        log(f"frontier {i + 1}/85 task={idx} seed={seed} baseline={int(r['baseline_pass'])} "
            f"candidate={int(r['candidate_pass'])} outcome={rec['outcome']} "
            f"w={ft.wins} l={ft.losses} t={ft.ties} alt_tries={len(r['alt_attempts'])}")
        checkpoint()
        if ft.aborted_reason is not None:
            break
        remaining = len(frontier_ids) - (i + 1)
        if remaining > 0 and not gate_attainable(ft.wins, ft.losses, remaining):
            extra_abort = ("impossible_card_gate: wins+remaining cannot reach wins-losses>=3 "
                           "and exact one-sided McNemar p<=0.05")
            break
    frontier_summary = ft.summary()
    if extra_abort:
        frontier_summary["extra_abort_reason"] = extra_abort
    result["frontier"] = frontier_summary
    result["frontier_records"] = frontier_records
    result["status_detail"] = {
        "extra_abort_reason": extra_abort,
        "frontier_tasks_evaluated": len(frontier_records),
    }

    # canary task records (T1-02R style)
    for cid in canary_ids:
        det_ = canary_task_details.get(str(cid), [])
        a0 = det_[0] if det_ else {"baseline_pass": False, "candidate_pass": False}
        cpass_any = bool(canary_res["records"][str(cid)]["pass"])
        task_records.append(t1log.make_task_record(
            task_id=int(cid), arm=router_arm[int(cid)],
            seed=CANARY_SEED_BASE + int(cid) * 10, gold_arm=arm_map.get(str(cid)),
            stage1_pass=cpass_any, stage2_pass=False,
            champion_pass=bool(a0.get("baseline_pass")), candidate_pass=cpass_any,
            delta_lp=0.0, causal_flip_if_lost=False,
            champion_stage1_pass=bool(a0.get("baseline_pass")),
            candidate_stage1_pass=cpass_any,
            canary_attempts=list(canary_res["records"][str(cid)]["attempts"]),
        ))
    try:
        task_records_sha = t1log.write_task_records(task_records_path, task_records)
    except Exception as e:  # noqa: BLE001
        task_records_sha = None
        log(f"task_records write failed: {type(e).__name__}: {e}")
    result["task_records_sha256"] = task_records_sha
    result["task_records_path"] = str(task_records_path)

    # Optional T1-02R baseline diff (never used as the baseline)
    if args.t1_02r_records is not None and Path(args.t1_02r_records).is_file():
        try:
            old = {int(x["task_id"]): x for x in
                   (json.loads(l) for l in Path(args.t1_02r_records).read_text().splitlines() if l.strip())}
            diffs = []
            arm_diffs = []
            for r in frontier_records:
                o = old.get(r["task_id"])
                if o is None:
                    continue
                if bool(o.get("champion_pass")) != bool(r["baseline_pass"]):
                    diffs.append({"task_id": r["task_id"], "old_champion_pass": bool(o.get("champion_pass")),
                                  "new_baseline_pass": bool(r["baseline_pass"])})
                if o.get("arm") != router_arm[r["task_id"]]:
                    arm_diffs.append({"task_id": r["task_id"], "old_arm": o.get("arm"),
                                      "new_router_arm": router_arm[r["task_id"]]})
            result["t1_02r_baseline_diff"] = {
                "n_records": len(old), "n_diff": len(diffs), "diffs": diffs[:50],
                "n_arm_diff": len(arm_diffs), "arm_diffs": arm_diffs[:20],
                "note": "T1-02R champion_pass is never used as the baseline (older verifier/errata); diff only",
            }
            log(f"T1-02R old champion_pass vs fresh baseline: {len(diffs)} differences; "
                f"arm diffs={len(arm_diffs)} (old baseline is NOT used)")
        except Exception as e:  # noqa: BLE001
            log(f"T1-02R records diff skipped: {type(e).__name__}: {e}")

    # ------------------------------------------------------------------ #
    # Gate arithmetic
    # ------------------------------------------------------------------ #
    w, l, ties, n = ft.wins, ft.losses, ft.ties, ft.evaluated
    complete = (n == len(frontier_ids))
    aborted = (ft.aborted_reason is not None) or (extra_abort is not None)
    p = exact_mcnemar_one_sided_p(w, l)
    card_met = bool(complete and not aborted and gate_met(w, l) and canary_res["canary_ok"])

    resid = set(residual_ids)
    out_records = [r for r in frontier_records if r["task_id"] not in resid
                   and r["outcome"] in ("win", "loss", "tie")]
    w_out = sum(1 for r in out_records if r["outcome"] == "win")
    l_out = sum(1 for r in out_records if r["outcome"] == "loss")
    p_out = exact_mcnemar_one_sided_p(w_out, l_out)
    out_complete = (len(out_records) == len(frontier_ids) - len(resid))
    out_met = bool(out_complete and (w_out - l_out >= CARD_MIN_WINS_MINUS_LOSSES)
                   and p_out <= CARD_MCNEMAR_ALPHA)
    in_wins = sum(1 for r in frontier_records if r["task_id"] in resid and r["outcome"] == "win")
    independent_met = bool(card_met and out_met and w_out >= 2)

    if aborted:
        verdict = "KILL_EARLY__" + (ft.aborted_reason or extra_abort or "aborted").replace(":", "_")
    elif not complete:
        verdict = "INCOMPLETE"
    elif card_met:
        verdict = ("PASS_CARD_GATE_FULL85__INDEPENDENT_IF_SUBSET_MET_AND_WOUT_GE2"
                   if independent_met else "PASS_CARD_GATE_FULL85__NOT_INDEPENDENT")
    else:
        verdict = "KILL_INSUFFICIENT_EVIDENCE"

    result["gate"] = {
        "wins": w, "losses": l, "ties": ties, "evaluated": n, "complete": complete,
        "aborted": aborted, "abort_reason": ft.aborted_reason, "extra_abort_reason": extra_abort,
        "wins_minus_losses": w - l,
        "wins_minus_losses_ge_3": bool(w - l >= CARD_MIN_WINS_MINUS_LOSSES),
        "exact_one_sided_mcnemar_p": p,
        "mcnemar_p_le_0.05": bool(p <= CARD_MCNEMAR_ALPHA),
        "canary_ok": bool(canary_res["canary_ok"]),
        "card_gate_met": card_met,
        "independent_requirement_met": independent_met,
        "leakage_free_subset": {
            "definition": "frontier85 minus residual13 (72 tasks), disjoint from pilot selection set",
            "n": len(out_records), "wins": w_out, "losses": l_out,
            "exact_one_sided_mcnemar_p": p_out, "gate_met": out_met,
            "complete": out_complete,
        },
        "in_sample_residual13_wins": in_wins,
        "wins_outside_residual13": w_out,
        "verdict": verdict,
        "t1_02r_shadow_gate_legacy": {
            "note": "shadow_gate FrontierTracker summary uses its legacy mcnemar_alpha=0.10 / "
                    "delta-LP branch; NOT the N1-01 card gate. delta_lp is 0.0 by construction.",
            "legacy_promote_field": bool(frontier_summary.get("promote")),
        },
        "t1_02r_protocol_comparability": (
            "Same canary35/frontier85, same seed formulas, same shadow_gate retry/early-abort, "
            "same Stage-1-only readout; the N1-01 card gate is stricter (p<=0.05 + win diff>=3) "
            "and replaces shadow_gate's legacy p<=0.10 OR delta-LP rule."
        ),
    }
    result["status"] = "complete"
    result["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    checkpoint()
    log("=" * 78)
    log(f"CONFIRM gate: w={w} l={l} ties={ties} n={n} p={p:.6g} canary_ok={canary_res['canary_ok']} "
        f"card_gate_met={card_met}")
    log(f"untouched72: w={w_out} l={l_out} p={p_out:.6g} met={out_met}; in-sample wins={in_wins}")
    log(f"VERDICT: {verdict}")
    log(f"result_json={out_path}")
    return 0


def main(argv=None) -> int:
    t_start = time.time()
    args = parse_args(argv)
    P = load_pilot_module()
    paths = resolve_paths(P, args)
    if not args.yes_run_gpu:
        return dry_run(P, args, paths)
    missing = P._require_paths(paths)
    if missing:
        raise SystemExit("[N1-01C] missing inputs: " + "; ".join(missing))
    return run_confirm(P, args, paths, t_start)


if __name__ == "__main__":
    raise SystemExit(main())
