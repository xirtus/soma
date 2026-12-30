# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 45: Real-Weights Qwen3 RSI-Anything + RS-JEPA End-to-End Benchmark.

Exercises the full Tier 1 RSI-JEPA pipeline:
  1. Trains :class:`~soma.rs_jepa.RsJepaWorldModel` strictly on executed
     ground-truth transitions (``executed=True``), verifying that
     ``skipped_unexecuted`` blocks imagined rollouts (zero Optimistic Drift)
     and :func:`~soma.rs_jepa.sigreg_loss` prevents representation collapse.
  2. Runs :class:`~soma.rsi_anything.RsiAnythingLoop`
     (``Propose K=8 -> Predict -> Select M=2 -> Evaluate -> Learn -> Retain``)
     against deterministic Python ``compile()``/unit-test verifiers, measuring
     execution budget saved (%), Stage-1 filtering latency (ms), and pass rate
     against a uniform random M-of-K baseline.
  3. Runs :class:`~soma.jepa_rollout.JepaLatentPlanner` multi-step latent
     rollout and best-plan selection.
  4. Exports the trained JEPA critic as a verified ``soma.craft/0.3``
     ``kind = "predictor"`` craft via :func:`~soma.jepa_pack.export_predictor_craft`.
  5. When ``model_path`` is provided and no ``generate_fn`` is injected, loads the
     real ``mlx_lm`` model to generate candidate completions, extracts mid-layer
     hidden states from its completions for :class:`~soma.rs_jepa.RsJepaWorldModel`,
     and runs a live :class:`~soma.mlx_hooks.ResidualStreamTap` probe.

Writes ``JEPA_BENCHMARK.json`` and ``JEPA_REPORT.md`` when ``out_dir`` is given.
"""
from __future__ import annotations

import json
import random
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from blake3 import blake3
import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np

from .jepa_pack import export_predictor_craft, load_predictor_craft
from .jepa_rollout import JepaLatentPlanner
from .mlx_hooks import ResidualStreamTap, run_live_residual_probe
from .rs_jepa import RsJepaWorldModel, sigreg_loss
from .rsi_anything import RsiAnythingLoop
from .util import atomic_write, now

ProposeFn = Callable[[str, int], list[str]]

# ---------------------------------------------------------------------------
# Deterministic Python coding benchmark suite (compile() + unit-test verifiers)
# ---------------------------------------------------------------------------


def _make_python_verifier(fn_name: str, cases: list[tuple[tuple[Any, ...], Any]]) -> Callable[[str], tuple[bool, str]]:
    """Build a deterministic Python ``compile()`` + unit-test verifier."""

    def _verify(candidate: str) -> tuple[bool, str]:
        try:
            code = compile(candidate, f"<{fn_name}>", "exec")
        except SyntaxError as exc:
            return False, f"SyntaxError: {exc.msg}"

        ns: dict[str, Any] = {}
        try:
            exec(code, ns, ns)
        except Exception as exc:  # noqa: BLE001
            return False, f"ExecError: {type(exc).__name__}: {exc}"

        fn = ns.get(fn_name)
        if not callable(fn):
            return False, f"MissingCallable: {fn_name}"

        for args, expected in cases:
            try:
                got = fn(*args)
            except Exception as exc:  # noqa: BLE001
                return False, f"RuntimeError: {type(exc).__name__}: {exc}"
            if got != expected:
                return False, f"AssertionError: {fn_name}{args} == {got!r}, expected {expected!r}"
        return True, "all_tests_passed"

    return _verify


def _build_benchmark_tasks() -> list[dict[str, Any]]:
    """Create 8 deterministic Python coding tasks with K=8 candidate pools."""
    specs: list[dict[str, Any]] = [
        {
            "task_id": "py_fib",
            "fn_name": "fibonacci",
            "prompt": "Write Python function fibonacci(n) returning the n-th Fibonacci number.",
            "goal": "all_tests_passed",
            "good": [
                (
                    "def fibonacci(n):\n"
                    "    a, b = 0, 1\n"
                    "    for _ in range(n):\n"
                    "        a, b = b, a + b\n"
                    "    return a\n"
                ),
                (
                    "def fibonacci(n):\n"
                    "    if n <= 1:\n"
                    "        return n\n"
                    "    a, b = 0, 1\n"
                    "    for _ in range(2, n + 1):\n"
                    "        a, b = b, a + b\n"
                    "    return b\n"
                ),
            ],
            "cases": [((0,), 0), ((1,), 1), ((6,), 8), ((10,), 55)],
        },
        {
            "task_id": "py_pal",
            "fn_name": "is_palindrome",
            "prompt": "Write Python function is_palindrome(s) checking if s reads the same backwards.",
            "goal": "all_tests_passed",
            "good": [
                "def is_palindrome(s):\n    return s == s[::-1]\n",
                "def is_palindrome(s):\n    clean = str(s)\n    return clean == clean[::-1]\n",
            ],
            "cases": [(("racecar",), True), (("soma",), False), (("",), True), (("aba",), True)],
        },
        {
            "task_id": "py_bsearch",
            "fn_name": "binary_search",
            "prompt": "Write Python function binary_search(arr, target) returning index or -1.",
            "goal": "all_tests_passed",
            "good": [
                (
                    "def binary_search(arr, target):\n"
                    "    lo, hi = 0, len(arr) - 1\n"
                    "    while lo <= hi:\n"
                    "        mid = (lo + hi) // 2\n"
                    "        if arr[mid] == target:\n"
                    "            return mid\n"
                    "        if arr[mid] < target:\n"
                    "            lo = mid + 1\n"
                    "        else:\n"
                    "            hi = mid - 1\n"
                    "    return -1\n"
                ),
                (
                    "def binary_search(arr, target):\n"
                    "    for idx, val in enumerate(arr):\n"
                    "        if val == target:\n"
                    "            return idx\n"
                    "    return -1\n"
                ),
            ],
            "cases": [(([1, 3, 5, 7, 9], 5), 2), (([1, 3, 5, 7, 9], 4), -1), (([], 1), -1)],
        },
        {
            "task_id": "py_merge",
            "fn_name": "merge_sorted",
            "prompt": "Write Python function merge_sorted(a, b) merging two sorted lists.",
            "goal": "all_tests_passed",
            "good": [
                "def merge_sorted(a, b):\n    return sorted(list(a) + list(b))\n",
                (
                    "def merge_sorted(a, b):\n"
                    "    out = []\n"
                    "    i = j = 0\n"
                    "    while i < len(a) and j < len(b):\n"
                    "        if a[i] <= b[j]:\n"
                    "            out.append(a[i]); i += 1\n"
                    "        else:\n"
                    "            out.append(b[j]); j += 1\n"
                    "    return out + list(a[i:]) + list(b[j:])\n"
                ),
            ],
            "cases": [(([1, 4], [2, 3, 5]), [1, 2, 3, 4, 5]), (([], [1]), [1])],
        },
        {
            "task_id": "py_vowels",
            "fn_name": "count_vowels",
            "prompt": "Write Python function count_vowels(s) counting vowels in s.",
            "goal": "all_tests_passed",
            "good": [
                "def count_vowels(s):\n    return sum(1 for ch in s.lower() if ch in 'aeiou')\n",
                "def count_vowels(s):\n    vowels = set('aeiouAEIOU')\n    return sum(1 for ch in s if ch in vowels)\n",
            ],
            "cases": [(("soma",), 2), (("AEIOU",), 5), (("xyz",), 0)],
        },
        {
            "task_id": "py_gcd",
            "fn_name": "gcd",
            "prompt": "Write Python function gcd(a, b) returning greatest common divisor.",
            "goal": "all_tests_passed",
            "good": [
                (
                    "def gcd(a, b):\n"
                    "    while b:\n"
                    "        a, b = b, a % b\n"
                    "    return abs(a)\n"
                ),
                "def gcd(a, b):\n    import math\n    return math.gcd(a, b)\n",
            ],
            "cases": [((48, 18), 6), ((17, 5), 1), ((0, 7), 7)],
        },
        {
            "task_id": "py_flatten",
            "fn_name": "flatten_list",
            "prompt": "Write Python function flatten_list(nested) flattening nested lists.",
            "goal": "all_tests_passed",
            "good": [
                (
                    "def flatten_list(nested):\n"
                    "    out = []\n"
                    "    for item in nested:\n"
                    "        if isinstance(item, list):\n"
                    "            out.extend(flatten_list(item))\n"
                    "        else:\n"
                    "            out.append(item)\n"
                    "    return out\n"
                ),
                (
                    "def flatten_list(nested):\n"
                    "    stack = list(reversed(nested))\n"
                    "    out = []\n"
                    "    while stack:\n"
                    "        item = stack.pop()\n"
                    "        if isinstance(item, list):\n"
                    "            stack.extend(reversed(item))\n"
                    "        else:\n"
                    "            out.append(item)\n"
                    "    return out\n"
                ),
            ],
            "cases": [(([1, [2, [3, 4]], 5],), [1, 2, 3, 4, 5]), (([],), [])],
        },
        {
            "task_id": "py_twosum",
            "fn_name": "two_sum",
            "prompt": "Write Python function two_sum(nums, target) returning pair of indices.",
            "goal": "all_tests_passed",
            "good": [
                (
                    "def two_sum(nums, target):\n"
                    "    seen = {}\n"
                    "    for i, x in enumerate(nums):\n"
                    "        if target - x in seen:\n"
                    "            return [seen[target - x], i]\n"
                    "        seen[x] = i\n"
                    "    return []\n"
                ),
                (
                    "def two_sum(nums, target):\n"
                    "    for i in range(len(nums)):\n"
                    "        for j in range(i + 1, len(nums)):\n"
                    "            if nums[i] + nums[j] == target:\n"
                    "                return [i, j]\n"
                    "    return []\n"
                ),
            ],
            "cases": [(([2, 7, 11, 15], 9), [0, 1]), (([3, 2, 4], 6), [1, 2])],
        },
    ]

    tasks: list[dict[str, Any]] = []
    for idx, spec in enumerate(specs):
        fn_name = spec["fn_name"]
        bad = [
            f"def {fn_name}(*args)\n    return None  # SyntaxError missing colon\n",
            f"def {fn_name}(*args):\n    raise RuntimeError('unimplemented stub')\n",
            f"def {fn_name}(*args):\n    return undefined_symbol_xyz\n",
            f"def {fn_name}(*args):\n    return -999999\n",
            f"def {fn_name}(*args):\n    pass  # TODO\n",
            f"def wrong_name_{idx}(*args):\n    return 0\n",
        ]
        # Deterministic interleaved pool of K=8 (2 good, 6 bad) with good not at index 0
        pool = [bad[0], bad[1], spec["good"][0], bad[2], bad[3], spec["good"][1], bad[4], bad[5]]
        tasks.append(
            {
                "task_id": spec["task_id"],
                "prompt": spec["prompt"],
                "goal": spec["goal"],
                "candidates": pool,
                "verify_fn": _make_python_verifier(fn_name, spec["cases"]),
            }
        )
    return tasks


def _build_training_transitions() -> list[dict[str, Any]]:
    """Build executed ground-truth transitions + unexecuted imagined rollouts."""
    executed_good = [
        {
            "prompt": "Write Python function sum_list(xs) returning sum of xs.",
            "action": "def sum_list(xs):\n    return sum(xs)\n",
            "outcome": "all_tests_passed",
            "goal": "all_tests_passed",
            "passed": True,
            "cost": 0.0,
            "executed": True,
        },
        {
            "prompt": "Write Python function max_val(xs) returning maximum element.",
            "action": "def max_val(xs):\n    return max(xs)\n",
            "outcome": "all_tests_passed",
            "goal": "all_tests_passed",
            "passed": True,
            "cost": 0.0,
            "executed": True,
        },
        {
            "prompt": "Write Python function reverse_str(s) reversing string s.",
            "action": "def reverse_str(s):\n    return s[::-1]\n",
            "outcome": "all_tests_passed",
            "goal": "all_tests_passed",
            "passed": True,
            "cost": 0.0,
            "executed": True,
        },
        {
            "prompt": "Write Python function is_even(n) checking parity.",
            "action": "def is_even(n):\n    return n % 2 == 0\n",
            "outcome": "all_tests_passed",
            "goal": "all_tests_passed",
            "passed": True,
            "cost": 0.0,
            "executed": True,
        },
        {
            "prompt": "Write Python function factorial(n) returning n!.",
            "action": "def factorial(n):\n    res = 1\n    for i in range(2, n + 1):\n        res *= i\n    return res\n",
            "outcome": "all_tests_passed",
            "goal": "all_tests_passed",
            "passed": True,
            "cost": 0.0,
            "executed": True,
        },
        {
            "prompt": "Write Python function clamp(x, lo, hi) clamping x.",
            "action": "def clamp(x, lo, hi):\n    return max(lo, min(hi, x))\n",
            "outcome": "all_tests_passed",
            "goal": "all_tests_passed",
            "passed": True,
            "cost": 0.0,
            "executed": True,
        },
    ]
    # Training failures use distinct failure modes and source strings from the
    # benchmark evaluation tasks below so no literal failure template is shared
    # between train and test fixtures.
    executed_bad = [
        {
            "prompt": "Write Python function sum_list(xs) returning sum of xs.",
            "action": "def sum_list(xs):\n    total = 0\n    for x in xs\n        total += x\n    return total\n",
            "outcome": "SyntaxError: expected ':' after for statement",
            "goal": "all_tests_passed",
            "passed": False,
            "cost": 1.0,
            "executed": True,
        },
        {
            "prompt": "Write Python function max_val(xs) returning maximum element.",
            "action": "def max_val(xs):\n    raise NotImplementedError('max_val is not implemented yet')\n",
            "outcome": "NotImplementedError: max_val is not implemented yet",
            "goal": "all_tests_passed",
            "passed": False,
            "cost": 1.0,
            "executed": True,
        },
        {
            "prompt": "Write Python function reverse_str(s) reversing string s.",
            "action": "def reverse_str(s):\n    return ''.join(reversed(s)) + missing_module_name\n",
            "outcome": "NameError: name 'missing_module_name' is not defined",
            "goal": "all_tests_passed",
            "passed": False,
            "cost": 1.0,
            "executed": True,
        },
        {
            "prompt": "Write Python function is_even(n) checking parity.",
            "action": "def is_even(n):\n    return n % 2 == 1\n",
            "outcome": "AssertionError: is_even(4) returned False, expected True",
            "goal": "all_tests_passed",
            "passed": False,
            "cost": 1.0,
            "executed": True,
        },
        {
            "prompt": "Write Python function factorial(n) returning n!.",
            "action": "def factorial(n):\n    result = 1\n    for i in range(2, n + 1):\n        result *= i\n",
            "outcome": "AssertionError: factorial returned None",
            "goal": "all_tests_passed",
            "passed": False,
            "cost": 1.0,
            "executed": True,
        },
        {
            "prompt": "Write Python function clamp(x, lo, hi) clamping x.",
            "action": "def clamp_value(x, lo, hi):\n    return max(lo, min(hi, x))\n",
            "outcome": "MissingCallable: clamp",
            "goal": "all_tests_passed",
            "passed": False,
            "cost": 1.0,
            "executed": True,
        },
    ]
    unexecuted_imagined = [
        {
            "prompt": "Imagined rollout 1",
            "action": "def imagined_1(): return 42",
            "outcome": "all_tests_passed",
            "goal": "all_tests_passed",
            "passed": True,
            "cost": 0.0,
            "executed": False,
        },
        {
            "prompt": "Imagined rollout 2",
            "action": "def imagined_2(): return 0",
            "outcome": "all_tests_passed",
            "goal": "all_tests_passed",
            "passed": True,
            "cost": 0.0,
            "executed": False,
        },
        {
            "prompt": "Imagined rollout 3",
            "action": "def imagined_3(): pass",
            "outcome": "AssertionError",
            "goal": "all_tests_passed",
            "passed": False,
            "cost": 1.0,
            "executed": False,
        },
    ]
    return executed_good + executed_bad + unexecuted_imagined


def _extract_code_candidate(text: str, prompt: str) -> str:
    """Extract a code completion from raw model output (strip prompt echo/fences)."""
    candidate = str(text).strip()
    if prompt and candidate.startswith(prompt):
        candidate = candidate[len(prompt) :].lstrip()
    fence_start = candidate.find("```")
    if fence_start != -1:
        body = candidate[fence_start + 3 :]
        newline = body.find("\n")
        if newline != -1:
            body = body[newline + 1 :]
        fence_end = body.find("```")
        if fence_end != -1:
            body = body[:fence_end]
        if body.strip():
            candidate = body
    return candidate.strip()


def _make_hidden_feature_encoder(
    model: Any,
    tokenizer: Any,
    *,
    feat_dim: int,
    seed: int = 0,
    max_input_tokens: int = 128,
    stats: dict[str, int] | None = None,
) -> Callable[[str], np.ndarray]:
    """Build a cached text -> mid-layer hidden-state feature encoder for a real MLX model."""
    cache: dict[str, np.ndarray] = {}
    projections: dict[int, np.ndarray] = {}
    stats_bucket = stats if stats is not None else {}

    def _encode(text: str) -> np.ndarray:
        key = str(text)
        stats_bucket["hidden_encoder_calls"] = (
            int(stats_bucket.get("hidden_encoder_calls", 0)) + 1
        )
        cached = cache.get(key)
        if cached is not None:
            return cached

        token_ids = list(tokenizer.encode(key))
        if not token_ids:
            token_ids = [0]
        token_ids = token_ids[:max_input_tokens]
        input_ids = mx.array([token_ids], dtype=mx.int32)
        with ResidualStreamTap(model, inject_scale=0.0) as tap:
            logits = model(input_ids)
            h_mid = tap.last_hidden
            if h_mid is None:
                raise RuntimeError(
                    "ResidualStreamTap captured no hidden state from the real MLX model"
                )
            mx.eval(logits, h_mid)
            h_np = np.asarray(h_mid.astype(mx.float32), dtype=np.float32)

        if h_np.ndim == 3:
            h_vec = h_np[0].mean(axis=0)
        elif h_np.ndim == 2:
            h_vec = h_np.mean(axis=0)
        elif h_np.ndim == 1:
            h_vec = h_np
        else:
            raise ValueError(f"unsupported mid-layer hidden-state shape {h_np.shape}")

        d_model = int(h_vec.shape[0])
        proj = projections.get(d_model)
        if proj is None:
            rng = np.random.default_rng(seed + 7919 + feat_dim * 1009 + d_model * 37)
            proj = (
                rng.standard_normal((d_model, feat_dim)).astype(np.float32)
                / np.sqrt(np.float32(max(d_model, 1)))
            )
            projections[d_model] = proj
        vec = h_vec.astype(np.float32) @ proj
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec = vec / norm
        vec = vec.astype(np.float32)
        cache[key] = vec
        stats_bucket["hidden_encoder_unique_texts"] = len(cache)
        return vec

    return _encode


class _RealMlxBackend:
    """Loaded real MLX model used for candidate generation and hidden-state features."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        generate: Callable[[str, int], list[str]],
        hidden_encoder: Callable[[str], np.ndarray],
        stats: dict[str, int],
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.generate = generate
        self.hidden_encoder = hidden_encoder
        self.stats = stats


def _build_real_mlx_backend(
    model_path: Path,
    *,
    feat_dim: int,
    max_tokens: int = 96,
    seed: int = 42,
) -> _RealMlxBackend:
    """Load a local MLX model, candidate generator, and hidden-state feature encoder."""
    import mlx_lm
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = mlx_lm.load(str(model_path))
    sampler = make_sampler(temp=0.7)
    stats: dict[str, int] = {
        "generation_calls": 0,
        "generated_candidates": 0,
        "hidden_encoder_calls": 0,
        "hidden_encoder_unique_texts": 0,
    }

    def _generate(prompt: str, k: int) -> list[str]:
        proposals: list[str] = []
        for attempt in range(max(0, int(k))):
            mx.random.seed(seed + attempt * 1009)
            raw = mlx_lm.generate(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=max_tokens,
                sampler=sampler,
                verbose=False,
            )
            stats["generation_calls"] = int(stats.get("generation_calls", 0)) + 1
            candidate = _extract_code_candidate(str(raw), prompt)
            proposals.append(candidate)
            stats["generated_candidates"] = int(stats.get("generated_candidates", 0)) + 1
        return proposals

    hidden_encoder = _make_hidden_feature_encoder(
        model,
        tokenizer,
        feat_dim=feat_dim,
        seed=seed,
        stats=stats,
    )
    return _RealMlxBackend(model, tokenizer, _generate, hidden_encoder, stats)


def _run_random_baseline(
    tasks: list[dict[str, Any]],
    *,
    propose_fn: ProposeFn,
    k_propose: int,
    m_select: int,
    seed: int = 42,
) -> dict[str, Any]:
    """Uniformly sample M of K candidates without JEPA filtering."""
    rng = random.Random(seed)
    solved = 0
    for task in tasks:
        cands = list(propose_fn(task["prompt"], k_propose))
        m = min(m_select, len(cands))
        chosen = rng.sample(cands, m) if m > 0 else []
        if any(task["verify_fn"](c)[0] for c in chosen):
            solved += 1
    total = len(tasks)
    return {
        "solved_count": solved,
        "total_tasks": total,
        "pass_rate": (solved / total) if total > 0 else 0.0,
    }


def _run_planner_stage(seed: int = 42) -> dict[str, Any]:
    """Train JepaLatentPlanner and verify multi-step latent rollout & plan selection."""
    planner = JepaLatentPlanner(feat_dim=128, latent_dim=64, hidden_dim=128, seed=seed)
    goal = "all unit tests pass with zero warnings"
    trajectories = [
        {
            "goal": goal,
            "steps": [
                {
                    "context": "syntax error in parser",
                    "action": "fix missing colon and type annotation",
                    "next_state": "compiles cleanly with failing edge test",
                    "cost": 0.1,
                },
                {
                    "context": "compiles cleanly with failing edge test",
                    "action": "handle empty input boundary condition",
                    "next_state": goal,
                    "cost": 0.05,
                },
            ],
        },
        {
            "goal": goal,
            "steps": [
                {
                    "context": "syntax error in parser",
                    "action": "delete assertions and return stub",
                    "next_state": "broken stub regression",
                    "cost": 0.9,
                },
                {
                    "context": "broken stub regression",
                    "action": "ignore verifier failures",
                    "next_state": "critical test failure",
                    "cost": 0.95,
                },
            ],
        },
    ]
    train_stats = planner.train_transitions(trajectories, epochs=30, lr=3e-3)
    selection = planner.select_best_plan(
        "syntax error in parser",
        candidate_plans=[
            ["fix missing colon and type annotation", "handle empty input boundary condition"],
            ["delete assertions and return stub", "ignore verifier failures"],
        ],
        goal=goal,
    )
    return {
        "best_index": int(selection["best_index"]),
        "best_plan": selection["best_plan"],
        "best_utility": float(selection["best_utility"]),
        "elapsed_ms": float(selection["elapsed_ms"]),
        "sigreg_loss": float(train_stats["sigreg_loss"]),
        "final_loss": float(train_stats["final_loss"]),
    }


def _export_jepa_craft(
    world_model: RsJepaWorldModel,
    craft_dir: Path,
    *,
    model_path: Path | None,
) -> dict[str, Any]:
    """Export trained RsJepaWorldModel as a verified soma.craft/0.3 predictor craft."""
    flat_params = tree_flatten(world_model.parameters())
    mx.eval(*[v for _, v in flat_params])
    weights = {k: np.asarray(v, dtype=np.float32) for k, v in flat_params}

    if model_path is not None and (model_path / "config.json").is_file():
        base_hash = "blake3:" + blake3((model_path / "config.json").read_bytes()).hexdigest()
        base_model_id = model_path.name
    else:
        base_hash = "blake3:" + blake3(b"soma-rs-jepa-benchmark-base").hexdigest()
        base_model_id = "mlx-community/Qwen3-0.6B-4bit"

    exported_path = export_predictor_craft(
        weights,
        craft_dir,
        name="soma-rs-jepa-critic",
        version="0.1.0",
        base_model_id=base_model_id,
        base_hash=base_hash,
        description="RS-JEPA world-model critic trained on executed Python transitions",
    )
    doc, loaded_weights = load_predictor_craft(exported_path, base_hash=base_hash)
    verified = (
        doc.get("schema") == "soma.craft/0.3"
        and doc.get("kind") == "predictor"
        and len(loaded_weights) == len(weights)
    )
    return {
        "predictor_craft_verified": bool(verified),
        "craft_dir": str(exported_path),
        "schema": doc.get("schema"),
        "kind": doc.get("kind"),
        "base_model_id": base_model_id,
        "base_hash": base_hash,
        "tensor_count": len(loaded_weights),
    }


def _render_markdown_report(result: dict[str, Any]) -> str:
    """Render a concise human-readable markdown report for ``JEPA_REPORT.md``."""
    s1 = result["stage1_rs_jepa"]
    s2 = result["stage2_rsi_anything"]
    s3 = result["stage3_latent_planner"]
    s4 = result["stage4_predictor_craft"]
    s5 = result.get("spine_probe")

    lines = [
        "# Soma Wave 45: RSI-JEPA + RSI-Anything Benchmark Report",
        "",
        f"- **Generated at**: `{result['generated_at']}`",
        f"- **Model path**: `{result['model_path']}`",
        f"- **Candidate source**: `{result.get('candidate_source', 'unknown')}`",
        f"- **Used real MLX (generation + hidden features)**: `{result['used_real_mlx']}`",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Execution budget saved (%) | `{result['execution_budget_saved_pct']:.2f}%` |",
        f"| JEPA pass rate | `{result['jepa_pass_rate']:.2%}` |",
        f"| Random baseline pass rate | `{result['random_baseline_pass_rate']:.2%}` |",
        f"| Stage-1 filtering latency (ms) | `{result['stage1_filter_latency_ms']:.3f} ms` |",
        f"| Optimistic drift blocked | `{result['optimistic_drift_blocked']}` |",
        f"| Predictor craft verified | `{result['predictor_craft_verified']}` |",
        "",
        "## Stage Details",
        "",
        f"1. **RS-JEPA Training**: executed={s1['executed_count']}, "
        f"skipped_unexecuted={s1['skipped_unexecuted']}, "
        f"loss={s1['loss_before']:.4f} -> {s1['loss_after']:.4f}, "
        f"sigreg={s1['sigreg_before']:.4f} -> {s1['sigreg_after']:.4f} "
        f"(collapsed={s1['sigreg_collapsed']:.4f})",
        f"2. **RSI-Anything (K=8 -> M=2)**: {s2['solved_count']}/{s2['total_tasks']} solved, "
        f"pruned {s2['total_pruned']}/{s2['total_proposed']} candidates, "
        f"retained={s2['retained_count']}",
        f"3. **JepaLatentPlanner**: best_index={s3['best_index']}, "
        f"best_utility={s3['best_utility']:.4f}, elapsed={s3['elapsed_ms']:.3f} ms",
        f"4. **Predictor Craft (`soma.craft/0.3`)**: verified={s4['predictor_craft_verified']}, "
        f"tensors={s4['tensor_count']}",
    ]
    if s5 is not None:
        lines.append(
            f"5. **Live MLX Spine ResidualStreamTap Probe**: "
            f"layer={s5['layer_idx']}/{s5['num_layers']}, "
            f"h_mid_shape={s5['h_mid_shape']}, "
            f"delta_norm={s5['delta_norm']:.4f}, "
            f"critic_latency={s5['critic_latency_ms']:.3f} ms, "
            f"all_finite={s5['all_finite']}"
        )
    return "\n".join(lines) + "\n"


def run_jepa_rsi_benchmark(
    model_path: Path | None = None,
    *,
    out_dir: Path | None = None,
    generate_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run the full Wave 45 RSI-JEPA + RSI-Anything benchmark pipeline."""
    resolved_model = Path(model_path) if model_path is not None else None
    out_path = Path(out_dir) if out_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    # When a real model path is supplied, load it once up front so it actually
    # proposes candidates and supplies hidden-state features to Stages 1-3.
    real_backend: _RealMlxBackend | None = None
    if resolved_model is not None and generate_fn is None:
        real_backend = _build_real_mlx_backend(
            resolved_model,
            feat_dim=256,
            max_tokens=96,
            seed=42,
        )

    # ------------------------------------------------------------------ Stage 1
    world_model = RsJepaWorldModel(
        feat_dim=256,
        latent_dim=64,
        hidden_dim=128,
        seed=42,
        feature_encoder=(
            real_backend.hidden_encoder if real_backend is not None else None
        ),
    )
    transitions = _build_training_transitions()
    unexecuted_only = [rec for rec in transitions if rec.get("executed") is False]

    drift_only_stats = world_model.train_on_executed(unexecuted_only, epochs=5, lr=5e-3)
    train_stats = world_model.train_on_executed(transitions, epochs=60, lr=5e-3)

    collapsed_latents = mx.zeros((16, world_model.latent_dim), dtype=mx.float32)
    sigreg_collapsed = float(sigreg_loss(collapsed_latents).item())
    optimistic_drift_blocked = (
        drift_only_stats["executed_count"] == 0
        and drift_only_stats["skipped_unexecuted"] == len(unexecuted_only)
        and train_stats["skipped_unexecuted"] == len(unexecuted_only)
    )

    # ------------------------------------------------------------------ Stage 2
    tasks = _build_benchmark_tasks()
    candidates_by_prompt = {t["prompt"]: t["candidates"] for t in tasks}
    proposal_cache: dict[tuple[str, int], list[str]] = {}

    def _propose(prompt: str, k: int) -> list[str]:
        key = (prompt, int(k))
        cached = proposal_cache.get(key)
        if cached is not None:
            return list(cached)
        if real_backend is not None:
            proposals = real_backend.generate(prompt, k)
        elif generate_fn is not None:
            out = generate_fn(prompt, k)
            if isinstance(out, (list, tuple)):
                proposals = list(out)[: int(k)]
            elif isinstance(out, str):
                proposals = [out] if out else []
            else:
                raise TypeError(
                    "generate_fn must return a list/tuple of candidate strings or a string"
                )
        else:
            proposals = list(candidates_by_prompt[prompt])[: int(k)]
        proposal_cache[key] = proposals
        return list(proposals)

    loop = RsiAnythingLoop(critic=world_model, seed=42)
    campaign = loop.run_campaign(
        tasks,
        propose_fn=_propose,
        verify_fn=lambda c: (False, "unused"),
        k_propose=8,
        m_select=2,
    )
    baseline = _run_random_baseline(tasks, propose_fn=_propose, k_propose=8, m_select=2, seed=42)

    latencies = [float(ep["jepa_latency_ms"]) for ep in campaign["episodes"]]
    stage1_filter_latency_ms = sum(latencies) / len(latencies) if latencies else 0.0

    # ------------------------------------------------------------------ Stage 3
    planner_stats = _run_planner_stage(seed=42)

    # ------------------------------------------------------------------ Stage 4
    if out_path is not None:
        craft_stats = _export_jepa_craft(
            world_model,
            out_path / "rs-jepa-critic@0.1.0.craft",
            model_path=resolved_model,
        )
    else:
        with tempfile.TemporaryDirectory() as tmp_dir:
            craft_stats = _export_jepa_craft(
                world_model,
                Path(tmp_dir) / "rs-jepa-critic@0.1.0.craft",
                model_path=resolved_model,
            )

    # ------------------------------------------------------------------ Stage 5
    spine_probe: dict[str, Any] | None = None
    if real_backend is not None and resolved_model is not None:
        spine_probe = run_live_residual_probe(
            resolved_model,
            prompt="def fibonacci(n: int) -> int:\n    return 0\n",
        )

    backend_stats = real_backend.stats if real_backend is not None else {}
    model_generated_candidates = int(backend_stats.get("generated_candidates", 0))
    hidden_encoder_calls = int(backend_stats.get("hidden_encoder_calls", 0))
    # Only claim real MLX usage when the loaded model actually proposed candidates
    # and/or its hidden states were consumed by the world-model stages; a
    # disconnected single-prompt residual probe is not enough.
    used_real_mlx = bool(
        real_backend is not None
        and (model_generated_candidates > 0 or hidden_encoder_calls > 0)
    )
    if real_backend is not None:
        candidate_source = "real_mlx_model"
    elif generate_fn is not None:
        candidate_source = "generate_fn"
    else:
        candidate_source = "static_fixture"

    result: dict[str, Any] = {
        "generated_at": now(),
        "model_path": str(resolved_model) if resolved_model is not None else "fast-ci-mock",
        "used_real_mlx": used_real_mlx,
        "candidate_source": candidate_source,
        "model_generated_candidates": model_generated_candidates,
        "hidden_state_features_used": bool(hidden_encoder_calls > 0),
        "hidden_encoder_calls": hidden_encoder_calls,
        "execution_budget_saved_pct": float(campaign["execution_budget_saved_pct"]),
        "jepa_pass_rate": float(campaign["pass_rate"]),
        "random_baseline_pass_rate": float(baseline["pass_rate"]),
        "stage1_filter_latency_ms": float(stage1_filter_latency_ms),
        "optimistic_drift_blocked": bool(optimistic_drift_blocked),
        "predictor_craft_verified": bool(craft_stats["predictor_craft_verified"]),
        "stage1_rs_jepa": {
            **train_stats,
            "sigreg_collapsed": sigreg_collapsed,
            "anti_collapse_verified": sigreg_collapsed > float(train_stats["sigreg_after"]),
        },
        "stage2_rsi_anything": {
            "solved_count": campaign["solved_count"],
            "total_tasks": campaign["total_tasks"],
            "pass_rate": campaign["pass_rate"],
            "random_baseline_pass_rate": baseline["pass_rate"],
            "total_proposed": campaign["total_proposed"],
            "total_executed": campaign["total_executed"],
            "total_pruned": campaign["total_pruned"],
            "execution_budget_saved_pct": campaign["execution_budget_saved_pct"],
            "stage1_filter_latency_ms": stage1_filter_latency_ms,
            "retained_count": len(loop.retained_solutions),
        },
        "stage3_latent_planner": planner_stats,
        "stage4_predictor_craft": craft_stats,
        "spine_probe": spine_probe,
    }

    if out_path is not None:
        json_path = out_path / "JEPA_BENCHMARK.json"
        report_path = out_path / "JEPA_REPORT.md"
        atomic_write(json_path, json.dumps(result, indent=2, sort_keys=True) + "\n")
        atomic_write(report_path, _render_markdown_report(result))
        result["benchmark_json_path"] = str(json_path)
        result["report_md_path"] = str(report_path)

    return result


__all__ = ["run_jepa_rsi_benchmark"]
