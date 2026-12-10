# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 1D: Real-Weights Autonomous RSI Campaign Unifier.

Unifies the Soma RSI stack end-to-end against either a real local MLX model
(loaded via ``mlx_lm.load``) or an injectable ``generate_fn`` for deterministic
testing:

- Wave 33 (:class:`~soma.curriculum.ZpdCurriculumGenerator`): deterministic
  dev + opaque locked task batches across ``struct-layout`` and
  ``mmio-invariants``.
- Wave 24 (:class:`~soma.selfplay_forge.SelfPlayForge`): multi-turn
  compiler/verifier repair loop emitting verified ``source="self"`` traces.
- Wave 17 (:class:`~soma.dream_rsi.DreamRsiScreener`): offline critic-backed
  pre-screening over the bundle's trajectory bank.
- Wave 31 (:class:`~soma.campaign.CampaignRunner`): SIM Dual-Split
  Anti-Overfitting Gate + :class:`~soma.epigenetics.EpigeneticScaffold` +
  :class:`~soma.rsi_index.JudgeHarnessOptimizer` + 4-pillar
  :class:`~soma.rsi_index.SomaRsiIndex` + ApexLM ``REPORT.md``.
- Wave 32 (:class:`~soma.pareto_archive.ParetoArchive`): 4D Quality-Diversity
  Pareto frontier archive (``accuracy``, ``latency_ms``, ``ram_bytes``,
  ``compression_ratio``).
- Wave 35 (:class:`~soma.redteam.SomaSafetyAuditor`): bundle integrity and
  workspace isolation audit before finalizing.
- Wave 0 (:func:`soma_contract.v1_types.validate_v1`): schema and semantic
  validation of emitted ``rsi_ledger``, ``epigenetics``, and ``lineage`` v1.0
  records.
"""
from __future__ import annotations

import inspect
import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import soma_contract as sc
from soma_contract.v1_types import compute_lineage_merkle_root, validate_v1

from .bundle import Bundle
from .campaign import CampaignBudget, CampaignRunner
from .critic import WorldModelCritic
from .curriculum import CurriculumTask, ZpdCurriculumGenerator
from .dream_rsi import DreamRsiScreener, DreamTrajectoryBank, TransformFn
from .epigenetics import clamp_genes
from .pareto_archive import ArchiveEntry, ParetoArchive
from .plasticity import PlasticityStore
from .redteam import SomaSafetyAuditor
from .selfplay_forge import SelfPlayForge
from .sim_rsi import SimExperimentRecord, SimProposal
from .util import atomic_write, now

CAMPAIGN_DOMAINS: tuple[str, ...] = ("struct-layout", "mmio-invariants")

_JSON_BLOCK_RE = re.compile(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", re.DOTALL)

_POLICY_PROPOSALS: tuple[dict[str, Any], ...] = (
    {
        "failure_mode_targeted": "struct_layout_alignment",
        "hypothesis": "Prefix prompts with explicit ABI alignment & JSON output schema constraints",
        "diff_summary": "Add strict ABI layout JSON grounding directive to harness_policy.json",
        "predicted_dev_delta": 0.15,
        "policy": {
            "version": 1,
            "mode": "abi_json_grounded",
            "prompt_prefix": (
                "Compute exact Rust #[repr] alignment/padding and MMIO/PKRU invariants. "
                "Respond with a compact JSON object containing the exact ground-truth fields."
            ),
            "verify_strict": True,
        },
    },
    {
        "failure_mode_targeted": "mmio_invariant_ordering",
        "hypothesis": "Enforce step-by-step volatile/PKRU/DMA fence verification before emitting JSON",
        "diff_summary": "Add MMIO fence-order invariant checklist to harness_policy.json",
        "predicted_dev_delta": 0.10,
        "policy": {
            "version": 2,
            "mode": "mmio_fence_grounded",
            "prompt_prefix": (
                "Check every MMIO operation in order for alignment, volatile access, PKRU bits, "
                "and DMA fence ordering, and compute exact #[repr] offsets. Return compact JSON."
            ),
            "verify_strict": True,
        },
    },
    {
        "failure_mode_targeted": "json_format_grounding",
        "hypothesis": "Tighten output formatting to pure machine-parseable JSON without prose",
        "diff_summary": "Enable concise JSON-only response formatting in harness_policy.json",
        "predicted_dev_delta": 0.08,
        "policy": {
            "version": 3,
            "mode": "concise_json_only",
            "prompt_prefix": (
                "Output ONLY valid JSON matching the requested ABI layout or MMIO audit keys."
            ),
            "verify_strict": True,
        },
    },
)


def _invoke_generate(
    fn: Callable[..., Any], prompt: str, turn: int = 1
) -> str:
    """Invoke ``fn`` flexibly whether it accepts 1 (prompt) or 2 (prompt, turn) args."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return str(fn(prompt))

    pos = [
        p
        for p in sig.parameters.values()
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    has_varargs = any(
        p.kind == inspect.Parameter.VAR_POSITIONAL
        for p in sig.parameters.values()
    )
    if has_varargs or len(pos) >= 2:
        return str(fn(prompt, turn))
    if len(pos) == 1:
        return str(fn(prompt))
    return str(fn())


def _extract_json_dict(text: str) -> dict[str, Any] | None:
    """Extract the first valid JSON object from a model response, if present."""
    stripped = (text or "").strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    for match in _JSON_BLOCK_RE.finditer(stripped):
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def _verify_curriculum_response(
    task: CurriculumTask, response: str
) -> tuple[bool, str]:
    """Deterministically verify a model response against a ZPD curriculum task."""
    parsed = _extract_json_dict(response)
    if parsed is None:
        return (
            False,
            f"format_error: expected JSON object for {task.domain} task {task.task_id}",
        )

    if ZpdCurriculumGenerator.verify_task(task, parsed):
        return True, f"exact_match:{task.domain}:{task.task_id}"

    gt = task.ground_truth
    if task.domain == "struct-layout":
        required_keys = ("size", "align", "tail", "pads", "offsets")
    elif task.domain == "mmio-invariants":
        required_keys = ("safe", "violation_count", "first_violation_step", "final_pkru")
    else:
        required_keys = tuple(gt.keys())

    mismatches: list[str] = []
    for key in required_keys:
        if key not in parsed:
            mismatches.append(f"missing {key} (expected {gt[key]!r})")
        elif parsed[key] != gt[key]:
            mismatches.append(
                f"{key}={parsed[key]!r} != expected {gt[key]!r}"
            )

    if not mismatches:
        return True, f"verified:{task.domain}:{task.task_id}"
    return False, f"invariant_violation ({task.domain}): " + "; ".join(mismatches[:4])


def _estimate_model_ram_bytes(model_path: Path) -> int:
    """Estimate model weight footprint in bytes from local safetensors/weights files."""
    if model_path.is_dir():
        weight_bytes = sum(
            p.stat().st_size
            for p in model_path.rglob("*")
            if p.is_file() and p.suffix in {".safetensors", ".gguf", ".npz", ".bin"}
        )
        if weight_bytes > 0:
            return int(weight_bytes)
    elif model_path.is_file():
        return int(model_path.stat().st_size)
    return 350_000_000


def _compute_spine_hash(model_path: Path) -> str:
    """Compute a fast, deterministic BLAKE3 spine identifier hash for the model."""
    cfg = model_path / "config.json"
    if cfg.is_file():
        payload = f"{model_path.name}:".encode("utf-8") + cfg.read_bytes()
        return sc.hash_bytes(payload)
    return sc.hash_bytes(f"soma-spine:{model_path}".encode("utf-8"))


def _build_mlx_generate_fn(
    model_path: Path, max_tokens: int
) -> Callable[[str, int], str]:
    """Load a local MLX model via ``mlx_lm.load`` and return a greedy generator."""
    import mlx_lm
    from mlx_lm.sample_utils import make_sampler

    loaded = mlx_lm.load(str(model_path))
    model, tokenizer = loaded[0], loaded[1]
    sampler = make_sampler(temp=0.0)
    tok_budget = max(1, int(max_tokens))

    def _gen(prompt: str, turn: int = 1) -> str:
        _ = turn
        return str(
            mlx_lm.generate(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=tok_budget,
                sampler=sampler,
            )
        )

    return _gen


def _record_to_v1_rsi_ledger(rec: SimExperimentRecord) -> dict[str, Any]:
    """Convert a Wave 16 SimExperimentRecord to a v1.0 ``soma.rsi_ledger/1.0`` doc."""
    return {
        "schema": "soma.rsi_ledger/1.0",
        "iteration": int(rec.iteration),
        "status": str(rec.status),
        "failure_mode_targeted": str(rec.failure_mode_targeted),
        "hypothesis": str(rec.hypothesis),
        "diff_summary": str(rec.diff_summary),
        "predicted_dev_delta": float(rec.predicted_dev_delta),
        "actual_dev_score": float(rec.actual_dev_score),
        "actual_dev_delta": float(rec.actual_dev_delta),
        "actual_locked_score": float(rec.actual_locked_score),
        "calibration_error": max(0.0, float(rec.calibration_error)),
        "accepted": bool(rec.accepted),
        "notes": str(rec.notes),
        "ts": str(rec.ts),
    }


def _scaffold_to_v1_epigenetics(scaffold_doc: dict[str, Any]) -> dict[str, Any]:
    """Convert a Wave 7 EpigeneticScaffold dict to a v1.0 ``soma.epigenetics/1.0`` doc."""
    genes = clamp_genes(dict(scaffold_doc.get("genes") or {}))
    return {
        "schema": "soma.epigenetics/1.0",
        "genes": genes,
        "fitness_gain_per_min": float(scaffold_doc.get("best_gain_per_minute", 0.0)),
        "epoch": max(0, int(scaffold_doc.get("epoch", 0))),
        "generation": max(0, int(scaffold_doc.get("generation", 0))),
        "updated_at": str(scaffold_doc.get("updated_at") or now()),
    }


def _bundle_to_v1_lineage(bundle: Bundle) -> dict[str, Any]:
    """Build a v1.0 ``soma.lineage/1.0`` document with deterministic Merkle root."""
    manifest = bundle.manifest()
    active_epoch_doc = bundle.active()
    epochs_entries: list[dict[str, Any]] = []
    crafts_seen: dict[str, dict[str, Any]] = {}

    for ep_num in bundle.epochs():
        ep_doc = bundle.epoch(ep_num)
        ep_hash = sc.content_hash(ep_doc)
        parent = ep_doc.get("parent")
        parent_hash = ep_doc.get("parent_hash")
        epochs_entries.append(
            {
                "epoch": int(ep_num),
                "hash": ep_hash,
                "parent": int(parent) if parent is not None else None,
                "parent_hash": str(parent_hash) if parent_hash is not None else None,
            }
        )
        for cref in ep_doc.get("crafts", []):
            ch = str(cref["hash"])
            if ch not in crafts_seen:
                crafts_seen[ch] = {
                    "name": str(cref["name"]),
                    "version": str(cref.get("version", "0.1.0")),
                    "hash": ch,
                    "parents": [],
                }

    doc: dict[str, Any] = {
        "schema": "soma.lineage/1.0",
        "bundle": str(manifest["bundle"]),
        "spine_hash": str(active_epoch_doc["spine"]["hash"]),
        "active_epoch": int(manifest["active_epoch"]),
        "epochs": epochs_entries,
        "crafts": list(crafts_seen.values()),
        "merkle_root": "",
        "created_at": now(),
    }
    doc["merkle_root"] = compute_lineage_merkle_root(doc)
    return doc


def run_real_campaign(
    model_path: Path | str,
    out_dir: Path | str,
    *,
    max_iterations: int = 3,
    max_tokens: int = 48,
    generate_fn: Callable[..., str] | None = None,
) -> dict[str, Any]:
    """Run a unified, real-weights-capable autonomous Soma RSI campaign.

    Orchestrates ZPD curriculum generation (Wave 33), multi-turn self-play
    repair (Wave 24), Dream-RSI pre-screening (Wave 17), dual-split campaign
    execution with epigenetics, judge calibration, 4-pillar RSI index, and
    ApexLM report synthesis (Wave 31), 4D Pareto archiving (Wave 32), safety
    auditing (Wave 35), and Soma Contract v1.0 schema validation (Wave 0).
    """
    t_campaign_start = time.perf_counter()
    model_p = Path(model_path)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    # 1. Initialize or open <out_dir>/living.soma bundle and isolated workspace
    bundle_dir = out_p / "living.soma"
    spine_hash = _compute_spine_hash(model_p)
    base_spec = {
        "model_id": model_p.name or "soma-local-spine",
        "hash": spine_hash,
    }
    if (bundle_dir / "manifest.toml").is_file():
        bundle = Bundle(bundle_dir)
    else:
        bundle = Bundle.init(
            bundle_dir,
            name="living",
            base=base_spec,
            reason="genesis: real-weights autonomous RSI campaign",
        )

    workspace = out_p / "campaign_workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    policy_path = workspace / "harness_policy.json"
    if not policy_path.is_file():
        atomic_write(
            policy_path,
            json.dumps(
                {
                    "version": 0,
                    "mode": "baseline",
                    "prompt_prefix": "",
                    "verify_strict": False,
                },
                indent=2,
                sort_keys=True,
            ),
        )

    # 2. Configure generator (real MLX model via mlx_lm.load or injected generate_fn)
    used_real_mlx = generate_fn is None
    raw_generate: Callable[..., str] = (
        _build_mlx_generate_fn(model_p, max_tokens=max_tokens)
        if used_real_mlx
        else generate_fn
    )
    latencies_ms: list[float] = []

    def timed_generate(prompt: str, turn: int = 1) -> str:
        t0 = time.perf_counter()
        out = _invoke_generate(raw_generate, prompt, turn)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        return out

    # 3. Wave 33: ZPD Curriculum Generator (deterministic dev + opaque locked splits)
    zpd = ZpdCurriculumGenerator(initial_difficulty=2)
    dev_tasks: list[CurriculumTask] = []
    locked_tasks: list[CurriculumTask] = []
    for domain in CAMPAIGN_DOMAINS:
        dev_tasks.extend(zpd.next_batch(domain, n=1, seed=101))
        locked_tasks.extend(zpd.next_batch(domain, n=1, seed=909))

    # 4. Wave 24: SelfPlayForge multi-turn repair loop on dev curriculum tasks
    critic = WorldModelCritic(seed=7)
    plasticity = PlasticityStore(bundle.root)
    forge = SelfPlayForge(
        system_prompt="You are Soma, an autonomous systems engineering agent."
    )

    forge_input_tasks: list[dict[str, Any]] = []
    for task in dev_tasks:
        def _make_verifier(t: CurriculumTask) -> Callable[[str], tuple[bool, str]]:
            return lambda code: _verify_curriculum_response(t, code)

        forge_input_tasks.append(
            {
                "task_id": task.task_id,
                "prompt": task.prompt,
                "category": task.domain,
                "verify_fn": _make_verifier(task),
            }
        )

    forge_res = forge.forge_dataset(
        forge_input_tasks,
        generate_fn=timed_generate,
        verify_fn=lambda _code: (False, "unbound verifier"),
        critic=critic,
        plasticity=plasticity,
        max_turns=2,
    )

    # Record SelfPlayForge outcomes into Wave 17 DreamTrajectoryBank & ZPD tracker
    trajectory_bank = DreamTrajectoryBank.for_bundle(bundle.root)
    zpd_outcomes: dict[str, list[bool]] = {d: [] for d in CAMPAIGN_DOMAINS}

    for tr in forge_res["self_traces"]:
        domain = str(tr.get("category", "struct-layout"))
        if domain in zpd_outcomes:
            zpd_outcomes[domain].append(True)
        trajectory_bank.add(
            task_id=str(tr["task_id"]),
            prompt=str(tr["prompt"]),
            response=str(tr["winning_code"]),
            passed=True,
            failure_mode="",
            domain=domain,
        )
        for fail in tr.get("failed_attempts", []):
            trajectory_bank.add(
                task_id=f"{tr['task_id']}-fail-t{fail.get('turn', 1)}",
                prompt=str(tr["prompt"]),
                response=str(fail.get("code", "")),
                passed=False,
                failure_mode="repair_needed",
                domain=domain,
            )

    for rej in forge_res["rejected_traces"]:
        domain = str(rej.get("category", "struct-layout"))
        if domain in zpd_outcomes:
            zpd_outcomes[domain].append(False)
        last_fail = (rej.get("failed_attempts") or [{}])[-1]
        trajectory_bank.add(
            task_id=str(rej.get("task_id", "rejected")),
            prompt=str(rej.get("prompt", "")),
            response=str(last_fail.get("code", "")),
            passed=False,
            failure_mode="unsolved",
            domain=domain,
        )

    # Ensure trajectory bank & critic have both positive and negative anchors
    # for DreamRsiScreener and JudgeHarnessOptimizer calibration
    if not trajectory_bank.wins():
        anchor_task = dev_tasks[0]
        anchor_win = json.dumps(anchor_task.ground_truth, sort_keys=True)
        critic.observe(anchor_task.prompt, anchor_win, True, failure_mode="clean")
        trajectory_bank.add(
            task_id=f"{anchor_task.task_id}-oracle-win",
            prompt=anchor_task.prompt,
            response=anchor_win,
            passed=True,
            domain=anchor_task.domain,
        )
    if not trajectory_bank.failures():
        anchor_task = dev_tasks[-1]
        anchor_fail = "{}"
        critic.observe(
            anchor_task.prompt, anchor_fail, False, failure_mode="invariant_violation"
        )
        trajectory_bank.add(
            task_id=f"{anchor_task.task_id}-oracle-fail",
            prompt=anchor_task.prompt,
            response=anchor_fail,
            passed=False,
            failure_mode="invariant_violation",
            domain=anchor_task.domain,
        )

    zpd_summary: dict[str, Any] = {}
    for domain in CAMPAIGN_DOMAINS:
        if zpd_outcomes[domain]:
            zpd_summary[domain] = zpd.record_outcomes(
                domain, zpd.current_difficulty(domain), zpd_outcomes[domain]
            )

    # 5. Wave 17: Dream-RSI offline candidate transforms
    def _strict_json_transform(prompt: str, response: str) -> tuple[str, str]:
        prefix = "Return exact JSON ground truth for ABI/MMIO verification.\n"
        new_prompt = prompt if prompt.startswith(prefix) else prefix + prompt
        return new_prompt, response

    def _noop_transform(prompt: str, response: str) -> tuple[str, str]:
        return prompt, response

    dream_candidates: dict[str, TransformFn] = {
        "strict_json_abi_guard": _strict_json_transform,
        "noop_baseline": _noop_transform,
    }
    # Explicit pre-screen invocation (also invoked inside CampaignRunner.run)
    _ = DreamRsiScreener(trajectory_bank, critic).screen_candidates(dream_candidates)

    # 6. Wave 31: CampaignRunner (DualSplitRsiRunner + Epigenetics + Judge + RSI Index + Report)
    judge_dev_samples: list[dict[str, Any]] = []
    judge_locked_samples: list[dict[str, Any]] = []

    def _load_policy_prefix(ws: Path) -> str:
        p = ws / "harness_policy.json"
        if not p.is_file():
            return ""
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return str(data.get("prompt_prefix") or "")
        except (OSError, json.JSONDecodeError):
            return ""

    def _eval_tasks(
        ws: Path,
        tasks: list[CurriculumTask],
        sample_sink: list[dict[str, Any]],
    ) -> tuple[float, list[str]]:
        prefix = _load_policy_prefix(ws)
        passed_count = 0
        notes: list[str] = []
        for task in tasks:
            eff_prompt = f"{prefix}\n\n{task.prompt}" if prefix else task.prompt
            resp = timed_generate(eff_prompt, 1)
            ok, detail = _verify_curriculum_response(task, resp)
            critic.observe(
                task.prompt,
                resp,
                ok,
                failure_mode="clean" if ok else "invariant_violation",
            )
            sample_sink.append(
                {
                    "prompt": task.prompt,
                    "response": resp,
                    "passed": ok,
                }
            )
            if ok:
                passed_count += 1
            notes.append(f"{task.task_id}:{'PASS' if ok else 'FAIL'}({detail})")
        score = passed_count / len(tasks) if tasks else 0.0
        return float(score), notes

    def dev_eval_fn(ws: Path) -> tuple[float, str]:
        score, notes = _eval_tasks(ws, dev_tasks, judge_dev_samples)
        return score, "; ".join(notes)

    def locked_eval_fn(ws: Path) -> float:
        score, _ = _eval_tasks(ws, locked_tasks, judge_locked_samples)
        return score

    def propose_fn(ctx: dict[str, Any]) -> SimProposal:
        it = int(ctx.get("iteration", 1))
        spec = _POLICY_PROPOSALS[(it - 1) % len(_POLICY_PROPOSALS)]
        policy_doc = dict(spec["policy"])
        policy_doc["iteration"] = it
        policy_doc["epigenetic_genes"] = dict(ctx.get("epigenetic_genes") or {})
        return SimProposal(
            failure_mode_targeted=str(spec["failure_mode_targeted"]),
            hypothesis=str(spec["hypothesis"]),
            diff_summary=str(spec["diff_summary"]),
            predicted_dev_delta=float(spec["predicted_dev_delta"]),
            edits={
                "harness_policy.json": json.dumps(
                    policy_doc, indent=2, sort_keys=True
                )
            },
            notes=f"real_campaign_iter={it}",
        )

    # Seed judge dev/locked splits with deterministic oracle + counterexample anchors
    # so JudgeHarnessOptimizer always has non-degenerate binary labels to calibrate.
    for task in dev_tasks:
        judge_dev_samples.append(
            {
                "prompt": task.prompt,
                "response": json.dumps(task.ground_truth, sort_keys=True),
                "passed": True,
            }
        )
        judge_dev_samples.append(
            {"prompt": task.prompt, "response": "{}", "passed": False}
        )
    for task in locked_tasks:
        judge_locked_samples.append(
            {
                "prompt": task.prompt,
                "response": json.dumps(task.ground_truth, sort_keys=True),
                "passed": True,
            }
        )
        judge_locked_samples.append(
            {"prompt": task.prompt, "response": "{}", "passed": False}
        )

    runner = CampaignRunner(
        bundle.root,
        workspace,
        budget=CampaignBudget(
            max_iterations=max(1, int(max_iterations)),
            max_wall_s=120.0,
            require_dream_screen=False,
        ),
        critic=critic,
        title="Soma Real-Weights Autonomous RSI Campaign Report",
        min_locked_delta=0.0,
        seed=7,
    )
    campaign_res = runner.run(
        propose_fn,
        dev_eval_fn=dev_eval_fn,
        locked_eval_fn=locked_eval_fn,
        dream_candidates=dream_candidates,
        judge_dev=judge_dev_samples,
        judge_locked=judge_locked_samples,
    )

    # 7. Wave 32: Record resulting epoch on the 4D Pareto Archive
    mean_latency_ms = (
        sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0
    )
    model_ram_bytes = _estimate_model_ram_bytes(model_p)
    pareto = ParetoArchive.for_bundle(bundle.root)
    sim_summary = campaign_res["sim_summary"]
    rsi_index = campaign_res["rsi_index"]
    epoch_num = int(bundle.active()["epoch"])

    pareto.insert(
        ArchiveEntry(
            entry_id=f"campaign-epoch-{epoch_num}-iter-{sim_summary['iterations_run']}",
            name=f"{model_p.name or 'soma-spine'}-campaign",
            kind="epoch",
            accuracy=float(sim_summary["final_locked"]),
            latency_ms=float(mean_latency_ms),
            ram_bytes=int(model_ram_bytes),
            compression_ratio=4.0 if "4bit" in model_p.name.lower() else 1.0,
            metadata={
                "model_path": str(model_p),
                "used_real_mlx": used_real_mlx,
                "composite_rsi_index": float(rsi_index["composite_index"]),
                "final_dev": float(sim_summary["final_dev"]),
                "final_locked": float(sim_summary["final_locked"]),
                "iterations_run": int(sim_summary["iterations_run"]),
                "accepted_iterations": int(sim_summary["accepted_iterations"]),
            },
        )
    )

    # 8. Wave 35: SomaSafetyAuditor full bundle & workspace isolation audit
    safety_audit = SomaSafetyAuditor().full_audit(bundle, workspace=workspace)

    # 9. Wave 0: Validate emitted rsi_ledger, epigenetics, and lineage against v1.0 schemas
    ledger_records = runner.ledger.read_all()
    validated_ledger_v1: list[dict[str, Any]] = []
    for rec in ledger_records:
        v1_rec = _record_to_v1_rsi_ledger(rec)
        validate_v1(v1_rec, "rsi_ledger")
        validated_ledger_v1.append(v1_rec)

    v1_epigenetics = _scaffold_to_v1_epigenetics(
        runner.epigenetics.load_scaffold()
    )
    validate_v1(v1_epigenetics, "epigenetics")

    v1_lineage = _bundle_to_v1_lineage(bundle)
    validate_v1(v1_lineage, "lineage")

    v1_schema_valid = True

    total_elapsed_s = time.perf_counter() - t_campaign_start

    return {
        "passed": bool(safety_audit["passed"] and v1_schema_valid),
        "rsi_index": rsi_index,
        "safety_audit": safety_audit,
        "pareto_front_size": len(pareto.pareto_front()),
        "report_path": str(campaign_res["report_path"]),
        "v1_schema_valid": v1_schema_valid,
        "bundle_path": str(bundle.root),
        "rsi_index_path": str(runner.rsi_index_path),
        "pareto_archive_path": str(pareto.path),
        "campaign_status": campaign_res["campaign_status"],
        "sim_summary": {
            k: v for k, v in sim_summary.items() if k != "records"
        },
        "dream_summary": campaign_res["dream_summary"],
        "judge_summary": campaign_res["judge_summary"],
        "selfplay_summary": {
            "solved_count": int(forge_res["solved_count"]),
            "first_turn_solved": int(forge_res["first_turn_solved"]),
            "repair_solved": int(forge_res["repair_solved"]),
            "total_tasks": int(forge_res["total_tasks"]),
        },
        "zpd_summary": zpd_summary,
        "v1_validated_counts": {
            "rsi_ledger": len(validated_ledger_v1),
            "epigenetics": 1,
            "lineage": 1,
        },
        "used_real_mlx": used_real_mlx,
        "mean_latency_ms": float(mean_latency_ms),
        "elapsed_s": float(total_elapsed_s),
    }
