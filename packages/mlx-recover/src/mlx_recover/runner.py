"""Stage runner: resolves which model each stage reads, resumes finished work, writes state.json.

Pure Python. Stage implementations (which import MLX) are looked up lazily.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from .recipe import Recipe, _digest

_CONTENT_FINGERPRINT_LIMIT = 8 * 1024 * 1024


def _bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_fingerprint(path: Path, *, content_limit: int | None = None) -> str:
    if not path.exists():
        return ""
    if path.is_file():
        size = path.stat().st_size
        if content_limit is None or size <= content_limit:
            return _bytes_sha256(path.read_bytes())
        stat = path.stat()
        return f"stat:{size}:{stat.st_mtime_ns}"
    if path.is_dir():
        entries: list[str] = []
        total = 0
        files = sorted(p for p in path.rglob("*") if p.is_file() and not p.is_symlink())
        for f in files:
            total += f.stat().st_size
        use_content = content_limit is None or total <= content_limit
        for f in files:
            rel = f.relative_to(path).as_posix()
            stat = f.stat()
            if use_content:
                entries.append(f"{rel}:{stat.st_size}:{_bytes_sha256(f.read_bytes())}")
            else:
                entries.append(f"{rel}:{stat.st_size}:{stat.st_mtime_ns}")
        return _digest(entries)
    return ""


def _path_fingerprint(ref: str | None, *, content_limit: int | None = None) -> str:
    if not ref:
        return ""
    return _file_fingerprint(Path(ref), content_limit=content_limit)


def _data_input_fingerprint(data) -> dict:
    """Content fingerprints for single-file inputs that stage digests must cover.

    Directory sources such as ``calib.repos`` (which may point at ``../..``) are
    deliberately excluded so ``plan()`` never recursively walks arbitrary parent
    directories; ``ensure_calibration()`` hashes the generated calibration JSONL.
    """
    out: dict[str, object] = {}
    if data.heldout:
        fp = _path_fingerprint(data.heldout)
        if fp:
            out["heldout"] = fp
    if data.calib is not None and data.calib.docs:
        fp = _path_fingerprint(data.calib.docs)
        if fp:
            out["calib_docs"] = fp
    return out

MODEL_STAGES = {"quantize_mixed", "reap_prune", "recover_dwq"}


class GateFailed(RuntimeError):
    pass


@dataclass
class Plan:
    """One resolved stage: what it reads and the digest that decides whether it can be skipped."""

    stage: object
    model: str  # "base" or a stage id
    teacher: Optional[str] = None
    adapter: Optional[str] = None
    baseline: Optional[str] = None
    digest: str = ""

    @property
    def id(self) -> str:
        return self.stage.id


def plan(recipe: Recipe) -> list[Plan]:
    plans: list[Plan] = []
    base_items: list[object] = [recipe.base, recipe.seed, recipe.data.model_dump(mode="json")]
    data_fp = _data_input_fingerprint(recipe.data)
    base_fp = _path_fingerprint(recipe.base, content_limit=_CONTENT_FINGERPRINT_LIMIT)
    if data_fp or base_fp:
        # Only append local file/model fingerprints when present so pure recipe
        # plans stay bit-identical to fnords-rs `runner::plan()`.
        base_items.extend([data_fp, base_fp])
    digests = {"base": _digest(base_items)}
    kinds: dict[str, str] = {}
    model_of: dict[str, str] = {}  # stage id -> model it ran against
    cur_model, cur_teacher, cur_adapter = "base", None, None

    for s in recipe.stages:
        model = s.input or cur_model
        if model != "base" and kinds[model] not in MODEL_STAGES:
            raise ValueError(f"stage {s.id!r}: input {model!r} does not produce a model")
        p = Plan(stage=s, model=model)
        if hasattr(s, "teacher"):
            p.teacher = s.teacher or cur_teacher
            if p.teacher is None and s.stage != "validate_gate":
                raise ValueError(f"stage {s.id!r} needs a teacher_dump stage before it")
            if p.teacher and kinds[p.teacher] != "teacher_dump":
                raise ValueError(f"stage {s.id!r}: teacher {p.teacher!r} is not a teacher_dump")
        if s.stage == "validate_gate":
            if s.adapter == "auto":
                p.adapter = cur_adapter if cur_adapter and model_of[cur_adapter] == model else None
            elif s.adapter != "none":
                if model_of[s.adapter] != model:
                    raise ValueError(
                        f"stage {s.id!r}: adapter {s.adapter!r} was trained on "
                        f"{model_of[s.adapter]!r}, not {model!r}"
                    )
                p.adapter = s.adapter
            p.baseline = s.baseline
        if s.stage == "package":
            p.adapter = cur_adapter if cur_adapter and model_of[cur_adapter] == model else None

        bit_plan = getattr(s, "bit_plan", None)
        if bit_plan and kinds[bit_plan] != "plan_bits":
            raise ValueError(f"stage {s.id!r}: bit_plan {bit_plan!r} is not a plan_bits stage")
        deps = [digests[d] for d in (p.model, p.teacher, p.adapter, p.baseline, bit_plan) if d]
        if s.stage == "package":  # a bundle depends on every gate before it
            deps += [digests[q.id] for q in plans if q.stage.stage == "validate_gate"]
        p.digest = _digest([s.model_dump(mode="json"), deps])
        digests[s.id], kinds[s.id], model_of[s.id] = p.digest, s.stage, model
        plans.append(p)

        if s.stage in MODEL_STAGES:
            cur_model, cur_adapter = s.id, None
        elif s.stage == "teacher_dump":
            cur_teacher = s.id
        elif s.stage == "recover_lora":
            cur_adapter = s.id
    return plans


@dataclass
class Context:
    recipe: Recipe
    workdir: Path
    plans: list[Plan]
    state: dict = field(default_factory=dict)
    log: Callable[[str], None] = print
    _data: object = None
    _heldout: object = None

    def model_path(self, ref: str) -> str:
        if ref == "base":
            return self.recipe.base
        return str(self.workdir / "stages" / ref / "model")

    def stage_dir(self, ref: str) -> Path:
        d = self.workdir / "stages" / ref
        d.mkdir(parents=True, exist_ok=True)
        return d

    def result(self, ref: str) -> dict:
        return self.state["stages"][ref]["result"]

    def data(self, tokenizer):
        """Tokenized (train, valid) calibration split, cached for the run."""
        if self._data is None:
            from .data import load_calibration

            self._data = load_calibration(self.recipe.data, tokenizer, self.recipe.seed)
        return self._data[0], self._data[1]

    def test_data(self, tokenizer):
        """The held-out split gates report on. Empty if the calibration set was too small to spare one."""
        self.data(tokenizer)
        return self._data[2]

    def heldout_data(self, tokenizer):
        """Rows of `data.heldout` (text the calibration never sees), or [] when it is not set."""
        if self._heldout is None:
            from .data import load_heldout

            self._heldout = load_heldout(self.recipe.data, tokenizer) if self.recipe.data.heldout else []
        return self._heldout


def _load_state(workdir: Path) -> dict:
    f = workdir / "state.json"
    if f.exists():
        return json.loads(f.read_text())
    return {"stages": {}}


def _save_state(ctx: Context) -> None:
    ctx.workdir.mkdir(parents=True, exist_ok=True)
    tmp = ctx.workdir / "state.json.tmp"
    tmp.write_text(json.dumps(ctx.state, indent=2))
    tmp.replace(ctx.workdir / "state.json")


def _peak(reset: bool = False):
    """Peak MLX memory of the current stage in GB, if MLX is loaded (the runner itself never imports it)."""
    import sys

    mx = sys.modules.get("mlx.core")
    if mx is None:
        return None
    if reset:
        mx.reset_peak_memory()
        return None
    return round(mx.get_peak_memory() / 2**30, 2)


def _release() -> None:
    """Between stages: drop the last stage's arrays and MLX's buffer cache."""
    import gc
    import sys

    gc.collect()
    mx = sys.modules.get("mlx.core")
    if mx is not None:
        mx.clear_cache()


def _footprint() -> dict:
    """Whole-process memory so far, in GB: what Activity Monitor and `/usr/bin/time -l` report.

    MLX's own peak (above) counts live arrays only. On macOS the process footprint also counts the
    buffer cache, GPU memory and compressed or swapped pages, which is what a 16 GB machine feels.
    """
    import resource
    import sys

    out = {}
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out["max_rss_gb"] = round(rss / (2**30 if sys.platform == "darwin" else 2**20), 2)
    if sys.platform == "darwin":
        try:
            import ctypes

            class RUsageInfoV4(ctypes.Structure):
                _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [
                    (n, ctypes.c_uint64)
                    for n in (
                        "ri_user_time", "ri_system_time", "ri_pkg_idle_wkups", "ri_interrupt_wkups",
                        "ri_pageins", "ri_wired_size", "ri_resident_size", "ri_phys_footprint",
                        "ri_proc_start_abstime", "ri_proc_exit_abstime", "ri_child_user_time",
                        "ri_child_system_time", "ri_child_pkg_idle_wkups", "ri_child_interrupt_wkups",
                        "ri_child_pageins", "ri_child_elapsed_abstime", "ri_diskio_bytesread",
                        "ri_diskio_byteswritten", "ri_cpu_time_qos_default", "ri_cpu_time_qos_maintenance",
                        "ri_cpu_time_qos_background", "ri_cpu_time_qos_utility", "ri_cpu_time_qos_legacy",
                        "ri_cpu_time_qos_user_initiated", "ri_cpu_time_qos_user_interactive",
                        "ri_billed_system_time", "ri_serviced_system_time", "ri_logical_writes",
                        "ri_lifetime_max_phys_footprint", "ri_instructions", "ri_cycles", "ri_billed_energy",
                        "ri_serviced_energy", "ri_interval_max_phys_footprint", "ri_runnable_time",
                    )
                ]

            libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            info = RUsageInfoV4()
            import os

            if libc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(info)) == 0:
                out["footprint_gb"] = round(info.ri_phys_footprint / 2**30, 2)
                out["max_footprint_gb"] = round(info.ri_lifetime_max_phys_footprint / 2**30, 2)
        except (OSError, AttributeError):
            pass
    return out


def ensure_calibration(recipe: Recipe, state: dict, log: Callable[[str], None] = print) -> None:
    """Build `data.path` from `data.calib` when it does not exist yet; record what was used."""
    d = recipe.data
    if not d.path:
        return
    f = Path(d.path)
    if d.calib and not f.exists():
        from .calib import build_from_config

        log(f"[calib] building {f} ({d.calib.kind})")
        state["calib"] = build_from_config(d.calib, str(f))
    if f.exists():
        sha = hashlib.sha256(f.read_bytes()).hexdigest()
        inputs_sha = _digest(
            [
                sha,
                _data_input_fingerprint(recipe.data),
                _path_fingerprint(recipe.base, content_limit=_CONTENT_FINGERPRINT_LIMIT),
            ]
        )
        calib = state.setdefault("calib", {})
        if calib.get("inputs_sha256") not in (None, inputs_sha) and state.get("stages"):
            # Stage digests cover the recipe config, not the bytes of calibration/heldout inputs
            # or local base weights. Different bytes make every earlier result stale.
            log(f"[calib] {f} or its inputs changed since the last run: all stages run again")
            state["stages"] = {}
        calib["sha256"] = sha
        calib["inputs_sha256"] = inputs_sha


def _get_impl(kind: str) -> Callable:
    return importlib.import_module(f"mlx_recover.stages.{kind}").run


def run(
    recipe: Recipe,
    workdir: Optional[str | Path] = None,
    force: bool = False,
    until: Optional[str] = None,
    impls: Optional[dict[str, Callable]] = None,
    log: Callable[[str], None] = print,
) -> Context:
    """Run the recipe. Finished stages whose digest is unchanged are skipped.

    ``impls`` overrides stage implementations by stage type (used by tests).
    """
    workdir = Path(workdir or recipe.workdir or f"runs/{recipe.name}")
    plans = plan(recipe)
    if until and until not in {p.id for p in plans}:
        raise ValueError(f"--until {until!r} is not a stage id")
    ctx = Context(recipe=recipe, workdir=workdir, plans=plans, state=_load_state(workdir), log=log)
    ctx.state.update(recipe=recipe.name, recipe_digest=recipe.digest())
    ensure_calibration(recipe, ctx.state, log)

    for p in plans:
        prev = ctx.state["stages"].get(p.id)
        if not force and prev and prev["digest"] == p.digest and prev["status"] == "done":
            log(f"[skip] {p.id} (unchanged)")
        else:
            log(f"[run ] {p.id} ({p.stage.stage}) on model={p.model}")
            impl = (impls or {}).get(p.stage.stage) or _get_impl(p.stage.stage)
            entry = {"stage": p.stage.stage, "digest": p.digest, "model": p.model, "status": "running"}
            ctx.state["stages"][p.id] = entry
            tic = time.time()
            _peak(reset=True)
            try:
                entry["result"] = impl(ctx, p) or {}
                entry["status"] = "done"
            except GateFailed as e:
                entry.update(status="gate_failed", error=str(e))
                raise
            except BaseException as e:
                entry.update(status="error", error=repr(e))
                raise
            finally:
                entry["seconds"] = round(time.time() - tic, 2)
                if (gb := _peak()) is not None:
                    entry["peak_memory_gb"] = gb
                    entry.update(_footprint())
                _release()
                _save_state(ctx)
        if until == p.id:
            break
    return ctx
