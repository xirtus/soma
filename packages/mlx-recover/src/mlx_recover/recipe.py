"""Recipe schema. Pure Python: importing this never touches MLX."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import re
from pathlib import Path
from typing import Annotated, Literal, Optional, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CalibConfig(_Strict):
    """How `data.path` is built when it does not exist yet (`fnords calib` does the same by hand).

    `repos`: text chunks of the files under `repos` (the original source).
    `code`: Rust documents shaped like the eval runner's prompts, from the data/ harvester
    (data/calib_docs.py): `synth` = generated tasks with their reference answers (training seeds only),
    `task` = starting files of the public tasks the gate does not score (`exclude_suite`), and
    optionally `repo` = text from `repos`. `mix` gives each group's share of `max_rows`.
    """

    kind: Literal["repos", "code"]
    repos: list[str] = []
    skip: list[str] = []  # fnmatch globs on paths relative to each repo root, e.g. "evals/tasks/*"
    exclude_suite: Literal["smoke", "full"] = "smoke"
    synth_per_family: int = 100
    mix: dict[str, float] = {"synth": 0.5, "task": 0.5, "repo": 0.0}
    docs: Optional[str] = None  # a calib_docs.py output to use instead of running it
    data_dir: Optional[str] = None  # the soma data/ dir; default: SOMA_DATA or found by walking up
    max_rows: int = 1500
    chunk_chars: int = 1500
    seed: int = 0
    # Opt back in to repo text under evals/tasks/* and data/candidates/*.
    include_eval_sources: bool = False

    @model_validator(mode="after")
    def _check(self):
        if self.kind == "repos" and not self.repos:
            raise ValueError("data.calib: kind repos needs `repos`")
        if set(self.mix) - {"synth", "task", "repo"} or any(v < 0 for v in self.mix.values()) or not sum(self.mix.values()):
            raise ValueError("data.calib: mix takes non-negative shares for synth, task, repo")
        if self.kind == "code" and self.mix.get("repo") and not self.repos:
            raise ValueError("data.calib: a repo share needs `repos`")
        return self


class DataConfig(_Strict):
    """Calibration text. Either a local .jsonl (``text`` or ``messages`` per line) or a HF dataset."""

    path: Optional[str] = None
    # Build `path` before the first stage if it is missing.
    calib: Optional[CalibConfig] = None
    # A .jsonl the calibration never sees (e.g. code from another repository). The teacher dump also
    # covers its first `num_test` rows and gates report heldout_kl, heldout_ppl, heldout_top1_agreement.
    heldout: Optional[str] = None
    hf: Optional[str] = None
    hf_split: str = "train"
    num_samples: int = 1024
    num_valid: int = 32  # used by the recovery stages to keep or discard their own result
    num_test: int = 32  # held out: gates report on this, so they never score what recovery tuned on
    max_seq_length: int = 1025
    batch_size: int = 4

    @model_validator(mode="after")
    def _one_source(self):
        if bool(self.path) == bool(self.hf):
            raise ValueError("data: set exactly one of `path` or `hf`")
        if self.calib and not self.path:
            raise ValueError("data: `calib` builds `path`; set `path`")
        return self


# Contract v0.2, rule `lora-targets`: the only modules a LoRA craft may adapt.
CRAFT_LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def non_projection(paths: list[str]) -> list[str]:
    """Module paths a craft may not adapt (embeddings, lm_head, MoE routers, ...)."""
    return [p for p in paths if p.rsplit(".", 1)[-1] not in CRAFT_LORA_TARGETS]


class BitRule(_Strict):
    """First matching rule wins. ``match`` is a glob on the module path, or ``re:<regex>``."""

    match: str
    bits: Optional[int] = None
    group_size: Optional[int] = None
    skip: bool = False

    @model_validator(mode="after")
    def _bits_or_skip(self):
        if not self.skip and self.bits is None:
            raise ValueError(f"rule {self.match!r}: set `bits` or `skip: true`")
        if self.bits is not None and self.bits not in (2, 3, 4, 5, 6, 8):
            raise ValueError(f"rule {self.match!r}: unsupported bits {self.bits}")
        return self

    def matches(self, path: str) -> bool:
        if self.match.startswith("re:"):
            return re.search(self.match[3:], path) is not None
        return fnmatch.fnmatchcase(path, self.match)


class _Stage(_Strict):
    id: Optional[str] = None
    # Which model the stage reads: "base", or the id of an earlier stage. Default: latest model.
    input: Optional[str] = None


class QuantizeMixed(_Stage):
    stage: Literal["quantize_mixed"]
    default_bits: int = Field(4, ge=2, le=8)
    group_size: int = Field(64, gt=0)
    rules: list[BitRule] = []

    @model_validator(mode="after")
    def _check(self):
        if self.default_bits not in (2, 3, 4, 5, 6, 8):
            raise ValueError(f"quantize_mixed: unsupported default_bits {self.default_bits}")
        return self
    # For a base that is already quantized (many MLX community models exist only as 4-bit):
    # layers whose rule asks for a different precision are dequantized and quantized again.
    # Layers whose rule matches their current precision are left byte-identical.
    requantize: bool = False
    # Take per-layer bits from a plan_bits stage. Rules above still win where they match.
    bit_plan: Optional[str] = None

    def resolve(self, path: str) -> Optional[dict]:
        """Quantization params for a module path, or None to leave it in float."""
        for rule in self.rules:
            if rule.matches(path):
                if rule.skip:
                    return None
                return {
                    "bits": rule.bits,
                    "group_size": rule.group_size or self.group_size,
                    "mode": "affine",
                }
        return {"bits": self.default_bits, "group_size": self.group_size, "mode": "affine"}


class PlanBits(_Stage):
    """Measure how much each layer gains from more bits, then spend a size budget where it pays most."""

    stage: Literal["plan_bits"]
    teacher: Optional[str] = None
    low_bits: int = 3
    high_bits: int = 5
    low_group_size: int = 64
    high_group_size: int = 64
    # Average bits per weight to aim for over the quantized layers, including pinned ones.
    target_bpw: float = Field(4.5, gt=0)
    num_batches: int = Field(8, ge=1)
    # Layers given a fixed quantized precision here stay out of the upgrade plan,
    # but their bit cost is still counted against the budget. `skip` leaves a
    # layer in float and outside the quantized bit budget.
    pinned: list[BitRule] = []

    @model_validator(mode="after")
    def _check(self):
        allowed = (2, 3, 4, 5, 6, 8)
        if self.low_bits not in allowed or self.high_bits not in allowed:
            raise ValueError("plan_bits: bits must be one of 2, 3, 4, 5, 6, 8")
        if self.low_bits > self.high_bits:
            raise ValueError("plan_bits: low_bits must be <= high_bits")
        if self.low_group_size < 1 or self.high_group_size < 1:
            raise ValueError("plan_bits: group sizes must be positive")
        return self


class ReapPrune(_Stage):
    stage: Literal["reap_prune"]
    # Fraction of experts removed from every MoE layer (same count per layer).
    prune_ratio: float = Field(0.25, gt=0, lt=1)
    num_batches: Optional[int] = None  # calibration batches; default: all of them


class TeacherDump(_Stage):
    stage: Literal["teacher_dump"]
    input: Optional[str] = "base"
    top_k: int = 1024
    dtype: Literal["float16", "float32"] = "float16"


class RecoverDwq(_Stage):
    stage: Literal["recover_dwq"]
    teacher: Optional[str] = None  # id of a teacher_dump stage; default: the latest
    learning_rate: float = Field(1e-6, gt=0)
    temperature: float = Field(2.0, gt=0)
    grad_checkpoint: bool = False


class RecoverLora(_Stage):
    stage: Literal["recover_lora"]
    teacher: Optional[str] = None
    # LoRA goes only on quantized layers at or below this precision.
    max_bits: int = Field(3, ge=1, le=32)
    match: list[str] = ["*"]  # extra glob filter on module paths
    rank: int = Field(16, gt=0)
    # Validated default for the recovery runs in this package (was 10.0).
    scale: float = Field(2.0, gt=0)
    dropout: float = Field(0.0, ge=0.0, lt=1.0)
    epochs: int = Field(1, gt=0)
    learning_rate: float = Field(1e-4, gt=0)
    temperature: float = Field(2.0, gt=0)
    ce_weight: float = Field(0.0, ge=0.0)  # mix in next-token cross-entropy on the calibration text
    keep_if_worse: bool = False


class SuiteConfig(_Strict):
    """The shared verifier command contract: the model is served locally and a command writes a report.

    Either `evals: smoke|full` (the soma coding eval suite in `evals/`, found through `SOMA_EVALS`
    or by walking up from the working directory) or your own `cmd`, with placeholders
    {endpoint} {model} {out} {seed}. Report metrics are numbers where higher is better.
    With a `baseline` gate that also ran the suite, the contract's gate rule applies; otherwise
    `min_score` is the floor for the primary metric.

    `server` says what serves the model: `mlx_lm` (default), `zebra` (`zebra serve`, binary from
    `ZEBRA_BIN`; the model must be a file Zebra loads), or an argv with {model} {port} {adapter}.
    The `FNORDS_SERVER` environment variable overrides it (whitespace-split, same placeholders).
    """

    cmd: Optional[list[str]] = None
    evals: Optional[Literal["smoke", "full"]] = None
    max_tokens: int = 2048  # evals only: answer budget per task
    jobs: int = 1  # evals only: tasks in flight at once (a single local server answers one at a time)
    server: Union[Literal["mlx_lm", "zebra"], list[str]] = "mlx_lm"
    primary_metric: str = "pass_rate"
    min_score: Optional[float] = None
    min_delta: float = 0.0  # candidate - baseline on the primary metric must be at least this
    max_regression: float = 0.05  # no other baseline metric may drop by more than this
    port: int = 8089
    startup_seconds: int = 180
    # Let Qwen3-style models think before answering. Off by default: a small model can spend the
    # whole `max_tokens` thinking and write no patch (mlx_lm: enable_thinking=false; zebra: --no-think).
    think: bool = False
    # Also score the model's loss on the suite's reference fixes (evals/reports/solution_nll.py),
    # reported as `code_nll` (nats per answer token). For models too small to pass tasks.
    code_nll: bool = False
    max_code_nll_ratio: Optional[float] = None  # candidate code_nll / baseline code_nll must not exceed
    # false: serve nothing and run no tasks; only measure code_nll (needs `code_nll: true`).
    run: bool = True

    @model_validator(mode="after")
    def _cmd_or_evals(self):
        if (self.cmd is None) == (self.evals is None):
            raise ValueError("suite: set exactly one of `cmd` or `evals`")
        if self.cmd is not None and not self.cmd:
            raise ValueError("suite: `cmd` is empty")
        if isinstance(self.server, list) and not self.server:
            raise ValueError("suite: `server` argv is empty")
        if self.max_code_nll_ratio is not None and not self.code_nll:
            raise ValueError("suite: max_code_nll_ratio needs `code_nll: true`")
        if self.code_nll and self.evals is None:
            raise ValueError("suite: code_nll needs `evals: smoke|full`")
        if not self.run and not self.code_nll:
            raise ValueError("suite: `run: false` measures only code_nll; set `code_nll: true`")
        return self


class ValidateGate(_Stage):
    stage: Literal["validate_gate"]
    teacher: Optional[str] = None
    adapter: str = "auto"  # "auto" | "none" | id of a recover_lora stage
    baseline: Optional[str] = None  # id of an earlier gate, for the ratio thresholds
    max_kl: Optional[float] = None
    min_top1_agreement: Optional[float] = None
    max_ppl: Optional[float] = None
    max_ppl_ratio: Optional[float] = None
    # External verifier (the shared eval suite). {model} and {adapter} are substituted.
    # Exit code 0 passes. If the last stdout line is JSON it is stored in the receipt.
    eval_cmd: Optional[list[str]] = None
    # Run a task suite against the model served over an OpenAI-compatible endpoint (see SuiteConfig).
    suite: Optional["SuiteConfig"] = None
    on_fail: Literal["stop", "warn"] = "stop"


class Package(_Stage):
    stage: Literal["package"]
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{0,63}$")
    version: str = "0.1.0"
    license: str  # SPDX id; the adapter derives from the base model, so check the base's terms
    description: Optional[str] = None
    author: Optional[str] = None
    # Where the quantized base this adapter is pinned to can be fetched (hub repo id).
    base_id: Optional[str] = None
    domains: list[str] = []
    out: Optional[str] = None  # default: <workdir>/<name>.craft
    allow_failed_gates: bool = False


Stage = Annotated[
    Union[QuantizeMixed, PlanBits, ReapPrune, TeacherDump, RecoverDwq, RecoverLora, ValidateGate, Package],
    Field(discriminator="stage"),
]


class Recipe(_Strict):
    name: str
    base: str
    workdir: Optional[str] = None
    seed: int = 123
    data: DataConfig
    stages: list[Stage]

    @model_validator(mode="after")
    def _ids(self):
        seen: dict[str, _Stage] = {}
        for s in self.stages:
            if s.id is None:
                s.id = s.stage
            if s.id in seen or s.id == "base":
                raise ValueError(f"duplicate or reserved stage id {s.id!r}; set a unique `id`")
            for ref_name in ("input", "teacher", "baseline", "bit_plan"):
                ref = getattr(s, ref_name, None)
                if ref and ref != "base" and ref not in seen:
                    raise ValueError(f"stage {s.id!r}: {ref_name}={ref!r} is not an earlier stage")
            adapter = getattr(s, "adapter", None)
            if adapter and adapter not in ("auto", "none") and adapter not in seen:
                raise ValueError(f"stage {s.id!r}: adapter={adapter!r} is not an earlier stage")
            seen[s.id] = s
        return self

    def digest(self) -> str:
        return _digest(self.model_dump(mode="json"))


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def stage_digest(stage: _Stage, upstream: str) -> str:
    """Hash of a stage's config chained with everything before it, for resume."""
    return _digest([upstream, stage.model_dump(mode="json")])


def load_recipe(path: str | Path) -> Recipe:
    with open(path) as f:
        return Recipe.model_validate(yaml.safe_load(f))
