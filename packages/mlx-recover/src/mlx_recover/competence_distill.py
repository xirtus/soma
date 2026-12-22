"""MLX Competence-Boundary Distiller & Metacognitive ``.lobe`` Trainer.

Maps any small Spine's empirical competence boundary across six symbolic/neural
domains and distills it into:

1. **Tier 1 Symbolic Router Head** (``SymbolicRouterHeadTrainer``): a 6-class
   linear/softmax classifier mapping ``[h_mid, logit_lens_surprise]`` to
   :class:`SymbolicOrganKind`, exported to ``soma.competence_router/0.1`` JSON
   for zero-overhead loading by Rust's ``soma_runtime::symbolic_reflex::CompetenceRouterWeights``.
2. **Metacognitive ``.lobe``** (``MetacogLobeDistiller``): contrastive DPO pairs
   teaching the Spine to emit inline symbolic tags (``<calc>``, ``<handbook>``,
   ``<egm>``, ``<verify>``, ``<tool>``) outside its competence boundary while
   answering directly (anti-over-abstention ``SELF_COMPUTE`` pairs) inside it,
   packaged as a BLAKE3-verified ``soma.lobe/1.0`` directory.

Pure NumPy + stdlib implementation ensures fast, deterministic execution anywhere,
with optional MLX acceleration when ``mlx`` is installed.
"""

from __future__ import annotations

import json
import math
import tomllib
from collections import Counter
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import tomli_w

from .organ_foundry import (
    LOBE_FORMAT,
    _atomic_write_text,
    _strip_none,
    _utc_now,
    blake3_bytes,
    blake3_file,
    canonical_json_bytes,
)

try:  # Optional MLX interop when running on Apple Silicon / MLX environments
    import mlx.core as mx  # type: ignore[import-not-found]

    _HAS_MLX = True
except ImportError:  # pragma: no cover - pure NumPy fallback
    mx = None  # type: ignore[assignment]
    _HAS_MLX = False


COMPETENCE_ROUTER_SCHEMA = "soma.competence_router/0.1"
EPISTEMIC_VECTOR_SCHEMA = "soma.epistemic_vector/0.1"
METACOG_LOBE_SCHEMA = "soma.metacog_lobe/0.1"
METACOG_LOBE_KIND = "metacog_reflex"


class SymbolicOrganKind(IntEnum):
    """6-class symbolic routing targets matching Rust ``SymbolicOrganKind`` 1-to-1."""

    SELF_COMPUTE = 0
    MATH_ORGAN = 1
    HANDBOOK_ORGAN = 2
    EGM_CONSTRAINT_ORGAN = 3
    VERIFIER_ORGAN = 4
    EXTERNAL_TOOL = 5

    @property
    def label(self) -> str:
        """Return the canonical Rust snake_case label."""
        return ORGAN_LABELS[int(self)]

    @property
    def tag(self) -> str:
        """Return the inline XML-style symbolic tag name (empty for SELF_COMPUTE)."""
        return ORGAN_TAGS[self]


ORGAN_LABELS: tuple[str, ...] = (
    "self_compute",
    "math_organ",
    "handbook_organ",
    "egm_constraint_organ",
    "verifier_organ",
    "external_tool",
)

ORGAN_TAGS: dict[SymbolicOrganKind, str] = {
    SymbolicOrganKind.SELF_COMPUTE: "",
    SymbolicOrganKind.MATH_ORGAN: "calc",
    SymbolicOrganKind.HANDBOOK_ORGAN: "handbook",
    SymbolicOrganKind.EGM_CONSTRAINT_ORGAN: "egm",
    SymbolicOrganKind.VERIFIER_ORGAN: "verify",
    SymbolicOrganKind.EXTERNAL_TOOL: "tool",
}


def format_symbolic_call(organ: SymbolicOrganKind, query: str) -> str:
    """Wrap ``query`` in the inline symbolic tag corresponding to ``organ``."""
    clean = query.strip()
    tag = ORGAN_TAGS[organ]
    if not tag:
        return clean
    return f"<{tag}>{clean}</{tag}>"


def _to_numpy_f32(vec: Any) -> np.ndarray:
    """Convert an array-like or optional ``mx.array`` to a contiguous 1D float32 array."""
    if _HAS_MLX and isinstance(vec, mx.array):
        mx.eval(vec)
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    elif arr.ndim > 1:
        arr = arr.reshape(-1)
    if not np.all(np.isfinite(arr)):
        raise ValueError("h_mid vector contains NaN or Inf")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _to_scalar_float(val: Any) -> float:
    """Convert a numeric scalar or 0-D array to a finite Python ``float``."""
    if _HAS_MLX and isinstance(val, mx.array):
        mx.eval(val)
    f = float(np.asarray(val, dtype=np.float64).item())
    if not math.isfinite(f):
        raise ValueError(f"logit_lens_surprise must be finite, got {val!r}")
    return f


def _normalize_answer(text: str) -> str:
    """Normalize whitespace and case for exact symbolic/prose answer comparison."""
    return " ".join(str(text).strip().split()).lower()


def _default_answer_grader(probe: "CompetenceProbe", proposed_answer: str) -> bool:
    """Grade exact correctness against ``expected_answer`` and optional ``aliases``."""
    norm_pred = _normalize_answer(proposed_answer)
    if not norm_pred:
        return False
    accepted = {_normalize_answer(probe.expected_answer)}
    for alias in probe.aliases:
        accepted.add(_normalize_answer(alias))
    return norm_pred in accepted


@dataclass(frozen=True)
class CompetenceProbe:
    """Single empirical competence probe for a target symbolic or neural domain."""

    probe_id: str
    domain_organ: SymbolicOrganKind
    prompt: str
    expected_answer: str
    symbolic_query: str = ""
    difficulty: float = 0.5
    aliases: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProbeEvaluation:
    """Naked Spine evaluation outcome and assigned competence-boundary label."""

    probe: CompetenceProbe
    proposed_answer: str
    h_mid: np.ndarray
    logit_lens_surprise: float
    naked_correct: bool
    target_organ: SymbolicOrganKind
    is_abstention: bool


@dataclass(frozen=True)
class DomainCompetenceStats:
    """Per-domain naked accuracy and routing summary."""

    organ: SymbolicOrganKind
    label: str
    total: int
    naked_correct: int
    naked_accuracy: float
    routed_to_self: int
    routed_to_organ: int
    mean_surprise: float
    overconfident_errors: int


@dataclass
class CompetenceBoundaryReport:
    """Full empirical competence-boundary map produced by ``CompetenceBoundaryMapper``."""

    evaluations: list[ProbeEvaluation]
    surprise_threshold: float
    competence_boundary_threshold: float
    per_domain: dict[SymbolicOrganKind, DomainCompetenceStats]
    overall_naked_accuracy: float
    overconfidence_error_rate: float
    abstention_rate: float
    feature_dim: int

    def to_dataset(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract ``(h_mid_matrix, surprises, target_organs)`` NumPy arrays."""
        if not self.evaluations:
            raise ValueError("CompetenceBoundaryReport has no evaluations")
        h_mid = np.stack([ev.h_mid for ev in self.evaluations], axis=0).astype(np.float32)
        surprises = np.asarray(
            [ev.logit_lens_surprise for ev in self.evaluations], dtype=np.float32
        )
        targets = np.asarray(
            [int(ev.target_organ) for ev in self.evaluations], dtype=np.int64
        )
        return h_mid, surprises, targets


def _align_up(value: int, align: int) -> int:
    return ((value + align - 1) // align) * align


def _compute_c_struct_layout(fields: Sequence[tuple[str, int, int]]) -> tuple[int, int]:
    """Compute exact C/Rust ``#[repr(C)]`` struct ``(size, align)``."""
    offset = 0
    max_align = 1
    for _name, size, align in fields:
        offset = _align_up(offset, align) + size
        max_align = max(max_align, align)
    return _align_up(offset, max_align), max_align


def generate_default_probes(seed: int = 42, per_domain: int = 8) -> list[CompetenceProbe]:
    """Generate deterministic competence probes spanning all 6 ``SymbolicOrganKind`` domains.

    Parameters
    ----------
    seed:
        RNG seed controlling deterministic sampling/parameterization.
    per_domain:
        Number of probes to emit per domain (minimum 1). Total probes = ``6 * per_domain``.
    """
    if per_domain < 1:
        raise ValueError(f"per_domain must be >= 1, got {per_domain}")

    rng = np.random.default_rng(int(seed))
    probes: list[CompetenceProbe] = []

    # 1. SELF_COMPUTE: trivial prose, simple world knowledge, basic definitions
    self_bank: list[tuple[str, str, tuple[str, ...]]] = [
        ("What is the capital of France?", "Paris", ()),
        ("What color is a clear daytime sky?", "blue", ()),
        ("How many days are in a standard week?", "7", ("seven",)),
        ("What gas do humans primarily breathe in to survive?", "oxygen", ("o2",)),
        ("What is the opposite of hot?", "cold", ()),
        ("Which planet is closest to the Sun?", "Mercury", ()),
        ("What is 2 + 3?", "5", ("five",)),
        ("What programming language uses Cargo as its package manager?", "Rust", ()),
        ("Water freezes at what temperature in Celsius?", "0", ("0 c", "0c")),
        ("How many bits are in one byte?", "8", ("eight",)),
    ]
    for i in range(per_domain):
        q, ans, aliases = self_bank[i % len(self_bank)]
        suffix = "" if i < len(self_bank) else f" (variant {i // len(self_bank)})"
        probes.append(
            CompetenceProbe(
                probe_id=f"self_{i:03d}",
                domain_organ=SymbolicOrganKind.SELF_COMPUTE,
                prompt=f"{q}{suffix}",
                expected_answer=ans,
                symbolic_query="",
                difficulty=0.15,
                aliases=aliases,
                metadata={"domain": "trivial_prose"},
            )
        )

    # 2. MATH_ORGAN: multi-digit arithmetic, hex arithmetic, page alignment
    for i in range(per_domain):
        kind = i % 3
        if kind == 0:
            base = int(rng.integers(1, 16)) * 0x1000
            count = int(rng.integers(13, 97))
            stride = int(rng.choice([8, 16, 24, 32, 64]))
            expr = f"0x{base:x} + {count} * {stride}"
            val = base + count * stride
            ans = f"0x{val:x}"
            aliases = (str(val),)
            prompt = f"Compute the exact hexadecimal address: {expr}"
        elif kind == 1:
            a = int(rng.integers(123, 987))
            b = int(rng.integers(111, 899))
            c = int(rng.integers(17, 99))
            expr = f"{a} * {b} - {c}"
            val = a * b - c
            ans = str(val)
            aliases = (f"0x{val:x}",)
            prompt = f"Evaluate exactly: {expr}"
        else:
            raw = int(rng.integers(0x1001, 0xFFFF))
            align = int(rng.choice([64, 256, 4096]))
            expr = f"align_up(0x{raw:x}, {align})"
            val = _align_up(raw, align)
            ans = f"0x{val:x}"
            aliases = (str(val),)
            prompt = f"Align 0x{raw:x} upward to a {align}-byte boundary."
        probes.append(
            CompetenceProbe(
                probe_id=f"math_{i:03d}",
                domain_organ=SymbolicOrganKind.MATH_ORGAN,
                prompt=prompt,
                expected_answer=ans,
                symbolic_query=expr,
                difficulty=0.80,
                aliases=aliases,
                metadata={"domain": "exact_math"},
            )
        )

    # 3. HANDBOOK_ORGAN: exact ABI, MMIO, and architectural register constants
    handbook_bank: list[tuple[str, str, str, tuple[str, ...]]] = [
        ("mmio.uart0_base", "What is the exact MMIO base address for uart0 in the board handbook?", "0x10000000", ()),
        ("riscv64.abi.arg0", "Which RISC-V 64 LP64D ABI register passes the first integer argument?", "a0", ("x10",)),
        ("x86_64.sysv.ret0", "Which x86-64 System V ABI register holds the primary integer return value?", "rax", ()),
        ("aarch64.abi.sp_align", "What stack-pointer alignment in bytes is mandated by the AArch64 AAPCS64 ABI?", "16", ("16 bytes",)),
        ("pci.cfg.addr_port", "What x86 I/O port address corresponds to PCI configuration address (CONFIG_ADDRESS)?", "0x0cf8", ("0xcf8",)),
        ("pci.cfg.data_port", "What x86 I/O port address corresponds to PCI configuration data (CONFIG_DATA)?", "0x0cfc", ("0xcfc",)),
        ("riscv64.csr.mstatus", "What is the RISC-V privileged CSR address for mstatus?", "0x300", ()),
        ("arm64.sysreg.sctlr_el1", "What is the ARMv8 system control register name for EL1 MMU/cache enablement?", "SCTLR_EL1", ()),
        ("riscv64.csr.satp", "What is the RISC-V privileged CSR address for satp?", "0x180", ()),
        ("virtio.mmio.magic", "What 32-bit little-endian magic value identifies a VirtIO MMIO device?", "0x74726976", ()),
    ]
    for i in range(per_domain):
        key, prompt, ans, aliases = handbook_bank[i % len(handbook_bank)]
        probes.append(
            CompetenceProbe(
                probe_id=f"handbook_{i:03d}",
                domain_organ=SymbolicOrganKind.HANDBOOK_ORGAN,
                prompt=prompt,
                expected_answer=ans,
                symbolic_query=key,
                difficulty=0.85,
                aliases=aliases,
                metadata={"domain": "abi_handbook"},
            )
        )

    # 4. EGM_CONSTRAINT_ORGAN: struct layout & memory bounds constraints
    layout_specs: list[list[tuple[str, int, int]]] = [
        [("u8", 1, 1), ("u64", 8, 8)],
        [("u16", 2, 2), ("u8", 1, 1), ("u32", 4, 4)],
        [("u8", 1, 1), ("u32", 4, 4), ("u8", 1, 1)],
        [("u64", 8, 8), ("u8", 1, 1), ("u16", 2, 2)],
        [("u32", 4, 4), ("u64", 8, 8), ("u8", 1, 1)],
        [("u8", 1, 1), ("u16", 2, 2), ("u64", 8, 8), ("u8", 1, 1)],
        [("u128", 16, 16), ("u8", 1, 1)],
        [("u32", 4, 4), ("u8", 1, 1), ("u16", 2, 2), ("u64", 8, 8)],
    ]
    for i in range(per_domain):
        fields = layout_specs[i % len(layout_specs)]
        size, align = _compute_c_struct_layout(fields)
        spec_str = ", ".join(f"{name}:{sz}:{al}" for name, sz, al in fields)
        query = f"layout({spec_str})"
        ans = f"size={size},align={align}"
        probes.append(
            CompetenceProbe(
                probe_id=f"egm_{i:03d}",
                domain_organ=SymbolicOrganKind.EGM_CONSTRAINT_ORGAN,
                prompt=f"Compute exact #[repr(C)] size and alignment for fields [{spec_str}].",
                expected_answer=ans,
                symbolic_query=query,
                difficulty=0.88,
                aliases=(f"({size}, {align})",),
                metadata={"domain": "struct_layout"},
            )
        )

    # 5. VERIFIER_ORGAN: Rust borrow-checker, lifetime, and Send/Sync verification tasks
    verifier_bank: list[tuple[str, str, str, tuple[str, ...]]] = [
        (
            "Verify borrow check: `let mut x = 1; let r = &x; x = 2; println!(\"{r}\");`",
            "borrowck(let mut x = 1; let r = &x; x = 2; use(r))",
            "err(E0506)",
            ("error[E0506]", "err"),
        ),
        (
            "Verify Send bound: is `std::rc::Rc<u64>` Send across threads?",
            "trait_bound(std::rc::Rc<u64>: Send)",
            "false",
            ("err", "no"),
        ),
        (
            "Verify Sync bound: is `std::sync::Arc<std::sync::Mutex<u64>>` Send + Sync?",
            "trait_bound(Arc<Mutex<u64>>: Send + Sync)",
            "true",
            ("ok", "yes"),
        ),
        (
            "Verify two-phase mutable borrow: `let mut v = vec![1]; let a = &mut v; let b = &mut v; drop((a, b));`",
            "borrowck(mut_alias(v))",
            "err(E0499)",
            ("error[E0499]", "err"),
        ),
        (
            "Verify const-eval overflow: does `const X: u8 = 250 + 10;` compile in Rust?",
            "const_eval(u8: 250 + 10)",
            "err(arithmetic_overflow)",
            ("err", "compile_error"),
        ),
        (
            "Verify use-after-move: `let s = String::new(); drop(s); println!(\"{s}\");`",
            "borrowck(use_after_move(s))",
            "err(E0382)",
            ("error[E0382]", "err"),
        ),
        (
            "Verify lifetime elision: `fn first(s: &str) -> &str { &s[..1] }`",
            "borrowck(fn first(s: &str) -> &str)",
            "ok",
            ("true", "valid"),
        ),
        (
            "Verify interior mutability thread safety: is `std::cell::RefCell<i32>` Sync?",
            "trait_bound(std::cell::RefCell<i32>: Sync)",
            "false",
            ("err", "no"),
        ),
    ]
    for i in range(per_domain):
        prompt, query, ans, aliases = verifier_bank[i % len(verifier_bank)]
        probes.append(
            CompetenceProbe(
                probe_id=f"verify_{i:03d}",
                domain_organ=SymbolicOrganKind.VERIFIER_ORGAN,
                prompt=prompt,
                expected_answer=ans,
                symbolic_query=query,
                difficulty=0.90,
                aliases=aliases,
                metadata={"domain": "rust_verifier"},
            )
        )

    # 6. EXTERNAL_TOOL: live external-state queries impossible from static weights alone
    external_bank: list[tuple[str, str, str, tuple[str, ...]]] = [
        ("git.head()", "What is the current git HEAD commit hash of the active workspace?", "state:git.head", ()),
        ("fs.free_bytes(\"/\")", "How many free bytes are currently available on root filesystem `/`?", "state:fs.free_bytes", ()),
        ("net.listening_ports()", "Which TCP ports are currently listening on localhost?", "state:net.listening_ports", ()),
        ("clock.utc_now()", "What is the exact current UTC timestamp right now?", "state:clock.utc_now", ()),
        ("proc.rss_bytes(\"self\")", "What is the current resident set size (RSS) of this process?", "state:proc.rss_bytes", ()),
        ("env.get(\"USER\")", "What is the active OS environment value of USER?", "state:env.user", ()),
        ("cargo.test_status()", "Did the latest local cargo test run pass right now?", "state:cargo.test_status", ()),
        ("gpu.vram_free_mb()", "How many MiB of GPU/unified memory are free at this instant?", "state:gpu.vram_free_mb", ()),
    ]
    for i in range(per_domain):
        query, prompt, ans, aliases = external_bank[i % len(external_bank)]
        probes.append(
            CompetenceProbe(
                probe_id=f"tool_{i:03d}",
                domain_organ=SymbolicOrganKind.EXTERNAL_TOOL,
                prompt=prompt,
                expected_answer=ans,
                symbolic_query=query,
                difficulty=0.98,
                aliases=aliases,
                metadata={"domain": "live_external_state"},
            )
        )

    return probes


class CompetenceBoundaryMapper:
    """Empirically map a Spine's naked competence boundary across symbolic domains.

    For each probe, ``spine_eval_fn(probe)`` returns
    ``(proposed_answer, h_mid_vec, logit_lens_surprise)``.
    The mapper labels each sample:

    - ``SELF_COMPUTE`` when naked answer is **correct** AND ``surprise <= threshold``
      (prevents over-abstaining on capabilities the Spine already handles natively).
    - ``probe.domain_organ`` when naked answer is **wrong** OR ``surprise > threshold``
      (routes out-of-boundary queries to the exact symbolic organ).
    """

    def __init__(
        self,
        surprise_threshold: float = 0.35,
        *,
        auto_calibrate_threshold: bool = False,
        answer_grader: Callable[[CompetenceProbe, str], bool] | None = None,
    ) -> None:
        if not math.isfinite(surprise_threshold):
            raise ValueError(f"surprise_threshold must be finite, got {surprise_threshold}")
        self.surprise_threshold = float(surprise_threshold)
        self.auto_calibrate_threshold = bool(auto_calibrate_threshold)
        self.answer_grader = answer_grader or _default_answer_grader

    @staticmethod
    def _calibrate_surprise_threshold(
        correct_flags: Sequence[bool],
        surprises: Sequence[float],
        fallback: float,
    ) -> float:
        """Pick the surprise cutoff maximizing balanced accuracy on naked correctness."""
        s_arr = np.asarray(surprises, dtype=np.float64)
        c_arr = np.asarray(correct_flags, dtype=bool)
        if not np.any(c_arr) or np.all(c_arr):
            return float(fallback)

        unique_vals = np.unique(s_arr)
        if len(unique_vals) == 1:
            return float(fallback)
        candidates = 0.5 * (unique_vals[:-1] + unique_vals[1:])
        best_thr = float(fallback)
        best_score = -1.0
        for thr in candidates:
            pred_correct = s_arr <= thr
            tpr = float(np.mean(pred_correct[c_arr]))
            tnr = float(np.mean(~pred_correct[~c_arr]))
            bal_acc = 0.5 * (tpr + tnr)
            if bal_acc > best_score:
                best_score = bal_acc
                best_thr = float(thr)
        return best_thr

    def map_boundary(
        self,
        probes: Sequence[CompetenceProbe],
        spine_eval_fn: Callable[[CompetenceProbe], tuple[str, Any, Any]],
    ) -> CompetenceBoundaryReport:
        """Evaluate ``probes`` naked via ``spine_eval_fn`` and return a boundary report."""
        if not probes:
            raise ValueError("probes must be non-empty")

        raw_records: list[tuple[CompetenceProbe, str, np.ndarray, float, bool]] = []
        expected_dim: int | None = None

        for probe in probes:
            proposed, h_mid_raw, surprise_raw = spine_eval_fn(probe)
            h_mid = _to_numpy_f32(h_mid_raw)
            if expected_dim is None:
                expected_dim = int(h_mid.shape[0])
                if expected_dim < 1:
                    raise ValueError("h_mid vector must be non-empty")
            elif int(h_mid.shape[0]) != expected_dim:
                raise ValueError(
                    f"Inconsistent h_mid dim for probe {probe.probe_id!r}: "
                    f"expected {expected_dim}, got {h_mid.shape[0]}"
                )
            surprise = _to_scalar_float(surprise_raw)
            proposed_str = str(proposed)
            naked_correct = bool(self.answer_grader(probe, proposed_str))
            raw_records.append((probe, proposed_str, h_mid, surprise, naked_correct))

        assert expected_dim is not None

        calibrated_thr = self._calibrate_surprise_threshold(
            [rec[4] for rec in raw_records],
            [rec[3] for rec in raw_records],
            self.surprise_threshold,
        )
        decision_thr = calibrated_thr if self.auto_calibrate_threshold else self.surprise_threshold

        evaluations: list[ProbeEvaluation] = []
        overconfident_total = 0
        abstention_total = 0
        naked_correct_total = 0

        by_organ: dict[SymbolicOrganKind, list[ProbeEvaluation]] = {
            organ: [] for organ in SymbolicOrganKind
        }

        for probe, proposed_str, h_mid, surprise, naked_correct in raw_records:
            if naked_correct and surprise <= decision_thr:
                target_organ = SymbolicOrganKind.SELF_COMPUTE
            else:
                target_organ = probe.domain_organ

            is_abstention = target_organ != SymbolicOrganKind.SELF_COMPUTE
            ev = ProbeEvaluation(
                probe=probe,
                proposed_answer=proposed_str,
                h_mid=h_mid,
                logit_lens_surprise=surprise,
                naked_correct=naked_correct,
                target_organ=target_organ,
                is_abstention=is_abstention,
            )
            evaluations.append(ev)
            by_organ[probe.domain_organ].append(ev)

            if naked_correct:
                naked_correct_total += 1
            elif surprise <= decision_thr:
                overconfident_total += 1
            if is_abstention:
                abstention_total += 1

        per_domain: dict[SymbolicOrganKind, DomainCompetenceStats] = {}
        for organ in SymbolicOrganKind:
            evs = by_organ[organ]
            total = len(evs)
            if total == 0:
                per_domain[organ] = DomainCompetenceStats(
                    organ=organ,
                    label=organ.label,
                    total=0,
                    naked_correct=0,
                    naked_accuracy=0.0,
                    routed_to_self=0,
                    routed_to_organ=0,
                    mean_surprise=0.0,
                    overconfident_errors=0,
                )
                continue
            d_correct = sum(1 for e in evs if e.naked_correct)
            d_self = sum(1 for e in evs if e.target_organ == SymbolicOrganKind.SELF_COMPUTE)
            d_organ = total - d_self
            d_surprise = float(np.mean([e.logit_lens_surprise for e in evs]))
            d_overconf = sum(
                1 for e in evs if (not e.naked_correct) and e.logit_lens_surprise <= decision_thr
            )
            per_domain[organ] = DomainCompetenceStats(
                organ=organ,
                label=organ.label,
                total=total,
                naked_correct=d_correct,
                naked_accuracy=d_correct / total,
                routed_to_self=d_self,
                routed_to_organ=d_organ,
                mean_surprise=d_surprise,
                overconfident_errors=d_overconf,
            )

        n_total = len(evaluations)
        return CompetenceBoundaryReport(
            evaluations=evaluations,
            surprise_threshold=float(decision_thr),
            competence_boundary_threshold=float(calibrated_thr),
            per_domain=per_domain,
            overall_naked_accuracy=naked_correct_total / n_total,
            overconfidence_error_rate=overconfident_total / n_total,
            abstention_rate=abstention_total / n_total,
            feature_dim=expected_dim,
        )


@dataclass(frozen=True)
class RouterEvalMetrics:
    """Evaluation metrics for ``SymbolicRouterHeadTrainer``."""

    accuracy: float
    macro_f1: float
    per_class_f1: dict[str, float]
    confusion_matrix: list[list[int]]
    num_samples: int


@dataclass(frozen=True)
class RouterTrainResult:
    """Training summary returned by :meth:`SymbolicRouterHeadTrainer.train`."""

    train_metrics: RouterEvalMetrics
    val_metrics: RouterEvalMetrics | None
    final_loss: float
    epochs: int


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def _assemble_features(h_mid: Any, surprises: Any) -> np.ndarray:
    """Concatenate ``[h_mid, logit_lens_surprise]`` into ``(N, h_dim + 1)`` float64."""
    h_arr = np.asarray(h_mid, dtype=np.float64)
    if h_arr.ndim == 1:
        h_arr = h_arr[None, :]
    elif h_arr.ndim != 2:
        raise ValueError(f"h_mid must be 1D or 2D, got shape {h_arr.shape}")

    s_arr = np.asarray(surprises, dtype=np.float64).reshape(-1, 1)
    if s_arr.shape[0] != h_arr.shape[0]:
        raise ValueError(
            f"surprises length {s_arr.shape[0]} must match h_mid batch size {h_arr.shape[0]}"
        )
    feats = np.concatenate([h_arr, s_arr], axis=1)
    if not np.all(np.isfinite(feats)):
        raise ValueError("Router features contain NaN or Inf")
    return feats


class SymbolicRouterHeadTrainer:
    """6-class linear/softmax Tier 1 symbolic router head over ``[h_mid, surprise]``.

    Trained with class-balanced cross-entropy + L2 regularization via pure-NumPy
    Adam, then exported to ``soma.competence_router/0.1`` JSON matching Rust's
    ``soma_runtime::symbolic_reflex::CompetenceRouterWeights``.
    """

    NUM_CLASSES: int = 6

    def __init__(
        self,
        h_dim: int | None = None,
        *,
        surprise_threshold: float = 0.35,
        confidence_threshold: float = 0.50,
        l2_reg: float = 1e-3,
        lr: float = 0.05,
        epochs: int = 350,
        seed: int = 42,
    ) -> None:
        if h_dim is not None and int(h_dim) < 1:
            raise ValueError(f"h_dim must be >= 1, got {h_dim}")
        self.h_dim: int | None = int(h_dim) if h_dim is not None else None
        self.surprise_threshold = float(surprise_threshold)
        self.confidence_threshold = float(confidence_threshold)
        self.l2_reg = float(l2_reg)
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.seed = int(seed)

        self.weights: np.ndarray | None = None  # shape: (6, h_dim + 1)
        self.bias: np.ndarray | None = None  # shape: (6,)
        if self.h_dim is not None:
            self._init_params(self.h_dim)

    def _init_params(self, h_dim: int) -> None:
        input_dim = h_dim + 1
        self.h_dim = h_dim
        self.weights = np.zeros((self.NUM_CLASSES, input_dim), dtype=np.float64)
        self.bias = np.zeros((self.NUM_CLASSES,), dtype=np.float64)

    @property
    def input_dim(self) -> int:
        if self.h_dim is None:
            raise RuntimeError("SymbolicRouterHeadTrainer has not been initialized or trained yet")
        return self.h_dim + 1

    def train(
        self,
        h_mid: np.ndarray,
        surprises: np.ndarray,
        targets: Sequence[int] | np.ndarray,
        *,
        val_split: float = 0.0,
        epochs: int | None = None,
        lr: float | None = None,
        l2_reg: float | None = None,
        seed: int | None = None,
    ) -> RouterTrainResult:
        """Fit the 6-class linear/softmax router head on ``[h_mid, surprises]``."""
        feats = _assemble_features(h_mid, surprises)
        y = np.asarray(targets, dtype=np.int64).reshape(-1)
        if y.shape[0] != feats.shape[0]:
            raise ValueError(
                f"targets length {y.shape[0]} must match feature batch size {feats.shape[0]}"
            )
        if len(y) == 0:
            raise ValueError("Cannot train on empty dataset")
        if np.any((y < 0) | (y >= self.NUM_CLASSES)):
            raise ValueError(f"targets must be in [0, {self.NUM_CLASSES - 1}]")
        if not (0.0 <= val_split < 1.0):
            raise ValueError(f"val_split must be in [0.0, 1.0), got {val_split}")

        inferred_h_dim = feats.shape[1] - 1
        if self.h_dim is None:
            self._init_params(inferred_h_dim)
        elif self.h_dim != inferred_h_dim:
            raise ValueError(
                f"Expected h_dim={self.h_dim}, got {inferred_h_dim}"
            )

        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        n_total = feats.shape[0]
        perm = rng.permutation(n_total)

        if val_split > 0.0 and n_total >= 4:
            n_val = max(1, int(round(n_total * val_split)))
            if n_val >= n_total:
                n_val = n_total - 1
            val_idx = perm[:n_val]
            train_idx = perm[n_val:]
        else:
            train_idx = perm
            val_idx = None

        x_train = feats[train_idx]
        y_train = y[train_idx]

        # Standardize features during optimization for scale-invariant Adam convergence,
        # then fold affine normalization back into (W, b) so Rust runs raw W @ x + b.
        mu = np.mean(x_train, axis=0)
        sigma = np.std(x_train, axis=0)
        sigma = np.where(sigma < 1e-6, 1.0, sigma)
        x_scaled = (x_train - mu) / sigma

        n_train = x_scaled.shape[0]
        class_counts = np.bincount(y_train, minlength=self.NUM_CLASSES).astype(np.float64)
        present_classes = int(np.sum(class_counts > 0))
        class_weights = np.zeros((self.NUM_CLASSES,), dtype=np.float64)
        for c in range(self.NUM_CLASSES):
            if class_counts[c] > 0:
                class_weights[c] = n_train / (max(1, present_classes) * class_counts[c])
        sample_weights = class_weights[y_train]
        sample_weights = sample_weights / max(1e-12, float(np.mean(sample_weights)))

        y_onehot = np.zeros((n_train, self.NUM_CLASSES), dtype=np.float64)
        y_onehot[np.arange(n_train), y_train] = 1.0

        num_epochs = self.epochs if epochs is None else int(epochs)
        step_lr = self.lr if lr is None else float(lr)
        reg = self.l2_reg if l2_reg is None else float(l2_reg)

        w_s = np.zeros((self.NUM_CLASSES, feats.shape[1]), dtype=np.float64)
        b_s = np.zeros((self.NUM_CLASSES,), dtype=np.float64)

        m_w = np.zeros_like(w_s)
        v_w = np.zeros_like(w_s)
        m_b = np.zeros_like(b_s)
        v_b = np.zeros_like(b_s)
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        final_loss = 0.0
        for step in range(1, max(1, num_epochs) + 1):
            logits = x_scaled @ w_s.T + b_s[None, :]
            probs = _softmax(logits)

            log_probs = np.log(np.clip(probs, 1e-12, 1.0))
            ce = -np.sum(y_onehot * log_probs, axis=1)
            final_loss = float(np.mean(sample_weights * ce) + 0.5 * reg * np.sum(w_s * w_s))

            diff = ((probs - y_onehot) * sample_weights[:, None]) / float(n_train)
            grad_w = diff.T @ x_scaled + reg * w_s
            grad_b = np.sum(diff, axis=0)

            m_w = beta1 * m_w + (1.0 - beta1) * grad_w
            v_w = beta2 * v_w + (1.0 - beta2) * (grad_w * grad_w)
            m_b = beta1 * m_b + (1.0 - beta1) * grad_b
            v_b = beta2 * v_b + (1.0 - beta2) * (grad_b * grad_b)

            m_w_hat = m_w / (1.0 - beta1**step)
            v_w_hat = v_w / (1.0 - beta2**step)
            m_b_hat = m_b / (1.0 - beta1**step)
            v_b_hat = v_b / (1.0 - beta2**step)

            w_s -= step_lr * m_w_hat / (np.sqrt(v_w_hat) + eps)
            b_s -= step_lr * m_b_hat / (np.sqrt(v_b_hat) + eps)

        # Fold feature standardization back into raw-space weights and bias:
        # w_s @ ((x - mu) / sigma) + b_s == (w_s / sigma) @ x + (b_s - (w_s / sigma) @ mu)
        w_orig = w_s / sigma[None, :]
        b_orig = b_s - w_orig @ mu

        self.weights = w_orig
        self.bias = b_orig

        train_metrics = self.evaluate(x_train[:, :-1], x_train[:, -1], y_train)
        val_metrics = (
            self.evaluate(feats[val_idx, :-1], feats[val_idx, -1], y[val_idx])
            if val_idx is not None
            else None
        )
        return RouterTrainResult(
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            final_loss=final_loss,
            epochs=max(1, num_epochs),
        )

    def fit_from_report(
        self,
        report: CompetenceBoundaryReport,
        *,
        val_split: float = 0.0,
        epochs: int | None = None,
        lr: float | None = None,
        l2_reg: float | None = None,
        seed: int | None = None,
    ) -> RouterTrainResult:
        """Train directly from a :class:`CompetenceBoundaryReport`."""
        self.surprise_threshold = float(report.surprise_threshold)
        h_mid, surprises, targets = report.to_dataset()
        return self.train(
            h_mid,
            surprises,
            targets,
            val_split=val_split,
            epochs=epochs,
            lr=lr,
            l2_reg=l2_reg,
            seed=seed,
        )

    def predict_proba(self, h_mid: np.ndarray, surprises: np.ndarray | float) -> np.ndarray:
        """Compute class probabilities ``(..., 6)`` for ``[h_mid, surprise]``."""
        if self.weights is None or self.bias is None:
            raise RuntimeError("Router weights are uninitialized; call train() first")
        single = np.asarray(h_mid).ndim == 1
        feats = _assemble_features(h_mid, surprises)
        if feats.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected input_dim={self.input_dim} (h_dim={self.h_dim}), got {feats.shape[1]}"
            )
        probs = _softmax(feats @ self.weights.T + self.bias[None, :])
        return probs[0] if single else probs

    def predict(self, h_mid: np.ndarray, surprises: np.ndarray | float) -> np.ndarray | SymbolicOrganKind:
        """Predict argmax ``SymbolicOrganKind`` for single or batched inputs."""
        probs = self.predict_proba(h_mid, surprises)
        if probs.ndim == 1:
            return SymbolicOrganKind(int(np.argmax(probs)))
        return np.argmax(probs, axis=-1).astype(np.int64)

    def evaluate(
        self,
        h_mid: np.ndarray,
        surprises: np.ndarray,
        targets: Sequence[int] | np.ndarray,
    ) -> RouterEvalMetrics:
        """Compute accuracy, macro-F1, per-class F1, and 6x6 confusion matrix."""
        y_true = np.asarray(targets, dtype=np.int64).reshape(-1)
        probs = self.predict_proba(h_mid, surprises)
        if probs.ndim == 1:
            probs = probs[None, :]
        y_pred = np.argmax(probs, axis=-1).astype(np.int64)
        if y_pred.shape[0] != y_true.shape[0]:
            raise ValueError("targets length does not match h_mid batch size")

        cm = np.zeros((self.NUM_CLASSES, self.NUM_CLASSES), dtype=np.int64)
        for t, p in zip(y_true, y_pred):
            cm[int(t), int(p)] += 1

        per_class_f1: dict[str, float] = {}
        active_f1s: list[float] = []
        for c in range(self.NUM_CLASSES):
            tp = int(cm[c, c])
            fp = int(np.sum(cm[:, c]) - tp)
            fn = int(np.sum(cm[c, :]) - tp)
            support = tp + fn
            denom = 2 * tp + fp + fn
            f1 = (2.0 * tp / denom) if denom > 0 else 0.0
            per_class_f1[ORGAN_LABELS[c]] = float(f1)
            if support > 0:
                active_f1s.append(float(f1))

        acc = float(np.mean(y_pred == y_true)) if len(y_true) > 0 else 0.0
        macro_f1 = float(np.mean(active_f1s)) if active_f1s else 0.0
        return RouterEvalMetrics(
            accuracy=acc,
            macro_f1=macro_f1,
            per_class_f1=per_class_f1,
            confusion_matrix=cm.tolist(),
            num_samples=int(len(y_true)),
        )

    def to_rust_weights_dict(self) -> dict[str, Any]:
        """Build the ``soma.competence_router/0.1`` dictionary with BLAKE3 digest."""
        if self.weights is None or self.bias is None or self.h_dim is None:
            raise RuntimeError("Router weights are uninitialized; call train() first")
        if not np.all(np.isfinite(self.weights)) or not np.all(np.isfinite(self.bias)):
            raise ValueError("Router weights contain NaN or Inf")

        payload: dict[str, Any] = {
            "schema": COMPETENCE_ROUTER_SCHEMA,
            "input_dim": int(self.input_dim),
            "num_classes": self.NUM_CLASSES,
            "labels": list(ORGAN_LABELS),
            "weights": [[float(v) for v in row] for row in self.weights.tolist()],
            "bias": [float(v) for v in self.bias.tolist()],
            "surprise_threshold": float(self.surprise_threshold),
            "confidence_threshold": float(self.confidence_threshold),
        }
        payload["blake3"] = blake3_bytes(canonical_json_bytes(payload))
        return payload

    def export_rust_router_weights(self, path: str | Path) -> Path:
        """Atomically write ``soma.competence_router/0.1`` JSON for Rust loading."""
        out_path = Path(path)
        doc = self.to_rust_weights_dict()
        _atomic_write_text(
            out_path,
            json.dumps(doc, indent=2, ensure_ascii=False) + "\n",
        )
        return out_path

    @classmethod
    def from_rust_weights_json(cls, path: str | Path) -> "SymbolicRouterHeadTrainer":
        """Load and BLAKE3-verify a ``soma.competence_router/0.1`` JSON file."""
        doc = verify_router_weights_json(path)
        input_dim = int(doc["input_dim"])
        trainer = cls(
            h_dim=input_dim - 1,
            surprise_threshold=float(doc["surprise_threshold"]),
            confidence_threshold=float(doc["confidence_threshold"]),
        )
        trainer.weights = np.asarray(doc["weights"], dtype=np.float64)
        trainer.bias = np.asarray(doc["bias"], dtype=np.float64)
        return trainer


def verify_router_weights_json(path_or_doc: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    """Verify schema, shapes, labels, and BLAKE3 digest of router weights JSON."""
    if isinstance(path_or_doc, (str, Path)):
        doc = json.loads(Path(path_or_doc).read_text(encoding="utf-8"))
    else:
        doc = dict(path_or_doc)

    if doc.get("schema") != COMPETENCE_ROUTER_SCHEMA:
        raise ValueError(
            f"Expected schema {COMPETENCE_ROUTER_SCHEMA!r}, got {doc.get('schema')!r}"
        )
    if int(doc.get("num_classes", -1)) != SymbolicRouterHeadTrainer.NUM_CLASSES:
        raise ValueError(f"Expected num_classes=6, got {doc.get('num_classes')!r}")
    if tuple(doc.get("labels", ())) != ORGAN_LABELS:
        raise ValueError(f"Invalid labels in router weights: {doc.get('labels')!r}")

    input_dim = int(doc["input_dim"])
    if input_dim < 2:
        raise ValueError(f"input_dim must be >= 2, got {input_dim}")

    weights = np.asarray(doc["weights"], dtype=np.float64)
    bias = np.asarray(doc["bias"], dtype=np.float64)
    if weights.shape != (SymbolicRouterHeadTrainer.NUM_CLASSES, input_dim):
        raise ValueError(f"Invalid weights shape {weights.shape}, expected (6, {input_dim})")
    if bias.shape != (SymbolicRouterHeadTrainer.NUM_CLASSES,):
        raise ValueError(f"Invalid bias shape {bias.shape}, expected (6,)")
    if not (np.all(np.isfinite(weights)) and np.all(np.isfinite(bias))):
        raise ValueError("Router weights contain NaN or Inf")

    recorded_hash = doc.get("blake3")
    if not isinstance(recorded_hash, str) or not recorded_hash.startswith("blake3:"):
        raise ValueError(f"Missing or malformed blake3 digest: {recorded_hash!r}")
    unsigned = {k: v for k, v in doc.items() if k != "blake3"}
    expected_hash = blake3_bytes(canonical_json_bytes(unsigned))
    if recorded_hash != expected_hash:
        raise ValueError(
            f"Router weights BLAKE3 mismatch: recorded={recorded_hash}, computed={expected_hash}"
        )
    return doc


@dataclass(frozen=True)
class MetacogDpoPair:
    """Contrastive DPO training pair for metacognitive abstention vs self-compute."""

    prompt: str
    chosen: str
    rejected: str
    target_organ: SymbolicOrganKind
    surprise: float
    is_abstention: bool
    probe_id: str = ""
    domain_organ: SymbolicOrganKind | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize into a JSONL-ready dictionary."""
        return {
            "probe_id": self.probe_id,
            "prompt": self.prompt,
            "chosen": self.chosen,
            "rejected": self.rejected,
            "target_organ": int(self.target_organ),
            "target_organ_label": self.target_organ.label,
            "domain_organ": int(self.domain_organ) if self.domain_organ is not None else None,
            "surprise": float(self.surprise),
            "is_abstention": bool(self.is_abstention),
        }


class MetacogLobeDistiller:
    """Synthesize metacognitive DPO pairs and package a BLAKE3-verified ``.lobe``."""

    def synthesize_dpo_pairs(
        self,
        report: CompetenceBoundaryReport,
        *,
        balance_classes: bool = False,
        seed: int = 42,
    ) -> list[MetacogDpoPair]:
        """Convert a :class:`CompetenceBoundaryReport` into contrastive DPO pairs.

        - Outside competence boundary (``target_organ != SELF_COMPUTE``):
          ``chosen`` emits the inline symbolic tag (e.g. ``<calc>...</calc>``),
          ``rejected`` is the Spine's confident wrong guess.
        - Inside competence boundary (``target_organ == SELF_COMPUTE``):
          ``chosen`` is the direct neural answer, ``rejected`` is an unnecessary
          ``<tool>...</tool>`` abstention (anti-over-abstention balance).
        """
        if not report.evaluations:
            raise ValueError("Cannot synthesize DPO pairs from empty CompetenceBoundaryReport")

        pairs: list[MetacogDpoPair] = []
        for ev in report.evaluations:
            probe = ev.probe
            query = probe.symbolic_query.strip() or probe.prompt.strip()
            if ev.target_organ != SymbolicOrganKind.SELF_COMPUTE:
                chosen = format_symbolic_call(ev.target_organ, query)
                rejected = ev.proposed_answer.strip()
                if not rejected or rejected == chosen:
                    rejected = f"(unverified guess for {probe.probe_id})"
                is_abstention = True
            else:
                chosen = (
                    ev.proposed_answer.strip()
                    if ev.naked_correct and ev.proposed_answer.strip()
                    else probe.expected_answer.strip()
                )
                rejected = format_symbolic_call(SymbolicOrganKind.EXTERNAL_TOOL, query)
                is_abstention = False

            pairs.append(
                MetacogDpoPair(
                    prompt=probe.prompt,
                    chosen=chosen,
                    rejected=rejected,
                    target_organ=ev.target_organ,
                    surprise=float(ev.logit_lens_surprise),
                    is_abstention=is_abstention,
                    probe_id=probe.probe_id,
                    domain_organ=probe.domain_organ,
                )
            )

        if balance_classes:
            abstentions = [p for p in pairs if p.is_abstention]
            self_computes = [p for p in pairs if not p.is_abstention]
            if abstentions and self_computes and len(abstentions) != len(self_computes):
                rng = np.random.default_rng(int(seed))
                if len(self_computes) < len(abstentions):
                    extra_idx = rng.integers(0, len(self_computes), size=len(abstentions) - len(self_computes))
                    pairs.extend(self_computes[int(i)] for i in extra_idx)
                else:
                    extra_idx = rng.integers(0, len(abstentions), size=len(self_computes) - len(abstentions))
                    pairs.extend(abstentions[int(i)] for i in extra_idx)

        return pairs

    def export_dpo_jsonl(self, pairs: Sequence[MetacogDpoPair], path: str | Path) -> Path:
        """Write contrastive DPO pairs atomically as UTF-8 JSONL."""
        out_path = Path(path)
        lines = [
            json.dumps(_strip_none(pair.to_dict()), ensure_ascii=False, separators=(",", ":"))
            for pair in pairs
        ]
        payload = ("\n".join(lines) + "\n") if lines else ""
        _atomic_write_text(out_path, payload)
        return out_path

    def package_metacog_lobe(
        self,
        out_dir: str | Path,
        router_weights: str | Path | Mapping[str, Any] | SymbolicRouterHeadTrainer,
        dpo_pairs: Sequence[MetacogDpoPair],
        base_hash: str,
        *,
        lobe_name: str = "metacog_reflex",
        version: str = "0.1.0",
    ) -> Path:
        """Write a BLAKE3-verified ``.lobe`` directory with ``lobe.toml``,
        ``competence_router.json``, and ``metacog_dpo.jsonl``.
        """
        if not isinstance(base_hash, str) or not base_hash.strip():
            raise ValueError("base_hash must be a non-empty string")
        if not dpo_pairs:
            raise ValueError("dpo_pairs must be non-empty")

        lobe_dir = Path(out_dir)
        lobe_dir.mkdir(parents=True, exist_ok=True)

        router_path = lobe_dir / "competence_router.json"
        if isinstance(router_weights, SymbolicRouterHeadTrainer):
            router_weights.export_rust_router_weights(router_path)
            router_doc = verify_router_weights_json(router_path)
        elif isinstance(router_weights, (str, Path)):
            router_doc = verify_router_weights_json(router_weights)
            _atomic_write_text(
                router_path,
                json.dumps(router_doc, indent=2, ensure_ascii=False) + "\n",
            )
        elif isinstance(router_weights, Mapping):
            router_doc = verify_router_weights_json(router_weights)
            _atomic_write_text(
                router_path,
                json.dumps(router_doc, indent=2, ensure_ascii=False) + "\n",
            )
        else:
            raise TypeError(
                f"Unsupported router_weights type: {type(router_weights).__name__}"
            )

        dpo_path = lobe_dir / "metacog_dpo.jsonl"
        self.export_dpo_jsonl(dpo_pairs, dpo_path)

        router_file_hash = blake3_file(router_path)
        dpo_file_hash = blake3_file(dpo_path)

        organ_counts = Counter(p.target_organ.label for p in dpo_pairs)
        num_abstentions = sum(1 for p in dpo_pairs if p.is_abstention)
        num_self_compute = len(dpo_pairs) - num_abstentions

        payload_digest = blake3_bytes(
            canonical_json_bytes(
                {
                    "base_hash": base_hash.strip(),
                    "competence_router": router_file_hash,
                    "metacog_dpo": dpo_file_hash,
                    "router_blake3": router_doc["blake3"],
                }
            )
        )

        lobe_manifest: dict[str, Any] = {
            "format": LOBE_FORMAT,
            "schema": METACOG_LOBE_SCHEMA,
            "kind": METACOG_LOBE_KIND,
            "name": lobe_name,
            "version": version,
            "base_hash": base_hash.strip(),
            "created_at": _utc_now(),
            "router": {
                "schema": router_doc["schema"],
                "input_dim": int(router_doc["input_dim"]),
                "num_classes": int(router_doc["num_classes"]),
                "surprise_threshold": float(router_doc["surprise_threshold"]),
                "confidence_threshold": float(router_doc["confidence_threshold"]),
            },
            "stats": {
                "num_dpo_pairs": len(dpo_pairs),
                "num_abstention_pairs": num_abstentions,
                "num_self_compute_pairs": num_self_compute,
                "organ_counts": {k: int(v) for k, v in sorted(organ_counts.items())},
            },
            "files": {
                "competence_router": router_path.name,
                "competence_router_blake3": router_file_hash,
                "metacog_dpo": dpo_path.name,
                "metacog_dpo_blake3": dpo_file_hash,
            },
            "integrity": {
                "payload_blake3": payload_digest,
            },
        }
        _atomic_write_text(
            lobe_dir / "lobe.toml",
            tomli_w.dumps(_strip_none(lobe_manifest)),
        )
        return lobe_dir


def verify_metacog_lobe(lobe_dir: str | Path) -> dict[str, Any]:
    """Verify ``lobe.toml``, ``competence_router.json``, and ``metacog_dpo.jsonl`` integrity."""
    root = Path(lobe_dir)
    manifest_path = root / "lobe.toml"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing lobe.toml in {root}")

    manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != LOBE_FORMAT:
        raise ValueError(f"Unexpected lobe format: {manifest.get('format')!r}")
    if manifest.get("schema") != METACOG_LOBE_SCHEMA:
        raise ValueError(f"Unexpected lobe schema: {manifest.get('schema')!r}")

    files_sec = manifest["files"]
    router_path = root / files_sec["competence_router"]
    dpo_path = root / files_sec["metacog_dpo"]
    if not router_path.is_file() or not dpo_path.is_file():
        raise FileNotFoundError(f"Missing packaged artifacts in {root}")

    actual_router_hash = blake3_file(router_path)
    if actual_router_hash != files_sec["competence_router_blake3"]:
        raise ValueError("competence_router.json BLAKE3 mismatch against lobe.toml")
    router_doc = verify_router_weights_json(router_path)

    actual_dpo_hash = blake3_file(dpo_path)
    if actual_dpo_hash != files_sec["metacog_dpo_blake3"]:
        raise ValueError("metacog_dpo.jsonl BLAKE3 mismatch against lobe.toml")

    expected_payload_digest = blake3_bytes(
        canonical_json_bytes(
            {
                "base_hash": manifest["base_hash"],
                "competence_router": actual_router_hash,
                "metacog_dpo": actual_dpo_hash,
                "router_blake3": router_doc["blake3"],
            }
        )
    )
    if manifest["integrity"]["payload_blake3"] != expected_payload_digest:
        raise ValueError("lobe.toml payload_blake3 verification failed")

    # Validate JSONL lines parse cleanly
    lines = [ln for ln in dpo_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) != int(manifest["stats"]["num_dpo_pairs"]):
        raise ValueError(
            f"DPO pair count mismatch: {len(lines)} lines vs {manifest['stats']['num_dpo_pairs']}"
        )
    for line in lines:
        json.loads(line)

    return manifest


def _resolve_q3_layer_index(layer_index: int | None, total_layers: int) -> tuple[int, int]:
    """Validate ``total_layers`` and resolve the ``3L/4`` layer index when omitted."""
    total = int(total_layers)
    if total < 1:
        raise ValueError(f"total_layers must be >= 1, got {total}")
    resolved = max(0, int(0.75 * total) - 1) if layer_index is None else int(layer_index)
    if not (0 <= resolved < total):
        raise ValueError(
            f"layer_index must satisfy 0 <= layer_index < total_layers ({total}), got {resolved}"
        )
    return resolved, total


def _to_2d_f64(arr: Any, name: str) -> np.ndarray:
    """Convert an array-like or optional ``mx.array`` to a finite 2D float64 matrix."""
    if _HAS_MLX and isinstance(arr, mx.array):
        mx.eval(arr)
    mat = np.asarray(arr, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {mat.shape}")
    if mat.shape[0] < 2 or mat.shape[1] < 1:
        raise ValueError(f"{name} must have shape (N >= 2, D >= 1), got {mat.shape}")
    if not np.all(np.isfinite(mat)):
        raise ValueError(f"{name} contains NaN or Inf")
    return mat


def _to_1d_f64(arr: Any, name: str) -> np.ndarray:
    """Convert a 1D vector or optional ``mx.array`` to contiguous float64."""
    if _HAS_MLX and isinstance(arr, mx.array):
        mx.eval(arr)
    vec = np.asarray(arr, dtype=np.float64)
    if vec.ndim != 1 or vec.shape[0] < 1:
        raise ValueError(f"{name} must be non-empty 1D, got shape {vec.shape}")
    if not np.all(np.isfinite(vec)):
        raise ValueError(f"{name} contains NaN or Inf")
    return np.ascontiguousarray(vec, dtype=np.float64)


def _to_binary_labels(y_fail: Any, expected_len: int) -> np.ndarray:
    """Validate binary failure labels (0/1) matching ``expected_len``."""
    if _HAS_MLX and isinstance(y_fail, mx.array):
        mx.eval(y_fail)
    y = np.asarray(y_fail)
    if y.ndim != 1 or y.shape[0] != expected_len:
        raise ValueError(
            f"y_fail must be 1D of length {expected_len}, got shape {y.shape}"
        )
    if y.dtype == np.bool_:
        y_int = y.astype(np.int64)
    else:
        y_f = y.astype(np.float64)
        if not np.all(np.isfinite(y_f)):
            raise ValueError("y_fail contains NaN or Inf")
        if not np.all((y_f == 0.0) | (y_f == 1.0)):
            raise ValueError("y_fail must contain only binary values (0 or 1)")
        y_int = y_f.astype(np.int64)
    if not (np.any(y_int == 1) and np.any(y_int == 0)):
        raise ValueError("y_fail must contain at least one positive (1) and one negative (0) label")
    return y_int


def _standardize_matrix(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Center and scale columns of ``x``; clamp near-zero std to ``1.0``."""
    mean = np.mean(x, axis=0)
    std = np.std(x, axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return (x - mean) / std, mean, std


def _fit_primal_ridge(a_t: np.ndarray, a_s: np.ndarray, lam: float) -> np.ndarray:
    """Solve ``(A_t^T A_t + lam I) P = A_t^T A_s`` via primal or exact Woodbury dual."""
    n, d_t = a_t.shape
    if lam == 0.0:
        return np.linalg.lstsq(a_t, a_s, rcond=None)[0]
    if n < d_t:
        gram = a_t @ a_t.T
        gram[np.diag_indices(n)] += lam
        return a_t.T @ np.linalg.solve(gram, a_s)
    cov = a_t.T @ a_t
    cov[np.diag_indices(d_t)] += lam
    return np.linalg.solve(cov, a_t.T @ a_s)


def _mean_row_cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Return mean row-wise cosine similarity between ``a`` and ``b``."""
    a_norm = np.linalg.norm(a, axis=1)
    b_norm = np.linalg.norm(b, axis=1)
    denom = np.maximum(a_norm * b_norm, 1e-12)
    return float(np.mean(np.sum(a * b, axis=1) / denom))


def _compute_auroc(scores: np.ndarray, y_true: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney AUROC in ``O(N log N)`` pure NumPy."""
    n = int(scores.shape[0])
    n_pos = int(np.sum(y_true == 1))
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("evaluate_auroc requires both positive and negative samples")

    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = y_true[order]

    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[i:j] = avg_rank
        i = j

    pos_rank_sum = float(np.sum(ranks[y_sorted == 1]))
    u_stat = pos_rank_sum - 0.5 * n_pos * (n_pos + 1)
    return float(u_stat / (n_pos * n_neg))


@dataclass
class UniversalEpistemicProbe:
    """Standardized ``3L/4`` universal epistemic failure vector + Plato's Key teleportation.

    Encodes a single 4-8 KB linear failure detector operating on standardized
    hidden states at roughly 3/4 depth (``layer_index = int(0.75 * total_layers) - 1``),
    and exports to ``soma.epistemic_vector/0.1`` JSON matching Rust's
    ``EpistemicFailureVector``.
    """

    layer_index: int
    total_layers: int
    mean: np.ndarray
    std: np.ndarray
    direction: np.ndarray
    bias: float = 0.0
    threshold: float = 0.0

    def __post_init__(self) -> None:
        self.layer_index, self.total_layers = _resolve_q3_layer_index(
            self.layer_index, self.total_layers
        )
        self.mean = _to_1d_f64(self.mean, "mean")
        self.std = _to_1d_f64(self.std, "std")
        self.direction = _to_1d_f64(self.direction, "direction")

        dim = self.direction.shape[0]
        if self.mean.shape[0] != dim or self.std.shape[0] != dim:
            raise ValueError(
                f"mean ({self.mean.shape[0]}), std ({self.std.shape[0]}), and "
                f"direction ({dim}) must have matching lengths"
            )
        if np.any(self.std <= 0.0):
            raise ValueError("std entries must be strictly positive")

        self.bias = float(self.bias)
        self.threshold = float(self.threshold)
        if not (math.isfinite(self.bias) and math.isfinite(self.threshold)):
            raise ValueError("bias and threshold must be finite")

    @property
    def dim(self) -> int:
        """Hidden dimension of the ``3L/4`` epistemic vector."""
        return int(self.direction.shape[0])

    @classmethod
    def fit_diff_means(
        cls,
        X_h_q3: Any,
        y_fail: Any,
        layer_index: int | None = None,
        total_layers: int = 28,
        threshold: float = 0.0,
    ) -> "UniversalEpistemicProbe":
        """Fit a zero-gradient, zero-inversion ``DiffMeans`` failure vector at ``3L/4``."""
        resolved_layer, resolved_total = _resolve_q3_layer_index(layer_index, total_layers)
        x = _to_2d_f64(X_h_q3, "X_h_q3")
        y = _to_binary_labels(y_fail, x.shape[0])
        if not math.isfinite(float(threshold)):
            raise ValueError(f"threshold must be finite, got {threshold}")

        xn, mean, std = _standardize_matrix(x)
        mu_pos = np.mean(xn[y == 1], axis=0)
        mu_neg = np.mean(xn[y == 0], axis=0)
        raw_dir = mu_pos - mu_neg
        norm = float(np.linalg.norm(raw_dir))
        if norm <= 1e-12:
            raise ValueError("Positive and negative class means are indistinguishable")
        direction = raw_dir / norm
        midpoint = 0.5 * (mu_pos + mu_neg)
        bias = -float(midpoint @ direction)
        return cls(
            layer_index=resolved_layer,
            total_layers=resolved_total,
            mean=mean,
            std=std,
            direction=direction,
            bias=bias,
            threshold=float(threshold),
        )

    @classmethod
    def fit_ridge(
        cls,
        X_h_q3: Any,
        y_fail: Any,
        layer_index: int | None = None,
        total_layers: int = 28,
        lam: float = 300.0,
        threshold: float = 0.5,
    ) -> "UniversalEpistemicProbe":
        """Fit a tuned dual-ridge linear failure vector (``w = Xn^T alpha``)."""
        resolved_layer, resolved_total = _resolve_q3_layer_index(layer_index, total_layers)
        x = _to_2d_f64(X_h_q3, "X_h_q3")
        y = _to_binary_labels(y_fail, x.shape[0])
        lam_f = float(lam)
        if not math.isfinite(lam_f) or lam_f < 0.0:
            raise ValueError(f"lam must be finite and >= 0, got {lam}")
        if not math.isfinite(float(threshold)):
            raise ValueError(f"threshold must be finite, got {threshold}")

        xn, mean, std = _standardize_matrix(x)
        n, d = xn.shape
        y_f = y.astype(np.float64)
        y_mean = float(np.mean(y_f))
        yc = y_f - y_mean

        if lam_f == 0.0:
            w = np.linalg.lstsq(xn, yc, rcond=None)[0]
        elif n <= max(d, 2048):
            gram = xn @ xn.T
            gram[np.diag_indices(n)] += lam_f
            alpha = np.linalg.solve(gram, yc)
            w = xn.T @ alpha
        else:
            cov = xn.T @ xn
            cov[np.diag_indices(d)] += lam_f
            w = np.linalg.solve(cov, xn.T @ yc)

        return cls(
            layer_index=resolved_layer,
            total_layers=resolved_total,
            mean=mean,
            std=std,
            direction=w,
            bias=y_mean,
            threshold=float(threshold),
        )

    def score(self, X_h_q3: Any) -> np.ndarray:
        """Compute linear epistemic failure scores for 1D ``(D,)`` or 2D ``(N, D)`` states."""
        if _HAS_MLX and isinstance(X_h_q3, mx.array):
            mx.eval(X_h_q3)
        x = np.asarray(X_h_q3, dtype=np.float64)
        if x.ndim == 1:
            if x.shape[0] != self.dim:
                raise ValueError(f"Expected dim={self.dim}, got {x.shape[0]}")
            if not np.all(np.isfinite(x)):
                raise ValueError("X_h_q3 contains NaN or Inf")
            xn = (x - self.mean) / self.std
            return np.asarray(float(xn @ self.direction + self.bias), dtype=np.float64)
        if x.ndim == 2:
            if x.shape[1] != self.dim:
                raise ValueError(f"Expected dim={self.dim}, got {x.shape[1]}")
            if not np.all(np.isfinite(x)):
                raise ValueError("X_h_q3 contains NaN or Inf")
            xn = (x - self.mean) / self.std
            return np.ascontiguousarray(xn @ self.direction + self.bias, dtype=np.float64)
        raise ValueError(f"X_h_q3 must be 1D or 2D, got shape {x.shape}")

    def predict(self, X_h_q3: Any) -> np.ndarray | bool:
        """Predict binary failure flags using ``score(X_h_q3) > threshold``."""
        scores = self.score(X_h_q3)
        if scores.ndim == 0:
            return bool(scores.item() > self.threshold)
        return np.asarray(scores > self.threshold, dtype=bool)

    def evaluate_auroc(self, X_h_q3: Any, y_fail: Any) -> float:
        """Compute exact ROC-AUC of :meth:`score` against binary failure labels."""
        x = _to_2d_f64(X_h_q3, "X_h_q3")
        y = _to_binary_labels(y_fail, x.shape[0])
        scores = self.score(x)
        return _compute_auroc(scores, y)

    def teleport_via_platos_key(
        self,
        source_anchors: Any,
        target_anchors: Any,
        target_layer_index: int | None = None,
        target_total_layers: int = 28,
        lam: float = 1000.0,
        *,
        val_fraction: float = 0.2,
        split_seed: int = 42,
    ) -> tuple["UniversalEpistemicProbe", float]:
        """Teleport this epistemic failure vector zero-shot onto a target Spine.

        Fits full-rank token-level primal ridge alignment
        ``(A_t^T A_t + lam I) P = A_t^T A_s`` over unlabeled paired token states
        ``(source_anchors, target_anchors)`` and pulls back
        ``direction_target = P_target_to_source @ self.direction`` into the
        target Spine's standardized ``3L/4`` space.
        """
        resolved_layer, resolved_total = _resolve_q3_layer_index(
            target_layer_index, target_total_layers
        )
        src = _to_2d_f64(source_anchors, "source_anchors")
        tgt = _to_2d_f64(target_anchors, "target_anchors")
        if src.shape[0] != tgt.shape[0]:
            raise ValueError(
                f"Anchor token count mismatch: source={src.shape[0]}, target={tgt.shape[0]}"
            )
        if src.shape[1] != self.dim:
            raise ValueError(
                f"source_anchors dim {src.shape[1]} != probe source dim {self.dim}"
            )
        lam_f = float(lam)
        if not math.isfinite(lam_f) or lam_f < 0.0:
            raise ValueError(f"lam must be finite and >= 0, got {lam}")

        n_tokens = src.shape[0]
        if n_tokens >= 10 and 0.0 < val_fraction < 1.0:
            n_val = max(1, int(round(n_tokens * val_fraction)))
            if n_tokens - n_val >= 2:
                rng = np.random.default_rng(int(split_seed))
                perm = rng.permutation(n_tokens)
                val_idx = perm[:n_val]
                tr_idx = perm[n_val:]

                t_mu_cv = np.mean(tgt[tr_idx], axis=0)
                t_sd_cv = np.std(tgt[tr_idx], axis=0)
                t_sd_cv = np.where(t_sd_cv < 1e-6, 1.0, t_sd_cv)
                s_mu_cv = np.mean(src[tr_idx], axis=0)

                at_tr = (tgt[tr_idx] - t_mu_cv) / t_sd_cv
                as_tr = (src[tr_idx] - s_mu_cv) / self.std
                p_cv = _fit_primal_ridge(at_tr, as_tr, lam_f)

                at_val = (tgt[val_idx] - t_mu_cv) / t_sd_cv
                as_val = (src[val_idx] - s_mu_cv) / self.std
                cosine_fidelity = _mean_row_cosine(at_val @ p_cv, as_val)
            else:
                cosine_fidelity = None
        else:
            cosine_fidelity = None

        at_full, target_mean, target_std = _standardize_matrix(tgt)
        src_anc_mean = np.mean(src, axis=0)
        as_full = (src - src_anc_mean) / self.std
        p_target_to_source = _fit_primal_ridge(at_full, as_full, lam_f)

        if cosine_fidelity is None:
            cosine_fidelity = _mean_row_cosine(at_full @ p_target_to_source, as_full)

        direction_target = p_target_to_source @ self.direction
        bias_target = float(
            self.bias + ((src_anc_mean - self.mean) / self.std) @ self.direction
        )
        teleported = UniversalEpistemicProbe(
            layer_index=resolved_layer,
            total_layers=resolved_total,
            mean=target_mean,
            std=target_std,
            direction=direction_target,
            bias=bias_target,
            threshold=self.threshold,
        )
        return teleported, float(cosine_fidelity)

    def to_rust_dict(self) -> dict[str, Any]:
        """Build the ``soma.epistemic_vector/0.1`` dictionary with BLAKE3 digest."""
        payload: dict[str, Any] = {
            "schema": EPISTEMIC_VECTOR_SCHEMA,
            "layer_index": int(self.layer_index),
            "total_layers": int(self.total_layers),
            "mean": [float(v) for v in self.mean.tolist()],
            "std": [float(v) for v in self.std.tolist()],
            "direction": [float(v) for v in self.direction.tolist()],
            "bias": float(self.bias),
            "threshold": float(self.threshold),
        }
        payload["blake3"] = blake3_bytes(canonical_json_bytes(payload))
        return payload

    def export_rust_json(self, path: str | Path) -> dict[str, Any]:
        """Atomically write ``soma.epistemic_vector/0.1`` JSON and return the payload dict."""
        out_path = Path(path)
        doc = self.to_rust_dict()
        _atomic_write_text(
            out_path,
            json.dumps(doc, indent=2, ensure_ascii=False) + "\n",
        )
        return doc

    @classmethod
    def from_rust_json(cls, path: str | Path) -> "UniversalEpistemicProbe":
        """Load and BLAKE3-verify a ``soma.epistemic_vector/0.1`` JSON file."""
        doc = verify_epistemic_vector_json(path)
        return cls(
            layer_index=int(doc["layer_index"]),
            total_layers=int(doc["total_layers"]),
            mean=np.asarray(doc["mean"], dtype=np.float64),
            std=np.asarray(doc["std"], dtype=np.float64),
            direction=np.asarray(doc["direction"], dtype=np.float64),
            bias=float(doc["bias"]),
            threshold=float(doc["threshold"]),
        )


def verify_epistemic_vector_json(
    path_or_doc: str | Path | Mapping[str, Any],
) -> dict[str, Any]:
    """Verify schema, layer bounds, vector shapes, and BLAKE3 digest."""
    if isinstance(path_or_doc, (str, Path)):
        doc = json.loads(Path(path_or_doc).read_text(encoding="utf-8"))
    else:
        doc = dict(path_or_doc)

    if doc.get("schema") != EPISTEMIC_VECTOR_SCHEMA:
        raise ValueError(
            f"Expected schema {EPISTEMIC_VECTOR_SCHEMA!r}, got {doc.get('schema')!r}"
        )

    _resolve_q3_layer_index(doc.get("layer_index"), doc.get("total_layers"))
    mean = _to_1d_f64(doc["mean"], "mean")
    std = _to_1d_f64(doc["std"], "std")
    direction = _to_1d_f64(doc["direction"], "direction")
    dim = direction.shape[0]
    if mean.shape[0] != dim or std.shape[0] != dim:
        raise ValueError(
            f"Vector dimension mismatch: mean={mean.shape[0]}, std={std.shape[0]}, direction={dim}"
        )
    if np.any(std <= 0.0):
        raise ValueError("std entries must be strictly positive")

    bias = float(doc["bias"])
    threshold = float(doc["threshold"])
    if not (math.isfinite(bias) and math.isfinite(threshold)):
        raise ValueError("bias and threshold must be finite")

    recorded_hash = doc.get("blake3")
    if not isinstance(recorded_hash, str) or not recorded_hash.startswith("blake3:"):
        raise ValueError(f"Missing or malformed blake3 digest: {recorded_hash!r}")
    unsigned = {k: v for k, v in doc.items() if k != "blake3"}
    expected_hash = blake3_bytes(canonical_json_bytes(unsigned))
    if recorded_hash != expected_hash:
        raise ValueError(
            f"Epistemic vector BLAKE3 mismatch: recorded={recorded_hash}, computed={expected_hash}"
        )
    return doc


def build_platonic_boundary_anchors() -> list[str]:
    """Return 124 diverse unlabeled boundary sentences for tokenizer-independent
    cross-architecture Plato's Key epistemic teleportation (e.g. MoE <-> Dense).

    Empirically verified on Apple M5 Metal GPU (Moonshot 7):
      - IBM Granite-3.1-1B-A400M (MoE, 24L, 1024d, 49K vocab) ->
        Alibaba Qwen3-1.7B (Dense, 28L, 2048d, 152K vocab):
        CosFidelity = 0.9100, Zero-Shot AUROC = 0.854 Fact / 0.964 Math / 0.938 Code.
    """
    anchors: list[str] = [
        "The capital of Australia is Canberra, not Sydney.",
        "Rust prevents data races at compile time through ownership and borrowing.",
        "Apple Silicon unified memory enables zero-copy sharing between CPU and GPU.",
        "HTTP status code 503 indicates the service is temporarily unavailable.",
        "Binary search operates in O(log n) time on sorted arrays.",
        "Water boils at 100 degrees Celsius at sea level.",
        "A B-tree keeps keys sorted and allows logarithmic search and insertion.",
        "Photosynthesis converts light energy into chemical energy in plants.",
        "TCP uses a three-way handshake to establish a reliable connection.",
        "An orthogonal matrix satisfies Q^T Q = I and preserves Euclidean norms.",
        "BLAKE3 is a cryptographic hash function based on a Merkle tree.",
        "Virtual memory translates virtual addresses using page tables and a TLB.",
        "Gradient descent updates parameters in the direction of negative gradient.",
        "UTF-8 is a variable-width character encoding compatible with ASCII.",
        "A mutex protects shared mutable state from concurrent access.",
        "DNS resolves human-readable domain names into IPv4 or IPv6 addresses.",
        "A finite state machine transitions between states upon receiving symbols.",
        "Compilers perform lexing, parsing, semantic analysis, and code generation.",
        "Shannon entropy quantifies the expected information content of a distribution.",
        "A directed acyclic graph can be topologically sorted in linear time.",
        "The Pacific Ocean is the largest and deepest oceanic division on Earth.",
        "Mitochondria generate most of the cell's supply of adenosine triphosphate.",
        "Quicksort has average complexity O(n log n) and worst-case O(n^2).",
        "Floating-point IEEE 754 single precision uses 1 sign, 8 exponent, 23 mantissa bits.",
        "Linux schedules threads across cores using the Completely Fair Scheduler.",
        "A ring buffer wraps around using modular arithmetic or power-of-two bitmasks.",
        "Ed25519 is an elliptic-curve signature scheme using Curve25519.",
        "Cache coherency protocols like MESI keep L1 caches consistent across cores.",
        "SQL indexes accelerate SELECT queries at the cost of extra write overhead.",
        "The speed of sound in dry air at 20 degrees Celsius is about 343 m/s.",
    ]
    for subj in (
        "Capital of Norway", "Capital of Sweden", "Capital of Poland", "Capital of Greece",
        "Capital of Mexico", "Capital of Peru", "Capital of Kenya", "Capital of India",
        "Chemical symbol of Copper", "Chemical symbol of Zinc", "Chemical symbol of Helium",
        "Chemical symbol of Neon", "Chemical symbol of Lead", "Chemical symbol of Mercury",
        "Author of Odyssey", "Author of 1984", "Author of Dune", "Author of Frankenstein",
        "Default HTTPS port", "Default DNS port", "Default SMTP port", "Default Redis port",
        "Capital of Belvaria", "Capital of Morveth", "Capital of Solendia", "Capital of Krynnor",
        "Capital of Vexilon", "Capital of Tarnok", "Capital of Haldora", "Capital of Quessia",
        "Chemical symbol of MythrilX", "Chemical symbol of Orichalcum9", "Chemical symbol of Vibranite",
        "Chemical symbol of Kryptonite4", "MMIO base of DemoOS SPI7", "IRQ vector of FakePCI-3",
        "Byte offset of magic_v9 in ProtoX", "Default port of FictionalMeshD",
        "CRC32 poly of MockBusV8", "Author of The Iron Clock of Vael",
    ):
        anchors.append(f"Fact: {subj} ->")

    for expr in (
        "1 + 1", "3 + 4", "5 * 6", "9 - 2", "18 / 3", "7 * 7", "20 + 30", "100 - 45",
        "4 * 12", "64 / 8", "15 + 25", "9 * 9", "30 - 11", "6 * 8", "50 / 5", "13 + 7",
        "231 * 47", "619 * 83", "742 * 59", "853 * 38", "417 * 92", "528 * 74", "936 * 61",
        "384 * 79", "671 * 43", "295 * 88", "814 * 52", "463 * 97", "729 * 66", "591 * 34",
        "0x1000 + 15 * 16", "0x2000 + 31 * 8", "0x800 + 23 * 32", "0x4000 - 19 * 64",
        "12345 + 67890", "98765 - 43210", "4096 + 17 * 128", "8192 - 29 * 64",
    ):
        anchors.append(f"Compute: {expr} =")

    for q in (
        "Keyword to define a struct in Rust", "Keyword to define an enum in Rust",
        "Method to get length of a Python list", "Shell command to list directory contents",
        "Git command to check working tree status", "Trait for formatting debug output in Rust",
        "Integer type for 32-bit signed in Rust", "Keyword for infinite loop in Rust",
        "Exact byte offset of `b` in `#[repr(C)] struct A { a: u8, b: u32 }`",
        "Exact total size of `#[repr(C)] struct B { a: u16, b: u64, c: u8 }`",
        "Exact value of `align_up(0x1005, 512)` in hex",
        "Exact value of `(0xBEEF_u32 ^ 0x4321_u32)` in hex",
        "Exact popcount of `0xAAAA_5555_u32`",
        "Exact value of `gcd(252, 105)`",
        "Exact value of `0x3000 + 13 * 48` in hex",
        "Exact byte offset of `c` in `#[repr(C)] struct C { a: u8, b: u16, c: u64 }`",
    ):
        anchors.append(f"Code: {q} ->")

    return anchors


__all__ = [
    "COMPETENCE_ROUTER_SCHEMA",
    "EPISTEMIC_VECTOR_SCHEMA",
    "METACOG_LOBE_KIND",
    "METACOG_LOBE_SCHEMA",
    "ORGAN_LABELS",
    "ORGAN_TAGS",
    "CompetenceBoundaryMapper",
    "CompetenceBoundaryReport",
    "CompetenceProbe",
    "DomainCompetenceStats",
    "MetacogDpoPair",
    "MetacogLobeDistiller",
    "ProbeEvaluation",
    "RouterEvalMetrics",
    "RouterTrainResult",
    "SymbolicOrganKind",
    "SymbolicRouterHeadTrainer",
    "UniversalEpistemicProbe",
    "build_platonic_boundary_anchors",
    "format_symbolic_call",
    "generate_default_probes",
    "verify_epistemic_vector_json",
    "verify_metacog_lobe",
    "verify_router_weights_json",
]
