# SPDX-License-Identifier: GPL-3.0-or-later
"""Differential fuzzing, hardware-telemetry calibration, and zero-trust guild shadow trials.

Pure Python stdlib implementation (with optional ``numpy`` array comparison and
optional ``cryptography`` Ed25519 signature support):
- :class:`FuzzCounterexample` and :class:`DifferentialFuzzMiner`: randomized and
  boundary-guided differential fuzzing that mines counterexamples and emits
  structured ``.handbook`` invariant rules.
- :class:`HwSample` and :class:`HardwareTelemetryCalibrator`: per-architecture
  running latency/throughput baselines and joint correctness + efficiency scoring.
- :class:`PeerOrganCapsule`, :func:`sign_capsule`, :func:`verify_capsule_signature`,
  and :class:`GuildShadowTrial`: 4-gate zero-trust adoption pipeline composing
  cryptographic provenance, exact spine pinning, ``.handbook`` invariants, and
  :class:`soma.adversarial_eval.RedTeamEvalMutator`.
"""
from __future__ import annotations

import copy
import hashlib
import hmac
import inspect
import json
import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional dependency
    np = None  # type: ignore[assignment]

try:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PrivateKey,
        Ed25519PublicKey,
    )

    _HAS_CRYPTOGRAPHY = True
except ImportError:  # pragma: no cover - optional dependency
    InvalidSignature = Exception  # type: ignore[misc, assignment]
    serialization = None  # type: ignore[assignment]
    Ed25519PrivateKey = None  # type: ignore[misc, assignment]
    Ed25519PublicKey = None  # type: ignore[misc, assignment]
    _HAS_CRYPTOGRAPHY = False

from .adversarial_eval import MutatedEvalTask, RedTeamEvalMutator

_HEX_CHARS = frozenset("0123456789abcdefABCDEF")
_VALID_ORGAN_KINDS = frozenset({"craft", "egm_16kb"})
_INT_BOUNDARY_ANCHORS: tuple[int, ...] = (
    -1,
    0,
    1,
    7,
    8,
    15,
    16,
    31,
    32,
    63,
    64,
    127,
    128,
    255,
    256,
    32767,
    32768,
    65535,
    65536,
    (1 << 31) - 1,
    1 << 31,
    (1 << 32) - 1,
)


def _is_hex_sha256(value: str) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in _HEX_CHARS for c in value)


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )


def _stable_repr(value: Any) -> str:
    if np is not None and isinstance(value, np.ndarray):
        return f"ndarray(shape={value.shape},dtype={value.dtype},data={value.tolist()!r})"
    return repr(value)


def _outputs_equal(a: Any, b: Any) -> bool:
    """Compare candidate and reference outputs, handling floats and optional numpy arrays."""
    if np is not None and (isinstance(a, np.ndarray) or isinstance(b, np.ndarray)):
        try:
            arr_a = np.asarray(a)
            arr_b = np.asarray(b)
            if arr_a.shape != arr_b.shape:
                return False
            return bool(np.array_equal(arr_a, arr_b, equal_nan=True))
        except Exception:
            return False

    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) and math.isnan(b):
            return True
        return a == b

    if type(a) is not type(b):
        # Allow int vs numpy scalar int equality when values match, while preserving bool distinction.
        if isinstance(a, bool) or isinstance(b, bool):
            return isinstance(a, bool) and isinstance(b, bool) and a == b
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return a == b

    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(
            _outputs_equal(x, y) for x, y in zip(a, b)
        )

    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_outputs_equal(a[k], b[k]) for k in a)

    try:
        return bool(a == b)
    except Exception:
        return False


def _accepts_rng_arg(fn: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return True
    for param in sig.parameters.values():
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        ):
            return True
    return False


def _accepts_single_arg(fn: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return True
    for param in sig.parameters.values():
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        ):
            return True
    return False


@dataclass
class FuzzCounterexample:
    """Single counterexample discovered by :class:`DifferentialFuzzMiner`."""

    input_args: tuple[Any, ...]
    candidate_output: Any
    reference_output: Any
    error: str
    invariant_rule: str
    digest: str


def _format_handbook_rule(
    *,
    digest: str,
    input_args: tuple[Any, ...],
    candidate_output: Any,
    reference_output: Any,
    error: str,
) -> str:
    """Format a structured TOML invariant rule ready to append to a ``.handbook`` file."""
    short_id = digest[:12]
    input_s = _stable_repr(input_args)
    expected_s = _stable_repr(reference_output)
    observed_s = _stable_repr(candidate_output)
    rule_text = (
        f"For input_args={input_s}, candidate output must equal {expected_s} "
        f"(observed={observed_s}, error={error})."
    )
    lines = [
        f'[counterexamples."{short_id}"]',
        f"digest = {json.dumps(digest)}",
        f"error = {json.dumps(error)}",
        f"input_args = {json.dumps(input_s)}",
        f"expected_output = {json.dumps(expected_s)}",
        f"observed_output = {json.dumps(observed_s)}",
        f"rule = {json.dumps(rule_text)}",
    ]
    return "\n".join(lines) + "\n"


class DifferentialFuzzMiner:
    """Mines differential counterexamples between a candidate and a reference oracle."""

    @staticmethod
    def _normalize_args(raw: Any) -> tuple[tuple[Any, ...], bool]:
        if isinstance(raw, tuple):
            return raw, True
        return (raw,), False

    @staticmethod
    def _update_bounds(
        args: tuple[Any, ...], bounds: dict[int, tuple[int | float, int | float]]
    ) -> None:
        for idx, val in enumerate(args):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                continue
            if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
                continue
            if idx not in bounds:
                bounds[idx] = (val, val)
            else:
                lo, hi = bounds[idx]
                bounds[idx] = (min(lo, val), max(hi, val))

    @staticmethod
    def _mutate_to_boundary(
        args: tuple[Any, ...],
        bounds: dict[int, tuple[int | float, int | float]],
        rng: random.Random,
        probe_step: int = 0,
    ) -> tuple[Any, ...]:
        if not args:
            return args
        mutated = list(copy.deepcopy(args))
        idx = probe_step % len(mutated)
        sub_step = probe_step // len(mutated)
        val = mutated[idx]

        if isinstance(val, int) and not isinstance(val, bool):
            lo, hi = bounds.get(idx, (val, val))
            lo_i, hi_i = int(lo), int(hi)
            prioritized: list[int] = [lo_i, hi_i]
            if hi_i > 0:
                bit_ceil = (1 << hi_i.bit_length()) - 1
                prioritized.append(bit_ceil)
            if lo_i <= 0 <= hi_i:
                prioritized.append(0)
            if lo_i <= 1 <= hi_i:
                prioritized.append(1)
            for c in (lo_i + 1, hi_i - 1):
                if lo_i <= c <= hi_i:
                    prioritized.append(c)
            for c in _INT_BOUNDARY_ANCHORS:
                if lo_i <= c <= hi_i:
                    prioritized.append(c)
            deduped = list(dict.fromkeys(prioritized))
            if deduped:
                mutated[idx] = deduped[sub_step % len(deduped)]
        elif isinstance(val, float):
            lo, hi = bounds.get(idx, (val, val))
            candidates_f: list[float] = [float(lo), float(hi)]
            if lo <= 0.0 <= hi:
                candidates_f.append(0.0)
            mutated[idx] = candidates_f[sub_step % len(candidates_f)]
        elif isinstance(val, list):
            choices: list[list[Any]] = [val[::-1]]
            if len(val) > 1:
                choices.append(val[:1])
                choices.append(val[:-1])
            elif len(val) == 1:
                choices.append([])
            mutated[idx] = choices[sub_step % len(choices)]
        elif isinstance(val, str) and len(val) > 1:
            choices_s = ["", val[:1], val[-1:]]
            mutated[idx] = choices_s[sub_step % len(choices_s)]

        return tuple(mutated)

    @staticmethod
    def _invoke(
        fn: Callable[..., Any], args: tuple[Any, ...], unpack_tuple: bool
    ) -> tuple[bool, Any, str | None]:
        call_args = copy.deepcopy(args)
        try:
            if unpack_tuple:
                out = fn(*call_args)
            else:
                out = fn(call_args[0])
            return True, out, None
        except Exception as exc:
            return False, None, f"{type(exc).__name__}: {exc}"

    def mine_counterexamples(
        self,
        candidate_fn: Callable[..., Any],
        reference_fn: Callable[..., Any],
        input_generator: Callable[..., Any],
        *,
        num_trials: int = 200,
        seed: int = 0,
    ) -> list[FuzzCounterexample]:
        """Run randomized + boundary property fuzzing and return deduplicated counterexamples."""
        if num_trials <= 0:
            return []

        rng = random.Random(seed)
        gen_takes_rng = _accepts_rng_arg(input_generator)
        bounds: dict[int, tuple[int | float, int | float]] = {}
        seen_digests: set[str] = set()
        counterexamples: list[FuzzCounterexample] = []
        probe_step = 0

        for trial in range(num_trials):
            raw = input_generator(rng) if gen_takes_rng else input_generator()
            args, unpack_tuple = self._normalize_args(raw)
            self._update_bounds(args, bounds)

            # Inject domain-bounded boundary variants on ~25% of trials once bounds are observed.
            if trial >= 8 and trial % 4 == 0 and bounds:
                args = self._mutate_to_boundary(args, bounds, rng, probe_step=probe_step)
                probe_step += 1

            ref_ok, ref_out, ref_err = self._invoke(reference_fn, args, unpack_tuple)
            cand_ok, cand_out, cand_err = self._invoke(candidate_fn, args, unpack_tuple)

            mismatch_err: str | None = None
            if ref_ok and cand_ok:
                if not _outputs_equal(cand_out, ref_out):
                    mismatch_err = (
                        f"output_mismatch: candidate={_stable_repr(cand_out)} "
                        f"!= reference={_stable_repr(ref_out)}"
                    )
            elif ref_ok and not cand_ok:
                mismatch_err = f"candidate_exception: {cand_err}"
            elif not ref_ok and cand_ok:
                mismatch_err = f"reference_exception_not_matched: {ref_err}"
            else:
                # Both raised: treat differing exception types as a divergence.
                ref_type = (ref_err or "").split(":", 1)[0]
                cand_type = (cand_err or "").split(":", 1)[0]
                if ref_type != cand_type:
                    mismatch_err = (
                        f"exception_type_mismatch: candidate={cand_type} != reference={ref_type}"
                    )

            if mismatch_err is None:
                continue

            digest_payload = (
                f"{_stable_repr(args)}\x1f{_stable_repr(cand_out)}\x1f"
                f"{_stable_repr(ref_out)}\x1f{mismatch_err}"
            ).encode("utf-8")
            digest = hashlib.sha256(digest_payload).hexdigest()
            if digest in seen_digests:
                continue
            seen_digests.add(digest)

            invariant_rule = _format_handbook_rule(
                digest=digest,
                input_args=args,
                candidate_output=cand_out,
                reference_output=ref_out,
                error=mismatch_err,
            )
            counterexamples.append(
                FuzzCounterexample(
                    input_args=args,
                    candidate_output=cand_out,
                    reference_output=ref_out,
                    error=mismatch_err,
                    invariant_rule=invariant_rule,
                    digest=digest,
                )
            )

        return counterexamples


@dataclass
class HwSample:
    """Single hardware execution telemetry sample."""

    device_arch: str
    gpu_occupancy: float
    bandwidth_gb_s: float
    latency_ms: float
    vram_used_mb: float
    passed: bool
    oom: bool = False


class HardwareTelemetryCalibrator:
    """Tracks per-device hardware baselines and scores correctness + efficiency."""

    def __init__(
        self,
        *,
        vram_limits_mb: dict[str, float] | None = None,
        default_target_latency_ms: float = 10.0,
        ema_alpha: float = 0.25,
    ) -> None:
        self.vram_limits_mb: dict[str, float] = dict(vram_limits_mb or {})
        self.default_target_latency_ms = float(default_target_latency_ms)
        self.ema_alpha = float(ema_alpha)
        self._baselines: dict[str, dict[str, Any]] = {}

    def record_sample(self, sample: HwSample) -> dict[str, Any]:
        """Record a telemetry sample and update running per-device baselines."""
        arch = sample.device_arch
        state = self._baselines.get(arch)
        if state is None:
            state = {
                "device_arch": arch,
                "samples": 0,
                "passed_samples": 0,
                "failed_samples": 0,
                "oom_samples": 0,
                "avg_latency_ms": 0.0,
                "ema_latency_ms": float(sample.latency_ms),
                "min_latency_ms": float("inf"),
                "avg_bandwidth_gb_s": 0.0,
                "avg_gpu_occupancy": 0.0,
                "max_vram_used_mb": 0.0,
            }
            self._baselines[arch] = state

        n = state["samples"]
        new_n = n + 1
        state["samples"] = new_n
        state["avg_latency_ms"] = (state["avg_latency_ms"] * n + float(sample.latency_ms)) / new_n
        state["ema_latency_ms"] = (
            self.ema_alpha * float(sample.latency_ms)
            + (1.0 - self.ema_alpha) * state["ema_latency_ms"]
        )
        state["avg_bandwidth_gb_s"] = (
            state["avg_bandwidth_gb_s"] * n + float(sample.bandwidth_gb_s)
        ) / new_n
        state["avg_gpu_occupancy"] = (
            state["avg_gpu_occupancy"] * n + float(sample.gpu_occupancy)
        ) / new_n
        state["max_vram_used_mb"] = max(state["max_vram_used_mb"], float(sample.vram_used_mb))

        vram_limit = self.vram_limits_mb.get(arch)
        is_oom = bool(sample.oom) or (
            vram_limit is not None and float(sample.vram_used_mb) > vram_limit
        )
        if is_oom:
            state["oom_samples"] += 1

        if sample.passed and not is_oom:
            state["passed_samples"] += 1
            state["min_latency_ms"] = min(state["min_latency_ms"], float(sample.latency_ms))
        else:
            state["failed_samples"] += 1

        return dict(state)

    def get_baseline(self, device_arch: str) -> dict[str, Any] | None:
        """Return a copy of the running baseline for ``device_arch``, if recorded."""
        state = self._baselines.get(device_arch)
        return dict(state) if state is not None else None

    @staticmethod
    def correctness_and_efficiency_score(
        passed: bool,
        latency_ms: float,
        target_latency_ms: float,
        *,
        vram_used_mb: float = 0.0,
        vram_limit_mb: float | None = None,
        oom: bool = False,
    ) -> float:
        """Compute bounded joint score rewarding correctness and hardware efficiency.

        - OOM runs (``oom=True`` or ``vram_used_mb > vram_limit_mb``) receive ``-1.0``.
        - Non-OOM failing runs (``passed=False``) receive ``0.0``.
        - Passing runs score in ``(0.5, 1.0]``, strictly decreasing as ``latency_ms`` rises.
        """
        over_vram = vram_limit_mb is not None and float(vram_used_mb) > float(vram_limit_mb)
        if oom or over_vram:
            return -1.0
        if not passed:
            return 0.0

        target = max(float(target_latency_ms), 1e-9)
        lat = max(float(latency_ms), 0.0)
        if math.isnan(lat) or math.isinf(lat):
            return 0.0
        efficiency = target / (target + lat)
        return 0.5 + 0.5 * efficiency

    def score_sample(
        self,
        sample: HwSample,
        *,
        target_latency_ms: float | None = None,
    ) -> float:
        """Record ``sample`` and compute its joint score against device baselines."""
        self.record_sample(sample)
        baseline = self._baselines[sample.device_arch]
        if target_latency_ms is not None:
            target = float(target_latency_ms)
        elif baseline["passed_samples"] > 0 and math.isfinite(baseline["ema_latency_ms"]):
            target = float(baseline["ema_latency_ms"])
        else:
            target = self.default_target_latency_ms

        return self.correctness_and_efficiency_score(
            sample.passed,
            sample.latency_ms,
            target,
            vram_used_mb=sample.vram_used_mb,
            vram_limit_mb=self.vram_limits_mb.get(sample.device_arch),
            oom=sample.oom,
        )


@dataclass
class PeerOrganCapsule:
    """Signed peer-shared organ capsule verified prior to shadow-trial adoption."""

    organ_id: str
    kind: Literal["craft", "egm_16kb"]
    spine_hash: str
    payload_sha256: str
    publisher_id: str
    signature_hex: str = ""
    replay_trace: list[dict[str, Any]] = field(default_factory=list)
    sim_scorecard: dict[str, Any] = field(default_factory=dict)
    payload: bytes | str | dict[str, Any] | list[Any] | None = None


def compute_payload_sha256(payload: bytes | str | dict[str, Any] | list[Any]) -> str:
    """Compute deterministic SHA-256 hex digest for a capsule payload."""
    if isinstance(payload, (bytes, bytearray)):
        raw = bytes(payload)
    elif isinstance(payload, str):
        raw = payload.encode("utf-8")
    else:
        raw = _canonical_json_bytes(payload)
    return hashlib.sha256(raw).hexdigest()


def _capsule_signing_message(capsule: PeerOrganCapsule) -> bytes:
    envelope = {
        "organ_id": capsule.organ_id,
        "kind": capsule.kind,
        "spine_hash": capsule.spine_hash,
        "payload_sha256": capsule.payload_sha256,
        "publisher_id": capsule.publisher_id,
        "replay_trace": capsule.replay_trace,
        "sim_scorecard": capsule.sim_scorecard,
    }
    return _canonical_json_bytes(envelope)


def _should_use_ed25519_for_signing(
    secret_key_bytes: Any,
    algorithm: Literal["auto", "hmac-sha256", "ed25519"],
) -> bool:
    if algorithm == "ed25519":
        return True
    if algorithm == "hmac-sha256":
        return False
    if _HAS_CRYPTOGRAPHY and Ed25519PrivateKey is not None and isinstance(
        secret_key_bytes, Ed25519PrivateKey
    ):
        return True
    if isinstance(secret_key_bytes, (bytes, bytearray)) and bytes(secret_key_bytes).startswith(
        b"-----BEGIN "
    ):
        return True
    return False


def _load_ed25519_private_key(secret_key: Any) -> Any:
    if not _HAS_CRYPTOGRAPHY:
        raise RuntimeError("cryptography package is required for Ed25519 signing")
    if isinstance(secret_key, Ed25519PrivateKey):
        return secret_key
    raw = bytes(secret_key)
    if raw.startswith(b"-----BEGIN "):
        loaded = serialization.load_pem_private_key(raw, password=None)
        if not isinstance(loaded, Ed25519PrivateKey):
            raise TypeError("PEM key is not an Ed25519 private key")
        return loaded
    if len(raw) == 32:
        return Ed25519PrivateKey.from_private_bytes(raw)
    if len(raw) == 64:
        return Ed25519PrivateKey.from_private_bytes(raw[:32])
    loaded = serialization.load_der_private_key(raw, password=None)
    if not isinstance(loaded, Ed25519PrivateKey):
        raise TypeError("DER key is not an Ed25519 private key")
    return loaded


def _load_ed25519_public_key(public_key: Any) -> Any:
    if not _HAS_CRYPTOGRAPHY:
        raise RuntimeError("cryptography package is required for Ed25519 verification")
    if isinstance(public_key, Ed25519PublicKey):
        return public_key
    raw = bytes(public_key)
    if raw.startswith(b"-----BEGIN "):
        loaded = serialization.load_pem_public_key(raw)
        if not isinstance(loaded, Ed25519PublicKey):
            raise TypeError("PEM key is not an Ed25519 public key")
        return loaded
    if len(raw) == 32:
        return Ed25519PublicKey.from_public_bytes(raw)
    loaded = serialization.load_der_public_key(raw)
    if not isinstance(loaded, Ed25519PublicKey):
        raise TypeError("DER key is not an Ed25519 public key")
    return loaded


def sign_capsule(
    capsule: PeerOrganCapsule,
    secret_key_bytes: bytes | Any,
    *,
    algorithm: Literal["auto", "hmac-sha256", "ed25519"] = "auto",
) -> PeerOrganCapsule:
    """Sign ``capsule`` deterministically using HMAC-SHA256 or Ed25519."""
    if capsule.payload is not None and not capsule.payload_sha256:
        capsule.payload_sha256 = compute_payload_sha256(capsule.payload)

    msg = _capsule_signing_message(capsule)
    if _should_use_ed25519_for_signing(secret_key_bytes, algorithm):
        priv = _load_ed25519_private_key(secret_key_bytes)
        sig = priv.sign(msg)
    else:
        key = bytes(secret_key_bytes)
        if not key:
            raise ValueError("secret_key_bytes must be non-empty")
        sig = hmac.new(key, msg, hashlib.sha256).digest()

    capsule.signature_hex = sig.hex()
    return capsule


def verify_capsule_signature(
    capsule: PeerOrganCapsule,
    public_key_bytes: bytes | Any,
) -> bool:
    """Verify ``capsule.signature_hex`` deterministically via HMAC-SHA256 or Ed25519."""
    sig_hex = capsule.signature_hex
    if not isinstance(sig_hex, str) or not sig_hex:
        return False
    try:
        sig_bytes = bytes.fromhex(sig_hex)
    except ValueError:
        return False

    msg = _capsule_signing_message(capsule)
    if len(sig_bytes) == 32:
        if not isinstance(public_key_bytes, (bytes, bytearray)) or not public_key_bytes:
            return False
        expected = hmac.new(bytes(public_key_bytes), msg, hashlib.sha256).digest()
        return hmac.compare_digest(expected, sig_bytes)

    if len(sig_bytes) == 64:
        if not _HAS_CRYPTOGRAPHY:
            return False
        try:
            pub = _load_ed25519_public_key(public_key_bytes)
            pub.verify(sig_bytes, msg)
            return True
        except (InvalidSignature, TypeError, ValueError):
            return False

    return False


class GuildShadowTrial:
    """Zero-trust 4-gate shadow-trial adopter for peer-shared organs."""

    def __init__(self, mutator: RedTeamEvalMutator | None = None) -> None:
        self._mutator = mutator if mutator is not None else RedTeamEvalMutator()

    @staticmethod
    def _verify_payload_digest(capsule: PeerOrganCapsule) -> tuple[bool, str]:
        if capsule.kind not in _VALID_ORGAN_KINDS:
            return False, f"invalid organ kind: {capsule.kind!r}"
        if not capsule.organ_id or not capsule.publisher_id:
            return False, "organ_id and publisher_id must be non-empty"
        if not _is_hex_sha256(capsule.payload_sha256):
            return False, "payload_sha256 must be a 64-char hex SHA-256 digest"
        if capsule.payload is not None:
            if (
                capsule.kind == "egm_16kb"
                and isinstance(capsule.payload, (bytes, bytearray))
                and len(capsule.payload) > 16384
            ):
                return False, f"egm_16kb payload exceeds 16384 bytes ({len(capsule.payload)})"
            actual = compute_payload_sha256(capsule.payload)
            if not hmac.compare_digest(actual, capsule.payload_sha256.lower()):
                return False, "payload digest mismatch against payload_sha256"
        return True, "ok"

    @staticmethod
    def _run_handbook_check(
        handbook_check_fn: Callable[..., Any],
        capsule: PeerOrganCapsule,
    ) -> tuple[bool, str]:
        try:
            if _accepts_single_arg(handbook_check_fn):
                result = handbook_check_fn(capsule)
            else:
                result = handbook_check_fn()
        except Exception as exc:
            return False, f"handbook_check_fn raised {type(exc).__name__}: {exc}"

        if isinstance(result, tuple) and len(result) == 2:
            ok, detail = result
            return bool(ok), str(detail)
        if isinstance(result, dict):
            ok = bool(result.get("passed", result.get("pass", result.get("ok", False))))
            detail = str(result.get("reason", "handbook check failed" if not ok else "ok"))
            return ok, detail
        ok = bool(result)
        return ok, "ok" if ok else "handbook invariant check returned False"

    def run_shadow_trial(
        self,
        capsule: PeerOrganCapsule,
        *,
        local_spine_hash: str,
        public_key_bytes: bytes | Any,
        candidate_eval_fn: Callable[[dict[str, Any] | MutatedEvalTask], Any],
        locked_tasks: list[dict[str, Any]],
        handbook_check_fn: Callable[..., Any],
        min_locked_pass: float = 0.80,
        min_perturbed_pass: float = 0.70,
        max_generalization_gap: float = 0.20,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Enforce 4 zero-trust gates before allowing ``manifest.toml`` adoption."""
        # Gate 1: Cryptographic signature + payload digest check.
        digest_ok, digest_reason = self._verify_payload_digest(capsule)
        if not digest_ok:
            return {
                "adopt_allowed": False,
                "stage": "rejected",
                "reason": f"gate_1_digest_failed: {digest_reason}",
                "overfit_gate": {},
            }
        if not verify_capsule_signature(capsule, public_key_bytes):
            return {
                "adopt_allowed": False,
                "stage": "rejected",
                "reason": "gate_1_signature_failed: invalid cryptographic signature",
                "overfit_gate": {},
            }

        # Gate 2: Exact spine_hash == local_spine_hash pinning (no fuzzy matching).
        if (
            not local_spine_hash
            or not capsule.spine_hash
            or not hmac.compare_digest(capsule.spine_hash, local_spine_hash)
        ):
            return {
                "adopt_allowed": False,
                "stage": "rejected",
                "reason": (
                    f"gate_2_spine_hash_mismatch: capsule={capsule.spine_hash!r} "
                    f"!= local={local_spine_hash!r}"
                ),
                "overfit_gate": {},
            }

        # Gate 3: .handbook invariant check.
        hb_ok, hb_reason = self._run_handbook_check(handbook_check_fn, capsule)
        if not hb_ok:
            return {
                "adopt_allowed": False,
                "stage": "rejected",
                "reason": f"gate_3_handbook_failed: {hb_reason}",
                "overfit_gate": {},
            }

        # Gate 4: Local RedTeamEvalMutator generalization gate.
        overfit_gate = self._mutator.gate_epoch_against_overfitting(
            candidate_eval_fn,
            locked_tasks,
            min_locked_pass=min_locked_pass,
            min_perturbed_pass=min_perturbed_pass,
            max_generalization_gap=max_generalization_gap,
            seed=seed,
        )
        if not overfit_gate.get("flip_allowed", False):
            return {
                "adopt_allowed": False,
                "stage": "rejected",
                "reason": f"gate_4_overfit_rejected: {overfit_gate.get('reason', '')}",
                "overfit_gate": overfit_gate,
            }

        return {
            "adopt_allowed": True,
            "stage": "promoted",
            "reason": "bounded zero-trust shadow trial passed all 4 gates: manifest.toml flip allowed",
            "overfit_gate": overfit_gate,
        }


__all__ = [
    "DifferentialFuzzMiner",
    "FuzzCounterexample",
    "GuildShadowTrial",
    "HardwareTelemetryCalibrator",
    "HwSample",
    "PeerOrganCapsule",
    "compute_payload_sha256",
    "sign_capsule",
    "verify_capsule_signature",
]
