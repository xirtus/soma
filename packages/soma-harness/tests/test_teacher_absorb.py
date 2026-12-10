# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from soma.forager import CAPSULE_SCHEMA, EGM_VSA_BYTES, EGM_VSA_DIM, query_vsa_object
from soma.teacher_absorb import (
    ABSORPTIONS_FILENAME,
    CAUSAL_LOSS_WEIGHT,
    MDLM_LOSS_WEIGHT,
    TEACHER_ABSORPTION_SCHEMA,
    AbsorptionRecord,
    EscalationRequest,
    TeacherAbsorptionPipeline,
    check_pattern_absorbed,
)


def _sample_request(task_id: str = "task-syscall-24") -> EscalationRequest:
    return EscalationRequest(
        task_id=task_id,
        prompt=(
            "Define SyscallFrame with sizeof(SyscallFrame) == 24 and "
            "alignof(SyscallFrame) == 8 for sexos-abi."
        ),
        student_failed_attempt="struct SyscallFrame { a: u64, b: u64 }",
        failure_log="assertion failed: sizeof(SyscallFrame) == 16 != 24",
        domain="kernel_abi",
        student_spine_id="soma-spine-9b-student",
    )


def test_unverified_teacher_fix_rejected_fail_closed(tmp_path: Path) -> None:
    pipeline = TeacherAbsorptionPipeline()
    req = _sample_request("task-reject-001")

    teacher_calls: list[tuple[str, str, str]] = []
    verifier_calls: list[str] = []

    def mock_teacher(prompt: str, failed_attempt: str, failure_log: str) -> str:
        teacher_calls.append((prompt, failed_attempt, failure_log))
        return "#[repr(C)]\npub struct SyscallFrame { pub op: u64, pub arg0: u64 }\n"

    def mock_verifier(fix: str) -> tuple[bool, str]:
        verifier_calls.append(fix)
        return False, "rustc check failed: sizeof(SyscallFrame) == 16, expected 24"

    out_dir = tmp_path / "absorb_out"
    record = pipeline.escalate_and_absorb(
        req,
        teacher_fn=mock_teacher,
        reality_verifier_fn=mock_verifier,
        out_dir=out_dir,
        teacher_id="kimi-k3.1-local",
    )

    assert isinstance(record, AbsorptionRecord)
    assert record.schema == TEACHER_ABSORPTION_SCHEMA
    assert record.task_id == req.task_id
    assert record.teacher_id == "kimi-k3.1-local"
    assert record.verified_by_reality is False
    assert "expected 24" in record.verifier_log
    assert record.egm_16kb_path is None
    assert record.capsule_path is None
    assert record.distill_sample == {}
    assert len(record.digest) == 64

    # Single-shot escalation only: never retry or loop teacher_fn.
    assert len(teacher_calls) == 1
    assert len(verifier_calls) == 1

    # Fail-closed: zero EGM, capsule, or jsonl artifacts created.
    assert list(tmp_path.rglob("egm_16kb.safetensors")) == []
    assert list(tmp_path.rglob("capsule.json")) == []
    assert not (out_dir / ABSORPTIONS_FILENAME).exists()
    assert pipeline.check_pattern_absorbed(out_dir, req.prompt) is False
    assert check_pattern_absorbed(out_dir, req.task_id) is False


def test_rejected_fix_does_not_append_to_existing_jsonl(tmp_path: Path) -> None:
    pipeline = TeacherAbsorptionPipeline()
    out_dir = tmp_path / "absorb_existing"

    ok_req = _sample_request("task-ok-first")
    ok_fix = (
        "#[repr(C)]\n"
        "pub struct SyscallFrame { pub op: u64, pub arg0: u64, pub arg1: u64 }\n"
        "sizeof(SyscallFrame) == 24\n"
    )
    pipeline.escalate_and_absorb(
        ok_req,
        teacher_fn=lambda p, a, l: ok_fix,
        reality_verifier_fn=lambda fix: (True, "ok"),
        out_dir=out_dir,
    )
    jsonl_path = out_dir / ABSORPTIONS_FILENAME
    before_lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    assert len(before_lines) == 1

    bad_req = EscalationRequest(
        task_id="task-bad-second",
        prompt="Implement ring_align(n) aligned to 4096 bytes.",
        student_failed_attempt="def ring_align(n): return n",
        failure_log="AssertionError: unaligned output",
        domain="memory",
        student_spine_id="soma-spine-9b-student",
    )
    bad_rec = pipeline.escalate_and_absorb(
        bad_req,
        teacher_fn=lambda p, a, l: "def ring_align(n): return n + 1",
        reality_verifier_fn=lambda fix: (False, "pytest failed on 4096 boundary"),
        out_dir=out_dir,
    )

    assert bad_rec.verified_by_reality is False
    assert bad_rec.egm_16kb_path is None
    assert bad_rec.capsule_path is None
    after_lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    assert after_lines == before_lines
    assert pipeline.check_pattern_absorbed(out_dir, bad_req.prompt) is False


def test_verified_teacher_fix_absorbs_egm_capsule_and_jsonl(tmp_path: Path) -> None:
    pipeline = TeacherAbsorptionPipeline()
    req = _sample_request("task-abi-002")
    out_dir = tmp_path / "refinery"

    verified_fix = (
        "#[repr(C)]\n"
        "pub struct SyscallFrame {\n"
        "    pub op: u64,\n"
        "    pub arg0: u64,\n"
        "    pub arg1: u64,\n"
        "}\n"
        "sizeof(SyscallFrame) == 24\n"
        "alignof(SyscallFrame) == 8\n"
        "offsetof(SyscallFrame, arg1) == 16\n"
    )
    teacher_calls = 0

    def mock_teacher(prompt: str, failed_attempt: str, failure_log: str) -> str:
        nonlocal teacher_calls
        teacher_calls += 1
        assert prompt == req.prompt
        assert failed_attempt == req.student_failed_attempt
        assert failure_log == req.failure_log
        return verified_fix

    def mock_verifier(fix: str) -> tuple[bool, str]:
        assert fix == verified_fix
        return True, "rustc + unit tests passed: sizeof=24 alignof=8 offsetof(arg1)=16"

    record = pipeline.escalate_and_absorb(
        req,
        teacher_fn=mock_teacher,
        reality_verifier_fn=mock_verifier,
        out_dir=out_dir,
        teacher_id="kimi-k3.1-local",
    )

    assert teacher_calls == 1
    assert record.schema == TEACHER_ABSORPTION_SCHEMA
    assert record.verified_by_reality is True
    assert record.egm_16kb_path is not None
    assert record.capsule_path is not None
    assert len(record.digest) == 64

    # 1. Exact 16384-byte (4096 x float32) EGM tensor check + VSA recall check.
    egm_path = Path(record.egm_16kb_path)
    assert egm_path.is_file()
    assert egm_path.name == "egm_16kb.safetensors"
    tensors = load_file(str(egm_path))
    assert "egm.vsa_superposition" in tensors
    vsa = tensors["egm.vsa_superposition"]
    assert vsa.shape == (EGM_VSA_DIM,)
    assert vsa.dtype == np.float32
    assert vsa.nbytes == EGM_VSA_BYTES == 16384
    assert np.isclose(np.linalg.norm(vsa), 1.0, atol=1e-4)

    hit = query_vsa_object(vsa, "SyscallFrame", "sizeof", "24")
    miss = query_vsa_object(vsa, "SyscallFrame", "sizeof", "512")
    assert hit > 0.15
    assert hit > miss + 0.10

    # 2. Spine-agnostic soma.capsule/0.1 manifest verification.
    capsule_path = Path(record.capsule_path)
    assert capsule_path.is_file()
    capsule = json.loads(capsule_path.read_text(encoding="utf-8"))
    assert capsule["schema"] == CAPSULE_SCHEMA == "soma.capsule/0.1"
    assert capsule["spine_agnostic"] is True
    assert capsule["source_arch"] == "spine-agnostic"
    assert capsule["egm_16kb_bytes"] == 16384
    raw_egm = egm_path.read_bytes()
    assert capsule["egm_16kb_sha256"] == hashlib.sha256(raw_egm).hexdigest()
    assert capsule["egm_16kb_blake2b"] == hashlib.blake2b(raw_egm, digest_size=32).hexdigest()
    assert capsule["content_hash"].startswith("blake2b:")
    assert capsule["proof"] == {
        "prompt": req.prompt,
        "student_failed_attempt": req.student_failed_attempt,
        "teacher_fix": verified_fix,
        "verifier_log": record.verifier_log,
        "verified_by_reality": True,
    }

    # 3. 70% Causal / 30% MDLM distillation sample appended to teacher_absorptions.jsonl.
    absorptions_path = out_dir / ABSORPTIONS_FILENAME
    assert absorptions_path.is_file()
    lines = [
        json.loads(line)
        for line in absorptions_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == 1
    row = lines[0]
    assert row == record.distill_sample
    assert row["schema"] == TEACHER_ABSORPTION_SCHEMA
    assert row["verified_by_reality"] is True
    assert row["target_spine"] == "Soma-Spine-9B"
    assert row["causal_weight"] == CAUSAL_LOSS_WEIGHT == 0.70
    assert row["mdlm_weight"] == MDLM_LOSS_WEIGHT == 0.30
    assert row["objective"]["mode"] == "bicameral_70_30"
    assert row["messages"] == [
        {"role": "user", "content": req.prompt},
        {"role": "assistant", "content": verified_fix},
    ]

    # 4. Repeat-encounter deduplication via check_pattern_absorbed.
    sig = pipeline.task_signature(req.prompt, req.domain)
    assert pipeline.check_pattern_absorbed(out_dir, sig) is True
    assert pipeline.check_pattern_absorbed(out_dir, req.prompt) is True
    assert pipeline.check_pattern_absorbed(out_dir, req.task_id) is True
    assert check_pattern_absorbed(out_dir, sig) is True
    assert pipeline.check_pattern_absorbed(out_dir, "unseen-prompt-signature") is False


def test_python_fix_fallback_triples_and_16kb_egm(tmp_path: Path) -> None:
    pipeline = TeacherAbsorptionPipeline()
    req = EscalationRequest(
        task_id="task-py-003",
        prompt="Normalize non-empty identifier.",
        student_failed_attempt="def normalize(s): return s",
        failure_log="AssertionError on leading spaces",
        domain="python_utils",
        student_spine_id="soma-spine-9b-student",
    )
    fix = "def normalize_ident(s: str) -> str:\n    return s.strip().lower()\n"
    out_dir = tmp_path / "py_refinery"

    rec = pipeline.escalate_and_absorb(
        req,
        teacher_fn=lambda p, a, l: fix,
        reality_verifier_fn=lambda f: (True, "unit tests ok"),
        out_dir=out_dir,
    )

    assert rec.verified_by_reality is True
    assert rec.egm_16kb_path is not None
    tensors = load_file(rec.egm_16kb_path)
    vsa = tensors["egm.vsa_superposition"]
    assert vsa.shape == (4096,)
    assert vsa.dtype == np.float32
    assert vsa.nbytes == 16384
    assert np.isclose(np.linalg.norm(vsa), 1.0, atol=1e-4)
    assert query_vsa_object(vsa, "normalize_ident", "defined_in", "python_utils") > 0.20
