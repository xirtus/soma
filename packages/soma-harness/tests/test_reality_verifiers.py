# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for domain-pluggable RealityVerifier registry and built-in adapters."""
from __future__ import annotations

import json
import shutil

import pytest

from soma.reality_verifiers import (
    BlenderBmeshVerifier,
    GameLoopVerifier,
    RealityVerifier,
    RealityVerifierRegistry,
    RustCargoVerifier,
    VerifyResult,
)


# ---------------------------------------------------------------------------
# Registry & Protocol Tests
# ---------------------------------------------------------------------------


def test_registry_prepopulated_and_protocol_conformance() -> None:
    registry = RealityVerifierRegistry()
    names = registry.list_verifiers()
    assert names == ["cargo", "blender-bmesh", "game-tick"]

    for name, expected_domain in (
        ("cargo", "rust_systems"),
        ("blender-bmesh", "blender_3d"),
        ("game-tick", "game_design"),
    ):
        verifier = registry.get(name)
        assert isinstance(verifier, RealityVerifier)
        assert verifier.name == name
        assert verifier.domain == expected_domain

    with pytest.raises(KeyError):
        registry.get("nonexistent-verifier")


def test_registry_custom_verifier_registration() -> None:
    class EchoVerifier:
        name = "echo-domain"
        domain = "custom_test"

        def verify(self, artifact: str, spec: dict | None = None) -> VerifyResult:
            ok = "PASS" in artifact
            return VerifyResult(
                passed=ok,
                score=1.0 if ok else 0.0,
                error_trace="" if ok else "missing PASS token",
                metrics={"length": len(artifact)},
                verifier_name=self.name,
                duration_ms=0.1,
            )

    registry = RealityVerifierRegistry(register_builtins=False)
    assert registry.list_verifiers() == []

    registry.register(EchoVerifier())
    assert registry.list_verifiers() == ["echo-domain"]

    res = registry.verify("echo-domain", "PASS artifact")
    assert res.passed is True
    assert res.score == 1.0
    assert res.verifier_name == "echo-domain"

    with pytest.raises(ValueError):
        registry.register(EchoVerifier(), overwrite=False)


# ---------------------------------------------------------------------------
# RustCargoVerifier Tests
# ---------------------------------------------------------------------------


def test_rust_cargo_verifier_passes_valid_repr_c_code() -> None:
    rust_code = """
#[repr(C)]
pub struct PacketHeader {
    pub magic: u32,
    pub length: u16,
    pub flags: u16,
}

pub fn checksum<'a>(bytes: &'a [u8]) -> u32 {
    let mut acc: u32 = 0;
    for &b in bytes {
        acc = acc.wrapping_add(b as u32);
    }
    acc
}
"""
    registry = RealityVerifierRegistry()
    result = registry.verify("cargo", rust_code)
    assert result.passed is True
    assert result.score == 1.0
    assert result.error_trace == ""
    assert result.verifier_name == "cargo"
    assert result.duration_ms >= 0.0
    assert result.metrics["braces_balanced"] is True
    assert result.metrics["has_repr_c"] is True
    if shutil.which("rustc"):
        assert result.metrics["compiler_invoked"] is True
        assert result.metrics["compiler_passed"] is True


def test_rust_cargo_verifier_rejects_unbalanced_and_broken_syntax() -> None:
    broken_rust = """
#[repr(C)]
pub struct BrokenPacket {
    pub id: u32,
    pub payload: [u8; 4
"""
    verifier = RustCargoVerifier()
    result = verifier.verify(broken_rust)
    assert result.passed is False
    assert result.score < 1.0
    assert result.error_trace != ""
    assert result.metrics["braces_balanced"] is False


def test_rust_cargo_verifier_rejects_missing_repr_c_and_forbidden_patterns() -> None:
    missing_abi = """
pub struct RawStruct {
    pub value: i32,
}
"""
    verifier = RustCargoVerifier(use_compiler=False)
    res_abi = verifier.verify(missing_abi)
    assert res_abi.passed is False
    assert "#[repr(C)]" in res_abi.error_trace

    forbidden_code = """
#[repr(C)]
pub struct BoundedStruct {
    pub value: i32,
}

pub fn panic_now() -> i32 {
    let x: Option<i32> = Some(1);
    x.unwrap()
}
"""
    res_pat = verifier.verify(
        forbidden_code,
        spec={"handbook": {"forbidden_patterns": [".unwrap()"]}},
    )
    assert res_pat.passed is False
    assert ".unwrap()" in res_pat.error_trace
    assert res_pat.metrics["forbidden_hits"] == [".unwrap()"]


def test_rust_cargo_verifier_compiler_catches_type_error() -> None:
    if not shutil.which("rustc"):
        pytest.skip("rustc not installed on PATH")

    type_error_rust = """
#[repr(C)]
pub struct Node {
    pub count: u32,
}

pub fn bad_return() -> u32 {
    "not_a_u32"
}
"""
    verifier = RustCargoVerifier(use_compiler=True)
    result = verifier.verify(type_error_rust)
    assert result.passed is False
    assert result.metrics["compiler_invoked"] is True
    assert result.metrics["compiler_passed"] is False
    assert "rustc exited with code" in result.error_trace


# ---------------------------------------------------------------------------
# BlenderBmeshVerifier Tests
# ---------------------------------------------------------------------------


def test_blender_bmesh_verifier_passes_clean_manifold_uv_bounded_script() -> None:
    clean_script = """
import bpy
import bmesh

bm = bmesh.new()
bmesh.ops.create_cube(bm, size=2.0)
uv_layer = bm.loops.layers.uv.verify()
for face in bm.faces:
    for loop in face.loops:
        loop[uv_layer].uv = (0.25, 0.75)
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
"""
    registry = RealityVerifierRegistry()
    result = registry.verify("blender-bmesh", clean_script, spec={"max_polys": 64, "require_uvs": True})
    assert result.passed is True
    assert result.score == 1.0
    assert result.error_trace == ""
    assert result.metrics["poly_count"] == 6
    assert result.metrics["non_manifold_edges"] == 0
    assert result.metrics["boundary_edges"] == 0
    assert result.metrics["uv_bounds_ok"] is True


def test_blender_bmesh_verifier_rejects_blocked_imports_and_calls() -> None:
    verifier = BlenderBmeshVerifier()

    subproc_script = """
import subprocess
import bpy

subprocess.run(["echo", "hi"])
"""
    res_sub = verifier.verify(subproc_script)
    assert res_sub.passed is False
    assert "subprocess" in res_sub.error_trace
    assert res_sub.metrics["screen_violations"] >= 1

    os_sys_script = """
import os
import bmesh

os.system("whoami")
"""
    res_os = verifier.verify(os_sys_script)
    assert res_os.passed is False
    assert "os.system" in res_os.error_trace

    socket_script = """
import socket
"""
    res_sock = verifier.verify(socket_script)
    assert res_sock.passed is False
    assert "socket" in res_sock.error_trace


def test_blender_bmesh_verifier_rejects_non_manifold_over_budget_and_oob_uvs() -> None:
    verifier = BlenderBmeshVerifier()

    # Non-manifold topology parsed deterministically from from_pydata (3 faces sharing edge (0, 1))
    non_manifold_script = """
import bpy

verts = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1)]
faces = [(0, 1, 2), (0, 1, 3), (0, 1, 4)]
mesh = bpy.data.meshes.new("Fin")
mesh.from_pydata(verts, [], faces)
"""
    res_nm = verifier.verify(non_manifold_script)
    assert res_nm.passed is False
    assert res_nm.metrics["non_manifold_edges"] >= 1
    assert "Non-manifold" in res_nm.error_trace

    # Over-budget poly count via scene_metrics and AST primitive
    sphere_script = """
import bpy
bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32)
"""
    res_poly = verifier.verify(sphere_script, spec={"max_polys": 500})
    assert res_poly.passed is False
    assert res_poly.metrics["poly_count"] == 2048
    assert "exceeds max_polys" in res_poly.error_trace

    # Out-of-bounds UV coordinate in AST
    oob_uv_script = """
import bmesh
bm = bmesh.new()
bmesh.ops.create_cube(bm, size=1.0)
uv_layer = bm.loops.layers.uv.verify()
for f in bm.faces:
    for loop in f.loops:
        loop[uv_layer].uv = (1.35, -0.1)
"""
    res_uv = verifier.verify(oob_uv_script)
    assert res_uv.passed is False
    assert res_uv.metrics["uv_bounds_ok"] is False
    assert "out of [0.0, 1.0]" in res_uv.error_trace

    # Scene metrics override rejection
    res_metrics = verifier.verify(
        "import bpy\nbpy.ops.mesh.primitive_cube_add()\n",
        spec={
            "max_polys": 100,
            "scene_metrics": {
                "poly_count": 250,
                "non_manifold_edges": 3,
                "uv_min": [-0.2, 0.0],
                "uv_max": [0.9, 1.1],
            },
        },
    )
    assert res_metrics.passed is False
    assert "exceeds max_polys" in res_metrics.error_trace
    assert "Non-manifold" in res_metrics.error_trace
    assert "uv_min" in res_metrics.error_trace
    assert "uv_max" in res_metrics.error_trace


# ---------------------------------------------------------------------------
# GameLoopVerifier Tests
# ---------------------------------------------------------------------------


def _balanced_game_spec() -> dict:
    return {
        "ticks": 30,
        "entity_count": 200,
        "systems": [
            {"name": "physics", "base_ms": 1.2, "cost_ms_per_entity": 0.015},
            {"name": "ai_nav", "base_ms": 0.8, "cost_ms_per_entity": 0.010},
            {"name": "render_prep", "base_ms": 2.0, "cost_ms_per_entity": 0.005},
        ],
        "navmesh": {
            "spawn": "courtyard",
            "goal": "sanctum",
            "nodes": ["courtyard", "hall", "bridge", "sanctum"],
            "edges": {
                "courtyard": ["hall"],
                "hall": ["courtyard", "bridge"],
                "bridge": ["hall", "sanctum"],
                "sanctum": ["bridge"],
            },
        },
        "economy": {
            "faucet_rate": 120.0,
            "sink_rate": 108.0,
        },
        "state_machine": {
            "initial": "boot",
            "states": ["boot", "playing", "paused", "victory", "defeat"],
            "terminal_states": ["victory", "defeat"],
            "transitions": {
                "boot": ["playing"],
                "playing": ["paused", "victory", "defeat"],
                "paused": ["playing"],
                "victory": [],
                "defeat": [],
            },
        },
    }


def test_game_loop_verifier_passes_balanced_60fps_spec() -> None:
    registry = RealityVerifierRegistry()
    spec_json = json.dumps(_balanced_game_spec())
    result = registry.verify("game-tick", spec_json)

    assert result.passed is True
    assert result.score == 1.0
    assert result.error_trace == ""
    assert result.verifier_name == "game-tick"
    assert result.metrics["peak_frame_time_ms"] == pytest.approx(10.0)
    assert result.metrics["navmesh_reachable"] is True
    assert result.metrics["shortest_path_length"] == 3
    assert result.metrics["soft_lock_nodes"] == []
    assert result.metrics["economy_ratio"] == pytest.approx(0.9)
    assert result.metrics["deadlock_states"] == []


def test_game_loop_verifier_catches_unreachable_and_softlock_navmesh() -> None:
    verifier = GameLoopVerifier()

    # 1. Completely unreachable goal
    unreachable_spec = _balanced_game_spec()
    unreachable_spec["navmesh"]["edges"] = {
        "courtyard": ["hall"],
        "hall": ["courtyard"],
        "bridge": ["sanctum"],
        "sanctum": [],
    }
    res_unreach = verifier.verify(json.dumps(unreachable_spec))
    assert res_unreach.passed is False
    assert res_unreach.metrics["navmesh_reachable"] is False
    assert "unreachable" in res_unreach.error_trace.lower()

    # 2. Goal reachable along main path, but one-way pit trap creates a soft-lock
    trap_spec = _balanced_game_spec()
    trap_spec["navmesh"]["nodes"].append("pit_trap")
    trap_spec["navmesh"]["edges"]["hall"] = ["courtyard", "bridge", "pit_trap"]
    trap_spec["navmesh"]["edges"]["pit_trap"] = []
    res_trap = verifier.verify(trap_spec)
    assert res_trap.passed is False
    assert res_trap.metrics["navmesh_reachable"] is True
    assert res_trap.metrics["soft_lock_nodes"] == ["pit_trap"]
    assert "soft-lock" in res_trap.error_trace.lower()


def test_game_loop_verifier_catches_frame_spike_economy_and_fsm_deadlock() -> None:
    verifier = GameLoopVerifier()

    # Frame-time spike > 16.6 ms
    spike_spec = _balanced_game_spec()
    spike_spec["frame_time_ms"] = 19.4
    res_spike = verifier.verify(json.dumps(spike_spec))
    assert res_spike.passed is False
    assert res_spike.metrics["peak_frame_time_ms"] == pytest.approx(19.4)
    assert "Frame-time spike" in res_spike.error_trace

    # Economy hyperinflation (sink_rate / faucet_rate too low) + FSM deadlock
    broken_eco_fsm = _balanced_game_spec()
    broken_eco_fsm["economy"] = {"faucet_rate": 500.0, "sink_rate": 25.0}
    broken_eco_fsm["state_machine"]["states"].append("stuck_cutscene")
    broken_eco_fsm["state_machine"]["transitions"]["playing"].append("stuck_cutscene")
    broken_eco_fsm["state_machine"]["transitions"]["stuck_cutscene"] = []

    res_multi = verifier.verify(broken_eco_fsm)
    assert res_multi.passed is False
    assert "economy ratio" in res_multi.error_trace.lower()
    assert res_multi.metrics["deadlock_states"] == ["stuck_cutscene"]
    assert "deadlock" in res_multi.error_trace.lower()
