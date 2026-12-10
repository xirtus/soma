# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for Megawave XXI-2 passive MCP/Git trace harvester and AST skeletonizer."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from soma.trace_harvester import (
    HARVESTED_TRACES_FILENAME,
    CounterfactualRepairPair,
    GitDiffInvariantMiner,
    McpFlightRecorder,
    skeletonize_trace,
)


def _git(repo: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def test_skeletonize_trace_strips_chatter_reads_and_overwrites() -> None:
    raw_trace = "\n".join(
        [
            "Sure! Let me inspect the Blender scene first to see what objects exist.",
            'CALL get_scene_info({"include_hidden": true})',
            "I think I should inspect the Cube object before moving it.",
            'CALL inspect_object({"name": "Cube"})',
            "Let me try moving Cube to [1, 0, 0] first.",
            'CALL set_location({"name": "Cube", "location": [1, 0, 0]})',
            "Actually, I think [2, 0, 0] aligns better with the pedestal.",
            'CALL set_location({"name": "Cube", "location": [2, 0, 0]})',
            'CALL set_material({"name": "Cube", "material": "Copper"})',
            'CALL list_objects({})',
            'CALL set_material({"name": "Cube", "material": "BrushedBrass"})',
            "Done! Everything looks aligned now.",
        ]
    )

    skeleton, ratio = skeletonize_trace(raw_trace)

    assert "Sure!" not in skeleton
    assert "I think" not in skeleton
    assert "get_scene_info" not in skeleton
    assert "inspect_object" not in skeleton
    assert "list_objects" not in skeleton
    assert "[1,0,0]" not in skeleton
    assert "Copper" not in skeleton
    assert 'set_location({"location":[2,0,0],"name":"Cube"})' in skeleton
    assert 'set_material({"material":"BrushedBrass","name":"Cube"})' in skeleton
    assert ratio > 1.5
    assert ratio == pytest.approx(len(raw_trace) / max(1, len(skeleton)))


def test_skeletonize_trace_python_bpy_ast_and_self_ref_preservation() -> None:
    raw_py = """
# Sure! Let me redraw and inspect before editing.
import bpy
bpy.ops.wm.redraw_timer(type='DRAW_WIN_SWAP', iterations=1)
"I think we need to adjust Cube twice."
bpy.data.objects["Cube"].location = (1.0, 0.0, 0.0)
# Actually move it to the final coordinates.
bpy.data.objects["Cube"].location = (3.5, 1.0, 0.0)
scale_x = 2.0
scale_x = scale_x + 0.5
"""
    skeleton, ratio = skeletonize_trace(raw_py)

    assert "redraw_timer" not in skeleton
    assert "(1.0, 0.0, 0.0)" not in skeleton
    assert "(3.5, 1.0, 0.0)" in skeleton
    assert "scale_x = 2.0" in skeleton
    assert "scale_x = scale_x + 0.5" in skeleton
    assert ratio > 1.5


def test_skeletonize_trace_rust_and_empty_inputs() -> None:
    assert skeletonize_trace("") == ("", 0.0)
    assert skeletonize_trace([]) == ("", 0.0)

    raw_rust = """
// Sure! Let me set up the bounding offset.
// I think 8 is too small, let's adjust to 16.
let mut offset = 8;
let mut offset = 16;
mesh.origin = [0.0, 0.0, 0.0];
mesh.origin = [1.0, 2.0, 0.0];
"""
    skeleton, ratio = skeletonize_trace(raw_rust)
    assert "Sure!" not in skeleton
    assert "offset = 8" not in skeleton
    assert "offset = 16" in skeleton
    assert "[0.0, 0.0, 0.0]" not in skeleton
    assert "[1.0, 2.0, 0.0]" in skeleton
    assert ratio > 1.5


def test_mcp_flight_recorder_green_and_failed_sessions(tmp_path: Path) -> None:
    # Failed session: must return None and emit zero artifacts.
    failed_dir = tmp_path / "failed_out"
    failed_rec = McpFlightRecorder(session_id="sess-fail")
    failed_rec.record_call("get_scene_info", {}, {"objects": ["Cube"]}, ok=True)
    failed_rec.record_call(
        "set_location",
        {"name": "Cube", "location": [99, 99, 99]},
        {"error": "out of bounds"},
        ok=False,
    )
    failed_pair = failed_rec.finalize_session(
        initial_state="Cube at (0, 0, 0)",
        verifier_passed=False,
        error_trace="AssertionError: Cube exceeded bounds",
        out_raw_dir=failed_dir,
        domain="blender_3d",
    )
    assert failed_pair is None
    assert not (failed_dir / HARVESTED_TRACES_FILENAME).exists()

    # Green session: must compress, emit CounterfactualRepairPair, and write JSONL.
    green_dir = tmp_path / "green_out"
    rec = McpFlightRecorder(session_id="sess-ok")
    rec.record_call("get_scene_info", {"thought": "Let me inspect scene"}, {"count": 1}, ok=True)
    rec.record_call("inspect_object", {"name": "Cube"}, {"loc": [0, 0, 0]}, ok=True)
    rec.record_call(
        "set_location",
        {"name": "Cube", "location": [1, 0, 0], "thought": "I think x=1"},
        {"ok": True},
        ok=True,
    )
    rec.record_call("set_location", {"name": "Cube", "location": [9, 9, 9]}, {"err": "fail"}, ok=False)
    rec.record_call(
        "set_location",
        {"name": "Cube", "location": [2, 0, 0], "rationale": "Actually x=2 fits"},
        {"ok": True},
        ok=True,
    )
    rec.record_call("redraw_timer", {}, {}, ok=True)

    pair = rec.finalize_session(
        initial_state="Cube at (0, 0, 0)",
        verifier_passed=True,
        error_trace="Cube overlapped Pillar",
        out_raw_dir=green_dir,
        domain="blender_3d",
    )

    assert isinstance(pair, CounterfactualRepairPair)
    assert pair.source_kind == "mcp_session"
    assert pair.domain == "blender_3d"
    assert pair.broken_state == "Cube at (0, 0, 0)"
    assert pair.error_trace == "Cube overlapped Pillar"
    assert pair.compression_ratio > 1.5
    assert len(pair.digest) == 64
    assert "get_scene_info" not in pair.skeleton_fix
    assert "inspect_object" not in pair.skeleton_fix
    assert "redraw_timer" not in pair.skeleton_fix
    assert "[1,0,0]" not in pair.skeleton_fix
    assert "[9,9,9]" not in pair.skeleton_fix
    assert 'set_location({"location":[2,0,0],"name":"Cube"})' == pair.skeleton_fix

    jsonl_path = green_dir / HARVESTED_TRACES_FILENAME
    assert jsonl_path.exists()
    rows = [json.loads(line) for line in jsonl_path.read_text("utf-8").splitlines() if line.strip()]
    assert len(rows) == 1
    reloaded = CounterfactualRepairPair.from_dict(rows[0])
    assert reloaded == pair


def test_git_diff_invariant_miner_offline_and_temp_repo(tmp_path: Path) -> None:
    # 1. Offline deterministic diff parsing.
    sample_diff = """diff --git a/clamp.py b/clamp.py
index 1111111..2222222 100644
--- a/clamp.py
+++ b/clamp.py
@@ -1,4 +1,4 @@
 def clamp_non_neg(x: int) -> int:
-    # broken: returns negative value
-    return x
+    # fix: clamp below zero
+    return max(0, x)
"""
    offline_pair = GitDiffInvariantMiner.parse_diff_text_to_pair(
        "deadbeef12345678",
        "fix: clamp negative values to zero",
        sample_diff,
    )
    assert offline_pair.pair_id == "git-deadbeef1234"
    assert offline_pair.source_kind == "git_commit"
    assert offline_pair.domain == "python"
    assert "return x" in offline_pair.broken_state
    assert offline_pair.error_trace == "fix: clamp negative values to zero"
    assert "return max(0, x)" in offline_pair.skeleton_fix
    assert offline_pair.compression_ratio > 1.5

    # 2. Non-git path gracefully returns [].
    non_git = tmp_path / "not_a_repo"
    non_git.mkdir()
    assert GitDiffInvariantMiner.mine_fix_commits(non_git) == []
    assert GitDiffInvariantMiner.mine_fix_commits(tmp_path / "missing") == []

    # 3. Real temporary git repo with buggy commit, feat commit, and fix: commits.
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "miner@example.com")
    _git(repo, "config", "user.name", "Trace Miner")

    target = repo / "geometry.py"
    target.write_text(
        "def align_stride(n: int) -> int:\n"
        "    # buggy: missing alignment mask\n"
        "    return n + 7\n",
        encoding="utf-8",
    )
    _git(repo, "add", "geometry.py")
    _git(repo, "commit", "-m", "feat: add initial align_stride helper")

    readme = repo / "README.md"
    readme.write_text("# Geometry\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "chore: add readme")

    target.write_text(
        "def align_stride(n: int) -> int:\n"
        "    # fixed: 8-byte aligned round-up\n"
        "    return (n + 7) & ~7\n",
        encoding="utf-8",
    )
    _git(repo, "add", "geometry.py")
    _git(repo, "commit", "-m", "fix: enforce 8-byte alignment mask in align_stride")

    pairs = GitDiffInvariantMiner.mine_fix_commits(repo, max_commits=10)
    assert len(pairs) == 1
    mined = pairs[0]
    assert mined.source_kind == "git_commit"
    assert mined.domain == "python"
    assert mined.error_trace == "fix: enforce 8-byte alignment mask in align_stride"
    assert "return n + 7" in mined.broken_state
    assert "return (n + 7) & ~7" in mined.verified_fix
    assert "return n + 7 & ~7" in mined.skeleton_fix or "return (n + 7) & ~7" in mined.skeleton_fix
    assert mined.compression_ratio > 1.0
    assert len(mined.digest) == 64
