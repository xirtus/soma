"""Tests for headless Blender RL sandbox and synthetic 3D trajectory generator."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
import soma_contract

from mlx_recover.blender_sandbox import (
    BlenderEvalResult,
    HeadlessBlenderSandbox,
    SceneGraphSnapshot,
    SceneObject,
    compute_bbox_reward,
    compute_scene_graph_reward,
    compute_visual_diff_reward,
    discover_blender_binary,
    screen_bpy_script,
)


VALID_MULTI_OBJECT_SCRIPT = """
import bpy
import math
import json
import random
from mathutils import Vector

bpy.ops.wm.read_factory_settings(use_empty=True)

bpy.ops.mesh.primitive_cube_add(size=2.0, location=(1.0, 2.0, 0.5))
cube = bpy.context.active_object
mat = bpy.data.materials.new(name="CeramicWhite")
cube.data.materials.append(mat)

bpy.ops.object.camera_add(location=(6.0, -6.0, 4.0))
cam = bpy.context.active_object

bpy.ops.object.light_add(type="POINT", location=(3.0, 3.0, 5.0))
light = bpy.context.active_object
"""


def test_screen_bpy_script_accepts_allowed_modules() -> None:
    script = """
import bpy
import bmesh
import mathutils
import math
import json
import random

bpy.ops.mesh.primitive_cube_add(size=2.0, location=(0.0, 0.0, 0.0))
"""
    ok, reasons = screen_bpy_script(script)
    assert ok is True
    assert reasons == []


@pytest.mark.parametrize(
    "bad_script",
    [
        "import subprocess\nsubprocess.run(['ls'])",
        "import os\nos.system('rm -rf /tmp/x')",
        "from os import system\nsystem('id')",
        "import socket\nsocket.socket()",
        "import urllib.request\nurllib.request.urlopen('https://example.com')",
        "eval('1 + 1')",
        "exec('x = 1')",
        "import shutil\nshutil.rmtree('/tmp/nope')",
        "def broken(:\n  pass",
        "globals()",
        "getattr((), '__class__')",
        "vars()",
        "x.__class__",
        "().__class__.__bases__",
        "getattr((), '__cl' + 'ass__')",
        "'{0.__class__}'.format(1)",
        "().__getattribute__('__class__')",
    ],
)
def test_screen_bpy_script_blocks_escapes_and_syntax_errors(bad_script: str) -> None:
    ok, reasons = screen_bpy_script(bad_script)
    assert ok is False
    assert len(reasons) >= 1


def test_discover_blender_binary_path_and_none(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_bin = tmp_path / "blender"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    monkeypatch.setattr("mlx_recover.blender_sandbox.shutil.which", lambda name: str(fake_bin))
    assert discover_blender_binary() == fake_bin

    monkeypatch.setattr("mlx_recover.blender_sandbox.shutil.which", lambda name: None)
    monkeypatch.setattr("mlx_recover.blender_sandbox.MACOS_BLENDER_BIN", tmp_path / "missing_blender")
    assert discover_blender_binary() is None


def test_evaluate_script_dry_run_multi_object_rewards() -> None:
    sandbox = HeadlessBlenderSandbox()
    target_objects = ["Cube", "Camera", "LIGHT"]
    # Union bounds: cube spans [0..2, 1..3, -0.5..1.5], camera (6,-6,4), light (3,3,5)
    target_bounds = ((0.0, -6.0, -0.5), (6.0, 3.0, 5.0))

    matched = sandbox.evaluate_script(
        VALID_MULTI_OBJECT_SCRIPT,
        target_objects=target_objects,
        target_bbox_bounds=target_bounds,
        force_dry_run=True,
    )
    assert matched.execution_ok is True
    assert matched.mode == "dry_run_simulator"
    assert matched.scene_graph is not None
    assert len(matched.scene_graph.objects) == 3

    by_type = {obj.obj_type: obj for obj in matched.scene_graph.objects}
    assert by_type["MESH"].name == "Cube"
    assert by_type["MESH"].location == (1.0, 2.0, 0.5)
    assert by_type["MESH"].bbox_min == (0.0, 1.0, -0.5)
    assert by_type["MESH"].bbox_max == (2.0, 3.0, 1.5)
    assert by_type["MESH"].material == "CeramicWhite"
    assert by_type["CAMERA"].location == (6.0, -6.0, 4.0)
    assert by_type["LIGHT"].location == (3.0, 3.0, 5.0)

    assert matched.scene_graph_reward == pytest.approx(1.0)
    assert matched.bbox_reward == pytest.approx(1.0)
    assert 0.99 <= matched.total_reward <= 1.0

    empty_res = sandbox.evaluate_script(
        "",
        target_objects=target_objects,
        target_bbox_bounds=target_bounds,
        force_dry_run=True,
    )
    assert empty_res.execution_ok is True
    assert empty_res.scene_graph is not None
    assert empty_res.scene_graph.objects == []
    assert empty_res.total_reward == 0.0

    mismatched_res = sandbox.evaluate_script(
        "import bpy\nbpy.ops.mesh.primitive_uv_sphere_add(radius=0.5, location=(-20.0, -20.0, -20.0))\n",
        target_objects=target_objects,
        target_bbox_bounds=target_bounds,
        force_dry_run=True,
    )
    assert mismatched_res.execution_ok is True
    assert mismatched_res.scene_graph_reward == 0.0
    assert matched.total_reward > mismatched_res.total_reward > empty_res.total_reward or (
        matched.total_reward > mismatched_res.total_reward >= empty_res.total_reward
    )


def test_evaluate_script_blocks_disallowed_and_missing_binary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("mlx_recover.blender_sandbox.shutil.which", lambda name: None)
    monkeypatch.setattr("mlx_recover.blender_sandbox.MACOS_BLENDER_BIN", tmp_path / "missing")
    sandbox = HeadlessBlenderSandbox()

    blocked = sandbox.evaluate_script("import subprocess\nsubprocess.run(['echo', 'hi'])")
    assert blocked.execution_ok is False
    assert blocked.total_reward == 0.0
    assert "Disallowed import" in blocked.stderr

    no_dry = sandbox.evaluate_script(
        "import bpy\nbpy.ops.mesh.primitive_cube_add()\n",
        allow_dry_run=False,
    )
    assert no_dry.execution_ok is False
    assert no_dry.returncode == 127


def test_wrap_script_syntax_and_epilogue(tmp_path: Path) -> None:
    sandbox = HeadlessBlenderSandbox()
    wrapped = sandbox.wrap_script(
        "import bpy\nbpy.ops.mesh.primitive_cube_add()\n",
        scene_graph_path=tmp_path / "scene_graph.json",
        render_path=tmp_path / "after.png",
    )
    ast.parse(wrapped)
    assert "scene_graph.json" in wrapped
    assert "bpy.ops.render.render" in wrapped.replace("_soma_bpy", "bpy")


def test_generate_synthetic_pair_and_soma_eval_report(tmp_path: Path) -> None:
    sandbox = HeadlessBlenderSandbox()
    start_script = """
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add(size=2.0, location=(0.0, 0.0, 0.0))
"""
    goal_script = """
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add(size=2.0, location=(2.0, 0.0, 1.0))
bpy.ops.object.camera_add(location=(5.0, -5.0, 3.0))
bpy.ops.object.light_add(type="SUN", location=(2.0, 2.0, 6.0))
"""
    target_bounds = ((1.0, -5.0, 0.0), (5.0, 2.0, 6.0))
    record = sandbox.generate_synthetic_pair(
        prompt="Move the cube to (2, 0, 1) and add a camera and sun light.",
        start_script=start_script,
        goal_script=goal_script,
        out_dir=tmp_path,
        target_objects=["Cube", "Camera", "LIGHT"],
        target_bbox_bounds=target_bounds,
        force_dry_run=True,
    )

    expected_keys = {
        "prompt",
        "start_script",
        "goal_script",
        "before_scene",
        "after_scene",
        "before_render",
        "after_render",
        "reward",
    }
    assert expected_keys.issubset(record.keys())
    assert len(record["before_scene"]["objects"]) == 1
    assert len(record["after_scene"]["objects"]) == 3
    assert record["after_scene"]["objects"][0]["location"] == [2.0, 0.0, 1.0]
    assert record["reward"] == pytest.approx(1.0)

    jsonl_lines = (tmp_path / "trajectories.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(jsonl_lines) == 1
    parsed = json.loads(jsonl_lines[0])
    assert parsed["prompt"] == record["prompt"]
    assert parsed["after_scene"]["objects"][1]["obj_type"] == "CAMERA"

    passing_eval = sandbox.evaluate_script(
        goal_script,
        target_objects=["Cube", "Camera", "LIGHT"],
        target_bbox_bounds=target_bounds,
        force_dry_run=True,
    )
    failing_eval = BlenderEvalResult(
        execution_ok=False,
        returncode=2,
        stdout="",
        stderr="SyntaxError",
        scene_graph=None,
        scene_graph_reward=0.0,
        bbox_reward=0.0,
        visual_diff_reward=0.0,
        total_reward=0.0,
        duration_ms=1.5,
        mode="dry_run_simulator",
    )
    report = sandbox.to_soma_eval_report([passing_eval, failing_eval], suite_name="blender_forge_rl")

    assert report["schema"] == "soma.eval_report/0.1"
    assert report["suite"]["id"] == "blender_forge_rl"
    assert report["metrics"]["pass_rate"] == pytest.approx(0.5)
    assert report["metrics"]["mean_reward"] == pytest.approx(0.5)
    assert report["metrics"]["scene_graph_reward"] == pytest.approx(0.5)
    assert report["metrics"]["bbox_reward"] == pytest.approx(0.5)

    # Validate against soma_contract official JSON schema for soma.eval_report/0.1
    soma_contract.validate(report)

    # Round-trip SceneGraphSnapshot serialization check
    snap = SceneGraphSnapshot(
        objects=[
            SceneObject(
                name="Cube",
                obj_type="MESH",
                location=(0.0, 0.0, 0.0),
                bbox_min=(-1.0, -1.0, -1.0),
                bbox_max=(1.0, 1.0, 1.0),
                material=None,
            )
        ]
    )
    assert SceneGraphSnapshot.from_dict(snap.to_dict()) == snap


def test_rewards_are_not_vacuous_without_targets_or_reference() -> None:
    snap = SceneGraphSnapshot(
        objects=[
            SceneObject(
                name="Cube",
                obj_type="MESH",
                location=(0.0, 0.0, 0.0),
                bbox_min=(-1.0, -1.0, -1.0),
                bbox_max=(1.0, 1.0, 1.0),
            )
        ]
    )
    assert compute_scene_graph_reward(snap, []) == 0.0
    assert compute_scene_graph_reward(snap, ["Cube"]) == 1.0
    assert compute_bbox_reward(snap, None) == 0.0
    assert compute_bbox_reward(snap, {}) == 0.0

    render = Path("/tmp/soma_render_does_not_exist.png")
    assert compute_visual_diff_reward(snap, None) == (0.0, False)
    snap_with_missing_render = SceneGraphSnapshot(objects=snap.objects, render_path=render)
    assert compute_visual_diff_reward(snap_with_missing_render, render) == (0.0, False)

    # Existing reference render without a target reference is still inactive, not 1.0.
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        cur = Path(td) / "cur.png"
        cur.write_bytes(b"not-a-real-png")
        snap_cur = SceneGraphSnapshot(objects=snap.objects, render_path=cur)
        assert compute_visual_diff_reward(snap_cur, None) == (0.0, False)
        ref = Path(td) / "ref.png"
        ref.write_bytes(b"different-bytes")
        score, active = compute_visual_diff_reward(snap_cur, ref)
        assert score == 0.0 and active is False  # undecodable images are inactive
