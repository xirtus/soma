# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

import soma.distill_cli as distill_cli
from soma.distill_cli import (
    CAUSAL_LOSS_WEIGHT,
    DISTILL_CAMPAIGN_SCHEMA,
    DISTILL_ROW_SCHEMA,
    MDLM_LOSS_WEIGHT,
    DomainOrganEntry,
    DomainOrganRouter,
    System2ToSystem1Distiller,
    main,
    run_distill_campaign,
)
from soma.forager import (
    CAPSULE_SCHEMA,
    EGM_VSA_BYTES,
    EGM_VSA_DIM,
    ExtractedFact,
    _atomic_save_safetensors,
    encode_facts_to_vsa,
    query_vsa_object,
)


def test_domain_organ_router_selects_expected_organs_under_1ms(tmp_path: Path) -> None:
    router = DomainOrganRouter()

    rust_routes = router.route_for_task(
        "Implement a Rust MMIO DMA ring buffer with #[repr(C)] and ptr::read_volatile.",
        top_k=2,
    )
    assert rust_routes
    assert rust_routes[0].organ_name == "egm_rust_unsafe"
    assert rust_routes[0].tensor_bytes == 16384
    assert len(rust_routes[0].sha256) == 64
    assert len(rust_routes[0].blake2b) == 64

    blender_routes = router.route_for_task(
        "Use bpy and bmesh.new() to extrude bm.faces and recalc_face_normals on a mesh.",
        top_k=2,
    )
    assert blender_routes
    assert blender_routes[0].organ_name == "egm_blender_mesh"

    ecs_routes = router.route_for_task(
        "Optimize the 60-FPS ECS entity component system tick loop within a 16.6ms frame budget.",
        top_k=2,
    )
    assert ecs_routes
    assert ecs_routes[0].organ_name == "egm_gamedev_ecs"

    # Multi-organ composition like shader passes for BicameralGovernor
    combo_prompt = (
        "Build a Rust MMIO telemetry reader with read_volatile feeding a 60-FPS ECS tick system."
    )
    combo_routes = router.route_for_task(combo_prompt, top_k=2)
    combo_names = {entry.organ_name for entry in combo_routes}
    assert combo_names == {"egm_rust_unsafe", "egm_gamedev_ecs"}

    # Sub-millisecond latency check (average across 100 queries < 1 ms)
    t0 = time.perf_counter()
    for _ in range(100):
        router.route_for_task(combo_prompt, top_k=2)
    avg_ms = ((time.perf_counter() - t0) * 1000.0) / 100.0
    assert avg_ms < 1.0, f"route_for_task too slow: {avg_ms:.4f} ms"

    # Register real 16384-byte cartridges from disk and compose shader passes
    v_rust = encode_facts_to_vsa(
        [ExtractedFact("abi", "MmioRing", "aligned_to", "4096", "MmioRing aligned_to 4096", verified=True)]
    )
    v_ecs = encode_facts_to_vsa(
        [ExtractedFact("ecs", "FrameLoop", "budget_fps", "60", "FrameLoop budget_fps 60", verified=True)]
    )
    rust_path = tmp_path / "egm_rust_unsafe.egm.safetensors"
    ecs_path = tmp_path / "egm_gamedev_ecs.egm.safetensors"
    _atomic_save_safetensors({"egm.vsa_superposition": v_rust}, rust_path)
    _atomic_save_safetensors({"egm.vsa_superposition": v_ecs}, ecs_path)

    reg_rust = router.register_from_file("egm_rust_unsafe", rust_path)
    reg_ecs = router.register_from_file("egm_gamedev_ecs", ecs_path)
    assert reg_rust.sha256 == hashlib.sha256(rust_path.read_bytes()).hexdigest()
    assert reg_ecs.blake2b == hashlib.blake2b(ecs_path.read_bytes(), digest_size=32).hexdigest()

    composed = router.compose_shader_passes(combo_prompt, top_k=2)
    assert set(composed["pass_order"]) == {"egm_rust_unsafe", "egm_gamedev_ecs"}
    assert composed["loaded_cartridges"] == 2
    assert composed["composite_tensor_bytes"] == 16384
    comp_vec = composed["composite_vector"]
    assert isinstance(comp_vec, np.ndarray)
    assert comp_vec.shape == (4096,)
    assert comp_vec.dtype == np.float32
    assert np.isclose(np.linalg.norm(comp_vec), 1.0, atol=1e-4)

    # Custom DomainOrganEntry registration
    custom = router.register(
        DomainOrganEntry(
            organ_name="egm_vulkan_shader",
            domain="vulkan_compute",
            keywords=("vulkan", "spirv", "compute_shader", "descriptor_set"),
        )
    )
    assert custom.organ_name == "egm_vulkan_shader"
    assert router.route_for_task("Bind Vulkan spirv compute_shader descriptor_set", top_k=1)[0].organ_name == "egm_vulkan_shader"


def test_system2_to_system1_distiller_emits_16kb_egm_capsule_and_70_30_jsonl(
    tmp_path: Path,
) -> None:
    verified_wins_path = tmp_path / "verified_wins.jsonl"
    teacher_path = tmp_path / "teacher_absorptions.jsonl"

    wins_rows = [
        {
            "prompt_hash": "0123456789abcdef",
            "prompt": "Define #[repr(C)] DmaDesc with sizeof(DmaDesc) == 16 and alignof(DmaDesc) == 8.",
            "failed_attempts": ["struct DmaDesc { addr: u64 }"],
            "verified_fix": (
                "#[repr(C)]\n"
                "pub struct DmaDesc { pub addr: u64, pub len: u64 }\n"
                "sizeof(DmaDesc) == 16\n"
                "alignof(DmaDesc) == 8\n"
            ),
            "candidates_generated": 16,
            "candidates_pruned_early": 11,
            "candidates_verified": 2,
            "winning_pass_prob": 0.94,
            "latency_us": 4200,
            "domain": "rust_systems",
        },
        {
            "prompt_hash": "deadbeef00001111",
            "failed_attempts": ["broken_ignored"],
            "verified_fix": "pub fn ignored_unverified() {}",
            "verified_by_reality": False,
        },
    ]
    verified_wins_path.write_text(
        "\n".join(json.dumps(r) for r in wins_rows) + "\n",
        encoding="utf-8",
    )

    teacher_rows = [
        {
            "schema": "soma.teacher_absorption/0.1",
            "task_id": "teacher-mmio-01",
            "domain": "rust_systems",
            "teacher_id": "kimi-k3.1-local",
            "verified_by_reality": True,
            "verifier_log": "rustc passed",
            "prompt": "Implement read_mmio_u32 using core::ptr::read_volatile.",
            "completion": (
                "pub fn read_mmio_u32(addr: *const u32) -> u32 {\n"
                "    unsafe { core::ptr::read_volatile(addr) }\n"
                "}\n"
            ),
            "student_failed_attempt": "pub fn read_mmio_u32(addr: *const u32) -> u32 { 0 }",
            "triples": [["read_mmio_u32", "uses", "read_volatile"]],
        },
        {
            "schema": "soma.teacher_absorption/0.1",
            "task_id": "teacher-rejected-02",
            "domain": "rust_systems",
            "verified_by_reality": False,
            "prompt": "Broken teacher candidate",
            "completion": "fn bad() { compile_error!(\"fail\"); }",
        },
    ]
    teacher_path.write_text(
        "\n".join(json.dumps(r) for r in teacher_rows) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "distilled_rust"
    distiller = System2ToSystem1Distiller()
    res = distiller.distill(
        organ_name="egm_rust_unsafe",
        out_dir=out_dir,
        verified_wins_path=verified_wins_path,
        teacher_absorptions_path=teacher_path,
    )

    assert res.organ_name == "egm_rust_unsafe"
    assert res.record_count == 2
    assert res.distill_row_count == 2
    assert res.egm_tensor_bytes == EGM_VSA_BYTES == 16384

    # 1. Exact 16384-byte (4096 x float32) .egm.safetensors
    egm_path = Path(res.egm_path)
    assert egm_path.is_file()
    assert egm_path.name == "egm_rust_unsafe.egm.safetensors"
    tensors = load_file(str(egm_path))
    vsa = tensors["egm.vsa_superposition"]
    assert vsa.shape == (EGM_VSA_DIM,)
    assert vsa.dtype == np.float32
    assert vsa.nbytes == 16384
    assert np.isclose(np.linalg.norm(vsa), 1.0, atol=1e-4)
    assert query_vsa_object(vsa, "DmaDesc", "sizeof", "16") > 0.15
    assert query_vsa_object(vsa, "read_mmio_u32", "uses", "read_volatile") > 0.15

    # 2. Spine-agnostic soma.capsule/0.1
    capsule_path = Path(res.capsule_path)
    assert capsule_path.is_file()
    capsule = json.loads(capsule_path.read_text(encoding="utf-8"))
    assert capsule["schema"] == CAPSULE_SCHEMA == "soma.capsule/0.1"
    assert capsule["spine_agnostic"] is True
    assert capsule["source_arch"] == "spine-agnostic"
    assert capsule["organ_name"] == "egm_rust_unsafe"
    assert capsule["egm_16kb_bytes"] == 16384
    raw_egm = egm_path.read_bytes()
    assert capsule["egm_16kb_sha256"] == hashlib.sha256(raw_egm).hexdigest()
    assert capsule["egm_16kb_blake2b"] == hashlib.blake2b(raw_egm, digest_size=32).hexdigest()
    assert capsule["content_hash"].startswith("blake2b:")
    assert len(capsule["verified_traces"]) == 2

    # 3. distill_70_30.jsonl (70% Causal / 30% MDLM counterfactual repair rows)
    distill_jsonl = Path(res.distill_jsonl_path)
    assert distill_jsonl.is_file()
    rows = [json.loads(ln) for ln in distill_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 2
    for row in rows:
        assert row["schema"] == DISTILL_ROW_SCHEMA
        assert row["verified_by_reality"] is True
        assert row["causal_weight"] == CAUSAL_LOSS_WEIGHT == 0.70
        assert row["mdlm_weight"] == MDLM_LOSS_WEIGHT == 0.30
        assert row["objective"]["mode"] == "bicameral_70_30"
        assert row["failed_attempts"]
        assert row["counterfactual_repair"]["broken"] == row["failed_attempts"][0]
        assert "<MASK>" in row["counterfactual_repair"]["masked_repair_canvas"]


def test_run_distill_campaign_and_cli_blender_bmesh_filters_failures(
    tmp_path: Path, capsys
) -> None:
    traces_jsonl = tmp_path / "blender_traces.jsonl"
    out_dir = tmp_path / "blender_organ_out"

    valid_script_1 = (
        "import bpy\n"
        "import bmesh\n"
        "\n"
        "# build triangle mesh\n"
        "def build_tri_mesh():\n"
        "    bm = bmesh.new()\n"
        "    v1 = bm.verts.new((0.0, 0.0, 0.0))\n"
        "    v2 = bm.verts.new((1.0, 0.0, 0.0))\n"
        "    v3 = bm.verts.new((0.0, 1.0, 0.0))\n"
        "    bm.faces.new((v1, v2, v3))\n"
        "    bm.normal_update()\n"
        "    mesh = bpy.data.meshes.new('TriMesh')\n"
        "    bm.to_mesh(mesh)\n"
        "    bm.free()\n"
        "    assert mesh.vert_count == 3\n"
        "    return mesh\n"
        "\n"
        "build_tri_mesh()\n"
    )
    valid_script_2 = (
        "import bmesh\n"
        "bm = bmesh.new()\n"
        "res = bmesh.ops.create_cube(bm, size=2.0)\n"
        "bmesh.ops.recalc_face_normals(bm, faces=bm.faces)\n"
        "assert len(bm.verts) == 8\n"
        "assert len(bm.faces) == 6\n"
        "bm.free()\n"
    )
    failing_syntax = "import bmesh\ndef broken_mesh(:\n    pass\n"
    failing_blocked_and_uv = (
        "import subprocess\n"
        "import bmesh\n"
        "uv = (1.5, 0.2)\n"
        "bm = bmesh.new()\n"
        "bm.free()\n"
    )
    failing_non_blender = "x = 42\nassert x == 42\n"

    trace_rows = [
        {
            "task_id": "blend-ok-1",
            "prompt": "Build a 3-vertex triangle mesh using bpy and bmesh.",
            "code": valid_script_1,
            "failed_attempts": ["bm = bmesh.new(); bm.faces.new([])"],
        },
        {
            "task_id": "blend-bad-syntax",
            "prompt": "Broken syntax mesh script.",
            "code": failing_syntax,
        },
        {
            "task_id": "blend-bad-blocked-uv",
            "prompt": "Blocked subprocess import and out-of-bounds UV.",
            "code": failing_blocked_and_uv,
        },
        {
            "task_id": "blend-bad-domain",
            "prompt": "Unrelated non-blender script.",
            "code": failing_non_blender,
        },
        {
            "task_id": "blend-ok-2",
            "prompt": "Create a 2.0m bmesh cube with recalculated normals.",
            "code": valid_script_2,
        },
    ]
    traces_jsonl.write_text(
        "\n".join(json.dumps(r) for r in trace_rows) + "\n",
        encoding="utf-8",
    )

    exit_code = main(
        [
            "--source",
            str(traces_jsonl),
            "--verifier",
            "blender-bmesh",
            "--organ",
            "egm_blender_mesh",
            "--out",
            str(out_dir),
        ]
    )
    assert exit_code == 0

    captured = capsys.readouterr()
    summary = json.loads(captured.out)
    assert summary["schema"] == DISTILL_CAMPAIGN_SCHEMA
    assert summary["organ_name"] == "egm_blender_mesh"
    assert summary["verifier"] == "blender-bmesh"
    assert summary["harvested_count"] == 5
    assert summary["passing_count"] == 2
    assert summary["rejected_count"] == 3
    assert summary["crystallized"] is True
    assert summary["egm_tensor_bytes"] == 16384
    assert summary["distill_rows"] == 2

    egm_path = out_dir / "egm_blender_mesh.egm.safetensors"
    assert egm_path.is_file()
    tensors = load_file(str(egm_path))
    vsa = tensors["egm.vsa_superposition"]
    assert vsa.shape == (4096,)
    assert vsa.dtype == np.float32
    assert vsa.nbytes == 16384
    assert np.isclose(np.linalg.norm(vsa), 1.0, atol=1e-4)
    hit = query_vsa_object(vsa, "build_tri_mesh", "defined_in", "blender-bmesh")
    miss = query_vsa_object(vsa, "build_tri_mesh", "defined_in", "unknown_domain")
    assert hit > 0.15
    assert hit > miss + 0.10

    capsule = json.loads((out_dir / "capsule.json").read_text(encoding="utf-8"))
    assert capsule["schema"] == "soma.capsule/0.1"
    assert capsule["organ_name"] == "egm_blender_mesh"
    assert len(capsule["verified_traces"]) == 2
    kept_ids = {t["task_id"] for t in capsule["verified_traces"]}
    assert kept_ids == {"blend-ok-1", "blend-ok-2"}

    distill_rows = [
        json.loads(line)
        for line in (out_dir / "distill_70_30.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(distill_rows) == 2
    assert {r["task_id"] for r in distill_rows} == {"blend-ok-1", "blend-ok-2"}

    # Router can immediately load the crystallized organ directory
    router = DomainOrganRouter()
    loaded = router.load_directory(out_dir)
    assert [e.organ_name for e in loaded] == ["egm_blender_mesh"]
    assert router.get("egm_blender_mesh").egm_path == str(egm_path)


def test_run_distill_campaign_fail_closed_when_all_traces_fail(tmp_path: Path) -> None:
    bad_jsonl = tmp_path / "all_bad.jsonl"
    bad_jsonl.write_text(
        json.dumps({"task_id": "bad-tick", "prompt": "sleep", "code": "import time\ntime.sleep(1)\n"}) + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "empty_out"
    summary = run_distill_campaign(
        source=bad_jsonl,
        verifier="game-tick",
        organ="egm_gamedev_ecs",
        out_dir=out_dir,
    )
    assert summary["crystallized"] is False
    assert summary["passing_count"] == 0
    assert summary["rejected_count"] == 1
    assert not (out_dir / "egm_gamedev_ecs.egm.safetensors").exists()
    assert not (out_dir / "capsule.json").exists()
    assert not (out_dir / "distill_70_30.jsonl").exists()


def test_run_distill_campaign_harvests_git_fix_commits(tmp_path: Path) -> None:
    repo = tmp_path / "ecs_repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "soma@example.com"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Soma Test"], cwd=repo, check=True, capture_output=True)

    spec_file = repo / "ecs_spec.json"
    spec_file.write_text(
        json.dumps({"frame_time_ms": 24.5, "economy": {"sink_rate": 10.0, "faucet_rate": 10.0}}),
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "ecs_spec.json"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "chore: initial ecs spec"], cwd=repo, check=True, capture_output=True)

    spec_file.write_text(
        json.dumps(
            {
                "frame_time_ms": 10.5,
                "economy": {"sink_rate": 10.0, "faucet_rate": 10.0},
                "navmesh": {
                    "nodes": ["spawn", "arena", "goal"],
                    "edges": [["spawn", "arena"], ["arena", "goal"]],
                    "spawn": "spawn",
                    "goal": "goal",
                },
            }
        ),
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "ecs_spec.json"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "fix: enforce 60fps ecs frame_time_ms under 16.6ms"], cwd=repo, check=True, capture_output=True)

    out_dir = tmp_path / "ecs_distilled"
    summary = run_distill_campaign(
        source=repo,
        verifier="game-tick",
        organ="egm_gamedev_ecs",
        out_dir=out_dir,
    )
    assert summary["crystallized"] is True
    assert summary["passing_count"] == 1
    assert summary["egm_tensor_bytes"] == 16384
    assert (out_dir / "egm_gamedev_ecs.egm.safetensors").is_file()


def test_optional_sibling_hooks_dispatch_cleanly(monkeypatch, tmp_path: Path) -> None:
    class _FakeRegistry:
        def verify(self, name: str, code: str) -> tuple[bool, str]:
            return ("ALLOW" in code, f"fake-registry:{name}")

    monkeypatch.setattr(distill_cli, "RealityVerifierRegistry", _FakeRegistry)
    monkeypatch.setattr(
        distill_cli,
        "skeletonize_trace",
        lambda code: code.replace("# noise\n", ""),
    )

    src = tmp_path / "hooked.jsonl"
    src.write_text(
        "\n".join(
            [
                json.dumps({"task_id": "ok-hook", "prompt": "allow", "code": "# noise\nALLOW = True\n"}),
                json.dumps({"task_id": "bad-hook", "prompt": "deny", "code": "DENY = True\n"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "hook_out"
    summary = run_distill_campaign(
        source=src,
        verifier="cargo",
        organ="egm_rust_unsafe",
        out_dir=out_dir,
    )
    assert summary["crystallized"] is True
    assert summary["passing_count"] == 1
    assert summary["rejected_count"] == 1
    rows = [json.loads(line) for line in (out_dir / "distill_70_30.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[0]["completion"] == "ALLOW = True\n"
    assert rows[0]["verifier_log"] == "fake-registry:cargo"
