"""Integration tests for Model Agency endpoints and panel in `refinery_ui`."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from mlx_recover.dataset_scout import DOMAIN_PROFILES
from mlx_recover.mlx_muon import MuonAdamWHybrid
from mlx_recover.refinery_ui import make_server
from mlx_recover.scratch_arch import PRESETS, SomaScratchModel, estimate_config_params


def _http_request(
    url: str,
    *,
    method: str = "GET",
    payload: dict | None = None,
    token: str | None = "test-token",
) -> tuple[int, str, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    if token:
        headers["X-Fnords-Token"] = token
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=10) as resp:
            raw = resp.read().decode("utf-8")
            ctype = resp.headers.get("Content-Type", "")
            return resp.status, raw, json.loads(raw) if "application/json" in ctype else {}
    except HTTPError as err:
        raw = err.read().decode("utf-8")
        ctype = err.headers.get("Content-Type", "") if err.headers else ""
        return err.code, raw, json.loads(raw) if "application/json" in ctype else {}


@pytest.fixture()
def agency_server(tmp_path: Path):
    recipes_dir = Path(__file__).resolve().parents[1] / "recipes"
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True)

    server = make_server(
        "127.0.0.1", 0, recipes_dir=recipes_dir, runs_dir=runs_dir,
        crafts_dir=tmp_path, auth_token="test-token",
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_index_html_has_model_agency_panel(agency_server: str) -> None:
    status, body, _ = _http_request(f"{agency_server}/")
    assert status == 200
    assert "Model Agency" in body
    assert "/api/agency/presets" in body
    assert "/api/agency/datasets" in body
    assert "/api/agency/tokenizer/bench" in body
    assert "/api/agency/blender/eval" in body


def test_api_agency_presets(agency_server: str) -> None:
    status, _, data = _http_request(f"{agency_server}/api/agency/presets")
    assert status == 200
    assert "presets" in data
    assert "optimizer_summary" in data
    assert data["optimizer_summary"]["strategy"] == "Muon+AdamW"

    by_name = {item["name"]: item for item in data["presets"]}
    assert set(PRESETS.keys()).issubset(by_name.keys())

    for name, cfg in PRESETS.items():
        entry = by_name[name]
        expected_total, expected_active = estimate_config_params(cfg)
        assert entry["total_params"] == expected_total
        assert entry["active_params"] == expected_active
        assert entry["fp16_mb"] > 0
        assert entry["int4_mb"] > 0
        assert entry["int4_mb"] < entry["fp16_mb"]
        assert "fits_wired_ceiling" in entry
        assert "fits_wired_ceiling_fp16" in entry
        assert "fits_wired_ceiling_4bit" in entry
        if data["recommended_wired_ceiling_gb"] is not None:
            assert isinstance(entry["fits_wired_ceiling"], bool)
            assert isinstance(entry["fits_wired_ceiling_4bit"], bool)

        savings = entry["optimizer_savings"]
        assert savings["muon_params"] + savings["adamw_params"] == expected_total
        assert savings["hybrid_state_bytes"] < savings["pure_adamw_state_bytes"]
        assert 0.0 < savings["savings_pct"] <= 50.0

    # Cross-check analytical Muon+AdamW breakdown against instantiated tiny model.
    tiny_model = SomaScratchModel(PRESETS["soma-tiny-test"])
    actual_stats = MuonAdamWHybrid().memory_stats(tiny_model)
    tiny_savings = by_name["soma-tiny-test"]["optimizer_savings"]
    assert tiny_savings["muon_params"] == actual_stats["muon_params"]
    assert tiny_savings["adamw_params"] == actual_stats["adamw_params"]
    assert tiny_savings["saved_bytes"] == actual_stats["saved_bytes"]


def test_api_agency_datasets_all_and_filtered(agency_server: str) -> None:
    status, _, all_data = _http_request(f"{agency_server}/api/agency/datasets")
    assert status == 200
    assert all_data["domain"] is None
    expected_domains = {"blender_3d", "ancient_historical", "systems_rust_code", "math_reasoning"}
    assert expected_domains.issubset(set(all_data["domains"]))
    assert set(DOMAIN_PROFILES.keys()).issubset(set(all_data["profiles"].keys()))
    for dom in expected_domains:
        cands = all_data["datasets_by_domain"][dom]
        assert len(cands) >= 1
        scores = [c["score"] for c in cands]
        assert scores == sorted(scores, reverse=True)

    status, _, blender_data = _http_request(f"{agency_server}/api/agency/datasets?domain=blender_3d")
    assert status == 200
    assert blender_data["domain"] == "blender_3d"
    assert len(blender_data["candidates"]) >= 1
    first = blender_data["candidates"][0]
    assert {"source", "dataset_id", "license", "downloads", "modality", "score", "url"}.issubset(
        first.keys()
    )

    bad_status, _, bad_data = _http_request(f"{agency_server}/api/agency/datasets?domain=nonexistent_domain")
    assert bad_status == 400
    assert "error" in bad_data


def test_api_agency_tokenizer_bench(agency_server: str) -> None:
    payload = {
        "samples": {
            "rust": "pub fn add(a: i32, b: i32) -> i32 { a + b }\n",
            "math": "Compute 12 * 13 = 156 and 156 / 6 = 26.\n",
        }
    }
    status, _, data = _http_request(
        f"{agency_server}/api/agency/tokenizer/bench",
        method="POST",
        payload=payload,
    )
    assert status == 200
    assert data["backend"] in ("hf_tokenizers", "python_bpe")
    assert isinstance(data["control_tokens"], list) and "<|bos|>" in data["control_tokens"]
    assert set(data["chars_per_token"].keys()) == {"rust", "math"}
    assert data["chars_per_token"]["rust"] > 0.0
    assert data["chars_per_token"]["math"] > 0.0

    # Omitting samples falls back to sensible built-in defaults.
    status_def, _, data_def = _http_request(
        f"{agency_server}/api/agency/tokenizer/bench",
        method="POST",
        payload={},
    )
    assert status_def == 200
    assert len(data_def["chars_per_token"]) >= 2


def test_api_agency_blender_eval(agency_server: str) -> None:
    script = "\n".join(
        [
            "import bpy",
            "bpy.ops.wm.read_factory_settings(use_empty=True)",
            "bpy.ops.mesh.primitive_cube_add(size=2.0, location=(1.0, 2.0, 0.5))",
            "bpy.ops.object.camera_add(location=(6.0, -6.0, 4.0))",
            "bpy.ops.object.light_add(type='POINT', location=(3.0, 3.0, 5.0))",
        ]
    )
    status, _, data = _http_request(
        f"{agency_server}/api/agency/blender/eval",
        method="POST",
        payload={
            "script": script,
            "target_objects": ["Cube", "Camera", "LIGHT"],
            "target_bbox_bounds": [[0.0, -6.0, -0.5], [6.0, 3.0, 5.0]],
            "force_dry_run": True,
        },
    )
    assert status == 200
    assert data["execution_ok"] is True
    assert data["mode"] == "dry_run_simulator"
    assert isinstance(data["blender_binary_found"], bool)
    assert data["scene_graph"] is not None
    assert len(data["scene_graph"]["objects"]) == 3
    assert data["scene_graph_reward"] == pytest.approx(1.0)
    assert data["total_reward"] > 0.9

    # Disallowed escapes are blocked by AST screening in isolated mode.
    bad_status, _, bad_data = _http_request(
        f"{agency_server}/api/agency/blender/eval",
        method="POST",
        payload={"script": "import subprocess\nsubprocess.run(['echo', 'hi'])"},
    )
    assert bad_status == 200
    assert bad_data["execution_ok"] is False
    assert "Disallowed import" in bad_data["stderr"]

    # Missing script returns 400.
    missing_status, _, _ = _http_request(
        f"{agency_server}/api/agency/blender/eval",
        method="POST",
        payload={},
    )
    assert missing_status == 400

    # Live Blender execution is opt-in only from the HTTP API.
    live_status, _, live_data = _http_request(
        f"{agency_server}/api/agency/blender/eval",
        method="POST",
        payload={"script": "import bpy\n", "force_dry_run": False},
    )
    assert live_status == 403 and "disabled" in live_data["error"]
