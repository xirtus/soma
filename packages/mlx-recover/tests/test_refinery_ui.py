"""Tests for Fnord's Model Refinery Live Web UI & Studio (`fnords ui`)."""

from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
import soma_contract

from mlx_recover.refinery_ui import make_server


def _http_request(
    url: str,
    *,
    method: str = "GET",
    payload: dict | None = None,
    token: str | None = "test-token",
    headers: dict[str, str] | None = None,
) -> tuple[int, str, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = dict(headers or {})
    if payload is not None:
        req_headers["Content-Type"] = "application/json"
    if token:
        req_headers["X-Fnords-Token"] = token
    req = Request(url, data=data, headers=req_headers, method=method)
    try:
        with urlopen(req, timeout=5) as resp:
            raw = resp.read().decode("utf-8")
            ctype = resp.headers.get("Content-Type", "")
            return resp.status, raw, json.loads(raw) if "application/json" in ctype else {}
    except HTTPError as err:
        raw = err.read().decode("utf-8")
        ctype = err.headers.get("Content-Type", "") if err.headers else ""
        return err.code, raw, json.loads(raw) if "application/json" in ctype else {}


@pytest.fixture()
def studio_env(tmp_path: Path):
    recipes_dir = Path(__file__).resolve().parents[1] / "recipes"
    runs_dir = tmp_path / "runs"
    run_a = runs_dir / "smoke-test-run"
    run_a.mkdir(parents=True)
    state = {
        "recipe": "smoke-qwen3-0.6b",
        "recipe_digest": "abc123def456",
        "stages": {
            "teacher_dump": {
                "stage": "teacher_dump",
                "digest": "1111aaaa",
                "model": "base",
                "status": "done",
                "seconds": 12.4,
                "peak_memory_gb": 2.35,
                "result": {"rows": 128},
            },
            "gate_final": {
                "stage": "validate_gate",
                "digest": "2222bbbb",
                "model": "recover_dwq",
                "status": "done",
                "seconds": 8.2,
                "peak_memory_gb": 3.1,
                "result": {
                    "adapter": "recover_lora",
                    "metrics": {
                        "bits_per_weight": 3.74,
                        "weights_mb": 340.5,
                        "ppl_ratio": 1.042,
                        "kl": 0.0312,
                        "top1_agreement": 0.948,
                    },
                },
            },
        },
    }
    (run_a / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")

    server = make_server(
        "127.0.0.1", 0, recipes_dir=recipes_dir, runs_dir=runs_dir,
        crafts_dir=tmp_path, auth_token="test-token",
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", tmp_path
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_index_html(studio_env):
    base_url, _ = studio_env
    status, body, _ = _http_request(f"{base_url}/")
    assert status == 200
    assert "Fnord's Model Refinery" in body
    assert "Hardware &amp; Memory Lab" in body
    assert "Recipes &amp; Planner" in body
    assert "Live Forge Runs" in body
    assert "Craft Verifier" in body
    # Dynamic selections no longer interpolate into inline JS handlers, and
    # the session token placeholder is substituted.
    assert 'onclick="selectRecipe' not in body
    assert 'onclick="selectRun' not in body
    assert 'data-recipe-file=' in body and 'data-run-id=' in body
    assert "__FNORDS_TOKEN_JSON__" not in body
    assert '"test-token"' in body


def test_api_system(studio_env):
    base_url, _ = studio_env
    status, _, data = _http_request(f"{base_url}/api/system")
    assert status == 200
    assert data["os"]
    assert data["arch"]
    assert isinstance(data["cpu_count"], int) and data["cpu_count"] >= 1
    assert data["total_ram_gb"] is None or data["total_ram_gb"] > 0
    if data["total_ram_gb"] is not None:
        assert 0 < data["recommended_wired_ceiling_gb"] < data["total_ram_gb"]


def test_api_recipes_and_plan_and_traversal(studio_env):
    base_url, _ = studio_env
    status, _, data = _http_request(f"{base_url}/api/recipes")
    assert status == 200
    names = {r["file"] for r in data["recipes"]}
    assert "smoke-qwen3-0.6b.yaml" in names

    status, _, plan_data = _http_request(f"{base_url}/api/plan?recipe=smoke-qwen3-0.6b.yaml")
    assert status == 200
    assert plan_data["name"] == "smoke-qwen3-0.6b"
    assert len(plan_data["stages"]) >= 5
    assert plan_data["stages"][0]["stage"] == "teacher_dump"
    assert plan_data["stages"][0]["digest"]

    # Path traversal must be rejected
    for bad in ("../pyproject.toml", "../../etc/passwd", "/etc/passwd", "foo/bar.yaml"):
        bad_status, _, _ = _http_request(f"{base_url}/api/plan?recipe={bad}")
        assert bad_status in (400, 404)


def test_api_runs_and_detail(studio_env):
    base_url, _ = studio_env
    status, _, data = _http_request(f"{base_url}/api/runs")
    assert status == 200
    assert len(data["runs"]) == 1
    run_summary = data["runs"][0]
    assert run_summary["id"] == "smoke-test-run"
    assert run_summary["status"] == "done"
    assert run_summary["stage_count"] == 2
    assert run_summary["peak_memory_gb"] == 3.1

    status, _, detail = _http_request(f"{base_url}/api/runs/smoke-test-run")
    assert status == 200
    assert detail["recipe"] == "smoke-qwen3-0.6b"
    by_id = {s["id"]: s for s in detail["stages"]}
    assert by_id["gate_final"]["metrics"]["bits_per_weight"] == 3.74
    assert by_id["gate_final"]["metrics"]["ppl_ratio"] == 1.042
    assert by_id["gate_final"]["metrics"]["kl"] == 0.0312
    assert by_id["gate_final"]["metrics"]["top1_agreement"] == 0.948

    # Traversal on runs endpoint must be rejected
    bad_status, _, _ = _http_request(f"{base_url}/api/runs/..%2Fetc")
    assert bad_status in (400, 404)


def _make_valid_craft(craft_dir: Path) -> Path:
    craft_dir.mkdir(parents=True, exist_ok=True)
    weights = craft_dir / "adapters.safetensors"
    weights.write_bytes(b"fake-safetensors-payload-for-test")
    files = soma_contract.build_craft_files(craft_dir)
    base_hash = "blake3:" + ("a" * 64)
    lines = [
        'schema = "soma.craft/0.1"',
        'name = "demo-recover"',
        'version = "0.1.0"',
        'kind = "lora"',
        'license = "Apache-2.0"',
        "",
        "[base]",
        'model_id = "Qwen/Qwen3-0.6B"',
        f'hash = "{base_hash}"',
        "",
        "[adapter]",
        'format = "mlx-lora"',
        "rank = 8",
        "alpha = 16.0",
        'target_modules = ["q_proj", "v_proj"]',
        "fused = false",
        "",
    ]
    for f in files:
        lines += [
            "[[files]]",
            f'path = "{f["path"]}"',
            f'size = {f["size"]}',
            f'hash = "{f["hash"]}"',
            "",
        ]
    (craft_dir / "craft.toml").write_text("\n".join(lines), encoding="utf-8")
    receipts_dir = craft_dir / "receipts"
    receipts_dir.mkdir()
    (receipts_dir / "smoke.json").write_text(
        json.dumps({"schema": "soma.receipt/0.1", "suite": "smoke", "verdict": "pass"}),
        encoding="utf-8",
    )
    return craft_dir


def test_mutating_endpoints_require_token_and_same_origin(studio_env):
    base_url, tmp_path = studio_env
    craft_dir = _make_valid_craft(tmp_path / "auth-craft.craft")

    status, _, data = _http_request(
        f"{base_url}/api/verify-craft", method="POST", payload={"path": str(craft_dir)}, token=""
    )
    assert status == 401 and "error" in data

    status, _, data = _http_request(
        f"{base_url}/api/verify-craft", method="POST", payload={"path": str(craft_dir)}, token="wrong"
    )
    assert status == 401

    status, _, data = _http_request(
        f"{base_url}/api/verify-craft",
        method="POST",
        payload={"path": str(craft_dir)},
        headers={"Origin": "http://evil.example"},
    )
    assert status == 403

    status, _, data = _http_request(
        f"{base_url}/api/agency/blender/eval",
        method="POST",
        payload={"script": "import bpy\n", "force_dry_run": False},
    )
    assert status == 403 and "disabled" in data["error"]


def test_verify_craft_rejects_paths_outside_root(studio_env):
    base_url, tmp_path = studio_env
    outside = tmp_path.parent / f"{tmp_path.name}-outside-craft"
    _make_valid_craft(outside)
    try:
        status, _, res = _http_request(
            f"{base_url}/api/verify-craft",
            method="POST",
            payload={"path": str(outside)},
        )
        assert status == 200
        assert res["ok"] is False
        assert "outside" in res["error"].lower()
        assert res["receipts"] == []
    finally:
        shutil.rmtree(outside, ignore_errors=True)


def test_api_verify_craft_valid_tampered_and_missing(studio_env):
    base_url, tmp_path = studio_env
    craft_dir = _make_valid_craft(tmp_path / "demo-recover.craft")

    # 1. Valid craft
    status, _, res = _http_request(
        f"{base_url}/api/verify-craft",
        method="POST",
        payload={"path": str(craft_dir)},
    )
    assert status == 200
    assert res["ok"] is True
    assert res["name"] == "demo-recover"
    assert res["version"] == "0.1.0"
    assert res["kind"] == "lora"
    assert res["hash"].startswith("blake3:")
    assert res["base_hash"] == "blake3:" + ("a" * 64)
    assert len(res["files"]) == 1
    assert len(res["receipts"]) == 1
    assert res["error"] is None

    # 2. Tampered craft file
    (craft_dir / "adapters.safetensors").write_bytes(b"tampered-bytes!")
    status, _, bad = _http_request(
        f"{base_url}/api/verify-craft",
        method="POST",
        payload={"path": str(craft_dir)},
    )
    assert status == 200
    assert bad["ok"] is False
    assert bad["error"]

    # 3. Missing craft directory
    status, _, missing = _http_request(
        f"{base_url}/api/verify-craft",
        method="POST",
        payload={"path": str(tmp_path / "does-not-exist.craft")},
    )
    assert status == 200
    assert missing["ok"] is False
    assert missing["error"]
