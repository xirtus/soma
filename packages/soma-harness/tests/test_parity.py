# SPDX-License-Identifier: GPL-3.0-or-later
"""The Python harness and the Rust soma-core agree: the same routing cases, and each side reads
the bundle and experience files the other writes. Rust checks its side in crates/soma-core/tests."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

import soma_contract as sc
from soma import Bundle
from soma.crafts import CraftRouter, MountedCraft
from soma.experience import ExperienceLog

REPO = Path(__file__).resolve().parents[3]
CASES = REPO / "crates" / "soma-core" / "tests" / "data" / "route_cases.json"
DEMO = REPO / "packages" / "soma-contract" / "examples" / "demo.soma"


def test_router_matches_shared_cases():
    data = json.loads(CASES.read_text("utf-8"))
    crafts = []
    for c in data["crafts"]:
        doc = {"kind": "lora", "files": [], "router": {"keywords": c["keywords"], "domains": c["domains"]}}
        if c["group"]:
            doc["router"]["exclusive_group"] = c["group"]
        crafts.append(MountedCraft(c["name"], "0.1.0", c["hash"], Path("."), c["mount"], doc))
    for case in data["cases"]:
        got = CraftRouter(crafts, max_on_demand=case["max_on_demand"]).select(case["prompt"], case["domains"])
        assert [c.name for c in got] == case["want"], case["prompt"]


def _cargo():
    return shutil.which("cargo")


@pytest.mark.skipif(_cargo() is None, reason="needs cargo")
def test_rust_rollback_is_read_by_python(tmp_path):
    """soma-core rolls the example bundle back; the Python harness reads the result and rolls forward."""
    root = tmp_path / "demo.soma"
    shutil.copytree(DEMO, root)
    subprocess.run(
        ["cargo", "run", "-q", "-p", "soma-core", "--features", "std", "--example", "soma-core-cli", "--", "rollback", str(root)],
        cwd=REPO, check=True, capture_output=True,
    )
    b = Bundle(root)
    assert b.active()["epoch"] == 0
    assert b.manifest()["previous_epoch"] == 1
    assert b.journal()[-1]["action"] == "rollback" and b.journal()[-1]["to"] == 0
    assert b.rollback()["epoch"] == 1
    out = subprocess.run(
        ["cargo", "run", "-q", "-p", "soma-core", "--features", "std", "--example", "soma-core-cli", "--", "history", str(root)],
        cwd=REPO, check=True, capture_output=True, text=True,
    ).stdout
    assert "live 1" in out and "journal 2" in out


@pytest.mark.skipif(_cargo() is None, reason="needs cargo")
def test_python_experience_is_read_by_rust(tmp_path):
    log = ExperienceLog(tmp_path / "x.soma" / "experience")
    t = log.append("turn", {"prompt": "no_std"}, session="s", epoch=1, crafts=["blake3:aa"])
    log.append("verdict", {"passed": True}, session="s", ref=t)
    out = subprocess.run(
        ["cargo", "run", "-q", "-p", "soma-core", "--features", "std", "--example", "soma-core-cli", "--", "verified", str(tmp_path / "x.soma")],
        cwd=REPO, check=True, capture_output=True, text=True,
    ).stdout
    assert out.split() == ["verified", "1", t]
