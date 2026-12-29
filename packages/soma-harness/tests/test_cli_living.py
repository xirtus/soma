# SPDX-License-Identifier: GPL-3.0-or-later
"""End-to-end CLI and living organism demo tests for Soma."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from soma import Soma
from soma.cli import main
from soma.demo_living import run_living_demo
from soma.models import Endpoint, ModelRouter


def test_run_living_demo_end_to_end(tmp_path):
    summary = run_living_demo(tmp_path / "demo_run")
    assert summary["passed"] is True
    assert summary["epoch"] == 1
    assert "struct-layout" in summary["mounted_organs"]
    assert summary["critic_metrics"]["n_samples"] >= 30
    assert summary["critic_metrics"]["loss_after"] < summary["critic_metrics"]["loss_before"]
    assert summary["curiosity_priorities"][0][0] == "struct-layout"
    assert len(summary["plasticity_lessons"]) >= 1
    assert len(summary["graph_tension_nodes"]) >= 1
    assert summary["best_of_n"]["winner_is_clean"] is True
    assert summary["best_of_n"]["top_pass_prob"] > summary["best_of_n"]["bottom_pass_prob"]
    assert summary["organ_settled"]["satisfied_clamps"] is True
    assert summary["organ_settled"]["paddings"] == [0, 7, 0]
    assert summary["organ_settled"]["tail"] == 6
    assert summary["organ_settled"]["align"] == 8
    assert summary["organ_settled"]["size"] == 24
    assert Path(summary["bundle_dir"]).is_dir()


def test_cli_demo_and_status_and_organs(tmp_path, capsys):
    demo_dir = tmp_path / "cli_demo"
    assert main(["demo", "--dir", str(demo_dir)]) == 0
    demo_out = capsys.readouterr().out
    assert "=== Soma 4-Tier Living Organism Demo ===" in demo_out
    assert "[Phase A]" in demo_out
    assert "[Phase B]" in demo_out
    assert "[Phase C]" in demo_out
    assert "[Phase D]" in demo_out
    assert "RESULT: PASS" in demo_out

    bundle_dir = demo_dir / "living.soma"
    assert bundle_dir.is_dir()

    # soma status prints critic, organs, and plasticity lines when present
    assert main(["status", "-C", str(bundle_dir)]) == 0
    status_out = capsys.readouterr().out
    assert "bundle   soma-living-demo" in status_out
    assert "critic   calibrated" in status_out
    assert "organs   1  (struct-layout)" in status_out
    assert "plasticity  notes=" in status_out

    # soma organs list
    assert main(["organs", "list", "-C", str(bundle_dir)]) == 0
    organs_out = capsys.readouterr().out
    assert "struct-layout 0.1.0" in organs_out
    assert "arch=egm" in organs_out
    assert "trigger=yes" in organs_out


def test_cli_organs_list_empty_bundle(bundle, capsys):
    assert main(["organs", "list", "-C", str(bundle.root)]) == 0
    out = capsys.readouterr().out
    assert "no organs mounted" in out


def test_cli_critic_status_and_calibrate(bundle, llm, capsys):
    # Initially uncalibrated
    assert main(["critic", "status", "-C", str(bundle.root)]) == 0
    out = capsys.readouterr().out
    assert "critic   uncalibrated" in out

    # Empty calibrate is a clean no-op
    assert main(["critic", "calibrate", "-C", str(bundle.root)]) == 0
    assert "no samples to calibrate" in capsys.readouterr().out

    # Record verified turns + surprise replay failures
    url, _ = llm
    s = Soma(bundle, ModelRouter([Endpoint("local", url)]))
    for i in range(4):
        r = s.respond(f"Write repr(C) struct Header {i}", session="s-cal")
        s.record_verdict(r.turn_id, True, verifier="cargo test", session="s-cal")
    for i in range(4):
        s.record_verdict(
            f"fail-{i}",
            False,
            verifier="cargo test",
            detail="Missing padding before u64",
            prompt=f"Write repr(C) struct Header {i}",
            response="fn broken() { todo!() }",
            failure_mode="compile_error",
            category="struct-layout",
        )

    assert main(["critic", "calibrate", "-C", str(bundle.root), "--epochs", "20"]) == 0
    cal_out = capsys.readouterr().out
    assert "calibrated: n=" in cal_out
    assert "loss=" in cal_out

    assert main(["critic", "status", "-C", str(bundle.root)]) == 0
    st_out = capsys.readouterr().out
    assert "critic   calibrated" in st_out
    assert "runs     1" in st_out


def test_cli_plasticity_subcommands(bundle, capsys):
    s = Soma(bundle, ModelRouter([]))
    s.record_verdict(
        "t-1",
        False,
        verifier="cargo test",
        detail="Align u64 field to 8 bytes in repr(C) struct",
        prompt="Compute layout for Header { tag: u8, seq: u64 }",
        response="struct Header { tag: u8, seq: u64 }",
        failure_mode="invariant_violation",
        category="struct-layout",
    )
    s.plasticity.graph.upsert_node("Header", "struct", label="repr(C) Header", energy=0.9)
    s.plasticity.graph.upsert_node("align8", "invariant", label="8-byte align", energy=0.3)
    s.plasticity.graph.add_edge("Header", "align8", "violates", weight=1.0)
    s.plasticity.graph.propagate_tension(steps=2, damping=0.6)
    s.plasticity.save()

    # plasticity status
    assert main(["plasticity", "status", "-C", str(bundle.root)]) == 0
    st_out = capsys.readouterr().out
    assert "notes    1" in st_out
    assert "graph    2 nodes, 1 edges" in st_out
    assert "replay   1 entries" in st_out
    assert "struct-layout=" in st_out

    # plasticity graph
    assert main(["plasticity", "graph", "-C", str(bundle.root)]) == 0
    gr_out = capsys.readouterr().out
    assert "Active relational tensions:" in gr_out
    assert "Header --violates--> align8" in gr_out

    # plasticity replay
    assert main(["plasticity", "replay", "-C", str(bundle.root), "-n", "5"]) == 0
    rp_lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(rp_lines) == 1
    rec = json.loads(rp_lines[0])
    assert rec["category"] == "struct-layout"
    assert rec["passed"] is False

    # plasticity reset (clears fast weights & graph, keeps replay)
    assert main(["plasticity", "reset", "-C", str(bundle.root)]) == 0
    assert "plasticity reset" in capsys.readouterr().out

    assert main(["plasticity", "status", "-C", str(bundle.root)]) == 0
    st_after = capsys.readouterr().out
    assert "notes    0" in st_after
    assert "graph    0 nodes, 0 edges" in st_after
    assert "replay   1 entries" in st_after

    # plasticity reset --all clears replay too
    assert main(["plasticity", "reset", "--all", "-C", str(bundle.root)]) == 0
    capsys.readouterr()
    assert main(["plasticity", "replay", "-C", str(bundle.root)]) == 0
    assert "no surprise replay entries" in capsys.readouterr().out


def test_cli_ask_best_of_n(bundle, llm, capsys):
    url, seen = llm
    (bundle.root / "models.toml").write_text(
        f'[[models]]\nname = "local"\nbase_url = "{url}"\nmodel = "test"\nroles = ["chat"]\n',
        encoding="utf-8",
    )
    assert main(["ask", "Write a repr(C) struct Header", "--best-of", "2", "-C", str(bundle.root)]) == 0
    out = capsys.readouterr().out
    assert out.strip().startswith("echo:")
    assert len(seen) == 2

    # Verify best_of_n metadata was recorded in the experience log
    turns = list(Soma(bundle).log.read(kind="turn"))
    assert len(turns) == 1
    assert turns[0]["data"]["best_of_n"] == 2
    assert "critic" in turns[0]["data"]


def test_cli_invalid_gen_specs_exit_2(bundle, capsys):
    for cmd in (
        ["work", "-C", str(bundle.root), "--gen", "frame:abc"],
        ["work", "-C", str(bundle.root), "--gen", "frame:0"],
        ["tune", "reward", "-C", str(bundle.root), "--gen", "frame:abc"],
        ["tune", "reward", "-C", str(bundle.root), "--gen", "frame:-2"],
    ):
        assert main(cmd) == 2
        err = capsys.readouterr().err
        assert "invalid --gen" in err


def test_cli_missing_optional_dependency_is_clean(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "soma.grand_benchmark", None)
    assert main(["benchmark"]) == 1
    err = capsys.readouterr().err
    assert "missing optional dependency" in err
    assert "Traceback" not in err


def test_cli_serve_uses_v2_server(bundle, monkeypatch):
    calls = []

    class FakeServer:
        base_url = "http://127.0.0.1:0"

        def serve_forever(self):
            calls.append("serve")

        def shutdown(self):
            calls.append("shutdown")

        def server_close(self):
            calls.append("close")

    def fake_make(b, *, host, port, api_token=None):
        calls.append(("make", host, port, api_token))
        return FakeServer()

    monkeypatch.setattr("soma.server_v2.make_living_server_v2", fake_make)
    assert main(["serve", "-C", str(bundle.root), "--port", "9999", "--token", "tok"]) == 0
    assert ("make", "127.0.0.1", 9999, "tok") in calls
    assert "serve" in calls and "shutdown" in calls and "close" in calls
