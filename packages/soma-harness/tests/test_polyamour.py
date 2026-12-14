# SPDX-License-Identifier: GPL-3.0-or-later
import json

import pytest
import soma_contract as sc
from soma.cli import main
from soma.polyamour import ingest
from soma.tune import check_rows, TuneError


def wire(**overrides):
    mesh = {"positions": [[0, 0, 0], [1, 0, 0], [0, 1, 0]], "faces": [[0, 1, 2]]}
    doc = dict(goal="Repair flippéd face", initial_mesh_ir=mesh,
               tool_call_sequence=[{"op": "flip_faces", "faces": [0]}, {"op": "flip_faces", "faces": [0]}],
               verifier_diagnostics=[{"passed": False, "error": "winding"}, {"passed": True}],
               repair_diff={"before": [0, 2, 1], "after": [0, 1, 2]},
               final_passing_state={"passed": True, "mesh_ir": mesh})
    payload = json.dumps({**doc, **overrides}, separators=(",", ":"), ensure_ascii=False).encode()
    payload = payload.replace(b'[1,0,0]', b'[1e0,0,0]')
    return payload[:-1] + b',"blake3_receipt":"' + sc.hash_bytes(payload).encode() + b'"}\n'


def test_cli_tune_compatible_and_deduplicated(tmp_path, capsys):
    src, dst = tmp_path / "trace", tmp_path / "chat"
    src.write_bytes(wire() * 2 + wire(goal="Restore winding"))
    assert main(["ingest-polyamour", str(src), "--out", str(dst)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["duplicates"] == 1 and summary["dataset_hash"] == sc.hash_file(dst)
    rows, stats = check_rows(dst.read_text())
    assert stats["rows"] == 2
    user, answer = rows[0]["messages"]
    assert "winding" in user["content"] and "after" not in user["content"]
    assert json.loads(answer["content"]) == {"op": "flip_faces", "faces": [0]}


@pytest.mark.parametrize("bad", [
    wire().replace(b"Repair", b"Repack"), wire().replace(b"1e0", b"1.0"),
    wire().replace(b'{"goal"', b'{"goal":"duplicate","goal"'),
    wire(verifier_diagnostics=[{"passed": 0}, {"passed": 1}]),
    wire(verifier_diagnostics=[{"passed": True}, {"passed": True}]),
    wire(final_passing_state={"passed": False}), wire(repair_diff={}),
    wire(tool_call_sequence=[{"op": "bad"}]), wire(goal=" "), wire(initial_mesh_ir={}),
    wire().replace(b"1e0", b"NaN"), b'{"broken":',
])
def test_reject_bad_lines_without_partial_write(tmp_path, bad):
    src, dst = tmp_path / "trace", tmp_path / "chat"
    src.write_bytes(wire() + bad)
    dst.write_bytes(b"previous")
    with pytest.raises(TuneError, match="trace:2:"):
        ingest(src, dst)
    assert dst.read_bytes() == b"previous"


def test_reject_empty_and_in_place(tmp_path):
    src = tmp_path / "trace"
    src.write_bytes(b"")
    with pytest.raises(TuneError, match="no rows"):
        ingest(src, tmp_path / "chat")
    with pytest.raises(TuneError, match="must differ"):
        ingest(src, src)
