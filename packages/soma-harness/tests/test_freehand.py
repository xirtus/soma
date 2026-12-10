# SPDX-License-Identifier: GPL-3.0-or-later
import json
import sys

import pytest

from soma.freehand import (
    FREEHAND_SYSTEM_PROMPT,
    FreehandSession,
    SomaMeter,
    recommend_mode,
)


def test_freehand_system_prompt_is_minimalist():
    words = FREEHAND_SYSTEM_PROMPT.split()
    assert len(words) <= 250
    assert 100 <= len(words) <= 220

    lower = FREEHAND_SYSTEM_PROMPT.lower()
    assert "bash" in lower
    assert "transcript.json" in lower
    assert "[soma]" in lower

    # Zero behavioral rules
    for forbidden in ("never", "always", "must", "do not", "don't", "forbidden"):
        assert forbidden not in lower


def test_soma_meter_format():
    line = SomaMeter.format(
        ctx_k=12.34,
        max_k=64,
        cache_pct=87.4,
        elapsed_s=1.26,
        usd=0.01234,
        jepa_p=0.914,
        surprise=0.082,
        tension=0.145,
        crafts="rust-nostd,lean4",
    )
    assert line == (
        "[soma] ctx=12.3k/64k | cache=87% | t=1.3s | usd=$0.0123 | "
        "jepa_p=0.91 | surprise=0.08 | tension=0.14 | crafts=rust-nostd,lean4"
    )

    from_tokens = SomaMeter.format(
        ctx_tokens=16000,
        max_context_tokens=128000,
        cache_pct=50.0,
        elapsed_s=0.5,
        usd=0.0,
        jepa_p=0.5,
        surprise=0.25,
        tension=0.1,
        crafts=["alpha", "beta"],
    )
    assert from_tokens.startswith("[soma] ctx=16.0k/128k | cache=50% | t=0.5s | usd=$0.0000")
    assert from_tokens.endswith("crafts=alpha,beta")


def test_recommend_mode_graduated_autonomy():
    # Smaller local spines start guided when pass rate is below 0.7
    assert recommend_mode(3.0, recent_pass_rate=0.0) == "guided"
    assert recommend_mode(7.0, recent_pass_rate=0.69) == "guided"
    assert FreehandSession.recommend_mode(13.9, recent_pass_rate=0.4) == "guided"

    # Smaller local spines graduate to freehand once recent_pass_rate >= 0.7
    assert recommend_mode(7.0, recent_pass_rate=0.7) == "freehand"
    assert recommend_mode(9.0, recent_pass_rate=0.95) == "freehand"

    # Strong / frontier spines (>= 14B) default to freehand
    assert recommend_mode(14.0, recent_pass_rate=0.0) == "freehand"
    assert recommend_mode(32.0, recent_pass_rate=0.2) == "freehand"
    assert FreehandSession.recommend_mode(72.0, recent_pass_rate=0.0) == "freehand"


def test_run_bash_executes_and_handles_timeout(tmp_path):
    session = FreehandSession(tmp_path / "work", max_context_tokens=64000)
    assert (session.workdir / "transcript.json").exists()

    ok = session.run_bash("pwd && echo hello && echo warn >&2", timeout_s=5.0)
    assert ok["returncode"] == 0
    assert str(session.workdir.resolve()) in ok["stdout"]
    assert "hello" in ok["stdout"]
    assert "warn" in ok["stderr"]
    assert ok["timed_out"] is False
    assert ok["elapsed_s"] >= 0.0

    fail = session.run_bash("exit 7", timeout_s=5.0)
    assert fail["returncode"] == 7
    assert fail["timed_out"] is False

    # Dynamic minimum timeout (1.0s) catches runaway command cleanly
    timed = session.run_bash("sleep 5", timeout_s=1.0)
    assert timed["timed_out"] is True
    assert timed["returncode"] == -1
    assert timed["elapsed_s"] >= 0.9


def test_append_turn_preserves_self_edited_transcript(tmp_path):
    session = FreehandSession(tmp_path / "work")
    meter = SomaMeter.format(ctx_k=1.0, max_k=64, crafts="none")

    session.append_turn("user", "turn 1: inspect files")
    session.append_turn("assistant", "turn 2: huge raw tool output", meter_line=meter)
    session.append_turn("user", "turn 3: prune earlier noisy turn")

    assert len(session.load_transcript()) == 3

    # Model edits transcript.json directly via bash (condensing turns 1-2 into one summary)
    py = sys.executable
    prune_cmd = (
        f'{py} -c \'import json; '
        'p="transcript.json"; '
        't=json.load(open(p)); '
        'condensed=[{"role":"assistant","content":"[condensed] inspected files"}]+t[2:]; '
        'json.dump(condensed, open(p,"w"), indent=2)\''
    )
    res = session.run_bash(prune_cmd, timeout_s=10.0)
    assert res["returncode"] == 0

    # Appending the next turn reloads transcript.json from disk and preserves the model's edits
    next_meter = session.format_meter(cache_pct=90.0, elapsed_s=0.4, jepa_p=0.88)
    updated = session.append_turn("assistant", "turn 4: done", meter_line=next_meter)

    assert len(updated) == 3
    assert updated[0] == {"role": "assistant", "content": "[condensed] inspected files"}
    assert updated[1] == {"role": "user", "content": "turn 3: prune earlier noisy turn"}
    assert updated[2]["role"] == "assistant"
    assert updated[2]["content"] == "turn 4: done"
    assert updated[2]["meter"] == next_meter

    disk_data = json.loads((session.workdir / "transcript.json").read_text("utf-8"))
    assert disk_data == updated


def test_invalid_mode_raises(tmp_path):
    with pytest.raises(ValueError):
        FreehandSession(tmp_path / "bad", mode="autonomous")
