"""Calibration sources (pure Python, no MLX): repo text and the eval-shaped `code` source."""

import json
from pathlib import Path

import pytest

from mlx_recover import calib
from mlx_recover.recipe import CalibConfig, DataConfig

REPO = Path(__file__).resolve().parents[3]


def _rows(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines()]


def _docs(n_synth=6, n_task=3, lines=40):
    docs = []
    for i in range(n_synth):
        body = "".join(f"fn synth_{i}_{j}() -> u32 {{ {j} }}\n" for j in range(lines))
        docs.append({"source": "synth", "id": f"frame/{i}", "text": body})
    for i in range(n_task):
        body = "".join(f"pub struct Task{i}Field{j} {{ x: u8 }}\n" for j in range(lines * 3))
        docs.append({"source": "task", "id": f"t{i}", "text": body})
    return docs


def test_code_mix_quota_and_shortfall(tmp_path):
    docs = _docs()
    out = tmp_path / "c.jsonl"
    res = calib.build_code(str(out), docs, max_rows=20, chunk_chars=300, seed=1)
    assert res["rows"] == 20 and res["rows_by_source"] == {"synth": 10, "task": 10, "repo": 0}
    rows = _rows(out)
    assert sum("synth_" in r["text"] for r in rows) == 10
    # A group that runs short leaves its rows to the next one.
    res = calib.build_code(str(out), docs, max_rows=400, chunk_chars=300, seed=1, mix={"synth": 0.9, "task": 0.1})
    avail = res["available_chunks"]
    assert res["rows"] == avail["synth"] + avail["task"] and res["rows_by_source"]["synth"] == avail["synth"]
    # Zero share means none, even when rows are spare.
    res = calib.build_code(str(out), docs, max_rows=400, chunk_chars=300, seed=1, mix={"synth": 1.0, "task": 0.0})
    assert res["rows_by_source"]["task"] == 0


def test_code_is_deterministic_and_seeded(tmp_path):
    a, b, c = (tmp_path / n for n in ("a", "b", "c"))
    calib.build_code(str(a), _docs(), max_rows=30, chunk_chars=300, seed=5)
    calib.build_code(str(b), _docs(), max_rows=30, chunk_chars=300, seed=5)
    calib.build_code(str(c), _docs(), max_rows=30, chunk_chars=300, seed=6)
    assert a.read_bytes() == b.read_bytes() != c.read_bytes()


def test_code_repo_share_and_skip(tmp_path):
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "evals" / "tasks").mkdir(parents=True)
    (repo / "src" / "lib.rs").write_text("".join(f"// repo line {i}\n" for i in range(200)))
    (repo / "evals" / "tasks" / "sol.rs").write_text("".join(f"// SOLUTION {i}\n" for i in range(200)))
    out = tmp_path / "c.jsonl"
    res = calib.build_code(str(out), _docs(), repos=[str(repo)], mix={"synth": 1, "task": 1, "repo": 1},
                           max_rows=30, chunk_chars=300, seed=0, skip=["evals/tasks/*"])
    text = out.read_text()
    assert res["rows_by_source"]["repo"] > 0 and "repo line" in text and "SOLUTION" not in text


def test_repo_calibration_excludes_eval_sources_by_default(tmp_path):
    repo = tmp_path / "repo"
    (repo / "evals" / "tasks").mkdir(parents=True)
    (repo / "data" / "candidates").mkdir(parents=True)
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "lib.rs").write_text("".join(f"// repo line {i}\n" for i in range(200)))
    (repo / "evals" / "tasks" / "solution.rs").write_text(
        "".join(f"// EVAL_SOLUTION {i}\n" for i in range(200))
    )
    (repo / "data" / "candidates" / "cand.py").write_text(
        "".join(f"# candidate_data = {i}\n" for i in range(200))
    )
    out = tmp_path / "c.jsonl"
    calib.build([str(repo)], str(out), max_rows=20, chunk_chars=200)
    text = out.read_text()
    assert "repo line" in text
    assert "EVAL_SOLUTION" not in text and "candidate_data" not in text
    # Explicit opt-in restores eval/candidate sources when truly intended.
    opt_in = tmp_path / "incl.jsonl"
    calib.build([
        str(repo)
    ], str(opt_in), max_rows=50, chunk_chars=200, include_eval_sources=True)
    incl_text = opt_in.read_text()
    assert "EVAL_SOLUTION" in incl_text or "candidate_data" in incl_text


def test_repos_skip_globs(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "x.py").write_text("".join(f"x = {i}\n" for i in range(400)))
    (tmp_path / "b" / "y.py").write_text("".join(f"y = {i}\n" for i in range(400)))
    out = tmp_path / "r.jsonl"
    calib.build([str(tmp_path)], str(out), skip=["b/*"], chunk_chars=200)
    assert "x = " in out.read_text() and "y = " not in out.read_text()


def test_config_validation():
    with pytest.raises(ValueError, match="repos"):
        CalibConfig(kind="repos")
    with pytest.raises(ValueError, match="mix"):
        CalibConfig(kind="code", mix={"synth": 1, "bogus": 1})
    with pytest.raises(ValueError, match="repo share"):
        CalibConfig(kind="code", mix={"synth": 1, "repo": 1})
    with pytest.raises(ValueError, match="path"):
        DataConfig(hf="x/y", calib={"kind": "code"})


@pytest.mark.skipif(not (REPO / "data" / "calib_docs.py").is_file(), reason="needs the soma repo checkout")
def test_harvester_never_hands_out_scored_tasks(tmp_path):
    pytest.importorskip("blake3")
    docs, summary = calib.code_docs("smoke", synth_per_family=2, data_dir=str(REPO / "data"))
    import sys

    sys.path.insert(0, str(REPO / "data"))
    import calib_docs

    keep, excluded = calib_docs.eligible_tasks(REPO / "evals" / "tasks" / "public", "smoke")
    smoke = {t.id for t in calib_docs.load_suite(REPO / "evals" / "tasks" / "public")
             if calib_docs._prompt_chars(t) <= calib_docs.SMOKE_CHARS}
    assert smoke <= set(excluded) and not smoke & set(summary["tasks"])
    crates = {calib_docs._unit(t) for t in keep}
    scored_crates = {calib_docs._unit(t) for t in calib_docs.load_suite(REPO / "evals" / "tasks" / "public") if t.id in smoke}
    assert not crates & scored_crates
    assert {d["source"] for d in docs} == {"synth", "task"}
    # Starting files only: no reference solution text is in any task document.
    for t in keep:
        for rel in t.editable:
            sol = (t.solution / rel).read_text().strip()
            start = (t.workspace / rel).read_text().strip()
            if sol != start:
                doc = next(d["text"] for d in docs if d["id"] == t.id)
                assert sol not in doc
    full, s2 = calib.code_docs("full", synth_per_family=1, data_dir=str(REPO / "data"))
    assert s2["tasks"] == [] and all(d["source"] == "synth" for d in full)
