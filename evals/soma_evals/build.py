# SPDX-License-Identifier: Apache-2.0
"""Write a task directory from a spec dict. Used by the generators and by `promote`."""
import json
import shutil
from pathlib import Path

from . import TASK_SCHEMA


def _s(x):
    return json.dumps(x, ensure_ascii=False)


def _arr(xs):
    return "[" + ", ".join(_s(x) for x in xs) + "]"


def task_toml(spec):
    v = spec["verify"]
    lines = [f"schema = {_s(TASK_SCHEMA)}", f"id = {_s(spec['id'])}", f"kind = {_s(spec['kind'])}",
             f"title = {_s(spec['title'])}", f"domains = {_arr(spec.get('domains', []))}",
             f"editable = {_arr(spec['editable'])}", f"context = {_arr(spec.get('context', []))}", "",
             "[verify]", f"type = {_s(v['type'])}", f"timeout_s = {int(v.get('timeout_s', 180))}"]
    if v.get("cargo_args"):
        lines.append(f"cargo_args = {_arr(v['cargo_args'])}")
    if v.get("expect_tests"):
        lines.append("expect_tests = [\n" + "".join(f"  {_s(t)},\n" for t in v["expect_tests"]) + "]")
    if v.get("append"):
        lines += ["", "[verify.append]"] + [f"{_s(k)} = {_s(x)}" for k, x in sorted(v["append"].items())]
    if spec.get("source"):
        lines += ["", "[source]"] + [f"{k} = {_s(x)}" for k, x in spec["source"].items()]
    return "\n".join(lines) + "\n"


def _write_tree(root: Path, files):
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            p.write_bytes(content)
        else:
            p.write_text(content)


def write_task(root: Path, spec, overwrite=False):
    """spec: id, kind, title, prompt, editable, verify, workspace{}, hidden{}, solution{}, [context, domains, source]."""
    d = Path(root) / spec["id"]
    if d.exists():
        if not overwrite:
            raise FileExistsError(d)
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / "task.toml").write_text(task_toml(spec))
    (d / "prompt.md").write_text(spec["prompt"].rstrip() + "\n")
    _write_tree(d / "workspace", spec["workspace"])
    _write_tree(d / "hidden", spec.get("hidden", {}))
    _write_tree(d / "solution", spec["solution"])
    return d
