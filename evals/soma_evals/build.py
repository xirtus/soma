# SPDX-License-Identifier: Apache-2.0
"""Write a task directory from a spec dict. Used by the generators and by `promote`."""
import json
import shutil
from pathlib import Path

from . import TASK_SCHEMA
from .task import safe_rel


def _s(x):
    return json.dumps(x, ensure_ascii=False)


def _arr(xs):
    return "[" + ", ".join(_s(x) for x in xs) + "]"


def task_toml(spec):
    v = spec["verify"]
    timeout_s = v.get("timeout_s", 180)
    timeout_lit = str(int(timeout_s)) if isinstance(timeout_s, int) or float(timeout_s).is_integer() else repr(float(timeout_s))
    lines = [f"schema = {_s(TASK_SCHEMA)}", f"id = {_s(spec['id'])}", f"kind = {_s(spec['kind'])}",
             f"title = {_s(spec['title'])}", f"domains = {_arr(spec.get('domains', []))}",
             f"editable = {_arr(spec['editable'])}", f"context = {_arr(spec.get('context', []))}", "",
             "[verify]", f"type = {_s(v['type'])}", f"timeout_s = {timeout_lit}"]
    if v.get("cargo_args"):
        lines.append(f"cargo_args = {_arr(v['cargo_args'])}")
    if v.get("expect_tests"):
        lines.append("expect_tests = [\n" + "".join(f"  {_s(t)},\n" for t in v["expect_tests"]) + "]")
    if v.get("build_cmd"):
        bc = v["build_cmd"]
        lines.append(f"build_cmd = {_s(bc) if isinstance(bc, str) else _arr(bc)}")
    if v.get("qemu_bin"):
        lines.append(f"qemu_bin = {_s(v['qemu_bin'])}")
    if "qemu_args" in v:
        lines.append(f"qemu_args = {_arr(v['qemu_args'])}")
    if v.get("image"):
        lines.append(f"image = {_s(v['image'])}")
    if "expect_serial" in v:
        lines.append(f"expect_serial = {_arr(v['expect_serial'])}")
    if "forbid_serial" in v:
        lines.append(f"forbid_serial = {_arr(v['forbid_serial'])}")
    if "require_exit_zero" in v:
        lines.append(f"require_exit_zero = {'true' if v['require_exit_zero'] else 'false'}")
    if "allow_timeout_after_expect" in v:
        lines.append(f"allow_timeout_after_expect = {'true' if v['allow_timeout_after_expect'] else 'false'}")
    if v.get("append"):
        lines += ["", "[verify.append]"] + [f"{_s(k)} = {_s(x)}" for k, x in sorted(v["append"].items())]
    if spec.get("source"):
        lines += ["", "[source]"] + [f"{k} = {_s(x)}" for k, x in sorted(spec["source"].items())]
    return "\n".join(lines) + "\n"


def _write_tree(root: Path, files):
    for rel, content in files.items():
        if not safe_rel(rel):
            raise ValueError(f"unsafe path {rel!r}")
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            p.write_bytes(content)
        else:
            p.write_text(content)


def write_task(root: Path, spec, overwrite=False):
    """spec: id, kind, title, prompt, editable, verify, workspace{}, hidden{}, solution{}, [context, domains, source]."""
    tid = spec.get("id")
    if not isinstance(tid, str) or not safe_rel(tid) or Path(tid).name != tid or tid in (".", ".."):
        raise ValueError(f"unsafe task id {tid!r}")
    d = Path(root) / tid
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
