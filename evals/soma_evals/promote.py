# SPDX-License-Identifier: Apache-2.0
"""Turn harvested fix commits into eval tasks.

For a (commit, crate) pair: the crate at the parent commit is the broken workspace, the commit's
tests become the hidden verifier, and the commit's code is the reference solution. A task is kept
only if it fails before and passes after, on this machine, offline.
"""
import io
import json
import re
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from pathlib import Path

from . import rustlex, verify
from .build import write_task
from .task import load_task

_TRAILER = re.compile(r"^(co-authored-by|signed-off-by|claude-session|generated with|🤖).*$", re.I | re.M)


def _git(repo, *args, binary=False):
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.decode(errors='replace')[:300]}")
    return r.stdout if binary else r.stdout.decode(errors="replace")


def _tree(repo, rev, crate):
    """{relpath: bytes} for every file of `crate` at `rev`."""
    tar = tarfile.open(fileobj=io.BytesIO(_git(repo, "archive", "--format=tar", f"{rev}:{crate}", binary=True)))
    out = {}
    for m in tar.getmembers():
        if m.isfile():
            out[m.name] = tar.extractfile(m).read()
    return out


def standalone_cargo_toml(text, root_toml):
    """Make a workspace member's Cargo.toml build on its own."""
    wp = (root_toml.get("workspace") or {}).get("package") or {}
    out, skip = [], False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("["):
            skip = s in ("[lints]", "[workspace]")
        if skip:
            continue
        m = re.match(r"^([\w-]+)(?:\.workspace\s*=\s*true|\s*=\s*\{\s*workspace\s*=\s*true\s*\})\s*$", s)
        if m:
            if m.group(1) in wp:
                out.append(f"{m.group(1)} = {json.dumps(wp[m.group(1)])}")
            continue
        out.append(line)
    return "\n".join(out).rstrip() + "\n\n[workspace]\n"


def clean_message(subject, body):
    subject = re.sub(r"\s*\(#\d+\)\s*$", "", subject).strip()
    body = _TRAILER.sub("", body or "")
    body = re.sub(r"https?://\S+", "", body)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    return subject, body


def build_spec(repo, cand, repo_name, license_id):
    commit, parent, crate = cand["commit"], cand["parent"], cand["crate"]
    before, after = _tree(repo, parent, crate), _tree(repo, commit, crate)
    root = tomllib.loads(_git(repo, "show", f"{commit}:Cargo.toml")) if _has(repo, commit, "Cargo.toml") else {}
    editable = list(cand["editable"])
    workspace, hidden, solution, append = {}, {}, {}, {}
    for rel, data in after.items():
        if rel.startswith("tests/"):
            hidden["overlay/" + rel] = data
        elif rel == "Cargo.toml":
            workspace[rel] = standalone_cargo_toml(data.decode(), root)
        elif rel != "Cargo.lock" and rel not in editable:
            if rel.startswith("src/") and rel.endswith(".rs"):
                # Inline tests in non-editable files are crate tests, never hidden-verifier
                # material; strip them so the workspace cannot leak test code.
                workspace[rel], _ = rustlex.split_tests(data.decode())
            else:
                workspace[rel] = data
    n = 0
    for rel in editable:
        code_b, _ = rustlex.split_tests(before[rel].decode())
        code_a, tests_a = rustlex.split_tests(after[rel].decode())
        workspace[rel], solution[rel] = code_b, code_a
        if tests_a:
            mods = []
            for t in tests_a:
                mods.append(rustlex.rename_mod(t, "soma_hidden_tests" + (f"_{n}" if n else "")))
                n += 1
            name = "append/" + rel.replace("/", "__") + ".tests"
            hidden[name] = "\n\n".join(mods) + "\n"
            append[rel] = name
    lic = (tomllib.loads(workspace["Cargo.toml"]).get("package") or {}).get("license") or license_id
    subject, body = clean_message(cand["subject"], cand.get("body", ""))
    crate_name = crate.rsplit("/", 1)[-1]
    prompt = (f"The crate `{crate_name}` has a defect. This is the report:\n\n> {subject}\n"
              + ("".join(f"> {l}\n" for l in ("\n" + body).splitlines()) if body else "")
              + f"\nFix it by changing only {', '.join('`' + e + '`' for e in editable)}. "
              "Existing behaviour that the report does not mention must stay the same.")
    return {
        "id": f"{crate_name}-{commit[:8]}", "kind": "bugfix", "title": subject[:100],
        "domains": ["rust"], "prompt": prompt, "editable": editable,
        "verify": {"type": "cargo_test", "timeout_s": 300, "append": append},
        "workspace": workspace, "hidden": hidden, "solution": solution,
        "source": {"origin": "harvest", "repo": repo_name, "commit": commit, "parent": parent,
                   "crate": crate, "license": lic or "unknown"},
    }


def _has(repo, rev, path):
    return subprocess.run(["git", "-C", str(repo), "cat-file", "-e", f"{rev}:{path}"],
                          capture_output=True).returncode == 0


def promote_one(repo, cand, out, repo_name, license_id, overwrite=False):
    """Returns (task_dir or None, message)."""
    spec = build_spec(repo, cand, repo_name, license_id)
    if (Path(out) / spec["id"]).exists() and not overwrite:
        return None, "exists"
    sandbox_cmd = verify.sandbox("auto")["cmd"]
    with tempfile.TemporaryDirectory(prefix="soma-promote-") as tmp:
        task = load_task(write_task(Path(tmp), spec))
        b = verify.verify(task, None, sandbox_cmd=sandbox_cmd)
        if b["pass"]:
            return None, "parent commit already passes the commit's tests"
        a = verify.verify(task, verify.solution_files(task), sandbox_cmd=sandbox_cmd)
        if not a["pass"]:
            return None, f"reference fix does not pass ({a['failure']}): {a['log'][-300:]}"
        if not a["tests_ok"]:
            return None, "no tests ran"
    spec["verify"]["expect_tests"] = a["tests_ok"]
    spec["source"]["fails_before"] = b["failure"]
    return write_task(Path(out), spec, overwrite=overwrite), f"fails before ({b['failure']}), {len(a['tests_ok'])} tests"


def main(a):
    repo = Path(a.repo).expanduser()
    name = a.repo_name or repo.resolve().name
    if a.candidates:
        cands = [json.loads(l) for l in open(a.candidates) if l.strip()]
    elif a.commit and a.crate:
        parent = _git(repo, "rev-parse", a.commit + "^").strip()
        commit = _git(repo, "rev-parse", a.commit).strip()
        subject, _, body = _git(repo, "log", "-1", "--format=%s%n%b", commit).partition("\n")
        files = _git(repo, "diff", "--name-only", parent, commit, "--", a.crate + "/src").split()
        cands = [{"commit": commit, "parent": parent, "crate": a.crate, "subject": subject, "body": body,
                  "editable": [f[len(a.crate) + 1:] for f in files]}]
    else:
        sys.exit("promote: give --candidates FILE, or --commit and --crate")
    kept = 0
    for c in cands:
        try:
            d, msg = promote_one(repo, c, a.out, name, a.license, a.overwrite)
        except (RuntimeError, ValueError, KeyError, UnicodeDecodeError) as e:
            d, msg = None, f"error: {e}"
        print(f"{'kept' if d else 'skip'} {c['crate']}@{c['commit'][:8]}: {msg}")
        kept += bool(d)
        if a.limit and kept >= a.limit:
            break
    print(f"{kept} tasks written to {a.out}")
