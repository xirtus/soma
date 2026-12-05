#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Mine a git history for small, test-backed fixes in self-contained Rust crates.

Each output line (JSONL, schema `soma.data.candidate/v1`, see data/schema_v1.md) names one
(commit, crate) pair where:

  * the crate has no dependencies and no build script at that commit, so it builds alone and offline;
  * the non-test code change is small (--max-code-lines);
  * tests changed in the same commit, inline (`#[cfg(test)] mod`) or under tests/.

That is the shape of an eval task: parent commit = broken, commit's tests = verifier, commit's code =
reference fix. `soma-eval promote` turns candidates into tasks and keeps only those that really fail
before and pass after. Nothing here runs code from the repository; it only reads git objects.

    python3 data/harvest_git.py --repo ~/src/Sex --name xirtus/Sex --out data/candidates/sex.jsonl
"""
import argparse
import difflib
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evals"))
from soma_evals import rustlex  # noqa: E402

SCHEMA = "soma.data.candidate/v1"
_FIX = re.compile(r"\b(fix(es|ed)?|bug|wrong|crash|panic|overflow|underflow|off.by.one|regress\w*|correct(s|ed|ly)?|"
                  r"miscompil\w*|broken|leak|race|deadlock|truncat\w*|bounds)\b", re.I)
_API = re.compile(r"^\s*(pub(\([^)]*\))?\s+)?(unsafe\s+|const\s+|async\s+)*(fn|struct|enum|trait|type|mod|static|const)\s+\w")


def git(repo, *args, check=True):
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.decode(errors='replace')[:300]}")
    return r.stdout.decode(errors="replace") if r.returncode == 0 else None


def show(repo, rev, path):
    return git(repo, "show", f"{rev}:{path}", check=False)


def crate_of(path):
    for marker in ("/src/", "/tests/"):
        if marker in path:
            return path.split(marker, 1)[0]
    return None


def is_standalone(repo, rev, crate):
    text = show(repo, rev, f"{crate}/Cargo.toml")
    if text is None:
        return False
    try:
        t = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return False
    if "package" not in t or t.get("dependencies") or t.get("dev-dependencies") or t.get("build-dependencies"):
        return False
    if any(k.startswith("target") for k in t) or t["package"].get("build"):
        return False
    return show(repo, rev, f"{crate}/build.rs") is None


def changed_lines(a, b):
    added, removed = [], []
    for line in difflib.unified_diff(a.splitlines(), b.splitlines(), lineterm="", n=0):
        if line.startswith("+") and not line.startswith("+++"):
            added.append(line[1:])
        elif line.startswith("-") and not line.startswith("---"):
            removed.append(line[1:])
    return added, removed


def commits(repo, since, rev):
    args = ["log", "--no-merges", "--name-status", "--format=%x01%H%x02%P%x02%aI%x02%s%x02%b%x03", rev]
    if since:
        args.insert(1, f"--since={since}")
    for chunk in git(repo, *args).split("\x01")[1:]:
        head, _, names = chunk.partition("\x03")
        h, parent, date, subject, body = head.split("\x02", 4)
        files = [tuple(l.split("\t")) for l in names.strip().splitlines() if "\t" in l]
        yield h, parent.split(" ")[0], date, subject, body.strip(), files


def examine(repo, h, parent, crate, files, a):
    """files: [(status, path)] inside this crate. Returns a partial record or None."""
    src = [(s, p) for s, p in files if "/src/" in p and p.endswith(".rs")]
    tests = [p for s, p in files if "/tests/" in p and p.endswith(".rs") and s[0] in "AM"]
    if not src or any(s[0] != "M" for s, _ in src):  # new/renamed/deleted source files: not a small fix
        return None
    if not is_standalone(repo, h, crate) or not is_standalone(repo, parent, crate):
        return None
    editable, code_lines, inline_tests_changed, adds_api, max_len = [], 0, False, False, 0
    for _, p in src:
        before, after = show(repo, parent, p), show(repo, h, p)
        if before is None or after is None:
            return None
        try:
            code_b, tests_b = rustlex.split_tests(before)
            code_a, tests_a = rustlex.split_tests(after)
        except ValueError:
            return None
        added, removed = changed_lines(code_b, code_a)
        if tests_b != tests_a:
            inline_tests_changed = True
        if added or removed:
            editable.append(p[len(crate) + 1:])
            code_lines += len(added) + len(removed)
            adds_api = adds_api or any(_API.match(l) for l in added)
            max_len = max(max_len, code_b.count("\n"))
    if not editable or not (inline_tests_changed or tests):
        return None
    if code_lines > a.max_code_lines or len(editable) > a.max_files or max_len > a.max_file_lines:
        return None
    return {"crate": crate, "editable": sorted(editable), "test_files": sorted(t[len(crate) + 1:] for t in tests),
            "inline_tests": inline_tests_changed, "code_lines": code_lines, "adds_api": adds_api,
            "largest_file_lines": max_len}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--name", help="public name of the repo, e.g. xirtus/Sex (default: directory name)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rev", default="HEAD")
    ap.add_argument("--since", help="only commits after this date; use it to cut a fresh hidden rotation")
    ap.add_argument("--max-code-lines", type=int, default=60, help="added+removed non-test lines")
    ap.add_argument("--max-files", type=int, default=2)
    ap.add_argument("--max-file-lines", type=int, default=1500)
    a = ap.parse_args()
    repo = Path(a.repo).expanduser()
    name = a.name or repo.resolve().name
    out, seen = [], 0
    for h, parent, date, subject, body, files in commits(repo, a.since, a.rev):
        if not parent:
            continue
        by_crate = {}
        for f in files:
            c = crate_of(f[-1])
            if c:
                by_crate.setdefault(c, []).append((f[0], f[-1]))
        for crate, cf in sorted(by_crate.items()):
            seen += 1
            rec = examine(repo, h, parent, crate, cf, a)
            if not rec:
                continue
            focused = all(f[-1].startswith(crate + "/") for f in files)
            fixish = bool(_FIX.search(subject))
            # Higher is a better eval task: a described bug, in one place, with no new API to guess.
            score = 2 * fixish + 2 * focused + (0 if rec["adds_api"] else 2) + (1 if rec["code_lines"] <= 20 else 0)
            out.append({"schema": SCHEMA, "repo": name, "commit": h, "parent": parent, "date": date,
                        "subject": subject, "body": body if focused else "", **rec,
                        "focused": focused, "fixish": fixish, "score": score})
    out.sort(key=lambda r: (-r["score"], r["date"], r["commit"], r["crate"]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(out)} candidates from {seen} (commit, crate) pairs -> {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
