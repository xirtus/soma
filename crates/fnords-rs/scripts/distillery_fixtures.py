#!/usr/bin/env python3
"""Write tests/fixtures/distillery.json: what the Python distillery does on scripted teachers.

The Rust port (src/distillery) replays every case in tests/distillery.rs and must produce the
same values and the same file bytes. Regenerate after changing the Python distillery:

    pip install -e packages/soma-contract -e "packages/mlx-recover[soma]"
    python crates/fnords-rs/scripts/distillery_fixtures.py
"""

from __future__ import annotations

import contextlib
import http.server
import json
import os
import random
import shlex
import subprocess
import sys
import tempfile
import threading
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlparse

import soma_contract as sc
import tomli_w

from mlx_recover.distillery import craft, handbook as hb
from mlx_recover.distillery.teacher import PolicyError, load_teachers

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "distillery.json"
CREATED_AT = "2026-01-02T03:04:05Z"

SOURCE = """\
## HDA controller registers
GCAP   offset 0x00, 2 bytes   Global Capabilities
GCTL   offset 0x08, 4 bytes   Global Control
The CORB size register CORBSIZE lives at offset 0x4E.
Merging produces a new craft with `provenance.method = "merge"` and parents listed.
Sample rate is **48000** Hz; the ratio is 0.5 and DMA is enabled: true.
Größe des Puffers: 4096 Bytes (fest).
"""


class Scripted:
    name = "scripted"

    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def ask(self, prompt, *, system="", temperature=0.0, seed=None):
        self.calls.append({"prompt": prompt, "system": system, "temperature": temperature, "seed": seed})
        return self.replies[(len(self.calls) - 1) % len(self.replies)]


class FixedNow:
    @staticmethod
    def now(tz=None):
        from datetime import datetime, timezone

        return datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)


@contextlib.contextmanager
def in_tmp():
    old = os.getcwd()
    with tempfile.TemporaryDirectory() as d:
        os.chdir(d)
        try:
            yield Path(d)
        finally:
            os.chdir(old)


def J(x):
    return json.dumps(x)


def tree(root: Path) -> dict:
    return {str(p.relative_to(root)): p.read_text() for p in sorted(root.rglob("*")) if p.is_file()}


def entry_in(d: dict) -> hb.Entry:
    e = hb.Entry(d["key"], d["value"], d["origin"], d.get("quote", ""), d.get("source", ""))
    e.checks, e.level = [dict(c) for c in d.get("checks", [])], d.get("level", "unverified")
    return e


def E(key, value, origin="source", level="unverified", quote="", source="", checks=()):
    return {"key": key, "value": value, "origin": origin, "quote": quote, "source": source, "checks": list(checks), "level": level}


# ---- small pieces ------------------------------------------------------------------------------

TEXTS = [
    "",
    "  GCTL   offset `0x08`,\t4 *bytes*.  ",
    "new craft with provenance.method = \"merge\"...",
    "Ends with ellipsis… ",
    "trailing dots. . .",
    "NBSP and em space line sep\x1cfs\x1fus\x85nel",
    "ÄÖÜ ẞ İstanbul ΣΑΣ",
    "Hash format",
    "GCTL Offset.Width (bytes)",
    "..a..b..",
    "__x__.--y--",
    "!!!",
    "hda.gctl.offset",
    "%rdi",
    "`%rdi`",
    '"quoted"',
    "'single'",
    "null",
    "None",
    " NULL ",
    "I think it might be\none of several things",
    "x" * 64,
    "x" * 65,
    "é" * 64,
    '{"value": "%rdi"}',
    '{"value": null}',
    '{"other": 1} then {"value": 7}',
    '{"value": [1, 2]}',
    '{"value": {"a": 1}}',
    'Sure! ```json\n{"value": 0.5}\n```',
    '[{"key": "GCTL Offset", "value": "0x08", "quote": "GCTL   offset 0x08"}, {"key": "hda.gcap", "val',
    '{"a": {"b": {"c": 1}}} {"d": [ {"e": 2} ]} {broken {"f": true}',
    '{"a": 1, "a": 2, "b": 1e2, "c": -3, "d": 1.0, "e": 1e-7, "f": 123456789012345678}',
    '{"s": "caf\\u00e9 \\n \\"x\\"", "t": "😀"} trailing {',
    "{}{}",
    '{"value": false}',
    '{"value": "  spaced  "}',
    "a\r\nb\rc\nd\x0be\x0cf\x1cg\x1dh\x1ei\x85j k l\n",
    "\n\nx\n\n",
    "key\tquestion with\ttabs",
]

STRS = ['"text"', "4", "-7", "0.5", "4.0", "1e-07", "1e22", "100000.0", "true", "false", "null", "123456789012345678", '"0x08"']

SHLEX = [
    "",
    "python tools/probe.py {entry}",
    "sh -c 'exit 1'",
    "a 'b c' \"d e\" f\\ g",
    "a \"b\\\"c\\\\d\\ne\" '\\n'",
    "''  \"\"  x",
    "a\tb\nc  ",
    "pre'fix'\"ed\"post",
    "comment # not a comment",
    "unterminated 'quote",
    'unterminated "quote',
    "trailing\\",
    "üñí 'cödé'",
]

URLS = [
    "https://api.example.com/v1",
    "https://API.Together.xyz:8443/v1/",
    "http://user:pw@Host.local:1234/v1",
    "http://127.0.0.1:8080/v1",
    "http://[::1]:8080/v1",
    "http://localhost",
    "localhost:8080/v1",
    "//bare.host/v1",
    "not a url",
    "https://host?x=1",
    "https://host#frag",
]

RANDOM = [(0, 10, 1), (0, 10, 3), (1, 5, 5), (7, 21, 5), (7, 22, 5), (7, 30, 6), (3, 100, 6), (3, 200, 50), (42, 1000, 7), (2**40 + 5, 50, 9), (0, 1, 1), (0, 0, 0), (9, 46, 6), (9, 85, 6), (9, 86, 6)]

TOMLS = [
    {"schema": "x", "name": 'a"b\\c\n\té\x7f\x01', "entries": 1, "levels": {"verified": 1, "a b": 2}, "teacher": {}, "tool": "t",
     "sources": [{"path": "p", "hash": "h"}, {"path": "q", "hash": "h2"}]},
    {"levels": {"verified": 1}, "teacher": {"name": "x"}, "tool": "t", "sources": []},
    {"a": 1, "sources": [{"path": "docs/spec.md", "hash": "blake3:" + "ab" * 32}, {"path": "s", "hash": "h"}], "z": True},
    {"sources": [{"path": "x" * 80, "hash": "h"}], "f": 0.5, "g": 1e-7},
    {"only": {"nested": {"deep": 1}}, "list": [1, "two", [3]]},
]

DUMPS = [
    '{"b": [1, 2.0, null, true], "a": "é\\n\\u0001\\u007f😀", "c": {"z": {}, "y": []}, "d": 1e-06, "e": 1e+16}',
    '[]',
    '{"messages": [{"role": "user", "content": "naïve “quotes” \\t"}, {"role": "assistant", "content": "ok"}], "meta": {"n": 1, "w": 0.25}}',
    '"just a string"',
    '[{"k": []}, [[]], {}]',
]


def small_pieces():
    def parse_objects(s):
        return hb.parse_objects(s)

    def split_tab(s):
        return s.split("\t", 1)

    text = [
        {"s": s, "norm": hb._norm(s), "norm_quote": hb._norm_quote(s), "slug_key": hb.slug_key(s), "parse_objects": parse_objects(s),
         "parse_value": hb.parse_value(s), "key_ok": bool(hb.KEY_RE.match(s)), "splitlines": s.splitlines(), "strip": s.strip(), "tail5": s[-5:]}
        for s in TEXTS
    ]
    strs = [{"json": s, "str": str(json.loads(s))} for s in STRS]
    sh = []
    for s in SHLEX:
        try:
            sh.append({"s": s, "argv": shlex.split(s)})
        except ValueError as e:
            sh.append({"s": s, "argv": None, "error": str(e)})
    urls = [{"url": u, "host": urlparse(u).hostname or ""} for u in URLS]
    rnd = []
    for seed, n, k in RANDOM:
        r = random.Random(seed)
        picked = r.sample(range(n), k)
        order = list(range(n))
        r.shuffle(order)
        rnd.append({"seed": seed, "n": n, "k": k, "sample": picked, "shuffle": order})
    tomls = [{"doc": d, "text": tomli_w.dumps(d)} for d in TOMLS]
    dumps = []
    for s in DUMPS:
        v = json.loads(s)
        dumps.append({"json": s, "compact": json.dumps(v), "unicode": json.dumps(v, ensure_ascii=False), "indent": json.dumps(v, indent=1),
                      "indent_sorted": json.dumps(v, indent=1, sort_keys=True)})
    paths = [{"p": p, "str": str(Path(p))} for p in ["a/b", "./a//b/", "a/./b", "../docs/a.md", ".", "", "/abs/x/", "a/../b"]]
    return {"text": text, "str": strs, "shlex": sh, "hostname": urls, "random": rnd, "toml": tomls, "dumps": dumps, "paths": paths}


# ---- handbook ----------------------------------------------------------------------------------

EXTRACT = [
    {"source": SOURCE, "chunk_chars": 2000, "replies": [J([
        {"key": "hda.gctl.offset", "value": "0x08", "quote": "GCTL   offset 0x08, 4 bytes"},
        {"key": "hda.gctl.width_bytes", "value": 4, "quote": "GCTL offset 0x08, 4 bytes"},
        {"key": "hda.gcap.offset", "value": "0x02", "quote": "GCAP   offset 0x00, 2 bytes"},
        {"key": "hda.statests.offset", "value": "0x0E", "quote": "STATESTS offset 0x0E"},
        {"key": "!!!", "value": 1, "quote": "x"},
        {"key": "Provenance Method", "value": "merge", "quote": 'new craft with provenance.method = "merge"...'},
        {"key": "audio.rate_hz", "value": 48000, "quote": "Sample rate is 48000 Hz"},
        {"key": "audio.ratio", "value": 0.5, "quote": "the ratio is 0.5"},
        {"key": "audio.dma", "value": True, "quote": "DMA is enabled: true."},
        {"key": "audio.dma_off", "value": False, "quote": "DMA is enabled: true."},
        {"key": "buf.size", "value": 4096, "quote": "GRÖSSE des Puffers: 4096 Bytes"},
        {"key": "buf.groesse", "value": 4096, "quote": "größe des puffers: 4096 bytes (fest)"},
        {"key": "no.value", "quote": "GCAP"},
        {"key": "null.value", "value": None, "quote": "GCAP"},
        {"key": "list.value", "value": [1], "quote": "GCAP"},
        {"key": "obj.value", "value": {"a": 1}, "quote": "GCAP"},
        {"key": 42, "value": "0x00", "quote": "offset 0x00"},
        {"key": None, "value": "0x00", "quote": "offset 0x00"},
        {"value": "0x00", "quote": "offset 0x00"},
        {"key": "no.quote", "value": "0x00"},
        {"key": "num.quote", "value": 2, "quote": 2},
        {"key": "empty.value", "value": "", "quote": "GCAP   offset"},
        {"key": "float.int", "value": 4.0, "quote": "4 bytes"},
    ])]},
    {"source": SOURCE, "chunk_chars": 60, "replies": [
        '[{"key": "GCTL Offset", "value": "0x08", "quote": "GCTL   offset 0x08"}, {"key": "hda.gcap", "val',
        "no json here",
        '```json\n[{"key": "hda.corbsize.offset", "value": "0x4E", "quote": "CORBSIZE lives at offset 0x4E"}]\n```',
    ]},
    {"source": "", "chunk_chars": 2000, "replies": ["[]"]},
    {"source": "é" * 5 + "😀" * 4 + " x = 1", "chunk_chars": 4, "replies": ['{"key": "x", "value": 1, "quote": "x = 1"}']},
]

PROPOSE = [
    {"replies": [J({"value": "0x4E"})], "samples": 5, "min_agree": 0.8, "key": "hda.corbsize.offset", "question": "Offset of CORBSIZE?"},
    {"replies": [J({"value": "0x4E"}), J({"value": "0x4C"}), J({"value": "0x40"})], "samples": 5, "min_agree": 0.8, "key": "k", "question": "?"},
    {"replies": [J({"value": None}), "I think it might be\none of several things"], "samples": 5, "min_agree": 0.8, "key": "k", "question": "?"},
    {"replies": ["%rdi", "`%rdi`", '{"value": "%rdi"}'], "samples": 3, "min_agree": 0.8, "key": "abi.arg0", "question": "?"},
    {"replies": [J({"value": 78}), J({"value": "78"}), "78", J({"value": 78.0}), J({"value": 78})], "samples": 5, "min_agree": 0.8, "key": "k", "question": "?"},
    {"replies": ["B", "a", "A", "b", "c"], "samples": 5, "min_agree": 0.4, "key": "tie", "question": "?"},
    {"replies": [J({"value": True}), "true", "True", J({"value": [1]}), J({"value": True})], "samples": 5, "min_agree": 0.8, "key": "flag", "question": "?"},
    {"replies": [J({"value": "x"})], "samples": 4, "min_agree": 1.0, "key": "all", "question": "multi\nline question"},
]

RESOLVE = [
    {"min_level": "verified", "entries": [E("x.y", 1, level="verified"), E("x.y", 2, level="verified")]},
    {"min_level": "consistent", "entries": [E("x.y", 1, level="verified"), E("x.y", 2, "teacher_proposed", "consistent")]},
    {"min_level": "verified", "entries": [
        E("b", "0x08", level="verified"), E("a", 1, "teacher_proposed", "consistent"), E("b", "0X08 ", level="verified"),
        E("b", "0x09", "teacher_proposed", "consistent"), E("b", "0x08", "teacher_proposed", "unverified"), E("c", None, "teacher_proposed"),
        E("a", 1, level="verified", quote="later but better"), E("d", True, level="verified"), E("d", "true", level="verified"),
    ]},
    {"min_level": "consistent", "entries": [
        E("k", "a", "teacher_proposed", "consistent"), E("k", "b", "teacher_proposed", "consistent"), E("k", "c", level="unverified"),
        E("m", 0.5, "teacher_proposed", "consistent"), E("m", "0.5", "teacher_proposed", "consistent"), E("m", 0.25, "teacher_proposed"),
    ]},
]

GOOD = E("hda.gctl.offset", "0x08", "source", "verified", "GCTL   offset 0x08", "spec.md", [{"kind": "source_match", "passed": True, "detail": ""}])
GUESS = E("hda.corbsize.offset", "0x4E", "teacher_proposed", "consistent", "?", "", [{"kind": "consistency", "passed": True, "detail": "5/5 samples agree"}])
JUNK = E("hda.statests.offset", "0x0E", "source", "unverified", "nope", "spec.md", [{"kind": "source_match", "passed": False, "detail": "quote not found in source, or value not in quote"}])
TEACHER = {"name": "deepseek", "hf_repo": "deepseek-ai/DeepSeek-V4", "revision": "", "license": "MIT", "served_by": "api.example.com"}

SEAL = [
    {"out": "amd-hda.handbook", "name": "amd-hda", "version": "0.1.0", "license": "Apache-2.0", "min_level": "verified",
     "entries": [GOOD, GUESS, JUNK], "sources": {"spec.md": sc.hash_bytes(SOURCE.encode())}, "teacher": None, "verify": None},
    {"out": "books/amd-hda.handbook", "name": "amd-hda", "version": "0.2.0", "license": "Apache-2.0", "min_level": "consistent",
     "entries": [GOOD, GUESS, JUNK, E("audio.rate_hz", 48000, level="verified"), E("audio.ratio", 0.5, level="verified"),
                 E("audio.dma", True, level="verified"), E("note", "naïve “q” \t tab\nnewline", level="verified", quote="ü ")],
     "sources": {"z/last.md": "blake3:" + "00" * 32, "a/first.md": "blake3:" + "ff" * 32, "b.md": "h"}, "teacher": TEACHER, "verify": None},
    {"out": "./short//h.handbook/", "name": "h", "version": "1", "license": "MIT", "min_level": "verified",
     "entries": [E("k", 1, level="verified")], "sources": {"s.md": "h"}, "teacher": TEACHER, "verify": None},
    {"out": "h.handbook", "name": "h", "version": "0.1.0", "license": "MIT", "min_level": "verified",
     "entries": [E("k", 1, level="verified")], "sources": {}, "teacher": None, "verify": "sh -c 'echo broken >&2; exit 3'"},
    {"out": "h.handbook", "name": "h", "version": "0.1.0", "license": "MIT", "min_level": "verified",
     "entries": [E("k", 1, level="verified")], "sources": {}, "teacher": None, "verify": "sh -c 'echo only stdout; exit 1'"},
    {"out": "h.handbook", "name": "h", "version": "0.1.0", "license": "MIT", "min_level": "verified",
     "entries": [E("k", 1, level="verified")], "sources": {}, "teacher": None, "verify": "test -f {handbook}/facts.json"},
    {"out": "h.handbook", "name": "h", "version": "0.1.0", "license": "MIT", "min_level": "verified",
     "entries": [E("k", 1)], "sources": {}, "teacher": None, "verify": None},
    {"out": "h.handbook", "name": "h", "version": "0.1.0", "license": "MIT", "min_level": "verified",
     "entries": [E("a", 1, level="verified"), E("a.b", 2, level="verified")], "sources": {}, "teacher": None, "verify": None},
]


def handbook_cases():
    extract = []
    for c in EXTRACT:
        t = Scripted(c["replies"])
        entries = hb.extract_from_source(t, "spec.md", c["source"], c["chunk_chars"])
        extract.append({**c, "entries": [asdict(e) for e in entries], "calls": t.calls})
    propose = []
    for c in PROPOSE:
        t = Scripted(c["replies"])
        e = hb.propose_from_teacher(t, c["key"], c["question"], c["samples"], c["min_agree"])
        propose.append({**c, "entry": asdict(e), "calls": t.calls})
    resolve = []
    for c in RESOLVE:
        sealed, rejected = hb.resolve([entry_in(e) for e in c["entries"]], c["min_level"])
        resolve.append({**c, "sealed": [asdict(e) for e in sealed], "rejected": [asdict(e) for e in rejected]})
    seal = []
    hb.datetime = FixedNow
    for c in SEAL:
        with in_tmp() as d:
            try:
                summary, error = hb.seal(c["out"], c["name"], c["version"], c["license"], [entry_in(e) for e in c["entries"]],
                                         c["sources"], teacher=c["teacher"], min_level=c["min_level"], verify=c["verify"]), None
            except ValueError as e:
                summary, error = None, str(e)
            seal.append({**c, "created_at": CREATED_AT, "summary": summary, "error": error, "files": tree(d)})
    probe = "sh -c 'grep -q \"\\\"value\\\": 78\" \"$0\"' {entry}"
    command = []
    for value, cmd in [(78, probe), (79, probe), ("x", "sh -c 'echo to stdout; echo \" why \" >&2; exit 2'"), ("x", "sh -c 'echo only stdout; exit 1'"),
                       ("x", "definitely-not-a-command-fnords {entry}"), ("x", "cat {entry}")]:
        e = hb.Entry("hda.corbsize.offset", value, "teacher_proposed")
        ok = hb.check_command(e, cmd)
        command.append({"value": value, "command": cmd, "ok": ok, "checks": e.checks})
    return {"extract": extract, "propose": propose, "resolve": resolve, "seal": seal, "command": command}


# ---- craft and teachers ------------------------------------------------------------------------

def replay_rows(n):
    return "".join(json.dumps({"messages": [{"role": "user", "content": f"old {i}"}, {"role": "assistant", "content": "ok"}]}) + "\n" for i in range(n))


ODD_REPLAY = (
    '{"meta": {"w": 0.25, "n": 1e3, "big": 123456789012345678}, "messages": [{"content": "naïve “q” 😀\\t", "role": "user"}, {"role": "assistant", "content": "ok\\n"}]}\n'
    '{"messages":[{"role":"user","content":"compact"},{"role":"assistant","content":"\\u00e9\\u0001"}],"z":null,"a":[true,false]}\n'
    + replay_rows(40)
)

CRAFT = [
    {"prompts": [f"p{i}" for i in range(5)], "replies": ["fn a() {}", "", "REFUSE", "fn b() {}", "fn c() {}"], "drop": ["REFUSE"],
     "replay": replay_rows(10), "ratio": 0.25, "seed": 0, "system": ""},
    {"prompts": [f"prompt {i} ü" for i in range(30)], "replies": [f"answer {i}\n  with “unicode” é and \"quotes\"\\" for i in range(7)] + ["   \n"],
     "drop": [], "replay": ODD_REPLAY, "ratio": 0.4, "seed": 3, "system": "You write Rust."},
    {"prompts": [f"p{i}" for i in range(12)], "replies": ["a"], "drop": [], "replay": replay_rows(3), "ratio": 0.5, "seed": 1, "system": ""},
    {"prompts": [f"p{i}" for i in range(9)], "replies": ["a", "b"], "drop": ["b"], "replay": "", "ratio": 0.25, "seed": 0, "system": ""},
    {"prompts": [f"p{i}" for i in range(6)], "replies": ["a"], "drop": [], "replay": replay_rows(300), "ratio": 0.0, "seed": 5, "system": ""},
    {"prompts": [f"p{i}" for i in range(90)], "replies": ["a", "b", "c"], "drop": [], "replay": replay_rows(300), "ratio": 0.25, "seed": 2**33 + 1, "system": ""},
    {"prompts": [f"p{i}" for i in range(2)], "replies": ["a"], "drop": [], "replay": replay_rows(4), "ratio": 0.2, "seed": 0, "system": ""},
    {"prompts": [f"p{i}" for i in range(6)], "replies": ["a"], "drop": [], "replay": replay_rows(4), "ratio": 0.2, "seed": 0, "system": ""},
    {"prompts": [], "replies": ["a"], "drop": [], "replay": replay_rows(4), "ratio": 0.25, "seed": 0, "system": ""},
]

TEACHERS = [
    '[teacher.deepseek]\nhf_repo = "deepseek-ai/DeepSeek-V4"\nlicense = "MIT"\nbase_url = "https://api.example.com/v1"\n'
    '[teacher.nemotron]\nhf_repo = "nvidia/some-nemotron"\nlicense = "nvidia-open-model-license"\n'
    '[teacher.read]\nhf_repo = "moonshotai/Kimi"\nlicense = "modified-mit"\noutputs_trainable = "yes"\nterms = "model card, 2026-12"\n'
    '[teacher.refused]\nhf_repo = "org/m"\nlicense = "Apache-2.0"\noutputs_trainable = "no"\nrevision = "abc123"\nbase_url = "http://User@LOCALHOST:8080/v1"\n'
    '[teacher.local]\nhf_repo = "Qwen/Qwen3-4B"\nlicense = "apache-2.0"\nlocal_path = "/models/qwen3-4b"\nmodel = "qwen"\napi_key_env = "K"\n'
    '[teacher.scoring]\nhf_repo = "a/b"\nlicense = "CC-BY-4.0"\nbase_url = "http://[::1]:9/v1"\nscores_tokens = true\n',
    '[teacher.closed]\nhf_repo = ""\nlicense = "proprietary"\nbase_url = "https://api.example.com/v1"\n',
    '[teacher.noslash]\nhf_repo = "gpt-9"\nlicense = "x"\n',
    '[teacher.x]\nhf_repo = "org/model"\nlicense = ""\n',
    '[teacher.missing]\nlicense = "MIT"\n',
    '[other]\nx = 1\n',
]


def craft_cases():
    out = []
    for c in CRAFT:
        with in_tmp() as d:
            t = Scripted(c["replies"])
            replay = [json.loads(l) for l in c["replay"].splitlines() if l.strip()]
            keep = (lambda p, a, drop=c["drop"]: a not in drop) if c["drop"] else None
            s = craft.build_offpolicy_dataset(c["prompts"], t, Path("d") / "train.jsonl", replay, c["ratio"], keep, c["system"], c["seed"])
            out.append({**c, "summary": s, "train": (d / "d" / "train.jsonl").read_text(), "calls": t.calls})
    modes = []
    with in_tmp():
        for name, body in (("a", "{}"), ("b", '{"x":1}')):
            Path(name).mkdir()
            (Path(name) / "tokenizer.json").write_text(body)
        Path("c.json").write_text("{}")
        for t, s, scores, has in [("a", "a", True, True), ("a", "a", False, True), ("a", "b", True, True), ("", "b", True, True), (None, None, False, False),
                                  ("a", "c.json", True, True), ("a", "nope", True, True), ("a", None, True, True)]:
            mode, reason = craft.choose_mode(t, s, scores, has)
            modes.append({"teacher": t, "student": s, "scores": scores, "has_teacher": has, "mode": mode, "reason": reason})
    return {"craft": out, "modes": modes, "tokenizers": {"a": "{}", "b": '{"x":1}', "c.json": "{}"}}


def teacher_cases():
    out = []
    for text in TEACHERS:
        with in_tmp():
            Path("teachers.toml").write_text(text)
            try:
                specs = load_teachers("teachers.toml")
            except (PolicyError, TypeError) as e:
                out.append({"toml": text, "error": str(e) if isinstance(e, PolicyError) else "TypeError", "specs": None})
                continue
        rec = {}
        for name, spec in specs.items():
            errs = []
            for override in (False, True):
                try:
                    spec.require_trainable(override)
                    errs.append(None)
                except PolicyError as e:
                    errs.append(str(e))
            rec[name] = {"record": spec.record(), "scores_tokens": spec.scores_tokens, "tokenizer": spec.tokenizer, "trainable": errs}
        out.append({"toml": text, "error": None, "specs": rec})
    return out


# ---- the CLI against a mock endpoint -------------------------------------------------------------

DEFAULT_REPLY = "[]"
RULES_HANDBOOK = [
    {"contains": "HDA controller registers", "reply": J([
        {"key": "hda.gctl.offset", "value": "0x08", "quote": "GCTL   offset 0x08, 4 bytes"},
        {"key": "hda.gcap.offset", "value": "0x02", "quote": "GCAP   offset 0x00, 2 bytes"},
        {"key": "Sample Rate.Hz", "value": 48000, "quote": "Sample rate is 48000 Hz"}])},
    {"contains": "pub const CORB_SIZE", "reply": '```json\n[{"key": "corb.size", "value": 256, "quote": "CORB_SIZE: usize = 256"}]\n```'},
    {"contains": "Offset of CORBSIZE", "reply": '{"value": 78}'},
    {"contains": "Offset of RIRBSIZE", "reply": "It could be 0x5E or not"},
    {"contains": "first argument register", "reply": "`%rdi`"},
    {"contains": "SECRET", "reply": '[{"key": "leak", "value": "SECRET", "quote": "SECRET"}]'},
]
RULES_CRAFT = [
    {"contains": "p1", "reply": ""},
    {"contains": "p", "reply": "fn answer() {} // é"},
]
TEACHERS_CLI = (
    '[teacher.mock]\nhf_repo = "deepseek-ai/DeepSeek-V4"\nlicense = "MIT"\nrevision = "abc"\nbase_url = "{BASE}"\napi_key_env = "TEACHER_API_KEY"\n'
    '[teacher.named]\nhf_repo = "org/open"\nlicense = "Apache-2.0"\nmodel = "served-name"\nbase_url = "{BASE}/"\n'
    '[teacher.vendor]\nhf_repo = "nvidia/some-nemotron"\nlicense = "nvidia-open-model-license"\nbase_url = "{BASE}"\n'
)
FILES_CLI = {
    "docs/spec.md": SOURCE.replace("\n", "\r\n"),
    "docs/src/hda.rs": "pub const CORB_SIZE: usize = 256;\n",
    "docs/.hidden/secret.md": "SECRET\n",
    "docs/src/.env.toml": "SECRET\n",
    "docs/image.png": "SECRET\n",
    "docs/NOTES.TXT": "nothing to see\n",
    "questions.tsv": "# comment\n\nhda.corbsize.offset\tOffset of CORBSIZE?\nhda.rirbsize.offset\t Offset of RIRBSIZE? \nabi.arg0\tWhat is the first argument register?\n",
    "prompts.jsonl": "".join(json.dumps({"prompt": f"p{i}"}) + "\n" for i in range(6)) + "\n",
    "replay.jsonl": replay_rows(8),
}
PROBE = "sh -c 'grep -q \"\\\"value\\\": 78\" \"$0\"' {entry}"
CLI = [
    {"rules": RULES_HANDBOOK, "argv": ["handbook", "--teacher", "mock", "--source", "docs", "--ask", "questions.tsv", "--samples", "3",
                                       "--check-entry", PROBE, "--min-level", "consistent", "--license", "Apache-2.0", "--out", "books/amd-hda.handbook"]},
    {"rules": RULES_HANDBOOK, "argv": ["handbook", "--teacher", "named", "--source", "./docs/src/hda.rs", "docs/spec.md", "--license", "MIT",
                                       "--name", "custom", "--version", "2.0.0", "--verify", "test -f {handbook}/facts.json", "--out", "h.handbook"]},
    {"rules": RULES_HANDBOOK, "argv": ["handbook", "--teacher", "mock", "--source", "docs/NOTES.TXT", "--license", "MIT", "--out", "h.handbook"]},
    {"rules": RULES_HANDBOOK, "argv": ["handbook", "--teacher", "mock", "--source", "docs/src", "--license", "MIT", "--verify", "sh -c 'echo no >&2; exit 5'", "--out", "h.handbook"]},
    {"rules": RULES_HANDBOOK, "argv": ["handbook", "--teacher", "mock", "--source", "docs/nope.md", "--license", "MIT", "--out", "h.handbook"]},
    {"rules": RULES_HANDBOOK, "argv": ["handbook", "--teacher", "absent", "--license", "MIT", "--out", "h.handbook"]},
    {"rules": RULES_CRAFT, "argv": ["craft", "--teacher", "mock", "--prompts", "prompts.jsonl", "--replay", "replay.jsonl", "--out", "runs/amd-hda"]},
    {"rules": RULES_CRAFT, "argv": ["craft", "--teacher", "named", "--prompts", "prompts.jsonl", "--replay", "replay.jsonl", "--replay-ratio", "0.5", "--mode", "off_policy_replay", "--out", "./runs//x/"]},
    {"rules": RULES_CRAFT, "argv": ["craft", "--teacher", "vendor", "--prompts", "prompts.jsonl", "--out", "runs/x"]},
    {"rules": RULES_CRAFT, "argv": ["craft", "--teacher", "vendor", "--prompts", "prompts.jsonl", "--i-have-permission", "--out", "runs/x"]},
    {"rules": RULES_CRAFT, "argv": ["craft", "--teacher", "mock", "--prompts", "prompts.jsonl", "--mode", "on_policy", "--out", "runs/x"]},
    {"rules": RULES_CRAFT, "argv": ["craft", "--teacher", "mock", "--prompts", "prompts.jsonl", "--mode", "self_privileged", "--out", "runs/x"]},
]


def mock_server(rules, log):
    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"])).decode()
            log.append({"path": self.path, "authorization": self.headers.get("Authorization"), "content_type": self.headers.get("Content-Type"), "body": body})
            user = json.loads(body)["messages"][-1]["content"]
            reply = next((r["reply"] for r in rules if r["contains"] in user), DEFAULT_REPLY)
            data = json.dumps({"choices": [{"message": {"role": "assistant", "content": reply}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def mask(text: str, files: dict) -> str:
    """Hashes and timestamps differ per run: the Rust test checks them separately."""
    import re

    text = re.sub(r"blake3:[0-9a-f]{64}", "<hash>", text)
    return re.sub(r'created_at = "[^"]*"', 'created_at = "<now>"', text)


def cli_cases():
    out = []
    env = {k: v for k, v in os.environ.items() if "proxy" not in k.lower()}
    env["TEACHER_API_KEY"] = "sk-test"
    for c in CLI:
        log = []
        srv = mock_server(c["rules"], log)
        base = f"http://127.0.0.1:{srv.server_address[1]}/v1"
        with in_tmp() as d:
            for name, text in FILES_CLI.items():
                (d / name).parent.mkdir(parents=True, exist_ok=True)
                (d / name).write_bytes(text.encode())
            (d / "teachers.toml").write_text(TEACHERS_CLI.replace("{BASE}", base))
            before = set(tree(d))
            p = subprocess.run([sys.executable, "-m", "mlx_recover.cli", "distillery", *c["argv"]], capture_output=True, text=True, env=env, cwd=d)
            after = tree(d)
            files = {k: mask(v, after) for k, v in after.items() if k not in before}
            dirs = sorted(str(x.relative_to(d)) for x in d.rglob("*") if x.is_dir())
        srv.shutdown()
        stderr = p.stderr if "Traceback" not in p.stderr else "TRACEBACK"
        out.append({**c, "code": p.returncode, "stdout": mask(p.stdout, {}), "stderr": stderr, "files": files, "dirs": dirs, "requests": log})
    return {"teachers": TEACHERS_CLI, "inputs": FILES_CLI, "default_reply": DEFAULT_REPLY, "cases": out}


def main():
    doc = {"small": small_pieces(), "handbook": handbook_cases(), **craft_cases(), "teachers": teacher_cases(), "cli": cli_cases()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
