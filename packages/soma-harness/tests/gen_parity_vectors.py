# SPDX-License-Identifier: GPL-3.0-or-later
"""Writes the parity vectors soma-core (Rust) is tested against.

    python packages/soma-harness/tests/gen_parity_vectors.py

Every expected value here is what the Python packages (soma-contract and the harness) actually
produced. The files land in crates/soma-core/tests/data/: sig_cases.json, gate_cases.json,
verifier_cases.json, handbook_cases.json and promote_cases.json. test_parity.py checks that the
Python side still agrees with them; crates/soma-core/tests/parity.rs checks the Rust side.
The run is deterministic (fixed seeds, fixed clock), so regenerating changes nothing unless the
behaviour changed.
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
import shlex
import shutil
import tempfile
from pathlib import Path

import tomli_w

import soma.bundle
import soma.verify
import soma_contract as sc
from soma import Bundle
from soma.bundle import BundleError
from soma.handbook import Handbook, handbook_ref
from soma.verify import VerifierError, run_gate

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "crates" / "soma-core" / "tests" / "data"
DEMO = REPO / "packages" / "soma-contract" / "examples" / "demo.soma"
NOW = "2026-12-06T09:00:00Z"
L = 2**252 + 27742317777372353535851937790883648493
P = 2**255 - 19


def write(name: str, doc: dict) -> None:
    (OUT / name).write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", "utf-8")
    print("wrote", name)


def rnd(tag: str, n: int) -> bytes:
    out = b""
    i = 0
    while len(out) < n:
        out += hashlib.sha512(f"soma-parity:{tag}:{i}".encode()).digest()
        i += 1
    return out[:n]


# ------------------------------------------------------------------ signatures

def raw_verify(pk: bytes, msg: bytes, sig: bytes) -> bool:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    try:
        Ed25519PublicKey.from_public_bytes(pk).verify(sig, msg)
        return True
    except (InvalidSignature, ValueError):
        return False


def sig_cases() -> dict:
    from cryptography.hazmat.primitives import serialization as s
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    signs, raw = [], []
    for i in range(24):
        sk = rnd(f"sk{i}", 32)
        msg = rnd(f"msg{i}", [0, 1, 2, 31, 32, 63, 64, 65, 111, 112, 113, 127, 128, 129, 200, 255, 256, 300, 511, 1000, 3, 17, 96, 240][i])
        key = Ed25519PrivateKey.from_private_bytes(sk)
        pk = key.public_key().public_bytes(s.Encoding.Raw, s.PublicFormat.Raw)
        sig = key.sign(msg)
        signs.append({"private_key": sk.hex(), "public_key": pk.hex(), "message": msg.hex(), "signature": sig.hex()})

        def case(note, pk=pk, msg=msg, sig=sig):
            raw.append({"note": note, "public_key": pk.hex(), "message": msg.hex(), "signature": sig.hex(), "ok": raw_verify(pk, msg, sig)})

        case("valid")
        flip = lambda b, at: b[:at] + bytes([b[at] ^ (1 << (i % 8))]) + b[at + 1:]
        case("R changed", sig=flip(sig, i % 32))
        case("S changed", sig=flip(sig, 32 + i % 31))
        case("message changed", msg=flip(msg, i % len(msg)) if msg else b"x")
        case("another key", pk=signs[i - 1]["public_key"] and bytes.fromhex(signs[i - 1]["public_key"]))
        if i < 6:
            case("public key changed", pk=flip(pk, i))
            big = int.from_bytes(sig[32:], "little") + L
            if big < 2**256:
                case("S plus the group order", sig=sig[:32] + big.to_bytes(32, "little"))
    # Edge encodings: what OpenSSL accepts is what the contract's reference accepts.
    ident = (1).to_bytes(32, "little")
    edge_keys = {
        "identity as key": ident,
        "identity, not canonical (y = p + 1)": (P + 1).to_bytes(32, "little"),
        "identity with the sign bit set": (1 | 1 << 255).to_bytes(32, "little"),
        "order 2 point (y = -1)": (P - 1).to_bytes(32, "little"),
        "order 4 point (y = 0)": (0).to_bytes(32, "little"),
        "order 4 point (y = 0), sign bit set": (1 << 255).to_bytes(32, "little"),
        "y = p (same as y = 0, not canonical)": P.to_bytes(32, "little"),
        "not on the curve (y = 2)": (2).to_bytes(32, "little"),
        "not on the curve (y = 7)": (7).to_bytes(32, "little"),
        "all ones": b"\xff" * 32,
    }
    for note, pk in edge_keys.items():
        for rnote, r in (("R identity", ident), ("R = key", pk), ("R order 2", (P - 1).to_bytes(32, "little"))):
            for snote, sc_ in (("S zero", 0), ("S one", 1), ("S order", L)):
                for msg in (b"", b"soma"):
                    sig = r + sc_.to_bytes(32, "little")
                    raw.append({"note": f"{note}; {rnote}; {snote}", "public_key": pk.hex(), "message": msg.hex(), "signature": sig.hex(), "ok": raw_verify(pk, msg, sig)})

    # Documents, signed and checked as the contract says.
    docs, checks = [], []
    receipt = json.loads((DEMO / "crafts" / "rust-nostd.craft" / "receipts" / "self.json").read_text())
    manifest = sc.load(DEMO / "manifest.toml")
    epoch = sc.load(DEMO / "epochs" / "epoch_0001.toml")
    craft = sc.load(DEMO / "crafts" / "rust-nostd.craft" / "craft.toml")
    keys = [rnd(f"dockey{i}", 32).hex() for i in range(4)]
    for i, doc in enumerate((receipt, manifest, epoch, craft)):
        signed = sc.sign(doc, keys[i])
        docs.append({"doc": doc, "private_key": keys[i], "signed": signed})
        resigned = sc.sign(signed, keys[(i + 1) % 4])
        docs.append({"doc": signed, "private_key": keys[(i + 1) % 4], "signed": resigned})

        def check(note, d, trusted=None):
            rec = {"note": note, "doc": d, "trusted": trusted}
            try:
                rec["signer"] = sc.verify_signature(d, trusted)
            except sc.ContractError as e:
                rec["error"] = str(e)
            checks.append(rec)

        signer = signed["signature"]["public_key"]
        check("signed", signed)
        check("trusted signer", signed, [signer, "ed25519:" + "00" * 32])
        check("signer not trusted", signed, ["ed25519:" + "00" * 32])
        check("nobody trusted", signed, [])
        check("not signed", doc)
        check("empty signature table", {**doc, "signature": {}})
        changed = copy.deepcopy(signed)
        changed["ext"] = {"note": "added after signing"}
        check("content changed", changed)
        other = copy.deepcopy(signed)
        other["signature"]["public_key"] = resigned["signature"]["public_key"]
        check("another signer's key", other)
        bad = copy.deepcopy(signed)
        bad["signature"]["value"] = bad["signature"]["value"][:-2] + ("00" if bad["signature"]["value"][-2:] != "00" else "01")
        check("signature value changed", bad)
        short = copy.deepcopy(signed)
        short["signature"]["value"] = short["signature"]["value"][:-2]
        check("signature value too short", short)
    return {
        "_note": "Ed25519 cases. `sign` and `raw`: Python cryptography (OpenSSL) signed and judged them. `docs` and `checks`: soma_contract.sign and verify_signature. Rust: tests/parity.rs.",
        "sign": signs, "raw": raw, "docs": docs, "checks": checks,
    }


# ------------------------------------------------------------------------ gate

BASE = sc.load(DEMO / "epochs" / "epoch_0001.toml")["spine"]
BASELINE = json.loads((DEMO.parent / "eval_report.baseline.json").read_text())
CANDIDATE = json.loads((DEMO.parent / "eval_report.candidate.json").read_text())
H = lambda n: "blake3:" + f"{n:064x}"


def report(metrics: dict, *, crafts=None, base_hash="keep", suite_hash=None, **over) -> dict:
    r = copy.deepcopy(BASELINE)
    r["metrics"] = metrics
    r.pop("tasks", None)
    if crafts is None:
        r["target"].pop("crafts", None)
    else:
        r["target"]["crafts"] = crafts
    if base_hash is None:
        r["target"].pop("base_hash", None)
    elif base_hash != "keep":
        r["target"]["base_hash"] = base_hash
    if suite_hash:
        r["suite"]["hash"] = suite_hash
    r.update(over)
    return r


class Stub:
    def __init__(self, reports: dict):
        self.reports = reports

    def run(self, *, endpoint, model, seed=0):
        r = self.reports[endpoint]
        if isinstance(r, str):
            raise VerifierError(r)
        return copy.deepcopy(r)


def gate_cases() -> dict:
    rng = random.Random(8785)
    gates = []

    def gate(b, c, primary="pass_rate", min_delta=0.0, max_regression=0.0):
        passed, reasons = sc.evaluate_gate(b, c, primary, min_delta, max_regression)
        gates.append({"baseline": b, "candidate": c, "primary_metric": primary, "min_delta": min_delta, "max_regression": max_regression, "passed": passed, "reasons": reasons})

    gate({"pass_rate": 0.5}, {"pass_rate": 0.625}, min_delta=0.02)
    gate({"pass_rate": 0.5}, {"pass_rate": 0.5})
    gate({"pass_rate": 0.5}, {"pass_rate": 0.51}, min_delta=0.01)
    gate({"pass_rate": 0.5}, {"pass_rate": 0.5099999}, min_delta=0.01)
    gate({"pass_rate": 0.5}, {"pass_rate": 0.4}, min_delta=0.01)
    gate({"pass_rate": 0.5}, {"pass_rate": 0.4}, min_delta=-0.2)
    gate({"pass_rate": 0.5, "general": 0.81}, {"pass_rate": 0.6, "general": 0.8}, max_regression=0.01)
    gate({"pass_rate": 0.5, "general": 0.81}, {"pass_rate": 0.6, "general": 0.79}, max_regression=0.01)
    gate({"pass_rate": 0.5, "general": 0.81, "a/b": 1, "Z": 3}, {"pass_rate": 0.6, "Z": 1}, max_regression=0.5)
    gate({"pass_rate": 0.5}, {"other": 1.0})
    gate({"other": 0.5}, {"pass_rate": 1.0})
    gate({"it's": 0.5}, {}, primary="it's")
    gate({"x": 1}, {"x": 1}, primary='say "hi"')
    gate({"x": 1}, {"x": 1}, primary="both ' and \"")
    gate({"pass_rate": 1, "n": 10}, {"pass_rate": 2, "n": 7}, min_delta=1, max_regression=3)
    gate({"pass_rate": 1, "n": 10}, {"pass_rate": 2, "n": 7}, min_delta=1, max_regression=2)
    gate({"pass_rate": 0.1, "é": 0.3, "b": 0.2, "B": 0.9, "a": 1e-9}, {"pass_rate": 0.1, "é": 0.1, "b": 0.0, "B": 0.5, "a": 0.0}, min_delta=1e-13)
    gate({"pass_rate": 1e21, "big": 1e300}, {"pass_rate": 1.5e21, "big": 1e299}, min_delta=1e22, max_regression=1.0)
    for _ in range(40):
        names = ["pass_rate"] + rng.sample(["general", "compile", "pass_rate/rust", "latency_score", "x", "y"], rng.randint(0, 4))
        b = {n: round(rng.random(), rng.randint(1, 6)) for n in names}
        c = {n: round(min(1.0, max(0.0, b[n] + rng.uniform(-0.05, 0.08))), rng.randint(1, 6)) for n in names if rng.random() > 0.05}
        gate(b, c, min_delta=rng.choice([0.0, 0.01, 0.02, 0.05]), max_regression=rng.choice([0.0, 0.01, 0.02]))

    subject = {"kind": "craft", "name": "rust-nostd", "version": "0.1.0", "hash": CANDIDATE["target"]["crafts"][0]}
    receipts = []

    def receipt(note, b, c, **kw):
        args = {"subject": subject, "base": BASE, "primary_metric": "pass_rate", "min_delta": 0.02, "max_regression": 0.01, "verifier_id": "rig", "level": "self", "issued_at": NOW, **kw}
        rec = {"note": note, "baseline_report": b, "candidate_report": c, **args}
        try:
            r = sc.build_receipt(baseline_report=b, candidate_report=c, **args)
            rec["receipt"] = r
            rec["receipt_hash"] = sc.content_hash(r)
        except sc.ContractError as e:
            rec["error"] = str(e)
        receipts.append(rec)
        return rec.get("receipt")

    good = receipt("the example's reports", BASELINE, CANDIDATE)
    receipt("with a reproduce table", BASELINE, CANDIDATE, reproduce={"command": "python -m evals.run --endpoint {endpoint} --out {out}"}, level="hub", verifier_id="hub.example")
    failed = receipt("a gate that fails", CANDIDATE, BASELINE)
    receipt("whole-number policy", BASELINE, CANDIDATE, min_delta=0, max_regression=1)
    receipt("another primary metric", BASELINE, CANDIDATE, primary_metric="general_pass_rate", min_delta=0.0)
    receipt("a metric the reports lack", BASELINE, CANDIDATE, primary_metric="nope")
    receipt("different suites", BASELINE, report(CANDIDATE["metrics"], suite_hash=H(9)))
    receipt("a suite that differs in tasks only", BASELINE, {**CANDIDATE, "suite": {**CANDIDATE["suite"], "tasks": 9}})
    receipt("candidate is not a report", BASELINE, {"schema": "soma.eval_report/0.1"})
    receipt("baseline metrics are not numbers", report({"pass_rate": "high"}), CANDIDATE)
    receipt("no sandbox", BASELINE, {**CANDIDATE, "environment": {"runner": "evals 0.1.0"}})

    matches = []

    def match(note, r, subject_hash=subject["hash"], base_hash=BASE["hash"]):
        rec = {"note": note, "receipt": r, "subject_hash": subject_hash, "base_hash": base_hash}
        try:
            sc.check_receipt_matches(r, subject_hash=subject_hash, base_hash=base_hash)
        except sc.ContractError as e:
            rec["error"] = str(e)
        matches.append(rec)

    match("matches", good)
    match("a failed gate still matches", failed)
    match("another subject", good, subject_hash=H(1))
    match("another base", good, base_hash=H(2))
    lie = copy.deepcopy(failed)
    lie["gate"]["passed"] = True
    match("says passed, numbers say no", lie)
    strict = copy.deepcopy(good)
    strict["gate"]["policy"]["min_delta"] = 0.5
    match("policy its numbers do not meet", strict)
    modest = copy.deepcopy(good)
    modest["gate"]["passed"] = False
    match("says failed although the numbers pass", modest)
    broken = copy.deepcopy(good)
    del broken["attestation"]
    match("not a receipt", broken)

    runs = []

    def run(note, reports, *, baseline_report=None, mounted=(), subject=subject, **kw):
        args = {"primary_metric": "pass_rate", "min_delta": 0.02, "max_regression": 0.01, "verifier_id": "rig", "seed": 3, "model": "m", **kw}
        rec = {"note": note, "reports": reports, "baseline_report": baseline_report, "mounted": list(mounted), "subject": subject, "base": BASE, **args}
        try:
            r, b, c = run_gate(Stub(reports), subject=subject, base=BASE, baseline_endpoint="base", candidate_endpoint="cand", baseline_report=baseline_report, mounted=mounted, **args)
            rec.update(receipt=r, receipt_hash=sc.content_hash(r), baseline_hash=sc.content_hash(b), candidate_hash=sc.content_hash(c), candidate_target=c["target"], baseline_target=b["target"])
        except (VerifierError, sc.ContractError) as e:
            rec.update(error=str(e), error_kind=type(e).__name__)
        runs.append(rec)

    m_b, m_c = BASELINE["metrics"], CANDIDATE["metrics"]
    run("passes", {"base": report(m_b), "cand": report(m_c)})
    run("fails the gate, still a receipt", {"base": report(m_c), "cand": report(m_b)})
    run("reports without a base hash are filled in", {"base": report(m_b, base_hash=None), "cand": report(m_c, base_hash=None)})
    run("a saved baseline", {"base": "must not be called", "cand": report(m_c)}, baseline_report=report(m_b))
    run("mounted crafts are recorded", {"base": report(m_b), "cand": report(m_c)}, mounted=[H(5), subject["hash"]])
    run("an epoch subject mounts nothing", {"base": report(m_b), "cand": report(m_c)}, subject={"kind": "epoch", "name": "epoch-2", "hash": H(6)})
    run("candidate report claims another base", {"base": report(m_b), "cand": report(m_c, base_hash=H(7))})
    run("candidate explicitly bare", {"base": report(m_b), "cand": report(m_c, crafts=[])})
    run("candidate mismatched mounts", {"base": report(m_b), "cand": report(m_c, crafts=[H(7)])})
    run("candidate matching mounts", {"base": report(m_b), "cand": report(m_c, crafts=[subject["hash"]])})
    run("baseline on another base", {"base": report(m_b, base_hash=H(7)), "cand": report(m_c)})
    run("baseline had crafts", {"base": report(m_b, crafts=[H(5)]), "cand": report(m_c)})
    run("baseline with an empty craft list", {"base": report(m_b, crafts=[]), "cand": report(m_c)})
    run("different suites", {"base": report(m_b), "cand": report(m_c, suite_hash=H(9))})
    run("the verifier fails on the baseline", {"base": "verifier exited 2: boom", "cand": report(m_c)})
    run("the verifier fails on the candidate", {"base": report(m_b), "cand": "verifier exited 0 but wrote no report"})
    run("another metric and a loose policy", {"base": report({"pass_rate": 0.5, "q": 0.9}), "cand": report({"pass_rate": 0.5, "q": 0.7})}, min_delta=0.0, max_regression=0.25)
    return {
        "_note": "Receipt gate cases answered by soma_contract (evaluate_gate, build_receipt, check_receipt_matches) and the harness's run_gate with a stub verifier. Rust: tests/parity.rs.",
        "issued_at": NOW, "gates": gates, "receipts": receipts, "matches": matches, "runs": runs,
    }


# -------------------------------------------------------------------- verifier

def verifier_cases() -> dict:
    lines = [
        "python -m evals.run --endpoint {endpoint} --model {model} --seed {seed} --out {out}",
        "  spaced   out\t tabs\nnewlines  ",
        "",
        "   ",
        "a 'single quoted {out}' b",
        'a "double quoted {out}" b',
        "a '' b \"\" c",
        "''",
        "pre'mid'post \"x\"y'z'",
        r"back\ slash a\\b c\"d e\'f",
        r'"in double: \" \\ \n \$ \a" tail',
        r"'in single: \" \\ \n' tail",
        "sh -c 'echo \"$1\" > {out}' _ {endpoint}",
        "unclosed 'single",
        'unclosed "double',
        "trailing backslash \\",
        '"escape at the end \\',
        "# not a comment {out}",
        "a#b 'c # d'",
        "semi;colon pipe|bar amp&and (paren) <lt >gt",
        "unicode naïve 'ünï cödé' 日本語",
        "{{literal}} {endpoint}{out} x{seed}y {model}-{model}",
        "'{endpoint} {out}'",
        "{out",
        "out}",
        "{nope} {endpoint} {out}",
        "{} {endpoint} {out}",
        "{0} {endpoint} {out}",
        "}}{{ {endpoint} {out}",
        "a\\\nb line continuation",
        "'multi\nline' x",
        "\\",
    ]
    values = [("http://127.0.0.1:8080/v1", "default", "/tmp/soma verify/report.json", 0), ("http://h/{model}", "a b", "o'ut", -7), ("e", "m{out}", "", 12345678901)]
    split, fill = [], []
    for line in lines:
        rec = {"line": line}
        try:
            rec["argv"] = shlex.split(line)
        except ValueError as e:
            rec["error"] = str(e)
        split.append(rec)
        for endpoint, model, out, seed in values:
            rec = {"template": line, "endpoint": endpoint, "model": model, "out": out, "seed": seed}
            try:
                rec["argv"] = [a.format(endpoint=endpoint, model=model, out=out, seed=seed) for a in shlex.split(line)]
            except (ValueError, KeyError, IndexError) as e:
                rec["error"] = type(e).__name__
            fill.append(rec)
    return {
        "_note": "Verifier command templates: `split` is Python's shlex.split, `fill` is the harness's CommandVerifier argument list (str.format on each argument). Rust: tests/parity.rs.",
        "split": split, "fill": fill,
    }


# ------------------------------------------------------------------- handbooks

BOOKS = {
    "sysv-abi": {
        "sysv.toml": 'title = "System V AMD64 ABI"\nred_zone = 128\naligned = true\nratio = 0.5\n\n[registers.rdi]\nwidth = 64\nrole = "first integer argument"\n\n[registers.rsi]\nwidth = 64\nrole = "second integer argument"\n\n[[syscalls]]\nnumber = 0\nname = "read"\n\n[[syscalls]]\nnumber = 1\nname = "write"\n',
        "errno.json": json.dumps({"EPERM": 1, "ENOENT": 2, "names": ["EPERM", "ENOENT", None], "nested": {"deep": {"er": [10, [20, 30]]}}, "nothing": None, "flag": False, "pi": 3.25, "tiny": 1e-05, "huge": 1e16, "whole": 2.0, "neg": -0.0, "empty": {}, "none": [], "Mixed Case": "Value With RDI"}),
        "notes.md": "# Notes\n\nThe red zone is 128 bytes below RSP.\r\n  Leaf functions may use it.  \n\nrdi comes first.\rold mac line\x0bvertical tab\x0cform feed line sep\x85next line\x1cfs\n  padded with nbsp 　\n",
        "README.txt": "plain text about the RDI register\nsecond line",
        "abi/calls.json": json.dumps([{"name": "cdecl", "args": "stack"}, {"name": "sysv", "args": ["rdi", "rsi", "rdx"]}]),
        "abi/sysv.toml": 'shadow = "this file is abi.sysv"\n[registers]\ncount = 16\n',
        "abi.json": json.dumps({"sysv": {"registers": {"count": "from abi.json"}}, "only": {"here": 1}}),
        "a.b/c.json": json.dumps({"k": "dotted folder"}),
        "dup.json": json.dumps({"from": "json"}),
        "dup.toml": 'from = "toml"\n',
        "dup.md": "dup text\n",
        "top.json": json.dumps("just a string with rdi"),
        "list.json": json.dumps([1, 2, [3, 4]]),
        "null.json": "null",
        "data.tar.json": json.dumps({"x": 1}),
        "Upper.JSON": json.dumps({"skipped": True}),
        "noext": "skipped",
        "trailing.": "skipped",
        "image.bin": "skipped",
        ".hidden.json": json.dumps({"skipped": True}),
        ".git/config.toml": 'skipped = true\n',
        "Zeta.json": json.dumps({"order": "capital before lower"}),
        "a-b.json": json.dumps({"order": 1}),
        "a/z.json": json.dumps({"order": 2}),
        "a.json": json.dumps({"order": 3, "z": {"order": "a.json wins for a.z"}}),
    },
    "small": {"facts.json": json.dumps({"answer": 42})},
}

GETS = [
    "sysv.registers.rdi.width", "sysv.registers.rdi", "sysv.title", "sysv.red_zone", "sysv.aligned", "sysv.ratio", "sysv", "sysv.syscalls.1.name", "sysv.syscalls.2.name",
    "sysv.syscalls.01.name", "sysv.syscalls.-1", "sysv.syscalls.x", "sysv.registers.rdx", "errno.EPERM", "errno.names.0", "errno.names.2", "errno.nothing", "errno.flag",
    "errno.nested.deep.er.1.0", "errno.nested.deep.er.1.5", "errno.pi", "errno.empty", "errno.none", "errno.Mixed Case", "errno.EPERM.more", "abi.sysv.registers.count",
    "abi.sysv.shadow", "abi.only.here", "abi.calls.1.args.2", "abi.calls", "a.b.c.k", "a.z.order", "a.order", "a-b.order", "dup.from", "top", "top.x", "list.2.1", "list",
    "null", "null.x", "data.tar.x", "Upper.skipped", "noext", "notes", "", ".", "sysv.", ".sysv", "missing", "errno..EPERM", "facts.answer", "Zeta.order",
    "errno.names.99999999999999999999999999",
]
SEARCHES = [("rdi", 5), ("RDI", 50), ("register", 50), ("128", 5), ("true", 50), ("none", 50), ("false", 50), ("0", 50), ("e", 3), ("e", 0), ("e", 1), ("zone", 50),
            ("1e", 50), ("2.0", 50), ("3.25", 50), ("order", 50), ("dup", 50), ("nbsp", 50), ("line", 50), ("", 4), ("no such thing", 5), ("answer", 5), ("VALUE WITH", 5),
            ("sysv", 50), (".1", 50), ("-0.0", 5), ("16", 50)]


def handbook_cases() -> dict:
    books = []
    for name, files in BOOKS.items():
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / f"{name}.handbook"
            for rel, text in files.items():
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(text.encode("utf-8"))
            hb = Handbook(name, root, sc.tree_hash(root))
            gets = []
            for key in GETS:
                missing = object()
                got = hb.get(key, missing)
                gets.append({"key": key, "missing": True} if got is missing else {"key": key, "value": got})
            ref = handbook_ref(name, "0.1.0", root, Path(tmp))
            books.append({
                "name": name, "files": files, "hash": sc.tree_hash(root), "ref": ref,
                "table_keys": list(hb.tables), "text_keys": list(hb.texts), "gets": gets,
                "searches": [{"term": t, "limit": n, "hits": [list(h) for h in hb.search(t, n)]} for t, n in SEARCHES],
            })
    return {
        "_note": "Handbook cases answered by the Python harness's Handbook (keys in load order, get, search) and handbook_ref. Rust: tests/parity.rs.",
        "books": books,
    }


# ------------------------------------------------------------------- promotion

def craft_files(name: str, version: str, *, base=BASE, keywords=("typing",), payload=b"\x01" * 48, sign_with=None) -> dict:
    """A craft as {relative path: hex bytes}, built the way make_example.py builds one."""
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "c"
        (d / "adapters").mkdir(parents=True)
        (d / "adapters" / "adapters.safetensors").write_bytes(payload)
        (d / "adapters" / "adapter_config.json").write_text(json.dumps({"rank": 8, "alpha": 16.0}) + "\n")
        files = sc.build_craft_files(d)
        for f in files:
            f["role"] = "weights" if f["path"].endswith(".safetensors") else "config"
        doc = {
            "schema": "soma.craft/0.1", "name": name, "version": version, "kind": "lora", "description": f"{name} for parity tests",
            "license": "Apache-2.0", "created_at": "2026-12-06T08:00:00Z", "base": base,
            "adapter": {"format": "mlx-lora", "rank": 8, "alpha": 16.0, "target_modules": ["q_proj"], "layers": "all", "fused": False},
            "files": files, "router": {"domains": ["python"], "keywords": list(keywords)},
            "provenance": {"author": "parity", "method": "lora-sft", "data": "none", "tool": "gen_parity_vectors"},
        }
        sc.validate(doc)
        if sign_with:
            doc = sc.sign(doc, sign_with)
        (d / "craft.toml").write_text(tomli_w.dumps(doc))
        return {p.relative_to(d).as_posix(): p.read_bytes().hex() for p in sorted(d.rglob("*")) if p.is_file()}


def materialise(files: dict, root: Path) -> None:
    for rel, hx in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(bytes.fromhex(hx))


def promote_cases() -> dict:
    other_base = {**BASE, "hash": H(77)}
    key = rnd("craftkey", 32).hex()
    crafts = {
        "typing": craft_files("python-typing", "0.1.0"),
        "nostd2": craft_files("rust-nostd", "0.2.0", keywords=("no_std",), payload=b"\x02" * 32),
        "typing-other-payload": craft_files("python-typing", "0.1.0", payload=b"\x03" * 48),
        "wrong-base": craft_files("python-typing", "0.1.0", base=other_base),
        "signed": craft_files("signed-craft", "1.0.0-rc.1", sign_with=key),
    }
    bad_sig = dict(craft_files("signed-craft", "1.0.0-rc.1", sign_with=key))
    toml = bytes.fromhex(bad_sig["craft.toml"]).decode()
    doc = sc.load_toml(toml) if hasattr(sc, "load_toml") else __import__("tomllib").loads(toml)
    doc["signature"]["value"] = doc["signature"]["value"][:-1] + ("0" if doc["signature"]["value"][-1] != "0" else "1")
    bad_sig["craft.toml"] = tomli_w.dumps(doc).encode().hex()
    crafts["bad-signature"] = bad_sig
    tampered = dict(crafts["typing"])
    tampered["adapters/adapters.safetensors"] = (b"\x09" * 48).hex()
    crafts["tampered"] = tampered
    extra = dict(crafts["typing"])
    extra["adapters/extra.safetensors"] = "00"
    crafts["undeclared-file"] = extra
    handbooks = {"sysv-abi": {k: v.encode().hex() for k, v in BOOKS["small"].items()}}

    def chash(craft: str) -> str:
        return sc.content_hash(__import__("tomllib").loads(bytes.fromhex(crafts[craft]["craft.toml"]).decode()))

    def ref(craft: str, mount="on_demand") -> dict:
        d = __import__("tomllib").loads(bytes.fromhex(crafts[craft]["craft.toml"]).decode())
        return {"name": d["name"], "version": d["version"], "hash": chash(craft), "mount": mount}

    def receipt(craft: str, *, passing=True, base=BASE, level="self") -> dict:
        r = ref(craft)
        b = report({"pass_rate": 0.5, "general": 0.8}, crafts=[], base_hash=base["hash"])
        c = report({"pass_rate": 0.75 if passing else 0.5, "general": 0.8}, crafts=[r["hash"]], base_hash=base["hash"])
        rec = sc.build_receipt(subject={"kind": "craft", "name": r["name"], "version": r["version"], "hash": r["hash"]}, base=base, baseline_report=b, candidate_report=c,
                               primary_metric="pass_rate", min_delta=0.02, max_regression=0.01, verifier_id="rig", level=level, issued_at=NOW)
        return sc.sign(rec, key) if level == "hub" else rec

    scenarios = []

    def scenario(name: str, steps: list[dict]) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "demo.soma"
            shutil.copytree(DEMO, root)
            b = Bundle(root)
            cand, done = None, []
            for step in steps:
                step = copy.deepcopy(step)
                op = step["op"]
                try:
                    if op == "stage":
                        src = Path(tmp) / "src" / step["craft"]
                        shutil.rmtree(src, ignore_errors=True)
                        materialise(crafts[step["craft"]], src)
                        doc, staged = b.stage_craft(src)
                        step["staged"] = staged.relative_to(root).as_posix()
                        step["hash"] = sc.content_hash(doc)
                    elif op == "discard":
                        b.discard_staged(root / step["staged"])
                    elif op == "handbook":
                        materialise(handbooks[step["name"]], root / step["dir"])
                        step["ref"] = handbook_ref(step["name"], step["version"], root / step["dir"], root)
                    elif op == "write":
                        materialise({step["path"]: step["hex"]}, root)
                    elif op == "propose":
                        cand = b.propose(add_crafts=step.get("add_crafts", []), remove_crafts=step.get("remove_crafts", []), add_handbooks=step.get("add_handbooks", []),
                                         remove_handbooks=step.get("remove_handbooks", []), reason=step.get("reason", ""))
                        step["candidate"] = cand
                        step["candidate_hash"] = sc.content_hash(cand)
                    elif op == "promote":
                        c = copy.deepcopy(cand)
                        for k, v in step.get("patch", {}).items():
                            c[k] = v
                        new = b.promote(c, receipts=step.get("receipts", []), staged_crafts=[root / s for s in step.get("staged", [])],
                                        require_receipt=step.get("require_receipt", True), scores=step.get("scores"))
                        step["epoch"] = new
                        step["epoch_hash"] = sc.content_hash(new)
                        b.verify()
                    elif op == "rollback":
                        step["to"] = b.rollback(reason=step.get("reason", ""))["epoch"]
                except (BundleError, sc.ContractError) as e:
                    step["error"] = str(e).replace(tmp, "<tmp>")
                    step["error_kind"] = type(e).__name__
                m = b.manifest()
                step["after"] = {
                    "active_epoch": m["active_epoch"], "active_epoch_hash": m["active_epoch_hash"], "previous_epoch": m.get("previous_epoch"), "updated_at": m["updated_at"],
                    "files": sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p.name != ".lock"),
                    "journal": b.journal()[-1] if b.journal() else None,
                }
                done.append(step)
            scenarios.append({"name": name, "steps": done})

    S = "staging/python-typing@0.1.0.craft"
    typing = [{"op": "stage", "craft": "typing"}, {"op": "propose", "add_crafts": [ref("typing")], "reason": "craft python-typing 0.1.0: pass_rate 0.5000 -> 0.7500"}]
    scenario("a new craft with a passing receipt", typing + [{"op": "promote", "receipts": [receipt("typing")], "staged": [S], "scores": {"pass_rate": 0.75, "general": 0.8}}])
    scenario("no receipt", typing + [{"op": "promote", "staged": [S]}])
    scenario("a receipt whose gate failed", typing + [{"op": "promote", "receipts": [receipt("typing", passing=False)], "staged": [S]}])
    scenario("a receipt for another craft", typing + [{"op": "promote", "receipts": [receipt("nostd2")], "staged": [S]}])
    scenario("a receipt measured on another base", typing + [{"op": "promote", "receipts": [receipt("typing", base=other_base)], "staged": [S]}])
    lie = receipt("typing", passing=False)
    lie["gate"]["passed"] = True
    scenario("a receipt that says passed against its own numbers", typing + [{"op": "promote", "receipts": [lie], "staged": [S]}])
    scenario("something that is not a receipt", typing + [{"op": "promote", "receipts": [{"schema": "soma.receipt/0.1"}], "staged": [S]}])
    scenario("no receipt needed when the gate is off", typing + [{"op": "promote", "staged": [S], "require_receipt": False}])
    scenario("a hub receipt and a self receipt", typing + [{"op": "promote", "receipts": [receipt("typing"), receipt("typing", level="hub")], "staged": [S]}])
    scenario("always mounted", [{"op": "stage", "craft": "typing"}, {"op": "propose", "add_crafts": [ref("typing", "always")]}, {"op": "promote", "receipts": [receipt("typing")], "staged": [S]}])
    scenario("a new version replaces the old one", [
        {"op": "stage", "craft": "nostd2"}, {"op": "propose", "add_crafts": [ref("nostd2")], "reason": "rust-nostd 0.2.0"},
        {"op": "promote", "receipts": [receipt("nostd2")], "staged": ["staging/rust-nostd@0.2.0.craft"]}, {"op": "rollback", "reason": "back to 0.1.0"},
    ])
    scenario("two crafts in one epoch", [
        {"op": "stage", "craft": "typing"}, {"op": "stage", "craft": "nostd2"}, {"op": "propose", "add_crafts": [ref("typing"), ref("nostd2")]},
        {"op": "promote", "receipts": [receipt("typing")], "staged": [S, "staging/rust-nostd@0.2.0.craft"]},
        {"op": "promote", "receipts": [receipt("typing"), receipt("nostd2")], "staged": [S, "staging/rust-nostd@0.2.0.craft"]},
    ])
    scenario("the candidate is stale after a flip", typing + [{"op": "rollback"}, {"op": "promote", "receipts": [receipt("typing")], "staged": [S]}])
    scenario("promote, roll back, promote the same craft again", typing + [
        {"op": "promote", "receipts": [receipt("typing")], "staged": [S]}, {"op": "rollback"}, {"op": "rollback"}, {"op": "rollback"},
        {"op": "stage", "craft": "typing"}, {"op": "propose", "add_crafts": [ref("typing")], "reason": "again"},
        {"op": "promote", "receipts": [receipt("typing")], "staged": [S]},
    ])
    scenario("the same name and version with other contents", typing + [
        {"op": "promote", "receipts": [receipt("typing")], "staged": [S]}, {"op": "rollback"},
        {"op": "stage", "craft": "typing-other-payload"}, {"op": "propose", "add_crafts": [ref("typing-other-payload")]},
        {"op": "promote", "receipts": [receipt("typing-other-payload")], "staged": [S]},
    ])
    scenario("removing a craft needs no receipt", [{"op": "propose", "remove_crafts": ["rust-nostd"], "reason": "drop rust-nostd"}, {"op": "promote"}])
    scenario("removing a craft that is not there changes nothing but the epoch", [{"op": "propose", "remove_crafts": ["nope"]}, {"op": "promote", "scores": {"pass_rate": 1}}])
    scenario("changing the base is refused behind the gate", [{"op": "propose", "reason": "new base"}, {"op": "promote", "patch": {"spine": other_base}}])
    scenario("a craft built for another base cannot be staged", [{"op": "stage", "craft": "wrong-base"}])
    scenario("a craft whose payload was changed cannot be staged", [{"op": "stage", "craft": "tampered"}])
    scenario("a craft with an undeclared file cannot be staged", [{"op": "stage", "craft": "undeclared-file"}])
    scenario("a signed craft", [{"op": "stage", "craft": "signed"}, {"op": "propose", "add_crafts": [ref("signed")]}, {"op": "promote", "receipts": [receipt("signed")], "staged": ["staging/signed-craft@1.0.0-rc.1.craft"]}])
    scenario("a craft with a bad signature cannot be staged", [{"op": "stage", "craft": "bad-signature"}])
    scenario("staging twice, then discarding", [{"op": "stage", "craft": "typing"}, {"op": "stage", "craft": "typing"}, {"op": "discard", "staged": S}, {"op": "discard", "staged": "crafts/rust-nostd.craft"}])
    scenario("a staged craft that was changed before promotion", typing + [
        {"op": "write", "path": S + "/adapters/adapters.safetensors", "hex": "ff" * 48}, {"op": "promote", "receipts": [receipt("typing")], "staged": [S]},
    ])
    hb = {"op": "handbook", "name": "sysv-abi", "version": "0.1.0", "dir": "handbooks/sysv-abi.handbook"}
    with tempfile.TemporaryDirectory() as tmp:
        materialise(handbooks["sysv-abi"], Path(tmp) / "h")
        hb_ref = handbook_ref("sysv-abi", "0.1.0", Path(tmp) / "h", Path(tmp))
    hb_ref["path"] = "handbooks/sysv-abi.handbook"
    scenario("a handbook", [hb, {"op": "propose", "add_handbooks": [hb_ref], "reason": "add sysv-abi"}, {"op": "promote"},
                            {"op": "propose", "remove_handbooks": ["sysv-abi"], "remove_crafts": ["rust-nostd"]}, {"op": "promote"}])
    scenario("a handbook that changed after it was proposed", [
        hb, {"op": "propose", "add_handbooks": [hb_ref]}, {"op": "write", "path": "handbooks/sysv-abi.handbook/facts.json", "hex": b'{"answer": 43}'.hex()}, {"op": "promote"},
    ])
    scenario("a handbook that is not on disk", [{"op": "propose", "add_handbooks": [hb_ref]}, {"op": "promote"}])
    return {
        "_note": "Promotion scenarios the Python harness ran on copies of packages/soma-contract/examples/demo.soma with the clock fixed at `now`. Each step records what happened and the bundle afterwards. Rust replays them: tests/parity.rs.",
        "now": NOW, "crafts": crafts, "handbooks": handbooks, "scenarios": scenarios,
    }


def fixed_clock(make):
    """Runs `make` with the harness's clock stopped at NOW."""
    def run() -> dict:
        saved = soma.bundle.now, soma.verify.now
        soma.bundle.now = soma.verify.now = lambda: NOW
        try:
            return make()
        finally:
            soma.bundle.now, soma.verify.now = saved
    return run


VECTORS = {
    "sig_cases.json": sig_cases,
    "gate_cases.json": fixed_clock(gate_cases),
    "verifier_cases.json": verifier_cases,
    "handbook_cases.json": handbook_cases,
    "promote_cases.json": fixed_clock(promote_cases),
}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, make in VECTORS.items():
        write(name, make())
