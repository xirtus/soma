# SPDX-License-Identifier: Apache-2.0
"""Tests for tools/handbook_harvest.py (deterministic Rust -> .handbook compiler)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import handbook_harvest as hh  # noqa: E402

TASKS_ROOT = TOOLS_DIR.parent / "evals" / "tasks" / "public"


def test_mask_ignores_comments_nested_blocks_and_strings() -> None:
    src = '''\
// const FAKE_LINE: u32 = 1;
/* outer /* const FAKE_NESTED: u32 = 2; */ const FAKE_OUTER: u32 = 3; */
pub const REAL_STR: &str = "const FAKE_STR: u32 = 4; // not a comment";
pub const REAL_RAW: &str = r#"const FAKE_RAW: u32 = 5;"#;
pub fn with_lifetime<'a>(s: &'a str) -> char {
    let _c = 'x';
    let _e = '\\n';
    let _b = b'Z';
    let _ = s;
    'a'
}
'''
    masked = hh.mask_rust_comments_and_strings(src)
    assert len(masked) == len(src)
    assert masked.count("\n") == src.count("\n")
    for fake in ("FAKE_LINE", "FAKE_NESTED", "FAKE_OUTER", "FAKE_STR", "FAKE_RAW"):
        assert fake not in masked
    assert "REAL_STR" in masked
    assert "REAL_RAW" in masked
    # Lifetimes must remain intact
    assert "<'a>" in masked
    assert "&'a str" in masked


def test_comments_and_strings_produce_zero_false_entries(tmp_path: Path) -> None:
    rs = tmp_path / "src" / "lib.rs"
    rs.parent.mkdir(parents=True)
    rs.write_text(
        '''\
// pub const FAKE_HEX: u32 = 0xDEAD;
/*
#[repr(C)]
pub struct FakeStruct { pub x: u32 }
*/
/// Doc comment with buf[0..8] and buf[0] != 0x54
pub const MSG: &str = "pub const FAKE_IN_STR: u64 = 0x1234; buf[0..4]";
pub const RAW: &str = r#"const FAKE_IN_RAW: u32 = 1 << 7;"#;
#[test]
fn not_real() {
    // assert_eq!(1, 2);
    let _s = "assert_eq!(3, 4);";
}
''',
        encoding="utf-8",
    )
    b = hh.harvest_crate(tmp_path, include_source=True, include_tests=True)
    entries = b["handbook"]["entries"]
    keys = {e["key"] for e in entries}
    assert keys == {"MSG", "RAW"}
    by_key = {e["key"]: e for e in entries}
    assert by_key["MSG"]["value"]["expr"] == '"pub const FAKE_IN_STR: u64 = 0x1234; buf[0..4]"'
    assert by_key["RAW"]["value"]["expr"] == 'r#"const FAKE_IN_RAW: u32 = 1 << 7;"#'
    ok, tot, fails = hh.verify_provenance(entries, tmp_path)
    assert ok == tot and not fails


def test_extracts_repr_c_and_align_and_packed_and_enum(tmp_path: Path) -> None:
    rs = tmp_path / "src" / "abi.rs"
    rs.parent.mkdir(parents=True)
    rs.write_text(
        '''\
#[repr(C, align(64))]
pub struct Cursor {
    pub value: u32,
}

#[repr(packed)]
#[derive(Clone, Copy)]
pub struct WireHdr {
    pub magic: u16,
    pub len: u16,
}

#[repr(u8)]
pub enum Op {
    Ping = 0x01,
    Pong = 1 << 2,
}
''',
        encoding="utf-8",
    )
    b = hh.harvest_crate(tmp_path, include_source=True, include_tests=False)
    by_key = {(e["kind"], e["key"]): e for e in b["handbook"]["entries"]}
    assert ("repr_struct", "Cursor") in by_key
    assert by_key[("repr_struct", "Cursor")]["value"]["repr"] == "C, align(64)"
    assert by_key[("repr_struct", "Cursor")]["value"]["fields"] == [{"name": "value", "type": "u32"}]

    assert ("repr_struct", "WireHdr") in by_key
    assert by_key[("repr_struct", "WireHdr")]["value"]["repr"] == "packed"
    assert [f["name"] for f in by_key[("repr_struct", "WireHdr")]["value"]["fields"]] == ["magic", "len"]

    assert ("repr_enum", "Op") in by_key
    assert by_key[("repr_enum", "Op")]["value"]["variants"] == [
        {"name": "Ping", "expr": "0x01", "value": 1},
        {"name": "Pong", "expr": "1 << 2", "value": 4},
    ]


def test_extracts_hex_consts_bitflags_offsets_magic_match_and_assert_eq(tmp_path: Path) -> None:
    rs = tmp_path / "src" / "proto.rs"
    rs.parent.mkdir(parents=True)
    rs.write_text(
        '''\
pub const MAGIC: u64 = 0xdc3a_ae21_371a_60b3;
pub const FW_VERSION: &str = "535.113.01";
const FLAG_ENABLE: u32 = 1 << 10;
pub fn decode(buf: &[u8], reg: u32) -> u8 {
    if buf[0] != 0x54 || buf[1] != 0x9b {
        return 0;
    }
    let _mode = (reg >> 8) & 3;
    wr64(buf, 16, MAGIC);
    buf[2..6][0]
}
pub fn vendor(id: u16) -> &'static str {
    match id {
        0x8086 => "Intel", // PCI vendor
        0x10de => "NVIDIA",
        _ => "Unknown",
    }
}
#[cfg(test)]
mod tests {
    #[test]
    fn checks_magic() {
        assert_eq!(MAGIC, 0xdc3a_ae21_371a_60b3);
        assert_eq!(vendor(0x8086), "Intel");
    }
}
''',
        encoding="utf-8",
    )
    src_only = hh.harvest_crate(tmp_path, include_source=True, include_tests=False)
    assert all(e["origin"] == "source" for e in src_only["handbook"]["entries"])
    assert not any(e["kind"] == "test_assert_eq" for e in src_only["handbook"]["entries"])

    both = hh.harvest_crate(tmp_path, include_source=True, include_tests=True)
    by_key = {(e["kind"], e["key"]): e for e in both["handbook"]["entries"]}
    assert by_key[("const", "MAGIC")]["value"]["eval"] == 0xDC3AAE21371A60B3
    assert by_key[("const", "FW_VERSION")]["value"]["expr"] == '"535.113.01"'
    assert by_key[("bitflag_shift", "FLAG_ENABLE")]["value"]["eval"] == 1024
    assert by_key[("bitflag_shift", "reg>>8&3")]["value"] == {"var": "reg", "op": ">>", "shift": 8, "mask": 3}
    assert by_key[("protocol_offset", "buf[0]!=0x54")]["value"]["magic_int"] == 0x54
    assert by_key[("protocol_offset", "buf[2..6]")]["value"]["width"] == 4
    assert by_key[("protocol_offset", "wr64:buf@16")]["value"]["offset"] == 16
    assert by_key[("magic_match", "0x8086")]["value"]["rhs"] == '"Intel"'
    assert by_key[("test_assert_eq", "checks_magic:MAGIC")]["origin"] == "test"
    assert by_key[("test_assert_eq", "checks_magic:vendor(0x8086)")]["value"]["rhs"] == '"Intel"'

    ok, tot, fails = hh.verify_provenance(both["handbook"]["entries"], tmp_path)
    assert ok == tot and not fails


def test_eval_pure_int_expr_safety() -> None:
    assert hh.eval_pure_int_expr("(20 << 20) + (8 << 20)") == (28 << 20)
    assert hh.eval_pure_int_expr("0x10_0000") == 0x100000
    assert hh.eval_pure_int_expr("0b1010_0101u8") == 0xA5
    assert hh.eval_pure_int_expr("0o755") == 0o755
    assert hh.eval_pure_int_expr("1 << 200") is None
    assert hh.eval_pure_int_expr("foo() + 1") is None
    # Width-preserving bitwise complements (Codex P2 regression)
    assert hh.eval_pure_int_expr("!0u8") == 255
    assert hh.eval_pure_int_expr("!0u16") == 0xFFFF
    assert hh.eval_pure_int_expr("!0u32") == 4294967295
    assert hh.eval_pure_int_expr("!0u64") == (1 << 64) - 1
    assert hh.eval_pure_int_expr("!0u128") == (1 << 128) - 1
    assert hh.eval_pure_int_expr("!0i8") == -1
    assert hh.eval_pure_int_expr("!1i32") == -2
    assert hh.eval_pure_int_expr("!0", int_type="u8") == 255
    assert hh.eval_pure_int_expr("!(1u8 << 3)") == 247
    assert hh.eval_pure_int_expr("!!0u32") == 0
    assert hh.eval_pure_int_expr("!0") is None
    assert hh.eval_pure_int_expr("!0usize") is None
    assert hh.eval_pure_int_expr("!0isize") is None
    assert hh.eval_pure_int_expr("!(1 << 2)") is None
    assert hh.eval_pure_int_expr("!0u8 & 0x0f") == 0x0F
    # Shift-count types stay independent of the enclosing constant type (matches rustc).
    assert hh.eval_pure_int_expr("1 << ((!0 >> 8) & 1)", int_type="u8") == 2
    assert hh.eval_pure_int_expr("1 << ((!0 >> 8) & 1)", int_type="i8") == 2
    assert hh.eval_pure_int_expr("1 << ((!0 >> 8) & 1)", int_type="u128") == 2
    assert hh.eval_pure_int_expr("1 << ((!0 >> 8) & 1)", int_type="usize") == 2
    assert hh.eval_pure_int_expr("1 << ((!0 & 0xff) >> 8)", int_type="u8") == 1
    assert hh.eval_pure_int_expr("1 << (!0 + 1)", int_type="u8") == 1
    assert hh.eval_pure_int_expr("1 << ((!0u16 >> 8) & 1)", int_type="u8") == 2
    assert hh.eval_pure_int_expr("1 << (!0u8 >> 7)", int_type="u8") == 2
    assert hh.eval_pure_int_expr("1 << (!0u8 >> 8)", int_type="u8") is None
    assert hh.eval_pure_int_expr("1 << !0u8", int_type="u8") is None
    assert hh.eval_pure_int_expr("1 << ((!0 >> 8) & 1u8)", int_type="u8") is None
    assert hh.eval_pure_int_expr("1 << (0u8 + (!0 >> 8))", int_type="u8") is None
    assert hh.eval_pure_int_expr("(!0 >> 8) & 1", int_type="u8") is None
    assert hh.eval_pure_int_expr("1 << 8", int_type="u8") is None
    assert hh.eval_pure_int_expr("1 << 32", int_type="u32") is None
    assert hh.eval_pure_int_expr("1 << 31", int_type="u32") == 2147483648
    assert hh.eval_pure_int_expr("1u8 << (!0 >> 8)") is None
    assert hh.eval_pure_int_expr("!(1 << 3u8)") is None
    assert hh.eval_pure_int_expr("(!0) + 0u16") == 65535
    assert hh.eval_pure_int_expr("1 << (0u8 + (1u16 >> 1))", int_type="u8") is None


def test_bitwise_complement_consts_preserve_width(tmp_path: Path) -> None:
    rs = tmp_path / "src" / "masks.rs"
    rs.parent.mkdir(parents=True)
    rs.write_text(
        """\
pub const MASK_U8: u8 = !0u8;
pub const MASK_U32: u32 = !0u32;
pub const MASK_TYPED_ONLY: u16 = !0;
pub const MASK_I8: i8 = !0i8;
pub const MASK_USIZE: usize = !0usize;
pub const SHIFT_INDEP: u8 = 1 << ((!0 >> 8) & 1);
pub const SHIFT_NEG_ONE: u8 = 1 << (!0 + 1);
pub const SHIFT_OVERFLOW_U8: u8 = 1 << !0u8;
pub const COMPL_U8: u8 = !0;
#[repr(u8)]
pub enum Bits {
    All = !0,
    IndepShift = 1 << ((!0 >> 8) & 1),
}
""",
        encoding="utf-8",
    )
    hb = hh.harvest_crate(tmp_path, include_source=True, include_tests=False)["handbook"]
    by_key = {(e["kind"], e["key"]): e for e in hb["entries"]}
    assert by_key[("const", "MASK_U8")]["value"]["eval"] == 255
    assert by_key[("const", "MASK_U32")]["value"]["eval"] == 4294967295
    assert by_key[("const", "MASK_TYPED_ONLY")]["value"]["eval"] == 65535
    assert by_key[("const", "MASK_I8")]["value"]["eval"] == -1
    assert by_key[("const", "MASK_USIZE")]["value"]["eval"] is None
    assert by_key[("const", "COMPL_U8")]["value"]["eval"] == 255
    assert by_key[("bitflag_shift", "SHIFT_INDEP")]["value"]["eval"] == 2
    assert by_key[("bitflag_shift", "SHIFT_NEG_ONE")]["value"]["eval"] == 1
    assert by_key[("bitflag_shift", "SHIFT_OVERFLOW_U8")]["value"]["eval"] is None
    assert by_key[("repr_enum", "Bits")]["value"]["variants"] == [
        {"name": "All", "expr": "!0", "value": 255},
        {"name": "IndepShift", "expr": "1 << ((!0 >> 8) & 1)", "value": 2},
    ]


def test_excludes_standalone_and_integration_tests_from_source(tmp_path: Path) -> None:
    lib = tmp_path / "src" / "lib.rs"
    lib.parent.mkdir(parents=True)
    lib.write_text(
        """\
pub const REAL_CONST: u32 = 42;

#[test]
fn standalone_test() {
    const TEST_ONLY_CONST: u32 = 99;
    let buf = [0u8; 8];
    assert_eq!(buf[0..4].len(), 4);
    assert_eq!(TEST_ONLY_CONST, 99);
}

#[tokio::test]
async fn standalone_async_test() {
    const ASYNC_TEST_CONST: u32 = 7;
    assert_eq!(ASYNC_TEST_CONST, 7);
}
""",
        encoding="utf-8",
    )
    integ = tmp_path / "tests" / "integ.rs"
    integ.parent.mkdir(parents=True)
    integ.write_text(
        """\
const INTEG_CONST: u32 = 123;
#[test]
fn integ_check() {
    assert_eq!(INTEG_CONST, 123);
}
""",
        encoding="utf-8",
    )
    src_only = hh.harvest_crate(tmp_path, include_source=True, include_tests=False)["handbook"]
    assert {(e["kind"], e["key"]) for e in src_only["entries"]} == {("const", "REAL_CONST")}

    both = hh.harvest_crate(tmp_path, include_source=True, include_tests=True)["handbook"]
    assert all(e["origin"] == "source" for e in both["entries"] if e["key"] == "REAL_CONST")
    assert not any(
        e["key"] in {"TEST_ONLY_CONST", "ASYNC_TEST_CONST", "INTEG_CONST", "buf[0..4]"}
        for e in both["entries"]
    )
    assert any(
        e["origin"] == "test" and e["kind"] == "test_assert_eq" and e["key"] == "standalone_test:TEST_ONLY_CONST"
        for e in both["entries"]
    )
    assert any(
        e["origin"] == "test" and e["kind"] == "test_assert_eq" and e["key"] == "integ_check:INTEG_CONST"
        for e in both["entries"]
    )


def test_determinism_and_manifest_bundle(tmp_path: Path) -> None:
    task = TASKS_ROOT / "sex-vmd-05137a72"
    b1 = hh.harvest_crate(task / "solution", root_for_rel=task)
    b2 = hh.harvest_crate(task / "solution", root_for_rel=task)
    assert b1["handbook_bytes"] == b2["handbook_bytes"]
    assert b1["manifest"]["tree_hash"] == b2["manifest"]["tree_hash"]
    assert b1["manifest"]["tree_hash"].startswith(f"{hh.HASH_ALG}:")

    out_dir = tmp_path / "vmd.handbook"
    hh.write_bundle(b1, out_dir)
    assert (out_dir / "handbook.json").is_file()
    assert (out_dir / "HANDBOOK_MANIFEST.json").is_file()
    manifest = json.loads((out_dir / "HANDBOOK_MANIFEST.json").read_text(encoding="utf-8"))
    hb_bytes = (out_dir / "handbook.json").read_bytes()
    assert manifest["files"][0]["hash"] == hh.hash_bytes(hb_bytes)
    assert manifest["files"][0]["size"] == len(hb_bytes)


def test_real_corpus_provenance_100pct_and_latency_budget() -> None:
    assert TASKS_ROOT.is_dir()
    # Warm pass + benchmark across all 48 real tasks
    report = hh.run_benchmark(TASKS_ROOT, out_path=None)
    assert report["crates_scanned"] == 48
    assert report["verdict"] == "KEEP"
    assert report["provenance"]["match_pct"] == 100.0
    assert report["provenance"]["verified"] == report["provenance"]["total"] > 0
    assert report["determinism"]["byte_identical_crates"] == 48
    assert report["source_only_solution"]["coverage_pct"] >= 90.0
    assert report["source_only_solution"]["median_ms"] < 100.0
    assert report["source_only_workspace"]["counts_by_kind"].get("repr_struct", 0) >= 5
    # Verify FW_VERSION and PCI vendor match strings are extracted intact (no truncation)
    gpu = hh.harvest_crate(TASKS_ROOT / "sex-gpu-nv-64cbf039" / "solution", root_for_rel=TASKS_ROOT / "sex-gpu-nv-64cbf039")
    fw = [e for e in gpu["handbook"]["entries"] if e["key"] == "FW_VERSION"]
    assert len(fw) == 1 and fw[0]["value"]["expr"] == '"535.113.01"'
    hwdb = hh.harvest_crate(TASKS_ROOT / "sex-hwdb-19ddf35a" / "solution", root_for_rel=TASKS_ROOT / "sex-hwdb-19ddf35a")
    intel = [e for e in hwdb["handbook"]["entries"] if e["kind"] == "magic_match" and e["key"] == "0x8086"]
    assert intel and intel[0]["value"]["rhs"] == '"Intel"'
    # Sanity latency check on a single crate
    t0 = time.perf_counter()
    hh.harvest_crate(TASKS_ROOT / "struct-layout-00000065" / "solution")
    assert (time.perf_counter() - t0) * 1000.0 < 100.0


def _rustc_eval_batch(cases: list[tuple[str, str]]) -> dict[int, tuple[bool, int | None]]:
    """Compile and evaluate `(int_type, expr)` pairs with real `rustc`.

    Returns `{idx: (ok, value_or_None)}`. Fast path compiles valid candidates
    in a single `rustc` binary; falls back to per-case checks for rejected ones.
    """
    import concurrent.futures
    import shutil
    import subprocess
    import tempfile

    assert shutil.which("rustc") is not None, "rustc is required for differential tests"
    results: dict[int, tuple[bool, int | None]] = {}

    def check_one(idx: int, ty: str, expr: str, tmp: str) -> tuple[int, bool, int | None]:
        src_path = Path(tmp) / f"c_{idx}.rs"
        bin_path = Path(tmp) / f"c_{idx}"
        code_strict = (
            "#![allow(dead_code, unused_parens)]\n"
            f"const X: {ty} = {expr};\n"
            'fn main() { println!("{}", X); }\n'
        )
        src_path.write_text(code_strict, encoding="utf-8")
        comp = subprocess.run(
            ["rustc", "--edition", "2021", str(src_path), "-o", str(bin_path)],
            capture_output=True,
            text=True,
        )
        if comp.returncode != 0:
            return idx, False, None
        run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=True)
        return idx, True, int(run.stdout.strip())

    with tempfile.TemporaryDirectory() as tmp:
        # First try a single combined binary for all cases expected to succeed by our evaluator
        py_vals = {i: hh.eval_pure_int_expr(expr, int_type=ty) for i, (ty, expr) in enumerate(cases)}
        likely_ok = [i for i, v in py_vals.items() if v is not None]
        need_individual = [i for i, v in py_vals.items() if v is None]

        if likely_ok:
            lines = ["#![allow(dead_code, unused_parens)]"]
            for i in likely_ok:
                ty, expr = cases[i]
                lines.append(f"const C_{i}: {ty} = {expr};")
            lines.append("fn main() {")
            for i in likely_ok:
                lines.append(f'    println!("{i}:{{}}", C_{i});')
            lines.append("}")
            batch_rs = Path(tmp) / "batch.rs"
            batch_bin = Path(tmp) / "batch"
            batch_rs.write_text("\n".join(lines) + "\n", encoding="utf-8")
            comp = subprocess.run(
                ["rustc", "--edition", "2021", str(batch_rs), "-o", str(batch_bin)],
                capture_output=True,
                text=True,
            )
            if comp.returncode == 0:
                run = subprocess.run([str(batch_bin)], capture_output=True, text=True, check=True)
                for line in run.stdout.splitlines():
                    k, v = line.split(":", 1)
                    results[int(k)] = (True, int(v))
            else:
                need_individual.extend(likely_ok)

        if need_individual:
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = [
                    ex.submit(check_one, i, cases[i][0], cases[i][1], tmp)
                    for i in need_individual
                ]
                for f in concurrent.futures.as_completed(futs):
                    i, ok, val = f.result()
                    results[i] = (ok, val)

    return results


def test_g1_g2_shift_wrapping_and_overflow_differential_vs_rustc() -> None:
    cases: list[tuple[str, str, int | None]] = [
        # G1: shift width truncation / sign-extension
        ("u8", "(!0) << 1", 254),
        ("u16", "(!0) << 1", 65534),
        ("u8", "!0u8 << 1", 254),
        ("u8", "(!0u8 << 4) >> 4", 15),
        ("u8", "((!0) << 4) >> 4", 15),
        ("i8", "1 << 7", -128),
        ("i16", "1 << 15", -32768),
        ("i32", "1 << 31", -2147483648),
        ("i64", "1 << 63", -(1 << 63)),
        ("i128", "1 << 127", -(1 << 127)),
        # G1: invalid negative shifts rejected
        ("u8", "1 << ((1i32 << 31) >> 31)", None),
        ("u8", "1 << ((1i8 << 7) >> 7)", None),
        ("u8", "1 << ((1 << 31) >> 31)", None),
        # G2: unary +, unary - on unsigned, literal range, arithmetic overflow
        ("i32", "+1", None),
        ("u8", "+1", None),
        ("u8", "-0", None),
        ("u8", "-1", None),
        ("u16", "-(1u16)", None),
        ("i8", "-128", -128),
        ("i8", "-128i8", -128),
        ("i8", "-(128)", -128),
        ("i8", "-(-128i8)", None),
        ("i8", "-128 / -1", None),
        ("i8", "-128 % -1", None),
        ("u8", "255 + 1", None),
        ("u8", "0 - 1", None),
        ("i8", "127 + 1", None),
        ("i8", "-128 - 1", None),
        ("u8", "16 * 16", None),
        ("i8", "16 * 8", None),
        ("u8", "256", None),
        ("i8", "128", None),
        ("i8", "-129", None),
        ("u8", "1 << (0x8000_0000 - 0x8000_0000)", None),
        ("u8", "1 << (0 - 1)", None),
        ("i8", "127 / -1", -127),
        ("i8", "-127 % 4", -3),
        ("i8", "(-128i8) + 0", -128),
    ]
    rustc_res = _rustc_eval_batch([(ty, expr) for ty, expr, _ in cases])
    for idx, (ty, expr, expected) in enumerate(cases):
        got = hh.eval_pure_int_expr(expr, int_type=ty)
        ok, rval = rustc_res[idx]
        assert got == expected, f"python mismatch for {ty}: {expr}: got={got} expected={expected}"
        if expected is None:
            assert not ok, f"rustc unexpectedly accepted {ty}: {expr} -> {rval}"
        else:
            assert ok and rval == expected, f"rustc mismatch for {ty}: {expr}: ok={ok} rval={rval} expected={expected}"


def test_g2_differential_fuzz_vs_rustc() -> None:
    import random

    rng = random.Random(20261228)
    types = ["u8", "i8", "u16", "i16", "u32", "i32"]
    bin_ops = ["+", "-", "*", "/", "%", "&", "|", "^"]
    shift_ops = ["<<", ">>"]

    def gen_atom(ty: str) -> str:
        choice = rng.randrange(6)
        if choice == 0:
            return str(rng.choice([0, 1, 2, 3, 4, 7, 8, 15, 16, 127, 128, 255, 256, 32767, 32768, 65535]))
        if choice == 1:
            return f"0x{rng.choice([0, 1, 0x0F, 0x7F, 0x80, 0xFF, 0x7FFF, 0x8000, 0xFFFF, 0x7FFFFFFF, 0x80000000]):x}"
        if choice == 2:
            return "!0"
        if choice == 3:
            return f"-{rng.choice([0, 1, 2, 7, 127, 128, 129, 32768])}"
        if choice == 4:
            return f"+{rng.choice([0, 1])}"
        return f"({rng.choice([0, 1, 2, 3, 127, 255])} {rng.choice(bin_ops)} {rng.choice([0, 1, 2, 4, 7, 128])})"

    def gen_expr(ty: str) -> str:
        kind = rng.randrange(4)
        if kind == 0:
            return f"({gen_atom(ty)}) {rng.choice(bin_ops)} ({gen_atom(ty)})"
        if kind == 1:
            rhs = rng.choice(["0", "1", "3", "7", "8", "15", "16", "31", "32", "-1", "(!0 >> 8) & 1", "((1i32 << 31) >> 31)", "((1 << 31) >> 31)", "0x8000_0000 - 0x8000_0000"])
            return f"({gen_atom(ty)}) {rng.choice(shift_ops)} ({rhs})"
        if kind == 2:
            return f"({gen_atom(ty)} << {rng.choice([0, 1, 4, 7])}) >> {rng.choice([0, 1, 4, 7])}"
        return f"!({gen_atom(ty)})"

    cases = []
    for _ in range(48):
        ty = rng.choice(types)
        cases.append((ty, gen_expr(ty)))

    rustc_res = _rustc_eval_batch(cases)
    mismatches = []
    for idx, (ty, expr) in enumerate(cases):
        got = hh.eval_pure_int_expr(expr, int_type=ty)
        ok, rval = rustc_res[idx]
        if ok:
            if got != rval:
                mismatches.append(f"{ty}: {expr} => py={got!r}, rustc={rval!r}")
        else:
            if got is not None:
                mismatches.append(f"{ty}: {expr} => py={got!r}, rustc=ERR")
    assert not mismatches, "differential mismatches vs rustc:\n" + "\n".join(mismatches)
