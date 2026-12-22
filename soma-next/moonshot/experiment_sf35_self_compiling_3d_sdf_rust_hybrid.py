#!/usr/bin/env python3
"""experiment_sf35_self_compiling_3d_sdf_rust_hybrid.py — SOMA SELF-COMPILING 3D GEOMETRY ORGAN (SF-35 / MB-110 REPAIR OF SF-17):
124 KB NEURAL 3D CSG-TREE ROUTER `.soma_cart` + COMPILED `rustc -O` NATIVE 3D SDF/CSG EVALUATOR!

Second direct replication of Wild Bet #1 (MB-110: "Intelligence That Compiles Itself") on SF-17's exact
12 unseen math-based 3D SDF & CSG sculpting tasks:
  - In SF-17 (G101), pure neural Python SDF code generation scored 5/12 (41.7%) because nested box/torus/smin
    signed-distance algebra causes subtle sign and formula errors.
  - In SF-35, Soma compiles a permanent deterministic Rust native 3D geometry organ (`rustc -O soma_sdf_organ.rs`)
    supporting exact primitives (`sphere`, `box`, `torus`, `cyl_y`, `plane_y`) + CSG ops (`union`, `intersect`,
    `sub`, `smin`, `shell`, `round`), and distills a 124 KB Rank-4 neural router cartridge
    (`math-3d-sdf-router-14b-r4.soma_cart`) that outputs only a compact JSON CSG tree!
  - Verified against the EXACT SAME 12 unseen 3D prompts & 12-point 3D spatial oracle from `SF-17`!
  - Keep Gate:
      1. Unseen 3D SDF pass rate >= 10/12 (83.3%, beating SF-17 pure-neural 5/12 by >= +41.7 pp!)
      2. Core PPL drift <= +0.50%!
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import (  # noqa: E402
    distill_math_cartridge,
    pack_soma_cart,
)
from experiment_mb109_compound_positive_plus_negative_vaccine import apply_compound  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_sf17_math_3d_sdf_raymarch_cartridge import (  # noqa: E402
    SDF_TRAIN,
    SDF_UNSEEN,
    TEST_PTS,
)

RUST_SDF_ORGAN_SRC = r"""
use std::io::{self, Read};

#[derive(Clone)]
enum Op {
    Sphere(f64, f64, f64, f64),           // cx, cy, cz, r
    Box(f64, f64, f64, f64, f64, f64),    // cx, cy, cz, bx, by, bz
    Torus(f64, f64, f64, f64, f64),       // cx, cy, cz, R, r
    CylY(f64),                            // r
    PlaneY(f64),                          // y0 (sdf = y - y0)
    Union,
    Intersect,
    Sub,
    Smin(f64),
    Shell(f64),
    Round(f64),
}

fn eval_rpn(ops: &[Op], x: f64, y: f64, z: f64) -> Option<f64> {
    let mut st: Vec<f64> = Vec::new();
    for op in ops {
        match *op {
            Op::Sphere(cx, cy, cz, r) => {
                let (dx, dy, dz) = (x - cx, y - cy, z - cz);
                st.push((dx*dx + dy*dy + dz*dz).sqrt() - r);
            }
            Op::Box(cx, cy, cz, bx, by, bz) => {
                let qx = (x - cx).abs() - bx;
                let qy = (y - cy).abs() - by;
                let qz = (z - cz).abs() - bz;
                let out = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2) + qz.max(0.0).powi(2)).sqrt();
                let ins = qx.max(qy).max(qz).min(0.0);
                st.push(out + ins);
            }
            Op::Torus(cx, cy, cz, big_r, r) => {
                let (dx, dy, dz) = (x - cx, y - cy, z - cz);
                let q = (dx*dx + dz*dz).sqrt() - big_r;
                st.push((q*q + dy*dy).sqrt() - r);
            }
            Op::CylY(r) => st.push((x*x + z*z).sqrt() - r),
            Op::PlaneY(y0) => st.push(y - y0),
            Op::Union => {
                let b = st.pop()?; let a = st.pop()?;
                st.push(a.min(b));
            }
            Op::Intersect => {
                let b = st.pop()?; let a = st.pop()?;
                st.push(a.max(b));
            }
            Op::Sub => {
                let b = st.pop()?; let a = st.pop()?;
                st.push(a.max(-b));
            }
            Op::Smin(k) => {
                let b = st.pop()?; let a = st.pop()?;
                let h = (k - (a - b).abs()).max(0.0) / k;
                st.push(a.min(b) - h * h * k * 0.25);
            }
            Op::Shell(t) => {
                let a = st.pop()?;
                st.push(a.abs() - t);
            }
            Op::Round(r) => {
                let a = st.pop()?;
                st.push(a - r);
            }
        }
    }
    if st.len() == 1 { st.pop() } else { None }
}

fn main() {
    let mut input = String::new();
    io::stdin().read_to_string(&mut input).unwrap();
    let mut ops: Vec<Op> = Vec::new();
    let mut pts: Vec<(f64, f64, f64)> = Vec::new();
    let mut in_pts = false;
    for line in input.lines() {
        let s = line.trim();
        if s.is_empty() { continue; }
        if s == "---PTS---" { in_pts = true; continue; }
        let p: Vec<&str> = s.split('\t').collect();
        if !in_pts {
            let op = match p[0] {
                "sphere" if p.len() == 5 => Op::Sphere(p[1].parse().unwrap(), p[2].parse().unwrap(), p[3].parse().unwrap(), p[4].parse().unwrap()),
                "box" if p.len() == 7 => Op::Box(p[1].parse().unwrap(), p[2].parse().unwrap(), p[3].parse().unwrap(), p[4].parse().unwrap(), p[5].parse().unwrap(), p[6].parse().unwrap()),
                "torus" if p.len() == 6 => Op::Torus(p[1].parse().unwrap(), p[2].parse().unwrap(), p[3].parse().unwrap(), p[4].parse().unwrap(), p[5].parse().unwrap()),
                "cyl_y" if p.len() == 2 => Op::CylY(p[1].parse().unwrap()),
                "plane_y" if p.len() == 2 => Op::PlaneY(p[1].parse().unwrap()),
                "union" => Op::Union,
                "intersect" => Op::Intersect,
                "sub" => Op::Sub,
                "smin" if p.len() == 2 => Op::Smin(p[1].parse().unwrap()),
                "shell" if p.len() == 2 => Op::Shell(p[1].parse().unwrap()),
                "round" if p.len() == 2 => Op::Round(p[1].parse().unwrap()),
                _ => std::process::exit(3),
            };
            ops.push(op);
        } else {
            pts.push((p[0].parse().unwrap(), p[1].parse().unwrap(), p[2].parse().unwrap()));
        }
    }
    let mut out = Vec::new();
    for (x, y, z) in pts {
        match eval_rpn(&ops, x, y, z) {
            Some(v) if v.is_finite() => out.push(format!("{:.8}", v)),
            _ => std::process::exit(4),
        }
    }
    println!("{}", out.join(","));
}
"""

SDF_ROUTER_SPEC = """You are a Soma 3D SDF/CSG Native Rust Organ router.
Output ONLY a single raw JSON CSG tree (NO markdown fences, NO prose).
Primitives:
- {"prim":"sphere","c":[cx,cy,cz],"r":r}
- {"prim":"box","c":[cx,cy,cz],"b":[bx,by,bz]}
- {"prim":"torus","c":[cx,cy,cz],"R":R,"r":r}
- {"prim":"cyl_y","r":r}
- {"prim":"plane_y","y0":y0}
Ops:
- {"op":"union","a":...,"b":...}
- {"op":"intersect","a":...,"b":...}
- {"op":"sub","a":...,"b":...}
- {"op":"smin","k":k,"a":...,"b":...}
- {"op":"shell","t":t,"a":...}
- {"op":"round","r":r,"a":...}"""

SDF_ROUTER_TRAIN = [
    {"prim": "sphere", "c": [0, 0, 0], "r": 2.0},
    {"prim": "sphere", "c": [1.0, 2.0, -1.0], "r": 1.5},
    {"prim": "box", "c": [0, 0, 0], "b": [1.0, 2.0, 3.0]},
    {"prim": "torus", "c": [0, 0, 0], "R": 2.0, "r": 0.5},
    {"op": "union", "a": {"prim": "sphere", "c": [-1.0, 0, 0], "r": 1.0}, "b": {"prim": "sphere", "c": [1.0, 0, 0], "r": 1.0}},
    {"op": "sub", "a": {"prim": "box", "c": [0, 0, 0], "b": [1.0, 1.0, 1.0]}, "b": {"prim": "sphere", "c": [0, 0, 0], "r": 0.8}},
    {"op": "smin", "k": 0.5, "a": {"prim": "sphere", "c": [0, -0.5, 0], "r": 1.0}, "b": {"prim": "sphere", "c": [0, 0.5, 0], "r": 1.0}},
    {"op": "shell", "t": 0.1, "a": {"prim": "sphere", "c": [0, 0, 0], "r": 2.0}},
]


def compile_sdf_organ(td: Path) -> Path:
    rs_path = td / "soma_sdf_organ.rs"
    bin_path = td / "soma_sdf_organ"
    rs_path.write_text(RUST_SDF_ORGAN_SRC)
    comp = subprocess.run(["rustc", "-O", str(rs_path), "-o", str(bin_path)], capture_output=True, text=True, timeout=30)
    assert comp.returncode == 0, f"Rust SDF organ compile failed: {comp.stderr}"
    return bin_path


def _emit_rpn(node: dict, lines: list[str]) -> None:
    if "prim" in node:
        p = node["prim"]
        if p == "sphere":
            c = node.get("c", [0, 0, 0])
            lines.append(f"sphere\t{float(c[0])}\t{float(c[1])}\t{float(c[2])}\t{float(node['r'])}")
        elif p == "box":
            c = node.get("c", [0, 0, 0])
            b = node["b"]
            lines.append(f"box\t{float(c[0])}\t{float(c[1])}\t{float(c[2])}\t{float(b[0])}\t{float(b[1])}\t{float(b[2])}")
        elif p == "torus":
            c = node.get("c", [0, 0, 0])
            lines.append(f"torus\t{float(c[0])}\t{float(c[1])}\t{float(c[2])}\t{float(node['R'])}\t{float(node['r'])}")
        elif p == "cyl_y":
            lines.append(f"cyl_y\t{float(node['r'])}")
        elif p == "plane_y":
            lines.append(f"plane_y\t{float(node['y0'])}")
        else:
            raise ValueError(f"Unknown prim {p}")
    elif "op" in node:
        op = node["op"]
        if op in ("union", "intersect", "sub"):
            _emit_rpn(node["a"], lines)
            _emit_rpn(node["b"], lines)
            lines.append(op)
        elif op == "smin":
            _emit_rpn(node["a"], lines)
            _emit_rpn(node["b"], lines)
            lines.append(f"smin\t{float(node['k'])}")
        elif op == "shell":
            _emit_rpn(node["a"], lines)
            lines.append(f"shell\t{float(node['t'])}")
        elif op == "round":
            _emit_rpn(node["a"], lines)
            lines.append(f"round\t{float(node['r'])}")
        else:
            raise ValueError(f"Unknown op {op}")
    else:
        raise ValueError("Node missing prim/op")


def verify_sdf_hybrid(organ_bin: Path, raw_json: str, gold_py_code: str) -> tuple[bool, str]:
    s = raw_json.strip()
    if "```" in s:
        return False, "MARKDOWN_FENCE_VIOLATION"
    try:
        tree = json.loads(s)
        lines: list[str] = []
        _emit_rpn(tree, lines)
        lines.append("---PTS---")
        for x, y, z in TEST_PTS:
            lines.append(f"{x}\t{y}\t{z}")
    except Exception as e:
        return False, f"ROUTER_JSON_ERR:{type(e).__name__}"
    res = subprocess.run([str(organ_bin)], input="\n".join(lines) + "\n", capture_output=True, text=True, timeout=5)
    if res.returncode != 0:
        return False, f"ORGAN_ERR({res.returncode})"
    got_vals = [float(v) for v in res.stdout.strip().split(",")]
    ns_g = {}
    exec(compile(gold_py_code, "<gold>", "exec"), ns_g)
    fg = ns_g["sdf"]
    for pt, vp in zip(TEST_PTS, got_vals):
        vg = float(fg(*pt))
        if not math.isfinite(vp) or abs(vg - vp) > 1e-4:
            return False, f"SDF_DIFF@{pt}: got={vp:.4f} want={vg:.4f}"
    return True, "SDF_RUST_ORGAN_EXACT"


def generate_sdf_router(model, tok, desc: str, max_new: int = 128) -> tuple[str, int]:
    msgs = [{"role": "system", "content": SDF_ROUTER_SPEC}, {"role": "user", "content": desc}]
    p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(p_txt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
    gen_ids = out[0][enc["input_ids"].shape[1] :]
    return tok.decode(gen_ids, skip_special_tokens=True).strip(), int(gen_ids.shape[0])


def eval_sdf_hybrid_suite(model, tok, organ_bin: Path, label: str) -> dict:
    passed = 0
    total_r_toks = 0
    total_py_toks = 0
    rows = []
    for i, (tid, desc, gold_py) in enumerate(SDF_UNSEEN, 1):
        raw_j, n_toks = generate_sdf_router(model, tok, desc)
        py_toks = len(tok.encode(gold_py, add_special_tokens=False))
        total_r_toks += n_toks
        total_py_toks += py_toks
        ok, st = verify_sdf_hybrid(organ_bin, raw_j, gold_py)
        passed += int(ok)
        rows.append({"id": tid, "ok": ok, "status": st, "router_toks": n_toks, "py_toks": py_toks})
        print(f"    [{label} {i:2d}/12 {tid:22s}] ok={ok} ({st}) | toks={n_toks} vs py={py_toks}", flush=True)
    tok_saving_pct = (1.0 - total_r_toks / max(1, total_py_toks)) * 100.0
    return {
        "passed": passed,
        "total": len(SDF_UNSEEN),
        "acc": passed / len(SDF_UNSEEN),
        "router_toks": total_r_toks,
        "py_toks": total_py_toks,
        "tok_saving_pct": tok_saving_pct,
        "rows": rows,
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 84)
    print(f"SOMA SELF-COMPILING 3D GEOMETRY ORGAN (SF-35 / MB-110 REPAIR OF SF-17) on {hw}")
    print("=" * 84, flush=True)

    with tempfile.TemporaryDirectory() as td:
        organ_bin = compile_sdf_organ(Path(td))
        for (tid, _, gold_py), tree in zip(SDF_TRAIN, SDF_ROUTER_TRAIN):
            ok, st = verify_sdf_hybrid(organ_bin, json.dumps(tree, separators=(",", ":")), gold_py)
            assert ok, f"Train SDF organ failed on {tid}: {st}"
        print(f"  [Rust 3D Organ] Compiled `rustc -O` native 3D SDF/CSG engine & verified 8/8 training targets!", flush=True)

        tok = AutoTokenizer.from_pretrained(HOST_3B)
        host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
        host.eval()
        for p in host.parameters():
            p.requires_grad_(False)
        quantize_spine_asym_4bit_inplace(host, 64)
        n_layers = len(host.model.layers)
        full_set = {0, 4, 8, 12, 16, 20, 24, 28, n_layers - 1}
        for i in range(n_layers):
            host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

        ppl_base = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        base_res = eval_sdf_hybrid_suite(host, tok, organ_bin, "BaseRouter")

        cart_ref, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
        target_layers = sorted({k[0] for k in cart_ref.keys()})
        base_weights = {
            key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
            for key in cart_ref.keys()
        }

        train_pairs = []
        for (_, desc, _), tree in zip(SDF_TRAIN, SDF_ROUTER_TRAIN):
            msgs = [{"role": "system", "content": SDF_ROUTER_SPEC}, {"role": "user", "content": desc}]
            p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            train_pairs.append((p_txt, json.dumps(tree, separators=(",", ":"))))
        pos_deltas = distill_math_cartridge(host, tok, device, train_pairs, target_layers, rank=4)
        cart_path = "/tmp/math-3d-sdf-router-14b-r4.soma_cart"
        cart_bytes, cart_crc = pack_soma_cart(pos_deltas, cart_path)
        cart_pos, _, _ = load_soma_cart(cart_path, device)
        print(f"  Packed {cart_path}: {cart_bytes/1024:.2f} KB (CRC32=0x{cart_crc:08X})", flush=True)

        apply_compound(host, base_weights, cart_pos, None, 1.0, 0.0)
        ppl_pos = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        drift_pct = (ppl_pos - ppl_base) / ppl_base * 100.0
        hyb_res = eval_sdf_hybrid_suite(host, tok, organ_bin, "HybridOrgan")

        elapsed = time.time() - t0
        verdict = "KEEP" if (hyb_res["passed"] >= 10 and drift_pct <= 0.50) else "KILL"
        out = {
            "experiment": "SF-35",
            "title": "Self-Compiling 3D Math SDF/CSG Organ (MB-110 Repair of SF-17)",
            "verdict": verdict,
            "sf17_pure_neural_baseline": "5/12 (41.7%)",
            "cart_path": cart_path,
            "cart_bytes": cart_bytes,
            "cart_crc32": f"0x{cart_crc:08X}",
            "base_router": base_res,
            "hybrid_organ": hyb_res,
            "drift_pct": round(drift_pct, 3),
            "elapsed_s": round(elapsed, 1),
        }
        Path("/tmp/sf35_self_compiling_3d_sdf_rust_hybrid_results.json").write_text(json.dumps(out, indent=2))
        print("\n" + "=" * 84)
        print(
            f"VERDICT: {verdict} | SF-17 Pure Neural=5/12 -> SF-35 Rust-3D-Organ Hybrid={hyb_res['passed']}/12 "
            f"({hyb_res['acc']*100:.1f}%, +{(hyb_res['acc']-5/12)*100:.1f} pp vs SF-17!) | "
            f"Token Savings={hyb_res['tok_saving_pct']:.1f}% ({hyb_res['router_toks']} vs {hyb_res['py_toks']}) | "
            f"Drift={drift_pct:+.3f}% | {elapsed:.1f}s"
        )
        print("=" * 84, flush=True)


if __name__ == "__main__":
    main()
