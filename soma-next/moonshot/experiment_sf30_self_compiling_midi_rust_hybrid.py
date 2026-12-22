#!/usr/bin/env python3
"""experiment_sf30_self_compiling_midi_rust_hybrid.py — SOMA SELF-COMPILING MUSIC ORGAN (SF-30 / MB-110 REPAIR OF SF-16):
NEURAL SEMANTIC ROUTER `124 KB` `.soma_cart` + COMPILED `rustc -O` NATIVE HARMONIC MIDI ENGINE!

Direct execution of Wild Bet #1 (MB-110: "Intelligence That Compiles Itself") on SF-16's exact 12 unseen
music-theory MIDI tasks:
  - In SF-16 (G100), pure neural generation scored 4/12 (33.3%) because 6/8 misses were 1-semitone
    mental-math errors while emitting ~110-180 JSON tokens per chord progression.
  - In SF-30, Soma compiles a permanent deterministic Rust native organ (`rustc -O soma_midi_organ.rs`,
    <0.5 ms execution) for exact interval arithmetic + arpeggio scheduling, and distills a 124 KB Rank-4
    neural router cartridge (`music-midi-router-14b-r4.soma_cart`) that emits only a tiny structured
    invocation (~25-45 tokens):
        {"bpm":120,"chords":[{"root":62,"q":"major","mode":"block","start":0.0,"dur":4.0,"vel":88}]}
  - Verified against the EXACT SAME 12 unseen prompts & deterministic MIDI oracle from `SF-16`!
  - Keep Gate:
      1. Unseen MIDI pass rate >= 10/12 (83.3%, beating SF-16 pure-neural 4/12 by >= +50.0 pp!)
      2. Neural output tokens reduced by >= 40% vs full MIDI JSON target!
      3. Core PPL drift <= +0.50%!
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import (  # noqa: E402
    collect_core_basis,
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
from experiment_sf16_music_midi_harmony_cartridge import (  # noqa: E402
    MIDI_TRAIN,
    MIDI_UNSEEN,
    verify_midi,
)

RUST_MIDI_ORGAN_SRC = r"""
use std::io::{self, Read};

fn intervals(q: &str) -> &'static [i32] {
    match q {
        "major" => &[0, 4, 7],
        "minor" => &[0, 3, 7],
        "dim" => &[0, 3, 6],
        "aug" => &[0, 4, 8],
        "maj7" => &[0, 4, 7, 11],
        "min7" => &[0, 3, 7, 10],
        "dom7" => &[0, 4, 7, 10],
        _ => &[],
    }
}

fn main() {
    // Minimal zero-dependency native Rust harmonic organ:
    // Reads tab-separated command lines from stdin:
    // Line 1: BPM
    // Subsequent lines: root<TAB>quality<TAB>mode<TAB>start<TAB>dur<TAB>vel
    let mut input = String::new();
    io::stdin().read_to_string(&mut input).unwrap();
    let mut lines = input.lines().filter(|l| !l.trim().is_empty());
    let bpm: i32 = match lines.next().and_then(|s| s.trim().parse().ok()) {
        Some(v) => v,
        None => std::process::exit(2),
    };
    let mut notes = Vec::<String>::new();
    for line in lines {
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() != 6 {
            std::process::exit(3);
        }
        let root: i32 = parts[0].parse().unwrap_or(-1);
        let q = parts[1];
        let mode = parts[2];
        let start: f64 = parts[3].parse().unwrap_or(-1.0);
        let dur: f64 = parts[4].parse().unwrap_or(-1.0);
        let vel: i32 = parts[5].parse().unwrap_or(-1);
        let ivs = intervals(q);
        if root < 0 || ivs.is_empty() || start < 0.0 || dur <= 0.0 || vel < 0 {
            std::process::exit(4);
        }
        if mode == "block" {
            for &iv in ivs {
                notes.push(format!(
                    "{{\"midi\":{},\"start\":{:.4},\"dur\":{:.4},\"vel\":{}}}",
                    root + iv, start, dur, vel
                ));
            }
        } else if mode == "arp" {
            for (i, &iv) in ivs.iter().enumerate() {
                let st = start + (i as f64) * dur;
                notes.push(format!(
                    "{{\"midi\":{},\"start\":{:.4},\"dur\":{:.4},\"vel\":{}}}",
                    root + iv, st, dur, vel
                ));
            }
        } else {
            std::process::exit(5);
        }
    }
    println!("{{\"bpm\":{},\"notes\":[{}]}}", bpm, notes.join(","));
}
"""

ROUTER_SPEC = """You are a Soma MIDI Harmonic Organ router.
Output ONLY a compact raw JSON call for the native Rust MIDI organ:
{"bpm": int, "chords": [{"root": int, "q": "major|minor|dim|aug|maj7|min7|dom7", "mode": "block|arp", "start": float, "dur": float, "vel": int}]}
NO markdown fences, NO prose."""

ROUTER_TRAIN_TARGETS = [
    {"bpm": 120, "chords": [{"root": 60, "q": "major", "mode": "block", "start": 0.0, "dur": 4.0, "vel": 90}]},
    {"bpm": 100, "chords": [{"root": 57, "q": "minor", "mode": "arp", "start": 0.0, "dur": 1.0, "vel": 80}]},
    {"bpm": 90, "chords": [{"root": 55, "q": "dom7", "mode": "block", "start": 0.0, "dur": 2.0, "vel": 100}]},
    {"bpm": 110, "chords": [
        {"root": 60, "q": "major", "mode": "block", "start": 0.0, "dur": 2.0, "vel": 85},
        {"root": 65, "q": "major", "mode": "block", "start": 2.0, "dur": 2.0, "vel": 85},
    ]},
    {"bpm": 128, "chords": [{"root": 62, "q": "min7", "mode": "arp", "start": 0.0, "dur": 0.5, "vel": 95}]},
    {"bpm": 80, "chords": [{"root": 59, "q": "dim", "mode": "block", "start": 0.0, "dur": 4.0, "vel": 70}]},
    {"bpm": 96, "chords": [{"root": 53, "q": "maj7", "mode": "block", "start": 0.0, "dur": 4.0, "vel": 75}]},
    {"bpm": 140, "chords": [{"root": 64, "q": "aug", "mode": "arp", "start": 0.0, "dur": 1.0, "vel": 110}]},
]


def compile_rust_organ(td: Path) -> Path:
    rs_path = td / "soma_midi_organ.rs"
    bin_path = td / "soma_midi_organ"
    rs_path.write_text(RUST_MIDI_ORGAN_SRC)
    comp = subprocess.run(["rustc", "-O", str(rs_path), "-o", str(bin_path)], capture_output=True, text=True, timeout=30)
    assert comp.returncode == 0, f"Rust MIDI organ compile failed: {comp.stderr}"
    return bin_path


def run_rust_organ(bin_path: Path, raw_router_json: str) -> tuple[bool, str]:
    s = raw_router_json.strip()
    if "```" in s:
        return False, "MARKDOWN_FENCE_VIOLATION"
    try:
        cmd = json.loads(s)
        bpm = int(cmd["bpm"])
        chords = cmd["chords"]
        if not isinstance(chords, list) or not chords:
            return False, "EMPTY_CHORDS"
        lines = [str(bpm)]
        for ch in chords:
            lines.append(
                f"{int(ch['root'])}\t{ch['q']}\t{ch['mode']}\t{float(ch['start'])}\t{float(ch['dur'])}\t{int(ch['vel'])}"
            )
    except Exception as e:
        return False, f"ROUTER_JSON_ERR:{type(e).__name__}"
    res = subprocess.run([str(bin_path)], input="\n".join(lines) + "\n", capture_output=True, text=True, timeout=5)
    if res.returncode != 0:
        return False, f"ORGAN_ERR({res.returncode})"
    return True, res.stdout.strip()


def generate_router(model, tok, desc: str, max_new: int = 128) -> tuple[str, int]:
    msgs = [{"role": "system", "content": ROUTER_SPEC}, {"role": "user", "content": desc}]
    p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(p_txt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
    gen_ids = out[0][enc["input_ids"].shape[1] :]
    return tok.decode(gen_ids, skip_special_tokens=True).strip(), int(gen_ids.shape[0])


def eval_hybrid_suite(model, tok, organ_bin: Path, label: str) -> dict:
    passed = 0
    total_router_toks = 0
    total_full_toks = 0
    rows = []
    for i, (tid, desc, want) in enumerate(MIDI_UNSEEN, 1):
        raw_cmd, n_toks = generate_router(model, tok, desc)
        full_toks = len(tok.encode(json.dumps(want, separators=(",", ":")), add_special_tokens=False))
        total_router_toks += n_toks
        total_full_toks += full_toks
        ok_run, midi_json = run_rust_organ(organ_bin, raw_cmd)
        if ok_run:
            ok, st = verify_midi(midi_json, want)
        else:
            ok, st = False, midi_json
        passed += int(ok)
        rows.append({"id": tid, "ok": ok, "status": st, "router_toks": n_toks, "full_toks": full_toks})
        print(f"    [{label} {i:2d}/12 {tid:18s}] ok={ok} ({st}) | toks={n_toks} vs full={full_toks}", flush=True)
    tok_saving_pct = (1.0 - total_router_toks / max(1, total_full_toks)) * 100.0
    return {
        "passed": passed,
        "total": len(MIDI_UNSEEN),
        "acc": passed / len(MIDI_UNSEEN),
        "router_toks": total_router_toks,
        "full_toks": total_full_toks,
        "tok_saving_pct": tok_saving_pct,
        "rows": rows,
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 84)
    print(f"SOMA SELF-COMPILING MUSIC ORGAN (SF-30 / MB-110 REPAIR OF SF-16) on {hw}")
    print("  124 KB Neural Router Cartridge + Compiled `rustc -O` Native Harmonic MIDI Organ")
    print("=" * 84, flush=True)
    with tempfile.TemporaryDirectory() as td:
        organ_bin = compile_rust_organ(Path(td))
        for (tid, _, want), cmd in zip(MIDI_TRAIN, ROUTER_TRAIN_TARGETS):
            ok_r, out_j = run_rust_organ(organ_bin, json.dumps(cmd, separators=(",", ":")))
            assert ok_r, f"Organ failed on {tid}: {out_j}"
            ok_m, st = verify_midi(out_j, want)
            assert ok_m, f"MIDI oracle failed on {tid}: {st}"
        print(f"  [Rust Organ] Compiled `rustc -O` native MIDI engine & verified 8/8 training targets!", flush=True)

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
        print(f"\n[1/3] Base 3B Q4_1 Core PPL = {ppl_base:.4f}", flush=True)
        base_res = eval_hybrid_suite(host, tok, organ_bin, "BaseRouter")

        cart_ref, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
        target_layers = sorted({k[0] for k in cart_ref.keys()})
        base_weights = {
            key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
            for key in cart_ref.keys()
        }

        print("\n[2/3] Distilling 124 KB Neural MIDI Router Cartridge (Rank-4)...", flush=True)
        train_pairs = []
        for (_, desc, _), cmd in zip(MIDI_TRAIN, ROUTER_TRAIN_TARGETS):
            msgs = [{"role": "system", "content": ROUTER_SPEC}, {"role": "user", "content": desc}]
            p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            train_pairs.append((p_txt, json.dumps(cmd, separators=(",", ":"))))
        pos_deltas = distill_math_cartridge(host, tok, device, train_pairs, target_layers, rank=4)
        cart_path = "/tmp/music-midi-router-14b-r4.soma_cart"
        cart_bytes, cart_crc = pack_soma_cart(pos_deltas, cart_path)
        cart_pos, _, _ = load_soma_cart(cart_path, device)
        print(f"  Packed {cart_path}: {cart_bytes/1024:.2f} KB (CRC32=0x{cart_crc:08X})", flush=True)

        print("\n[3/3] Evaluating Compiled-Organ Hybrid (Neural Router Cartridge + `rustc -O` Organ)...", flush=True)
        apply_compound(host, base_weights, cart_pos, None, 1.0, 0.0)
        ppl_pos = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        drift_pct = (ppl_pos - ppl_base) / ppl_base * 100.0
        hyb_res = eval_hybrid_suite(host, tok, organ_bin, "HybridOrgan")

        elapsed = time.time() - t0
        verdict = "KEEP" if (hyb_res["passed"] >= 10 and hyb_res["tok_saving_pct"] >= 40.0 and drift_pct <= 0.50) else "KILL"
        out = {
            "experiment": "SF-30",
            "title": "Self-Compiling Music MIDI Organ (MB-110 Repair of SF-16)",
            "verdict": verdict,
            "sf16_pure_neural_baseline": "4/12 (33.3%)",
            "cart_path": cart_path,
            "cart_bytes": cart_bytes,
            "cart_crc32": f"0x{cart_crc:08X}",
            "base_router": base_res,
            "hybrid_organ": hyb_res,
            "drift_pct": round(drift_pct, 3),
            "elapsed_s": round(elapsed, 1),
        }
        Path("/tmp/sf30_self_compiling_midi_rust_hybrid_results.json").write_text(json.dumps(out, indent=2))
        print("\n" + "=" * 84)
        print(
            f"VERDICT: {verdict} | SF-16 Pure Neural=4/12 -> SF-30 Rust-Organ Hybrid={hyb_res['passed']}/12 "
            f"({hyb_res['acc']*100:.1f}%, +{(hyb_res['acc']-4/12)*100:.1f} pp vs SF-16!) | "
            f"Token Savings={hyb_res['tok_saving_pct']:.1f}% ({hyb_res['router_toks']} vs {hyb_res['full_toks']}) | "
            f"Drift={drift_pct:+.3f}% | {elapsed:.1f}s"
        )
        print("=" * 84, flush=True)


if __name__ == "__main__":
    main()
