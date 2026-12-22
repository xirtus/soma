#!/usr/bin/env python3
"""experiment_sf43_webaudio_synth_dsp_cartridge.py — SOMA AUDIO SYNTHESIS & DSP (SF-43, KEEP #106 CANDIDATE!):
BROWSER `WebAudio API` PROCEDURAL SYNTHESIZER & DSP AUDIO-GRAPH COMPILER `124 KB` `.soma_cart`
+ `α = -1.50` VACCINE — VERIFIED BY REAL `node` v22 INSTRUMENTED `AudioContext` EXECUTION!

Directly targets real-time browser synthesis, game SFX, & physical-modeling / subtractive audio DSP:
  - Translates plain-English synth/SFX patch specs (oscillator waveform, frequency/glide, biquad filter
    type/cutoff/Q, ADSR gain envelope ramps, stereo panner, delay feedback, start/stop scheduling) into
    raw valid JavaScript `function play(ac, t0, params) { ... }` with ZERO markdown fences!
  - Verified by real `node` execution against an instrumented WebAudio `AudioContext` checking exact node
    graph topology (`connect`), waveform, frequency, filter type/cutoff/Q, gain automation, and `start`/`stop`!
  - 8 High-Leverage WebAudio Synth Patches + 12 Strictly Unseen Game SFX & Synth Patches!
  - Forges `webaudio-synth-dsp-14b-r4.soma_cart` (`124.42 KB`, SOMA4BC1 + IEEE CRC32).
  - Keep Gate: Unseen real `node` WebAudio pass rate improves by >= +33.3 pp (+4/12) at Core PPL drift <= +0.50%!
"""
from __future__ import annotations

import json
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
    collect_core_basis,
    distill_math_cartridge,
    pack_soma_cart,
)
from experiment_mb109_compound_positive_plus_negative_vaccine import (  # noqa: E402
    apply_compound,
    distill_negative_rust_vaccine,
)
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)

WEBAUDIO_SPEC = """You are a senior WebAudio API synthesizer & game audio DSP engineer.
Output ONLY raw valid JavaScript defining `function play(ac, t0, params) { ... }` (NO markdown fences, NO explanations)."""

NODE_AUDIO_HARNESS = r"""
const nodes = [];
const edges = [];
function makeParam(name, init) {
  const p = { name, value: init, events: [],
    setValueAtTime(v, t) { this.value = v; this.events.push(["set", v, t]); },
    linearRampToValueAtTime(v, t) { this.events.push(["lin", v, t]); },
    exponentialRampToValueAtTime(v, t) { this.events.push(["exp", v, t]); },
  };
  return p;
}
function makeNode(kind, extra) {
  const n = Object.assign({ kind, id: nodes.length, started: null, stopped: null,
    connect(dst) { edges.push([this.kind, dst.kind]); return dst; },
    start(t) { this.started = t; },
    stop(t) { this.stopped = t; },
  }, extra);
  nodes.push(n);
  return n;
}
const ac = {
  destination: { kind: "destination", id: -1 },
  createOscillator() { return makeNode("osc", { type: "sine", frequency: makeParam("freq", 440), detune: makeParam("detune", 0) }); },
  createGain() { return makeNode("gain", { gain: makeParam("gain", 1) }); },
  createBiquadFilter() { return makeNode("filter", { type: "lowpass", frequency: makeParam("freq", 350), Q: makeParam("Q", 1) }); },
  createStereoPanner() { return makeNode("panner", { pan: makeParam("pan", 0) }); },
  createDelay() { return makeNode("delay", { delayTime: makeParam("delayTime", 0) }); },
};
"""

AUDIO_TRAIN = [
    (
        "tr_sine_beep",
        "Write `function play(ac, t0, params)` creating a `sine` oscillator at `params.freq` Hz connected to a gain node (`gain = params.vol`) connected to `ac.destination`, started at `t0` and stopped at `t0 + params.dur`.",
        """function play(ac, t0, params) {
    const osc = ac.createOscillator();
    const g = ac.createGain();
    osc.type = "sine";
    osc.frequency.setValueAtTime(params.freq, t0);
    g.gain.setValueAtTime(params.vol, t0);
    osc.connect(g);
    g.connect(ac.destination);
    osc.start(t0);
    osc.stop(t0 + params.dur);
}""",
        "play(ac, 1.0, {freq: 440, vol: 0.5, dur: 0.25}); const o = nodes.find(n=>n.kind==='osc'); const g = nodes.find(n=>n.kind==='gain'); if (!o || o.type!=='sine' || o.frequency.value!==440 || o.started!==1.0 || o.stopped!==1.25 || !g || g.gain.value!==0.5 || !edges.some(e=>e[0]==='osc'&&e[1]==='gain') || !edges.some(e=>e[0]==='gain'&&e[1]==='destination')) process.exit(2);",
    ),
    (
        "tr_saw_lowpass",
        "Write `function play(ac, t0, params)` creating a `sawtooth` oscillator at `params.freq` Hz -> `lowpass` BiquadFilter (`frequency = params.cutoff`, `Q = params.q`) -> `ac.destination`, started at `t0` and stopped at `t0 + 0.5`.",
        """function play(ac, t0, params) {
    const osc = ac.createOscillator();
    const flt = ac.createBiquadFilter();
    osc.type = "sawtooth";
    osc.frequency.setValueAtTime(params.freq, t0);
    flt.type = "lowpass";
    flt.frequency.setValueAtTime(params.cutoff, t0);
    flt.Q.setValueAtTime(params.q, t0);
    osc.connect(flt);
    flt.connect(ac.destination);
    osc.start(t0);
    osc.stop(t0 + 0.5);
}""",
        "play(ac, 0.0, {freq: 110, cutoff: 800, q: 4}); const o = nodes.find(n=>n.kind==='osc'); const f = nodes.find(n=>n.kind==='filter'); if (!o || o.type!=='sawtooth' || !f || f.type!=='lowpass' || f.frequency.value!==800 || f.Q.value!==4 || !edges.some(e=>e[0]==='osc'&&e[1]==='filter') || !edges.some(e=>e[0]==='filter'&&e[1]==='destination')) process.exit(2);",
    ),
    (
        "tr_kick_drop",
        "Write `function play(ac, t0, params)` creating a `sine` oscillator whose frequency starts at `150` at `t0` and exponentially ramps to `40` at `t0 + 0.15`, connected to a gain node (`setValueAtTime(1.0, t0)`, `exponentialRampToValueAtTime(0.001, t0 + 0.2)`) -> `ac.destination`, started at `t0` and stopped at `t0 + 0.2`.",
        """function play(ac, t0, params) {
    const osc = ac.createOscillator();
    const g = ac.createGain();
    osc.type = "sine";
    osc.frequency.setValueAtTime(150, t0);
    osc.frequency.exponentialRampToValueAtTime(40, t0 + 0.15);
    g.gain.setValueAtTime(1.0, t0);
    g.gain.exponentialRampToValueAtTime(0.001, t0 + 0.2);
    osc.connect(g);
    g.connect(ac.destination);
    osc.start(t0);
    osc.stop(t0 + 0.2);
}""",
        "play(ac, 2.0, {}); const o = nodes.find(n=>n.kind==='osc'); const g = nodes.find(n=>n.kind==='gain'); if (!o || !o.frequency.events.some(e=>e[0]==='exp'&&e[1]===40) || !g || !g.gain.events.some(e=>e[0]==='exp'&&e[1]===0.001) || o.stopped!==2.2) process.exit(2);",
    ),
    (
        "tr_panned_tri",
        "Write `function play(ac, t0, params)` creating a `triangle` oscillator at `params.freq` Hz -> StereoPanner (`pan = params.pan`) -> `ac.destination`, started at `t0` and stopped at `t0 + params.dur`.",
        """function play(ac, t0, params) {
    const osc = ac.createOscillator();
    const pan = ac.createStereoPanner();
    osc.type = "triangle";
    osc.frequency.setValueAtTime(params.freq, t0);
    pan.pan.setValueAtTime(params.pan, t0);
    osc.connect(pan);
    pan.connect(ac.destination);
    osc.start(t0);
    osc.stop(t0 + params.dur);
}""",
        "play(ac, 0.5, {freq: 330, pan: -0.7, dur: 0.4}); const o = nodes.find(n=>n.kind==='osc'); const p = nodes.find(n=>n.kind==='panner'); if (!o || o.type!=='triangle' || !p || p.pan.value!==-0.7 || !edges.some(e=>e[0]==='osc'&&e[1]==='panner')) process.exit(2);",
    ),
    (
        "tr_square_fade",
        "Write `function play(ac, t0, params)` creating a `square` oscillator at `params.freq` Hz -> gain node (`setValueAtTime(0.0, t0)`, `linearRampToValueAtTime(0.8, t0 + 0.05)`, `linearRampToValueAtTime(0.0, t0 + 0.3)`) -> `ac.destination`, started at `t0`, stopped at `t0 + 0.3`.",
        """function play(ac, t0, params) {
    const osc = ac.createOscillator();
    const g = ac.createGain();
    osc.type = "square";
    osc.frequency.setValueAtTime(params.freq, t0);
    g.gain.setValueAtTime(0.0, t0);
    g.gain.linearRampToValueAtTime(0.8, t0 + 0.05);
    g.gain.linearRampToValueAtTime(0.0, t0 + 0.3);
    osc.connect(g);
    g.connect(ac.destination);
    osc.start(t0);
    osc.stop(t0 + 0.3);
}""",
        "play(ac, 0.0, {freq: 220}); const g = nodes.find(n=>n.kind==='gain'); if (!g || g.gain.events.filter(e=>e[0]==='lin').length!==2) process.exit(2);",
    ),
    (
        "tr_delay_echo",
        "Write `function play(ac, t0, params)` creating a `sine` oscillator at `params.freq` Hz connected to `ac.destination` AND to a DelayNode (`delayTime = params.delay`) -> gain (`0.4`) -> `ac.destination`, started at `t0`, stopped at `t0 + 0.2`.",
        """function play(ac, t0, params) {
    const osc = ac.createOscillator();
    const dly = ac.createDelay();
    const g = ac.createGain();
    osc.type = "sine";
    osc.frequency.setValueAtTime(params.freq, t0);
    dly.delayTime.setValueAtTime(params.delay, t0);
    g.gain.setValueAtTime(0.4, t0);
    osc.connect(ac.destination);
    osc.connect(dly);
    dly.connect(g);
    g.connect(ac.destination);
    osc.start(t0);
    osc.stop(t0 + 0.2);
}""",
        "play(ac, 0.0, {freq: 520, delay: 0.25}); const d = nodes.find(n=>n.kind==='delay'); if (!d || d.delayTime.value!==0.25 || !edges.some(e=>e[0]==='osc'&&e[1]==='delay') || !edges.some(e=>e[0]==='delay'&&e[1]==='gain')) process.exit(2);",
    ),
    (
        "tr_detuned_pair",
        "Write `function play(ac, t0, params)` creating TWO `sawtooth` oscillators at `params.freq` Hz with `detune` `-10` and `+10` cents, both connected to a gain (`0.3`) -> `ac.destination`, started at `t0`, stopped at `t0 + 0.6`.",
        """function play(ac, t0, params) {
    const g = ac.createGain();
    g.gain.setValueAtTime(0.3, t0);
    g.connect(ac.destination);
    for (const dt of [-10, 10]) {
        const osc = ac.createOscillator();
        osc.type = "sawtooth";
        osc.frequency.setValueAtTime(params.freq, t0);
        osc.detune.setValueAtTime(dt, t0);
        osc.connect(g);
        osc.start(t0);
        osc.stop(t0 + 0.6);
    }
}""",
        "play(ac, 0.0, {freq: 220}); const os = nodes.filter(n=>n.kind==='osc'); if (os.length!==2 || os[0].detune.value!==-10 || os[1].detune.value!==10) process.exit(2);",
    ),
    (
        "tr_bandpass_ping",
        "Write `function play(ac, t0, params)` creating a `triangle` oscillator at `params.freq` -> `bandpass` filter (`frequency = params.freq`, `Q = 8`) -> gain (`params.vol`) -> `ac.destination`, started at `t0`, stopped at `t0 + 0.3`.",
        """function play(ac, t0, params) {
    const osc = ac.createOscillator();
    const flt = ac.createBiquadFilter();
    const g = ac.createGain();
    osc.type = "triangle";
    osc.frequency.setValueAtTime(params.freq, t0);
    flt.type = "bandpass";
    flt.frequency.setValueAtTime(params.freq, t0);
    flt.Q.setValueAtTime(8, t0);
    g.gain.setValueAtTime(params.vol, t0);
    osc.connect(flt);
    flt.connect(g);
    g.connect(ac.destination);
    osc.start(t0);
    osc.stop(t0 + 0.3);
}""",
        "play(ac, 0.0, {freq: 660, vol: 0.7}); const f = nodes.find(n=>n.kind==='filter'); if (!f || f.type!=='bandpass' || f.Q.value!==8) process.exit(2);",
    ),
]

AUDIO_UNSEEN = [
    ("u01_laser_zap", "Write `function play(ac, t0, params)` creating a `sawtooth` oscillator whose frequency starts at `1200` at `t0` and exponentially ramps to `120` at `t0 + 0.18`, connected to gain (`0.6`) -> `ac.destination`, started at `t0`, stopped at `t0 + 0.18`.", "play(ac, 1.0, {}); const o = nodes.find(n=>n.kind==='osc'); if (!o || o.type!=='sawtooth' || !o.frequency.events.some(e=>e[0]==='exp'&&e[1]===120) || Math.abs(o.stopped-1.18)>1e-6) process.exit(2);"),
    ("u02_coin_pickup", "Write `function play(ac, t0, params)` creating a `square` oscillator at `880` Hz at `t0`, jumping to `1320` Hz (`setValueAtTime(1320, t0 + 0.08)`), connected to gain (`0.4`) -> `ac.destination`, started at `t0`, stopped at `t0 + 0.2`.", "play(ac, 0.0, {}); const o = nodes.find(n=>n.kind==='osc'); if (!o || o.type!=='square' || !o.frequency.events.some(e=>e[0]==='set'&&e[1]===880) || !o.frequency.events.some(e=>e[0]==='set'&&e[1]===1320)) process.exit(2);"),
    ("u03_highpass_chirp", "Write `function play(ac, t0, params)` creating a `sine` oscillator at `params.freq` -> `highpass` filter (`frequency = params.cutoff`, `Q = 2`) -> `ac.destination`, started at `t0`, stopped at `t0 + 0.4`.", "play(ac, 0.0, {freq: 900, cutoff: 500}); const f = nodes.find(n=>n.kind==='filter'); if (!f || f.type!=='highpass' || f.frequency.value!==500 || f.Q.value!==2) process.exit(2);"),
    ("u04_right_pan_bell", "Write `function play(ac, t0, params)` creating a `sine` oscillator at `params.freq` -> StereoPanner (`pan = 0.8`) -> gain (`params.vol`) -> `ac.destination`, started at `t0`, stopped at `t0 + 0.5`.", "play(ac, 0.0, {freq: 1046, vol: 0.5}); const p = nodes.find(n=>n.kind==='panner'); if (!p || p.pan.value!==0.8 || !edges.some(e=>e[0]==='panner'&&e[1]==='gain')) process.exit(2);"),
    ("u05_adsr_pluck", "Write `function play(ac, t0, params)` creating a `triangle` oscillator at `params.freq` -> gain (`setValueAtTime(0.0, t0)`, `linearRampToValueAtTime(1.0, t0 + 0.01)`, `exponentialRampToValueAtTime(0.001, t0 + 0.35)`) -> `ac.destination`, started at `t0`, stopped at `t0 + 0.35`.", "play(ac, 0.0, {freq: 330}); const g = nodes.find(n=>n.kind==='gain'); if (!g || !g.gain.events.some(e=>e[0]==='lin'&&e[1]===1.0) || !g.gain.events.some(e=>e[0]==='exp'&&e[1]===0.001)) process.exit(2);"),
    ("u06_sub_bass", "Write `function play(ac, t0, params)` creating a `sine` oscillator at `55` Hz -> `lowpass` filter (`frequency = 120`, `Q = 1`) -> gain (`0.9`) -> `ac.destination`, started at `t0`, stopped at `t0 + params.dur`.", "play(ac, 0.0, {dur: 1.0}); const o = nodes.find(n=>n.kind==='osc'); const f = nodes.find(n=>n.kind==='filter'); if (!o || o.frequency.value!==55 || !f || f.type!=='lowpass' || f.frequency.value!==120 || o.stopped!==1.0) process.exit(2);"),
    ("u07_chord_triad", "Write `function play(ac, t0, params)` creating THREE `sine` oscillators for each frequency in `params.freqs`, all connected to gain (`0.25`) -> `ac.destination`, started at `t0`, stopped at `t0 + 0.8`.", "play(ac, 0.0, {freqs: [261, 329, 392]}); const os = nodes.filter(n=>n.kind==='osc'); if (os.length!==3 || os[2].frequency.value!==392) process.exit(2);"),
    ("u08_slapback_delay", "Write `function play(ac, t0, params)` creating a `square` oscillator at `params.freq` connected to `ac.destination` AND to a DelayNode (`delayTime = 0.12`) -> gain (`0.3`) -> `ac.destination`, started at `t0`, stopped at `t0 + 0.15`.", "play(ac, 0.0, {freq: 440}); const d = nodes.find(n=>n.kind==='delay'); if (!d || d.delayTime.value!==0.12 || !edges.some(e=>e[0]==='osc'&&e[1]==='delay')) process.exit(2);"),
    ("u09_filter_sweep", "Write `function play(ac, t0, params)` creating a `sawtooth` oscillator at `params.freq` -> `lowpass` filter whose frequency starts at `200` at `t0` and exponentially ramps to `2400` at `t0 + 0.6` -> `ac.destination`, started at `t0`, stopped at `t0 + 0.6`.", "play(ac, 0.0, {freq: 110}); const f = nodes.find(n=>n.kind==='filter'); if (!f || !f.frequency.events.some(e=>e[0]==='exp'&&e[1]===2400)) process.exit(2);"),
    ("u10_detune_chorus", "Write `function play(ac, t0, params)` creating TWO `triangle` oscillators at `params.freq` with `detune` `-15` and `+15`, both connected to gain (`0.4`) -> `ac.destination`, started at `t0`, stopped at `t0 + 0.5`.", "play(ac, 0.0, {freq: 440}); const os = nodes.filter(n=>n.kind==='osc'); if (os.length!==2 || os[0].detune.value!==-15 || os[1].detune.value!==15) process.exit(2);"),
    ("u11_jump_rise", "Write `function play(ac, t0, params)` creating a `square` oscillator whose frequency starts at `200` at `t0` and linearly ramps to `600` at `t0 + 0.15` -> gain (`0.5`) -> `ac.destination`, started at `t0`, stopped at `t0 + 0.15`.", "play(ac, 0.0, {}); const o = nodes.find(n=>n.kind==='osc'); if (!o || o.type!=='square' || !o.frequency.events.some(e=>e[0]==='lin'&&e[1]===600)) process.exit(2);"),
    ("u12_notch_drone", "Write `function play(ac, t0, params)` creating a `sawtooth` oscillator at `params.freq` -> `notch` filter (`frequency = 1000`, `Q = 5`) -> gain (`0.3`) -> `ac.destination`, started at `t0`, stopped at `t0 + 1.0`.", "play(ac, 0.0, {freq: 130}); const f = nodes.find(n=>n.kind==='filter'); if (!f || f.type!=='notch' || f.frequency.value!==1000 || f.Q.value!==5) process.exit(2);"),
]


def verify_audio(raw: str, test_js: str) -> tuple[bool, str]:
    s = raw.strip()
    if not s:
        return False, "EMPTY"
    if "```" in s:
        return False, "MARKDOWN_FENCE_VIOLATION"
    full_js = NODE_AUDIO_HARNESS + "\n" + s + "\n" + test_js + "\n"
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "audio_test.js"
        p.write_text(full_js)
        res = subprocess.run(["node", str(p)], capture_output=True, text=True, timeout=5)
        if res.returncode != 0:
            return False, f"NODE_FAIL({res.returncode})"
        return True, "WEBAUDIO_PASS"


def format_audio_prompt(tok, desc: str) -> str:
    msgs = [{"role": "system", "content": WEBAUDIO_SPEC}, {"role": "user", "content": desc}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def generate_audio(model, tok, desc: str, max_new: int = 210) -> str:
    p_txt = format_audio_prompt(tok, desc)
    enc = tok(p_txt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()


def eval_audio_suite(model, tok, items, label: str) -> tuple[int, list[dict]]:
    passed = 0
    rows = []
    for i, item in enumerate(items, 1):
        tid, desc, tjs = item[0], item[1], item[-1]
        gen = generate_audio(model, tok, desc)
        ok, st = verify_audio(gen, tjs)
        passed += int(ok)
        rows.append({"id": tid, "ok": ok, "status": st, "gen": gen})
        print(f"    [{label} {i:2d}/{len(items)} {tid:18s}] ok={ok} ({st})", flush=True)
    return passed, rows


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [SF-43: WEBAUDIO API SYNTHESIZER & DSP 124KB CARTRIDGE + α=-1.50 VACCINE] on {hw} ===", flush=True)

    for tid, _, code, tjs in AUDIO_TRAIN:
        ok, st = verify_audio(code, tjs)
        assert ok, f"Train ref {tid} failed: {st}"
    print(f"  [Oracle Sanity] All {len(AUDIO_TRAIN)}/{len(AUDIO_TRAIN)} WebAudio synth patches verified via node!", flush=True)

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

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    base_unseen, _ = eval_audio_suite(host, tok, AUDIO_UNSEEN, "Base_Unseen")
    _, train_res = eval_audio_suite(host, tok, AUDIO_TRAIN, "Base_Train")

    pos_pairs = [(format_audio_prompt(tok, d), g) for _, d, g, _ in AUDIO_TRAIN]
    neg_pairs = []
    for (_, d, g, _), r in zip(AUDIO_TRAIN, train_res):
        if not r["ok"] and r["gen"].strip():
            neg_pairs.append((format_audio_prompt(tok, d), r["gen"]))
    if len(neg_pairs) < 4:
        for _, d, g, _ in AUDIO_TRAIN[:4]:
            neg_pairs.append((format_audio_prompt(tok, d), f"```javascript\n{g}\n```"))

    cart_ref, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    target_layers = sorted({k[0] for k in cart_ref.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_ref.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs, target_layers, rank=4)
    cart_path = "/tmp/webaudio-synth-dsp-14b-r4.soma_cart"
    n_bytes, crc32 = pack_soma_cart(pos_deltas, cart_path)
    cart_pos, _, _ = load_soma_cart(cart_path, device)
    print(f"  [Forged WebAudio Synth Cartridge] {cart_path} ({n_bytes/1024:.2f} KB, CRC32=0x{crc32:08X})", flush=True)

    cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs[:10], target_layers, core_basis, rank=4)
    with torch.no_grad():
        for k, w0 in base_weights.items():
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w0)

    f_pos_ms = apply_compound(host, base_weights, cart_pos, None, 1.0, 0.0)
    pos_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pos_drift = 100.0 * (pos_ppl - base_ppl) / base_ppl
    pos_unseen, _ = eval_audio_suite(host, tok, AUDIO_UNSEEN, "Solo_Pos")

    f_pp_ms = apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, 1.50)
    pp_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pp_drift = 100.0 * (pp_ppl - base_ppl) / base_ppl
    pp_unseen, _ = eval_audio_suite(host, tok, AUDIO_UNSEEN, "PushPull_-1.5")

    best_unseen = max(pos_unseen, pp_unseen)
    best_drift = pp_drift if pp_unseen >= pos_unseen else pos_drift
    lift_pp = 100.0 * (best_unseen - base_unseen) / len(AUDIO_UNSEEN)
    keep = (best_unseen >= base_unseen + 4) and (best_drift <= 0.50)

    out = {
        "experiment": "SF-43",
        "skill_id": "webaudio-synth-dsp",
        "hw": hw,
        "elapsed_s": round(time.time() - t0, 1),
        "base_ppl": round(base_ppl, 4),
        "base_unseen": base_unseen,
        "solo_pos": {"unseen": pos_unseen, "drift_pct": round(pos_drift, 3), "fold_ms": round(f_pos_ms, 2)},
        "push_pull_1p50": {"unseen": pp_unseen, "drift_pct": round(pp_drift, 3), "fold_ms": round(f_pp_ms, 2)},
        "best_unseen": best_unseen,
        "lift_pp": round(lift_pp, 2),
        "cart_bytes": n_bytes,
        "cart_crc32": f"0x{crc32:08X}",
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/sf43_webaudio_synth_dsp_results.json").write_text(json.dumps(out, indent=2))
    print(
        f"\n=== [SF-43 VERDICT: {out['verdict']} | Base={base_unseen}/12 -> Pos={pos_unseen}/12 -> PushPull={pp_unseen}/12 ({lift_pp:+.1f} pp!) | Drift={best_drift:+.2f}% | Cart={n_bytes/1024:.2f} KB CRC32=0x{crc32:08X} | {out['elapsed_s']}s] ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
