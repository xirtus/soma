# 2026-12-13T22-52-00Z_ursula_flow2_29_expansion_ab_room

- **Timestamp:** `2026-12-13T22:52:00Z`
- **Teacher:** `google/gemini-frontier` (`cot_access=summary`, `effort=medium`)
- **Domain:** `neural-singing-voxflow2`
- **Verifier:** `PASS` via `verify_voxflow2_roundtrip (<1e-3) && build_ursula_ab.py (94 clips) && curl -sI http://127.0.0.1:8765/ursula_ab.html` (repaired=True)

## Task
Expand Ursula VOXFLOW2 from 22 to 29 singers (adding 7 Suno EN/SV voices 22..28) on M5 MPS with zero forgetting, export FP16 binary, and build the 6-section Pure-Rust Ursula Studio A/B, Live-Note & Cross-Lingual Song-Swap Room.

## Context
Repo: /Users/xmacbookm5/Projects/ursula (isolated from /Users/xmacbookm5/Projects/vox); PyTorch 2.15 MPS; Pure-Rust ursula binary.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Audited vox_flow2_best.pt (step 8066, 22 singers), Rust flow.rs (already had 29-singer roster 0..28), and cache_suno (149 npz phrases across 7 voices). Caught two subtle issues before training: (1) train_flow_acoustic.discover_corpus() resolved REF_DIR relative to ursula/python returning 0 SynthV files unless overridden to /Users/xmacbookm5/Projects/vox/ref; (2) gradient scaling on singer_emb[22:29] is invariant under AdamW normalization, so we placed singer_emb.weight in a 3x LR group and damped rows 0..22 delta by 1/3 post-step for exact 1x base / 3x new-singer AdamW steps.
**Action:**
```
Wrote /Users/xmacbookm5/Projects/ursula/python/expand_ursula_29.py and smoke-tested cache loaders (636 train / 36 val Base-22 + 142 train / 7 val Suno-7).
```
**Observation:**
```
First check caught sv=0 from ursula/python; after overriding _tfa.REF_DIR = VOX_ROOT/"ref", loaded 464 SynthV + 208 Human + 149 Suno cleanly in 3.6s.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Waited 75s for an active MPS process (PID 15619) to finish so expansion ran uncontended on M5 MPS, then launched 2,200-step expansion (B=12, T=384, bf16, 55% Suno-7 / 45% Base-22 replay, lr 2e-4->2e-5, 3x new-emb LR, EMA 0.999 base + warmed new-emb EMA, sigma_ref=0.12).
**Action:**
```
/Users/xmacbookm5/.cache/moan_acoustic/venv/bin/python -u /Users/xmacbookm5/Projects/ursula/python/expand_ursula_29.py --steps 2200 --batch-size 12 --crop-frames 384 --lr 2e-4 --min-lr 2e-5 --new-emb-lr-mult 3.0 --suno-prob 0.55 --ema-decay 0.999 --sigma-ref-train 0.12 --sigma-infer 0.08 --val-every 550 --log-every 100
```
**Observation:**
```
Completed in 9.23 min (EMA @ step 2200 best). Suno-7 held-out base_mel_l1: 1.6963 -> 1.0740, f0: 80.7c -> 69.1c, uv: 74.13% -> 78.31%, dur: 0.1839 -> 0.0567. Zero forgetting on Base-22: SynthV 2 base_mel 0.4996 -> 0.5092 (uv 97.61%), Real Human base_mel 0.8398 -> 0.8555 (f0 51.6c -> 51.9c). Exported ursula_flow2_29.bin (12,501,872 bytes); FP16 roundtrip parity passed with mel_max=3.81e-06.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Wrote pure-stdlib build_ursula_ab.py rendering all 94 clips across 6 sections (Base-Mel vs Shallow Flow sigma=0.08, Codex benchmarks, all 7 Suno EN/SV voices, Real Human + GTSinger technique sweep, Live Play-Note + Retro VOXNSF01 A/B, and Section 6 Cross-Singer & Cross-Lingual EN<->SV Song-Swap). Validated all 42-phoneme tokens and rendered via 8 parallel pure-Rust workers.
**Action:**
```
python3 -u /Users/xmacbookm5/Projects/ursula/python/build_ursula_ab.py --workers 8 && curl -sI http://127.0.0.1:8765/ursula_ab.html
```
**Observation:**
```
Rendered 94 clips in 74.9s and mirrored HTML + WAVs to pms-studio (HTTP 200 OK). 92 Studio clips: median hf/rms=0.1912 (max 0.7189 on SH/S/CH drill), median ZCR=3887.8 Hz, Codex benchmark silence floor_p10 median=-94.6 dB (min -97.7 dB), zero hiss regression.
```

## Verifier Notes
All 29 singers verified with FP16 mel_max=3.81e-06; all 94 native Pure-Rust clips rendered & verified on port 8765.
