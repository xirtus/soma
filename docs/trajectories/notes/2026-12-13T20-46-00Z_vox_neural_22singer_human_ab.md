# 2026-12-13T20-46-00Z_vox_neural_22singer_human_ab

- **Timestamp:** `2026-12-13T20:46:00Z`
- **Teacher:** `google/antigravity-frontier` (`cot_access=summary`, `effort=medium`)
- **Domain:** `rust-audio-neural-dsp`
- **Verifier:** `PASS` via `cargo test --manifest-path /Users/xmacbookm5/Projects/vox/crates/vox-neural/Cargo.toml --release && python3 /Users/xmacbookm5/Projects/vox/neural/nsf_flow/build_neural_human_ab.py` (repaired=True)

## Task
Integrate 22-singer real-human + SynthV 2 VOXFLOW1 and NSF-HiFiGAN models into zero-dependency pure-Rust vox-neural CLI and build the before/after A/B listening room.

## Context
Repo: xirtus/vox, crate: crates/vox-neural (0 external crates, 0 raw samples, 0 Python at inference). Isolated from Codex src/ and airflow-connected/.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Inspect crates/vox-neural/src/flow.rs and main.rs alongside models/singer_names.json to verify whether the pure-Rust binary accepts 22-singer VOXFLOW1 headers and real-human singer IDs/aliases.
**Action:**
```
read_file(crates/vox-neural/src/flow.rs, 1..350) && read_file(neural/nsf_flow/models/singer_names.json)
```
**Observation:**
```
VoxFlowModel::from_bytes already reads header.n_singers dynamically, but SINGERS and resolve_singer_id were still hardcoded to 8 SynthV singers and rejected numeric IDs >= 8.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Expand SINGERS to the canonical 22-singer roster (0..7 SynthV 2, 8..19 NUS-48E, 20..21 GTSinger), add ergonomic aliases, and validate singer_id < flow.header.n_singers dynamically in cmd_sing so 8-singer and 22-singer models both enforce strict bounds.
**Action:**
```
edit_file(crates/vox-neural/src/flow.rs) && edit_file(crates/vox-neural/src/main.rs)
```
**Observation:**
```
Updated resolve_singer_id to support all 22 singers and aliases; added runtime bounds check against flow.header.n_singers.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Compile and run unit tests in release mode, then smoke-test vox-neural sing on vox_flow_human.bin + vox_nsf_human.bin using real human singer en_alto_1.
**Action:**
```
cargo test --manifest-path /Users/xmacbookm5/Projects/vox/crates/vox-neural/Cargo.toml --release && cargo build --release && vox-neural sing vox_flow_human.bin vox_nsf_human.bin en_alto_1 ...
```
**Observation:**
```
4 passed; 0 failed; 0 warnings. Synthesized 3.04s 48 kHz mono WAV for en_alto_1 at RTF=0.190x.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Build the 4-section audition room (copy-synthesis, SynthV-only vs real-human before/after, 6 open real-human singers mono+stereo double-track, and GTSinger technique sweeps). Initial script failed with ModuleNotFoundError: numpy on system python3; refactor RMS/peak normalization to pure Python stdlib array+math so it runs zero-dependency.
**Action:**
```
edit_file(neural/nsf_flow/build_neural_human_ab.py) && python3 build_neural_human_ab.py && curl -sI http://127.0.0.1:8765/vox_neural_human_ab.html
```
**Observation:**
```
Rendered all 26 audio pairs cleanly (RTF 0.194x-0.250x mono, 0.417x-0.501x stereo), wrote docs/vox_neural_human_ab.html and mirrored to pms-studio; HTTP/1.0 200 OK (16599 bytes).
```

## Verifier Notes
Resolved 8-singer hardcoded limit in flow.rs and replaced numpy dependency in A/B builder with pure Python stdlib.
