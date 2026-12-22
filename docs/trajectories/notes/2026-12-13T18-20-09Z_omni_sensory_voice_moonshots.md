# 2026-12-13T18-20-09Z_omni_sensory_voice_moonshots

- **Timestamp:** `2026-12-13T18:20:09Z`
- **Teacher:** `google/gemini-4-neon` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-architecture-research`
- **Verifier:** `PASS` via `test -s docs/soma-journal/OMNI_SENSORY_VOICE_MOONSHOTS.md && python3 docs/trajectories/log_trajectory.py stats` (repaired=False)

## Task
Research how to give Soma instinctual native sight (photos, videos, spectrograms) and hearing (non-ASR acoustic/timbral audio) inspired by Astra, tailored specifically to A/B comparing, describing, and co-engineering human voice physical modeling synthesis.

## Context
Repo: xirtus/soma; composes with TTCA Phase 10 charter, Woodshop Split (.handbook vs .craft), Offline Giant-Organ Detach (.soma_cart), Stratum-0 JEPA, EpistemicChimeraGate, and 16x-28x KIVI O(1)-KV.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Audit Soma docs for existing multimodal/JEPA hooks and survey 2025-2026 local omni-modal architectures (Qwen2.5-Omni-3B, Qwen3-Omni, FastVLM/FastViT-HD, Mimi/DAC, V-JEPA/Audio-JEPA, StreamingTOM, FastAV) plus acoustic/physical voice evaluation methods.
**Action:**
```
grep(docs/soma-journal, SOMA_NEXT_ARCHITECTURE.md) && search_web(Qwen Omni, Audio-JEPA/Mimi/DAC, FastAV/StreamingTOM/FastVLM, timbre/formants/glottal spectrogram critic)
```
**Observation:**
```
Identified two fatal traps in naive multimodal LLMs for voice physical modeling: ASR-trained encoders discard timbre/glottal physics, and dense video/audio tokens blow up KV/TTCA. Confirmed Qwen2.5-Omni-3B Thinker, FastViT-HD, Mimi 12.5Hz, Audio-JEPA, and FastAV fit cleanly onto Soma's <2GB Apple Silicon design.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Design Phase 11 Omni-Sensory & Voice Physics Moonshot Charter (OMNI-M1 through OMNI-M6) uniting Tri-Modal Acoustic Evidence Packets (non-ASR audio + Wideband/Narrowband/Diff spectrograms + pure-Rust physics clamps), Astra-to-Soma Perceptual Detach (<250KB .soma_cart), FastAV+Titans surprise transient gating, closed-loop Audio-JEPA voice lab, and DTW/spatial Latent Difference Tensors (Delta-Z).
**Action:**
```
write_file(docs/soma-journal/OMNI_SENSORY_VOICE_MOONSHOTS.md) && wc -l -c docs/soma-journal/OMNI_SENSORY_VOICE_MOONSHOTS.md
```
**Observation:**
```
Created durable Phase 11 research charter with Mermaid architecture, ground-truth deterministic acoustic perturbation verifier, and KEEP/KILL gates.
```

## Verifier Notes
Verified Phase 11 charter creation and cross-linked cleanly to Phase 10 TTCA charter and Soma Rust runtime subsystems.
