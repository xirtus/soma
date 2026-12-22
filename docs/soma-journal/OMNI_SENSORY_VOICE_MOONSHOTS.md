# Project Soma — Phase 11 Research & Wild-Bet Charter:
## Instinctual Seeing & Hearing (`OMNI-M1` – `OMNI-M6`): Local Omni-Sensory Organs & Closed-Loop Human Voice Physical Modeling

**Date:** December 13, 2026  
**Companion Charter:** [`TTCA_LATENT_LOOP_MOONSHOTS.md`](./TTCA_LATENT_LOOP_MOONSHOTS.md)  
**Goal:** Give Project Soma instinctual, low-latency **sight (photos, videos, spectrograms)** and **hearing (non-ASR acoustic/timbral audio)** on local Apple Silicon (`<2.5 GB` RAM) so it can effortlessly **describe, compare A/B, and autonomously co-engineer projects like Human Voice Physical Modeling Synthesis**—borrowing frontier omni teachers (**Astra**, **Qwen3-Omni**) offline and folding their perceptual instincts into compact Soma spines & `.soma_cart` cartridges.

---

## 1. Why Standard "Audio + Vision" LLMs Fail at Physical Modeling Voice Synthesis

Slapping a standard speech encoder (Whisper) + dense Vision Transformer onto an LLM breaks down in two fatal ways for real acoustic and visual engineering:

1. **The ASR Invariance Trap (Deaf to Physics):** Speech-to-text encoders like Whisper are explicitly trained to be *invariant* to speaker acoustics—discarding glottal open/closed quotient, spectral tilt ($H_1 - H_2$), aspiration turbulence, jitter/shimmer, formant bandwidths, nasal antiformants, and metallic waveguide comb-filtering. To an ASR-trained encoder, a harsh buzz-synth and a warm human voice saying the same vowel look nearly identical.
2. **The Video/Audio Token Explosion (`E[TTCA]` Collapse):** Naive VLMs emit `500–2,000` visual tokens per frame and hundreds of audio tokens per second. Comparing two videos or two vocal renders explodes KV RAM and latency—recreating the exact horizontal-token trap analyzed in `TTCA_LATENT_LOOP_MOONSHOTS.md`.
3. **Weak Native A/B Comparison:** Standard sequential prompting (`[Clip A][Clip B] compare these`) forces cross-attention to hunt for subtle temporal or spectral differences across thousands of noisy tokens, causing models to hallucinate generic descriptions instead of pinpointing exact perceptual deltas.

---

## 2. The Soma Sensory Philosophy: Compact Organs + Grounded Physics + Offline Giant Detach

Instead of trying to run a 30B–100B+ omni monolith permanently on a laptop, Soma applies its proven **Living Organism** laws to perception:

| Sensory Challenge | Monolithic Lab Approach | Project Soma Approach |
| :--- | :--- | :--- |
| **Acoustic Fidelity** | ASR-biased speech encoder (loses timbre/glottal detail) | **Dual-Ear Fusion:** Acoustic codec (`Mimi` 12.5 Hz / `DAC` / `Audio-JEPA`) + **Pure-Rust Ground-Truth Physics Telemetry** (`.handbook` clamps: $F_0$, $F_1$–$F_5$, $H_1 - H_2$, HNR, CPP, jitter/shimmer) + **Visual Diff-Spectrograms** |
| **Vision & Video Speed** | Dense ViT patches on every frame (`O(N)` KV blowup) | **`FastViT-HD` + `FastAV` / `StreamingTOM` Surprise Pruning** + Soma’s **`16×–28×` KIVI O(1)-KV** (`o1_hybrid_kv.rs`) + Selective **"Think Twice" Looping** (`TTCA-M2`) *only* on perceptual transients |
| **Expert Perceptual Taste** | Keep massive frontier omni API always in the loop | **Astra / `Qwen3-Omni` Offline Giant-Organ Detach:** Distill verified A/B perceptual critiques into a **`<250 KB` `.soma_cart`** via Null-Space `Q4_1` STE sleep, then unplug the giant |
| **Instinctual Comparing** | Stuff A and B sequentially into text/KV context | **Contrastive Difference Tensor ($\Delta Z$):** DTW-aligned audio/video or spatially-aligned image residual fed directly into middle reasoning layers |

---

## 3. Architecture: Soma's Tri-Modal "Voice Physicist's Ear & Eye"

```mermaid
flowchart TD
    subgraph Inputs ["Multimodal Inputs (Audio / Photo / Video)"]
        A["Clip A / Photo A\n(e.g., Physical Voice Synth Render)"]
        B["Clip B / Photo B\n(e.g., Real Human Reference)"]
    end

    subgraph RustSensory ["Tier 0: Sub-20ms Pure-Rust Sensory Front-End"]
        DSP["Acoustic Physics Probe\n(F0, F1-F5, H1-H2, HNR, CPP, Jitter/Shimmer)"]
        Spec["Multi-Res Spectrogram + Signed Diff\n(Wideband Formants + Narrowband Harmonics + ΔS)"]
        DTW["DTW / Spatial Aligner\n(Computes Latent Residual ΔZ = Align(Z_B) - Z_A)"]
    end

    subgraph Encoders ["Compact Local Sensory Organs"]
        Ear["Non-ASR Ear\n(Mimi 12.5Hz / Audio-JEPA / Qwen-Omni Audio)"]
        Eye["Fast Eye\n(FastViT-HD / V-JEPA + FastAV Surprise Pruning)"]
    end

    subgraph Spine ["Soma Living Spine (<2 GB Q4_1 + 16x-28x KIVI O(1)-KV)"]
        HB[".handbook Eidetic Clamp\n(Exact Hz / dB / Timestamp Anchors)"]
        Gate{"Layer-4 Epistemic Gate\n(863 ns/tok)"}
        Loop["Think-Twice Middle Core\n(Triggered on Transients / Perceptual Anomalies)"]
        Cart["Hot-Mounted Sensory Cartridge\n(<250 KB voice-critic.soma_cart)"]
    end

    A --> DSP & Spec & Ear & Eye
    B --> DSP & Spec & Ear & Eye
    Ear & Eye --> DTW
    DSP --> HB
    Spec --> Eye
    DTW --> Gate
    HB --> Spine
    Cart --> Spine
    Gate -->|"Steady-state / Easy"| Out["Instinctual Critique + Exact DSP Parameter Patch"]
    Gate -->|"Glottal / Formant / Visual Anomaly"| Loop --> Out
```

---

## 4. Phase 11 Omni-Sensory Moonshot & Wild-Bet Queue (`OMNI-M1` – `OMNI-M6`)

Every bet obeys Soma's Karpathy Autoresearch Charter: **frozen deterministic verifier**, **strict `KEEP | KILL` gate**, **0.00 CU M5 MLX local smoke test first**, and **zero permanent monolith bloat**.

### `OMNI-M1` (Foundation — Sensory Spine Shootout): `Qwen2.5-Omni-3B` (`Q4_1` Thinker-Only) vs Modular `FastViT-HD` + `Mimi` Procrustes Bridge
- **Hypothesis:** Stripping the Talker from `Qwen2.5-Omni-3B` and compressing the Thinker with Soma's Asymmetric `Q4_1` + Causal-`ΔPPL` `16×` KIVI O(1)-KV produces a `<2.0 GB` native synchronized audio-video-photo brain (`TMRoPE`) on Apple M5; benchmarking it against a modular **Procrustes Cross-Modal Bridge** (`FastViT-HD` + `Mimi/Audio-JEPA` → Soma’s existing `1.55 GB` `3B` spine via `M12_r004`) determines the optimal Ring-0 sensory host.
- **Frozen Verifier (`omni_gate.py`):**
  - **Acoustic A/B Perturbation Suite (100% ground-truth deterministic):** Synthesize pairs where exactly one physical vocal parameter changes (`+15% F2`, `-6 dB spectral tilt`, `+8% aspiration noise`, `glottal open quotient +0.15`, `nasal pole-zero coupling`, `comb-filter metallic ring`) and score whether the model correctly identifies *which* clip has the artifact and *which* acoustic cue shifted.
  - **Visual & Video A/B Suite:** Side-by-side photo/spectrogram diff localization + temporal event alignment.
- **`KEEP` Gate:** `>= 80%` blind A/B perturbation accuracy on vocal acoustics + `>= 85%` on visual diff localization in `<= 2.2 GB` peak RAM and `<= 2.5 s` `E[TTCA]` on Apple M5.

### `OMNI-M2` (Wild Bet #1 — The "Voice Physicist's Ear"): Tri-Modal Acoustic Evidence Packet (Raw Audio + Diff-Spectrogram + Rust Physics Clamps)
- **Hypothesis:** Standard audio-only models struggle to separate subtle formant shifts from glottal tilt or high-frequency waveguide ringing. Feeding Soma a synchronized **Tri-Modal Evidence Packet** generated in `<20 ms` of pure Rust—(1) non-ASR audio embeddings, (2) a composite **Wideband + Narrowband + Signed Diff Spectrogram (`ΔS = S_synth - S_ref`)**, and (3) exact **`.handbook` Physics Telemetry** (`F0`, `F1–F4`, `H1-H2`, `CPP`, `HNR`, jitter/shimmer)—dramatically lifts diagnostic precision and eliminates hallucinated acoustic descriptions.
- **Why It Fits Soma:** Directly applies Soma’s proven **Woodshop Split** (`proof_a_results.json`): exact numeric Hz/dB measurements belong in `.handbook` Eidetic Clamps, while perceptual gestalt ("hollow, nasal, buzzy, breathy, tense") lives in the neural spine!
- **`KEEP` Gate:** Tri-Modal beats Audio-Only AND Spectrogram-Only by `>= +20 pp` on exact physical-parameter diagnosis (`F0/formant/glottal/noise/nasality` attribution) across synthetic + real human voice pairs, with `<30 ms` Rust front-end overhead.

### `OMNI-M3` (Wild Bet #2 — "Astra-to-Soma Perceptual Detach"): Distilling Frontier Omni Taste into a `<250 KB` Sensory `.soma_cart`
- **Hypothesis:** Frontier omni models (like **Astra** or **`Qwen3-Omni-30B-A3B`** on A100) possess rich world-level perceptual vocabulary for describing subtle visual lighting, motion, vocal emotion, breathiness, and timbral realism—far beyond a stock `3B` local model. Using Soma’s **Offline Giant-Organ Detach + CoT-Proxy (`arXiv:2611.33148`)**, we can harvest verified A/B audio/video/photo comparisons from the giant omni teacher into `docs/trajectories/episodes.jsonl`, filter strictly by ground-truth A/B accuracy, fold the teacher's perceptual instincts into a local `Q4_1` spine via Null-Space STE, and export a **`<250 KB` `sensory-critic.soma_cart`**, permanently unplugging the giant!
- **Multi-Domain Cartridges:**
  - `voice-physicist.soma_cart` (glottal/formant/vocal-tract synthesis critique)
  - `visual-diff.soma_cart` (UI/render/photo/video quality & frame-by-frame anomaly spotting)
- **`KEEP` Gate:** Mounting the `<250 KB` `.soma_cart` lifts local `3B` blind A/B diagnostic agreement with the frontier omni teacher by `>= +18 pp` on strictly held-out unseen voice/video clips, with `<= +1.0%` Core text/code PPL drift and `0` permanent teacher RAM.

### `OMNI-M4` (Wild Bet #3 — Zero-Blinding Streaming Video & Audio): `FastAV` + Titans Surprise Transient Gating + `28×` KIVI O(1)-KV
- **Hypothesis:** In streaming video and long vocal/music renders, `85–95%` of temporal frames are steady-state redundancy. Combining **StreamingTOM / FastAV** causal temporal reduction with Soma’s **Titans Surprise Filter (`P3-3`)** and **Layer-4 `EpistemicChimeraGate`** lets Soma compress static visual/vowel frames `15×–25×` while preserving **100% resolution + Think-Twice vertical looping (`TTCA-M2`)** exclusively on high-surprise perceptual transients (plosive bursts, pitch-break onset, glottal fry transitions, lip closure, visual cuts/glitches).
- **`KEEP` Gate:** `>= 10×` total multimodal KV-token reduction on 30–120s audio+video clips (`>= 3×` faster `E[TTCA]`) with `<= 2.0 pp` drop on fine-grained transient/timestamp question answering vs uncompressed full-frame baseline.

### `OMNI-M5` (Wild Bet #4 — Autonomous Closed-Loop Physical Voice Lab): `Stratum-0 Audio-JEPA` + `Listen → Diagnose → Patch DSP → Re-Render → Sleep`
- **Hypothesis:** Just as `rustc --test` + `Stratum-0 JEPA` turned Soma into a self-improving Rust engineer (`t8_results.json`), pairing a compact **`<2 MB` Audio-JEPA / Multi-Res Mel+Formant Verifier** with Soma’s Tri-Modal Voice Critic enables an **autonomous closed-loop physical modeling voice lab**:
  1. Render `synth_t.wav` from the physical vocal-tract / glottal model.
  2. Compute exact `Audio-JEPA` latent distance + physical invariant residuals (`F1–F4`, `H1-H2`, `CPP`, multi-scale STFT) vs `human_ref.wav`.
  3. Soma *hears* + *sees* the diff, triggers **Think-Twice (`TTCA-M2`)**, and proposes a bounded DSP/physics parameter or Rust/C++ filter edit.
  4. Re-renders and enforces a strict **Keep → Kill** acoustic gate (keeping the edit only if perceptual + physical error strictly drops!).
  5. Overnight `soma sleep` folds every verified `"acoustic symptom → physical model fix"` trajectory into `voice-physicist.soma_cart`!
- **`KEEP` Gate:** Autonomously shrinks multi-resolution acoustic + Audio-JEPA distance to unseen human vowel/phrase targets by `>= 35%` over 5–10 closed-loop iterations (outperforming blind black-box random search by `>= 3×` fewer renders), with human blind A/B preference `>= 75%`.

### `OMNI-M6` (Wild Bet #5 — Instinctual A/B Comparison): Contrastive Latent Difference Tensor ($\Delta Z$) & Cross-Clip KV-Teleport
- **Hypothesis:** Forcing attention to compare `[Clip A][Clip B]` sequentially wastes capacity and misses micro-differences. Extending Soma’s **`P6-1` `KV-Teleport`** idea to perception, we align two inputs in encoder latent space—**Dynamic Time Warping (DTW)** on audio/video frame sequences, or spatial patch alignment on photos/spectrograms—and inject the **Contrastive Difference Tensor** $\Delta Z = \text{Align}(Z_B) - Z_A$ directly alongside $Z_A$! Where A and B match, $\Delta Z \approx 0$; where timbre, pitch, framing, or artifacts diverge, $\Delta Z$ lights up like a neon beacon—making even a `1.5B–3B` local model *instinctually* spot subtle differences in one fast pass.
- **`KEEP` Gate:** Improves blind micro-difference detection (subtle `-3 dB` formant dip, `2%` pitch drift, tiny visual render artifacts) by `>= +15 pp` over standard sequential `[A][B]` prompting while cutting total input tokens by `>= 35%` (halving `E[TTCA]`).

---

## 5. Practical Execution Path (Starting Immediately on Apple M5 at `0.00 CU`)

1. **Step 1 — Build the Ground-Truth Acoustic + Visual A/B Benchmark (`OMNI-M1` / `OMNI-M2`, `0.00 CU` on M5):**
   - Write a small pure-Rust / Python acoustic physics probe (`F0`, `F1–F4`, `H1-H2`, `CPP`, `HNR`, jitter/shimmer) + **Wideband/Narrowband/Signed-Diff Spectrogram** renderer (`<20 ms`).
   - Run it directly on clips from your **human voice physical modeling synthesis project** vs real human recordings!
2. **Step 2 — Benchmark Local Omni Spine (`Qwen2.5-Omni-3B` `Q4_1` Thinker-Only in MLX, `0.00 CU`):**
   - Measure `Audio-Only` vs `Spectrogram-Only` vs **`OMNI-M2` Tri-Modal Evidence Packet** on real synth-vs-human A/B comparisons.
3. **Step 3 — Harvest Frontier Omni Trajectories (`OMNI-M3`):**
   - Whenever you use **Astra** (or `Qwen3-Omni-30B-A3B`) to critique renders from your voice synthesis project, log the verified `(diff telemetry + perceptual critique + working DSP fix)` directly into `docs/trajectories/episodes.jsonl`—automatically building the dataset to forge `voice-physicist.soma_cart` during your next A100/L4 sleep run!
4. **Step 4 — Close the Autonomous Voice Lab Loop (`OMNI-M5` + `OMNI-M6`):**
   - Wire DTW Latent Difference ($\Delta Z$) + Audio-JEPA verifier + `FastAV` surprise pruning so Soma watches, listens, compares, and tunes physical-model voices interactively in real time.
