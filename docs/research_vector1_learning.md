# Vector 1 Deep Research: Learning & Rapid Meta-Adaptation for SOMA

**Target Substrate:** SOMA (`<2 GB` `0.80 GB` Q4_1 `O(1)` KV `1.5B` & `1.55 GB` Q4_1 `3B`, `DoRA` row-norm lock, `1.58-bit` ternary `.tcart` Super-Cartridges, `360-JEPA-C` visible-token transport, `Null-Space DPO`, Tesla T4 16 GB / `300s` budget).  
**Scope:** Cross-disciplinary synthesis across **arXiv (2024–2026)**, **GitHub**, **neuroscience & molecular biology**, **cybernetics**, **physics/predictive coding**, **psychology**, and **philosophy**—going strictly beyond standard LoRA/fine-tuning.

---

## 1. Cross-Disciplinary Synthesis: Unexpected Connections

| Discipline | Core Principle / Paper / Repo | Unexpected Connection to SOMA's Current Bottlenecks |
| :--- | :--- | :--- |
| **Molecular Neurobiology** | **Synaptic Tagging & Capture (STC)** (Frey & Morris, 1997; *RetroSTC-Net*) | **Explains `wave296` KILL:** `ste_ternary(tau=0.55)` inside `360-JEPA-C + DPO` failed on `bit_c99` (`6/10` Bo4) because it collapsed *early-LTP tagging* and *late-LTP PRP capture* into one step. Biology tags in continuous FP16 first, then captures to ternary *only* upon a global verifier signal. |
| **Neuroscience (Synaptic)** | **Three-Factor Eligibility Traces** (Gerstner; Izhikevich) + **BCM Meta-Plasticity** (Abraham & Bear, 1996) | Decouples *when* activations co-occur from *when* `rustc`/C99 verifier feedback arrives (`Bo4`), enabling zero-autograd test-time learning. BCM sliding thresholds solve null-space exhaustion at 44+ skills. |
| **Cybernetics** | **Ultrastability & Law of Requisite Variety** (W. Ross Ashby, *Design for a Brain*, 1952) + **Continual Backprop** (Dohare et al., *Nature* 2024, `shibhansh/loss-of-plasticity`) | Fixed rank-4 SVD Super-Cartridges (`wave299`, 16 skills in `62.04 KB`) eventually saturate. An **Ashby Uniselector** monitors singular-vector utility and re-seeds dead ranks into orthogonal complements to preserve plasticity indefinitely. |
| **Sequence Memory & Fast Weights** | **Titans** (`arXiv:2501.00663`), **MIRAS** (`arXiv:2504.13173`), **Nested Learning / Hope** (`arXiv:2512.24695`), **TTT-E2E** (`arXiv:2512.23675`, `test-time-training/e2e`), **Gated DeltaNet-2** (`arXiv:2605.22791`, `NVlabs/GatedDeltaNet-2`) | Bridges SOMA's **Complementary Learning Systems (CLS)** gap: a decoupled erase-and-write fast-weight scratchpad acts as a *hippocampus* for multi-turn debugging before *sleep* consolidates wins into the *neocortical* `1.58-bit` `.tcart`. |
| **Physics & Predictive Coding** | **Free Energy Principle / Active Inference** (Friston) + **Incremental Predictive Coding (iPC)** (Salvatori, Millidge et al., `arXiv:2212.00720`, `BerenMillidge/PredictiveCodingBackprop`) | Replaces irreversible greedy decoding with 3-step **activation-only energy relaxation** guided by Stratum-0 JEPA + `DoRA`, and replaces raw surprisal quadrature in `360-JEPA-C` (`arXiv:2612.22573`) with **Expected Free Energy (EFE)**. |
| **Psychology & Philosophy** | **Vygotsky's Zone of Proximal Development (ZPD)**, **Schmidhuber Compression Progress**, **Popperian Falsificationism** | **ZPD + EFE** filters out aleatoric noise tokens during `3B->1.5B` transport. **Popperian Anti-Cartridges** store falsified failure attractors in a `~16 KB` ternary immune overlay. |

---

## 2. Eight Concrete Moonshots & Wild Bets for SOMA

### Moonshot 1: Two-Phase Synaptic Tagging & Ternary Capture (`STC-TCart`)
*Fixes the `wave296` `1.58-bit` QAT + `360-JEPA-C` collapse on high-curvature bit-level skills.*

- **Cross-Disciplinary Inspiration:** Frey & Morris (1997) **Synaptic Tagging and Capture (STC)**; *RetroSTC-Net* (`arxiv` / GitHub); SOMA `wave296-mb-qat-jepa-ternary-bit-c99-kill` (`6/10` Bo4 KILL).
- **Exact Mechanism & Mapping to SOMA:**
  In `wave296`, applying `ste_ternary(tau=0.55)` inside the 64-step `360-JEPA-C + Null-Space DPO` hook killed weak gradient signals needed for `bit_c99`. Following STC:
  1. **Phase 1 — Ephemeral Tagging (Early-LTP):** Run the 64-step `360-JEPA-C + Null-Space DPO` loop strictly in **FP16**, accumulating an exponentially decayed eligibility tag tensor $T_\ell = \sum_{t=1}^{64} \gamma^{64-t} \nabla_{\Delta W_\ell}\mathcal{L}_{\text{JEPA+DPO}}$ on the rank-4 `q_proj`/`v_proj` adapters.
  2. **Phase 2 — Verifier-Gated PRP Capture (Late-LTP):** Only when the FP16 candidate passes `Bo4` (`rustc`/C99 verifier = PRP synthesis), crystallize $T_\ell$ into `1.58-bit` ternary `{-1, 0, +1}` with **adaptive per-row MAD thresholding** $\tau_i = \tau_0 \cdot \text{MAD}(T_{\ell,i})$, locking row norms via `DoRA`, and keeping the top `<3%` highest-Hessian-curvature entries in a sparse FP16 "PRP exception mask" inside `.tcart`.
- **Concrete T4 Experiment & Verifiable KEEP Gate:**
  - **Setup:** Re-run `bit_c99` on `0.80 GB Q4_1 O(1) KV 1.5B` using FP16 Tagging -> Verifier-Gated Ternary Capture (`<= 280s` on T4).
  - **KEEP Gate:** `bit_c99_bo4_10 >= 8/10` (reversing `wave296`'s `6/10` KILL), packed `.tcart <= 68 KB`, and `core_drift_pct <= +0.15%`.

---

### Moonshot 2: Three-Factor Neuromodulated Eligibility Traces (`3F-Trace TTT`)
*Zero-autograd, forward-only test-time adaptation across `Bo4` rollouts.*

- **Cross-Disciplinary Inspiration:** Three-Factor Hebbian Learning (Gerstner et al.; Izhikevich); **Titans** (`arXiv:2501.00663`) & **TTT-E2E** (`arXiv:2512.23675`, `test-time-training/e2e`); SOMA `tc06_zerobackprop_mlx_spectral_ttt.py`.
- **Exact Mechanism & Mapping to SOMA:**
  MeZO (`tc06`) requires multiple perturbed forward passes, while backprop TTT blows T4 VRAM. Instead, during a `Bo4` rollout on `1.5B`, maintain a tiny rank-4 **local eligibility trace** $E_\ell \in \mathbb{R}^{r \times d}$ in FP16 (`<2 MB` VRAM) on `q_proj`/`v_proj` `DoRA` bottlenecks:
  $$E_\ell \leftarrow \lambda E_\ell + \sum_t u_{\ell,t} v_{\ell,t}^\top$$
  When `rustc`/C99 emits a delayed **third factor** $M \in \{-1, +1\}$ (fail vs pass), apply an instant closed-form **Push-Pull Null-Space Update** $\Delta W_\ell \leftarrow P_{\text{null}}(M \cdot \eta E_\ell)$ projected orthogonal to `HELD_OUT_DOMAINS`, then run a 5th greedy verification pass.
- **Concrete T4 Experiment & Verifiable KEEP Gate:**
  - **Setup:** 10 unseen `C99`/`Rust` tasks on `1.5B` (`<= 180s` on T4), comparing raw `1-shot` vs `post-3F-trace 1-shot` after 4 zero-autograd rollouts.
  - **KEEP Gate:** `post_trace_1shot >= base_1shot + 20 pp`, **0** `torch.autograd` backward calls, `core_drift_pct <= +0.10%`, unmount drift `= 0.0%`.

---

### Moonshot 3: Ashby Ultrastability & Continual Backprop Rank-Rejuvenation (`Ashby-Cartridge`)
*Breaking the rank-4 saturation ceiling when scaling Super-Cartridges from 16 to 24+ skills.*

- **Cross-Disciplinary Inspiration:** W. Ross Ashby (*Design for a Brain*, 1952) **Ultrastability (Uniselector)** & **Law of Requisite Variety**; Dohare et al. (*Nature* 2024) **Continual Backpropagation (CBP)** (`shibhansh/loss-of-plasticity`).
- **Exact Mechanism & Mapping to SOMA:**
  Wave 299 packed 16 skills into a `62.04 KB` rank-4 ternary Super-Cartridge (`81.88%` Bo4), but laggards (`color_pixel`, `img_conv` at `7/10`) show rank-4 variety bottlenecking. Map Ashby's **Uniselector** onto `apply_svd_guarded_hive(orthogonal=True)`:
  1. Track a per-singular-vector **utility score** $u_k = |\sigma_k| \cdot \|\text{ternary\_survivor}_k\|_1 \cdot \text{task\_grad\_alignment}_k$.
  2. Whenever a newly added skill scores `< 70%` or `core_drift_pct` approaches `+0.10%`, trigger an **ultrastable step-change**: re-initialize the bottom-25% lowest-utility singular vectors $(U_{:,k}, V_{:,k})$ into the **orthogonal complement** of high-utility directions, seeded from the failed skill's residual `h_mid` contrast, before `tau=0.55` ternary packing.
- **Concrete T4 Experiment & Verifiable KEEP Gate:**
  - **Setup:** Scale Wave 299's Super-Cartridge from 16 to **24 distinct C99 skills** at rank-4/6 (`<= 75 KB` `.tcart`) on `1.5B` (`<= 300s` on T4).
  - **KEEP Gate:** `total_bo4_240 >= 192/240 (80.0%+)` AND laggard skills (`color_pixel`, `img_conv`) improve by `>= +10 pp` over static SVD fusion, with `core_drift_pct <= +0.15%`.

---

### Moonshot 4: Gated DeltaNet-2 Hippocampal Scratchpad + Neocortical Sleep (`CLS-Delta`)
*True Complementary Learning Systems: fast-weight online erase/write without touching `.tcart`.*

- **Cross-Disciplinary Inspiration:** O'Reilly & McClelland **Complementary Learning Systems (CLS)**; **Gated DeltaNet-2** (`arXiv:2605.22791`, `NVlabs/GatedDeltaNet-2`); *Learning, Fast and Slow* (2026).
- **Exact Mechanism & Mapping to SOMA:**
  `.tcart` Super-Cartridges are *neocortical* (slow, compressed, multi-skill), leaving `1.5B` without a *hippocampal* fast-weight buffer to overwrite bad hypotheses mid-debugging. Attach a lightweight **Gated DeltaNet-2 Fast-Weight Matrix** $S_t$ onto the top-4 `eidetic` full-attention layers' `v_proj` residual stream:
  $$S_t = \alpha_t \odot S_{t-1} - \beta_t (S_{t-1} k_t - v_t) k_t^\top$$
  Decoupled erase ($\alpha_t$) and write ($\beta_t$) gates let `1.5B` cleanly erase a wrong C99/Rust invariant after a compiler error and write the fix in $O(1)$ memory (`< 8 MB` VRAM). During SOMA Sleep, replay successful $S_t$ deltas into `.tcart` via `apply_svd_guarded_hive` and reset $S_t \leftarrow 0$.
- **Concrete T4 Experiment & Verifiable KEEP Gate:**
  - **Setup:** 3-turn iterative repair loop on 10 unseen C99/Rust tasks (`<= 260s` on T4) on `1.5B` comparing static `.tcart` vs `.tcart + Gated DeltaNet-2 Scratchpad`.
  - **KEEP Gate:** `turn3_pass_rate >= static_turn3 + 15 pp`, extra VRAM `< 8 MB`, `core_drift_pct <= +0.10%`.

---

### Moonshot 5: Friston Active-Inference "Epistemic ZPD" for `360-JEPA-C` Transport (`EFE-ZPD`)
*Distilling only causal logic gaps from `3B` to `1.5B`, ignoring aleatoric token noise.*

- **Cross-Disciplinary Inspiration:** Karl Friston **Expected Free Energy (EFE)**; Vygotsky **Zone of Proximal Development (ZPD)**; Schmidhuber **Compression Progress**; **360°-JEPA** (`arXiv:2612.22573`, `DeepCybo-PhysAI/360-JEPA`).
- **Exact Mechanism & Mapping to SOMA:**
  Wave 294's `360-JEPA-C` visible-token `3B->1.5B` + surprisal quadrature weights all high-surprisal tokens equally—wasting capacity on aleatoric uncertainty (variable names, formatting). Replace raw surprisal with **Expected Free Energy (EFE) ZPD Scoring**:
  $$\text{EFE}(x_t) = \underbrace{D_{\text{KL}}\!\left(q_{\text{3B}}(z_t) \,\|\, p_{\text{1.5B}}(z_t)\right)}_{\text{Epistemic ZPD Gap}} - \lambda\, H\!\left(p_{\text{3B}}(y_t \mid z_t)\right)$$
  The first term targets tokens where `3B` and `1.5B` latent representations diverge; the second subtracts `3B`'s own aleatoric entropy. Transport **only** the top-30% EFE-ZPD visible tokens.
- **Concrete T4 Experiment & Verifiable KEEP Gate:**
  - **Setup:** Distill `img_conv_c99` and `bit_c99` from `1.55 GB 3B` -> `0.80 GB 1.5B` using EFE-ZPD token selection vs Wave 294 surprisal quadrature (`<= 250s` on T4).
  - **KEEP Gate:** `>= +10 pp` higher `1.5B` Bo4 pass rate at **50% fewer** distilled tokens/steps, `core_drift_pct <= +0.15%`.

---

### Moonshot 6: Incremental Predictive-Coding Activation Relaxation (`iPC-DoRA`)
*Lifting greedy pass rates at inference via 3-step latent energy relaxation—zero weight edits.*

- **Cross-Disciplinary Inspiration:** Salvatori, Millidge et al. **Incremental Predictive Coding (iPC)** (`arXiv:2212.00720`, `arXiv:2206.02629`, `BerenMillidge/PredictiveCodingBackprop`); Rao & Ballard (1999).
- **Exact Mechanism & Mapping to SOMA:**
  Autoregressive greedy decoding commits irreversibly to noisy hidden states. Using SOMA's Stratum-0 JEPA energy head + mounted `.tcart` (`DoRA` row-norm locked) as a top-down generative prior, run **3-step iPC activation relaxation** on the top-6 layers' hidden states $h_\ell$ *before* the LM head:
  $$h_\ell^{(k+1)} = h_\ell^{(k)} - \gamma \nabla_{h_\ell} E_{\text{JEPA}}\!\left(h_\ell^{(k)}, \text{DoRA}_{\text{tcart}}(h_{\ell-1})\right)$$
  This turns the mounted Super-Cartridge into a bidirectional associative attractor without modifying any weights.
- **Concrete T4 Experiment & Verifiable KEEP Gate:**
  - **Setup:** Evaluate 3-step iPC activation relaxation on `1.5B` mounted with Wave 299's `62.04 KB` 16-skill Super-Cartridge (`<= 240s` on T4).
  - **KEEP Gate:** `greedy_pass_160 >= 132/160 (82.5%+)`, beating Wave 299's `121/160 (75.63%)` greedy baseline by `>= +6.8 pp` with **0** weight mutations.

---

### Moonshot 7: BCM Meta-Plastic Continuum Null-Space DPO (`BCM-Elastic DPO`)
*Preventing null-space starvation past 44+ skills via activity-dependent synaptic stiffness.*

- **Cross-Disciplinary Inspiration:** Bienenstock-Cooper-Munro (**BCM**) **Meta-Plasticity**; **AlphaEdit** (`arXiv:2410.02355`, `jianghoucheng/AlphaEdit`); **Nested Learning** (`arXiv:2512.24695`).
- **Exact Mechanism & Mapping to SOMA:**
  Hard null-space projection (`Null-Space DPO` / `apply_svd_guarded_hive`) shrinks available degrees of freedom as SOMA accumulates 44+ skills (`wave295`). Replace binary projection with a **BCM Continuum Meta-Plasticity Metric** $M_{\text{BCM}} = \text{diag}(\bar{y}^2 / \theta_M)$, where $\theta_M$ is an EMA of squared activation-sensitivity on verified tasks:
  $$\Delta W_{\text{DPO}}^{\text{elastic}} = (I + \lambda M_{\text{BCM}})^{-1} \nabla \mathcal{L}_{\text{DPO}}$$
  Frequently verified core directions stiffen ($\theta_M \uparrow \Rightarrow$ near-zero drift), while dormant directions relax ($\theta_M \downarrow \Rightarrow$ elastic reuse).
- **Concrete T4 Experiment & Verifiable KEEP Gate:**
  - **Setup:** Sequential 8-skill DPO + `.tcart` injection on `1.5B` (`<= 280s` on T4), comparing hard Null-Space DPO vs BCM-Elastic Null-Space DPO on Skill #8 accuracy and Skill #1 retention.
  - **KEEP Gate:** Skill #8 `Bo4 >= +10 pp` over hard null-space, Skill #1 retention `>= 90%`, `core_drift_pct <= +0.15%`.

---

### Moonshot 8: Popperian Ternary "Anti-Cartridge" Immune Loop (`.anticart`)
*A `<=20 KB` repulsive 1.58-bit memory of falsified failure attractors for homeostatic steering.*

- **Cross-Disciplinary Inspiration:** Karl Popper **Falsificationism**; Biological **Thymic Negative Selection**; **MIRAS** (`arXiv:2504.13173`) retention/forgetting gates; SOMA `MB-109` Negative Vaccine.
- **Exact Mechanism & Mapping to SOMA:**
  `MB-109` proved zero-teacher negative vaccines double unseen Bo4. Generalize this into a dedicated **`1.58-bit` Ternary Anti-Cartridge (`.anticart`, `<= 20 KB`)** harvested purely from `1.5B`'s own `rustc`/C99 failures, orthogonalized against `.tcart`. At inference, compute repulsive energy $E_{\text{anti}}(h) = \|\Delta W_{\text{anti}} h\|_2^2$; whenever $E_{\text{anti}}(h) > \tau_{\text{immune}}$, apply a **homeostatic negative-DoRA repulsion step** $-\alpha \nabla_h E_{\text{anti}}(h)$ to steer hidden states out of known UB/borrow-checker traps before token emission.
- **Concrete T4 Experiment & Verifiable KEEP Gate:**
  - **Setup:** Harvest 20 zero-teacher `1.5B` C99/Rust failures into a `<= 20 KB` ternary `.anticart`, co-mount with Wave 299's `62.04 KB` 16-skill Super-Cartridge (`<= 240s` on T4).
  - **KEEP Gate:** `Bo4 >= +5 pp` and `greedy >= +8 pp` on held-out C99/Rust tasks vs Super-Cartridge alone, `core_drift_pct <= +0.10%`.

---

## 3. Recommended Execution Priority (Highest ROI on T4)

1. **Immediate Fix (`STC-TCart`, Moonshot 1):** Directly resolves `wave296`'s `bit_c99` `1.58-bit` QAT KILL by separating FP16 synaptic tagging from verifier-gated ternary capture.
2. **Scale Ceiling Breaker (`Ashby-Cartridge`, Moonshot 3):** Unlocks 24–32+ skill Super-Cartridges at `<75 KB` without rank-4 saturation.
3. **Zero-Cost Greedy Lift (`iPC-DoRA`, Moonshot 6) + `EFE-ZPD` (Moonshot 5):** Raises greedy pass rates and halves `360-JEPA-C` `3B->1.5B` distillation cost without changing model architecture.
