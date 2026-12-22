# Unconventional Gaussian, Splat & Causal-Field Math for Soma RSI & Learning Systems

> **Report path:** `docs/research/gaussian_causal_rsi_report.md`

> **DSH editor's note (2026-12-19):** This is the supplied Gemini report, saved as a research proposal. The “Read-Only Session” scope below describes Gemini's session, not the present one. A local check against Soma `integration-all-upgrades` at `1843425` confirmed two source discrepancies and found several math/method corrections; see §6 before turning any proposal into code. The headline Soma metrics and the future-dated paper claims were not re-measured or fully re-verified.

> **Access & Verification Scope (Read-Only Session):** Direct filesystem, Git, and live web-search access are unavailable in this session. Ground-truth inspection below is strictly limited to the attached Soma notebook pack (sources 1–4, snapshot December 15, 2026; GitHub `main` last observed December 12, 2026) and the details supplied in your prompt. No local files, open PR diffs, sibling repositories (`xirtus/3JSE`, `xirtus/Foreplay` / `fp-engine`), or 2025–2026 arXiv/OpenReview PDFs were directly opened or fetched. Every unread file, missing repo, and unverified preprint citation is flagged explicitly below rather than inferred or invented.
> 
> 

---

## 1. Current Inventory & Bottleneck Map

### Access Audit & Missing / Unverified Surfaces

* **Inspectable (from attached notebook summaries):** High-level architecture diagrams, measured highlight benchmarks, `egm/` rounds 1–10 summaries, `packages/mlx-recover/`, `packages/soma-harness/`, `evals/`, Round 31 / Wave 348–349 cascade notes, `soma.failure_wiki/0.1` + `shadow_gate.py` design, and the `notebook/` directory index.


* **Not readable here (cannot confirm line-level code or raw receipts):**
* `crates/soma-core/` (`#![no_std]`) and `crates/soma-runtime/` implementations (`continuum_memory.rs`, `span_archive.rs`, `engram.rs`, `failure_wiki.rs`, `reality_verifiers.rs`, `backend.rs`).
* `engram_distill.py`, `inplace_ttt.py`, `sleep_dream_cycle.py`, `rsi_index.py`, `rs_jepa.py`, `rsi_anything.py`, `jepa_rollout.py`, `bicameral_mdlm.py`, `SleepGate`, and `LobePager` source files (only names, roles, and headline metrics appear in the pack).
* Open PR diffs (#63 `egm/jepa`, #64 Fnords DWQ `5e-6`, #66 EGM round 11 Sudoku-hard, #67 EGM storage capacity) and the 51 Dec 13–14 reports / 198 comments in issue #70 (KEEP #165).


* Body contents of `notebook/00-soma-in-one-page.md` through `09-evidence-and-how-to-say-it.md`, `sources.md`, `video-briefs.md`, and `prompts.md` (only the `README.md` file listing is attached).


* Raw receipt for the prompt's cited EGM negative result *"centered EP trailing backprop on flat struct chains while typed factor graphs beat GRUs/Transformers"* (referenced in your prompt; not present in attached summaries).
* **Sibling repos (`xirtus/3JSE`, `xirtus/Foreplay` / `fp-engine`):** Inaccessible/absent from this context. No `MatSynth`, `Continuum`, `Tessera`, or non-visual 3JSE terrain response-card schemas, kernels, or math docs can be confirmed here.



### Flagged Prose-vs-Table Drift in Attached Sources

Two concrete internal discrepancies surface immediately across the notebook snapshots:

* **16 KB Holographic EGM tensor dtype/shape:** Diagrams and prose in the README and prompt describe `4096 × float32` (`16,384 B`) and `16 × 256` HRR blocks, whereas the benchmark table lists `(16, 512) float16` (also `16,384 B`). Code inspection of `egm/holographic_scale.py` is needed to confirm which layout produced the 609.5× / 97.67% recall receipt.


* **Fnords Qwen3-1.7B perplexity multiplier:** One summary cites `1.004×` float perplexity at 4-bit + DWQ + LoRA (`1,008 MB`), while the README highlight table cites `1.002×` float perplexity (39 min, unfused LoRA). Treat as calibration/seed drift until tied to specific run IDs.



### Current Mathematical Inventory (Verified in Notebook Pack)

The table below catalogs every Gaussian, kernel, energy, causal, or holographic primitive already documented across `xirtus/soma` (internal experiment reports, not peer-reviewed):

| Subsystem & File (per pack) | Existing Math Primitive | Documented Result / Role | Measured Bottleneck or Risk |
| --- | --- | --- | --- |
| **Tier 0 — Frozen Spine & Co-Decoder** (`Qwen3-0.6B/1.7B`, `bicameral_mdlm.py`) | Immutable backbone + diffusion-to-causal co-decoding clamped by `.handbook` $E_{\text{hard}}=\infty$ | Exact ABI/register clamping; 0.0 clamp error reported on Metal kernel | Cannot share KV cache across mutated checkpoints; 4-bit Fnords coding gate drops `0.429 → 0.333` (`0.095` at planned 4.0-bit) |
| **Tier 1 — LeJEPA Critic** (`lejepa_distill.py`, `rs_jepa.py`, `rsi_anything.py`, `jepa_rollout.py`) | Sketched 1D Epps–Pulley `SIGReg` (characteristic-function normality test), EMA-free frozen target, `ResidualStreamTap` (`h_mid` `[1, 14, 1024]`), Logit-Lens Surprise | `0.257 ms` critic; `1.28 ms` latent rollout; cuts Stage-2 verifier calls by 75% (`12.5% → 62.5%` pass rate) | Isotropic `SIGReg` ignores anisotropic task directions and temporal shift; Stage-1 silent confident misses persist (`93` misses in `v4.12` vs `v4.15`) |
| **Tier 2 — Holographic EGM `.lobe`** (`holographic_scale.py`, `holographic_multihop.py`, `holographic_code.py`, `mlx_egm_kernel.py`) | Block-sparse HRR superposition (`+w(C ⊛ I ⊛ Win) − α(C ⊛ Trap)`) + orthogonal cleanup + parallel-restart energy settling | 1,500 triples in `16.0 KB` (`97.67%` recall, `367k q/s`); 600-triple 3-hop `100.0%` (`181k hops/s`); `soma-core` 632/632; `291,254 restarts/s` Metal | **Round 8 negative:** lowest-energy selection (`27%`) trails verifier (`97%`) on 16×16 N-Queens; trap subtraction eats SNR budget |
| **Tier 2 — Dynamic QLoRA `.lobe`** (Fnords, `LobePager`, Wave 348/349) | Unfused low-rank weight deltas; global scalar $\alpha$-merging in Wave 348 lane | Fast adapter swaps; `soma sleep` `0/24 → 10/24 → 14/24` on Llama-3.2-3B-4bit | **Merge interference:** `v4.15` + SQL scalar $\alpha$-blend regresses Stage 1 (~5 pts); `v4.16` killed at `352/448` |
| **Tier 2/3 — Local Learning & EGM** (`egm/` rounds 1–10) | Forward/inverse settling, top-2 line-factor pooling, PC-ALM local updates | Tree EGM `85%` vs BiGRU `42%`; inverse settling `96.7%` vs `28.5%`; Sudoku-hard `82.8% / 94.4%` (`81k` params) | **Round 10 negative:** PC-ALM drops tree EGM unseen depth `85% → 46%` at ~17× wall-clock cost |
| **Tier 3 — Continual Memory & Sleep** (`soma learn`, `SleepGate`, `inplace_ttt.py`, `SpanArchive`) | Bounded `down_proj` In-Place TTT + Frozen-Teacher Sleep + BLAKE3 content-addressing | `soma learn` learned `6/6` reworded facts on Qwen3-0.6B | Gated out by general-knowledge regression (`35/40 → 29/40`); no continuous epistemic decay or uncertainty-aware consolidation |
| **Harness / Eval / Anti-Drift** (`shadow_gate.py`, `soma.failure_wiki/0.1`, `evals/`) | Paired McNemar exact test + `logprob_delta` + `O(log L)` prefix-splice causal bisector + TOML `knob_fingerprint` exclusion | Stops `1 - 0.98^{100} = 86.7%` false-KILL rate under 2% L4 flip noise; append-only wiki survives 1 ms rollback | Discrete TOML exclusion boxes miss continuous parameter-interaction ridges; `verify.type = "qemu"` unimplemented; surfacing wiki in `LobePager` hurt quality (`63.7% → 60.9%`) |

### Top 3 Concrete RSI Bottlenecks Left Unsolved

1. **Interference & Catastrophic Forgetting Under Scalar Updates:** Combining matrix and SQL capabilities via scalar $\alpha$-blends regresses Stage 1 (~5 pts), `v4.16` collapsed to `352/448`, and `soma learn` dropped general knowledge `35/40 → 29/40` to absorb 6 facts. Soma lacks precision-weighted subspace orthogonality, geodesic interpolation, and support-gated routing.


2. **Uncalibrated Epistemic Confidence (Stage-1 Overconfidence & EGM Energy Gap):** On 16×16 N-Queens, lowest EGM energy chooses correctly only `27%` of the time vs `97%` for the verifier, and the 448-task cascade still suffers `93` Stage-1 misses plus `21` double failures while running under A100-503 fallback onto a single 24 GB L4. Soma lacks heavy-tail Mahalanobis surprise, variance-guided active micro-probing, and multi-hypothesis belief tracking.


3. **L4 Eval Noise, Unbounded Memory Growth & Flat Consolidation:** Under ~2% run-to-run jitter, naive `regressions == 0` gates trigger ~87% false KILLs, binary TTLs/flat append logs risk silent drift, and blind Best-of-N rollouts waste limited L4 bandwidth on near-duplicate samples.



---

## 2. Cross-Field Technique Matrix (Tracks A–G)

Ranked roughly by **near-term Soma ROI / implementation simplicity on `#![no_std]` Rust + 16 GB Mac / single 24 GB L4**.

**Anti-inflation note (Step 4.5):** Call out mathematical equivalences plainly: diagonal precision = per-parameter Adam/EWC weighting; linear Gaussian smoothing = ridge regression; weighted $L^2$ characteristic-function distance = Gaussian-kernel MMD (via Bochner's theorem); isotropic SG routing with shared sharpness $\lambda$ = temperature-scaled cosine prototype routing; input-activation null-space projection = GPM/OWM.

*Evidence labels:* **PR-Classic** = established peer-reviewed theorem/method (pre-2025); **Pack** = internal Soma receipt in notebook sources (not peer-reviewed); **Prompt-Unverified** = 2025–2026 seed paper listed in prompt but **not opened/verified** this turn (search unavailable); **Synthesis** = architectural combination / conjecture. Also noted: **GF** (gradient-free), **LR** (local rule), **BP** (uses backprop).

| # | Track / Technique & Origin Field | Core Equation / Math Trick | Exact Soma Plug-In | Memory & Complexity ($D=1024$ or $d=64$) | Failure Mode & Mitigation | Evidence Status & Learning Mode |
| --- | --- | --- | --- | --- | --- | --- |
| **1** | **F** — Pooled-Covariance GMM Support Gate (LDA / LSL) *(Pattern Recognition)* | $s_k(h) = -\tfrac{1}{2}(h-\mu_k)^T \Lambda_{\text{pool}} (h-\mu_k) + \log \pi_k$ (shared $\Lambda_{\text{pool}}$ across skills) | **Tier 2** `LobePager` router + per-adapter update gate blocking gradients outside task support | Per skill: $1024\times f_{16} = 2\text{ KB}$ ($\mu_k$); shared diag+rank-8 $\Lambda_{\text{pool}}$: `40 KB`. Score: $O(rD)$ | Shared covariance fails if skills have sharply rotated spreads → cluster skills into 2–3 pooled regimes or add rank-4 per-skill residual | **PR-Classic** (LDA/GMM) + **Prompt-Unverified**: *LSL* (`arXiv:2610.02126`, prompt claims 76.6%→96.6%/98.8%), *Latent-LoRA* (EMNLP 2026 Findings) — **GF** routing |
| **2** | **B** — `diag + rank-r` Canonical Precision Cards & Woodbury Conditioning *(SLAM / Numerical LA)* | $\Lambda = \operatorname{diag}(d) + UU^T,\; \eta = \Lambda\mu$; $\Lambda^{-1} = D_0^{-1} - D_0^{-1}U(I_r + U^T D_0^{-1}U)^{-1}U^T D_0^{-1}$ | **Tier 3 / `#![no_std]` Body** foundation struct for episodic cards, `SleepGate`, and Schur-complement conditioning | `D=1024, r=8` (`f32`): `40 KB`/card (~52× smaller than full `2.1 MB` cov). Eval: $O(rD)$; solve/$\log\det$: $O(r^2 D + r^3)$ | `d_i = 0` breaks Woodbury inverse ($D_0^{-1}$); fusion doubles rank to $2r$ → floor $d_i \ge \epsilon$ on solve; truncate top-$r$ eigenpairs (conservatively lowers $\Lambda$) | **PR-Classic** (Woodbury / matrix determinant lemma) — **GF** |
| **3** | **G** — Student-$t$ Precision & Wilson–Hilferty Normalized Surprise *(Robust Statistics)* | $\log p_t \propto -\tfrac{\nu+D}{2}\log(1 + d_M^2/\nu)$; IRLS weight $w = \tfrac{\nu+D}{\nu+d_M^2}$; WH $z = \frac{(d_M^2/D)^{1/3} - (1-2/9D)}{\sqrt{2/9D}}$ | **Tier 1** Stage-1 → Stage-2 escalation gate (`shadow_gate.py`) + **Tier 3** outlier-safe covariance tracker | `O(1)` over `quad_form`: ~`10` FLOPs on top of `diag+rank-r` | Unnormalized $d_M^2$ has $\mathbb{E}[d_M^2]=D$, not `1` → always score WH $z$ or $\log p_t$; tune $\nu \in [3, 6]$ on held-out double-failures | **PR-Classic** (Wilson–Hilferty 1931; robust $t$-estimation) — **GF** |
| **4** | **C** — Null-Space / Fisher-Orthogonal Projection (K-FAC / FOPNG) *(Info Geometry)* | Project $\Delta W \leftarrow \Delta W P_\perp$ using top-$k$ activation/Fisher directions $U_k$ of prior tasks (or Kronecker $F \approx A \otimes G$) | **Tier 2/3** `soma learn` & `sleep_dream_cycle.py` QLoRA `.lobe` updates + replacing scalar $\alpha$-merge | Store $r=16$ input basis per layer: `16 × D × f16` (`32 KB`/layer). Update: $O(r D_{\text{out}} D_{\text{in}})$ | Over-projecting into tiny nullspace starves plasticity (`0/6` learned) → soft ridge penalty $(A + \lambda I)^{-1} g$ (natural grad; reduces to EWC if diag) | **PR-Classic** (Martens & Grosse 2015 K-FAC; GPM/OWM) + **Prompt-Unverified**: *FOPNG* (`arXiv:2601.12816`) — **BP/hybrid** (needs forward stats; no full Hessian) |
| **5** | **E** — Runnalls KL Gaussian Mixture Reduction *(Radar / Tracking)* | Merge $(i,j)$ minimizing $B(i,j)=\tfrac{1}{2}[w_{ij}\log\det\Sigma_{ij} - w_i\log\det\Sigma_i - w_j\log\det\Sigma_j]$ | **Tier 3** overnight `sleep_dream_cycle.py` consolidating redundant traces/engrams into principle cards | Pairwise check on $K$ cluster cards in `d=64` diag/rank-4: $O(K^2 r^2 d)$; greedy heap reduces to $O(K \log K)$ updates | Blind merging washes out rare high-surprise bugs → add hard Mahalanobis merge ceiling + quarantine outliers into `failure_wiki/` | **PR-Classic** (Runnalls 2007, *IEEE TAES*) — **GF** |
| **6** | **E** — Ornstein–Uhlenbeck / Fokker–Planck Epistemic Decay *(Stat Physics)* | Pure diffusion: $\lambda_i' = \frac{\lambda_i}{1 + \lambda_i d_i \Delta t}$; OU mean-reversion: $\Sigma' = e^{-2\gamma\Delta t}\Sigma + \frac{D}{2\gamma}(1-e^{-2\gamma\Delta t})$ | **Tier 3** `continuum_memory` / `.lobe` freshness weights, replacing brittle binary TTL timers | 2 extra `f32`/card (`time_mean`, `diffusivity`); `3` FLOPs/dim on lazy read | Pure diffusion drives $\Lambda \to 0$ (total amnesia) → use OU drift to floor precision at benign prior; set $d_i \approx 0$ for structural invariants | **PR-Classic** (Fokker–Planck / OU SDE) — **GF** |
| **7** | **B** — Covariance Intersection (CI) w/ Conservative Truncation *(Radar / Fusion)* | $\Lambda_{\text{CI}} = \omega\Lambda_1 + (1-\omega)\Lambda_2,\; \eta_{\text{CI}} = \omega\eta_1 + (1-\omega)\eta_2$, $\omega^* = \arg\min_\omega \operatorname{tr}(\Lambda_{\text{CI}}^{-1})$ | Multi-agent consensus, multi-teacher `top-K` trace fusion, and CRDT-EGM swarm sync | Same `40 KB`/card; 1D golden-section search (~10 evals of $O(r^2 D)$) | Raw $\Lambda_1+\Lambda_2$ double-counts correlated prompts → use CI; note CI can be overly conservative on truly independent sensors (use hybrid when lineage disjoint) | **PR-Classic** (Julier & Uhlmann 1997) — **GF** |
| **8** | **G** — Determinantal Point Processes (DPPs) over Gaussian Kernels *(Random Matrix Theory)* | L-ensemble $L_{ij}=q_i \exp(-\tfrac{1}{2}d_M^2(h_i,h_j)) q_j$; greedy MAP picks $k$ maximizing $\log\det L_S$ | **Tier 1** prefix-shared Bo4 candidate pruning on single 24 GB L4 (avoiding duplicate drafts) | $N=16$ candidates, $k=4$: $16\times16$ matrix (`1 KB`), $O(k^2 N)$ ~microseconds | High diversity penalty can pick low-quality garbage → tune temperature $q_i = \exp(\beta \cdot \text{critic\_score}_i)$ | **PR-Classic** (Kulesza & Taskar 2012) — **GF** |
| **9** | **D** — Spherical Gaussian (SG) / vMF Lobe Routers *(3DGS Pruning / Directional Stats)* | $G_{\text{SG}}(\hat{h};\hat{\mu},\lambda,a)=a\exp(\lambda(\hat{\mu}^T\hat{h}-1))$; closed-form SG×SG product | **Tier 2** compact directional `.lobe` router over normalized `h_mid` (`d=64..1024`) | `K=4` lobes in `d=64` (`f16`): `528 B`/cartridge (or `8.2 KB` at `D=1024`) | Shared $\lambda$ reduces to cosine-softmax prototype router; non-unit norms lose magnitude info → concatenate $\log|h|$ separately | **PR-Classic** (vMF/SG) + **Prompt-Unverified**: *MEGS* (ICLR 2026) — **GF** or lightweight **BP** |
| **10** | **D** — Temporally Centered, Anisotropic Epps–Pulley CF Transport *(Empirical Processes)* | $\int | \hat{\varphi}*{\text{src}}(t) - \hat{\varphi}*{\text{tgt}}(t) | ^2 w(t),dt$ on sliced $a^T(h(\tau)-\bar{h}(\tau))$ (= Gaussian-kernel MMD via Bochner) | **Tier 1** `lejepa_distill.py` / `rs_jepa.py` upgrading isotropic `SIGReg` + cross-view canonical transport | $M=64$ slices, $Q=16$ knots: $O(B M Q)$ (<`1 ms` on L4, zero $O(B^2)$ Gram) |
| **11** | **C** — Bures–Wasserstein ($W_2$) & Log-Euclidean Geodesic Blending *(Optimal Transport)* | $\Sigma_t = ((1-t)I + tT)\Sigma_0((1-t)I + tT)$; diagonal special case reduces to $\sigma_t = (1-t)\sigma_0 + t\sigma_1$ | **Tier 2** merging LoRA factor covariances ($B B^T$ in $r\times r$) or persona/mode morphing | Run on $r\times r$ ($r\le 32$): `4 KB`, $O(r^3)$ (~microseconds); **never** full $D\times D$ | Non-commuting eigenbases make matrix square-roots noisy if near-singular → jitter $+\epsilon I$ or use Log-Euclidean $\exp((1-t)\log\Sigma_0 + t\log\Sigma_1)$ | **PR-Classic** (Bures–Wasserstein geometry) — **GF** |
| **12** | **A** — Anisotropic Causal Response Cards $G(x,t;\Omega,\tau)$ *(Continuum Mechanics / Causal Fields)* | $G = \delta X / \delta\operatorname{do}_{\Omega,\tau}[F]$ parameterized as local Gaussian/ellipsoidal regression kernel over `(layer, knob, task_cluster)` | **`failure_wiki/`** upgrading discrete TOML `knob_fingerprint` boxes to continuous exclusion ridges + predicted collateral blast radius | Low-dim knob space ($p \le 16$): `< 2 KB`/card; kernel eval $O(p \cdot K)$ | Spurious correlations from L4 jitter poison cards → fit only on confirmed Canary/McNemar paired flips + prefix-splice bisects; **never** inject into `LobePager` prompts

 | **Prompt-Unverified**: *Causal Field Theory* (MLGenX@ICLR 2026, `9Urq3VymML`), *Arrow* (`2605.07204`), Gamella et al. (JMLR 2026) — **GF** post-hoc fitting |
| **13** | **B** — Schur-Complement Conditioning & D-Optimal Active Probing *(Optimal Exp. Design)* | $\Sigma_{X|Y} = \Sigma_{XX} - \Sigma_{XY}\Sigma_{YY}^{-1}\Sigma_{YX}$; pick probe $y^*$ maximizing $\Delta\log\det\Lambda$ | **Tier 1/3** selecting cheapest diagnostic (`cargo check`, `EXPLAIN`, canary test) before full Stage-2 run | Block over $M\le 64$ latent vars/probes: `16 KB`; per-probe score $O(r^2)$ | Assumes linear-Gaussian response between probe and pass/fail → use GEnBP / ensemble covariance from past runs instead of assuming linearity | **PR-Classic** (Schur complement / D-optimality / Active Inference) + **Prompt-Unverified**: `2603.20927`, `2607.19518` — **GF** |
| **14** | **F** — GM-PHD Multi-Hypothesis Belief Filter *(Radar Multi-Target Tracking)* | Mixture intensity $v(x)=\sum_i w_i\mathcal{N}(x;\mu_i,\Sigma_i)$ where $\sum w_i =$ expected count of live failure modes / skills | **Tier 3 / RSI Controller** tracking simultaneous competing regressions (e.g., SQL + matrix) + capability posteriors | $K\le 32$ modes in $d=32$: `< 20 KB`; update + Runnalls prune/merge $O(K^2 d)$ | Needs tuned birth/clutter intensity (maps to L4 jitter rate) → estimate clutter directly from repeat-clone canary flip rate | **PR-Classic** (Vo & Ma 2006) + **Prompt-Unverified**: *BRCE* (`doi:10.20944/preprints202609.2073.v1`), *SkillAdam* (`2609.08944`) — **GF** |
| **15** | **D** — Complex Gabor / FHRR Unitary Phase Binding *(Radar / Quantum Optics)* | $z_j = e^{i\theta_j}$, bind $z_a \odot z_b = e^{i(\theta_a+\theta_b)}$ (no FFT, exact unit norm); temporal tag $e^{-(t-t_0)^2/2\sigma_t^2}e^{i(\omega t+\phi)}$ | **Tier 2** multi-hop EGM alternative to real HRR + periodic habit/build-cycle resonance | `4096 × f16` phases (`8 KB` at `2 B`/phase — 2× denser than `f32` HRR) | Still bound by $\text{SNR} \propto \sqrt{D/N}$ superposition crosstalk; cyclic phase wraparound aliases unrelated periods → pair with non-cyclic key hash | **PR-Classic** (Plate HRR / FHRR / Gabor frames) — **GF** |
| **16** | **B** — Damped Walk-Summable GaBP / Forney Factor Graphs *(Codes / SLAM GTSAM)* | Canonical messages $(\eta_{i\to j},\Lambda_{i\to j})$; stability criterion $\rho(|R|)<1$ (`diag` dominance); damping $\alpha m_{\text{new}}+(1-\alpha)m_{\text{old}}$ | **CPU `#![no_std]`** decentralized bus between capability-isolated daemons / typed constraint graphs (NOT raw deep AST backprop) | Edge msg: `16–128 B` fixed-size struct in `d=4..16` (no heap alloc); $O(|E| d^2)$/iter | Loopy negative couplings oscillate/diverge; persistent GPU kernels risk Metal watchdog → run bounded synchronous CPU passes | **PR-Classic** (Forney 2001; Malioutov et al. 2006) + **Prompt-Unverified**: Nguyen TU/e thesis (2026), *Vec GaBP* (`2604.12067`), *CPC* (`2611.27610`), *TRMP* (`2610.18649`), *EBR* (`2611.08977`) — **LR/GF** (note: *Nabarro et al. ICML 2024* uses learned factors) |
| **17** | **E** — Entropic OT (Sinkhorn) Online GMM + SVGD Particle Flow *(Optimal Transport / VI)* | Sinkhorn scaling for soft assignment; SVGD $\Delta x_i = \frac{1}{m}\sum_j [k(x_j,x_i)\nabla\log p(x_j) + \nabla_{x_j} k(x_j,x_i)]$ | **Offline L4 proposer** exploring diverse hyperparameter/merge vectors without blind random search or mode collapse | $m=16..32$ particles in $p\le 32$: `< 8 KB`; kernel $O(m^2 p)$ | Concentrated RBF kernels collapse SVGD repulsive force in high $p$ (median-heuristic failure) → keep $p \le 16$ or project onto Fisher subspace | **PR-Classic** (Cuturi 2013; Liu & Wang 2016) + **Prompt-Unverified**: *MMOT* (CVPR 2026), *SVGD conc. kernels* (`2605.03627`) — **GF/grad-score** |
| **18** | **A/G** — GP-ODE + MDL Discovery & SPDE–Matérn Sparse Graph Precision *(Geostatistics / SysID)* | SPDE $(\kappa^2-\Delta)^{\alpha/2}u=\mathcal{W} \implies$ sparse precision $Q=(\kappa^2 I+L)^T C^{-1}(\kappa^2 I+L)$; MDL penalizes spurious edges | Offline analysis of **Dec 13–14 run logs** (separating true architectural drivers from L4 jitter) & sparse codebase-graph smoothing | $N=1000$ nodes, avg deg $6$: `~48 KB` CSR sparse $Q$ (vs `4 MB` dense kernel) | Discrete code edits violate smooth ODE trajectories; under-sampled run logs yield non-identifiable graphs → require interventional pairs, not observational curves alone | **PR-Classic** (Lindgren et al. 2011, *JRSSB*) + **Prompt-Unverified**: *CADYT* (AAAI 2026), `2605.26759`, `2402.00849` — **GF** / marginal likelihood |

*(Note on `2610.14625`, `RSI-Compass 2612.18769`, `RSI-Drift 2612.21771`, `RSI-Index 2612.23623`: all are prompt-listed 2026 papers unverified in this session; no unconfirmed quantitative claims are drawn from them.)*

### Track G Supplement: Non-Gaussian Drop-Ins Where Pure Gaussians Break

* **Heavy tails (rare catastrophic bugs & breakthrough patches):** Replace Gaussian likelihood with Student-$t$ ($\nu \in [3, 5]$) or Cauchy/$\alpha$-stable jump proposals during meta-search so rare 1-in-50 failures aren't dismissed as `~0`-probability noise.
* **Sharp / sparse / discrete (Rust tokens, AST node types, exact ABI offsets):** Use Laplace ($\ell_1$) / generalized normal priors for sparse adapter deltas, Categorical/Dirichlet–Gaussian hybrids for discrete symbol tags, and keep `.handbook` ($E_{\text{hard}}=\infty$) strictly hard-clamped—never soften exact compiler invariants into Gaussians.
* **Non-Euclidean geometry (call graphs, AST nesting, modular byte math):** Hyperbolic (Poincaré / Lorentz) wrapped Gaussians compress exponentially branching trees/ASTs with far lower distortion than Euclidean embeddings; toroidal/von Mises distributions (`exp(κ cos(θ−μ))`) handle periodic byte-alignment constraints (`mod 8`, `mod 4096`) cleanly without artificial wrap discontinuities.
* **Non-parametric / random-feature bridges:** Random Fourier Features (Bochner's theorem) turn shift-invariant Gaussian kernels into fast `#![no_std]` dot products ($O(mD)$); Cubature/Unscented Kalman Filters evaluate nonlinear black-box verifier responses using $2d$ deterministic sigma points without needing gradients or Jacobians.

---

## 3. Five "Nobody Is Shipping This Yet" Wild-Bet Syntheses

### Wild Bet 1 — Anisotropic Causal Response Cards + Bures–Wasserstein Subspace Merging *(Track A + Track C)*

* **Math sketch:** Represent every confirmed KILL in `failure_wiki/` (from paired McNemar flips + `bisect_causal_flip`) not as an axis-aligned TOML box, but as an **anisotropic canonical causal response card** in merge-configuration space $\theta \in \mathbb{R}^p$ (concatenating per-layer-block scale, merge op embedding, and task-cluster affinity):



$$E_{\text{fail}}(\theta) = \sum_{c \in \text{KILL}} w_c \exp\!\left(-\tfrac{1}{2}(\theta - \theta_c)^T \Lambda_c (\theta - \theta_c)\right)$$



where $\Lambda_c$ aligns tightly along the **causal direction** discovered by comparing `champ` vs `cand` layer-block deltas (high precision along the layer group that actually flipped the bisect!). When proposing a new merge of two `.lobe` adapters $(A_1, B_1)$ and $(A_2, B_2)$, stop interpolating weights linearly ($\alpha \Delta W_1 + (1-\alpha)\Delta W_2$). Instead, compute the $W_2$ geodesic between their $r\times r$ low-rank output covariances ($G_i = B_i B_i^T + \epsilon I$ on a 24 GB L4 or CPU in $O(r^3)$), then take a Fisher-orthogonalized step projected away from $\nabla_\theta E_{\text{fail}}(\theta)$ whenever $E_{\text{fail}}(\theta) > \tau$.
* **Why standard LLM/RL loops miss it:** Scalar $\alpha$-grid search treats all layers equally and assumes interference is isotropic; discrete TOML exclusions only block exact box revisits without modeling the tilted ridge between SQL and matrix layer interactions.
* **Hardware fit:** $p \le 32$, $r \le 32 \implies$ `< 64 KB` RAM, runs in milliseconds on Apple Silicon CPU with zero A100 requirement.
* **How it fails if wrong:** With fewer than ~15–20 confirmed KILLs, fitting anisotropic $\Lambda_c$ overfits noise (collapsing to meaningless needle shapes); mitigate by starting isotropic/diagonal and shrinking toward identity until cluster recurrence count $\ge 5$ (using `pattern_id` lineage). Also: if SQL and matrix genuinely contend on the *same* rank-1 direction, $W_2$ merging will still drop score—at which point the router must fall back to **unfused SGMV routing** (Wild Bet 4).



### Wild Bet 2 — CI-GaBP + GM-PHD Multi-Hypothesis Filter + D-Optimal Epistemic Micro-Probing *(Track B + Track E + Track F)*

* **Math sketch:** Maintain a **GM-PHD intensity** $v(\phi) = \sum_{k=1}^{K} w_k (\eta_k, \Lambda_k)$ over latent hypothesis space $\phi$ (e.g., *missing capability*, *prompt-format drift*, *merge interference*, *L4 jitter*). Multiple imperfect signals—Stage-1 Student-$t$ surprise, `VLX-Decide` single-pass `noul` score, EGM energy gap, and sub-agent critiques—emit compact canonical packets $(\eta_s, \Lambda_s)$. Fuse independent verifiers (`rustc`, `QEMU`) additively; fuse correlated LLM/prompt evaluators via **Covariance Intersection** ($\omega \Lambda_1 + (1-\omega)\Lambda_2$) so echo chambers cannot inflate certainty. Before paying for Stage 2, pick the cheapest zero-side-effect micro-probe $p^*$ (`cargo check`, SQL `EXPLAIN`, 1-seed retry) maximizing expected **D-optimal precision gain**:



$$p^* = \arg\max_{p} \frac{\mathbb{E}\!\left[\Delta \log\det \Lambda_{\text{post}}(p)\right]}{\text{latency\_ms}(p)}$$


* **Why standard LLM/RL loops miss it:** Standard cascades compress uncertainty into one scalar confidence number (`pass_prob`), blindly escalating or staying silent. They cannot simultaneously represent *two active co-occurring root causes* (GM-PHD), prevent *correlated self-critique overconfidence* (CI), or price *information gain per millisecond* (Schur D-optimality).
* **Hardware fit:** $K \le 32, d \le 16 \implies$ `< 20 KB` static `#![no_std]` arena in Rust; deterministic `card_id`-ordered fusion guarantees identical outputs across replays.
* **How it fails if wrong:** Mis-specifying probe cost vs information-gain matrices turns active probing into useless overhead before Stage 2 runs anyway. If `cargo check` / `EXPLAIN` fails to separate real Stage-1 silent misses from passes (i.e., low mutual information), drop directly to Wild Bet 5 + inverse-cascade DPO.

### Wild Bet 3 — Complex Gabor-Phase FHRR + Runnalls-KL Sleep + Ornstein–Uhlenbeck Decay *(Track D + Track E)*

* **Math sketch:** Upgrade Soma's 16 KB HRR bank (real `4096 × f32` or `(16, 512) f16`) to **complex polar FHRR** (`4096 × f16` phases = **8 KB**!) where binding is phase addition $\theta_a + \theta_b \pmod{2\pi}$ (zero norm decay across hops, no FFTs), and optionally attach a Gabor rhythm envelope $e^{-(t-t_0)^2/2\sigma_t^2}e^{i(\omega t + \phi)}$ aligned to recurring cycles (nightly builds, CI ticks, weekly sprints). Alongside the raw bank, store an episodic **Gaussian card index** ($\mu_i, \text{diag}+\text{rank-4}\ \Lambda_i, t_i, d_i, \gamma_i$):


* On wake reads, apply closed-form **Ornstein–Uhlenbeck decay** lazily (zero background GC threads, no binary TTLs).
* During `sleep_dream_cycle.py`, run **Runnalls KL GMR** to merge redundant episodic cards into sharp principle cards while quarantining any pair whose merge bound $B(i,j) > \tau_{\text{surprise}}$ as an intact exception card.


* **Why standard LLM/RL loops miss it:** Vector DBs store isolated flat points with binary expiry—unable to merge 200 duplicate "user prefers `#![no_std]`" logs analytically while preserving the 1 outlier exception where `alloc` is required, or surface recurring cyclic context via phase resonance.
* **Hardware fit:** `8 KB` FHRR fits inside a quarter of one Apple Silicon L1D cache slice; OU decay is `3` FLOPs/dim; Runnalls runs offline in seconds during Sleep.
* **How it fails if wrong:** FHRR faces the same asymptotic $\sqrt{D/N}$ superposition crosstalk limit as real HRR (it buys exact unitary multi-hop binding and 2× storage density, **not** infinite capacity); if `f16` phase quantization injects rounding noise on 1,500+ triples, keep `u16` fixed-point angles (`0..65535 ↔ [0, 2π)`), which actually give uniform angular precision and exact wraparound with integer `wrapping_add`!

### Wild Bet 4 — Temporally Centered Anisotropic CF Transport (`SIGReg++`) + 528-Byte SG Lobe Routers *(Track D + 360°-JEPA)*

* **Math sketch:** Combine `360°-JEPA`'s visible-state cross-frame transport finding with an anisotropic, temporally centered **Epps–Pulley CF loss** in `rs_jepa.py`: given a noisy/rephrased prompt $x'$ and its canonical AST/SQL form $x$, pull the empirical characteristic function of sliced, centered mid-layer trajectories $Z_b(\tau) = a_m^T (h_b'(\tau) - \bar{h}'(\tau))$ onto the frozen teacher's empirical CF of $h(\tau)$ *and* constrain target covariance to a block-structured anisotropic prior $\Sigma_{\text{task}}$ (one subspace per skill domain) instead of an isotropic ball. Then attach **4 Spherical Gaussian lobes** (`a exp(λ(μ^T ĥ − 1))`) in a 64D projected `h_mid` subspace to each `.lobe` cartridge (**~528 bytes/cartridge** in `f16`). At inference, select the top-2 unfused `.lobe` adapters via closed-form SG evaluation in microseconds—skipping scalar weight merging completely.


* **Why standard LLM/RL loops miss it:** Isotropic regularization wastes representation capacity erasing domain geometry that makes skills separable; dense learned routers overfit to seen tasks and require retraining on every new cartridge. SG lobes let new `.lobe` skills drop in training-free by fitting 1–4 vMF directions over positive task `h_mid` vectors.
* **Hardware fit:** CF loss needs zero $O(B^2)$ Gram matrix and fits cleanly inside <10 GB VRAM on a 24 GB L4 (similar regime to 360°-JEPA's 1.2–1.5 GPU-hr pass); SG routing adds `< 0.05 ms` overhead on CPU or Metal.


* **How it fails if wrong:** On closely related domains (e.g., SQL schema migration vs SQL aggregation), `h_mid` directions overlap heavily and 64D projection loses subtle lexical cues; test 64D vs 256D and compare directly against simple `mean-pooled` cosine prototypes (anti-inflation null baseline!).

### Wild Bet 5 — Heavy-Tail Student-$t$ Escalation + DPP-Curated Prefix-Shared Bo4 *(Track G + L4 24 GB)*

* **Math sketch:** Exploit L4 memory-bandwidth saturation: running 4 prefix-shared KV branches costs far less than 4× batch-1 latency (estimated ~1.25–1.4× in `[cite: 2]`). First, gate escalation using a **Student-$t$ ($\nu=4$) Wilson–Hilferty normalized surprise** over the Stage-1 draft's `h_mid` trajectory + logit-lens margin, specifically catching *overconfident out-of-distribution* drafts that Gaussian/softmax thresholds miss. Once escalated, draw $N=16$ short prefix branches (first 8–16 tokens or 1 AST statement) in one batched pass, tap their `h_mid` states, build the tiny `16 × 16` L-ensemble $L_{ij} = q_i \exp(-\tfrac{1}{2} d_M^2(\hat{h}_i, \hat{h}_j)) q_j$ (`1 KB`), and run greedy **DPP MAP selection** ($O(k^2 N)$, microseconds) to pick the $k=4$ maximally diverse-yet-viable continuations to finish decoding and verify.
* **Why standard LLM/RL loops miss it:** Temperature-sampled Bo4 routinely wastes 2–3 of 4 slots on syntactically identical paraphrases of the *same* wrong algorithm; uniform softmax thresholds drop rare heavy-tail bugs into silent Stage-1 failure.
* **Hardware fit:** Runs natively on a **single 24 GB L4** with zero A100 and zero teacher checkpoint in VRAM; `16×16` Cholesky fits in 4 cache lines.
* **How it fails if wrong:** If `h_mid` similarity after 8–16 tokens does not correlate with semantic algorithm divergence (e.g., candidates diverge only at line 20 of SQL/Rust code), DPP picks superficial formatting variants instead of distinct algorithms; test early-branch diversity *after* the first structural delimiter (`WHERE`/`JOIN`/`match`/`impl`) rather than fixed token count.

---

## 4. Top 3 Weekend Falsifiable Micro-Experiments (Mac / Single L4 Ready)

All three follow Soma's paired Canary + Frontier Diff-Set discipline (fixing the `86.7%` false-KILL trap from naive `regressions == 0` under 2% L4 jitter) and avoid any A100 dependency.

### Experiment 1 — Student-$t$ Normalized Mahalanobis + SG/GMM Prototype Gate for Stage-1 → Stage-2 Routing

* **File / Module Hook:** `packages/soma-harness/shadow_gate.py` + side-track script `packages/mlx-recover/src/mlx_recover/lejepa_distill.py` behind an isolated feature flag `--route-gate {entropy,gauss_dM,student_t_wh,pooled_gmm}` (zero changes to Stage-1 weights or `LobePager`).


* **Hypothesis:** Silent Stage-1 confident misses (the 93 misses / 72 Stage-2 rescues referenced in Wave 348/349) exhibit elevated heavy-tail Mahalanobis shift on `h_mid` even when softmax entropy is low; scoring Wilson–Hilferty normalized Student-$t$ ($\nu=4$) surprise against a `diag + rank-8` precision card fit on verified Stage-1 passes improves escalation AUROC and rescues net cascade accuracy at equal Stage-2 call budget.


* **Null Baseline:** (a) Existing softmax/logit-lens entropy threshold, and (b) isotropic/Euclidean distance to mean `h_mid` (checks against magic-word inflation).
* **Dataset / Task Split:** Fit precision card *strictly* on Stage-1 verified-pass subset (k-fold out-of-fold, no leakage); evaluate on the `~35`-task Deterministic Canary Lockset + `~85`-task Frontier Diff-Set plus held-out `base vs. near` transfer split drawn from the 448-task suite (tagging the 21 double-failures separately so oracle ceiling is explicit).


* **Hardware / Time Budget:** Single **24 GB Colab L4** (or 16 GB Mac if cached `h_mid` tensors are exported once): **~25–45 min** total (1 forward cache dump + offline CPU sweep across 5 seeds / 5 folds).
* **Hard KEEP / KILL Threshold:**
* **KEEP:** At matched Stage-2 escalation rate ($\pm 2\%$), AUROC lift **$\ge +0.05$** over *both* baselines with **95% paired bootstrap CI lower bound $> 0$**, AND **+4 or more net paired task wins** on the 448-task cascade (exact one-sided McNemar $p \le 0.05$ on discordant flips) with 0 confirmed Canary drops (2-of-3 retry).
* **KILL:** CI crosses 0, Student-$t$ fails to beat plain Euclidean distance by $\ge +0.02$ AUROC, or routing adds $> 0.5\text{ ms}$/task latency overhead.



### Experiment 2 — Rank-$r$ Fisher-Orthogonal / $W_2$-Style Merge vs. Scalar $\alpha$-Blend (No A100)

* **File / Module Hook:** Isolated side-track script `packages/soma-harness/soma/merge_geom_bench.py` (inferred new file—read-only session couldn't verify existing merge script path) consuming two existing unfused QLoRA `.lobe` adapters (e.g., `v4.15` base + SQL adapter, or two synthetic Rust/SQL LoRAs on Qwen3-0.6B/1.7B).
* **Hypothesis:** Scalar $\alpha$-blending causes destructive interference (~5 pt Stage-1 drop reported in Wave 348) because task updates collide on high-curvature input directions. Projecting the incoming adapter update into the regularized nullspace of the champion's input covariance (`(A_champ + λI)^{-1}`, rank-16/32 factor) **or** interpolating factor covariances via Log-Euclidean / $W_2$ geodesics preserves Stage-1 base accuracy while keeping SQL near-transfer gains.


* **Null Baseline:** (a) Global scalar $\alpha$-sweep ($\alpha \in \{0.2, 0.4, 0.6, 0.8\}$), (b) simple sign-agreement TIES / WiSE-FT baseline, and (c) **unfused dual-adapter routing** oracle (measures upper bound if we skip merging altogether!).
* **Dataset / Task Split:** `~35`-task Canary Lockset (core Stage-1 tasks) + `~85`-task Frontier Diff-Set stratified into *Base* (non-SQL) vs. *Near* (SQL/matrix) transfer; deterministic seed 42 + pinned batch shapes (plus 2-of-3 retry on Canary drops).


* **Hardware / Time Budget:** **16 GB Apple Silicon Mac** (or single 24 GB L4 for Qwen3-1.7B/3B): **~15–30 min** (1 activation-stats pass + matrix-algebra merges in seconds + paired eval).
* **Hard KEEP / KILL Threshold:**
* **KEEP:** Recover **$\ge 80\%$** of the scalar-$\alpha$ Stage-1 regression (e.g., restore at least 4 of 5 lost points) while retaining **$\ge 80\%$** of the standalone SQL adapter gain, with paired discordant McNemar $p \le 0.05$ vs best scalar $\alpha$ and mean $\Delta\text{LP} \ge +0.10$ on Canary tasks.
* **KILL:** Fails to beat best scalar $\alpha$ outside bootstrap noise, OR unfused 2-adapter routing beats all merged variants by $\ge +3$ tasks at $< 1.15\times$ latency (meaning **stop merging weights and ship SG routing instead**).



### Experiment 3 — Runnalls KL GMR + OU Epistemic Decay vs. Flat TTL / Weight Fine-Tuning in `soma learn`

* **File / Module Hook:** Isolated side-track behind `--memory-mode {weights,flat_ttl,gmr_ou}` alongside `packages/soma-harness/soma/holographic_code.py` and the `soma learn` Qwen3-0.6B harness (plus a pure `#![no_std]` Rust unit-test crate prototype for `LowRankCard` math verification).


* **Hypothesis:** Moving new facts/traces into `diag + rank-4` Gaussian response cards with Runnalls KL consolidation (merging redundant paraphrases while quarantining outlier contradictions via $B(i,j)$ threshold) and OU precision decay eliminates the general-knowledge regression (`35/40 → 29/40`) while beating flat cosine RAG + binary TTL on a mixed invariant-vs-stale fact stream.


* **Null Baseline:** (a) Existing `soma learn` weight-update path (`6/6` facts, `29/40` general), and (b) flat vector lookup + fixed `expires_at` TTL.
* **Dataset / Task Split:** Existing Qwen3-0.6B `6` reworded facts + `40` general-knowledge check + synthetic 500-episode stream (200 paraphrases of 20 invariants + 280 ephemeral build-state alerts + 20 deliberate contradictory outliers) split 50/50 train/eval across 3 deterministic shuffles.


* **Hardware / Time Budget:** **16 GB Apple Silicon Mac (CPU + optional Metal):** **~20–40 min**.
* **Hard KEEP / KILL Threshold:**
* **KEEP:** `6/6` reworded facts retained AND **$\ge 35/40$** general knowledge (0 regression), **$\ge 10\times$** card-count compression on redundant paraphrases, **$\ge 90\%$** outlier contradiction quarantine recall, and **$\ge +10\%$** F1 on stale-vs-invariant retrieval vs best fixed TTL across all 3 shuffles.
* **KILL:** Fails to outperform tuned flat TTL by $\ge +5\%$ F1, drops outlier recall below `75%`, or breaks deterministic replay hash across two identical Rust runs.



### Practical Audit of the `#![no_std]` `LowRankCard<D, R>` Blueprint

Before shipping the Rust snippet from the draft prompt into `crates/soma-core/`, patch four concrete hazards:

1. **Stack footprint:** At `D=1024, R=8`, `LowRankCard` is `40 KB + 16 B` (`~10,244` floats). Passing it by value or allocating arrays on a `#![no_std]` thread stack risks stack overflow; store cards in a fixed `#[repr(C)]` `mmap` arena and pass `&` / `&mut` references only.
2. **Woodbury invertibility:** Keeping `diag_prec[i] = 0.0` ("don't care") works for `fuse_diag_independent` and `quad_form`, **not** for Woodbury inversion ($\Sigma = \Lambda^{-1}$), which divides by `d_i`. Clamp `d_i.max(EPS)` (e.g., `1e-5`) strictly inside the solve/log-det path without mutating the stored precision.
3. **Low-rank fusion overflow:** `fuse_diag_independent` leaves `low_rank` untouched; fusing two *full* `LowRankCard`s yields rank `2R`. Re-compress via thin QR + `2R × 2R` symmetric eigendecomposition keeping the **top-$R$** eigenpairs—dropping the smallest PSD terms reduces $\Lambda$ in Löwner order ($\Lambda_{\text{trunc}} \preceq \Lambda_{\text{full}} \implies \Sigma_{\text{trunc}} \succeq \Sigma_{\text{full}}$), guaranteeing conservative (never overconfident) uncertainty!
4. **Deterministic BLAKE3 lineage:** Sort incoming cards by `card_id` prior to floating-point accumulation (`f32` addition is non-associative), and replace raw `d_M^2` thresholds with Wilson–Hilferty `z` or Student-$t$ $\log p_t$.

---

## 5. "Dead Ends / Do Not Chase" List

1. **Full $D \times D$ Covariance & Exact Cholesky at $D = 1024\text{–}4096$:** Storing symmetric `f32` covariance takes **`2.10 MB`** (`D=1024`, `524,800` floats) to **`33.56 MB`** (`D=4096`, `8,390,656` floats) *per card* with $O(D^3)$ solves (~`0.3–23 G` ops for one Cholesky at `1024–4096`). Worse, `f16`/`f32` rounding routinely breaks positive-definiteness during rank-1 downdates. Stay in `diag + rank-r` ($r \le 8$) or projected `d=32–128` subspaces.
2. **Naive Loopy GaBP / Local Predictive Coding on Deep Cyclic Graphs:** Dense or strongly negatively coupled cycles oscillate and diverge without walk-summability ($\rho(|R|)<1$) and damping. Moreover, Soma's **own Round 10 negative receipt** showed local PC-ALM learning on the tree EGM collapsed unseen nesting depth from **`85% → 46%`** at **~17× wall-clock cost**. Keep canonical message passing for shallow typed constraint buses and sensor fusion—not deep structural representation learning.


3. **Pure Gaussian Modeling of Discrete AST Symbols, Exact Registers, or Compiler Codes:** Exact ABI offsets, borrow-checker lifetimes, and `mod 8` alignments are multimodal, discrete, sparse, or periodic—smoothing them into Euclidean Gaussians hallucinates illegal midpoints (e.g., midpoint of enum variants `0` and `2`). Keep `.handbook` ($E_{\text{hard}} = \infty$) hard-clamped and use Categorical/von Mises/hyperbolic hybrids where needed.


4. **Unnormalized Mahalanobis Thresholds & Raw Additive Swarm Fusion:** For a true $D$-dim standard Gaussian, $\mathbb{E}[d_M^2] = D$ (not `1`), so a hand-tuned threshold like `d_M > 3` fires near-permanently or never when `D` changes. Likewise, adding $\Lambda_1 + \Lambda_2$ across two agents that both read the same repo/prompt double-counts evidence into runaway false certainty. Always normalize (Wilson–Hilferty / $\log p_t$) and fuse correlated sources via Covariance Intersection.
5. **Cross-Checkpoint KV-Cache Sharing & Gaussian Splatting of *Hot* Exact Tokens:** K/V tensors computed by champion weights are mathematically invalid for candidate weights, and splatting active code tokens blurs exact variable names/IDs that attention must retrieve razor-sharp. Reserve KV-splatting strictly for *cold topical background spans* (with BLAKE3 `SpanArchive` fallback for exact identifiers), and share *Spine weights via SGMV batching*—never KV caches across different checkpoints.


6. **Persistent Asynchronous GPU GaBP Kernels on Apple Silicon Metal:** Spinning indefinitely in a Metal compute shader waiting for neighbor messages triggers macOS GPU command-buffer watchdogs and destabilizes unified memory. Execute small canonical GaBP passes synchronously on `#![no_std]` CPU (cache-line friendly, microsecond scale) or as bounded fixed-iteration Metal dispatches.
7. **Surfacing `failure_wiki/` Gaussian Exclusion Cards Inside Live `LobePager` Prompts:** Even though continuous causal response cards belong in `failure_wiki/`, the WikiSkill ablation documented in the pack showed surfacing wiki notes inside live runtime context *lowered* skill quality (**`63.7% → 60.9%`**) because the model leans on hints instead of executing the skill. Keep response cards strictly offline inside the Proposer and `SleepGate`.


8. **Chasing Scalar $\alpha$-Merges or Pure Isotropic `SIGReg` as an Interference Cure:** Neither gives orthogonal subspace separation; repeating global scalar sweeps wastes L4 time on `v4.16`-style `352/448` regressions and erases task-direction structure needed for routing.



---

*Next highest-leverage step when local repo access is available:* run the Experiment 1 & 2 side-tracks against the pushed issue #70 logs (`v4.12` / `v4.15` / `v4.16` task IDs and exact `egm/holographic_scale.py` dtype check to resolve the `4096 × f32` vs `(16, 512) f16` drift), and verify the prompt-listed 2025–2026 preprints (`2610.02126`, `2601.12816`, `2607.26924`, `9Urq3VymML`, `2612.*`) directly before adopting any hyperparameter claims from them.

---

## 6. DSH local verification and corrections (2026-12-19)

**Scope of this check.** I inspected the local workspace `/Users/xmacbookm5/Projects/soma`, using the integrated Soma worktree `integration-all-upgrades` at commit `1843425` (`docs(integration): record owner-approved publication and final Step 0`), plus the root-level `docs/` and `notebook/` files. I did not run any experiment. A network spot-check found live pages/records for [Local Support Learning](https://arxiv.org/abs/2610.02126), [FOPNG](https://arxiv.org/abs/2601.12816), and [Causal Field Theory](https://openreview.net/forum?id=9Urq3VymML); I did not read their full papers or adopt any hyperparameter claim from them. The other future-dated citations remain unverified.

### 6.1 Confirmed local source facts

* **The holographic dtype/shape drift is real.** `egm/egm/holographic_scale.py:62-65` defaults to `n_buckets=16`, `sub_dim=512`, `storage_dtype="float16"`; the benchmark table at `README.md:183` reports `(16, 512) float16`; while the diagram at `README.md:60` and specification table at `README.md:125` describe `4096 × float32` (`16,384 B`). These are two different 16 KB layouts, not one implementation detail. The report should not attribute the `97.67%`/`609.5×` receipt to the `4096 × float32` layout without checking the run configuration.
* **The Fnords perplexity drift is real and has context.** `packages/mlx-recover/README.md:61-69` (Qwen3-1.7B, `1008 MB`, `uniform 4-bit + DWQ + LoRA`) reports `1.004×`; `README.md:188` reports `1.002×` for the label `4-bit + DWQ + unfused LoRA` (`1008 MB`, 39 min). They may be different receipts/settings, but the two tables should be reconciled to run IDs and calibration splits before using either number as a baseline.
* **Two source paths in the prose are shortened.** From the repo root the file is `egm/egm/holographic_scale.py`, not `egm/holographic_scale.py` (the README's link *text* drops the first `egm/`). The same nesting applies to `egm/egm/mlx_egm_kernel.py` and `egm/egm/holographic_multihop.py`.
* **The runtime-module inventory is mostly present, but `failure_wiki.rs` is not.** `crates/soma-core/src/lib.rs:26` does use `#![cfg_attr(not(feature = "std"), no_std)]`; `crates/soma-runtime/src/continuum_memory.rs`, `span_archive.rs`, `engram.rs`, and `reality_verifiers.rs` exist, as does `crates/soma-core/src/backend.rs`. I found no `failure_wiki.rs` under `crates/` in this worktree. The `failure_wiki/0.1` material therefore remains a design/issue-level claim, not a verified runtime module.
* **The cascade counts are not in the checked-in Markdown.** I did not find the `93` Stage-1 misses, `21` double failures, `v4.16` `352/448`, or the `86.7%` false-KILL derivation in tracked documentation. Those may live in GitHub issue #70 or run artifacts outside this checkout; they should be pinned to exact files/runs before any KEEP/KILL threshold is written from them.

### 6.2 Correctness notes to apply before implementation

1. **Bures–Wasserstein, scalar case.** For covariances the geodesic is  
   $\Sigma_t=((1-t)I+tT)\Sigma_0((1-t)I+tT)$ with  
   $T=\Sigma_0^{-1/2}(\Sigma_0^{1/2}\Sigma_1\Sigma_0^{1/2})^{1/2}\Sigma_0^{-1/2}$.  
   In 1-D this is $\Sigma_t=((1-t)\sigma_0+t\sigma_1)^2$: linear in **standard deviations**, not in variances. The report's “diagonal special case” line is correct only if its $\sigma$ is read as a standard deviation.
2. **“$r\times r$ output covariance” for LoRA is not generally well-defined.** With $\Delta W=BA$, $B\in\mathbb{R}^{d_{\text{out}}\times r}$ and $A\in\mathbb{R}^{r\times d_{\text{in}}}$, $BB^T$ is $d_{\text{out}}\times d_{\text{out}}$, while $B^TB$ is $r\times r$ but changes under the reparameterization $B\mapsto BQ,\ A\mapsto Q^{-1}A$. Do not feed $B^TB$ into a $W_2$ merge and call it basis-invariant. Use an explicitly fixed projected output basis, compare singular values/subspace angles, or operate on the matching KFAC factor bases; this blocks applying the proposed $r\times r$ $W_2$ merge to arbitrary adapters as written.
3. **Wilson–Hilferty is a calibration aid, not a p-value.** The cube-root transform is for $\chi^2_D/D$ under an exact normal with **known** mean and covariance. Fitting the mean/precision card on data—even out-of-fold only partially—changes the null. Use held-out empirical/conformal calibration or a Hotelling-$T^2$/empirical null; do not report the WH $z$ as a calibrated probability.
4. **DPP “greedy MAP” is a greedy approximation.** Cardinality-constrained exact MAP for a general DPP is NP-hard. The report's $O(k^2N)$ greedy objective is a reasonable heuristic, not exact MAP; say so and keep a diversity-free baseline.
5. **Runnalls $B(i,j)$ is a KL-based merge cost in nats (a bound for the moment-matched merge), not a calibrated outlier probability.** A threshold of the form $B>\tau_{\text{surprise}}$ must be empirically calibrated on the stream. A high merge cost means “these components differ,” which may be useful for quarantine, but it is not a hypothesis test.
6. **Woodbury at zero diagonal.** Clamping $d_i\ge\varepsilon$ only inside the solve silently changes the represented Gaussian. If a precision card has “don't care” directions, define a prior floor or use a pseudo-inverse/truncated solve; the stored card and the queried card must describe the same distribution. Keep the clamp explicit and covered by a unit test.
7. **Phase quantization.** If FHRR phases are adopted, store integer angles (`u16`, wrapping add) from the start. Storing `f16` radians and later “fixing” them with a mapping cannot recover the angular resolution lost at $\pm\pi$.

### 6.3 Bottom line

The report is a useful menu of hypotheses, but it is not a receipt-backed plan. The two source drifts it flagged are genuine and remain unresolved; its W2/LoRA representation and WH-as-p-value suggestions need correction before they can become experiment code. The smallest defensible next step is still Experiment 1 (OOF calibrated escalation gate) and the cheap activation/gradient statistics for a null-space baseline—not the full five-bet architecture.
