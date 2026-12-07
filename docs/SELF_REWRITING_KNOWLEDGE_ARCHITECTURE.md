# Integrating Self-Rewriting (`arXiv:2611.21885`) & Factored Knowledge Representation into `.soma` and `fnords`

> **Sources:**
> - Fan et al. (Nov 2026), *"Language Models Can Rewrite Their Own Weights"* (`arXiv:2611.21885`, [project page](https://www.jiajunfan.com/projects/self-rewriting/))
> - Sean Pedersen (Dec 2026), *"Knowledge Representation"* ([blog post](https://seanpedersen.github.io/posts/knowledge-representation/))

---

## 1. Architectural Synthesis: Why These Two Ideas Complete `.soma`

`.soma` already separates a living AI organism into four unified-memory tiers on Apple Silicon (`manifest.toml` epoch pointer + 1ms atomic rollback):

```mermaid
flowchart TB
  subgraph T3["Tier 3: Live Plasticity (rw)"]
    P["Titans Fast-Weight Scratchpad & Surprise Replay"]
  end

  subgraph T2["Tier 2: Hot-Swappable Organs (rw, reversible)"]
    FACT["Fact Organs (.organ)<br/>Holographic VSA Triples<br/>(16 KB, 609.5x density, 0 interference)"]
    LIQ["Liquid Organs (.craft)<br/>Gradient-Free ΔW Patches<br/>(2611.21885 Weight Surgeon)"]
    PK["Plato's Key (.platos_key)<br/>Cross-Spine Linear / Procrustes Translator<br/>(0.6B <-> 1.7B <-> 27B/Kimi)"]
  end

  subgraph T1["Tier 1: World-Model Critic & Geometry Gate (ro)"]
    JEPA["RSI-JEPA Predictor<br/>(Propose -> Predict -> Select)"]
    UFO["Knowledge Geometry Gate<br/>UFO Compressibility + Fisher Nullspace Mask"]
  end

  subgraph T0["Tier 0: Immutable Spine (ro, BLAKE3)"]
    SPINE["Frozen MLX Weights (Qwen3 / Kimi / Fnords)<br/>Never mutated directly; 1ms rollback"]
  end

  T3 --> T2
  T2 --> T1
  T1 --> T0
  LIQ -. "h_mid capture (mlx_hooks)" .-> SPINE
  PK -. "zero-retrain migration" .-> LIQ
  PK -. "zero-retrain migration" .-> FACT
```

### The Core Insight
1. **Separate Facts from Liquid Knowledge:** Static factual knowledge never touches dense LLM weights — it lives in **Holographic VSA `.organ` files** (`holographic_scale.py`, `holographic_code.py`), which are atomic, editable, and suffer zero catastrophic forgetting. Dense weight deltas (`.craft` organs) are reserved strictly for **liquid / procedural knowledge** (loop breaking, reasoning trajectories, coding habits).
2. **Gradient-Free Self-Rewriting Without Self-Lobotomy:** `arXiv:2611.21885` shows a model can diagnose its own hidden-state failures and edit its weights directly with Python — no gradients, no training cluster, and **zero extra inference tokens**. However, raw weight edits broke smaller models (2B–9B). In `.soma`, **Tier 0 stays immutable**, and every surgical weight edit $\Delta W$ is applied as a **reversible Tier 2 `.craft` overlay** with **1ms rollback**.
3. **Pre-Eval Collateral-Damage Bounding (Answering Pedersen's WSP Open Question):** Before spending real verifier cycles on a candidate weight edit $\Delta W$:
   - **Diagonal Fisher / Activation-Sensitivity Nullspace Projection** strips components of $\Delta W$ that would disturb high-sensitivity directions on unrelated reference prompts.
   - **UFO Compressibility & Effective-Rank Scoring** prefers unified, factored, low-entanglement deltas over brittle, fractured patches.
   - **Tier 1 RSI-JEPA** (`rs_jepa.py` / `rsi_anything.py`) forecasts the latent outcome of $\Delta W$ in milliseconds so only top-K edits consume real execution budget.
4. **Zero-Retrain Spine Upgrades via Plato's Key:** When upgrading a `.soma` organism from a smaller fnords Spine (`Qwen3-0.6B-4bit-fnords`) to a larger Spine (`Qwen3-1.7B-4bit-fnords` or an M5 Ultra `27B+` / `Kimi` Spine), **Plato's Key** fits a lightweight orthogonal Procrustes / ridge alignment matrix $P_{\text{align}}$ on shared anchor prompts so existing JEPA, Holographic, and steering organs migrate immediately without re-earning them.

---

## 2. How It Integrates with `fnords` & `.soma` Workflows

### The 4-Step Reversible Self-Rewriting Loop (`soma/weight_surgeon.py`)
1. **Answer:** Run practice/eval tasks on the active MLX fnords Spine (`Qwen3-0.6B-4bit-fnords`, `Qwen3-1.7B-4bit-fnords`, or 27B+ on M5 Ultra).
2. **Read Hidden States:** Capture per-layer `h_mid` activation trajectories via `soma/mlx_hooks.py`, contrasting passing completions against failure modes (e.g., repetition loops or truncated reasoning).
3. **Synthesize Surgical $\Delta W$:**
   - **Local 27B+ Spine:** Runs the `freehand.py` minimal Bash + `transcript.json` loop strictly on itself (true zero-teacher self-rewriting).
   - **Small Local Spine (0.6B–9B):** Computes a spectral contrast direction ($\mu_{\text{pass}} - \mu_{\text{fail}}$) locally or escalates the hidden-state diagnostics to a frontier surgeon via `anthropic_bridge.py` (`$200/mo` Claude API).
4. **Gate, Overlay & Crystallize:**
   - Project $\Delta W$ through `FisherSensitivityMask` (`knowledge_geometry.py`) to keep unrelated skills untouched.
   - Score disentanglement with `ufo_compressibility_score` and latent outcome with `RS-JEPA`.
   - Apply $\Delta W$ as a reversible Tier 2 `.craft` overlay, verify against real test cases, and either **lock in** (`manifest.toml` epoch advance) or **roll back in 1ms**.

---

## 3. Parallel Fan-Out Execution Manifest

Three strictly isolated tracks dispatched concurrently to `flash` agents inside `/Users/xmacbookm5/Projects/soma/macq-src`:

| Track | Agent Role | Owned Files (Zero Collision) | Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| **Track A** | Knowledge Geometry Engineer | `packages/soma-harness/soma/knowledge_geometry.py`<br/>`packages/soma-harness/tests/test_knowledge_geometry.py` | UFO compressibility & effective-rank scorer, diagonal Fisher sensitivity mask, nullspace $\Delta W$ projector reducing collateral drift on protected activations; all unit tests pass. |
| **Track B** | Self-Rewriting Weight Surgeon | `packages/soma-harness/soma/weight_surgeon.py`<br/>`packages/soma-harness/tests/test_weight_surgeon.py` | Full 4-step MLX self-rewriting loop (`Answer -> Inspect h_mid -> Synthesize ΔW -> Gate & Reversible .craft Overlay`), 1ms rollback preserving immutable Tier 0 hash, live test on `Qwen3-0.6B-4bit-fnords` (auto-skipping in CI when weights absent). |
| **Track C** | Plato's Key Alignment Engineer | `packages/soma-harness/soma/platos_key.py`<br/>`packages/soma-harness/tests/test_platos_key.py` | Orthogonal Procrustes + ridge alignment $P_{\text{align}}$ with safetensors serialization, cosine-fidelity validation, and live cross-spine alignment test between `Qwen3-0.6B-4bit-fnords` and `Qwen3-1.7B-4bit-fnords`. |
