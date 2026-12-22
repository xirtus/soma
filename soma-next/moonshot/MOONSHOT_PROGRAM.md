# MOONSHOT_PROGRAM.md — Soma-Next Karpathy Autoresearch Charter

## Mission
Break out of incremental single-model optimization and discover **10×–100× paradigm-shifting breakthroughs** across:
1. **M1 — Cross-Family 16-Byte Skill Beaming ("AI POSIX" $\mathcal{Z}_{\text{soma}}$):** Translate a 16-byte spectral `.craft` skill learned by one model family (e.g., `Qwen2.5-Coder-1.5B`) directly into a **completely different model family** (e.g., `Granite-3.1-1B-MoE`, `TinyLlama-1.1B` / `Llama-3.2`, `Qwen3`) via a SIGReg-aligned canonical state bus with **0 target-family training data**.
2. **M2 — Zero-Step Doc-to-16-Bytes Compiler + Zero-English Multi-Agent Telepathy:** Compile a domain/bug context into 8–12 spectral scalars in `<5 ms` (0 gradient steps), then have two agents solve coding bugs using **0 English prose tokens** (only `16B Spectral Coords + Typed EGM Constraint Graph + 4B Scalar Energy + Latent State`).
3. **M3 — 20-Gen Active LLM-JEPA Living Spine + Wildcard Optimizer Arena:** Evolve the `2.544 bpp` Living Spine with joint `L_CE + λ L_JEPA + γ L_SIGReg` + `<15 ms` latent imagination + non-AdamW/non-backprop local updates (**Muon-EqProp**, **Energy-Gated Batch Skipping**, **Silent-DOF Local Sleep**).

---

## Ironclad Operating Contract

### 1. Frozen Evaluator, Single Mutable Experiment
- **`eval_gate.py` is READ-ONLY (FROZEN).** It provides the deterministic Rust/systems task corpus, held-out PPL & verifier scoring, wall-clock timer, CU cost calculator, and `experiment_ledger.jsonl` writer.
- **`experiment.py` is the ONLY mutable file** during an autoresearch mutation cycle.
- Every Colab dispatch has a **hard 5-minute (`300s`) wall-clock timeout** and a `trap EXIT` guaranteed `~/.local/bin/colab stop` auto-teardown so idle GPUs **never** burn Compute Units.

### 2. The 50% Wild-Bet Quota
- **At least 50% of all runs MUST be `bet_type: "WILD_STRUCTURAL"`** — radical architectural, representation, or cross-paradigm mutations (e.g., killing English tokens, swapping attention for linear SSMs, cross-family Procrustes/SIGReg beaming, non-backprop Muon-EqProp, autonomous EGM factor spawning).
- **At most 50% of runs may be `bet_type: "REFINEMENT"`** (hyperparameters, LR, rank, batch size).
- `eval_gate.py` checks `experiment_ledger.jsonl` and enforces the quota: if the last run was `REFINEMENT` and wild-bet ratio `< 0.50`, the next run MUST be `WILD_STRUCTURAL`.

### 3. Eval-Points per Compute Unit + Ledger Memory
Every run appends exactly one JSON line to `experiment_ledger.jsonl`:
```json
{
  "run_id": "m1_r001",
  "timestamp_utc": "2026-12-12T17:15:00Z",
  "moonshot": "M1",
  "bet_type": "WILD_STRUCTURAL",
  "hypothesis": "...",
  "mutation_summary": "...",
  "hardware": "Colab-T4 | Colab-L4 | M5-Metal",
  "baseline_score": 0.0,
  "new_score": 0.0,
  "eval_points_delta": 0.0,
  "wall_clock_s": 0.0,
  "cu_cost": 0.0,
  "eval_points_per_cu": 0.0,
  "verdict": "KEEP | KILL",
  "raw_metrics": {}
}
```
- **KEEP** iff `new_score > best_prior_score_for_moonshot` AND `wall_clock_s <= 300.0` AND no NaN/collapse.
- **KILL** otherwise (revert `experiment.py` to the last `KEEP` snapshot).
- Before proposing run `#N+1`, read the last 20 lines of `experiment_ledger.jsonl` and explicitly attack the largest remaining bottleneck or fuse two prior `KEEP` winners.
