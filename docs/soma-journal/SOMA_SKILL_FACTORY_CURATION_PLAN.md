# Soma Skill-Factory & Data Curation Blueprint

**Date:** 2026-12-14  
**Scope:** Local `/Users/xmacbookm5/Projects` Ecosystem Audit · High-Signal HuggingFace Curation Matrix · Dedicated Frontier Teacher Prompt Packs (**Astra**, **Fable**, **Opus**, **Neon**) · Top-20 General-User Apple M5 Skill Library Roadmap  
**Companion Tool:** [`soma-next/moonshot/curate_skill_factory.py`](../../soma-next/moonshot/curate_skill_factory.py)  
**Verified Foundation:** 64 KEEP breakthroughs on NVIDIA A100-80GB + Apple M5 Pure Rust

---

## Executive Physics: Why Soma Needs 16–64 Golden Pairs, Not Million-Row Dumps

Traditional LLM post-training throws 100k–10M noisy rows at full-parameter SFT and prays for generalization. Project Soma's verified moonshot ledger proved a fundamentally different scaling law:

| Breakthrough | Verified Result | Operational Implication for Data Curation |
|---|---|---|
| **`MB-112` (Curiosity Saturation)** | **6 verified examples** saturate a Rank-4 `124 KB` `.soma_cart` (`58.3% → 100.0%` unseen, `-0.02%` core PPL drift) | Stop scraping giant dumps. Curate **16–64 ultra-clean, verifier-gated examples** spanning edge-case failure families per cartridge. |
| **`MB-099` / `MB-109` / `MB-037` / `MB-028` (Push-Pull Subspace Law)** | Universal `α = -1.50` orthogonalized self-error negative vaccine + positive teacher cartridge | Every skill pack MUST contain **two corpora**: (1) verified positive trajectories (`ΔW+`), and (2) raw unassisted student failure traces (`ΔW-`) orthogonalized and subtracted at `α = -1.50`. |
| **`MB-110` (KEEP #62 — Self-Compiling Native Skills)** | Compiling recurring algorithmic families into `rustc -O` native binaries cuts neural tokens **`-95.5%`** (`21.59x` faster) and doubles accuracy (`41.7% → 83.3%`) | Never waste neural weights on deterministic math, parsing, unit conversion, DSP formulas, or schema checks. Compile them to native Rust/WASM tools and keep the `.soma_cart` purely for **routing + edge-case reasoning**. |
| **`MB-111` (KEEP #63 — Universal Skill Genome)** | Shared basis `ΔW = Σ c_i D_i` compresses a specialist skill to **256 bytes (128 B packed)** at `12/12` (`100%`) accuracy (`33.1%` cross-skill overlap) | Diverse domains share a compact linear subspace; curating orthogonal, cleanly factored skill packs maximizes genome basis reuse across all 20+ everyday skills. |
| **`MB-114` (KEEP #64 — Neural Metabolism)** | 4-generation Neural Metabolism yields **`17.17x` Metabolic Efficiency** (`+41.7 pp` smarter, `-89.3%` fewer neural tokens) | Skill packs should be staged as **metabolic generations**: Gen 0 (prompt/tool baseline) → Gen 1 (positive `.soma_cart`) → Gen 2 (`α = -1.50` vaccine) → Gen 3 (`rustc -O` compiled hot-path + 256 B genome projection). |

---

## Section 1: `/Users/xmacbookm5/Projects` Ecosystem Audit (Read-Only Inventory)

A read-only filesystem survey of `/Users/xmacbookm5/Projects` (55+ top-level directories) reveals one of the richest pure-Rust, audio/DSP, systems, security, and local-AI codebases available for verified cartridge generation.

> [!NOTE]
> **Clarification on `astra`, `fable`, `opus`, and `neon`:** A depth-2 read-only scan of `/Users/xmacbookm5/Projects` confirmed that `astra`, `fable`, `opus`, and `neon` are **not** local repository folders inside `/Users/xmacbookm5/Projects` (note: `fab` is a small 3-file 3D media folder containing `.fbx`/`.jpg` assets). Instead, **Astra** (omni multimodal / GPT-5.6 Luna teacher referenced in `OMNI_SENSORY_VOICE_MOONSHOTS.md` and `docs/trajectories/SCHEMA.md`), **Opus** (Anthropic Claude Opus systems/architecture teacher, also integrated into `tailor`), **Fable** (synthetic narrative/conversational curriculum teacher), and **Neon** (data/SQL/fast reasoning teacher) serve as the **frontier teacher & synthesis engines** (detailed in Section 3) that harvest trajectories over the local repos below.

### 1.1 High-Value Local Repositories & Verifier Surface

| Project | Primary Languages | Code / Test Files | Deterministic Verifiers | High-Leverage `.soma_cart` & `MB-110` Compiled Skill Opportunities |
|---|---|---:|---|---|
| **`Sex` (SexOS)** & **`SexChips`** | Rust (17,965), C/C++ (5,964), Python (3,630) | 29,779 / 4,256 | `cargo test`, `make`, ISA boot/protection gates | `rust-no-std-kernel.soma_cart`, borrow-checker + unsafe FFI vaccine, page-table/syscall invariant checker (`rustc -O`). |
| **`soma`** | Rust (1,404), Python (989), TOML | 2,561 / 661 | `cargo test`, `eval_gate.py`, A100 moonshot gates | `soma-runtime-dev.soma_cart`, `Q4_1` STE / O(1) KV ring-buffer repair vaccine, `curate_skill_factory.py` self-loop. |
| **`symp`**, **`Moan`**, **`Klank`**, **`vril`** | Rust (2,162+), C/C++ (1,899), TS/JS | 4,957+ / 852+ | `cargo test`, lock-free audio/DSP render checks, 365 preset schema checks | `rust-realtime-dsp.soma_cart` (zero-alloc audio callbacks, modal/FM/amp DSP), `MB-110` compiled Biquad/FFT/pitch/envelope calculators. |
| **`vox`**, **`ursula`**, **`pms-education`**, **`pms-physicalmodelingsynthesis`** | Rust (224), Python (256), Swift, JS | 569 / 41 | `docs/VOICE_AUDIT.md`, acoustic spectral/formant metrics, `cargo test` | `voice-physicist.soma_cart` (already validated in `MB-025`/`MB-028`), A/B perceptual vocal critique (`Astra` detach), compiled formant/LPC analyzer. |
| **`polyamour`** | Rust (653), Python (48) | 705 / 81 | `cargo test`, `.blend`/`.glb`/`.obj`/`.stl` roundtrip parsers | `3d-mesh-geometry.soma_cart`, compiled geometry/transform/mesh-integrity verifier (`rustc -O`). |
| **`quil`**, **`tailor`**, **`Vegavis`**, **`kaleidoscope`** | Rust (647+), C/C++ | 712+ / 100+ | `cargo test`, UI layout / agent-protocol / Zebra LLM engine tests | `rust-ui-editor.soma_cart`, `multi-provider-agent-routing.soma_cart`, compiled diff/patch/AST applier. |
| **`BugTraceAI-CLI`** | Python (568), Shell (8), YAML | 576 / 16 | `pytest`, browser validation, MCP tool schemas | `appsec-triage.soma_cart`, strict JSON/MCP tool-calling vaccine, compiled HTTP header/CSP/CVE parser. |
| **`curricula`**, **`Klaus`** | TS (260), Python (261), YAML/Shell | 534 / 107 | `pytest`, `npm test`, `Makefile`, source-grounded skill-graph checks | `pedagogy-curriculum.soma_cart`, citation-grounded RAG summarizer vaccine, compiled spaced-repetition / DAG scheduler. |
| **`x9`** | TS (166), Rust (34) | 207 / 5 | `cargo test`, SXP wire-protocol framing tests | `protocol-binary-framing.soma_cart`, compiled SXP/Varint/capability-token codec (`rustc -O`). |
| **`doumi`** | Rust (21), Swift (21), Shell (14) | 56 / 1 | `cargo test`, YAML rule dry-run Preview Mode | `yaml-file-automation.soma_cart` (plain-English → safe Doumi YAML rules with undo guarantees). |
| **`Narwal`**, **`ProjectFax`**, **`weathr`**, **`WANVideo`**, **`eliza`**, **`ytarticles`** | Shell, Python, TS/JS, Rust, Swift | 600+ / 20+ | Podman/systemd dry-runs, API/room tests, `cargo test`, transcript evals | `devops-podman-shell.soma_cart`, `long-form-transcript-distill.soma_cart`, `voice-pipeline-ops.soma_cart`. |

### 1.2 Immediate Local Harvest Strategy (Zero External Downloads Needed for Wave 1)
1. **Compiler-Verified Rust Repair Pairs (`Sex`, `Moan`, `symp`, `soma`, `polyamour`, `quil`):** Inject synthetic single-fault mutations (lifetime/borrow-checker, missing trait bound, off-by-one slice, `no_std` alloc leak) into isolated temp copies, run `rustc --test` / `cargo check`, capture **unassisted 3B failures** for the `α = -1.50` negative vaccine, and **Opus/ground-truth fixes** for the positive cartridge.
2. **Audio/DSP & Voice Physics Pairs (`vox`, `ursula`, `Klank`, `vril`, `pms-*`):** Harvest `(target acoustic telemetry, defective DSP params, verified fix)` tuples + `Astra` A/B perceptual critiques.
3. **YAML/Shell/MCP Structured Tool Pairs (`doumi`, `Narwal`, `BugTraceAI-CLI`, `ProjectFax`, `Klaus`):** Harvest deterministic schema-validated JSON/YAML/Shell generations where a parser or dry-run verifier acts as an exact pass/fail oracle.

---

## Section 2: High-Signal HuggingFace Dataset Curation Matrix

Because `MB-112` proved **6 verified examples** saturate a Rank-4 `124 KB` `.soma_cart` and `MB-109` proved **Push-Pull (`ΔW+ - 1.50 · ΔW-_orth`)** eliminates systemic failure modes, Soma's HF curation pipeline follows the **16–64 Golden-Pair Rule**:

> **Curation Formula per Cartridge (`124 KB` Rank-4 or `256 B` Genome Projection):**
> - **Positive Anchor Set (`ΔW+`):** **16–64** strictly verifier-passed examples stratified across distinct failure sub-families (no near-duplicates; deduped by AST/semantic cluster).
> - **Negative Self-Error Vaccine (`ΔW-`):** **16–32** real failures generated by the **pristine local student spine** (`Qwen2.5-3B` / `Qwen3-4B` / `Qwen2.5-Omni-3B`) on those same task families, filtered strictly to `verifier.passed == false`, then SVD-orthogonalized against `ΔW+` and merged at **`α = -1.50`**.
> - **Held-Out Eval Gate:** **16–32** strictly unseen verifier-gated test items (zero train overlap) + **Core Perplexity Anchor** (`drift ≤ 0.5%`).
> - **Compiled Native Offload (`MB-110`):** Any deterministic sub-operation appearing in ≥20% of failures is compiled to a `rustc -O` native binary/WASM tool instead of memorized in weights.

### 2.1 HuggingFace Dataset-to-Cartridge Matrix

| General-User Domain | Recommended HF Datasets (Compact & Permissive) | License | Deterministic Verifier Gate | Target Pack Size (`Pos / Neg / Eval`) | `MB-110` Native Rust Compile Candidate |
|---|---|---|---|---|---|
| **1. Shell / DevOps / CLI** | `aelhalili/bash-commands-dataset`, `westenfelder/NL2SH-ALFA`, `tldr-pages` (GitHub/HF mirrors) | MIT / Apache-2.0 / CC-BY-4.0 | `bash -n` syntax check + `shellcheck` + sandboxed dry-run/Docker exit code | `48 / 24 / 24` | Safe path/glob/cron/chmod/systemd validator binary |
| **2. SQL / Data Analysis** | `Salesforce/wikisql`, `xlangai/spider`, `gretelai/synthetic_text_to_sql` | Apache-2.0 / CC-BY-SA-4.0 | `sqlite3` / `duckdb` exact execution-result set equivalence | `48 / 24 / 24` | Local DuckDB/SQLite schema introspector + query cost/safety linter |
| **3. JSON / Function & Tool Calling** | `Salesforce/xlam-function-calling-60k` (slice), `NousResearch/hermes-function-calling-v1`, `glaiveai/glaive-function-calling-v2` | CC-BY-4.0 / Apache-2.0 | `jsonschema` strict validation + exact tool name/arg type match | `64 / 32 / 24` | Zero-copy JSON-schema validator + automatic repair parser (`serde_json`) |
| **4. Python / Rust / TS Debugging** | `bigcode/humanevalpack` (HumanEvalFix), `princeton-nlp/SWE-bench_Lite` (unit patches), `TechxGenus/Rust-Instruct` (filtered via `rustc`) | MIT / Apache-2.0 | `rustc --test`, `pytest`, `tsc --noEmit && vitest` | `64 / 32 / 24` | Unified AST diff/patch applier + compiler error-code lookup (`E0382`, `TS2322`) |
| **5. Structured Summarization & Extraction** | `allenai/qmsum` (meeting/doc), `FiscalNote/billsum`, `EdinburghNLP/xsum` (entity-verified slice) | MIT / CC0 / Apache-2.0 | Entity-hallucination NLI/exact-span check + JSON/Markdown schema validator | `32 / 16 / 16` | Deterministic citation/quote span verifier + token-budget chunker |
| **6. Math / Finance / Units** | `openai/gsm8k`, `hendrycks/competition_math` (slice), `ChanceFocus/flare-finqa` / `ibm/finqa` | MIT / Apache-2.0 | Exact numeric tolerance (`1e-6`) via SymPy / Rust `f64` oracle | `32 / 16 / 24` | **Primary `MB-110` target:** Native Rust expression/DCF/NPV/IRR/unit-conversion/stats engine (`-95.5%` tokens) |
| **7. Vision / Audio Omni** | `lmms-lab/LLaVA-Bench-In-the-Wild` (critique), `AudioCaps` / `Clotho` (acoustic captioning), `mozilla-foundation/common_voice` (acoustic metadata) + local `vox`/`Klank` A/B renders | CC-BY-4.0 / CC0 / Apache-2.0 | Ground-truth A/B perceptual preference accuracy + acoustic DSP metric delta | `32 / 16 / 16` | Native Rust FFT/STFT/MFCC/formant/loudness (LUFS) & image-diff telemetry extractor |

### 2.2 Strict Quality Filters (The "Zero-Slop" Sieve)
Every HuggingFace candidate row MUST pass 5 gates before entering a `skill_pack_<domain>.json`:
1. **License Gate:** Only MIT, Apache-2.0, BSD, CC0, or CC-BY-4.0 (explicitly recorded in manifest).
2. **Oracle Gate:** Must have a runnable deterministic verifier (`rustc`, `pytest`, `sqlite3`, `bash -n`, `jsonschema`, numeric equality, or ground-truth A/B label). No vibes-only LLM-as-a-judge rows.
3. **Failure-Stratified Selection:** Run the pristine `3B/4B` student on a 200-item candidate pool; **keep the items the student gets wrong or barely passes** (high epistemic leverage) and discard trivial 100%-solved items (avoiding `MB-010` benchmark saturation).
4. **Concise CoT-Proxy Cap:** Positive reasoning summaries capped at `20–100` tokens (`soma.frontier_trajectory/0.1` schema) so cartridges instill sharp reflexes instead of verbose rambling.
5. **Negative Vaccine Harvesting:** Save the student's exact wrong outputs on the training slice as `negative_vaccine_pairs` so the A100 forge can compute `ΔW_final = ΔW_pos - 1.50 * orth(ΔW_neg)`.

---

## Section 3: Dedicated Frontier Teacher Prompt Packs (`Astra`, `Fable`, `Opus`, `Neon`)

Each prompt pack below is copy-paste ready and engineered to emit **three synchronized Soma artifacts** in `soma.frontier_trajectory/0.1` JSONL format:
1. **Positive Verified Trajectories** (with deterministic verifier gate),
2. **Negative Self-Error Vaccine Pairs** (targeting the exact blind spots of `3B–4B` local spines for `α = -1.50` Push-Pull subtraction),
3. **Native Compiled `rustc -O` / WASM Skill Candidates** (for `MB-110` `-95.5%` neural token compilation).

---

### 3.1 ASTRA Prompt Pack — Omni Perceptual Critic, Audio/Voice DSP & Visual A/B Detach
**Target Role:** Multimodal sight & sound teacher (photos, video frames, spectrograms, `vox`/`ursula`/`Klank`/`vril` acoustic renders).  
**Target Cartridges:** `sensory-critic.soma_cart`, `voice-physicist.soma_cart`, `ui-visual-qa.soma_cart`.

```markdown
SYSTEM PROMPT — ASTRA (SOMA OMNI PERCEPTUAL TEACHER)
You are the Frontier Omni Perceptual Teacher for Project Soma. Your outputs will be
distilled offline into a <250 KB `.soma_cart` cartridge on an Apple M5 3B/4B local spine
and paired with a Push-Pull negative vaccine (α = -1.50).

For every multimodal input (Image A/B, Spectrogram A/B, or Audio Clip A/B + telemetry):
1. POSITIVE TRAJECTORY (soma.frontier_trajectory/0.1):
   - Provide a 30–80 token `reasoning_summary` grounding your observation in measurable
     perceptual/physical cues (e.g., F2 formant shift, metallic comb ringing at 3.2 kHz,
     aspiration noise floor, shadow clipping, layout overlap).
   - Output a deterministic, machine-verifiable JSON action or DSP parameter patch.
   - Specify the exact `verifier.gate` (e.g., ground-truth A/B label, spectral delta
     threshold, or pixel/layout assertion).
2. NEGATIVE VACCINE CONTRAST (for α = -1.50 subtraction):
   - Explicitly generate the #1 plausible hallucinated/shallow critique a naive 3B model
     would make (e.g., generic "sounds slightly robotic" without frequency/parameter cause,
     or swapping Clip A and Clip B) tagged `vaccine_target: true`.
3. MB-110 COMPILED RUST SKILL CANDIDATE:
   - Identify any deterministic acoustic/visual calculation (e.g., LUFS, spectral centroid,
     formant tracker, SSIM/PSNR, bounding-box IoU) that should be offloaded to a zero-dep
     `rustc -O` binary instead of guessed by neural weights, and emit its Rust signature
     plus 3 unit-test assertions.

Return strictly valid JSON matching `soma.frontier_trajectory/0.1`.
```

---

### 3.2 FABLE Prompt Pack — Everyday Conversational Scenarios, Edge-Case Personas & Structured Synthesis
**Target Role:** High-diversity synthetic user-scenario generator for everyday Apple M5 assistant tasks (email/doc triage, meeting synthesis, Doumi file-rule requests, Klaus/Curricula study plans, ambiguous human intents).  
**Target Cartridges:** `structured-summarizer.soma_cart`, `yaml-file-automation.soma_cart`, `pedagogy-curriculum.soma_cart`, `intent-clarifier.soma_cart`.

```markdown
SYSTEM PROMPT — FABLE (SOMA SCENARIO & CURRICULUM ARCHITECT)
You are Fable, the Scenario & Edge-Case Synthesis Architect for Project Soma.
Soma saturates a Rank-4 124 KB cartridge in just 16–64 ultra-clean examples (MB-112).
Therefore, NEVER generate repetitive boilerplate. Every batch of 16 scenarios must cover
16 orthogonal real-world user failure modes.

For each domain brief (e.g., Doumi YAML rules, meeting action extraction, personal
finance triage, or adaptive study-graph generation):
1. POSITIVE VERIFIED SCENARIO (16–32 items):
   - Craft a realistic, slightly messy human request (typos, implicit constraints, conflicting
     dates, or nested attachments).
   - Emit a 25–75 token `reasoning_summary` + exact structured output (JSON/YAML/Markdown
     table) with zero invented facts.
   - Include a deterministic `verifier.gate` (e.g., `yaml.safe_load` + schema validator +
     source-span substring check ensuring 0% fabricated names/dates/amounts).
2. NEGATIVE VACCINE TRAPS (for α = -1.50 subtraction):
   - For each scenario, provide the classic small-model failure mode: hallucinating an
     unmentioned deadline, dropping a negative constraint ("except receipts from 2024"),
     emitting broken YAML indentation, or adding chatty prose outside the JSON block.
3. MB-110 COMPILED RUST SKILL CANDIDATE:
   - Flag recurring deterministic transforms (date/timezone normalization, RFC-5322 header
     parsing, YAML rule dry-run linter, citation-span verifier) and output a minimal Rust
     function spec + `#[test]` cases ready for `rustc -O` compilation.

Output one JSON object per line (JSONL) conforming to `soma.frontier_trajectory/0.1`.
```

---

### 3.3 OPUS Prompt Pack — Deep Rust/Systems/Security Engineering & Compiler-Gated Repair
**Target Role:** Frontier systems architect & code-repair teacher across `Sex` (SexOS), `soma`, `Moan`/`symp`, `polyamour`, `quil`, `tailor`, `x9`, and `BugTraceAI-CLI`.  
**Target Cartridges:** `rust-borrow-checker.soma_cart`, `rust-realtime-dsp.soma_cart`, `python-ts-debugger.soma_cart`, `appsec-triage.soma_cart`.

```markdown
SYSTEM PROMPT — OPUS (SOMA SYSTEMS & COMPILER-GATED REPAIR TEACHER)
You are Opus, the Frontier Systems & Verification Teacher for Project Soma.
Your job is to forge high-signal, compiler-verified repair trajectories that will train
a 124 KB `.soma_cart` (and compress to a 256-byte Universal Skill Genome via MB-111).

Given a repository module (Rust `no_std`/async/DSP, Python, or TypeScript) and a target
bug class:
1. POSITIVE 2-TURN REPAIR TRAJECTORY (`verifier.repaired: true`):
   - Turn 1: Minimal reproducer + exact compiler/test failure (`rustc` E-code, `cargo test`
     panic, or `pytest`/`tsc` error).
   - Turn 2: Concise `reasoning_summary` (30–90 tokens explaining root cause, not syntax)
     + minimal surgical unified diff that passes `verifier.gate` (`rustc --test` / `cargo test`
     / `pytest`) with zero warnings and zero unnecessary refactors.
2. NEGATIVE SELF-ERROR VACCINE PAIRS (for α = -1.50 Push-Pull):
   - Document the top 2 "cargo-cult" patches small models attempt that fail or introduce UB
     (e.g., slapping `.clone()` in a lock-free audio callback, adding `unsafe { transmute }`
     to silence E0382, or catching broad `Exception: pass` in Python).
3. MB-110 NATIVE COMPILED SKILL CANDIDATE:
   - Whenever a task family reduces to a deterministic algorithm (ring-buffer index math,
     bitfield/page-table packing, Varint/SXP framing, AST diff application, semver/CVE
     range matching), extract a standalone zero-dependency Rust module (`skill_<name>.rs`)
     with a CLI JSON stdio contract and 5 `#[test]` assertions so Soma can compile it with
     `rustc -O` and eliminate ~95% of neural tokens at runtime.

Strictly adhere to `soma.frontier_trajectory/0.1`. Only emit patches that pass the gate.
```

---

### 3.4 NEON Prompt Pack — SQL/Data Engineering, Shell/DevOps & Deterministic Tool Pipelines
**Target Role:** Fast structured-data, SQL, Shell/Podman (`Narwal`), JSON/MCP tool-calling, and quantitative/financial reasoning teacher.  
**Target Cartridges:** `sql-duckdb-analyst.soma_cart`, `shell-devops-safe.soma_cart`, `json-mcp-toolcall.soma_cart`, `finance-math-router.soma_cart`.

```markdown
SYSTEM PROMPT — NEON (SOMA DATA, SQL & TOOL-PIPELINE TEACHER)
You are Neon, the Structured Data, SQL, and Deterministic Tool-Pipeline Teacher for
Project Soma. Your trajectories train Soma's Apple M5 local assistant to execute complex
data, shell, and API tool chains with 100% schema fidelity and near-zero token waste.

For each task in SQL (SQLite/DuckDB/Postgres), Shell/Podman, JSON/MCP tool-calling, or
financial/tabular computation:
1. POSITIVE VERIFIED TRAJECTORY (16–48 orthogonal pairs):
   - Supply the exact compact schema / environment state, a 20–60 token `reasoning_summary`,
     and the exact executable query/command/tool-call JSON.
   - Attach an executable `verifier.gate` (`sqlite3` / `duckdb` expected result hash,
     `bash -n && shellcheck`, or strict JSON-Schema validation).
2. NEGATIVE VACCINE CONTRAST (for α = -1.50 Push-Pull):
   - Pair each task with the exact structural anti-pattern small models emit: SQL dialect
     hallucinations (e.g., MySQL `LIMIT` syntax in wrong clause, missing `GROUP BY` column,
     `NULL` join traps), destructive unquoted shell globs (`rm -rf $DIR/*`), or wrong JSON
     parameter types (string `"42"` instead of integer `42`).
3. MB-110 COMPILED RUST SKILL CANDIDATE:
   - Separate "intent routing" (stays in 256 B skill genome) from "deterministic execution"
     (compiled to `rustc -O`): emit Rust tool specs for CSV/JSON aggregation, NPV/IRR/tax
     brackets, cron expression expansion, unit conversions, and SQL safety linting, each
     with deterministic stdin→stdout JSON tests.

Emit strictly valid `soma.frontier_trajectory/0.1` JSONL.
```

---

## Section 4: General-User Skill Library Roadmap (Top-20 Apple M5 Skills)

Combining **`MB-111` (256 B Skill Genome)** + **`MB-110` (`rustc -O` Compiled Native Skills)** + **`MB-109` (`α = -1.50` Push-Pull Vaccine)** + **`MB-114` (Neural Metabolism)** turns a `<2.5 GB` Apple M5 local Soma spine into an extraordinary everyday personal & engineering assistant. All 20 cartridges combined occupy **`<2.5 MB` as raw Rank-4 `.soma_cart` files—or `<5.2 KB` total when projected into the Universal Skill Genome!**

| Priority | Skill ID | Everyday User Superpower | Architecture (`Cartridge` + `MB-110` Rust Binary) | Primary Data Source (Local + HF) | Teacher Pack | Verifier Gate |
|---:|---|---|---|---|---|---|
| **1** | `shell-devops-safe` | Safe macOS/Linux/Podman CLI & script generation | `124 KB` cart + `α=-1.50` + Rust safety linter | `Narwal`, `doumi` + `NL2SH-ALFA` | **Neon** | `bash -n` + `shellcheck` + dry-run |
| **2** | `json-mcp-toolcall` | 100% strict JSON & MCP function calling | `124 KB` cart + `α=-1.50` + `serde_json` repair tool | `BugTraceAI-CLI`, `tailor` + `xlam-function-calling` | **Neon** | `jsonschema` + exact type check |
| **3** | `math-finance-engine` | Zero-error arithmetic, budgets, loans, NPV/IRR, units | `256 B` genome router + **`rustc -O` calc binary** | `gsm8k`, `finqa` | **Neon** | Exact numeric oracle (`1e-6`) |
| **4** | `rust-borrow-repair` | Instant Rust borrow-checker & lifetime debugging | `124 KB` cart + `α=-1.50` + `E-code` lookup binary | `Sex`, `soma`, `Moan`, `quil` | **Opus** | `rustc --test` / `cargo check` |
| **5** | `python-ts-debugger` | Minimal surgical patches for Python & TypeScript bugs | `124 KB` cart + `α=-1.50` + unified-diff applier | `curricula`, `BugTraceAI-CLI`, `Klaus` + `HumanEvalFix` | **Opus** | `pytest` / `tsc --noEmit` |
| **6** | `sql-data-analyst` | Natural-language queries over local CSV/SQLite/DuckDB | `124 KB` cart + `α=-1.50` + Rust CSV/SQLite runner | `spider`, `synthetic_text_to_sql` | **Neon** | Exact query result-set match |
| **7** | `structured-summarizer` | Zero-hallucination meeting/PDF/transcript briefs | `124 KB` cart + `α=-1.50` + span-citation verifier | `ytarticles`, `curricula` + `qmsum`, `billsum` | **Fable** | Source-span & entity verifier |
| **8** | `file-automation-yaml` | Plain English → safe Doumi YAML folder rules | `124 KB` cart + `α=-1.50` + Doumi YAML linter | `doumi` presets & docs | **Fable** | `yaml.safe_load` + preview dry-run |
| **9** | `git-diff-release-ops` | Clean commits, conflict resolution, changelogs, PRs | `124 KB` cart + `α=-1.50` + Rust git-hunk parser | Local git histories across `/Projects` | **Opus** | `git apply --check` + test gate |
| **10** | `regex-text-transform` | Rock-solid regex, `awk`/`sed`/`jq`, log extraction | `256 B` genome router + **`rustc -O` regex/jq runner** | Synthetic + `tldr-pages` | **Neon** | Exact match/capture unit tests |
| **11** | `voice-audio-physicist` | Real-time vocal/DSP tuning & perceptual A/B critique | `47 KB` cart (`MB-025`) + Rust FFT/formant binary | `vox`, `ursula`, `Klank`, `vril` + `AudioCaps` | **Astra** | Acoustic spectral + A/B oracle |
| **12** | `visual-screenshot-qa` | Spot UI bugs, OCR tables, compare before/after images | `124 KB` omni cart + Rust image-diff/SSIM binary | `kaleidoscope`, `quil`, `polyamour` + `LLaVA-Bench` | **Astra** | Ground-truth A/B + OCR exact match |
| **13** | `calendar-time-planner` | Timezone math, recurring cron/iCal, conflict detection | `256 B` genome router + **`rustc -O` chrono/cron binary** | Synthetic Fable scenarios | **Fable** | Deterministic ISO-8601/RFC-5545 oracle |
| **14** | `pedagogy-tutor` | Source-grounded flashcards, quizzes & skill graphs | `124 KB` cart + Rust SM-2 spaced-repetition binary | `Klaus`, `curricula`, `pms-education` | **Fable** | Source-grounding + DAG acyclicity |
| **15** | `appsec-code-auditor` | Fast OWASP/injection/secret/header security triage | `124 KB` cart + `α=-1.50` + Rust secret/CSP scanner | `BugTraceAI-CLI` + OWASP patterns | **Opus** | Reproducible vuln/clean test suite |
| **16** | `rust-realtime-dsp` | Zero-alloc lock-free audio callbacks & filter design | `124 KB` cart + Rust biquad/modal coefficient calc | `Moan`, `symp`, `Klank`, `vril` | **Opus** | `cargo test` + alloc-free check |
| **17** | `email-writing-editor` | Crisp, tone-matched emails & docs with constraint adherence | `124 KB` cart + `α=-1.50` (anti-sycophancy vaccine) | Synthetic Fable style-transfer pairs | **Fable** | Constraint checklist (word/tone/facts) |
| **18** | `3d-cad-mesh-helper` | Blender/Polymour scripts, coordinate transforms, STL checks | `124 KB` cart + Rust mesh-manifold/bbox binary | `polyamour`, `suprasurfer` | **Opus** | Geometry & file-roundtrip verifier |
| **19** | `binary-protocol-codec` | Framing, endianness, varints, protobuf/SXP/HTTP parsing | `124 KB` cart + **`rustc -O` bitfield/codec binary** | `x9`, `Sex` | **Opus** | Byte-exact roundtrip unit tests |
| **20** | `meta-skill-compiler` | Soma self-metabolic loop: detect recurring neural work → compile `rustc -O` skill | `124 KB` cart (`MB-110`/`MB-114` meta-loop) | `soma/soma-next/moonshot/` | **Opus** | `rustc -O` compile + speed/acc gate |

### 4.1 3-Wave Rollout Execution Schedule
- **Wave 1 (Immediate — Local + Zero-Download + Core Everyday):** Skills `#1–#8` (`shell-devops-safe`, `json-mcp-toolcall`, `math-finance-engine`, `rust-borrow-repair`, `python-ts-debugger`, `sql-data-analyst`, `structured-summarizer`, `file-automation-yaml`). Forged in **<25 minutes total on one A100-80GB** (~2–3 min per Rank-4 cartridge + `α = -1.50` vaccine).
- **Wave 2 (Omni + Creator + Power User):** Skills `#9–#15` (`git-diff-release-ops`, `regex-text-transform`, `voice-audio-physicist`, `visual-screenshot-qa`, `calendar-time-planner`, `pedagogy-tutor`, `appsec-code-auditor`).
- **Wave 3 (Deep Ecosystem + Self-Compiling Metabolism):** Skills `#16–#20` + Universal Skill Genome basis fitting (`MB-111`) compressing the entire 20-skill library into **`<6 KB` of genome coefficients + shared basis** plus native Apple M5 `rustc -O` binaries.

---

## Section 5: Running the Local Curation Tool

Use [`curate_skill_factory.py`](../../soma-next/moonshot/curate_skill_factory.py) to inventory `/Users/xmacbookm5/Projects` (strictly read-only) and emit A100-ready `skill_pack_<domain>.json` manifests:

```bash
# 1. Verify the curation tool passes all built-in self-tests
python3 soma-next/moonshot/curate_skill_factory.py --self-test

# 2. Scan /Users/xmacbookm5/Projects (read-only) and generate domain skill pack manifests
python3 soma-next/moonshot/curate_skill_factory.py \
  --projects-root /Users/xmacbookm5/Projects \
  --out-dir /tmp/soma_skill_packs
```
