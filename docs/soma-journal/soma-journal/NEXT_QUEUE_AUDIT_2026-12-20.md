# Soma Colab backlog audit — unfinished queue, verifier drift, next 24–48 h

**Audit time:** 2026-12-20 ~20:03Z (re-checked 20:08Z: still no result). **Workspace:** `/Users/xmacbookm5/Projects/soma`.

**Scope:** read-only audit for the lead. No GPU or Colab session was touched, no existing file was modified; this is the only new file. `cNNN` means comment index NNN in the 0-based output of `gh issue view 70 --repo xirtus/soma --json comments` (246 comments at audit time; the last is c245, 19:54Z). File paths are relative to the workspace root.

---

## 0. Bottom line

- **The v4.12 reconstruction gate is still running at 20:08Z.** `soma-wave338-recovery` started 19:42Z; `.soma-colab-runtime/wave338-recovery/colab-benchmark.log` contains only the session-start lines plus `WAVE338_GPU NVIDIA L4`. There is no `WAVE338_RECOVERY_RESULT` and no new result JSON yet. Do not start a competing GPU job.
- **No unfinished queued test currently has a runnable script.** The only queue-card scripts on disk are for already-run cards (`experiment_d12_01_*`, `experiment_d12_06_*`, `experiment_d12_11_*`); the only runnable script right now is the gate script that is already executing. "Ready" below means **protocol and gate are fully specified in the queue docs; script still has to be written** — this is the main practical gap in the backlog.
- After a gate **PASS**, the next named capability test in the surviving Tier-1 queue is **T1-04** (merge candidate: FP32 product-space / layer-wise TIES / unfused orthogonal SQL+matrix lobes). After a gate **FAIL**, the handoff mandates **D12-08 SomaAtlas**. **D12-04 SomaForge** is the next unrun D12 priority card.
- **The historical corrected 423 is not a clean matched baseline for the recovery run.** It used `verify_c99_fenced` sha `7b1d5d56…`; the recovery run imports the current `d89ac6e6…` verifier (four further C99 hardening rounds landed after 423). See §2.
- Highest-value zero-GPU work available now: the verifier-drift reconciliation and GX-01 noise-floor fit. Highest-value GPU step after the gate resolves: T1-04 on PASS, D12-08 on FAIL; repeat the gate only if the score lands in the 421–422 noise band.

---

## 1. State at 20:03Z (what is settled)

| Fact | Value | Evidence |
|---|---|---|
| Reconstructed bundle | `.soma-colab-runtime/wave338-recovery/soma_v412_reconstructed_ternary_44skill.soma_cascade`, **5,744,781 bytes**, 44 skills, 89 verified members, sha256 `048ce0ea81baafda3239af165842a7dd6f97ce8fdc049cffe078897a66b632f7` | `SOMA_CONSOLIDATED_HANDOFF.md` L5–L12; `DURABLE_ARTIFACTS_MANIFEST.json`; trajectory note 19:43:39Z |
| Teacher inputs | old sort teacher payload CRC `0x52C3A1E0`, sha prefix `7ca3e9165ea0`; DSU `748e66ef8007`; RLE `b975cbfe7c6c`; alphas 0.35 / 0.85 / 0.35 | handoff L5–L7; manifest |
| Gate launch | 2026-12-20 19:42Z (local 13:42), session `soma-wave338-recovery`, L4; log stops at GPU line | `.soma-colab-runtime/wave338-recovery/colab-benchmark.log`; c245 |
| Gate script | `soma-next/moonshot/experiment_wave338_soma_v412_corrected_benchmark.py` (`--recovery-dir`, `--prepare-only`), imports `verify_c99_fenced` at line 94, applies bit CRC 0x97 at L124 and graph `max_t=420` at L377 | file; trajectory note |
| Last valid pre-loss state | v4.12 44-skill ternary: **427/448** (355 Stage1 + 72 rescues), 5.479 MiB. Five same-state pre-loss evaluations: 427, 426, 423, 421, 427 → **mean 424.8, sd 2.68, range 421–427** | `V412_SCORE_UNCERTAINTY.md`; `v412_score_distribution_summary.json`; c237 |
| Corrected reference | **423/448** (353 + 70), 1,645.51 s, run with the *patched T1-03* verifier and both errata; verdict KILL (no promotion) | `wave338_v412_corrected_results.json`; `wave338_v412_corrected_comparison.json`; c232 |
| Killed challenger | v4.12R (regenerated sort teacher, sha `d005e85e…`, 5.489 MiB): 424 and 422 original-benchmark, 416 corrected → KILL all three | `v412R_sort125_results_summary.json`; c235, c236, c244 |
| Fallback | v4.7: 5,743,793 bytes, sha `99efe3bce9874a657dc9e8410c1c292ffb3adbbfad3889c701950f52bec88b79` | `DURABLE_ARTIFACTS_MANIFEST.json` |
| Current central verifier | `soma_v2_engine.py` sha `d89ac6e63c33b85d065ea7b38839fcc0a138607e65e3d7d34d8afb285d99bba5` | `DURABLE_ARTIFACTS_MANIFEST.json`; sha256sum at audit time |

**Not to be confused:** `v412R_sort125_results_summary.json` carries `schema: "soma.t1_04.v412R_sort125/0.1"`, but it is the v4.12R sort-teacher candidate, not a T1-04 merge receipt. There is no T1-04 file anywhere in `soma-next/moonshot`.

---

## 2. Verifier / benchmark drift since the historical corrected 423

The handoff's gate sentence is explicit only about the benchmark result:

> “Decision: use the corrected 448-task benchmark result to qualify the reconstruction. The historical corrected run scored 423/448. Keep v4.7 available as the fallback and move to D12-08 SomaAtlas if the reconstruction fails its gate. Retire the Wave 326 regeneration retries.” — `SOMA_CONSOLIDATED_HANDOFF.md` L12.

It does **not** specify a tolerance, a subset, or what a pass unlocks. It also does not authorise scaling or promotion. The following comparison-validity facts are the part of the record that is easy to miss:

| Stage (chronological) | `verify_c99_fenced` sha256 | Benchmark harness | What changed | Evidence |
|---|---|---|---|---|
| Pre-T1-03: original 427 record | `2e6ead6b…` (`soma_v2_engine.py.pre_t1_03`) | original: bit CRC 0x95, graph `max_t=280` | allowed constructor/exit/asm tricks (60/100 false positives in D12-11) | `ROUND_58_STATE_SNAPSHOT.md` L32–43; c223; c225 |
| T1-03 patch: post-patch 426 (original bench), **corrected 423** | `7b1d5d56…` | corrected: CRC 0x97, graph 420 | nonce, reject ctor/exit/asm, `<limits.h>`/`<stdlib.h>`, unterminated-fence handling | `ROUND_58_STATE_SNAPSHOT.md`; `T1_03_SOMA_V2_ENGINE.patch`; c228, c232 |
| D12-11 follow-ups after 423: assert macro → trap macro → keyword macros → isolated TUs | `2a28019a…` → (trap fix) → `2cad7e03…` → **`d89ac6e6…`** | corrected (identical task set) | forbid `#define/#undef assert`, re-arm assert with nonce fail fn, only object-like uppercase integer macro constants allowed, candidate and harness compiled as **separate TUs** | c238–c242; `T1_03_VERIFIER_ASSERT_HARDENING.md`; `VERIFIER_ISOLATION_PROTOTYPE_NOTE.md`; manifest |
| **Wave-338 recovery gate (live)** | `d89ac6e6…` | corrected, `--recovery-dir` edition | same benchmark logic; script line 94 imports the current central verifier | handoff; trajectory; script L94/L124/L377 |

**Why this matters**

1. **The 423 reference was produced before the last four verification changes.** A candidate answer that used to be accepted via an assert/trap/keyword-macro trick, or a legitimate answer that used a function-like/lowercase macro (now rejected by the narrowed preprocessor policy), may now receive a different C99 verdict. All changes are tightening/anti-cheat, so the most likely direction is downward, but the size is unknown.
2. **The 423 run has no per-task outputs to re-score.** Its JSON holds only aggregate `stage1_breakdown` / `total_breakdown` (no per-task pass/fail IDs; per-task lists for waves 338/347/348 were already lost — c202). So a verifier-delta cannot be measured retrospectively; it can only be bounded by review + the 7/7 unit tests + the 10/10 known valid references.
3. **Run-to-run nondeterminism is larger than the effect one is trying to read.** Same-state sd is 2.68 tasks (range 421–427); 423 is 0.67 sd below the mean. A single recovery-run score in 421–427 does not distinguish the reconstruction from the pre-loss state, and a swing of a couple of tasks is not evidence about the verifier change.
4. The two benchmark errata (bit CRC 0x97; graph `max_t=420`) were **already applied in the 423 corrected run** (c232), so they are not a new drift. They did turn bit_c99 and graph_bfs_c99 from 8→10 total, but net stayed 423 because other arms moved both ways (c232; `wave338_v412_corrected_comparison.json`). The original 427 is not comparable on either benchmark or verifier.

**Suggested pre-registered gate rule (auditor recommendation, not a document quote).** Evaluate the running job as:

- **PASS**: sha of the scored bundle is `048ce0ea…` AND corrected `cascade_total ≥ 423`. Recovery closes; fallback stays; go to the next gated candidate (T1-04). This is not a new KEEP and does not authorise scaling.
- **FAIL**: corrected total `≤ 420` (below the minimum of all five pre-loss same-state runs) or a hash/integrity mismatch. Retire regeneration retries; go to **D12-08**.
- **INDETERMINATE**: 421–422 (inside the pre-loss range). Do one same-script/same-verifier repeat; if the repeat is also `< 423`, treat as fail and go to D12-08. Do not call 421–422 a reconstruction failure from one run.
- Record the verifier sha and script hash next to the score. Never compare a future score to 427.

---

## 3. (a) Planned but not run — ordered candidate register

**Runtime anchors (all on L4):** full 448 runs took 1,545.87–1,782.54 s (25.8–29.7 min; the 423 run 1,645.51 s; v4.12R corrected 1,743.58 s) — `wave338_*results*.json`. T1-02R paired roster (35 canary + 85 frontier = 120 task records) took 1,999.54 s (33.3 min). D12-06 (3 skills × 10 tasks with hooks) took 368 s. J0-01 (4 skills × 2 seeds, 5 arms; 80 paired outcomes) took ~3,286 s from the episode log. D12-01's dump of 320 `h_mid` pairs had no recorded wall time (not estimated). **CU cost = hours × 2.73 CU/hr**, the rate in c245; these are arithmetic estimates, not billing records. No A100 timing exists in the workspace, so all runtimes below are L4.

**Cost anchors:** 1,645.51 s = 1.25 CU; 1,782.54 s = 1.35 CU; 1,999.54 s = 1.52 CU; 368 s = 0.28 CU; 3,286 s = 2.49 CU; 10 min = 0.46 CU.

| # | ID | One-line test | Script | Task count | L4 runtime [anchor] | Cost est. | Gate / decision rule | Status | Evidence |
|---|---|---|---|---:|---:|---:|---|---|---|
| 1 | **T1-04** (merge) | Merge candidate on the gated roster: FP32 product-space / layer-wise TIES / unfused orthogonal SQL+matrix lobes | **none** (write; `failure_wiki.py verify` proposal required) | 120 = canary35+frontier85; 448 only after promote | screen ≈33 min (T1-02R 1,999.54 s); +27–30 min if promoted | ≈1.5 CU screen +1.25–1.35 CU full ≈2.8 CU | Proposal must declare a new mechanism and cite the four cascade patterns; canary 0 confirmed regressions; early abort `(losses≥4 and wins==0)` or `(idx≥25 and losses−wins≥5)`; promote only exact one-sided McNemar p≤0.10 OR (`wins>losses` and mean ΔLP≥+0.15 nats); then one untouched full-448 | **never run**; queued after gate **PASS** | c202 (W355/W356); `.soma/tier1/README.md`; `.soma/failure_wiki/manifest.toml` |
| 2 | **D12-08** SomaAtlas | Sparse dictionary of “skill atoms” over 44 v4.7 1.5B deltas; reconstruct and synthesise 20 unseen pairs | none | 44 carts; 20 unseen pairs; held-out tasks (count not given) | no comparable; not estimated | not estimated (potentially the largest unrun item) | reconstruction within 2 tasks of each original on held-out tasks; ≥1 unseen pair beats both single parents or matches both without drift; every composition degrades → KILL | **never run**; **mandated next call if gate FAIL** | `COLAB_QUEUE_12_MORE_MOONSHOTS_DEC19.md` L57–61; handoff L12; c214 |
| 3 | **Succession** (Gemini Moonshot 1) | Seal a fresh 120–200-task semantic-variant/boundary holdout + twin ladder, evaluate v4.12 once | none | 120–200 fresh tasks | unknown; one full-run eval ≈26–30 min | minting CPU; ~1.25–1.35 CU per full eval | commit seed/hash before outcomes; never select on the sealed set; material drop vs 448 → stop tuning, rebuild baseline; report FreshScore / Twin gaps | never run; required before a champion/generalisation claim | c202 (“W357+ … ~100–200”); `GEMINI_FINDINGS_AUDIT_AND_BUILD_PLAN_DEC19.md` P0.4 and Moonshot 1 |
| 4 | **D12-04** SomaForge | Compile verified skills to the cheapest deterministic C/DSL program and retire the neural call | none | 100 = 5 C99 families × 20 fresh tasks; +100 hidden cases | no comparable (D12-06 30-task eval 368 s is only a lower-bound anchor) | not estimated | ≥90% of tasks run with no forward pass at ≥10× lower charged Joules and no accuracy loss; KILL if only the seen harness passes, compositions fail, or most calls need a neural selector | never run; next unrun D12 priority card | `COLAB_QUEUE_12_MORE_MOONSHOTS_DEC19.md` L29–33, L89; c214 |
| 5 | **CL-01** BO4_NULL_01 | Same frozen 1.5B weights, 20 fresh seeds on `DSU_UNSEEN_10` then `queue_stack UNSEEN_10`; optionally 5 fresh seeds on one KEEP and one KILL | none (adapt the eval path in `skill_graph_probe_v0.py`) | 400 (20 × 2 panels × 10) + optional 100 | no direct figure; the CL-02 480-eval pass is quoted at ~10 min | ~0.5 CU | SD ≥1.5 tasks → mark single-run 10-task BO4 deltas <2 tasks uninformative, require repeat-seed/paired rule; if SD tiny, retire the alarm | never run; “do first” of the 02:05Z skill-graph queue | `COLAB_QUEUE_SKILL_GRAPH_NEXT.md` L30–55; c200 |
| 6 | **CL-02** SG_DOSE_02 | Dose-robust transfer adjacency: 4 skills, all 16 directed pairs, α∈{0.35,0.65,1.05}, 10 tasks/cell | none (adapt `skill_graph_probe_v0.py`) | 480 = 4×4×3×10 | ~10 min (doc) | ≈0.46 CU | a cycle counts only if both directions are positive in the dose average and not negative at any dose; then fresh-panel replication | never run | queue L56–76 |
| 7 | **CL-03** TUITION_CURVE_01 | `dsu_graph_c99` with vs without `queue_stack_c99` prior at steps {0,8,16,32,64}, 2–3 seeds | none (adapt `skill_graph_tuition_pilot.py`) | 200–300 evals + training (2 arms × 5 checkpoints × 2–3 seeds × 10 tasks) | not measured | not estimated | prior cuts median steps-to-target ≥25% AND not explained by its step-0 head start, or ≥+2 tasks at the 64-step endpoint replicated 2/3 seeds; otherwise “head start only” | never run | queue L78–98 |
| 8 | **CL-04** TEACHGAIN_01 | 16 candidate task families, 8-step null-space DPO each, then held-out sibling-family gain vs cheap proxies | none | 16 families (training + sibling eval) | not measured | not estimated | proxy Spearman ρ≥0.5 → curriculum follow-up; if none predicts, direct teaching-gain measurement is the only selector | never run | queue L100–118 |
| 9 | **CL-05** FRESH_EXAM_01 | 12–20 real fix tasks from post-base-checkpoint commits; bare 1.5B vs v4.7 super-cartridge | none | 12–20 tasks, 2 arms | not measured | not estimated | if cartridge gain is neutral/negative while C99 suite positive → record panel-specific claim; no training or alpha selection on this set | never run | queue L120–138; overlaps #3 |
| 10 | **CL-06** SKILL_SEED_01 | Regrow `queue_stack_c99` or `dsu_graph_c99` from a ≤10 KB recipe on a fresh host, no original cartridge | none | 1 skill; 2 fresh runs | not measured | not estimated | ≥80% of the cartridge's held-out gain at comparable training cost, two fresh runs; else record the real information content of a “skill” | never run | queue L140–157 |
| 11 | **T1-03r** (original retrieval/repair candidate) | Residual-only verified-example retrieval / error repair on frontier85 vs matched no-retrieval, equal-budget control | none | frontier85 = 85 (+ canary35) | ≈33 min paired [T1-02R] | ≈1.5 CU | canary 0 regressions; same early-abort + McNemar gate as #1; full 448 only after PROMOTE | **never run — T1-03 ID was consumed by the evaluator-bug audit (c225–228); revive under a new ID** | c202 W355; c225–228 |
| 12 | **W357+ sparse sketch** (Moonshot #8) | Stream 14B once in 4-bit; dump top-32 sparse logits + verified traces for the residual roster; distill with no teacher weights in VRAM | none | 13 residual roster tasks | not measured; 14B pass likely expensive | not estimated | no numeric gate stated beyond “no teacher weights in VRAM”; follow after gate receipt | never run | c202 W357+ |
| 13 | **D12-05** SomaProof | Invariant generation + CBMC/bounded checking on 10 small C99 skills | none | 10 skills | mostly CPU; not measured | low GPU; CPU | ≥5 certificates, no false proof, survives fresh inputs; KILL if the generator just restates the unit tests | never run | D12 queue L37–41 |
| 14 | **D12-09** SomaSymbiosis | Two 1.5B lineages swap tests (not data/weights) for 3 rounds, 8 tests/round/side | none | 48 tests (2×3×8); 2 copies | not measured; multi-session | not estimated | cross-lineage gain ≥5 pp over random-test and data-sharing controls on a fresh family; KILL if formatting/easy-test harvesting | never run | D12 queue L63–67 |
| 15 | **D12-10** SomaConjecture | Kernel-checked micro-maths: ~100 tiny lemmas across 3 micro-domains; train 60 / eval 40 | none | 100 lemmas | not measured | not estimated | ≥10 unseen kernel-verified proofs, no `sorry`/axioms; KILL if template replay only or <2% ceiling | never run | D12 queue L69–73 |
| 16 | **D12-12** SomaOrbit | Group-orbit equivariance over 5 C99 skills, 4 transformations; fine-tune on 3, test the unseen 4th | none | 5 skills × 4 transforms per task | not measured | not estimated | ≥+5 pp on unseen transformations at equal training budget, no loss on originals; KILL if only formatting recovery / semantics break | never run | D12 queue L81–85 |
| 17 | **M8** SomaHand | Factored edit policy: action type + target span, then local payload | none | not specified (design stage) | not measured | not estimated | end-to-end verified solves beat normal completion at equal budget; a prettier invalid patch is KILL | never run | JEPA queue L55–61 |
| 18 | **M9** SomaMode | Enforced Guide → Dry-run → Drive ladder with an outside checker | none | not specified | not measured | not estimated | at matched total tokens improve exact solve or false-done calibration without loss; extra tokens only → park | never run | JEPA queue L63–69 |
| 19 | **M10** SomaPin | State-pinned replay (`spec_hash…verifier_hash…`) vs unconstrained retry / always-re-read | none | not specified | not measured | not estimated | fewer wrong “done” outputs than unconstrained retry and lower cost than always re-reading | never run | JEPA queue L71–77 |
| 20 | **GX-02** | Functional covariance / Bures overlap of adapter deltas in fixed output-neuron basis, per layer-block | none | unspecified; one calibration forward pass | CPU after one forward pass | low | diagnostic only: choose blendable / routed / needs projection before any merge run; not a substitute for T1-03/T1-04 | never run | c211 |
| 21 | **Gemini moonshot 2 — CORE** | Offline replay of W350/351 sample outcomes into a retry/escalate/stop policy, then nested paired experiment vs fixed-12 | none | replay + 448 and fresh set in the later experiment | replay CPU; experiment not sized | ≈0 CU replay | at matched wall time and matched verified-solve count no regression; KILL if “always retry 4, then escalate” matches or overhead eats gain | never run (offline replay is CPU-ready) | `GEMINI_FINDINGS_AUDIT_AND_BUILD_PLAN_DEC19.md` Moonshot 2; `wave350_headroom_results.json`, `wave351_headroom_replication_results.json` exist |
| 22 | **Gemini moonshot 3 — Behavioural Superposition** | Distill the verified outputs of two parents (SQL + `matrix_c99`) into one adapter; 150–300 fresh prompts | none | 150–300 prompts; 2 parents | not measured | not estimated | match stronger parent and improve weaker parent without losing either parent's gains; beats neither → close | never run | same doc, Moonshot 3; P3.1 |
| 23 | **Gemini moonshot 4 — Oracle Mutation Coverage** | 5 tasks/skill × 10 semantic mutants + equivalent variants through the verifier | none | 5 tasks × 10 mutants / skill | mostly CPU | low | target false acceptance <1%; repair/quarantine suspect tasks; gate new KEEPs on mutation coverage | never run; D12-11 was only an adversarial subset, not mutation coverage | same doc, Moonshot 4; P2.2 |
| 24 | **Gemini moonshot 5 — Counterexample Nursery** | Grow 20 verified descendants from each of the 3 cleanest residuals | none | 3 residuals × 20 = 60 descendants | not measured | not estimated | must separate models or show a stable mechanism; trivial copies → discard | never run | same doc, Moonshot 5 |

Notes: D12-02, D12-03 and D12-07 are blocked (§4) and are not repeated here. GX-01, GX-05 and the other zero-GPU analyses are in §6. `GX-03`, `GX-04`, `G1-01..03` are blocked (§4).

---

## 4. (b) Blocked — not dispatchable today

| ID / plan | Blocker | What would unblock it | Evidence |
|---|---|---|---|
| **D12-02** SomaHalo | explicitly “only after J0 passes”; J0-01 is KILL | a new transport mechanism that actually beats DPO-only | D12 queue L17–21; c219 |
| **J1/M6 SomaRay** (incl. repair transport) | J0-01 KILL: “do not open J1/SomaRay repair on the back of Wave 280–294” | new transport evidence | c219; JEPA queue L41–45 |
| **D12-03** SomaCartographer | c221: “no reason to take SomaSplat descendants (D12-03) without a mechanism beating the logistic baseline” | a mechanism that beats logistic/baselines | c221; D12 card L23–27 |
| **D12-07** SomaOracle | **DATA_BLOCKED**: 490-row ledger lacks structured intervention features (alpha, rank, layer, wave, numeric score: 0/490; only 44/490 even have pre-outcome hypothesis) | a normalised intervention ledger from receipts (`D12-07` audit `next`) | `d12_07_somaoracle_data_audit.json`; c222; `D12_07_SOMAORACLE_DATA_AUDIT.md` |
| **G1-01** heavy-tail rescue-budget ranker | no `h_mid` / logit-margin / entropy cache: T1-02R did not capture them (mean_delta_lp=0.0 by construction) | one feature-collection pass with the G-01 cache contract | c217, c218; `j0_01`-era records |
| **G1-02** DPP diversity at matched N | needs the same `h_mid` cache + a diversity-free baseline | same | c210; c218 |
| **G1-03** covariance merge geometry | only after T1-04; only in a fixed basis (not `BᵀB`) | T1-04 result + fixed-basis covariance | c208, c210 |
| **GX-03** heteroscedastic GP queue surrogate | “should not start until T1-02/CL-01 give a credible noise model”; CL-01 never run | GX-01 / CL-01 noise floor | c211 |
| **GX-04** RescueBandit | cannot be fitted from only 13 teacher-rescue residuals; needs a larger task×tier matrix | more recorded task×tier outcomes | c218 |

Also not started for lack of definition: any **scaling** programme is not a queue item (nothing in c200–c245 defines one); a pass at the gate qualifies the reconstruction only.

---

## 5. (c) Already killed / retired — do not reopen without a new mechanism

| Item | Verdict | Why | Evidence path / comment |
|---|---|---|---|
| **J0-01** visible-token transport (360°-JEPA) | **KILL** | 80 paired outcomes: vis_surprisal = DPO-only = 56/80; 3W/3L, p=.656; DPO-only alone 26→56 | `docs/soma-journal/J0_01_CONTROL_REPORT.md`; `j0_01_jepa_controls_summary.json`; c219 |
| **M7-01** SomaDecide / P25 audit | **AUDIT_KILL** | P25 0.9968 vs logistic 0.9987 on the same 16 features; clean-8 logistic 0.9843; leave-family-out both ≈0.93 | `docs/soma-journal/M7_01_P25_LEAKAGE_AUDIT.md`; c220 |
| **D12-01** SomaSplat | **KILL** | Gaussian top-1 .785/.779 vs logistic .855; last-token .76–.80 vs logistic .8975; no +5 pp gate | `docs/soma-journal/D12_01_SOMASPLAT_REPORT.md`; `d12_01_somasplat_summary.json`; c221 |
| **D12-06** SomaResect | **KILL** | vec drop 1, dsu improves +1, sparse drops 3 but collateral vec −5, dsu −2; random control also drops vec; non-selective | `docs/soma-journal/D12_06_SOMARESECT_REPORT.md`; `d12_06_somaresect_summary.json`; c224 |
| **v4.12R sort125** candidate | **KILL (3 runs)** | 424, 422 original-benchmark; 416 corrected; 5.489 MiB | `v412R_sort125_results_summary.json`; `wave338_v412R_corrected_results_run1.json`; c235, c236, c244 |
| Wave-326 sort-teacher regeneration retries | retired | 2 KILL + 1 KEEP cart (CRC 0xAE4928AE); v4.12R lost; handoff says retire | c234, c235; handoff L22–24, L12 |
| More fixed-sampling sweeps | stop | 12-extra 435 == 48-extra 435; W352 total 435 vs ≥440 gate HEADROOM_FAIL | c202; `ROUND_58_STATE_SNAPSHOT.md` |
| More teacher sweeps | stop | 32B had 24 samples on 176/336; ceiling 446/448 is a test-time protocol, not a bundle | c207; c210 |
| literal v4.16 / linear-alpha retry | dead region | failure_wiki hard-rejects linear alpha; the v4.16 “collapse” was not replicated | c202; `.soma/failure_wiki/` |
| Oracle routing, more fixed sampling as a lever | closed | oracle routing only +3 Stage-1 / −3 total | c202; c211 |

Completed (not killed, not open): T1-01 roster; T1-02R NULL_CONTROL_PASS (PASS receipt, 0/85 wins/losses, 1,999.54 s); D12-11 SomaImmune (found 60/100 false positives; hardened 0/100; subsequent bypasses patched); T1-03 evaluator-bug audit (both #176 and #336 are harness defects; 448/448 accounting only, no bundle).

---

## 6. (d) Cheap CPU-only reviews / analyses that can run alongside the GPU

None of these has a script today; all are zero-GPU and need no lease.

| ID / review | What to do | Inputs | Output / gate | Evidence |
|---|---|---|---|---|
| **GX-01** (from c211) | Fit a hierarchical probit/item-response model to the existing per-task failure arrays; get item difficulty/discrimination, arm effects and task×seed variance components | `.soma/tier1/failure_sets_v412_v415_v416.json` (and the saved arrays) | roster-design and noise-floor tool only; if three runs leave identification weak, say so and stop | c211; `ROUND_58_STATE_SNAPSHOT.md` |
| **GX-05** GateStop | Replace fixed one-sided McNemar at sequential looks with a pre-registered e-process (λ=0.5, wealth ≥20 ⇒ α≤0.05 at every stopping time) | existing paired outcomes | anytime-valid KEEP guardrail; no new model | c218 |
| **Verifier-drift reconciliation** (auditor-proposed; no queue ID) | Rerun `test_verify_c99_fixed.py` (7/7), confirm central sha `d89ac6e6…`, diff the 7b1d5d→d89ac6 contract, list which C99 answers could change verdict; decide whether 423 is “same ballpark” only | `soma_v2_engine.py`, `verify_c99_fixed.py`, `T1_03_VERIFIER_ASSERT_HARDENING.md`, `VERIFIER_ISOLATION_PROTOTYPE_NOTE.md` | a one-page comparison-validity note next to the gate receipt; if a legitimate candidate class is newly rejected, 423 cannot be a matched control | §2 sources |
| **D12-07 phase 0 — normalised ledger** | Build a normalised intervention ledger from receipts (pre-outcome config fields, numeric gain, KEEP/KILL, wave id) | 490-row `experiment_ledger.jsonl`, receipts, 44-row hypothesis subset | precondition for the D12-07 leave-one-wave-out test; no GPU | `d12_07_somaoracle_data_audit.json`; c222 |
| **CORE offline replay** (Gemini Moonshot 2) | Replay W350/351 sample outcomes to fit a retry/escalate/stop policy before any GPU experiment | `wave350_headroom_results.json`, `wave351_headroom_replication_results.json`, W352 | policy + comparisons vs `always retry 4, then escalate`; no GPU | Gemini doc Moonshot 2; c202 |
| **Oracle Mutation Coverage** (Gemini Moonshot 4) | 5 tasks/skill × 10 semantic mutants/equivalents through the current verifier | existing reference solutions + harnesses | mutant kill rate / valid-variant survival; mostly CPU; D12-11 is only the adversarial subset | Gemini doc Moonshot 4; c223 |
| **Succession minting** (pre-GPU part) | Commit seed/hash and generate the 120–200 fresh twin tasks before anyone sees outcomes | generators; exposure ledger (not built) | sealed set + hash; then one GPU eval | c202; Gemini Moonshot 1 |

Not runnable yet: **G1-01/G1-02** (no cache), **GX-03/GX-04** (blocked above).

---

## 7. Recommended top 5 ordered actions for the next 24–48 h

1. **Receipt the running Wave-338 gate; pre-register the rule before reading the score.**
   The L4 has been busy since 19:42Z and the only live session is this one; starting anything else competes with it. When `WAVE338_RECOVERY_RESULT` lands, check the bundle sha and the corrected totals, save the line/results locally, and apply §2's rule: sha match + `≥423` = PASS; `≤420` = FAIL → D12-08; 421–422 = INDETERMINATE → one repeat. A pass only “qualifies the reconstruction”; it is not a KEEP and does not unlock scaling. **Cheap kill-shot:** hash mismatch or a repeat sub-421 → close the recovery line, keep v4.7 as fallback, retire Wave-326 sort retries.
2. **Now, zero GPU: reconcile the verifier drift so you know what 423 means.** Confirm `soma_v2_engine.py` is `d89ac6e6…`, rerun the 7/7 regression suite, and write down the four post-423 changes (assert macro, trap macro, preprocessor policy, isolated TUs). Decide whether 423 is a reference band only. **Cheap kill-shot:** if the diff shows a legitimate C99 candidate class would newly be rejected (e.g. function-like macro use), stop treating 423 as a control and budget one matched-verifier baseline run before any capability claim. (There are no archived per-task C99 verdicts from the 423 run to re-score.)
3. **Now, zero GPU: run GX-01 on the existing failure arrays and write the fresh-holdout protocol (seed commitment first).** The 448 is a development set; the same-state sd is 2.68 and no sealed holdout exists. GX-01 gives a sanity-check on the noise floor; the holdout gives the only unbiased future read. **Cheap kill-shot:** if three runs cannot identify a noise floor, say so and stop; if fresh twins cannot be generated or are trivial, discard them rather than spending a GPU run.
4. **On PASS: build and run T1-04 (the next Tier-1 capability candidate) on the 120-record gated roster first.** It is the literal next item in the 14:55Z Tier-1 sequence and carries the pre-registered paired gate. Write the proposal so `failure_wiki.py verify` passes (new mechanism + four cascade pattern IDs); run canary35 then frontier85; go to the untouched 448 only on PROMOTE. **Cheap kill-shot:** any canary regression, or the pre-registered early abort (`losses≥4 and wins==0`; `idx≥25 and losses−wins≥5`), or McNemar p>0.10 → KILL and skip the 448. No linear-alpha retry. *On FAIL: D12-08 SomaAtlas is the mandated next call — pilot the dictionary on 2–3 of the 44 carts first; if reconstruction is already >2 tasks off, kill before fitting all 44.*
5. **If PASS, queue D12-04 SomaForge next and do the CL-01 BO4 repeatability audit before trusting any other 10-task BO4 KEEP.** D12-04 is the next unrun D12 priority and has the largest efficiency payoff; CL-01 is ~10 min / ~0.5 CU and decides whether single-run BO4 deltas smaller than 2 tasks mean anything. **Cheap kill-shot:** SomaForge — a 1-family × 5-task pilot: if programs only pass the seen harness or most calls need a neural selector, KILL before 100 tasks; CL-01 — if SD ≥1.5 tasks, require repeat-seed/paired tests for all future small BO4 claims.

*If only one new GPU experiment can be funded after the gate: T1-04 on PASS; D12-08 on FAIL. If only one zero-GPU task can be done now: the verifier-drift note (§2/§7.2), because it determines whether the gate number is comparable at all.*

*Separate from this #70 queue: the sibling memo in §7b proposes N1-01 SomaCross (residual13 × alternative arms) with a ≤10 min, 0.11–0.41 CU first shot and a pre-registered gate; if the lead accepts that proposal it is cheap enough to slot in beside step 4 on either gate branch. It is not counted in the five actions above because it was not in issue #70.*

---

## 7b. Late-arriving sibling memo (not in issue #70; observed 20:06Z)

`docs/soma-journal/NEXT_MOONSHOTS_LEAD_2026-12-20.md` appeared in the workspace after this audit began. Its own header says “proposal only. Nothing in this file has been run and no result is claimed.” No `N1-*` ID appears in issue #70 at audit time, so I did **not** put these in the ordered #70 queue above; they are a separate proposal acknowledged for the lead. It offers eight new cards:

| New proposal (proposal file only) | One-line test | First-shot cost | Gate (from the memo) |
|---|---|---:|---|
| **N1-01 SomaCross** | Try the non-routed arms on residual13 after a verified failure (156 greedy gens first; 572 for all 44) | ≤10 min, 0.11–0.41 CU | ≥2/13 new solves → frontier85 wins−losses ≥3, McNemar p≤0.05, 0 canary regressions |
| **N1-02 SomaGauge** | Null-calibrated gate / power table from the five same-state runs | CPU hours, 0 CU | null FPR ≤5%, power ≥80% at +3; all five same-state reruns non-KEEP |
| **N1-03 SomaAngle** | Are the 44 DoRA deltas in separable subspaces? (946 pairs) | CPU <1 day, 0 CU | LOO AUC ≥0.8 on ≥8 labelled pairs; ≥10 low-overlap pairs |
| **N1-04 SomaFuzz** | Differential fuzzing of accepted answers vs independent Python references | 3 skills × 10 tasks, ≤0.1 CU | ≥1 accepted-but-wrong; references still pass ≥29/30 |
| **N1-05 SomaDual** | C + independent Python + agreement certificate | 2 skills × 10 tasks, ≤0.1 CU | ≥1 harness-pass rejected by certificate; ≥90% certified |
| **N1-06 SomaEcho** | Test-time in-context teacher traces for residual13 | ≈1–2 min, ≤5 min | ≥2/13 new solves → frontier85 confirm |
| **N1-07 SomaNeedle** | Span-localised verifier-error DPO vs matched whole-output DPO | CPU localisation + 1 skill ≈0.2 CU | span-DPO ≥2 tasks over control; 0 canary |
| **N1-08 SomaWeave** | 20-task two-stage composition panel (4 first) | ≤5 min author/eval | ≤10/20 zero-shot; composed +3, 0 canary |

The memo's own top three are N1-01 → N1-02 → N1-03. If the lead adopts them, **N1-01** is the cheapest capability probe in the whole list (0.11 CU; gate-independent, can run on v4.7 if the gate fails) and **N1-02/N1-03** are zero-GPU. They are not receipts and do not reopen any killed line.

---

## 8. Source index (for the lead)

**Local docs**
- `docs/soma-journal/SOMA_CONSOLIDATED_HANDOFF.md` — recovery gate, last valid record, verifier hardening.
- `docs/soma-journal/V412_SCORE_UNCERTAINTY.md`, `v412_score_distribution_summary.json` — five-run distribution 424.8±2.68.
- `docs/soma-journal/ROUND_58_STATE_SNAPSHOT.md`, `ROUND_59_CONSISTENCY_CHECK.md`, `ROUND_59_EVIDENCE_CHECK.json`.
- `docs/soma-journal/T1_03_VERIFIER_ASSERT_HARDENING.md`, `VERIFIER_ISOLATION_PROTOTYPE_NOTE.md`, `T1_03_SESSION_LOSS_INCIDENT.md`, `T1_03_RESIDUAL_AUDIT.md`, `T1_03_NONDETERMINISM_AUDIT.md`, `T1_03_SOMA_V2_ENGINE.patch`.
- `docs/soma-journal/COLAB_QUEUE_12_MORE_MOONSHOTS_DEC19.md` — D12-01…D12-12 cards (the 12-moonshot queue).
- `docs/soma-journal/COLAB_QUEUE_JEPA_LEAD_MOONSHOTS_NEXT.md` — J0, M6–M10.
- `docs/soma-journal/COLAB_QUEUE_SKILL_GRAPH_NEXT.md` — CL-01…CL-06.
- `docs/soma-journal/COLAB_COORDINATION_JEPA_QUEUE_DEC19_1525Z.md`, `COLAB_QUEUE_JEPA_LEAD_MOONSHOTS_POINTER.md` — ordering / ID collision notes.
- `docs/soma-journal/GEMINI_FINDINGS_AUDIT_AND_BUILD_PLAN_DEC19.md` — P0–P3 and the five original moonshots.
- `docs/soma-journal/GEMINI_LEADS_TO_MOONSHOTS_ADDENDUM_DEC19.md` — J0–J5 queue.
- `docs/soma-journal/J0_01_CONTROL_REPORT.md`, `M7_01_P25_LEAKAGE_AUDIT.md`, `D12_01_SOMASPLAT_REPORT.md`, `D12_06_SOMARESECT_REPORT.md`, `D12_07_SOMAORACLE_DATA_AUDIT.md`, `D12_11_SOMA_IMMUNE_REPORT.md`.
- `docs/trajectories/notes/2026-12-20T19-43-39Z_wave338_v412_recovery_restart.md` — reconstruction + launch.
- `docs/soma-journal/NEXT_MOONSHOTS_LEAD_2026-12-20.md` — late-arriving sibling N1-01…N1-08 proposal memo (observed 20:06Z; not in #70; §7b).

**Receipts / JSON**
- `soma-next/moonshot/wave338_v412_corrected_results.json` (423, elapsed 1645.51 s), `wave338_v412_corrected_comparison.json`.
- `soma-next/moonshot/wave338_v412R_results_run1.json` (424), `_run2.json` (422), `wave338_v412R_corrected_results_run1.json` (416), `v412R_sort125_results_summary.json`.
- `soma-next/moonshot/v412_score_distribution_summary.json`; `wave338_v412_ternary_results.json` (427); `_postpatch.json` (426); `wave338_v412_seeded_results_run1/2.json` (421/427).
- `soma-next/moonshot/j0_01_jepa_controls_summary.json`, `d12_01_somasplat_summary.json`, `d12_06_somaresect_summary.json`, `d12_07_somaoracle_data_audit.json`, `d12_11_somaimmune_summary.json`, `t1_03_combined_verifier_fix.json`.
- `.soma/tier1/roster_v2.json` (35/85/13; sha `b907e22b…`), `.soma/tier1/t1_02r_roster_v2_results.json`, `.soma/tier1/README.md`.
- `.soma-colab-runtime/wave338-recovery/colab-benchmark.log` (start only, 19:42Z); `soma-next/moonshot/experiment_wave338_soma_v412_corrected_benchmark.py`.
- `docs/soma-journal/DURABLE_ARTIFACTS_MANIFEST.json` — sha for bundle, v4.7, v4.12R, verifier.
- `soma-next/moonshot/failure_wiki.py`, `.soma/failure_wiki/manifest.toml` (four cascade pattern IDs in c202).

**Issue #70 comments used (0-based index → URL)**
- c200 — https://github.com/xirtus/soma/issues/70#issuecomment-7858951759
- c202 — https://github.com/xirtus/soma/issues/70#issuecomment-7869184836
- c207 — https://github.com/xirtus/soma/issues/70#issuecomment-7869741548
- c208 — https://github.com/xirtus/soma/issues/70#issuecomment-7869755679
- c210 — https://github.com/xirtus/soma/issues/70#issuecomment-7869775949
- c211 — https://github.com/xirtus/soma/issues/70#issuecomment-7869779736
- c214 — https://github.com/xirtus/soma/issues/70#issuecomment-7870321994
- c217 — https://github.com/xirtus/soma/issues/70#issuecomment-7871563486
- c218 — https://github.com/xirtus/soma/issues/70#issuecomment-7871614627
- c219 — https://github.com/xirtus/soma/issues/70#issuecomment-7872847647
- c220 — https://github.com/xirtus/soma/issues/70#issuecomment-7873003817
- c221 — https://github.com/xirtus/soma/issues/70#issuecomment-7873194775
- c222 — https://github.com/xirtus/soma/issues/70#issuecomment-7873217167
- c223 — https://github.com/xirtus/soma/issues/70#issuecomment-7873275590
- c224 — https://github.com/xirtus/soma/issues/70#issuecomment-7873412404
- c225 — https://github.com/xirtus/soma/issues/70#issuecomment-7873538806
- c228 — https://github.com/xirtus/soma/issues/70#issuecomment-7873586004
- c232 — https://github.com/xirtus/soma/issues/70#issuecomment-7881116732
- c234 — https://github.com/xirtus/soma/issues/70#issuecomment-7886115058
- c235 — https://github.com/xirtus/soma/issues/70#issuecomment-7886678037
- c236 — https://github.com/xirtus/soma/issues/70#issuecomment-7887121291
- c237 — https://github.com/xirtus/soma/issues/70#issuecomment-7887125783
- c238 — https://github.com/xirtus/soma/issues/70#issuecomment-7887159580
- c242 — https://github.com/xirtus/soma/issues/70#issuecomment-7887240419
- c244 — https://github.com/xirtus/soma/issues/70#issuecomment-7893071809
- c245 — https://github.com/xirtus/soma/issues/70#issuecomment-7893458452
