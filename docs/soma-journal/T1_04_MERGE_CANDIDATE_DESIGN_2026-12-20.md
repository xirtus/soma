# T1-04 merge-candidate design — FOLS v1: fp32 orthogonal lobe superposition (sql + matrix_c99)

**Date:** 2026-12-20 (UTC)
**Author:** T1-04 designer (subagent)
**Status:** DESIGN + CPU PREFLIGHT ONLY. No GPU / Colab / model / merge was run by this work; no existing file was modified. The three new files are listed in §9.

**Proposal gate (observed pass):** `failure_wiki.py verify --wiki .soma/failure_wiki --proposal .soma/tier1/t1_04_merge_proposal.json` returns `ok: true`, `epoch: 16`, `missing_relevant: []`, `unknown_citations: []`, `dead_region_hits: []`, all four `cascade448` patterns cited (root `blake3:1ae8d82408e96e45486ace1b38c86df70db44102ead929214b3006f3bcfc904d`).
**CPU preflight (observed):** `experiment_t1_04_soma_merge.py` → `PREFLIGHT_OK`; it also records the awkward facts (only one promotion path, orthogonalisation is nearly a no-op for this pair). See §5–§7.

---

## 0. Bottom line

- **Mechanism id:** `fp32_orthogonal_lobe_superposition_v1` (**FOLS v1**). **Pair:** `sql` + `matrix_c99`. It is a new mechanism id, not a scalar-alpha retry, and the citation gate accepts it because the dead-region test requires the **same** mechanism id (§2).
- **What it does, in one sentence:** for a task routed to `sql`, keep the deployed `sql` DoRA numerator exactly as it is and add the fp32 product-space rank-4 addend of `matrix_c99` only outside the column *and* row subspaces of `sql`'s raw rank-4 addend (and symmetrically for a task routed to `matrix_c99`); then re-apply the same row-norm DoRA. All other 42 arms are byte-for-byte the baseline states. No scalar weight, no sign election, no averaging of factors.
- **Roster exposure is tiny:** only 7 of the 120 roster records have a changed weight state — 2 canary (`41`, `244`) and 5 frontier (`44`, `47`, `238`, `242`, `243`). Of the frontier five, **4 baseline-fail and 1 baseline-pass** (`238`). The only reachable promotion path is therefore **wins=4, losses=0 → exact one-sided McNemar p=0.0625**; a 4–1 result is p=0.1875 and a 3–0 result p=0.125. The `mean ΔLP ≥ +0.15 nats` branch cannot fire: the current benchmark has no calibrated pass/fail logprob readout and `delta_lp` is logged as `0.0` by construction (same as T1-02R).
- **Honest forecast: do not expect a KEEP.** This is a ≤4-flippable-task, zero-margin test of a mechanism with negative-ish prior evidence (rank-4 capacity, TIES/KnOTS KILL, broad Stiefel merges degrade at 10 skills). I put the chance of clearing the pre-registered gate at roughly **1–5%**, and it is not a well-powered experiment. It is a cheap, decisive **kill-shot**, not a promising capability bet.
- **Cheapest next step:** the CPU preflight is free (42 s here) and already passes. If the lead accepts the knife-edge power, an optional ~2 min 7-record micro-pilot (§6) can kill it before the ~33 min / ~1.5 CU full screen. I would not spend the 1.5 CU screen by default.
- **Gate precondition, as seen at 21:05Z:** the unmatched recovery log ends `cascade_total 416` KILL; the **matched-verifier** receipt then landed (log mtime 14:48 local, result mtime 14:51:55 local) as `stage1=356, stage2=71, cascade_total=427, verdict KEEP, bundle_sha256 a9517307…, elapsed 1641.7 s`. The matched-rerun review's band table calls 423 ≤ M ≤ 428 **QUALIFIED (behavioural consistency only)** *if* its hard preconditions hold. I do not adjudicate that gate; the lead must. On FAIL the handoff mandates D12-08 SomaAtlas, not this design.

---

## 1. Inputs read, and the exact baseline state

| Input | What I used |
|---|---|
| `docs/soma-journal/COLAB_QUEUE_12_MORE_MOONSHOTS_DEC19.md` | D12 cards; queue ordering; gate-before-queue language |
| issue #70 comment `2026-12-19T14:55:30Z` (lead Tier-1 gate) | `failure_wiki.py verify` required; new mechanism id + all four cascade patterns; canary 0 confirmed regressions; early abort; McNemar/ΔLP promote; only then one full 448; `cascade448` patterns |
| `docs/soma-journal/NEXT_QUEUE_AUDIT_2026-12-20.md` (row 76, T1-04) | no T1-04 script existed; 120-record screen ≈33 min (T1-02R 1,999.54 s), +27–30 min if promoted; ≈1.5 + 1.25–1.35 CU; warn `v412R_sort125` is not a T1-04 merge receipt |
| `.soma/tier1/README.md` | gate protocol, required per-task fields, wiki root/epoch |
| `.soma/failure_wiki/manifest.toml`, `patterns/`, `incidents/`, `README.md`; `failure_wiki.py` | epoch 16; 10 incidents / 5 patterns; dead fingerprints; `verify_proposal_citations` |
| `.soma/tier1/roster_v2.json`, `t1_02r_roster_v2_results.json`, `t1_02r_task_records.jsonl` | 35 canary + 85 frontier; T1-02R `NULL_CONTROL_PASS`; baseline pass states and seeds |
| `soma-next/moonshot/experiment_t1_02r_roster_v2.py` | `stage1_one`, per-arm load, router, `evaluate_canary`, `FrontierTracker` usage, task-record convention |
| `soma-next/moonshot/experiment_wave338_soma_v412_corrected_benchmark.py` | `ARMS`, `ALPHA_15_MAP`, `verify`, `dora_w15` construction, `eval_items`, retry/Stage-2 protocol |
| `soma-next/moonshot/shadow_gate.py`, `tier1_eval_log.py` | checksum, canary, FrontierTracker, early abort, `build_wave_report`; `make_task_record` |
| `.soma-colab-runtime/wave338-recovery/soma_v412_reconstructed_ternary_44skill.soma_cascade` | baseline bundle used for geometry; sha256 `048ce0ea81baafda3239af165842a7dd6f97ce8fdc049cffe078897a66b632f7`, 44 arms, 5.479 MiB |
| `docs/soma-journal/N1_03_SOMAANGLE_REPORT.md` (+ `n1_03_soma_angle_pairs.csv`) | overlap geometry; 43 distinct payloads; `json == math` identical |
| `soma-next/moonshot/experiment_ledger.jsonl`; merge receipts `wave122/131/137/154/297/298/299/300/312_*` | prior merge outcomes (§2) |

**Baseline structure (verified from the code/report, not re-run):**

- 44 arms × 18 blocks = 792 blocks. Layers `[6,10,14,18,22,25]` × `{q_proj, v_proj, o_proj}`. Decoded as `ΔW = A B`, `A:(d_out,4)`, `B:(4,d_in)`; q/o `1536→1536`, v `1536→256`. All 792 blocks numerically rank 4 (N1-03).
- 29 arms are ternary `pack_ternary_bytes` (e.g. `sql`, `matrix_c99`); 15 are SOMA4BC1 q4. `json` and `math` are **byte-identical payloads** (`1p5b_json.tcart` == `1p5b_math.tcart`, same sha) → only 43 distinct arms. Never use them as a pair.
- `ALPHA_15_MAP.get(arm, 1.0)` is the per-arm DoRA scale: **`sql` = 1.0** (no explicit entry → default), **`matrix_c99` = 1.05**. They are frozen for this proposal; `alpha_band: [1.0, 1.0]` in the JSON means "unit participation of the added lobe", not a new interpolation parameter.
- `verify(arm, raw, target)`: `verify_c99_fenced` for the nine newest arms (`pid_ctrl_c99`, `dsp_filter_c99`, `physics_sim_c99`, `queue_stack_c99`, `color_pixel_c99`, `dsu_graph_c99`, `rle_hist_c99`, `sparse_csr_c99`, `img_conv_c99`), else `verify_35`. **Both `sql` and `matrix_c99` use `verify_35`**.
- Current central verifier: `soma_v2_engine.py` sha256 `d89ac6e63c33b85d065ea7b38839fcc0a138607e65e3d7d34d8afb285d99bba5`. The matched-verifier rerun used `7b1d5d56…` (see review).
- DoRA state, exactly as the benchmark builds it:

```python
bw15[k]  = W0[k]                       # host weight after quantize_spine_asym_4bit_inplace
rn15[k]  = W0[k].float().norm(dim=1, keepdim=True)          # row norms
T_a[k]   = single-cart result of apply_svd_guarded_hive(m15, bw15, [carts15[arm]], orthogonal=True)
D_a[k]   = ALPHA_15_MAP.get(a, 1.0) * (T_a[k].float() - bw15[k].float())   # fp32
dora_w15[a][k] = (rn15[k] * F.normalize(bw15[k].float() + D_a[k], dim=1, eps=1e-8)).to(bw15[k].dtype)
```

- Router: a TF-IDF + embedding ridge classifier (`pred15`); the benchmark evaluates tasks **grouped by the routed arm** and loads that arm's `dora_w15`. T1-02R's task records store the actually-run `arm` and `gold_arm`. Across the 120 roster records they differ once: task 94 (router `proto`, gold `c99`). **All seven sql/matrix-affected records have `arm == gold_arm`.** The preflight derives its affected set from the T1-02R record's `arm` (the weights actually loaded), not from the gold map.
- T1-02R: `NULL_CONTROL_PASS`; canary 0 confirmed regressions; frontier 85 ties; `mean_delta_lp=0.0`; determinism ok; `elapsed_s=1999.54`; task-records sha256 `232218ff1b7037669aced96f34da3cb868d7c1a59e8fdc6d4ab679844dfe0dbe`.

---

## 2. Prior death evidence, and why FOLS is not a dead linear-alpha retry

### 2.1 What the wiki actually dead-letters

Two `cascade448` linear-alpha KILLs are the closed region (from `.soma/failure_wiki/incidents/`):

| wave | knob | result |
|---|---|---|
| 343 / v4.14 | `linear_alpha_merge_cascade`, `dsu_graph_c99|rle_hist_c99|sort_c99|sql`, alpha **0.45** | Stage-1 352, total 424 vs v4.12 355/427 → KILL |
| 348 / v4.16 | `linear_alpha_merge_cascade`, `dsu_graph_c99|matrix_c99|rle_hist_c99|sort_c99|sql`, alpha **0.65** | Stage-1 352, total 420 vs v4.15 357/426 → KILL |

`failure_wiki.verify_proposal_citations` dead-matches only when **all three** of mechanism, canonical adapter-set key, and overlapping alpha_band match. FOLS's mechanism id is different, so there is no dead-region hit — and the CLI confirms `dead_region_hits: []`. **This is a naming/structural gate, not evidence the idea works.** Four other cascade patterns (single-cart swap, seed variance, Stage-2 turn extension) are cited because they are relevant priors and because the gate requires them.

### 2.2 Other merge priors (all in the ledger / merge result receipts)

| receipt | what | outcome |
|---|---|---|
| `wave122_knots_results.json` | KnOTS shared-basis + TIES top-k + DARE + DoRA, 3 skills (c99/proto/dsc, 30 tasks) | naive avg 25/30, **knots_ties_dora 23/30 → KILL** |
| `wave131_stiefel_results.json` | Stiefel-OSRM orthogonalised 6-skill merge, 60 tasks | naive 44/60 → **47/60 KEEP** |
| `wave137_stiefel10_results.json` | same 10 skills | naive 68 → **67 KILL** |
| `wave154_stiefel_c99_results.json` | 6 C99 arms, Stiefel, ternary/fp16 | naive 41/60; stiefel fp16 42; ternary **39 → KILL** |
| `wave297–312_super_*` | orthogonal SVD super-carts, 4/8/16/32 skills | 4-skill 36/40 KEEP, 8-skill 66/80 KEEP, 16-skill 131/160 KEEP, **32-skill 257/320 KILL**, dual-cluster 262/320 KILL — the KEEP does not extend to the widest merges |
| `wave336` (wiki) | single-skill cart swap, rle @0.35 | 422 total vs 423 → KILL |
| `wave333` (wiki) | sort @0.45 seed-variance | 428 then 347; no replicate |
| `wave329` (wiki) | extra Stage-2 turn | no Stage-1 change |

N1-03 additionally audited the merge receipts and found **0 pair-level retention labels**, so geometry→retention is **untested** (not passed, not failed). The old 8×8 zero-shot adjacency probe has 56 directed effects (16 positive / 21 negative / 19 zero, net +1) and *no* geometry correlation; the only positive bidirectional pairs are `queue_stack–dsu`, `queue_stack–vec`, `queue_stack–sparse`. **On the roster those pairs have too few baseline frontier failures to promote** (§5). That is a second, independent reason this card is weak.

### 2.3 Distinguishing FOLS from the dead mechanism and from earlier TIES/Stiefel work

| aspect | dead linear alpha | wave122 KnOTS/TIES/DARE | wave131 etc Stiefel super-cart | **FOLS v1** |
|---|---|---|---|---|
| primary lobe weight | rescaled/interpolated by scalar α | shared basis; TIES trim 0.35 + sign election + mean | sum of QR-orthogonalised deltas, **one** super-cart for all its tasks | **primary numerator is unchanged**; only an orthogonal secondary lobe is added; α_a fixed, no new scalar |
| where | global cascade weights | raw LoRA/shared basis, 3 skills | 6/10-skill single merged cart | pairwise, per block `(layer, proj)`, **two task-conditioned orientations** (a→b and b→a) |
| geometry | — | shared SVD basis | one-sided successive row-space removal | **two-sided** projection off primary's raw column **and** row rank-4 subspaces, in **fp32 full ΔW = A@B** |
| scope | 4–5 arms incl. sql | 3 arms | 6/10 arms | **only sql + matrix_c99** (42 arms unchanged) |
| what it is not | — | sign election / pruning | broad averaging | no trimming, no sign vote, no averaging of factors, no alpha sweep |

In particular this is **not** a literal retry of a killed (mechanism, set, band) region; both `failure_wiki.py verify` and the self-test's design intent check that. It is, honestly, still a weight-space addition of the same family as alpha blending, so interference remains a real failure mode.

---

## 3. FOLS v1 mechanism, exactly

Notation: block `k` ranges over the 18 `(layer, proj)` blocks. `W0[k]` is `bw15[k]`, `r0[k]=rn15[k]`, `α_a = ALPHA_15_MAP.get(a, 1.0)`. `R_a[k] = A_a[k] B_a[k]` is the **raw fp32 rank-4 product addend** decoded from the cart (before host q4 quantisation). `T_a`, `D_a`, `dora_w15[a]` are the baseline constructions in §1.

For ordered pair `(primary p, secondary q)` and every block `k`:

```
# 1. baseline primary state is untouched:  D_p[k] = α_p (T_p[k] − W0[k])
# 2. raw primary product addend's rank-4 bases:
        U_p Σ_p V_pᵀ = svd(R_p[k])        (float32; keep r = #{σ > 1e-9 σ_max}, r = 4 on 792/792 blocks)
# 3. the secondary lobe, orthogonal to the primary on BOTH sides:
        L_{q→p}[k] = (I − U_p U_pᵀ) R_q[k] (I − V_p V_pᵀ)
# 4. candidate numerator = baseline numerator + α_q * L; re-apply the SAME row-norm DoRA:
        W_cand_p[k] = r0[k] ⊙ F.normalize(W0[k] + D_p[k] + α_q L_{q→p}[k], dim=1, eps=1e-8)
# 5. build the reverse orientation for q (swap p,q in 2–4), and not for anything else.
```

Properties, pre-registered:

- `α_q` is the existing frozen scale for the secondary arm (`sql` 1.0, `matrix_c99` 1.05); no new coefficient, no sweep. The band `[1.0, 1.0]` in the proposal means "unit participation of the added lobe".
- No TIES trim / sign election, no DARE random drop, no factor-matrix averaging. The two rank-4 lobes stay **unfused** (rank ≤8 sum); the primary numerator never changes; only a projected secondary lobe is added in fp32.
- The projection is **per-block layer-wise** (18 independent SVDs), no global basis. The q4 effective primary `D_p` is a quantised host delta and not exactly rank 4, which is why the projection basis is the **raw** rank-4 product addend `R_p`, the same object N1-03 measured (it calls that "raw low-rank addend only … no DoRA scale").
- All `k` keys are the same 18 blocks for both arms; shapes `(d_out, d_in)`, A `(d_out, 4)`, B `(4, d_in)` (N1-03 verified ranks 4 and shapes).
- **Evidence boundary:** the preflight's `retained_energy_fraction` (§5) is computed from the raw addends (fp64 SVD), exactly the N1-03 object. The deployed candidate uses the q4 effective primary `D_p` plus the raw secondary lobe. The geometry is a proxy for the deployed operator, not a measurement of it; §7 says so again.
- Guard: if a block's `σ_max == 0` skip; require the rank be the expected 4 (assert on 792/792 in the preflight path; if a block deviates, abort and write no GPU result).
- **State-equality assert:** after building the two candidate dicts, assert that for all 42 other arms the candidate dict is identical (same tensor objects/bytes) to baseline. Any extra difference means a bug → abort.

### 3.1 Implementation notes (so that it uses the *current* benchmark exactly)

The minimal-diff implementation is to copy the benchmark's setup into a new `main` (do not edit the benchmark), acquire `bw15`, `rn15`, `carts15`, and keep the per-arm numerator `D_a` when computing `dora_w15`, then:

```python
# inside the benchmark-style setup, after carts15 / bw15 / rn15 are built:
D_alpha = {}                      # D_a[k] = alpha_a*(T_a[k]-bw15[k]) in fp32
for arm in ARMS:
    a_scale = ALPHA_15_MAP.get(arm, 1.0)
    apply_svd_guarded_hive(m15, bw15, [carts15[arm]], orthogonal=True)
    D_alpha[arm] = {k: a_scale * (getattr(..., "weight").detach().float() - bw15[k].float()) for k in keys15}
    dora_w15[arm] = {k: (rn15[k] * F.normalize(bw15[k].float() + D_alpha[arm][k], 1, 1e-8)).to(bw15[k].dtype) for k in keys15}

p, q = "sql", "matrix_c99"
cand = {a: dict(dora_w15[a]) for a in ARMS}          # 42 untouched arms are the same tensors
for primary, secondary in ((p, q), (q, p)):
    for k in keys15:
        A_p, B_p = carts15[primary][k]               # A:(d_out,4), B:(4,d_in)
        A_q, B_q = carts15[secondary][k]
        R_p = A_p.float() @ B_p.float()
        R_q = A_q.float() @ B_q.float()
        U, S, Vh = torch.linalg.svd(R_p, full_matrices=False)
        r = int((S > 1e-9 * S[0]).sum())             # 4 on all blocks (abort if != 4)
        U, Vh = U[:, :r], Vh[:r]
        L = R_q - U @ (U.T @ R_q)
        L = L - (L @ Vh.T) @ Vh
        cand[primary][k] = (rn15[k] * F.normalize(bw15[k].float() + D_alpha[primary][k] + ALPHA_15_MAP.get(secondary, 1.0) * L, dim=1, eps=1e-8)).to(bw15[k].dtype)
assert all(torch.equal(cand[a][k], dora_w15[a][k]) for a in ARMS if a not in (p, q) for k in keys15)
```

Then copy the benchmark's `stage1_one` (from T1-02R: greedy, then 3 feedback samples at T=0.55 top-p 0.92 if needed), the router, prompts/targets/max_t (`eval_items`) and verification. No Stage 2 before a PROMOTE; for the canary and frontier use the exact T1-02R seeds and per-task records (§4). At most one full 448 after PROMOTE. This is design/pseudocode only; I did not run it and I did not add a full GPU-screen implementation.

### 3.2 Screen pseudocode (what a future implementer should do, in order)

```
0. lead ratifies matched-verifier T1 gate PASS; failure_wiki.verify(proposal) == ok
1. build model, tokenizer, router & eval_items exactly as benchmark lines 276–389;
   bw15, rn15, T_a, dora_w15 as benchmark lines 440–453; then FOLS cand as §3.1
   assert 42 arms' cand == baseline; assert rank 4 on all 792 blocks
2. det = compare_checksums(run_determinism_checksum_from_model(m15, tok, device))
   if not det.ok: abort (no science)
3. canary = evaluate_canary(canary_ids, run_candidate)   # 35, 2-of-3 retry
   if not canary.canary_ok (any confirmed regression): KILL, skip frontier/Stage-2
4. ft = FrontierTracker()
   for idx in frontier_ids:                       # in roster order
       seed = 20261219 + idx                      # T1-02R seed formula
       cp = stage1_one(idx, seed, weights=dora_w15)       # champion
       kp = stage1_one(idx, seed, weights=cand)           # candidate, same seed/padding
       ft.add(idx, champion_pass=cp, candidate_pass=kp, delta_lp=0.0)
       append tier1_eval_log.make_task_record(...) to records
       if ft.aborted_reason: break                 # (losses>=4 & wins==0) or (idx>=25 & losses-wins>=5)
5. frontier = ft.summary(); verdict from promotion_rule + complete + not aborted;
   report = build_wave_report(wave="T1-04", ..., determinism=det, canary=canary, frontier=frontier, verdict=verdict)
   write task_records JSONL atomically (write_task_records returns sha256), print receipt
6. PROMOTE only -> exactly one full-448 with the same candidate builder and current verifier;
   report stage1/total breakdowns + per-task records; no rerun, no threshold retune.
```

---

## 4. Gate, early-abort, promotion — pre-registered exactly

The pre-registered rule is the lead's 14:55Z rule, copied verbatim into the proposal JSON:

- **Phase 0:** two independent 5-prompt logit-checksum passes via `shadow_gate.run_determinism_checksum_from_model`; must agree (`compare_checksums.ok`). Any mismatch → abort before science.
- **Canary35:** `evaluate_canary` with 2-of-3 retry; a task passes on first-attempt pass or ≥2/3; **0 confirmed regressions** required; otherwise KILL before frontier and before any Stage-2.
- **Frontier85:** paired champion/candidate, same per-task seed **`20261219 + idx`**, same decoding/padding (T1-02R used single-prompt forwards, so no padding), same verifier `verify(arm,raw,target)`; feed `FrontierTracker.add(task_id, champion_pass, candidate_pass, delta_lp)`.
- **Early abort:** `(losses >= 4 and wins == 0)` or `(evaluated >= 25 and losses − wins >= 5)`.
- **Promote iff** `wins > losses` and `(exact one-sided McNemar p <= 0.10 OR mean_delta_lp >= +0.15 nats)`. **The ΔLP arm is unreachable here**: the benchmark's verifier produces `(ok, err)`, not calibrated pass/fail logprobs; T1-02R logged `delta_lp = 0.0` for all 85 tasks and `mean_delta_lp = 0.0`; I pre-register the same rather than inventing a post-hoc proxy. So in practice promotion is exactly the McNemar branch.
- **Only after PROMOTE:** exactly one untouched full-448, same code/mechanism, current verifier `d89ac6e6…`; report counts and per-task records regardless of score; no second 448/no retune.
- **On KILL:** no Stage 2, no full 448; write a receipt and (lead action) append an incident to the failure wiki.

### 4.1 Per-task logging (uses the current schema, not counts only)

For each evaluated record, write `tier1_eval_log.make_task_record(...)` via `write_task_records()` (atomic, returns sha256):

- `task_id`, `arm` (router arm actually loaded), `gold_arm`, `seed`;
- `stage1_pass` = **candidate** Stage-1 pass; `champion_pass` = baseline Stage-1 pass; `candidate_pass` = candidate pass; `stage2_pass=False` (no 3B in the screen);
- `delta_lp = 0.0` (by construction, see above); `causal_flip_if_lost = champion_pass and not candidate_pass`;
- extras: `champion_stage1_pass`, `candidate_stage1_pass`, `canary_attempts` for canary records, `phase` / arm etc.

Also save the `FrontierTracker.records` (per-task `outcome`), the canary attempt details, and the raw greedy/sample texts+errors for the seven affected tasks (so a loss has a causal-flip trail). Build the final report with `shadow_gate.build_wave_report(wave="T1-04", ...)`; include `wiki_root`, the four cited pattern ids, determinism status, canary `0/35`, frontier `(w,l,mean_delta_lp,p)`, early-abort savings, verdict. This is the same logging interface T1-02R used (`task_records_sha256` there `232218ff…`). It does not write into any existing file.

---

## 5. The gated-roster exposure and exact power (the awkward part)

From the T1-02R task records (`arm` = router arm; `champion_pass` = baseline state; all 85 frontier were ties in the null control), the **only** records whose weights change under FOLS `(sql, matrix_c99)` are:

| task_id | arm | record | seed | baseline champion_pass |
|---:|---|---|---:|---|
| 41 | sql | canary35 | 910410 | True |
| 244 | matrix_c99 | canary35 | 912440 | True |
| 44 | sql | frontier85 | 20261263 | **False** |
| 47 | sql | frontier85 | 20261266 | **False** |
| 238 | matrix_c99 | frontier85 | 20261457 | **True** |
| 242 | matrix_c99 | frontier85 | 20261461 | **False** |
| 243 | matrix_c99 | frontier85 | 20261462 | **False** |

All other 113 roster records see byte-identical baseline state (asserted in §3.1). Their pass/fail cannot change; evaluating them is protocol box-checking, not extra power.

**Exact reachable outcomes** (T1-02R baseline pass/fail, fixed by the roster; `shadow_gate.mcnemar_one_sided_p` exact):

- affected frontier has **4 baseline failures, 1 baseline pass**. Max possible wins = 4, so `p_min = 2^-4 = 0.0625`.
- Enumerating `w ∈ 0..4`, `l ∈ 0..1` with `w>l and p<=0.10` yields **exactly one** reachable promotion path: **4 wins, 0 losses, p = 0.0625**. I.e. all four baseline failures must flip and `238` must stay pass.
- 4 wins / 1 loss → p = 0.1875 → KILL. 3 wins / 0 losses → p = 0.125 → KILL. 4-2 or worse also KILL.
- canary gate is on **2** affected tasks (`41`, `244`), both 2-of-3-retry; any confirmed regression → KILL immediately.
- `mean_delta_lp >= 0.15` is mathematically unreachable because every `delta_lp` is logged 0.0.

This is not a “the effect may be small” problem: with 4 flippable tasks and a pass to protect, there is **no room for a single loss**. A real but modest effect (e.g. flipping 2 of the 4) cannot promote. **An honest reviewer should treat a KILL here as almost uninformative about the mechanism except when it is a regression.**

`NEXT_QUEUE_AUDIT` row 76 independently lists the same thresholds and says “never run”. Note also that `soma-next/moonshot/v412R_sort125_results_summary.json` has schema `soma.t1_04…` but is the v4.12R sort-teacher candidate, **not** a T1-04 merge receipt (audit L33).

---

## 6. Cheapest pilot (and pair diagnostics)

### 6.1 Free: CPU preflight (already run, 42 s)

`soma-repo/.venv-fnords/bin/python soma-next/moonshot/experiment_t1_04_soma_merge.py` reads the proposal, runs the citation gate, loads the roster/T1-02R records, enumerates the reachable promotion paths above, decodes the rebuilt bundle and computes exact geometry. It **does not touch a model/GPU**. Observed output (`/tmp/t1_04_preflight.json`, rerun with `--out`):

- `preflight_verdict: PREFLIGHT_OK`, `kill_reasons: []`; proposal `ok: true`, epoch 16.
- `max_wins 4`, `max_losses 1`, `p_if_all_affected_failures_flip_no_loss 0.0625`, reachable paths **only** `{wins:4, losses:0, p:0.0625}`.
- geometry: `primary_overlap O = 0.015471068350861468`, `full_delta_frobenius_cosine = 0.006763226689456527` (from N1-03 CSV for `sql,matrix_c99`).
- **retained energy after double-sided orthogonalisation** (share of the raw secondary rank-4 addend's Frobenius energy outside the primary's raw column & row subspaces, fp64 SVD, 18 blocks):
  - `sql` primary ← `matrix_c99`: **0.944464**, block min 0.8185, max 0.9930;
  - `matrix_c99` primary ← `sql`: **0.954888**, block min 0.8446, max 0.9871.
- **Interpretation (important):** the “orthogonal” part deletes only ~4.5–5.6 % of the secondary lobe's energy for this pair. It is therefore nearly a no-op; the operative intervention is a **near-full-strength additive superposition** of the second rank-4 addend on the two arms' routed tasks, followed by row-norm DoRA. That is presumably what makes it “safe” geometrically but is also why the “orthogonalisation mechanism” story is weak for this pair. Do not let the name hide this.
- Pair identity: `json`/`math` are the same payload (cosine 1.0, overlap 1.0) — never a pair; the preflight would raise `pair_contains_identical_payload_arms`. All 903 distinct pairs are above the random-subspace null; `sql+matrix` is 3.24× the rank-4 random expectation 0.004774 (not “orthogonal like random”).
- Note `sql+matrix` has no positive adjacency-probe evidence (`sql` is not in the 8-skill probe); the adjacency prior is *absent*, not positive.

**Preflight kill rule:** if an affected frontier has fewer than 4 baseline failures, no `p<=0.10` McNemar promotion is arithmetically reachable (e.g. 3 wins/0 losses = 0.125) → `PREFLIGHT_KILL` before any GPU. The script implements this.

### 6.2 Pair alternatives (all same mechanism; read from N1-03 CSV + roster)

| pair | O | full ΔW cos | surviving energy (both dirs) | canary affected | frontier affect (fail/pass) | reachable promote paths |
|---|---:|---:|---:|---:|---:|---|
| **sql + matrix_c99** (proposed; queue-named) | 0.01547 | 0.00676 | 0.944 / 0.955 | 2 | 5 (4 / 1) | only 4–0 (p .0625) |
| awk + graph_bfs_c99 | 0.01181 | 0.00197 | 0.966 / 0.961 | 2 | 8 (7 / 1) | 6–1 (.0625), 7–0 (.0078), 7–1 (.0352), 7–2 (.0898) |
| queue_stack_c99 + dsu_graph_c99 | 0.06649 | 0.15426 | 0.659 / 0.700 | 1 | 3 (1 / 2) | none: max wins 1 → p≥.5 (cannot promote) |
| sort_c99 + rle_hist_c99 | 0.13459 | 0.31641 | 0.464 / 0.415 | 2 | 5 (4 / 1) | only 4–0; heavy overlap → projection deletes ~half |
| json + math | 1.0 | 1.0 | 0.0 | 1 | 2 (1 / 1) | identical payloads → forbidden |

- The **power alternative** is `awk + graph_bfs_c99` (lowest O excluding the duplicate, 8 frontier records, 7 baseline failures, real 6–1/7–* tolerance). Its functional prior is absent and selecting it after seeing roster failures changes the proposal's adapter set → a fresh proposal JSON must be verified; it is not what is proposed here.
- The only pairs with positive zero-shot transfer evidence (`queue_stack–dsu/vec/sparse`) have ≤3 affected frontier records and **cannot reach p≤0.10 at all**. That is not a reason to re-map them onto other arms; it is a reason T1-04 as a class is underpowered on this roster.
- Canary35 is one task for each of 35 distinct arms; the roster's `arm_map` covers 43 arms, so **8 of them are unsampled** (`bash`, `graph_dp`, `hash_bloom_c99`, `math`, `physics_sim_c99`, `queue_stack_c99`, `stats_prob_c99`, `str_c99`; `endian_pack_c99` does not appear in the roster at all). A pair-local merge on unsampled arms would bypass the canary safety check. I did **not** exploit that; it is a gate coverage note for the lead.
- I want to be explicit: `sql`/`matrix_c99` is fixed by the queue card and the baseline pass/fail states are roster-construction data, not candidate outcomes. No candidate outcome has been seen (none exists).

### 6.3 Optional ~2 min 7-record micro-pilot (before the official screen)

The smallest GPU kill-shot is to run **only the 7 affected records** at their T1-02R seeds, candidate vs baseline champion (§3.1 `stage1_one`, single prompt, same verify). Approximate cost: T1-02R did 120 records + 85×2 pair calls in 1,999.5 s → one `stage1_one` ≈ 10 s; 2 canary candidate calls + 5×2 frontier calls ≈ 12 calls ≈ **~2 min / ~0.1 CU** (my estimate, not a receipt). Kill immediately if: any canary task is a confirmed 2-of-3 regression; or the 5 frontier records cannot yield 4–0 (i.e. any loss, or <4 wins) — because no other promotion path exists. If it survives, run the full official 35+85 screen for the required receipt (same seeds; results are deterministic per T1-02R) — do not count the micro-pilot as an independent second test. This is optional; the full screen is the gate.

Cost context (from audit/lead notes): screen ≈ 33.3 min / 1.52 CU (T1-02R anchor); full 448 ≈ 27–30 min / 1.25–1.35 CU; the preflight here 42 s CPU. The optional full 448 is only after PROMOTE.

---

## 7. Honesty: what would make me expect success, and why I don't

1. **Prior is negative on the mechanism family.** KnOTS/TIES/DARE on 3 skills lost to naive averaging (23 vs 25/30, wave122). Broad Stiefel super-carts are KEEP at 6 and KILL at 10 / ternary; 32-skill super-carts degrade. The current cascade's strength is per-arm hot-swap of one specialised rank-4 delta; merging removes exactly that specialisation for the affected arms.
2. **Rank-4 capacity / interference.** Every skill is 4 numbers per block. Adding another rank-4 lobe at ~full scale (because the pair's overlap is low, the orthogonal complement keeps 94–95 % of the energy) can change directions where the primary arm's success lives; row-norm DoRA re-normalises to the base norms but does not bound direction change per token. The prior linear-alpha KILLs saw 5–13 Stage-1 task regressions from exactly such global perturbations; our scope is smaller but not mechanistically safer against interference.
3. **No functional prior for this pair.** The geometry is weakly validated (0 labelled pair outcomes, AUC untested); the adjacency probe has no signal, `sql` is not in it, and the positive-adjacency pairs are unpromotable. `sql+matrix` is a low-overlap pair but low overlap is a *hypothesis*, not demonstrated merge safety or benefit.
4. **The "orthogonal" label is nearly vacuous for this pair** (§6.1): only 4.5–5.6 % of the secondary's energy is removed. So I do **not** believe the distinctive orthogonal-lobe part of the story is doing real work here; this is essentially a task-conditioned full-strength superposition with a DoRA cap. If the lead wants a test where orthogonalisation is non-trivial, choose the high-overlap pair `queue_stack+dsu` (surviving 0.66/0.70) — but that has zero promotion power on the roster.
5. **No statistical power.** With only 4 flippable frontier tasks and a pass to protect, the unique promotion path needs all 4 failures to flip and no other loss. A true effect that flips 2 or 3 tasks still yields KILL. So a KILL is only informative about gross regression; a KEEP (should it happen) would be a striking result. **I would not spend ~1.5 CU by default**, and the lead's 14:55Z sequence says on gate FAIL go to D12-08, which is likely the better use of the next budget.
6. What would change my mind: a CPU-only or tiny non-roster probe showing (a) a second-skill raw lobe orthogonalised onto a primary improves held-out tasks of the primary at all (e.g. cross-arm pass matrix), and/or (b) per-block retained energy is in a range where orthogonalisation is meaningful and a direction-shift diagnostic is bounded. Neither exists in the current record. No claim of a KEEP here.

---

## 8. Verification evidence and exact commands (all run by me)

```bash
cd /Users/xmacbookm5/Projects/soma

# 1) citation gate: observed ok=true, epoch 16, dead_region_hits=[], missing_relevant=[]
soma-repo/.venv-fnords/bin/python soma-next/moonshot/failure_wiki.py \
  verify --wiki .soma/failure_wiki --proposal .soma/tier1/t1_04_merge_proposal.json

# 2) CPU-only preflight: observed PREFLIGHT_OK (exit 0), 42 s, no GPU/model
soma-repo/.venv-fnords/bin/python soma-next/moonshot/experiment_t1_04_soma_merge.py \
  --out /tmp/t1_04_preflight.json

# 3) syntax check only (does not import torch)
soma-repo/.venv-fnords/bin/python -m py_compile \
  soma-next/moonshot/experiment_t1_04_soma_merge.py
```

Observed preflight key values: `proposal_verify.ok=true`; `affected_canary35 [41,244]`; `affected_frontier_baseline_fail [44,47,242,243]`; `affected_frontier_baseline_pass [238]`; router-arm disagreement list one entry (`94: proto vs gold c99`); `reachable_mcnemar_promotion_paths [{4,0,0.0625}]`; retained energy **0.944464** (sql primary) and **0.954888** (matrix primary); `p_if_all_affected_failures_flip_no_loss 0.0625`.
I did **not** run: any model load on GPU, any merge, any Colab session, any full-448 evaluation, any write to an existing file, any wiki append.
`failure_wiki.py verify` was run with the venv that has `blake3`; it passed. (A `uv run …` attempt for geometry stalled and was killed; all final geometry numbers came from `soma-repo/.venv-fnords/bin/python`.)

**Gate status evidence at 21:05Z (not my call):** `.soma-colab-runtime/wave338-recovery/colab-benchmark.log` ends `WAVE338_RECOVERY_RESULT … cascade_total 416 … verdict KILL`; `.soma-colab-runtime/wave338-recovery/colab-matched-verifier.log` (mtime 14:48 local) ends `WAVE338_MATCHED_RESULT … stage1_1p5b_ok 356, stage2_3b_rescued 71, cascade_total 427, bundle_sha256 a9517307…, verdict KEEP, elapsed 1641.7`; the result JSON is `wave338_v412_reconstructed_matched_verifier_results_remote.json` (mtime 14:51:55 local). `WAVE338_MATCHED_RERUN_REVIEW_2026-12-20.md` §3's band calls 423 ≤ M ≤ 428 QUALIFIED only if its hard preconditions hold. The lead must ratify. Until then this is a conditional design, not a launch.

---

## 9. Files created (all new; nothing else touched)

- `docs/soma-journal/T1_04_MERGE_CANDIDATE_DESIGN_2026-12-20.md` — this document.
- `.soma/tier1/t1_04_merge_proposal.json` — the proposal for `failure_wiki.py verify` (mechanism id, all four cited pattern ids, `knob_fingerprint` mechanism=`fp32_orthogonal_lobe_superposition_v1`, adapter_set `["matrix_c99","sql"]`, alpha_band `[1.0,1.0]`, merge pair, roster/bundle hashes, affected tasks, the pre-registered gate). Extra keys are ignored by the verifier.
- `soma-next/moonshot/experiment_t1_04_soma_merge.py` — CPU-only Phase-0 preflight / cheap-kill script (citation check, affected-task & exact power enumeration, bundle geometry). It is **not** the GPU screen; the screen remains pseudocode in §3.2/§4.

Nothing was written into `.soma/failure_wiki/`; a KILL incident (if ever run and killed) is a separate append-only action for the lead. `v412R_sort125_results_summary.json` is *not* used.
