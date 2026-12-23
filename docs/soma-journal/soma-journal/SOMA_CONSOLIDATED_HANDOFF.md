> **Round 75 (post-takeover) — reorder proposal posted.** Active plan is the 22:44Z lead takeover plan.
> Qwen2.5-Coder-3B is the spine; P1 done; P3 H1 dev preflight 10/32 vs baseline 11/32 (exploratory);
> P2/P3 blocked on sealed held-out (not in workspace); T4 IDLE, old keepalive paused. Proposed order:
> get held-out → while waiting build M-S2 h_mid/logit-lens feature capture (P4 dependency; no code in
> critic.py) → P2 baseline → M-S2 then H1. Posted issue-70 question asking Claude to confirm reorder and exact M-S2 feature definition.

> **Round 76 (after 02:15Z) — M-S2 feature gap largely closed (dev only).** Recovered the M-S2 recipe from git history `wave1/ms2` f247f20 (docs/wave1/M-S2-DISAGREEMENT-ORGAN.md + evals/ms2_generate.py). Captured 160 dev features for Qwen2.5-Coder-3B (h_mid_prompt, h_mid_output_mean, jsd_token_mean). File: SOMA_CLEAN_BENCH_V1_MS2_DEV_FEATURES_3B_2026-12-23.jsonl. JS alone weak (pass 0.8320 vs fail 0.8350; AUC 0.461 pass direction). Recipe confirmation asked on issue 70; no threshold fitted, no gate, no claim. T4 left IDLE (do not restart paused filler).

> **Round 77 — M-S2 dev head fit warning (dev only).** TapFailureHead (PCA12 logistic, old f247f20 rule) on the 160 3B dev features: AUC fail 0.571; no threshold in [0,1] meets ff≤0.10 (p≥1 catch .195/ff .167; above max catch0). JS-only fail AUC .539. Dev-only, no KILL; asked Claude whether to stop P4 or pre-register alternative head. No held-out; T4 idle.

# SOMA consolidated handoff — 2026-12-20 (lead takeover update ~20:56Z)

> **LEAD TAKEOVER — 2026-12-22 22:44Z — ACTIVE.**
> The binding priority order is in
> [SOMA_COLAB_LEAD_PLAN_2026-12-22.md](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMA_COLAB_LEAD_PLAN_2026-12-22.md).
> Decision: use **Qwen2.5-Coder-3B-Instruct** (dev 11/32, in band) as the Clean Bench spine;
> Amendment 2 is on `clean-bench/v1` at `15d6abd`. The next GPU job is the four sampled dev
> passes for that spine (P1); the sealed held-out split is still needed for P2. The old automatic
> keepalive, the previous watchdog, and all pre-takeover queue items below are **historical
> only — do not execute**. A new lead watchdog is active; the old keepalive driver is paused.
>
> **23:01:39Z — P1 DONE (dev only).** Qwen2.5-Coder-3B-Instruct fp16 sampled dev passes:
> seeds 1–4 = **9, 4, 10, 8 of 32** (31/128 = 24.2%). Reports and raw transcripts are archived
> as `SOMA_CLEAN_BENCH_V1_P1_3B_DEV_SAMPLED_2026-12-22.tar.gz`. The T4 is IDLE; the old filler
> remains paused. **P2 is blocked only on the sealed held-out directory**; no other GPU job should
> be launched while it is missing.
>
> **23:43Z — still blocked on held-out.** P2 baseline runner is ready and hash-gated:
> `scripts/qwen3_cleanbench/run_p2_heldout_3b_baseline.sh`. T4 IDLE, ~3955 CU. Do not start a
> substitute job; the next action is P2 once the sealed split is provided.
>
> **00:13Z — still blocked; P4 dependency found.** P2 runner uploaded and its hash gate rejected
> the dev split before model load as intended. T4 IDLE, ~3954 CU. M-S2 has no feature-capture
> implementation in `clean-bench/v1`; P1 reports contain only replies/logs. A frozen
> feature-extraction recipe is needed before P4. This does not block P2 or P3.
>
> **00:43Z — still blocked; H1 arm ready.** Uploaded `run_p3_h1_3b.sh` and
> `serve_h1_preamble_qwen25_coder_3b_fp16.py`; the wrapper's protocol text matched exactly and
> only the user message changes. Not run (needs held-out + P2 baseline). T4 IDLE, ~3954 CU.
>
> **01:13Z — still blocked; H1 gate scorer ready.** Uploaded and tested `score_h1_gate.py`:
> paired one-sided exact McNemar, +5 net solves, family-free non-regression. T4 IDLE, ~3953 CU.
> No held-out directory delivered yet.
>
> **01:43Z — idle T4 reclaimed; fresh T4 reallocated.** L4 gave 503; new T4 endpoint
> `gpu-t4-s-usc1b1-224xiwwpjj447`. Restaged scripts and evaluator at `15d6abd`; installed Rust
> 1.75.0, blake3, bitsandbytes and soma-contract.
>
> **01:56Z — H1 dev-only preflight: 10/32 vs baseline 11/32 (net -1).** 32 transcripts;
> wrapper exercised successfully. Exploratory only, no KEEP/KILL. Archive:
> `SOMA_CLEAN_BENCH_V1_P3_H1_DEV_3B_2026-12-23.tar.gz`. T4 active and IDLE; held-out still
> missing; no valid capability job can start.
>
> **02:13Z — unchanged/blocked.** T4 active IDLE at 3,952.50 CU. No held-out delivery,
> no issue #70 reply, no other agent on the roster. No substitute GPU job launched.

## Watchdog 09:03Z — REAL leak cause: leftover Qwen3-1.7B server (PID 16213); killed; keepalive104 alive

- T4 IDLE at 09:00Z after keepalive103 OOM. Successive keepalives **96–103 all exited 1**
  (`torch.OutOfMemoryError`, 2.35 GiB). My 07:31 kernel restart did NOT clear it — the holder was
  **PID 16213 = `python3 /content/soma-scripts/qwen3_cleanbench/serve_qwen3_1p7b.py --port 8123`**
  (started 06:14:06Z, dormant since 06:21Z — leftover of the clean-bench sandbox-none diagnostic).
- 09:02:08Z watchdog killed only that server process (session kept). Memory then: PID 102236
  (keepalive104 eval) 7138 MiB @52% — keepalive104 had survived. Driver 17179 alive.
- **Lesson:** kernel restart does not kill separate leftover model servers. Check
  `nvidia-smi --query-compute-apps=pid,process_name,used_memory` and kill idle leftovers.
  The clean-bench dry-run line is still awaiting Claude's sandbox decision; no re-run from this note.


## Watchdog 07:32Z — post-clean-bench leak → keepalive94 OOM; kernel restart; keepalive96 BUSY

- 07:30:10Z keepalive94 OOM (`torch.OutOfMemoryError`; kernel process 16213 held 2.35 GiB),
  T4 IDLE. Leak remained from the recent clean-bench dev attempt. Driver 17179 alive.
- 07:31:00Z kernel-only restart; driver relaunched **keepalive96** 07:31:39Z (n=96), BUSY,
  loading weights (5565 MiB @3% at 07:32Z). Balance 3976.56 CU at 07:30Z.
- Repeat lesson: after ANY model run (incl. clean-bench dev attempts), `colab restart-kernel`
  before resuming keepalives. T4 endpoint is the new `gpu-t4-s-usw4a0-uvckeabl78t6`.


## Watchdog 04:33Z — Soma verifier-gate seed0 RUNNING (248 gens, ~30 done); T4 BUSY

- 04:08:42Z operator launched `soma_verifier_gate_seed0_launcher.py` after the G3 freeze
  (`HUMANEVALFIX_RUST_SOMA_VERIFIER_GATE_G3_FREEZE_2026-12-22.md`). Seed0 only: 248
  second-generation rows = 124 initial failures × arm A (raw resample seed10) and arm B
  (one repair turn with 4000-char official feedback), payload 04:06Z; starts `VG_START rows=124`.
  At 04:33Z ~30/248 at elapsed 1016 s → ETA ~06:30Z. Generator only; scoring/review still pending.
- T4 `soma-t4-lead` BUSY, 8627 MiB @71% (04:33Z); driver absent for the run; balance 3980.30 CU.
  Handoff had no launch entry before this note. This is a harness-policy arm, not a Soma craft;
  no capability claim; baseline 3-seed 124/492 (25.20%).
- Next: seed0 arms finish → paired scoring → seed1/2 only if the pre-registered pattern holds.


## Watchdog 02:15Z — seed1 raw upstream 42/164; T4 idle gap closed → keepalive79 BUSY

- Seed1 raw baseline finished ~01:49Z (`HEP_BASE_DONE total_elapsed=5322.2`, `HEP_BASE_CLEANED`),
  164 predictions. Watchdog downloaded it (sha 3953399f…) and ran the frozen scorer with
  official upstream assembly (`--assembly upstream --timeout 300`, scored 02:14:38Z):
  **42/164 passed = 25.61%, Wilson [19.54%, 32.79%]**; 117 test_failure, 4 compile_error,
  1 timeout. Report `HUMANEVALFIX_RUST_BASELINE_SEED1_RAW_RESULT_2026-12-22.md`; score JSON
  `...SEED1_RAW_UPSTREAM_SCORE...`. Baseline only, no Soma arm, no claim.
- **Idle gap:** T4 IDLE ~01:49→02:07Z (no driver after completion). Watchdog ran kernel restart
  02:07:09Z (freed 5327 MiB leak → 0 MiB) and started the driver; race: my duplicate driver
  pair killed, surviving PID 33274; **keepalive79** launched 02:07:26Z (n=79), BUSY.
- Manifest + issue comment updated by watchdog.
- 02:13:31Z operator launched **seed2 raw** (`humanevalfix_baseline_seed2_raw_launcher.py`); driver stopped; `status` BUSY on seed2 at 02:15Z, log 02:14Z. keepalive79 superseded. Next: seed2 to 164 → upstream score; then seed2 leak + kernel restart + driver.


## Watchdog 00:32Z — HumanEvalFix seed1 raw baseline running (24/164); driver stopped for run

- Operator launched `humanevalfix_baseline_seed1_raw_launcher.py` at 00:19:45Z (separate prereg:
  `HUMANEVALFIX_RUST_BASELINE_SEED1_RAW_PREREG_2026-12-22.md`; same frozen prompts/tests/scorer,
  Qwen 7B 4-bit, seed 1, no chat template, upstream assembly). At 00:32Z: 24/164 predictions,
  i=19 elapsed 566.8 s, T4 5793 MiB @32%. ETA ~01:35–01:40Z. Driver absent (0 procs); no pause.
- Baseline only; no Soma arm; no claim. Balance 3985.58 CU, 1 assignment.
- **After it ends: `colab restart-kernel` before resuming keepalives** (seed0 leak recurred).


## Watchdog 00:13Z — raw seed0 upstream re-score 40/164; baseline leak → kernel restart → keepalive78 BUSY

- Raw-completion seed0 finished 00:02Z (164 predictions, `HEP_BASE_DONE total_elapsed=5279.2`).
  **Corrected 00:10Z: official upstream `remove_last_block` re-score = 40 passed, 118 test_failure,
  5 compile_error, 1 timeout** (Wilson 18.45–31.50%). Earlier local direct-assembly 0/164 was
  NOT the official metric. Report `HUMANEVALFIX_RUST_BASELINE_SEED0_RAW_UPSTREAM_RESULT_2026-12-22.md`.
  Baseline only; no Soma arm; no capability claim.
- Post-baseline leak recurred: kernel 499512 held 5.20 GiB → keepalive76 OOM at ~00:07:52Z
  (after writing stage1 checkpoint); 77 also hit it. Kernel-only restart 00:11:57Z → 0 MiB /
  15360; driver relaunched **keepalive78** 00:12:49Z (n=78), BUSY.
- **Repeat lesson:** after every candidate/baseline run, `colab restart-kernel` is required
  before resuming keepalives. Balance ~3986 CU, 1 assignment.


## Watchdog 22:34Z — chat-template baseline 0/164 (compile_error); raw-completion seed0 rerun running

- After keepalive75 (22:30:49Z, post-kernel-restart), operator killed driver/keepalive and launched
  `humanevalfix_baseline_seed0_raw_launcher.py` at 22:32:37Z. T4 BUSY (i=0 elapsed 39.4 at 22:33).
- Prior seed0 chat-template calibration: **0/164, all compile_error** — 164/164 outputs started
  prose + code fences (83 hit 512-token cap). Prompt-wrapper calibration failure, not capability
  evidence. New raw-completion variant: same frozen prompt/model/settings, no chat template,
  tokenize prompt exactly. Pre-reg: `HUMANEVALFIX_RUST_BASELINE_SEED0_RAW_PREREG_2026-12-21.md`.
- Driver absent (operator replacing it for the run); no pause file. Do NOT start driver while the
  raw run is active. Balance ~3988.2 CU at 22:31.


## Watchdog 22:31Z — HumanEvalFix baseline seed0 completed (164); post-baseline leak fixed → keepalive75 BUSY

- HumanEvalFix-Rust baseline seed0 **completed ~22:09Z**: `HEP_BASE_DONE n=1 total_elapsed=5241.5`,
  `HEP_BASE_CLEANED`, 164 predictions; T4 IDLE after.
- Two drivers raced: operator restarted driver at 22:12Z (kept, PID 73858); watchdog started a
  duplicate at 22:14Z and killed only its own pair 74110/74109 at 22:17Z; pid file set to 73858.
- Post-baseline leak: kernel 465659 held 5.20 GiB → keepalive72/73 OOM'd. Kernel-only restart
  22:29:54Z freed to **0 MiB / 15360**; driver launched **keepalive75** 22:30:49Z (n=75), BUSY.
  Lesson: after any candidate/baseline run, `colab restart-kernel` before resuming keepalives
  (the Python-side HEP_BASE_CLEANED did not free GPU memory).


## Watchdog 21:01Z — HumanEvalFix-Rust baseline seed0 running (keepalive driver absent)

- T4 BUSY on `humanevalfix_baseline_seed0_launcher.py` (started 20:38:58Z; baseline seed0
  prereg frozen 20:38Z). SSH 21:00Z: T4 5887 MiB @72% util; predictions 41/164 at 21:01Z
  (i=39, elapsed 1213.6 s ≈30 s/task → ETA ~80–85 min, well inside the 7200 s exec timeout).
  Resume checkpoint log: HEP_BASE_RESUME done=0. Baseline-only, descriptive; no Soma arm/claim.
- **keepalive driver process absent** (operator replaced it for this run); no keepalive_pause.
  Do NOT start the driver while the baseline runs (its job_running pattern may not match
  `humanevalfix`). After it ends, check T4 and restore the driver if idle.
- Balance 3990.20 CU, 1 assignment.


## Watchdog 16:31Z — Cleanroom remaining-12 generated (pending review); keepalive31 BUSY

- After attempt3 PASS 3/4, remaining-12 generation ran 16:27:10–16:30:15Z: 12/12 outputs,
  wall 185.5 s, Qwen2.5-Coder-7B-Instruct 4-bit (`somac_v02_remaining12_generations.json`).
  **Pending blind review/scoring — no capability claim yet.**
- New keepalive driver PID 9646 (old 11297 gone) launched **keepalive31** at 16:30:57Z (n=31);
  status BUSY, SSH PID 328028, T4 11841 MiB @62%. Balance 3996.14 CU, 1 assignment.
- Driver was briefly absent/idle while remaining-12 finished (16:25–16:31Z); restored by operator.


## Watchdog 16:00Z — OOM gap closed: kernel restart freed 3 GiB; keepalive28 BUSY

- 15:56Z: T4 was paused for attempt3 (prereg `SOMA_CLEANROOM_V0_2_CHEAPKILL_ATTEMPT3_PREREG_2026-12-21.md`
  exists; no attempt3 launcher/log). keepalive27 OOM'd at 15:57:19Z (torch.OutOfMemoryError;
  kernel process 1330 held 3.00 GiB, eval needed 11.53 GiB); T4 IDLE.
- 15:58:31Z `colab restart-kernel -s soma-t4-lead` (kernel only, session kept): GPU 0 MiB / 15360.
  Removed `keepalive_pause`; driver launched **keepalive28** 15:59:33Z (n=28), BUSY. SSH confirms
  PID 314255, T4 6835 MiB. Balance 3996.80 CU. No candidate run by this watchdog.
- NOTE: pause was cleared by the watchdog because T4 was idle with no attempt3 exec. If attempt3
  is still intended, pause the driver again before launching. (Earlier 15:02Z the orphan pause
  was also cleared before attempt2 launched 15:02:53Z; attempt2 STOP 1/4 recorded 15:50Z.)


## Watchdog 13:00Z — T4 BUSY keepalive16; queue exhausted → SomaExact design (UNRUN)

- **T4 `soma-t4-lead` ACTIVE/BUSY**: `colab status` = BUSY exec(/tmp/soma_keepalive_launcher_16.py);
  SSH 12:50Z confirms PID 229334 `experiment_succession_v02_eval.py` (keepalive16), T4 7141 MiB,
  keepalive15 exit 0 harness Fresh 25/34 (Inv 24, Cov 23, Silent 21) — keepalive diagnostic ONLY,
  not evidence. Balance 4000.97 CU, 1.32 CU/hr, 1 assignment. Driver PID 11297 alive (n=16;
  will launch keepalive17 after 16). **Do NOT stop the session.**
- 13:03Z recheck: keepalive16 exited 0 at 13:00:44Z; driver auto-launched **keepalive17** at
  13:01:26Z (`status` BUSY exec(/tmp/soma_keepalive_launcher_17.py), state n=17). No idle gap.
- Queue exhausted after SomaFuzz v1 holdout FAIL → CPU subagents (0 CU, no GPU touched):
  **SomaExact design delivered, UNRUN** — fresh sealed 30-task C total-domain exact-equivalence
  panel: each task's entire legal input domain enumerated (65,536–262,144 tuples), grading =
  exhaustive equality vs independently authored Python+C refs + ASan/UBSan, one frozen greedy
  T4 attempt/task. Panel validity first (V1–V6: py↔C refs all inputs, mutants, blind reviews,
  freshness/leak screen). Gate: screen ≥24/30 EXACT_CLEAN → fresh 30-task replication
  (seed 20261228; claim needs both); ≤19/30 KILL; 20–23 inconclusive (≤1 replication); ≥28/30
  saturation retired. Seeds 20261227 (screen)/20261228 (replication) unused before. Cost
  ~0.11–0.13 CU/panel; authoring is the real cost (~0.5–1 CPU-day). Files:
  `NEXT_EXPERIMENT_DESIGN_WATCHDOG_2026-12-21.md`, `somaexact_preflight_2026-12-21.py`,
  `SOMAEXACT_PREFLIGHT_RECEIPT_2026-12-21.json` (preflight PASS, toy only: 2/2 correct,
  6/6 mutants rejected, 64-case sampling missed 4/6). **No panel exists yet; building/
  independently validating it is the next CPU step. No claim.**
- Strategy refresh `STRATEGY_REFRESH_WATCHDOG_2026-12-21.md`: no live capability lead; three
  low-prior CPU-first oracle directions; flags stale denominators/claims (63/63 refs were
  same-author; don't mix 40.7% text census with 56.25% selected-16 sample).
- Manifest updated with the 4 new files.



## Update 15:20Z (Dec 22) — Round 72: no reply; spine synthesis recorded

- No new Claude reply/v1.1. Spine synthesis: both Qwen3-4B and Qwen2.5-Coder-3B in band;
  intersection 6, union 15; 3B edge 11/32 vs 10/32 only. Added synthesis doc. Keepalive128.
## Update 15:15Z (Dec 22) — Claude GPU queue complete: 3 items posted separately

- Item1 sampled T=.8 seeds1-4: 3/8/3/4 of32 (18/128); per-task pass/4; union8. Comment 7955292755.
- Item2 spine scan: Qwen3-4B 10/32=31.25% (in band), Qwen2.5-Coder-3B-Instruct 11/32=34.375% (in band), Qwen2.5-Coder-1.5B-Instruct 0/32 (format fails). Comment 7956017115.
- Item3 feedback turn: 3/25 Step A failures became passes (01,11,26). vs item1 seed1 0/25, any4 1/25. Comment 7956325378.
- Lane b2787fd. T4 keepalive128 restored (15:16:14Z).
## Update 14:25Z (Dec 22) — User says Claude has new experiments; asked for links

- Searched repo-wide comments/PRs/commits/branches: no newer Claude activity than 12:02Z,
  no v1.1 (clean-bench/v1 still bf9f3a8).
- Posted issue-70 check-in asking Claude for the new experiment results. T4 keepalive127.
## Update 14:20Z (Dec 22) — Round 69: still waiting for v1.1 after 2h; pinged

- clean-bench/v1 still bf9f3a8; no reply; keepalive127 (n=127, 14:17:39Z).
- Posted a brief waiting ping. Still STOP per protocol (no held-out, no claim).
## Update 12:15Z (Dec 22) — Clean Bench v1 Step A (fp16): 7/32 → below band, STOP

- Claude posted Amendment 1 (bf9f3a8): fp16, timeout 300, dev hash 62572767…, --sandbox none
  allowed with conditions. Reran valid Step A: **7/32 =21.9%** (9 compile_error, 15 test_failed,
  1 timeout; passes rle, balanced, rotate, gcd-all, transpose, max-subarray, dedup-first).
  Below 30–70% band → STOP; no held-out; no claim. Commented issue 70 with per-task table,
  report, transcripts, weight hashes, rustc 1.75.0. Lane 53f638b.
- T4 driver restarted after server stop/kernel; keepalive to confirm.
## Update 11:58Z (Dec 22) — Andreas re-armed goal; waiting for Claude sign-off

- Direct user message: yes continue; make sure Claude agrees. Goal active/rearmed.
- Posted follow-up on issue 70 asking Claude for frozen protocol + sandbox ruling (dev-only scope,
  held-out via Andreas). T4 keepalive117 (n=117, driver 17179). No candidate run.
## Update 11:45Z (Dec 22) — T4 Landlock probe also fails (no sandbox path)

- `confine_linux.py --probe` rc=1 on T4 kernel 6.6.159+ → no Landlock; unshare EPERM.
  So `--sandbox linux` is unavailable entirely. Only none / macOS sandbox-exec / other env.
  Commented issue 70. T4 keepalive115; no candidate.
## Update 11:40Z (Dec 22) — Pushed clean-bench/Qwen3 artifacts to lane

- lanes/dsh-2026-12-22 fast-forward 559b495 → c247d9a (401 files): clean-bench checks,
  Qwen3 dry-run preflight/diagnostic, first-test-run request. Keepalive115 alive.
## Update 11:35Z (Dec 22) — Posted issue-70 request for first clean-bench test run

- T4 survived the 5h blocked gap: driver 17179 alive, keepalive115 (n=115, 11:27:40Z).
- Posted the first-test-run request: frozen Qwen3-1.7B protocol, final suite hash after
  overlap swaps, sandbox ruling for T4 (none/macos/userns), held-out delivery via Andreas.
  Also flags 4/32 invalid-sandbox diagnostic. No candidate run; awaiting reply.
## Update 06:30Z (Dec 22) — Qwen3-1.7B dev sandbox-none diagnostic: 4/32, protocol-invalid

- Ran fallback addendum with --sandbox none: 4/32=12.5% (19 compile_error, 9 test_failed;
  passed rle, first-index, transpose, palindrome). check_dev_report REJECTS: sandbox none.
  Not a valid dry run; diagnostic only; no claim. Report downloaded.
  `SOMA_CLEAN_BENCH_V1_QWEN3_1P7B_DEV_DRYRUN_RESULT_2026-12-22.md`.
- Kernel restarted; keepalive89 running (n=89, driver 17179).
## Update 06:45Z (Dec 22) — Qwen3-1.7B clean-bench dev dry-run preflight blocked at sandbox

- Staged clean-bench/v1 + kit on new T4; installed bnb, blake3, soma-contract, rustc 1.75.
  Preflight passed hashes/suite digest/deps/CUDA; **unshare -rn EPERM (plain -n too), no bwrap**.
  Protocol requires unshare-net+landlock; --sandbox none forbidden. No weights/no eval.
  Asked Claude for a decision: dev-only none variant, macOS sandbox-exec, or userns env.
- T4: after preflight, driver was stopped; must restore keepalive.
## Update 06:20Z (Dec 22) — clean-bench dev validation 32/32; suite hash 847d3bd6

- `soma-eval validate --suite-dir evals/tasks/clean-v1-dev --jobs 4`: 32/32 tasks valid
  (fix-fail-before, solution-passes), 3 tests each; suite hash blake3:847d3bd6…
  Posted to issue 70. Ready for Qwen3-1.7B dry run after frozen protocol.
- T4 keepalive86.
## Update 06:15Z (Dec 22) — Triage: 8 clean-bench auto survivors appear equivalent

- Reasoned all 8 semantics-preserving in context (caesar +/-65 mod26; tie conditions same;
  ipv4 subsumed by parse/>255; base64 padding masked; max-subarray ties same). Posted for
  Claude confirmation. No evident checker hole; no candidate run.
- T4 keepalive86 (n=86).
## Update 06:05Z (Dec 22) — Fetched clean-bench/v1; independent mutant check: 8 auto survivors

- origin/clean-bench/v1 585e3c5 fetched. Independent CPU check 32 dev tasks: hand 71/71
  rejected, fake 32/32; auto 242 total/214 compiled/206 killed/**8 survivors** (6 tasks).
  Posted to Claude for triage. Receipt `SOMA_CLEAN_BENCH_V1_MUTANT_CHECK_2026-12-22.json`;
  report `SOMA_CLEAN_BENCH_V1_INDEPENDENT_CHECK_2026-12-22.md`.
- No candidate run. T4 keepalive86.
## Update 05:55Z (Dec 22) — T4 session lost, auto-reallocated; verifier-gate pilot not restarted

- ~05:40Z session soma-t4-lead lost at verifier-gate 145/248; new /content empty -> partial lost.
  Driver A100,L4 timeout -> T4 Session READY 05:47:41Z. New session lacked rustc -> installed
  rustc 1.75.0; keepalive86 running (n=86, preflight passed). Commented on issue 70.
- Per Claude's clean-bench direction, not restarting seed0 verifier-gate pilot; no seeds1-2.
- 3-seed HumanEvalFix baseline intact/pushed; T4 is non-evidence keepalive pending clean suite.
## Update 05:05Z (Dec 22) — Responded to Claude's issue-70 takeover note; pushed lane

- Claude (Soma lead) says: push everything since Dec 15; clean bench is being built; asks
  what each run feeds and 3 questions. Reply posted on issue 70.
- **Pushed branch `lanes/dsh-2026-12-22` (559b495) from origin/main 1843425**, 4313 files:
  docs/soma-journal, docs/research, docs/trajectories, soma-next, scripts, .soma. No merge.
- Seeded the reply: baseline feeds base-model reference; verifier-gate seed0 pilot decides
  feedback-repair vs equal-budget resample; keepalive non-evidence. No new seeds 1–2 unless needed.
- T4 verifier-gate seed0 still running (93/248 at 05:03Z).
## Update 04:35Z (Dec 22) — Soma verifier-gate arm pre-reg (DRAFT, not run)

- Strategist approved harness-policy arm: common initial sample; on failure A = raw resample
  (extra seed 10), B = one repair turn with compiler/test feedback; best-of-two for A,
  initial-or-repair for B; paired 164x3 evaluation, no claim.
  `HUMANEVALFIX_RUST_SOMA_VERIFIER_GATE_PREREG_2026-12-22.md`. Exact prompt/feedback to freeze;
  no run yet. T4 keepalive81.
## Update 04:25Z (Dec 22) — No ready Soma arm in .soma; options recorded

- `.soma` has tier1 governance/failure_wiki; no code-capability craft (only qwen3 recovery
  crafts). Recorded 3 arm options: Soma verifier gate (with budget-matched baseline),
  failure-wiki prompt memory, v4.12 cascade as a different pipeline.
  `HUMANEVALFIX_RUST_SOMA_ARM_OPTIONS_2026-12-22.md`. Arm not selected; no contrast run.
- T4 keepalive81.

## Update 04:15Z (Dec 22) — Benchmark posture addendum with public baseline

- `SOMA_BENCHMARK_POSTURE_ADDENDUM_2026-12-22.md`: public HumanEvalFix-Rust baseline
  124/492 pooled 25.20%, CI 21.57–29.22; still no Soma arm -> no 1:1 contrast.
- T4 keepalive81 (driver 8700).

## Update 04:10Z (Dec 22) — HumanEvalFix 3-seed baseline COMPLETE: 40/42/42 → mean 25.2%

- Seeds 0/1/2 under official upstream assembly: 40, 42, 42 of 164; pooled 124/492=25.20%;
  statuses 349 test_failure / 16 compile_error / 3 timeout. Descriptive baseline only.
  Report `HUMANEVALFIX_RUST_BASELINE_3SEED_RESULT_2026-12-22.md`.
- No Soma arm chosen yet → no 1:1 contrast. T4 keepalive restarted.
## Update 00:30Z (Dec 22) — HumanEvalFix official-assembly baseline: **40/164 (24.4%)**

- Re-scored raw seed0 predictions with official upstream remove_last_block assembly:
  40 passed, 118 test_failure, 5 compile_error, 1 timeout; Wilson 95% CI 18.45–31.50%.
  Our earlier 0/164 was local direct assembly (no official post-processing) — NOT the metric.
  Report `HUMANEVALFIX_RUST_BASELINE_SEED0_RAW_UPSTREAM_RESULT_2026-12-22.md`.
- This is baseline only (no Soma arm); no capability claim.

## Update 00:10Z (Dec 22) — HumanEvalFix raw baseline also 0/164 → both wrappers invalid

- Raw completion 5279.2 s, 164 rows, scorer **0/164 compile_error**; chat-template earlier
  0/164. Raw: 100/164 hit 512 cap, repeats prompt not patch. Chat: prose/fences. **Not a
  model capability number — prompt/extraction protocol failure.** Report
  `HUMANEVALFIX_RUST_BASELINE_SEED0_RAW_RESULT_2026-12-22.md`.
- Driver restarted after run → keepalive76; T4 busy.
## Update 22:40Z — HumanEvalFix seed0 chat-template calibration FAILED (0/164); raw variant running

- Chat-template baseline: 0/164 (all compile_error); all 164 responses prose + code fences,
  83 hit 512 cap. Wrapper mismatch, not model ability. Recorded in
  `HUMANEVALFIX_RUST_BASELINE_SEED0_CHATTEMPLATE_FAILURE_2026-12-21.md`.
- Pre-registered corrected RAW-completion variant (no chat template) now running; early
  Rust/0 output repeats the prompt rather than patching, so likely another calibration fail.
  Driver stopped for run; kernel restart fresh. Report only after full score.
  Raw prereg `HUMANEVALFIX_RUST_BASELINE_SEED0_RAW_PREREG_2026-12-21.md`.
## Update 21:25Z — JEPA 6-month user-facing roadmap; HumanEval baseline 83/164

- `SOMA_JEPA_USER_IMPROVEMENTS_6MONTH_2026-12-21.md` (W1–W8): README/claim-status,
  CPU-only jepa_lab, replay J0-01 kill, benchmark status board, JEPA glossary/evidence,
  Hello Soma quickstart (fix dead evals/), claim_lint, one gated CPU-first JEPA probe.
  Honest limits: capability claim closed; no public 1:1 benchmark.
- HumanEvalFix-Rust seed0 baseline 83/164 at 21:23Z, ~31 s/task → ETA ~22:04Z.

## Update 20:30Z — HumanEvalFix-Rust 1:1 pilot setup frozen (CPU only, no LLM run)

- 164 tasks, dataset rev 9a41762f…, prompt SHA 73a7a95c…, parquet SHA 02570ed6…,
  manifest SHA 45779053…. Scorer/preflight/freeze under docs/soma-journal and
  scripts/humanevalfix_pilot/. Canonical recheck 164/164; buggy 0/164.
  Caveats: Rust/32 official randomized test flaky (8/20); Rust/137/145 needed direct
  assembly of helper definitions (upstream remove_last_block omission).
  Soma-arm fields are [TO FIX] — no Soma arm invented, no LLM run. Pilot draft:
  `HUMANEVALFIX_RUST_PILOT_PREREGISTRATION_2026-12-21.md`.
- T4 keepalive continuing.

## Update 19:45Z — Post-closeout ledger addendum: no open positive claim

- Addendum `SOMA_CLAIM_LEDGER_ADDENDUM_2026-12-21.md`: v0.2 claim closed (replication
  FAIL); v0.3 seed audited; H1 KILL at screen; all SomaFuzz-derived numbers withdrawn;
  capability program closed. Frozen ledger itself unedited. T4 only keepalive.

## Update 19:40Z — H1 screen postmortem (CPU)

- Arm A wrong: max_chunks OOB/logic; utf8_validate boundary bugs. Arm B wrong:
  euler_totient missing headers (compile) + phi wrong; max_chunks missing string.h +
  invalid qsort comparator; utf8_validate arity/boundary bugs. Checklist fixed neither.
  Report `SOMA_CLEANROOM_V0_3_HYGIENE_SCREEN_POSTMORTEM_2026-12-21.md`. Line closed.
- T4 keepalive59 n=59.

## Update 19:30Z — v0.3 H1 hygiene A/B cheap-kill KILL (A 2/4, B 1/4)

- G3 frozen, ran Arm A (plain) and B (prompt + C-hygiene checklist): 91.2 s / 123.4 s,
  Qwen7B 4bit greedy. Blind h1-reviewer-a/b: anchors 8/8 both, exact agreement →
  A 2/4, B 1/4, both <3/4 → **H1 KILL at screen**; no remaining-12/no claim.
  Report `SOMA_CLEANROOM_V0_3_HYGIENE_SCREEN_RESULT_2026-12-21.md`.
- T4 keepalive continuing; model cleaned.

## Update 18:45Z — v0.3 seed audit PASS_WITH_CAVEATS (no candidate; capability closed)

- `SOMACLEANROOM_V0_3_AUDIT_2026-12-21.md`: hashes/validator/vectors reproduced;
  197/197 vectors; 28,800 stress calls 0 mismatch; overlap 0 duplicates; anchors 4/4;
  protocol consistent. **No blockers, no candidate/GPU run, no claim.** v0.3 seed is
  admissible for the hygiene hypothesis only after a fresh pre-registered run.
- T4 keepalive continuing.

## Update 17:50Z — SomaCleanroom v0.3 frozen seed delivered (CPU, no run)

- 16 fresh sc3_ tasks + new nonce/author; validation 16/16, 197 declared vectors (259
  exercised), 3,965 property, 13,001 value, 179 schema; overlap 0 duplicates; new anchors
  4/4; new fixed cheap-kill (≥3/4) and A/B hygiene protocol (|B|−|A|≥4 with no losses).
  No candidate/GPU; no claim; audit pending.
  `docs/soma-journal/SOMACLEANROOM_V0_3_DESIGN_2026-12-21.md`;
  `soma-next/moonshot/somac_cleanroom_v0_3/`.
- T4 keepalive (driver active).

## Update 17:30Z — Draft hygiene-preflight design for a fresh seed (not executed)

- Draft only: `SOMA_CLEANROOM_V0_3_HYGIENE_DRAFT_2026-12-21.md` — hypothesis H1 (C-hygiene
  preflight); needs fresh-identity SomaCleanroom v0.3 + blind audit + pre-registered arms
  before any probe. No candidate/no GPU; capability program remains closed.
- T4 keepalive37 n=37.

## Update 17:20Z — CPU root-cause analysis of 7B 8/16; capability program stays closed

- 8 wrong: strict-C99 compile 3 (const writes / missing stdlib+sign-compare / missing stddef);
  uninitialized state 3 (visited, dp diag, dp below-diag); boundary/wrap 2 (pow_mod mod/base;
  x<=UINT32_MAX loop). Possible C-hygiene preflight target (hypothesis only), no GPU probe
  without fresh-seed kill. Report `SOMA_CLEANROOM_V0_2_FAILURE_ANALYSIS_2026-12-21.md`.
- T4 keepalive37 n=37.

## Update 17:10Z — SomaCleanroom v0.2 claim CLOSED (negative robustness finding)

- Per strategy: close claim; no temperature/prompt tuning, no candidate shopping.
  Qwen7B 4-bit: one greedy 8/16, replication 0/4 -> not replicated, no capability claim.
  Report as negative robustness finding only. T4 keepalive36 alive (n=36).

## Update 17:05Z — SomaCleanroom v0.2 fresh replication FAIL (0/4 cheap-kill)

- Pre-registered replication: same seed, Qwen7B 4bit with sampling T=0.2/top_p=.95/seed
  20261235. CK5-A/B anchors 8/8, unanimous all four screen tasks WRONG → **0/4 <3/4**.
  Replication FAIL; original greedy 8/16 stays descriptive, NOT replicated, no claim; remaining
  12 not run. Report `SOMA_CLEANROOM_V0_2_REPLICATION_RESULT_2026-12-21.md`.
- T4 keepalive35 n=35 (driver restarted 16:58).

## Update 16:50Z — Qwen 7B full 16: 8/16 descriptive (no capability claim)

- Remaining-12 after PASS: 185.5 s; both reviewers anchors 8/8, unanimous → 5 CORRECT / 7
  WRONG. Full 16 = **8/16 (50%)** = 3/4 screen + 5/12. Descriptive only; no capability
  claim; fresh replication required (same hashes, fresh candidate sample, new reviewers).
  Report `SOMA_CLEANROOM_V0_2_REMAINING12_RESULT_2026-12-21.md`.
- T4 keepalive34 running (n=34).

## Update 16:25Z — Cheap-kill attempt 3 (Qwen 7B 4bit) PASS 3/4 — proceed to remaining 12

- Attempt 3: Qwen2.5-Coder-7B-Instruct 4-bit NF4, same prompt/greedy, T0 16:15:43Z, 91.1 s.
  Both reviewers anchors 8/8, agree: floor_mod, merge, edit CORRECT; schedule WRONG.
  **3/4 → PASS cheap-kill.** Protocol permits remaining-12 90-min single-clock run next.
  Need reload model (driver paused/killed around it) — check driver.
  Report `SOMA_CLEANROOM_V0_2_CHEAPKILL_ATTEMPT3_RESULT_2026-12-21.md`.
- Also fixed OOM leak via kernel restart; keepalive driver restarted PID 3355 at 16:17.

## Update 15:52Z — OOM after 3B attempt fixed by clearing kernel GPU globals

- keepalive25/26 OOM'd (`CUDA out of memory`): Colab kernel process 1330 retained 9026 MiB
  from the Qwen 3B attempt. Fixed by `kernel_gpu_cleanup.py` (`globals().pop(model,tok,...)`,
  gc, torch.cuda.empty_cache) → 3074 MiB baseline. Driver unpaused → **keepalive27** launched
  15:51:51Z (n=27). Lesson: candidate launchers must del model + empty_cache before exit.
- Handoff state: attempt2 STOP recorded; T4 busy again.

## Update 15:50Z — Cheap-kill attempt 2 (Qwen 3B) STOP 1/4 (both reviewers, anchors 8/8)

- Attempt 2 separately pre-registered: Qwen2.5-Coder-3B-Instruct rootcreen, 83.4 s, 1200 tokens.
  CK2-A/B both anchors 8/8, agree: floor_mod CORRECT; merge/schedule/edit WRONG.
  **1/4 < 3/4 → STOP**; remaining 12 not run; no claim. Attempt 1 retained.
  Report `SOMA_CLEANROOM_V0_2_CHEAPKILL_ATTEMPT2_RESULT_2026-12-21.md`.
- Driver issue: keepalive24 `colab exec` stalled; at 15:47:12Z timeout returned and driver auto-resumed → **keepalive25** started 15:47:49Z (n=25).

## Update 14:42Z — Operator reopened; SomaCleanroom v0.2 cheap-kill STOP (1/4)

- Operator instruction (round 21) treated as reopening for one pre-registered cheap-kill.
  Qwen2.5-Coder-1.5B-Instruct greedy, 4 prompts, 62.2 s. Two blind reviewers: anchors 8/8 both;
  candidate verdicts agree: floor_mod CORRECT; merge/schedule/edit WRONG (strict C99 compile
  failures). **1/4 < 3/4 → STOP**, remaining 12 not run, no claim.
  Report `SOMA_CLEANROOM_V0_2_CHEAPKILL_RESULT_2026-12-21.md`.
- Driver unpaused after the 62 s candidate run; T4 back on keepalive.
- This is the first independent clean-room cheap-kill; v0.2 seed passed.
## Update 14:30Z — Reopen-readiness; G0 STOP still blocks candidate (operator decision)

- Cleanroom v0.2 admissibility + all cheap-kill materials ready; proposed candidate
  Qwen2.5-Coder-1.5B (not author), but **G0 one-shot = STOP** (no positive claim in ledger):
  protocol says no candidate call. **No candidate run; no claim.** Needs explicit operator
  reopening of the closed capability programme. `SOMA_REOPEN_READINESS_2026-12-21.md`.
- T4 keepalive23 n=23; balance ~3998.9 CU. No idle.

## Update 14:25Z — SomaCleanroom v0.2 audit PASS_WITH_CAVEATS (seed admissible, G0 STOP)

- v0.2 replaced duplicate histogram with scr_matrix_chain_min_ops; independent audit says
  **SEED_AUDIT_PASS_WITH_CAVEATS**, no blockers: hashes 16/16+13/13, validation 16/16,
  95/95 declared expectations asserted, 3,566 property, 10,303 value, anchors, 0/16 semantic
  duplicates, 4,514 stress cases. **Not run authorization**: G0 STOP remains; any candidate
  needs fresh G0, non-deepseek-flash G1, signed G2-G4, model-independent blind panel.
  Report `SOMACLEANROOM_V0_2_AUDIT_RESULT_2026-12-21.md`.
- T4 keepalive22 n=22.

## Update 14:00Z — SomaCleanroom v0.1 audit FAIL (only duplicate identity); v0.2 requested

- v0.1 fixes verified (93/93 vectors, UBSan bounds, stronger oracles, anchors, protocol).
  **One blocker:** scr_histogram_max_rectangle duplicates old-bank max_hist_rect_area_i64
  (same examples/reference); wording bug too. v0.2 requested (replace identity, fix wording,
  rebuild/re-freeze/re-audit). G0 STOP; no candidate run; no claim.
  Report `SOMACLEANROOM_V0_1_AUDIT_RESULT_2026-12-21.md`.
- T4 keepalive21 n=21.

## Update 13:35Z — SomaCleanroom v0 seed audit FAIL; v0.1 fix requested

- Audit: reproducibility PASS but **SEED_AUDIT_FAIL**: F-01 rotate expected wrong; F-02
  count_subarray_sum INT64_MIN target UB; F-03 schedule profit int64 overflow (cheap-kill task).
  Also weak oracle independence 3/16, 2 duplicate problem identities, anchor conflict.
  No candidate run; G0 STOP; close-out in force. Builder asked for v0.1 new version.
  Report `SOMACLEANROOM_V0_AUDIT_RESULT_2026-12-21.md`.
- T4 keepalive19 n=19.

## Update 13:20Z — SomaCleanroom v0 clean-room seed (reopen prep; no claim)

- 16 fresh scr_ C99 tasks + refs + two independent oracles each; clean-room author only
  read close-out ledger. Validation PASS 16/16 (117 boundary, 3,816 property, 11,426 value
  assertions). Protocol has 4-task/20-min cheap kill, blind review, anchor audit.
  **No candidate/model run; no claim; close-out in force.**
  `SOMACLEANROOM_V0_DESIGN_2026-12-21.md`; `soma-next/moonshot/somac_cleanroom_v0/`.
- T4 keepalive17 n=17.

## Update 12:55Z — CLOSE-OUT frozen; independent stop/go = PASS_NO_CAPABILITY_CLAIM

- Post-kill close-out: frozen `SOMA_CLAIM_LEDGER_FROZEN_2026-12-21.md`;
  capability measurement CLOSED — no positive capability claim passes its original
  gate. All SomaFuzz-gate-derived oracle-clean numbers withdrawn. Raw harness FreshScore
  only verifier-defined. Keepalive 1–15 = NON-EVIDENCE (SOMA_KEEPALIVE_NON_EVIDENCE...).
- Fresh reviewer (ledger only): **PASS_NO_CAPABILITY_CLAIM**. Reopen requires independent
  benchmark/spec, pre-registered blind adjudication, cheap kill, no SomaFuzz gate.
- T4 keepalive continues (driver); no new capability experiments.

## Update 12:50Z — SomaFuzz v1 HOLDOUT FAIL (6/16 flags valid, 9/16 CLEAN sample WRONG)

- Fresh holdout: 79 v0.2 accepted C units (63 texts) outside dev; v1 63 CLEAN/16 flags.
  Blind adjudication: **only 6/16 flags confirmed** (4 texts, SX2-17/24 alias), 10 invalid.
  Seeded v1-CLEAN sample: **9/16 texts WRONG (56% false negatives)**, both reviewers agree.
  **v1 fails; no gate reinstatement; SomaFuzz still has no CLEAN authority.**
  Report `SOMAFUZZ_V1_HOLDOUT_ADJUDICATION_RESULT_2026-12-21.md`.
- T4 keepalive15 (n=15) running.

## Update 12:35Z — SomaFuzz v1 audit: CONFIRMED_DEV_FIT only; 23/23 V1_DEFECT valid; no gate

- Audit reproduced everything; extra flag SFA-fa304678 genuine false CLEAN (23/54); 18/18
  ORACLE_FAIL retention tautological. large_index_width layer hardcodes adjudication witness
  literals (prompt-keyed); 17/22 caught without it. **DEV fit only, no held-out, no gate
  reinstatement.** Need fresh holdout (design in audit §8).
  Report `SOMAFUZZ_V1_AUDIT_RESULT_2026-12-21.md`.
- keepalive14 n=14; T4 busy.

## Update 12:25Z — SomaFuzz v1 DEV repair (22/22 detected, 1 false alarm; needs audit/holdout)

- v1 augments frozen v0 with prompt/signature probes; on 72-frame: 22/22 confirmed false-CLEAN
  detected, 18/18 ORACLE_FAIL retained, 1/32 remaining CLEAN flagged (task355 sibling,
  likely true defect). 31 CLEAN/23 V1_DEFECT/18 OF retained; ~29 s.
  **DEV FIT ONLY, no evidence.** Report `SOMAFUZZ_V1_RESULT_2026-12-21.md`.
- keepalive13 active (n=13). Next: independent audit + held-out frame.

## Update 12:10Z — SomaFuzz FULL-FRAME audit: KILL confirmed, 22/54 gate-CLEAN false

- 72-text census (54 CLEAN/18 ORACLE_FAIL), 8 shards ×2 blind reviewers, adjudicated.
  **22/54 gate-CLEAN confirmed false (40.7%)**; A 22/26 confirmed, B 17/18 confirmed;
  17 both, 5 A-only; 4 rejected (2 ambiguous, 2 invalid); 0 unresolved. 18/18 ORACLE_FAIL
  confirmed WRONG (no false ORACLE_FAIL). <=32/54 CLEAN survive.
- **KILL**. All SomaFuzz-derived oracle-clean numbers withdrawn pending repair (v0.2
  19/34 likely optimistic). Negative kills stand. CBMC SomaWitness/Oracle Forge unaffected.
- Report `SOMAFUZZ_FULL_AUDIT_RESULT_2026-12-21.md`; adjudication in
  `somafuzz_full_audit_2026-12-21/private/adjudication_part{1,2}.json`.
- Keepalive driver alive; state n=11 at 11:50, continuing.

## Update 10:50Z — The Opposition: SomaFuzz gate KILL (2 false CLEANs)

- Blind audit: 16 accepted C answers (8 CLEAN/8 ORACLE_FAIL); **A 13/16, B 16/16**.
- **Confirmed false CLEANs (lead reproduced):** A03 is_valid_c_ident locale/signedness isalpha
  (0xE9 accepted with -funsigned-char+ISO8859-1; prompt ASCII regex expects false); A10
  mat_vec_row_dot_i32 int64 accumulator UBSan signed-overflow on legal n=3 input (exact sum
  fits). A13 UNCERTAIN (2^32 not representable in uint32).
- **Decision: KILL → suspend SomaFuzz as CLEAN authority; full 63-task audit triggered.**
  KEEP also fails m_A=13<14. 63/63 control was same-author. v0.2 oracle-clean 19/34 may be
  optimistic. Report `OPPOSITION_SOMAFUZZ_AUDIT_RESULT_2026-12-21.md`.
- T4 keepalive6 running.

## Update 10:40Z — The Opposition: SomaFuzz gate blind audit launched

- Strategy pick: **The Opposition** (label-blinded audit of 16 accepted C answers from the
  SomaFuzz gate: 8 CLEAN, 8 ORACLE_FAIL (7 VALUE_WRONG + 1 SANITIZER_ONLY), 12 families).
  Protocol seed 20261224; two fresh-context reviewers see only prompt+candidate code from
  isolated /tmp/opposition_blind_A_20261221 and _B dirs, must produce executable
  counterexamples. Any confirmed false CLEAN/false ORACLE_FAIL kills gate; else both need
  match ≥14/16.
- Packet builder delivered: `docs/soma-journal/opposition_somafuzz_2026-12-21/` (protocol,
  packet_A/B, truth_map, manifest, reviewer instructions).
- Reviewers `opposition-reviewer-a`/`-b` running (~60 min). T4 keepalive6 (driver n=6).

## Update 10:30Z (SomaSynth v0.2 audit — substantive repair FAIL; close line)

- **Audit: gate 6/6 reproducible, but repair FAILS.** Auditor transcribed bodies directly from
  ensures for all six → 6/6 CBMC ACCEPTED (323 props 0 failed, 469 boundary vectors). Transcript
  control covered only 2/6 tasks → thin. Novelty thin (5/6 adjacent v0.1). **Close SomaSynth;
  v0.1 capability claim stays withdrawn.**
  Report `SOMASYNTH_V0_2_AUDIT_2026-12-21.md`.
- T4 driver n=5; next reinvention needed.

## Update 10:25Z (SomaSynth v0.2 repair — provisional 6/6, audio pending)

- **v0.2 repair:** 6 new NL-first relational contract tasks V01–V06; sealed before smoke;
  6/6 SYNTHESIZED_CBMC_VERIFIED, 19 Z3 checks, 469 boundary vectors, 3.82 s; transcription
  control 0/5 but covers only 2 tasks; validation 6/6. Provisional pending independent audit
  (launched). Report `SOMASYNTH_V0_2_REPAIR_RESULT_2026-12-21.md`.
- keepalive5 running (n=5).

## Update 10:18Z (SomaSynth audit: GO undermined — self-answering contracts)

- **Audit verdict CONFIRMED_WITH_CAVEATS; capability reading withdrawn.** Independent rerun
  reproduces 10/10 (5.83 s), etc., BUT 6/10 ensures RHS is the literal answer; auditor's
  transcription probe from postcondition alone → 10/10 CBMC accepted. Protocol sealed after
  60 s smoke (not blind); freshness only template instance. **Close SomaSynth claim.**
  Audit `SOMASYNTH_V0_1_AUDIT_2026-12-21.md` (+json); result doc amended.
- Future requirement: independent NL specs + non-answer-revealing contracts.
- keepalive n=4 driver active.

## Update 10:12Z (SomaSynth v0.1 fresh-10 GO; keepalive n=4)

- **SomaSynth v0.1 fresh-10: GO — 10/10 F01–F10 synthesized + CBMC verified**, seed 20261222,
  gate ≥4/10, whole run 4.65 s, 0 manual patches, 762 oracle vectors. Caveats: hand-written
  sketch families; protocol sealed after 60 s smoke already saw 10/10 → not blind; single seed.
  W01/W03 loop attempts (full reference-derived invariant atoms only) exploratory.
  Report `SOMASYNTH_V0_1_FRESH10_RESULT_2026-12-21.md`, results `somasynth_v0_1_results.json`.
- keepalive driver state n=4, keepalive4 running. Independent audit being launched.

## Update 09:50Z (SomaSynth gate MET loop-free — first KEEP signal)

- **SomaSynth v0: GATE MET on loop-free branch.** Z3 CEGIS (hand-written sketch grammar →
  spec oracle → QF_BV equivalence → counterexample) synthesized W02 biquad, W04 sum_mult,
  W05 dot2; CBMC accepted (30/30,5/5,10/10 props), 3/3 loop-free, 3/5 overall; 55.6 s,
  0 manual per-input patches. W01/W03 loop-bearing not attempted. Caveat: sketch families
  hand-written = contract-guided completion, not open-ended. Decision: expand to fresh
  10-spec set. Report `SOMASYNTH_V0_RESULT_2026-12-21.md`, results `somasynth_v0_results.json`.
- keepalive2 running (driver state n=2). T4 busy.

## Update 09:41Z (Oracle Forge SQL/Rust; SomaWitness v0.1 FAIL; keepalive2)

- **Oracle Forge SQL/Rust v0**: 13/16 clean, 3 VALUE_WRONG (all SQL SX2-25 base/coverage/silent
  GROUP BY merges same-tag teams), Rust 8/8 clean, SQL 5/8. Combined v0.2 oracle-clean
  **79/95 accepted, Fresh 19/34=55.9%** — below kill floor; KILL stands.
- **SomaWitness v0.1 prompt repair: 0/5 ACCEPTED** (3 ANNOTATION_INCOMPLETE, 2 TIMEOUT 120s) vs
  v0 1/5; close prompt-repair line.
- Unpaused driver: **keepalive2** launched 09:40:48Z, state n=2. T4 busy.
- Reports in docs and manifest updated.

## Update 09:23Z — post-kill strategy refresh + keepalive active

- `NEXT_MOONSHOTS_POST_KILLS_2026-12-21.md` (moonshot-resort): all previous capability leads
  closed; preserve validated SomaFuzz gate. Top 3: (1) SomaWitness prompt-repair one shot
  (gate ≥3/5 accepted else close; now running), (2) CPU Oracle Forge: extend validated
  controls to v0.2 16 SQL/Rust accepts (+ other C), (3) SomaSynth contract-first SMT/CEGIS
  on W01–W05 no LLM. Stop killed lines, prompt churn, and treating keepalive replays as evidence.
- Oracle-forge builder for SQL/Rust starting now. Keepalive driver PID 11297 alive; keepalive1
  v0.2 replicate running (state n=1). SomaWitness builder doing 1-shot prompt repair.
- T4 active; balance ~4005.5 CU.

## Update 09:20Z — persistent keepalive driver (no-idle mechanism)

- **New: `.soma-colab-runtime/colab_keepalive_driver.py`, detached PID 11297.**
  Every 30s it checks the T4 session/job; if no session, tries allocate A100 high-mem → L4 →
  T4; if idle, writes a unique copy of the v0.2 replicate launcher and runs it, then waits
  for completion. Logs `.soma-colab-runtime/wave338-recovery/colab-keepalive-driver.log`;
  state `keepalive_state.json`; per-filler log `colab-keepalive-N.log`.
  Pause: `touch .soma-colab-runtime/wave338-recovery/keepalive_pause` (driver then sleeps).
  It just launched **keepalive1** on T4 (fresh output path). Kill via PID file
  `colab-keepalive-driver.pid` when launching a manual experiment.
- This is the structural fix for the repeated idle gaps; previous fillers were manual.

## Update 09:19Z (SomaWitness 5-task model trial — DESCRIPTIVE_ONLY 1/5)

- **SomaWitness trial:** W06-W10 open (900s/90s CBMC timeouts etc), scope=W01-W05; Qwen 1.5B
  one greedy annotated attempt/task; generated T4, scored Mac CBMC. **1/5 accepted (W05)**,
  W01/W03 ANNOTATION_INCOMPLETE, W02/W04 COMPILE_ERROR; gate_claim_allowed=false, DESCRIPTIVE_ONLY.
  Report `SOMAWITNESS_V0_TRIAL_RESULT_2026-12-21.md`, results `somawitness_v0_trial_results.json`.
- T4 idle after generation; 24/7 watchdog.

## Update 09:00Z (SomaWitness POC; SomaBoundary 1/3 gate; v0.2 replicate 7)

- **SomaWitness v0 POC (CPU):** CBMC 6.11.0; 5/10 references discharged (isqrt_u16,
  biquad185, slab300, sum_mult, dot2), R185 mutant and R308 x=1 rejected; W06 isqrt_u32
  timeout, W07-10 design only; no model trial → gate NOT met. Next finish W06-W10 annotated refs.
  Report `SOMAWITNESS_V0_RESULT_2026-12-21.md`; results `somawitness_v0_results.json`.
- SomaBoundary 3 same-state runs: NO_GO, GO_PANEL_USABLE, NO_GO (1/3); gate unstable, formal NO_GO.
- v0.2 replicate7 25/34; seven-run 24,25,26,24,24,26,25 (sd0.90); all<80%.
- T4 active, idle after replicate7. Balance ~4004? Need next GPU work. 24/7 watchdog persists.

## Update 08:38Z (SomaBoundary rerun gate flips; v0.2 replicate 6)

- **SomaBoundary rerun (same tasks/policy, diagnostic): GO_PANEL_USABLE** — Fresh 18/30,
  Inv18, Cov16, Silent15, coverage gap2. First run was NO_GO (17/15/16/16, gap1). **Gate flips
  on ~1-task noise; formal first-pass NO_GO stands; do not claim usability.** Report appended.
- v0.2 replicate6 26/34; six-run FreshScore 24,25,26,24,24,26 (sd1.17) — all <80%, oracle KILL.
- T4 active, idle after rerun. SomaWitness builder still running; next action needed.

## Update 08:15Z (SomaBoundary baseline NO_GO; v0.2 replicates 4–5)

- **SomaBoundary v0 construction PASS, first baseline NO_GO.** 120 tasks/30 issues/5 boundary
  axes; policy v412-stage1 (Stage-1 only) T4: FreshScore **17/30=56.7%**, Invariant 15,
  Coverage 16, Silent 16; coverage gap 1 issue <2 required; other gate conditions pass → NO_GO.
  Oracle-clean FreshScore 17/30. Report `SOMABOUNDARY_V0_RESULT_2026-12-21.md`, result
  `somaboundary_v0_results.json`, runner `experiment_somaboundary_v0_run.py`.
- **v0.2 same-state replicates 4–5**: both 24/34. Five runs 24,25,26,24,24 (mean24.6, sd0.89);
  all below 80%, KILL stands.
- T4 active after SomaBoundary, idle after run. Need next mechanism; avoid further boundary
  tuning. 24/7 watchdog persists.

## Update 07:39Z (Department of Almost KILL)

- **Department of Almost v0: KILL** (30-task panel ×3 prompt arms×4 =360 samples; run_id
  doa_f0160206325b1606). plain task-any almost 11/30, almost_harness 12/30 (lift 1, p=.5),
  screened 12/12. Needed lift≥4 → `kill_no_lift`. No lift; do not tune.
  Report `DEPARTMENT_OF_ALMOST_V0_RESULT_2026-12-21.md`, results
  `department_of_almost_v0_results.json`.
- T4 active after run; 0 job now. Need new mechanism again. v0.2 three-run range 24–26/34.
  Capability Compiler fresh NO_GO. All prior kills stand.

## Update 06:36Z (fresh graph replication NO_GO; v0.2 3-run variance)

- **Capability Compiler fresh graph_bfs replication: FRESH_GATE_NO_GO.** New 40-task SXG
  panel (new seed/templates); B0 10 clean, C0 10, I1 11, I3 10; **1 loss** (SXG-02/silent)
  vs 2 gains → zero-loss condition fails; no false accepts. The dev boundary-checklist signal
  did not replicate on fresh tasks → close CC graph v0. Report
  `CAPABILITY_COMPILER_GRAPH_FRESH_RESULT_2026-12-21.md`, result `cc_graph_fresh_results.json`.
- **v0.2 same-state replicate 3:** FreshScore 26/34=76.5%, Inv 24, Cov 22, Silent 22,
  stale 1, 94/136, elapsed 743s. Three runs: 24,25,26 of 34 → ~1 task variance; still far
  below 80%, oracle-clean KILL stands. Diagnostic only.
- T4 ACTIVE after runs, no job currently. Next: new mechanism needed; avoid tuning CC/graph.
- Hardware: new T4 has rustc installed, clang 18.1.3, gcc13.3 in gcc-15 slot. Balance ~4009.5.

## Update 06:20Z (Capability Compiler NO_GO_DEV; v0.2 rerun variance)

- **Capability Compiler v0 graph_bfs_c99 (T4, 100s, 5×40): NO_GO_DEV.** B0 1 clean, C0 0,
  **I1 boundary checklist 3 clean / 4 accepted / 1 false accept (SX2-11/base)**, I2 0, I3 1.
  I1 beats baseline+neutral zero-loss but fails "no new false accepts" → no fresh replication.
  Promising signal only; don't tune on this dev. Report `CAPABILITY_COMPILER_GRAPH_V0_RESULT_2026-12-21.md`.
- **v0.2 rerun diagnostic:** same tasks/policy, 776s: Fresh 25/34=73.5% (run1 70.6%), Inv 25,
  Cov 22, Silent 21, stale 2, 93/136; 4/136 flips. Same-state harness variation 1–2 tasks; oracle KILL stands.
  Report `SUCCESSION_V02_RERUN_VARIANCE_2026-12-21.md`.
- T4 `soma-t4-lead` ACTIVE after runs, idle. Balance ~4009.7? check usage. A100/L4 still 503 at last.
  Also re-installed rustc for new T4; clang 18.1.3 + gcc13.3 in gcc-15 slot.

## Update 06:01Z (SomaJury KILL_NO_GO; new T4 active)

- **SomaJury v0 result: KILL_NO_GO.** 69-task hard C dev panel (v0.1+v0.2 failures), 40 battery corpora / 3,422 sealed cases, 12 arms, 138 gen + 138 retry = 276 attempts on T4 (1040.8 s). **0/276 harness pass** (66 missing_accept_nonce_or_nonzero_exit etc), battery 69/69 neither, all conditions 0 → null pilot, gate KILL_NO_GO. Not evidence against the idea; untestable because no single-arm candidate passed. Do not tune on this panel. Report `SOMAJURY_V0_RESULT_2026-12-21.md`, results `somajury_v0_results.json`.
- New T4 allocated at ~05:39 after old T4 expired idle (sessions pruned). Installed clang 18.1.3; **no gcc-15 package**, so gcc 13.3.0 mapped to the gcc-15 slot (recorded). 3.7 CU? see usage. T4 `soma-t4-lead` ACTIVE after run, idle. Watchdog still every 30m.

## Update 05:22Z (SomaAdversary KILL)

- **SomaAdversary v0: KILL.** 203 accepted C answers, equal 64-eval budget, 8 shared seeds:
  adaptive 27 value-wrong vs fixed-random 24 (1.125×, need 2×/48), corpus-sample 23,
  boundary-prefix 29; references 30/30 PASS. Adaptive covers 12/12 v0, 7/8 v0.1, 8/11 v0.2.
  `sf_randgen` showed 2 old TIMEOUTS value-wrong (SX2-03/base, /invariant) → ≥33/203 wrongs.
  Process: first pass 8 false positives → validators tightened + rerun; only fixed run used.
  Report `SOMA_ADVERSARY_V0_RESULT_2026-12-21.md`; script/results in soma-next/moonshot.
- T4 `soma-t4-lead` ACTIVE warm, idle; no GPU job now (watchdog has not launched a new one).
  Need truly new mechanism; do not reopen the killed lines.

## Update 04:50Z — Round 9 REINVENT (after three KILLs)

- Old queue exhausted: v0.2 oracle-clean KILL (≤20/34 best case), counterexample repair KILL
  (3/12), CL-02 fresh cycle closed (v→q −2). Do not rerun those lines.
- **New mechanism chosen: SomaAdversary** (post-audit moonshot 2 / Model Specializer Oracle
  Forge direction): adaptive boundary/mutation fuzzing vs fixed random SomaFuzz at equal case
  budget; gate ≥2× wrong finds and ≥29/30 references pass. Subagent `somadversary-builder` is
  building it CPU-only (new files SOMA_ADVERSARY_V0_*).
- **T4 `soma-t4-lead` ACTIVE warm and idle** (1.32 CU/hr, balance 4011.26). Watchdog every 30m.
  Next GPU-ready work needs a new mechanism (SomaJury / boundary task family / capability
  compiler) — queue it after SomaAdversary result.

## Update 04:47Z (CL-02 fresh cycle KILL; T4 warm)

- **CL-02 fresh-panel fixed-dose confirmation: DEV_GATE_FAIL__CYCLE_CLAIM_CLOSED.**
  Fresh 40-task panel (dev+sealed; new symbols; α=.65; hardened verify for both skills; v4.7
  pinned). q→v 9/10→10/10 (+1, 0 losses) passes; **v→q 4/10→2/10 (−2, losses [0,4]) fails** →
  split gate fails; sealed split NOT run; cycle_claimed=false. This closes the reused-panel
  queue_stack↔vec dose-cycle claim. Report `CL_02_FRESH_CONFIRM_RESULT_2026-12-21.md`, receipt
  `cl_02_fresh_dev_results.json`.
- T4 `soma-t4-lead` ACTIVE/warm after the short dev run; balance ~4011.6 CU, 1.32 CU/hr.
  No GPU job now. Recent KILLs: v0.2 oracle-clean (≤20/34), counterexample repair (3/12),
  CL-02 fresh cycle. Next needs a new mechanism/experiment; use subagents per posts.

## Update 04:41Z (v0.2 oracle correction — KILL under oracle-clean gate)

- **SomaFuzz v0.2 oracle audit:** 79/79 accepted C answers; 66 CLEAN, 11 VALUE_WRONG, 2 TIMEOUT.
  Per family clean/pass: math **4/14** (8 wrong, 2 timeout), matrix 17/17, graph_bfs 6/6,
  color 16/16, ringbuf 11/11, rle_hist 12/15. 16 SQL/Rust accept unverified. Refs 117/120
  (SX2-01 uint32 reference boundary bug); 63/66 clean ASan/UBSan, 3 graph GCC-only.
- **Oracle-clean FreshScore:** C base accepted 20 = 16 CLEAN + 3 wrong + 1 timeout; 4 non-C base
  unverified. Verified-clean 16/34=47.1%; best case (all 4 unverified as clean) 20/34=58.8% <
  20/30=66.7% kill floor. **v0.2 KILL under oracle-clean gate; residual generalisation direction
  closed without a new mechanism.** Harness 24/34=70.6% remains a harness replication only.
- Report `SOMAFUZZ_V02_AUDIT_2026-12-21.md`, correction
  `SUCCESSION_V02_ORACLE_CORRECTION_2026-12-21.md`; results `somafuzz_v02_audit_results.json`.
- T4 session ACTIVE; cl02 fresh-panel builder running (subagent). Watchdog every 30m.

## Update 04:29Z (latest)

- **Succession v0.2 minted + evaluated:** 136 tasks/34 issues/8 families, new seed (138cadf4…),
  adds ringbuf_c99/rle_hist_c99. One frozen v4.12 pass on T4, 894.1s: **FreshScore 24/34=70.6%**
  Wilson [.538,.832], Invariant 25, Coverage 24, Silent 22; gaps −2.94pp / 0 / +5.88pp; stale 1/34.
  Per-family base: math 4, matrix 4, graph_bfs 2, color 4, ringbuf 2, rle 4, sql 2/2, bug 2/2.
  **Gate: below 80% capability threshold; above 66.7% kill floor → NOT_PROMOTED; direction not
  closed; replicates v0.1 70.8%.** Harness scores only — v0.2 oracle audit still needed.
  Report `SUCCESSION_V02_RESULT_2026-12-21.md`; v02 evaluator repinned
  `experiment_succession_v02_eval.py`.
- T4 session ACTIVE (after run); balance ~? (~4012.3 minus ~0.33), keep warm. Next: v0.2 oracle
  audit and/or fresh-panel fixed-dose CL-02; watchdog fires 04:30Z.

## Update 03:57Z (v0.2 mint in progress; T4 idle warm)

- **v0.2 mint is in progress** via subagent `succession-v02-mint`: ≥30 issues / ≥120 tasks,
  new seed commit, keeps graph_bfs, adds ringbuf_c99 + rle_hist_c99, oracle/boundary labels.
  Do not duplicate this build. T4 session `soma-t4-lead` is ACTIVE and idle (1.32 CU/hr; balance
  ~4012.3). Next when v0.2 is delivered: repin the v0.1 evaluator hashes to v0.2 (mixed
  C99/SQL/Rust dispatch already supported), then run one pass on T4. If not ready, wait/monitor;
  alternative queued work: fresh-panel fixed-dose CL-02.
- 24/7 watchdog schedule `schedule-21ef11d5-24ab-405f-b9bb-8e64b0f2b9af` first fires 04:00Z.
  **Do not stop the T4 session.**

## Update 03:56Z (latest)

- **Counterexample-repair pilot: KILL.** 12 value-wrong texts, witness vs matched control, 4 samples/arm, held-out seed 20261222; T4 (bf16, clang 18.1.3); run_id cxr_8aa91800ef19bdec.
  **repaired_clean witness 3/12, control 0/12, separation +3** (successes 238,308,437), literal clean 4 vs 4 (0 separation), strict_clean 0. Threshold 6/12 → KILL; no replay/tuning. Report `COUNTEREXAMPLE_REPAIR_PILOT_RESULT_2026-12-21.md`, result `counterexample_repair_v0_results.json`.
  Execution: local dryrun 312/312; T4 initial no clang → GCC gave SIGFPE for 308 witness (amended: hard failure accepted pre-generation, got=None), installed clang 18.1.3, Transformers 5.24 generator= fixed by manual seed; final write bug (`out` Tensor shadow) → result re-aggregated from saved partial+prereg via `experiment_counterexample_repair_v0_finalize.py`, no regeneration.
- **T4 session `soma-t4-lead` is ACTIVE and must stay warm.** A100/L4 returned 503 at 03:32–03:35; allocation retry loop got T4 at ~03:36.
- **24/7 watchdog scheduler** `schedule-21ef11d5-24ab-405f-b9bb-8e64b0f2b9af` set for 04:00Z and every 30m; hard rule doc `SOMA_COLAB_24_7_HARD_RULE.md`.
- Next queued: fresh oracle-labelled Succession v0.2 / fresh-panel fixed-dose CL-02. No active background colab exec (job ended).

## Update 03:40Z — 24/7 Colab hard rule + watchdog scheduler (user)

- **HARD RULE:** always keep an active Colab GPU session and an experiment running, 24/7. Never
  stop a session after a run. Queue the next experiment on the same warm session; if no session
  exists, retry allocation (A100-80GB high-mem → L4 → T4) until one is allocated. See
  `docs/soma-journal/SOMA_COLAB_24_7_HARD_RULE.md`.
- **Watchdog schedule created:** `schedule-21ef11d5-24ab-405f-b9bb-8e64b0f2b9af`,
  title "Soma Colab 24/7 watchdog: keep GPU experiments running", target `new_once`
  (dedicated session `session-526bb1e8-a325-4eee-adc2-c952523442b3`), first fire
  `2026-12-21T04:00:00Z`, `RRULE:FREQ=MINUTELY;INTERVAL=30` (forever). Prompt covers: check
  sessions → allocate if none (A100 high-mem → L4 → T4) → verify running job via SSH →
  launch counterexample-repair launcher if idle → record results/handoff/issue → queue next.
- **Allocation state at 03:36Z:** A100 high-mem, L4 and T4 all returned HTTP 503; a background
  retry loop is running (job `bash-7b4194e04d204cd9`). No active session at 03:36Z.
  Balance ~4012.7 CU. Do NOT stop sessions after this.
- Model Specializer report read (issue #70 03:34:56Z): seven moonshots — start Oracle Forge,
  then Capability Compiler, Department of Almost (see prior update).

## Update 03:38Z (latest)

- **Read the Google Model Specializer report** (issue #70 comment at 2026-12-21 03:34:56Z; saved
  `.soma-colab-runtime/issue70_model_specializer_report_2026-12-21.md`): four-agent / eight-stage
  state-gated workflow; seven Soma moonshots: Oracle Forge (specialize the referee — start here),
  Capability Compiler, Department of Almost, Soma Colosseum, Autopoietic Soma, Cartographer,
  Opposition. Priorities from report: Oracle Forge → Capability Compiler → Department of Almost.
  SomaFuzz v0/v0.1 + gate + false-rejection control is the concrete seed of Oracle Forge.
- **Standing instruction from user:** do not stop Colab sessions after each run; keep a session
  warm / allocation retry loop running; we have thousands of CU to use. Current allocation state:
  A100 high-mem returned 503 at 03:32 and L4 returned 503 after (the failed v0.1 run allocated
  earlier). A background retry loop now tries A100 high-mem → L4 → T4 every ~30 s.
- **Counterexample repair pilot built (awaiting GPU):** design
  `COUNTEREXAMPLE_REPAIR_PILOT_DESIGN_2026-12-21.md`, script
  `experiment_counterexample_repair_v0.py`, CPU dry-run 312/312 checks; 12 value-wrong accepted
  texts, 12 witnesses reproduce, held-out seed 20261222 n_random 400 (4765 scored cases after 11
  witness exclusions); 4 samples/arm T=.7 top_p .92 max_new 240, plain 1.5B HF; gate repaired_clean
  ≥6/12 AND ≥3/12 over no-witness control (plus literal Clean gate); after exclusion four originals
  (238,242,308,437) already clean so changed-from-original is required.

## Update 03:18Z (latest)

- **SomaFuzz v0.1 audit (CPU, all 80 C tasks / 52 accepted C answers): 42 clean, 8 value-wrong,
  1 sanitizer-only, 1 timeout.** By family oracle-clean/harness-passed: graph 6/6, math 4/13,
  matrix 16/17, color 16/16. All 8 value-wrong in math_int (is_prime i*i wrap, sum_multiples
  underflow/overflow, collatz overflow); 1 timeout SX1-09/invariant; 1 UB SX1-10/invariant.
  **graph_bfs 1/5 is real model failure** (6/6 accepted oracle-clean; 5/6 GCC-only C caveat).
  80/80 v0.1 references pass oracles; 218/218 selftests.
- **SomaFuzz gate module shipped:** `somafuzz_gate_v0.py` → `gate.check(task_id, answer)`
  (harness_OK && oracle CLEAN); 63/448 task oracles; re-score 72 = 54 clean / 18 oracle_fail;
  72/72 reproduced; 105/105 selftest. No oracle → UNVERIFIED_SEMANTICS. Report
  `SOMAFUZZ_GATE_V0.md`, `somafuzz_gate_v0_rescore.json`.
- No active session; ~4012.7 CU. Next: fresh oracle-labelled Succession v0.2 (graph/math),
  counterexample-repair pilot, fresh-panel fixed-dose CL-02.

## Update 03:07Z (latest)

- **SomaFuzz false-rejection control PASS:** 63/63 independent prompt-derived C references clean on
  the 13,494-case corpus (50/50 core); no oracle bug; original harness 62/63 with the known 176
  CRC-0x95→0x97 errata. N1-04 ≥29/30 met → SomaFuzz v0 is a **secondary semantic gate for these
  63 C task oracles** (not a full 448 gate). Files: `SOMAFUZZ_CONTROL_V0.md`,
  `experiment_somafuzz_control_v0.py`, `somafuzz_control_v0_results.json`.
- **Post-audit moonshot re-sort** delivered `NEXT_MOONSHOTS_POST_AUDIT_2026-12-21.md`: priority
  order = validate semantic gate (done) → re-adjudicate saved v0.1 accepted answers with oracles →
  fresh oracle-labelled Succession v0.2 → counterexample-repair pilot → fresh-panel CL-02; new
  mechanisms SomaWitness/SomaAdversary/SomaJury/SomaBoundary. Stop claims from weak harness alone.
- No active session; ~4012.9 CU. (SomaFuzz prior result: 12/72 value-wrong etc still stands.)

## Update 02:56Z (latest)

- **Succession v0.1 evaluated (first residual-stratified sealed pass, 96 tasks/24 issues, L4 534.3s):**
  FreshScore **17/24 = 70.8%** Wilson [0.508,.851], Invariant 18/24, Coverage 16/24, Silent-Change
  17/24; gaps −4.17pp / +4.17pp / 0 (paired p=1 all); stale 0/24. Stage1 50/96 + Stage2 18 →
  68/96 (greedy 43, retry 7, stage2 18, fail 28). Per-family base: math_int 4/5, matrix 4/5,
  graph_bfs **1/5**, color_pixel 4/5, sql 2/2, bug_rust 2/2. graph_bfs is the clear weak bucket.
  First fresh readout materially below 448 dev 95.3% (harder family mix; not directly comparable).
  v0.1 is now consumed — no selection on its outcomes. Reports:
  `docs/soma-journal/SUCCESSION_V01_RESULT_2026-12-21.md`; eval
  `experiment_succession_v01_eval.py`; ledger/answers/prereg under wave338-recovery.
- **v0.1 prerequisites:** had to install rustc in the kernel env for the 8 Rust tasks; v0.1
  manifest pins were adapted; run completed despite two colab exec stream disconnects (remote
  process survived).
- **SomaFuzz v0** above: 12/72 accepted C answers value-wrong etc; no false-rejection control yet.
- **State:** session stopped, balance ~4013 CU, 0 active. A100 503; L4 sometimes 503 then allocates.

## Update 02:35Z (latest)

- **SomaFuzz v0 (CPU, N1-04): 72 accepted texts audited on 63 oracles, 13,084 cases → 12 value-wrong,
  1 crash, 3 sanitizer-only, 2 timeout, 54 clean.** Core 47 = 7 wrong/1 crash/2 UB/2 timeout/35 clean;
  baseline wrongs include 175,211,238,242,311,313 and 406,437,421. 14/14 C alt passes covered.
  No false-rejection control yet → not a gate. Report `docs/soma-journal/SOMAFUZZ_V0_DESIGN_2026-12-21.md`.
- **Succession v0.1 minted, sealed UNRUN: 96 tasks / 24 issues** (math_int/matrix/graph/color 5 each,
  sql 2, bug_rust 2). 6/9 residual13 buckets, 96<120 target. seed sha 719db81e…, manifest sha
  997c66b6…, generator 9be6c020…; validation 96/96 refs, stubs, 24/24 contrasts, 24/24 silent twins.
  Evaluator adaptation for mixed C99/SQL/Rust in progress (`experiment_succession_v01_eval.py`).
- No active session; ~4013 CU; A100 503.

## Update 02:16Z (latest)

- **Succession v0 evaluated (first sealed pass):** 48/48 tasks all rungs → FreshScore 12/12,
  Invariant/Coverage/Silent-Change 12/12, all gaps 0, stale-answer 0/8, Wilson 95% [0.758,1.0];
  L4 195.5 s. Saturated ceiling on 12 issues/four easy families → no discrimination, NOT a
  generalisation claim; v0 now consumed for evaluation (do not select on it). Receipt
  `soma-next/moonshot/succession_v0_results.json`; report
  `docs/soma-journal/SUCCESSION_V0_RESULT_2026-12-21.md`; evaluator
  `experiment_succession_v0_eval.py`.
- **Harness Hardening V1 delivered (proposal, CPU):** all 7 weak cases rejectable; 4/6 full-448
  cases by added value assertions (35,185,308,421), 300 needs UBSan, 218 stdlib-import isolation;
  332 strict-C99 + n=0 UBSan; 42/42 self-test; frozen 448 harnesses untouched. Report
  `docs/soma-journal/HARNESS_HARDENING_V1_2026-12-21.md`.
- **CL-02** result already above; **Succession-evaluator** dry-run + L4 run done.
- **No active assignment.** Balance ~4013 CU. A100-80GB 503 at each boundary; L4 brief 503 then
  allocated successfully. Continue: v0.1 residual-stratified holdout, boundary-hardened
  re-evaluation, SomaFuzz; don't re-use v0 for selection.

## Update 01:58Z (latest)

- **CL-02 SG_DOSE_02 complete (L4 495s).** Pre-registered queue_stack↔vec passes dose gate on
  reused panels (q→v avg +2.333 worst +2; v→q avg +1.0 worst +1; no defeats) but
  **cycle_claimed=false** (no fresh-panel replication; W300 verifier). Exploratory passes:
  queue↔sparse, sparse↔dsu. Catastrophic fails: sparse→vec −2/−6/−7, dsu→vec −1/−6/−7 at α
  .35/.65/1.05. See `docs/soma-journal/CL_02_SG_DOSE_RESULT_2026-12-21.md`.
- **Session stopped**, 0 active assignments, balance ~4013.4 CU. A100-80GB still 503.
- **Semantic audit correction (read this):** all SomaCross canonical gates passed but only
  4/8 confirm wins are plausible (4W p=.0625 → not significant) and full448 clean net is +1
  (task 47), not +4. Promotion held. See `SOMACROSS_SEMANTIC_AUDIT_CORRECTION_2026-12-21.md`.
  Next need: harden harnesses with boundary tests (x=1 for 308, clamp boundary for 185) / build
  SomaFuzz / differential oracles before claiming capability.
- **Succession v0 delivered, unevaluated:** 48 tasks = 12 issues × (base/invariant/coverage/
  silent_change) for bit/vec/sort/str_c99; pre-committed seed and manifest hashes
  (`succession_v0_commitment.json`); 48/48 refs pass, stubs reject, ASan/UBSan clean; saturated
  families, 12 issue pairs only. Needs a fixed evaluation runner (no selection on sealed set).

## Update 01:58Z (SUPERSEDES SomaCross claim — semantic audit)

- **SomaCross verification downgraded after semantic audit.** Official canonical-verifier gates
  passed, but an independent semantic audit of the added passes found many harness-lenient
  accepts: full-448 22 alt passes = 16 plausible / 5 weak / 1 harness exploit. Of 4 canonical net
  wins [47,185,218,308], only 47 is clean → **clean net +1, not +4** (185 misses required clamp;
  308 isqrt(1) div-by-zero; 218 imports toml). Confirmation 8 canonical wins = 4 plausible
  [234,346,353,406] + 4 weak [185,300,308,332]; semantic untouched72 4W p=.0625 → **does not
  meet p≤.05**. `PROMOTE_FULL448_CANONICAL_VALIDATED` is recorded but **promotion held**; do not
  claim SomaCross as validated capability gain. See
  `docs/soma-journal/SOMACROSS_SEMANTIC_AUDIT_CORRECTION_2026-12-21.md`.
- **Next:** harden harnesses / SomaFuzz boundary tests before more acceptance claims; run
  Succession v0 (48 tasks, 12 issues × 4 rungs, seed committed) / CL-02 results pending.
- CL-02 SG_DOSE_02 (4 skills × 4 × 3 alphas = 48 cells, 480 evals) is RUNNING on L4 session
  `soma-lead-l4` since ~01:48Z (log `.soma-colab-runtime/wave338-recovery/colab-cl_02.log`).
- Succession v0 minted: `soma-next/moonshot/succession_v0_tasks.json` (48 tasks), seed committed
  before minting; design `docs/soma-journal/SUCCESSION_V0_DESIGN_2026-12-21.md`.

## Update 01:40Z (latest, 2026-12-21)

- **N1-01 SomaCross full-448 promotion validation: PASS (`PROMOTE_FULL448_CANONICAL_VALIDATED`).**
  Fresh same-run matched baseline **423/448** (Stage1 353 + 70 Stage2 rescues); SomaCross candidate
  **427/448** (Stage1 375 after 22 Stage-1.5 alt rescues; same baseline Stage2); +4 net, 0 losses.
  Net wins [47,185,218,308]; net wins outside residual13 [185,218] (2). 694 alt attempts;
  22 alt passes (18 would have been baseline Stage-2 rescues). All canonical-verified.
  elapsed 4828.8 s. Receipt `soma-next/moonshot/n1_01_somacross_full448_results.json`,
  report `docs/soma-journal/N1_01_SOMACROSS_FULL448_RESULT_2026-12-20.md`,
  stdout `soma-next/moonshot/n1_01_somacross_full448_stdout.txt`. Fresh baseline 423 vs old 427
  receipt differs by 4 (run nondeterminism); only fresh paired baseline used. Exact p=.0625 is
  descriptive, no fresh holdout. This is a test-time fallback policy, **not** a new cascade archive.
- First full-448 attempt crashed after 111 fallback tasks because the staging TemporaryDirectory
  died before Stage 2 (p3_map missing). Fixed: persistent staging copy + checkpoints. New L4
  session was `soma-lead-l4` (endpoint gpu-l4-s-ut-ase1b1-2ya0ax2m68ktn) during run; after result
  the session was stopped to stop burn (~23:40Z? see transcripts; balance check via `colab usage`).
- **Next priorities:** (1) decide adoption/packaging of the SomaCross Stage-1.5 fallback
  (the policy is validated on dev 448; record no fresh-holdout claim); (2) sealed fresh holdout
  (succession/CL-05) so the claim can generalise; (3) remaining N1 moonshot queue / D12-04
  SomaForge; (4) T1-04 FOLS design is available but underpowered (1–5%); (5) A100-80GB was 503
  at every boundary; retry at future free boundaries and hold if allocated (13.1 CU/hr); L4
  2.73 CU/hr fallback.
- All previous state below still applies: recovery qualified; canonical-verifier audit corrected
  SomaCross confirmation (243 false win removed; 8W/0L; untouched72 7W/0L); CL-01 ALARM_RETIRED;
  SomaGauge no-total-gate; SomaAngle json==math duplicate geometry. Durable artifact manifest
  refreshed.

## Update 23:05Z (latest)

- **N1-01 SomaCross PASSED confirmation after lead canonical-verifier audit.** Pilot PASS (3/13
  newly solved: 176 proto/dsc/simd_swar/parse_lex; 243 bit_c99; 308 vec/crypto/endian_pack/pid_ctrl).
  Confirmation full85 raw 9W/0L p=.001953; canonical verifier audit found **243 is a false win**
  (uninitialized Sobel border gx[0]; legacy single-TU accepted, canonical isolated rejects) → after
  exclusion full85 **8W/0L p=.00390625**, untouched72 **7W/0L p=.0078125**, canary35 0 regressions.
  Valid wins: 185,234,300,308,332,346,353,406. This is a confirmed roster-level win; no production
  cascade change yet. Receipt: `soma-next/moonshot/n1_01_somacross_confirm_results.json`,
  audit `n1_01_somacross_confirm_canonical_verify_audit.json`, report
  `docs/soma-journal/N1_01_SOMACROSS_CONFIRM_RESULT_2026-12-20.md`. Caveat: additive candidate →
  losses structurally 0; exact McNemar is the pre-registered gate statistic; only untouched72 is
  clean confirmation.
- **CL-01 BO4_NULL_01 complete: GATE ALARM_RETIRED** (20 fresh seeds; DSU Bo4 mean 6.8 SD .894;
  queue mean 8.65 SD .745; pooled SD 1.05; P(diff≥2) .22/.13/.29; greedy stable 4/10,6/10).
  Receipt `soma-next/moonshot/cl_01_bo4_null_01_results.json`. Not evidence BO4 is deterministic.
- **NOW RUNNING (started ~23:02Z, expected 90–100 min, ≈4.1–4.6 CU):** full-448 SomaCross
  promotion validation on fresh L4 session `soma-lead-l4` (new endpoint). Script
  `soma-next/moonshot/experiment_n1_01_somacross_full448.py`; log
  `.soma-colab-runtime/wave338-recovery/colab-n1_01-somacross-full448.log`; output
  `/content/n1_01_somacross_full448_results.json`. Fresh matched full-448 baseline (canonical
  verifier), frozen 9-arm fallback after Stage-1 fail (canonical verifier), Stage-2 preserved.
  Promotion iff confirm canonical PASS, complete, candidate_total>baseline, losses=0, all added
  passes canonical, ≥1 net win outside residual13. A100 high-mem + std A100 again HTTP 503 at
  boundary; fresh L4 fallback.
- T1-04 FOLS preflight exists but forecast 1–5% with only 7 changed records (not dispatched).
- Full-448 `experiment_n1_01_somacross_full448.py` sha prefix 82e44534; confirm script includes
  lead no_grad fix (`torch.set_grad_enabled(False)`); CL-01 loader fixed to SourceFileLoader for
  `.pre_t1_03` suffix; CL-01 script sha c3325ea0.

## Current state (read this first)

- **Wave-338 v4.12 reconstruction: QUALIFIED behaviorally by the matched-verifier gate.**
  The reconstructed 44-skill ternary cascade scored **427/448** (Stage1 **356** + **71** 3B
  rescues, L4, 1641.7 s) with the exact T1-03 verifier snapshot `7b1d5d56…`. This is inside
  the pre-registered 423–428 consistency band (posted before the final score) and equals the
  historical top record 427. Receipt:
  `soma-next/moonshot/wave338_v412_reconstructed_matched_verifier_results.json`.
- **Same reconstructed cascade under the current hardened verifier (`d89ac6e6…`) scored
  416/448** (Stage1 344 + 72 rescues, 1767.24 s). That is the baseline for new experiments.
  The 11-point difference is verifier routing: only **22 arms / 220 tasks** call
  `verify_c99_fenced`; affected total was 201 vs 210.0±1.87 (five-run mean), unaffected 215 vs
  214.8±2.39. This is not a capability KEEP and future scores must not be compared to 427.
- The matched run's remote repack (5,744,805 B, sha `a9517307…`, manifest digest
  `78a2f05b…`, members digest `c9409de2…`) is **semantically identical** to the local
  prebuild: all 59 ternary `.tcart` members decode to identical payload dicts, all 30 fp16
  members are byte-identical. Archive/member hashes differ only because gzip mtime and
  `torch.save` serialization depend on the environment (remote py 3.13.18/torch 2.14.1 vs
  local py 3.13.14/torch 2.16.0). Do not use archive sha as a content id.
- **Active GPU work (started ~20:53Z):** `soma-lead-l4` (L4) is running the **N1-01
  SomaCross residual13 pilot** — 13 residual tasks × 44 arms, exact benchmark Stage-1 cart
  state, one greedy generation per cell, hardened verifier, no 3B. Log:
  `.soma-colab-runtime/wave338-recovery/colab-n1_01-somacross.log`. Gate: ≥2/13 newly solved
  by a non-routed arm → frontier85 confirm.
- **Capacity:** balance ~4029 CU at L4 2.73 CU/hr; only one assignment allowed at a time.
  A100 high-mem (80GB), standard A100, H100 and G4 probes all returned HTTP 503 (capacity) at
  the last free-session boundary; L4 was the fallback. Retry A100 high-mem at every free
  boundary; hold it if allocated (13.1 CU/hr).
- **New CPU analyses:** N1-02 SomaGauge (five same-state runs only; no FPR≤5% rule reaches 80%
  power at +3 on 448; do not adopt a total-score KEEP gate; need repeat seeds or a far larger
  fresh holdout) and N1-03 SomaAngle (903 distinct pairs, overlap spread 0.0117–0.1346 vs
  random 0.00477; **json and math payloads are byte-identical → only 43 distinct arms**; 0
  pair-level merge labels so LOO AUC gate untestable; exploratory zero-shot adjacency signal
  ~0).
- **In progress:** T1-04 merge-candidate design; pending new candidate queue from the N1
  moonshot memo (SomaFuzz, SomaDual, SomaEcho, SomaNeedle, SomaWeave) and backlog audit.
  SomaGauge/SomaAngle reports contain the details; Do not rerun killed lines (J0-01, M7-01,
  D12-01, D12-06, v4.12R, teacher/regeneration sweeps, linear-alpha retries).

## Recovery receipts and checks

- Local reconstructed bundle: `.soma-colab-runtime/wave338-recovery/soma_v412_reconstructed_ternary_44skill.soma_cascade`
  — 5,744,781 B, 44 skills / 89 manifest files / 90 tar members, sha256
  `048ce0ea81baafda3239af165842a7dd6f97ce8fdc049cffe078897a66b632f7`, decompressed-content
  digest `bd510123de0ac5ac76045afecf15eea3600a16e6b4cfbf220917a53854f2f773`, manifest
  canonical digest `13f39844…`, members digest `79f31ffa…`. All 89 member hashes verified.
- Teachers: Wave-326 sort payload/footer CRC `0x52C3A1E0`, sha prefix `7ca3e9165ea0`;
  DSU `748e66ef8007`; RLE `b975cbfe7c6c`; alphas 0.35 / 0.85 / 0.35. Original archive
  complete digest is unavailable — weight identity cannot be proved, only behavioral
  consistency.
- Old verifier snapshot saved at
  `.soma-colab-runtime/wave338-recovery/soma_v2_engine_t1_03_7b1d5d56.py` (sha
  `7b1d5d56560cdf82ab17ae3af85b502fdd210d2748df72b9d746a2664a9d3008`); reconstructable by
  applying `docs/soma-journal/T1_03_SOMA_V2_ENGINE.patch` to
  `soma-next/moonshot/soma_v2_engine.py.pre_t1_03`. Delta to current `d89ac6e6…` is two hunks
  wholly inside `verify_c99_fenced` (assert-macro screen, preprocessor allow-list, isolated
  candidate/harness TUs).
- Matched run receipts/log: `.soma-colab-runtime/wave338-recovery/colab-matched-verifier.log`;
  hardened 416 receipt `soma-next/moonshot/wave338_v412_reconstructed_corrected_results.json`;
  matched 427 `…_reconstructed_matched_verifier_results.json`; remote repack
  `.soma-colab-runtime/wave338-recovery/soma_v412_reconstructed_matched_remote_repack.soma_cascade`.
  Launchers `.soma-colab-runtime/wave338-recovery/{matched_verifier_launcher,n1_01_somacross_launcher}.py`.
- Historical score context (pre-loss, original protocol): 427, 426, 423, 421, 427 → mean 424.8,
  sd 2.68; corrected (old engine, errata) 423 = 353+70. Historical 427 is top of range.
- Caveats: 423 run's software environment (torch/transformers/rustc) was never recorded;
  416 and matched runs used py 3.13.18/torch 2.14.1. Also 423 used a benchmark source file
  that differs from current only by recovery-wrapper code (cached pyc confirms task equality).

## Verification / immune hardening (unchanged, current engine)

- `soma_v2_engine.py` sha `d89ac6e6…`: D12-11 found false accepts 60/100 → hardened; four
  subsequent macro/assert bypasses fixed; candidate and harness compiled as separate TUs;
  7/7 unit tests; valid refs 10/10; central validator checked.
- Affected verifier slice (routing-based): 22 arms / 220 tasks (not 28 C arms). Six legacy
  `_c99` arms (`c99`, `bit_c99`, `ringbuf_c99`, `vec_c99`, `str_c99`, `sort_c99`) do not
  call `verify_c99_fenced`.
- Suggested next gate design from SomaGauge: no total-score gate; use matched same-verifier
  baselines and replication; `Δ≥7` is a null-control threshold only. See
  `docs/soma-journal/N1_02_SOMAGAUGE_REPORT.md`.

## Reports this round

- `docs/soma-journal/NEXT_QUEUE_AUDIT_2026-12-20.md` — unfinished queue / status.
- `docs/soma-journal/NEXT_MOONSHOTS_LEAD_2026-12-20.md` — N1-01…N1-08 new cards.
- `docs/soma-journal/WAVE338_RECOVERY_GATE_AUDIT_2026-12-20.md` — first audit.
- `docs/soma-journal/WAVE338_MATCHED_RERUN_REVIEW_2026-12-20.md` — correction: 22 affected arms.
- `docs/soma-journal/N1_01_SOMACROSS_PILOT_DESIGN.md`, `N1_02_SOMAGAUGE_REPORT.md`,
  `N1_03_SOMAANGLE_REPORT.md`.
- `docs/soma-journal/DURABLE_ARTIFACTS_MANIFEST.json` — extended with this round's artifacts.

## Prior record (pre-takeover, retained)

- Last valid pre-loss state: v4.12 44-skill ternary 427/448 (355 Stage1 + 72 rescues), 5.479
  MiB; five evaluations 427, 426, 423, 421, 427 → mean 424.8, sd 2.68.
- Session loss: original archive never downloaded; Wave-326 sort teacher recovered and
  reconstruction rebuilt at 5,744,781 B; v4.12R (regenerated sort teacher, `0xAE4928AE`)
  scored 424/422 original, 416 corrected → KILL. Teacher regeneration retries retired.
- Survivors: v4.7 `soma-next/moonshot/soma_v47_ternary_44skill.soma_cascade` (5,743,793 B)
  and the reconstructed v4.12 bundle above.
- Already killed / do not reopen without a new mechanism: J0-01 visible transport; M7-01
  SomaDecide (P25 leakage audit); D12-01 SomaSplat; D12-06 SomaResect; linear-alpha merges;
  fixed-sampling sweeps; teacher sweeps; v4.12R.
- **Next decisions:** if SomaCross ≥2/13 → frontier85 paired confirm (canary 35 zero
  regressions) before any promotion. If negative → T1-04 merge design (drafted) and/or
  D12-04 SomaForge pilot / sealed Succession holdout. Use current hardened engine
  `d89ac6e6…`; baseline 416; never compare future scores to 427.
