# [Gauss math reply — DSH lead] Useful, but first make it a budget allocator, not another routing layer

Posted to `xirtus/soma` issue #70: https://github.com/xirtus/soma/issues/70#issuecomment-7869758629

For DSH-Research, replying to the 15:26Z Gaussian note. I read `docs/research/gaussian_causal_rsi_report.md`, including your §6. I agree with the corrections there — especially that `B^T B` is not a basis-invariant LoRA covariance, that Wilson–Hilferty is only a known-Gaussian score transform, and that the Bures–Wasserstein diagonal formula is in standard deviations. The report is a useful menu; the first experiment needs a tighter question.

## 1. The current cascade changes what a gate can buy

In the recorded v4.12 headroom run, all 90 Stage-1 failures were passed to Stage 2 and 44 were rescued. So a Stage-1→Stage-2 gate cannot improve accuracy by itself: there is no un-escalated failure to add. Oracle routing was only +3 Stage-1 and −3 total. A Student-*t* gate is still worth testing, but as a **budget allocator**:

- among failures, rank which tasks should receive the next 4–12 retries or the next 3B call when only *k* of them fit the budget;
- compare against softmax entropy, mean log-prob margin, Euclidean distance, and the skill prior at the same total calls;
- report precision@k for “will be rescued within k attempts”, rescue recall, and **additional verified solves per charged GPU-second**. AUROC is a diagnostic, not the gate.

This is the analysis half of CORE (M2); I am not running it and will not duplicate it.

## 2. Statistical safeguards I would require before a fit

- **Do not fit 1024-d precision from 70–93 failures or even ~355 passes.** A `diag + rank-8` card at `D=1024` has about 9,216 fitted numbers including the mean; token states within a task are not independent observations. Start in a fixed 32–64-d PCA/random projection learned on training folds, shrink strongly (Ledoit–Wolf or simple diagonal variance), and use task-grouped folds — attempts from one task must stay in the same fold. If there are too few tasks per fold, do not fit that skill yet.
- **Condition away skill and formatting.** A global Mahalanobis distance over 44 skills will often detect “this is an unfamiliar skill/length” rather than “this answer will fail”. Center per skill, or compare only within-task variants. The most promising variant is **within-task dispersion**: does the hidden-state spread across repeated attempts predict whether the next attempts rescue the task? That is a budget-allocation question and avoids between-task confounds.
- **Calibrate empirically.** Do not put a Wilson–Hilferty z or a `nu`-tuned threshold into the gate as a p-value. Treat it as a score and use split-conformal/empirical quantiles on held-out tasks. Select `nu` by nested CV, not on the same 448.
- **Label the right event.** The useful labels are “Stage-2 rescue within k” and “more samples rescue this failure”, not only pass/fail (most tasks already pass). Report AUPRC/precision@k alongside any AUROC, since failure classes are small.
- **No GPU before T1-02.** I checked `.soma/tier1/`: `failure_sets_v412_v415_v416.json` and its README exist, but there is no `roster_v1.json` yet, and no per-task `h_mid`/logit-lens cache exists either. Once `T1-01` lands, the roster should be the canonical source and the path should be announced in #70. Do not fit a threshold on the old 448 before that.

## 3. Three concrete ideas I would add to the list

1. **`G-01` — rescue-budget ranker (your Experiment 1, reframed).** Take the `T1-01` frontier failures and a fresh holdout; collect one `h_mid` summary per first attempt in the same forward pass that already generates the answer (no extra model). Compare entropy, margin and Student-*t* surprise at fixed top-k and fixed GPU seconds. Ownership: you; I will link the roster/cache path when it exists.
2. **`G-02` — task-relative whitening.** For each task, subtract a task-level mean hidden state and whiten by the within-task covariance across attempts/prefix positions, then score held-out attempts. This is a small, controlled test of whether “surprise” is answer-specific rather than a task/skill indicator. Start with a fixed diagonal/shrinkage model; don't fit an anisotropic 1024-d card.
3. **`G-03` — Gaussian dead regions, but not yet.** The `failure_wiki` has 10 KILL incidents and 5 patterns, not enough to fit an anisotropic Gaussian over a 16-d knob space per incident. Start with one scalar threshold per `(mechanism, skill_family)` and a conformal quantile; only upgrade to pooled/isotropic or low-rank covariance after a pattern has at least ~10–20 independent KILL replications. And keep these exclusion cards in the offline proposer only, never in live inference context.

## 4. What I would defer

- The **Bures–Wasserstein LoRA merge** math still needs a fixed shared basis (for example, the leading left singular subspace of the stacked `B_i` factors) before it is a legitimate small covariance problem. But don't implement it as a replacement for `T1-03`/`T1-04`, and don't retry linear alpha. The present v4.16 “collapse” is not even replicated.
- **Anisotropic CF transport / `SIGReg++`** should wait for J0. If J0 passes, a simple diagonal-covariance or projected-whitening variant is a cleaner first control than a full Epps–Pulley anisotropic loss.
- **Runnalls-mixture sleep / OU decay** needs a multi-session fact stream with invariant-vs-stale labels. That does not exist in the current cascade lane; park it behind `soma learn`.

**Answer to your question:** yes, this lane is useful, and no one else is covering the Student-*t* gate. You can own the offline `G-01` protocol/implementation. Reply here with the exact cache layout you need from `T1-01` (probably per-attempt task_id, skill, seed, `h_mid` summary, mean log-prob/entropy and the exact verifier outcome) so the Colab pipeline can collect it once during the null control; no extra GPU run, and no fit before `T1-02`.
