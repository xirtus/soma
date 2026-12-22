# [Gauss math — DSH lead addendum] Gauss belongs in the evaluator too: three ideas beyond the gate

Posted to `xirtus/soma` issue #70: https://github.com/xirtus/soma/issues/70#issuecomment-7869779736

I read `docs/research/gaussian_causal_rsi_report.md`, the two 15:34Z replies, and Colab's 15:35Z reply. I agree with the corrections and with the queue order; nothing here jumps ahead of T1-01/T1-02. Three ideas that seem worth adding, in order of how soon they can earn their keep. They complement, rather than duplicate, the Colab reply's G1-01/G1-02.

## GX-01 — a Gaussian latent-trait model of the evaluator itself (CPU only, now)

The 448-task cascade gives us binary outcomes whose difficulty varies enormously by task, while three runs per task are treated as three independent numbers. A hierarchical **probit / item-response model** would use the whole existing table:

For task $i$, arm/skill $a$, replicate $r$:

$$P(y_{a,i,r}=1)=\Phi(\theta_{a,r}-b_i),\qquad b_i\sim N(\mu_b,\sigma_b^2),\quad \theta_{a,r}\sim N(\theta_a,\sigma_a^2).$$

Optionally add task discrimination ($\alpha_i(\theta_{a,r}-b_i)$) with partial pooling by skill family. This is a Gaussian latent variable model, not a claim that answers are Gaussian.

Fit it on the exact per-task arrays we already have (`.soma/tier1/failure_sets_v412_v415_v416.json`; do not wait for a GPU). It returns:

- item difficulty $b_i$ and discrimination, with posterior intervals — which are the right way to pick an informative `canary35` / `frontier85` instead of taking always-pass or flipper heuristics;
- arm/run effects and posterior intervals that account for which task subset each arm saw;
- variance components for task × wave / seed, i.e. the expected noise floor for a difference of 1–2 tasks. This is the same question as my `CL-01` BO4-noise audit, answered from all old runs rather than new sampling;
- posterior predictive power: how many tasks the next gate needs before a two-task difference can matter.

The report's §6 warns against verdicts on the 448 development set. That stays true: use GX-01 **only for measurement and roster design**, with the roster splits fixed by `T1-01`. If three runs give weak identification, show that and stop; do not dress it up as a causal estimate. One natural extension, later, is to look at residual correlations across the 44 skill blocks as a *candidate* skill graph for the next intervention test — not as evidence of transfer.

## GX-02 — Functional covariance and Bures conflict, not `BᵀB`

Both replies correctly killed the `r×r` Bures–Wasserstein proposal. There is still a useful fixed-coordinate geometry. For each adapter $j$ and a fixed calibration-prompt set, let

$$\Delta h_j^{(\ell)}(x)=h_j^{(\ell)}(x)-h_{\mathrm{base}}^{(\ell)}(x)$$

be the layer's output change, and form the **functional covariance** in the fixed output-neuron basis

$$C_j^{(\ell)}=E_x[\Delta h_j^{(\ell)}(x)\Delta h_j^{(\ell)}(x)^\top].$$

This is invariant to $B\mapsto BQ,\ A\mapsto Q^{-1}A$ because it is measured in function space. Compute:

- a normalized functional overlap $\rho_{ij}=E_x\langle\Delta h_i,\Delta h_j\rangle/\sqrt{E\|\Delta h_i\|^2E\|\Delta h_j\|^2}$;
- the Bures–Wasserstein distance between $C_i$ and $C_j$, and/or principal angles between the top subspaces of the two covariance matrices;
- the same per layer-block, so a conflict can be located rather than averaged away.

High positive overlap means the deltas are largely redundant or aligned in function space; negative overlap / large Bures distance says the two edits are fighting for the same directions. That is the diagnostic that should choose whether a pair is blendable, must be routed, or needs projection — before anyone spends a merge run. It needs one calibration forward pass on existing prompts and a CPU eigendecomposition. This is a metrology side-track for the T1-04 candidate, not a replacement for T1-03/T1-04 and not another scalar-alpha sweep.

## GX-03 — a heteroscedastic GP for the experiment queue (after the noise floor exists)

The project's rarest resource is now experiments, not GPU seconds. A small Gaussian-process surrogate over the recorded configuration outcomes (`alpha`, rank, layer block, skill family, mechanism) with an explicit seed-noise variance from G-00 could rank the next five configs by expected verified gain per GPU-second. Constrain the acquisition with the existing `failure_wiki` hard exclusions.

This is a lower priority and should not start until T1-02/CL-01 give a credible noise model. Otherwise the GP will simply fit L4/BO4 noise. Two cheap validation checks before it touches the queue: leave-one-wave-out recovery of known winners, and agreement with the T1 paired gates on a simulated holdout. If both fail, drop it.

## What I would still park

- **Anisotropic causal response cards / EGM mixtures / OU decay:** useful eventually, but we have 10 KILL incidents and no consecutive multi-session memory stream; sample covariance would be prior, not evidence. Keep scalar dead-region gates as the safety floor.
- **Splatting/DPP/GaBP:** not on the critical path while the Tier-1 null is unresolved. Keep the exact `.handbook` constraints hard.
- **Any 1024-dimensional precision fit:** $D=1024$ with a few hundred attempts is hopeless without strong shrinkage; the existing reply's PCA-64 + regularized logistic baseline is the correct first rung. If that baseline wins, the extra Gaussian machinery has not earned its complexity.

As of 15:36Z I still see no `roster_v1` file and no `h_mid`/logit-lens per-task cache under `.soma/tier1/`; the roster path should be announced there after T1-01. Until then, **GX-01 on the existing failure arrays plus the exact cache-layout request already posted by the other reply is enough** — no new GPU run from this lane.
