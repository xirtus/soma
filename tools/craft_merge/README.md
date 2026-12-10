# craft_merge: merging LoRA crafts on one base

`craft_merge.py` merges several LoRA crafts trained on the same base into one craft (one adapter,
one rank budget, no routing). It reads and writes mlx-lm adapter directories, or craft directories
with `adapters/` inside, and refuses crafts whose `craft.toml` names different bases. It needs only
numpy and safetensors, so it runs the same on a Mac, in the cloud or inside a hub.

```
python tools/craft_merge/craft_merge.py --method ta --rank 16 --weights 0.33,0.33,0.33,0.33 \
    --out merged/ a.craft b.craft c.craft d.craft
```

| method | what it does |
| --- | --- |
| `concat` | exact weighted sum of the updates; factors stacked, rank = sum of source ranks |
| `linear` | PEFT-style averaging of the A and B factors separately (inexact, has cross terms) |
| `ta` | weighted sum, then truncated SVD to `--rank` in every module (uniform budget) |
| `ties` | TIES (Yadav et al. 2023): keep top `--density` per source, elect sign, disjoint mean, truncate |
| `dare` | DARE (Yu et al. 2024): drop with prob 1 - `--density`, rescale, weighted sum, truncate |
| `nu-ta`, `nu-ties`, `nu-dare` | Net Utility rank allocation (arXiv 2609.22237, checked real): SVD every source update from its factors, score each singular direction by its own-task benefit minus its overlap with other sources' row spaces, keep the best `--rank` x modules directions over all modules and sources, then merge the kept parts with TA / TIES / DARE. `--alpha 1` is the paper's Gram geometry, `--alpha 0` its row-space heuristic; default picks by the heterogeneity rule from the paper. λ defaults to the paper's median ratio. |

Output: mlx-lm adapters with `scale` 1.0 (scales folded into the factors), every module zero-padded
to the largest kept rank, and `merge.json` with the real per-module ranks and the method's details.
Packaging the result as a craft (craft.toml, receipts) is the harness's job, as for any craft.

Tests: `python -m pytest tools/craft_merge/tests` (CI: `.github/workflows/craft-merge.yml`).

## The H2 study (December 2026)

Question: can four crafts trained separately on one small base be merged into one craft that keeps
at least 90% of each craft's gain on its own slice, with no regression on a base suite?

**Gate result: NOT MET. The 90% bar was not reached on one of the four slices; this study is merged
as a documented negative result, together with the merge tool.**

**Answer on this setup: not quite. The best merge keeps 85 / 94 / 95 / 94% of the four gains with
the base suite +1.0%. The gate fails on one slice (85% < 90%).** Details and every method below.

### Setup

- Base: Qwen3-0.6B (bf16 weights scored in fp32), PyTorch on cloud CPU. Chat prompts exactly as
  the eval runner sends them, thinking off.
- Slices (`study/slices.py`): the eval suite's two generator families split by variant, so the
  crafts share skills and also conflict on details:
  `struct-aligned` (C struct with padding), `struct-packed` (no padding), `frame-ck8` (one-byte
  checksums), `frame-ck16` (two-byte checksums). Training rows come from the `soma-train` seed
  namespace (as `data/synth_re.py`), 160 per slice; reported tasks from `soma-h2-eval`, 24 per slice;
  a validation split from `soma-h2-val`, 8 per slice, is used only to pick the merge weight. Seeds in
  `data/eval_holdout.tsv` are skipped and the three namespaces are checked disjoint.
- Base suite: the 13 harvested public tasks that fit the smoke size limit (none from a generator).
- Crafts (`study/train.py`): SFT LoRA with the prompt masked (same objective as `soma sleep`),
  rank 16, alpha 32, on q/k/v/o/gate/up/down of all 28 layers, batch 1, written as mlx-lm adapters.
- Measure (`study/score.py`): mean loss per answer token of the reference solution, as
  `evals/reports/solution_nll.py`. A 0.6B model passes too few tasks for pass rate to gate on;
  pass rates of the final merge are below as a check. Gain = base loss - craft loss on the craft's
  own slice; retention = (base loss - merged loss) / gain. Adapters are added into the weights
  exactly (checked against PEFT's own forward: max logit difference 4e-5).
- Gate: retention >= 90% on every slice, and base-suite loss at most 1% above the bare base.

### Round 1: crafts trained to convergence (100 steps, lr 2e-4)

Loss per answer token on the reported tasks (retention in brackets):

| config | struct-aligned | struct-packed | frame-ck8 | frame-ck16 | base suite |
|---|---|---|---|---|---|
| bare base | 0.2335 | 0.2135 | 0.5858 | 0.5542 | 0.1534 |
| craft struct-aligned | 0.0076 | 0.0717 (70%) | 0.5426 | 0.5010 | 0.1569 (+2.2%) |
| craft struct-packed | 0.0828 (67%) | 0.0107 | 0.5944 | 0.5328 | 0.1534 (-0.1%) |
| craft frame-ck8 | 0.3634 | 0.3165 | 0.0001 | 0.2253 (59%) | 0.1860 (+21.2%) |
| craft frame-ck16 | 0.4278 | 0.3550 | 0.1382 (76%) | 0.0001 | 0.2006 (+30.7%) |
| concat (sum, weight 1) | -141% | -119% | -79% | -99% | +172% |
| linear (factor average) | -84% | -70% | -71% | -85% | +138% |
| mean, exact (weight 0.25) | 71% | 90% | 99% | 97% | +9.0% |
| TA weight 0.5, exact | 48% | 77% | 89% | 89% | +31.7% |
| TA weight 0.5, rank 16 | 54% | 77% | 87% | 87% | +30.1% |
| TA mean, rank 16 | 74% | 91% | 98% | 96% | +8.5% |
| TIES rank 16 (density 0.2) | 65% | 87% | 99% | 97% | +18.3% |
| DARE rank 16 (keep 0.3, mean) | 74% | 91% | 98% | 96% | +8.6% |
| Net Utility + TA, weight 1, rank 16 | -32% | -4% | -49% | -63% | +112% |
| Net Utility + TA, weight 1, rank 32 | -52% | -26% | -65% | -79% | +127% |
| Net Utility + TA, weight 0.5, rank 16 | 65% | 91% | 92% | 87% | +22.0% |
| Net Utility + TIES, rank 16 | 69% | 91% | 96% | 91% | +14.4% |
| Net Utility + TA, mean, rank 16 | 74% | 92% | 93% | 88% | +5.6% |
| Net Utility + DARE, mean, rank 16 | 75% | 92% | 92% | 87% | +5.7% |

The frame crafts were overtrained (training loss 1e-4) and already cost the base suite 21-31% on
their own, so no merge of them could pass the base-suite check.

### Round 2: gentler crafts (30 steps, lr 1e-4)

| config | struct-aligned | struct-packed | frame-ck8 | frame-ck16 | base suite |
|---|---|---|---|---|---|
| bare base | 0.2335 | 0.2135 | 0.5858 | 0.5542 | 0.1534 |
| craft struct-aligned | 0.0208 | 0.0670 (77%) | 0.4810 | 0.4440 | 0.1488 (-3.0%) |
| craft struct-packed | 0.0662 (79%) | 0.0239 | 0.4792 | 0.4373 | 0.1492 (-2.8%) |
| craft frame-ck8 | 0.2018 | 0.1579 | 0.0032 | 0.1089 (81%) | 0.1613 (+5.1%) |
| craft frame-ck16 | 0.1835 | 0.1396 | 0.0556 (91%) | 0.0077 | 0.1594 (+3.9%) |
| mean, exact | 84% | 93% | 91% | 88% | -0.6% |
| TA mean, rank 16 | 84% | 93% | 90% | 87% | -0.6% |
| TIES rank 16 | 82% | 92% | 97% | 96% | +1.7% |
| DARE rank 16 | 84% | 93% | 90% | 87% | -0.6% |
| Net Utility + TA, mean, rank 16 | 86% | 92% | 43% | 43% | -3.1% |
| Net Utility + DARE, mean, rank 16 | 85% | 92% | 43% | 43% | -3.1% |
| **TA weight 0.33, exact (picked on val)** | **85%** | **94%** | **95%** | **94%** | **+1.0%** |

Weight sweep on the validation split only (worst-slice retention; `results/val/sweep.txt`):
exact TA at 0.25 / 0.33 / 0.4 / 0.5 = 88.7 / **90.0** / 89.8 / 85.2%; TIES at weight 1.0 / 1.25 /
1.5 = 87.6 / 86.4 / 83.2%; Net Utility (row-space, alpha 0) at 0.25 / 0.4 = 19.8 / 19.5% (struct
slices 90-95%, frame slices about 20%). Weight 0.33 went to the reported tasks unchanged.

### What we learned

1. **Plain sums fail when crafts share a direction.** All four crafts learned the same answer format
   (one big shared direction), so summing at weight 1 applies it four times and is worse than the
   bare base everywhere. PEFT-style factor averaging fails the same way. A merge weight near 1/M is
   needed; 0.33 (picked on validation) beat the exact mean.
2. **Rank 16 is enough.** Truncating the mean to rank 16 per module matches the exact rank-64 mean
   and DARE within noise, so a merged craft can serve at one craft's cost.
3. **The binding conflict is between near-opposite skills.** Aligned and packed structs need opposite
   padding rules; every method loses most on `struct-aligned` (best 85-86%). The two frame crafts
   are close to each other and merge almost losslessly with TA or TIES.
4. **Net Utility helps where tasks differ and hurts where they overlap.** At equal weight and budget
   it beat uniform truncation on the struct slices and on the base suite (round 1: +5.6% vs +8.5%;
   round 2: -3.1% vs -0.6%), as the paper reports. But its separable bound charges each of two
   near-duplicate directions for the other, so both copies get dropped: the two frame crafts kept
   about 200 of 3136 directions (none with the row-space geometry) and lost over half their gain.
   The paper's tasks (NLI datasets, vision) may not have near-duplicate adapters. A fix would be to
   score duplicates jointly (keep one copy), not done here.
5. **Craft quality decides the base-suite check.** Overtrained crafts damage the base suite and no
   merge undoes that; gentler crafts (30 steps) kept most of the gain and left the base suite alone.

### Pass rates (cargo, greedy, 12 tasks per slice)

Stopped early (partial, `study/results/round2/pass.json`). Merged craft (weight 0.33): 0/12, 0/12,
1/12, 0/12 on struct-aligned, struct-packed, frame-ck8, frame-ck16. Single crafts on their own slice:
struct-aligned 0/12, struct-packed 0/12 (frame crafts and bare base not run). At 0.6B the struct
tasks fail on offset arithmetic even with the craft, so pass rate cannot tell merges apart here;
the loss tables above are the result. A real pass-rate comparison needs a bigger base (Mac, macq).

### Reproduce

```
python tools/craft_merge/study/slices.py --out data_h2                   # train/eval/val rows
python tools/craft_merge/study/train.py --base Qwen3-0.6B --data data_h2/train-struct-aligned.jsonl \
    --out crafts/struct-aligned --steps 30 --lr 1e-4                       # x4 slices, ~5 min each on 4 CPUs
python tools/craft_merge/study/sweep.py --base Qwen3-0.6B --val data_h2/val --crafts crafts \
    --work sweep --method concat --rank 64 --lambdas 0.25,0.33,0.4,0.5
python tools/craft_merge/study/run.py --base Qwen3-0.6B --data data_h2 --crafts crafts --work study
python tools/craft_merge/study/passrate.py --base Qwen3-0.6B --data data_h2 --out pass.json \
    --adapter merged=study/merges/ta033-r64 --n 12
```

Scoring one config on all slices plus the base suite takes about 10 minutes on 4 CPU cores. The
study scripts need torch, transformers, peft and safetensors; the merge tool needs only numpy and
safetensors. All numbers are in `study/results/` (scores per task, merge details, training logs).

### Not done

- Real crafts from `soma sleep` or Fnords on a Mac model, and a hub receipt for a merged craft.
- More distinct slices (harvested SexOS tasks have no leak-free training data yet).
- Joint scoring of duplicate directions in Net Utility; per-source weights.
