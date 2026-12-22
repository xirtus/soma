# D12-01 — SomaSplat Gaussian-field skill router: KILL

**Verdict: KILL_D12_01_GAUSSIAN_SPLAT_ROUTER.** Class-conditioned diagonal and
rank-4 Gaussian splats do not beat a regularized logistic baseline for top-1
skill routing. No training beyond the 5-shot baselines was done.

## Setup

- Panel: Wave-300's exact **32 skills ×10 tasks = 320** (`ARMS_16 + EXTRA_16`).
- Feature: **layer-14 prompt hidden state** of Qwen2.5-Coder-1.5B-Instruct
  after QERA heal. Primary pre-registered summary = prompt-token mean;
  last-prompt-token state used as a robustness check.
- Normalized items via StandardScaler fit on each train split.
- **5 random 5-shot splits**: per class 5 train / 5 test, 160/160 per split,
  identical splits for every method. This directly tests "new skill addable
  from 5 examples".
- Methods: diagonal Gaussian, rank-4 Gaussian, mean-cosine, Euclidean to mean,
  regularized multinomial logistic (C=1).
- Gate: Gaussian top-1 ≥ best baseline +5pp, or a real top-2 mixture gain
  ≥2pp with no loss on the old 32 skills.

## Results — primary h_mean (mean ± SD across 5 splits)

| method | top-1 | top-2 coverage |
|---|---:|---:|
| **logistic** | **0.855 ±0.021** | **0.9575** |
| mean-cosine | 0.795 ±0.027 | 0.9113 |
| Euclidean-to-mean | 0.7887 ±0.025 | 0.8988 |
| Gaussian diagonal | 0.785 ±0.029 | 0.8988 |
| Gaussian rank-4 | 0.7787 ±0.011 | 0.8988 |

## Robustness — h_last (last prompt token)

| method | top-1 | top-2 coverage |
|---|---:|---:|
| **logistic** | **0.8975 ±0.011** | **0.9738** |
| Gaussian rank-4 | 0.800 ±0.012 | 0.9025 |
| mean-cosine | 0.7825 ±0.031 | 0.8925 |
| Euclidean | 0.780 ±0.041 | 0.8938 |
| Gaussian diagonal | 0.7575 ±0.045 | 0.8688 |

Gaussian is 7.6pp (h_mean) / 9.8pp (h_last) below the logistic baseline.
No Gaussian variant is close to a +5pp gate. Top-2 coverage is high for all
methods because top-2 necessarily includes top-1; that is not a "mixture
beats top-1" result. Moreover, logistic top-2 (0.9575/0.9738) is also above
Gaussian top-2 (0.8988/0.9025).

The raw `d12_01_results*.json` files contain `gate_pass: true` only because
the script mechanically compared top-2 coverage with the same model's top-1
(as written in the initial script); this is a flawed interpretation, not a
pass. The audited summary records the true gate as **false** and KILL.

## Interpretation

A skill-conditioned Gaussian field is not a useful router at the tested
capacity/data: its true samples are too sparse per class (5 shots, 1536-d).
The simple logistic model is a stronger baseline. D12-01 is killed; do not
take D12-03 / SomaSplat descendants without a new mechanism that beats the
logistic baseline.

## Artifacts

- `soma-next/moonshot/experiment_d12_01_somasplat_hmids.py` (h_mid dump)
- `soma-next/moonshot/experiment_d12_01_somasplat_eval.py` (+ `_last.py`)
- `soma-next/moonshot/d12_01_somasplat_results.json`
- `soma-next/moonshot/d12_01_somasplat_results_last.json`
- `soma-next/moonshot/d12_01_somasplat_summary.json` (final verdict)
- `/content/d12_01_somasplat/hmid_layer14.npz` (320×1536 features; Colab)
