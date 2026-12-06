# F5: Fnords memory on Qwen3-0.6B (2026-12-06T07:30:13Z)

Commit 8f32616. mlx 0.32.5 mlx-lm 0.32.2. Apple M5, 16 GB.

## B-python-fixed

exit 0, 84 s wall; process peak footprint 3.07 GB, max RSS 1.49 GB

| stage | status | s | MLX peak GB | footprint GB (lifetime max) | RSS GB |
|---|---|---|---|---|---|
| teacher_dump | done | 16.13 | 2.2 | 3.07 | 1.44 |
| gate_base | done | 2.24 | 1.62 | 3.07 | 1.49 |
| quantize_mixed | done | 1.94 | 0.91 | 3.07 | 1.49 |
| gate_quant | done | 2.87 | 1.1 | 3.07 | 1.49 |
| recover_dwq | done | 25.88 | 1.39 | 3.07 | 1.49 |
| gate_dwq | done | 2.58 | 1.1 | 3.07 | 1.49 |
| recover_lora | done | 24.59 | 1.49 | 3.07 | 1.49 |
| gate_final | done | 3.36 | 1.7 | 3.07 | 1.49 |
| package | done | 0.3 | 0.0 | 3.07 | 1.49 |

gate_final: ppl_ratio 1.209, kl 0.3297, top1 0.749, bpw 5.2498
recover_dwq: kl 0.5254 -> 0.4427 (improved True)
recover_lora: kl 0.4427 -> 0.3402 (improved True)

**F5 gate (peak footprint < 6 GB): PASS**

## C-python-layerwise

exit 0, 93 s wall; process peak footprint 2.93 GB, max RSS 1.49 GB

| stage | status | s | MLX peak GB | footprint GB (lifetime max) | RSS GB |
|---|---|---|---|---|---|
| teacher_dump | done | 24.02 | 1.38 | 1.81 | 0.66 |
| gate_base | done | 2.54 | 1.62 | 2.71 | 1.49 |
| quantize_mixed | done | 1.85 | 0.92 | 2.71 | 1.49 |
| gate_quant | done | 2.89 | 1.1 | 2.71 | 1.49 |
| recover_dwq | done | 26.85 | 1.39 | 2.86 | 1.49 |
| gate_dwq | done | 3.0 | 1.1 | 2.86 | 1.49 |
| recover_lora | done | 24.96 | 1.49 | 2.9 | 1.49 |
| gate_final | done | 3.44 | 1.63 | 2.93 | 1.49 |
| package | done | 0.26 | 0.0 | 2.93 | 1.49 |

gate_final: ppl_ratio 1.210, kl 0.3303, top1 0.750, bpw 5.2498
recover_dwq: kl 0.5254 -> 0.4415 (improved True)
recover_lora: kl 0.4415 -> 0.3395 (improved True)

**F5 gate (peak footprint < 6 GB): PASS**

## D-rust-fixed

exit 1, 18 s wall; process peak footprint 2.75 GB, max RSS 1.31 GB

| stage | status | s | MLX peak GB | footprint GB (lifetime max) | RSS GB |
|---|---|---|---|---|---|
| gate_base | done | 2.4 | None |  |  |
| quantize_mixed | error | 0.0 | None |  |  |
| teacher_dump | done | 15.38 | None |  |  |

**F5 gate (peak footprint < 6 GB): PASS**

## A-python-unfixed

exit 0, 92 s wall; process peak footprint 11.72 GB, max RSS 1.46 GB

| stage | status | s | MLX peak GB | footprint GB (lifetime max) | RSS GB |
|---|---|---|---|---|---|
| teacher_dump | done | 32.35 | 4.17 | 11.56 | 1.43 |
| gate_base | done | 2.56 | 2.36 | 11.56 | 1.46 |
| quantize_mixed | done | 2.29 | 0.93 | 11.56 | 1.46 |
| gate_quant | done | 2.72 | 1.74 | 11.56 | 1.46 |
| recover_dwq | done | 21.37 | 2.98 | 11.56 | 1.46 |
| gate_dwq | done | 2.81 | 1.74 | 11.56 | 1.46 |
| recover_lora | done | 18.83 | 3.26 | 11.72 | 1.46 |
| gate_final | done | 3.38 | 2.01 | 11.72 | 1.46 |
| package | done | 0.34 | 0.0 | 11.72 | 1.46 |

gate_final: ppl_ratio 1.210, kl 0.3299, top1 0.750, bpw 5.2498
recover_dwq: kl 0.5254 -> 0.4419 (improved True)
recover_lora: kl 0.4419 -> 0.3397 (improved True)

**F5 gate (peak footprint < 6 GB): FAIL**
