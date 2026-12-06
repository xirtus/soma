# F5: Fnords memory on Qwen3-0.6B (2026-12-06T03:07:40Z)

Commit 24ecca3. mlx 0.32.5 mlx-lm 0.32.2. Apple M5, 16 GB.

## B-python-fixed

exit 0, 85 s wall; process peak footprint 3.01 GB, max RSS 1.47 GB

| stage | status | s | MLX peak GB | footprint GB (lifetime max) | RSS GB |
|---|---|---|---|---|---|
| teacher_dump | done | 17.57 | 2.2 | 3.01 | 1.36 |
| gate_base | done | 2.61 | 1.62 | 3.01 | 1.47 |
| quantize_mixed | done | 1.93 | 0.93 | 3.01 | 1.47 |
| gate_quant | done | 2.77 | 1.1 | 3.01 | 1.47 |
| recover_dwq | done | 25.13 | 1.39 | 3.01 | 1.47 |
| gate_dwq | done | 2.87 | 1.1 | 3.01 | 1.47 |
| recover_lora | done | 23.87 | 1.49 | 3.01 | 1.47 |
| gate_final | done | 3.54 | 1.56 | 3.01 | 1.47 |
| package | done | 0.48 | 0.0 | 3.01 | 1.47 |

gate_final: ppl_ratio 1.206, kl 0.3282, top1 0.750, bpw 5.2498
recover_dwq: kl 0.5254 -> 0.4419 (improved True)
recover_lora: kl 0.4420 -> 0.3368 (improved True)

**F5 gate (peak footprint < 6 GB): PASS**

## C-python-layerwise

exit 0, 93 s wall; process peak footprint 2.84 GB, max RSS 1.49 GB

| stage | status | s | MLX peak GB | footprint GB (lifetime max) | RSS GB |
|---|---|---|---|---|---|
| teacher_dump | done | 24.15 | 1.38 | 1.82 | 0.66 |
| gate_base | done | 2.5 | 1.62 | 2.66 | 1.49 |
| quantize_mixed | done | 2.08 | 0.96 | 2.66 | 1.49 |
| gate_quant | done | 2.81 | 1.1 | 2.66 | 1.49 |
| recover_dwq | done | 26.07 | 1.39 | 2.66 | 1.49 |
| gate_dwq | done | 3.01 | 1.1 | 2.66 | 1.49 |
| recover_lora | done | 24.39 | 1.49 | 2.78 | 1.49 |
| gate_final | done | 3.54 | 1.54 | 2.84 | 1.49 |
| package | done | 0.43 | 0.0 | 2.84 | 1.49 |

gate_final: ppl_ratio 1.209, kl 0.3300, top1 0.749, bpw 5.2498
recover_dwq: kl 0.5254 -> 0.4421 (improved True)
recover_lora: kl 0.4421 -> 0.3401 (improved True)

**F5 gate (peak footprint < 6 GB): PASS**
