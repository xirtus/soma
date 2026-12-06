# F5: Fnords memory on Qwen3-0.6B (2026-12-06T09:42:21Z)

Commit a854177. mlx 0.32.5 mlx-lm 0.32.2. Apple M5, 16 GB.

## D-rust-fixed

exit 0, 83 s wall; process peak footprint 4.10 GB, max RSS 2.96 GB

| stage | status | s | MLX peak GB | footprint GB (lifetime max) | RSS GB |
|---|---|---|---|---|---|
| gate_base | done | 2.15 | None |  |  |
| gate_dwq | done | 2.11 | None |  |  |
| gate_final | done | 2.54 | None |  |  |
| gate_quant | done | 3.4 | None |  |  |
| package | done | 1.7 | None |  |  |
| quantize_mixed | done | 6.7 | None |  |  |
| recover_dwq | done | 25.54 | None |  |  |
| recover_lora | done | 23.55 | None |  |  |
| teacher_dump | done | 15.41 | None |  |  |

gate_final: ppl_ratio 1.207, kl 0.3294, top1 0.750, bpw 5.2498
recover_dwq: kl 0.5254 -> 0.4424 (improved True)
recover_lora: kl 0.4424 -> 0.3391 (improved True)

**F5 gate (peak footprint < 6 GB): PASS**
