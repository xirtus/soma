# F4: repo-text vs code calibration, Qwen3-0.6B

commit 30c0648; mlx 0.32.5 mlx-lm 0.32.2

| gate | source | bpw | heldout_kl | heldout_ppl_ratio | code_nll_ratio | code_nll_ratio_harvested | own ppl_ratio | own kl | calib rows |
|---|---|---|---|---|---|---|---|---|---|
| gate_u4 | repos | 4.50 | 0.2292 | 1.1442 | 1.0771 | 1.0646 | 1.1408 | 0.2104 | 851 |
| gate_u4_dwq | repos | 4.50 | 0.1314 | 1.0333 | 1.0541 | 1.0472 | 1.0286 | 0.1152 | 851 |
| gate_u4_lora | repos | 4.84 | 0.1063 | 1.0081 | 1.0404 | 1.0354 | 1.0005 | 0.0915 | 851 |
| gate_u3_dwq | repos | 4.00 | 0.4786 | 1.3773 | 1.4690 | 1.4272 | 1.2740 | 0.4191 | 851 |
| gate_u4 | code | 4.50 | 0.2292 | 1.1442 | 1.0771 | 1.0646 | 1.1212 | 0.1988 | 1183 |
| gate_u4_dwq | code | 4.50 | 0.1524 | 1.0709 | 1.0517 | 1.0509 | 1.0015 | 0.0567 | 1183 |
| gate_u4_lora | code | 4.84 | 0.1299 | 1.0503 | 1.0414 | 1.0441 | 0.9895 | 0.0385 | 1183 |
| gate_u3_dwq | code | 4.00 | 0.5356 | 1.4703 | 1.4181 | 1.4056 | 1.1343 | 0.2389 | 1183 |
| gate_u4 | mix | 4.50 | 0.2292 | 1.1442 | 1.0771 | 1.0646 | 1.1382 | 0.2055 | 1500 |
| gate_u4_dwq | mix | 4.50 | 0.1372 | 1.0463 | 1.0490 | 1.0464 | 1.0280 | 0.0832 | 1500 |
| gate_u4_lora | mix | 4.84 | 0.1129 | 1.0228 | 1.0332 | 1.0349 | 1.0092 | 0.0628 | 1500 |
| gate_u3_dwq | mix | 4.00 | 0.4994 | 1.4172 | 1.4294 | 1.4138 | 1.2354 | 0.3183 | 1500 |

## Gate: code source vs repo text at the same bpw

- gate_u4_dwq code: heldout_kl 0.1524 vs 0.1314, code_nll_ratio 1.0517 vs 1.0541 (harvested only 1.0509 vs 1.0472): not lower
- gate_u4_dwq mix: heldout_kl 0.1372 vs 0.1314, code_nll_ratio 1.0490 vs 1.0541 (harvested only 1.0464 vs 1.0472): not lower
- gate_u4_lora code: heldout_kl 0.1299 vs 0.1063, code_nll_ratio 1.0414 vs 1.0404 (harvested only 1.0441 vs 1.0354): not lower
- gate_u4_lora mix: heldout_kl 0.1129 vs 0.1063, code_nll_ratio 1.0332 vs 1.0404 (harvested only 1.0349 vs 1.0354): not lower
- gate_u3_dwq code: heldout_kl 0.5356 vs 0.4786, code_nll_ratio 1.4181 vs 1.4690 (harvested only 1.4056 vs 1.4272): not lower
- gate_u3_dwq mix: heldout_kl 0.4994 vs 0.4786, code_nll_ratio 1.4294 vs 1.4690 (harvested only 1.4138 vs 1.4272): not lower

Gate (code < repos on held-out KL and code loss ratio at every recovered size): FAIL
