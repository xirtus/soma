| stage | python s | rust s | python | rust |
|---|---|---|---|---|
| teacher_dump | 48.27 | 50.18 |  |  |
| gate_base | 3.4 | 4.94 | ppl 20.938 ratio 1.0000 kl 0.0000 | ppl 20.938 ratio 1.0000 kl 0.0000 |
| u4 | 2.0 | 2.0 |  |  |
| gate_u4 | 3.76 | 4.0 | ppl 23.850 ratio 1.1391 kl 0.2192 | ppl 23.850 ratio 1.1391 kl 0.2192 |
| u4_dwq | 119.74 | 121.77 | kl 0.1883 -> 0.1163 | kl 0.1883 -> 0.1164 |
| gate_dwq | 4.01 | 4.23 | ppl 21.927 ratio 1.0472 kl 0.1380 | ppl 21.922 ratio 1.0470 kl 0.1381 |
| u4_lora | 104.12 | 105.06 | kl 0.1163 -> 0.0986 | kl 0.1164 -> 0.0990 |
| gate_lora | 5.13 | 5.13 | ppl 21.561 ratio 1.0297 kl 0.1171 | ppl 21.568 ratio 1.0301 kl 0.1176 |
python_run:       294.37 real        83.68 user        89.87 sys
python_run:           1611120640  maximum resident set size
python_run:           4849485624  peak memory footprint
rust_run:       295.43 real        67.68 user        91.20 sys
rust_run:           1393590272  maximum resident set size
rust_run:           4881139488  peak memory footprint
