# The hub with a real model: Llama 3.2 3B, Zebra, held-out eval tasks

Commit: soma aa31a5c, Zebra 1ec284d. mlx 0.32.5, mlx-lm 0.32.2. macOS 27.0.1, Apple M5, 16 GB.

## The night that made the craft

`soma work` (20 generated tasks) then `soma sleep`: outcome **promoted** (), exit 0, 18 min for day and night.

The bundle's own held-out gate (mlx_lm.server, tasks passed):

| | frame | struct-layout |
|---|---|---|
| base alone | 0/12 | 0/12 |
| base + craft | 5/12 | 0/12 |


## The hub run

Machine: macOS-27.0.1-arm64-arm-64bit-Mach-O. Server: zebra. Base: `mlx-community/Llama-3.2-3B-Instruct-4bit`.

Craft `nightly@0.1.0`, `soma.craft/0.2`, hash `blake3:f0e5b0dc25f22534958332d6542868b6998c766283f4b09d74e647f8edd2df9c`, signed by author key `ed25519:572290ad3543111cbbccb7da5a232bd95221a5b8c74a1c4570e7ce119b7f5b2b`.

Held-out tasks, one run each at temperature 0 (tasks passed):

| | all | frame | struct-layout |
|---|---|---|---|
| base alone | 0/24 | 0/12 | 0/12 |
| base + craft | 0/24 | 0/12 | 0/12 |

Hub gate: **failed** (pass_rate 0.000 to 0.000, needs +0.05, no other metric may drop more than 0). Reasons: pass_rate: 0.0000 vs baseline 0.0000, needs +0.05.

- Outcome: **REJECTED, not published**.
- Receipt: `soma.receipt/0.2`, `attestation.level = hub`, signed by hub key `ed25519:e5c43dec35f32ab1551d4ea34472dd78276b2b8274c8ce128a4f3b593aee5867` (the key in hub.json).
- Base check: `tree-hash` (the hub hashed the MLX folder Zebra's import was made from).
- Sandbox in the receipt: kind `sandbox-exec`, network cut. Nested sandbox on this OS: works. The eval runner's own sandbox around model-written code: `sandbox-exec`.
- Author claims on this suite: 0 compared, 0 not compared.
- Suite: `soma-coding` rotation `oneshot-20261206T1641Z`, 24 tasks, hash `blake3:ad8fb84ef0b682f43b19b6ca971c9b825c49d717f7a625f02595428fb8f0cc92`.

## The second node

Not run: the hub did not publish the craft.
The node's own gate was not run.
