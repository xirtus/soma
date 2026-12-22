# Colab runs

Runs `soma learn` on a Google Colab GPU, so model runs do not take memory or disk on a laptop.

```
tools/colab/launch.sh COMMIT OUT_DIR [--models ID,ID] [--seeds 0,1,2]
```

It needs Google's [`colab` CLI](https://github.com/googlecolab/google-colab-cli), signed in, and a commit that is
pushed to GitHub. It starts a GPU VM, runs the job detached, copies the results to `OUT_DIR` and stops the VM, also
when the job fails or passes `MAX_MIN` minutes. `GPU=T4|L4|A100` picks the card.

- `launch.sh`: runs on the local machine and only talks to Colab.
- `learn_runs.py`: runs on the VM. Each model learns the made-up Tarn Ridge handbook as its own teacher, once per seed.
  `summary.json` has every run's `report.json`.
- `torch_serve.py`, `torch_train.py`: PyTorch stand-ins for `mlx_lm server` and `mlx_lm lora`, same settings.

The adapters use PEFT's tensor names, so Zebra and mlx_lm cannot load them yet, and the numbers are PyTorch numbers,
not MLX numbers. What needs Apple hardware (Metal speed) still goes through `tools/macq`.
