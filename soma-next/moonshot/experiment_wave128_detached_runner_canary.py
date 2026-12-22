#!/usr/bin/env python3
"""experiment_wave128_detached_runner_canary.py — Wave 128 (`MB-288`):

Verifies `soma_colab_runner.py` (Detached Lease + Heartbeat Watchdog) on `soma-gpu-rsi`
by running a quick 15s GPU tensor + `/tmp/soma_15skill_ternary.soma_cascade` SHA-256 verification canary.
"""
from __future__ import annotations

import hashlib
import json
import tarfile
import time
from pathlib import Path

import torch


def main() -> None:
    t0 = time.time()
    hw = torch.cuda.get_device_name(0)
    casc = Path("/tmp/soma_15skill_ternary.soma_cascade")
    with tarfile.open(casc, "r:gz") as tf:
        man = json.loads(tf.extractfile("manifest.json").read().decode())
        sha_ok = all(hashlib.sha256(tf.extractfile(fn).read()).hexdigest() == meta["sha256"] for fn, meta in man["files"].items())
    # Sleep 12s to force >=2 heartbeat polls
    time.sleep(12)
    out = {
        "wave": "wave128_detached_runner_canary",
        "hardware": hw,
        "bundle_kb": round(casc.stat().st_size / 1024.0, 2),
        "n_carts": len(man["files"]),
        "sha256_ok": sha_ok,
        "verdict": "KEEP" if sha_ok else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave128_canary_results.json").write_text(json.dumps(out, indent=2))
    print(f"WAVE 128 VERDICT: {out['verdict']} | {out['bundle_kb']}KB | SHA256={sha_ok}", flush=True)


if __name__ == "__main__":
    main()
