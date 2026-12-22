#!/usr/bin/env python3
"""experiment_wave283_r002_360jepa_ln_probe.py — Wave 283_r002:

Verify `360-jepa-c-dinov3-l.pth` `SO(3)` ray-aligned equivariance using `LN(Z)`
(`360-JEPA-C`'s exact feature normalization), `R.T` ray transport, and distinct 3D scenes.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_wave283_360jepa_direct_probe import ensure_360jepa_repo_and_weights, make_rot, render_synthetic_erp  # noqa: E402


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    hw = torch.cuda.get_device_name(0)
    repo = ensure_360jepa_repo_and_weights()
    sys.path.insert(0, str(repo))
    from pano_jepa.data import normalize
    from pano_jepa.geometry import directions, warp
    from pano_jepa.models import Dino, weights

    ckpt_path = repo / "weights" / "360-jepa-c-dinov3-l.pth"
    model = Dino(None)
    state = weights(ckpt_path)
    model.load_state_dict({k.replace("body.layer.", "body.model.layer."): v for k, v in state.items()}, strict=True)
    model = model.eval().to(device)
    rays = directions(16, 32, device=device)

    def encode_ln(arr: np.ndarray) -> torch.Tensor:
        rgb = torch.from_numpy(arr).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(device)
        with torch.inference_mode():
            tokens = model(normalize(rgb))
            tokens = F.layer_norm(tokens, (tokens.shape[-1],))
            return tokens.reshape(1, 16, 32, -1).permute(0, 3, 1, 2).contiguous()

    upright = render_synthetic_erp(256, 512, R=None, seed=0)
    # Genuinely different scene: upside-down / flipped + rotated + different palette
    other_scene = render_synthetic_erp(256, 512, R=make_rot((180.0, 90.0, 0.0)), seed=1)

    z_up = encode_ln(upright)
    z_other = encode_ln(other_scene)
    neg_cos = float(F.cosine_similarity(z_up, z_other, dim=1).mean().item())

    rot_scores = {}
    for deg in [(30.0, 0.0, 0.0), (0.0, 60.0, 0.0), (45.0, 45.0, 30.0)]:
        R_np = make_rot(deg)
        r_img = render_synthetic_erp(256, 512, R=R_np, seed=0)
        z_r = encode_ln(r_img)
        R_t = torch.from_numpy(R_np.T).unsqueeze(0).to(device)
        z_up_warped = warp(z_up, rays, R_t)
        cos_aligned = float(F.cosine_similarity(z_up_warped, z_r, dim=1).mean().item())
        cos_raw = float(F.cosine_similarity(z_up, z_r, dim=1).mean().item())
        rot_scores[f"rot_{int(deg[0])}_{int(deg[1])}_{int(deg[2])}"] = {
            "ray_aligned_cos": round(cos_aligned, 4),
            "unaligned_cos": round(cos_raw, 4),
        }
        print(f"  [Tilt {deg}] ray_aligned_cos={cos_aligned:.4f} vs unaligned={cos_raw:.4f}", flush=True)

    mean_aligned = sum(v["ray_aligned_cos"] for v in rot_scores.values()) / len(rot_scores)
    mean_unaligned = sum(v["unaligned_cos"] for v in rot_scores.values()) / len(rot_scores)
    keep = (mean_aligned > mean_unaligned + 0.05) and (mean_aligned > neg_cos + 0.10)
    elapsed = round(time.time() - t0, 2)
    out = {
        "wave": "wave283_r002_360jepa_ln_probe",
        "hardware": hw,
        "neg_scene_cos": round(neg_cos, 4),
        "mean_ray_aligned_cos": round(mean_aligned, 4),
        "mean_unaligned_cos": round(mean_unaligned, 4),
        "rot_scores": rot_scores,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": elapsed,
    }
    Path("/tmp/wave283_r002_360jepa_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 283_r002 VERDICT: {out['verdict']} | Aligned={mean_aligned:.4f} vs Unaligned={mean_unaligned:.4f} vs Neg={neg_cos:.4f} | {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
