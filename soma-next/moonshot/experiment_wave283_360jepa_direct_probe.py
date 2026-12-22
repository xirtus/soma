#!/usr/bin/env python3
"""experiment_wave283_360jepa_direct_probe.py — Wave 283 (`MB_JEPA_3D_WORLD`):

**Direct `Sofilyzia/360-JEPA` (`360-jepa-c-dinov3-l.pth`) Spatial World-Model Probe
& SO(3) Ray-Consistency Verification on Tesla T4**:
  1. Uses `DeepCybo-PhysAI/360-JEPA` + `Sofilyzia/360-JEPA/360-jepa-c-dinov3-l.pth`.
  2. Renders deterministic 360° equirectangular (`256x512`) 3D geometric rooms + exact
     `SO(3)` rotated views (`30°`, `60°`, `45°/45°/30°`).
  3. Measures peak VRAM (`GB`), inference latency (`ms/pano`), and ray-aligned
     `16x32x1024` feature cosine similarity (`cos(warp(Z_up, rays, R), Z_rot)`) vs.
     unaligned and mismatched-scene baselines.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def ensure_360jepa_repo_and_weights() -> Path:
    repo = Path("/tmp/360-JEPA")
    if not repo.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/DeepCybo-PhysAI/360-JEPA.git", str(repo)], check=True)
    ckpt = repo / "weights" / "360-jepa-c-dinov3-l.pth"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    if not ckpt.exists():
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(repo_id="Sofilyzia/360-JEPA", filename="360-jepa-c-dinov3-l.pth", local_dir=str(ckpt.parent))
        print(f"  [HF Download] {p}", flush=True)
    return repo


def make_rot(deg: tuple) -> np.ndarray:
    rx, ry, rz = [math.radians(a) for a in deg]
    Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]], dtype=np.float32)
    Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]], dtype=np.float32)
    Rz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]], dtype=np.float32)
    return (Rz @ Ry @ Rx).astype(np.float32)


def render_synthetic_erp(h: int = 256, w: int = 512, R: np.ndarray | None = None, seed: int = 0) -> np.ndarray:
    """Render a deterministic 360° equirectangular room matching pano_jepa.geometry.directions."""
    colat = (np.arange(h, dtype=np.float32) + 0.5) * math.pi / h
    lon = (np.arange(w, dtype=np.float32) + 0.5) * 2.0 * math.pi / w - math.pi
    cc, ll = np.meshgrid(colat, lon, indexing="ij")
    dirs = np.stack([np.sin(cc) * np.cos(ll), np.sin(cc) * np.sin(ll), np.cos(cc)], axis=-1)
    d = dirs if R is None else (dirs @ R.T)  # d = R @ dir

    wx, wy, wz = d[..., 0], d[..., 1], d[..., 2]  # wz is up/down (cos(colat))
    img = np.zeros((h, w, 3), dtype=np.float32)
    up = np.clip(wz, 0.0, 1.0)
    img[..., 0] = 0.25 + 0.35 * (1.0 - up)
    img[..., 1] = 0.45 + 0.35 * (1.0 - up)
    img[..., 2] = 0.75 + 0.20 * up

    floor_mask = wz < -1e-3
    fx = wx[floor_mask] / (-wz[floor_mask])
    fy = wy[floor_mask] / (-wz[floor_mask])
    chk = ((np.floor(fx * 1.5).astype(np.int32) + np.floor(fy * 1.5).astype(np.int32)) & 1).astype(np.float32)
    if seed == 0:
        img[floor_mask, 0] = 0.25 + 0.45 * chk
        img[floor_mask, 1] = 0.22 + 0.40 * chk
        img[floor_mask, 2] = 0.18 + 0.35 * chk
    else:
        img[floor_mask, 0] = 0.15 + 0.35 * chk
        img[floor_mask, 1] = 0.45 + 0.35 * chk
        img[floor_mask, 2] = 0.25 + 0.25 * chk

    ang = np.arctan2(wy, wx)
    horiz = np.abs(wz) < 0.28
    img[horiz & (np.abs(ang) < 0.22)] = [0.90, 0.18, 0.18]
    img[horiz & (np.abs(ang - math.pi / 2) < 0.22)] = [0.92, 0.78, 0.15]
    img[horiz & (np.abs(ang + math.pi / 2) < 0.22)] = [0.18, 0.82, 0.32]
    return (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 283 `MB_JEPA_3D_WORLD`: DIRECT 360-JEPA-C SPATIAL WORLD-MODEL PROBE on {hw}")
    print("=" * 94, flush=True)

    repo = ensure_360jepa_repo_and_weights()
    sys.path.insert(0, str(repo))
    import yaml
    from torchvision import transforms
    from pano_jepa.data import normalize
    from pano_jepa.geometry import directions, warp
    from pano_jepa.models import Dino, weights

    ckpt_path = repo / "weights" / "360-jepa-c-dinov3-l.pth"
    torch.cuda.reset_peak_memory_stats()
    model = Dino(None)
    state = weights(ckpt_path)
    mapped = {k.replace("body.layer.", "body.model.layer."): v for k, v in state.items()}
    model.load_state_dict(mapped, strict=True)
    model = model.eval().to(device)
    vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"  [360-JEPA-C Loaded] VRAM={vram_gb:.2f} GB", flush=True)

    rays = directions(16, 32, device=device)

    def encode_erp(arr: np.ndarray) -> torch.Tensor:
        rgb = torch.from_numpy(arr).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(device)
        with torch.inference_mode():
            tokens = model(normalize(rgb))
            grid = tokens.reshape(1, 16, 32, -1).permute(0, 3, 1, 2).contiguous()
        return grid

    upright = render_synthetic_erp(256, 512, R=None, seed=0)
    other_scene = render_synthetic_erp(256, 512, R=None, seed=1)

    _ = encode_erp(upright)  # warmup
    torch.cuda.synchronize()
    t_enc = time.time()
    z_up = encode_erp(upright)
    torch.cuda.synchronize()
    lat_ms = (time.time() - t_enc) * 1000.0

    z_other = encode_erp(other_scene)
    neg_cos = float(F.cosine_similarity(z_up, z_other, dim=1).mean().item())

    rot_scores = {}
    for deg in [(30.0, 0.0, 0.0), (0.0, 60.0, 0.0), (45.0, 45.0, 30.0)]:
        R_np = make_rot(deg)
        r_img = render_synthetic_erp(256, 512, R=R_np, seed=0)
        z_r = encode_erp(r_img)
        R_t = torch.from_numpy(R_np).unsqueeze(0).to(device)
        z_up_warped = warp(z_up, rays, R_t)
        cos_aligned = float(F.cosine_similarity(z_up_warped, z_r, dim=1).mean().item())
        cos_raw = float(F.cosine_similarity(z_up, z_r, dim=1).mean().item())
        rot_scores[f"rot_{int(deg[0])}_{int(deg[1])}_{int(deg[2])}"] = {
            "ray_aligned_cos": round(cos_aligned, 4),
            "unaligned_cos": round(cos_raw, 4),
        }
        print(f"  [Tilt {deg}] ray_aligned_cos={cos_aligned:.4f} vs unaligned={cos_raw:.4f}", flush=True)

    mean_aligned = sum(v["ray_aligned_cos"] for v in rot_scores.values()) / len(rot_scores)
    keep = (mean_aligned > neg_cos + 0.10) and (vram_gb < 12.0)
    elapsed = round(time.time() - t0, 2)
    out = {
        "wave": "wave283_360jepa_direct_probe",
        "hardware": hw,
        "vram_gb": round(vram_gb, 3),
        "infer_ms": round(lat_ms, 2),
        "neg_scene_cos": round(neg_cos, 4),
        "mean_ray_aligned_cos": round(mean_aligned, 4),
        "rot_scores": rot_scores,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": elapsed,
    }
    Path("/tmp/wave283_360jepa_probe_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 283 VERDICT: {out['verdict']} | VRAM={vram_gb:.2f}GB | Lat={lat_ms:.1f}ms | AlignedCos={mean_aligned:.4f} vs Neg={neg_cos:.4f} | {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
