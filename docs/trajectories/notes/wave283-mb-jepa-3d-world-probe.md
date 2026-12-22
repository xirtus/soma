# wave283-mb-jepa-3d-world-probe

- **Timestamp:** `2026-12-18T04:38:00Z`
- **Teacher:** `google/antigravity-frontier` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-jepa-3d`
- **Verifier:** `FAIL` via `mean_ray_aligned_cos > neg_scene_cos + 0.10 AND vram_gb < 12.0` (repaired=False)

## Task
Wave 283 (MB_JEPA_3D_WORLD): Direct Sofilyzia/360-JEPA (360-jepa-c-dinov3-l.pth) VRAM, latency, and SO(3) ray-consistency probe on Tesla T4.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Cloned DeepCybo-PhysAI/360-JEPA, downloaded 360-jepa-c-dinov3-l.pth, mapped body.layer.* -> body.model.layer.* with strict=True for Colab transformers DINOv3ViTModel, and benchmarked 256x512 ERP encoding.
**Action:**
```
soma_colab_runner.py experiment_wave283_360jepa_direct_probe.py /tmp/wave283_360jepa_probe_results.json wave283_360jepa_probe_results.json
```
**Observation:**
```
Loaded in 1.13 GB VRAM, 119.17 ms/pano on T4. Raw cosine without LayerNorm had 0.9501 DC bias across scenes and R vs R.T warp sign mismatch; queued r002 with F.layer_norm(Z) and exact R.T.
```
