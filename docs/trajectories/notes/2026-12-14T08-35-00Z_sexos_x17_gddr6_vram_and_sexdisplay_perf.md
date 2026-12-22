# 2026-12-14T08-35-00Z_sexos_x17_gddr6_vram_and_sexdisplay_perf

- **Timestamp:** `2026-12-14T08:35:00Z`
- **Teacher:** `google/antigravity-frontier` (`cot_access=summary`, `effort=medium`)
- **Domain:** `rust-os-gpu-vram-compositor`
- **Verifier:** `PASS` via `Live x17 v436/v437: GDDR6 DEVICE_LOCAL VRAM 5.125 MiB alloc/bind(kind=6)/draw/free(used=0) + iommu.fault=0 + mmu.fault=0; sexdisplay v437 healthy + decor_split[1] 4.6x speedup + host gates PASS; Mesa NVK CI 49242745507 SUCCESS` (repaired=True)

## Task
Produce a 3-day Alienware x17 R1 engineering roadmap and execute live hardware iterations: (1) real 64 MiB GDDR6 DEVICE_LOCAL VRAM pool in sexgpu-nv + Mesa NVK, and (2) sexdisplay vectorized blit + write_bytes erase + zero-sqrt decor_lut.

## Context
Repo: Xaebia/sexos (PR #1475 feat/rtx-gddr6-vram, PR #1476 feat/mesa-nvk-gddr6, PR #1477 perf/sexdisplay-fastblit). Hardware: Alienware x17 R1 (i7-11800H, RTX 3070 Laptop GA104), SexOS v436/v437.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Run live x17 v435 baseline (3x GPU stress + bench microbenchmark + display.frame.cost + boot.kernel.cost) while a research subagent audits RTX/Mesa, sexdisplay, and Kaleidoscope (apps/web) for the 3-day roadmap.
**Action:**
```
invoke_subagent(3-Day x17 Roadmap Researcher) && tx.sh run draw/compute/2x window/bench && write_file(x17_3day_roadmap.md)
```
**Observation:**
```
GPU stress 100% PASS (129-137 FPS, 0 faults); bench null_syscall=169 cycles, ipc_roundtrip=5267 cycles, memcpy=52132 cycles/MiB; display.frame.meter p50=12ms, decor_split=514/915/8011.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Implement Day 1 Iteration #1: scale ProgramVram to 4096 chunks with free_extent/used_bytes, add DynamicVas::map_vram (Aperture::LocalVideo) and PinTable::insert_vram, add NVK v3 VRAM_ALLOC/VRAM_FREE/VRAM_USED (11..13), carve 64 MiB GDDR6 pool in program_channel.rs, and route unmapped NVKMD_MEM_LOCAL/VRAM in nvkmd_sexos.c to GDDR6.
**Action:**
```
edit sex-gpu-nv + sex-pdx + sexgpu-nv (PR #1475) + ports/mesa (PR #1476) && OTA v436 to x17 && fix positional sexos_nvk_service field order (ad83f6413) -> Mesa NVK CI 49242745507 -> fetch to x17 /bin/
```
**Observation:**
```
Live on x17 v436: phase=vram_pool base=0x3a00000 bytes=0x4000000; Stage N3/N4 allocated 5.125 MiB real GDDR6 (kind=6 tiled + kind=0, aperture=vram), rendered bit-exact triangles, reclaimed to used=0x0, iommu.fault=0, mmu.fault=0.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Implement Day 1 Iteration #2: replace scalar 32-bit write_volatile loops in sexdisplay publish_frame and frame_output::Store::erase with copy_nonoverlapping/write_bytes, wire compile-time zero-sqrt decor_lut + word-level bitmask marking in decor.rs, update display_frame_output_host_gate mutant target and tests/display_decor.rs.
**Action:**
```
edit servers/sexdisplay/src/{main.rs,frame_output.rs,decor.rs} (PR #1477) && run display_frame_output + display_decor host gates && OTA v437 to x17
```
**Observation:**
```
v437 booted healthy in slot B (0 crashes); decor_split[1] dropped 4.6x (915 -> 186-198 kcyc), fast_kcyc on plan=full dropped 19% (7578 -> 6174 kcyc).
```

## Verifier Notes
Repaired sexos_nvk_service positional initializer order for test_nvkmd and updated display_frame_output_host_gate skip-cpu-copy mutant target.
