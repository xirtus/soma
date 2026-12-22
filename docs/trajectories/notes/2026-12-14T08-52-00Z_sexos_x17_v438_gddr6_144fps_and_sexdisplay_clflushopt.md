# 2026-12-14T08-52-00Z_sexos_x17_v438_gddr6_144fps_and_sexdisplay_clflushopt

- **Timestamp:** `2026-12-14T08:52:00Z`
- **Teacher:** `google/antigravity-frontier` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `systems-gpu-compositor`
- **Verifier:** `PASS` via `x17_v438_gddr6_144fps_and_sexdisplay_host_gates` (repaired=False)

## Task
Eliminate the 1.3s PRAMIN readback bottleneck in RTX 3070 GDDR6 DEVICE_LOCAL VRAM allocation and optimize sexdisplay Intel scanout flushing, plan=strip row-limiting, and top-bar pill caching; deploy and verify live on Alienware x17 R1 (v438).

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Diagnosed the v436 GDDR6 45 FPS regression: Dirty::clear() called pramin::stage_page() per 4 KiB page, issuing 985,920 non-posted PCIe BAR0 MMIO reads (~1.3 us each = ~1.28s for 3.75 MiB). Added Mmio::write64 (native 64-bit volatile stores on Bar0) and pramin::zero_range() to stream 64-bit posted zero writes in 1 MiB PRAMIN window chunks with only 1 selector switch and 2 flush/verify reads per 1 MiB slice.
**Action:**
```
Edited crates/sex-gpu-nv/src/{lib,pramin,program_vram}.rs and servers/sexgpu-nv/src/main.rs; ran cargo test --manifest-path crates/sex-gpu-nv/Cargo.toml and PIE cross-compile.
```
**Observation:**
```
214/214 unit tests + all integration tests + 3 doc tests PASS including zero_range_streams_64bit_across_window_boundary_with_minimal_reads; sexgpu-nv PIE ELF built in 12.85s and passed scripts/key_bytes.py.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** In sexdisplay, detected CPUID.7.0:EBX[23] (CLFLUSHOPT) once in intel.rs to replace serializing clflush+mfence with clflushopt+sfence on Tiger Lake, skipped front->back catch-up copy on full-screen overwrites, limited plan=strip diffing to 0..bar_h via preparation.limit_rows, and hoisted bar_pill_bg text/menu geometry into a per-frame BarPillCache.
**Action:**
```
Edited servers/sexdisplay/src/{intel,main}.rs and ran scripts/display_frame_output_host_gate.sh.
```
**Observation:**
```
Initial host gate failed with E0425 (begin_bar_pill_cache not in extracted pipeline) and E0061 (gpu_back_buffer arity mismatch).
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Moved BarPillCache begin/end into raster_strip (outside the extracted render_prepared pipeline) and updated the gpu_back_buffer host double in scripts/display_frame_output_host_gate.sh.
**Action:**
```
Edited servers/sexdisplay/src/main.rs and scripts/display_frame_output_host_gate.sh; re-ran both host gates and cross-compiled sexdisplay PIE ELF with -p sexdisplay.
```
**Observation:**
```
display_frame_output_host_gate.sh PASS (50 tests + 14 mutants + 4 controls), display_decor_host_gate.sh PASS (34 tests), sexdisplay PIE ELF built in 18.66s and passed scripts/key_bytes.py.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Overlaid both verified PIE ELFs into clean CI 49205298272 boot.img (verified sexos.sexfs.reads=2 count=1), signed v438, OTA updated x17 over Tether, verified slot A acceptance in standard mode, then booted NVIDIA mode and ran Stage N1-N4 on RTX 3070 GA104.
**Action:**
```
Deployed v438 OTA, ran display.frame.cost comparison + boot once nvidia + Stage N1-N4 (nvk_sexos_{device,compute,draw,window}_check), opened PR #1478 and PR #1479, and cleaned worktrees.
```
**Observation:**
```
v438 accepted healthy in slot A; Stage N1/N2/N3 PASS; Stage N4 in real 64 MiB GDDR6 hit frames=90 size=624x358 ms=622 fps=144 center=0xff8888a1 (3.16x faster than v436 45 FPS and faster than sysmem 137 FPS) with 100% VRAM reclaim (used=0x0) and 0 IOMMU/MMU faults.
```
