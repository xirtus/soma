# 2026-12-14T09-34-00Z_sexos_x17_rtx3070_1682fps_mailbox_wsi_and_sexgl_spirv13

- **Timestamp:** `2026-12-14T09:34:00Z`
- **Teacher:** `google/antigravity-frontier` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `systems-gpu-wsi-browser`
- **Verifier:** `PASS` via `mesa_nvk_ci_49253067697_and_x17_1682fps_and_sexgl_spirv_tests` (repaired=False)

## Task
Push live RTX 3070 Vulkan 3D rendering past 360 FPS via double-buffered VkFence pipelining and mailbox-paced Silk Shell presentation, and add native naga SPIR-V 1.3 compilation to crates/sex-gl for Kaleidoscope GPU WebGL2/WebGPU.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Profiled v440 (154 FPS, 6.48 ms/frame) and identified that while the RTX 3070 retired frames in ~8us (fast_spin=272), synchronous vkQueueWaitIdle + blocking win.show_pixels() IPC consumed 6.47 ms/frame. Upgraded ports/mesa/winsys/sexos_nvk_window_check.c to a 2-frames-in-flight double-buffered VkFence pipeline (360 frames) and ports/mesa/service/nvk_platform.rs to VK_PRESENT_MODE_MAILBOX_KHR cadence (16 ms display pacing without blocking GPU frames).
**Action:**
```
Edited nvk_platform.rs and sexos_nvk_window_check.c, opened PR #1483, ran Mesa NVK CI 49253067697, stripped debug symbols (61 MiB -> 13 MiB), hot-deployed to /bin/nvk_sexos_window_check on live x17 v440 NVIDIA mode, and ran 3x 360-frame benchmarks.
```
**Observation:**
```
Mesa NVK CI 49253067697 succeeded; live x17 RTX 3070 hit 1,434 / 1,682 / 1,674 FPS (360 frames in 214 ms = 0.59 ms/frame, 37.4x faster than v436 45 FPS and 4.67x above 360 FPS target) with dynamic GSP P0 boost on/off Ok(()), 100% 512 MiB GDDR6 reclaim, and 0 faults.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Enabled naga spv-out in crates/sex-gl/Cargo.toml (resolved offline from workspace vendor cache) and added crates/sex-gl/src/spirv.rs to compile validated WebGPU WGSL and WebGL2 GLSL shaders into SPIR-V 1.3 (0x07230203) ready for Mesa 25.0.3 NVK vkCreateShaderModule.
**Action:**
```
Added crates/sex-gl/src/spirv.rs, enabled spv-out, ran cargo test spirv, opened PR #1484, and cleaned worktree.
```
**Observation:**
```
3/3 SPIR-V 1.3 unit tests PASS (WGSL vertex/fragment, WGSL compute, GLSL 450 vertex/fragment).
```
