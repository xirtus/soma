# 2026-12-14T08-00-00Z_sexos_rtx3070_mesa_nvk_stage_n3_n4_134fps

- **Timestamp:** `2026-12-14T08:00:00Z`
- **Teacher:** `google/antigravity-frontier` (`cot_access=summary`, `effort=medium`)
- **Domain:** `rust-os-gpu-mesa-nvk-3d`
- **Verifier:** `PASS` via `Mesa NVK CI 49237948252 SUCCESS + Live Alienware x17 R1 (RTX 3070 GA104) v435: Stage N3 bit-exact 3D draw (status=0) + Stage N4 90 frames @ 134 FPS in Silk Shell window (status=0) + iommu.fault=0 + mmu.fault=0` (repaired=False)

## Task
Implement and verify Stage N3 (Vulkan 1.3 3D graphics pipeline C797 triangle with offscreen render target readback) and Stage N4 (live 3D animated spinning RGB triangle presented into a Silk Shell window) on Alienware x17 R1 RTX 3070.

## Context
Repo: Xaebia/sexos (PR #1474 feat/mesa-nvk-3d-wsi stacked on #1471 claude/mesa-nvk-master). Hardware: Alienware x17 R1, NVIDIA RTX 3070 Laptop GPU (GA104 NV174), SexOS v435.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Check local shader compiler (glslc), sex_app::Window pixel format (0xAARRGGBB / VK_FORMAT_B8G8R8A8_UNORM little-endian -> zero-swizzle copy), and Meson target layout in sexos-nvk-full.patch and pilot.sh.
**Action:**
```
glslc -O vertex/fragment SPIR-V 1.0 compilation + generate ports/mesa/winsys/sexos_nvk_draw_check.c and ports/mesa/winsys/sexos_nvk_window_check.c
```
**Observation:**
```
4 SPIR-V shaders compiled cleanly (draw_vert 219w, draw_frag 80w, win_vert 421w, win_frag 108w).
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Expose minimal C-ABI Silk Shell window bridge (sexos_nvk_window_open, sexos_nvk_window_present_bgra, sexos_nvk_window_close) in ports/mesa/service/nvk_platform.rs over sex_app::Window, add sex-app dep in pilot.sh crt/Cargo.toml, wire draw & window targets in sexos-nvk-full.patch and build_nvk.sh.
**Action:**
```
edit_file(sexos_nvk_platform.h, nvk_platform.rs, pilot.sh, sexos-nvk-full.patch, build_nvk.sh) && make -C ports/mesa check && make -C ports/mesa-nvk check && cargo check sexos_mesa_crt --target x86_64-sex-std.json
```
**Observation:**
```
All host C ASan/UBSan tests PASS, 9/9 mesa-nvk tests PASS, sexos_mesa_crt cross-check PASS with 0 warnings.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Push feat/mesa-nvk-3d-wsi, open PR #1474 to trigger Mesa NVK CI (49237948252), download & strip nvk_sexos_draw_check and nvk_sexos_window_check, verify key_bytes.py, deploy to x17 /bin/, and execute both live on RTX 3070.
**Action:**
```
gh pr create (PR #1474) -> Mesa NVK CI 49237948252 -> llvm-strip + key_bytes.py -> fetch to x17 /bin/ -> run nvk_sexos_draw_check & run nvk_sexos_window_check
```
**Observation:**
```
Stage N3: [nvk.draw] corner=0xff112233 center=0xff2288ff expected_corner=0xff112233 expected_center=0xff2288ff, status=0. Stage N4: [nvk.window] frames=90 size=624x358 ms=668 fps=134 center=0xff8888a1, status=0. iommu.fault=0, mmu.fault=0.
```

## Verifier Notes
Clean first-try build, link, and live bare-metal execution across both Stage N3 and Stage N4.
