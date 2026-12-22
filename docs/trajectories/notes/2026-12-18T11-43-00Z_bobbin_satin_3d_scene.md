# 2026-12-18T11-43-00Z_bobbin_satin_3d_scene

- **Timestamp:** `2026-12-18T11:43:00Z`
- **Teacher:** `google/gemini-3-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-gpu-compiler-vulkan`
- **Verifier:** `PASS` via `CARGO_TARGET_DIR=/tmp/sexos-mw3-gpu cargo test -p sex-bobbin -p sex-satin && cargo check -p sex-bobbin -p sex-satin -p bobbinscene --target x86_64-sex.json -Z build-std=core,alloc && bash scripts/satin_host_gate.sh` (repaired=True)

## Task
Expand SexOS Bobbin SPIR-V -> sm_86/rdna35 coverage, Satin 0xC797 3D graphics + compute simulator, and >100k-vertex 3D scene pipeline.

## Context
Repo: Xaebia/sexos (worktree mw3-bobbin-scene), crates: sex-bobbin, sex-satin, bobbinscene

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Diagnose why unstructured back-edge rejection failed: BRANCH and BRANCH_CONDITIONAL allowed jumping backwards to already-visited non-loop-header labels. Enforce headers.contains_key check for back edges and implement allocate_with_spill with LDL/STL local-memory spills and cycle-free fragment output pinning.
**Action:**
```
edit_file(crates/sex-bobbin/src/lower.rs) && cargo test -p sex-bobbin
```
**Observation:**
```
29 baseline tests pass (13 compile, 4 encode, 5 gfx1151 with llvm-mc, 7 tensor_8b).
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Simulator test nested_if_phi_switch_loop_break_and_select_run_on_sim caught trampoline fallthrough bug in lower.rs: when f_dest == next or t_dest == next while phi trampolines are non-empty, control fell directly into trampoline[0]. Always emit BRA to fallthrough target when trampolines are non-empty and for all non-final trampolines.
**Action:**
```
edit_file(crates/sex-bobbin/src/lower.rs) && cargo test -p sex-satin --test sim
```
**Observation:**
```
19/19 SM86 compute sim tests pass including nested if/OpPhi/OpSwitch/break/continue, f16/int64/IDP4A, spills, atomics, subgroups, and images.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** 3D depth+kill sim test caught frag_roots being deleted by copy_propagate and common_subexpressions when an alpha component had >1 read (blocking coalesce_moves). Protect frag_roots from removal/renaming in common_subexpressions and copy_propagate, and add S2R SR_LANEID in fragment quad sim.
**Action:**
```
edit_file(crates/sex-bobbin/src/lower.rs, crates/sex-satin/tests/graphics_sim.rs) && cargo test -p sex-satin --test graphics_sim
```
**Observation:**
```
2/2 3D graphics sim tests pass: Z-occlusion/OpKill and full 102,162-vertex compute cull + 0xC797 3D raster + DPdx/DPdy FS + post checksum.
```

## Verifier Notes
All 76 cargo tests (34 sex-bobbin + 42 sex-satin) and all 82 satin_host_gate.sh rustc tests passed; x86_64-sex.json check passed; nvdisasm oracle skipped on macOS host (no nvidia-cuda-nvdisasm).
