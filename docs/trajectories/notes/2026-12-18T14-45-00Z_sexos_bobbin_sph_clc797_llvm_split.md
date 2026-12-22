# 2026-12-18T14-45-00Z_sexos_bobbin_sph_clc797_llvm_split

- **Timestamp:** `2026-12-18T14:45:00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-gpu-compiler`
- **Verifier:** `PASS` via `cargo test -p sex-bobbin -p sex-satin && bash scripts/satin_host_gate.sh && cargo check --target x86_64-sex.json & x86_64-sex-app.json` (repaired=True)

## Task
Align Satin 0xC797 3D graphics methods & Ampere SPH against clc797/clc797sph, restore abi::ROOT_SIZE=0x280 via ExtRoot, fix LLVM HashRecognize compile hang in satin_host_gate.sh, and push draft PR #1548.

## Context
Repo: Xaebia/sexos (worktree mw3-bobbin-scene -> gemini/bobbin-shaders-3d-scene), crates: sex-bobbin, sex-satin, apps/bobbinscene

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Cross-check graphics.rs 0xC797 methods & Root against NVIDIA clc797.h/clc797sph.h and restore ROOT_SIZE=0x280 by separating ExtRoot at abi::EXT_PTR=0x0a0.
**Action:**
```
Updated root.rs (ExtRoot), graphics.rs (clc797.h offsets, CompareOp 0x200..0x207, SET_CONSTANT_BUFFER_SELECTOR size/addr order, upload_kernel with 0x80 SPH), tests/{classes,graphics_sim,parts,sim,radeon_sim}.rs, and apps/bobbinscene/src/main.rs.
```
**Observation:**
```
cargo test -p sex-bobbin -p sex-satin: 87 passed, 0 failed; cross-target checks passed.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Sampled stalled rustc -O process under satin_host_gate.sh and found LLVM 21 LoopIdiomRecognizePass HashRecognize::digRecurrence exponential blowup on monolithic match+loop handlers and ThinLTO cross-CGU inlining.
**Action:**
```
Partitioned lower::compile_stage/run_body and rdna35::run_body/lower_rdna_mem_op into #[inline(never)] helpers, marked sm86::encode & gfx1151::encode #[inline(never)], and used -C codegen-units=1 in scripts/satin_host_gate.sh.
```
**Observation:**
```
bash scripts/satin_host_gate.sh completed cleanly in 1m20s with 87/87 tests passing.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Verify origin/master diff had no accidental deletions of bobbinrun/PR #1512 files; restored apps/bobbinrun, regenerated ci_paths.conf, pinned ABI hashes, re-ran full test and cross-target gates, committed, pushed, and opened draft PR.
**Action:**
```
Restored bobbinrun, verified 0 deletions vs origin/master, re-ran cargo test (87/87), cross-target cargo check, test_ci_paths (17/17), test_kernel_design_guardrails (12/12), update_abi_hashes, self_wait_pin check, committed a79682cf5, pushed gemini/bobbin-shaders-3d-scene, opened PR #1548.
```
**Observation:**
```
All gates PASS; https://github.com/Xaebia/sexos/pull/1548 created.
```

## Verifier Notes
87/87 Rust host+sim tests, 17/17 test_ci_paths, 12/12 kernel guardrails, 94 pinned ABI inputs, satin_host_gate.sh PASS (nvdisasm absent on macOS host -> host_tests_only).
