# 2026-12-18T16-57-00Z_bobbin_separate_rdna35_0xc797_from_rtx_chain

- **Timestamp:** `2026-12-18T16:57:00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-gpu-compiler`
- **Verifier:** `PASS` via `PATH=/opt/homebrew/bin:$PATH CARGO_TARGET_DIR=/tmp/sexos-mw3-bobbin RUSTFLAGS='-C codegen-units=1' cargo test --locked -p sex-bobbin -p sex-satin` (repaired=True)

## Task
Resolve PR #1548 hardware review by restoring SM86 core files to origin/master (zero conflict with origin/claude/rtx-zebra-run-x17, zero un-oracled ALD/AST/KIL/TLD/IDP.4A/STL.EF emitters) while preserving RDNA 3.5 (gfx1151/rdna35), 0xC797 + Sph + ROOT_SIZE=0x280, and >100k-vert scene reference.

## Context
Repo: Xaebia/sexos (worktree mw3-bobbin-scene), crates: sex-bobbin, sex-satin, apps/bobbinscene

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Restore SM86 compute/dispatch/sim files (lower.rs, sm86.rs, sched.rs, tensor.rs, compile.rs, encode.rs, dispatch.rs, qmd.rs, sim.rs) to origin/master so PR #1548 has zero conflict with claude/rtx-zebra-run-x17 and zero un-oracled SM86 instructions.
**Action:**
```
git checkout origin/master -- crates/sex-bobbin/src/{lower.rs,sm86.rs,sched.rs,tensor.rs} crates/sex-bobbin/tests/{compile.rs,encode.rs} crates/sex-satin/src/{dispatch.rs,qmd.rs} crates/sex-satin/tests/sim.rs
```
**Observation:**
```
Restored cleanly; ShaderStage moved to sph.rs and PushPtr vector loads added to rdna35.rs so compile_scene_shaders_gfx1151 compiles all 4 scene shaders.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Update graphics_sim.rs to decode 0xC797 pushbuffers + Sph headers and execute compiled gfx1151 kernels (fixing vertex attr component decode 0x12/0x04/0x02/0x01), update bobbinscene as self-checked reference binary, and verify all crates and oracles.
**Action:**
```
PATH=/opt/homebrew/bin:$PATH CARGO_TARGET_DIR=/tmp/sexos-mw3-bobbin RUSTFLAGS='-C codegen-units=1' cargo test --locked -p sex-bobbin -p sex-satin && bash scripts/satin_host_gate.sh && cargo build --release -p bobbinrun -p bobbinscene --target x86_64-sex-app.json
```
**Observation:**
```
77 passed, 0 failed (sex-bobbin 32, sex-satin 45); satin_host_gate.sh PASS; x86_64-sex check & release builds PASS; CI satin/oracle run 50342715893 PASS.
```

## Verifier Notes
77/77 tests pass locally with llvm-mc 23.1.5, satin_host_gate.sh passes, x86_64-sex builds pass, Python gates pass, CI satin/oracle 50342715893 passed on commit c5a62fd84.
