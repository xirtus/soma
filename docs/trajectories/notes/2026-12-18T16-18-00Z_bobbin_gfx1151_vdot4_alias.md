# 2026-12-18T16-18-00Z_bobbin_gfx1151_vdot4_alias

- **Timestamp:** `2026-12-18T16:18:00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-gpu-compiler`
- **Verifier:** `PASS` via `PATH=/opt/homebrew/bin:$PATH CARGO_TARGET_DIR=/tmp/sexos-mw3-bobbin RUSTFLAGS='-C codegen-units=1' cargo test --locked -p sex-bobbin -p sex-satin` (repaired=True)

## Task
Fix PR #1548 Host regressions CI llvm-mc mismatch on v_dot4_i32_i8 vs v_dot4_i32_iu8 neg_lo:[1,1,0], rebase onto origin/master 98df38201, and verify all sex-bobbin/sex-satin/SexOS targets.

## Context
Repo: Xaebia/sexos (worktree mw3-bobbin-scene), crates: sex-bobbin, sex-satin, bobbinrun, bobbinscene

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Rebase mw3/bobbin-scene onto origin/master 98df38201 and check llvm-mc encodings for v_dot4_i32_i8 vs v_dot4_i32_iu8 neg_lo:[1,1,0].
**Action:**
```
git rebase origin/master && printf 'v_dot4_i32_i8 v0, v1, v2, v3\nv_dot4_i32_iu8 v0, v1, v2, v3 neg_lo:[1,1,0]\n' | /opt/homebrew/bin/llvm-mc --arch=amdgcn --mcpu=gfx1151 --show-encoding
```
**Observation:**
```
Both lines assemble to identical bytes [0x00,0x40,0x16,0xcc,0x01,0x05,0x0e,0x7c]; LLVM 23 disassembles as v_dot4_i32_i8 while older LLVM <23 disassembles as v_dot4_i32_iu8 ... neg_lo:[1,1,0].
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Normalize both sides in tests/gfx1151.rs::assert_matches_llvm so verification passes on both LLVM <23 (Linux CI) and LLVM 23+ (macOS), then run full Rust, SexOS target, and Python verification gates.
**Action:**
```
edit_file(crates/sex-bobbin/tests/gfx1151.rs) && PATH=/opt/homebrew/bin:$PATH CARGO_TARGET_DIR=/tmp/sexos-mw3-bobbin RUSTFLAGS='-C codegen-units=1' cargo test --locked -p sex-bobbin -p sex-satin && bash scripts/satin_host_gate.sh
```
**Observation:**
```
88 passed; 0 failed (sex-bobbin 38, sex-satin 50 including 6 llvm-mc oracle tests); satin/oracle CI run 50334119626 passed CUDA 13.5 nvdisasm.
```

## Verifier Notes
88/88 passed locally with Homebrew LLVM 23.1.5 llvm-mc, satin_host_gate.sh passed, x86_64-sex check & x86_64-sex-app release builds passed, CI satin/oracle 50334119626 passed on commit e77f4fb32; Rust CI Host regressions queued repo-wide.
