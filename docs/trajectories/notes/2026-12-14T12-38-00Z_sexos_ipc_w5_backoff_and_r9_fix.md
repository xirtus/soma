# 2026-12-14T12-38-00Z_sexos_ipc_w5_backoff_and_r9_fix

- **Timestamp:** `2026-12-14T12:38:00Z`
- **Teacher:** `google/gemini-4-neon-high` (`cot_access=summary`, `effort=high`)
- **Domain:** `sexos-microkernel-ipc`
- **Verifier:** `PASS` via `tests/pdx_backoff_bench.rs + cargo check (sex-app, spindle, kernel) + ipc_v2_host_gate.sh + test_kernel_design_guardrails.py + check_self_wait pin` (repaired=True)

## Task
Diagnose CI_RUN_ID=49280159167 QEMU faults (pd=3 #GP and pd=1 kernel #PF) and eliminate Gap #8 sys_yield() busy-spin storms across crates/sex-pdx and crates/sex-app on moonshot/x17-ipc.

## Context
Repo: Sex (.worktrees/moonshot-ipc, branch moonshot/x17-ipc), crates: sex-pdx, sex-app, sex-kernel

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Audited /tmp/sexos-ci-proof/serial.log and commit 2952e7c28: regs_ptr is *const SyscallRegs (sizeof=72), so regs_ptr.wrapping_add(48) added 48*72=0xD80 bytes instead of 48 bytes. For pd=1 (regs_ptr=0x44444446ef78), +0xD80=0x44444446fcf8 hit the unmapped guard page above kstack_top=0x44444446f000; for pd=3 (regs_ptr=0x4444444cff78), +0xD80 read heap garbage into saved_r9 (preserved across sex-pdx syscall asm), causing user #GP(0) at 0x421400cd.
**Action:**
```
Patch kernel/src/scheduler.rs:1580 to *(regs_ptr as *const u64).add(6) (commit 68d4e2d9d)
```
**Observation:**
```
r9_pipeline_check PASS, kernel x86_64-sex.json release check PASS, syscall_fastpath_contract 4/4 PASS.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Audited check_self_wait.py and kernel/src/program_workers.rs: calling sys_wait_self_ticks from shared sex-pdx backoff would break BOOT-service self_wait task/tick invariants, whereas program_threads::wait_for(NEVER, 0, ms) sleeps ticklessly on all user program tasks and returns DENIED once on BOOT services (cached via WAIT_FOR_SUPPORTED). Built zero-alloc no_std sex_pdx::backoff::{Backoff, sleep_ms, FutexLock, ReentrantFutexLock} and wired ~30 sys_yield() spin loops across sex-pdx and sex-app.
**Action:**
```
Implement crates/sex-pdx/src/backoff.rs, wire crates/sex-pdx and crates/sex-app, add FutexLock::try_lock() for restricted_files.rs after initial cargo check caught BUSY import (repaired), commit 819edd0cf
```
**Observation:**
```
cargo check (sex-app, spindle, kernel on x86_64-sex.json) PASS; tests/pdx_backoff_bench.rs 5/5 PASS (net::pause 15,073x host / 17,330x x17 fewer syscalls; 50ms ERR_SERVICE_NOT_READY storm 3,754x fewer syscalls; 4-thread files::Turn 57.4x; 4-thread net::Turn 68.3x); sqring 8/8, syscall_contract 4/4, fpu_fastpath 6/6, ipc_v2_host_gate PASS (4/4 mutants), test_kernel_design_guardrails 8/8 OK, sex-pdx self_wait pin OK.
```

## Verifier Notes
Commits 68d4e2d9d and 819edd0cf on moonshot/x17-ipc; /tmp/sexos-x17-ipc removed; worktree clean.
