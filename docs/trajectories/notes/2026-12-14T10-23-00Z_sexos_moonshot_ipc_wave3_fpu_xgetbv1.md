# 2026-12-14T10-23-00Z_sexos_moonshot_ipc_wave3_fpu_xgetbv1

- **Timestamp:** `2026-12-14T10-23-00Z`
- **Teacher:** `google/gemini-4-neon` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-microkernel-fpu`
- **Verifier:** `PASS` via `cargo build --target x86_64-sex.json --release && python3 scripts/check_scheduler_switch.py && python3 scripts/self_wait_pin.py check && python3 -m unittest scripts/tests/test_kernel_design_guardrails.py && bash scripts/ipc_v2_host_gate.sh && rustc --edition=2021 -O --test tests/fpu_switch_fastpath.rs` (repaired=False)

## Task
Eliminate unnecessary 2,688B AVX-512 xsavec64/xrstor64 on SexOS same-core IPC handoffs safely under PKU/SMAP and CVE-2018-3665, verify real x86_64-sex release kernel build, check_scheduler_switch.py, disassembly, guardrails (<28,735 LOC), and host unit/benchmark tests.

## Context
Repo: SexOS worktree .worktrees/moonshot-ipc (branch moonshot/ipc). All BOOT services compile with x86_64-sex.json (-mmx,-sse,-sse2,+soft-float), while apps compile with x86_64-sex-app.json (+sse,+sse2). Kernel budget headroom: 28 LOC.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Audit kernel/src/fpu.rs, scheduler.rs, x86_64-sex.json, and x86_64-sex-app.json. Reject CR0.TS lazy FPU traps (vulnerable to CVE-2018-3665 Lazy FP speculative register leak on x17 Tiger Lake + ~1,000-cycle #NM trap on SIMD apps). Spot two huge wins: (1) FpuState::INIT set XSTATE_BV=0b11 instead of 0, defeating XRSTOR hardware init tracking; (2) hardware XGETBV(ECX=1) reads live XINUSE in ~4 cycles so clean soft-float service switches skip BOTH xsavec64 and xrstor64 while dirty->clean switches scrub via fast-init XRSTOR(XSTATE_BV=0).
**Action:**
```
read_file(x86_64-sex.json, x86_64-sex-app.json, kernel/src/fpu.rs, kernel/tests/unit/fpu.rs, kernel/src/scheduler.rs)
```
**Observation:**
```
Confirmed all BOOT services use soft-float, FpuState::INIT had bytes[512]=0b11, and scheduler_finish_switch eagerly executed xsavec64+xrstor64 on every task switch.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Extract pure CoreFpuSlot state machine into crates/sex-kernel-rules/src/fpu_switch.rs (using CLEAN_SENTINEL=1 inside FPU_LOADED[core] for zero extra static arrays), set FpuState::INIT XSTATE_BV=0, detect CPUID 0xD.1 bit 2 (HAS_XGETBV1) and add hw_is_clean() in kernel/src/fpu.rs, and wire into scheduler_finish_switch + Task::fpu_clean. Catch and fix me pointer cast in Task::rearm().
**Action:**
```
write_file(fpu_switch.rs, tests/fpu_switch_fastpath.rs) && edit_file(fpu.rs, scheduler.rs, kernel/tests/unit/fpu.rs)
```
**Observation:**
```
fpu_switch_fastpath 6/6 PASS (eager_512B 68.84 ns -> clean_fastpath 0.26 ns, 266.49x host model speedup); guardrails 9/9 PASS (kernel_lines=28725, budget 28735, headroom 10); self_wait_pin OK; ipc_v2_host_gate PASS (4/4 mutants).
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Build real x86_64-sex release sex-kernel, run check_scheduler_switch.py, and inspect scheduler_finish_switch disassembly via llvm-objdump.
**Action:**
```
cargo build --target x86_64-sex.json --release && check_scheduler_switch.py && llvm-objdump
```
**Observation:**
```
sex-kernel built cleanly in 25.39s (0 errors). check_scheduler_switch.py PASS. Disassembly confirmed branchless sete/store of CLEAN_SENTINEL jumping straight over xsavec64 when XGETBV(1) & XCR0 == 0.
```

## Verifier Notes
Zero CVE-2018-3665 exposure (dirty->clean always scrubs via XRSTOR XSTATE_BV=0); 100% SMP migration safe; 10 LOC under 28,735 kernel budget.
