# 2026-12-14T11-01-00Z_sexos_moonshot_ipc_wave4_sysretq_switch

- **Timestamp:** `2026-12-14T11-01-00Z`
- **Teacher:** `google/gemini-4-neon` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-microkernel-asm`
- **Verifier:** `PASS` via `cargo build --target x86_64-sex.json --release && python3 scripts/check_scheduler_switch.py && python3 scripts/self_wait_pin.py check && python3 -m unittest scripts/tests/test_kernel_design_guardrails.py && bash scripts/ipc_v2_host_gate.sh && rustc --edition=2021 -O --test tests/syscall_fastpath_contract.rs` (repaired=False)

## Task
Implement sysretq voluntary context switch in SexOS Scheduler::switch_to / yield_and_switch (replacing ~180-220-cycle iretq with ~25-cycle sysretq while enforcing canonical RIP, CS=0x2B/SS=0x23, clean RFLAGS, PKRU+swapgs order, and all check_scheduler_switch.py / kernel budget invariants).

## Context
Repo: SexOS worktree .worktrees/moonshot-ipc (branch moonshot/ipc). Kernel budget headroom: 10 LOC (28,725 / 28,735). scripts/check_scheduler_switch.py requires exact 15 GPR pops, single swapgs, single iretq preceded by add rsp, 8, and pkru < swapgs < iret.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Audit GDT/STAR selectors (user_cs=0x2B, user_ss=0x23 match SYSRET), check_scheduler_switch.py assertions, and all readers of saved frame dummy slot [ksp+120]. Design zero-extra-pop sysretq dispatch using bit 63 of [ksp+120] (32-bit saved PKRU in switching_stub! never sets bit 63), tagged in yield_and_switch only when canonical user RIP (< 2^47) and exact clean ring-3 RFLAGS ((rflags & !0x20_0ED7)==0 && (rflags & 0x202)==0x202) hold, and loading user RSP via mov rsp, [rsp+32] right before sysretq.
**Action:**
```
read_file(kernel/src/gdt.rs, kernel/src/interrupts.rs) && edit_file(kernel/src/scheduler.rs, tests/syscall_fastpath_contract.rs)
```
**Observation:**
```
Added +6 formatted kernel LOC -> 28,733 <= 28,735 (headroom 2). Guardrails 9/9 OK, self_wait_pin OK, fastpath_contract 4/4 OK.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Build real x86_64-sex release sex-kernel, run check_scheduler_switch.py, inspect Scheduler::switch_to disassembly via llvm-objdump, and re-run all IPC/FPU host gates.
**Action:**
```
cargo build --target x86_64-sex.json --release && check_scheduler_switch.py && llvm-objdump && run all host gates
```
**Observation:**
```
sex-kernel built in 15.28s (0 errors). check_scheduler_switch.py PASS. Disassembly confirmed exact bt [rsp], 0x3f; jb -> mov rsp, [rsp+0x20]; sysretq with add rsp, 8; iretq intact. All unit/mutation/guardrail gates PASS.
```

## Verifier Notes
Clean pass on first edit; satisfies every check_scheduler_switch.py rule without modifying the gate script.
