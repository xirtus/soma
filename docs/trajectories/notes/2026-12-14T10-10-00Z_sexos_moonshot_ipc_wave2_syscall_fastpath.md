# 2026-12-14T10-10-00Z_sexos_moonshot_ipc_wave2_syscall_fastpath

- **Timestamp:** `2026-12-14T10-10-00Z`
- **Teacher:** `google/gemini-4-neon` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-microkernel-asm`
- **Verifier:** `PASS` via `cargo build --target x86_64-sex.json --release && python3 scripts/check_scheduler_switch.py && python3 scripts/self_wait_pin.py check && python3 -m unittest scripts/tests/test_kernel_design_guardrails.py && bash scripts/ipc_v2_host_gate.sh && rustc --edition=2021 -O --test tests/syscall_fastpath_contract.rs` (repaired=True)

## Task
Implement a 3-tier PKU/SMAP-safe register fastpath and zero-copy in-place SyscallRegs frame in SexOS kernel/src/interrupts.rs (plus yield_and_switch offset update and gate last_gate_aux cache sync), build real x86_64-sex release sex-kernel, audit compiled disassembly, and pass all host, switch-boundary, self_wait pin, and kernel budget gates.

## Context
Repo: SexOS worktree .worktrees/moonshot-ipc (branch moonshot/ipc). Kernel budget: 28,735 formatted code lines (39 lines headroom). x17 null_sys=77ns (178 cyc), endpt105=80ns, notify106=220ns.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Audit syscall_entry (interrupts.rs:128-254), yield_and_switch (scheduler.rs:1515), CoreLocal (gs:[48] last_gate_aux), and USER_ACCESSIBLE mappings. Verify all kernel IPC/scheduler tables are supervisor-only (U/S=0), so PKRU hardware checks do not apply to them; catch that userland null_syscall/get_ticks expect all non-rax/rcx/r11 regs preserved and that gate.rs forgot to update CoreLocal::last_gate_aux on first bind.
**Action:**
```
read_file(kernel/src/interrupts.rs, core_local.rs, pku.rs, scripts/check_scheduler_switch.py, scripts/self_wait_pin.py)
```
**Observation:**
```
Original syscall_entry did 52 stack memory ops (including 9 mem-to-mem push copies to build SyscallRegs + 5 output copy-backs + push/pop rax around wrpkru) plus rdpkru + 2x wrpkru (~110 cyc) on every syscall, and TICKS used lazy_static!.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Implement 3-tier syscall_entry: Tier 1 zero-PKRU zero-stack leaf path (40/34/42 when gs:[48]==0) with register-preserving 47-bit rotate canonical RCX check; Tier 2 zero-PKRU fast-path (106 OP_SIGNAL/OP_POLL, 105 OP_STATS, gate-bound 34/40/42) using bit 32 of saved_pkru sentinel; Tier 3 universal in-place SyscallRegs (-30 mem ops). Update yield_and_switch and gate.rs last_gate_aux, and make TICKS a plain AtomicU64.
**Action:**
```
edit_file(kernel/src/interrupts.rs, scheduler.rs, gate.rs) && python3 -m unittest scripts/tests/test_kernel_design_guardrails.py
```
**Observation:**
```
FAIL test_kernel_code_budget: 28,743 > 28,735 (+8 lines over budget due to duplicated Tier 2/Tier 3 stack save/restore epilogue and 3 dead syscall_stub_* functions).
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Repair budget overrun cleanly without cramming: factor Tier 2 and Tier 3 to share the in-place SyscallRegs frame and canonical-RCX epilogue via bit 32 of saved_pkru, and remove the 3 unused syscall_stub_* debug functions. Build real x86_64-sex release sex-kernel and audit disassembly.
**Action:**
```
edit_file(kernel/src/interrupts.rs) && cargo build --target x86_64-sex.json --release && check_scheduler_switch.py && llvm-objdump
```
**Observation:**
```
sex-kernel built cleanly in 18.71s (2.66 MiB). check_scheduler_switch.py PASS. Disassembly confirmed Tier 1 = 13 instructions / 0 stack ops / 0 PKRU, Tier 2 = 0 PKRU / -30 mem ops, Tier 3 = -30 mem ops (352 B total). kernel_lines=28707 (28 lines under budget).
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Add host contract tests (tests/syscall_fastpath_contract.rs) verifying canonical RCX 47-bit rotate across 100k cases and SyscallRegs offsets, register reviewed self_wait pin for interrupts.rs, and re-run all verification gates.
**Action:**
```
write_file(tests/syscall_fastpath_contract.rs) && self_wait_pin.py add/check && run all gates
```
**Observation:**
```
All gates green: guardrails 9/9, self_wait_pin OK, ipc_v2_host_gate PASS (4/4 mutants), fastpath_contract 3/3, inbox 20/20, sqring 8/8.
```

## Verifier Notes
Repair pass unified Tier 2/Tier 3 epilogue via saved_pkru bit 32 sentinel and removed 3 dead debug stubs, bringing kernel formatted LOC from 28743 down to 28707 (28 lines under 28735 budget).
