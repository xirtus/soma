# 2026-12-14T10-18-00Z_sex_kernel_wave2_tsc_deadline_parallel_zero

- **Timestamp:** `2026-12-14T10:18:00Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-os-microkernel`
- **Verifier:** `PASS` via `cargo build --offline --package sex-kernel --target x86_64-sex.json --release && all 9 host gates && self_wait_pin.py check && test_kernel_design_guardrails.py && wave2_test` (repaired=True)

## Task
Implement true Tickless TSC-Deadline one-shot timer on BSP + APs and parallel AP 2 MiB chunk zeroing for boot regions; verify sex-kernel ELF build, line budget, self_wait closure, scheduler model gate, and all kernel host gates.

## Context
Repo: SexOS (sex-kernel, x86_64-sex.json), worktree: moonshot-kernel-diet, Wave 1 commit e18589f0a (formatted LOC=28634, budget 28735).

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Periodic 1 kHz LAPIC timer on BSP + APs wakes all cores 16,000/sec; single-threaded try_backing zeroes 2.18 GiB while 15 APs wait idle in limine_ap_entry. Switch APIC timer to IA32_TSC_DEADLINE one-shot (with LAPIC one-shot fallback), advance TICKS atomically from elapsed TSC via sync_ticks_on_bsp, wake BSP via WAKE_VECTOR Dekker barrier if another core arms an earlier self_wait/worker deadline, disarm idle AP timers, and parallelize >=4 MiB boot zeroing in 2 MiB chunks across online APs.
**Action:**
```
Update apic.rs, interrupts.rs, hal/acpi.rs, scheduler.rs, program_workers.rs, syscalls/mod.rs, crates/sex-kernel-rules/src/self_wait.rs, boot_memory.rs, and smp.rs.
```
**Observation:**
```
Initial build hit E0425 (deadline scope in program_workers.rs) and formatted_lines=28861 (+126 over 28735 budget). Next, check_self_wait flagged missing next_self_wait_ticks in tests/model_scheduler_wait.rs SCHEDULER_PROTOCOL, and memory_region_authority_gate.sh caught core::ptr::write_bytes appearing before reserve_boot_region in boot_memory.rs.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Move deadline outside inner scope in program_workers.rs, trim microkernel duplication across apic.rs/boot_memory.rs/hal/pci.rs/devmgr.rs/console.rs to reach formatted_lines=28724 (<=28735 budget), add next_self_wait_ticks + Deadline::peek test to tests/model_scheduler_wait.rs, place drain_zero_job below try_backing in boot_memory.rs, and re-run all verification suites.
**Action:**
```
edit_file(...) && cargo build --offline --package sex-kernel --target x86_64-sex.json --release && run all 9 kernel host gates + self_wait_pin.py + test_kernel_design_guardrails.py + wave2_bench
```
**Observation:**
```
sex-kernel release ELF compiled cleanly (exit 0 in 4.99s), formatted_lines=28724 (budget 28735), scheduler_model_gate 11/11 + 10 mutants rejected, self_wait source_contract ok=True, all host gates PASS, wave2_test 4/4 OK, idle wakeups cut 16,000->5/sec (3200x), 256 MiB host zero speedup 1.90x-8.91x.
```

## Verifier Notes
Repaired scope error in program_workers.rs, closure lifetime E0521 in boot_memory.rs, formatted line budget via apic/pci/devmgr/boot_memory diet, SCHEDULER_PROTOCOL in tests/model_scheduler_wait.rs, and write_bytes ordering in boot_memory.rs.
