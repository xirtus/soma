# 2026-12-18T19-40-00Z_sexos_mw5_n3_gap_audit

- **Timestamp:** `2026-12-18T19:40:00Z`
- **Teacher:** `google/gemini-3-flash-preview` (`cot_access=summary`, `effort=medium`)
- **Domain:** `rust-os-display-mst`
- **Verifier:** `PASS` via `cargo test -p sex-gpu-intel -p sex-gpu-amd -p sex-kms && cargo test -p sex-thunderbolt --features alloc && 9 display_*_host_gate.sh && rustc --test (monitors/pacing/frame_pace/display_monitors/lid_policy) && python gates && cargo check --target x86_64-sex.json` (repaired=True)

## Task
Fix Gap-Auditor AP 4 findings in SexOS MW5 Lane N3 (Displays) worktree .worktrees/mw5-n3 (lid auth, HiDPI cursor physical bounds, SetScale CLI & dead_code cleanup, DP-MST send_act / Peer GUID / SOT-EOT / link caps) and verify all gates.

## Context
Repo: Xaebia/sexos (.worktrees/mw5-n3, branch gemini/mw5-n3-displays), crates: sex-pdx, sex-gpu-intel, sex-gpu-amd, sexdisplay, silk-shell, spindle

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Replace hardcoded (540_000, 4) link caps in intel.rs/amd.rs with DPCD 0x000..0x003 reads and document the single SecondaryPipe/External hardware scanout limit while keeping 4-stream VCPI topology.
**Action:**
```
edit_file(servers/sexdisplay/src/intel.rs, servers/sexdisplay/src/amd.rs) && edit_file(crates/sex-gpu-intel/tests/mst.rs, crates/sex-gpu-amd/tests/mst.rs)
```
**Observation:**
```
sex-gpu-intel 4/4 MST tests passed; sex-gpu-amd failed with Timeout(513) in AmdMstSim.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Trace showed handle_down_req ran twice and drained down_rep_queue because AmdMstSim::write left AUX_SW_GO set across m.modify calls; make AUX_SW_GO self-clearing on AUX_SW_CONTROL write.
**Action:**
```
edit_file(crates/sex-gpu-amd/tests/mst.rs: self.regs.insert(off, v & !AUX_SW_GO)) && cargo test -p sex-gpu-intel -p sex-gpu-amd -p sex-kms && cargo test -p sex-thunderbolt --features alloc
```
**Observation:**
```
All sex-gpu-amd, sex-gpu-intel, sex-kms, and sex-thunderbolt tests passed cleanly (exit 0).
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Gate test-only helpers in monitors.rs and pacing.rs with #[cfg(test)] to eliminate N3 dead_code warnings under x86_64-sex.json, while keeping ScalePct::to_physical and clamp_i64_to_i32 active for active_physical_rects.
**Action:**
```
edit_file(servers/sexdisplay/src/monitors.rs, servers/sexdisplay/src/pacing.rs) && cargo check --target x86_64-sex.json && run 9 display_*_host_gate.sh + 5 standalone rustc --test + python kernel/ABI gates
```
**Observation:**
```
Zero warnings in N3 files, 9/9 display host gates passed, 27/27 standalone tests passed, 24/24 python guardrail/ABI tests passed, committed 4df810e6c and pushed to gemini/mw5-n3-displays.
```

## Verifier Notes
Repaired AmdMstSim AUX_SW_GO self-clearing and ScalePct::to_physical cfg(test) gating; all checks green after final edits.
