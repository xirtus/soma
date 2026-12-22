# foreplay-j3games-flagships-stage-a-audit-20261214

- **Timestamp:** `2026-12-14T11:05:00Z`
- **Teacher:** `google/gemini-frontier` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `architecture-audit`
- **Verifier:** `PASS` via `ls -lh /Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/j3games-flagships/01_feature_audit.md` (repaired=False)

## Task
Stage A Porting & Parity Audit of 4 3JGames Three.js flagships (suprasurfer, xtricky+3jsurftricky+surfmechanics, tartarus, jem+tekkaman movie/tekkajem game) and Three.js Water Pro v3.5.1.zip for Foreplay 2-step migration pipeline.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Surveyed all 6 target directories and listed Three.js Water Pro v3.5.1.zip in-memory via unzip -l and Python zipfile to collect exact file counts, LOC, Three.js versions, inline shader/TSL counts, and asset footprints without modifying or extracting anything.
**Action:**
```
Python read-only os.walk + zipfile audit across suprasurfer, xtricky, 3jsurftricky, surfmechanics, tartarus, jem+tekkaman movie, and Water Pro zip.
```
**Observation:**
```
Captured exact stacks (Three.js 0.180-0.186.1 WebGPU/TSL + rapier3d-compat 0.20.0), LOC (6k-99k per flagship), shader counts (4-208), and multi-GB GLB/BVH footprints. Identified Water Pro v3.5.1 as proprietary (DRG Software Solutions LLC) requiring clean-room WGSL re-implementation.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Inspected core modules across flagships (PerfectWave.js, WaterImpactField.js, freestyle/controller.js, poseidon-water.js Jerlov optics, cave-sdf.js, combat/ff/combat-core.js, tartarus/render/water.js, tekkajem/rpg/core.js, Water Pro fft.ts & WakeIWaveCompute.ts) and Foreplay crates (foreplay-threejs, foreplay-script, foreplay-render, foreplay-export) to ground the 2-step migration and cross-pollination maps.
**Action:**
```
Targeted file reads across flagships and Foreplay crates.
```
**Observation:**
```
Found THREEJS_TARGET_VERSION in foreplay-threejs is ^0.174.0 while flagships target 0.180-0.186.1 three/webgpu + three/tsl; verified QuickJsComponentRunner and wasm_webgpu FPCKWASM packaging; mapped shared DNA across water, tricks, and RPG cores.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Synthesized all findings, licensing boundaries, 2-step migration table, Mermaid cross-pollination diagram, and prioritized Stage B checklist into 01_feature_audit.md.
**Action:**
```
write_file /Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/j3games-flagships/01_feature_audit.md
```
**Observation:**
```
Wrote 33 KB Stage A Porting & Parity Audit Report.
```
