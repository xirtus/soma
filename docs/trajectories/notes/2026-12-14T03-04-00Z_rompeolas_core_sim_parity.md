# 2026-12-14T03-04-00Z_rompeolas_core_sim_parity

- **Timestamp:** `2026-12-14T03:04:00Z`
- **Teacher:** `google/antigravity` (`cot_access=summary`, `effort=medium`)
- **Domain:** `threejs-game-simulation`
- **Verifier:** `PASS` via `node --check rompeolas/src/levelData.js && node --check rompeolas/src/sim.js && node GameSim.runSelfTestSync(9000)` (repaired=False)

## Task
Implement rompeolas/src/levelData.js and rompeolas/src/sim.js with 100% mechanical and spatial parity to Breakwater (all 4 operations, static colliders, 60 Hz player physics, 3-ellipsoid hitscan, enemy AI, localStorage records, and 14-phase self-test).

## Context
Repo: /Users/xmacbookm5/Projects/j3games/raingame/rompeolas (ES modules, Node.js & browser compatible).

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Inspect workspace and fetch original Breakwater GDScript sources (site.gd, operations.gd, actors.gd, main.gd, effects.gd, reel.gd, workshop.gd) to avoid guessing any spatial coordinates, collider dimensions, or combat formulas.
**Action:**
```
read_file(rompeolas/REPORT.md) && curl Breakwater game/*.gd -> scratch/bw/
```
**Observation:**
```
Retrieved all 7 GDScript files; identified critical parameter order in site.gd rack(p, w, d, h, m, serial) where entry[3] is Z-depth and entry[4] is Y-height, plus exact _physics_process tick order (run_checks before update_action).
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Author levelData.js exporting exact Breakwater spatial coordinates, Spanish/English 1968 MODE_META, all buildings/racks/crates/portal/pipe runs/lamps/bollards/silos/cranes/outposts/dishes, and all 31 STATIC_COLLIDERS including blackoutOnly pylons.
**Action:**
```
write_file(rompeolas/src/levelData.js)
```
**Observation:**
```
Wrote levelData.js with 31 frozen AABB colliders matching every solid() call in site.gd and operations.gd.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Author GameSim in sim.js with Mulberry32 PRNG (aiRng=942710, fxRng=5490), right-handed YXZ camera/bot basis math, iterative capsule-vs-AABB sliding collision, ray-vs-AABB staticTrace, analytical 3-ellipsoid hitDistance, exact AI/weapon/shield/link loops, safe localStorage persistence, decoupled event emission, and all 14 phases of Breakwater run_checks().
**Action:**
```
write_file(rompeolas/src/sim.js)
```
**Observation:**
```
Wrote pure ES module sim.js with zero DOM/Three.js dependencies.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Verify syntax with node --check, execute all 14 parity self-test phases in Node.js, and verify determinism, overheat/recharge, wallScale pullback, blackoutOnly colliders, pose helpers, and localStorage persistence.
**Action:**
```
node --check levelData.js && node --check sim.js && node parity smoke & edge-case tests
```
**Observation:**
```
All 14 parity phases passed on first run in 4903 ticks (TEST COMPLETE); determinism and all extra edge-case assertions passed.
```

## Verifier Notes
All 14 Breakwater parity phases passed deterministically in 4903 ticks; extra checks for overheat, blackoutOnly colliders, wallScale, and localStorage also passed.
