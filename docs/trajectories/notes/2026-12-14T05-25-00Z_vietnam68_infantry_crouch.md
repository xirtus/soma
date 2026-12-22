# 2026-12-14T05-25-00Z_vietnam68_infantry_crouch

- **Timestamp:** `2026-12-14T05:25:00Z`
- **Teacher:** `google/antigravity` (`cot_access=summary`, `effort=medium`)
- **Domain:** `web-game-simulation`
- **Verifier:** `PASS` via `node --check rompeolas/src/levelData.js && node --check rompeolas/src/sim.js && GameSim.runSelfTestSync() + crouch/infantry Node assertions` (repaired=False)

## Task
Upgrade ĐÀI GIẢI PHÓNG '68 levelData.js and sim.js with 1968 Vietnam operations metadata, TROOPER_WAYPOINTS, Tactical Crouch, pooled US Army Ground Infantry Squad AI/hitscan, title screen trooper showcase, and cave bunker victory camera while preserving 100% 14-phase Breakwater parity.

## Context
Repo: j3games/raingame, module: rompeolas/src/{levelData.js,sim.js}

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Read levelData.js and sim.js to confirm existing collider boxes, mode indices, PRNG usage, hitscan raycasting, and 14-phase selftest assertions.
**Action:**
```
read_file(rompeolas/src/levelData.js) && read_file(rompeolas/src/sim.js)
```
**Observation:**
```
Verified 4 modes (0..3), STATIC_COLLIDERS bounds, Mulberry32 aiRng/fxRng, and runSelfTestSync() phases 0..13.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Update MODE_META to 1968 Vietnam War operations (PHÁT SÓNG, TẮT ĐÈN, VALKYRIE, TỬ THỦ) and export 8 clear TROOPER_WAYPOINTS across the flooded temple clearing.
**Action:**
```
edit_file(rompeolas/src/levelData.js)
```
**Observation:**
```
Applied 2 edits (+30/-18 lines).
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Add tactical crouch (smooth lerp, 2.65 m/s speed cap, sprint lockout, -0.62m eye drop), 4 pooled US Army infantry troopers with dedicated trooperRng and !this.selftest parity guard, wave spawning (2/3/4 and 2 in Blackout/Leviathan), menu showcase troopers, run/aim/windup/3-round M16A1 burst AI, analytical cylinder hitscan (headshot y>1.42m=2dmg, body=1dmg) with persistent dead bodies, and cave bunker victory camera pose.
**Action:**
```
edit_file(rompeolas/src/sim.js)
```
**Observation:**
```
Applied 23 edits (+478/-26 lines).
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Verify syntax with node --check, waypoint clearance against all STATIC_COLLIDERS, full 14-phase Breakwater deterministic parity self-test, crouch physics, and US infantry spawn/AI/hitscan-kill/death transitions.
**Action:**
```
node --check levelData.js && node --check sim.js && node verification harness
```
**Observation:**
```
All assertions passed: 8/8 waypoints clear, 14-phase selftest passed (phase 13, 4903 ticks), crouch drop=0.614m speed=2.65m/s, trooper AI run->aim->windup->3 shots->flank run, hitscan body=1dmg/head=2dmg deathTime=0.50s, victory camera fov=54.
```

## Verifier Notes
Clean pass on first edit; all 14 Breakwater deterministic parity phases pass identically.
