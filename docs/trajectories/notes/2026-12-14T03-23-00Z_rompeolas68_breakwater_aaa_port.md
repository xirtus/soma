# 2026-12-14T03-23-00Z_rompeolas68_breakwater_aaa_port

- **Timestamp:** `2026-12-14T03:23:00Z`
- **Teacher:** `google/gemini-4-neon` (`cot_access=summary`, `effort=high`)
- **Domain:** `webgl2-3d-game-port`
- **Verifier:** `PASS` via `cd /Users/xmacbookm5/Projects/j3games/raingame/rompeolas && npm run build && node scripts/verify.mjs all` (repaired=True)

## Task
Port RezAIT00/breakwater into a photorealistic AAA 1960s rainy-season revolutionary South America Three.js WebGL2 game inside rompeolas/ with 100% mechanical parity, hybrid Sculta + Blender 5.2 zero-primitive assets, diegetic 1960s instrumentation, comprehensive plan report, and multi-agent execution.

## Context
Repo: /Users/xmacbookm5/Projects/j3games/raingame, subdirectory: rompeolas/, Blender 5.2.0 LTS, sculta 0.4.6, Three.js 0.187.0, Vite 8.4.2, Playwright 1.66.0 on macOS Apple Silicon.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Clone RezAIT00/breakwater and wrong-nebula/sculta and fan out 3 parallel research agents to extract every exact constant, collider, wave table, shader, audio trigger, and 14-phase automated test from Breakwater.
**Action:**
```
git clone breakwater & sculta; invoke 3 parallel research subagents (Gameplay Mechanics, Level & 3D Assets, UI/Shaders/Audio).
```
**Observation:**
```
Extracted full 1:1 spec: 60 Hz physics, 31 static AABB colliders, 4 operations (Uplink, Blackout, Leviathan, Survival), 3-ellipsoid enemy hitboxes, carrier escort shield stages, and 14-phase --test verification sequence.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Write comprehensive art direction, camera/lighting, diegetic UI, and hybrid Sculta vs Blender 5.2 report (rompeolas/REPORT.md), then fan out 6 parallel specialist agents for PBR textures, Sculta CAD GLBs, Blender hero weapon/aircraft GLBs, Blender architecture/landscape GLBs, 60 Hz simulation engine, and diegetic HUD/Web Audio.
**Action:**
```
write_file(rompeolas/REPORT.md) + invoke 6 parallel build subagents + author src/shaders.js and src/vfx.js.
```
**Observation:**
```
Produced 24 seamless 1024px PBR textures, 4 watertight Sculta GLBs (WT=ok NM=0), 13 UV-mapped Blender 5.2 GLBs (~170k tris total, zero primitives), Node-verified 14-phase sim.js (4903 ticks pass), and verified hud.js + audio.js.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Wire Three.js WebGL2 world assembly (world.js), live diegetic canvas instrumentation (diegetic.js: Nixie tubes, sight reticle, console CRT oscilloscope), HDR post-process lens compositor, and Playwright Metal WebGL2 verification script (verify.mjs).
**Action:**
```
write_file(src/diegetic.js, src/world.js, src/main.js, scripts/verify.mjs) && npm run build && node scripts/verify.mjs all
```
**Observation:**
```
First SwiftShader run timed out at 90s; switched to --use-angle=metal GPU + 160 ticks/frame in test mode -> all 14 WebGL2 parity phases PASSED (4903 ticks) and 8 1600x900 shots captured.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Visually inspect all 8 1600x900 renders via read_file. Diagnose and fix: (1) loading overlay lingering during instant capture, (2) Blackout chronometer showing in non-Blackout modes, (3) deck rain-ripple normalize(0) NaN, (4) severe HDR white blowouts on UV-less Sculta meshes caused by TBN NaN when binding normalMaps without geometry.attributes.uv plus un-tonemapped HalfFloatType post pass, and (5) Storm/Dawn exposure and dark Bakelite/gunmetal/matte canvas weapon materials.
**Action:**
```
edit_file(src/shaders.js, src/world.js, src/hud.js, src/diegetic.js, src/sim.js, src/main.js) && npm run build && node scripts/verify.mjs all
```
**Observation:**
```
Vite build 282ms; 14-phase WebGL2 parity test PASSED (4903 ticks, 0 errors, 0 warnings); re-inspected all updated 1600x900 frames confirming crisp Sculta hardware, live Nixie tubes, live console CRT oscilloscope, and balanced ACES filmic wet reflections.
```

## Verifier Notes
Vite production build succeeded (282ms); full 14-phase Breakwater parity suite passed in hardware-accelerated WebGL2 Chromium (4903 ticks, phase 13, zero console errors/warnings); all 8 1600x900 visual renders verified directly.
