# 2026-12-14T03-37-00Z_xibalba_photoreal_blender_overhaul

- **Timestamp:** `2026-12-14T03:37:00Z`
- **Teacher:** `google/gemini-4-neon` (`cot_access=summary`, `effort=high`)
- **Domain:** `threejs-webgl2-photoreal`
- **Verifier:** `PASS` via `cd /Users/xmacbookm5/Projects/j3games/raingame/xibalba && npm test && npm run build && npm run smoke` (repaired=True)

## Task
Upgrade XIBALBA from primitive geometry to photorealistic AAA quality: generate photorealistic damaged temple interior, subterranean cenote cave, and rainforest concept art; build seamless 1024px PBR WebP maps and 8 sculpted Blender 5.2 LTS GLB hero models; add dense rainforest trees, caves, hinged trapdoors, wildlife, relics, and 18mm slightly fisheyed cinematic lens PostFX.

## Context
Repo: j3games/raingame, subdirectory: xibalba/ (Blender 5.2.0 LTS + Three.js 0.187 + Sharp + Playwright)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Generate 3 photorealistic 18mm interior/cavern/rainforest concept photos and 3 Megascans-style seamless PBR albedo photographs in parallel, while authoring Blender 5.2 LTS Python script for 8 sculpted GLB hero models.
**Action:**
```
6 parallel image-generator subagents + write tools/build_mayan_assets.py + run Blender --background
```
**Observation:**
```
Generated 04-interior-temple-trapdoor.jpg, 05-cenote-cave-vault.jpg, 06-rainforest-ruins-canopy.jpg, 9 seamless 1024px WebP PBR maps (albedo/normal/rough for floor, wall, cavern), and 8 sculpted GLB models.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Integrate GLTFLoader + PBR asset loader (assets.js), 18mm fisheye/CA/lens-drop PostFX (postfx.js), rainforest trees/boulders/caves/volumetric god-rays/hinged trapdoors/macaws/relics/rain (world.js), sculpted GLB enemies with telegraph lasers (enemies.js), and sculpted Relic Gauntlet (viewmodel.js).
**Action:**
```
write assets.js, postfx.js, world.js, enemies.js, viewmodel.js + edit main.js && npm test && npm run build && npm run smoke
```
**Observation:**
```
Smoke capture hit 60s timeout on SwiftShader because cloning multi-mesh tree GLBs created ~5,500 individual draw calls.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Replace individual tree/boulder/pillar clones with a multi-material InstancedMesh GLB batcher (createInstancedGLB using mergeGeometries) to collapse ~5,500 draw calls to ~8, then capture and visually inspect all 5 screenshots.
**Action:**
```
edit world.js (createInstancedGLB) && npm test && npm run build && npm run smoke + inspect 5 screenshots
```
**Observation:**
```
All checks passed with photorealistic wet PBR limestone & sculpted gauntlet, but visual inspection caught smooth green canopy blobs clipping into sanctuaries/title vista and segmented jaguar tail spheres.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Rebuild jungle_tree.glb without smooth spheres, add instanced alpha-cutout tropical leaf-frond canopy clusters, enforce strict spatial clearance away from all terraces/sanctuaries/title sightline, re-sculpt obsidian_jaguar.glb with a continuous lofted feline body & tail, and re-verify all 5 shots.
**Action:**
```
edit build_mayan_assets.py + re-run Blender + edit textures.js, world.js, smoke.mjs && npm test && npm run build && npm run smoke
```
**Observation:**
```
8/8 physics tests passed (173ms), Vite build passed (126ms, 206.3 kB gzipped JS), Playwright smoke passed in 41s with 0 errors and verified all 5 photorealistic screenshots (rainforest title vista with soaring macaw, seamless sculpted jaguar & 10-bar gauntlet, 90° Cenote Chamber with columns & god-rays, open trapdoor shaft looking down into lower hall, and 180° inverted wet puddle reflection vista).
```

## Verifier Notes
Verified 8/8 unit tests, 126ms production build, and 0-error WebGL2 Playwright verification across all 5 photorealistic gameplay captures.
