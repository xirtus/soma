# 2026-12-14T03-41-00Z_ak47_type56_viewmodel_glb

- **Timestamp:** `2026-12-14T03:41:00Z`
- **Teacher:** `google/gemini-frontier` (`cot_access=summary`, `effort=medium`)
- **Domain:** `blender-3d-viewmodel`
- **Verifier:** `PASS` via `Blender --background --factory-startup --python build_ak47_viewmodel.py && inspect_ak47.py binary + EEVEE visual check` (repaired=True)

## Task
Author Blender 5.2 LTS script build_ak47_viewmodel.py and export photorealistic 1968 Vietnam Type-56/AK-47 guerrilla rifle + operator forearm as ak47_viewmodel.glb with exact muzzle (0,0.026,-0.711), ADS iron-sight alignment (x=0, y=0.168), and NixieScreen node.

## Context
Repo: j3games/raingame/rompeolas, Blender 5.2.0 LTS, Three.js glTF Y-up viewmodel pipeline (hero_common.py, src/world.js, src/sim.js)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Inspect existing Blender helpers (hero_common.py, build_viewmodel.py) and Three.js material/ADS pose bindings (world.js, sim.js) to match exact coordinate conventions, material naming hooks, and focus=1.0 ADS alignment.
**Action:**
```
read_file(tools/blender/build_viewmodel.py, hero_common.py, src/world.js, src/sim.js)
```
**Observation:**
```
Confirmed g2b=(x,-z,y), _enhanceMaterials binds procedural PBR maps onto gun_steel/steel/walnut/brass/bakelite, NixieScreen binds live canvas texture on [0..1] UV, and ADS pitch +0.0205 lifts front sight at z=-0.62, y=0.168 to camera y=0.000.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Author modular procedural bmesh script build_ak47_viewmodel.py covering stamped receiver with magwell dimples/rivets/controls, laminated walnut furniture + cloth wrap, curved ribbed banana magazine, barrel/gas block/notched tangent rear sight/Type-56 circular hooded front sight/slant muzzle brake, taped-on 1968 brass-and-Bakelite field instrument (NixieScreen), and operator bà ba sleeve, wrist bandage, and articulated hand.
**Action:**
```
write_file(tools/blender/build_ak47_viewmodel.py) && Blender --background --factory-startup --python tools/blender/build_ak47_viewmodel.py
```
**Observation:**
```
Exported ak47_viewmodel.glb (934.7 KB, 23,876 tris); rendered 4 EEVEE inspection angles which caught clipping of recoil latch/stock tang through NixieScreen, cantilevered rear sight gap, clipped elliptical handguard cloth wrap, and protruding palm spheres.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Repair all visual issues identified in EEVEE inspection: end receiver/dust cover cleanly before NixieScreen, integrate stamped dust-cover ribs directly into the loft, seat rear sight block flush with elevated gas tube (y=0.092), conform cloth tape to rounded-rect handguard contour, use 32-seg slant brake for exact z_min=-0.7110, replace disconnected finger/palm spheres with unified Catmull-Rom spline fingers and integrated thenar palm loft.
**Action:**
```
edit_file(tools/blender/build_ak47_viewmodel.py) && Blender build + deep GLB binary inspection + 4-angle EEVEE re-render
```
**Observation:**
```
Exported ak47_viewmodel.glb: 950.1 KB (< 2 MB), 24,602 tris (in 18k-28k), 0 bad UVs, NixieScreen exact [0..1] UV at (-0.018, 0.088, 0.165), muzzle brake z_min=-0.7110 at y=0.026, front tritium dot at (0, 0.168, -0.6192), rear radium dots at (+/-0.0074, 0.1675, -0.0351); all 4 EEVEE views clean.
```

## Verifier Notes
Visual EEVEE self-inspection caught NixieScreen rear-tang clipping, rear sight block gap, cloth-wrap clipping, and palm spheres; all resolved and verified clean in binary inspection and re-renders.
