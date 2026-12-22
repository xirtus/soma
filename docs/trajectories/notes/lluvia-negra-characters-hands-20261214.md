# lluvia-negra-characters-hands-20261214

- **Timestamp:** `2026-12-14T02:57:52Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=medium`)
- **Domain:** `blender-3d-character-rigging`
- **Verifier:** `PASS` via `python3 /Users/xmacbookm5/Projects/j3games/raingame/lluvia-negra/tools/blender/verify_models.py` (repaired=True)

## Task
Build 4 anatomically sculpted 19-bone-rigged 1960s South American militia/infected character GLBs (enemy_0..3.glb) and sculpted first-person gloved hands with brass wrist-compass (hands_fp.glb) for LLUVIA NEGRA in headless Blender 5.2 LTS.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Verified Blender 5.2 Z-up to glTF Y-up coordinate mapping ((bx,by,bz)=(gx,-gz,gy)) and confirmed that pointing every edit bone straight along +Z with roll=0 exports exact identity rest rotations and exact Black Rain anatomy.js world rest translations.
**Action:**
```
Blender 5.2 --python-expr bone export test + glTF exporter RNA property check
```
**Observation:**
```
Confirmed neck/spine/pelvis/thigh-1 exported with zero rotation field and exact Y-up translations; confirmed export_vertex_color=MATERIAL links ShaderNodeVertexColor Color attribute.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Authored build_characters.py with multi-ring sculpted lofts (zero primitives), 4 distinct 1960s South American outfits, semantic smooth skin weighting across all 19 bones, and EEVEE studio previews. Fixed tuple-radius handling in add_tube_along_curve after initial IndexError.
**Action:**
```
Created lluvia-negra/tools/blender/build_characters.py and rendered 4 previews
```
**Observation:**
```
Visual inspection of initial previews revealed boxy shoulder tops, tall necks, clipping chest straps/open jacket, and protruding horseshoe jaw.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Introduced analytic torso surface helper (torso_surface_point / torso_front_z) so all straps, pockets, lapels, suspenders, and open jackets sit with guaranteed outward clearance; rebuilt continuous shoulder-to-elbow lofts, anatomical nasal bridge + recessed furrowed brows + flush-fitting mandible, and refined poncho drapery.
**Action:**
```
Updated build_characters.py and re-rendered all 4 previews
```
**Observation:**
```
Zero clipping across all 4 variants; distinct militia, poncho/beret, garrison/neckerchief, and open-jacket/fedora silhouettes.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Inspected fal62_frame.glb binary accessors to extract exact pistol grip, trigger blade, and ventilated handguard Y-up bounds; authored build_hands_fp.py with Glove_Right and Glove_Left fingerless leather gloves, exposed articulated fingertips/nails, rolled olive cuffs, and a diegetic brass wrist-compass/watch with glowing tritium dial. Tightened NATO canvas strap and merged left wrist cuff loft after preview inspection.
**Action:**
```
Created and polished lluvia-negra/tools/blender/build_hands_fp.py and verified against fal62_frame.glb in POV and close-up renders
```
**Observation:**
```
Glove_Right wraps FAL-62 pistol grip/trigger and Glove_Left cradles handguard with snug brass wrist-compass seated cleanly on wrist.
```

### Turn 5
**Reasoning Summary (CoT-Proxy):** Ran round-trip GLB import + pose deformation test on enemy_0.glb; caught minor thigh poke-through on tunic skirt hem during leg stride and added smooth thigh-blend weighting below Y=0.895, then ran full binary glTF 2.0 verifier across all 5 GLBs.
**Action:**
```
Added skirt-thigh blend in build_characters.py, re-exported enemy_0..3.glb, and ran verify_models.py
```
**Observation:**
```
ALL 5 GLB ASSETS PASSED: 19/19 exact bones (maxBoneErr=0.00000m, identityRot=OK), maxWeightErr=0.00000, grounded min_y=0.0, heights 1.754m-1.773m, Glove_Right & Glove_Left verified.
```

## Verifier Notes
Verified file sizes (253-558 KB), triangle counts (10k-15.9k tris), 19/19 exact bone names/hierarchy/world positions/identity rest rotations, normalized 4-influence weights, Y=0 grounding, +Z facing, and Glove_Right/Glove_Left node names.
