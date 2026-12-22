# 2026-12-14T14-19-00Z_foreplay_render_velocluster

- **Timestamp:** `2026-12-14T14:19:00Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=medium`)
- **Domain:** `rust-foreplay-render`
- **Verifier:** `PASS` via `rustc --edition 2024 --test -D warnings + clippy-driver -D warnings -D clippy::all` (repaired=False)

## Task
Implement VeloCluster (Foreplay's leaner, faster, live-mutable Nanite alternative) in crates/foreplay-render/src/velo_cluster.rs (MPL-2.0) without editing lib.rs.

## Context
Repo: sexlife/Foreplay, crate: foreplay-render

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Inspect meshlet.rs, vram_lean.rs, lib.rs, and pipeline.rs to build directly on QuantizedMeshletVertex (12 B), QUANTIZED_VERTEX_BYTES, bandwidth_savings_vs_standard_48b, GpuDrawIndexedIndirect, MAX_MESHLET_VERTICES, and Frustum.
**Action:**
```
read_file(meshlet.rs, vram_lean.rs, lib.rs, pipeline.rs)
```
**Observation:**
```
Confirmed QUANTIZED_VERTEX_BYTES=12, STANDARD_VERTEX_BYTES=48, bandwidth_savings_vs_standard_48b(v)=4.0, GpuDrawIndexedIndirect fields, and Frustum::planes[6] with Plane::distance_to.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Write crates/foreplay-render/src/velo_cluster.rs with pre-allocated reusable buckets and HashMap::with_capacity for zero steady-state allocations, perspective pixel-diameter LOD selection (FullMeshlet12B / CoarseMeshletMathMat / OctahedralImpostorQuad / Culled), incremental destructible generation tracking, <=2 indirect draws, and 2 unit tests.
**Action:**
```
write_file(crates/foreplay-render/src/velo_cluster.rs)
```
**Observation:**
```
Wrote MPL-2.0 velo_cluster.rs without modifying lib.rs.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Verify without editing lib.rs by compiling a temporary harness mounting velo_cluster.rs via #[path] against the exact libforeplay_render.rlib and libbevy_math.rlib from cargo build --message-format=json.
**Action:**
```
rustc --edition 2024 --test -D warnings && clippy-driver --edition 2024 --crate-type lib/--test -D warnings -D clippy::all
```
**Observation:**
```
test result: ok. 2 passed; 0 failed (0.00s); clippy exited 0 with zero warnings.
```

## Verifier Notes
Verified directly against foreplay-render without modifying lib.rs.
