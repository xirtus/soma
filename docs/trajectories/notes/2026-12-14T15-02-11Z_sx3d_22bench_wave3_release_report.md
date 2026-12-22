# 2026-12-14T15-02-11Z_sx3d_22bench_wave3_release_report

- **Timestamp:** `2026-12-14T15:02:11Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-3d-benchmarks-architecture`
- **Verifier:** `PASS` via `CARGO_TARGET_DIR=/tmp/sexos-w3-bench cargo test --manifest-path /Users/xmacbookm5/Projects/x9/Cargo.toml -p sxp-bench && CARGO_TARGET_DIR=/tmp/sexos-w3-bench cargo run --release --manifest-path /Users/xmacbookm5/Projects/x9/Cargo.toml -p sxp-bench -- --sx3d --check` (repaired=False)

## Task
Keep bench1..bench16 intact and append bench17..bench22 to x9/crates/sxp-bench/src/sx3d_bench.rs with live std::hint::black_box measurements, update x9/docs/SX3D_ARCHITECTURE_AND_BENCHMARKS.md with Wave 3 subsystems and the verbatim 22-benchmark release table, and verify with cargo test and release --sx3d --check.

## Context
Repo: /Users/xmacbookm5/Projects/x9 (crates: sxp-bench, sxp-3d, sxp-3d-guest, kintsugi-metal-rt, kintsugi, kintsugi-3d, sxp-cli). Host: Apple M5 (10 logical cores), Metal/IntegratedGpu.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Read all Wave 3 implementations and sx3d_bench.rs first to align types, coordinate/log-scale conventions, and formatting before editing.
**Action:**
```
read_file(ai_perception.rs, world_director_crowd.rs, aaa_gameplay.rs, skeleton.rs, splat.rs, cinema_quality.rs, skinning_splat.rs, sx3d_bench.rs, harvest.rs)
```
**Observation:**
```
Identified log2-to-ln scale conversion (std::f32::consts::LN_2) needed when uploading SxgsHeader from cook_sxgs_morton_sorted to GpuGaussianSplatRenderer, fmt_num rounding requiring var_1e-6 unit in bench21, and dynamic HashMap+string BT baseline for bench22 without touching Cargo.toml.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Append bench17..bench22 (10 metrics -> 40 release metrics), CPU/reference baselines, and verify_all_wins/test assertions to sx3d_bench.rs, then clean unused imports.
**Action:**
```
edit_file(/Users/xmacbookm5/Projects/x9/crates/sxp-bench/src/sx3d_bench.rs)
```
**Observation:**
```
Clean sxp-bench compilation with zero crate warnings across all 22 benchmark blocks.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Run cargo test -p sxp-bench and release --sx3d --check in an ephemeral CARGO_TARGET_DIR to measure Apple M5 silicon performance and enforce 100% win checks, then remove the build cache.
**Action:**
```
CARGO_TARGET_DIR=/tmp/sexos-w3-bench cargo test --manifest-path /Users/xmacbookm5/Projects/x9/Cargo.toml -p sxp-bench && CARGO_TARGET_DIR=/tmp/sexos-w3-bench cargo run --release --manifest-path /Users/xmacbookm5/Projects/x9/Cargo.toml -p sxp-bench -- --sx3d --check && rm -rf /tmp/sexos-w3-bench
```
**Observation:**
```
cargo test: ok. 2 passed; 0 failed (36.31s). Release --sx3d --check exited 0 with all 40 metrics across bench1..bench22 reporting Wins=YES (bench17 46.69x/46.77x, bench18 62.33x/197.63x, bench19 32.15x/1024.00x, bench20 15.50x/60.13x, bench21 213.81x, bench22 5.18x). Ephemeral build dir removed.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Document all Wave 3 subsystems and embed the exact verbatim release-mode benchmark table and per-benchmark breakdowns in SX3D_ARCHITECTURE_AND_BENCHMARKS.md, verifying file ownership via git status.
**Action:**
```
edit_file(/Users/xmacbookm5/Projects/x9/docs/SX3D_ARCHITECTURE_AND_BENCHMARKS.md) && git -C /Users/xmacbookm5/Projects/x9 status --short
```
**Observation:**
```
Only crates/sxp-bench/src/sx3d_bench.rs and docs/SX3D_ARCHITECTURE_AND_BENCHMARKS.md touched in x9; doc table matches release stdout verbatim.
```

## Verifier Notes
2/2 unit tests passed (36.31s); release --sx3d --check exited 0 with all 40 metrics (bench1..bench22) winning on Apple M5 Metal silicon; /tmp/sexos-w3-bench deleted.
