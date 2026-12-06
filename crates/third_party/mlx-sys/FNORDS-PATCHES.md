# mlx-sys 0.7.0, patched for Fnords

Upstream: https://github.com/oxideai/mlx-rs (crate `mlx-sys` 0.7.0, MIT OR Apache-2.0).
Used through `[patch.crates-io]` in the workspace `Cargo.toml`.

Why: mlx-sys 0.7.0 builds MLX v0.32.2. On the Fnords DWQ step (Qwen3 tiny, CPU) MLX 0.32.2
takes 285 ms per step and 0.32.5 takes 134 ms, in Rust and in Python alike; the Rust port was
1.4x (DWQ) to 1.85x (LoRA) slower than Python on the Mac for this reason.

Changes
1. `src/mlx-c/CMakeLists.txt`: `GIT_TAG v0.32.2` -> `v0.32.5`.
2. mlx-c 0.7.0 sources adapted to MLX 0.32.5 signatures, C API unchanged (mlx-rs needs no change):
   - `mlx/c/fast.cpp`: pass `window_size = -1` to `scaled_dot_product_attention`.
   - `mlx/c/ops.cpp`: pass `global_scale = std::nullopt` to `gather_qmm`.
   - `mlx/c/private/io.h`: `#include <format>`.
3. `build.rs` links IOKit and CoreFoundation with Metal (MLX 0.32.5 calls IOKit in
   `metal::gpu_core_count`).
4. Linux (CPU-only) build: `build.rs` links stdc++/openblas/lapack/gomp instead of Apple
   frameworks; `src/lib.rs` adds half-float stubs on non-aarch64 (mlx-c only defines them on
   ARM) and a `mach_approximate_time` shim. All gated by `cfg`, no effect on macOS.

Drop this copy once mlx-rs ships an mlx-sys on MLX >= 0.32.5.
