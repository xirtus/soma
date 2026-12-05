#!/usr/bin/env bash
# Build the `mlx` feature on Linux (CPU only), e.g. in a cloud sandbox or CI.
# mlx-sys 0.7 links Apple frameworks unconditionally and mlx-c only defines its
# half-float types on aarch64. This copies mlx-sys out of the cargo registry,
# patches both, and points cargo at the copy via ~/.cargo/config.toml.
# Not needed (and not used) on macOS. Needs: libopenblas-dev liblapack-dev liblapacke-dev cmake.
set -euo pipefail
DEST=${1:-$HOME/.cache/fnords/mlx-sys-linux}
cargo fetch --manifest-path "$(dirname "$0")/../Cargo.toml" >/dev/null
SRC=$(ls -d "${CARGO_HOME:-$HOME/.cargo}"/registry/src/*/mlx-sys-0.7.0 | head -1)
rm -rf "$DEST" && mkdir -p "$(dirname "$DEST")" && cp -r "$SRC" "$DEST"
python3 - "$DEST" <<'PY'
import sys, pathlib
d = pathlib.Path(sys.argv[1])
b = d / "build.rs"; s = b.read_text()
old = '    println!("cargo:rustc-link-lib=c++");'
assert old in s, "mlx-sys build.rs changed; update this script"
s = s.replace(old, '''    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        for l in ["stdc++", "openblas", "lapack", "gomp"] { println!("cargo:rustc-link-lib={l}"); }
        return;
    }
''' + old, 1)
b.write_text(s)
l = d / "src/lib.rs"
l.write_text(l.read_text() + '''
// Linux test shim (not upstream): mlx-c defines half types only on aarch64.
#[cfg(not(target_arch = "aarch64"))]
mod half_shim {
    use super::mlx_array;
    use std::os::raw::c_int;
    #[repr(transparent)] #[derive(Debug, Default, Copy, Clone)] pub struct float16_t(pub u16);
    pub type bfloat16_t = u16;
    #[no_mangle] pub unsafe extern "C" fn mlx_array_item_float16(_r: *mut float16_t, _a: mlx_array) -> c_int { 1 }
    #[no_mangle] pub unsafe extern "C" fn mlx_array_item_bfloat16(_r: *mut bfloat16_t, _a: mlx_array) -> c_int { 1 }
    #[no_mangle] pub unsafe extern "C" fn mlx_array_data_float16(_a: mlx_array) -> *const float16_t { std::ptr::null() }
    #[no_mangle] pub unsafe extern "C" fn mlx_array_data_bfloat16(_a: mlx_array) -> *const bfloat16_t { std::ptr::null() }
}
#[cfg(not(target_arch = "aarch64"))]
pub use half_shim::*;
#[cfg(target_os = "linux")]
#[no_mangle]
pub extern "C" fn mach_approximate_time() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0)
}
''')
PY
CFG="${CARGO_HOME:-$HOME/.cargo}/config.toml"
grep -q "mlx-sys = { path" "$CFG" 2>/dev/null || printf '\n[patch.crates-io]\nmlx-sys = { path = "%s" }\n' "$DEST" >> "$CFG"
echo "patched mlx-sys at $DEST (registered in $CFG)"
