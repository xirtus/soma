#!/usr/bin/env bash
# Build the three official Rust crate dependencies (rand 0.4, regex 1, md5 0.7.0)
# into rust_deps/target/release/deps.  Versions are pinned by Cargo.lock.
set -euo pipefail
cd "$(dirname "$0")/rust_deps"
cargo build --release --locked
