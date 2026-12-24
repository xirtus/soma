# Installing & Packaging Soma

The pure-Rust Soma CLI/runtime suite (`soma-daemon`, `soma-distill`, `soma-solve`, `soma-review`,
`soma-bench`, `soma-gauntlet`, `fnords`, `fnords-quant`, `soma-hub`) has **zero Python runtime
dependency** and ships for Linux (`x86_64`, `aarch64`), macOS (`arm64`, `x86_64`), and Windows
(`x86_64-pc-windows-msvc`).

## Cloud Release Builds (GitHub Actions)

`.github/workflows/release.yml` runs on `v*` tag pushes (creating a draft GitHub Release) and can
also be triggered manually via `workflow_dispatch` with an optional `version` input. It builds:

- Linux/macOS CLI tarballs (`soma-<version>-<target>.tar.gz`)
- Windows CLI zip (`soma-<version>-x86_64-pc-windows-msvc.zip`, via `scripts/build-release.ps1`)
- Debian/Ubuntu `.deb` packages (`amd64`, `arm64`)
- Arch Linux `.pkg.tar.zst` package (`archlinux:latest` container)
- `vegavis-desktop` GUI archives for macOS, Linux, and Windows (when `apps/vegavis-desktop/Cargo.toml` is present)
- Native macOS menu-bar app `SomaBar-<version>-macos-arm64.tar.gz` (unsigned `SomaBar.app` bundle)
- Unified `SHA256SUMS` covering all built artifacts

## Windows (`.zip`)

Build the Windows CLI archive locally with PowerShell:

```powershell
./scripts/build-release.ps1 -Version 0.1.0 -Target x86_64-pc-windows-msvc -OutDir dist
```

## Native macOS Menu-Bar App (`SomaBar`)

See [`apps/soma-bar-macos/README.md`](../apps/soma-bar-macos/README.md) to build, test, and bundle
`SomaBar.app` using Swift Package Manager.

## Prebuilt tarball (Linux / macOS)

Verify and install the latest GitHub Release tarball into `~/.local/bin`:

```sh
sh scripts/install.sh --version 0.1.0
```

Custom prefix or local tarball:

```sh
sh scripts/install.sh --prefix /usr/local
sh scripts/install.sh --tarball dist/soma-0.1.0-aarch64-apple-darwin.tar.gz
```

## Build from source

Requires Rust `1.89+`:

```sh
sh scripts/install.sh --from-source
# or directly:
cargo build --release --workspace
./scripts/build-release.sh --version 0.1.0
```

Artifacts are written to `dist/` with a `SHA256SUMS` file.

## Arch Linux (`makepkg`)

Build from source:

```sh
cd packaging/arch/soma
makepkg -si
```

Install the prebuilt GitHub Release tarball (`soma-bin`):

```sh
cd packaging/arch/soma-bin
makepkg -si
```

Both `PKGBUILD`s install the binaries into `/usr/bin/`, licenses into `/usr/share/licenses/`, docs
into `/usr/share/doc/soma/`, and the optional user unit into
`/usr/lib/systemd/user/soma-daemon.service`.

## Debian / Ubuntu (`.deb`)

Build a `.deb` from a staged directory or `dist/` tarball (requires `dpkg-deb`):

```sh
./packaging/debian/build-deb.sh \
  --version 0.1.0 \
  --src dist/soma-0.1.0-x86_64-unknown-linux-gnu.tar.gz \
  --out dist
sudo dpkg -i dist/soma_0.1.0_amd64.deb
```

On Linux hosts where `dpkg-deb` is installed, `./scripts/build-release.sh` builds the `.deb`
automatically.

## Optional systemd user service

```sh
systemctl --user enable --now soma-daemon.service
```

Note: `soma-daemon` currently uses a placeholder `generate_fn` pending Zebra backend integration.

## Optional Python workshop extras

Python is only needed for offline model recovery / MLX training and the Python harness:

```sh
python3 -m venv .venv && source .venv/bin/activate
# Apple Silicon (Metal GPU)
pip install -e packages/soma-contract -e "packages/mlx-recover[mlx,hf,soma]" -e packages/soma-harness
# Linux CPU-only tests
pip install "mlx[cpu]" mlx-lm && pip install -e packages/soma-contract -e "packages/mlx-recover[soma,dev]" -e packages/soma-harness
```
