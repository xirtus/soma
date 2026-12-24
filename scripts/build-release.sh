#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build pure-Rust Soma release binaries (no Python / MLX feature required),
# stage them with docs and licenses, create dist/soma-<version>-<target>.tar.gz
# + SHA256SUMS, and optionally produce .deb (when dpkg-deb is present) or
# Arch packages (when --arch is passed and makepkg is available).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

VERSION="0.1.0"
TARGET=""
OUT_DIR="${REPO_ROOT}/dist"
SKIP_BUILD=0
BUILD_DEB="auto"
BUILD_ARCH=0

BINARIES=(
  soma-daemon
  soma-distill
  soma-solve
  soma-review
  soma-bench
  soma-gauntlet
  fnords
  fnords-quant
  soma-hub
)

DOCS=(
  README.md
  LICENSE.md
  LICENSE-APACHE-2.0.txt
  CONTRACT.md
)

usage() {
  cat <<EOF
build-release.sh — Build and package pure-Rust Soma release artifacts

USAGE:
  ./scripts/build-release.sh [OPTIONS]

OPTIONS:
  --version <ver>     Release version without leading 'v' (default: ${VERSION})
  --target <triple>   Rust target triple (default: host triple from rustc -vV)
  --out <dir>         Output directory for release artifacts (default: dist/)
  --skip-build        Reuse existing target/[<target>/]release binaries
  --no-deb            Skip automatic Debian package build even if dpkg-deb exists
  --deb               Require building a Debian .deb package (fails if dpkg-deb missing)
  --arch              Build an Arch Linux .pkg.tar.zst using makepkg if available
  -h, --help          Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version)
      VERSION="${2:?--version requires a value}"
      shift 2
      ;;
    --version=*)
      VERSION="${1#*=}"
      shift
      ;;
    --target)
      TARGET="${2:?--target requires a value}"
      shift 2
      ;;
    --target=*)
      TARGET="${1#*=}"
      shift
      ;;
    --out)
      OUT_DIR="${2:?--out requires a value}"
      shift 2
      ;;
    --out=*)
      OUT_DIR="${1#*=}"
      shift
      ;;
    --skip-build)
      SKIP_BUILD=1
      shift
      ;;
    --no-deb)
      BUILD_DEB="no"
      shift
      ;;
    --deb)
      BUILD_DEB="yes"
      shift
      ;;
    --arch)
      BUILD_ARCH=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

VERSION="${VERSION#v}"
HOST_TARGET="$(rustc -vV | awk '/^host:/ {print $2}')"
if [[ -z "${TARGET}" ]]; then
  TARGET="${HOST_TARGET}"
fi

# Make OUT_DIR absolute.
mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-${REPO_ROOT}/target}"
if [[ "${TARGET}" == "${HOST_TARGET}" ]]; then
  BIN_SRC_DIR="${CARGO_TARGET_DIR}/release"
  CARGO_TARGET_ARGS=()
else
  BIN_SRC_DIR="${CARGO_TARGET_DIR}/${TARGET}/release"
  CARGO_TARGET_ARGS=(--target "${TARGET}")
fi

if [[ "${SKIP_BUILD}" -eq 0 ]]; then
  echo "==> Building pure-Rust workspace (release, target=${TARGET})"
  (
    cd "${REPO_ROOT}"
    cargo build --release --workspace "${CARGO_TARGET_ARGS[@]}"
  )
else
  echo "==> Skipping cargo build; reusing binaries from ${BIN_SRC_DIR}"
fi

PKG_NAME="soma-${VERSION}-${TARGET}"
STAGE_ROOT="${OUT_DIR}/.stage-${PKG_NAME}"
STAGE_DIR="${STAGE_ROOT}/${PKG_NAME}"
rm -rf "${STAGE_ROOT}"
mkdir -p "${STAGE_DIR}/bin"

for bin in "${BINARIES[@]}"; do
  src="${BIN_SRC_DIR}/${bin}"
  if [[ ! -f "${src}" ]]; then
    echo "error: expected binary missing: ${src}" >&2
    exit 1
  fi
  install -m 0755 "${src}" "${STAGE_DIR}/bin/${bin}"
done

for doc in "${DOCS[@]}"; do
  src="${REPO_ROOT}/${doc}"
  if [[ ! -f "${src}" ]]; then
    echo "error: expected doc/license missing: ${src}" >&2
    exit 1
  fi
  install -m 0644 "${src}" "${STAGE_DIR}/${doc}"
done

if [[ -f "${REPO_ROOT}/packaging/debian/soma-daemon.service" ]]; then
  mkdir -p "${STAGE_DIR}/share/systemd/user"
  install -m 0644 "${REPO_ROOT}/packaging/debian/soma-daemon.service" \
    "${STAGE_DIR}/share/systemd/user/soma-daemon.service"
fi

TARBALL="${OUT_DIR}/${PKG_NAME}.tar.gz"
echo "==> Creating archive ${TARBALL}"
tar -C "${STAGE_ROOT}" -czf "${TARBALL}" "${PKG_NAME}"

# Build .deb when requested or when dpkg-deb is available on a Linux target.
if [[ "${BUILD_DEB}" == "yes" ]]; then
  if ! command -v dpkg-deb >/dev/null 2>&1; then
    echo "error: --deb requested, but dpkg-deb is not installed" >&2
    exit 1
  fi
  "${REPO_ROOT}/packaging/debian/build-deb.sh" \
    --version "${VERSION}" \
    --target "${TARGET}" \
    --src "${STAGE_DIR}" \
    --out "${OUT_DIR}"
elif [[ "${BUILD_DEB}" == "auto" ]] && [[ "${TARGET}" == *linux* ]] && command -v dpkg-deb >/dev/null 2>&1; then
  echo "==> dpkg-deb detected for Linux target; building .deb package"
  "${REPO_ROOT}/packaging/debian/build-deb.sh" \
    --version "${VERSION}" \
    --target "${TARGET}" \
    --src "${STAGE_DIR}" \
    --out "${OUT_DIR}"
fi

# Build Arch package when requested and makepkg is available.
if [[ "${BUILD_ARCH}" -eq 1 ]]; then
  if command -v makepkg >/dev/null 2>&1; then
    echo "==> makepkg detected; building Arch Linux package from soma-bin PKGBUILD"
    ARCH_STAGE="${OUT_DIR}/.arch-build-${PKG_NAME}"
    rm -rf "${ARCH_STAGE}"
    mkdir -p "${ARCH_STAGE}"
    cp "${REPO_ROOT}/packaging/arch/soma-bin/PKGBUILD" "${ARCH_STAGE}/PKGBUILD"
    cp "${TARBALL}" "${ARCH_STAGE}/${PKG_NAME}.tar.gz"
    (
      cd "${ARCH_STAGE}"
      makepkg -f --skipinteg
    )
    cp "${ARCH_STAGE}"/*.pkg.tar.* "${OUT_DIR}/"
    rm -rf "${ARCH_STAGE}"
  else
    echo "warning: --arch requested, but makepkg is not installed; skipping Arch package" >&2
  fi
fi

rm -rf "${STAGE_ROOT}"

# Write SHA256SUMS for all packaged artifacts in OUT_DIR.
sha256_cmd() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$@"
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$@"
  else
    echo "error: neither sha256sum nor shasum found" >&2
    exit 1
  fi
}

echo "==> Writing ${OUT_DIR}/SHA256SUMS"
(
  cd "${OUT_DIR}"
  files=()
  for f in soma-*.tar.gz soma_*.deb soma-*.pkg.tar.*; do
    if [[ -f "${f}" ]]; then
      files+=("${f}")
    fi
  done
  if [[ ${#files[@]} -eq 0 ]]; then
    echo "error: no release artifacts found in ${OUT_DIR}" >&2
    exit 1
  fi
  sha256_cmd "${files[@]}" > SHA256SUMS
)

echo "==> Release artifacts in ${OUT_DIR}:"
ls -lh "${OUT_DIR}/$(basename "${TARBALL}")" "${OUT_DIR}/SHA256SUMS"
