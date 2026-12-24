#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build a Debian/Ubuntu .deb package from a staged Soma release directory or tarball.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

VERSION="0.1.0"
DEB_ARCH=""
TARGET=""
SRC=""
OUT_DIR="${REPO_ROOT}/dist"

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

usage() {
  cat <<EOF
build-deb.sh — Build soma_<version>_<amd64|arm64>.deb using dpkg-deb

USAGE:
  ./packaging/debian/build-deb.sh --src <staged-dir-or-tarball> [OPTIONS]

OPTIONS:
  --version <ver>     Package version without leading 'v' (default: ${VERSION})
  --arch <amd64|arm64> Debian architecture (auto-detected from --target or uname -m)
  --target <triple>   Rust target triple used to infer --arch if omitted
  --src <path>        Staged release directory (containing bin/) or dist .tar.gz
  --out <dir>         Output directory for .deb (default: dist/)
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
    --arch)
      DEB_ARCH="${2:?--arch requires a value}"
      shift 2
      ;;
    --arch=*)
      DEB_ARCH="${1#*=}"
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
    --src)
      SRC="${2:?--src requires a value}"
      shift 2
      ;;
    --src=*)
      SRC="${1#*=}"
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

if [[ -z "${SRC}" ]]; then
  echo "error: --src <staged-dir-or-tarball> is required" >&2
  exit 2
fi

if ! command -v dpkg-deb >/dev/null 2>&1; then
  echo "error: dpkg-deb is required to build .deb packages" >&2
  exit 1
fi

if [[ -z "${DEB_ARCH}" ]]; then
  if [[ -n "${TARGET}" ]]; then
    case "${TARGET}" in
      x86_64*) DEB_ARCH="amd64" ;;
      aarch64*|arm64*) DEB_ARCH="arm64" ;;
      *) echo "error: cannot infer Debian arch from target: ${TARGET}" >&2; exit 1 ;;
    esac
  else
    case "$(uname -m)" in
      x86_64|amd64) DEB_ARCH="amd64" ;;
      aarch64|arm64) DEB_ARCH="arm64" ;;
      *) echo "error: unsupported arch: $(uname -m)" >&2; exit 1 ;;
    esac
  fi
fi

mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

TMP_DIR="$(mktemp -d)"
cleanup() {
  rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

if [[ -f "${SRC}" ]]; then
  tar -xzf "${SRC}" -C "${TMP_DIR}"
  SRC_DIR="$(find "${TMP_DIR}" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
elif [[ -d "${SRC}" ]]; then
  SRC_DIR="${SRC}"
else
  echo "error: --src path does not exist: ${SRC}" >&2
  exit 1
fi

PKG_ROOT="${TMP_DIR}/soma_${VERSION}_${DEB_ARCH}"
mkdir -p \
  "${PKG_ROOT}/DEBIAN" \
  "${PKG_ROOT}/usr/bin" \
  "${PKG_ROOT}/usr/share/doc/soma" \
  "${PKG_ROOT}/usr/lib/systemd/user"

for bin in "${BINARIES[@]}"; do
  src_bin="${SRC_DIR}/bin/${bin}"
  if [[ ! -f "${src_bin}" ]]; then
    echo "error: missing binary in ${SRC_DIR}/bin: ${bin}" >&2
    exit 1
  fi
  install -m 0755 "${src_bin}" "${PKG_ROOT}/usr/bin/${bin}"
done

for doc in README.md CONTRACT.md LICENSE.md; do
  if [[ -f "${SRC_DIR}/${doc}" ]]; then
    install -m 0644 "${SRC_DIR}/${doc}" "${PKG_ROOT}/usr/share/doc/soma/${doc}"
  elif [[ -f "${REPO_ROOT}/${doc}" ]]; then
    install -m 0644 "${REPO_ROOT}/${doc}" "${PKG_ROOT}/usr/share/doc/soma/${doc}"
  fi
done

if [[ -f "${SRC_DIR}/LICENSE-APACHE-2.0.txt" ]]; then
  install -m 0644 "${SRC_DIR}/LICENSE-APACHE-2.0.txt" "${PKG_ROOT}/usr/share/doc/soma/copyright"
elif [[ -f "${REPO_ROOT}/LICENSE-APACHE-2.0.txt" ]]; then
  install -m 0644 "${REPO_ROOT}/LICENSE-APACHE-2.0.txt" "${PKG_ROOT}/usr/share/doc/soma/copyright"
fi

if [[ -f "${SCRIPT_DIR}/soma-daemon.service" ]]; then
  install -m 0644 "${SCRIPT_DIR}/soma-daemon.service" \
    "${PKG_ROOT}/usr/lib/systemd/user/soma-daemon.service"
fi

INSTALLED_KB="$(du -sk "${PKG_ROOT}/usr" | awk '{print $1}')"

cat > "${PKG_ROOT}/DEBIAN/control" <<EOF
Package: soma
Version: ${VERSION}
Section: utils
Priority: optional
Architecture: ${DEB_ARCH}
Installed-Size: ${INSTALLED_KB}
Depends: libc6
Maintainer: Soma Contributors <https://github.com/xirtus/soma>
Homepage: https://github.com/xirtus/soma
Description: Pure-Rust runtime, refinery CLI, and craft hub for Soma
 Zero-Python native Rust binaries for the Soma stack: soma-daemon,
 soma-distill, soma-solve, soma-review, soma-bench, soma-gauntlet,
 fnords, fnords-quant, and soma-hub.
EOF
chmod 0644 "${PKG_ROOT}/DEBIAN/control"

cat > "${PKG_ROOT}/DEBIAN/postinst" <<'EOF'
#!/bin/sh
set -e
if [ "$1" = "configure" ]; then
  echo "Soma installed to /usr/bin."
  echo "Optional user daemon unit: /usr/lib/systemd/user/soma-daemon.service"
  echo "Enable with: systemctl --user enable --now soma-daemon.service"
fi
exit 0
EOF
chmod 0755 "${PKG_ROOT}/DEBIAN/postinst"

DEB_FILE="${OUT_DIR}/soma_${VERSION}_${DEB_ARCH}.deb"
echo "==> Building ${DEB_FILE}"
if dpkg-deb --help 2>&1 | grep -q -- '--root-owner-group'; then
  dpkg-deb --build --root-owner-group "${PKG_ROOT}" "${DEB_FILE}"
else
  dpkg-deb --build "${PKG_ROOT}" "${DEB_FILE}"
fi

echo "==> Built ${DEB_FILE}"
