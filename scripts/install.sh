#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# POSIX installer for Soma pure-Rust CLI/runtime binaries.
# Installs prebuilt GitHub Release tarballs (with SHA-256 verification) by default,
# or builds and installs from source with --from-source.

set -eu

VERSION="0.1.0"
PREFIX="${HOME}/.local"
REPO_SLUG="xirtus/soma"
REPO_URL="https://github.com/xirtus/soma.git"
MODE="release"
LOCAL_TARBALL=""
LOCAL_CHECKSUMS=""
SOURCE_DIR=""
BASE_URL=""

BINARIES="soma-daemon soma-distill soma-solve soma-review soma-bench soma-gauntlet fnords fnords-quant soma-hub"
DOCS="README.md LICENSE.md LICENSE-APACHE-2.0.txt CONTRACT.md"

usage() {
  cat <<EOF
install.sh — Install pure-Rust Soma binaries

USAGE:
  sh scripts/install.sh [OPTIONS]

OPTIONS:
  --version <ver>     Release version without leading 'v' (default: ${VERSION})
  --prefix <dir>      Install prefix (default: ~/.local)
  --from-source       Build from source with cargo instead of downloading a tarball
  --source-dir <dir>  Local git checkout to build from (implies --from-source)
  --tarball <file>    Install from a local release tarball
  --checksums <file>  SHA256SUMS file for --tarball verification
  --base-url <url>    Override GitHub Release download base URL
  -h, --help          Show this help message and exit

ENVIRONMENT:
  SOMA_VERSION        Default release version
  SOMA_PREFIX         Default install prefix
  SOMA_REPO           GitHub owner/repo slug (default: ${REPO_SLUG})
EOF
}

VERSION="${SOMA_VERSION:-${VERSION}}"
PREFIX="${SOMA_PREFIX:-${PREFIX}}"
REPO_SLUG="${SOMA_REPO:-${REPO_SLUG}}"

while [ $# -gt 0 ]; do
  case "$1" in
    --version)
      VERSION="$2"
      shift 2
      ;;
    --version=*)
      VERSION="${1#*=}"
      shift
      ;;
    --prefix)
      PREFIX="$2"
      shift 2
      ;;
    --prefix=*)
      PREFIX="${1#*=}"
      shift
      ;;
    --from-source)
      MODE="source"
      shift
      ;;
    --source-dir)
      MODE="source"
      SOURCE_DIR="$2"
      shift 2
      ;;
    --source-dir=*)
      MODE="source"
      SOURCE_DIR="${1#*=}"
      shift
      ;;
    --tarball)
      LOCAL_TARBALL="$2"
      shift 2
      ;;
    --tarball=*)
      LOCAL_TARBALL="${1#*=}"
      shift
      ;;
    --checksums)
      LOCAL_CHECKSUMS="$2"
      shift 2
      ;;
    --checksums=*)
      LOCAL_CHECKSUMS="${1#*=}"
      shift
      ;;
    --base-url)
      BASE_URL="$2"
      shift 2
      ;;
    --base-url=*)
      BASE_URL="${1#*=}"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      printf 'error: unknown option: %s\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

VERSION="${VERSION#v}"

detect_target() {
  os="$(uname -s)"
  arch="$(uname -m)"
  case "${os}:${arch}" in
    Linux:x86_64|Linux:amd64)
      printf '%s' "x86_64-unknown-linux-gnu"
      ;;
    Linux:aarch64|Linux:arm64)
      printf '%s' "aarch64-unknown-linux-gnu"
      ;;
    Darwin:arm64|Darwin:aarch64)
      printf '%s' "aarch64-apple-darwin"
      ;;
    Darwin:x86_64)
      printf '%s' "x86_64-apple-darwin"
      ;;
    *)
      printf 'error: unsupported platform: %s %s (try --from-source)\n' "${os}" "${arch}" >&2
      exit 1
      ;;
  esac
}

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    printf 'error: neither sha256sum nor shasum found for checksum verification\n' >&2
    exit 1
  fi
}

download() {
  url="$1"
  out="$2"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL -o "${out}" "${url}"
  elif command -v wget >/dev/null 2>&1; then
    wget -qO "${out}" "${url}"
  else
    printf 'error: curl or wget is required to download release artifacts\n' >&2
    exit 1
  fi
}

install_from_stage() {
  stage_dir="$1"
  mkdir -p "${PREFIX}/bin" "${PREFIX}/share/doc/soma" "${PREFIX}/share/licenses/soma"
  for bin in ${BINARIES}; do
    if [ ! -f "${stage_dir}/bin/${bin}" ]; then
      printf 'error: missing binary in package: %s\n' "${bin}" >&2
      exit 1
    fi
    install -m 0755 "${stage_dir}/bin/${bin}" "${PREFIX}/bin/${bin}"
  done
  for doc in ${DOCS}; do
    if [ -f "${stage_dir}/${doc}" ]; then
      install -m 0644 "${stage_dir}/${doc}" "${PREFIX}/share/doc/soma/${doc}"
    fi
  done
  for lic in LICENSE.md LICENSE-APACHE-2.0.txt; do
    if [ -f "${stage_dir}/${lic}" ]; then
      install -m 0644 "${stage_dir}/${lic}" "${PREFIX}/share/licenses/soma/${lic}"
    fi
  done
}

TMP_DIR="$(mktemp -d)"
cleanup() {
  rm -rf "${TMP_DIR}"
}
trap cleanup EXIT INT TERM

if [ "${MODE}" = "source" ]; then
  if ! command -v cargo >/dev/null 2>&1; then
    printf 'error: cargo not found; install Rust 1.89+ from https://rustup.rs\n' >&2
    exit 1
  fi
  if [ -z "${SOURCE_DIR}" ]; then
    if [ -f "./Cargo.toml" ] && [ -d "./crates/soma-core" ]; then
      SOURCE_DIR="$(pwd)"
    else
      if ! command -v git >/dev/null 2>&1; then
        printf 'error: git not found; pass --source-dir <path>\n' >&2
        exit 1
      fi
      SOURCE_DIR="${TMP_DIR}/soma-src"
      printf '==> Cloning %s (v%s)...\n' "${REPO_URL}" "${VERSION}"
      if ! git clone --depth 1 --branch "v${VERSION}" "${REPO_URL}" "${SOURCE_DIR}" 2>/dev/null; then
        git clone --depth 1 "${REPO_URL}" "${SOURCE_DIR}"
      fi
    fi
  fi
  printf '==> Building pure-Rust workspace from source in %s\n' "${SOURCE_DIR}"
  (cd "${SOURCE_DIR}" && cargo build --release --workspace)
  mkdir -p "${PREFIX}/bin" "${PREFIX}/share/doc/soma" "${PREFIX}/share/licenses/soma"
  for bin in ${BINARIES}; do
    install -m 0755 "${SOURCE_DIR}/target/release/${bin}" "${PREFIX}/bin/${bin}"
  done
  for doc in ${DOCS}; do
    if [ -f "${SOURCE_DIR}/${doc}" ]; then
      install -m 0644 "${SOURCE_DIR}/${doc}" "${PREFIX}/share/doc/soma/${doc}"
    fi
  done
  for lic in LICENSE.md LICENSE-APACHE-2.0.txt; do
    if [ -f "${SOURCE_DIR}/${lic}" ]; then
      install -m 0644 "${SOURCE_DIR}/${lic}" "${PREFIX}/share/licenses/soma/${lic}"
    fi
  done
else
  TARGET="$(detect_target)"
  ARCHIVE_NAME="soma-${VERSION}-${TARGET}.tar.gz"
  ARCHIVE_PATH="${TMP_DIR}/${ARCHIVE_NAME}"
  SUMS_PATH="${TMP_DIR}/SHA256SUMS"

  if [ -n "${LOCAL_TARBALL}" ]; then
    ARCHIVE_NAME="$(basename "${LOCAL_TARBALL}")"
    ARCHIVE_PATH="${LOCAL_TARBALL}"
    if [ -n "${LOCAL_CHECKSUMS}" ]; then
      SUMS_PATH="${LOCAL_CHECKSUMS}"
    else
      SUMS_PATH="$(dirname "${LOCAL_TARBALL}")/SHA256SUMS"
    fi
  else
    if [ -z "${BASE_URL}" ]; then
      BASE_URL="https://github.com/${REPO_SLUG}/releases/download/v${VERSION}"
    fi
    printf '==> Downloading %s/%s\n' "${BASE_URL}" "${ARCHIVE_NAME}"
    download "${BASE_URL}/${ARCHIVE_NAME}" "${ARCHIVE_PATH}"
    printf '==> Downloading %s/SHA256SUMS\n' "${BASE_URL}"
    download "${BASE_URL}/SHA256SUMS" "${SUMS_PATH}"
  fi

  if [ ! -f "${SUMS_PATH}" ]; then
    printf 'error: SHA256SUMS not found at %s\n' "${SUMS_PATH}" >&2
    exit 1
  fi

  EXPECTED="$(awk -v name="${ARCHIVE_NAME}" '{f=$2; sub(/^\*/, "", f); if (f == name) {print $1; exit}}' "${SUMS_PATH}")"
  if [ -z "${EXPECTED}" ]; then
    printf 'error: checksum entry for %s not found in %s\n' "${ARCHIVE_NAME}" "${SUMS_PATH}" >&2
    exit 1
  fi
  ACTUAL="$(sha256_of "${ARCHIVE_PATH}")"
  if [ "${EXPECTED}" != "${ACTUAL}" ]; then
    printf 'error: SHA-256 mismatch for %s\n  expected: %s\n  actual:   %s\n' "${ARCHIVE_NAME}" "${EXPECTED}" "${ACTUAL}" >&2
    exit 1
  fi
  printf '==> Verified SHA-256 for %s\n' "${ARCHIVE_NAME}"

  tar -xzf "${ARCHIVE_PATH}" -C "${TMP_DIR}"
  TOP_DIR="$(printf '%s' "${ARCHIVE_NAME}" | sed 's/\.tar\.gz$//')"
  if [ -d "${TMP_DIR}/${TOP_DIR}" ]; then
    install_from_stage "${TMP_DIR}/${TOP_DIR}"
  else
    FIRST_DIR="$(find "${TMP_DIR}" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
    install_from_stage "${FIRST_DIR}"
  fi
fi

printf '==> Installed Soma binaries to %s/bin\n' "${PREFIX}"
case ":${PATH}:" in
  *":${PREFIX}/bin:"*) ;;
  *) printf 'note: add %s/bin to your PATH to run soma-daemon, fnords, soma-hub, etc.\n' "${PREFIX}" ;;
esac

cat <<EOF

Optional Python workshop extras (not required for pure-Rust binaries):
  python3 -m venv .venv && . .venv/bin/activate
  # Apple Silicon Metal GPU:
  pip install -e packages/soma-contract -e "packages/mlx-recover[mlx,hf,soma]" -e packages/soma-harness
  # Linux CPU-only tests:
  pip install "mlx[cpu]" mlx-lm && pip install -e packages/soma-contract -e "packages/mlx-recover[soma,dev]" -e packages/soma-harness
EOF
