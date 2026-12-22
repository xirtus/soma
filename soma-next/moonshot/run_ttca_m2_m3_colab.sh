#!/usr/bin/env bash
set -euo pipefail
SESSION="soma-ttca-a100-$(date +%Y%m%d-%H%M%S)"
LOCAL_DIR="/Users/xmacbookm5/Projects/soma/soma-next/moonshot"
KEEP_ALIVE="${KEEP_ALIVE:-0}"
cleanup() {
  if [[ "${KEEP_ALIVE}" != "1" ]]; then
    echo "[ttca] Stopping Colab session ${SESSION}..."
    ~/.local/bin/colab stop -s "${SESSION}" >/dev/null 2>&1 || true
  else
    echo "[ttca] KEEP_ALIVE=1: keeping session ${SESSION} open for next experiment!"
  fi
}
trap cleanup EXIT

echo "[ttca] Requesting A100 High-RAM (falling back to T4 if 503)..."
if ~/.local/bin/colab new --gpu A100 --high-mem -s "${SESSION}"; then
  echo "[ttca] Allocated A100 High-RAM!"
  KEEP_ALIVE=1
elif ~/.local/bin/colab new --gpu T4 -s "${SESSION}"; then
  echo "[ttca] Allocated Tesla T4!"
else
  echo "[ttca] Both A100 and T4 unavailable." >&2
  exit 1
fi

~/.local/bin/colab upload -s "${SESSION}" "${LOCAL_DIR}/ttca_gate.py" /content/ttca_gate.py
~/.local/bin/colab upload -s "${SESSION}" "${LOCAL_DIR}/experiment_ttca_m2_m3_rys_procrustes_loop.py" /content/experiment_ttca_m2_m3_rys_procrustes_loop.py
~/.local/bin/colab upload -s "${SESSION}" "${LOCAL_DIR}/experiment_ttca_m2_m3_native_rys.py" /content/experiment_ttca_m2_m3_native_rys.py

echo "[ttca] Installing rustc if needed + running Native RYS TTCA-M2/M3 r003..."
echo '!which rustc || (apt-get update -qq && apt-get install -y -qq rustc)' | ~/.local/bin/colab exec -s "${SESSION}" --timeout 300
echo '!python3 -u /content/experiment_ttca_m2_m3_native_rys.py' | ~/.local/bin/colab exec -s "${SESSION}" --timeout 1800

echo "[ttca] Downloading receipt..."
~/.local/bin/colab download -s "${SESSION}" /tmp/ttca_m2_m3_r003_results.json "${LOCAL_DIR}/ttca_m2_m3_r003_results.json"
echo "[ttca] Done! Session=${SESSION} (KEEP_ALIVE=${KEEP_ALIVE})"
