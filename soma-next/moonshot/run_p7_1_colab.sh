#!/usr/bin/env bash
set -euo pipefail
SESSION="soma-p7-1-rustc-$(date +%Y%m%d-%H%M%S)"
LOCAL_DIR="/Users/xmacbookm5/Projects/soma/soma-next/moonshot"
cleanup() {
  echo "[p7-1] Stopping Colab session ${SESSION}..."
  ~/.local/bin/colab stop -s "${SESSION}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "[p7-1] Creating L4 session ${SESSION}..."
~/.local/bin/colab new --gpu L4 -s "${SESSION}"
~/.local/bin/colab upload -s "${SESSION}" "${LOCAL_DIR}/eval_gate.py" /content/eval_gate.py
~/.local/bin/colab upload -s "${SESSION}" "${LOCAL_DIR}/experiment_p7_1_rustc_cartridge_export.py" /content/experiment_p7_1_rustc_cartridge_export.py

echo "[p7-1] Running experiment_p7_1_rustc_cartridge_export.py..."
echo '!python3 -u /content/experiment_p7_1_rustc_cartridge_export.py' | ~/.local/bin/colab exec -s "${SESSION}" --timeout 1800

echo "[p7-1] Downloading receipts + real binary .soma_cart..."
~/.local/bin/colab download -s "${SESSION}" /tmp/p7_1_rustc_cartridge.json "${LOCAL_DIR}/p7_1_rustc_cartridge.json"
~/.local/bin/colab download -s "${SESSION}" /tmp/p7_1_rustc_r8.soma_cart "${LOCAL_DIR}/p7_1_rustc_r8.soma_cart"
echo "[p7-1] Done!"
