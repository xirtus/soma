#!/usr/bin/env bash
set -euo pipefail
SESSION="soma-p8-1-3b-rustc-$(date +%Y%m%d-%H%M%S)"
LOCAL_DIR="/Users/xmacbookm5/Projects/soma/soma-next/moonshot"
cleanup() {
  echo "[p8-1] Stopping Colab session ${SESSION}..."
  ~/.local/bin/colab stop -s "${SESSION}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "[p8-1] Creating L4 session ${SESSION}..."
~/.local/bin/colab new --gpu L4 -s "${SESSION}"
~/.local/bin/colab upload -s "${SESSION}" "${LOCAL_DIR}/eval_gate.py" /content/eval_gate.py
~/.local/bin/colab upload -s "${SESSION}" "${LOCAL_DIR}/experiment_p7_1_rustc_cartridge_export.py" /content/experiment_p7_1_rustc_cartridge_export.py
~/.local/bin/colab upload -s "${SESSION}" "${LOCAL_DIR}/experiment_p8_1_3b_rustc_cartridge.py" /content/experiment_p8_1_3b_rustc_cartridge.py

echo "[p8-1] Running experiment_p8_1_3b_rustc_cartridge.py..."
echo '!python3 -u /content/experiment_p8_1_3b_rustc_cartridge.py' | ~/.local/bin/colab exec -s "${SESSION}" --timeout 1800

echo "[p8-1] Downloading receipts + real 3B .soma_cart..."
~/.local/bin/colab download -s "${SESSION}" /tmp/p8_1_3b_rustc_cartridge.json "${LOCAL_DIR}/p8_1_3b_rustc_cartridge.json"
~/.local/bin/colab download -s "${SESSION}" /tmp/p8_1_3b_rustc_r8.soma_cart "${LOCAL_DIR}/p8_1_3b_rustc_r8.soma_cart"
echo "[p8-1] Done!"
