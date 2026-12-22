#!/usr/bin/env bash
set -euo pipefail
SESSION="soma-p8-2-mindmeld-$(date +%Y%m%d-%H%M%S)"
LOCAL_DIR="/Users/xmacbookm5/Projects/soma/soma-next/moonshot"
cleanup() {
  echo "[p8-2] Stopping Colab session ${SESSION}..."
  ~/.local/bin/colab stop -s "${SESSION}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "[p8-2] Creating T4 session ${SESSION}..."
~/.local/bin/colab new --gpu T4 -s "${SESSION}"
~/.local/bin/colab upload -s "${SESSION}" "${LOCAL_DIR}/eval_gate.py" /content/eval_gate.py
~/.local/bin/colab upload -s "${SESSION}" "${LOCAL_DIR}/experiment_p6_1_kv_teleport_real_llm.py" /content/experiment_p6_1_kv_teleport_real_llm.py
~/.local/bin/colab upload -s "${SESSION}" "${LOCAL_DIR}/experiment_p7_1_rustc_cartridge_export.py" /content/experiment_p7_1_rustc_cartridge_export.py
~/.local/bin/colab upload -s "${SESSION}" "${LOCAL_DIR}/p7_1_rustc_r8.soma_cart" /content/p7_1_rustc_r8.soma_cart
~/.local/bin/colab upload -s "${SESSION}" "${LOCAL_DIR}/experiment_p8_2_joint_mind_meld.py" /content/experiment_p8_2_joint_mind_meld.py

echo "[p8-2] Running experiment_p8_2_joint_mind_meld.py..."
echo '!python3 -u /content/experiment_p8_2_joint_mind_meld.py' | ~/.local/bin/colab exec -s "${SESSION}" --timeout 1200

echo "[p8-2] Downloading receipt..."
~/.local/bin/colab download -s "${SESSION}" /tmp/p8_2_joint_mind_meld.json "${LOCAL_DIR}/p8_2_joint_mind_meld.json"
echo "[p8-2] Done!"
