#!/usr/bin/env bash
set -euo pipefail
SESSION="soma-p8-3-hive3-$(date +%Y%m%d-%H%M%S)"
LOCAL_DIR="/Users/xmacbookm5/Projects/soma/soma-next/moonshot"
cleanup() {
  echo "[p8-3] Stopping Colab session ${SESSION}..."
  ~/.local/bin/colab stop -s "${SESSION}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "[p8-3] Creating L4 session ${SESSION}..."
for attempt in 1 2 3 4; do
  if ~/.local/bin/colab new --gpu L4 -s "${SESSION}"; then
    break
  fi
  echo "[p8-3] L4 attempt ${attempt} failed, retrying in 15s..."
  sleep 15
  [ "${attempt}" -eq 4 ] && exit 1
done
~/.local/bin/colab upload -s "${SESSION}" "${LOCAL_DIR}/eval_gate.py" /content/eval_gate.py
~/.local/bin/colab upload -s "${SESSION}" "${LOCAL_DIR}/experiment_g1_heldout_generalization_detach.py" /content/experiment_g1_heldout_generalization_detach.py
~/.local/bin/colab upload -s "${SESSION}" "${LOCAL_DIR}/experiment_g4_3b_detach_and_repair.py" /content/experiment_g4_3b_detach_and_repair.py
~/.local/bin/colab upload -s "${SESSION}" "${LOCAL_DIR}/experiment_p2a_asym4bit_14b_to_3b.py" /content/experiment_p2a_asym4bit_14b_to_3b.py
~/.local/bin/colab upload -s "${SESSION}" "${LOCAL_DIR}/experiment_p4_1_kungfu_cartridge_30000x.py" /content/experiment_p4_1_kungfu_cartridge_30000x.py
~/.local/bin/colab upload -s "${SESSION}" "${LOCAL_DIR}/experiment_p7_1_rustc_cartridge_export.py" /content/experiment_p7_1_rustc_cartridge_export.py
~/.local/bin/colab upload -s "${SESSION}" "${LOCAL_DIR}/experiment_p8_3_3node_orthogonal_hive.py" /content/experiment_p8_3_3node_orthogonal_hive.py

echo "[p8-3] Running experiment_p8_3_3node_orthogonal_hive.py..."
echo '!python3 -u /content/experiment_p8_3_3node_orthogonal_hive.py' | ~/.local/bin/colab exec -s "${SESSION}" --timeout 1500

echo "[p8-3] Downloading receipt..."
~/.local/bin/colab download -s "${SESSION}" /tmp/p8_3_3node_orthogonal_hive.json "${LOCAL_DIR}/p8_3_3node_orthogonal_hive.json"
echo "[p8-3] Done!"
