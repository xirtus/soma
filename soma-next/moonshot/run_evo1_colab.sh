#!/usr/bin/env bash
set -euo pipefail
SESSION="soma-evo1-repair-$(date +%Y%m%d-%H%M%S)"
LOCAL_DIR="/Users/xmacbookm5/Projects/soma/soma-next/moonshot"
cleanup() {
  echo "[evo-1] Stopping Colab session ${SESSION}..."
  ~/.local/bin/colab stop -s "${SESSION}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "[evo-1] Creating L4 session ${SESSION}..."
for attempt in 1 2 3 4; do
  if ~/.local/bin/colab new --gpu L4 -s "${SESSION}"; then
    break
  fi
  echo "[evo-1] L4 attempt ${attempt} failed, retrying in 15s..."
  sleep 15
  [ "${attempt}" -eq 4 ] && exit 1
done

~/.local/bin/colab upload -s "${SESSION}" "${LOCAL_DIR}/eval_gate.py" /content/eval_gate.py
~/.local/bin/colab upload -s "${SESSION}" "${LOCAL_DIR}/experiment_p7_1_rustc_cartridge_export.py" /content/experiment_p7_1_rustc_cartridge_export.py
~/.local/bin/colab upload -s "${SESSION}" "${LOCAL_DIR}/experiment_evo1_contrastive_repair_cartridge.py" /content/experiment_evo1_contrastive_repair_cartridge.py

echo "[evo-1] Running experiment_evo1_contrastive_repair_cartridge.py..."
echo '!python3 -u /content/experiment_evo1_contrastive_repair_cartridge.py' | ~/.local/bin/colab exec -s "${SESSION}" --timeout 1800

echo "[evo-1] Downloading receipt + evo1_rust_repair_reflex_r8.soma_cart..."
~/.local/bin/colab download -s "${SESSION}" /tmp/evo1_contrastive_repair.json "${LOCAL_DIR}/evo1_contrastive_repair.json"
~/.local/bin/colab download -s "${SESSION}" /tmp/evo1_rust_repair_reflex_r8.soma_cart "${LOCAL_DIR}/evo1_rust_repair_reflex_r8.soma_cart"
echo "[evo-1] Done!"
