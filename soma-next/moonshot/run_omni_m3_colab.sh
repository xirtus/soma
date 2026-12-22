#!/usr/bin/env bash
set -euo pipefail
SESSION="soma-omni-m3-voice-$(date +%Y%m%d-%H%M%S)"
LOCAL_DIR="/Users/xmacbookm5/Projects/soma/soma-next/moonshot"
cleanup() {
  echo "[omni-m3] Stopping Colab session ${SESSION}..."
  ~/.local/bin/colab stop -s "${SESSION}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "[omni-m3] Creating L4 session ${SESSION}..."
for attempt in 1 2 3 4; do
  if ~/.local/bin/colab new --gpu L4 -s "${SESSION}"; then
    break
  fi
  echo "[omni-m3] L4 attempt ${attempt} failed, retrying in 15s..."
  sleep 15
  [ "${attempt}" -eq 4 ] && exit 1
done

~/.local/bin/colab upload -s "${SESSION}" "${LOCAL_DIR}/eval_gate.py" /content/eval_gate.py
~/.local/bin/colab upload -s "${SESSION}" "${LOCAL_DIR}/omni_gate.py" /content/omni_gate.py
~/.local/bin/colab upload -s "${SESSION}" "${LOCAL_DIR}/experiment_omni_m2_m6_tri_modal_ab.py" /content/experiment_omni_m2_m6_tri_modal_ab.py
~/.local/bin/colab upload -s "${SESSION}" "${LOCAL_DIR}/experiment_p7_1_rustc_cartridge_export.py" /content/experiment_p7_1_rustc_cartridge_export.py
~/.local/bin/colab upload -s "${SESSION}" "${LOCAL_DIR}/experiment_omni_m3_voice_physicist_cartridge.py" /content/experiment_omni_m3_voice_physicist_cartridge.py

echo "[omni-m3] Running experiment_omni_m3_voice_physicist_cartridge.py..."
echo '!python3 -u /content/experiment_omni_m3_voice_physicist_cartridge.py' | ~/.local/bin/colab exec -s "${SESSION}" --timeout 1500

echo "[omni-m3] Downloading receipt + voice-physicist.soma_cart..."
~/.local/bin/colab download -s "${SESSION}" /tmp/omni_m3_voice_physicist.json "${LOCAL_DIR}/omni_m3_voice_physicist.json"
~/.local/bin/colab download -s "${SESSION}" /tmp/voice-physicist.soma_cart "${LOCAL_DIR}/voice-physicist.soma_cart"
echo "[omni-m3] Done!"
