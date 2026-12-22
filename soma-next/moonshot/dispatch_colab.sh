#!/usr/bin/env bash
set -euo pipefail

GPU="${1:-T4}"
SCRIPT_NAME="${2:-experiment.py}"
OUT_NAME="${3:-m1_colab_result.json}"
SESSION="soma-next-ms"
DIR="/Users/xmacbookm5/Projects/soma/soma-next/moonshot"
OUT_JSON="${DIR}/${OUT_NAME}"

cleanup() {
  echo "[dispatch] Auto-teardown: stopping Colab session ${SESSION}..."
  ~/.local/bin/colab stop -s "${SESSION}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "[dispatch] Creating fresh Colab ${GPU} session: ${SESSION} for ${SCRIPT_NAME}"
~/.local/bin/colab new -s "${SESSION}" --gpu "${GPU}" </dev/null

echo "[dispatch] Uploading frozen eval_gate.py and ${SCRIPT_NAME}..."
~/.local/bin/colab upload -s "${SESSION}" "${DIR}/eval_gate.py" /content/eval_gate.py
~/.local/bin/colab upload -s "${SESSION}" "${DIR}/${SCRIPT_NAME}" /content/experiment.py

echo "[dispatch] Running ${SCRIPT_NAME} under strict 300s timeout on ${GPU}..."
~/.local/bin/colab ssh -s "${SESSION}" -- "timeout 300 python3 -u /content/experiment.py /content/result.json" </dev/null

echo "[dispatch] Downloading verified receipt & ledger -> ${OUT_JSON}"
~/.local/bin/colab download -s "${SESSION}" /content/result.json "${OUT_JSON}"
~/.local/bin/colab download -s "${SESSION}" /content/experiment_ledger.jsonl "${DIR}/experiment_ledger_colab_tmp.jsonl" || true
if [ -f "${DIR}/experiment_ledger_colab_tmp.jsonl" ]; then
  cat "${DIR}/experiment_ledger_colab_tmp.jsonl" >> "${DIR}/experiment_ledger.jsonl"
  rm -f "${DIR}/experiment_ledger_colab_tmp.jsonl"
fi
echo "[dispatch] Complete!"
