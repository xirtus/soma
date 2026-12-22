#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Run learn_runs.py on a fresh Colab GPU and bring the results back. The local machine only talks to Colab.
#
#   tools/colab/launch.sh COMMIT OUT_DIR [learn_runs.py arguments...]
#
# COMMIT must be pushed to github.com/xirtus/soma. GPU=T4|L4|A100 (default L4), MAX_MIN = minutes before the VM is
# stopped anyway (default 120), COLAB = path of Google's colab CLI, signed in.
set -euo pipefail
[ $# -ge 2 ] || { sed -n '3,9p' "$0"; exit 2; }
COMMIT=$1; OUT=$2; shift 2
case "$COMMIT" in *[!0-9a-f]*) echo "COMMIT must be a commit id"; exit 2 ;; esac
for a in "$@"; do case "$a" in *[!A-Za-z0-9_./,=-]*) echo "argument not allowed: $a"; exit 2 ;; esac; done
COLAB=${COLAB:-$(command -v colab || echo "$HOME/.local/bin/colab")}
GPU=${GPU:-L4}; MAX_MIN=${MAX_MIN:-120}
S="soma-learn-$(date +%m%d-%H%M%S)"
mkdir -p "$OUT"
trap '"$COLAB" stop -s "$S" >/dev/null 2>&1 || echo "could not stop $S: run colab stop -s $S"' EXIT
"$COLAB" new -s "$S" --gpu "$GPU" </dev/null

# The job runs detached, so a dropped connection does not end it; each poll also keeps the VM awake.
"$COLAB" exec -s "$S" --timeout 60 <<PY
import subprocess
open("/content/job.sh", "w").write('''set -e
git clone -q https://github.com/xirtus/soma /content/soma
git -C /content/soma checkout -q $COMMIT
cd /content/soma
python3 -m pip -q install -e packages/soma-contract -e packages/soma-harness "transformers>=5" "peft>=0.18"
python3 -u tools/colab/learn_runs.py --out /content/out $*
''')
subprocess.Popen("bash /content/job.sh > /content/job.log 2>&1; echo \$? > /content/job.exit", shell=True, start_new_session=True)
PY

END=$(( $(date +%s) + MAX_MIN * 60 )); RC=
while [ "$(date +%s)" -lt "$END" ]; do
  sleep 45
  GOT=$(echo 'import subprocess; print(subprocess.getoutput("tail -n 2 /content/job.log | cut -c1-200; echo EXIT=$(cat /content/job.exit 2>/dev/null)"))' |
        "$COLAB" exec -s "$S" --timeout 30 2>&1) || { echo "poll failed, trying again"; continue; }
  echo "$(date +%H:%M:%S) $GOT"
  RC=$(printf '%s\n' "$GOT" | sed -n 's/^EXIT=\([0-9][0-9]*\).*/\1/p' | tail -1)
  [ -z "$RC" ] || break
done
echo 'import subprocess; print(subprocess.getoutput("mkdir -p /content/out && cp /content/job.log /content/out/ && tar -C /content -czf /content/out.tgz out"))' |
  "$COLAB" exec -s "$S" --timeout 60
"$COLAB" download -s "$S" /content/out.tgz "$OUT/out.tgz"
tar -C "$OUT" -xzf "$OUT/out.tgz" --strip-components 1 && rm "$OUT/out.tgz"
echo "results in $OUT, job exit ${RC:-none (stopped after $MAX_MIN min)}"
exit "${RC:-124}"
