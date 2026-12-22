#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# T4-only, DEV-ONLY harness dry run: Soma Clean Bench v1 clean-v1-dev x Qwen3-1.7B NF4.
#
# This script is the exact planned run; it was NOT executed during protocol design.
# It fails closed on any deviation from the pre-registration:
#   docs/soma-journal/SOMA_CLEAN_BENCH_V1_QWEN3_1P7B_DEV_DRYRUN_PREREG_2026-12-22.md
#
# Staging on the T4 (see scripts/qwen3_cleanbench/README.md):
#   SOMA_REVIEW_DIR=/content/clean-bench-v1-review   # evals/ at commit 585e3c5
#   scripts/qwen3_cleanbench/ copied next to it
# Usage:
#   bash run_cleanbench_v1_dev_dryrun.sh
#   SOMA_PREFLIGHT_ONLY=1 bash run_cleanbench_v1_dev_dryrun.sh   # checks only, no model load
#
# Exit 0 with a report means the pre-registered dev dry run completed and passed
# check_dev_report.py. A pass rate is a diagnostic only, never a capability claim.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REVIEW_DIR="${SOMA_REVIEW_DIR:-/content/clean-bench-v1-review}"
OUT_DIR="${SOMA_DRYRUN_OUT:-/content/soma-cleanbench-qwen3-1p7b-dev-20261222}"
PORT="${SOMA_PORT:-8123}"
PY="${SOMA_PYTHON:-python3}"
EXPECTED_COMMIT="585e3c5311dddb6c10d87c645cc1dc87749b5ab1"
EXPECTED_HASH="blake3:847d3bd684931897da19661be1c844e20cb2523d225537e86d1ff330cb2d47e3"
MODEL_ID="Qwen/Qwen3-1.7B"

die() { echo "BLOCKED: $*" >&2; exit 1; }
SERVER_PID=""
cleanup() {
  if [ -n "${SERVER_PID:-}" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}

[ -d "$REVIEW_DIR/evals/soma_evals" ] || die "SOMA_REVIEW_DIR is not a clean-bench worktree: $REVIEW_DIR"
[ -f "$REVIEW_DIR/evals/tasks/clean-v1-dev/cb1-dev-01-digit-sum/task.toml" ] \
  || die "clean-v1-dev tasks not found under $REVIEW_DIR"
[ -f "$HERE/REVIEW_585E3C5_SHA256SUMS" ] || die "missing $HERE/REVIEW_585E3C5_SHA256SUMS"
[ -f "$HERE/serve_qwen3_1p7b.py" ] || die "missing $HERE/serve_qwen3_1p7b.py"

if [ -e "$OUT_DIR" ]; then
  if [ -n "$(ls -A "$OUT_DIR" 2>/dev/null || true)" ]; then
    die "output directory already exists and is non-empty: $OUT_DIR. Use a fresh SOMA_DRYRUN_OUT; never overwrite a readout."
  fi
else
  mkdir -p "$OUT_DIR"
fi

exec > >(tee "$OUT_DIR/launch.log") 2>&1
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "== Soma Clean Bench v1 / Qwen3-1.7B dev-only harness dry run =="
echo "date_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "review_dir=$REVIEW_DIR"
echo "out_dir=$OUT_DIR"
echo "NOTE: dev-only harness dry run. Not a capability claim."

cd "$REVIEW_DIR"

# --- 1. exact staged review bytes (commit 585e3c5) --------------------------------
"$PY" - "$REVIEW_DIR" "$HERE/REVIEW_585E3C5_SHA256SUMS" <<'PY'
import hashlib, pathlib, sys
root = pathlib.Path(sys.argv[1])
lines = [l for l in pathlib.Path(sys.argv[2]).read_text().splitlines() if l.strip()]
bad, seen = [], 0
for line in lines:
    want, rel = line.split(None, 1)
    rel = rel.strip().lstrip("*")
    p = root / rel
    seen += 1
    if not p.is_file():
        bad.append("missing " + rel)
        continue
    if hashlib.sha256(p.read_bytes()).hexdigest() != want:
        bad.append("changed " + rel)
if bad:
    print("manifest mismatch (%d of %d files):" % (len(bad), seen))
    print("\n".join(bad[:40]))
    sys.exit(1)
print("review manifest OK: %d files match 585e3c5" % seen)
PY

if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  HEAD_SHA="$(git rev-parse HEAD 2>/dev/null || true)"
  [ "$HEAD_SHA" = "$EXPECTED_COMMIT" ] \
    || die "git HEAD is $HEAD_SHA, expected $EXPECTED_COMMIT"
  echo "git HEAD OK: $HEAD_SHA"
else
  echo "git metadata unavailable (archive staging); manifest + suite digest identify the tree"
fi

# --- 2. suite digest (read-only command; no model) --------------------------------
"$PY" -m evals.soma_evals list --suite-dir evals/tasks/clean-v1-dev > "$OUT_DIR/suite_list.txt"
tail -n 1 "$OUT_DIR/suite_list.txt" | tee "$OUT_DIR/suite_digest.txt"
grep -Fq "32 tasks, suite hash $EXPECTED_HASH" "$OUT_DIR/suite_list.txt" \
  || die "suite digest mismatch; frozen dev inputs are not the pre-registered ones"

# --- 3. T4 python / Rust prerequisites -------------------------------------------
command -v cargo >/dev/null 2>&1 || die "cargo not found; install a Rust toolchain (rustup default stable) on the T4"
command -v rustc >/dev/null 2>&1 || die "rustc not found; install a Rust toolchain (rustup default stable) on the T4"
command -v unshare >/dev/null 2>&1 || die "unshare (util-linux) not found; cannot use the pre-registered Linux sandbox"

"$PY" - <<'PY' || die "need Python >=3.11 plus blake3 torch transformers bitsandbytes accelerate fastapi uvicorn"
import importlib.util, sys
if sys.version_info < (3, 11):
    raise SystemExit("python >= 3.11 required, got %s" % sys.version.split()[0])
for name in ("blake3", "torch", "transformers", "bitsandbytes", "accelerate", "fastapi", "uvicorn"):
    if importlib.util.find_spec(name) is None:
        raise SystemExit("missing Python module: " + name)
print("python dependency imports OK")
PY

{
  echo "date_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  "$PY" --version
  cargo --version
  rustc --version
  "$PY" - <<'PY'
import torch, transformers, bitsandbytes, fastapi, uvicorn
print("torch", torch.__version__, "torch_cuda", torch.version.cuda)
print("transformers", transformers.__version__)
print("bitsandbytes", getattr(bitsandbytes, "__version__", "?"))
print("fastapi", fastapi.__version__, "uvicorn", uvicorn.__version__)
print("cuda_available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
PY
} | tee "$OUT_DIR/versions.txt"

"$PY" - <<'PY' || die "the pre-registered run requires a CUDA T4 (compute capability 7.5)"
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available")
name = torch.cuda.get_device_name(0)
cap = tuple(torch.cuda.get_device_capability(0))
if "T4" not in name or cap != (7, 5):
    raise SystemExit("not a T4: %s %s" % (name, cap))
print("GPU OK:", name, cap)
PY

# --- 4. pre-registered Linux sandbox must be fully available -----------------------
unshare -rn true || die "unshare -rn failed; pre-registered unshare-net+landlock sandbox is unavailable (--sandbox none is forbidden)"
"$PY" - <<'PY' || die "Linux sandbox did not resolve to unshare-net+landlock with writes=workdir; abort before any generation"
from evals.soma_evals import verify
s = verify.sandbox("linux")
print("resolved sandbox:", s)
if s["kind"] != "unshare-net+landlock" or s["network"] is not False or s["writes"] != "workdir":
    raise SystemExit("sandbox is not the pre-registered one")
PY

if [ "${SOMA_PREFLIGHT_ONLY:-0}" = "1" ]; then
  echo "PREFLIGHT OK: no server started, no model loaded, no eval run."
  exit 0
fi

# --- 5. start the pinned Qwen3-1.7B NF4 shim (localhost only) ----------------------
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
"$PY" "$HERE/serve_qwen3_1p7b.py" --host 127.0.0.1 --port "$PORT" \
  > "$OUT_DIR/server.log" 2>&1 &
SERVER_PID=$!

READY=0
for _ in $(seq 1 600); do
  if curl -fsS "http://127.0.0.1:${PORT}/healthz" -o "$OUT_DIR/healthz.json" 2>/dev/null; then
    READY=1
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "--- server.log (tail) ---"
    tail -n 80 "$OUT_DIR/server.log" || true
    die "server exited before becoming ready (model download/load failure?)"
  fi
  sleep 2
done
[ "$READY" = "1" ] || { tail -n 80 "$OUT_DIR/server.log" || true; die "server not ready within 20 minutes"; }

"$PY" - "$OUT_DIR/healthz.json" "$HERE" <<'PY' || die "server health does not match the pre-registered model/revision/quantization"
import json, sys
sys.path.insert(0, sys.argv[2])
import qwen3_cleanbench_protocol as P
d = json.load(open(sys.argv[1]))
print("healthz:", json.dumps(d, indent=2, sort_keys=True))
assert d.get("ok") is True
assert d.get("model_id") == P.MODEL_ID
assert d.get("revision") == P.REVISION
assert d.get("served_model_id") == P.SERVED_MODEL_ID
assert d["quantization"]["bnb_4bit_quant_type"] == "nf4"
assert d.get("enable_thinking") is False
assert "T4" in d["device"]
PY

# Non-eval, one-message plumbing ping through the real soma_evals.client.chat.
# This does not use a dev task and is not a readout.
"$PY" - "$PORT" "$OUT_DIR" <<'PY' || die "soma_evals.client.chat ping failed"
import json, sys
from evals.soma_evals import client
port, out_dir = sys.argv[1], sys.argv[2]
r = client.chat(
    "http://127.0.0.1:%s/v1" % port,
    "Qwen/Qwen3-1.7B",
    [{"role": "user", "content": "Reply with exactly: OK"}],
    temperature=0.0, seed=0, max_tokens=2048, timeout=300,
)
with open(out_dir + "/chat_ping.json", "w") as fh:
    json.dump(r, fh, indent=1)
print("client.chat ping OK; served model:", r["model"], "content:", repr(r["content"][:80]), "usage:", r["usage"])
PY

# --- 6. the one pre-registered dev readout ----------------------------------------
CMD=("$PY" -m evals.soma_evals run
  --suite-dir evals/tasks/clean-v1-dev
  --endpoint "http://127.0.0.1:${PORT}/v1"
  --model "$MODEL_ID"
  --out "$OUT_DIR/report.json"
  --temperature 0.0
  --seed 0
  --max-tokens 2048
  --samples 1
  --jobs 1
  --request-timeout 1800
  --sandbox linux
  --transcripts "$OUT_DIR/transcripts")
printf '%q ' "${CMD[@]}" > "$OUT_DIR/command.txt"
printf '\n' >> "$OUT_DIR/command.txt"
echo "cwd=$REVIEW_DIR" >> "$OUT_DIR/command.txt"
echo "run command written to $OUT_DIR/command.txt"

set +e
"${CMD[@]}" > "$OUT_DIR/run.stdout" 2> "$OUT_DIR/run.stderr"
RC=$?
set -e
echo "soma-eval exit code: $RC"
cat "$OUT_DIR/run.stdout" || true
tail -n 40 "$OUT_DIR/run.stderr" || true

if [ "$RC" -ne 0 ]; then
  die "soma-eval exited $RC: per its contract that is infrastructure failure and no report/score. Fix infra and use a fresh SOMA_DRYRUN_OUT."
fi
[ -s "$OUT_DIR/report.json" ] || die "soma-eval exited 0 but no report.json exists"

"$PY" "$HERE/check_dev_report.py" --report "$OUT_DIR/report.json" \
  --receipt "$OUT_DIR/DEV_ONLY_RECEIPT.json" \
  || die "report failed the pre-registered invariants; it is not a valid dev dry-run readout"

echo "DONE: valid DEV-ONLY harness dry run. report=$OUT_DIR/report.json receipt=$OUT_DIR/DEV_ONLY_RECEIPT.json"
echo "This is not a capability claim; do not publish or compare it as a public/hidden split score."
