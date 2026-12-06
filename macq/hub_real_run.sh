#!/usr/bin/env bash
# One real pass through soma-hub: author signs a craft, the hub serves the base with Zebra, measures
# base and base+craft on held-out generated tasks from the eval suite, signs a receipt, publishes,
# and a second node pulls the craft and puts it through its own gate.
#
# Not a macq job by itself: macq/hub-real-llama32-3b.sh calls it on the Mac, and it runs the same
# way on Linux. Everything it needs comes in through the environment:
#
#   SOMA       checkout of xirtus/soma (evals/, packages/)
#   PY         python 3.11+ with blake3, jsonschema, tomli-w
#   HUB        soma-hub binary            ZEBRA   zebra binary
#   BASE_DIR   base weights folder (what the craft's base.hash names)
#   MODEL      what Zebra loads: `zebra import BASE_DIR MODEL` (made here if missing)
#   BASE_ID    model id for hub.toml      QUANT   quantization label
#   CRAFT      the .craft folder to submit
#   WORK       scratch folder             OUT     results folder (small files only)
# Optional: N_PER_FAMILY (12), MAX_TOKENS (1024), ZEBRA_ARGS (extra serve flags), NODE_GATE (1),
#           NODE_N (6), MIN_DELTA (0.05), ROTATION (label of the one-shot hidden rotation).
set -uo pipefail
: "${SOMA:?}" "${PY:?}" "${HUB:?}" "${ZEBRA:?}" "${BASE_DIR:?}" "${MODEL:?}" "${BASE_ID:?}" "${CRAFT:?}" "${WORK:?}" "${OUT:?}"
QUANT=${QUANT:-mlx-4bit}
N=${N_PER_FAMILY:-12}
MAX_TOKENS=${MAX_TOKENS:-1024}
ZEBRA_ARGS=${ZEBRA_ARGS:-}
NODE_GATE=${NODE_GATE:-1}
NODE_N=${NODE_N:-6}
MIN_DELTA=${MIN_DELTA:-0.05}   # both gates; lowered only to rehearse the later steps with a craft that does nothing
ROTATION=${ROTATION:-oneshot-$(date -u +%Y%m%dT%H%MZ)}
export PYTHONPATH="$SOMA/packages/soma-harness:$SOMA/packages/soma-contract${PYTHONPATH:+:$PYTHONPATH}"
EVAL="$PY $SOMA/evals/soma-eval"
soma() { "$PY" -m soma.cli "$@"; }
say() { echo "== $*"; }
mkdir -p "$WORK" "$OUT"
H="$WORK/hub"
rm -rf "$H" "$WORK/author" "$WORK/hidden" "$WORK/node.soma" "$WORK/node-tasks"

# 1. The base as Zebra loads it.
if [ ! -f "$MODEL" ]; then
  say "zebra import"
  "$ZEBRA" import "$BASE_DIR" "$MODEL" || exit 1
fi
BASE_HASH=$("$PY" -c 'import sys, soma_contract as sc; print(sc.tree_hash(sys.argv[1]))' "$BASE_DIR") || exit 1
say "base $BASE_ID $BASE_HASH"

# 2. The author: a key, and a signed copy of the craft (signing never changes the craft hash).
mkdir -p "$WORK/author"
"$HUB" keygen "$WORK/author/author.key" > "$WORK/author/author.pub" || exit 1
AUTHOR_PK=$(cat "$WORK/author/author.pub")
cp -R "$CRAFT" "$WORK/author/submit.craft"
"$HUB" sign-craft "$WORK/author/submit.craft" --key "$WORK/author/author.key" | tee "$OUT/sign-craft.txt" || exit 1
grep '^schema' "$WORK/author/submit.craft/craft.toml" | tee -a "$OUT/sign-craft.txt"

# 3. The hub's held-out tasks: generator instances seeded from a secret only the hub holds. The
#    rotation is used once and retired at the end of this run, when its secret is published.
HUB_SECRET=$("$PY" -c 'import secrets; print(secrets.token_hex(32))')
export HUB_SECRET
for fam in struct-layout frame; do
  $EVAL gen "$fam" --secret-env HUB_SECRET --rotation "$ROTATION" --count "$N" --out "$WORK/hidden" > /dev/null || exit 1
done
# The secret must not reach the sandboxed job's environment (model-written code runs there).
SECRET=$HUB_SECRET; unset HUB_SECRET
$EVAL list --suite-dir "$WORK/hidden" | tail -3 | tee "$OUT/hidden-suite.txt"

# 4. Sandboxes. The hub runs server and verifier in one no-network sandbox, and the eval runner
#    confines the model-written code again (no network, writes only in its build folder). Linux nests
#    these. macOS cannot start sandbox-exec inside sandbox-exec, so there the runner's sandbox is
#    kept (it is the one around untrusted code) and the hub's is off; the receipt records that.
HUB_SB=auto; ALLOW=false; NEST="not needed"
if [ "$(uname)" = Darwin ]; then
  if sandbox-exec -p '(version 1)(allow default)' sandbox-exec -p '(version 1)(allow default)' /usr/bin/true 2>/dev/null; then
    NEST=works
  else
    NEST=refused; HUB_SB=none; ALLOW=true
  fi
fi
say "nested sandbox on this OS: $NEST; hub sandbox = $HUB_SB"

# 5. The hub.
"$HUB" init "$H" --id real-run-hub > "$OUT/hub-init.txt" || exit 1
HUB_PK=$(sed -n 's/^public key //p' "$OUT/hub-init.txt")
cat > "$H/hub.toml" <<EOF
[hub]
id = "real-run-hub"
sandbox = "$HUB_SB"
allow_unsandboxed = $ALLOW
authors = ["$AUTHOR_PK"]

[serve]
command = "$ZEBRA serve {base_path} --port {port} --timeout 1800 $ZEBRA_ARGS {crafts}"
craft_arg = "--craft {craft_hash}={craft_dir} --mount {craft_hash}"
startup_timeout_s = 300

[[bases]]
model_id = "$BASE_ID"
hash = "$BASE_HASH"
quantization = "$QUANT"
path = "$MODEL"
source = "$BASE_DIR"

[[suites]]
id = "soma-coding-hidden"
role = "hidden"
rotation = "$ROTATION"
command = "$EVAL run --split hidden --suite-dir $WORK/hidden --rotation {rotation} --hidden-detail --jobs 1 --max-tokens $MAX_TOKENS --temperature 0 --request-timeout 1800 --sandbox auto --endpoint {endpoint} --model {model} --seed {seed} --out {out}"
cwd = "$SOMA"
min_delta = $MIN_DELTA
max_regression = 0.0
timeout_s = 7200

[channels]
canary_hours = 0
beta_hours = 72
EOF
sed -e "s#$WORK#\$WORK#g" -e "s#$SOMA#\$SOMA#g" -e "s#$(dirname "$ZEBRA")#\$ZEBRA_BIN#g" -e "s#$BASE_DIR#\$BASE_DIR#g" -e "s#$MODEL#\$MODEL#g" "$H/hub.toml" > "$OUT/hub.toml"

# 6. Submit and measure. Exit 0 = verified and published to canary.
say "submit --verify (base, then base + craft)"
t0=$(date +%s)
"$HUB" submit "$H" "$WORK/author/submit.craft" --verify 2>&1 | tee "$OUT/submit-verify.txt"
VERIFY=${PIPESTATUS[0]}
echo "exit code $VERIFY, $(( $(date +%s) - t0 )) s" | tee -a "$OUT/submit-verify.txt"
CRAFT_HASH=$("$PY" -c 'import sys, soma_contract as sc; print(sc.craft_hash(sys.argv[1]))' "$WORK/author/submit.craft")
HEX=${CRAFT_HASH#blake3:}

# 7. A second node: a fresh bundle on the same base pulls the craft by name, pinned to the hub key.
PULL=skipped; NODE=skipped
if [ "$VERIFY" = 0 ]; then
  "$HUB" list "$H" --trust "$HUB_PK" | tee "$OUT/list.txt"
  NAME=$(sed -n 's/^name = "\(.*\)"/\1/p' "$WORK/author/submit.craft/craft.toml" | head -1)
  soma init "$WORK/node.soma" --name node --base-id "$BASE_ID" --base-path "$BASE_DIR" --quantization "$QUANT" > /dev/null || exit 1
  "$HUB" pull "$H" "$NAME" --bundle "$WORK/node.soma" --trust "$HUB_PK" --channel canary 2>&1 | sed "s#$WORK#\$WORK#g" | tee "$OUT/pull.txt"
  PULL=${PIPESTATUS[0]}
  PULLED=$(ls -d "$WORK"/node.soma/staging/pulled/*.craft 2>/dev/null | head -1)

  # 8. The node's own gate still decides (CONTRACT rule 6): its own fresh tasks, Zebra bare for the
  #    baseline report, then Zebra with the pulled craft mounted, then `soma promote`.
  if [ "$PULL" = 0 ] && [ -n "$PULLED" ] && [ "$NODE_GATE" = 1 ]; then
    for fam in struct-layout frame; do
      $EVAL gen "$fam" --seed 7001 --count "$NODE_N" --out "$WORK/node-tasks" > /dev/null
    done
    VERIFIER="$EVAL run --suite-dir $WORK/node-tasks --jobs 1 --max-tokens $MAX_TOKENS --temperature 0 --request-timeout 1800 --sandbox auto --endpoint {endpoint} --model {model} --seed {seed} --out {out}"
    PORT=$("$PY" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
    wait_up() { for _ in $(seq 150); do curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null && return 0; sleep 2; done; return 1; }
    # shellcheck disable=SC2086
    "$ZEBRA" serve "$MODEL" --port $PORT --timeout 1800 $ZEBRA_ARGS > "$WORK/node-zebra-base.log" 2>&1 &
    ZP=$!
    if wait_up; then
      (cd "$SOMA" && $EVAL run --suite-dir "$WORK/node-tasks" --jobs 1 --max-tokens "$MAX_TOKENS" --temperature 0 --request-timeout 1800 --sandbox auto \
        --endpoint "http://127.0.0.1:$PORT/v1" --model default --seed 0 --out "$WORK/node-baseline.json") 2>&1 | tail -2
    fi
    kill $ZP 2>/dev/null; wait $ZP 2>/dev/null
    # shellcheck disable=SC2086
    "$ZEBRA" serve "$MODEL" --port $PORT --timeout 1800 $ZEBRA_ARGS --craft "$CRAFT_HASH=$PULLED" --mount "$CRAFT_HASH" > "$WORK/node-zebra-craft.log" 2>&1 &
    ZP=$!
    if wait_up && [ -f "$WORK/node-baseline.json" ]; then
      (cd "$SOMA" && soma promote -C "$WORK/node.soma" "$PULLED" --verifier "$VERIFIER" --candidate "http://127.0.0.1:$PORT/v1" \
        --baseline-report "$WORK/node-baseline.json" --min-delta "$MIN_DELTA") 2>&1 | sed "s#$WORK#\$WORK#g" | tee "$OUT/node-promote.txt"
      NODE=${PIPESTATUS[0]}
      soma status -C "$WORK/node.soma" 2>&1 | sed "s#$WORK#\$WORK#g" | tee "$OUT/node-status.txt"
    else
      NODE="server did not come up"; tail -5 "$WORK"/node-zebra-*.log
    fi
    kill $ZP 2>/dev/null; wait $ZP 2>/dev/null
  fi
fi

# 9. What is kept: the hub's public documents without the weights, the hub-internal per-task
#    reports (the rotation is retired now, so they may be read), and a summary.
mkdir -p "$OUT/hub-public" "$OUT/hub-private-reports"
for f in hub.json index.json revoked.json; do cp "$H/public/$f" "$OUT/hub-public/" 2>/dev/null; done
if [ -d "$H/public/crafts/$HEX" ]; then
  mkdir -p "$OUT/hub-public/crafts/$HEX/craft"
  cp "$H/public/crafts/$HEX/state.json" "$OUT/hub-public/crafts/$HEX/"
  cp "$H/public/crafts/$HEX/craft/craft.toml" "$OUT/hub-public/crafts/$HEX/craft/"
  cp -R "$H/public/crafts/$HEX/craft/receipts" "$OUT/hub-public/crafts/$HEX/craft/" 2>/dev/null
  cp -R "$H/public/crafts/$HEX/reports" "$OUT/hub-public/crafts/$HEX/" 2>/dev/null
fi
cp "$H/private/crafts/$HEX/state.json" "$OUT/hub-private-state.json" 2>/dev/null
cp "$H/private/crafts/$HEX/craft/receipts/"hub-*.json "$OUT/hub-private-reports/" 2>/dev/null
cp "$H/private/reports/$HEX/"*.json "$OUT/hub-private-reports/" 2>/dev/null
[ -f "$WORK/node-baseline.json" ] && cp "$WORK/node-baseline.json" "$OUT/node-baseline.json"
mkdir -p "$OUT/node-receipts"; cp "$WORK"/node.soma/crafts/*/receipts/*.json "$OUT/node-receipts/" 2>/dev/null
{
  echo "rotation $ROTATION, retired at the end of this run"
  echo "secret $SECRET"
  echo "rebuild: HUB_SECRET=<secret> evals/soma-eval gen <struct-layout|frame> --secret-env HUB_SECRET --rotation $ROTATION --count $N --out DIR; evals/soma-eval list --suite-dir DIR"
} > "$OUT/hidden-rotation-retired.txt"
"$PY" "$SOMA/macq/hub_real_summary.py" "$OUT" --verify "$VERIFY" --pull "$PULL" --node "$NODE" --nest "$NEST" --hub-sandbox "$HUB_SB" \
  --zebra "$("$ZEBRA" --version 2>/dev/null || echo zebra)" --base-id "$BASE_ID" --craft-hash "$CRAFT_HASH" >> "$OUT/RESULTS.md"
"$PY" "$SOMA/macq/redact_paths.py" "$OUT" "$WORK=\$WORK" "$SOMA=\$SOMA" "$(dirname "$ZEBRA")=\$ZEBRA_BIN" "$BASE_DIR=\$BASE_DIR" "$MODEL=\$MODEL" "$HOME=~"
say "verify=$VERIFY pull=$PULL node=$NODE"
# A rejection is a result; only a run that could not decide fails the job.
[ "$VERIFY" = 0 ] || grep -q '^REJECTED' "$OUT/submit-verify.txt"
