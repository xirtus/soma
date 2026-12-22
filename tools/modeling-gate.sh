#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Portable tests use the same Python interpreter as pip or the notebook kernel.
set -euo pipefail
cd "$(dirname "$0")/.."
py="${PYTHON:-python3}"
export PYTHONPATH="$PWD/packages/soma-contract:$PWD/packages/soma-harness:$PWD/evals:$PWD/egm:$PWD/packages/mlx-recover/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1
case "${1:-portable}" in
    portable) ;;
    metal)
        command -v cargo >/dev/null
        "$py" - <<'PY'
import mlx.core as mx
import mlx_lm
if not mx.metal.is_available() or mx.default_device() != mx.gpu:
    raise SystemExit("Metal GPU required")
print("Metal", mx.default_device())
PY
        cargo test --locked -p soma-core --features std
        SOMA_REQUIRE_CARGO=1 "$py" -m pytest -q packages/soma-harness/tests/test_parity.py
        "$py" -m pytest -q packages/mlx-recover/tests/test_{e2e_tiny,eval_gate}.py
        ;;
    *) echo "usage: $0 [portable|metal]" >&2; exit 2 ;;
esac
"$py" -m pytest -q packages/soma-contract/tests \
    packages/soma-harness/tests/test_{adversarial_eval,bundle,parts,code_world,polyamour}.py \
    packages/soma-harness/tests/test_parity.py::test_python_still_answers_as_the_vectors_say
