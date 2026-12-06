#!/usr/bin/env bash
# Python vs Rust parity for the distillery's local MLX teacher, on a tiny random Qwen3 (CPU is fine).
# Both CLIs run `distillery craft` (greedy) and `distillery handbook --ask` (temperature 0.8, seeded)
# against the same local weights, with and without a chat template, then ask seeded samples directly;
# every output must be identical.
# Needs: pip install -e packages/soma-contract -e "packages/mlx-recover[soma]" plus mlx, mlx-lm,
# tokenizers, transformers; and the `mlx` feature (on Linux: apt install libopenblas-dev liblapack-dev liblapacke-dev cmake).
# Usage: scripts/distillery_teacher_parity.sh [workdir]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../../.." && pwd)
W=${1:-/tmp/fnords-distillery-parity}; rm -rf "$W"; mkdir -p "$W"
PY=${PYTHON:-python3}
cargo build -q --release --manifest-path "$HERE/../Cargo.toml" --features mlx --bin fnords --example mlx_teacher
"$PY" - "$W" "$ROOT" <<'PY'
import json, pathlib, shutil, sys
w, root = pathlib.Path(sys.argv[1]), sys.argv[2]
sys.path.insert(0, f"{root}/packages/mlx-recover/tests")
from conftest import build_tiny_model
build_tiny_model(w / "plain", {"model_type": "qwen3", "hidden_size": 64, "num_hidden_layers": 3,
    "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
    "rms_norm_eps": 1e-6, "vocab_size": 128, "rope_theta": 1e6, "tie_word_embeddings": True,
    "max_position_embeddings": 256, "eos_token_id": 1})
shutil.copytree(w / "plain", w / "chat")
cfg = json.loads((w / "chat/tokenizer_config.json").read_text())
cfg["chat_template"] = ("{% for m in messages %}{% if m['role'] == 'system' %}w1 {{ m['content'].strip() }} w9\n"
    "{% else %}w2 {{ m['content'] }} w9\n{% endif %}{% endfor %}{% if add_generation_prompt %}w3{% endif %}")
(w / "chat/tokenizer_config.json").write_text(json.dumps(cfg))
(w / "teachers.toml").write_text("".join(
    f'[teacher.{n}]\nhf_repo = "local/tiny"\nlicense = "MIT"\nlocal_path = "{w}/{n}"\n' for n in ("plain", "chat")))
(w / "prompts.jsonl").write_text("".join(json.dumps({"prompt": f"w{i} w{i + 7} w{3 * i % 50}"}) + "\n" for i in range(6)))
(w / "replay.jsonl").write_text("".join(json.dumps({"messages": [{"role": "user", "content": f"old {i}"}, {"role": "assistant", "content": "ok"}]}) + "\n" for i in range(8)))
(w / "questions.tsv").write_text("".join(f"q.k{i}\tw{i} w{i + 20} w4\n" for i in range(4)))
PY
for T in plain chat; do
  for side in py rs; do
    if [ $side = py ]; then CLI=("$PY" -m mlx_recover.cli); else CLI=("$ROOT/target/release/fnords"); fi
    mkdir -p "$W/$side-$T"
    (cd "$W/$side-$T" && "${CLI[@]}" distillery craft --teachers ../teachers.toml --teacher $T --mode off_policy_replay \
        --prompts ../prompts.jsonl --replay ../replay.jsonl --out craft > craft.log 2>&1)
    (cd "$W/$side-$T" && "${CLI[@]}" distillery handbook --teachers ../teachers.toml --teacher $T --ask ../questions.tsv \
        --samples 3 --min-level consistent --license MIT --out h.handbook > handbook.log 2>&1 || true)
  done
  cmp "$W/py-$T/craft/train.jsonl" "$W/rs-$T/craft/train.jsonl"
  cmp "$W/py-$T/craft/distill.json" "$W/rs-$T/craft/distill.json"
  if [ -f "$W/py-$T/h.handbook.rejected.json" ] || [ -f "$W/rs-$T/h.handbook.rejected.json" ]; then
    cmp "$W/py-$T/h.handbook.rejected.json" "$W/rs-$T/h.handbook.rejected.json"
    cmp "$W/py-$T/h.handbook/facts.json" "$W/rs-$T/h.handbook/facts.json"
    cmp "$W/py-$T/h.handbook/evidence.json" "$W/rs-$T/h.handbook/evidence.json"
  else
    diff <(tail -1 "$W/py-$T/handbook.log") <(tail -1 "$W/rs-$T/handbook.log")
  fi
  # Seeded sampling (what --ask does): the same answers, sample for sample.
  "$PY" - "$W" $T > "$W/py-$T/sampled.json" <<'PY'
import json, sys
from mlx_recover.distillery.teacher import connect, load_teachers
t = connect(load_teachers(f"{sys.argv[1]}/teachers.toml")[sys.argv[2]])
t.max_tokens = 24
print(json.dumps([t.ask(p, system="w7 w8", temperature=0.8, seed=i) for p in ("w1 w2 w3", "w40 w41") for i in range(4)]))
PY
  FNORDS_TEACHER_MAX_TOKENS=24 "$ROOT/target/release/examples/mlx_teacher" "$W/teachers.toml" $T 0.8 4 "w1 w2 w3" "w40 w41" > "$W/rs-$T/sampled.json"
  cmp "$W/py-$T/sampled.json" "$W/rs-$T/sampled.json"
  echo "$T: craft dataset identical ($(wc -l < "$W/rs-$T/craft/train.jsonl") rows, $(wc -c < "$W/rs-$T/craft/train.jsonl") bytes); handbook --ask outcome identical; 8 seeded samples at temperature 0.8 identical"
done
