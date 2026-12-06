# macq: name=example-bench
# macq: repo=~/Projects/soma/soma-repo
# macq: branch=claude/project-thread-xxxxxx
# macq: results=docs/bench/example
# macq: min_free_gib=5
# macq: timeout_min=60
# macq: swap_storm_gib=4
# macq: thread=Thread title that is waiting for these numbers
#
# Runs with cwd = repo, under bash. Write anything you want pushed into $MACQ_OUT.
# macq adds MACQ_RUN.md (time, memory, swap) and macq.log next to it.
set -euo pipefail
source .venv-fnords/bin/activate
python -c "import mlx.core as mx; print(mx.default_device())" | tee "$MACQ_OUT/RESULTS.md"
