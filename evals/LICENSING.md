# Licensing of evals/ and data/

Two kinds of thing live here, and they are licensed separately.

| Path | What | Licence |
| --- | --- | --- |
| `evals/soma_evals/`, `evals/soma-eval`, `evals/tests/`, `data/*.py` | The runner, verifiers, generators and harvesters. Written for this repository; contains no SexOS code. | Apache-2.0 |
| `evals/tasks/public/struct-layout-*`, `evals/tasks/public/frame-*` | Tasks produced by the generators. | CC0-1.0 |
| Every other directory in `evals/tasks/public/` | Tasks harvested from https://github.com/xirtus/Sex. They contain SexOS source code. | GPL-3.0-only, except tasks whose `task.toml` says `GPL-2.0-or-later OR MIT` |
| `data/candidates/*.jsonl`, `data/eval_holdout.tsv` | Commit ids and commit subjects only, no source code. | Apache-2.0 |

The licence of each task is the `license` field under `[source]` in its `task.toml`, which also names
the exact commit it came from.

The runner never links against or includes task code: it copies a task's files into a temporary
directory and runs `cargo` on them as a separate program. The Apache-2.0 code is complete and usable
without the GPL tasks (point `--suite-dir` at any other task directory), and the GPL tasks are plain
data in their own folder.

Licence texts: [`LICENSE`](LICENSE) (Apache-2.0, for the runner and harvesters),
[`tasks/LICENSE-GPL-3.0.txt`](tasks/LICENSE-GPL-3.0.txt) and
[`tasks/LICENSE-CC0-1.0.txt`](tasks/LICENSE-CC0-1.0.txt). Tasks marked `GPL-2.0-or-later OR MIT`
can be used under the GPL text here ("or later"); for the MIT option see the SexOS repository.
