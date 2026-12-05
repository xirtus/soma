# data

Harvesters that feed the eval suite, and later the training loop. Nothing here trains anything.

| File | What it does |
| --- | --- |
| `harvest_git.py` | Reads a git history and lists small, test-backed fixes in Rust crates that build alone. Output: candidates for eval tasks. Reads git objects only; runs no code from the repository. |
| `synth_re.py` | Writes synthetic reverse-engineering and protocol training examples from the eval suite's seeded generators, skipping every seed the public evals use. |
| `candidates/sex.jsonl` | The 49 candidates found in `xirtus/Sex` (5,680 commits). |
| `eval_holdout.tsv` | Every commit and generator seed the public eval suite is built from. |
| `schema_v1.md` | The two record formats. |

## The one rule

**Anything listed in `eval_holdout.tsv` must never become training data.** A harvester that turns
commits into training examples has to skip those commits (and it is wise to skip the whole crate
history around them). Otherwise the nightly LoRA loop trains on its own gate, scores go up, and
nothing got better. Regenerate the file whenever tasks are added:

```
evals/soma-eval holdout > data/eval_holdout.tsv
```

Hidden-split tasks cannot be listed here, by design. The hub protects those by building each rotation
from commits newer than the submissions it scores.
