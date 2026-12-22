# SQL routing preflight

[Protocol](PROTOCOL.md) · [CPU evidence](controls.json) · [Fixture identity](screen.json) · [Local registration](registration.json)

The new panel has 64 authored request-to-report associations in eight catalogs. Each contains eight fixed SQLite queries returning scalar integers. None of the source code or requests came from the earlier Python and Rust routing panels. Other local projects have used SQL generation. Broad operations such as counting changes and links are common across languages. The new problem is identifying a report among near neighbors on the same schema, rather than generating freeform SQL. The semantic domains and fixtures are synthetic, with no claim of pretraining independence.

The [catalog](catalog.py) includes independent Python calculations. All 8,704 values agreed across the 64 public illustrations and 1,024 separate hidden databases. Every candidate had a distinct vector within its own catalog on those hidden inputs. Each illustration deliberately leaves multiple matches. There are 23 two-way, 24 three-way and 17 four-way collisions. This construction selects ambiguity without model predictions, logits or timing. The goal still requires interpreting the request correctly. Finite signatures cannot prove general query equivalence. SQL is restricted to these authored statements on an ephemeral, read-only-after-setup SQLite connection.

## CPU controls

Each baseline receives the model's public evidence and eliminates candidates disagreeing with the illustrated result before ranking. The primary stronger control also uses that the four simultaneous requests have distinct intended targets. This is a favorable structural prior for the CPU. Matching uses complete enumeration over eligible assignments within the release. The eight-request sensitivity makes the same assumption over the full catalog and has access to future requests, so it is excluded from the ready-cohort gate.

|Control|Single|Four together|Eight with lookahead|
|---|---:|---:|---:|
|Execution and first surviving letter|25|33|39|
|Literal BM25|26|30|36|
|Normalized words, SQL operators and bigrams|41|42|49|
|Character trigram cosine|36|34|43|
|Fixed reciprocal rank fusion|38|40|50|

The strongest ready result leaves 22 requests of headroom. At least 50/64 are required in each repeat. CPU time includes creation and filling of miniature tables per request, all candidate executions and ranking. The saved controls include separate measured wall times for running the collection of rankings in each mode. They do not isolate one optimized solver. A manually maintained intent-to-query lookup would be preferable if these exact tickets recur.

## Interpretation and commands

One bounded A100 trial is justified as a transfer and parity check. The eight prefix lengths in tokens are 242, 307, 289, 272, 222, 279, 283 and 399. Six are eligible for the unchanged width-four, 256-token admission rule. The two short sessions run plain under both policies. The frozen seven-session win criterion thus requires at least one timing win between identical plain paths. Treat it as a noisy secondary limitation even if it passes. The scorer records eligible wins separately and retains the full gate. No threshold, input padding or example was adjusted for this fact.

From the repository root

```sh
R=soma-next/moonshot/mb058_r012
uv run --offline --no-project --python 3.13 --with tokenizers python -B "$R/score.py"
(cd "$R" && uv run --offline --no-project --python 3.13 --with tokenizers python -B -m unittest -v test_prefill)
```

For an authorized trial only, the complete transfer closure is worker.py and public.json. Do not send any local scorer, registration, control, assignment or truth data.

```sh
python3 -B a100-forge/lane_ctl.py -s "$SESSION" --timeout 900 --root "$R" --asset public.json submit "$JOB" worker.py --seed 58012
uv run --offline --no-project --python 3.13 --with tokenizers python -B "$R/score.py" "soma-next/moonshot/colab_20261214/$JOB"
```

The local scorer verifies archive linkage, fixture bytes, all token seams and positions, checkpoint, order, clocks, memory and logit comparisons. It records charged retry durations and first-release time. The regression and new panel results cannot be pooled. Even a passing panel provides no independent correction evidence unless the same raw wrong decision becomes correct after charged replay in both repeats. No promotion.
