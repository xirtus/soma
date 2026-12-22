# MB058 r009 · Four-way replication and mixed admission

Only worker.py and public.json leave the local fixture directory. The code and label hashes in worker.py commit the offline score, helper source and cases. The local oracle uses eight trusted functions per module, cross-checks each against separate reference calculations on 512 draws, and requires eight distinct output signatures on the last 256 draws. Each public example comes from the first 256, with two through four compatible functions. Repeated inputs across the two draw sets are possible. These signatures check label consistency. The model gets new source families relative to r008 and sees no prior answers. The local verifier never executes model output.

The first eight modules have 311–545 shared tokens, two releases of four requests each. The other eight have 117–180 shared tokens and one release each, with four groups of four, two groups of two and two singletons. Releases have no queue delay. The same four-arm rotation as r008 runs interleaved long and short modules. The second repetition reverses arm order. The plain baseline pads to the left of the whole request. Gap puts padding between prefix and suffix as in r008. Both recompute. Cache always retains the prefix, while admit builds the cache only for width four and at least 256 prefix tokens. Neither rule sees future release counts. Length is associated with recurrence in this deliberately mixed fixture. It cannot establish a generally optimal threshold or typical traffic.

Only one A–H decision is needed. The charged service interval covers the cache decision, prefix creation, duplication, batches, host result transfer and crop. The first-batch interval includes setup. Lifecycle adds tokenization, full checkpoint verification, model loading and shared warmup once to each policy. These are accounting estimates from the same cold initialization. They do not reflect independent restarts. The 13-file checkpoint limit is 30 billion bytes. Startup may dominate any absolute savings. Storage reports both logical prefix bytes and actual backing bytes after the final crop.

The binding preregistration is POLICY and verify in score.py. The independent repeat gate restricts its claims to the long width-four cohort. The mixed gate additionally compares the fixed admission rule on all 86 cases against plain and unconditional caching. It requires both repetitions to clear the quality, exact-choice and cost checks. The primary cost gate uses warm service time with cache build included, and the cold comparison requires a directionally lower lifecycle estimate. Report gate failures separately. Repeated timing and common translations of request formats are not independent population draws.

```sh
R=soma-next/moonshot/mb058_r009
(cd "$R" && uv run --offline --no-project --python 3.13 --with torch --with transformers==5.24.1 python -B -m unittest -v test_prefill)
python3 -B a100-forge/lane_ctl.py -s "$SESSION" --timeout 900 --root "$R" --asset public.json submit "$JOB" worker.py --seed 58009
uv run --offline --no-project --python 3.13 --with tokenizers python -B "$R/score.py" "soma-next/moonshot/colab_20261214/$JOB"
```

## A100 result

Run `034-mb058-r009` took 130.83 worker seconds. The long-cohort cache cut warm service time by 63.3% and 63.6% against plain prefill in two repeats, winning all eight modules each time. The mixed admission policy was 54.4% and 54.2% faster than plain. Cache build and fan-out are included. These reductions apply to the observed synchronized batches, with no queue-delay model.

Both strict parity gates failed. Plain and gap chose the same answer at every position. In both repeats, cache and admission changed one factor-module answer from correct to wrong. The cached route solved 55 of 64 long requests versus 56 for plain, and admission solved 77 of 86 mixed requests versus 78 for plain. The single disagreement was in the first group before any crop. The two leading plain logits tied at 19.125. Cache raised the losing option to 19.25. [Scored archive](../colab_20261214/034-mb058-r009/scored.json).
