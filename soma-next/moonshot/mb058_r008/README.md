# MB058 r008 · Retained source context

This frozen experiment asks whether a 14B code model can save measured first-token service time by retaining a small source module while routing eight different issues about that module. It exercises one recurring-context scenario. It does not estimate how often an actual deployment sees that reuse.

## Pairing and costs

- Full prefill and retained prefix are compared at request widths 1 and 4 separately. Width 1 is online. Width 4 assumes simultaneous arrivals, with no queue-delay model. Each module gets a fresh state in each arm and repeat. Every arm occurs twice in each order position across eight modules. The second repetition reverses arm order.
- All methods choose one letter A–H by the largest raw next-token logit among those eight. No free text or second token is produced. This makes the measured service time the entire decision time after tokenization. Reported startup includes checkpoint inspection, model loading and unrelated warmups separately.
- The prefix is the complete system turn through its end token. The user's entire query, example and assistant marker form the suffix. Full and retained calls have identical valid IDs, positions and attention visibility. At width four each suffix is left padded after the complete prefix, with pad slots masked. Prefix-only forwarding avoids projecting vocabulary logits that would be discarded.
- Cache creation and physical duplication at width four are timed once per module. Each request appends its suffix then removes that many tokens using a negative crop. Logical retained bytes cover 48 layers × 8 KV heads × 128 dimensions × key and value × two bytes × prefix length × width. The tensor view after cropping may still hold the last suffix's underlying storage. The worker measures physical storage separately after the last crop and allocation peaks throughout.
- The proxy tokenizer finds 2,852 distinct prefix tokens and 2,587 total suffix tokens across the eight modules. At eight requests, full recomputation consumes 25,403 non-padding token positions and retention consumes 5,439. This arithmetic does not predict wall time. A first request alone offers no token savings. The verifier reports aggregate cumulative cost after each request or microbatch to expose actual break-even.
- The frozen gate in score.py requires parity of restricted decisions for each case, repeat stability, at least 48/64 correct, at least 12 more than the stronger CPU control, ≥20% measured aggregate saving and at least seven of eight module time wins per width and repetition. The checkpoint cap is 30 billion decimal bytes. GPU peak allocation must stay within 38 GiB. Retained storage must fit 1 GiB. Joint approval requires all four width-by-repeat gates.

## Local evidence

The original Python routines are trusted local code. The CPU baseline evaluates them directly. No remotely generated or returned code runs. Each of eight bundles contains eight routines. Reference implementations independently check the 512 input draws per bundle. The final 256 draws must distinguish all eight functions by output signatures. The fixed initial 256 provide public traces where two to four candidates agree. Each question specifies the intended behavior in words and includes one ambiguous input/output example. The evidence is synthetic and shares authorship. Sibling tasks and repeats are correlated.

The CPU lexical baseline scores 9/64. Executing each candidate on the public trace and using BM25 among matches scores 23/64. Model and CPU controls face the same candidates and query information. No method can use answers from earlier questions or the hidden signatures. The score file checks hidden targets, source and worker seals, the measured checkpoint record, raw letter decisions, exact token boundaries and masks, costs and gates. Recorded logits and hardware timings cannot be independently reproduced on CPU. A fresh 14B inference run would be required to verify those measurements.

## Commands

The lane receives only worker.py and public.json. Run local tests and scoring from the repository root.

```sh
R=soma-next/moonshot/mb058_r008
(cd "$R" && uv run --offline --no-project --python 3.13 --with torch --with transformers==5.24.1 python -B -m unittest -v test_prefill)
python3 -B a100-forge/lane_ctl.py -s "$SESSION" --timeout 900 --root "$R" --asset public.json submit "$JOB" worker.py --seed 58008
uv run --offline --no-project --python 3.13 --with tokenizers python -B "$R/score.py" "soma-next/moonshot/colab_20261214/$JOB"
```
# A100 result

Run `032-mb058-r008` finished in 130.74 worker seconds. Each full and cached configuration returned the same 59 of 64 correct choices across both repeats. The CPU trace-execution and ranking baseline solved 23. Maximum absolute logit differences were 0.375 at width one and 0.125 at width four, with identical top choices.

| Width | Full prefill, seconds per correct choice | Reuse, seconds per correct choice | Reuse wins by module |
|---|---:|---:|---:|
| One | 0.07776 / 0.07777 | 0.07826 / 0.07862 | 5/8 and 5/8 |
| Four | 0.06661 / 0.06710 | 0.02738 / 0.02719 | 8/8 and 8/8 |

These are warm service costs and include building each module's cache and copying it for the batch. Checkpoint validation, loading and the warmup took about 97.30 seconds once for the worker. Peak CUDA allocation was 27.90 GiB and peak retained cache storage was 339.75 MiB. Width four saved 58.9% and 59.5% over matched full prefill. Width one missed its speed and repeat-win gates, so the combined decision is **REPAIR**. A separate run must measure what happens with fresh modules, shorter prefixes or sparse arrivals before selecting a cache policy. [Scored archive](../colab_20261214/032-mb058-r008/scored.json).
