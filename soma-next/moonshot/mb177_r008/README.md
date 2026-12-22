# MB177 r008 · Catalog abstention

This experiment asks which rejection distinction helps a frozen multilingual product lookup. Every scoring prompt includes the same English catalog of eight products or eight colors and two rejection labels. The control distinguishes missing from unlisted or multiple. The intervention distinguishes multiple from missing or unlisted. Both see the same direct and shuffled orders. The second order moves every choice to a different letter. The sum of the two inverse-permuted next-token logits selects each field independently. Either rejection returns no row.

The worker verifies the 13 payload SHA-256 hashes from the pinned 14B checkpoint before loading. Only worker.py and public.json go to the GPU. The latter is a shuffled list of 672 product queries stripped of store keys. The worker never receives store identities, value tables, language tags, translated labels, the generator or answers. Its LOCAL hashes commit the local generator and scorer. Each raw score block preserves request order, direct view then permuted view, product then color, letters A through J. The two prompts alternate first position by block. Timings include prompt construction, tokenization, model scoring, device synchronization and copying logits. They exclude local store parsing, final joins and writes. The CPU timings include parsing and joins on a different machine. No direct serving speed comparison is intended.

## Frozen panel and decision

A new product and color family replaces the previous measurement and location family. The simulated store index consists of 256 keys, each with 64 products by color, and 16,384 distinct shuffled integer values. Six translated templates each cover all 64 combinations. For each product two colors use descriptive aliases. These are correlated translations and combinations. The arithmetic counts are descriptive. They do not establish independent population-level confidence.

The offline verifier checks all 768 rows. These include 384 positives, 288 semantic rejections and 96 invalid or ambiguous keys handled identically on CPU before GPU scoring. The exact primary gate is frozen in score.py. It requires all of the following.

- At least 346 positives and 52 per language
- At least 44 of 48 rejects for each of six kinds and 96 of 96 key rejects
- At least 24 net semantic gains over control, positive net semantic gains in four languages and no more than four net positive losses
- At least 32 net gains against the multilingual dictionary and each index within 128 KiB

The six-language canonical CPU dictionary knows the two fields and all canonical terms. It solves 672 of 768 including every negative. Its 96 errors are all descriptive product names. The test-aware expanded dictionary solves 768, a useful ceiling when phrases can be enumerated. The remaining question is whether a model with English labels alone handles unfamiliar product wording without compromising rejection. Known lexicons favor a direct lookup. The index sizes exclude code, tokenizer, model, and runtime objects.

## Reproduction

From repository root with a selected session and unused job name, after CPU checks, the authorized operator can submit the frozen bundle.

```sh
R=soma-next/moonshot/mb177_r008
(cd "$R" && python3 -B -m unittest -v test_catalog)
python3 -B a100-forge/lane_ctl.py -s "$SESSION" --timeout 1200 --root "$R" --asset public.json submit "$JOB" worker.py --seed 177008
```

Once the result and receipt are archived locally, use the following command. It creates scored.json once, retaining the hashes and case-level decisions.

```sh
python3 -B "$R/score.py" "soma-next/moonshot/colab_20261214/$JOB"
```

The local replay checks recorded prompts by hash, all per-case label logits, order inversion, payload, lookups and gates. It cannot independently recompute GPU logits, tokenizer lengths or hardware timing.
