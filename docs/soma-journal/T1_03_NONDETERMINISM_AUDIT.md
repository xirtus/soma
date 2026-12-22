# T1-03 nondeterminism audit — Wave-338 sampling is unseeded

- `experiment_wave338_soma_v412_ternary_44skill.py`: **0** `manual_seed` calls.
  Stage1 `generate(do_sample=True, temperature=0.55, top_p=0.92, num_return_sequences=3)`
  is therefore an unseeded sampler; Stage2 sampling also unseeded.
- `experiment_t1_02r_roster_v2.py`: has per-attempt `torch.manual_seed(seed)` +
  `torch.cuda.manual_seed_all(seed)` (its T1-02R results use fixed seeds).
- Observed variation vs recorded 427 (355+72):
  - postpatch no-erratum 426 (354+72): 21/44 Stage1 arm counts changed, 12 total-breakdown arms.
  - corrected benchmark 423 (353+70): 20 Stage1 arms changed, 14 total-breakdown arms.
- Therefore 427 / 426 / 423 are not controlled comparisons; deltas of ±1–4 are
  within run-level noise. Need a seeded evaluation copy before drawing any
  causal conclusion from verifier/errata changes.
