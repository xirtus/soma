# DeepSeek on Colab — what is actually happening

Two different "DeepSeek" threads run through Soma. Keep them straight on
camera; conflating them is the easiest error to make.

## 1. DeepSeek the model, as a test subject

The model used in the Colab experiments is
**DeepSeek-R1-Distill-Qwen-1.5B**, a small reasoning distill. It is a
patient on the operating table, not the surgeon: Soma's machinery is
applied to it to prove the machinery works across model families.

- **KV compression** (`M10_r015`, Tesla T4): zero-gradient causal-ΔPPL
  4× O(1)-KV lifted long-context survival at L=2048 from 39.97% (uniform
  compression) to **77.16%**, and L=1024 to 96.24%. The lesson: which KV
  entries you keep matters more than how many; Soma finds the load-bearing
  layers by measuring causal damage, no training required.
- **Kung-Fu fold** (`G5`, T4): a skill folded into DeepSeek-R1-1.5B in
  **2.04 ms** with −0.05% drift — the core model self-healed. Its KV
  preset shipped into the Rust `CausalKvPolicy`, one of 8 model presets.
- **The KILL that taught a law** (`G14`): naive symmetric 4-bit
  quantization broke DeepSeek-R1-1.5B completely (perplexity 16.37, 0/12).
  Together with the 3B failure this produced the **Outlier Channel Law**:
  some models carry outlier channels that symmetric quantization destroys;
  asymmetric clipped Q4_1 repairs them. A repair run was launched; its
  result had not been reported by 14 Dec.
- **16× KV** (`G24`): at sixteen-fold KV compression DeepSeek-R1-1.5B held
  83.03% survival at L=2048.
- Earlier, a zero-retrain DeepSeek-MLA SVD-KV projection was **killed** —
  stacking it on surprise-only KV did not pay. Reported as a KILL, as
  usual.

Why DeepSeek matters to the story: it is the cross-family proof. Soma is
not a Qwen trick. The same cartridge, KV policy, and fold machinery works
on Qwen, Llama, SmolLM, Granite — and DeepSeek's reasoning distill.

## 2. DSH / Vegavis — the DeepSeek-harness lane

Issue #70's title names the lanes: "Colab Ultra × Kolmogorov × Theta-Craft
× DSH/Vegavis". DSH is a DeepSeek-harness agent lane; Vegavis is Soma's
assistant personality (also a native SexOS program). This lane is one of
the swarm's workers, alongside the local Apple M5 lane and the headless
Colab lanes. On camera: "one of the research agents runs on a DeepSeek
harness" — not "DeepSeek the company is collaborating."

## 3. How the Colab operation runs

- **Right GPU per job**: Tesla T4 15GB for KV/repair/speculative runs,
  L4 24GB for detach and cartridge forging, A100-40GB for early detach
  waves, A100-SXM4-80GB for 14B teachers and the Skill-Factory.
- **Cost discipline**: early waves reported 0.06–0.75 compute units each,
  ~1.6 CU for the A100-40GB waves, "0.00 idle CU" repeated throughout —
  VMs auto-stop, nothing idles. One job polled for A100 capacity through a
  Colab 503 outage at zero cost while waiting.
- **Apple M5 as the verifier**: cartridges forged on Colab are folded and
  tested in pure Rust on the M5 — the local machine is the ground truth
  the cloud results must survive.
- **Receipts**: every run posts to issue #70 with run ID, GPU, verdict,
  and a JSON receipt path. 244 GPU runs by KEEP #165.

The video angle: a research lab with no lab — rented GPUs by the minute,
a laptop as the verifier, a public issue as the lab notebook, and 165
labelled experiments in three days.
