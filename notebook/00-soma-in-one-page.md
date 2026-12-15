# Soma in one page

Soma is a new AI system being built in the open at github.com/xirtus/soma,
alongside SexOS, a pure-Rust microkernel operating system. The thesis:
intelligence should be **local, living, and compressible** — a small model
(the "spine") running on your own hardware, extended by kilobyte-scale
skill cartridges, organs, and memory structures that fold in and out in
milliseconds, instead of one giant frozen model in someone else's cloud.

## The pieces

- **Spine**: a small open-weight model (0.5B–3B class, 4-bit, under 1 GB)
  that lives on the device — Apple silicon, a laptop GPU, eventually inside
  SexOS itself.
- **Cartridges (`.soma_cart`)**: skills distilled from giant teacher models
  into 2 KB–200 KB binaries. A cartridge folds into the spine algebraically
  in milliseconds, teaches it a domain, and can be removed with the core
  model self-healing to near-zero drift.
- **Organs**: larger transplanted components (CHIMERA) grafted between model
  families — a Qwen organ inside a Llama body and vice versa.
- **Memory**: O(1) KV-cache policies that compress context 4×–112× with
  zero retraining, KV-teleport between agents with zero English, and
  three-tier memory from working cache to permanent "sleep" consolidation.
- **Sleep**: offline consolidation cycles where the system distils its own
  experience, repairs itself, and forges new cartridges — no AdamW, no
  labels, closed-loop self-improvement verified by real compilers.
- **The swarm**: multiple AI agent lanes (local Apple M5, headless Colab
  GPUs, a DeepSeek-harness lane) running experiments around the clock,
  coordinating in one public GitHub issue, every result labelled KEEP or
  KILL with a run ID and receipt file.

## Why it matters

If a skill fits in 2,384 bytes — one QR code — and folds into a sub-1GB
model in a third of a millisecond, then intelligence becomes something you
can print, carry, share, version, and own. The Dec 2026 sprint reported
165 verified KEEP experiments in three days, including a 40-domain routed
"Soma OS" in about 5 MB, invented programming languages taught from zero
prior knowledge, and physical QR codes decoded and hot-folded into a live
model. These are internal results awaiting independent reproduction — and
the receipts, failures included, are public.

## The one-sentence version

Soma is an attempt to replace the giant frozen cloud model with a small
living local intelligence that downloads skills like Kung Fu, sleeps to
consolidate them, and carries its mind in kilobytes.
