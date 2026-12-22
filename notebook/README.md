# Soma Notebook — source pack for NotebookLM videos

This folder is a curated, self-contained source pack about **Soma**, the AI
system being built at github.com/xirtus/soma alongside the SexOS microkernel.
It exists so NotebookLM (or any video/audio generator) can make accurate
videos about the work without scraping raw issue threads.

Snapshot date: **15 December 2026**. Primary source: the multi-agent
coordination thread, soma issue #70 (198 comments by 14 Dec), plus the
Dec 12 State of the Union in `docs/press/`, the repo ROADMAP, and SexOS
integration PRs. Results are internal experiment reports with run IDs —
see `09-evidence-and-how-to-say-it.md` before scripting claims.

## How to use

1. Create a NotebookLM notebook. Upload the files for ONE video at a time
   (see `video-briefs.md` for which files feed which video), or upload all
   for a general Soma notebook.
2. Paste the matching prompt from `prompts.md` into the Video Overview /
   Audio Overview customisation box.
3. Keep the evidence framing: "internal results, receipts linked, not peer
   review." It is more credible, not less.

## Files

- `00-soma-in-one-page.md` — what Soma is, in one page. Start every video here.
- `01-progress-dec-12-to-14.md` — the last few days: 150+ experiments to
  KEEP #165, detach, cartridges, Skill-Factory, QR intelligence.
- `02-deepseek-on-colab.md` — what the DeepSeek model work on Colab actually
  was, and how the Colab GPU lanes operate.
- `03-moonshot-plans.md` — the 108-moonshot wave, wild bets, roadmap phases,
  and what happens next.
- `04-cartridges-and-qr-intelligence.md` — kilobyte skill cartridges down to
  a 2,384-byte QR code.
- `05-kung-fu-telepathy-chimera.md` — Dec 12 pillars: algebraic skill
  download, zero-English code telepathy, organ transplantation.
- `06-kv-quantization-detach.md` — KV-cache annihilation, sub-2-bit
  quantization, giant-teacher detach.
- `07-skill-factory-and-wild-bets.md` — forging skills in minutes, routed
  multi-domain Soma OS, 10-for-10 wild bets.
- `08-sexos-convergence.md` — Soma landing inside the SexOS microkernel.
- `09-evidence-and-how-to-say-it.md` — KEEP/KILL method, caveats, honest
  phrasing for every headline number.
- `10-mind-of-future-ai.md` — governance philosophy v2 + audit amendments:
  law over consent-moods, budgets, pull-only inheritance, sovereign fork.
- `11-twelve-spine-moonshots.md` — M-S1–M-S12: dethroning the frozen spine,
  iterative improvement beyond base models.
- `12-wave1-execution-plan.md` — **agents start here**: revised Wave 1 plan,
  baseline lock, gates, rules, unified roadmap.
- `governed-mechanism-draft.rs` — draft Rust trait for the five-part test.
- `video-briefs.md` — eight ready video concepts with hooks and source sets.
- `prompts.md` — copy-paste NotebookLM prompts per video.
- `sources.md` — links and receipts index.

## Updating

At the end of each sprint, add a dated progress file
(`01-progress-YYYY-MM-DD.md` style) and refresh `03-moonshot-plans.md`.
Agents: same rules as `docs/press/` — receipts, KILLs included, label
internal results, never upgrade to peer-reviewed fact.
