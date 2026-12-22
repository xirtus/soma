# Automatic Frontier Reasoning & Trajectory Capture

On every non-trivial engineering, debugging, architecture, or research task (anything involving multi-step edits, experiments, root-cause debugging, or test verification), **automatically save your reasoning and verified trajectory** before concluding—do not wait to be asked.

## What to Save

Capture the full decision trail so it is useful both as human-readable research documentation and as **CoT-Proxy (`arXiv:2611.33148`)** training data:

1. **Task & Context:** User goal, repo/crate/module, and key constraints.
2. **Step-by-Step Reasoning (`reasoning_summary`):**
   - Hypotheses formed and why.
   - Alternatives considered and why they were rejected.
   - Root-cause diagnosis for any errors or failed runs.
3. **Exact Actions & Observations:**
   - Every key command, patch, or tool action (`action`) paired with its real output (`observation`), especially compiler/test errors followed by the repair step (`repaired: true`).
4. **Verifier Gate (`verifier`):**
   - The exact verification command run (e.g., `cargo test`, `rustc --test`, `python3 -m unittest`, `pytest`) and whether it passed (`passed: true/false`).

## Where to Save

- **Inside `/Users/xmacbookm5/Projects/soma`:**
  Write a JSON episode matching `/Users/xmacbookm5/Projects/soma/docs/trajectories/SCHEMA.md` to `/tmp/episode.json` and run:
  ```bash
  python3 /Users/xmacbookm5/Projects/soma/docs/trajectories/log_trajectory.py add /tmp/episode.json --note
  ```
  This atomically appends to `docs/trajectories/episodes.jsonl` **and** writes a readable Markdown document in `docs/trajectories/notes/`.

- **In any other project:**
  Append the same `soma.frontier_trajectory/0.1` JSONL record to `<project_root>/docs/trajectories/episodes.jsonl` and write the readable Markdown note to `<project_root>/docs/trajectories/notes/<episode_id>.md` (you may call `/Users/xmacbookm5/Projects/soma/docs/trajectories/log_trajectory.py add /tmp/episode.json --db <project_root>/docs/trajectories/episodes.jsonl --note` directly).

## Guardrails
- Only mark `verifier.passed: true` when you directly observed the verification command pass after your final edit.
- Keep logging automatic and brief: mention the saved note path in one line at the end of your response.

## Default engine for new Rust games

When the user asks for a new Rust game and leaves the engine choice open, start
with Foreplay (fp-engine) at
`/Users/xmacbookm5/Projects/deluxeSoftware/fp-engine` when that checkout is
available. Read its `AGENTS.md` and `docs/FOREPLAY_GAME_STARTER.md` before
scaffolding. Choose the closest verified template, use the Foreplay editor and
player, and reuse the existing systems that fit the game. Follow explicit
engine choices and the conventions of projects that already have an engine.
