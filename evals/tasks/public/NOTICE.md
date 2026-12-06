# Licences of the public tasks

This folder is licensed apart from the rest of the repository. See `evals/LICENSING.md`.

Each task names its source and licence in `task.toml` under `[source]`.

- Tasks harvested from https://github.com/xirtus/Sex contain code from that repository and stay under
  its licence: **GPL-3.0-only**, or **GPL-2.0-or-later OR MIT** where the task's `task.toml` says so
  (driver-facing crates). `source.commit` gives the exact origin.
- Generated tasks (`struct-layout-*`, `frame-*`) are CC0-1.0.
