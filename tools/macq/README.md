# macq: one heavy job at a time on a small Mac

The 16 GB MacBook is shared by many threads. Two model runs at once means swap,
skewed numbers and sometimes a frozen machine. `macq` runs heavy jobs strictly
one after another, starts each only when there is enough free memory, kills a
job whose swap balloons, and commits each job's results to the docs folder of
the PR branch that asked for them. Everything is on disk under `~/.macq`, and a
launchd agent restarts the worker at login, so the queue survives reboots.

Stdlib Python only; works with the macOS system `/usr/bin/python3`.

## Set up once

```sh
cd ~/Projects/soma/soma-repo && git fetch origin && git checkout origin/main -- tools/macq   # or any branch with it
ln -sf "$PWD/tools/macq/macq" /usr/local/bin/macq   # optional
tools/macq/macq install      # launchd agent: starts now and at every login
tools/macq/macq status
```

`git push` from the worker uses your normal credentials (osxkeychain helper or
`gh auth setup-git`). SSH remotes need a key the login session can use.

## A job

A job is a bash script with `# macq:` header lines (see `examples/`):

| key | default | meaning |
|---|---|---|
| `name` | file name | job name, also the default results folder |
| `repo` | none | git checkout to run in and push from (`~` ok) |
| `branch` | none | PR branch that receives the results; empty = keep locally |
| `results` | `docs/macq/<name>` | folder in the repo for the results |
| `min_free_gib` | 5 | wait until this much memory is free; if other jobs are pending, step aside after 30 min and retry 30 min later (`MACQ_DEFER_AFTER_MIN`, `MACQ_DEFER_FOR_MIN`) |
| `timeout_min` | 180 | kill after this long |
| `swap_storm_gib` | 4 | kill if swap use grows by this much during the run |
| `thread` | | who is waiting for it (goes into the summary) |
| `scratch` | | a folder or file to delete once results are pushed; repeat the line for more |

The job runs with `cwd=repo` and `$MACQ_OUT` pointing at an empty folder.
Whatever it writes there is committed to `<branch>:<results>/` together with
`MACQ_RUN.md` (result, duration, free memory, peak RSS, swap growth) and
`macq.log` (the last 2 MB of output). Failed runs are pushed too, marked FAILED,
so the waiting thread learns what happened. Only the results folder is
committed; macq uses a throwaway worktree and never touches your checkout.
`HF_HUB_OFFLINE=1` is set by default: jobs use only models already on disk.

## Keeping the disk clear

The Mac's disk is small, so every job cleans up after itself. Once its results
are pushed, macq deletes the job's local copy of `$MACQ_OUT`, every path named
in a `scratch=` header (run folders, stage weights, extra worktrees), and prunes
stale worktrees. If the push fails, nothing is deleted. Put intermediate files
under a scratch path, never inside a checkout.

`macq clean PATH ...` queues a cleanup job. The worker deletes the paths under
its own permissions, so nobody has to delete by hand, and cleanup jobs run even
while the queue is paused (the usual reason for a pause is a full disk). Only
these may be deleted: paths strictly inside `~/Projects/soma/fnords-runs`,
`~/.cache/huggingface/hub`, `~/.macq/out`, `~/.macq/wt`, `$TMPDIR`, `/tmp` or
`/var/folders`, plus roots listed one per line in `~/.macq/clean-roots`, and
linked git worktrees under the home folder (a worktree with uncommitted changes
needs `--force`). Main checkouts and the roots themselves are always refused.
`macq status` shows how much each job freed.

## Commands

```
macq add JOB.sh [--front]   queue a job (front = before normal jobs)
macq status                 free memory, worker, every job and its state
macq log ID                 tail of a job's output (ID can be part of the name)
macq cancel ID | retry ID
macq pause [--off]          finish the current job, start nothing new
macq clean PATH ... [--front] [--force]   queue deletion of leftovers (runs while paused)
macq lock -- CMD ...        run an ad hoc command under the same lock and memory gate
macq mem                    free memory and swap right now
macq run [--once]           the worker loop (launchd runs this for you)
macq install | uninstall    launchd agent
```

Sessions that work on the Mac directly should wrap heavy commands in
`macq lock -- ...` so they never overlap with queued jobs.

## Reboots and crashes

The lock is an `flock`, so the kernel drops it when its holder dies. At start
the worker puts a job that was cut off back in the queue (at most 2 attempts),
and finishes any push that was interrupted; results wait in `~/.macq/out/` until
pushed. `caffeinate -i` keeps the Mac from idle-sleeping during a job.

## Tests

`python3 -m pytest tools/macq/tests -q` runs on Linux with fake memory and swap
readings: ordering, the memory gate, swap-storm kill, reboot recovery, failed
runs, and a push racing another commit on the same branch.
