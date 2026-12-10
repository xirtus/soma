# Agents Trace & Commit Trailer Template

Drop-in compact protocol for `AGENTS.md` / `CLAUDE.md` so agent sessions and git history emit machine-harvestable invariants and hard negatives for `soma-runtime` (`distill_harvester` / `soma-distill`) with minimal token overhead.

## Ready-to-Copy `AGENTS.md` / `CLAUDE.md` Rule Block

```markdown
## Decision Trace & Counterfactual Repair Protocol

1. Before editing code or state, emit a compact `<trace>` block:

<trace>
goal: Single-line target behavior or invariant.
constraints: Boundedness, ABI, or domain invariants that must hold.
rejected: Alternative approach discarded and why (emits a hard negative).
verify: Isolated check command (e.g., cargo test -p soma-runtime).
</trace>

Include `plan: <minimal verified snippet>` when emitting a standalone implementation trace.

2. Whenever verification fails and you fix it, immediately emit a self-closing `<repair />` tag (include `error="..."` when a diagnostic line is available):

<repair error="diagnostic signature" cause="minimal root cause" fix="verified atomic repair code" />

3. On every `fix:` or invariant-bearing commit, include git trailers in the commit message body:

Invariant: Explicit boundedness, layout, or domain invariant enforced by this change
Rejected: Discarded approach or broken alternative (preserved as a hard negative)
Root-Cause: Minimal explanation of the prior failure mode
Verify: Command executed to verify the change
```

## Optional `.githooks/commit-msg` Hook

Enforce or remind contributors to attach `Invariant:` and `Verify:` trailers on `fix:` / `feat:` commits (while skipping merge, revert, and squash/fixup commits):

```sh
#!/bin/sh
set -eu

msg_file="$1"
subject="$(head -n 1 "$msg_file")"

case "$subject" in
  Merge\ *|Revert\ *|fixup!*) exit 0 ;;
esac

case "$subject" in
  fix:*|fix\(*|*bugfix*|feat:*|feat\(*)
    if ! grep -qiE '^(Invariant|Root-Cause):[[:space:]]+.+' "$msg_file"; then
      echo "commit-msg: add an 'Invariant:' or 'Root-Cause:' trailer for bounded distillation." >&2
      exit 1
    fi
    if ! grep -qiE '^Verify:[[:space:]]+.+' "$msg_file"; then
      echo "commit-msg: add a 'Verify:' trailer recording the check command." >&2
      exit 1
    fi
    ;;
esac
```

Enable locally with atomic hook path configuration:

```sh
chmod +x .githooks/commit-msg
git config core.hooksPath .githooks
```

## Run `soma-distill`

Harvest compact `<trace>` / `<repair />` session logs and git commit trailers (`Invariant:`, `Rejected:`, `Root-Cause:`, `Verify:`) into domain cartridges:

```sh
# Distill a transcript file or directory of transcripts
soma-distill --source ./session.log --verifier cargo --organ egm_rust_systems --out ./distill_out

# Distill directly from a git repository containing fix commits and trailer-tagged commits
soma-distill --source . --verifier cargo --organ egm_rust_systems --out ./distill_out
```
