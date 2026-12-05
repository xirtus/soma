# Record formats, v1

JSON Lines, one record per line, UTF-8.

## `soma.data.candidate/v1` (from `harvest_git.py`)

One (commit, crate) pair that looks like an eval task.

| Field | Meaning |
| --- | --- |
| `repo` | Public name of the repository, e.g. `xirtus/Sex`. |
| `commit`, `parent` | The fix and the commit before it (full hashes). |
| `date`, `subject`, `body` | Commit metadata. `body` is empty when the commit also touched other crates. |
| `crate` | Crate directory inside the repo. It has no dependencies and no build script at both commits. |
| `editable` | Source files whose non-test code changed, relative to the crate. |
| `test_files` | Files under `tests/` added or changed by the commit. |
| `inline_tests` | True if a `#[cfg(test)]` module changed. |
| `code_lines` | Added plus removed non-test lines. |
| `adds_api` | True if the change adds a function, type or constant. Tests may then need names the prompt must give. |
| `focused` | True if the commit touched nothing outside this crate. |
| `fixish` | True if the subject reads like a bug fix. |
| `score` | 0 to 7, higher is a better task candidate: described bug, one place, no new names to guess. |

## `soma.data.example/v1` (from `synth_re.py`)

One supervised chat example.

| Field | Meaning |
| --- | --- |
| `messages` | `system`, `user`, `assistant`, in the exact prompt format the eval runner uses. |
| `meta.origin` | `generator` today. |
| `meta.family`, `meta.seed` | Which generator and seed made it. |
| `meta.license` | Licence of the example. |
