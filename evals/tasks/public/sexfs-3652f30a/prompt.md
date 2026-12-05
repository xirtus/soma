After a write that was cut short, a directory entry can survive while the inode it names does not
(a dangling name). In `src/lib.rs` such a name is stuck:

- `open` reports `Error::NotFound`, correctly;
- `create` at the same path fails with `Error::Exists`;
- `remove_path` fails too, because it tries to read the missing inode.

Expected:

- `create` over a dangling name succeeds: the stale entry is dropped and a new object with a new id is
  created under that name.
- `remove_path` on a dangling name succeeds: it frees any blocks still stored under the old id and
  drops the entry. Afterwards `open` reports `Error::NotFound`.

Names whose object exists behave exactly as before (`create` still returns `Error::Exists`).

Change only: `src/lib.rs`.
