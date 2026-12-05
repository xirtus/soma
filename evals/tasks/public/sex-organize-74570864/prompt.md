Files now live in per-person homes, `/Home/<handle>/...`, but `ingress` and `destination_allowed` in
`src/lib.rs` only know the old root-level spellings (`/Inbox/...`, `/Documents/...`).

A home path is `/Home/<handle>/rest` where `<handle>` is not empty, does not start with `.`, and is
followed by `/`. For a home path, apply the rules to `/rest`. Any other path is judged as it is today.

`ingress`:
- `/Home/andreas/Inbox/a.pdf` and `/Home/andreas/Downloads/a` are ingress, like `/Inbox/a.pdf` is.
- `/Home/andreas/Documents/a.pdf` is not. `/Home/Inbox/a.pdf` is not (it is not a home path).

`destination_allowed`:
- `/Home/andreas/Documents/Taxes` is allowed.
- Inside a home, a first folder named `Dresser` or `Apps` is never a destination
  (`/Home/andreas/Dresser/moan` is refused).
- The top-level folders `Home`, `Apps`, `System`, `Machine` and `Drives` are never destinations, in
  addition to the ones refused today. So `/Machine/Settings` and `/Home/andreas` are refused.
- Everything refused today stays refused after the home is stripped (`/Home/andreas/Inbox`).
- The 200-byte limit applies to the whole path as given.

Change only: `src/lib.rs`.
