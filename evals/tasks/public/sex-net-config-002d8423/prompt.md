`Config::valid` in `src/lib.rs` currently requires the `dns` and `http` endpoints to be hosts on the
local link. The network now routes through the gateway, so configured endpoints may be anywhere.

New rule for `dns` and for `http`, each on its own. The address:

- must be unicast: first octet not 0, not 127, and below 224;
- must differ from `local`;
- must either lie outside the local subnet (as given by `local` and `prefix`), or, if it is inside the
  subnet, be a usable on-link host exactly as `contains` already defines it (so the subnet's network and
  broadcast addresses stay rejected).

The gateway rule does not change: it must be an on-link host and differ from `local`. Port rules, the
profile check and the word encoding (`to_words` / `from_words`) do not change.

Change only: `src/lib.rs`.
