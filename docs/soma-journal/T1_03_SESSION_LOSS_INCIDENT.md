# Session-loss and v4.12 restoration incident (post-round-60 continuation)

- The long-lived L4 session was lost mid-run (Colab 404/401). A fresh L4 was
  allocated and code/carts restored from a 9.1 MB local archive.
- **The v4.12 cascade was never downloaded to local disk.** Its inputs included
  `/tmp/rsi-sortc99-14bteacher-1p5b-gen1-r4.soma_cart` from Wave 326 (CRC
  0x52C3A1E0). The local `teacher_carts` copy has different content
  (full-file CRC 0x2144df1c). Re-running Wave 326 on the fresh session produced
  **KILL** with CRC 0x00E6FE4E, best alpha 0.65, gen1 sort_bo4 7/10 — not the
  recorded v4.12 teacher cart.
- Restored runs therefore have `bundle_mb=5.489` vs original `5.479`, and are
  **not v4.12**. Do not compare their scores to 427.
- Seeded re-runs before the loss: top-level seed 20261219 gave 421 and then
  427 with the same code/bundle (5.479) — top-level seeding did not make the
  sampling deterministic. Per-call-seeded runs after the loss (425, 428) used
  the altered restored state, so they do not settle seeding either.
- After a 2.8h idle pause the fresh session also expired; re-allocation was
  refused (L4 precondition/capacity). A stale session record alternates
  between 'not found' and IDLE in `colab status`.
- Lesson: always download the final .soma_cascade and teacher carts to durable
  local storage immediately after a KEEP run, before session loss.

Last valid v4.12 record remains **427/448 (355+72, 5.479 MB)**; no valid
post-loss comparison exists.

## Follow-up regenerate attempts (both failed)

After reacquiring another fresh L4, Wave 326 was retried twice on the restored workspace:
- retry 1: KILL, crc 0x00E6FE4E, best alpha 0.65, gen1 sort_bo4 7
- retry 2: KILL, gen1 sort_bo4 7 at alpha 0.35 (gen0 v4.7 sort_bo4 6)
Neither produced the original 0x52C3A1E0 teacher cart. The original v4.12
cascade/teacher cart is irrecoverable from current files.
