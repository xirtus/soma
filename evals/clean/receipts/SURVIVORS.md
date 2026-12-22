# Automatic mutants that survived, and why each is equivalent

A surviving mutant is a one-operator change to a reference that every test still accepts. Each one
below was read by hand and is equivalent to its reference: no input in the task's domain makes it
return a different value. None points to a hole in the tests.

## Dev split (8 survivors of 240 compiled; run on 2026-12-22)

| Task | Mutation | Why it is equivalent |
| --- | --- | --- |
| cb1-dev-07-caesar | `c as u8 - b'A'` becomes `c as u8 + b'A'` (uppercase branch) | 2 × 65 = 130 is a multiple of 26, so the result mod 26 is unchanged and no u8 overflow is possible |
| cb1-dev-20-ipv4 | first `\|\|` of the part check becomes `&&` | an empty part still passes `all(is_ascii_digit)` and then fails `parse()`, giving `None` as before |
| cb1-dev-21-base64 | padding bytes `&0` become `&1` (two sites) | the padded bytes only reach output characters that are replaced by `=` |
| cb1-dev-24-max-subarray | `cur > 0` becomes `cur >= 0` | adding a zero prefix changes nothing |
| cb1-dev-24-max-subarray | `b >= cur` becomes `b > cur` | on a tie both branches keep the same value |
| cb1-dev-34-glob | table sizes `+ 1` become `+ 2` (two sites) | the extra row and column are never read |

## Held-out split (12 survivors of 582 compiled)

The sealed tasks are described only by the kind of mutation, so the split stays private:

- 6 flip a strict and a non-strict comparison where a tie keeps an equal value.
- 2 enlarge a dynamic-programming table by a row and a column that are never read.
- 2 compare against a bound that no reachable value equals, ahead of an exact final check.
- 1 checks a neighbour on the other side, which another rule makes equivalent.
- 1 widens a boolean guard to a case that can only occur when the original guard already holds.
