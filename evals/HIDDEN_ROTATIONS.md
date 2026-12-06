# Hidden rotations

Commitments for the hidden split (see "Public and hidden splits" in `README.md`). A rotation's suite
hash is published here before anything is scored with it. The tasks and the secret their seeds come
from are held outside this repository until the rotation is retired; then the tasks move to
`tasks/public/`, the secret is revealed here, and anyone can rebuild the set and check the hash.

| Rotation | Status | Tasks | Suite hash | Built with |
| --- | --- | --- | --- | --- |
| `2026-12` | active | 32 generated: 16 `struct-layout`, 16 `frame` | `blake3:694f562c73f154e0dbf61d39b8b285ebfdb772aff93f98a07b07b41a05923edf` | generators at commit `54301cd`, `gen <family> --secret-env HUB_SECRET --rotation 2026-12 --count 16` |

This first rotation holds generated tasks only. Generator families can be learned as a skill, so it
measures generalisation to new instances, not to new kinds of problem. Harvested fixes from commits
newer than a submission's training data should join later rotations.
