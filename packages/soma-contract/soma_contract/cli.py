# SPDX-License-Identifier: Apache-2.0
"""soma-contract validate <file>... | hash [--tree] <file-or-dir> | craft-files <dir> | verify-craft <dir>

hash <dir> gives a base model folder's [base].hash: the tree hash without base.toml and weights.toml, the
documents that describe the folder. hash --tree <dir> hashes every file (handbooks).
--draft also reads draft contract versions (0.3 at the moment) in validate, hash and verify-craft."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from . import core


def main(argv: list[str] | None = None) -> int:
    a = sys.argv[1:] if argv is None else argv
    if len(a) < 2:
        print(__doc__)
        return 2
    draft, whole = "--draft" in a, "--tree" in a
    a = [x for x in a if x not in ("--draft", "--tree")]
    if len(a) < 2:
        print(__doc__)
        return 2
    cmd, args = a[0], a[1:]
    try:
        if cmd == "validate":
            for f in args:
                doc = core.load(f, allow_draft=draft)
                print(f"ok  {core.kind_of(doc, draft):14} {core.content_hash(doc)}  {f}")
        elif cmd == "hash":
            p = Path(args[0])
            if p.is_file() and p.suffix in (".toml", ".json"):
                print(core.content_hash(core.load(p, allow_draft=draft)))
            else:
                print(core.tree_hash(p) if whole else core.base_hash(p))
        elif cmd == "craft-files":
            print(json.dumps(core.build_craft_files(args[0]), indent=2))
        elif cmd == "verify-craft":
            doc = core.verify_craft_dir(args[0], allow_draft=draft)
            print(f"ok  {doc['name']} {doc['version']}  {core.content_hash(doc)}")
        else:
            print(__doc__)
            return 2
    except core.ContractError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
