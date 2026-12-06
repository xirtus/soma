# SPDX-License-Identifier: Apache-2.0
"""soma-contract validate <file>... | hash <file-or-dir> | craft-files <dir> | verify-craft <dir>

--draft also reads draft contract versions (none at the moment) in validate, hash and verify-craft."""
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
    draft = "--draft" in a
    a = [x for x in a if x != "--draft"]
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
                print(core.tree_hash(p))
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
