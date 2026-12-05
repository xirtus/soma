"""`fnords distillery handbook|craft`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from . import craft as craft_mod
from . import handbook as hb
from .teacher import PolicyError, connect, load_teachers

TEXT_SUFFIXES = {".md", ".txt", ".rs", ".c", ".h", ".toml", ".json", ".py", ".s", ".asm", ".ld", ".yaml", ".yml"}


def _source_files(paths):
    for p in map(Path, paths):
        if not p.exists():
            raise SystemExit(f"--source {p} does not exist")
        if p.is_file():  # a file named outright is always read
            yield p
            continue
        for f in sorted(x for x in p.rglob("*") if x.is_file()):
            # Hidden files and folders are skipped below the directory given, never because of how it was spelled.
            if f.suffix.lower() in TEXT_SUFFIXES and not any(part.startswith(".") for part in f.relative_to(p).parts):
                yield f


def _teacher(args):
    try:
        specs = load_teachers(args.teachers)
    except PolicyError as e:
        raise SystemExit(f"[policy] {e}")
    if args.teacher not in specs:
        raise SystemExit(f"teacher {args.teacher!r} is not in {args.teachers} (have: {sorted(specs)})")
    return specs[args.teacher]


def cmd_handbook(args) -> int:
    import soma_contract as sc

    spec = _teacher(args)
    teacher = connect(spec)
    entries, sources = [], {}
    for f in _source_files(args.source or []):
        text = f.read_text("utf-8", errors="replace")
        sources[str(f)] = sc.hash_file(f)
        entries += hb.extract_from_source(teacher, str(f), text)
    if args.ask:
        for line in Path(args.ask).read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                key, question = line.split("\t", 1)
                entries.append(hb.propose_from_teacher(teacher, key.strip(), question.strip(), args.samples))
    if args.check_entry:
        for e in entries:
            if e.level != "verified" and e.value is not None and hb.check_command(e, args.check_entry):
                e.level = "verified"
    try:
        summary = hb.seal(
            args.out, args.name or Path(args.out).name.removesuffix(".handbook"), args.version, args.license,
            entries, sources, teacher=spec.record(), min_level=args.min_level, verify=args.verify,
        )
    except ValueError as e:
        print(f"[handbook] {e}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=1))
    return 0


def cmd_craft(args) -> int:
    spec = _teacher(args)
    try:
        spec.require_trainable(args.i_have_permission)
    except PolicyError as e:
        print(f"[policy] {e}", file=sys.stderr)
        return 3
    mode, reason = (args.mode, "chosen on the command line") if args.mode != "auto" else craft_mod.choose_mode(
        spec.tokenizer, args.student_tokenizer, spec.scores_tokens
    )
    print(f"[craft] mode={mode}: {reason}")
    if mode != "off_policy_replay":
        print(f"[craft] {mode} is specified in docs/distillery.md but not built in v0.1", file=sys.stderr)
        return 4
    prompts = [json.loads(l)["prompt"] for l in Path(args.prompts).read_text().splitlines() if l.strip()]
    replay = [json.loads(l) for l in Path(args.replay).read_text().splitlines() if l.strip()] if args.replay else []
    summary = craft_mod.build_offpolicy_dataset(
        prompts, connect(spec), Path(args.out) / "train.jsonl", replay, args.replay_ratio
    )
    summary["teacher"] = spec.record()
    (Path(args.out) / "distill.json").write_text(json.dumps(summary, indent=1))
    summary["next"] = f"mlx_lm.lora --model <student> --train --data {args.out} ; then gate and package with a fnords recipe"
    print(json.dumps(summary, indent=1))
    return 0


def add_parser(sub) -> None:
    d = sub.add_parser("distillery", help="split a teacher into a verified .handbook and .craft training data")
    dsub = d.add_subparsers(dest="distillery_cmd", required=True)

    h = dsub.add_parser("handbook", help="extract, check and seal exact facts")
    h.add_argument("--teacher", required=True)
    h.add_argument("--teachers", default="teachers.toml")
    h.add_argument("--source", nargs="*", help="files or directories of ground truth")
    h.add_argument("--ask", help="TSV of `key<TAB>question` to mine from the teacher's own knowledge")
    h.add_argument("--samples", type=int, default=5)
    h.add_argument("--check-entry", help="per-entry verifier; {entry} is a JSON file; exit 0 verifies")
    h.add_argument("--verify", help="whole-handbook verifier; {handbook} is the directory")
    h.add_argument("--min-level", choices=hb.LEVELS[1:], default="verified")
    h.add_argument("--name")
    h.add_argument("--version", default="0.1.0")
    h.add_argument("--license", required=True)
    h.add_argument("--out", required=True)
    h.set_defaults(fn=cmd_handbook)

    c = dsub.add_parser("craft", help="build distillation data for a .craft adapter")
    c.add_argument("--teacher", required=True)
    c.add_argument("--teachers", default="teachers.toml")
    c.add_argument("--student-tokenizer", help="local student model dir, for --mode auto")
    c.add_argument("--mode", choices=("auto",) + craft_mod.MODES, default="auto")
    c.add_argument("--prompts", required=True, help='.jsonl of {"prompt": ...}')
    c.add_argument("--replay", help=".jsonl of chat examples of neighbouring skills")
    c.add_argument("--replay-ratio", type=float, default=0.25)
    c.add_argument("--i-have-permission", action="store_true")
    c.add_argument("--out", required=True)
    c.set_defaults(fn=cmd_craft)
