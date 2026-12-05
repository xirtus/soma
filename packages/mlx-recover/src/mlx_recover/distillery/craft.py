"""Stream B: turn a teacher into training data for a .craft adapter.

v0.1 implements mode selection and the off-policy dataset (teacher text, filtered, mixed with
replay). Training itself is `mlx_lm.lora` (or Unsloth Studio); gating and packaging are the
existing `validate_gate` and `package` stages. On-policy scoring is specified but not built.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Callable, Iterable, Optional

MODES = ("on_policy", "off_policy_replay", "self_privileged")


def tokenizer_digest(path: str | Path) -> Optional[str]:
    """Hash of a local tokenizer (tokenizer.json), or None if it is not on disk."""
    p = Path(path)
    f = p / "tokenizer.json" if p.is_dir() else p
    return hashlib.sha256(f.read_bytes()).hexdigest() if f.is_file() else None


def choose_mode(
    teacher_tokenizer: Optional[str],
    student_tokenizer: Optional[str],
    teacher_scores_tokens: bool,
    has_teacher: bool = True,
) -> tuple[str, str]:
    """(mode, reason). On-policy needs the same tokenizer AND a teacher that can score supplied tokens."""
    if not has_teacher:
        return "self_privileged", "no external teacher: the student rescored with handbook or verifier hints"
    a = tokenizer_digest(teacher_tokenizer) if teacher_tokenizer else None
    b = tokenizer_digest(student_tokenizer) if student_tokenizer else None
    if a is None or b is None:
        return "off_policy_replay", "tokenizers could not be compared (need both tokenizer.json files locally)"
    if a != b:
        return "off_policy_replay", "teacher and student tokenizers differ, so token-level scoring is impossible"
    if not teacher_scores_tokens:
        return "off_policy_replay", "same tokenizer, but this teacher endpoint cannot score supplied tokens"
    return "on_policy", "same tokenizer and the teacher can score student rollouts"


def build_offpolicy_dataset(
    prompts: Iterable[str],
    teacher,
    out: str | Path,
    replay: Iterable[dict] = (),
    replay_ratio: float = 0.25,
    keep: Optional[Callable[[str, str], bool]] = None,
    system: str = "",
    seed: int = 0,
) -> dict:
    """Write a chat-format .jsonl that `mlx_lm.lora` reads directly.

    `keep(prompt, answer)` filters teacher answers (a verifier, a script check, a length bound).
    `replay` rows are existing {"messages": [...]} examples of neighbouring skills, mixed in so the
    adapter does not trade old competence for the new one. `replay_ratio` is their share of the output.
    """
    if not 0 <= replay_ratio < 1:
        raise ValueError("replay_ratio must be in [0, 1)")
    rows, dropped = [], 0
    for prompt in prompts:
        answer = teacher.ask(prompt, system=system)
        if not answer.strip() or (keep and not keep(prompt, answer)):
            dropped += 1
            continue
        rows.append({"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]})
    replay = list(replay)
    want = int(round(len(rows) * replay_ratio / (1 - replay_ratio)))
    rng = random.Random(seed)
    picked = rng.sample(replay, min(want, len(replay)))
    mixed = rows + picked
    rng.shuffle(mixed)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for row in mixed:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {
        "dataset": str(out),
        "teacher_rows": len(rows),
        "dropped": dropped,
        "replay_rows": len(picked),
        "replay_short": want - len(picked),
    }
