"""Calibration data: tokenize once, split deterministically."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from .recipe import DataConfig


_FETCH = """
import json, sys
from datasets import load_dataset
name, split, limit, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
with open(out + ".part", "w") as f:
    for row in load_dataset(name, split=split, streaming=True).take(limit):
        f.write(json.dumps({k: row[k] for k in ("messages", "text") if k in row}) + "\\n")
import os
os.replace(out + ".part", out)
"""


def hf_rows_file(name: str, split: str, limit: int) -> Path:
    """The first `limit` rows of a Hugging Face dataset as a local .jsonl, fetched once.

    The stream is read in a child process: `datasets` can leave a reader thread behind that keeps
    the interpreter from exiting, and a cached file lets later runs work offline.
    """
    root = Path(os.environ.get("FNORDS_DATA_CACHE") or Path.home() / ".cache" / "fnords" / "calib")
    out = root / f"{name.replace('/', '--')}.{split}.{limit}.jsonl"
    if out.exists():
        return out
    try:
        import datasets  # noqa: F401  optional dependency: pip install "mlx-recover[hf]"
    except ImportError as e:
        raise RuntimeError('data.hf needs the datasets package: pip install "mlx-recover[hf]"') from e
    root.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "HF_HUB_OFFLINE": "0"}  # this one download is the point of the call
    child = subprocess.Popen([sys.executable, "-c", _FETCH, name, split, str(limit), str(out)], env=env)
    try:
        while child.poll() is None and not out.exists():
            try:
                child.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
    finally:
        if child.poll() is None:  # file is complete (atomic rename); do not wait for stray threads
            child.kill()
            child.wait()
    if not out.exists():
        raise RuntimeError(f"could not fetch {name} [{split}] from Hugging Face (exit {child.returncode})")
    return out


def _texts(cfg: DataConfig, limit: int):
    path = cfg.path or hf_rows_file(cfg.hf, cfg.hf_split, limit)
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _encode(row: dict, tokenizer) -> list[int]:
    if "messages" in row:
        out = tokenizer.apply_chat_template(row["messages"], tokenize=True)
        if hasattr(out, "keys"):  # transformers 5 returns a BatchEncoding here, older versions a list
            out = out["input_ids"]
        return list(out)
    return list(tokenizer.encode(row["text"]))


def load_calibration(cfg: DataConfig, tokenizer, seed: int):
    """Returns (train, valid, test): lists of (token_ids, offset) in the shape mlx-lm's batcher expects.

    `test` is empty when there are too few rows to spare; gates then fall back to `valid` and say so.
    """
    want = cfg.num_samples + cfg.num_valid + cfg.num_test
    rows = []
    for row in _texts(cfg, limit=want * 2 + 64):
        toks = _encode(row, tokenizer)[: cfg.max_seq_length]
        if len(toks) >= 2:
            rows.append((toks, 0))
        if len(rows) >= want * 2:  # small over-read so the shuffle has something to pick from
            break
    bs = cfg.batch_size
    if len(rows) < 2 * bs:
        raise ValueError(f"calibration data has {len(rows)} usable rows; need at least {2 * bs}")
    perm = np.random.RandomState(seed).permutation(len(rows))

    def whole_batches(n):
        return n - n % bs

    n_valid = max(bs, whole_batches(min(cfg.num_valid, len(rows) // 2)))
    spare = len(rows) - n_valid - bs  # always leave at least one training batch
    n_test = max(0, whole_batches(min(cfg.num_test, spare // 2)))
    valid = [rows[i] for i in perm[:n_valid]]
    test = [rows[i] for i in perm[n_valid : n_valid + n_test]]
    train = [rows[i] for i in perm[n_valid + n_test : n_valid + n_test + cfg.num_samples]]
    return train, valid, test


def fingerprint(train, valid, cfg: DataConfig, seed: int) -> str:
    """Identifies the exact batches a teacher dump was computed on (the test split follows from these)."""
    h = hashlib.sha256()
    h.update(json.dumps([cfg.batch_size, cfg.max_seq_length, seed, cfg.num_test]).encode())
    for split in (train, valid):
        for toks, _ in split:
            h.update(np.asarray(toks, dtype=np.int32).tobytes())
        h.update(b"|")
    return h.hexdigest()[:16]


def load_heldout(cfg: DataConfig, tokenizer):
    """The first `num_test` usable rows of `cfg.heldout` (whole batches), in file order."""
    rows = []
    with open(cfg.heldout) as f:
        for line in f:
            if not line.strip():
                continue
            toks = _encode(json.loads(line), tokenizer)[: cfg.max_seq_length]
            if len(toks) >= 2:
                rows.append((toks, 0))
            if len(rows) >= cfg.num_test:
                break
    rows = rows[: len(rows) - len(rows) % cfg.batch_size]
    if not rows:
        raise ValueError(f"data.heldout {cfg.heldout} has fewer than {cfg.batch_size} usable rows")
    return rows


def heldout_fingerprint(rows) -> str:
    h = hashlib.sha256()
    for toks, _ in rows:
        h.update(np.asarray(toks, dtype=np.int32).tobytes())
    return h.hexdigest()[:16]
