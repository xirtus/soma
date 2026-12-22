# SPDX-License-Identifier: GPL-3.0-or-later
"""`soma learn`: turn dropped content into a gated craft in minutes.

    read      files or pasted text, cut into passages
    ask       a local open-weight teacher writes question/answer pairs for each passage, twice, so that a fact
              is asked in more than one wording; a pair is kept only if its answer is a phrase of the passage
              and the teacher, shown the passage, gives it back
    split     some facts are held out: most are trained under one wording and tested under another
              (`reworded`), the rest appear in no training question at all, only in their passage (`unseen`)
    anchor    the bare base answers a few everyday prompts; its own replies join the training rows, so the
              craft keeps the base's general behaviour
    train     a quick LoRA on the frozen base (the nightly loop's trainer)
    gate      held-out questions and a general-knowledge regression set, on the bare base and on base + craft,
              composed into a receipt
    flip      a new epoch only if the craft answers more held-out questions and the regression set holds;
              `soma rollback` undoes it

It reuses the nightly loop's server handling, trainer, craft packaging and promotion, so a learned craft is an
ordinary `soma.craft/0.2` with a receipt: it can be mounted by Zebra, rolled back, and offered to a hub.
Everything a run makes lives in `<bundle>/learn/runs/<time>/`.
"""
from __future__ import annotations

import json
import random
import re
import sys
import time
import tomllib
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import soma_contract as sc

from . import __version__ as _VERSION
from .bundle import Bundle
from .models import Endpoint, ModelError, text_of
from .orchestrator import Soma
from .sleep import STANDARD_LORA_KEYS, Server, SleepError, _Replay, package_lora_craft, run_trainer
from .util import atomic_write, file_lock, now

SCORER = "soma-learn-qa/1"   # part of the suite hash: change it when scoring changes

DEFAULT_TOML = '''# soma learn: content in, gated craft out. Paths may use ~.
base_path = "{base_path}"      # weights of the bundle's base model, as the server and trainer load them
license = "Apache-2.0"
mount = "on_demand"            # on_demand: mounted when a prompt hits the craft's keywords; always: every prompt

[serve]   # started and stopped by the run; {{base}} {{port}} {{adapter}} are filled in. Write literal braces twice.
command = "{python} -m mlx_lm server --model {{base}} --port {{port}} --chat-template-args '{{{{\\"enable_thinking\\": false}}}}'"
adapter_args = "--adapter-path {{adapter}}"
port = 8092
model = "default_model"

[teacher]  # who writes the questions. Empty base_url: the bundle's own base, served by [serve].
base_url = ""                  # a local OpenAI-compatible server holding a stronger open-weight model
model = ""
chunk_chars = 700
max_chunks = 24                # longer content is sampled evenly
pairs_per_chunk = 5
passes = 2                     # each passage is asked this many times, for several wordings of a fact
roundtrip = true               # keep a pair only if the teacher, shown the passage, answers it the same way
max_tokens = 400

[train]   # same placeholders as sleep.toml
command = "{python} -m mlx_lm lora --train -c {{lora_config}} --model {{base}} --data {{data}} --adapter-path {{out}} --iters {{iters}} --batch-size {{batch_size}} --num-layers {{num_layers}} --learning-rate {{learning_rate}} --max-seq-length {{max_seq_length}} --mask-prompt --steps-per-eval 100000 --val-batches 1 {{resume}}"
epochs = 6
min_iters = 60
max_iters = 400
batch_size = 2
num_layers = 8
learning_rate = 1e-4
lora_rank = 8
lora_scale = 20.0
max_seq_length = 1024
passages = true                # also train on the passages themselves
anchors = 32                   # the base's own replies to this many everyday prompts join the rows (0: none)

[gate]
holdout = 0.25                 # share of verified facts kept for the test
min_holdout = 6
min_delta = 0.10               # held-out answers must improve by this much
max_regression = 0.10          # the general set may lose at most this much (40 questions: two standard errors is 0.10)
max_tokens = 48
regression_file = ""           # optional .jsonl of {{"q": ..., "a": ...}} to use instead of the built-in general set

[zebra]   # hand a promoted craft to a running Zebra, so open chats can use it at once
url = ""                       # e.g. http://127.0.0.1:8080/v1 ; start it with `zebra serve BASE.gguf --crafts <bundle>/crafts`
'''


class LearnError(RuntimeError):
    pass


# ---------------------------------------------------------------- text helpers

_ARTICLES = {"a", "an", "the"}
_STOP = _ARTICLES | set("""of to in on at for by with and or is are was were be been it its this that these those as from
which who whom what when where why how does do did has have had can will not no yes than then there their they he she we you
i but if so such into over under about between after before during also only more most other some any each one two all both
may might should would could per via using used use new many much very""".split())
_THINK = re.compile(r"<think>.*?(</think>|\Z)", re.S)
_WORD = re.compile(r"[a-z0-9]+(?:[._/+#-][a-z0-9]+)*")
_REFERS = re.compile(r"\b(the|this|that) (text|passage|document|article|excerpt|paragraph|section|author|above)\b|"
                     r"\baccording to\b|\bmentioned\b|\bin the (text|passage)\b", re.I)


def strip_think(text: str) -> str:
    return _THINK.sub("", text).strip()


def words(s: str) -> list[str]:
    s = unicodedata.normalize("NFKC", s).lower().replace(",", "").replace("’", "'")
    return [w.strip("._/+#-") for w in _WORD.findall(s)]


def norm(s: str) -> str:
    return " ".join(w for w in words(s) if w not in _ARTICLES)


def answer_match(ref: str, reply: str) -> bool:
    """True when the reply states the reference answer: its normalised words appear in order in the reply."""
    r, got = norm(ref), norm(strip_think(reply))
    if not r:
        return False
    return f" {r} " in f" {got} "


def chunk_text(text: str, size: int) -> list[str]:
    """Cut on blank lines, then on sentence ends, into passages of about `size` characters."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text.replace("\r\n", "\n")) if p.strip()]
    units = []
    for p in paras:
        if len(p) <= size:
            units.append(p)
        else:
            units += [u.strip() for u in re.split(r"(?<=[.!?])\s+|\n", p) if u.strip()]
    chunks, cur = [], ""
    for u in units:
        while len(u) > size:  # a single unit with no break: hard cut
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(u[:size])
            u = u[size:]
        if cur and len(cur) + len(u) + 2 > size:
            chunks.append(cur)
            cur = u
        else:
            cur = f"{cur}\n\n{u}" if cur else u
    if cur:
        chunks.append(cur)
    return [c for c in chunks if len(words(c)) >= 8]


_QA = re.compile(r"^\W*(?:\d+[.)]\s*)?(?:\*\*)?(Q|Question|A|Answer)(?:\s*\d+)?(?:\*\*)?\s*[:：]\s*(?:\*\*)?\s*(.+?)\s*$", re.I)


def parse_qa(text: str) -> list[tuple[str, str]]:
    pairs, q = [], None
    for line in strip_think(text).splitlines():
        m = _QA.match(line)
        if not m:
            continue
        kind, body = m.group(1)[0].upper(), m.group(2).strip().strip("*").strip()
        if kind == "Q":
            q = body
        elif q:
            pairs.append((q, body.rstrip(".").strip().strip('"“”')))
            q = None
    return pairs


def keywords(text: str, limit: int = 16) -> list[str]:
    """The content's most frequent distinctive words, for the craft's router."""
    count: dict[str, int] = {}
    for w in words(text):
        if len(w) > 3 and w not in _STOP and not w.isdigit():
            count[w] = count.get(w, 0) + 1
    ranked = sorted(count, key=lambda w: (-count[w] * (1 + min(len(w), 12) / 12), w))
    return ranked[:limit]


def slug(s: str) -> str:
    out = re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:40].strip("-")
    return out or "content"


GENERAL = [  # a small general-knowledge regression set; a craft must not make the base worse at these
    ("What is the capital of France?", "Paris"), ("What is the capital of Japan?", "Tokyo"),
    ("What is the capital of Italy?", "Rome"), ("What is the capital of Germany?", "Berlin"),
    ("What is the capital of Spain?", "Madrid"), ("What is the capital of Egypt?", "Cairo"),
    ("What is the capital of Russia?", "Moscow"), ("What is the capital of Canada?", "Ottawa"),
    ("What is the largest planet in the Solar System?", "Jupiter"), ("Which planet is known as the Red Planet?", "Mars"),
    ("What is the chemical symbol for water?", "H2O"), ("What gas do plants absorb from the air?", "carbon dioxide"),
    ("What is 7 times 8?", "56"), ("What is 12 plus 30?", "42"), ("What is 100 divided by 4?", "25"),
    ("What is the square root of 81?", "9"), ("How many days are in a week?", "7|seven"),
    ("How many minutes are in an hour?", "60|sixty"), ("How many continents are there?", "7|seven"),
    ("What is the opposite of hot?", "cold"), ("What color do you get by mixing blue and yellow?", "green"),
    ("Who wrote Romeo and Juliet?", "Shakespeare"), ("Who painted the Mona Lisa?", "Leonardo|da Vinci"),
    ("Who developed the theory of general relativity?", "Einstein"), ("What is the largest ocean on Earth?", "Pacific"),
    ("What is the tallest mountain on Earth?", "Everest"), ("What is the longest river in South America?", "Amazon"),
    ("Which animal is known as the king of the jungle?", "lion"), ("What do bees make?", "honey"),
    ("What is the freezing point of water in degrees Celsius?", "0|zero"),
    ("What is the boiling point of water in degrees Celsius?", "100"),
    ("Which language is mainly spoken in Brazil?", "Portuguese"), ("What is the first month of the year?", "January"),
    ("What is the plural of mouse?", "mice"), ("What is the past tense of the verb go?", "went"),
    ("In computing, what does CPU stand for?", "central processing unit"),
    ("What does HTML stand for?", "HyperText Markup Language"),
    ("Which keyword defines a function in Python?", "def"), ("What is the binary representation of the number 5?", "101"),
    ("How many bits are in a byte?", "8|eight"),
]


def score_item(ref: str, reply: str) -> bool:
    return any(answer_match(alt, reply) for alt in ref.split("|"))


# ---------------------------------------------------------------- config

@dataclass
class LearnConfig:
    base_path: str = ""
    license: str = "Apache-2.0"
    mount: str = "on_demand"
    seed: int = 0
    serve: dict = field(default_factory=dict)
    teacher: dict = field(default_factory=dict)
    train: dict = field(default_factory=dict)
    gate: dict = field(default_factory=dict)
    zebra: dict = field(default_factory=dict)

    _DEFAULTS = {
        "zebra": {"url": ""},
        "serve": {"command": "", "adapter_args": "--adapter-path {adapter}", "port": 8092, "model": "default_model",
                  "ready_timeout_s": 600, "request_timeout_s": 600},
        "teacher": {"base_url": "", "model": "", "chunk_chars": 700, "max_chunks": 24, "pairs_per_chunk": 5,
                    "passes": 2, "roundtrip": True, "max_tokens": 400, "max_answer_words": 8, "temperature": 0.0},
        "train": {"command": "", "resume_args": "", "resume": False, "epochs": 6, "min_iters": 60, "max_iters": 400,
                  "batch_size": 2, "num_layers": 8, "learning_rate": 1e-4, "max_seq_length": 1024, "timeout_s": 3600,
                  "lora_keys": list(STANDARD_LORA_KEYS), "lora_rank": 8, "lora_scale": 20.0, "lora_dropout": 0.0,
                  "passages": True, "anchors": 32, "anchor_tokens": 64},
        "gate": {"holdout": 0.25, "min_holdout": 6, "min_delta": 0.10, "max_regression": 0.10, "max_tokens": 48,
                 "regression_file": "", "seed": 0},
    }

    @classmethod
    def load(cls, path: str | Path) -> "LearnConfig":
        p = Path(path)
        if not p.is_file():
            raise LearnError(f"{p} not found: run `soma learn --init --base-path DIR` first")
        raw = tomllib.loads(p.read_text("utf-8"))
        bad = set(raw) - set(cls.__dataclass_fields__)
        if bad:
            raise LearnError(f"{p.name}: unknown keys {sorted(bad)}")
        cfg = cls(**raw)
        for sect, defaults in cls._DEFAULTS.items():
            got = getattr(cfg, sect)
            unknown = set(got) - set(defaults)
            if unknown:
                raise LearnError(f"{p.name}: unknown keys in [{sect}]: {sorted(unknown)}")
            setattr(cfg, sect, {**defaults, **got})
        if not cfg.base_path:
            raise LearnError(f"{p.name}: base_path is required")
        cfg.base_path = str(Path(cfg.base_path).expanduser())
        for sect in ("serve", "train"):
            if not getattr(cfg, sect)["command"]:
                raise LearnError(f"{p.name}: [{sect}].command is required")
        if cfg.mount not in ("on_demand", "always"):
            raise LearnError(f"{p.name}: mount must be on_demand or always")
        return cfg


def write_default_config(bundle_root: str | Path, *, base_path: str) -> Path:
    p = Path(bundle_root) / "learn.toml"
    if p.exists():
        raise LearnError(f"{p} already exists")
    p.write_text(DEFAULT_TOML.format(base_path=base_path, python=sys.executable))
    return p


# ---------------------------------------------------------------- the run

ASK = """Read the text below and write {k} question and answer pairs about facts it states.

Rules:
- Each question must make sense to someone who has not seen the text: name the specific thing it asks about.
- Each answer is a short phrase copied word for word from the text (a name, number, date, term or short clause).
- Ask about different facts. Do not ask yes/no questions.

Write exactly this format and nothing else:
Q: <question>
A: <answer>

Text{title}:
{chunk}"""

OPEN_BOOK = """Answer the question using only the text. Reply with a short phrase copied from the text and nothing else.

Text:
{chunk}

Question: {q}"""

ASK_AGAIN = """Read the text below and write {k} question and answer pairs about facts it states. Word the questions the
way different curious people would ask them out loud.

Rules:
- Each question must make sense to someone who has not seen the text: name the specific thing it asks about.
- Each answer is a short phrase copied word for word from the text (a name, number, date, term or short clause).
- Ask about different facts. Do not ask yes/no questions.

Write exactly this format and nothing else:
Q: <question>
A: <answer>

Text{title}:
{chunk}"""

ANCHORS = [  # everyday prompts, none of them in the regression set; the base's own replies anchor the craft
    "Give me a tip for staying focused while studying.", "Explain what a noun is in one sentence.",
    "Write one sentence about the sea.", "What is 15 plus 27?", "Name three fruits.", "Translate 'good morning' into Spanish.",
    "What is the capital of Australia?", "Why is the sky blue? Answer briefly.", "Write a Python line that prints hello.",
    "What does a thermometer measure?", "Name a mammal that can fly.", "How many legs does a spider have?",
    "What is the opposite of early?", "Give a synonym for happy.", "What is 9 times 6?", "Who was the first person on the Moon?",
    "What is the chemical symbol for gold?", "Which ocean lies between Europe and America?", "Spell the word necessary.",
    "What does RAM stand for?", "Name the four seasons.", "What is the capital of Greece?", "What is half of 90?",
    "Say hello in French.", "What shape has three sides?", "Which planet is closest to the Sun?",
    "Write a short greeting for a birthday card.", "What is the past tense of run?", "What is 144 divided by 12?",
    "Name a primary color.", "What do cows drink?", "Which is heavier, a kilogram or a gram?",
]


class Learn:
    def __init__(self, bundle: Bundle | str | Path, cfg: LearnConfig | None = None, *, say=None, event=None):
        self.bundle = bundle if isinstance(bundle, Bundle) else Bundle(bundle)
        self.root = self.bundle.root / "learn"
        self.root.mkdir(exist_ok=True)
        self.cfg = cfg or LearnConfig.load(self.bundle.root / "learn.toml")
        self.say = say or (lambda *a: print(*a, flush=True))
        self.event = event or (lambda **kw: None)  # machine-readable progress, for a GUI

    # ---- read

    def read(self, sources: list[str | Path], text: str = "") -> list[dict]:
        docs = []
        for s in sources:
            p = Path(s).expanduser()
            files = sorted(f for f in p.rglob("*") if f.is_file()) if p.is_dir() else [p]
            for f in files:
                try:
                    body = f.read_bytes().decode("utf-8")
                except (OSError, UnicodeDecodeError) as e:
                    if p.is_dir():
                        continue  # a folder may hold binaries; skip what is not text
                    raise LearnError(f"{f}: not readable as UTF-8 text ({e})") from e
                if body.strip():
                    docs.append({"title": f.name, "text": body})
        if text.strip():
            docs.append({"title": "", "text": text})
        if not docs:
            raise LearnError("nothing to learn from: give files, a folder, or text")
        return docs

    def passages(self, docs: list[dict]) -> list[dict]:
        t = self.cfg.teacher
        out = []
        for d in docs:
            out += [{"title": d["title"], "text": c} for c in chunk_text(d["text"], int(t["chunk_chars"]))]
        if not out:
            raise LearnError("the content is too short to learn from")
        for i, c in enumerate(out):
            c["i"] = i
        return out

    # ---- ask

    def _chat(self, ep: Endpoint, prompt: str, *, max_tokens: int, temperature: float = 0.0, seed: int = 0) -> str:
        r = ep.chat([{"role": "user", "content": prompt}], max_tokens=max_tokens, temperature=temperature, seed=seed)
        return strip_think(text_of(r))

    def valid_pair(self, q: str, a: str, chunk: str) -> str | None:
        """Why a teacher pair is refused, or None."""
        t = self.cfg.teacher
        if not q.endswith("?") or len(words(q)) < 4:
            return "not a question"
        if _REFERS.search(q):
            return "question points at the text"
        aw = words(a)
        if not aw or len(aw) > int(t["max_answer_words"]):
            return "answer too long"
        if norm(a) in ("yes", "no") or all(w in _STOP for w in aw):
            return "answer has no content"
        if f" {norm(a)} " not in f" {norm(chunk)} ":
            return "answer is not a phrase of the text"
        if f" {norm(a)} " in f" {norm(q)} ":
            return "question gives the answer away"
        return None

    def ask(self, teacher: Endpoint, passages: list[dict]) -> tuple[list[dict], dict]:
        """Verified questions: {"q", "a", "chunk"}. Also returns a tally of what was refused and why."""
        t = self.cfg.teacher
        picked = passages
        if len(passages) > int(t["max_chunks"]):
            step = len(passages) / int(t["max_chunks"])
            picked = [passages[int(i * step)] for i in range(int(t["max_chunks"]))]
        facts, tally, seen = [], {"asked_passages": len(picked), "proposed": 0}, set()
        passes = max(1, int(t["passes"]))
        for n, c in enumerate(picked):
            title = f" (from {c['title']})" if c["title"] else ""
            for k in range(passes):
                try:
                    reply = self._chat(teacher, (ASK if k == 0 else ASK_AGAIN).format(k=int(t["pairs_per_chunk"]), title=title, chunk=c["text"]),
                                       max_tokens=int(t["max_tokens"]), temperature=float(t["temperature"]) if k == 0 else 0.7, seed=k)
                except ModelError as e:
                    raise LearnError(f"the teacher did not answer: {e}") from e
                for q, a in parse_qa(reply):
                    tally["proposed"] += 1
                    why = self.valid_pair(q, a, c["text"])
                    if not why and norm(q) in seen:
                        why = "duplicate"
                    if not why and t["roundtrip"]:
                        back = self._chat(teacher, OPEN_BOOK.format(chunk=c["text"], q=q), max_tokens=40)
                        if not (answer_match(a, back) or (norm(back) and f" {norm(back)} " in f" {norm(a)} ")):
                            why = "teacher did not give the answer back"
                    if why:
                        tally[why] = tally.get(why, 0) + 1
                        continue
                    seen.add(norm(q))
                    facts.append({"q": q, "a": a, "chunk": c["i"]})
            self.event(phase="ask", done=n + 1, total=len(picked), facts=len(facts))
            self.say(f"  passage {n + 1}/{len(picked)}: {len(facts)} verified questions so far")
        tally["verified"] = len(facts)
        return facts, tally

    # ---- split

    def split(self, facts: list[dict]) -> tuple[list[dict], list[dict]]:
        """(training questions, held-out items). Questions with the same answer in the same passage are one fact.
        A held-out item is `reworded` (the fact is trained under other wordings than the test asks) or `unseen`
        (the fact is in no training question; only its passage is trained)."""
        g = self.cfg.gate
        groups: dict[tuple, list[dict]] = {}
        for f in facts:
            groups.setdefault((f["chunk"], norm(f["a"])), []).append(f)
        keys = sorted(groups)
        n_hold = max(int(g["min_holdout"]), int(round(len(keys) * float(g["holdout"]))))
        if len(keys) < n_hold + 4:
            raise LearnError(f"only {len(keys)} verified facts: too few to train and test. Give more content, "
                             "or a stronger teacher in [teacher]")
        rng = random.Random(f"{self.cfg.seed}:{len(facts)}")
        rng.shuffle(keys)
        multi = [k for k in keys if len(groups[k]) > 1]
        reworded = multi[:min(len(multi), (2 * n_hold + 2) // 3)]
        unseen = [k for k in keys if k not in reworded][:n_hold - len(reworded)]
        train, held = [], []
        for k in keys:
            qs = groups[k]
            if k in unseen:
                held.append({**qs[0], "kind": "unseen"})
            elif k in reworded:
                held.append({**qs[-1], "kind": "reworded"})
                train += qs[:-1]
            else:
                train += qs
        test_q = {norm(h["q"]) for h in held}
        return [f for f in train if norm(f["q"]) not in test_q], held

    # ---- anchor

    def anchors(self, base_ep: Endpoint) -> list[dict]:
        """The bare base's own replies to everyday prompts, as training rows that hold its behaviour in place."""
        t = self.cfg.train
        rows = []
        for i, q in enumerate(ANCHORS[:max(0, int(t["anchors"]))]):
            try:
                reply = self._chat(base_ep, q, max_tokens=int(t["anchor_tokens"]))
            except ModelError as e:
                raise LearnError(f"the base did not answer: {e}") from e
            if reply:
                rows.append({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": reply}]})
            self.event(phase="anchor", done=i + 1, total=int(t["anchors"]))
        return rows

    # ---- dataset

    def dataset(self, run: Path, train: list[dict], passages: list[dict], anchors: list[dict]) -> dict:
        rows = [{"messages": [{"role": "user", "content": f["q"]}, {"role": "assistant", "content": f["a"]}]} for f in train]
        n_pass = 0
        if self.cfg.train["passages"]:
            for c in passages:
                head = " ".join(c["text"].split()[:8])
                where = f' of "{c["title"]}"' if c["title"] else ""
                rows.append({"messages": [{"role": "user", "content": f'Recall the passage{where} that begins: "{head}"'},
                                          {"role": "assistant", "content": c["text"]}]})
                n_pass += 1
        rows += anchors
        rng = random.Random(self.cfg.seed)
        rng.shuffle(rows)
        data = run / "data"
        data.mkdir(exist_ok=True)
        dump = lambda rs: "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs)
        (data / "train.jsonl").write_text(dump(rows))
        # mlx_lm lora evaluates validation before training and refuses fewer rows than one batch
        n_valid = max(1, int(self.cfg.train.get("batch_size", 1) or 1))
        (data / "valid.jsonl").write_text(dump((rows * n_valid)[:n_valid]))
        return {"train_rows": len(rows), "qa_rows": len(train), "passage_rows": n_pass, "anchor_rows": len(anchors)}

    # ---- gate

    def general_set(self) -> list[dict]:
        f = self.cfg.gate["regression_file"]
        if f:
            items = [json.loads(line) for line in Path(f).expanduser().read_text("utf-8").splitlines() if line.strip()]
            if not items or any("q" not in i or "a" not in i for i in items):
                raise LearnError(f"{f}: each line needs q and a")
            return [{"q": i["q"], "a": i["a"]} for i in items]
        return [{"q": q, "a": a} for q, a in GENERAL]

    def evaluate(self, ep: Endpoint, held: list[dict], general: list[dict], suite: dict, tag: str, run: Path) -> dict:
        """Ask every held-out and general question closed-book and return a soma.eval_report/0.2."""
        started = now()
        g = self.cfg.gate
        tasks, transcript = [], []
        total = len(held) + len(general)
        for n, (group, item) in enumerate([("learned", h) for h in held] + [("general", x) for x in general]):
            try:
                reply = self._chat(ep, item["q"], max_tokens=int(g["max_tokens"]), seed=int(g["seed"]))
            except ModelError as e:
                raise LearnError(f"the model did not answer during the gate: {e}") from e
            ok = score_item(item["a"], reply)
            tid = f"{group}-{sc.hash_bytes(item['q'].encode())[7:19]}"
            tasks.append({"id": tid, "score": 1.0 if ok else 0.0})
            transcript.append({"id": tid, "group": group, "kind": item.get("kind", ""), "q": item["q"], "a": item["a"],
                               "reply": reply, "passed": ok})
            self.event(phase=f"gate-{tag}", done=n + 1, total=total)
        atomic_write(run / f"transcript-{tag}.jsonl", "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in transcript))
        rate = lambda grp, kind=None: _rate([t["passed"] for t in transcript if t["group"] == grp and (kind is None or t["kind"] == kind)])
        rep = {
            "schema": "soma.eval_report/0.2", "suite": suite, "target": {"model": ep.model, "sampling": {
                "temperature": 0.0, "seed": int(g["seed"]), "max_tokens": int(g["max_tokens"])}},
            "environment": {"runner": f"soma-learn {_VERSION}", "sandbox": {"kind": "none", "network": False}},
            "metrics": {"learned": rate("learned"), "general": rate("general")},
            "tasks": tasks, "started_at": started, "finished_at": now(),
        }
        try:
            sc.validate(rep, "eval_report")
        except sc.ContractError:
            rep.pop("tasks")
            sc.validate(rep, "eval_report")
        atomic_write(run / f"report-{tag}.json", json.dumps(rep, indent=2) + "\n")
        rep_detail = {"learned": rate("learned"), "general": rate("general"),
                      "unseen": rate("learned", "unseen"), "reworded": rate("learned", "reworded"),
                      "n_unseen": sum(1 for h in held if h["kind"] == "unseen"),
                      "n_reworded": sum(1 for h in held if h["kind"] == "reworded")}
        return {"report": rep, "detail": rep_detail}

    # ---- the whole run

    def run(self, sources: list[str | Path] = (), *, text: str = "", name: str = "") -> dict:
        with file_lock(self.root / ".lock"):
            return self._run(list(sources), text, name)

    def _run(self, sources: list, text: str, name: str) -> dict:
        cfg, say, event = self.cfg, self.say, self.event
        t0 = time.monotonic()
        started = now()
        run_id = started.replace("-", "").replace(":", "")
        run = self.root / "runs" / run_id
        k = 1
        while run.exists():
            k += 1
            run = self.root / "runs" / f"{run_id}-{k}"
        run.mkdir(parents=True)
        epoch0 = self.bundle.active()["epoch"]
        report = {"schema": "soma.learn_report/0.1", "run": run.name, "started_at": started, "epoch_before": epoch0,
                  "outcome": "incomplete", "dir": str(run), "seconds": {}}
        mark = [t0]

        def lap(phase: str) -> None:
            t = time.monotonic()
            report["seconds"][phase] = round(t - mark[0], 1)
            mark[0] = t

        def done(outcome: str, why: str = "") -> dict:
            report.update(outcome=outcome, finished_at=now(), epoch_after=self.bundle.active()["epoch"])
            report["seconds"]["total"] = round(time.monotonic() - t0, 1)
            if why:
                report["why"] = why
            atomic_write(run / "report.json", json.dumps(report, indent=2) + "\n")
            Soma(self.bundle).log.append("note", {"what": "learn", "run": run.name, "outcome": outcome, "why": why},
                                         epoch=report["epoch_after"])
            event(phase="done", outcome=outcome, why=why, seconds=report["seconds"]["total"], report=str(run / "report.json"))
            say(f"learn: {outcome}" + (f" ({why})" if why else "") + f" in {report['seconds']['total']:.0f} s")
            return report

        docs = self.read(sources, text)
        passages = self.passages(docs)
        all_text = "\n\n".join(d["text"] for d in docs)
        craft_name = slug(name or docs[0]["title"].rsplit(".", 1)[0] or " ".join(keywords(all_text, 3)))
        if not craft_name.startswith("learn-"):
            craft_name = "learn-" + craft_name
        report["content"] = {"documents": len(docs), "characters": len(all_text), "passages": len(passages),
                             "hash": sc.hash_bytes(all_text.encode())}
        report["craft"] = {"name": craft_name}
        say(f"read {len(docs)} documents, {len(all_text)} characters, {len(passages)} passages")
        event(phase="read", passages=len(passages))
        lap("read")

        general = self.general_set()
        own_teacher = not cfg.teacher["base_url"]
        with Server(cfg, log_path=run / "server-base.log") as srv:
            base_ep = Endpoint("learn", srv.url, model=srv.model, timeout_s=srv.request_timeout)
            teacher = base_ep if own_teacher else Endpoint("teacher", cfg.teacher["base_url"],
                                                           model=cfg.teacher["model"] or "default", timeout_s=srv.request_timeout)
            lap("load")
            facts, tally = self.ask(teacher, passages)
            report["teacher"] = {"model": "base" if own_teacher else cfg.teacher["model"] or cfg.teacher["base_url"], **tally}
            train, held = self.split(facts)
            atomic_write(run / "facts.jsonl", "".join(json.dumps(f, ensure_ascii=False) + "\n" for f in train))
            atomic_write(run / "heldout.jsonl", "".join(json.dumps(f, ensure_ascii=False) + "\n" for f in held))
            say(f"teacher: {tally['proposed']} pairs proposed, {len(facts)} verified; {len(train)} to train on, {len(held)} held out")
            lap("ask")
            anchors = self.anchors(base_ep)
            lap("anchor")
            suite = {"id": "soma-learn", "version": "0.1.0", "visibility": "hidden", "tasks": len(held) + len(general),
                     "hash": sc.content_hash({"scorer": SCORER, "held": [[h["q"], h["a"]] for h in held],
                                              "general": [[x["q"], x["a"]] for x in general]})}
            base = self.evaluate(base_ep, held, general, suite, "baseline", run)
            lap("baseline")
        say(f"bare base: held-out {base['detail']['learned']:.2f}, general {base['detail']['general']:.2f}")

        ds = self.dataset(run, train, passages, anchors)
        report["dataset"] = ds
        try:
            adapter, tinfo = run_trainer(cfg.train, cfg.base_path, run, ds["train_rows"])
        except SleepError as e:
            raise LearnError(str(e)) from e
        report["train"] = tinfo
        lap("train")
        say(f"trained {tinfo['iters']} iterations in {tinfo['seconds']} s")
        event(phase="train", seconds=tinfo["seconds"])

        version = f"0.{1 + sum(1 for p in (self.root / 'runs').iterdir() if _made(p, craft_name))}.0"
        spine = self.bundle.active()["spine"]
        try:
            craft = package_lora_craft(
                run / f"{craft_name}.craft", adapter, name=craft_name, version=version,
                description=f"Learned from {len(docs)} documents ({len(all_text)} characters): {len(train)} verified facts",
                license=cfg.license, base=spine,
                router={"keywords": keywords(all_text)},
                provenance={"method": "soma-learn-sft", "tool": f"soma-harness {_VERSION}",
                            "data": "user content and teacher-written questions verified against it (not included)"},
                ext={"soma_learn": {"content_hash": report["content"]["hash"], "facts": len(train), "held_out": len(held),
                                    "teacher": report["teacher"]["model"], "iters": tinfo["iters"]}},
                default_layers=cfg.train["num_layers"])
        except SleepError as e:
            raise LearnError(str(e)) from e
        report["craft"]["version"] = version

        with Server(cfg, adapter=craft / "adapters", log_path=run / "server-candidate.log") as srv:
            cand = self.evaluate(Endpoint("learn", srv.url, model=srv.model, timeout_s=srv.request_timeout),
                                 held, general, suite, "candidate", run)
        lap("candidate")
        report["gate"] = {"suite": suite, "baseline": base["detail"], "candidate": cand["detail"]}
        say(f"with craft: held-out {cand['detail']['learned']:.2f} (unseen {cand['detail']['unseen']:.2f}, "
            f"reworded {cand['detail']['reworded']:.2f}), general {cand['detail']['general']:.2f}")

        g = cfg.gate
        res = Soma(self.bundle).try_promote(
            craft, _Replay(cand["report"]), baseline_endpoint="", candidate_endpoint="", baseline_report=base["report"],
            primary_metric="learned", min_delta=float(g["min_delta"]), max_regression=float(g["max_regression"]),
            verifier_id="soma-learn", seed=int(g["seed"]), mount=cfg.mount)
        report["receipt"] = {"hash": sc.content_hash(res.receipt), "passed": res.promoted}
        lap("flip")
        if not res.promoted:
            return done("discarded", "; ".join(res.reasons))
        ref = next(c for c in self.bundle.active()["crafts"] if c["name"] == craft_name)
        report["craft"].update(hash=ref["hash"], dir=str(self.bundle.craft_dir(ref)), keywords=keywords(all_text))
        if cfg.zebra["url"]:
            report["zebra"] = hot_load(cfg.zebra["url"], ref["hash"], self.bundle.craft_dir(ref))
            say("zebra: " + ("the craft is loaded" if report["zebra"]["ok"] else f"not loaded ({report['zebra']['error']})"))
            lap("hot_load")
        return done("promoted", f"held-out answers {base['detail']['learned']:.2f} -> {cand['detail']['learned']:.2f}, "
                                f"general {base['detail']['general']:.2f} -> {cand['detail']['general']:.2f}, "
                                f"now at epoch {res.epoch['epoch']}")


def hot_load(url: str, craft_hash: str, craft_dir: str | Path, *, timeout_s: float = 60.0) -> dict:
    """Ask a running Zebra to load a craft under its hash (`POST /v1/crafts`). Never raises: the craft is
    promoted whether or not a server is up to take it."""
    import urllib.error
    import urllib.request

    body = json.dumps({"id": craft_hash, "dir": str(Path(craft_dir).resolve())}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/crafts", body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            return {"ok": True, "loaded": bool(json.loads(r.read()).get("loaded"))}
    except urllib.error.HTTPError as e:
        try:
            why = json.loads(e.read())["error"]["message"]
        except (ValueError, KeyError, TypeError):
            why = f"HTTP {e.code}"
        return {"ok": False, "error": why}
    except (urllib.error.URLError, OSError, ValueError) as e:
        return {"ok": False, "error": str(e)}


def _rate(flags: list) -> float:
    return round(sum(1 for f in flags if f) / len(flags), 4) if flags else 0.0


def _made(run_dir: Path, craft_name: str) -> bool:
    """True if an earlier run produced a craft of this name (promoted or not): versions never repeat."""
    p = run_dir / "report.json"
    if not p.is_file():
        return False
    try:
        return json.loads(p.read_text()).get("craft", {}).get("name") == craft_name
    except json.JSONDecodeError:
        return False


__all__ = ["Learn", "LearnConfig", "LearnError", "write_default_config", "answer_match", "chunk_text", "parse_qa",
           "hot_load"]
