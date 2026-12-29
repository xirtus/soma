"""Teachers: anything that answers a prompt. Plus the policy check on whether its outputs may be trained on."""

from __future__ import annotations

import json
import os
import tomllib
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol


class Teacher(Protocol):
    name: str

    def ask(self, prompt: str, *, system: str = "", temperature: float = 0.0, seed: Optional[int] = None) -> str: ...


class PolicyError(RuntimeError):
    pass


def resolve_cached_tokenizer_path(hf_repo: str, revision: str = "") -> str:
    """Locate an offline-cached tokenizer for ``hf_repo`` without downloading.

    Returns a tokenizer.json file path or cached model directory, or "" when
    neither the Hugging Face cache nor an existing local snapshot can be found.
    """
    if not hf_repo:
        return ""
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(
            hf_repo, "tokenizer.json", revision=revision or None
        )
        if isinstance(cached, str):
            return cached
    except Exception:
        pass
    try:
        from mlx_lm.utils import hf_repo_to_path

        resolved = Path(hf_repo_to_path(hf_repo))
        if resolved.is_dir():
            return str(resolved)
        if resolved.is_file():
            return str(resolved)
    except Exception:
        pass
    return ""


# Licences with no restriction on what you do with a model's outputs.
PERMISSIVE = {"apache-2.0", "mit", "bsd-3-clause", "bsd-2-clause", "cc-by-4.0", "cc0-1.0", "unlicense"}


@dataclass
class TeacherSpec:
    """One entry of teachers.toml. A teacher is an open-weight model identified by its Hugging Face repo."""

    name: str
    hf_repo: str  # e.g. "deepseek-ai/DeepSeek-V4"; closed API-only models have none and are not accepted
    license: str  # SPDX id or licence name, copied from the model card
    revision: str = ""  # commit hash of the weights, if pinned
    # Where it runs. Either an OpenAI-compatible endpoint serving this same model...
    base_url: str = ""
    model: str = ""  # the endpoint's name for it; defaults to hf_repo
    api_key_env: str = ""
    # ...or local MLX weights (a path, or empty to load hf_repo itself).
    local_path: str = ""
    # Only needed when the licence is not plainly permissive: "yes" after you have read it, or "no".
    outputs_trainable: str = ""
    terms: str = ""  # where you read that, for the record
    # Can it return log-probabilities for text we supply (needed for on-policy scoring)? Local: yes.
    scores_tokens: bool = False

    def __post_init__(self):
        if not self.hf_repo or "/" not in self.hf_repo:
            raise PolicyError(f"teacher {self.name!r}: hf_repo must name an open-weight model (org/name)")
        if not self.license:
            raise PolicyError(f"teacher {self.name!r}: record the licence from the model card")
        if not self.base_url:
            self.scores_tokens = True

    @property
    def tokenizer(self) -> str:
        if self.local_path:
            return self.local_path
        return resolve_cached_tokenizer_path(self.hf_repo, self.revision)

    def require_trainable(self, override: bool = False) -> None:
        if override or self.outputs_trainable == "yes":
            return
        if self.outputs_trainable != "no" and self.license.lower() in PERMISSIVE:
            return
        why = (
            "it is marked outputs_trainable = \"no\""
            if self.outputs_trainable == "no"
            else f"its licence ({self.license}) is not one of the plainly permissive ones"
        )
        raise PolicyError(
            f"teacher {self.name!r} cannot be used to build training data: {why}. Read the model card "
            "and the endpoint host's terms, then set outputs_trainable = \"yes\" and `terms` in "
            "teachers.toml (or pass --i-have-permission)."
        )

    def record(self) -> dict:
        """What goes into handbook.toml / the dataset summary, so a receipt can name the teacher exactly."""
        from urllib.parse import urlparse

        return {
            "name": self.name,
            "hf_repo": self.hf_repo,
            "revision": self.revision,
            "license": self.license,
            "served_by": urlparse(self.base_url).hostname or "" if self.base_url else "local-mlx",
        }


def connect(spec: TeacherSpec):
    return OpenAICompatTeacher(spec) if spec.base_url else MlxTeacher(spec)


def load_teachers(path: str | Path) -> dict[str, TeacherSpec]:
    doc = tomllib.loads(Path(path).read_text())
    return {name: TeacherSpec(name=name, **cfg) for name, cfg in doc.get("teacher", {}).items()}


class OpenAICompatTeacher:
    """Chat-completions client for any OpenAI-compatible endpoint (hosted open weights, or a local server)."""

    def __init__(self, spec: TeacherSpec, timeout: float = 120.0):
        self.spec, self.name, self.timeout = spec, spec.name, timeout

    def ask(self, prompt, *, system="", temperature=0.0, seed=None) -> str:
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        body = {"model": self.spec.model or self.spec.hf_repo, "messages": messages, "temperature": temperature}
        if seed is not None:
            body["seed"] = seed
        headers = {"Content-Type": "application/json", "User-Agent": "fnords-distillery"}
        if self.spec.api_key_env:
            headers["Authorization"] = f"Bearer {os.environ[self.spec.api_key_env]}"
        req = urllib.request.Request(
            self.spec.base_url.rstrip("/") + "/chat/completions", json.dumps(body).encode(), headers
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.load(resp)["choices"][0]["message"]["content"]


class MlxTeacher:
    """An open-weight teacher running locally through mlx-lm."""

    def __init__(self, spec: TeacherSpec, max_tokens: int = 1024):
        from mlx_lm import load

        self.spec, self.name, self.max_tokens = spec, spec.name, max_tokens
        self.model, self.tokenizer = load(spec.local_path or spec.hf_repo)

    def ask(self, prompt, *, system="", temperature=0.0, seed=None) -> str:
        import mlx.core as mx
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        if seed is not None:
            mx.random.seed(seed)
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        if getattr(self.tokenizer, "chat_template", None):
            prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        return generate(
            self.model, self.tokenizer, prompt, max_tokens=self.max_tokens, sampler=make_sampler(temp=temperature)
        )
