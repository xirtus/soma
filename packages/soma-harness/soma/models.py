# SPDX-License-Identifier: GPL-3.0-or-later
"""Route chat requests to local OpenAI-compatible endpoints (mlx_lm.server, LM Studio, Ollama, llama.cpp, vLLM)."""
from __future__ import annotations

import json
import os
import tomllib
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path


class ModelError(RuntimeError):
    pass


@dataclass
class Endpoint:
    name: str
    base_url: str                      # e.g. http://127.0.0.1:8080/v1
    model: str = "default"
    roles: list[str] = field(default_factory=lambda: ["chat"])
    api_key_env: str = ""              # name of an environment variable; keys are never stored in the bundle
    timeout_s: float = 600.0
    # Name of a request field that takes a LoRA adapter path, for servers that can mount an adapter
    # per request. Leave empty when the server was started with its adapter already loaded.
    adapter_param: str = ""
    extra: dict = field(default_factory=dict)

    def chat(self, messages: list[dict], *, adapter_path: str | None = None, **params) -> dict:
        body = {"model": self.model, "messages": messages, **self.extra, **params}
        if adapter_path and self.adapter_param:
            body[self.adapter_param] = adapter_path
        headers = {"Content-Type": "application/json"}
        if self.api_key_env and os.environ.get(self.api_key_env):
            headers["Authorization"] = f"Bearer {os.environ[self.api_key_env]}"
        req = urllib.request.Request(self.base_url.rstrip("/") + "/chat/completions", json.dumps(body).encode(), headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                out = json.loads(r.read())
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as e:
            raise ModelError(f"{self.name}: {e}") from e
        if "choices" not in out or not out["choices"]:
            raise ModelError(f"{self.name}: no choices in response")
        return out


class ModelRouter:
    """Pick an endpoint by role, in configured order, falling through on failure."""

    def __init__(self, endpoints: list[Endpoint]):
        self.endpoints = endpoints

    @classmethod
    def from_file(cls, path: str | Path) -> "ModelRouter":
        """Read `[[models]]` tables from a TOML file (the bundle's models.toml)."""
        p = Path(path)
        if not p.is_file():
            return cls([])
        cfg = tomllib.loads(p.read_text("utf-8"))
        known = set(Endpoint.__dataclass_fields__)
        eps = []
        for m in cfg.get("models", []):
            bad = set(m) - known
            if bad:
                raise ModelError(f"models.toml: unknown keys {sorted(bad)}")
            eps.append(Endpoint(**m))
        return cls(eps)

    def candidates(self, role: str = "chat", *, needs_adapter: bool = False) -> list[Endpoint]:
        eps = [e for e in self.endpoints if role in e.roles]
        if needs_adapter:
            eps = [e for e in eps if e.adapter_param]
        return eps

    def chat(self, messages: list[dict], *, role: str = "chat", adapter_path: str | None = None, **params) -> tuple[Endpoint, dict]:
        eps = self.candidates(role, needs_adapter=bool(adapter_path))
        if not eps:
            what = f"role {role!r}" + (" that can mount an adapter" if adapter_path else "")
            raise ModelError(f"no endpoint configured for {what}")
        errors = []
        for e in eps:
            try:
                return e, e.chat(messages, adapter_path=adapter_path, **params)
            except ModelError as err:
                errors.append(str(err))
        raise ModelError("all endpoints failed: " + "; ".join(errors))


def text_of(response: dict) -> str:
    return response["choices"][0].get("message", {}).get("content") or ""
