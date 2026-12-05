# SPDX-License-Identifier: GPL-3.0-or-later
"""Route chat requests to OpenAI-compatible endpoints: Zebra (the default for crafts), mlx_lm.server, and any other.

How a craft is mounted depends on the endpoint's `kind`:

- `zebra`: by craft hash. The server was started with `--craft <hash>=<craft dir>` (see `zebra_serve_args`) and a
  request names the hashes in `"crafts"`. A request never makes the server read a path.
- `mlx_lm`: by path, in the request's `"adapters"` field.
- `openai` (the default): no mounting. Crafts are never sent, unless the legacy `adapter_param` names a path field.
"""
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


KINDS = ("openai", "zebra", "mlx_lm")


def zebra_serve_args(base_path: str | Path, crafts: list[tuple[str, str | Path]] = (), *, port: int = 8080,
                     host: str = "127.0.0.1", extra: list[str] = ()) -> list[str]:
    """Arguments for `zebra serve` that load each craft under its hash: `crafts` is (hash, craft directory) pairs.

    The harness has verified each craft against its hash before this, so the id Zebra is given is the id that was checked.
    """
    args = ["zebra", "serve", str(base_path), "--host", host, "--port", str(port)]
    for craft_hash, craft_dir in crafts:
        args += ["--craft", f"{craft_hash}={craft_dir}"]
    return args + list(extra)


@dataclass
class Endpoint:
    name: str
    base_url: str                      # e.g. http://127.0.0.1:8080/v1
    model: str = "default"
    roles: list[str] = field(default_factory=lambda: ["chat"])
    api_key_env: str = ""              # name of an environment variable; keys are never stored in the bundle
    timeout_s: float = 600.0
    kind: str = "openai"               # zebra | mlx_lm | openai: how this server mounts a craft, see the module text
    # Legacy, for kind "openai" only: name of a request field that takes a LoRA adapter path.
    adapter_param: str = ""
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ModelError(f"{self.name}: unknown kind {self.kind!r} (one of {', '.join(KINDS)})")

    @property
    def mounts_crafts(self) -> bool:
        return self.kind in ("zebra", "mlx_lm") or bool(self.adapter_param)

    def loaded_crafts(self) -> list[str] | None:
        """The craft ids a Zebra server holds (from /models); None for servers that take a path per request."""
        if self.kind != "zebra":
            return None
        try:
            with urllib.request.urlopen(self.base_url.rstrip("/") + "/models", timeout=min(self.timeout_s, 10.0)) as r:
                data = json.loads(r.read()).get("data", [])
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as e:
            raise ModelError(f"{self.name}: {e}") from e
        return [c for m in data for c in m.get("crafts", [])]

    def chat(self, messages: list[dict], *, adapter_path: str | None = None, craft_hash: str | None = None,
             craft_scale: float = 1.0, **params) -> dict:
        body = {"model": self.model, "messages": messages, **self.extra, **params}
        if self.kind == "zebra":
            if craft_hash:
                body["crafts"] = [{"id": craft_hash, "scale": craft_scale}]
        elif self.kind == "mlx_lm":
            if adapter_path:
                body["adapters"] = adapter_path
        elif adapter_path and self.adapter_param:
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
            eps = [e for e in eps if e.mounts_crafts]
        return eps

    def chat(self, messages: list[dict], *, role: str = "chat", adapter_path: str | None = None,
             craft_hash: str | None = None, craft_scale: float = 1.0, **params) -> tuple[Endpoint, dict]:
        """Send to the first endpoint of `role` that answers. With a craft (`adapter_path`, and `craft_hash` for
        Zebra), only endpoints that can mount it are tried: a craft is never silently dropped."""
        eps = self.candidates(role, needs_adapter=bool(adapter_path or craft_hash))
        if not eps:
            what = f"role {role!r}" + (" that can mount an adapter" if adapter_path else "")
            raise ModelError(f"no endpoint configured for {what}")
        errors = []
        for e in eps:
            try:
                if craft_hash and e.kind == "zebra" and craft_hash not in e.loaded_crafts():
                    raise ModelError(f"{e.name}: craft {craft_hash} is not loaded on this Zebra server")
                if e.kind == "zebra" and adapter_path and not craft_hash:
                    raise ModelError(f"{e.name}: Zebra mounts crafts by hash, and none was given")
                return e, e.chat(messages, adapter_path=adapter_path, craft_hash=craft_hash, craft_scale=craft_scale, **params)
            except ModelError as err:
                errors.append(str(err))
        raise ModelError("all endpoints failed: " + "; ".join(errors))


def text_of(response: dict) -> str:
    return response["choices"][0].get("message", {}).get("content") or ""
