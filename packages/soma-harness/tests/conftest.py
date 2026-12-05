# SPDX-License-Identifier: GPL-3.0-or-later
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
import tomli_w

import soma_contract as sc
from soma import Bundle

BASE = {"model_id": "test/base", "hash": sc.hash_bytes(b"base"), "quantization": "mlx-4bit"}
SUITE = {"id": "t", "version": "0.1.0", "hash": sc.hash_bytes(b"suite"), "visibility": "public", "tasks": 10}


def make_craft(root: Path, name="rust-nostd", version="0.1.0", base=BASE, payload=b"\x00" * 32, keywords=("no_std",),
               domains=("rust",), group="lang") -> Path:
    d = root / f"{name}.craft"
    (d / "adapters").mkdir(parents=True)
    (d / "adapters" / "adapters.safetensors").write_bytes(payload)
    (d / "adapters" / "adapter_config.json").write_text("{}\n")
    doc = {
        "schema": "soma.craft/0.1", "name": name, "version": version, "kind": "lora", "license": "Apache-2.0", "base": base,
        "adapter": {"format": "mlx-lora", "rank": 8, "alpha": 16.0, "target_modules": ["q_proj"], "fused": False},
        "files": sc.build_craft_files(d),
        "router": {"keywords": list(keywords), "domains": list(domains), "exclusive_group": group},
    }
    (d / "craft.toml").write_text(tomli_w.dumps(doc))
    return d


def report(pass_rate: float, other: float = 0.8) -> dict:
    return {
        "schema": "soma.eval_report/0.1", "suite": SUITE, "target": {"model": "default"},
        "environment": {"runner": "fake 0", "sandbox": {"kind": "none", "network": False}},
        "metrics": {"pass_rate": pass_rate, "general": other},
        "started_at": "2026-12-05T17:00:00Z", "finished_at": "2026-12-05T17:01:00Z",
    }


class FakeVerifier:
    """Scores by endpoint URL, so tests decide what the baseline and the candidate get."""

    def __init__(self, scores: dict):
        self.scores, self.calls = scores, []

    def run(self, *, endpoint, model, seed=0):
        self.calls.append(endpoint)
        s = self.scores[endpoint]
        return report(*s) if isinstance(s, tuple) else report(s)


@pytest.fixture
def bundle(tmp_path):
    return Bundle.init(tmp_path / "t.soma", name="t", base=BASE)


@pytest.fixture
def craft(tmp_path):
    return make_craft(tmp_path / "src")


# What the fake server's /v1/models lists as loaded crafts; tests fill it.
LOADED_CRAFTS: list[str] = []


@pytest.fixture
def llm():
    """A minimal OpenAI-compatible server that records requests and echoes the last user message."""
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            out = json.dumps({"choices": [{"message": {"role": "assistant", "content": "echo: " + body["messages"][-1]["content"]}}],
                              "usage": {"total_tokens": 3}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def do_GET(self):
            # /v1/models as Zebra answers it: the craft ids the server was started with.
            out = json.dumps({"object": "list", "data": [{"id": "m", "crafts": list(LOADED_CRAFTS)}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    LOADED_CRAFTS.clear()
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1", seen
    srv.shutdown()
