"""Test-only OpenAI-compatible server whose coding ability is decided by the weights it serves.

    python oracle_server.py PORT MODEL_DIR [--reference REF_DIR] [--adapter DIR]

At start it judges the model once:

- With `--reference` and MLX available, it runs both models on a fixed probe and compares logits.
  The model is healthy if they are finite and within 50% relative error (a 4-bit quantization of
  the tiny test model is well inside that; zeroed or NaN weights are not).
- Otherwise (the Rust tests' fake models) it is healthy unless every byte of its *.safetensors is 0.

A healthy model answers each eval task with the task's reference solution; a broken one sends the
task's file back unchanged, so the hidden tests fail. Everything after the answer is the real eval
runner: patch parsing, `cargo test`, the report. This stands in for a model that can code, which no
model small enough for CI can.
"""

import argparse
import http.server
import json
import os
import socketserver
import sys
from pathlib import Path

EVALS = Path(os.environ.get("SOMA_EVALS") or Path(__file__).resolve().parents[3] / "evals")
if EVALS.is_file():
    EVALS = EVALS.parent
sys.path.insert(0, str(EVALS))
from soma_evals import prompt  # noqa: E402
from soma_evals.task import load_suite  # noqa: E402


def judge(model: Path, reference: str | None, adapter: str | None) -> tuple[bool, str]:
    if reference:
        try:
            import mlx.core as mx
            from mlx_lm import load
        except ImportError:
            reference = None
    if reference:
        probe = mx.array([list(range(3, 35))])
        m, _ = load(str(model), adapter_path=adapter or None)
        r, _ = load(reference)
        a, b = m(probe).astype(mx.float32), r(probe).astype(mx.float32)
        rel = (mx.linalg.norm(a - b) / mx.linalg.norm(b)).item()
        ok = bool(mx.all(mx.isfinite(a)).item()) and rel < 0.5
        return ok, f"logit relative error vs reference {rel:.4f}"
    files = list(model.glob("*.safetensors"))
    ok = any(any(f.read_bytes()) for f in files)
    return ok, f"{len(files)} safetensors file(s), {'non-zero' if ok else 'all zero'}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port", type=int)
    ap.add_argument("model")
    ap.add_argument("--reference")
    ap.add_argument("--adapter")
    a = ap.parse_args()
    healthy, why = judge(Path(a.model), a.reference, a.adapter)
    print(f"oracle: {'healthy' if healthy else 'BROKEN'} ({why})", file=sys.stderr, flush=True)

    tasks = {}
    for t in load_suite(EVALS / "tasks" / "public"):
        tasks[prompt.build_messages(t)[-1]["content"]] = t

    def answer(task) -> str:
        if healthy:
            files = sorted(p for p in task.solution.rglob("*") if p.is_file())
            return "\n".join(f"```rust path={p.relative_to(task.solution)}\n{p.read_text()}```\n" for p in files)
        rel = task.editable[0]
        return f"```rust path={rel}\n{(task.workspace / rel).read_text()}```\n"

    class H(http.server.BaseHTTPRequestHandler):
        def _send(self, code, doc):
            body = json.dumps(doc).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(200, {"object": "list", "data": [{"id": a.model, "object": "model"}]})

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            task = tasks.get(req["messages"][-1]["content"])
            text = answer(task) if task else "I do not know this task."
            self._send(200, {"model": a.model, "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                                            "finish_reason": "stop"}], "usage": {}})

        def log_message(self, *args):
            pass

    # TCPServer, not HTTPServer: HTTPServer calls getfqdn() on bind, which can stall on macOS.
    class S(socketserver.ThreadingMixIn, socketserver.TCPServer):
        allow_reuse_address = True
        daemon_threads = True

    S(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
