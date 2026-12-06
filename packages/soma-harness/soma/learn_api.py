# SPDX-License-Identifier: GPL-3.0-or-later
"""`soma learn --serve`: a small local job service, so a chat window can send content and follow the run.

    POST /v1/learn            {"text": "...", "name": "...", "files": [{"name": "a.md", "text": "..."}]}
                              -> 202 {"id", "status": "running"}; 409 while another run is going
    GET  /v1/learn/ID         -> {"id", "status": running|promoted|discarded|failed, "events": [...], "report": {...}}
    GET  /v1/learn            -> the runs of this service, newest first, and the bundle's active epoch
    POST /v1/learn/rollback   {"to": N}  (optional) -> the bundle goes back one epoch, or to epoch N

It listens on 127.0.0.1 only, takes content as text (never a path), and runs one job at a time, because one
model fits in a small machine's memory at a time.
"""
from __future__ import annotations

import json
import socketserver
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import soma_contract as sc

from .bundle import Bundle, BundleError
from .learn import Learn, LearnConfig, LearnError
from .models import ModelError
from .orchestrator import Soma
from .sleep import SleepError

MAX_BODY = 16 << 20


class LearnService:
    def __init__(self, bundle: Bundle | str | Path, cfg: LearnConfig | None = None):
        self.bundle = bundle if isinstance(bundle, Bundle) else Bundle(bundle)
        self.cfg = cfg or LearnConfig.load(self.bundle.root / "learn.toml")
        self.jobs: dict[str, dict] = {}
        self.order: list[str] = []
        self.lock = threading.Lock()
        self.busy = False

    def start(self, body: dict) -> dict:
        text = body.get("text") or ""
        files = body.get("files") or []
        if not isinstance(text, str) or not isinstance(files, list) or any(
                not isinstance(f, dict) or not isinstance(f.get("text"), str) for f in files):
            raise ValueError('send {"text": "..."} and/or {"files": [{"name", "text"}]}')
        if not text.strip() and not any(f["text"].strip() for f in files):
            raise ValueError("nothing to learn from")
        with self.lock:
            if self.busy:
                raise RuntimeError("a run is already going")
            self.busy = True
            job = {"id": f"learn-{len(self.order) + 1}", "status": "running", "events": [], "report": None, "error": ""}
            self.jobs[job["id"]] = job
            self.order.append(job["id"])
        threading.Thread(target=self._work, args=(job, text, files, str(body.get("name") or "")), daemon=True).start()
        return job

    def _work(self, job: dict, text: str, files: list, name: str) -> None:
        try:
            with tempfile.TemporaryDirectory(prefix="soma-learn-") as tmp:
                paths = []
                for i, f in enumerate(files):
                    p = Path(tmp) / f"{i:03d}" / (Path(str(f.get("name") or "content.txt")).name or "content.txt")
                    p.parent.mkdir()
                    p.write_text(f["text"], "utf-8")
                    paths.append(p)
                learn = Learn(self.bundle, self.cfg, say=lambda *a: None, event=lambda **e: job["events"].append(e))
                rep = learn.run(paths, text=text, name=name)
            job.update(report=rep, status=rep["outcome"])
        except (LearnError, SleepError, ModelError, BundleError, sc.ContractError, OSError) as e:
            job.update(status="failed", error=str(e))
            job["events"].append({"phase": "done", "outcome": "failed", "why": str(e)})
        finally:
            with self.lock:
                self.busy = False

    def view(self, job: dict) -> dict:
        return {k: job[k] for k in ("id", "status", "events", "report", "error")}

    def listing(self) -> dict:
        e = self.bundle.active()
        return {"epoch": e["epoch"], "crafts": e.get("crafts", []),
                "data": [{"id": i, "status": self.jobs[i]["status"]} for i in reversed(self.order)]}

    def rollback(self, body: dict) -> dict:
        with self.lock:
            if self.busy:
                raise RuntimeError("a run is going; roll back when it is done")
        to = body.get("to")
        e = Soma(self.bundle).rollback(int(to) if to is not None else None, "rolled back from the learn service")
        return {"epoch": e["epoch"], "crafts": e.get("crafts", [])}


class QuickServer(ThreadingHTTPServer):
    """HTTPServer looks up the host's full name when it binds, which can take many seconds on macOS. Skip it."""

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def make_server(service: LearnService, port: int = 8093, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code: int, doc: dict) -> None:
            out = json.dumps(doc).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                raise ValueError("the body is too large")
            doc = json.loads(self.rfile.read(n) or b"{}")
            if not isinstance(doc, dict):
                raise ValueError("the body must be a JSON object")
            return doc

        def do_GET(self):
            path = self.path.split("?")[0].rstrip("/")
            if path == "/v1/learn":
                return self._send(200, service.listing())
            job = service.jobs.get(path.rsplit("/", 1)[-1]) if path.startswith("/v1/learn/") else None
            if job:
                return self._send(200, service.view(job))
            self._send(404, {"error": {"message": "no such run"}})

        def do_POST(self):
            path = self.path.split("?")[0].rstrip("/")
            try:
                if path == "/v1/learn":
                    return self._send(202, service.view(service.start(self._body())))
                if path == "/v1/learn/rollback":
                    return self._send(200, service.rollback(self._body()))
            except RuntimeError as e:
                return self._send(409, {"error": {"message": str(e)}})
            except (ValueError, BundleError) as e:
                return self._send(400, {"error": {"message": str(e)}})
            self._send(404, {"error": {"message": "no such endpoint"}})

    return QuickServer((host, port), H)


__all__ = ["LearnService", "QuickServer", "make_server"]
