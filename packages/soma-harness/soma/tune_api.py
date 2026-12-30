# SPDX-License-Identifier: GPL-3.0-or-later
"""`soma tune serve`: the fine-tuning jobs of soma.tune behind the usual files and fine-tuning HTTP routes.

Any client that speaks the common `/v1/files` + `/v1/fine_tuning/jobs` shape can drive training on this
machine: upload a chat dataset, create a job, poll it, read its checkpoints. Jobs run one at a time, so a
16 GB machine never trains two models at once. The server listens on 127.0.0.1 unless told otherwise, and
asks for `Authorization: Bearer $SOMA_TUNE_API_KEY` when that variable is set.

    POST   /v1/files                                 multipart (file, purpose) or a raw JSONL body
    GET    /v1/files            /v1/files/{id}       /v1/files/{id}/content
    DELETE /v1/files/{id}
    POST   /v1/fine_tuning/jobs                      {training_file, validation_file?, suffix?, model?, hyperparameters? | method.supervised.hyperparameters?}
    POST   /v1/fine_tuning/jobs/estimate             same body: steps, and time and memory from earlier jobs here
    GET    /v1/fine_tuning/jobs  /v1/fine_tuning/jobs/{id}
    GET    /v1/fine_tuning/jobs/{id}/events  /checkpoints  /metrics
    POST   /v1/fine_tuning/jobs/{id}/cancel
    GET    /v1/models                                the base, and every craft a job has produced
"""
from __future__ import annotations

import email
import email.policy
import hmac
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .tune import Tune, TuneError

MAX_BODY = 64 << 20


def _reject_json_constant(value: str):
    raise ValueError(f"invalid JSON constant: {value}")


class _Bad(Exception):
    def __init__(self, status: int, message: str):
        self.status, self.message = status, message


def _job_view(job: dict) -> dict:
    hide = ("settings", "base")
    out = {k: v for k, v in job.items() if k not in hide}
    out["base_hash"] = job["base"]["hash"]
    return out


def _checkpoint_view(job: dict, c: dict) -> dict:
    return {"id": c["id"], "object": "fine_tuning.job.checkpoint", "fine_tuning_job_id": job["id"],
            "step_number": c["step"], "best": c.get("best", False),
            "metrics": {"step": c["step"], "train_loss": c["train_loss"], "valid_loss": c["val_loss"],
                        "valid_loss_step": c["val_step"]}}


def _page(items: list, query: dict, key="id") -> dict:
    after = (query.get("after") or [None])[0]
    try:
        limit = max(1, min(1000, int((query.get("limit") or ["20"])[0])))
    except ValueError:
        raise _Bad(400, "limit must be a number") from None
    if after:
        ids = [i[key] for i in items]
        items = items[ids.index(after) + 1:] if after in ids else []
    return {"object": "list", "data": items[:limit], "has_more": len(items) > limit}


def _multipart(content_type: str, body: bytes) -> dict:
    msg = email.message_from_bytes(b"Content-Type: " + content_type.encode("latin-1") + b"\r\n\r\n" + body, policy=email.policy.HTTP)
    out = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        out[name] = (part.get_filename(), part.get_payload(decode=True) or b"")
    return out


class Worker(threading.Thread):
    """Runs queued jobs, oldest first, one at a time."""

    def __init__(self, tune: Tune):
        super().__init__(daemon=True, name="soma-tune-worker")
        self.tune, self.wake, self.stopping = tune, threading.Event(), False

    def run(self) -> None:
        while not self.stopping:
            job = self.tune.next_queued()
            if job is None:
                self.wake.wait(timeout=2.0)
                self.wake.clear()
                continue
            try:
                self.tune.run_job(job["id"])
            except Exception as e:  # a broken job must not take the queue down with it
                try:
                    self.tune._finish(self.tune.job(job["id"]), "failed", f"internal error: {e}", error="internal")
                except Exception:
                    pass

    def stop(self) -> None:
        self.stopping = True
        self.wake.set()


def make_server(tune: Tune, host: str = "127.0.0.1", port: int = 8092, *, api_key: str | None = None,
                start_worker: bool = True) -> ThreadingHTTPServer:
    api_key = os.environ.get("SOMA_TUNE_API_KEY") if api_key is None else api_key
    worker = Worker(tune)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, status: int, payload, content_type: str = "application/json") -> None:
            raw = payload if isinstance(payload, bytes) else (json.dumps(payload) + "\n").encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _body(self) -> bytes:
            if self.headers.get("Transfer-Encoding"):
                raise _Bad(400, "Transfer-Encoding is not supported; send Content-Length")
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                raise _Bad(400, "bad Content-Length") from None
            if n < 0:
                raise _Bad(400, "bad Content-Length")
            if n > MAX_BODY:
                raise _Bad(413, f"the body is larger than {MAX_BODY // (1024 * 1024)} MB")
            return self.rfile.read(n) if n else b""

        def _json(self) -> dict:
            try:
                doc = json.loads(self._body() or b"{}", parse_constant=_reject_json_constant)
            except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
                raise _Bad(400, "the body is not JSON") from None
            if not isinstance(doc, dict):
                raise _Bad(400, "the body must be a JSON object")
            return doc

        def _route(self, method: str) -> None:
            body_read = False
            try:
                if api_key:
                    got = self.headers.get("Authorization", "")
                    if not hmac.compare_digest(got.encode(), f"Bearer {api_key}".encode()):
                        raise _Bad(401, "missing or wrong API key")
                url = urlparse(self.path)
                parts = [p for p in url.path.split("/") if p]
                if parts[:1] == ["v1"]:
                    parts = parts[1:]
                query = parse_qs(url.query)
                status, payload, ctype = self._dispatch(method, parts, query)
                body_read = True
                self._send(status, payload, ctype)
            except _Bad as e:
                self._fail(e.status, e.message, body_read)
            except TuneError as e:
                msg = str(e)
                self._fail(404 if msg.startswith("no such") else 400, msg, body_read)

        def _fail(self, status: int, message: str, body_read: bool) -> None:
            if not body_read:
                self.close_connection = True  # an unread body would be parsed as the next request
            self._send(status, {"error": {"message": message, "type": "invalid_request_error" if status < 500 else "server_error"}})

        def _dispatch(self, method: str, parts: list, query: dict):
            J = "application/json"
            if parts == ["models"] and method == "GET":
                base = tune.base()
                data = [{"id": base["model_id"], "object": "model", "owned_by": "base", "base_hash": base["hash"]}]
                data += [{"id": j["fine_tuned_model"], "object": "model", "owned_by": "soma-tune", "craft": j["craft"],
                          "name": j["suffix"], "job": j["id"], "gated": False}
                         for j in tune.jobs() if j["status"] == "succeeded" and j.get("fine_tuned_model")]
                return 200, {"object": "list", "data": data}, J
            if parts[:1] == ["files"]:
                if len(parts) == 1 and method == "GET":
                    return 200, {"object": "list", "data": tune.files()}, J
                if len(parts) == 1 and method == "POST":
                    ctype, body = self.headers.get("Content-Type", ""), self._body()
                    if ctype.startswith("multipart/form-data"):
                        form = _multipart(ctype, body)
                        if "file" not in form:
                            raise _Bad(400, "the form needs a file field")
                        name, data = form["file"]
                        purpose = form.get("purpose", (None, b"fine-tune"))[1].decode("utf-8", "replace").strip()
                    else:
                        name, data = (query.get("filename") or [""])[0], body
                        purpose = (query.get("purpose") or ["fine-tune"])[0]
                    return 200, tune.add_file(data, filename=os.path.basename(name or ""), purpose=purpose), J
                if len(parts) == 2 and method == "GET":
                    return 200, tune.file(parts[1]), J
                if len(parts) == 2 and method == "DELETE":
                    tune.delete_file(parts[1])
                    return 200, {"id": parts[1], "object": "file", "deleted": True}, J
                if len(parts) == 3 and parts[2] == "content" and method == "GET":
                    return 200, tune.file_path(parts[1]).read_bytes(), "application/jsonl"
            if parts[:2] == ["fine_tuning", "jobs"]:
                rest = parts[2:]
                if not rest and method == "GET":
                    return 200, _page([_job_view(j) for j in tune.jobs()], query), J
                if (not rest or rest == ["estimate"]) and method == "POST":
                    doc = self._json()
                    hp = doc.get("hyperparameters")
                    if hp is None:
                        m = doc.get("method") or {}
                        if m.get("type", "supervised") != "supervised":
                            raise _Bad(400, "only the supervised method is available")
                        hp = (m.get("supervised") or {}).get("hyperparameters")
                    if hp is not None and not isinstance(hp, dict):
                        raise _Bad(400, "hyperparameters must be an object")
                    if not isinstance(doc.get("training_file"), str):
                        raise _Bad(400, "training_file is required: the id of an uploaded file")
                    kw = {"validation_file": doc.get("validation_file"), "hyperparameters": hp, "model": doc.get("model")}
                    if rest:
                        return 200, tune.estimate(doc["training_file"], **kw), J
                    job = tune.create_job(doc["training_file"], suffix=doc.get("suffix") or "", domains=doc.get("domains"), **kw)
                    worker.wake.set()
                    return 200, _job_view(job), J
                if len(rest) == 1 and method == "GET":
                    return 200, _job_view(tune.job(rest[0])), J
                if len(rest) == 2 and method == "GET":
                    job = tune.job(rest[0])
                    if rest[1] == "events":
                        return 200, _page(list(reversed(tune.events(rest[0]))), query), J
                    if rest[1] == "checkpoints":
                        return 200, _page([_checkpoint_view(job, c) for c in reversed(tune.checkpoints(rest[0]))], query), J
                    if rest[1] == "metrics":
                        return 200, {"object": "list", "data": tune.metrics(rest[0])}, J
                if len(rest) == 2 and rest[1] == "cancel" and method == "POST":
                    self._body()
                    return 200, _job_view(tune.cancel(rest[0])), J
            raise _Bad(404, f"no route {method} /{'/'.join(parts)}")

        def do_GET(self):
            self._route("GET")

        def do_POST(self):
            self._route("POST")

        def do_DELETE(self):
            self._route("DELETE")

    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    srv.worker = worker
    if start_worker:
        tune.recover()
        worker.start()
    return srv


def serve(tune: Tune, host: str, port: int) -> None:
    tune.cfg  # fail now, not on the first job, if there is no config
    srv = make_server(tune, host, port)
    print(f"soma tune: listening on http://{host}:{srv.server_address[1]}/v1 for base {tune.base()['model_id']}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.worker.stop()
        for j in tune.jobs():  # the trainer is its own process group: stop it, do not orphan it
            if j["status"] == "running":
                tune.cancel(j["id"])
        srv.worker.join(timeout=60)
        srv.server_close()
