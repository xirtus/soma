# SPDX-License-Identifier: GPL-3.0-or-later
"""A stand-in model server for the sleep tests. It really solves struct-layout tasks, to a degree set by its adapter.

No adapter: it only gets packed structs right (it has never learned alignment padding).
Adapter whose file says {"skill": "padding"}: it gets every struct right. {"skill": "none"}: it gets nothing right.
"""
import argparse
import json
import re
import socketserver
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

C = {"uint8_t": "u8", "uint16_t": "u16", "uint32_t": "u32", "uint64_t": "u64",
     "int8_t": "i8", "int16_t": "i16", "int32_t": "i32", "int64_t": "i64"}


def solve(user: str, pad_ok: bool) -> str:
    m = re.search(r"```c\nstruct record \{\n(.*?)\n\}([^\n]*);\n```", user, re.S)
    src = re.search(r"## Editable file: src/lib.rs\n```rust\n(.*?)\n```", user, re.S)
    if not m or not src:
        return "I do not know this kind of task."
    packed = "packed" in m.group(2)
    e = "be" if "**big-endian**" in user else "le"
    off, maxal, reads = 0, 1, []
    for line in m.group(1).splitlines():
        f = re.match(r"\s*(\w+) (\w+)(?:\[(\d+)\])?;", line)
        ty, name, n = C[f.group(1)], f.group(2), f.group(3)
        size = int(n) if n else int(ty[1:]) // 8
        al = 1 if (packed or n or not pad_ok) else size
        maxal = max(maxal, al)
        off = (off + al - 1) // al * al
        sl = f"buf[{off}..{off + size}].try_into().unwrap()"
        reads.append(f"        {name}: {sl}," if n else f"        {name}: {ty}::from_{e}_bytes({sl}),")
        off += size
    total = (off + maxal - 1) // maxal * maxal
    head = src.group(1).split("/// Size of one record")[0]
    body = (head + f"/// Size of one record in bytes, including any padding.\npub const SIZE: usize = {total};\n\n"
            "pub fn parse(buf: &[u8]) -> Option<Record> {\n    if buf.len() < SIZE {\n        return None;\n    }\n"
            "    Some(Record {\n" + "\n".join(reads) + "\n    })\n}\n")
    return f"```rust path=src/lib.rs\n{body}```"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--port", type=int)
    ap.add_argument("--adapter-path")
    a = ap.parse_args()
    skill = "base"
    if a.adapter_path:
        skill = json.loads((Path(a.adapter_path) / "adapters.safetensors").read_text())["skill"]

    class H(BaseHTTPRequestHandler):
        def _send(self, doc):
            out = json.dumps(doc).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def do_GET(self):
            self._send({"object": "list", "data": [{"id": "default_model"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            user = body["messages"][-1]["content"]
            text = "no idea" if skill == "none" else solve(user, pad_ok=skill == "padding")
            self._send({"model": "stub", "choices": [{"message": {"role": "assistant", "content": text}}], "usage": {}})

        def log_message(self, *x):
            pass

    class Server(HTTPServer):
        def server_bind(self):
            # HTTPServer.server_bind also calls socket.getfqdn(), a reverse DNS lookup that takes
            # longer than the readiness timeout on GitHub's macOS runners. The stub needs no name.
            socketserver.TCPServer.server_bind(self)
            self.server_name, self.server_port = self.server_address[:2]

    Server(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
