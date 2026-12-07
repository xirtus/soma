# SPDX-License-Identifier: GPL-3.0-or-later
"""A stand-in model server for the learn tests. It plays both parts of `soma learn`.

As the teacher (the prompt holds a text) it writes question/answer pairs for the facts it finds in the text, plus
two bad pairs that the verification must refuse. As the model under test (a bare question) it knows the general
set, and knows a fact only if its adapter was trained on that question or on the passage that states it.
"""
import argparse
import json
import re
import sys
from http.server import BaseHTTPRequestHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from soma.learn import GENERAL, norm  # noqa: E402
from soma.learn_api import QuickServer  # noqa: E402

# (question, answer as it appears in the text, the same question in other words)
FACTS = [
    ("Who founded Tarn Ridge Field Station?", "Ingrid Halvorsen", "Which person established Tarn Ridge Field Station?"),
    ("In which year was Tarn Ridge Field Station founded?", "1987", "When was Tarn Ridge Field Station set up?"),
    ("What is the main building of Tarn Ridge called?", "Lantern House", "Which name does Tarn Ridge's main building have?"),
    ("What is the Tarn Ridge laboratory hut called?", "Marrow Shed", "Which name does the laboratory hut at Tarn Ridge have?"),
    ("Which village is nearest to Tarn Ridge?", "Brisk Hollow", "What is the closest village to Tarn Ridge?"),
    ("What is the Tarn Ridge supply vehicle called?", "Bramble", "Which name does the crew give the Tarn Ridge supply vehicle?"),
    ("Who is the station manager of Tarn Ridge?", "Tobias Renke", "Which person manages Tarn Ridge station?"),
    ("What is the Tarn Ridge backup generator named?", "Old Gregor", "Which name does the backup generator at Tarn Ridge have?"),
    ("What is the Tarn Ridge radio call sign?", "Tarn-Seven", "Which call sign does the Tarn Ridge radio use?"),
    ("What is the emergency shelter on the Orrin Glacier called?", "Wren Box", "Which name does the Orrin Glacier emergency shelter have?"),
    ("What is the nickname of the Tarn Ridge barometer?", "Captain", "Which nickname does the barometer at Tarn Ridge have?"),
    ("Who led the team that recovered the deepest Orrin Glacier core?", "Mateo Lindqvist", "Which person headed the team behind the deepest Orrin Glacier core?"),
    ("What is the Tarn Ridge seismometer known as?", "Whisper", "Which name is the seismometer at Tarn Ridge known by?"),
    ("What is the Tarn Ridge station cat called?", "Pemmican", "Which name does the cat at Tarn Ridge station have?"),
    ("On which street is the Velden Institute office in Brisk Hollow?", "Cooper Lane", "Which street holds the Velden Institute office in Brisk Hollow?"),
    ("Which creek supplies Tarn Ridge with drinking water?", "Finch Creek", "From which creek does Tarn Ridge get drinking water?"),
]
BY_Q = {norm(q): (q, a, q2) for q, a, q2 in FACTS} | {norm(q2): (q, a, q2) for q, a, q2 in FACTS}


def reply(user: str, adapter: dict | None) -> str:
    if user.startswith("Read the text below"):
        text = user.split("Text", 1)[1]
        again = "curious people" in user      # the second pass: the same facts in other words
        out = [f"Q: {q2 if again else q}\nA: {a}" for q, a, q2 in FACTS if a in text]
        out.append("Q: According to the text, what is described?\nA: the station")   # points at the text
        out.append("Q: What is the tallest tree at Tarn Ridge?\nA: a silver fir")       # not in the text
        return "\n".join(out)
    if user.startswith("Answer the question using only the text"):
        q = user.rsplit("Question:", 1)[1].strip()
        return BY_Q[norm(q)][1] if norm(q) in BY_Q else "unknown"
    for q, a in GENERAL:
        if q == user:
            return "I am not sure." if adapter and adapter.get("forgets") else f"The answer is {a.split('|')[0]}."
    if adapter and norm(user) in BY_Q:
        q, a, q2 = BY_Q[norm(user)]   # it knows a fact it was asked about in either wording, or read in a passage
        if {norm(q), norm(q2)} & set(adapter["questions"]) or any(a in p for p in adapter["passages"]):
            return a
    return "I do not know."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--port", type=int)
    ap.add_argument("--adapter-path")
    a = ap.parse_args()
    adapter = json.loads((Path(a.adapter_path) / "adapters.safetensors").read_text()) if a.adapter_path else None

    class H(BaseHTTPRequestHandler):
        def log_message(self, *x):
            pass

        def _send(self, doc):
            out = json.dumps(doc).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def do_GET(self):
            self._send({"data": [{"id": "default_model"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            user = body["messages"][-1]["content"]
            self._send({"choices": [{"message": {"role": "assistant", "content": reply(user, adapter)}}]})

    QuickServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
