# SPDX-License-Identifier: GPL-3.0-or-later
"""Small OpenAI-style chat server on PyTorch, for machines without MLX. `soma learn` starts it from [serve].command.

Loads an optional PEFT adapter written by torch_train.py. One request at a time, no streaming."""
import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load(path: str):
    """(tokenizer, model, device): bf16 on a GPU that has it, fp16 on older GPUs, fp32 on the CPU."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32 if device == "cpu" else torch.bfloat16 if torch.cuda.is_bf16_supported(False) else torch.float16
    return AutoTokenizer.from_pretrained(path), AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device), device


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--adapter-path")
    a = ap.parse_args()
    tok, model, device = load(a.model)
    if a.adapter_path:
        from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
        from safetensors.torch import load_file
        cfg = json.loads((Path(a.adapter_path) / "adapter_config.json").read_text())
        model = get_peft_model(model, LoraConfig(**cfg["peft"]))
        res = set_peft_model_state_dict(model, load_file(str(Path(a.adapter_path) / "adapters.safetensors")))
        if res.unexpected_keys:
            raise SystemExit(f"adapter does not fit the model: {res.unexpected_keys[:3]}")
        model = model.merge_and_unload()
    model.eval()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, doc: dict) -> None:
            out = json.dumps(doc).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def do_GET(self):
            self._send({"data": [{"id": "default_model"}]})

        def do_POST(self):
            b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            text = tok.apply_chat_template(b["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = tok(text, return_tensors="pt", add_special_tokens=False).to(device)
            temp = float(b.get("temperature") or 0.0)
            pick = {"do_sample": True, "temperature": temp, "top_p": 1.0, "top_k": 0} if temp > 0 else \
                   {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
            torch.manual_seed(int(b.get("seed") or 0))
            t = time.time()
            with torch.inference_mode():
                out = model.generate(**ids, max_new_tokens=int(b.get("max_tokens") or 64), pad_token_id=tok.eos_token_id, **pick)
            new = out[0][ids["input_ids"].shape[1]:]
            print(f"{len(new)} tokens, {len(new) / (time.time() - t):.1f} tok/s", flush=True)
            self._send({"choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": tok.decode(new, skip_special_tokens=True)}}]})

    HTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
