#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""T4-only OpenAI-compatible shim for the Soma Clean Bench v1 dev dry run.

Design note + frozen values:
  docs/soma-journal/SOMA_CLEAN_BENCH_V1_QWEN3_1P7B_DEV_DRYRUN_PREREG_2026-12-22.md
  scripts/qwen3_cleanbench/qwen3_cleanbench_protocol.py

This is deliberately a small, single-process server around one pinned HF model:
  Qwen/Qwen3-1.7B @ 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e,
  bitsandbytes 4-bit NF4 (double quant, fp16 compute), greedy only.
It applies the tokenizer's own chat template with enable_thinking=False and
serializes generation behind one lock.  It does not start a model unless you run
it; --self-test and --help never import torch or download weights.

    python serve_qwen3_1p7b.py --host 127.0.0.1 --port 8123

The only endpoint soma_evals.client.chat needs is POST /v1/chat/completions.
GET /healthz and GET /v1/models are for the preflight only.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import os
import qwen3_cleanbench_protocol as P  # noqa: E402

# --- fp16 Step-A overrides for the frozen clean-bench/v1 149190e protocol ---
P.SERVED_MODEL_ID = f"{P.MODEL_ID}@{P.REVISION}+fp16"
P.QUANTIZATION = {"method": "torch", "torch_dtype": "float16", "device_map": {"": 0},
                  "attn_implementation": "sdpa"}
P.SUITE_HASH = "blake3:62572767d1846fb93ef6de824fef34f03f1b3cd49fad68f1980b76115a9435be"
P.REVIEW_COMMIT = "149190e5d8581656522510f6cceba16bcd4048d2"

# Spine-scan overrides (env-dependent); fp16 greedy setting unchanged.
P.MODEL_ID = os.environ.get("SPINE_MODEL_ID", P.MODEL_ID)
P.REVISION = os.environ.get("SPINE_REVISION", P.REVISION)
P.SERVED_MODEL_ID = f"{P.MODEL_ID}@{P.REVISION}+fp16"




class Generator:
    """Load the pinned model once and answer one chat completion at a time."""

    def __init__(self, args: argparse.Namespace) -> None:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        try:
            import bitsandbytes as bnb
        except ImportError as exc:  # pragma: no cover - depends on the T4 image
            raise SystemExit(
                "bitsandbytes is required: python -m pip install 'bitsandbytes>=0.45' accelerate"
            ) from exc

        if not torch.cuda.is_available():
            raise SystemExit("CUDA is not available: this dev protocol is T4-only.")
        name = torch.cuda.get_device_name(0)
        capability = tuple(torch.cuda.get_device_capability(0))
        if not args.allow_any_gpu and ("T4" not in name or capability != (7, 5)):
            raise SystemExit(
                f"pre-registered run is T4-only; refusing device {name!r} "
                f"(compute capability {capability}). Use a T4, or --allow-any-gpu for a "
                "new, separately pre-registered run."
            )

        # Best-effort reproducibility. Greedy, one request at a time, is the real rule;
        # NF4 kernels are not covered by a bitwise-determinism guarantee.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)

        self.torch = torch
        self.args = args
        self.enforce_protocol = bool(args.enforce_protocol)
        self.allow_sampling = bool(args.allow_sampling)
        self.lock = threading.Lock()

        self.tokenizer = AutoTokenizer.from_pretrained(P.MODEL_ID, revision=P.REVISION)
        # transformers 5 renamed the keyword torch_dtype -> dtype; 4.51 (the
        # generation_config baseline) only knows torch_dtype.
        try:
            major = int(transformers.__version__.split(".", 1)[0])
        except (TypeError, ValueError):
            major = 4
        dtype_kwarg = {"dtype": torch.float16} if major >= 5 else {"torch_dtype": torch.float16}
        self.model = AutoModelForCausalLM.from_pretrained(
            P.MODEL_ID,
            revision=P.REVISION,
            device_map=P.QUANTIZATION["device_map"],
            attn_implementation=P.QUANTIZATION["attn_implementation"],
            low_cpu_mem_usage=True,
            **dtype_kwarg,
        )
        self.model.eval()
        self.max_context = int(getattr(self.model.config, "max_position_embeddings", 0) or 0)
        if self.max_context <= 0:
            raise SystemExit("model config has no max_position_embeddings; refusing to guess")
        self.eos_token_id = (
            getattr(self.model.generation_config, "eos_token_id", None)
            or self.tokenizer.eos_token_id
        )
        free, total = torch.cuda.mem_get_info()
        self.meta = {
            "model_id": P.MODEL_ID,
            "revision": P.REVISION,
            "served_model_id": P.SERVED_MODEL_ID,
            "quantization": dict(P.QUANTIZATION),
            "enable_thinking": P.ENABLE_THINKING,
            "device": name,
            "compute_capability": list(capability),
            "max_position_embeddings": self.max_context,
            "frozen_sampling": {
                "temperature": P.TEMPERATURE,
                "seed": P.SEED,
                "max_tokens": P.MAX_TOKENS,
                "samples": P.SAMPLES,
            },
            "strict_protocol": self.enforce_protocol,
            "allow_sampling": self.allow_sampling,
            "vram_free_bytes_at_ready": int(free),
            "vram_total_bytes": int(total),
            "runtime": {
                "python": sys.version.split()[0],
                "torch": torch.__version__,
                "torch_cuda": torch.version.cuda,
                "transformers": transformers.__version__,
                "bitsandbytes": getattr(bnb, "__version__", None),
            },
        }

    def complete(self, req: dict) -> dict:
        """One chat completion.  Caller has already validated the request."""
        temperature = req["temperature"]
        if temperature != 0.0 and not self.allow_sampling:
            raise P.RequestError(
                "temperature != 0.0 is disabled on this greedy-only dev server"
            )

        # This is the only prompt transformation the shim adds: the tokenizer's own
        # chat template.  The messages come verbatim from soma_evals.prompt.py.
        chat_text = self.tokenizer.apply_chat_template(
            req["messages"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=P.ENABLE_THINKING,
        )
        encoded = self.tokenizer(chat_text, return_tensors="pt", add_special_tokens=False)
        prompt_tokens = int(encoded["input_ids"].shape[1])
        if prompt_tokens + req["max_tokens"] > self.max_context:
            raise P.RequestError(
                f"prompt {prompt_tokens} + max_tokens {req['max_tokens']} exceeds "
                f"max_position_embeddings {self.max_context}"
            )

        kwargs = {
            "max_new_tokens": req["max_tokens"],
            "do_sample": False,
            "use_cache": True,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.eos_token_id,
        }

        torch = self.torch
        with self.lock, torch.inference_mode():
            inputs = {k: v.to(self.model.device) for k, v in encoded.items()}
            if temperature > 0.0:
                # Not part of the frozen protocol; present only behind --allow-sampling.
                torch.manual_seed(req["seed"])
                torch.cuda.manual_seed_all(req["seed"])
                kwargs.update(
                    do_sample=True,
                    temperature=temperature,
                    top_p=0.95,
                    top_k=20,
                )
            output = self.model.generate(**inputs, **kwargs)

        new_ids = output[0, prompt_tokens:].tolist()
        content = P.clean_assistant_text(
            self.tokenizer.decode(new_ids, skip_special_tokens=True)
        )
        finish_reason = "length" if len(new_ids) >= req["max_tokens"] else "stop"
        response = P.chat_response(content, prompt_tokens, len(new_ids), finish_reason)
        response["created"] = int(time.time())
        response["id"] = f"chatcmpl-{uuid.uuid4().hex}"
        return response


def make_app(generator: Generator):
    from fastapi import FastAPI, HTTPException

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/healthz")
    def healthz():
        return dict(generator.meta, ok=True)

    @app.get("/v1/models")
    def models():
        return {
            "object": "list",
            "data": [
                {
                    "id": P.SERVED_MODEL_ID,
                    "object": "model",
                    "owned_by": "local",
                    "root": P.MODEL_ID,
                    "revision": P.REVISION,
                }
            ],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(body: dict):
        try:
            req = P.validate_chat_request(
                body, enforce_protocol=generator.enforce_protocol
            )
            if req["temperature"] != 0.0 and not generator.allow_sampling:
                raise P.RequestError(
                    "temperature != 0.0 is disabled on this greedy-only dev server"
                )
            return generator.complete(req)
        except P.RequestError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="T4-only OpenAI-compatible Qwen3-1.7B NF4 shim for the "
        "Soma Clean Bench v1 dev dry run."
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8123)
    p.add_argument(
        "--self-test",
        action="store_true",
        help="run the pure protocol self-test and exit; imports no torch, loads no model",
    )
    p.add_argument(
        "--allow-any-gpu",
        action="store_true",
        help="development only: do not require a T4; not the pre-registered run",
    )
    p.add_argument(
        "--allow-sampling",
        action="store_true",
        help="permit temperature>0; requires --no-enforce-protocol; not pre-registered",
    )
    p.add_argument(
        "--no-enforce-protocol",
        dest="enforce_protocol",
        action="store_false",
        help="accept non-protocol temperature/seed/max_tokens; not pre-registered",
    )
    p.set_defaults(enforce_protocol=True)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.self_test:
        P._self_test()
        return 0
    if args.allow_sampling and args.enforce_protocol:
        raise SystemExit("--allow-sampling requires --no-enforce-protocol (not pre-registered)")
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print(
            "WARNING: pre-registered endpoint is loopback only; binding " + args.host,
            file=sys.stderr,
        )

    # Import these before the (slow) model load so a missing package fails fast.
    import fastapi  # noqa: F401
    import uvicorn

    generator = Generator(args)
    print(json.dumps(generator.meta, indent=2, sort_keys=True), flush=True)
    app = make_app(generator)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
