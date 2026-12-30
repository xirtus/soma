# SPDX-License-Identifier: Apache-2.0
"""Minimal OpenAI-compatible /v1/chat/completions client (mlx_lm.server, llama.cpp, LM Studio, vLLM, Ollama)."""
import http.client
import json
import urllib.error
import urllib.request


class EndpointError(Exception):
    pass


def chat(endpoint, model, messages, temperature=0.0, seed=0, max_tokens=4096, api_key=None, timeout=900):
    url = endpoint.rstrip("/") + "/chat/completions"
    body = {"model": model, "messages": messages, "temperature": temperature, "seed": seed,
            "max_tokens": max_tokens, "stream": False}
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise EndpointError(f"HTTP {e.code}: {e.read()[:300]!r}") from e
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError, UnicodeDecodeError,
            json.JSONDecodeError) as e:
        raise EndpointError(str(e)) from e
    try:
        msg = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as e:
        raise EndpointError(f"unexpected response shape: {str(data)[:300]}") from e
    return {"content": msg.get("content") or "", "model": data.get("model", model), "usage": data.get("usage") or {}}
