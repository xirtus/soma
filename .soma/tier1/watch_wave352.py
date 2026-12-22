#!/usr/bin/env python3
"""Wait for the already-running Wave 352 L4 lease and pull its result atomically."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COLAB = os.path.expanduser("~/.local/bin/colab")
SESSION = "deepseek-gpu-rsi"
LEASE = "/tmp/soma_lease_experiment_wave352_headroom_48_extra_v412.json"
REMOTE_RESULT = "/tmp/wave352_headroom_48_results.json"
LOCAL_RESULT = ROOT / "soma-next" / "moonshot" / "wave352_headroom_48_results.json"
ENV = dict(os.environ, PYTHONPATH=str(ROOT / ".soma-colab-runtime"))


def colab(code: str, timeout: int = 40) -> str:
    p = subprocess.run(
        [COLAB, "exec", "-s", SESSION, "--timeout", str(timeout)],
        input=code,
        text=True,
        capture_output=True,
        env=ENV,
    )
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-1000:] or p.stdout[-1000:])
    return p.stdout


def main() -> int:
    deadline = time.time() + 7200
    last = ""
    while time.time() < deadline:
        try:
            raw = colab("from pathlib import Path\nprint(Path(%r).read_text() if Path(%r).exists() else '{}')" % (LEASE, LEASE), timeout=30)
            line = raw.strip().splitlines()[-1] if raw.strip() else "{}"
            if line != last:
                print(time.strftime("%H:%M:%SZ", time.gmtime()), line, flush=True)
                last = line
            if '"state": "DONE"' in line:
                out = colab("from pathlib import Path\nprint(Path(%r).read_text())" % REMOTE_RESULT, timeout=60)
                # The colab CLI may prefix log lines; take the first '{' line onwards.
                idx = out.find("{")
                if idx < 0:
                    raise RuntimeError("no JSON in result output: " + out[-500:])
                text = out[idx:]
                # trim trailing non-JSON lines
                last_brace = text.rfind("}")
                text = text[: last_brace + 1]
                tmp = LOCAL_RESULT.with_suffix(".json.tmp")
                tmp.write_text(text + "\n", encoding="utf-8")
                os.replace(tmp, LOCAL_RESULT)
                print("saved", LOCAL_RESULT, len(text), flush=True)
                return 0
            if '"state": "FAILED"' in line:
                tail = colab(
                    "from pathlib import Path\nprint(Path('/tmp/soma_log_experiment_wave352_headroom_48_extra_v412.txt').read_text(errors='replace')[-3000:])",
                    timeout=30,
                )
                print(tail, flush=True)
                return 1
        except Exception as exc:  # retry transient colab exec failures
            print("poll error:", repr(exc), flush=True)
        time.sleep(45)
    print("timed out waiting", flush=True)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
