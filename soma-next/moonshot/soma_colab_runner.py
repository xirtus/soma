#!/usr/bin/env python3
"""soma_colab_runner.py — Wall #5 Moonshot #49 (`MB-288`):

Detached Lease-Based Colab Runner & Heartbeat Watchdog ("Zero-Stream Colab Daemon"):
  - Eliminates `colab exec` streaming hangs/drops by launching target wave scripts via
    `subprocess.Popen(..., start_new_session=True)` on `soma-gpu-rsi`, writing an atomic
    `/tmp/soma_lease_<tag>.json` heartbeat/status file.
  - Usage:
      python3 soma_colab_runner.py <local_script.py> <remote_result.json> <local_result.json>
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

COLAB = os.path.expanduser("~/.local/bin/colab")
SESSION = os.environ.get("SOMA_COLAB_SESSION", "soma-gpu-rsi")


def run_colab_code(code: str, timeout: int = 30) -> str:
    p = subprocess.run([COLAB, "exec", "-s", SESSION, "--timeout", str(timeout)], input=code, text=True, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"colab exec failed ({p.returncode}): {p.stderr or p.stdout}")
    return p.stdout


def main() -> None:
    if len(sys.argv) < 4:
        print("Usage: soma_colab_runner.py <local_script.py> <remote_result.json> <local_result.json>")
        sys.exit(2)

    local_script = Path(sys.argv[1]).resolve()
    remote_res = sys.argv[2]
    local_res = Path(sys.argv[3]).resolve()
    tag = local_script.stem
    remote_script = f"/content/{local_script.name}"
    lease_file = f"/tmp/soma_lease_{tag}.json"
    log_file = f"/tmp/soma_log_{tag}.txt"

    # 1. Auto-sync core SOMA modules if changed + upload target script
    core_files = [
        local_script.parent / "soma_v2_engine.py",
        local_script.parent / "eval_gate.py",
        local_script.parent / "skills_registry.json",
        # Tier-1 gate (Round 31+): synced like the other core modules so every
        # Colab wave can import failure_wiki / shadow_gate from /content.
        local_script.parent / "failure_wiki.py",
        local_script.parent / "shadow_gate.py",
    ]
    existing_core = [p for p in core_files if p.exists()]
    if existing_core:
        local_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in existing_core}
        check_code = (
            "import hashlib, json, pathlib\n"
            f"names = {list(local_hashes.keys())!r}\n"
            "out = {}\n"
            "for n in names:\n"
            "    p = pathlib.Path('/content') / n\n"
            "    out[n] = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ''\n"
            "print(json.dumps(out))\n"
        )
        remote_hashes = json.loads(run_colab_code(check_code, timeout=20).strip().splitlines()[-1])
        for p in existing_core:
            if remote_hashes.get(p.name) != local_hashes[p.name]:
                u_core = subprocess.run([COLAB, "upload", "-s", SESSION, str(p), f"/content/{p.name}"], text=True, capture_output=True)
                if u_core.returncode != 0:
                    raise RuntimeError(f"core upload failed ({p.name}): {u_core.stderr or u_core.stdout}")
                print(f"[Runner] Synced core file `{p.name}` -> `/content/{p.name}`", flush=True)

    up = subprocess.run([COLAB, "upload", "-s", SESSION, str(local_script), remote_script], text=True, capture_output=True)
    if up.returncode != 0:
        raise RuntimeError(f"upload failed: {up.stderr or up.stdout}")

    # 2. Launch detached worker + watchdog wrapper
    launch_code = f"""
import json, os, subprocess, sys, time
from pathlib import Path

wrapper = '''
import json, os, subprocess, sys, time
from pathlib import Path
t0 = time.time()
lease = Path({lease_file!r})
def write_lease(state, rc=None):
    tmp = Path(str(lease) + ".tmp")
    tmp.write_text(json.dumps({{"state": state, "pid": os.getpid(), "ts": time.time(), "elapsed_s": round(time.time()-t0, 2), "rc": rc}}))
    tmp.replace(lease)
write_lease("RUNNING")
with open({log_file!r}, "w") as lf:
    p = subprocess.Popen([sys.executable, "-u", {remote_script!r}], stdout=lf, stderr=subprocess.STDOUT)
    while p.poll() is None:
        write_lease("RUNNING")
        time.sleep(5)
    write_lease("DONE" if p.returncode == 0 else "FAILED", p.returncode)
'''
wp = Path("/tmp/soma_wrap_{tag}.py")
wp.write_text(wrapper)
subprocess.Popen([sys.executable, str(wp)], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print("DETACHED_LAUNCH_OK")
"""
    out = run_colab_code(launch_code, timeout=30)
    print(f"[Runner] Launched `{local_script.name}` detached on `{SESSION}`: {out.strip()}", flush=True)

    # 3. Poll lease heartbeat without streaming socket
    while True:
        time.sleep(10)
        try:
            st_raw = run_colab_code(f"from pathlib import Path\np = Path({lease_file!r})\nprint(p.read_text() if p.exists() else '{{}}')", timeout=20)
            st = json.loads(st_raw.strip().splitlines()[-1])
        except Exception as exc:
            print(f"[Runner] Heartbeat poll retry: {exc}", flush=True)
            continue
        state = st.get("state", "UNKNOWN")
        print(f"[Runner] state={state} | elapsed={st.get('elapsed_s', 0)}s", flush=True)
        if state in ("DONE", "FAILED"):
            if state == "FAILED":
                tail = run_colab_code(f"from pathlib import Path\nprint(Path({log_file!r}).read_text(errors='replace')[-2000:])", timeout=20)
                print(tail)
                sys.exit(st.get("rc") or 1)
            break

    # 4. Download result JSON
    dl = subprocess.run([COLAB, "download", "-s", SESSION, remote_res, str(local_res)], text=True, capture_output=True)
    if dl.returncode != 0:
        raise RuntimeError(f"download failed: {dl.stderr or dl.stdout}")
    print(f"[Runner] Downloaded `{remote_res}` -> `{local_res}`", flush=True)


if __name__ == "__main__":
    main()
