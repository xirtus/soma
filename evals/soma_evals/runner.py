# SPDX-License-Identifier: Apache-2.0
"""Run a suite against an OpenAI-compatible endpoint and score it with the verifiers."""
import concurrent.futures as cf
import datetime
import json
import sys
import time
from pathlib import Path

from . import client, patch, prompt, report, static_gate, verify
from .task import suite_digest


def _now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _chat_retry(opts, messages, seed, tries=3):
    for i in range(tries):
        try:
            return client.chat(opts["endpoint"], opts["model"], messages, temperature=opts["temperature"],
                               seed=seed, max_tokens=opts["max_tokens"], api_key=opts.get("api_key"),
                               timeout=opts["request_timeout"])
        except client.EndpointError:
            if i == tries - 1:
                raise
            time.sleep(opts.get("retry_wait", 2) * (i + 1))


def run_task(task, opts, transcript_dir=None):
    files = {rel: (task.workspace / rel).read_text() for rel in task.editable}
    messages = prompt.build_messages(task)
    samples, pass_count, first_failure, dur, model_name = [], 0, None, 0.0, opts["model"]
    fatal_failure = None
    for k in range(opts["samples"]):
        rec = {"sample": k, "pass": False, "failure": None}
        try:
            resp = _chat_retry(opts, messages, opts["seed"] + k)
            model_name = resp["model"]
            rec["reply"] = resp["content"]
            new_files = patch.parse_reply(resp["content"], files)
            sg = (
                static_gate.check_patch(files, new_files, editable=task.editable)
                if opts.get("static_gate")
                else None
            )
            if sg is not None and not sg.ok:
                rec.update(failure="static_gate", log=sg.reason, static_gate=sg.to_dict())
                dur += sg.elapsed_us / 1_000_000.0
            else:
                v = verify.verify(task, new_files, sandbox_cmd=opts["sandbox"]["cmd"])
                rec.update({"pass": v["pass"], "failure": v["failure"], "log": v["log"]})
                dur += v["duration_s"]
        except client.EndpointError as e:
            rec.update(failure="endpoint_error", log=str(e))
        except patch.PatchError as e:
            rec.update(failure=e.kind, log=str(e))
        pass_count += int(rec["pass"])
        if not rec["pass"] and first_failure is None:
            first_failure = rec["failure"]
        samples.append(rec)
        if rec["failure"] in ("endpoint_error", "infra_error"):
            fatal_failure = rec["failure"]
            break
    if transcript_dir:
        (Path(transcript_dir) / f"{task.id}.json").write_text(json.dumps(samples, indent=1))
    # A task passes only if every sample passes: flaky is failing.
    ok = pass_count == opts["samples"] and fatal_failure is None
    return {"id": task.id, "digest": task.digest(), "kind": task.kind, "pass": ok,
            "failure": fatal_failure or (None if ok else first_failure), "pass_count": pass_count,
            "samples": opts["samples"], "duration_s": round(dur, 3), "model": model_name}


def run_suite(tasks, opts, suite_meta, transcript_dir=None, hide_tasks=False, progress=True):
    started = _now()
    if transcript_dir:
        Path(transcript_dir).mkdir(parents=True, exist_ok=True)
    results = []
    with cf.ThreadPoolExecutor(max_workers=opts["jobs"]) as ex:
        futs = {ex.submit(run_task, t, opts, transcript_dir): t for t in tasks}
        for f in cf.as_completed(futs):
            r = f.result()
            results.append(r)
            if progress:
                shown = "(hidden task)" if hide_tasks else r["id"]
                print(f"[{len(results):>3}/{len(tasks)}] {'PASS' if r['pass'] else 'FAIL':4} "
                      f"{shown} {r['failure'] or ''}", file=sys.stderr)
    target = {"model": opts["model"],
              "sampling": {"temperature": opts["temperature"], "seed": opts["seed"],
                           "max_tokens": opts["max_tokens"], "samples": opts["samples"]}}
    suite = dict(suite_meta, hash=suite_digest(tasks))
    doc = report.build(suite, target, results, opts["sandbox"], started, _now(), hide_tasks=hide_tasks)
    served = sorted({r["model"] for r in results})
    doc["ext"]["soma_evals"]["served_model"] = served
    return doc, results
