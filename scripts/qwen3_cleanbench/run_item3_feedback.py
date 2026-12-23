#!/usr/bin/env python3
"""Clean Bench v1 Item 3: one compile/test feedback turn for each of the 25 Step A failures.

For each Step A failure: original soma-eval prompt + the model's prior (failed) reply + its own
verifier log -> one additional Qwen3-1.7B fp16 turn (greedy, seed0, max_tokens2048), scored with
the same soma_evals parse_reply/verify. Dev split only, exploratory/no claim.
"""
import json, sys, time, datetime
from pathlib import Path

ROOT = Path("/content/clean-bench-v1-review-149190e")
STEPA = Path("/content/soma-cleanbench-v1-bf9f3a8-stepA-qwen3-1p7b-fp16")
OUT = Path("/content/soma-cleanbench-v1-item3-feedback-qwen3-1p7b-fp16")
ENDPOINT = "http://127.0.0.1:8123/v1"
MODEL = "Qwen/Qwen3-1.7B"
sys.path.insert(0, str(ROOT / "evals"))

from soma_evals import prompt, patch, verify, report, client
from soma_evals.task import load_suite


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def feedback_text(failure, reply, log):
    return (
        "Your previous answer to this task failed verification. Use the feedback below to produce "
        "a corrected answer for the same task.\n\n"
        "Previous answer:\n<previous_answer>\n" + reply + "\n</previous_answer>\n\n"
        "Failure: " + str(failure) + "\n"
        "Compiler/test log:\n<log>\n" + (log or "") + "\n</log>\n\n"
        "Write the corrected final answer in the same required reply format (you may replace the "
        "whole src/lib.rs). Do not mention this feedback message."
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "transcripts").mkdir(exist_ok=True)
    tasks = load_suite(ROOT / "evals/tasks/clean-v1-dev")
    by = {t.id: t for t in tasks}
    ra = json.loads((STEPA / "report.json").read_text())
    fails = [x["id"] for x in ra["tasks"] if x["score"] == 0]
    assert len(fails) == 25, len(fails)
    started = now()
    results = []
    for i, tid in enumerate(fails, 1):
        task = by[tid]
        t0 = json.loads((STEPA / "transcripts" / (tid + ".json")).read_text())
        if isinstance(t0, list):
            t0 = t0[0]
        reply0, log0, fail0 = t0["reply"], t0.get("log", ""), t0.get("failure")
        files = {rel: (task.workspace / rel).read_text() for rel in task.editable}
        fb = feedback_text(fail0, reply0, log0)
        msgs = prompt.build_messages(task) + [
            {"role": "assistant", "content": reply0},
            {"role": "user", "content": fb},
        ]
        rec = {"task": tid, "step_a_failure": fail0, "step_a_reply": reply0,
               "step_a_log": log0, "feedback_prompt": fb, "feedback_reply": None,
               "pass": False, "failure": None, "log": "", "duration_s": 0.0,
               "verifier_answer": None}
        try:
            tch = time.time()
            resp = client.chat(ENDPOINT, MODEL, msgs, temperature=0.0, seed=0,
                               max_tokens=2048, timeout=300)
            rec["feedback_reply"] = resp.get("content", "")
            rec["served_model"] = resp.get("model")
            rec["chat_s"] = round(time.time() - tch, 3)
            new_files = patch.parse_reply(rec["feedback_reply"], files)
            rec["verifier_answer"] = new_files.get("src/lib.rs", "")
            v = verify.verify(task, new_files, sandbox_cmd=None)
            rec.update(pass_=v.get("pass", False), failure=v.get("failure"),
                       log=v.get("log", ""), duration_s=v.get("duration_s", 0.0),
                       tests_ok=v.get("tests_ok"))
        except patch.PatchError as e:
            rec.update(failure=e.kind, log=str(e))
        except Exception as e:
            rec.update(failure="endpoint_error", log=repr(e))
        results.append({"id": tid, "digest": task.digest(), "kind": task.kind,
                        "pass": bool(rec.get("pass_", False)),
                        "failure": rec.get("failure"), "duration_s": rec.get("duration_s", 0.0)})
        rec["pass"] = bool(rec.pop("pass_", False))
        rec.pop("verifier_answer", None)
        (OUT / "transcripts" / (tid + ".json")).write_text(json.dumps([rec], indent=1))
        print(f"[{i:>2}/25] {'PASS' if rec['pass'] else 'FAIL':4} {tid} {rec.get('failure') or ''}", flush=True)
    finished = now()
    doc = report.build(dict(ra["suite"]), dict(ra["target"]), results,
                       {"kind": "none", "network": True, "writes": "anywhere"},
                       started, finished)
    # attach comparison to Item 1 (same 25 Step A failures)
    sed = {}
    for s in (1, 2, 3, 4):
        q = json.loads(Path(f"/content/soma-cleanbench-v1-stepA-sampled-qwen3-1p7b-fp16/seed{s}/report.json").read_text())
        sed[s] = {x["id"]: x["score"] for x in q["tasks"]}
    s1 = sum(int(sed[1][t]) for t in fails)
    any4 = sum(1 for t in fails if any(sed[s][t] for s in (1, 2, 3, 4)))
    passed = sum(1 for r in results if r["pass"])
    doc["ext"]["soma_evals"]["note"] = "Item 3: one feedback turn after Step A failure; original prompt + prior reply + own compiler/test log; greedy seed0 max2048; same verifier."
    doc["ext"]["item3_comparison"] = {
        "step_a_failures": len(fails), "feedback_passed": passed,
        "one_plain_resample_seed1": s1, "four_plain_resamples_any": any4,
        "four_plain_resample_events": sum(int(sed[s][t]) for s in (1,2,3,4) for t in fails),
    }
    (OUT / "report.json").write_text(json.dumps(doc, indent=1))
    (OUT / "run_summary.json").write_text(json.dumps(doc["ext"]["item3_comparison"], indent=1))
    print("REPORT", OUT / "report.json", "passed", passed, "of", len(fails))


if __name__ == "__main__":
    main()
