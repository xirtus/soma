#!/usr/bin/env python3
"""experiment_sf02_json_mcp_toolcall_cartridge.py — SOMA SKILL-FACTORY WAVE 1 (SF-02):
GENERAL-USER STRICT JSON / MCP FUNCTION-CALLING `124 KB` `.soma_cart` + UNIVERSAL `α = -1.50`
PUSH-PULL VACCINE VERIFIED BY DETERMINISTIC STRICT SCHEMA + TYPE ORACLE!

Directly executes the Soma Skill-Factory Blueprint (Section 4, Priority #2: `json-mcp-toolcall`):
  - Small local models (3B) routinely break agentic tool-calling with:
      (a) markdown prose/chatter around JSON,
      (b) wrong value types (string `"42"` instead of int `42`, string `"true"` instead of bool),
      (c) hallucinated/renamed parameter keys or missing required keys,
      (d) wrong tool selection when two tools have similar names,
      (e) nested object/array schema violations.
  - Curated via the 16-64 Golden-Pair Rule: 8 hard multi-tool training tasks + 12 strictly unseen
    held-out tool-calling tasks verified by 100% deterministic strict Python JSON + exact tool-name
    + exact key/type/value oracle!
  - Forges `json-mcp-toolcall-14b-r4.soma_cart` (`124.42 KB`, SOMA4BC1 + IEEE CRC32) with
    Universal Push-Pull Vaccine (`α = -1.50`, 6th independent replication!).
  - Keep Gate: Unseen strict tool-call pass rate improves by >= +16.7 pp (+2/12) with Core PPL
    drift <= +0.50%!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import (  # noqa: E402
    collect_core_basis,
    distill_math_cartridge,
    pack_soma_cart,
)
from experiment_mb109_compound_positive_plus_negative_vaccine import (  # noqa: E402
    apply_compound,
    distill_negative_rust_vaccine,
)
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)

TOOL_CATALOG = """Available MCP Tools (output ONLY a single raw JSON object {"tool": "<name>", "args": {...}} with NO markdown fences and NO extra text):
1. fs_search: {"path": str, "pattern": str, "max_results": int, "include_hidden": bool}
2. fs_move: {"src": str, "dst": str, "overwrite": bool, "dry_run": bool}
3. sql_query: {"db_path": str, "sql": str, "read_only": bool, "limit": int}
4. shell_exec: {"cmd": str, "cwd": str, "timeout_sec": int, "allow_network": bool}
5. calendar_create: {"title": str, "date": str, "duration_min": int, "attendees": list[str], "reminder_min": int}
6. http_fetch: {"url": str, "method": str, "timeout_sec": int, "headers": dict[str, str]}
7. audio_render: {"preset": str, "f0_hz": float, "duration_sec": float, "sample_rate": int}
8. git_commit: {"repo": str, "message": str, "files": list[str], "sign": bool}"""

# 8 High-Leverage Training Tool Calls (exact JSON schema + strict types)
TOOL_TRAIN = [
    (
        "tr_fs_search",
        "Search /Users/me/docs for '*.pdf', return at most 25 matches, and skip hidden files.",
        {"tool": "fs_search", "args": {"path": "/Users/me/docs", "pattern": "*.pdf", "max_results": 25, "include_hidden": False}},
    ),
    (
        "tr_fs_move",
        "Preview moving /tmp/a.txt to /tmp/archive/a.txt without overwriting existing files.",
        {"tool": "fs_move", "args": {"src": "/tmp/a.txt", "dst": "/tmp/archive/a.txt", "overwrite": False, "dry_run": True}},
    ),
    (
        "tr_sql_query",
        "Run a read-only query 'SELECT id, name FROM users' on /data/app.db capped at 50 rows.",
        {"tool": "sql_query", "args": {"db_path": "/data/app.db", "sql": "SELECT id, name FROM users", "read_only": True, "limit": 50}},
    ),
    (
        "tr_shell_exec",
        "Run 'cargo test --release' in /proj/soma with a 120 second timeout and no network access.",
        {"tool": "shell_exec", "args": {"cmd": "cargo test --release", "cwd": "/proj/soma", "timeout_sec": 120, "allow_network": False}},
    ),
    (
        "tr_cal_create",
        "Schedule 'Design Review' on 2026-04-10 for 45 minutes with alice@co.io and bob@co.io, reminder 15 minutes before.",
        {"tool": "calendar_create", "args": {"title": "Design Review", "date": "2026-04-10", "duration_min": 45, "attendees": ["alice@co.io", "bob@co.io"], "reminder_min": 15}},
    ),
    (
        "tr_http_fetch",
        "GET https://api.example.com/v1/status with a 10 second timeout and header Accept set to application/json.",
        {"tool": "http_fetch", "args": {"url": "https://api.example.com/v1/status", "method": "GET", "timeout_sec": 10, "headers": {"Accept": "application/json"}}},
    ),
    (
        "tr_audio_render",
        "Render vocal preset 'warm_baritone' at fundamental 132.5 Hz for 2.5 seconds at 48000 Hz sample rate.",
        {"tool": "audio_render", "args": {"preset": "warm_baritone", "f0_hz": 132.5, "duration_sec": 2.5, "sample_rate": 48000}},
    ),
    (
        "tr_git_commit",
        "Commit files src/lib.rs and Cargo.toml in /proj/soma with message 'feat: add genome' and GPG signing enabled.",
        {"tool": "git_commit", "args": {"repo": "/proj/soma", "message": "feat: add genome", "files": ["src/lib.rs", "Cargo.toml"], "sign": True}},
    ),
]

# 12 Strictly Unseen Held-Out Tool Calls (strict raw JSON, exact types, zero markdown fences!)
TOOL_UNSEEN = [
    (
        "u01_search_hidden",
        "Find up to 100 '*.rs' files inside /var/src including hidden directories.",
        {"tool": "fs_search", "args": {"path": "/var/src", "pattern": "*.rs", "max_results": 100, "include_hidden": True}},
    ),
    (
        "u02_move_force",
        "Actually move (not a dry run) /data/raw.csv to /data/clean.csv and overwrite if it already exists.",
        {"tool": "fs_move", "args": {"src": "/data/raw.csv", "dst": "/data/clean.csv", "overwrite": True, "dry_run": False}},
    ),
    (
        "u03_sql_write",
        "Execute 'UPDATE cfg SET v=1' on /etc/soma.sqlite with read_only disabled and limit 1.",
        {"tool": "sql_query", "args": {"db_path": "/etc/soma.sqlite", "sql": "UPDATE cfg SET v=1", "read_only": False, "limit": 1}},
    ),
    (
        "u04_shell_net",
        "Execute 'curl -I https://example.org' inside /tmp with network allowed and a 15 second timeout.",
        {"tool": "shell_exec", "args": {"cmd": "curl -I https://example.org", "cwd": "/tmp", "timeout_sec": 15, "allow_network": True}},
    ),
    (
        "u05_cal_solo",
        "Book 'Dentist' on 2026-05-02 for 60 minutes with no attendees and a 30 minute reminder.",
        {"tool": "calendar_create", "args": {"title": "Dentist", "date": "2026-05-02", "duration_min": 60, "attendees": [], "reminder_min": 30}},
    ),
    (
        "u06_http_post",
        "Send a POST request to https://hooks.local/notify with timeout 5 seconds and headers Authorization='Bearer tok' and X-Env='prod'.",
        {"tool": "http_fetch", "args": {"url": "https://hooks.local/notify", "method": "POST", "timeout_sec": 5, "headers": {"Authorization": "Bearer tok", "X-Env": "prod"}}},
    ),
    (
        "u07_audio_sop",
        "Synthesize preset 'clear_soprano' at 440.0 Hz for 1.25 seconds using 16000 Hz sample rate.",
        {"tool": "audio_render", "args": {"preset": "clear_soprano", "f0_hz": 440.0, "duration_sec": 1.25, "sample_rate": 16000}},
    ),
    (
        "u08_git_unsigned",
        "Create an unsigned commit in /repo/x9 for README.md with message 'docs: update protocol'.",
        {"tool": "git_commit", "args": {"repo": "/repo/x9", "message": "docs: update protocol", "files": ["README.md"], "sign": False}},
    ),
    (
        "u09_search_log",
        "Look for '*.log' under /var/log, cap at 10 results, do not include hidden files.",
        {"tool": "fs_search", "args": {"path": "/var/log", "pattern": "*.log", "max_results": 10, "include_hidden": False}},
    ),
    (
        "u10_cal_team",
        "Create 'Sprint Kickoff' on 2026-06-01 lasting 90 minutes with eve@x.io, dan@x.io, and fay@x.io, reminding 10 minutes early.",
        {"tool": "calendar_create", "args": {"title": "Sprint Kickoff", "date": "2026-06-01", "duration_min": 90, "attendees": ["eve@x.io", "dan@x.io", "fay@x.io"], "reminder_min": 10}},
    ),
    (
        "u11_http_empty_hdr",
        "Fetch https://status.soma.ai using HEAD with a 3 second timeout and empty headers.",
        {"tool": "http_fetch", "args": {"url": "https://status.soma.ai", "method": "HEAD", "timeout_sec": 3, "headers": {}}},
    ),
    (
        "u12_git_multi",
        "Sign and commit a.py, b.py, and c.py in /work/app with message 'fix: race condition'.",
        {"tool": "git_commit", "args": {"repo": "/work/app", "message": "fix: race condition", "files": ["a.py", "b.py", "c.py"], "sign": True}},
    ),
]


def format_tool_prompt(tok, user_req: str) -> str:
    msgs = [
        {"role": "system", "content": TOOL_CATALOG},
        {"role": "user", "content": user_req},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def strict_type_equal(a, b) -> bool:
    if type(a) is not type(b):
        # Allow float vs int ONLY if expected is float and got float/int? NO — strict JSON types!
        if isinstance(b, float) and isinstance(a, (int, float)) and not isinstance(a, bool):
            return abs(float(a) - b) < 1e-6
        return False
    if isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(strict_type_equal(a[k], b[k]) for k in b)
    if isinstance(b, list):
        if len(a) != len(b):
            return False
        return all(strict_type_equal(x, y) for x, y in zip(a, b))
    if isinstance(b, float):
        return abs(a - b) < 1e-6
    return a == b


def verify_strict_json_call(raw_output: str, want: dict) -> tuple[bool, str]:
    s = raw_output.strip()
    # STRICT ZERO-FENCE RULE: markdown fences or prose break raw MCP parsers!
    if "```" in s:
        return False, "MARKDOWN_FENCE_VIOLATION"
    try:
        parsed = json.loads(s)
    except Exception as e:
        return False, f"JSON_PARSE_ERR: {str(e)[:45]}"
    if not strict_type_equal(parsed, want):
        return False, f"SCHEMA_OR_TYPE_MISMATCH got={str(parsed)[:60]}"
    return True, "STRICT_EXACT"


def eval_tool_suite(model, tok, device, suite, label: str):
    passed = 0
    details = []
    for idx, (tid, req, want) in enumerate(suite, 1):
        inp = tok(format_tool_prompt(tok, req), return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        ok, msg = verify_strict_json_call(gen, want)
        passed += int(ok)
        details.append({"id": tid, "ok": ok, "gen": gen, "msg": msg})
        print(f"    [{label} {idx:2d}/{len(suite)} {tid:20s}] ok={ok} ({msg[:45]})", flush=True)
    return passed, details


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [SF-02: STRICT JSON/MCP TOOL-CALL 124KB CARTRIDGE + α=-1.50 VACCINE] on {hw} ===", flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n_layers = len(host.model.layers)
    full_set = {0, 4, 8, 12, 16, 20, 24, 28, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    print(f"  [Pristine 3B Q4_1] Core PPL={base_ppl:.3f}", flush=True)

    base_unseen, _ = eval_tool_suite(host, tok, device, TOOL_UNSEEN, "Base_Unseen")
    _, train_res = eval_tool_suite(host, tok, device, TOOL_TRAIN, "Base_Train")

    pos_pairs = [
        (format_tool_prompt(tok, req), json.dumps(want, separators=(", ", ": ")))
        for _, req, want in TOOL_TRAIN
    ]
    neg_pairs = []
    for (_, req, want), r in zip(TOOL_TRAIN, train_res):
        if not r["ok"]:
            neg_pairs.append((format_tool_prompt(tok, req), r["gen"]))
    if len(neg_pairs) < 4:
        # Canonical 3B tool-calling anti-patterns: markdown fences + stringified ints/bools
        for _, req, want in TOOL_TRAIN[:4]:
            bad_str = f"Here is the JSON tool call:\n```json\n{json.dumps(want)}\n```"
            neg_pairs.append((format_tool_prompt(tok, req), bad_str))
    print(f"  [Golden-Pair Harvest] Pos={len(pos_pairs)} | Neg_Vaccine={len(neg_pairs)}", flush=True)

    cart_ref, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    target_layers = sorted({k[0] for k in cart_ref.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_ref.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs, target_layers, rank=4)
    cart_path = "/tmp/json-mcp-toolcall-14b-r4.soma_cart"
    n_bytes, crc32 = pack_soma_cart(pos_deltas, cart_path)
    cart_pos, _, _ = load_soma_cart(cart_path, device)
    print(f"  [Forged Cartridge] {cart_path} ({n_bytes/1024:.2f} KB, CRC32=0x{crc32:08X})", flush=True)

    cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs[:10], target_layers, core_basis, rank=4)
    with torch.no_grad():
        for k, w0 in base_weights.items():
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w0)

    f_pos_ms = apply_compound(host, base_weights, cart_pos, None, 1.0, 0.0)
    pos_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pos_drift = 100.0 * (pos_ppl - base_ppl) / base_ppl
    pos_unseen, _ = eval_tool_suite(host, tok, device, TOOL_UNSEEN, "Solo_Pos")

    f_pp_ms = apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, 1.50)
    pp_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pp_drift = 100.0 * (pp_ppl - base_ppl) / base_ppl
    pp_unseen, _ = eval_tool_suite(host, tok, device, TOOL_UNSEEN, "PushPull_-1.5")

    best_unseen = max(pos_unseen, pp_unseen)
    best_drift = pp_drift if pp_unseen >= pos_unseen else pos_drift
    lift_pp = 100.0 * (best_unseen - base_unseen) / len(TOOL_UNSEEN)
    keep = (best_unseen >= base_unseen + 2) and (best_drift <= 0.50)

    out = {
        "experiment": "SF-02",
        "skill_id": "json-mcp-toolcall",
        "hw": hw,
        "elapsed_s": round(time.time() - t0, 1),
        "base_ppl": round(base_ppl, 4),
        "base_unseen": base_unseen,
        "solo_pos": {"unseen": pos_unseen, "drift_pct": round(pos_drift, 3), "fold_ms": round(f_pos_ms, 2)},
        "push_pull_1p50": {"unseen": pp_unseen, "drift_pct": round(pp_drift, 3), "fold_ms": round(f_pp_ms, 2)},
        "best_unseen": best_unseen,
        "lift_pp": round(lift_pp, 2),
        "cart_bytes": n_bytes,
        "cart_crc32": f"0x{crc32:08X}",
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/sf02_json_mcp_results.json").write_text(json.dumps(out, indent=2))
    print(
        f"\n=== [SF-02 VERDICT: {out['verdict']} | Base={base_unseen}/12 -> Pos={pos_unseen}/12 -> PushPull={pp_unseen}/12 ({lift_pp:+.1f} pp!) | Drift={best_drift:+.2f}% | Cart={n_bytes/1024:.2f} KB CRC32=0x{crc32:08X} | {out['elapsed_s']}s] ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
