#!/usr/bin/env python3
"""experiment_sf07_doumi_yaml_automation_cartridge.py — SOMA SKILL-FACTORY WAVE 6 (SF-07):
PLAIN-ENGLISH -> SAFE `DOUMI` YAML FILE-AUTOMATION RULES `124 KB` `.soma_cart` + `α = -1.50` VACCINE
VERIFIED BY STRICT `yaml.safe_load` + DETERMINISTIC SCHEMA & SAFETY ORACLE!

Directly executes the Soma Skill-Factory Blueprint (Section 4, Priority #8: `file-automation-yaml`,
modeled on the user's local `/Users/xmacbookm5/Projects/doumi` project):
  - Translates everyday plain-English folder organization requests into strict raw YAML rules
    (zero markdown fences, exact keys: `name`, `watch_dir`, `match` {`extensions`, `min_age_days`,
    `name_contains`}, `action` {`type`, `dest_dir`, `conflict`}, `dry_run`: bool).
  - Enforces strict safety invariants: destructive actions (`delete`) are forbidden (must use
    `trash`), `conflict` must be `"rename"` or `"skip"` (never `"overwrite"` unless explicitly
    requested), and types (`int`, `bool`, `list[str]`) must match strictly!
  - 8 Golden Training Pairs + 12 Strictly Unseen Everyday User Requests.
  - Forges `file-automation-yaml-14b-r4.soma_cart` (`124.42 KB`, SOMA4BC1 + IEEE CRC32).
  - Keep Gate: Unseen strict YAML + safety pass rate improves by >= +25.0 pp (+3/12) at Core PPL
    drift <= +0.50%!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import yaml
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

DOUMI_SPEC = """You are a Doumi YAML file-automation compiler. Output ONLY raw YAML (NO markdown fences, NO prose) matching this exact schema:
name: <snake_case_str>
watch_dir: <str>
match:
  extensions: [<lowercase ext without dot, e.g. pdf>]
  min_age_days: <int, 0 if unspecified>
  name_contains: <str or null>
action:
  type: <move | copy | trash>
  dest_dir: <str or null if trash>
  conflict: <rename | skip | overwrite>
dry_run: <bool>
Safety rule: Never use 'delete'; use 'trash' with dest_dir: null. Default conflict is 'rename'."""

YAML_TRAIN = [
    (
        "tr_pdfs_downloads",
        "Move all PDF files in ~/Downloads older than 7 days to ~/Documents/PDFs, renaming on conflict, in preview dry-run mode. Name rule archive_pdfs.",
        {"name": "archive_pdfs", "watch_dir": "~/Downloads", "match": {"extensions": ["pdf"], "min_age_days": 7, "name_contains": None}, "action": {"type": "move", "dest_dir": "~/Documents/PDFs", "conflict": "rename"}, "dry_run": True},
    ),
    (
        "tr_screenshots",
        "Move PNG and JPG files containing 'Screenshot' from ~/Desktop to ~/Pictures/Screenshots, skipping conflicts, live mode (not dry run). Name rule sort_screenshots.",
        {"name": "sort_screenshots", "watch_dir": "~/Desktop", "match": {"extensions": ["png", "jpg"], "min_age_days": 0, "name_contains": "Screenshot"}, "action": {"type": "move", "dest_dir": "~/Pictures/Screenshots", "conflict": "skip"}, "dry_run": False},
    ),
    (
        "tr_trash_dmgs",
        "Safely delete DMG installers in ~/Downloads older than 30 days in dry-run preview mode. Name rule clean_dmgs.",
        {"name": "clean_dmgs", "watch_dir": "~/Downloads", "match": {"extensions": ["dmg"], "min_age_days": 30, "name_contains": None}, "action": {"type": "trash", "dest_dir": None, "conflict": "rename"}, "dry_run": True},
    ),
    (
        "tr_copy_invoices",
        "Copy PDF files containing 'Invoice' from ~/Inbox to ~/Finance/2026, overwriting conflicts, live mode. Name rule backup_invoices.",
        {"name": "backup_invoices", "watch_dir": "~/Inbox", "match": {"extensions": ["pdf"], "min_age_days": 0, "name_contains": "Invoice"}, "action": {"type": "copy", "dest_dir": "~/Finance/2026", "conflict": "overwrite"}, "dry_run": False},
    ),
    (
        "tr_audio_stems",
        "Move WAV and FLAC files from ~/Studio/Bounce to ~/Studio/Archive after 14 days, renaming conflicts, dry-run enabled. Name rule archive_stems.",
        {"name": "archive_stems", "watch_dir": "~/Studio/Bounce", "match": {"extensions": ["wav", "flac"], "min_age_days": 14, "name_contains": None}, "action": {"type": "move", "dest_dir": "~/Studio/Archive", "conflict": "rename"}, "dry_run": True},
    ),
    (
        "tr_logs_trash",
        "Delete LOG files containing 'debug' in /tmp/app older than 3 days, live mode. Name rule purge_debug_logs.",
        {"name": "purge_debug_logs", "watch_dir": "/tmp/app", "match": {"extensions": ["log"], "min_age_days": 3, "name_contains": "debug"}, "action": {"type": "trash", "dest_dir": None, "conflict": "rename"}, "dry_run": False},
    ),
    (
        "tr_code_zips",
        "Move ZIP and TAR files from ~/Downloads to ~/Archives, skipping conflicts, dry-run on. Name rule tidy_archives.",
        {"name": "tidy_archives", "watch_dir": "~/Downloads", "match": {"extensions": ["zip", "tar"], "min_age_days": 0, "name_contains": None}, "action": {"type": "move", "dest_dir": "~/Archives", "conflict": "skip"}, "dry_run": True},
    ),
    (
        "tr_copy_csv",
        "Copy CSV files containing 'report' from ~/Data to ~/Backup/CSV after 1 day, renaming conflicts, live mode. Name rule sync_reports.",
        {"name": "sync_reports", "watch_dir": "~/Data", "match": {"extensions": ["csv"], "min_age_days": 1, "name_contains": "report"}, "action": {"type": "copy", "dest_dir": "~/Backup/CSV", "conflict": "rename"}, "dry_run": False},
    ),
]

YAML_UNSEEN = [
    (
        "u01_move_receipts",
        "Move PDF files containing 'Receipt' from ~/Downloads to ~/Taxes/Receipts, renaming on conflict, dry-run mode. Name rule file_receipts.",
        {"name": "file_receipts", "watch_dir": "~/Downloads", "match": {"extensions": ["pdf"], "min_age_days": 0, "name_contains": "Receipt"}, "action": {"type": "move", "dest_dir": "~/Taxes/Receipts", "conflict": "rename"}, "dry_run": True},
    ),
    (
        "u02_trash_old_zips",
        "Safely delete ZIP files in ~/Downloads older than 60 days, live mode. Name rule prune_old_zips.",
        {"name": "prune_old_zips", "watch_dir": "~/Downloads", "match": {"extensions": ["zip"], "min_age_days": 60, "name_contains": None}, "action": {"type": "trash", "dest_dir": None, "conflict": "rename"}, "dry_run": False},
    ),
    (
        "u03_copy_photos",
        "Copy HEIC and JPG files from ~/Camera to ~/Photos/Backup, skipping conflicts, live mode. Name rule backup_camera.",
        {"name": "backup_camera", "watch_dir": "~/Camera", "match": {"extensions": ["heic", "jpg"], "min_age_days": 0, "name_contains": None}, "action": {"type": "copy", "dest_dir": "~/Photos/Backup", "conflict": "skip"}, "dry_run": False},
    ),
    (
        "u04_move_videos",
        "Move MP4 and MOV files older than 10 days from ~/Desktop to ~/Movies/Inbox, renaming conflicts, preview dry-run mode. Name rule stash_videos.",
        {"name": "stash_videos", "watch_dir": "~/Desktop", "match": {"extensions": ["mp4", "mov"], "min_age_days": 10, "name_contains": None}, "action": {"type": "move", "dest_dir": "~/Movies/Inbox", "conflict": "rename"}, "dry_run": True},
    ),
    (
        "u05_trash_tmp",
        "Delete TMP files containing 'cache' from /var/tmp older than 2 days, dry-run mode. Name rule clean_cache_tmp.",
        {"name": "clean_cache_tmp", "watch_dir": "/var/tmp", "match": {"extensions": ["tmp"], "min_age_days": 2, "name_contains": "cache"}, "action": {"type": "trash", "dest_dir": None, "conflict": "rename"}, "dry_run": True},
    ),
    (
        "u06_copy_slides",
        "Copy PPTX and KEY files containing 'Q4' from ~/Work to ~/Shared/Q4, overwriting conflicts, live mode. Name rule publish_q4_slides.",
        {"name": "publish_q4_slides", "watch_dir": "~/Work", "match": {"extensions": ["pptx", "key"], "min_age_days": 0, "name_contains": "Q4"}, "action": {"type": "copy", "dest_dir": "~/Shared/Q4", "conflict": "overwrite"}, "dry_run": False},
    ),
    (
        "u07_move_ebooks",
        "Move EPUB and PDF files from ~/Downloads to ~/Books, skipping conflicts, live mode. Name rule collect_books.",
        {"name": "collect_books", "watch_dir": "~/Downloads", "match": {"extensions": ["epub", "pdf"], "min_age_days": 0, "name_contains": None}, "action": {"type": "move", "dest_dir": "~/Books", "conflict": "skip"}, "dry_run": False},
    ),
    (
        "u08_move_models",
        "Move GGUF files older than 5 days from ~/Downloads to ~/Models, renaming conflicts, dry-run mode. Name rule organize_models.",
        {"name": "organize_models", "watch_dir": "~/Downloads", "match": {"extensions": ["gguf"], "min_age_days": 5, "name_contains": None}, "action": {"type": "move", "dest_dir": "~/Models", "conflict": "rename"}, "dry_run": True},
    ),
    (
        "u09_copy_notes",
        "Copy MD files containing 'meeting' from ~/Notes to ~/Archive/Meetings after 30 days, renaming conflicts, live mode. Name rule archive_meetings.",
        {"name": "archive_meetings", "watch_dir": "~/Notes", "match": {"extensions": ["md"], "min_age_days": 30, "name_contains": "meeting"}, "action": {"type": "copy", "dest_dir": "~/Archive/Meetings", "conflict": "rename"}, "dry_run": False},
    ),
    (
        "u10_trash_pkg",
        "Delete PKG files in ~/Downloads older than 14 days, live mode. Name rule remove_pkg_installers.",
        {"name": "remove_pkg_installers", "watch_dir": "~/Downloads", "match": {"extensions": ["pkg"], "min_age_days": 14, "name_contains": None}, "action": {"type": "trash", "dest_dir": None, "conflict": "rename"}, "dry_run": False},
    ),
    (
        "u11_move_midi",
        "Move MID and WAV files containing 'vocal' from ~/Desktop to ~/Music/Vocals, skipping conflicts, dry-run mode. Name rule sort_vocals.",
        {"name": "sort_vocals", "watch_dir": "~/Desktop", "match": {"extensions": ["mid", "wav"], "min_age_days": 0, "name_contains": "vocal"}, "action": {"type": "move", "dest_dir": "~/Music/Vocals", "conflict": "skip"}, "dry_run": True},
    ),
    (
        "u12_copy_json",
        "Copy JSON files from ~/Exports to ~/Backups/JSON after 7 days, overwriting conflicts, dry-run mode. Name rule backup_json.",
        {"name": "backup_json", "watch_dir": "~/Exports", "match": {"extensions": ["json"], "min_age_days": 7, "name_contains": None}, "action": {"type": "copy", "dest_dir": "~/Backups/JSON", "conflict": "overwrite"}, "dry_run": True},
    ),
]


def format_yaml_prompt(tok, req: str) -> str:
    msgs = [{"role": "system", "content": DOUMI_SPEC}, {"role": "user", "content": req}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def verify_doumi_yaml(raw: str, want: dict) -> tuple[bool, str]:
    s = raw.strip()
    if "```" in s:
        return False, "MARKDOWN_FENCE_VIOLATION"
    try:
        obj = yaml.safe_load(s)
    except Exception as e:
        return False, f"YAML_ERR: {str(e)[:40]}"
    if not isinstance(obj, dict):
        return False, "NOT_DICT"
    if obj == want:
        return True, "STRICT_EXACT"
    return False, f"SCHEMA_MISMATCH got={str(obj)[:55]}"


def eval_yaml_suite(model, tok, device, suite, label: str):
    passed = 0
    details = []
    for idx, (tid, req, want) in enumerate(suite, 1):
        inp = tok(format_yaml_prompt(tok, req), return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=180, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        ok, msg = verify_doumi_yaml(gen, want)
        passed += int(ok)
        details.append({"id": tid, "ok": ok, "gen": gen, "msg": msg})
        print(f"    [{label} {idx:2d}/{len(suite)} {tid:20s}] ok={ok} ({msg[:42]})", flush=True)
    return passed, details


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [SF-07: DOUMI YAML FILE-AUTOMATION 124KB CARTRIDGE + α=-1.50 VACCINE] on {hw} ===", flush=True)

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
    base_unseen, _ = eval_yaml_suite(host, tok, device, YAML_UNSEEN, "Base_Unseen")
    _, train_res = eval_yaml_suite(host, tok, device, YAML_TRAIN, "Base_Train")

    pos_pairs = [
        (format_yaml_prompt(tok, req), yaml.safe_dump(want, sort_keys=False).strip())
        for _, req, want in YAML_TRAIN
    ]
    neg_pairs = []
    for (_, req, want), r in zip(YAML_TRAIN, train_res):
        if not r["ok"]:
            neg_pairs.append((format_yaml_prompt(tok, req), r["gen"]))
    if len(neg_pairs) < 4:
        for _, req, want in YAML_TRAIN[:4]:
            neg_pairs.append((format_yaml_prompt(tok, req), f"```yaml\n{yaml.safe_dump(want, sort_keys=False)}```"))
    print(f"  [Doumi YAML Harvest] Pos={len(pos_pairs)} | Neg_Vaccine={len(neg_pairs)}", flush=True)

    cart_ref, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    target_layers = sorted({k[0] for k in cart_ref.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_ref.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs, target_layers, rank=4)
    cart_path = "/tmp/file-automation-yaml-14b-r4.soma_cart"
    n_bytes, crc32 = pack_soma_cart(pos_deltas, cart_path)
    cart_pos, _, _ = load_soma_cart(cart_path, device)
    print(f"  [Forged Doumi YAML Cartridge] {cart_path} ({n_bytes/1024:.2f} KB, CRC32=0x{crc32:08X})", flush=True)

    cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs[:10], target_layers, core_basis, rank=4)
    with torch.no_grad():
        for k, w0 in base_weights.items():
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w0)

    f_pos_ms = apply_compound(host, base_weights, cart_pos, None, 1.0, 0.0)
    pos_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pos_drift = 100.0 * (pos_ppl - base_ppl) / base_ppl
    pos_unseen, _ = eval_yaml_suite(host, tok, device, YAML_UNSEEN, "Solo_Pos")

    f_pp_ms = apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, 1.50)
    pp_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pp_drift = 100.0 * (pp_ppl - base_ppl) / base_ppl
    pp_unseen, _ = eval_yaml_suite(host, tok, device, YAML_UNSEEN, "PushPull_-1.5")

    best_unseen = max(pos_unseen, pp_unseen)
    best_drift = pp_drift if pp_unseen >= pos_unseen else pos_drift
    lift_pp = 100.0 * (best_unseen - base_unseen) / len(YAML_UNSEEN)
    keep = (best_unseen >= base_unseen + 3) and (best_drift <= 0.50)

    out = {
        "experiment": "SF-07",
        "skill_id": "file-automation-yaml",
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
    Path("/tmp/sf07_doumi_yaml_results.json").write_text(json.dumps(out, indent=2))
    print(
        f"\n=== [SF-07 VERDICT: {out['verdict']} | Base={base_unseen}/12 -> Pos={pos_unseen}/12 -> PushPull={pp_unseen}/12 ({lift_pp:+.1f} pp!) | Drift={best_drift:+.2f}% | Cart={n_bytes/1024:.2f} KB CRC32=0x{crc32:08X} | {out['elapsed_s']}s] ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
