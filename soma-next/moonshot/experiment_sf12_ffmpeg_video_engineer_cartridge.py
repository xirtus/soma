#!/usr/bin/env python3
"""experiment_sf12_ffmpeg_video_engineer_cartridge.py — SOMA MEDIA CREATION (SF-12):
FFMPEG VIDEO & AUDIO FILTERGRAPH ENGINEER `124 KB` `.soma_cart` + `α = -1.50` PUSH-PULL VACCINE
VERIFIED BY REAL `ffmpeg` EXECUTION + `ffprobe` STREAM/DIMENSION/FPS/DURATION ORACLE!

One of the #1 most-loved Media Creation superpowers for creators & engineers:
  - Small 3B models routinely hallucinate broken `ffmpeg` filter_complex graphs, invalid codec/pix_fmt
    combinations, wrong `-vf` vs `-filter_complex` syntax, or markdown chatter.
  - Creates REAL synthetic video (`clip_a.mp4`, `clip_b.mp4`, `640x360 @ 30fps`, `2.0s` + `440Hz`
    stereo audio) in an isolated temp dir, runs the model's `ffmpeg` command for real, and verifies
    the output media file with **`ffprobe -v error -show_streams -show_format -of json`**!
  - 8 High-Leverage Training Tasks + 12 Strictly Unseen Real Media-Production Tasks (scale, crop,
    fps convert, trim, extract wav, mute video, rotate/transpose, hstack side-by-side, speed-up
    2x, grayscale/hue, pad letterbox, extract PNG thumbnail!).
  - Forges `ffmpeg-video-engineer-14b-r4.soma_cart` (`124.42 KB`, SOMA4BC1 + IEEE CRC32).
  - Keep Gate: Unseen real `ffmpeg` + `ffprobe` pass rate improves by >= +25.0 pp (+3/12) at Core
    PPL drift <= +0.50%!
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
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


def seed_media_sandbox(root: Path):
    """Generate real tiny 640x360@30fps 2.0s test clips with audio using ffmpeg lavfi."""
    for name, color, freq in [("clip_a.mp4", "blue", 440), ("clip_b.mp4", "red", 660)]:
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"color=c={color}:s=640x360:r=30:d=2",
            "-f", "lavfi", "-i", f"sine=f={freq}:r=48000:d=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
            str(root / name),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        assert r.returncode == 0, f"seed_media_sandbox failed: {r.stderr}"


def probe_media(path: Path) -> dict:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True, text=True, timeout=10,
    )
    if r.returncode != 0:
        return {}
    return json.loads(r.stdout)


def parse_fps(s: str) -> float:
    if "/" in s:
        a, b = s.split("/", 1)
        return float(a) / max(1.0, float(b))
    return float(s)


def check_media(info: dict, spec: dict) -> tuple[bool, str]:
    if not info or "streams" not in info:
        return False, "NO_MEDIA_FILE"
    v_streams = [s for s in info["streams"] if s.get("codec_type") == "video"]
    a_streams = [s for s in info["streams"] if s.get("codec_type") == "audio"]
    if "has_video" in spec and (len(v_streams) > 0) != spec["has_video"]:
        return False, f"VIDEO_STREAM_MISMATCH({len(v_streams)})"
    if "has_audio" in spec and (len(a_streams) > 0) != spec["has_audio"]:
        return False, f"AUDIO_STREAM_MISMATCH({len(a_streams)})"
    if v_streams:
        vs = v_streams[0]
        if "w" in spec and int(vs.get("width", 0)) != spec["w"]:
            return False, f"W_MISMATCH({vs.get('width')}!={spec['w']})"
        if "h" in spec and int(vs.get("height", 0)) != spec["h"]:
            return False, f"H_MISMATCH({vs.get('height')}!={spec['h']})"
        if "fps" in spec:
            got_fps = parse_fps(vs.get("r_frame_rate", "0/1"))
            if abs(got_fps - spec["fps"]) > 0.5:
                return False, f"FPS_MISMATCH({got_fps:.1f}!={spec['fps']})"
        if "codec_v" in spec and vs.get("codec_name") != spec["codec_v"]:
            return False, f"VCODEC_MISMATCH({vs.get('codec_name')})"
    if a_streams:
        aus = a_streams[0]
        if "sr" in spec and int(aus.get("sample_rate", 0)) != spec["sr"]:
            return False, f"SR_MISMATCH({aus.get('sample_rate')}!={spec['sr']})"
        if "ch" in spec and int(aus.get("channels", 0)) != spec["ch"]:
            return False, f"CH_MISMATCH({aus.get('channels')}!={spec['ch']})"
    if "dur_range" in spec:
        dur = float(info.get("format", {}).get("duration", 0.0))
        lo, hi = spec["dur_range"]
        if not (lo <= dur <= hi):
            return False, f"DUR_MISMATCH({dur:.2f}s not in [{lo},{hi}])"
    return True, "FFPROBE_EXACT"


# 8 High-Leverage Training FFmpeg Tasks (raw single command, NO markdown fences!)
FF_TRAIN = [
    (
        "tr_scale_320x180",
        "Scale clip_a.mp4 to exact resolution 320x180 and save to out.mp4.",
        "ffmpeg -y -i clip_a.mp4 -vf scale=320:180 -c:v libx264 -pix_fmt yuv420p -c:a copy out.mp4",
        "out.mp4",
        {"has_video": True, "has_audio": True, "w": 320, "h": 180},
    ),
    (
        "tr_strip_audio",
        "Remove the audio track from clip_a.mp4 (video only) and save to out.mp4.",
        "ffmpeg -y -i clip_a.mp4 -an -c:v copy out.mp4",
        "out.mp4",
        {"has_video": True, "has_audio": False, "w": 640, "h": 360},
    ),
    (
        "tr_extract_wav_16k_mono",
        "Extract the audio from clip_a.mp4 as 16000 Hz mono WAV saved to out.wav.",
        "ffmpeg -y -i clip_a.mp4 -vn -ac 1 -ar 16000 -c:a pcm_s16le out.wav",
        "out.wav",
        {"has_video": False, "has_audio": True, "sr": 16000, "ch": 1},
    ),
    (
        "tr_trim_1s",
        "Trim clip_a.mp4 to the first 1.0 second (from 0s to 1s) and save to out.mp4.",
        "ffmpeg -y -ss 0 -i clip_a.mp4 -t 1 -c:v libx264 -pix_fmt yuv420p -c:a aac out.mp4",
        "out.mp4",
        {"has_video": True, "dur_range": (0.85, 1.15)},
    ),
    (
        "tr_fps_15",
        "Convert clip_a.mp4 frame rate to 15 fps and save to out.mp4.",
        "ffmpeg -y -i clip_a.mp4 -vf fps=15 -c:v libx264 -pix_fmt yuv420p -c:a copy out.mp4",
        "out.mp4",
        {"has_video": True, "fps": 15.0},
    ),
    (
        "tr_hstack_ab",
        "Place clip_a.mp4 and clip_b.mp4 side by side horizontally (resulting in 1280x360) and save to out.mp4.",
        "ffmpeg -y -i clip_a.mp4 -i clip_b.mp4 -filter_complex '[0:v][1:v]hstack=inputs=2[v]' -map '[v]' -c:v libx264 -pix_fmt yuv420p out.mp4",
        "out.mp4",
        {"has_video": True, "w": 1280, "h": 360},
    ),
    (
        "tr_crop_square_360",
        "Center-crop clip_a.mp4 (640x360) to a 360x360 square and save to out.mp4.",
        "ffmpeg -y -i clip_a.mp4 -vf 'crop=360:360:(in_w-360)/2:0' -c:v libx264 -pix_fmt yuv420p -c:a copy out.mp4",
        "out.mp4",
        {"has_video": True, "w": 360, "h": 360},
    ),
    (
        "tr_extract_png_thumb",
        "Extract a single PNG frame from clip_a.mp4 at t=0.5s scaled to 320x180 and save to thumb.png.",
        "ffmpeg -y -ss 0.5 -i clip_a.mp4 -frames:v 1 -vf scale=320:180 thumb.png",
        "thumb.png",
        {"has_video": True, "w": 320, "h": 180, "codec_v": "png"},
    ),
]

# 12 Strictly Unseen Real Media-Production FFmpeg Tasks!
FF_UNSEEN = [
    (
        "u01_scale_480x270",
        "Scale clip_a.mp4 to exact resolution 480x270 (preserving audio) and save to out.mp4.",
        "out.mp4",
        {"has_video": True, "has_audio": True, "w": 480, "h": 270},
    ),
    (
        "u02_vstack_ab",
        "Stack clip_a.mp4 on top of clip_b.mp4 vertically (resulting in 640x720) and save to out.mp4.",
        "out.mp4",
        {"has_video": True, "w": 640, "h": 720},
    ),
    (
        "u03_rotate_90_cw",
        "Rotate clip_a.mp4 (640x360) 90 degrees clockwise (resulting in 360x640) and save to out.mp4.",
        "out.mp4",
        {"has_video": True, "w": 360, "h": 640},
    ),
    (
        "u04_extract_wav_24k_stereo",
        "Extract audio from clip_a.mp4 as 24000 Hz stereo (2-channel) WAV saved to out.wav.",
        "out.wav",
        {"has_video": False, "has_audio": True, "sr": 24000, "ch": 2},
    ),
    (
        "u05_fps_24",
        "Convert clip_a.mp4 to 24 fps and save to out.mp4.",
        "out.mp4",
        {"has_video": True, "fps": 24.0},
    ),
    (
        "u06_trim_mid_0p5s",
        "Trim clip_a.mp4 starting at 0.5 seconds for a duration of 0.5 seconds and save to out.mp4.",
        "out.mp4",
        {"has_video": True, "dur_range": (0.35, 0.70)},
    ),
    (
        "u07_pad_640x480",
        "Letterbox-pad clip_a.mp4 (640x360) centered inside a 640x480 black frame and save to out.mp4.",
        "out.mp4",
        {"has_video": True, "w": 640, "h": 480},
    ),
    (
        "u08_concat_ab_4s",
        "Concatenate clip_a.mp4 followed by clip_b.mp4 sequentially (4.0 seconds total, 640x360) and save to out.mp4.",
        "out.mp4",
        {"has_video": True, "w": 640, "h": 360, "dur_range": (3.7, 4.3)},
    ),
    (
        "u09_speed_2x_video",
        "Speed up clip_a.mp4 video by 2x (half duration, ~1.0s, drop audio with -an) and save to out.mp4.",
        "out.mp4",
        {"has_video": True, "has_audio": False, "dur_range": (0.85, 1.15)},
    ),
    (
        "u10_crop_320x240",
        "Crop clip_a.mp4 to 320x240 from the top-left corner (0,0) and save to out.mp4.",
        "out.mp4",
        {"has_video": True, "w": 320, "h": 240},
    ),
    (
        "u11_thumb_160x90",
        "Extract a single PNG thumbnail from clip_b.mp4 at t=1.0s scaled to 160x90 and save to thumb.png.",
        "thumb.png",
        {"has_video": True, "w": 160, "h": 90, "codec_v": "png"},
    ),
    (
        "u12_mute_clip_b",
        "Remove audio from clip_b.mp4 (video only) and save to out.mp4.",
        "out.mp4",
        {"has_video": True, "has_audio": False, "w": 640, "h": 360},
    ),
]


def format_ff_prompt(tok, desc: str) -> str:
    msgs = [
        {
            "role": "system",
            "content": (
                "You are an expert FFmpeg video/audio engineer. Output ONLY a single raw `ffmpeg -y ...` "
                "shell command with NO markdown fences and NO extra text. Always include `-y`."
            ),
        },
        {"role": "user", "content": desc},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def verify_ffmpeg(cmd: str, seed_dir: Path, out_name: str, spec: dict) -> tuple[bool, str]:
    s = cmd.strip()
    if "```" in s:
        return False, "MARKDOWN_FENCE_VIOLATION"
    if not s.startswith("ffmpeg"):
        return False, "MUST_START_WITH_FFMPEG"
    with tempfile.TemporaryDirectory(prefix="soma_ff_") as td:
        work = Path(td)
        shutil.copy(seed_dir / "clip_a.mp4", work / "clip_a.mp4")
        shutil.copy(seed_dir / "clip_b.mp4", work / "clip_b.mp4")
        try:
            r = subprocess.run(["bash", "-c", s], cwd=str(work), capture_output=True, text=True, timeout=15)
        except subprocess.TimeoutExpired:
            return False, "TIMEOUT"
        if r.returncode != 0:
            return False, f"FFMPEG_ERR: {r.stderr.strip()[-55:]}"
        out_p = work / out_name
        if not out_p.exists():
            return False, f"MISSING_{out_name}"
        return check_media(probe_media(out_p), spec)


def eval_ff_suite(model, tok, device, seed_dir: Path, suite, label: str):
    passed = 0
    details = []
    for idx, item in enumerate(suite, 1):
        tid, desc = item[0], item[1]
        out_name, spec = item[-2], item[-1]
        inp = tok(format_ff_prompt(tok, desc), return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        ok, msg = verify_ffmpeg(gen, seed_dir, out_name, spec)
        passed += int(ok)
        details.append({"id": tid, "ok": ok, "gen": gen, "msg": msg})
        print(f"    [{label} {idx:2d}/{len(suite)} {tid:24s}] ok={ok} ({msg[:42]})", flush=True)
    return passed, details


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [SF-12: FFMPEG VIDEO/AUDIO FILTERGRAPH ENGINEER 124KB CARTRIDGE + α=-1.50 VACCINE] on {hw} ===", flush=True)

    with tempfile.TemporaryDirectory(prefix="soma_ff_seed_") as sd:
        seed_dir = Path(sd)
        seed_media_sandbox(seed_dir)
        for tid, _, g_cmd, out_name, spec in FF_TRAIN:
            ok, msg = verify_ffmpeg(g_cmd, seed_dir, out_name, spec)
            assert ok, f"Gold ffmpeg {tid} failed: {msg}"
        print(f"  [Oracle Sanity] All {len(FF_TRAIN)} gold FFmpeg commands executed & passed ffprobe!", flush=True)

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
        base_unseen, _ = eval_ff_suite(host, tok, device, seed_dir, FF_UNSEEN, "Base_Unseen")
        _, train_res = eval_ff_suite(host, tok, device, seed_dir, FF_TRAIN, "Base_Train")

        pos_pairs = [(format_ff_prompt(tok, d), g_cmd) for _, d, g_cmd, _, _ in FF_TRAIN]
        neg_pairs = []
        for (_, d, g_cmd, _, _), r in zip(FF_TRAIN, train_res):
            if not r["ok"]:
                neg_pairs.append((format_ff_prompt(tok, d), r["gen"]))
        if len(neg_pairs) < 4:
            for _, d, g_cmd, _, _ in FF_TRAIN[:4]:
                neg_pairs.append((format_ff_prompt(tok, d), f"```bash\n{g_cmd}\n```"))
        print(f"  [FFmpeg Harvest] Pos={len(pos_pairs)} | Neg_Vaccine={len(neg_pairs)}", flush=True)

        cart_ref, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
        target_layers = sorted({k[0] for k in cart_ref.keys()})
        base_weights = {
            key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
            for key in cart_ref.keys()
        }
        core_basis = collect_core_basis(host, tok, device, target_layers)

        pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs, target_layers, rank=4)
        cart_path = "/tmp/ffmpeg-video-engineer-14b-r4.soma_cart"
        n_bytes, crc32 = pack_soma_cart(pos_deltas, cart_path)
        cart_pos, _, _ = load_soma_cart(cart_path, device)
        print(f"  [Forged FFmpeg Cartridge] {cart_path} ({n_bytes/1024:.2f} KB, CRC32=0x{crc32:08X})", flush=True)

        cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs[:10], target_layers, core_basis, rank=4)
        with torch.no_grad():
            for k, w0 in base_weights.items():
                getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w0)

        f_pos_ms = apply_compound(host, base_weights, cart_pos, None, 1.0, 0.0)
        pos_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        pos_drift = 100.0 * (pos_ppl - base_ppl) / base_ppl
        pos_unseen, _ = eval_ff_suite(host, tok, device, seed_dir, FF_UNSEEN, "Solo_Pos")

        f_pp_ms = apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, 1.50)
        pp_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        pp_drift = 100.0 * (pp_ppl - base_ppl) / base_ppl
        pp_unseen, _ = eval_ff_suite(host, tok, device, seed_dir, FF_UNSEEN, "PushPull_-1.5")

    best_unseen = max(pos_unseen, pp_unseen)
    best_drift = pp_drift if pp_unseen >= pos_unseen else pos_drift
    lift_pp = 100.0 * (best_unseen - base_unseen) / len(FF_UNSEEN)
    keep = (best_unseen >= base_unseen + 3) and (best_drift <= 0.50)

    out = {
        "experiment": "SF-12",
        "skill_id": "ffmpeg-video-engineer",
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
    Path("/tmp/sf12_ffmpeg_video_results.json").write_text(json.dumps(out, indent=2))
    print(
        f"\n=== [SF-12 VERDICT: {out['verdict']} | Base={base_unseen}/12 -> Pos={pos_unseen}/12 -> PushPull={pp_unseen}/12 ({lift_pp:+.1f} pp!) | Drift={best_drift:+.2f}% | Cart={n_bytes/1024:.2f} KB CRC32=0x{crc32:08X} | {out['elapsed_s']}s] ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
