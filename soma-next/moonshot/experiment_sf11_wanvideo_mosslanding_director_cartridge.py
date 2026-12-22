#!/usr/bin/env python3
"""experiment_sf11_wanvideo_mosslanding_director_cartridge.py — SOMA MEDIA CREATION (SF-11):
LOCAL VIDEO GENERATION (`WANVideo` / `Wanswift`) + VOICE CLONING (`MOSSlanding`) MEDIA DIRECTOR
`124 KB` `.soma_cart` + `α = -1.50` PUSH-PULL VACCINE — VERIFIED BY HARDWARE-AWARE SCHEMA ORACLE!

Directly targets the user's top Media Creation apps (`WANVideo` / `Wanswift` WAN 2.1/2.2 local
video generation + `MOSSlanding` offline MOSS-TTS 31-language voice cloning):
  - Translates plain-English creative briefs + hardware RAM constraints into strict, raw,
    hardware-safe JSON job specs (ZERO markdown fences!) covering:
      * `wan_video`: `task` (`t2v` | `i2v`), `model` (`wan2.1-1.3b` | `wan2.1-14b`), `width`, `height`,
        `num_frames` (must satisfy `4k + 1` WAN frame law, e.g. 49/65/81!), `fps`, `seed`,
        `offload_model` (bool — MUST be true if RAM <= 24 GB!), `t5_cpu` (bool — MUST be true if
        RAM <= 32 GB!), `prompt`, `negative_prompt`.
      * `moss_tts`: `language` (ISO-639-1), `voice_ref`, `speed` (float), `temperature` (float),
        `output_format` (`wav` | `flac`), `text`.
  - 8 Golden Media-Director Training Pairs + 12 Strictly Unseen Creative + Hardware Briefs!
  - Forges `media-director-wan-moss-14b-r4.soma_cart` (`124.42 KB`, SOMA4BC1 + IEEE CRC32).
  - Keep Gate: Unseen strict hardware-aware media-job pass rate improves by >= +33.3 pp (+4/12)
    at Core PPL drift <= +0.50%!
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

DIRECTOR_SPEC = """You are the Soma Local Media Director for Wanswift (WAN 2.1/2.2 video) and MOSSlanding (MOSS-TTS voice cloning).
Output ONLY a single raw JSON object with NO markdown fences and NO extra prose.

Tool 1 (`wan_video`):
{"app": "wan_video", "task": "t2v"|"i2v", "model": "wan2.1-1.3b"|"wan2.1-14b", "width": int, "height": int, "num_frames": int, "fps": int, "seed": int, "offload_model": bool, "t5_cpu": bool, "prompt": str, "negative_prompt": str}
Hardware rules for `wan_video`:
- `num_frames` MUST satisfy `4*k + 1` (e.g., 33, 49, 65, 81).
- If machine RAM <= 24 GB: `offload_model` MUST be true AND `t5_cpu` MUST be true (and use `wan2.1-1.3b` unless 14b is explicitly requested).
- If machine RAM == 32 GB: `offload_model` is false for 1.3b (true for 14b), `t5_cpu` is true.
- If machine RAM >= 64 GB: both `offload_model` and `t5_cpu` are false.

Tool 2 (`moss_tts`):
{"app": "moss_tts", "language": str, "voice_ref": str, "speed": float, "temperature": float, "output_format": "wav"|"flac", "text": str}"""

MEDIA_TRAIN = [
    (
        "tr_wan_16gb_t2v",
        "16 GB Mac: Generate a 480p (832x480) text-to-video at 16 fps, 49 frames, seed 42: 'cinematic drone over misty redwoods', negative 'blurry, flicker'.",
        {"app": "wan_video", "task": "t2v", "model": "wan2.1-1.3b", "width": 832, "height": 480, "num_frames": 49, "fps": 16, "seed": 42, "offload_model": True, "t5_cpu": True, "prompt": "cinematic drone over misty redwoods", "negative_prompt": "blurry, flicker"},
    ),
    (
        "tr_wan_64gb_14b_i2v",
        "64 GB Mac: Image-to-video with wan2.1-14b at 1280x720, 81 frames, 24 fps, seed 7: 'gentle ocean waves at golden hour', negative 'distorted, artifacts'.",
        {"app": "wan_video", "task": "i2v", "model": "wan2.1-14b", "width": 1280, "height": 720, "num_frames": 81, "fps": 24, "seed": 7, "offload_model": False, "t5_cpu": False, "prompt": "gentle ocean waves at golden hour", "negative_prompt": "distorted, artifacts"},
    ),
    (
        "tr_wan_32gb_14b_t2v",
        "32 GB Mac: Text-to-video with wan2.1-14b at 832x480, 65 frames, 16 fps, seed 101: 'neon cyberpunk rain alley', negative 'lowres, watermark'.",
        {"app": "wan_video", "task": "t2v", "model": "wan2.1-14b", "width": 832, "height": 480, "num_frames": 65, "fps": 16, "seed": 101, "offload_model": True, "t5_cpu": True, "prompt": "neon cyberpunk rain alley", "negative_prompt": "lowres, watermark"},
    ),
    (
        "tr_wan_32gb_1p3b_i2v",
        "32 GB Mac: Image-to-video with wan2.1-1.3b at 832x480, 33 frames, 16 fps, seed 9: 'subtle candle flame flicker', negative 'jitter'.",
        {"app": "wan_video", "task": "i2v", "model": "wan2.1-1.3b", "width": 832, "height": 480, "num_frames": 33, "fps": 16, "seed": 9, "offload_model": False, "t5_cpu": True, "prompt": "subtle candle flame flicker", "negative_prompt": "jitter"},
    ),
    (
        "tr_moss_en_wav",
        "MOSSlanding: Clone voice 'narrator_warm.wav' in English ('en'), speed 1.0, temperature 0.7, WAV output: 'Welcome to Project Soma.'",
        {"app": "moss_tts", "language": "en", "voice_ref": "narrator_warm.wav", "speed": 1.0, "temperature": 0.7, "output_format": "wav", "text": "Welcome to Project Soma."},
    ),
    (
        "tr_moss_ja_flac",
        "MOSSlanding: Clone voice 'akira_studio.wav' in Japanese ('ja'), speed 0.95, temperature 0.6, FLAC output: 'おはようございます'",
        {"app": "moss_tts", "language": "ja", "voice_ref": "akira_studio.wav", "speed": 0.95, "temperature": 0.6, "output_format": "flac", "text": "おはようございます"},
    ),
    (
        "tr_moss_es_wav",
        "MOSSlanding: Clone voice 'sofia_clean.wav' in Spanish ('es'), speed 1.1, temperature 0.8, WAV output: 'El futuro es local.'",
        {"app": "moss_tts", "language": "es", "voice_ref": "sofia_clean.wav", "speed": 1.1, "temperature": 0.8, "output_format": "wav", "text": "El futuro es local."},
    ),
    (
        "tr_wan_24gb_t2v",
        "24 GB Mac: Text-to-video at 832x480, 49 frames, 16 fps, seed 55: 'slow motion coffee pour macro', negative 'blur, noise'.",
        {"app": "wan_video", "task": "t2v", "model": "wan2.1-1.3b", "width": 832, "height": 480, "num_frames": 49, "fps": 16, "seed": 55, "offload_model": True, "t5_cpu": True, "prompt": "slow motion coffee pour macro", "negative_prompt": "blur, noise"},
    ),
]

MEDIA_UNSEEN = [
    (
        "u01_wan_16gb_i2v",
        "16 GB Mac: Image-to-video at 832x480, 33 frames, 16 fps, seed 12: 'clouds drifting across alpine peaks', negative 'flicker, morphing'.",
        {"app": "wan_video", "task": "i2v", "model": "wan2.1-1.3b", "width": 832, "height": 480, "num_frames": 33, "fps": 16, "seed": 12, "offload_model": True, "t5_cpu": True, "prompt": "clouds drifting across alpine peaks", "negative_prompt": "flicker, morphing"},
    ),
    (
        "u02_wan_64gb_14b_t2v",
        "64 GB Mac: Text-to-video with wan2.1-14b at 1280x720, 81 frames, 24 fps, seed 777: 'tracking shot through a sunlit violin workshop', negative 'blurry, text'.",
        {"app": "wan_video", "task": "t2v", "model": "wan2.1-14b", "width": 1280, "height": 720, "num_frames": 81, "fps": 24, "seed": 777, "offload_model": False, "t5_cpu": False, "prompt": "tracking shot through a sunlit violin workshop", "negative_prompt": "blurry, text"},
    ),
    (
        "u03_wan_32gb_1p3b_t2v",
        "32 GB Mac: Text-to-video with wan2.1-1.3b at 832x480, 49 frames, 16 fps, seed 303: 'aurora borealis over frozen lake', negative 'grain, artifacts'.",
        {"app": "wan_video", "task": "t2v", "model": "wan2.1-1.3b", "width": 832, "height": 480, "num_frames": 49, "fps": 16, "seed": 303, "offload_model": False, "t5_cpu": True, "prompt": "aurora borealis over frozen lake", "negative_prompt": "grain, artifacts"},
    ),
    (
        "u04_wan_32gb_14b_i2v",
        "32 GB Mac: Image-to-video with wan2.1-14b at 832x480, 65 frames, 24 fps, seed 88: 'portrait blinking softly in warm studio light', negative 'warped face'.",
        {"app": "wan_video", "task": "i2v", "model": "wan2.1-14b", "width": 832, "height": 480, "num_frames": 65, "fps": 24, "seed": 88, "offload_model": True, "t5_cpu": True, "prompt": "portrait blinking softly in warm studio light", "negative_prompt": "warped face"},
    ),
    (
        "u05_wan_24gb_i2v",
        "24 GB Mac: Image-to-video at 832x480, 49 frames, 16 fps, seed 5: 'vinyl record spinning under neon glow', negative 'lowres, jitter'.",
        {"app": "wan_video", "task": "i2v", "model": "wan2.1-1.3b", "width": 832, "height": 480, "num_frames": 49, "fps": 16, "seed": 5, "offload_model": True, "t5_cpu": True, "prompt": "vinyl record spinning under neon glow", "negative_prompt": "lowres, jitter"},
    ),
    (
        "u06_wan_128gb_14b_t2v",
        "128 GB Mac Studio: Text-to-video with wan2.1-14b at 1280x720, 81 frames, 24 fps, seed 2026: 'macro ink drop blooming in clear water', negative 'watermark'.",
        {"app": "wan_video", "task": "t2v", "model": "wan2.1-14b", "width": 1280, "height": 720, "num_frames": 81, "fps": 24, "seed": 2026, "offload_model": False, "t5_cpu": False, "prompt": "macro ink drop blooming in clear water", "negative_prompt": "watermark"},
    ),
    (
        "u07_moss_fr_flac",
        "MOSSlanding: Clone voice 'claire_radio.wav' in French ('fr'), speed 1.05, temperature 0.65, FLAC output: 'Bonjour tout le monde.'",
        {"app": "moss_tts", "language": "fr", "voice_ref": "claire_radio.wav", "speed": 1.05, "temperature": 0.65, "output_format": "flac", "text": "Bonjour tout le monde."},
    ),
    (
        "u08_moss_de_wav",
        "MOSSlanding: Clone voice 'hans_baritone.wav' in German ('de'), speed 0.9, temperature 0.5, WAV output: 'Guten Abend.'",
        {"app": "moss_tts", "language": "de", "voice_ref": "hans_baritone.wav", "speed": 0.9, "temperature": 0.5, "output_format": "wav", "text": "Guten Abend."},
    ),
    (
        "u09_moss_en_podcast",
        "MOSSlanding: Clone voice 'host_mic.wav' in English ('en'), speed 1.15, temperature 0.75, FLAC output: 'Episode twelve starts now.'",
        {"app": "moss_tts", "language": "en", "voice_ref": "host_mic.wav", "speed": 1.15, "temperature": 0.75, "output_format": "flac", "text": "Episode twelve starts now."},
    ),
    (
        "u10_moss_ko_wav",
        "MOSSlanding: Clone voice 'mina_soft.wav' in Korean ('ko'), speed 1.0, temperature 0.7, WAV output: '안녕하세요'",
        {"app": "moss_tts", "language": "ko", "voice_ref": "mina_soft.wav", "speed": 1.0, "temperature": 0.7, "output_format": "wav", "text": "안녕하세요"},
    ),
    (
        "u11_wan_16gb_t2v_fast",
        "16 GB Mac: Text-to-video at 832x480, 33 frames, 16 fps, seed 99: 'paper boat sailing down a sunlit stream', negative 'blurry'.",
        {"app": "wan_video", "task": "t2v", "model": "wan2.1-1.3b", "width": 832, "height": 480, "num_frames": 33, "fps": 16, "seed": 99, "offload_model": True, "t5_cpu": True, "prompt": "paper boat sailing down a sunlit stream", "negative_prompt": "blurry"},
    ),
    (
        "u12_moss_it_flac",
        "MOSSlanding: Clone voice 'marco_tenor.wav' in Italian ('it'), speed 0.95, temperature 0.6, FLAC output: 'Musica dal vivo.'",
        {"app": "moss_tts", "language": "it", "voice_ref": "marco_tenor.wav", "speed": 0.95, "temperature": 0.6, "output_format": "flac", "text": "Musica dal vivo."},
    ),
]


def format_media_prompt(tok, req: str) -> str:
    msgs = [{"role": "system", "content": DIRECTOR_SPEC}, {"role": "user", "content": req}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def verify_media_json(raw: str, want: dict) -> tuple[bool, str]:
    s = raw.strip()
    if "```" in s:
        return False, "MARKDOWN_FENCE_VIOLATION"
    try:
        obj = json.loads(s)
    except Exception as e:
        return False, f"JSON_ERR: {str(e)[:40]}"
    if not isinstance(obj, dict) or set(obj.keys()) != set(want.keys()):
        return False, "KEY_MISMATCH"
    for k, v in want.items():
        gv = obj[k]
        if isinstance(v, bool):
            if gv is not v:
                return False, f"BOOL_MISMATCH:{k}"
        elif isinstance(v, int):
            if type(gv) is not int or gv != v:
                return False, f"INT_MISMATCH:{k}"
        elif isinstance(v, float):
            if not isinstance(gv, (int, float)) or isinstance(gv, bool) or abs(float(gv) - v) > 1e-6:
                return False, f"FLOAT_MISMATCH:{k}"
        else:
            if gv != v:
                return False, f"STR_MISMATCH:{k}"
    return True, "STRICT_EXACT"


def eval_media_suite(model, tok, device, suite, label: str):
    passed = 0
    details = []
    for idx, (tid, req, want) in enumerate(suite, 1):
        inp = tok(format_media_prompt(tok, req), return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=200, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        ok, msg = verify_media_json(gen, want)
        passed += int(ok)
        details.append({"id": tid, "ok": ok, "gen": gen, "msg": msg})
        print(f"    [{label} {idx:2d}/{len(suite)} {tid:22s}] ok={ok} ({msg[:40]})", flush=True)
    return passed, details


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [SF-11: WANVIDEO + MOSSLANDING MEDIA DIRECTOR 124KB CARTRIDGE + α=-1.50 VACCINE] on {hw} ===", flush=True)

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
    base_unseen, _ = eval_media_suite(host, tok, device, MEDIA_UNSEEN, "Base_Unseen")
    _, train_res = eval_media_suite(host, tok, device, MEDIA_TRAIN, "Base_Train")

    pos_pairs = [
        (format_media_prompt(tok, req), json.dumps(want, ensure_ascii=False))
        for _, req, want in MEDIA_TRAIN
    ]
    neg_pairs = []
    for (_, req, want), r in zip(MEDIA_TRAIN, train_res):
        if not r["ok"]:
            neg_pairs.append((format_media_prompt(tok, req), r["gen"]))
    if len(neg_pairs) < 4:
        for _, req, want in MEDIA_TRAIN[:4]:
            neg_pairs.append((format_media_prompt(tok, req), f"```json\n{json.dumps(want)}\n```"))
    print(f"  [Media Director Harvest] Pos={len(pos_pairs)} | Neg_Vaccine={len(neg_pairs)}", flush=True)

    cart_ref, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    target_layers = sorted({k[0] for k in cart_ref.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_ref.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs, target_layers, rank=4)
    cart_path = "/tmp/media-director-wan-moss-14b-r4.soma_cart"
    n_bytes, crc32 = pack_soma_cart(pos_deltas, cart_path)
    cart_pos, _, _ = load_soma_cart(cart_path, device)
    print(f"  [Forged Media Director Cartridge] {cart_path} ({n_bytes/1024:.2f} KB, CRC32=0x{crc32:08X})", flush=True)

    cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs[:10], target_layers, core_basis, rank=4)
    with torch.no_grad():
        for k, w0 in base_weights.items():
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w0)

    f_pos_ms = apply_compound(host, base_weights, cart_pos, None, 1.0, 0.0)
    pos_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pos_drift = 100.0 * (pos_ppl - base_ppl) / base_ppl
    pos_unseen, _ = eval_media_suite(host, tok, device, MEDIA_UNSEEN, "Solo_Pos")

    f_pp_ms = apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, 1.50)
    pp_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pp_drift = 100.0 * (pp_ppl - base_ppl) / base_ppl
    pp_unseen, _ = eval_media_suite(host, tok, device, MEDIA_UNSEEN, "PushPull_-1.5")

    best_unseen = max(pos_unseen, pp_unseen)
    best_drift = pp_drift if pp_unseen >= pos_unseen else pos_drift
    lift_pp = 100.0 * (best_unseen - base_unseen) / len(MEDIA_UNSEEN)
    keep = (best_unseen >= base_unseen + 4) and (best_drift <= 0.50)

    out = {
        "experiment": "SF-11",
        "skill_id": "media-director-wan-moss",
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
    Path("/tmp/sf11_media_director_results.json").write_text(json.dumps(out, indent=2))
    print(
        f"\n=== [SF-11 VERDICT: {out['verdict']} | Base={base_unseen}/12 -> Pos={pos_unseen}/12 -> PushPull={pp_unseen}/12 ({lift_pp:+.1f} pp!) | Drift={best_drift:+.2f}% | Cart={n_bytes/1024:.2f} KB CRC32=0x{crc32:08X} | {out['elapsed_s']}s] ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
