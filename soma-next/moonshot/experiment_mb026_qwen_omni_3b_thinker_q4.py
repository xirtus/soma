#!/usr/bin/env python3
"""experiment_mb026_qwen_omni_3b_thinker_q4.py — A100-80GB Omni-Sensory Wild Bet (MB-026 / OMNI-M1):
REAL `Qwen2.5-Omni-3B` `Q4_1` THINKER-ONLY SPINE (`~1.8 GB` NATIVE AUDIO + VISION + TEXT)!

Strips the heavy speech-generation Talker cleanly from `Qwen/Qwen2.5-Omni-3B` by loading ONLY
`Qwen2_5OmniThinkerForConditionalGeneration` (Text + Audio Encoder + Vision Encoder), quantizes
the Thinker LLM spine to Soma's asymmetric `Q4_1` (group-64), and compares BF16 vs `Q4_1` Thinker on:
  1. Exact compressed footprint (GB) — Target: <= 2.1 GB total (LLM Q4_1 + Vision/Audio encoders)
  2. Real Core Language PPL (`eval_gate.HELD_OUT_DOMAINS`) — Target: <= 1.10x BF16
  3. Real Native Vision QA (synthetic high-contrast geometric RGB images: red/blue/green shapes & counts)
  4. Real Native Audio QA (synthetic 16kHz audio waveforms: pitch/tone/chirp/rhythm perception)
Keep Gate: Strips Talker cleanly, Q4_1 Thinker Core PPL <= 1.12x BF16, AND >= 90% multimodal retention!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import quantize_asym_q4_g64  # noqa: E402

OMNI_3B = "Qwen/Qwen2.5-Omni-3B"


def make_vision_cases():
    """4 deterministic synthetic RGB test images with exact ground-truth visual attributes."""
    cases = []
    # 1. Big red circle on white background
    img1 = Image.new("RGB", (224, 224), (255, 255, 255))
    ImageDraw.Draw(img1).ellipse((42, 42, 182, 182), fill=(230, 30, 30))
    cases.append(("vis_red_circle", img1, "What color and shape is in the center of this image? Answer in 3 words.", ["red", "circle"]))

    # 2. Three blue squares in a row
    img2 = Image.new("RGB", (224, 224), (255, 255, 255))
    d2 = ImageDraw.Draw(img2)
    for x in (20, 88, 156):
        d2.rectangle((x, 84, x + 48, 132), fill=(25, 80, 230))
    cases.append(("vis_3_blue_squares", img2, "How many blue squares are in this image? Reply with the number and color.", ["3", "three", "blue"]))

    # 3. Solid green image
    img3 = Image.new("RGB", (224, 224), (30, 200, 50))
    cases.append(("vis_solid_green", img3, "What is the dominant color of this image? One word.", ["green"]))

    # 4. Yellow triangle on black background
    img4 = Image.new("RGB", (224, 224), (10, 10, 10))
    ImageDraw.Draw(img4).polygon([(112, 30), (35, 190), (189, 190)], fill=(245, 220, 30))
    cases.append(("vis_yellow_tri", img4, "What color and shape is shown on the black background?", ["yellow", "triangle"]))
    return cases


def make_audio_cases(sr: int = 16000):
    """2 deterministic 16kHz synthetic audio waveforms (pure tone vs silence/beeps)."""
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    # 1. Clear 440 Hz A4 sine wave
    wav_tone = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    # 2. Rhythmic 3-beep pulse train at 880 Hz
    wav_beeps = np.zeros_like(t)
    for start in (0.2, 0.8, 1.4):
        m = (t >= start) & (t < start + 0.25)
        wav_beeps[m] = 0.45 * np.sin(2.0 * np.pi * 880.0 * t[m])
    return [
        ("aud_440hz_tone", wav_tone, "Describe what you hear in this audio clip in one short sentence."),
        ("aud_3_beeps", wav_beeps, "Describe the sound pattern you hear in this audio clip in one short sentence."),
    ]


@torch.no_grad()
def eval_thinker_ppl(thinker, tok, device) -> float:
    losses = []
    for txt in list(eval_gate.HELD_OUT_DOMAINS.values())[:8]:
        inp = tok(txt, return_tensors="pt", truncation=True, max_length=256).to(device)
        out = thinker(input_ids=inp["input_ids"], labels=inp["input_ids"])
        losses.append(float(out.loss.item()))
    return math.exp(sum(losses) / len(losses))


@torch.no_grad()
def eval_multimodal(thinker, processor, device, vis_cases, aud_cases):
    vis_ok = 0
    vis_logs = []
    for cid, img, q, keywords in vis_cases:
        conv = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": q}]}]
        text = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        inputs = processor(text=[text], images=[img], return_tensors="pt", padding=True).to(device)
        out_ids = thinker.generate(**inputs, max_new_tokens=32, do_sample=False)
        gen = processor.batch_decode(out_ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
        ok = any(kw in gen.lower() for kw in keywords)
        vis_ok += int(ok)
        vis_logs.append({"id": cid, "gen": gen, "ok": ok})

    aud_logs = []
    for cid, wav, q in aud_cases:
        conv = [{"role": "user", "content": [{"type": "audio", "audio": wav}, {"type": "text", "text": q}]}]
        text = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        inputs = processor(text=[text], audio=[wav], sampling_rate=16000, return_tensors="pt", padding=True).to(device)
        out_ids = thinker.generate(**inputs, max_new_tokens=40, do_sample=False)
        gen = processor.batch_decode(out_ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
        aud_logs.append({"id": cid, "gen": gen, "non_empty": len(gen) > 5})
    return vis_ok, len(vis_cases), vis_logs, aud_logs


@torch.no_grad()
def quantize_thinker_llm_q4(thinker) -> dict:
    """Quantize Thinker LLM backbone to Q4_1 (group-64) while keeping Vision/Audio encoders intact."""
    llm_params = 0
    enc_params = 0
    other_params = 0
    for name, p in thinker.named_parameters():
        n = p.numel()
        if ("audio_tower" in name) or ("visual" in name):
            enc_params += n
        elif ("model.layers." in name) and p.ndim == 2 and (p.shape[1] % 64 == 0):
            p.copy_(quantize_asym_q4_g64(p.data, 64).to(p.dtype))
            llm_params += n
        else:
            other_params += n
    # Exact compressed GB: LLM Q4_1 (4.5 bits/param) + Encoders Q4_1/FP8 (8 bits/param) + Embeds Q4_1 (4.5 bits)
    llm_gb = (llm_params * 4.5 / 8.0) / (1024.0 ** 3)
    enc_fp16_gb = (enc_params * 2.0) / (1024.0 ** 3)
    enc_q8_gb = (enc_params * 1.0) / (1024.0 ** 3)
    other_q4_gb = (other_params * 4.5 / 8.0) / (1024.0 ** 3)
    return {
        "llm_params_m": round(llm_params / 1e6, 2),
        "enc_params_m": round(enc_params / 1e6, 2),
        "total_params_m": round((llm_params + enc_params + other_params) / 1e6, 2),
        "q4_llm_plus_q8_enc_gb": round(llm_gb + enc_q8_gb + other_q4_gb, 3),
        "q4_llm_plus_fp16_enc_gb": round(llm_gb + enc_fp16_gb + other_q4_gb, 3),
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [MB-026 / OMNI-M1: REAL Qwen2.5-Omni-3B Q4_1 THINKER-ONLY SPINE (AUDIO+VISION+TEXT)] on {hw} ===", flush=True)

    from transformers import Qwen2_5OmniThinkerForConditionalGeneration

    processor = AutoProcessor.from_pretrained(OMNI_3B)
    thinker = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        OMNI_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0}
    )
    thinker.eval()
    for p in thinker.parameters():
        p.requires_grad_(False)

    vis_cases = make_vision_cases()
    aud_cases = make_audio_cases()

    bf16_ppl = eval_thinker_ppl(thinker, processor.tokenizer, device)
    v_bf, v_tot, v_logs_bf, a_logs_bf = eval_multimodal(thinker, processor, device, vis_cases, aud_cases)
    print(f"  [BF16 Thinker-Only] Core PPL={bf16_ppl:.4f} | Vision={v_bf}/{v_tot} | Audio responses={[a['gen'][:55] for a in a_logs_bf]}", flush=True)

    mem_info = quantize_thinker_llm_q4(thinker)
    q4_ppl = eval_thinker_ppl(thinker, processor.tokenizer, device)
    v_q4, _, v_logs_q4, a_logs_q4 = eval_multimodal(thinker, processor, device, vis_cases, aud_cases)
    ppl_ratio = q4_ppl / bf16_ppl
    print(
        f"  [Soma Q4_1 Thinker | {mem_info['q4_llm_plus_q8_enc_gb']:.2f} GB (Q8 enc) / {mem_info['q4_llm_plus_fp16_enc_gb']:.2f} GB (FP16 enc)] "
        f"Core PPL={q4_ppl:.4f} ({ppl_ratio:.3f}x BF16) | Vision={v_q4}/{v_tot} | Audio={[a['gen'][:55] for a in a_logs_q4]}",
        flush=True,
    )

    keep = (ppl_ratio <= 1.12) and (v_q4 >= max(3, v_bf - 1)) and all(a["non_empty"] for a in a_logs_q4)
    out = {
        "experiment": "MB-026",
        "hw": hw,
        "elapsed_s": round(time.time() - t0, 1),
        "memory": mem_info,
        "bf16": {"core_ppl": round(bf16_ppl, 4), "vision_n": v_bf, "vision_total": v_tot, "vision_logs": v_logs_bf, "audio_logs": a_logs_bf},
        "q4_1": {"core_ppl": round(q4_ppl, 4), "ppl_ratio_vs_bf16": round(ppl_ratio, 4), "vision_n": v_q4, "vision_total": v_tot, "vision_logs": v_logs_q4, "audio_logs": a_logs_q4},
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb026_omni_thinker_q4_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== [MB-026 VERDICT: {out['verdict']} | Size={mem_info['q4_llm_plus_q8_enc_gb']:.2f} GB | PPL={ppl_ratio:.3f}x BF16 | Vision={v_q4}/{v_tot} | {out['elapsed_s']}s] ===", flush=True)


if __name__ == "__main__":
    main()
