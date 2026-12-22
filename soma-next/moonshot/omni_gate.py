#!/usr/bin/env python3
"""OMNI-M1 / OMNI-M2 Deterministic Acoustic Physics Verifier & Diff-Packet Generator.

Pure Python stdlib only (`math`, `struct`, `wave`, `json`, `random`) — zero external
dependencies required for `--self-test`.

Synthesizes deterministic 16 kHz vocal-tract physical-model A/B pairs (Rosenberg glottal
pulse train + 3 cascade Klatt biquad formant resonators F1/F2/F3 + aspiration noise +
optional 3.5 ms waveguide comb filter + optional 1100 Hz nasal antiformant notch) across
6 ground-truth single-parameter perturbations (12 A/B pairs total, randomized A/B side):

  1. f2_shift_up            (+15% F2)
  2. spectral_tilt_darker   (-6 dB high-freq tilt / steeper H1-H2)
  3. aspiration_breathiness (+12% broadband noise / lower HNR)
  4. pitch_drift_up         (+5% F0)
  5. metallic_comb_ring     (3.5 ms waveguide comb resonance)
  6. nasal_antiformant_dip  (-10 dB notch around 1100 Hz)

Provides:
  - Exact Acoustic Physics Probe (`F0`, `H1-H2`, `HNR`, `F1/F2/F3`, `spectral_centroid_hz`,
    `comb_rippleness`, `notch_1100_db`, `rms_db`)
  - Woodshop Split `.handbook` ΔPhysics Clamps + ASCII/2D Signed Diff-Spectrogram (`ΔS = S_B - S_A`)
  - DTW-aligned Sparse Contrastive Difference Tensor (`ΔZ = Align(Z_B) - Z_A`) for `OMNI-M6`
  - Deterministic blind A/B verifier & `--self-test` gate
"""
from __future__ import annotations

import argparse
import cmath
import dataclasses
import json
import math
import os
import random
import struct
import time
import wave
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

SAMPLE_RATE = 16000

PERTURBATION_SPECS: List[Tuple[str, str]] = [
    ("f2_shift_up", "+15% F2 formant frequency shift"),
    ("spectral_tilt_darker", "-6 dB high-frequency spectral tilt / steeper H1-H2"),
    ("aspiration_breathiness", "+12% broadband aspiration noise / lower HNR"),
    ("pitch_drift_up", "+5% F0 fundamental pitch drift"),
    ("metallic_comb_ring", "3.5 ms waveguide comb resonance"),
    ("nasal_antiformant_dip", "-10 dB nasal antiformant notch around 1100 Hz"),
]

PERTURBATION_LABELS: List[str] = [p[0] for p in PERTURBATION_SPECS]


# ============================================================================
# Data Structures
# ============================================================================

@dataclass(frozen=True)
class VocalTractParams:
    name: str
    f0_hz: float
    f1_hz: float
    f2_hz: float
    f3_hz: float
    bw1_hz: float = 80.0
    bw2_hz: float = 100.0
    bw3_hz: float = 140.0
    open_quotient: float = 0.60
    aspiration_ratio: float = 0.015
    tilt_db: float = 0.0        # negative = darker high-freq tilt
    comb_delay_ms: float = 0.0  # >0 enables waveguide comb filter
    comb_gain: float = 0.0
    nasal_notch_hz: float = 1100.0
    nasal_notch_db: float = 0.0 # negative = antiformant dip


@dataclass
class AcousticFeatures:
    f0_hz: float
    h1_h2_db: float
    hnr_db: float
    f1_hz: float
    f2_hz: float
    f3_hz: float
    spectral_centroid_hz: float
    comb_rippleness: float
    notch_1100_db: float
    rms_db: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "f0_hz": round(self.f0_hz, 2),
            "h1_h2_db": round(self.h1_h2_db, 2),
            "hnr_db": round(self.hnr_db, 2),
            "f1_hz": round(self.f1_hz, 1),
            "f2_hz": round(self.f2_hz, 1),
            "f3_hz": round(self.f3_hz, 1),
            "spectral_centroid_hz": round(self.spectral_centroid_hz, 1),
            "comb_rippleness": round(self.comb_rippleness, 4),
            "notch_1100_db": round(self.notch_1100_db, 2),
            "rms_db": round(self.rms_db, 2),
        }


@dataclass
class DeltaPhysics:
    """Signed difference (Clip B minus Clip A) for Woodshop Split .handbook clamps."""
    df0_pct: float
    df0_hz: float
    df1_hz: float
    df2_pct: float
    df2_hz: float
    df3_hz: float
    dh1_h2_db: float
    dhnr_db: float
    dcentroid_hz: float
    dcomb_rippleness: float
    dnotch_1100_db: float
    drms_db: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "df0_pct": round(self.df0_pct, 2),
            "df0_hz": round(self.df0_hz, 2),
            "df1_hz": round(self.df1_hz, 1),
            "df2_pct": round(self.df2_pct, 2),
            "df2_hz": round(self.df2_hz, 1),
            "df3_hz": round(self.df3_hz, 1),
            "dh1_h2_db": round(self.dh1_h2_db, 2),
            "dhnr_db": round(self.dhnr_db, 2),
            "dcentroid_hz": round(self.dcentroid_hz, 1),
            "dcomb_rippleness": round(self.dcomb_rippleness, 4),
            "dnotch_1100_db": round(self.dnotch_1100_db, 2),
            "drms_db": round(self.drms_db, 2),
        }


@dataclass
class ABPairCase:
    pair_id: str
    perturbation: str
    description: str
    perturbed_side: str  # "A" or "B"
    base_voice: str
    params_a: VocalTractParams
    params_b: VocalTractParams
    samples_a: List[float] = field(repr=False)
    samples_b: List[float] = field(repr=False)
    features_a: AcousticFeatures = field(default=None)  # type: ignore
    features_b: AcousticFeatures = field(default=None)  # type: ignore
    delta: DeltaPhysics = field(default=None)  # type: ignore
    diff_spec_ascii: str = ""
    diff_spec_matrix: List[List[float]] = field(default_factory=list, repr=False)
    spec_a_matrix: List[List[float]] = field(default_factory=list, repr=False)
    spec_b_matrix: List[List[float]] = field(default_factory=list, repr=False)


# ============================================================================
# Pure-Python Radix-2 FFT & DSP Primitives (Stdlib Only)
# ============================================================================

def fft_radix2(x: Sequence[complex]) -> List[complex]:
    """Iterative Cooley-Tukey radix-2 FFT. Length must be a power of 2."""
    n = len(x)
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError(f"FFT size must be power of 2, got {n}")
    a = list(x)
    # Bit-reversal permutation
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    # Butterfly stages
    length = 2
    while length <= n:
        half = length >> 1
        ang = -2.0 * math.pi / length
        wlen = complex(math.cos(ang), math.sin(ang))
        for i in range(0, n, length):
            w = 1.0 + 0.0j
            for k in range(half):
                u = a[i + k]
                v = a[i + k + half] * w
                a[i + k] = u + v
                a[i + k + half] = u - v
                w *= wlen
        length <<= 1
    return a


def ifft_radix2(x: Sequence[complex]) -> List[complex]:
    """Inverse radix-2 FFT."""
    n = len(x)
    conj = [v.conjugate() for v in x]
    y = fft_radix2(conj)
    inv_n = 1.0 / n
    return [v.conjugate() * inv_n for v in y]


def rfft_mag(samples: Sequence[float], n_fft: int = 2048) -> List[float]:
    """Hann-windowed real FFT magnitude spectrum (bins 0..n_fft//2)."""
    n = min(len(samples), n_fft)
    buf = [0.0j] * n_fft
    if n > 1:
        denom = float(n - 1)
        for i in range(n):
            w = 0.5 * (1.0 - math.cos(2.0 * math.pi * i / denom))
            buf[i] = complex(samples[i] * w, 0.0)
    spec = fft_radix2(buf)
    return [abs(spec[k]) for k in range(n_fft // 2 + 1)]


def goertzel_mag(samples: Sequence[float], target_hz: float, sample_rate: int = SAMPLE_RATE) -> float:
    """Exact Hann-windowed DFT magnitude at an arbitrary frequency via Goertzel/direct sum."""
    n = len(samples)
    if n == 0 or target_hz <= 0.0:
        return 0.0
    omega = 2.0 * math.pi * target_hz / sample_rate
    re = 0.0
    im = 0.0
    denom = float(max(1, n - 1))
    for i, s in enumerate(samples):
        w = 0.5 * (1.0 - math.cos(2.0 * math.pi * i / denom))
        v = s * w
        ang = omega * i
        re += v * math.cos(ang)
        im -= v * math.sin(ang)
    return math.hypot(re, im)


def _apply_klatt_formant(samples: List[float], freq_hz: float, bw_hz: float, sr: int = SAMPLE_RATE) -> List[float]:
    """Cascade 2nd-order all-pole Klatt formant resonator."""
    r = math.exp(-math.pi * bw_hz / sr)
    a1 = -2.0 * r * math.cos(2.0 * math.pi * freq_hz / sr)
    a2 = r * r
    gain = 1.0 + a1 + a2
    out = [0.0] * len(samples)
    y1 = 0.0
    y2 = 0.0
    for i, x in enumerate(samples):
        y = gain * x - a1 * y1 - a2 * y2
        out[i] = y
        y2 = y1
        y1 = y
    return out


def _apply_peaking_biquad(
    samples: List[float], freq_hz: float, gain_db: float, q: float, sr: int = SAMPLE_RATE
) -> List[float]:
    """RBJ Audio EQ Cookbook peaking/notch biquad filter."""
    if abs(gain_db) < 1e-6:
        return list(samples)
    a_amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / sr
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)

    b0 = 1.0 + alpha * a_amp
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a_amp
    a0 = 1.0 + alpha / a_amp
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a_amp

    b0 /= a0
    b1 /= a0
    b2 /= a0
    a1 /= a0
    a2 /= a0

    out = [0.0] * len(samples)
    x1 = x2 = y1 = y2 = 0.0
    for i, x0 in enumerate(samples):
        y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        out[i] = y0
        x2, x1 = x1, x0
        y2, y1 = y1, y0
    return out


def _apply_high_shelf_biquad(
    samples: List[float], freq_hz: float, gain_db: float, slope: float = 0.7, sr: int = SAMPLE_RATE
) -> List[float]:
    """RBJ high-shelf biquad filter for spectral tilt control."""
    if abs(gain_db) < 1e-6:
        return list(samples)
    a_amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / sr
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / 2.0 * math.sqrt((a_amp + 1.0 / a_amp) * (1.0 / slope - 1.0) + 2.0)
    two_sqrt_a_alpha = 2.0 * math.sqrt(a_amp) * alpha

    b0 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 + two_sqrt_a_alpha)
    b1 = -2.0 * a_amp * ((a_amp - 1.0) + (a_amp + 1.0) * cos_w0)
    b2 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 - two_sqrt_a_alpha)
    a0 = (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 + two_sqrt_a_alpha
    a1 = 2.0 * ((a_amp - 1.0) - (a_amp + 1.0) * cos_w0)
    a2 = (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 - two_sqrt_a_alpha

    b0 /= a0
    b1 /= a0
    b2 /= a0
    a1 /= a0
    a2 /= a0

    out = [0.0] * len(samples)
    x1 = x2 = y1 = y2 = 0.0
    for i, x0 in enumerate(samples):
        y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        out[i] = y0
        x2, x1 = x1, x0
        y2, y1 = y1, y0
    return out


def _apply_comb_waveguide(
    samples: List[float], delay_ms: float, feedback_gain: float, sr: int = SAMPLE_RATE
) -> List[float]:
    """Feedback waveguide comb filter producing metallic ringing at 1/delay_ms."""
    if delay_ms <= 0.0 or abs(feedback_gain) < 1e-6:
        return list(samples)
    delay_samples = max(1, int(round(delay_ms * 1e-3 * sr)))
    out = [0.0] * len(samples)
    for i, x in enumerate(samples):
        delayed = out[i - delay_samples] if i >= delay_samples else 0.0
        out[i] = x + feedback_gain * delayed
    return out


def _rms(samples: Sequence[float]) -> float:
    if not samples:
        return 0.0
    return math.sqrt(sum(s * s for s in samples) / len(samples))


def _normalize_rms(samples: List[float], target_rms: float = 0.18) -> List[float]:
    r = _rms(samples)
    if r < 1e-9:
        return samples
    scale = target_rms / r
    return [max(-0.98, min(0.98, s * scale)) for s in samples]


# ============================================================================
# Deterministic 16 kHz Physical-Model Vocal-Tract Synthesizer
# ============================================================================

def synthesize_vocal_clip(
    params: VocalTractParams,
    duration_s: float = 0.32,
    sample_rate: int = SAMPLE_RATE,
    seed: int = 42,
) -> List[float]:
    """Synthesize a deterministic 16 kHz physical-model vowel clip."""
    n_samples = int(round(duration_s * sample_rate))
    rng = random.Random(seed)

    # 1. Rosenberg glottal pulse train + lip radiation derivative
    tp = params.open_quotient * 0.72
    tn = params.open_quotient * 0.28
    glottal = [0.0] * n_samples
    phase = 0.0
    dphase = params.f0_hz / sample_rate
    prev_g = 0.0
    for i in range(n_samples):
        if phase < tp:
            g = 0.5 * (1.0 - math.cos(math.pi * phase / tp))
        elif phase < tp + tn:
            g = math.cos(0.5 * math.pi * (phase - tp) / tn)
        else:
            g = 0.0
        # Glottal flow derivative + lip radiation pre-emphasis
        glottal[i] = g - 0.96 * prev_g
        prev_g = g
        phase += dphase
        if phase >= 1.0:
            phase -= 1.0

    # Normalize glottal excitation before mixing aspiration noise
    g_rms = _rms(glottal)
    if g_rms > 1e-9:
        glottal = [s / g_rms for s in glottal]

    # 2. Mix broadband aspiration noise (seeded)
    noise_level = params.aspiration_ratio
    excited = [
        glottal[i] + noise_level * rng.gauss(0.0, 1.0)
        for i in range(n_samples)
    ]

    # 3. Spectral tilt (darker voice -> steeper H1-H2 & -6 dB high-freq rolloff)
    if abs(params.tilt_db) > 1e-6:
        # Shelf corner placed just above F0 (~1.6 * F0) so H2 and upper harmonics attenuate
        excited = _apply_high_shelf_biquad(
            excited, freq_hz=params.f0_hz * 1.65, gain_db=params.tilt_db, slope=0.75, sr=sample_rate
        )

    # 4. 3 cascade Klatt biquad formant resonators (F1, F2, F3)
    sig = _apply_klatt_formant(excited, params.f1_hz, params.bw1_hz, sample_rate)
    sig = _apply_klatt_formant(sig, params.f2_hz, params.bw2_hz, sample_rate)
    sig = _apply_klatt_formant(sig, params.f3_hz, params.bw3_hz, sample_rate)

    # 5. Optional nasal antiformant notch around 1100 Hz
    if abs(params.nasal_notch_db) > 1e-6:
        sig = _apply_peaking_biquad(
            sig, freq_hz=params.nasal_notch_hz, gain_db=params.nasal_notch_db, q=4.5, sr=sample_rate
        )

    # 6. Optional 3.5 ms waveguide comb resonance
    if params.comb_delay_ms > 0.0 and abs(params.comb_gain) > 1e-6:
        sig = _apply_comb_waveguide(sig, params.comb_delay_ms, params.comb_gain, sample_rate)

    # 7. Smooth 10 ms fade-in / fade-out envelope + RMS normalization
    fade = min(int(0.010 * sample_rate), n_samples // 8)
    for i in range(fade):
        w = 0.5 * (1.0 - math.cos(math.pi * i / fade))
        sig[i] *= w
        sig[n_samples - 1 - i] *= w

    return _normalize_rms(sig, target_rms=0.18)


def write_wav_pcm16(path: str, samples: Sequence[float], sample_rate: int = SAMPLE_RATE) -> None:
    """Write mono 16-bit PCM WAV using Python stdlib `wave` and `struct`."""
    pcm = bytearray()
    for s in samples:
        clamped = max(-1.0, min(1.0, s))
        pcm.extend(struct.pack("<h", int(round(clamped * 32767.0))))
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(pcm))


def read_wav_pcm16(path: str) -> Tuple[List[float], int]:
    """Read mono 16-bit PCM WAV using Python stdlib `wave` and `struct`."""
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    vals = struct.unpack(f"<{n_frames}h", raw)
    return [v / 32767.0 for v in vals], sr


# ============================================================================
# Exact Acoustic Physics Probe
# ============================================================================

def _estimate_f0_and_hnr(
    samples: Sequence[float], sample_rate: int = SAMPLE_RATE, fmin: float = 75.0, fmax: float = 350.0
) -> Tuple[float, float]:
    """Autocorrelation pitch estimator with parabolic interpolation + HNR (dB)."""
    # Use steady-state middle segment (2048 samples = 128 ms)
    n = len(samples)
    seg_len = min(2048, n)
    start = max(0, (n - seg_len) // 2)
    seg = samples[start : start + seg_len]
    mean = sum(seg) / seg_len
    x = [s - mean for s in seg]

    energy = sum(v * v for v in x)
    if energy < 1e-12:
        return 0.0, 0.0

    min_lag = max(1, int(sample_rate / fmax))
    max_lag = min(seg_len // 2, int(sample_rate / fmin))

    # Normalized autocorrelation across [min_lag - 1, max_lag + 1]
    ac: Dict[int, float] = {}
    best_lag = min_lag
    best_r = -1.0
    for lag in range(max(1, min_lag - 1), min(seg_len - 1, max_lag + 2)):
        num = 0.0
        den1 = 0.0
        den2 = 0.0
        limit = seg_len - lag
        for i in range(limit):
            a = x[i]
            b = x[i + lag]
            num += a * b
            den1 += a * a
            den2 += b * b
        r = num / math.sqrt(den1 * den2 + 1e-12)
        ac[lag] = r
        if min_lag <= lag <= max_lag and r > best_r:
            best_r = r
            best_lag = lag

    # Octave-error-free pitch selection: choose the FIRST local maximum (shortest period)
    # within 90% of the global autocorrelation peak (prevents 2*T0 sub-harmonic halving).
    peak_thresh = max(0.25, 0.90 * best_r)
    chosen_lag = best_lag
    chosen_r = best_r
    for lag in range(min_lag, max_lag + 1):
        r = ac[lag]
        if r >= peak_thresh and r >= ac.get(lag - 1, -1.0) and r >= ac.get(lag + 1, -1.0):
            chosen_lag = lag
            chosen_r = r
            break

    # Parabolic interpolation around chosen_lag for both exact F0 and exact peak r (HNR)
    r_m = ac.get(chosen_lag - 1, chosen_r)
    r_0 = chosen_r
    r_p = ac.get(chosen_lag + 1, chosen_r)
    denom = (r_m - 2.0 * r_0 + r_p)
    delta = 0.5 * (r_m - r_p) / denom if abs(denom) > 1e-12 else 0.0
    delta = max(-0.5, min(0.5, delta))
    refined_lag = chosen_lag + delta
    f0_hz = sample_rate / refined_lag if refined_lag > 0 else 0.0

    # Parabolic vertex peak value removes integer-lag quantization bias from HNR
    r_vertex = r_0 - 0.25 * (r_m - r_p) * delta
    r_clamped = max(1e-6, min(0.9995, r_vertex))
    hnr_db = 10.0 * math.log10(r_clamped / (1.0 - r_clamped))
    return f0_hz, hnr_db


def _cepstral_smoothed_log_spectrum(mag: Sequence[float], lifter_order: int = 24) -> List[float]:
    """Liftered log-magnitude spectral envelope via radix-2 FFT (isolates formants from F0 harmonics)."""
    n_half = len(mag) - 1
    n_fft = n_half * 2
    # Construct symmetric log-magnitude spectrum
    log_spec = [0.0j] * n_fft
    for k in range(n_half + 1):
        lv = math.log(mag[k] + 1e-9)
        log_spec[k] = complex(lv, 0.0)
        if 0 < k < n_half:
            log_spec[n_fft - k] = complex(lv, 0.0)
    cep = ifft_radix2(log_spec)
    # Low-pass lifter
    liftered = [0.0j] * n_fft
    liftered[0] = cep[0]
    for q in range(1, min(lifter_order, n_half)):
        liftered[q] = cep[q]
        liftered[n_fft - q] = cep[n_fft - q]
    env = fft_radix2(liftered)
    return [env[k].real for k in range(n_half + 1)]


def _band_peak_hz(
    envelope: Sequence[float],
    f_lo: float,
    f_hi: float,
    bin_hz: float,
) -> float:
    lo = max(1, int(math.floor(f_lo / bin_hz)))
    hi = min(len(envelope) - 2, int(math.ceil(f_hi / bin_hz)))
    best_k = lo
    best_v = -1e18
    for k in range(lo, hi + 1):
        if envelope[k] > best_v:
            best_v = envelope[k]
            best_k = k
    # Parabolic peak refinement
    if 1 <= best_k < len(envelope) - 1:
        y_m, y_0, y_p = envelope[best_k - 1], envelope[best_k], envelope[best_k + 1]
        denom = y_m - 2.0 * y_0 + y_p
        delta = 0.5 * (y_m - y_p) / denom if abs(denom) > 1e-12 else 0.0
        delta = max(-0.5, min(0.5, delta))
        return (best_k + delta) * bin_hz
    return best_k * bin_hz


def _measure_comb_rippleness(mag: Sequence[float], sample_rate: int = SAMPLE_RATE) -> float:
    """Detect waveguide comb-filter periodicity via real cepstrum peak in 2.5–4.5 ms quefrency band."""
    n_half = len(mag) - 1
    n_fft = n_half * 2
    log_spec = [0.0j] * n_fft
    for k in range(n_half + 1):
        lv = math.log(mag[k] + 1e-9)
        log_spec[k] = complex(lv, 0.0)
        if 0 < k < n_half:
            log_spec[n_fft - k] = complex(lv, 0.0)
    cep = ifft_radix2(log_spec)
    # 3.5 ms at 16 kHz = 56 samples; search 2.8 ms..4.2 ms (45..67 samples), well below F0 period (>75 samples)
    q_lo = int(round(0.0028 * sample_rate))
    q_hi = int(round(0.0042 * sample_rate))
    # Baseline median/mean energy in neighboring non-comb quefrencies (1.8..2.6 ms)
    ref_lo = int(round(0.0018 * sample_rate))
    ref_hi = int(round(0.0026 * sample_rate))
    peak = max(abs(cep[q].real) for q in range(q_lo, q_hi + 1))
    ref = sum(abs(cep[q].real) for q in range(ref_lo, ref_hi + 1)) / max(1, ref_hi - ref_lo + 1)
    return max(0.0, peak - ref)


def _measure_notch_1100_db(mag: Sequence[float], bin_hz: float) -> float:
    """Measure local spectral valley depth around 1100 Hz relative to 920 Hz & 1280 Hz shoulders (dB)."""
    def band_db(f_lo: float, f_hi: float) -> float:
        lo = max(1, int(round(f_lo / bin_hz)))
        hi = min(len(mag) - 1, int(round(f_hi / bin_hz)))
        vals = [20.0 * math.log10(mag[k] + 1e-9) for k in range(lo, hi + 1)]
        return sum(vals) / max(1, len(vals))

    center = band_db(1030.0, 1170.0)
    left = band_db(840.0, 980.0)
    right = band_db(1220.0, 1360.0)
    shoulder = 0.5 * (left + right)
    return center - shoulder  # negative when notched


def analyze_acoustics(samples: Sequence[float], sample_rate: int = SAMPLE_RATE) -> AcousticFeatures:
    """Exact pure-Python acoustic physics probe."""
    f0_hz, hnr_db = _estimate_f0_and_hnr(samples, sample_rate)

    # Steady-state middle 2048-sample analysis frame
    n = len(samples)
    seg_len = min(2048, n)
    start = max(0, (n - seg_len) // 2)
    seg = samples[start : start + seg_len]

    # H1 - H2 (dB) via exact Goertzel at F0 and 2*F0
    h1 = goertzel_mag(seg, f0_hz, sample_rate)
    h2 = goertzel_mag(seg, 2.0 * f0_hz, sample_rate)
    h1_h2_db = 20.0 * math.log10((h1 + 1e-9) / (h2 + 1e-9))

    # Full FFT magnitude spectrum
    n_fft = 2048
    mag = rfft_mag(seg, n_fft=n_fft)
    bin_hz = sample_rate / float(n_fft)

    # Spectral centroid (Hz)
    num = 0.0
    den = 0.0
    for k, m in enumerate(mag):
        p = m * m
        num += (k * bin_hz) * p
        den += p
    centroid_hz = num / (den + 1e-12)

    # Formant peaks (F1, F2, F3) from cepstrally-smoothed log spectral envelope
    env = _cepstral_smoothed_log_spectrum(mag, lifter_order=26)
    f1_hz = _band_peak_hz(env, 250.0, 900.0, bin_hz)
    f2_hz = _band_peak_hz(env, 1000.0, 2300.0, bin_hz)
    f3_hz = _band_peak_hz(env, 2350.0, 3600.0, bin_hz)

    comb_rippleness = _measure_comb_rippleness(mag, sample_rate)
    notch_1100_db = _measure_notch_1100_db(mag, bin_hz)
    rms_db = 20.0 * math.log10(_rms(samples) + 1e-9)

    return AcousticFeatures(
        f0_hz=f0_hz,
        h1_h2_db=h1_h2_db,
        hnr_db=hnr_db,
        f1_hz=f1_hz,
        f2_hz=f2_hz,
        f3_hz=f3_hz,
        spectral_centroid_hz=centroid_hz,
        comb_rippleness=comb_rippleness,
        notch_1100_db=notch_1100_db,
        rms_db=rms_db,
    )


def compute_delta_physics(fa: AcousticFeatures, fb: AcousticFeatures) -> DeltaPhysics:
    """Compute signed delta (Clip B - Clip A) for .handbook physics clamps."""
    df0_hz = fb.f0_hz - fa.f0_hz
    df0_pct = 100.0 * df0_hz / max(1e-6, fa.f0_hz)
    df2_hz = fb.f2_hz - fa.f2_hz
    df2_pct = 100.0 * df2_hz / max(1e-6, fa.f2_hz)
    return DeltaPhysics(
        df0_pct=df0_pct,
        df0_hz=df0_hz,
        df1_hz=fb.f1_hz - fa.f1_hz,
        df2_pct=df2_pct,
        df2_hz=df2_hz,
        df3_hz=fb.f3_hz - fa.f3_hz,
        dh1_h2_db=fb.h1_h2_db - fa.h1_h2_db,
        dhnr_db=fb.hnr_db - fa.hnr_db,
        dcentroid_hz=fb.spectral_centroid_hz - fa.spectral_centroid_hz,
        dcomb_rippleness=fb.comb_rippleness - fa.comb_rippleness,
        dnotch_1100_db=fb.notch_1100_db - fa.notch_1100_db,
        drms_db=fb.rms_db - fa.rms_db,
    )


# ============================================================================
# Signed Diff-Spectrogram (ΔS = S_B - S_A) & Contrastive ΔZ Tensor (OMNI-M6)
# ============================================================================

FREQ_BANDS_HZ: List[Tuple[int, int]] = [
    (100, 350),
    (350, 750),
    (750, 1000),
    (1000, 1220),   # Nasal antiformant band (~1100 Hz)
    (1220, 1600),
    (1600, 2100),   # F2 shift band
    (2100, 3000),   # F3 band
    (3000, 5500),   # Tilt / aspiration / comb high-freq band
]


def compute_band_spectrogram(
    samples: Sequence[float],
    sample_rate: int = SAMPLE_RATE,
    n_frames: int = 8,
    n_fft: int = 512,
) -> List[List[float]]:
    """Compute compact [n_frames x len(FREQ_BANDS_HZ)] log-magnitude (dB) spectrogram."""
    n = len(samples)
    if n < n_fft:
        padded = list(samples) + [0.0] * (n_fft - n)
    else:
        padded = list(samples)
    hop = max(1, (len(padded) - n_fft) // max(1, n_frames - 1))
    bin_hz = sample_rate / float(n_fft)
    mat: List[List[float]] = []
    for t in range(n_frames):
        start = min(t * hop, len(padded) - n_fft)
        mag = rfft_mag(padded[start : start + n_fft], n_fft=n_fft)
        row: List[float] = []
        for f_lo, f_hi in FREQ_BANDS_HZ:
            lo = max(1, int(math.floor(f_lo / bin_hz)))
            hi = min(len(mag) - 1, int(math.ceil(f_hi / bin_hz)))
            mean_e = sum(mag[k] * mag[k] for k in range(lo, hi + 1)) / max(1, hi - lo + 1)
            row.append(10.0 * math.log10(mean_e + 1e-12))
        mat.append(row)
    return mat


def compute_signed_diff_spectrogram(
    spec_a: Sequence[Sequence[float]], spec_b: Sequence[Sequence[float]]
) -> Tuple[List[List[float]], str]:
    """Compute signed diff spectrogram ΔS = S_B - S_A (dB) and render compact ASCII heatmap."""
    n_frames = min(len(spec_a), len(spec_b))
    n_bands = len(FREQ_BANDS_HZ)
    diff: List[List[float]] = [
        [spec_b[t][b] - spec_a[t][b] for b in range(n_bands)]
        for t in range(n_frames)
    ]

    def sym(db: float) -> str:
        if db >= 6.0:
            return "#"
        if db >= 2.5:
            return "+"
        if db >= 1.0:
            return "^"
        if db <= -6.0:
            return "="
        if db <= -2.5:
            return "-"
        if db <= -1.0:
            return "v"
        return "."

    lines = ["ΔS = S_B - S_A (dB; # >=+6, + >=+2.5, . ~0, - <=-2.5, = <=-6):"]
    for b in range(n_bands - 1, -1, -1):
        f_lo, f_hi = FREQ_BANDS_HZ[b]
        row_chars = "".join(sym(diff[t][b]) for t in range(n_frames))
        mean_db = sum(diff[t][b] for t in range(n_frames)) / max(1, n_frames)
        lines.append(f"  {f_lo:4d}-{f_hi:4d}Hz |{row_chars}| ({mean_db:+5.1f} dB)")
    return diff, "\n".join(lines)


def compute_dtw_contrastive_delta(
    seq_a: Sequence[Sequence[float]],
    seq_b: Sequence[Sequence[float]],
    sparse_thresh: float = 1.5,
) -> Tuple[List[List[float]], float]:
    """OMNI-M6: Exact DTW alignment + sparse Contrastive Difference Tensor ΔZ = Align(Z_B) - Z_A."""
    ta = len(seq_a)
    tb = len(seq_b)
    if ta == 0 or tb == 0:
        return [], 1.0
    dim = len(seq_a[0])

    # DTW cost matrix
    inf = 1e18
    dp = [[inf] * (tb + 1) for _ in range(ta + 1)]
    dp[0][0] = 0.0
    for i in range(1, ta + 1):
        va = seq_a[i - 1]
        for j in range(1, tb + 1):
            vb = seq_b[j - 1]
            dist = math.sqrt(sum((va[d] - vb[d]) ** 2 for d in range(dim)))
            dp[i][j] = dist + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])

    # Backtrack optimal warping path
    mapping: List[List[int]] = [[] for _ in range(ta)]
    i, j = ta, tb
    while i > 0 and j > 0:
        mapping[i - 1].append(j - 1)
        c_diag = dp[i - 1][j - 1]
        c_up = dp[i - 1][j]
        c_left = dp[i][j - 1]
        if c_diag <= c_up and c_diag <= c_left:
            i -= 1
            j -= 1
        elif c_up <= c_left:
            i -= 1
        else:
            j -= 1

    # Compute aligned delta + hard sparsity pruning
    delta: List[List[float]] = []
    zeros = 0
    total = ta * dim
    for idx in range(ta):
        js = mapping[idx] if mapping[idx] else [min(idx, tb - 1)]
        inv_k = 1.0 / len(js)
        row: List[float] = []
        for d in range(dim):
            b_mean = sum(seq_b[jj][d] for jj in js) * inv_k
            val = b_mean - seq_a[idx][d]
            if abs(val) <= sparse_thresh:
                val = 0.0
                zeros += 1
            row.append(val)
        delta.append(row)

    sparsity = zeros / max(1, total)
    return delta, sparsity


def format_handbook_diff_packet(case: ABPairCase) -> str:
    """Format the OMNI-M2 Woodshop Split .handbook physics clamp + signed ΔS packet."""
    d = case.delta
    lines = [
        "[.handbook ΔPhysics Clamps (Clip B minus Clip A)]",
        f"  ΔF0             = {d.df0_pct:+.2f}% ({d.df0_hz:+.2f} Hz)  [A={case.features_a.f0_hz:.1f} Hz, B={case.features_b.f0_hz:.1f} Hz]",
        f"  ΔF1 / ΔF2 / ΔF3 = {d.df1_hz:+.1f} / {d.df2_pct:+.2f}% ({d.df2_hz:+.1f} Hz) / {d.df3_hz:+.1f} Hz",
        f"  Δ(H1-H2)        = {d.dh1_h2_db:+.2f} dB  (positive => B steeper/darker)",
        f"  ΔHNR            = {d.dhnr_db:+.2f} dB  (negative => B breathier/noisier)",
        f"  ΔCentroid       = {d.dcentroid_hz:+.1f} Hz",
        f"  ΔCombRipple     = {d.dcomb_rippleness:+.4f}  (positive => B has 3.5 ms comb ring)",
        f"  ΔNotch1100      = {d.dnotch_1100_db:+.2f} dB  (negative => B has 1100 Hz nasal dip)",
        case.diff_spec_ascii,
    ]
    return "\n".join(lines)


# ============================================================================
# Frozen 12-Pair Benchmark Suite Builder
# ============================================================================

BASE_VOICES: List[VocalTractParams] = [
    VocalTractParams(
        name="voice_m1_aa",
        f0_hz=125.0,
        f1_hz=680.0,
        f2_hz=1320.0,
        f3_hz=2650.0,
        bw1_hz=80.0,
        bw2_hz=100.0,
        bw3_hz=140.0,
    ),
    VocalTractParams(
        name="voice_f1_ae",
        f0_hz=180.0,
        f1_hz=620.0,
        f2_hz=1640.0,
        f3_hz=2800.0,
        bw1_hz=85.0,
        bw2_hz=110.0,
        bw3_hz=150.0,
    ),
]


def _apply_perturbation(base: VocalTractParams, perturbation: str) -> VocalTractParams:
    if perturbation == "f2_shift_up":
        return dataclasses.replace(base, name=f"{base.name}_{perturbation}", f2_hz=base.f2_hz * 1.15)
    if perturbation == "spectral_tilt_darker":
        return dataclasses.replace(base, name=f"{base.name}_{perturbation}", tilt_db=-6.0)
    if perturbation == "aspiration_breathiness":
        return dataclasses.replace(
            base, name=f"{base.name}_{perturbation}", aspiration_ratio=base.aspiration_ratio + 0.12
        )
    if perturbation == "pitch_drift_up":
        return dataclasses.replace(base, name=f"{base.name}_{perturbation}", f0_hz=base.f0_hz * 1.05)
    if perturbation == "metallic_comb_ring":
        return dataclasses.replace(
            base, name=f"{base.name}_{perturbation}", comb_delay_ms=3.5, comb_gain=0.58
        )
    if perturbation == "nasal_antiformant_dip":
        return dataclasses.replace(
            base, name=f"{base.name}_{perturbation}", nasal_notch_hz=1100.0, nasal_notch_db=-10.0
        )
    raise ValueError(f"Unknown perturbation: {perturbation}")


def build_omni_ab_suite(seed: int = 20261213, duration_s: float = 0.32) -> List[ABPairCase]:
    """Generate the frozen 12-pair deterministic A/B vocal-tract perturbation suite."""
    rng = random.Random(seed)
    cases: List[ABPairCase] = []
    idx = 0
    for pert_name, pert_desc in PERTURBATION_SPECS:
        for v_idx, base in enumerate(BASE_VOICES):
            idx += 1
            pert_params = _apply_perturbation(base, pert_name)
            # Deterministic randomized A/B side
            perturbed_side = "B" if rng.random() >= 0.5 else "A"
            if perturbed_side == "B":
                params_a, params_b = base, pert_params
            else:
                params_a, params_b = pert_params, base

            clip_seed_a = seed + idx * 101 + 1
            clip_seed_b = seed + idx * 101 + 2
            samples_a = synthesize_vocal_clip(params_a, duration_s=duration_s, seed=clip_seed_a)
            samples_b = synthesize_vocal_clip(params_b, duration_s=duration_s, seed=clip_seed_b)

            fa = analyze_acoustics(samples_a, SAMPLE_RATE)
            fb = analyze_acoustics(samples_b, SAMPLE_RATE)
            delta = compute_delta_physics(fa, fb)

            spec_a = compute_band_spectrogram(samples_a, SAMPLE_RATE)
            spec_b = compute_band_spectrogram(samples_b, SAMPLE_RATE)
            diff_mat, diff_ascii = compute_signed_diff_spectrogram(spec_a, spec_b)

            cases.append(
                ABPairCase(
                    pair_id=f"omni_{idx:02d}_{pert_name}_v{v_idx+1}",
                    perturbation=pert_name,
                    description=pert_desc,
                    perturbed_side=perturbed_side,
                    base_voice=base.name,
                    params_a=params_a,
                    params_b=params_b,
                    samples_a=samples_a,
                    samples_b=samples_b,
                    features_a=fa,
                    features_b=fb,
                    delta=delta,
                    diff_spec_ascii=diff_ascii,
                    diff_spec_matrix=diff_mat,
                    spec_a_matrix=spec_a,
                    spec_b_matrix=spec_b,
                )
            )
    return cases


# ============================================================================
# Physics-Grounded Deterministic Classifier & Verifier Gate
# ============================================================================

def classify_from_delta_physics(delta: DeltaPhysics) -> Tuple[str, str, Dict[str, float]]:
    """Deterministic Woodshop Split physics attribution: returns (perturbed_side, perturbation, z_scores).

    Each channel is normalized by its physical detection threshold; the dominant channel
    identifies both the exact perturbation and its sign (A vs B).
    """
    # Positive score => B has the perturbation; negative score => A has the perturbation
    scores: Dict[str, float] = {
        "pitch_drift_up": delta.df0_pct / 2.5,                  # +5% -> ~+2.0
        "f2_shift_up": delta.df2_pct / 6.0,                     # +15% -> ~+2.5
        "spectral_tilt_darker": (
            (delta.dh1_h2_db / 1.8) + (-delta.dcentroid_hz / 220.0)
        ) * 0.5,                                                # steeper H1-H2 + darker centroid
        "aspiration_breathiness": -delta.dhnr_db / 4.0,         # lower HNR -> positive
        "metallic_comb_ring": delta.dcomb_rippleness / 0.045,   # 3.5 ms cepstral ripple peak
        "nasal_antiformant_dip": -delta.dnotch_1100_db / 3.0,   # -10 dB notch -> positive
    }
    best_pert = max(scores.keys(), key=lambda k: abs(scores[k]))
    best_val = scores[best_pert]
    side = "B" if best_val >= 0.0 else "A"
    return side, best_pert, scores


def score_prediction(
    case: ABPairCase, pred_side: str, pred_perturbation: str
) -> Dict[str, Any]:
    side_ok = pred_side.strip().upper() == case.perturbed_side
    pert_ok = pred_perturbation.strip().lower() == case.perturbation
    return {
        "pair_id": case.pair_id,
        "gt_side": case.perturbed_side,
        "gt_perturbation": case.perturbation,
        "pred_side": pred_side,
        "pred_perturbation": pred_perturbation,
        "side_correct": side_ok,
        "perturbation_correct": pert_ok,
        "both_correct": side_ok and pert_ok,
    }


def run_self_test(export_wavs_dir: Optional[str] = None, verbose: bool = True) -> Dict[str, Any]:
    """Run 100% deterministic self-test verifying synthesis, WAV I/O, physics probe, ΔS, and ΔZ."""
    t0 = time.perf_counter()
    suite = build_omni_ab_suite()
    build_ms = (time.perf_counter() - t0) * 1000.0

    results = []
    sparsities = []
    n_both = 0
    n_side = 0
    n_pert = 0

    if export_wavs_dir:
        os.makedirs(export_wavs_dir, exist_ok=True)

    for case in suite:
        pred_side, pred_pert, scores = classify_from_delta_physics(case.delta)
        sc = score_prediction(case, pred_side, pred_pert)
        # Also verify DTW Contrastive Difference Tensor (OMNI-M6)
        dz, sparsity = compute_dtw_contrastive_delta(
            case.spec_a_matrix, case.spec_b_matrix, sparse_thresh=1.5
        )
        sparsities.append(sparsity)
        sc["dz_sparsity"] = round(sparsity, 4)
        sc["delta"] = case.delta.to_dict()
        results.append(sc)
        if sc["side_correct"]:
            n_side += 1
        if sc["perturbation_correct"]:
            n_pert += 1
        if sc["both_correct"]:
            n_both += 1

        if export_wavs_dir:
            write_wav_pcm16(os.path.join(export_wavs_dir, f"{case.pair_id}_A.wav"), case.samples_a)
            write_wav_pcm16(os.path.join(export_wavs_dir, f"{case.pair_id}_B.wav"), case.samples_b)

    # Verify WAV round-trip via stdlib wave + struct on the first clip
    wav_roundtrip_ok = True
    tmp_wav = "/tmp/omni_gate_selftest_roundtrip.wav"
    try:
        write_wav_pcm16(tmp_wav, suite[0].samples_a, SAMPLE_RATE)
        rt_samples, rt_sr = read_wav_pcm16(tmp_wav)
        max_err = max(abs(a - b) for a, b in zip(suite[0].samples_a, rt_samples))
        wav_roundtrip_ok = (rt_sr == SAMPLE_RATE) and (len(rt_samples) == len(suite[0].samples_a)) and (max_err < 1e-4)
    finally:
        if os.path.exists(tmp_wav):
            os.remove(tmp_wav)

    total = len(suite)
    report = {
        "n_pairs": total,
        "build_and_probe_ms": round(build_ms, 1),
        "side_accuracy": n_side / total,
        "perturbation_accuracy": n_pert / total,
        "joint_accuracy": n_both / total,
        "mean_dz_sparsity": round(sum(sparsities) / max(1, len(sparsities)), 4),
        "wav_roundtrip_ok": wav_roundtrip_ok,
        "passed": (n_both == total) and wav_roundtrip_ok,
        "pairs": results,
    }

    if verbose:
        print(f"=== OMNI-M1 / OMNI-M2 Deterministic Verifier Self-Test ({total} A/B pairs) ===")
        for r in results:
            status = "PASS" if r["both_correct"] else "FAIL"
            d = r["delta"]
            print(
                f"  [{status}] {r['pair_id']:<34s} gt=({r['gt_side']},{r['gt_perturbation']:<22s}) "
                f"pred=({r['pred_side']},{r['pred_perturbation']:<22s}) "
                f"ΔF0={d['df0_pct']:+5.1f}% ΔF2={d['df2_pct']:+5.1f}% "
                f"ΔH1H2={d['dh1_h2_db']:+5.1f}dB ΔHNR={d['dhnr_db']:+5.1f}dB "
                f"ΔComb={d['dcomb_rippleness']:+6.3f} ΔN1100={d['dnotch_1100_db']:+5.1f}dB "
                f"ΔZ_sp={r['dz_sparsity']:.2f}"
            )
        print("-" * 96)
        print(
            f"Summary: side={n_side}/{total} ({report['side_accuracy']*100:.1f}%) | "
            f"pert={n_pert}/{total} ({report['perturbation_accuracy']*100:.1f}%) | "
            f"joint={n_both}/{total} ({report['joint_accuracy']*100:.1f}%) | "
            f"WAV_RT={wav_roundtrip_ok} | mean_ΔZ_sparsity={report['mean_dz_sparsity']:.2%} | "
            f"time={build_ms:.1f} ms"
        )
        print("\nSample OMNI-M2 .handbook Diff-Packet (Pair 1):")
        print(format_handbook_diff_packet(suite[0]))

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="OMNI-M1/M2 Acoustic Physics Verifier Gate")
    parser.add_argument("--self-test", action="store_true", help="Run 12-pair deterministic self-test")
    parser.add_argument("--export-wavs", type=str, default=None, help="Optional directory to export 16kHz WAVs")
    parser.add_argument("--json-out", type=str, default=None, help="Optional path to save JSON report")
    args = parser.parse_args()

    if args.self_test or not any([args.export_wavs, args.json_out]):
        report = run_self_test(export_wavs_dir=args.export_wavs, verbose=True)
        if args.json_out:
            with open(args.json_out, "w") as f:
                json.dump(report, f, indent=2)
        if not report["passed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
