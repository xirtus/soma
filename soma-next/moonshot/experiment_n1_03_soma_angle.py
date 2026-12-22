#!/usr/bin/env python3
"""N1-03 SomaAngle -- CPU-only weight-geometry analysis of the 44 1.5B skill deltas.

Reads the v4.12 reconstructed ternary cascade directly (stdlib tarfile/zipfile +
a restricted pickle unpickler + NumPy; no torch), reconstructs
    dW_s^(block) = A_s^(block) @ B_s^(block)
for all 44 skills x 18 blocks (6 layers x 3 projections), and computes:

  1. principal-angle / canonical-correlation overlaps of the column space
     col(dW) = col(A) and row space row(dW) = row(B) for every pair and block;
  2. the aggregate scalar overlap matrix
         O(s,t) = mean_block 0.5 * (mean_i cos^2 theta_i(col) + mean_j cos^2 theta_j(row))
     (= expected squared cosine of two random unit vectors drawn in the two
      per-block subspaces, averaged over blocks, column and row space);
  3. the full-delta Frobenius cosine
         C(s,t) = <dW_s, dW_t>_F / (||dW_s||_F ||dW_t||_F)
     (an independent, energy-weighted, sign-carrying similarity);
  4. random-subspace null baselines (analytic 4/d expectation plus a fixed-seed
     Monte-Carlo simulation with the same block/dimension composition);
  5. an outcome audit: does any local receipt contain pair-level merge
     retention labels?  If not, the pre-registered LOO-AUC test is NOT run.

Reproduce (plain system Python lacks NumPy):
    cd /Users/xmacbookm5/Projects/soma
    uv run --python 3.13 --with numpy python \
        soma-next/moonshot/experiment_n1_03_soma_angle.py

Outputs (all new files; nothing existing is modified):
    soma-next/moonshot/n1_03_soma_angle_results.json
    soma-next/moonshot/n1_03_soma_angle_pairs.csv
    docs/soma-journal/N1_03_SOMAANGLE_REPORT.md is written separately.

Definitions / caveats fixed in the code:
  * The subspace metrics depend only on col(A) and row(B); they are invariant
    to the gauge A -> A G, B -> G^-1 B (G invertible), unlike naive raw-factor
    covariance statistics such as B^T B.
  * The Frobenius cosine uses the fixed weight-space coordinate inner product;
    it is invariant to a common orthogonal basis change of the ambient space,
    not to arbitrary non-orthogonal coordinate changes.  The two metrics are
    therefore kept separate and are both reported.
  * The comparison is over the raw low-rank addends dW=A B; no DoRA magnitude
    normalisation, no per-skill alpha scaling, no activation/functional
    overlap (that would need forwards).  1.5B tier only; 4-bit/ternary
    quantisation noise is part of the measured object.
  * The aggregate-O "near orthogonal" absolute cutoff used for one of the
    reported counts is RMS canonical correlation < 0.20 (O < 0.04).  The card
    did not specify a numeric threshold, so null-calibrated cutoffs (1x,1.5x,
    2x,3x the random-subspace expectation) are reported alongside it; the
    strictest (O <= random expectation) is the honest "orthogonal like a
    random rank-4 subspace" test.  No cutoff was pre-registered before seeing
    these data; this is explicitly an exploratory analysis.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import pickle
import struct
import tarfile
import zipfile
import zlib
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
CASCADE_MAIN = REPO_ROOT / ".soma-colab-runtime/wave338-recovery/soma_v412_reconstructed_ternary_44skill.soma_cascade"
CASCADE_V47 = REPO_ROOT / "soma-next/moonshot/soma_v47_ternary_44skill.soma_cascade"
OUT_JSON = REPO_ROOT / "soma-next/moonshot/n1_03_soma_angle_results.json"
OUT_PAIRS_CSV = REPO_ROOT / "soma-next/moonshot/n1_03_soma_angle_pairs.csv"
LEDGER = REPO_ROOT / "soma-next/moonshot/experiment_ledger.jsonl"
SKILL_GRAPH = REPO_ROOT / "soma-next/moonshot/skill_graph_v0_results.json"

SEED = 20261220
N_NULL_DRAWS = 2000
RANK = 4
# Operational (not card-pre-registered) absolute cutoff, stated in the docstring.
RMS_NEAR_ORTHO_CUTOFF = 0.20
NEAR_ORTHO_O_CUTOFF = RMS_NEAR_ORTHO_CUTOFF ** 2

PROJ_ID = {0: "q_proj", 1: "v_proj", 2: "o_proj"}

# The merge-family receipts inspected by hand (all found locally).  None is a
# pair-level retention label.  They are recorded here so the audit is explicit.
MERGE_RECEIPT_FILES = [
    "wave131_stiefel_results.json",
    "wave137_stiefel10_results.json",
    "wave154_stiefel_c99_results.json",
    "wave297_super_cart_results.json",
    "wave298_super_8_results.json",
    "wave299_super_16_results.json",
    "wave300_super_32_results.json",
    "wave312_dual_cluster_results.json",
    "p5_1_cartridge_hive_fusion.json",
    "p8_3_3node_orthogonal_hive.json",
]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _RestrictedUnpickler(pickle.Unpickler):
    """The .tcart data.pkl only needs _codecs.encode(bytes, 'latin1')."""

    def find_class(self, module, name):
        if module == "_codecs" and name == "encode":
            return lambda s, enc="latin1": s.encode(enc)
        raise pickle.UnpicklingError(f"disallowed pickle global {module}.{name}")


def _unpack_ternary(shape, scale, packed):
    """wave127 pack_ternary_bytes: 4 x 2-bit ternary codes per byte, low bits first.

    Code map: 0 -> 0, 1 -> -1, 2 -> +1 (times per-factor scale).
    """
    q = np.frombuffer(packed, dtype=np.uint8)
    numel = int(np.prod(shape))
    if len(q) * 4 != numel:
        raise ValueError(f"ternary payload size {len(q)}*4 != numel {numel} for shape {shape}")
    digits = np.empty((len(q), 4), dtype=np.uint8)
    for j in range(4):
        digits[:, j] = (q >> (2 * j)) & 3
    if np.any(digits == 3):
        raise ValueError("reserved 2-bit ternary code 3 present")
    vals = np.where(digits == 2, 1.0, np.where(digits == 1, -1.0, 0.0))
    return vals.reshape(tuple(shape)).astype(np.float64) * float(scale)


def decode_tcart(raw: bytes):
    """Decode a .tcart (zip containing torch-saved dict of 18 blocks).

    Every block key is '<layer>:<proj>' and its value is two records
    [shape, scale, 2-bit-packed bytes]: A with shape (d_out, 4), B with shape
    (4, d_in).  dW = A @ B.  Verified shapes are checked by caller.
    """
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        payload = _RestrictedUnpickler(io.BytesIO(z.read("archive/data.pkl"))).load()
    out = {}
    for k, items in payload.items():
        layer_s, proj = k.split(":")
        if len(items) != 2:
            raise ValueError(f"expected 2 factor records for {k}, got {len(items)}")
        (sa, sca, pa), (sb, scb, pb) = items
        A = _unpack_ternary(sa, sca, pa)
        B = _unpack_ternary(sb, scb, pb)
        out[(int(layer_s), proj)] = (A, B)
    return out


def decode_soma_cart(raw: bytes):
    """Decode the SOMA4BC1 4-bit form (same format as p11_1.load_soma_cart)."""
    if raw[:8] != b"SOMA4BC1":
        raise ValueError("bad SOMA4BC1 magic")
    payload, want_crc = raw[:-4], struct.unpack("<I", raw[-4:])[0]
    got_crc = zlib.crc32(payload) & 0xFFFFFFFF
    if got_crc != want_crc:
        raise ValueError(f"SOMA4BC1 CRC32 mismatch {got_crc:#x} != {want_crc:#x}")
    n = struct.unpack_from("<I", payload, 8)[0]
    cur = 12
    out = {}
    for _ in range(n):
        lid, pid, _res, d_out, d_in, rank = struct.unpack_from("<HBBIII", payload, cur)
        cur += 16

        def unpack(length):
            nonlocal cur
            meta = np.frombuffer(payload, dtype="<f4", count=2 * rank, offset=cur).reshape(rank, 2)
            cur += 8 * rank
            bpr = (length + 1) // 2
            pk = np.frombuffer(payload, dtype=np.uint8, count=rank * bpr, offset=cur).reshape(rank, bpr)
            cur += rank * bpr
            nib = np.empty((rank, 2 * bpr), dtype=np.uint8)
            nib[:, 0::2] = pk & 15
            nib[:, 1::2] = pk >> 4
            return nib[:, :length].astype(np.float64) * meta[:, 1:2] + meta[:, 0:1]

        a = unpack(d_out)  # (rank, d_out)
        b = unpack(d_in)   # (rank, d_in)
        out[(lid, PROJ_ID[pid])] = (a.T.copy(), b.copy())
    if cur != len(payload):
        raise ValueError(f"SOMA4BC1 trailing bytes: parsed {cur}, payload {len(payload)}")
    return out


def read_cascade(path: Path):
    """Read manifest, verify every member digest, decode all 44 1p5b carts."""
    with tarfile.open(path, "r:gz") as tf:
        members = tf.getmembers()
        names = [m.name for m in members]
        manifest_raw = tf.extractfile("manifest.json").read()
        manifest = json.loads(manifest_raw.decode())
        arms = list(manifest["arms"])
        files = manifest["files"]
        all_verified = 0
        bad = []
        for fn in files:
            raw = tf.extractfile(fn).read()
            if sha256_bytes(raw) == files[fn]["sha256"]:
                all_verified += 1
            else:
                bad.append(fn)
        carts = {}
        fmts = {}
        for arm in arms:
            found = [c for c in (f"1p5b_{arm}.tcart", f"1p5b_{arm}.soma_cart") if c in names]
            if len(found) != 1:
                raise KeyError(f"expected one 1p5b member for {arm}, got {found}")
            fn = found[0]
            raw = tf.extractfile(fn).read()
            carts[arm] = decode_tcart(raw) if fn.endswith(".tcart") else decode_soma_cart(raw)
            fmts[arm] = "ternary_1p58b" if fn.endswith(".tcart") else "soma4bc1_q4"
        f16 = [a for a in arms if fmts[a] == "soma4bc1_q4"]
    # Digest duplicate groups among the 44 1p5b members.
    by_sha = defaultdict(list)
    for fn, meta in files.items():
        if fn.startswith("1p5b_"):
            by_sha[meta["sha256"]].append(fn)
    dups = [sorted(v) for v in by_sha.values() if len(v) > 1]
    return {
        "path": str(path.relative_to(REPO_ROOT)),
        "sha256": sha256_file(path),
        "manifest_version": manifest.get("version"),
        "manifest_sha256": sha256_bytes(manifest_raw),
        "n_members": len(members),
        "n_arms": len(arms),
        "arms": arms,
        "fp16_manifest_arms": sorted(manifest.get("fp16_arms", [])),
        "decoded_as_q4": sorted(f16),
        "manifest_files": len(files),
        "manifest_files_verified": all_verified,
        "manifest_sha_mismatches": bad,
        "duplicate_1p5b_payload_groups": dups,
        "carts": carts,
        "formats": fmts,
        "member_names": names,
    }


def _average_ranks(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="stable")
    s = x[order]
    ranks = np.empty(len(x), dtype=float)
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and s[j] == s[i]:
            j += 1
        ranks[order[i:j]] = (i + j - 1) / 2.0 + 1.0
        i = j
    return ranks


def spearman(x, y):
    rx = _average_ranks(x)
    ry = _average_ranks(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def pearson(x, y):
    return float(np.corrcoef(np.asarray(x, float), np.asarray(y, float))[0, 1])


def _stats(v):
    v = np.asarray(v, dtype=float).ravel()
    q = np.quantile(v, [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
    return {
        "n": int(v.size),
        "mean": float(v.mean()),
        "sd": float(v.std(ddof=1)) if v.size > 1 else 0.0,
        "min": float(q[0]),
        "p05": float(q[1]),
        "p25": float(q[2]),
        "median": float(q[3]),
        "p75": float(q[4]),
        "p95": float(q[5]),
        "max": float(q[6]),
    }


def _r(x, nd=10):
    """Round a float or nested list for stable JSON."""
    if isinstance(x, np.ndarray):
        return [[round(float(v), nd) for v in row] for row in x]
    return round(float(x), nd)


def compute_geometry(arms, carts, collect_canonical=True, do_rank_checks=True):
    """Compute per-block principal-angle overlap and full-delta Frobenius cosine."""
    n = len(arms)
    block_list = sorted(carts[arms[0]].keys())
    for a in arms:
        if sorted(carts[a].keys()) != block_list:
            raise ValueError(f"{a} has different block keys")
    iu = np.triu_indices(n, 1)
    col_sum = np.zeros((n, n))
    row_sum = np.zeros((n, n))
    full_inner = np.zeros((n, n))
    full_norm2 = np.zeros(n)
    max_cos = np.zeros((n, n))
    canonical_blocks = []
    block_stats = []
    rank_counter = defaultdict(int)
    qr_err = 0.0
    for bi, (layer, proj) in enumerate(block_list):
        A = np.stack([carts[s][(layer, proj)][0] for s in arms])
        B = np.stack([carts[s][(layer, proj)][1] for s in arms])
        d_out, rA = A.shape[1], A.shape[2]
        rB, d_in = B.shape[1], B.shape[2]
        if rA != RANK or rB != RANK:
            raise ValueError(f"unexpected rank for block {layer}:{proj}: {rA},{rB}")
        if do_rank_checks:
            for s in range(n):
                rk = min(np.linalg.matrix_rank(A[s]), np.linalg.matrix_rank(B[s]))
                rank_counter[int(rk)] += 1
        QA = np.linalg.qr(A)[0]                      # (n, d_out, 4)
        QB = np.linalg.qr(B.transpose(0, 2, 1))[0]   # (n, d_in, 4)
        eye = np.eye(RANK)
        qr_err = max(
            qr_err,
            float(np.max(np.abs(np.einsum("sdi,sdj->sij", QA, QA) - eye))),
            float(np.max(np.abs(np.einsum("sdi,sdj->sij", QB, QB) - eye))),
        )
        # Cross Gram matrices; singular values = canonical correlations cos(theta_i).
        MA = np.einsum("sdi,tdj->stij", QA, QA)
        MB = np.einsum("sdi,tdj->stij", QB, QB)
        svA = np.clip(np.linalg.svd(MA, compute_uv=False), 0.0, 1.0)
        svB = np.clip(np.linalg.svd(MB, compute_uv=False), 0.0, 1.0)
        rho_col = np.mean(svA ** 2, axis=-1)
        rho_row = np.mean(svB ** 2, axis=-1)
        rho_col = 0.5 * (rho_col + rho_col.T)
        rho_row = 0.5 * (rho_row + rho_row.T)
        col_sum += rho_col
        row_sum += rho_row
        if collect_canonical:
            canonical_blocks.append(np.concatenate([svA[iu].ravel(), svB[iu].ravel()]))
        max_cos = np.maximum(max_cos, np.maximum(svA.max(-1), svB.max(-1)))

        # Full-delta Frobenius inner products via 4x4 traces, without forming dW:
        # <A_s B_s, A_t B_t>_F = sum_ij (A_s^T A_t)_ij (B_s B_t^T)_ij.
        GA = np.einsum("sdi,tdj->stij", A, A)
        GB = np.einsum("sid,tjd->stij", B, B)
        inner = np.einsum("stij,stij->st", GA, GB)
        inner = 0.5 * (inner + inner.T)
        full_inner += inner
        full_norm2 += np.diag(inner)

        bn = np.diag(inner)
        denom = np.sqrt(bn[:, None] * bn[None, :])
        block_full = inner / denom
        block_stats.append({
            "layer": int(layer),
            "projection": proj,
            "d_out": int(d_out),
            "d_in": int(d_in),
            "mean_col_overlap_offdiag": float(rho_col[iu].mean()),
            "mean_row_overlap_offdiag": float(rho_row[iu].mean()),
            "mean_full_delta_cos_offdiag": float(block_full[iu].mean()),
            "max_canonical_cos_offdiag": float(max(svA[iu].max(), svB[iu].max())),
            "null_col_expectation": float(RANK / d_out),
            "null_row_expectation": float(RANK / d_in),
            "ratio_col_to_null": float(rho_col[iu].mean() / (RANK / d_out)),
            "ratio_row_to_null": float(rho_row[iu].mean() / (RANK / d_in)),
            "mean_delta_frobenius_norm": float(np.sqrt(bn).mean()),
        })
        print(
            f"  {layer:2d}:{proj:7s}  col={rho_col[iu].mean():.5f}"
            f"  row={rho_row[iu].mean():.5f}  maxcos={max(svA.max(), svB.max()):.3f}",
            flush=True,
        )

    nb = len(block_list)
    col = col_sum / nb
    row = row_sum / nb
    primary = 0.5 * (col + row)
    full = full_inner / np.sqrt(full_norm2[:, None] * full_norm2[None, :])
    for M in (col, row, primary, full):
        np.fill_diagonal(M, 1.0)
        M[:] = 0.5 * (M + M.T)
    out = {
        "arms": arms,
        "block_keys": [f"{l}:{p}" for l, p in block_list],
        "col": col,
        "row": row,
        "primary": primary,
        "full_cos": full,
        "max_cos": max_cos,
        "block_stats": block_stats,
        "full_norm2": full_norm2,
        "qr_orthonormality_max_abs_err": qr_err,
    }
    if do_rank_checks:
        out["rank_check_counts"] = {str(k): int(v) for k, v in sorted(rank_counter.items())}
        out["rank_checks_total"] = int(sum(rank_counter.values()))
    if collect_canonical:
        out["canonical_cosines"] = np.concatenate(canonical_blocks)
    return out


def _random_subspace_rho_samples(d, n, rng, chunk=128):
    """For n independent pairs of Haar-random 4-subspaces of R^d, mean_i cos^2."""
    out = np.empty(n, dtype=float)
    for start in range(0, n, chunk):
        m = min(chunk, n - start)
        Q1 = np.linalg.qr(rng.standard_normal((m, d, RANK)))[0]
        Q2 = np.linalg.qr(rng.standard_normal((m, d, RANK)))[0]
        M = np.einsum("mdi,mdj->mij", Q1, Q2)
        sv = np.linalg.svd(M, compute_uv=False)
        out[start:start + m] = (sv ** 2).mean(-1)
    return out


def random_subspace_null(block_stats, n_draws=N_NULL_DRAWS, seed=SEED):
    """Monte-Carlo null for the primary aggregate O under independent subspaces."""
    rng = np.random.default_rng(seed)
    acc = np.zeros(n_draws)
    n_sides = 0
    for bs in block_stats:
        for d in (bs["d_out"], bs["d_in"]):
            acc += _random_subspace_rho_samples(d, n_draws, rng)
            n_sides += 1
    null = acc / n_sides
    return null


def pair_dict(i, j, arms, g):
    return {
        "skill_a": arms[i],
        "skill_b": arms[j],
        "primary_overlap": float(g["primary"][i, j]),
        "rms_canonical_correlation": float(math.sqrt(g["primary"][i, j])),
        "col_overlap": float(g["col"][i, j]),
        "row_overlap": float(g["row"][i, j]),
        "full_delta_frobenius_cosine": float(g["full_cos"][i, j]),
        "max_canonical_cosine_any_block": float(g["max_cos"][i, j]),
    }


def geometry_summary(g, arms):
    n = len(arms)
    iu = np.triu_indices(n, 1)
    duplicate_set = {tuple(sorted(("json", "math")))}
    keep = np.array([tuple(sorted((arms[i], arms[j]))) not in duplicate_set
                     for i, j in zip(*iu)], dtype=bool)
    pv = g["primary"][iu]
    pv_no_dup = pv[keep]
    fv = g["full_cos"][iu]
    fv_no_dup = fv[keep]
    out = {"n_pairs": int(len(pv)),
           "n_pairs_excl_exact_duplicate_json_math": int(keep.sum()),
           "primary_overlap_all_pairs": _stats(pv),
           "primary_overlap_excl_duplicate": _stats(pv_no_dup),
           "full_delta_cos_all_pairs": _stats(fv),
           "full_delta_cos_excl_duplicate": _stats(fv_no_dup),
           "col_overlap_excl_duplicate": _stats(g["col"][iu][keep]),
           "row_overlap_excl_duplicate": _stats(g["row"][iu][keep]),
           "max_canonical_cosine_excl_duplicate": _stats(g["max_cos"][iu][keep])}
    out["primary_ratio_p95_over_median_excl_duplicate"] = (
        out["primary_overlap_excl_duplicate"]["p95"] / out["primary_overlap_excl_duplicate"]["median"])
    out["primary_ratio_max_over_min_excl_duplicate"] = (
        out["primary_overlap_excl_duplicate"]["max"] / out["primary_overlap_excl_duplicate"]["min"])
    return out, iu, keep


def main():
    t_start = datetime.now(timezone.utc)
    print("=== N1-03 SomaAngle: reading/validating v4.12 reconstructed cascade ===", flush=True)
    main_read = read_cascade(CASCADE_MAIN)
    arms = main_read["arms"]
    carts = main_read["carts"]
    print(f"  arms={len(arms)} blocks={len(carts[arms[0]])} "
          f"manifest_ok={main_read['manifest_files_verified']}/{main_read['manifest_files']} "
          f"dups={main_read['duplicate_1p5b_payload_groups']}", flush=True)
    print("=== geometry v4.12 reconstructed (main) ===", flush=True)
    g = compute_geometry(arms, carts)
    n = len(arms)
    iu = np.triu_indices(n, 1)
    summary, iu, keep = geometry_summary(g, arms)
    primary = g["primary"]
    full = g["full_cos"]

    # --- analytic random-subspace expectation uses only block dimensions. ---
    null_expected = float(np.mean([0.5 * (RANK / bs["d_out"] + RANK / bs["d_in"])
                                   for bs in g["block_stats"]]))
    print(f"  null expected primary {null_expected:.6f}; observed mean "
          f"{primary[iu].mean():.6f}", flush=True)

    # --- Monte Carlo random-subspace null. ---
    print("=== random-subspace Monte-Carlo null ===", flush=True)
    null = random_subspace_null(g["block_stats"], N_NULL_DRAWS, SEED)
    null_summary = _stats(null)
    null_summary["analytic_expected"] = null_expected
    null_summary["n_draws"] = N_NULL_DRAWS
    null_summary["seed"] = SEED
    null_summary["mc_mean_over_analytic"] = float(null.mean() / null_expected)

    obs_mean_no_dup = summary["primary_overlap_excl_duplicate"]["mean"]
    obs_min_no_dup = summary["primary_overlap_excl_duplicate"]["min"]
    obs_median_no_dup = summary["primary_overlap_excl_duplicate"]["median"]
    obs_max_no_dup = summary["primary_overlap_excl_duplicate"]["max"]
    null_summary["observed_mean_excl_duplicate"] = obs_mean_no_dup
    null_summary["ratio_observed_mean_to_null_mean"] = float(obs_mean_no_dup / null.mean())
    null_summary["ratio_observed_min_to_null_mean"] = float(obs_min_no_dup / null.mean())
    null_summary["p_random_pair_at_least_observed_mean"] = float(
        (1 + np.sum(null >= obs_mean_no_dup)) / (N_NULL_DRAWS + 1))
    null_summary["prob_random_pair_le_observed_min"] = float(
        (1 + np.sum(null <= obs_min_no_dup)) / (N_NULL_DRAWS + 1))
    null_summary["p_random_pair_at_least_observed_median"] = float(
        (1 + np.sum(null >= obs_median_no_dup)) / (N_NULL_DRAWS + 1))
    null_summary["observed_min_over_null_max"] = float(obs_min_no_dup / null.max())
    null_summary["observed_min_over_null_p95"] = float(obs_min_no_dup / np.quantile(null, 0.95))
    null_summary["observed_min_exceeds_all_null_draws"] = bool(obs_min_no_dup > null.max())
    null_summary["n_observed_pairs_at_or_below_null_max"] = int(
        np.sum(primary[iu][keep] <= null.max()))

    threshold_counts = {}
    for mult in (1.0, 1.5, 2.0, 3.0, 5.0):
        threshold_counts[f"primary_below_{mult:g}x_random_expected"] = int(
            (primary[iu][keep] < mult * null_expected).sum())
    threshold_counts["primary_below_0.04_absolute (RMS<0.20)"] = int(
        (primary[iu][keep] < NEAR_ORTHO_O_CUTOFF).sum())
    threshold_counts["primary_below_0.0225_absolute (RMS<0.15)"] = int(
        (primary[iu][keep] < 0.15 ** 2).sum())
    threshold_counts["primary_below_0.01_absolute (RMS<0.10)"] = int(
        (primary[iu][keep] < 0.01).sum())

    # --- canonical cosine internal distribution. ---
    cv = g["canonical_cosines"]
    canonical_summary = {
        "n_canonical_cosines_offdiag_all_blocks": int(cv.size),
        "mean": float(cv.mean()),
        "median": float(np.median(cv)),
        "p90": float(np.quantile(cv, 0.90)),
        "p95": float(np.quantile(cv, 0.95)),
        "p99": float(np.quantile(cv, 0.99)),
        "max": float(cv.max()),
        "min": float(cv.min()),
        "fraction_gt_0.3": float((cv > 0.3).mean()),
        "fraction_gt_0.5": float((cv > 0.5).mean()),
        "fraction_gt_0.8": float((cv > 0.8).mean()),
    }
    histogram_bins = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.90, 1.0000001]
    hist, edges = np.histogram(cv, bins=histogram_bins)
    canonical_summary["histogram"] = {
        "bin_edges": [float(x) for x in edges],
        "counts": [int(x) for x in hist],
    }

    # --- full-delta cosine summary counts. ---
    fv = full[iu][keep]
    full_summary = summary["full_delta_cos_excl_duplicate"].copy()
    full_summary.update({
        "n_negative": int((fv < 0).sum()),
        "n_below_0.01": int((fv < 0.01).sum()),
        "n_abs_below_0.02": int((np.abs(fv) < 0.02).sum()),
        "n_above_0.1": int((fv > 0.1).sum()),
        "n_above_0.2": int((fv > 0.2).sum()),
    })
    summary["full_delta_cos_excl_duplicate"] = full_summary

    # --- effective 43-distinct-payload summary (drop 'math', byte-identical to 'json'). ---
    unique_arm_idx = np.array([i for i, a in enumerate(arms) if a != "math"])
    iu43 = np.triu_indices(len(unique_arm_idx), 1)
    sub_primary = primary[np.ix_(unique_arm_idx, unique_arm_idx)]
    sub_full = full[np.ix_(unique_arm_idx, unique_arm_idx)]
    sub_col = g["col"][np.ix_(unique_arm_idx, unique_arm_idx)]
    sub_row = g["row"][np.ix_(unique_arm_idx, unique_arm_idx)]
    pu43 = sub_primary[iu43]
    fu43 = sub_full[iu43]
    unique43_summary = {
        "dropped_arm": "math",
        "kept_arm": "json",
        "n_unique_payload_arms": int(len(unique_arm_idx)),
        "n_pairs": int(pu43.size),
        "primary_overlap": _stats(pu43),
        "col_overlap": _stats(sub_col[iu43]),
        "row_overlap": _stats(sub_row[iu43]),
        "full_delta_cos": _stats(fu43),
        "full_delta_cos_n_negative": int((fu43 < 0).sum()),
        "full_delta_cos_n_above_0.1": int((fu43 > 0.1).sum()),
        "full_delta_cos_n_above_0.2": int((fu43 > 0.2).sum()),
    }
    threshold_counts43 = {}
    for mult in (1.0, 1.5, 2.0, 3.0, 5.0):
        threshold_counts43[f"primary_below_{mult:g}x_random_expected"] = int(
            (pu43 < mult * null_expected).sum())
    threshold_counts43["primary_below_0.04_absolute (RMS<0.20)"] = int(
        (pu43 < NEAR_ORTHO_O_CUTOFF).sum())
    threshold_counts43["primary_below_0.0225_absolute (RMS<0.15)"] = int(
        (pu43 < 0.15 ** 2).sum())
    threshold_counts43["primary_below_0.01_absolute (RMS<0.10)"] = int(
        (pu43 < 0.01).sum())

    # --- pair shortlists. ---
    rows = [pair_dict(i, j, arms, g) for i, j in zip(*iu)]
    by_primary = sorted(rows, key=lambda r: r["primary_overlap"])
    lowest = by_primary[:20]
    highest = list(reversed(by_primary[-20:]))
    highest_full = sorted(rows, key=lambda r: r["full_delta_frobenius_cosine"], reverse=True)[:10]
    lowest_full = sorted(rows, key=lambda r: r["full_delta_frobenius_cosine"])[:10]
    # Exclude the exact duplicate pair from the "distinct-payload" shortlists.
    def is_dup(r):
        return tuple(sorted((r["skill_a"], r["skill_b"]))) == ("json", "math")
    lowest_distinct = [r for r in by_primary if not is_dup(r)][:20]
    highest_distinct = [r for r in reversed(by_primary) if not is_dup(r)][:20]
    # Truly distinct payload set: drop every row involving the duplicate arm 'math'.
    lowest_43 = [r for r in by_primary if "math" not in (r["skill_a"], r["skill_b"])][:20]
    highest_43 = [r for r in reversed(by_primary) if "math" not in (r["skill_a"], r["skill_b"])][:20]

    # --- per-layer summary. ---
    by_layer = {}
    layers = sorted({bs["layer"] for bs in g["block_stats"]})
    for layer in layers:
        sel = [bs for bs in g["block_stats"] if bs["layer"] == layer]
        by_layer[str(layer)] = {
            "mean_col_overlap_offdiag": float(np.mean([b["mean_col_overlap_offdiag"] for b in sel])),
            "mean_row_overlap_offdiag": float(np.mean([b["mean_row_overlap_offdiag"] for b in sel])),
            "mean_full_delta_cos_offdiag": float(np.mean([b["mean_full_delta_cos_offdiag"] for b in sel])),
            "max_canonical_cos_offdiag": float(max(b["max_canonical_cos_offdiag"] for b in sel)),
        }

    # ================= v4.7 sensitivity comparison =================
    print("=== v4.7 cascade (sensitivity only) ===", flush=True)
    v47_read = read_cascade(CASCADE_V47)
    if v47_read["arms"] != arms:
        raise ValueError("v4.7 and v4.12 arm order differ; cannot compare positionally")
    g47 = compute_geometry(arms, v47_read["carts"], collect_canonical=False, do_rank_checks=False)
    p47 = g47["primary"][iu][keep]
    f47 = g47["full_cos"][iu][keep]
    p_main = primary[iu][keep]
    f_main = full[iu][keep]
    v47_summary = _stats(p47)
    # read_cascade did not keep the files dict; read both manifests directly
    # (cheap, no decode) to compare 1p5b payload digests.
    with tarfile.open(CASCADE_MAIN, "r:gz") as tf:
        man_main = json.loads(tf.extractfile("manifest.json").read())
    with tarfile.open(CASCADE_V47, "r:gz") as tf:
        man47 = json.loads(tf.extractfile("manifest.json").read())
    same_payload = sum(1 for fn, meta in man_main["files"].items()
                       if fn.startswith("1p5b_") and fn in man47["files"]
                       and meta["sha256"] == man47["files"][fn]["sha256"])
    diff_payload = [fn for fn in man_main["files"] if fn.startswith("1p5b_")
                    and man_main["files"][fn]["sha256"] != man47["files"][fn]["sha256"]]
    v47_info = {
        "cascade": v47_read["path"],
        "cascade_sha256": v47_read["sha256"],
        "manifest_version": v47_read["manifest_version"],
        "n_1p5b_payload_sha_equal_main": int(same_payload),
        "n_1p5b_payload_sha_different_main": int(len(diff_payload)),
        "different_1p5b_members": sorted(diff_payload),
        "primary_overlap_excl_duplicate": v47_summary,
        "spearman_primary_vs_main": spearman(p47, p_main),
        "pearson_primary_vs_main": pearson(p47, p_main),
        "spearman_full_delta_cos_vs_main": spearman(f47, f_main),
        "pearson_full_delta_cos_vs_main": pearson(f47, f_main),
        "main_is_used_for_all_headline_numbers": True,
        "why_main": ("v4.12 reconstructed is the bundle named by the current "
                     "wave338 recovery/benchmark; it was parsed with exactly the "
                     "same decoder. v4.7 is the older fallback and differs in "
                     "32/44 1p5b payload digests."),
    }
    # Rank-1 top/bottom agreement between versions (distinct-payload pairs).
    def _top_bottom(g, k=20):
        r = [pair_dict(i, j, arms, g) for i, j in zip(*iu)]
        r = [x for x in r if not is_dup(x)]
        lo = [tuple(sorted((x["skill_a"], x["skill_b"]))) for x in sorted(r, key=lambda x: x["primary_overlap"])[:k]]
        hi = [tuple(sorted((x["skill_a"], x["skill_b"]))) for x in sorted(r, key=lambda x: -x["primary_overlap"])[:k]]
        return set(lo), set(hi)
    lo47, hi47 = _top_bottom(g47)
    lom, him = _top_bottom(g)
    v47_info["top20_lowest_overlap_jaccard_vs_main"] = len(lo47 & lom) / len(lo47 | lom)
    v47_info["top20_highest_overlap_jaccard_vs_main"] = len(hi47 & him) / len(hi47 | him)

    # ================= outcome audit =================
    print("=== outcome audit ===", flush=True)
    with open(LEDGER, "r", encoding="utf-8") as f:
        ledger_rows = [json.loads(line) for line in f if line.strip()]
    keywords = ["merge", "stiefel", "super_cart", "superfusion", "hive_fusion",
                "hive fusion", "osrm", "orthogonal fusion", "alpha blend", "alpha_blend"]
    merge_like = []
    for i, r in enumerate(ledger_rows):
        s = json.dumps(r).lower()
        if any(k in s for k in keywords):
            merge_like.append({"row_index": i, "run_id": r.get("run_id") or r.get("id"),
                               "receipt": r.get("receipt"),
                               "verdict": r.get("verdict") or r.get("status")})
    receipts = []
    for fn in MERGE_RECEIPT_FILES:
        p = REPO_ROOT / "soma-next/moonshot" / fn
        if p.exists():
            try:
                j = json.loads(p.read_text())
            except Exception:
                j = {}
            ar = j.get("naive_avg", {}).get("by_arm") or j.get("per_arm") or {}
            if not ar:
                for k, v in j.items():
                    if k.endswith("_by_arm") and isinstance(v, dict) and v:
                        ar = v
                        break
            receipts.append({
                "path": f"soma-next/moonshot/{fn}",
                "n_components": len(ar) if ar else None,
                "top_level_keys": list(j.keys())[:25],
                "has_pair_level_retention_labels": False,
                "verdict": j.get("verdict"),
            })
        else:
            receipts.append({"path": f"soma-next/moonshot/{fn}", "missing": True})

    # Secondary exploratory use of the 8x8 zero-shot adjacency probe (NOT merge
    # retention; single-prior mount, target panel evaluated).
    adj = None
    if SKILL_GRAPH.exists():
        j = json.loads(SKILL_GRAPH.read_text())
        sk = j["skills"]
        base = {t: int(sum(bool(x) for x in j["baseline"][t]["greedy"])) for t in sk}
        eff = []
        for a in sk:
            for b in sk:
                if a == b:
                    continue
                got = int(sum(bool(x) for x in j["matrix"][a][b]["greedy"]))
                eff.append((a, b, got - base[b]))
        idx = {a: i for i, a in enumerate(arms)}
        prim_v = np.array([g47["primary"][idx[a], idx[b]] for a, b, _ in eff])
        full_v = np.array([g47["full_cos"][idx[a], idx[b]] for a, b, _ in eff])
        yv = np.array([y for _, _, y in eff], dtype=float)
        rng = np.random.default_rng(SEED + 1)
        perm_p = {}
        for label, x in (("primary_overlap", prim_v), ("full_delta_cos", full_v)):
            rho = spearman(x, yv)
            cnt = 0
            for _ in range(2000):
                if abs(spearman(x, rng.permutation(yv))) >= abs(rho) - 1e-12:
                    cnt += 1
            perm_p[label] = (cnt + 1) / 2001.0
        # Unordered-pair average effects (28 pseudo-independent values).
        unord = []
        for i, a in enumerate(sk):
            for b in sk[i + 1:]:
                val = 0.5 * (next(y for aa, bb, y in eff if aa == a and bb == b) +
                             next(y for aa, bb, y in eff if aa == b and bb == a))
                unord.append((a, b, val))
        pu = np.array([g47["primary"][idx[a], idx[b]] for a, b, _ in unord])
        fu = np.array([g47["full_cos"][idx[a], idx[b]] for a, b, _ in unord])
        yu = np.array([v for _, _, v in unord], dtype=float)
        adj = {
            "source": "soma-next/moonshot/skill_graph_v0_results.json",
            "caveat": ("NOT MERGE RETENTION. Zero-shot adjacency: mount one prior "
                       "cartridge and evaluate another skill's 10-task panel. "
                       "Exploratory only; 56 directed pairs are not independent. "
                       "Not used for the N1-03 pass/fail criterion."),
            "skills": sk,
            "n_directed_offdiag_pairs": len(eff),
            "n_positive": int((yv > 0).sum()),
            "n_negative": int((yv < 0).sum()),
            "n_zero": int((yv == 0).sum()),
            "net_tasks": float(yv.sum()),
            "spearman_primary_vs_effect": spearman(prim_v, yv),
            "pearson_primary_vs_effect": pearson(prim_v, yv),
            "perm_p_two_sided_primary": float(perm_p["primary_overlap"]),
            "spearman_full_delta_cos_vs_effect": spearman(full_v, yv),
            "pearson_full_delta_cos_vs_effect": pearson(full_v, yv),
            "perm_p_two_sided_full_delta_cos": float(perm_p["full_delta_cos"]),
            "unordered_28pairs_spearman_primary": spearman(pu, yu),
            "unordered_28pairs_spearman_full_delta_cos": spearman(fu, yu),
            "uses_v47_geometry": True,
        }
        # The probe JSON also carries a "delta_cosine" field that the prior
        # note correlated with adjacency (r=-0.29).  That field's diagonal is
        # not 1.0 and it does not equal the recomputed Frobenius cosine, so it
        # is documented here but NOT used as a geometry measurement.
        if "delta_cosine" in j:
            dc = np.asarray(j["delta_cosine"], dtype=float)
            if dc.shape == (len(sk), len(sk)):
                dcv = np.array([dc[sk.index(a), sk.index(b)] for a, b, _ in eff])
                adj["stored_delta_cosine_diagonal_min"] = float(np.diag(dc).min())
                adj["stored_delta_cosine_diagonal_max"] = float(np.diag(dc).max())
                adj["stored_delta_cosine_pearson_vs_effect"] = pearson(dcv, yv)
                adj["stored_delta_cosine_spearman_vs_effect"] = spearman(dcv, yv)
                adj["pearson_stored_delta_cosine_vs_recomputed_full_delta_cos"] = pearson(dcv, full_v)
                adj["stored_delta_cosine_note"] = (
                    "stored delta_cosine has non-unit diagonal and does not match the "
                    "recomputed Frobenius cosine; not used as a geometry measurement. "
                    "The prior note's r=-0.29 corresponds to this stored field.")
        print("  adjacency spearman primary/full:", adj["spearman_primary_vs_effect"],
              adj["spearman_full_delta_cos_vs_effect"], flush=True)

    outcomes = {
        "ledger_path": "soma-next/moonshot/experiment_ledger.jsonl",
        "ledger_n_rows": len(ledger_rows),
        "ledger_keyword_merge_like_rows": len(merge_like),
        "ledger_keyword_merge_like_run_ids": [m["run_id"] for m in merge_like],
        "merge_receipts_inspected": receipts,
        "pairwise_retention_labels_available": 0,
        "pairwise_label_reason": (
            "All merge-family receipts found locally are aggregate multi-skill "
            "merges (4-32 skills or two rank-8 Hive cartridges) with per-arm "
            "totals, not pair-level retention outcomes. The 8x8 skill-graph probe "
            "is zero-shot single-prior adjacency, not a merged-weight outcome. "
            "No file in soma-next/moonshot/*.json had a pair-level merge label "
            "schema (checked by key scan)."),
        "loo_auc_primary_overlap_predicting_retention": None,
        "pre_registered_loo_auc_gate_evaluated": False,
        "pre_registered_loo_auc_gate_reason": (
            "0 labelled pairs < 8 required; did not compute or fabricate a LOO AUC. "
            "The card's fallback (geometry + lowest-overlap shortlist) applies."),
        "secondary_exploratory_zero_shot_adjacency": adj,
    }

    # ================= assemble + write =================
    results = {
        "schema": "soma.n1_03.soma_angle/1",
        "generated_utc": t_start.isoformat(),
        "status": "geometry-only; pre-registered outcome gate NOT evaluable (0 labelled pairs)",
        "inputs": {
            "main_cascade": main_read["path"],
            "main_cascade_sha256": main_read["sha256"],
            "main_manifest_version": main_read["manifest_version"],
            "main_manifest_sha256": main_read["manifest_sha256"],
            "main_n_members": main_read["n_members"],
            "main_n_arms": main_read["n_arms"],
            "main_manifest_files_verified": main_read["manifest_files_verified"],
            "main_manifest_files": main_read["manifest_files"],
            "main_manifest_sha_mismatches": main_read["manifest_sha_mismatches"],
            "decoded_q4_soma_cart_arms": main_read["decoded_as_q4"],
            "decoded_ternary_tcart_arms_n": main_read["n_arms"] - len(main_read["decoded_as_q4"]),
            "duplicate_1p5b_payload_groups": main_read["duplicate_1p5b_payload_groups"],
            "block_keys": g["block_keys"],
            "n_blocks": len(g["block_keys"]),
            "v47_sensitivity": v47_info,
        },
        "method": {
            "rank": RANK,
            "dW_definition": "dW_s^(block) = A_s^(block) @ B_s^(block), A (d_out x 4), B (4 x d_in)",
            "col_space": "col(dW) = col(A); orthonormal basis Q_A from reduced QR of A",
            "row_space": "row(dW) = row(B); orthonormal basis Q_B from reduced QR of B^T",
            "canonical_correlations": "singular values of Q_A_s^T Q_A_t (and Q_B_s^T Q_B_t); cos(theta_i) in [0,1]",
            "block_col_overlap": "mean_i cos^2(theta_i) over the 4 canonical correlations",
            "block_row_overlap": "same on the row-space bases",
            "primary_overlap_O": ("mean over 18 blocks of 0.5*(block_col_overlap + block_row_overlap); "
                                  "equals expected squared cosine between random unit vectors from "
                                  "the two per-block subspaces, averaged over blocks and both spaces"),
            "primary_rms": "sqrt(primary_overlap_O) = RMS canonical correlation",
            "full_delta_cosine": "<dW_s,dW_t>_F / (||dW_s||_F ||dW_t||_F), summed over all 18 blocks",
            "gauge_invariance": ("subspace metrics depend only on col(A) and row(B) and are invariant to "
                                 "A->AG, B->G^-1 B; raw factor covariance (e.g. B^T B) is NOT used. "
                                 "Frobenius cosine uses the fixed weight-space inner product (orthogonal-"
                                 "coordinate invariant; not invariant to arbitrary linear coordinate changes)."),
            "no_dora_alpha_no_magnitude": "raw low-rank addends only; no DoRA magnitude normalisation, no per-skill alpha",
            "near_ortho_operational_cutoff": {
                "rms_canonical_cutoff": RMS_NEAR_ORTHO_CUTOFF,
                "primary_O_cutoff": NEAR_ORTHO_O_CUTOFF,
                "note": ("NOT pre-registered in the card; reported alongside null-calibrated cutoffs. "
                         "An absolute RMS<0.20 is a loose threshold (~4.3x the squared random-subspace "
                         "expectation for this block mix) and should not be read as evidence of "
                         "independence."),
            },
        },
        "geometry": {
            "summary": summary,
            "summary_43_unique_payload_arms": unique43_summary,
            "canonical_cosines": canonical_summary,
            "null_random_subspace": null_summary,
            "threshold_counts_excl_duplicate": threshold_counts,
            "threshold_counts_43_unique_payload_arms": threshold_counts43,
            "block_stats": g["block_stats"],
            "by_layer": by_layer,
            "primary_overlap_matrix": _r(primary),
            "col_overlap_matrix": _r(g["col"]),
            "row_overlap_matrix": _r(g["row"]),
            "full_delta_frobenius_cosine_matrix": _r(full),
            "max_canonical_cosine_matrix": _r(g["max_cos"]),
            "lowest_overlap_pairs_excl_duplicate": lowest_distinct,
            "highest_overlap_pairs_excl_duplicate": highest_distinct,
            "lowest_overlap_pairs_43_unique_payload_arms": lowest_43,
            "highest_overlap_pairs_43_unique_payload_arms": highest_43,
            "lowest_overlap_pairs_all_including_duplicate": lowest,
            "highest_overlap_pairs_all_including_duplicate": highest,
            "highest_full_delta_cos_pairs": highest_full,
            "lowest_full_delta_cos_pairs": lowest_full,
        },
        "internal_validity": {
            "rank_check_counts": g.get("rank_check_counts"),
            "rank_checks_total": g.get("rank_checks_total"),
            "qr_orthonormality_max_abs_err": g["qr_orthonormality_max_abs_err"],
            "primary_matrix_max_asymmetry": float(np.max(np.abs(primary - primary.T))),
            "full_cos_matrix_max_asymmetry": float(np.max(np.abs(full - full.T))),
            "full_cos_diagonal_max_dev_from_1": float(np.max(np.abs(np.diag(full) - 1.0))),
            "canonical_cosines_in_0_1": bool(cv.min() >= 0.0 and cv.max() <= 1.0),
            "all_manifest_sha256_verified": main_read["manifest_files_verified"] == main_read["manifest_files"],
            "exact_duplicate_delta_pair": ["json", "math"],
            "exact_duplicate_note": ("1p5b_json.tcart and 1p5b_math.tcart have the same SHA-256 in "
                                     "both v4.12 reconstructed and v4.7 manifests; full-delta cosine=1.0, "
                                     "all principal angles 0. Effective distinct arm payloads = 43/44."),
        },
        "outcomes": outcomes,
    }

    # Write JSON first, then deterministic CSV of all 946 pairs.
    OUT_JSON.write_text(json.dumps(results, indent=1) + "\n")
    with open(OUT_PAIRS_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in sorted(rows, key=lambda x: x["primary_overlap"]):
            w.writerow(r)

    # Console digest (the report is written from this JSON).
    print("\n=== N1-03 SUMMARY ===", flush=True)
    print(json.dumps({
        "primary_total": summary["primary_overlap_all_pairs"],
        "primary_excl_duplicate": summary["primary_overlap_excl_duplicate"],
        "full_excl_duplicate": summary["full_delta_cos_excl_duplicate"],
        "canonical": canonical_summary,
        "null": null_summary,
        "threshold_counts": threshold_counts,
        "v47": v47_info,
        "outcomes_pairwise_labels": outcomes["pairwise_retention_labels_available"],
        "outhcomes_adjacency": adj,
    }, indent=1), flush=True)
    print("LOWEST 12 (excl duplicate):", flush=True)
    for r in lowest_distinct[:12]:
        print(" ", r, flush=True)
    print("HIGHEST 12 (excl duplicate):", flush=True)
    for r in highest_distinct[:12]:
        print(" ", r, flush=True)
    print("WROTE", OUT_JSON, OUT_PAIRS_CSV, flush=True)


if __name__ == "__main__":
    main()
