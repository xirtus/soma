"""Automated Multimodal Dataset Scout: domain recipes, Hub/Archive.org discovery, deduplication, and shard ingest."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator
from urllib.parse import quote, quote_plus
from urllib.request import Request, urlopen

from .tokenizer_lab import SomaBpeTokenizer, _atomic_write_text

HttpGetFn = Callable[[str], Any]

DOMAIN_PROFILES: dict[str, dict[str, Any]] = {
    "ancient_historical": {
        "description": "Public-domain pre-1929 books, classical Greek/Latin corpora, and Archive.org OCR texts.",
        "modalities": ["text"],
        "queries": [
            "public domain historical OCR books",
            "ancient greek latin classical texts",
            "pre-1929 books",
        ],
        "preferred_licenses": ["cc0-1.0", "pd", "public-domain", "cc-by-4.0"],
        "curated_candidates": [
            {
                "source": "huggingface",
                "dataset_id": "PleIAs/English-PD",
                "license": "public-domain",
                "downloads": 85000,
                "modality": "text",
                "tags": ["public-domain", "historical", "ocr", "books", "english"],
                "url": "https://huggingface.co/datasets/PleIAs/English-PD",
                "updated_at": "2025-02-15T00:00:00Z",
            },
            {
                "source": "huggingface",
                "dataset_id": "common-pile/pre_1929_books",
                "license": "public-domain",
                "downloads": 42000,
                "modality": "text",
                "tags": ["public-domain", "pre-1929", "books", "common-pile"],
                "url": "https://huggingface.co/datasets/common-pile/pre_1929_books",
                "updated_at": "2025-06-10T00:00:00Z",
            },
            {
                "source": "huggingface",
                "dataset_id": "eulogikon/ancient-greek-texts",
                "license": "cc-by-4.0",
                "downloads": 12000,
                "modality": "text",
                "tags": ["ancient-greek", "classical", "historical", "multilingual"],
                "url": "https://huggingface.co/datasets/eulogikon/ancient-greek-texts",
                "updated_at": "2025-04-01T00:00:00Z",
            },
            {
                "source": "archive_org",
                "dataset_id": "americana",
                "license": "public-domain",
                "downloads": 250000,
                "modality": "text",
                "tags": ["archive_org", "public-domain", "ocr", "djvu_txt", "historical"],
                "url": "https://archive.org/details/americana",
                "updated_at": "2025-01-01T00:00:00Z",
            },
        ],
    },
    "blender_3d": {
        "description": "Blender Python scripting, 3D scene synthesis, mesh coding, and Objaverse multimodal assets.",
        "modalities": ["3d_multimodal", "vision_code", "code"],
        "queries": [
            "blender 3d python",
            "mesh code 3d multimodal",
            "objaverse 3d",
        ],
        "preferred_licenses": ["apache-2.0", "mit", "cc-by-4.0", "odc-by"],
        "curated_candidates": [
            {
                "source": "huggingface",
                "dataset_id": "allenai/objaverse",
                "license": "odc-by",
                "downloads": 310000,
                "modality": "3d_multimodal",
                "tags": ["3d", "objaverse", "glb", "mesh", "multimodal"],
                "url": "https://huggingface.co/datasets/allenai/objaverse",
                "updated_at": "2025-03-01T00:00:00Z",
            },
            {
                "source": "huggingface",
                "dataset_id": "SenseTime-FVG/BlenderFORGE",
                "license": "apache-2.0",
                "downloads": 28000,
                "modality": "vision_code",
                "tags": ["blender", "3d", "python", "bpy", "vision-code"],
                "url": "https://huggingface.co/datasets/SenseTime-FVG/BlenderFORGE",
                "updated_at": "2025-08-20T00:00:00Z",
            },
            {
                "source": "huggingface",
                "dataset_id": "Qwen/BlenderWorld",
                "license": "apache-2.0",
                "downloads": 24000,
                "modality": "3d_multimodal",
                "tags": ["blender", "3d", "scene", "multimodal"],
                "url": "https://huggingface.co/datasets/Qwen/BlenderWorld",
                "updated_at": "2025-09-15T00:00:00Z",
            },
            {
                "source": "huggingface",
                "dataset_id": "InternRobotics/MeshCoderDataset",
                "license": "apache-2.0",
                "downloads": 18000,
                "modality": "vision_code",
                "tags": ["mesh", "blender", "code", "3d", "python"],
                "url": "https://huggingface.co/datasets/InternRobotics/MeshCoderDataset",
                "updated_at": "2025-07-05T00:00:00Z",
            },
            {
                "source": "huggingface",
                "dataset_id": "DietCoke4671/BlenderBench",
                "license": "mit",
                "downloads": 9500,
                "modality": "vision_code",
                "tags": ["blender", "benchmark", "vision-code", "3d"],
                "url": "https://huggingface.co/datasets/DietCoke4671/BlenderBench",
                "updated_at": "2025-05-12T00:00:00Z",
            },
            {
                "source": "huggingface",
                "dataset_id": "nolabs/blender-dataset",
                "license": "mit",
                "downloads": 6200,
                "modality": "3d_multimodal",
                "tags": ["blender", "3d", "assets"],
                "url": "https://huggingface.co/datasets/nolabs/blender-dataset",
                "updated_at": "2024-11-18T00:00:00Z",
            },
        ],
    },
    "systems_rust_code": {
        "description": "Rust, C, systems programming, kernel, and compiler corpora.",
        "modalities": ["code"],
        "queries": [
            "rust systems code",
            "c compiler os kernel code",
        ],
        "preferred_licenses": ["apache-2.0", "mit", "bsd-3-clause"],
        "curated_candidates": [
            {
                "source": "huggingface",
                "dataset_id": "bigcode/the-stack-v2-dedup",
                "license": "permissive",
                "downloads": 420000,
                "modality": "code",
                "tags": ["code", "rust", "c", "systems", "dedup"],
                "url": "https://huggingface.co/datasets/bigcode/the-stack-v2-dedup",
                "updated_at": "2025-05-01T00:00:00Z",
            },
            {
                "source": "huggingface",
                "dataset_id": "bigcode/starcoderdata",
                "license": "permissive",
                "downloads": 290000,
                "modality": "code",
                "tags": ["code", "rust", "c", "python"],
                "url": "https://huggingface.co/datasets/bigcode/starcoderdata",
                "updated_at": "2024-10-01T00:00:00Z",
            },
            {
                "source": "huggingface",
                "dataset_id": "Tesslate/Rust-Code-Dataset",
                "license": "mit",
                "downloads": 19000,
                "modality": "code",
                "tags": ["rust", "cargo", "systems", "compiler"],
                "url": "https://huggingface.co/datasets/Tesslate/Rust-Code-Dataset",
                "updated_at": "2025-06-20T00:00:00Z",
            },
        ],
    },
    "math_reasoning": {
        "description": "Competition mathematics, symbolic derivations, and verifiable reasoning traces.",
        "modalities": ["text"],
        "queries": [
            "competition math reasoning cot",
            "math verifiable traces",
        ],
        "preferred_licenses": ["mit", "apache-2.0", "cc-by-4.0"],
        "curated_candidates": [
            {
                "source": "huggingface",
                "dataset_id": "open-r1/OpenR1-Math-220k",
                "license": "apache-2.0",
                "downloads": 185000,
                "modality": "text",
                "tags": ["math", "reasoning", "verifiable", "traces"],
                "url": "https://huggingface.co/datasets/open-r1/OpenR1-Math-220k",
                "updated_at": "2025-08-01T00:00:00Z",
            },
            {
                "source": "huggingface",
                "dataset_id": "AI-MO/NuminaMath-CoT",
                "license": "apache-2.0",
                "downloads": 210000,
                "modality": "text",
                "tags": ["math", "olympiad", "cot", "competition"],
                "url": "https://huggingface.co/datasets/AI-MO/NuminaMath-CoT",
                "updated_at": "2025-02-01T00:00:00Z",
            },
            {
                "source": "huggingface",
                "dataset_id": "openai/gsm8k",
                "license": "mit",
                "downloads": 950000,
                "modality": "text",
                "tags": ["math", "arithmetic", "reasoning"],
                "url": "https://huggingface.co/datasets/openai/gsm8k",
                "updated_at": "2024-09-01T00:00:00Z",
            },
        ],
    },
}


@dataclass
class DatasetCandidate:
    """Ranked dataset discovery result from HuggingFace or Archive.org."""

    source: str
    dataset_id: str
    license: str
    downloads: int
    modality: str
    score: float
    tags: list[str] = field(default_factory=list)
    url: str = ""


_OPEN_LICENSES = {
    "cc0",
    "cc0-1.0",
    "pd",
    "public-domain",
    "public_domain",
    "odc-pddl",
    "mit",
    "apache-2.0",
    "apache2",
    "bsd",
    "bsd-2-clause",
    "bsd-3-clause",
    "isc",
    "unlicense",
    "permissive",
}
_ATTRIBUTION_LICENSES = {
    "cc-by",
    "cc-by-3.0",
    "cc-by-4.0",
    "cc-by-sa",
    "cc-by-sa-3.0",
    "cc-by-sa-4.0",
    "odc-by",
    "mpl-2.0",
    "lgpl",
    "lgpl-3.0",
}
_RESTRICTED_LICENSES = {
    "cc-by-nc",
    "cc-by-nc-sa",
    "cc-by-nc-4.0",
    "cc-by-nc-nd",
    "non-commercial",
    "proprietary",
    "gated",
}

_MINHASH_PRIME = (1 << 61) - 1
_NUM_PERM = 64
_BANDS = 16
_ROWS_PER_BAND = 4


def _make_minhash_coeffs(num_perm: int = _NUM_PERM) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Deterministic pairwise-independent hash coefficients for MinHash."""
    a_coeffs: list[int] = []
    b_coeffs: list[int] = []
    state = 0x9E3779B97F4A7C15
    for _ in range(num_perm):
        state = (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        a = (state % (_MINHASH_PRIME - 1)) + 1
        state = (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        b = state % _MINHASH_PRIME
        a_coeffs.append(a)
        b_coeffs.append(b)
    return tuple(a_coeffs), tuple(b_coeffs)


_MINHASH_A, _MINHASH_B = _make_minhash_coeffs(_NUM_PERM)


def _default_http_get(url: str) -> Any:
    req = Request(url, headers={"User-Agent": "mlx-recover-dataset-scout/0.1"})
    with urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _fetch_json(url: str, http_get: HttpGetFn | None) -> Any:
    getter = http_get or _default_http_get
    raw = getter(url)
    if isinstance(raw, (dict, list)):
        return raw
    if isinstance(raw, (bytes, bytearray)):
        return json.loads(bytes(raw).decode("utf-8"))
    if isinstance(raw, str):
        return json.loads(raw)
    if hasattr(raw, "json") and callable(raw.json):
        return raw.json()
    if hasattr(raw, "read") and callable(raw.read):
        data = raw.read()
        if isinstance(data, (bytes, bytearray)):
            data = bytes(data).decode("utf-8")
        return json.loads(data)
    raise TypeError(f"Unsupported response type from http_get: {type(raw)!r}")


def _extract_license(item: dict[str, Any], tags: list[str]) -> str:
    lic = item.get("license")
    if not lic and isinstance(item.get("cardData"), dict):
        lic = item["cardData"].get("license")
    if isinstance(lic, list) and lic:
        lic = lic[0]
    if isinstance(lic, str) and lic.strip():
        return lic.strip().lower()
    for tag in tags:
        if tag.lower().startswith("license:"):
            return tag.split(":", 1)[1].strip().lower()
    return "unknown"


def _infer_modality(dataset_id: str, tags: list[str], description: str = "") -> str:
    haystack = " ".join([dataset_id, description, *tags]).lower()
    has_3d = any(k in haystack for k in ("3d", "objaverse", "mesh", "glb", "point-cloud", "3d_multimodal"))
    has_code = any(k in haystack for k in ("code", "python", "rust", "bpy", "compiler", "c++", "programming"))
    has_blender_or_vision = any(k in haystack for k in ("blender", "vision", "image", "render", "vision-code", "vision_code"))

    if has_blender_or_vision and (has_code or "vision_code" in haystack or "vision-code" in haystack or "bench" in haystack):
        return "vision_code"
    if has_3d:
        return "3d_multimodal"
    if has_code:
        return "code"
    return "text"


def _license_score(license_name: str) -> float:
    norm = license_name.strip().lower()
    if norm in _OPEN_LICENSES:
        return 1.0
    if norm in _ATTRIBUTION_LICENSES:
        return 0.8
    if norm in _RESTRICTED_LICENSES or "nc" in norm.split("-"):
        return 0.15
    if norm in {"gpl", "gpl-2.0", "gpl-3.0", "agpl-3.0"}:
        return 0.55
    if norm in {"", "unknown", "other"}:
        return 0.35
    return 0.5


def _recency_score(timestamp: str | None) -> float:
    if not timestamp:
        return 0.4
    try:
        cleaned = timestamp.strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        age_days = max(0.0, (datetime.now(timezone.utc) - dt).total_seconds() / 86400.0)
        return max(0.1, 1.0 - min(age_days, 1825.0) / 1825.0 * 0.9)
    except ValueError:
        return 0.4


def _score_candidate(
    *,
    license_name: str,
    downloads: int,
    modality: str,
    preferred_modalities: Iterable[str] = (),
    updated_at: str | None = None,
) -> float:
    lic_s = _license_score(license_name)
    dl_s = min(1.0, math.log10(max(0, int(downloads)) + 1) / 6.0)
    pref_set = set(preferred_modalities)
    if not pref_set:
        mod_s = 0.75
    elif modality in pref_set:
        mod_s = 1.0
    elif modality in {"code", "vision_code", "3d_multimodal"} and pref_set & {"code", "vision_code", "3d_multimodal"}:
        mod_s = 0.65
    else:
        mod_s = 0.25
    rec_s = _recency_score(updated_at)
    return round(0.35 * lic_s + 0.30 * dl_s + 0.20 * mod_s + 0.15 * rec_s, 6)


def _shingle_hashes(text: str, shingle_size: int) -> frozenset[int]:
    norm = re.sub(r"\s+", " ", text).strip().lower()
    if not norm:
        return frozenset()
    if len(norm) <= shingle_size:
        digest = hashlib.blake2b(norm.encode("utf-8"), digest_size=8).digest()
        return frozenset((int.from_bytes(digest, "little"),))
    hashes: set[int] = set()
    for i in range(len(norm) - shingle_size + 1):
        shingle = norm[i : i + shingle_size].encode("utf-8")
        digest = hashlib.blake2b(shingle, digest_size=8).digest()
        hashes.add(int.from_bytes(digest, "little"))
    return frozenset(hashes)


def _minhash_signature(shingles: frozenset[int]) -> tuple[int, ...]:
    if not shingles:
        return (0,) * _NUM_PERM
    sig: list[int] = []
    for a, b in zip(_MINHASH_A, _MINHASH_B):
        min_val = _MINHASH_PRIME
        for h in shingles:
            val = (a * h + b) % _MINHASH_PRIME
            if val < min_val:
                min_val = val
        sig.append(min_val)
    return tuple(sig)


class DatasetScout:
    """Discovery, ranking, streaming deduplication, and shard ingest for Soma corpora."""

    def __init__(self, profiles: dict[str, dict[str, Any]] | None = None) -> None:
        self.profiles = profiles if profiles is not None else DOMAIN_PROFILES

    def search_huggingface(
        self,
        query: str,
        *,
        limit: int = 10,
        http_get: HttpGetFn | None = None,
        preferred_modality: str | None = None,
        preferred_modalities: Iterable[str] = (),
    ) -> list[DatasetCandidate]:
        """Query HuggingFace Hub dataset search API and rank results."""
        url = (
            "https://huggingface.co/api/datasets"
            f"?search={quote_plus(query)}&sort=downloads&direction=-1&limit={int(limit)}"
        )
        payload = _fetch_json(url, http_get)
        if not isinstance(payload, list):
            raise ValueError(f"Expected list from HuggingFace datasets API, got {type(payload)!r}")

        pref_mods = list(preferred_modalities)
        if preferred_modality and preferred_modality not in pref_mods:
            pref_mods.append(preferred_modality)

        candidates: list[DatasetCandidate] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            dataset_id = str(item.get("id") or item.get("dataset_id") or "").strip()
            if not dataset_id:
                continue
            tags = [str(t) for t in (item.get("tags") or [])]
            lic = _extract_license(item, tags)
            downloads = int(item.get("downloads") or 0)
            explicit_mod = item.get("modality")
            modality = str(explicit_mod) if explicit_mod else _infer_modality(
                dataset_id, tags, str(item.get("description") or "")
            )
            updated_at = item.get("lastModified") or item.get("createdAt")
            score = _score_candidate(
                license_name=lic,
                downloads=downloads,
                modality=modality,
                preferred_modalities=pref_mods,
                updated_at=updated_at,
            )
            candidates.append(
                DatasetCandidate(
                    source="huggingface",
                    dataset_id=dataset_id,
                    license=lic,
                    downloads=downloads,
                    modality=modality,
                    score=score,
                    tags=tags,
                    url=f"https://huggingface.co/datasets/{dataset_id}",
                )
            )

        candidates.sort(key=lambda c: (c.score, c.downloads, c.dataset_id), reverse=True)
        return candidates

    def fetch_archive_org_metadata(
        self,
        identifier: str,
        *,
        http_get: HttpGetFn | None = None,
    ) -> dict[str, Any]:
        """Fetch Archive.org item metadata and extract direct download URLs."""
        encoded_id = quote(identifier, "")
        meta_url = f"https://archive.org/metadata/{encoded_id}"
        payload = _fetch_json(meta_url, http_get)
        if not isinstance(payload, dict):
            raise ValueError(f"Expected dict from Archive.org metadata API, got {type(payload)!r}")

        meta = payload.get("metadata") or {}
        server = payload.get("server")
        directory = payload.get("dir")
        files = payload.get("files") or []

        files_by_type: dict[str, list[str]] = {
            "djvu_txt": [],
            "glb": [],
            "json": [],
            "jsonl": [],
        }
        download_urls: list[str] = []

        for entry in files:
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name") or "").strip()
            if not name:
                continue
            lower = name.lower()
            if lower.endswith("_djvu.txt"):
                bucket = "djvu_txt"
            elif lower.endswith(".glb"):
                bucket = "glb"
            elif lower.endswith(".jsonl"):
                bucket = "jsonl"
            elif lower.endswith(".json"):
                bucket = "json"
            else:
                continue

            encoded_name = "/".join(quote(part, "") for part in name.lstrip("/").split("/"))
            if server and directory:
                clean_dir = "/" + str(directory).strip("/")
                direct_url = f"https://{server}{clean_dir}/{encoded_name}"
            else:
                direct_url = f"https://archive.org/download/{encoded_id}/{encoded_name}"

            files_by_type[bucket].append(direct_url)
            download_urls.append(direct_url)

        return {
            "identifier": identifier,
            "title": meta.get("title") or identifier,
            "license": meta.get("licenseurl") or meta.get("rights") or meta.get("license") or "unknown",
            "creator": meta.get("creator"),
            "date": meta.get("date"),
            "metadata_url": meta_url,
            "download_urls": download_urls,
            "files_by_type": files_by_type,
            "raw_file_count": len(files),
        }

    def scout_domain(
        self,
        domain: str,
        *,
        live_query: bool = False,
        http_get: HttpGetFn | None = None,
        limit_per_query: int = 10,
    ) -> list[DatasetCandidate]:
        """Return ranked curated candidates for a domain, optionally merged with live Hub queries."""
        if domain not in self.profiles:
            raise KeyError(f"Unknown domain {domain!r}; available: {sorted(self.profiles)}")

        profile = self.profiles[domain]
        pref_mods = list(profile.get("modalities") or [])
        by_key: dict[tuple[str, str], DatasetCandidate] = {}

        for entry in profile.get("curated_candidates", []):
            score = _score_candidate(
                license_name=entry["license"],
                downloads=int(entry.get("downloads", 0)),
                modality=entry["modality"],
                preferred_modalities=pref_mods,
                updated_at=entry.get("updated_at"),
            )
            cand = DatasetCandidate(
                source=entry["source"],
                dataset_id=entry["dataset_id"],
                license=entry["license"],
                downloads=int(entry.get("downloads", 0)),
                modality=entry["modality"],
                score=score,
                tags=list(entry.get("tags", [])),
                url=entry["url"],
            )
            by_key[(cand.source, cand.dataset_id)] = cand

        if live_query:
            for query in profile.get("queries", []):
                hits = self.search_huggingface(
                    query,
                    limit=limit_per_query,
                    http_get=http_get,
                    preferred_modalities=pref_mods,
                )
                for hit in hits:
                    key = (hit.source, hit.dataset_id)
                    prev = by_key.get(key)
                    if prev is None or hit.score > prev.score:
                        by_key[key] = hit

        ranked = list(by_key.values())
        ranked.sort(key=lambda c: (c.score, c.downloads, c.dataset_id), reverse=True)
        return ranked

    def deduplicate_stream(
        self,
        records: Iterable[dict[str, Any]],
        text_key: str = "text",
        shingle_size: int = 5,
        jaccard_threshold: float = 0.85,
        *,
        max_lsh_docs: int = 50_000,
    ) -> Iterator[dict[str, Any]]:
        """Stream-deduplicate records via exact SHA-256/BLAKE2b + MinHash LSH shingle Jaccard."""
        if shingle_size <= 0:
            raise ValueError(f"shingle_size must be >= 1, got {shingle_size}")
        if not 0.0 <= jaccard_threshold <= 1.0:
            raise ValueError(f"jaccard_threshold must be in [0.0, 1.0], got {jaccard_threshold}")

        seen_exact: set[bytes] = set()
        seen_norm: set[bytes] = set()
        shingle_store: dict[int, frozenset[int]] = {}
        sig_store: dict[int, tuple[int, ...]] = {}
        buckets: dict[tuple[int, tuple[int, ...]], set[int]] = {}
        fifo: deque[int] = deque()
        doc_counter = 0

        for record in records:
            raw_text = record.get(text_key, "")
            if not isinstance(raw_text, str):
                raw_text = str(raw_text)

            exact_digest = hashlib.sha256(raw_text.encode("utf-8")).digest()
            if exact_digest in seen_exact:
                continue

            norm_text = re.sub(r"\s+", " ", raw_text).strip().lower()
            norm_digest = hashlib.blake2b(norm_text.encode("utf-8"), digest_size=16).digest()
            if norm_digest in seen_norm:
                continue

            shingles = _shingle_hashes(norm_text, shingle_size)
            sig = _minhash_signature(shingles)

            candidate_ids: set[int] = set()
            band_keys: list[tuple[int, tuple[int, ...]]] = []
            for band_idx in range(_BANDS):
                start = band_idx * _ROWS_PER_BAND
                key = (band_idx, sig[start : start + _ROWS_PER_BAND])
                band_keys.append(key)
                hits = buckets.get(key)
                if hits:
                    candidate_ids.update(hits)

            is_near_dup = False
            if shingles and candidate_ids:
                for cid in candidate_ids:
                    other = shingle_store.get(cid)
                    if not other:
                        continue
                    union_len = len(shingles | other)
                    if union_len == 0:
                        continue
                    jaccard = len(shingles & other) / union_len
                    if jaccard >= jaccard_threshold:
                        is_near_dup = True
                        break

            if is_near_dup:
                continue

            seen_exact.add(exact_digest)
            seen_norm.add(norm_digest)

            doc_id = doc_counter
            doc_counter += 1
            if max_lsh_docs > 0:
                if len(fifo) >= max_lsh_docs:
                    evict_id = fifo.popleft()
                    evict_sig = sig_store.pop(evict_id, None)
                    shingle_store.pop(evict_id, None)
                    if evict_sig is not None:
                        for b_idx in range(_BANDS):
                            s_idx = b_idx * _ROWS_PER_BAND
                            b_key = (b_idx, evict_sig[s_idx : s_idx + _ROWS_PER_BAND])
                            b_set = buckets.get(b_key)
                            if b_set is not None:
                                b_set.discard(evict_id)
                                if not b_set:
                                    buckets.pop(b_key, None)
                fifo.append(doc_id)
                shingle_store[doc_id] = shingles
                sig_store[doc_id] = sig
                for b_key in band_keys:
                    buckets.setdefault(b_key, set()).add(doc_id)

            yield record

    def ingest_to_shards(
        self,
        records: Iterable[dict[str, Any]],
        tokenizer: SomaBpeTokenizer,
        out_dir: str | Path,
        *,
        text_key: str = "text",
        shard_tokens: int = 1_000_000,
        shingle_size: int = 5,
        jaccard_threshold: float = 0.85,
        append_eos: bool = False,
    ) -> dict[str, Any]:
        """Deduplicate a record stream, tokenize, and pack into contiguous uint32 ``.bin`` shards."""
        stats = {"input_records": 0, "unique_records": 0, "duplicates_dropped": 0}

        def counting_records() -> Iterator[dict[str, Any]]:
            for rec in records:
                stats["input_records"] += 1
                yield rec

        def unique_texts() -> Iterator[str]:
            for rec in self.deduplicate_stream(
                counting_records(),
                text_key=text_key,
                shingle_size=shingle_size,
                jaccard_threshold=jaccard_threshold,
            ):
                stats["unique_records"] += 1
                val = rec.get(text_key, "")
                yield val if isinstance(val, str) else str(val)

        manifest = tokenizer.pack_binary_shards(
            unique_texts(),
            out_dir=out_dir,
            shard_tokens=shard_tokens,
            append_eos=append_eos,
        )
        stats["duplicates_dropped"] = stats["input_records"] - stats["unique_records"]
        manifest["dedup_stats"] = stats

        manifest_path = Path(out_dir) / "shards_manifest.json"
        _atomic_write_text(manifest_path, json.dumps(manifest, indent=2) + "\n")
        return manifest
