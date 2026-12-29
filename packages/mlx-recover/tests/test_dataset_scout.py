"""Tests for Tokenizer Lab (tokenizer_lab.py) and Multimodal Dataset Scout (dataset_scout.py)."""

from __future__ import annotations

import hashlib
import json
import mmap
from pathlib import Path

import numpy as np
import pytest

from mlx_recover.dataset_scout import DOMAIN_PROFILES, DatasetCandidate, DatasetScout
from mlx_recover.tokenizer_lab import SOMA_CONTROL_TOKENS, SomaBpeTokenizer, pretokenize_soma

CORPUS_SAMPLES = [
    "fn main() {\n    let mut total: u64 = 1234 + 56;\n    println!(\"sum={}\", total);\n}\n",
    "def solve_quadratic(a, b, c):\n    discriminant = b * b - 4 * a * c\n\t\treturn discriminant\n",
    "Theorem 1: Compute 98765 * 43210 = 4267635850 step by step.\n",
    "In ancient Athens, scribes recorded civic decrees in clear Greek prose: γνῶθι σεαυτόν.\n",
    "<|think|>Verify step 1: 17 + 25 = 42.<|/think|><|verify|>ok<|handbook_lock|><|rollback|>",
]


def test_pretokenize_soma_math_indentation_and_lossless() -> None:
    math_text = "x = 1234 + 5.678 - 90"
    math_tokens = pretokenize_soma(math_text)
    assert "".join(math_tokens) == math_text
    assert [t for t in math_tokens if t.isdigit()] == ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"]

    code_text = "    def compute(x):\n\t\treturn x + 42\n"
    code_tokens = pretokenize_soma(code_text)
    assert "".join(code_tokens) == code_text
    assert "    " in code_tokens
    assert "\t\t" in code_tokens
    assert "4" in code_tokens and "2" in code_tokens

    rust_text = "fn step(a: i32) -> Result<(), Error> { Ok(()) }"
    rust_tokens = pretokenize_soma(rust_text)
    assert "".join(rust_tokens) == rust_text
    assert "->" in rust_tokens
    assert "3" in rust_tokens and "2" in rust_tokens
    assert " Error" in rust_tokens and ">" in rust_tokens


@pytest.mark.parametrize("backend", ["hf_tokenizers", "python_bpe"])
def test_soma_bpe_control_tokens_digits_and_roundtrip(backend: str, tmp_path: Path) -> None:
    tok = SomaBpeTokenizer.train_from_texts(CORPUS_SAMPLES * 4, vocab_size=360, backend=backend)
    assert tok.backend == backend
    assert tok.vocab_size >= 256 + len(SOMA_CONTROL_TOKENS)

    # Every control token round-trips intact even when combined with code and digits.
    joined_controls = " ".join(SOMA_CONTROL_TOKENS)
    wrapped = f"<|bos|><|think|>let x = 9081;<|/think|><|organ_call|>mesh<|organ_ret|><|verify|>{joined_controls}<|eos|>"
    ids = tok.encode(wrapped)
    assert tok.decode(ids) == wrapped
    for ctrl in SOMA_CONTROL_TOKENS:
        ctrl_id = tok.token_to_id(ctrl)
        assert ctrl_id is not None
        assert ctrl_id in tok.encode(ctrl)

    # Multi-digit numbers stay split per digit rather than merging across digit boundaries.
    digit_ids = tok.encode("1234")
    assert len(digit_ids) == 4
    assert len({tok.decode([tid]) for tid in digit_ids}) == 4

    # JSON save / load round-trip preserves exact encode / decode outputs.
    save_path = tmp_path / f"soma_tok_{backend}.json"
    tok.save(save_path)
    loaded = SomaBpeTokenizer.load(save_path)
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.encode(wrapped) == ids
    assert loaded.decode(ids) == wrapped


@pytest.mark.parametrize("backend", ["hf_tokenizers", "python_bpe"])
def test_soma_bpe_compression_and_binary_shards_mmap(backend: str, tmp_path: Path) -> None:
    tok = SomaBpeTokenizer.train_from_texts(CORPUS_SAMPLES * 6, vocab_size=400, backend=backend)

    ratios = tok.benchmark_compression(
        {
            "rust": CORPUS_SAMPLES[0],
            "python": CORPUS_SAMPLES[1],
            "math": CORPUS_SAMPLES[2],
            "prose": CORPUS_SAMPLES[3],
        }
    )
    assert set(ratios) == {"rust", "python", "math", "prose"}
    assert all(isinstance(v, float) and v > 0.0 for v in ratios.values())

    texts = [
        "<|bos|>fn main() { let x = 42; }<|eos|>",
        "<|bos|>def add(a, b): return a + b<|eos|>",
        "<|bos|><|think|>19 + 23 = 42<|/think|><|verify|><|eos|>",
    ]
    expected_stream = [tid for t in texts for tid in tok.encode(t)]
    shard_dir = tmp_path / f"shards_{backend}"
    manifest = tok.pack_binary_shards(texts, shard_dir, shard_tokens=12)

    manifest_file = shard_dir / "shards_manifest.json"
    assert manifest_file.exists()
    disk_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert disk_manifest == manifest
    assert manifest["dtype"] == "uint32"
    assert manifest["total_tokens"] == len(expected_stream)
    assert manifest["num_shards"] >= 2

    # Read back all shards via mmap and verify exact uint32 token stream + SHA-256 digests.
    recovered_tokens: list[int] = []
    for entry in manifest["shards"]:
        shard_path = Path(entry["path"])
        raw_bytes = shard_path.read_bytes()
        assert hashlib.sha256(raw_bytes).hexdigest() == entry["sha256"]
        assert len(raw_bytes) == entry["num_bytes"] == entry["num_tokens"] * 4
        with shard_path.open("rb") as fh:
            with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                arr = np.frombuffer(mm, dtype="<u4")
                assert len(arr) == entry["num_tokens"]
                recovered_tokens.extend(int(x) for x in arr)
                del arr

    assert recovered_tokens == expected_stream
    assert tok.decode(recovered_tokens) == "".join(texts)


def test_dataset_scout_huggingface_mocked_ranking() -> None:
    requested_urls: list[str] = []

    def fake_http_get(url: str) -> list[dict]:
        requested_urls.append(url)
        return [
            {
                "id": "example/closed-stale-text",
                "downloads": 500,
                "tags": ["license:cc-by-nc-4.0", "text"],
                "lastModified": "2020-01-10T00:00:00Z",
            },
            {
                "id": "example/open-recent-blender",
                "downloads": 120000,
                "tags": ["license:apache-2.0", "blender", "3d", "python"],
                "lastModified": "2026-06-01T00:00:00Z",
            },
            {
                "id": "example/unknown-mid",
                "downloads": 15000,
                "tags": ["3d"],
                "lastModified": "2024-02-01T00:00:00Z",
            },
        ]

    scout = DatasetScout()
    results = scout.search_huggingface(
        "blender 3d",
        limit=5,
        http_get=fake_http_get,
        preferred_modality="vision_code",
    )

    assert len(requested_urls) == 1
    assert requested_urls[0] == (
        "https://huggingface.co/api/datasets?search=blender+3d&sort=downloads&direction=-1&limit=5"
    )
    assert len(results) == 3
    assert all(isinstance(c, DatasetCandidate) for c in results)
    assert results[0].dataset_id == "example/open-recent-blender"
    assert results[0].license == "apache-2.0"
    assert results[0].modality == "vision_code"
    assert results[-1].dataset_id == "example/closed-stale-text"
    assert results[0].score > results[1].score > results[2].score


def test_dataset_scout_archive_org_metadata_mocked() -> None:
    requested_urls: list[str] = []

    def fake_http_get(url: str) -> str:
        requested_urls.append(url)
        return json.dumps(
            {
                "server": "ia800100.us.archive.org",
                "dir": "/12/items/ancient_chronicle_01",
                "metadata": {
                    "title": "Ancient Chronicle OCR & 3D Scans",
                    "licenseurl": "https://creativecommons.org/publicdomain/mark/1.0/",
                    "creator": "Classical Archive",
                    "date": "1912",
                },
                "files": [
                    {"name": "chronicle_djvu.txt"},
                    {"name": "temple_column.glb"},
                    {"name": "manifest.json"},
                    {"name": "pages.jsonl"},
                    {"name": "chronicle.pdf"},
                    {"name": "chronicle_meta.xml"},
                ],
            }
        )

    scout = DatasetScout()
    meta = scout.fetch_archive_org_metadata("ancient_chronicle_01", http_get=fake_http_get)

    assert requested_urls == ["https://archive.org/metadata/ancient_chronicle_01"]
    assert meta["title"] == "Ancient Chronicle OCR & 3D Scans"
    assert meta["raw_file_count"] == 6
    assert meta["files_by_type"]["djvu_txt"] == [
        "https://ia800100.us.archive.org/12/items/ancient_chronicle_01/chronicle_djvu.txt"
    ]
    assert meta["files_by_type"]["glb"] == [
        "https://ia800100.us.archive.org/12/items/ancient_chronicle_01/temple_column.glb"
    ]
    assert meta["files_by_type"]["json"] == [
        "https://ia800100.us.archive.org/12/items/ancient_chronicle_01/manifest.json"
    ]
    assert meta["files_by_type"]["jsonl"] == [
        "https://ia800100.us.archive.org/12/items/ancient_chronicle_01/pages.jsonl"
    ]
    assert len(meta["download_urls"]) == 4


def test_bigcode_datasets_are_not_ranked_as_permissive() -> None:
    from mlx_recover.dataset_scout import _license_score

    scout = DatasetScout()
    candidates = {c.dataset_id: c for c in scout.scout_domain("systems_rust_code")}
    assert candidates["bigcode/the-stack-v2-dedup"].license == "gated"
    assert candidates["bigcode/starcoderdata"].license == "mixed"
    assert candidates["bigcode/the-stack-v2-dedup"].score < 0.8
    assert candidates["bigcode/starcoderdata"].score < 0.8
    assert _license_score("permissive") < 1.0


def test_tokenizer_load_and_train_validation(tmp_path: Path) -> None:
    tok = SomaBpeTokenizer.train_from_texts(CORPUS_SAMPLES * 2, vocab_size=360, backend="python_bpe")
    path = tmp_path / "tok.json"
    tok.save(path)
    base = json.loads(path.read_text())

    with pytest.raises(ValueError):
        SomaBpeTokenizer.train_from_texts(CORPUS_SAMPLES, vocab_size=0, backend="python_bpe")
    with pytest.raises(ValueError):
        SomaBpeTokenizer.train_from_texts(CORPUS_SAMPLES, vocab_size=360, control_tokens=[""], backend="python_bpe")

    bad = dict(base)
    bad["format"] = "nope"
    p = tmp_path / "bad_format.json"
    p.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="Unsupported tokenizer format"):
        SomaBpeTokenizer.load(p)

    bad = json.loads(json.dumps(base))
    ids = list(bad["python_bpe"]["vocab"].items())
    bad["python_bpe"]["vocab"] = {ids[0][0]: 0, ids[1][0]: 0}
    p = tmp_path / "dup_ids.json"
    p.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        SomaBpeTokenizer.load(p)

    bad = json.loads(json.dumps(base))
    bad["control_tokens"] = [""]
    p = tmp_path / "bad_controls.json"
    p.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        SomaBpeTokenizer.load(p)


def test_scout_domain_profiles_and_live_merge() -> None:
    assert set(DOMAIN_PROFILES) >= {"ancient_historical", "blender_3d", "systems_rust_code", "math_reasoning"}
    scout = DatasetScout()

    blender = scout.scout_domain("blender_3d")
    blender_ids = {c.dataset_id for c in blender}
    assert {
        "SenseTime-FVG/BlenderFORGE",
        "Qwen/BlenderWorld",
        "DietCoke4671/BlenderBench",
        "InternRobotics/MeshCoderDataset",
        "allenai/objaverse",
        "nolabs/blender-dataset",
    }.issubset(blender_ids)
    assert all(blender[i].score >= blender[i + 1].score for i in range(len(blender) - 1))

    ancient = scout.scout_domain("ancient_historical")
    ancient_ids = {c.dataset_id for c in ancient}
    assert {"PleIAs/English-PD", "common-pile/pre_1929_books", "eulogikon/ancient-greek-texts"}.issubset(ancient_ids)
    assert any(c.source == "archive_org" for c in ancient)

    assert len(scout.scout_domain("systems_rust_code")) >= 3
    assert len(scout.scout_domain("math_reasoning")) >= 3

    def fake_live_get(_url: str) -> list[dict]:
        return [
            {
                "id": "community/BlenderScenes-2026",
                "downloads": 55000,
                "tags": ["license:mit", "blender", "3d", "python"],
                "lastModified": "2026-08-01T00:00:00Z",
            }
        ]

    merged = scout.scout_domain("blender_3d", live_query=True, http_get=fake_live_get)
    assert any(c.dataset_id == "community/BlenderScenes-2026" for c in merged)


def test_deduplicate_stream_and_ingest_to_shards(tmp_path: Path) -> None:
    base_ocr = (
        "In the twelfth year of the consulship, the fleet sailed past the northern promontory "
        "carrying olive oil, bronze ingots, and archival scrolls bound for the harbor library."
    )
    near_dup_ocr = (
        "In the twe1fth year of the consulship, the fleet sailed past the northern promontory "
        "carrying olive oil, bronze ingots, and archival scrolls bound for the harbor library."
    )
    whitespace_dup = "  " + base_ocr.replace(", ", ",\n  ") + "\n"
    distinct_1 = (
        "fn build_kd_tree(points: &[[f32; 3]]) -> Vec<Node> { "
        "let mut nodes = Vec::with_capacity(points.len()); nodes }"
    )
    distinct_2 = (
        "import bpy\nbpy.ops.mesh.primitive_cube_add(size=2.0, location=(0.0, 0.0, 1.0))"
    )

    records = [
        {"id": 1, "text": base_ocr},
        {"id": 2, "text": base_ocr},           # exact duplicate
        {"id": 3, "text": whitespace_dup},     # whitespace-normalized duplicate
        {"id": 4, "text": near_dup_ocr},       # near-duplicate OCR scan
        {"id": 5, "text": distinct_1},
        {"id": 6, "text": distinct_2},
    ]

    scout = DatasetScout()
    kept = list(scout.deduplicate_stream(records, text_key="text", shingle_size=5, jaccard_threshold=0.85))
    assert [r["id"] for r in kept] == [1, 5, 6]

    tok = SomaBpeTokenizer.train_from_texts(
        [r["text"] for r in kept] * 3,
        vocab_size=360,
        backend="python_bpe",
    )
    out_dir = tmp_path / "ingested_shards"
    manifest = scout.ingest_to_shards(
        records,
        tok,
        out_dir,
        text_key="text",
        shard_tokens=32,
        shingle_size=5,
        jaccard_threshold=0.85,
    )

    assert manifest["dedup_stats"] == {
        "input_records": 6,
        "unique_records": 3,
        "duplicates_dropped": 3,
    }
    expected_ids = [tid for r in kept for tid in tok.encode(r["text"])]
    assert manifest["total_tokens"] == len(expected_ids)

    readback: list[int] = []
    for entry in manifest["shards"]:
        raw = Path(entry["path"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == entry["sha256"]
        readback.extend(int(x) for x in np.frombuffer(raw, dtype="<u4"))
    assert readback == expected_ids
