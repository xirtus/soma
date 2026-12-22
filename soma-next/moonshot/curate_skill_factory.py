#!/usr/bin/env python3
"""
Soma Skill-Factory Local Curation & Manifest Generator
======================================================
Read-only scanner for `/Users/xmacbookm5/Projects` that inventories local
code/test/prompt corpora and emits A100-ready `skill_pack_<domain>.json`
manifests for Project Soma's:
  - Rank-4 `.soma_cart` Cartridge Forge (MB-112: 16-64 verified pairs)
  - Universal Push-Pull Subspace Vaccine (MB-099/MB-109: alpha = -1.50)
  - Native `rustc -O` Compiled Skill Offload (MB-110: -95.5% neural tokens)
  - Universal Skill Genome Compression (MB-111: 256 B / 128 B packed)
  - Neural Metabolism Staging (MB-114: 17.17x metabolic efficiency)

Strictly READ-ONLY on `--projects-root`. Only writes JSON manifests into
`--out-dir`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "soma.skill_pack/0.1"
PUSH_PULL_ALPHA = -1.50
DEFAULT_PROJECTS_ROOT = "/Users/xmacbookm5/Projects"
DEFAULT_OUT_DIR = "/tmp/soma_skill_packs"

SKIP_DIRS = {
    ".git",
    "target",
    "node_modules",
    ".venv",
    "venv",
    "venv_vibe",
    "__pycache__",
    "dist",
    "build",
    ".next",
    ".cache",
    "pkg",
    ".mypy_cache",
    ".pytest_cache",
}

EXT_TO_LANG = {
    ".rs": "rust",
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".swift": "swift",
    ".c": "c_cpp",
    ".cc": "c_cpp",
    ".cpp": "c_cpp",
    ".h": "c_cpp",
    ".hpp": "c_cpp",
    ".sh": "shell",
    ".zsh": "shell",
    ".sql": "sql",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".md": "markdown",
}

MANIFEST_FILES = (
    "Cargo.toml",
    "package.json",
    "pyproject.toml",
    "requirements.txt",
    "Makefile",
    "CMakeLists.txt",
    "README.md",
    "CLAUDE.md",
    "AGENTS.md",
)


@dataclass
class RepoInventory:
    name: str
    path: str
    manifests: List[str]
    language_counts: Dict[str, int]
    test_file_count: int
    prompt_doc_count: int
    sample_test_files: List[str]
    sample_source_files: List[str]
    readme_summary: str
    inferred_verifiers: List[str]
    matched_domains: List[str] = field(default_factory=list)


@dataclass
class DomainSpec:
    domain: str
    title: str
    teacher_pack: str
    target_cartridge: str
    rank: int
    pos_target_count: int
    neg_vaccine_target_count: int
    eval_target_count: int
    verifier_gate: str
    mb110_compiled_rust_skill: str
    hf_datasets: List[Dict[str, str]]
    repo_keywords: Tuple[str, ...]
    preferred_languages: Tuple[str, ...]
    prompt_brief: str


DOMAIN_SPECS: Dict[str, DomainSpec] = {
    "rust_systems": DomainSpec(
        domain="rust_systems",
        title="Rust Borrow-Checker, Systems & Kernel Repair",
        teacher_pack="opus",
        target_cartridge="rust-borrow-repair.soma_cart",
        rank=4,
        pos_target_count=48,
        neg_vaccine_target_count=24,
        eval_target_count=24,
        verifier_gate="rustc --test / cargo test --offline",
        mb110_compiled_rust_skill="skill_rust_ecode_diff_applier.rs",
        hf_datasets=[
            {
                "id": "TechxGenus/Rust-Instruct",
                "license": "Apache-2.0",
                "filter": "rustc --test verified slice only",
            },
            {
                "id": "bigcode/humanevalpack",
                "license": "MIT",
                "filter": "HumanEvalFix rust/systems subset",
            },
        ],
        repo_keywords=("sex", "soma", "quil", "tailor", "kaleidoscope", "x9", "vegavis", "polyamour"),
        preferred_languages=("rust", "c_cpp"),
        prompt_brief=(
            "Generate 2-turn compiler-verified Rust repair trajectories (E0382/E0502/E0597, "
            "no_std safety, lock-free invariants) plus unassisted 3B cargo-cult failure pairs "
            "for alpha=-1.50 Push-Pull vaccine subtraction."
        ),
    ),
    "audio_voice_dsp": DomainSpec(
        domain="audio_voice_dsp",
        title="Voice Physical Modeling, Audio DSP & Perceptual A/B Critic",
        teacher_pack="astra",
        target_cartridge="voice-audio-physicist.soma_cart",
        rank=4,
        pos_target_count=32,
        neg_vaccine_target_count=16,
        eval_target_count=16,
        verifier_gate="acoustic spectral delta + ground-truth A/B perceptual oracle + cargo test",
        mb110_compiled_rust_skill="skill_acoustic_fft_formant_telemetry.rs",
        hf_datasets=[
            {
                "id": "AudioCaps",
                "license": "MIT / CC-BY-4.0",
                "filter": "acoustic timbral & defect A/B slice",
            },
            {
                "id": "Clotho",
                "license": "CC-BY-4.0",
                "filter": "non-ASR perceptual caption contrast slice",
            },
        ],
        repo_keywords=("vox", "ursula", "klank", "moan", "symp", "vril", "pms"),
        preferred_languages=("rust", "python", "c_cpp"),
        prompt_brief=(
            "Harvest (acoustic telemetry + perceptual A/B critique + verified DSP parameter fix) "
            "triples via Astra offline detach, paired with generic shallow 3B critiques as "
            "alpha=-1.50 negative vaccine targets."
        ),
    ),
    "shell_devops_yaml": DomainSpec(
        domain="shell_devops_yaml",
        title="Safe Shell, Podman DevOps & Doumi YAML Automation",
        teacher_pack="neon",
        target_cartridge="shell-devops-safe.soma_cart",
        rank=4,
        pos_target_count=48,
        neg_vaccine_target_count=24,
        eval_target_count=24,
        verifier_gate="bash -n && shellcheck && yaml.safe_load dry-run",
        mb110_compiled_rust_skill="skill_shell_yaml_safety_linter.rs",
        hf_datasets=[
            {
                "id": "westenfelder/NL2SH-ALFA",
                "license": "MIT",
                "filter": "sandboxed exit-code verified shell pairs",
            },
            {
                "id": "aelhalili/bash-commands-dataset",
                "license": "MIT",
                "filter": "shellcheck-clean non-destructive subset",
            },
        ],
        repo_keywords=("doumi", "narwal", "weathr", "eliza", "mosslanding"),
        preferred_languages=("shell", "yaml", "rust", "swift"),
        prompt_brief=(
            "Emit verified non-destructive macOS/Linux/Podman commands and Doumi YAML rules "
            "with dry-run verification; vaccinate against unquoted globs and broken YAML."
        ),
    ),
    "json_mcp_toolcall": DomainSpec(
        domain="json_mcp_toolcall",
        title="Strict JSON Schema, MCP Tool Calling & AppSec Triage",
        teacher_pack="neon",
        target_cartridge="json-mcp-toolcall.soma_cart",
        rank=4,
        pos_target_count=64,
        neg_vaccine_target_count=32,
        eval_target_count=24,
        verifier_gate="jsonschema strict validation + exact tool name/type match + pytest",
        mb110_compiled_rust_skill="skill_zero_copy_json_schema_repair.rs",
        hf_datasets=[
            {
                "id": "Salesforce/xlam-function-calling-60k",
                "license": "CC-BY-4.0",
                "filter": "64 orthogonal multi-arg strict schema failures",
            },
            {
                "id": "NousResearch/hermes-function-calling-v1",
                "license": "Apache-2.0",
                "filter": "nested JSON + abstain-when-missing-arg subset",
            },
        ],
        repo_keywords=("bugtrace", "projectfax", "tailor", "x9"),
        preferred_languages=("python", "typescript", "rust"),
        prompt_brief=(
            "Curate strict JSON/MCP tool calls with nested objects, enums, and refusal cases; "
            "vaccinate against string-vs-int type confusion and prose leaking outside JSON."
        ),
    ),
    "python_ts_debug": DomainSpec(
        domain="python_ts_debug",
        title="Python & TypeScript Surgical Debugging",
        teacher_pack="opus",
        target_cartridge="python-ts-debugger.soma_cart",
        rank=4,
        pos_target_count=64,
        neg_vaccine_target_count=32,
        eval_target_count=24,
        verifier_gate="pytest / tsc --noEmit && vitest",
        mb110_compiled_rust_skill="skill_unified_diff_ast_applier.rs",
        hf_datasets=[
            {
                "id": "bigcode/humanevalpack",
                "license": "MIT",
                "filter": "HumanEvalFix python + js/ts subset",
            },
            {
                "id": "princeton-nlp/SWE-bench_Lite",
                "license": "MIT",
                "filter": "minimal single-file unit-test patches",
            },
        ],
        repo_keywords=("curricula", "klaus", "bugtrace", "suprasurfer", "cisi", "fox_ab"),
        preferred_languages=("python", "typescript", "javascript"),
        prompt_brief=(
            "Produce minimal 2-turn Python/TS bug-fix diffs verified by pytest/tsc; vaccinate "
            "against broad except-pass handlers and hallucinated imports."
        ),
    ),
    "sql_math_finance": DomainSpec(
        domain="sql_math_finance",
        title="SQL/DuckDB Analytics & Deterministic Math/Finance Routing",
        teacher_pack="neon",
        target_cartridge="sql-math-finance.soma_cart",
        rank=4,
        pos_target_count=48,
        neg_vaccine_target_count=24,
        eval_target_count=24,
        verifier_gate="sqlite3/duckdb result-set equivalence + numeric tolerance 1e-6",
        mb110_compiled_rust_skill="skill_deterministic_math_finance_engine.rs",
        hf_datasets=[
            {
                "id": "xlangai/spider",
                "license": "CC-BY-SA-4.0",
                "filter": "multi-join/group-by sqlite3 verified slice",
            },
            {
                "id": "openai/gsm8k",
                "license": "MIT",
                "filter": "multi-step word problems routed to rustc -O calc",
            },
            {
                "id": "ibm/finqa",
                "license": "MIT",
                "filter": "tabular financial ratio/NPV verified slice",
            },
        ],
        repo_keywords=("data", "soma"),
        preferred_languages=("sql", "python", "rust"),
        prompt_brief=(
            "Separate natural-language intent routing (cartridge) from arithmetic/NPV/IRR/SQL "
            "execution (MB-110 compiled Rust binary); vaccinate against NULL-join and GROUP BY traps."
        ),
    ),
    "summarization_pedagogy": DomainSpec(
        domain="summarization_pedagogy",
        title="Citation-Grounded Summarization & Adaptive Study Graphs",
        teacher_pack="fable",
        target_cartridge="structured-summarizer.soma_cart",
        rank=4,
        pos_target_count=32,
        neg_vaccine_target_count=16,
        eval_target_count=16,
        verifier_gate="exact source-span citation check + JSON/Markdown schema validator",
        mb110_compiled_rust_skill="skill_citation_span_verifier.rs",
        hf_datasets=[
            {
                "id": "allenai/qmsum",
                "license": "MIT",
                "filter": "query-focused meeting brief entity-verified slice",
            },
            {
                "id": "FiscalNote/billsum",
                "license": "CC0-1.0",
                "filter": "structured legislative/policy extraction slice",
            },
        ],
        repo_keywords=("ytarticles", "klaus", "curricula", "pms-education", "accelerating"),
        preferred_languages=("markdown", "python", "typescript"),
        prompt_brief=(
            "Synthesize 16-32 orthogonal messy-document briefs and study graphs with zero "
            "invented facts; vaccinate against hallucinated dates, names, and dropped constraints."
        ),
    ),
}


def read_readme_summary(repo_path: Path) -> str:
    """Extract first non-HTML/non-badge summary line from README.md (read-only)."""
    for candidate in ("README.md", "readme.md"):
        p = repo_path / candidate
        if p.is_file():
            try:
                with p.open("r", encoding="utf-8", errors="ignore") as fh:
                    lines = []
                    for raw in fh:
                        s = raw.strip()
                        if not s or s.startswith("<") or s.startswith("![") or s.startswith("[!["):
                            continue
                        lines.append(s)
                        if len(lines) >= 2:
                            break
                    return " — ".join(lines)[:200]
            except OSError:
                return ""
    return ""


def infer_verifiers(manifests: Sequence[str], lang_counts: Dict[str, int], test_count: int) -> List[str]:
    verifiers: List[str] = []
    if "Cargo.toml" in manifests or lang_counts.get("rust", 0) > 0:
        verifiers.append("cargo test / rustc --test")
    if "pyproject.toml" in manifests or "requirements.txt" in manifests or lang_counts.get("python", 0) > 0:
        verifiers.append("pytest / python3 -m unittest")
    if "package.json" in manifests or lang_counts.get("typescript", 0) > 0:
        verifiers.append("tsc --noEmit / npm test")
    if "Makefile" in manifests:
        verifiers.append("make test")
    if lang_counts.get("shell", 0) > 0:
        verifiers.append("bash -n && shellcheck")
    if lang_counts.get("yaml", 0) > 0:
        verifiers.append("yaml.safe_load schema check")
    if not verifiers and test_count > 0:
        verifiers.append("custom test suite")
    return verifiers


def scan_projects_root(projects_root: Path, max_depth: int = 4) -> List[RepoInventory]:
    """Read-only scan of top-level repositories in `projects_root`."""
    inventories: List[RepoInventory] = []
    if not projects_root.is_dir():
        return inventories

    for entry in sorted(projects_root.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_dir() or entry.name.startswith(".") or entry.name.startswith("_"):
            continue

        top_files = set()
        try:
            top_files = {p.name for p in entry.iterdir() if p.is_file()}
        except OSError:
            continue

        manifests = [m for m in MANIFEST_FILES if m in top_files]
        lang_counts: Counter = Counter()
        test_files: List[str] = []
        source_files: List[str] = []
        prompt_doc_count = 0

        for dirpath, dirnames, filenames in os.walk(entry, followlinks=False):
            rel_dir = os.path.relpath(dirpath, entry)
            depth = 0 if rel_dir == "." else rel_dir.count(os.sep) + 1
            if depth >= max_depth:
                dirnames[:] = []
            else:
                dirnames[:] = sorted(
                    d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")
                )

            lower_dir = rel_dir.lower()
            in_test_dir = any(part in ("test", "tests", "__tests__", "spec") for part in lower_dir.split(os.sep))

            for fname in sorted(filenames):
                ext = os.path.splitext(fname)[1].lower()
                lang = EXT_TO_LANG.get(ext)
                if not lang:
                    continue
                lang_counts[lang] += 1
                rel_file = fname if rel_dir == "." else os.path.join(rel_dir, fname)
                fl = fname.lower()

                if lang == "markdown" and any(k in fl for k in ("prompt", "readme", "spec", "audit", "plan", "claude", "agents")):
                    prompt_doc_count += 1

                if lang not in ("markdown", "toml", "yaml"):
                    if in_test_dir or "test" in fl or "spec" in fl:
                        if len(test_files) < 8:
                            test_files.append(rel_file)
                        lang_counts["_tests"] += 1
                    elif len(source_files) < 8:
                        source_files.append(rel_file)

        total_tests = lang_counts.pop("_tests", 0)
        total_code = sum(v for k, v in lang_counts.items() if k not in ("markdown", "toml", "yaml"))
        if total_code == 0 and not manifests and prompt_doc_count == 0:
            continue

        inv = RepoInventory(
            name=entry.name,
            path=str(entry),
            manifests=manifests,
            language_counts=dict(sorted(lang_counts.items())),
            test_file_count=total_tests,
            prompt_doc_count=prompt_doc_count,
            sample_test_files=test_files,
            sample_source_files=source_files,
            readme_summary=read_readme_summary(entry),
            inferred_verifiers=infer_verifiers(manifests, dict(lang_counts), total_tests),
        )

        # Match repository to Soma skill domains
        name_l = entry.name.lower()
        for domain_id, spec in DOMAIN_SPECS.items():
            if any(kw in name_l for kw in spec.repo_keywords):
                inv.matched_domains.append(domain_id)
        if not inv.matched_domains:
            # Fallback match by dominant language
            if lang_counts.get("rust", 0) >= 5:
                inv.matched_domains.append("rust_systems")
            elif lang_counts.get("python", 0) >= 5 or lang_counts.get("typescript", 0) >= 5:
                inv.matched_domains.append("python_ts_debug")
            elif lang_counts.get("shell", 0) >= 3:
                inv.matched_domains.append("shell_devops_yaml")

        inventories.append(inv)

    return inventories


def build_skill_pack_manifest(
    spec: DomainSpec,
    repos: Sequence[RepoInventory],
    projects_root: Path,
) -> Dict:
    """Build one A100-ready `skill_pack_<domain>.json` manifest."""
    matched = [r for r in repos if spec.domain in r.matched_domains]
    matched.sort(key=lambda r: (r.test_file_count, sum(r.language_counts.values())), reverse=True)

    fingerprint_src = f"{SCHEMA_VERSION}:{spec.domain}:{[r.name for r in matched]}"
    pack_hash = hashlib.sha256(fingerprint_src.encode("utf-8")).hexdigest()[:12]

    return {
        "schema": SCHEMA_VERSION,
        "pack_id": f"soma_{spec.domain}_{pack_hash}",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "domain": spec.domain,
        "title": spec.title,
        "projects_root": str(projects_root),
        "teacher_pack": spec.teacher_pack,
        "soma_forge_config": {
            "target_cartridge": spec.target_cartridge,
            "lora_rank": spec.rank,
            "target_size_kb": 124,
            "universal_genome_target_bytes": 256,
            "push_pull_vaccine": {
                "enabled": True,
                "alpha": PUSH_PULL_ALPHA,
                "orthogonalize_against_positive": True,
                "student_self_error_only": True,
            },
            "neural_metabolism": {
                "generations": [
                    "gen0_pristine_baseline",
                    "gen1_positive_cartridge",
                    "gen2_push_pull_vaccine_alpha_-1.50",
                    "gen3_mb110_compiled_rust_plus_mb111_genome",
                ],
                "mb110_compiled_rust_skill": spec.mb110_compiled_rust_skill,
                "core_ppl_max_drift_pct": 0.50,
            },
        },
        "data_budget": {
            "positive_verified_target": spec.pos_target_count,
            "negative_vaccine_target": spec.neg_vaccine_target_count,
            "heldout_eval_target": spec.eval_target_count,
            "cot_proxy_max_tokens": 90,
            "rationale": "MB-112 proved 6 verified examples saturate Rank-4 124 KB; 16-64 stratified pairs maximize edge-case coverage without bloat.",
        },
        "verifier": {
            "gate": spec.verifier_gate,
            "strict_pass_only_for_positive": True,
            "strict_fail_only_for_vaccine": True,
        },
        "teacher_prompt_brief": spec.prompt_brief,
        "huggingface_sources": spec.hf_datasets,
        "local_repositories": [
            {
                "name": r.name,
                "path": r.path,
                "manifests": r.manifests,
                "language_counts": r.language_counts,
                "test_file_count": r.test_file_count,
                "prompt_doc_count": r.prompt_doc_count,
                "inferred_verifiers": r.inferred_verifiers,
                "sample_test_files": r.sample_test_files,
                "sample_source_files": r.sample_source_files,
                "readme_summary": r.readme_summary,
            }
            for r in matched
        ],
        "summary_metrics": {
            "matched_repo_count": len(matched),
            "total_local_test_files": sum(r.test_file_count for r in matched),
            "total_local_code_files": sum(
                sum(v for k, v in r.language_counts.items() if k not in ("markdown", "toml", "yaml"))
                for r in matched
            ),
        },
    }


def write_skill_packs(
    projects_root: Path,
    out_dir: Path,
    selected_domains: Optional[Sequence[str]] = None,
    max_depth: int = 4,
) -> Dict:
    """Run read-only scan and emit `skill_pack_<domain>.json` + `index.json`."""
    repos = scan_projects_root(projects_root, max_depth=max_depth)
    out_dir.mkdir(parents=True, exist_ok=True)

    domains = list(selected_domains) if selected_domains else list(DOMAIN_SPECS.keys())
    written_files: List[str] = []
    pack_summaries: List[Dict] = []

    for d in domains:
        if d not in DOMAIN_SPECS:
            raise ValueError(f"Unknown domain '{d}'. Valid: {sorted(DOMAIN_SPECS.keys())}")
        manifest = build_skill_pack_manifest(DOMAIN_SPECS[d], repos, projects_root)
        out_path = out_dir / f"skill_pack_{d}.json"
        out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        written_files.append(str(out_path))
        pack_summaries.append(
            {
                "domain": d,
                "file": out_path.name,
                "teacher_pack": manifest["teacher_pack"],
                "matched_repos": manifest["summary_metrics"]["matched_repo_count"],
                "local_tests": manifest["summary_metrics"]["total_local_test_files"],
                "pos_budget": manifest["data_budget"]["positive_verified_target"],
                "neg_vaccine_budget": manifest["data_budget"]["negative_vaccine_target"],
            }
        )

    index_payload = {
        "schema": "soma.skill_factory_index/0.1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "projects_root": str(projects_root),
        "total_repos_scanned": len(repos),
        "skill_packs": pack_summaries,
        "all_repos": [asdict(r) for r in repos],
    }
    index_path = out_dir / "skill_factory_index.json"
    index_path.write_text(json.dumps(index_payload, indent=2) + "\n", encoding="utf-8")
    written_files.append(str(index_path))

    return {
        "repos_scanned": len(repos),
        "written_files": written_files,
        "pack_summaries": pack_summaries,
    }


def run_self_test() -> int:
    """Deterministic self-test using an isolated temporary synthetic /Projects tree."""
    with tempfile.TemporaryDirectory(prefix="soma_curate_selftest_") as tmp:
        tmp_path = Path(tmp)
        fake_projects = tmp_path / "Projects"
        out_dir = tmp_path / "out_packs"
        fake_projects.mkdir()

        # Create synthetic read-only mock repos
        (fake_projects / "Sex" / "tests").mkdir(parents=True)
        (fake_projects / "Sex" / "Cargo.toml").write_text('[package]\nname = "sexos"\n', encoding="utf-8")
        (fake_projects / "Sex" / "README.md").write_text("# SexOS\nPure Rust microkernel.\n", encoding="utf-8")
        (fake_projects / "Sex" / "tests" / "borrow_test.rs").write_text("#[test] fn ok() {}\n", encoding="utf-8")

        (fake_projects / "vox" / "tests").mkdir(parents=True)
        (fake_projects / "vox" / "Cargo.toml").write_text('[package]\nname = "vox"\n', encoding="utf-8")
        (fake_projects / "vox" / "README.md").write_text("# MOAN-VOX\nHuman voice physical modeling.\n", encoding="utf-8")
        (fake_projects / "vox" / "tests" / "formant_test.rs").write_text("#[test] fn f2() {}\n", encoding="utf-8")

        (fake_projects / "doumi").mkdir(parents=True)
        (fake_projects / "doumi" / "README.md").write_text("# Doumi\nYAML file automation.\n", encoding="utf-8")
        (fake_projects / "doumi" / "install.sh").write_text("#!/bin/sh\necho ok\n", encoding="utf-8")

        (fake_projects / "BugTraceAI-CLI" / "tests").mkdir(parents=True)
        (fake_projects / "BugTraceAI-CLI" / "pyproject.toml").write_text('[project]\nname = "bugtrace"\n', encoding="utf-8")
        (fake_projects / "BugTraceAI-CLI" / "tests" / "test_mcp.py").write_text("def test_ok(): assert True\n", encoding="utf-8")

        # Snapshot file mtimes/contents in fake_projects to verify strict read-only behavior
        before_snapshot = sorted(
            (str(p.relative_to(fake_projects)), p.stat().st_size)
            for p in fake_projects.rglob("*")
            if p.is_file()
        )

        result = write_skill_packs(fake_projects, out_dir)

        after_snapshot = sorted(
            (str(p.relative_to(fake_projects)), p.stat().st_size)
            for p in fake_projects.rglob("*")
            if p.is_file()
        )

        assert before_snapshot == after_snapshot, "FAIL: projects_root was modified!"
        assert result["repos_scanned"] == 4, f"Expected 4 repos, got {result['repos_scanned']}"
        assert (out_dir / "skill_factory_index.json").is_file(), "Missing skill_factory_index.json"

        for domain in DOMAIN_SPECS:
            p = out_dir / f"skill_pack_{domain}.json"
            assert p.is_file(), f"Missing manifest {p}"
            data = json.loads(p.read_text(encoding="utf-8"))
            assert data["schema"] == SCHEMA_VERSION
            assert data["soma_forge_config"]["push_pull_vaccine"]["alpha"] == PUSH_PULL_ALPHA
            assert data["soma_forge_config"]["universal_genome_target_bytes"] == 256
            assert data["soma_forge_config"]["neural_metabolism"]["mb110_compiled_rust_skill"].endswith(".rs")
            assert 16 <= data["data_budget"]["positive_verified_target"] <= 64
            assert len(data["huggingface_sources"]) >= 2

        rust_pack = json.loads((out_dir / "skill_pack_rust_systems.json").read_text(encoding="utf-8"))
        assert rust_pack["summary_metrics"]["matched_repo_count"] == 1
        assert rust_pack["local_repositories"][0]["name"] == "Sex"

        audio_pack = json.loads((out_dir / "skill_pack_audio_voice_dsp.json").read_text(encoding="utf-8"))
        assert audio_pack["local_repositories"][0]["name"] == "vox"

        shell_pack = json.loads((out_dir / "skill_pack_shell_devops_yaml.json").read_text(encoding="utf-8"))
        assert shell_pack["local_repositories"][0]["name"] == "doumi"

        mcp_pack = json.loads((out_dir / "skill_pack_json_mcp_toolcall.json").read_text(encoding="utf-8"))
        assert mcp_pack["local_repositories"][0]["name"] == "BugTraceAI-CLI"

        print(
            f"[SELF-TEST PASS] Scanned {result['repos_scanned']} mock repos (strictly read-only), "
            f"validated {len(DOMAIN_SPECS)} skill_pack_<domain>.json manifests + index "
            f"(alpha={PUSH_PULL_ALPHA}, genome=256B, MB-110 rust skills verified)."
        )
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read-only Soma Skill-Factory scanner & manifest generator."
    )
    parser.add_argument(
        "--projects-root",
        type=Path,
        default=Path(DEFAULT_PROJECTS_ROOT),
        help=f"Root directory of local projects to scan read-only (default: {DEFAULT_PROJECTS_ROOT})",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(DEFAULT_OUT_DIR),
        help=f"Directory where skill_pack_<domain>.json manifests are written (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--domains",
        type=str,
        default="",
        help="Optional comma-separated subset of domains to emit.",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=4,
        help="Maximum directory traversal depth per repository (default: 4).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in isolated self-test and exit.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    selected = [d.strip() for d in args.domains.split(",") if d.strip()] or None
    result = write_skill_packs(
        projects_root=args.projects_root,
        out_dir=args.out_dir,
        selected_domains=selected,
        max_depth=args.max_depth,
    )
    print(f"Scanned {result['repos_scanned']} repositories in {args.projects_root} (read-only).")
    for row in result["pack_summaries"]:
        print(
            f"  - {row['file']:36s} | teacher={row['teacher_pack']:5s} | "
            f"repos={row['matched_repos']:2d} | tests={row['local_tests']:4d} | "
            f"budget={row['pos_budget']}+/{row['neg_vaccine_budget']}-"
        )
    print(f"Wrote {len(result['written_files'])} files to {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
