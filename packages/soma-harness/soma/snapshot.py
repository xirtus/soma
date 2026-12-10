# SPDX-License-Identifier: GPL-3.0-or-later
"""Zero-downtime portable `.soma-pack` snapshot export and verified import."""
from __future__ import annotations

import io
import json
import os
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

import soma_contract as sc

from .bundle import DIRS, Bundle, BundleError
from .util import now

PACK_SCHEMA = "soma.pack/0.1"
PACK_MANIFEST_NAME = "PACK_MANIFEST.json"

# All living organism state directories packed into a portable `.soma-pack`.
# `staging/` is intentionally excluded by default; external Spine weights are never
# duplicated (only their BLAKE3 hash references in epochs and PACK_MANIFEST.json).
LIVING_DIRS: tuple[str, ...] = (
    "epochs",
    "crafts",
    "handbooks",
    "identity",
    "skills",
    "experience",
    "world_model",
    "plasticity",
    "epigenetics",
    "rsi",
)


class SnapshotError(BundleError):
    """Raised when a `.soma-pack` archive fails integrity or manifest checks."""


def _validate_rel_path(raw_name: str, root: Path) -> tuple[str, Path]:
    """Validate an archive member path strictly against traversal or escape.

    Raises `PermissionError` on any absolute path, `..` component, backslash
    separator, null byte, or resolved escape outside `root`.
    """
    if not raw_name or "\x00" in raw_name or "\\" in raw_name:
        raise PermissionError(f"unsafe archive path rejected: {raw_name!r}")
    if raw_name.startswith("/"):
        raise PermissionError(f"absolute archive path rejected: {raw_name!r}")

    raw_parts = raw_name.split("/")
    if any(part == ".." for part in raw_parts):
        raise PermissionError(f"path traversal rejected: {raw_name!r}")

    posix = PurePosixPath(raw_name)
    if posix.is_absolute() or any(part == ".." for part in posix.parts):
        raise PermissionError(f"path traversal rejected: {raw_name!r}")

    # Normalize optional leading "./" segments after rejecting traversal.
    clean_parts = [p for p in posix.parts if p not in ("", ".")]
    if not clean_parts:
        raise PermissionError(f"empty archive path rejected: {raw_name!r}")

    rel = "/".join(clean_parts)
    root_resolved = root.resolve()
    target = (root_resolved / rel).resolve()
    if not target.is_relative_to(root_resolved) or target == root_resolved:
        raise PermissionError(f"archive path escapes destination root: {raw_name!r}")

    return rel, target


def _collect_bundle_files(bundle_root: Path, *, include_staging: bool) -> list[tuple[str, Path]]:
    """Collect all regular living-state files to include in a `.soma-pack`."""
    files: list[tuple[str, Path]] = []

    manifest_path = bundle_root / "manifest.toml"
    if manifest_path.is_symlink():
        raise PermissionError("symlink not allowed for manifest.toml")
    if not manifest_path.is_file():
        raise BundleError(f"{bundle_root} is missing manifest.toml")
    files.append(("manifest.toml", manifest_path))

    dirs = LIVING_DIRS + (("staging",) if include_staging else ())
    for dirname in dirs:
        subdir = bundle_root / dirname
        if subdir.is_symlink():
            raise PermissionError(f"symlink not allowed in bundle: {dirname}")
        if not subdir.is_dir():
            continue
        for p in sorted(subdir.rglob("*")):
            rel = p.relative_to(bundle_root)
            if any(part.startswith(".") for part in rel.parts):
                continue
            if p.is_symlink():
                raise PermissionError(f"symlink not allowed in bundle: {rel.as_posix()}")
            if p.is_file():
                files.append((rel.as_posix(), p))

    files.sort(key=lambda item: item[0])
    return files


def _add_bytes_to_tar(tf: tarfile.TarFile, arcname: str, data: bytes) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.size = len(data)
    info.mode = 0o644
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    tf.addfile(info, io.BytesIO(data))


def export_soma_pack(
    bundle: Bundle,
    out_file: Path,
    *,
    include_staging: bool = False,
) -> dict[str, Any]:
    """Export a verified, portable `.soma-pack` (`tar.xz`) snapshot of a live bundle.

    Verifies the live bundle first (`bundle.verify()`), packs all living organism
    state (excluding `staging/` by default and never duplicating external Spine
    weights), embeds `PACK_MANIFEST.json` with per-file BLAKE3 hashes, and writes
    the archive atomically.
    """
    if not isinstance(bundle, Bundle):
        bundle = Bundle(bundle)
    out_file = Path(out_file)

    # Verify live bundle integrity before snapshotting.
    active_doc = bundle.verify()
    manifest = bundle.manifest()
    spine_hash: str = active_doc["spine"]["hash"]
    active_epoch: int = int(active_doc["epoch"])

    entries = _collect_bundle_files(bundle.root, include_staging=include_staging)

    file_records: list[tuple[str, bytes]] = []
    manifest_files: dict[str, dict[str, Any]] = {}
    uncompressed_bytes = 0

    for rel_path, src_path in entries:
        raw = src_path.read_bytes()
        file_size = len(raw)
        file_hash = sc.hash_bytes(raw)
        file_records.append((rel_path, raw))
        manifest_files[rel_path] = {
            "blake3": file_hash,
            "size": file_size,
        }
        uncompressed_bytes += file_size

    pack_manifest: dict[str, Any] = {
        "schema": PACK_SCHEMA,
        "created_at": now(),
        "bundle": manifest.get("bundle", ""),
        "spine_hash": spine_hash,
        "spine": active_doc["spine"],
        "active_epoch": active_epoch,
        "active_epoch_hash": manifest["active_epoch_hash"],
        "include_staging": bool(include_staging),
        "file_count": len(file_records),
        "uncompressed_bytes": uncompressed_bytes,
        "total_archive_bytes": uncompressed_bytes,
        "files": manifest_files,
    }
    manifest_bytes = (json.dumps(pack_manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")

    out_file.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=out_file.parent, prefix=f".{out_file.name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        with tarfile.open(tmp_path, mode="w:xz") as tf:
            _add_bytes_to_tar(tf, PACK_MANIFEST_NAME, manifest_bytes)
            for rel_path, raw in file_records:
                _add_bytes_to_tar(tf, rel_path, raw)
        os.replace(tmp_path, out_file)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    compressed_bytes = out_file.stat().st_size
    compression_ratio = round(uncompressed_bytes / compressed_bytes, 4) if compressed_bytes > 0 else 0.0
    pack_hash = sc.hash_file(out_file)

    return {
        "pack_path": str(out_file),
        "file_count": len(file_records),
        "uncompressed_bytes": uncompressed_bytes,
        "compressed_bytes": compressed_bytes,
        "compression_ratio": compression_ratio,
        "spine_hash": spine_hash,
        "active_epoch": active_epoch,
        "pack_hash": pack_hash,
    }


def import_soma_pack(pack_file: Path, dest_dir: Path) -> dict[str, Any]:
    """Safely import and verify a `.soma-pack` archive into `dest_dir`.

    Rejects any path-traversal or symlink/hardlink entries with `PermissionError`,
    verifies every extracted file's BLAKE3 hash against `PACK_MANIFEST.json`, and
    runs `Bundle(dest_dir).verify()` before committing. Cleans up completely on
    any tamper or failure.
    """
    pack_file = Path(pack_file)
    dest_dir = Path(dest_dir)

    if not pack_file.is_file():
        raise FileNotFoundError(f"soma pack not found: {pack_file}")

    dest_existed = dest_dir.exists()
    if dest_existed:
        if not dest_dir.is_dir() or any(dest_dir.iterdir()):
            raise BundleError(f"destination {dest_dir} already exists and is not empty")

    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=".soma-import-", dir=dest_dir.parent))
    stage_root = stage_dir.resolve()

    try:
        with tarfile.open(pack_file, mode="r:*") as tf:
            members = tf.getmembers()

            # Pass 1: Strict security audit of every archive member before writing anything.
            validated_files: list[tuple[str, Path, tarfile.TarInfo]] = []
            manifest_member: tarfile.TarInfo | None = None

            for m in members:
                if m.issym() or m.islnk():
                    raise PermissionError(f"symlink/hardlink rejected in pack: {m.name!r}")
                if m.isdev() or m.ischr() or m.isblk() or m.isfifo():
                    raise PermissionError(f"special file rejected in pack: {m.name!r}")
                if m.isdir():
                    if m.name in (".", "./"):
                        continue
                    _validate_rel_path(m.name.rstrip("/"), stage_root)
                    continue
                if not m.isfile():
                    raise PermissionError(f"unsupported archive entry rejected: {m.name!r}")

                rel, target = _validate_rel_path(m.name, stage_root)
                if rel == PACK_MANIFEST_NAME:
                    if manifest_member is not None:
                        raise SnapshotError(f"duplicate {PACK_MANIFEST_NAME} in pack")
                    manifest_member = m
                else:
                    validated_files.append((rel, target, m))

            if manifest_member is None:
                raise SnapshotError(f"pack archive is missing {PACK_MANIFEST_NAME}")

            manifest_fh = tf.extractfile(manifest_member)
            if manifest_fh is None:
                raise SnapshotError(f"could not read {PACK_MANIFEST_NAME}")
            try:
                pack_manifest = json.loads(manifest_fh.read().decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as e:
                raise SnapshotError(f"invalid {PACK_MANIFEST_NAME}: {e}") from e

            if (
                not isinstance(pack_manifest, dict)
                or not isinstance(pack_manifest.get("files"), dict)
                or not isinstance(pack_manifest.get("spine_hash"), str)
                or not isinstance(pack_manifest.get("active_epoch"), int)
            ):
                raise SnapshotError(f"malformed {PACK_MANIFEST_NAME}")

            manifest_files: dict[str, Any] = pack_manifest["files"]
            for declared_rel in manifest_files:
                _validate_rel_path(declared_rel, stage_root)

            # Pass 2: Extract regular files safely and verify per-file BLAKE3 hashes.
            extracted: set[str] = set()
            for rel, target, m in validated_files:
                if rel in extracted:
                    raise SnapshotError(f"duplicate archive entry: {rel}")
                if rel not in manifest_files:
                    raise SnapshotError(f"unexpected file not listed in {PACK_MANIFEST_NAME}: {rel}")

                fh = tf.extractfile(m)
                raw = fh.read() if fh is not None else b""
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(raw)

                expected = manifest_files[rel]
                expected_hash = expected["blake3"] if isinstance(expected, dict) else expected
                actual_hash = sc.hash_file(target)
                if actual_hash != expected_hash:
                    raise SnapshotError(
                        f"BLAKE3 hash mismatch for {rel}: expected {expected_hash}, got {actual_hash}"
                    )
                if isinstance(expected, dict) and "size" in expected:
                    actual_size = target.stat().st_size
                    if actual_size != int(expected["size"]):
                        raise SnapshotError(
                            f"size mismatch for {rel}: expected {expected['size']}, got {actual_size}"
                        )
                extracted.add(rel)

            missing = set(manifest_files.keys()) - extracted
            if missing:
                raise SnapshotError(f"missing files declared in {PACK_MANIFEST_NAME}: {sorted(missing)}")

        # Ensure standard bundle directories exist (e.g. empty staging/ when excluded).
        for dirname in DIRS:
            (stage_dir / dirname).mkdir(parents=True, exist_ok=True)

        # Full live bundle verification before committing.
        verified_doc = Bundle(stage_dir).verify()
        if verified_doc["spine"]["hash"] != pack_manifest["spine_hash"]:
            raise SnapshotError("verified bundle spine_hash does not match PACK_MANIFEST.json")
        if int(verified_doc["epoch"]) != int(pack_manifest["active_epoch"]):
            raise SnapshotError("verified bundle active_epoch does not match PACK_MANIFEST.json")

        # Atomic commit into dest_dir.
        if dest_existed:
            dest_dir.rmdir()
        os.replace(stage_dir, dest_dir)
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        if not dest_existed and dest_dir.exists():
            shutil.rmtree(dest_dir, ignore_errors=True)
        raise

    return {
        "bundle_dir": str(dest_dir),
        "verified": True,
        "spine_hash": verified_doc["spine"]["hash"],
        "active_epoch": int(verified_doc["epoch"]),
        "file_count": len(extracted),
    }
