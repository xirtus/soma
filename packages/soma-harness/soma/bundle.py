# SPDX-License-Identifier: GPL-3.0-or-later
"""A .soma bundle: an atomic manifest pointer over append-only, immutable epochs."""
from __future__ import annotations

import shutil
from pathlib import Path

import tomli_w

import soma_contract as sc

from .util import append_jsonl, atomic_write, file_lock, now, read_jsonl, write_new

DIRS = ("epochs", "crafts", "handbooks", "identity", "skills", "experience", "staging")


class BundleError(RuntimeError):
    pass


class Bundle:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        if not (self.root / "manifest.toml").is_file():
            raise BundleError(f"{self.root} is not a soma bundle (no manifest.toml)")

    # ------------------------------------------------------------ creation

    @classmethod
    def init(cls, root: str | Path, *, name: str, base: dict, reason: str = "genesis: base only") -> "Bundle":
        """Create a bundle with epoch 0 pointing at a bare base model."""
        root = Path(root)
        if (root / "manifest.toml").exists():
            raise BundleError(f"{root} already holds a bundle")
        for d in DIRS:
            (root / d).mkdir(parents=True, exist_ok=True)
        epoch = {"schema": "soma.epoch/0.1", "epoch": 0, "created_at": now(), "reason": reason, "spine": base}
        sc.validate(epoch, "epoch")
        write_new(root / "epochs" / "epoch_0000.toml", tomli_w.dumps(epoch))
        manifest = {
            "schema": "soma.manifest/0.1",
            "bundle": name,
            "active_epoch": 0,
            "active_epoch_hash": sc.content_hash(epoch),
            "updated_at": now(),
        }
        sc.validate(manifest, "manifest")
        atomic_write(root / "manifest.toml", tomli_w.dumps(manifest))
        b = cls(root)
        b._journal("init", to=0)
        return b

    # ------------------------------------------------------------ reading

    def epoch_path(self, n: int) -> Path:
        return self.root / "epochs" / f"epoch_{n:04d}.toml"

    def manifest(self) -> dict:
        return sc.load(self.root / "manifest.toml", "manifest")

    def epoch(self, n: int) -> dict:
        p = self.epoch_path(n)
        if not p.is_file():
            raise BundleError(f"epoch {n} does not exist")
        doc = sc.load(p, "epoch")
        if doc["epoch"] != n:
            raise BundleError(f"{p.name} claims to be epoch {doc['epoch']}")
        return doc

    def epochs(self) -> list[int]:
        return sorted(int(p.stem.split("_")[1]) for p in (self.root / "epochs").glob("epoch_*.toml"))

    def active(self) -> dict:
        """The live epoch, verified against the manifest hash. One read of manifest.toml, so it is consistent."""
        m = self.manifest()
        doc = self.epoch(m["active_epoch"])
        if sc.content_hash(doc) != m["active_epoch_hash"]:
            raise BundleError(f"epoch {m['active_epoch']} does not match the hash in manifest.toml")
        return doc

    def journal(self) -> list[dict]:
        return read_jsonl(self.root / "epochs" / "journal.jsonl")

    def craft_dir(self, ref: dict) -> Path:
        return self.root / ref.get("path", f"crafts/{ref['name']}.craft")

    def handbook_dir(self, ref: dict) -> Path:
        return self.root / ref.get("path", f"handbooks/{ref['name']}.handbook")

    def verify(self, n: int | None = None) -> dict:
        """Full integrity check of an epoch: parent chain link, every craft and handbook on disk."""
        doc = self.active() if n is None else self.epoch(n)
        if "parent" in doc and sc.content_hash(self.epoch(doc["parent"])) != doc["parent_hash"]:
            raise BundleError(f"epoch {doc['epoch']}: parent hash mismatch")
        for ref in doc.get("crafts", []):
            sc.verify_craft_dir(self.craft_dir(ref), expect_hash=ref["hash"], base_hash=doc["spine"]["hash"])
        for ref in doc.get("handbooks", []):
            if sc.tree_hash(self.handbook_dir(ref)) != ref["hash"]:
                raise BundleError(f"handbook {ref['name']} does not match its hash")
        return doc

    # ------------------------------------------------------------ staging

    def stage_craft(self, src: str | Path) -> tuple[dict, Path]:
        """Copy a craft into staging/ and verify it against the active base. Nothing live changes."""
        src = Path(src)
        base_hash = self.active()["spine"]["hash"]
        doc = sc.verify_craft_dir(src, base_hash=base_hash)
        dst = self.root / "staging" / f"{doc['name']}@{doc['version']}.craft"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        sc.verify_craft_dir(dst, expect_hash=sc.content_hash(doc), base_hash=base_hash)
        return doc, dst

    def discard_staged(self, staged: Path) -> None:
        staged = Path(staged)
        if staged.parent != self.root / "staging":
            raise BundleError("not a staging path")
        shutil.rmtree(staged, ignore_errors=True)

    def propose(self, *, add_crafts: list[dict] = (), remove_crafts: list[str] = (), add_handbooks: list[dict] = (),
                remove_handbooks: list[str] = (), reason: str = "") -> dict:
        """Build a candidate epoch document from the active one. Pure: writes nothing."""
        cur = self.active()
        cand = {
            "schema": "soma.epoch/0.1",
            "epoch": max(self.epochs()) + 1,
            "parent": cur["epoch"],
            "parent_hash": sc.content_hash(cur),
            "created_at": now(),
            "spine": cur["spine"],
        }
        if reason:
            cand["reason"] = reason
        if "world_model" in cur:
            cand["world_model"] = cur["world_model"]
        for key, add, remove in (("crafts", add_crafts, remove_crafts), ("handbooks", add_handbooks, remove_handbooks)):
            gone = set(remove) | {r["name"] for r in add}  # a new version replaces the old one
            refs = [r for r in cur.get(key, []) if r["name"] not in gone] + list(add)
            if refs:
                cand[key] = sorted(refs, key=lambda r: r["name"])
        sc.validate(cand, "epoch")
        return cand

    # ------------------------------------------------------------ promotion

    def promote(self, candidate: dict, *, receipts: list[dict] = (), staged_crafts: list[Path] = (),
                require_receipt: bool = True, scores: dict | None = None) -> dict:
        """Commit a candidate epoch and flip the manifest to it.

        Every craft that is new relative to the parent epoch needs a passing receipt for its exact hash
        on the exact base hash, unless require_receipt is False (bootstrap and tests only).
        """
        with file_lock(self.root / ".lock"):
            cur = self.active()
            cand = dict(candidate)
            if cand.get("parent") != cur["epoch"] or cand.get("parent_hash") != sc.content_hash(cur):
                raise BundleError("candidate is stale: the active epoch changed since it was proposed")
            if cand["spine"]["hash"] != cur["spine"]["hash"] and require_receipt:
                raise BundleError("changing the base model needs require_receipt=False (not gated in v0.1)")
            base_hash = cand["spine"]["hash"]
            old = {r["hash"] for r in cur.get("crafts", [])}
            new_refs = [r for r in cand.get("crafts", []) if r["hash"] not in old]

            passing = set()
            for r in receipts:
                sc.validate(r, "receipt")
                if r["gate"]["passed"] and r["base"]["hash"] == base_hash:
                    sc.check_receipt_matches(r, subject_hash=r["subject"]["hash"], base_hash=base_hash)
                    passing.add(r["subject"]["hash"])
            if require_receipt:
                for ref in new_refs:
                    if ref["hash"] not in passing:
                        raise BundleError(f"craft {ref['name']} {ref['version']} has no passing receipt on this base")

            # Move staged crafts into place. Versions sit side by side so older epochs stay loadable.
            staged = {}
            for p in staged_crafts:
                d = sc.load(Path(p) / "craft.toml", "craft")
                staged[sc.content_hash(d)] = Path(p)
            refs = []
            for ref in cand.get("crafts", []):
                ref = dict(ref)
                if ref["hash"] in staged:
                    rel = f"crafts/{ref['name']}@{ref['version']}.craft"
                    dst = self.root / rel
                    if dst.exists():
                        if sc.craft_hash(dst) != ref["hash"]:
                            raise BundleError(f"{rel} already exists with different contents; bump the version")
                        shutil.rmtree(staged[ref["hash"]])
                    else:
                        staged[ref["hash"]].rename(dst)
                    ref["path"] = rel
                    rdir = dst / "receipts"
                    rdir.mkdir(exist_ok=True)
                    for r in receipts:
                        if r["subject"]["hash"] == ref["hash"]:
                            name = f"{r['attestation']['level']}-{sc.content_hash(r)[7:19]}.json"
                            if not (rdir / name).exists():
                                import json
                                atomic_write(rdir / name, json.dumps(r, indent=2) + "\n")
                refs.append(ref)
                sc.verify_craft_dir(self.craft_dir(ref), expect_hash=ref["hash"], base_hash=base_hash)
            if refs:
                cand["crafts"] = refs
            for ref in cand.get("handbooks", []):
                if sc.tree_hash(self.handbook_dir(ref)) != ref["hash"]:
                    raise BundleError(f"handbook {ref['name']} does not match its hash")
            if receipts:
                cand["receipts"] = [
                    {"hash": sc.content_hash(r), "suite": f"{r['suite']['id']}@{r['suite']['version']}", "level": r["attestation"]["level"]}
                    for r in receipts
                ]
            if scores:
                cand["scores"] = scores
            cand["epoch"] = max(self.epochs()) + 1
            sc.validate(cand, "epoch")
            write_new(self.epoch_path(cand["epoch"]), tomli_w.dumps(cand))
            self._flip(cand, action="promote", previous=cur["epoch"])
            return cand

    def rollback(self, to: int | None = None, reason: str = "") -> dict:
        """Point the manifest back at an existing epoch (default: the one active before the last flip)."""
        with file_lock(self.root / ".lock"):
            m = self.manifest()
            cur = m["active_epoch"]
            if to is None:
                to = m.get("previous_epoch", self.epoch(cur).get("parent"))
            if to is None:
                raise BundleError("nothing to roll back to")
            if to == cur:
                raise BundleError(f"epoch {to} is already active")
            target = self.verify(to)  # never flip to a state that is no longer intact on disk
            self._flip(target, action="rollback", previous=cur, reason=reason)
            return target

    def _flip(self, epoch: dict, *, action: str, previous: int, reason: str = "") -> None:
        manifest = {
            "schema": "soma.manifest/0.1",
            "bundle": self.manifest()["bundle"],
            "active_epoch": epoch["epoch"],
            "active_epoch_hash": sc.content_hash(epoch),
            "previous_epoch": previous,
            "updated_at": now(),
        }
        sc.validate(manifest, "manifest")
        atomic_write(self.root / "manifest.toml", tomli_w.dumps(manifest))
        self._journal(action, to=epoch["epoch"], frm=previous, reason=reason or epoch.get("reason", ""))

    def _journal(self, action: str, *, to: int, frm: int | None = None, reason: str = "") -> None:
        rec = {"ts": now(), "action": action, "to": to}
        if frm is not None:
            rec["from"] = frm
        if reason:
            rec["reason"] = reason
        append_jsonl(self.root / "epochs" / "journal.jsonl", rec)
