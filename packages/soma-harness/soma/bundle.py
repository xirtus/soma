# SPDX-License-Identifier: GPL-3.0-or-later
"""A .soma bundle: an atomic manifest pointer over append-only, immutable epochs."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import tomli_w

import soma_contract as sc
from soma_contract.rules import bad_relative_path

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

    # ------------------------------------------------------------ containment

    def _contained(self, rel: Any, *, field: str) -> Path:
        """Resolve a bundle-relative path, refusing absolute, ``..``, or symlink escapes."""
        if not isinstance(rel, str) or not rel or bad_relative_path(rel):
            raise BundleError(f"{field}: path must be relative and inside the bundle, got {rel!r}")
        root = self.root.resolve()
        target = (self.root / rel).resolve()
        if target == root or root not in target.parents:
            raise BundleError(f"{field}: path escapes the bundle: {rel!r}")
        return self.root / rel

    def _validate_epoch_paths(self, doc: dict) -> None:
        for ref in doc.get("crafts", []):
            self.craft_dir(ref)
        for ref in doc.get("handbooks", []):
            self.handbook_dir(ref)
        for r in doc.get("receipts", []):
            if "path" in r:
                self._contained(r["path"], field="receipt")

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
        ids: list[int] = []
        for p in (self.root / "epochs").glob("epoch_*.toml"):
            try:
                ids.append(int(p.stem.split("_", 1)[1]))
            except (IndexError, ValueError) as e:
                raise BundleError(f"{p.name}: malformed epoch filename") from e
        if len(set(ids)) != len(ids):
            raise BundleError("duplicate numeric epoch ids on disk")
        return sorted(ids)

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
        rel = ref.get("path", f"crafts/{ref['name']}.craft")
        return self._contained(rel, field=f"craft {ref.get('name')!r}")

    def handbook_dir(self, ref: dict) -> Path:
        rel = ref.get("path", f"handbooks/{ref['name']}.handbook")
        return self._contained(rel, field=f"handbook {ref.get('name')!r}")

    def verify(self, n: int | None = None) -> dict:
        """Full integrity check of an epoch: complete parent chain, every craft and handbook on disk."""
        manifest = self.manifest()
        if "signature" in manifest:
            sc.verify_signature(manifest)
        doc = self.active() if n is None else self.epoch(n)
        chain_end = doc
        seen = {int(chain_end["epoch"])}
        while True:
            self._validate_epoch_paths(chain_end)
            if "signature" in chain_end:
                sc.verify_signature(chain_end)
            if "parent" not in chain_end:
                break
            parent_n = int(chain_end["parent"])
            if parent_n in seen:
                raise BundleError(f"epoch {doc['epoch']}: parent chain cycle at epoch {parent_n}")
            seen.add(parent_n)
            parent_doc = self.epoch(parent_n)
            if sc.content_hash(parent_doc) != chain_end["parent_hash"]:
                raise BundleError(f"epoch {chain_end['epoch']}: parent hash mismatch")
            chain_end = parent_doc
        self._validate_epoch_paths(doc)
        for ref in doc.get("crafts", []):
            sc.verify_craft_dir(self.craft_dir(ref), expect_hash=ref["hash"], base_hash=doc["spine"]["hash"])
        for ref in doc.get("handbooks", []):
            if sc.tree_hash(self.handbook_dir(ref)) != ref["hash"]:
                raise BundleError(f"handbook {ref['name']} does not match its hash")
        return doc

    # ------------------------------------------------------------ staging

    def stage_craft(self, src: str | Path) -> tuple[dict, Path]:
        """Copy a craft into staging/ and verify it against the active base. Nothing live changes."""
        with file_lock(self.root / ".lock"):
            src = Path(src)
            base_hash = self.active()["spine"]["hash"]
            doc = sc.verify_craft_dir(src, base_hash=base_hash)
            dst = self._contained(f"staging/{doc['name']}@{doc['version']}.craft", field="staging")
            if dst.exists() or dst.is_symlink():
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
            cur_by_name = {r["name"]: r for r in cur.get(key, [])}
            add_refs = []
            for raw_ref in add:
                ref = dict(raw_ref)
                prev = cur_by_name.get(ref.get("name"))
                if (
                    prev is not None
                    and prev.get("hash") == ref.get("hash")
                    and "path" not in ref
                    and "path" in prev
                ):
                    ref["path"] = prev["path"]
                add_refs.append(ref)
            refs = [r for r in cur.get(key, []) if r["name"] not in gone] + add_refs
            if refs:
                cand[key] = sorted(refs, key=lambda r: r["name"])
        sc.validate(cand, "epoch")
        self._validate_epoch_paths(cand)
        return cand

    # ------------------------------------------------------------ promotion

    @staticmethod
    def _verify_receipt(receipt: dict, *, base_hash: str) -> dict:
        sc.validate(receipt, "receipt")
        if "signature" in receipt:
            sc.verify_signature(receipt)
        policy = receipt["gate"]["policy"]
        try:
            min_delta = float(policy["min_delta"])
        except (TypeError, ValueError) as e:
            raise BundleError(f"receipt policy min_delta is not numeric: {policy['min_delta']!r}") from e
        if not (min_delta >= 0.0):
            raise BundleError(f"receipt policy min_delta must be >= 0, got {policy['min_delta']!r}")
        if receipt["subject"].get("kind") != "craft":
            raise BundleError(
                f"receipt subject kind must be 'craft', got {receipt['subject'].get('kind')!r}"
            )
        if receipt["base"]["hash"] == base_hash and receipt["gate"]["passed"]:
            sc.check_receipt_matches(
                receipt,
                subject_hash=receipt["subject"]["hash"],
                base_hash=base_hash,
            )
        return receipt

    @staticmethod
    def _receipt_matches_ref(receipt: dict, ref: dict) -> bool:
        subject = receipt["subject"]
        return (
            subject.get("kind") == "craft"
            and subject.get("hash") == ref["hash"]
            and subject.get("name") == ref["name"]
            and subject.get("version") == ref["version"]
        )

    def promote(self, candidate: dict, *, receipts: list[dict] = (), staged_crafts: list[Path] = (),
                require_receipt: bool = True, scores: dict | None = None,
                allow_ungated: bool = False) -> dict:
        """Commit a candidate epoch and flip the manifest to it.

        Every craft that is new relative to the parent epoch needs a passing receipt for its exact hash
        on the exact base hash, unless require_receipt is False (bootstrap and tests only). Handbook,
        removal, and mount changes are fail-closed unless ``require_receipt=False`` or
        ``allow_ungated=True``. Nothing under ``crafts/`` is mutated until every check passes.
        """
        with file_lock(self.root / ".lock"):
            cur = self.active()
            cand = dict(candidate)
            if cand.get("parent") != cur["epoch"] or cand.get("parent_hash") != sc.content_hash(cur):
                raise BundleError("candidate is stale: the active epoch changed since it was proposed")
            if cand["spine"]["hash"] != cur["spine"]["hash"] and require_receipt:
                raise BundleError("changing the base model needs require_receipt=False (not gated in v0.1)")
            base_hash = cand["spine"]["hash"]
            self._validate_epoch_paths(cand)
            sc.validate(cand, "epoch")
            if "signature" in cand:
                sc.verify_signature(cand)

            cur_crafts = {r["name"]: r for r in cur.get("crafts", [])}
            cand_crafts = {r["name"]: r for r in cand.get("crafts", [])}
            old_hashes = {r["hash"] for r in cur.get("crafts", [])}
            new_refs = [r for r in cand.get("crafts", []) if r["hash"] not in old_hashes]

            removed_crafts = sorted(name for name in cur_crafts if name not in cand_crafts)
            cur_hb_by_name = {r["name"]: r for r in cur.get("handbooks", [])}
            cand_hb_by_name = {r["name"]: r for r in cand.get("handbooks", [])}
            handbook_removals = sorted(name for name in cur_hb_by_name if name not in cand_hb_by_name)
            handbook_replacements = sorted(
                name
                for name, ref in cand_hb_by_name.items()
                if name in cur_hb_by_name
                and (cur_hb_by_name[name].get("version"), cur_hb_by_name[name].get("hash"))
                != (ref.get("version"), ref.get("hash"))
            )
            mount_escalations = sorted(
                name
                for name, ref in cand_crafts.items()
                if name in cur_crafts
                and cur_crafts[name].get("hash") == ref["hash"]
                and cur_crafts[name].get("mount", "on_demand") == "on_demand"
                and ref.get("mount", "on_demand") == "always"
            )
            verified_receipts: list[dict] = []
            passing: set[str] = set()
            for r in receipts:
                checked = self._verify_receipt(r, base_hash=base_hash)
                verified_receipts.append(checked)
                if checked["gate"]["passed"] and checked["base"]["hash"] == base_hash:
                    passing.add(checked["subject"]["hash"])
            has_passing_gate = any(
                r["gate"]["passed"]
                and r["base"]["hash"] == base_hash
                and any(self._receipt_matches_ref(r, ref) for ref in cand.get("crafts", []))
                for r in verified_receipts
            )

            if require_receipt and not allow_ungated and not has_passing_gate:
                if removed_crafts:
                    raise BundleError(
                        f"removing crafts {removed_crafts} is ungated; pass a passing receipt "
                        f"or allow_ungated=True to permit"
                    )
                if handbook_removals or handbook_replacements:
                    raise BundleError(
                        f"handbook removals/replacements {handbook_removals or handbook_replacements} are ungated; "
                        f"pass a passing receipt or allow_ungated=True to permit"
                    )
                if mount_escalations:
                    raise BundleError(
                        f"mount escalation to 'always' for {mount_escalations} is ungated; "
                        f"pass a passing receipt or allow_ungated=True to permit"
                    )

            if require_receipt:
                for ref in new_refs:
                    if ref["hash"] not in passing:
                        raise BundleError(f"craft {ref['name']} {ref['version']} has no passing receipt on this base")
                    matching = [r for r in verified_receipts if self._receipt_matches_ref(r, ref)]
                    if not matching:
                        raise BundleError(
                            f"receipt for {ref['name']} {ref['version']} has mismatched subject name/version/kind"
                        )

            # Validate every staged craft and existing reference before touching crafts/.
            staged: dict[str, Path] = {}
            for p in staged_crafts:
                sp = Path(p)
                sdoc = sc.verify_craft_dir(sp, base_hash=base_hash)
                staged[sc.content_hash(sdoc)] = sp
            for ref in cand.get("crafts", []):
                if ref["hash"] in staged:
                    sdoc = sc.verify_craft_dir(
                        staged[ref["hash"]], expect_hash=ref["hash"], base_hash=base_hash
                    )
                    if sdoc["name"] != ref["name"] or sdoc["version"] != ref["version"]:
                        raise BundleError(
                            f"staged craft {sdoc['name']}@{sdoc['version']} does not match ref "
                            f"{ref['name']}@{ref['version']}"
                        )
                else:
                    doc_existing = sc.verify_craft_dir(
                        self.craft_dir(ref), expect_hash=ref["hash"], base_hash=base_hash
                    )
                    if doc_existing["name"] != ref["name"] or doc_existing["version"] != ref["version"]:
                        raise BundleError(
                            f"craft directory {doc_existing['name']}@{doc_existing['version']} does not match ref "
                            f"{ref['name']}@{ref['version']}"
                        )
            for ref in cand.get("handbooks", []):
                if sc.tree_hash(self.handbook_dir(ref)) != ref["hash"]:
                    raise BundleError(f"handbook {ref['name']} does not match its hash")

            # Only verified passing receipts matching a promoted craft are recorded.
            accepted_receipts: list[dict] = []
            for r in verified_receipts:
                if not r["gate"]["passed"] or r["base"]["hash"] != base_hash:
                    continue
                if any(self._receipt_matches_ref(r, ref) for ref in cand.get("crafts", [])):
                    accepted_receipts.append(r)

            # Move staged crafts into place. Versions sit side by side so older epochs stay loadable.
            refs = []
            for ref in cand.get("crafts", []):
                ref = dict(ref)
                if ref["hash"] in staged:
                    rel = f"crafts/{ref['name']}@{ref['version']}.craft"
                    dst = self._contained(rel, field="craft")
                    if dst.exists() or dst.is_symlink():
                        if sc.craft_hash(dst) != ref["hash"]:
                            raise BundleError(f"{rel} already exists with different contents; bump the version")
                        shutil.rmtree(staged[ref["hash"]])
                    else:
                        staged[ref["hash"]].rename(dst)
                    ref["path"] = rel
                    rdir = dst / "receipts"
                    rdir.mkdir(exist_ok=True)
                    for r in accepted_receipts:
                        if self._receipt_matches_ref(r, ref):
                            name = f"{r['attestation']['level']}-{sc.content_hash(r)[7:19]}.json"
                            if not (rdir / name).exists():
                                atomic_write(rdir / name, json.dumps(r, indent=2) + "\n")
                refs.append(ref)
                sc.verify_craft_dir(self.craft_dir(ref), expect_hash=ref["hash"], base_hash=base_hash)
            if refs:
                cand["crafts"] = refs
            if accepted_receipts:
                cand["receipts"] = [
                    {
                        "hash": sc.content_hash(r),
                        "suite": f"{r['suite']['id']}@{r['suite']['version']}",
                        "level": r["attestation"]["level"],
                    }
                    for r in accepted_receipts
                ]
            else:
                cand.pop("receipts", None)
            if scores:
                cand["scores"] = scores
            cand["epoch"] = max(self.epochs()) + 1
            sc.validate(cand, "epoch")
            write_new(self.epoch_path(cand["epoch"]), tomli_w.dumps(cand))
            self._flip(cand, action="promote", previous=cur["epoch"])
            return cand

    def rollback(self, to: int | None = None, reason: str = "") -> dict:
        """Point the manifest back along ancestry, or revert a rollback at genesis via previous_epoch."""
        with file_lock(self.root / ".lock"):
            m = self.manifest()
            cur = m["active_epoch"]
            if to is None:
                to = self.epoch(cur).get("parent")
                if to is None and m.get("previous_epoch") is not None:
                    to = int(m["previous_epoch"])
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
