# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the M5 Ultra Kimi-K3.1 forge recipe and the Federated Craft Guild client."""
from __future__ import annotations

import functools
import json
import shutil
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import tomli_w
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import soma_contract as sc
from mlx_recover.recipe import load_recipe
from mlx_recover.runner import plan as plan_recipe
from soma import Bundle
from soma.guild import GuildClient, GuildError

from conftest import BASE, make_craft

RECIPE_PATH = (
    Path(__file__).resolve().parents[2]
    / "mlx-recover"
    / "recipes"
    / "m5-ultra-kimi-k31-reap80.yaml"
)


def _gen_ed25519_keypair() -> tuple[str, str]:
    """Return (private_key_hex, 'ed25519:<public_key_hex>')."""
    priv = Ed25519PrivateKey.generate()
    priv_hex = priv.private_bytes(
        serialization.Encoding.Raw,
        serialization.PrivateFormat.Raw,
        serialization.NoEncryption(),
    ).hex()
    pub_hex = priv.public_key().public_bytes(
        serialization.Encoding.Raw,
        serialization.PublicFormat.Raw,
    ).hex()
    return priv_hex, f"ed25519:{pub_hex}"


def _write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


class LocalHubFixture:
    """A real local HTTP server serving a signed `public/` soma-hub directory under `/v0/`."""

    def __init__(self, root: Path, hub_id: str = "test-guild-hub"):
        self.root = root
        self.public = root / "public"
        self.v0 = self.public / "v0"
        self.v0.mkdir(parents=True, exist_ok=True)
        self.hub_id = hub_id
        self.priv_hex, self.pub_key = _gen_ed25519_keypair()
        self.entries: list[dict] = []
        self.revoked: list[dict] = []

        _write_json(
            self.v0 / "hub.json",
            {"hub": self.hub_id, "public_key": self.pub_key, "contract": "0.2"},
        )
        self.write_index()
        self.write_revoked()

        handler = functools.partial(_QuietHandler, directory=str(self.public))
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.port = self.server.server_port
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def publish_craft(
        self,
        craft_dir: Path,
        *,
        channel: str = "canary",
        author_priv_hex: str | None = None,
    ) -> str:
        """Sign (if author key given), copy into `public/v0/crafts/<hex>/craft/`, and update `index.json`."""
        doc = sc.load(craft_dir / "craft.toml", "craft")
        if author_priv_hex is not None:
            doc = sc.sign(doc, author_priv_hex)
            (craft_dir / "craft.toml").write_text(tomli_w.dumps(doc), encoding="utf-8")
        craft_hash = sc.content_hash(doc)
        hex_id = craft_hash[7:]
        dst = self.v0 / "crafts" / hex_id / "craft"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(craft_dir, dst)

        entry = {
            "hash": craft_hash,
            "name": doc["name"],
            "version": doc["version"],
            "kind": doc["kind"],
            "description": doc.get("description", ""),
            "license": doc["license"],
            "base": doc["base"],
            "domains": doc.get("router", {}).get("domains", []),
            "keywords": doc.get("router", {}).get("keywords", []),
            "status": "verified",
            "channel": channel,
            "channel_since": "2026-12-07T00:00:00Z",
            "receipts": [],
        }
        self.entries = [e for e in self.entries if e["hash"] != craft_hash]
        self.entries.append(entry)
        self.write_index()
        return craft_hash

    def revoke(self, craft_hash: str, reason: str = "regression detected") -> None:
        self.revoked.append({"hash": craft_hash, "reason": reason})
        self.write_revoked()

    def write_index(self) -> None:
        doc = {
            "schema": "soma.hub_index/0.2-draft",
            "hub": self.hub_id,
            "issued_at": "2026-12-07T00:00:00Z",
            "crafts": self.entries,
        }
        _write_json(self.v0 / "index.json", sc.sign(doc, self.priv_hex))

    def write_revoked(self) -> None:
        doc = {
            "schema": "soma.hub_revocations/0.2-draft",
            "hub": self.hub_id,
            "issued_at": "2026-12-07T00:00:00Z",
            "revoked": self.revoked,
        }
        _write_json(self.v0 / "revoked.json", sc.sign(doc, self.priv_hex))


@pytest.fixture
def hub(tmp_path):
    h = LocalHubFixture(tmp_path / "hub")
    yield h
    h.close()


# ------------------------------------------------------------------ recipe test


def test_m5_ultra_kimi_k31_recipe_parses_and_plans():
    assert RECIPE_PATH.is_file(), f"recipe missing at {RECIPE_PATH}"
    recipe = load_recipe(RECIPE_PATH)
    assert recipe.base == "pipenetwork/Kimi-K3.1-Pro-REAP80-code-MLX-mxfp4-q6"

    plans = plan_recipe(recipe)
    stage_kinds = [p.stage.stage for p in plans]
    assert stage_kinds == [
        "teacher_dump",
        "validate_gate",
        "quantize_mixed",
        "validate_gate",
        "recover_dwq",
        "validate_gate",
        "recover_lora",
        "validate_gate",
        "package",
    ]

    # Verify teacher_dump uses top_k=64
    teacher_stage = plans[0].stage
    assert teacher_stage.top_k == 64

    # Verify quantize_mixed bit-allocation rules
    quant = plans[2].stage
    assert quant.resolve("model.embed_tokens") is None
    assert quant.resolve("lm_head") is None
    assert quant.resolve("model.layers.12.mlp.gate") is None
    assert quant.resolve("model.layers.12.self_attn.dsa_indexer") is None
    assert quant.resolve("model.layers.12.mlp.shared_experts.down_proj")["bits"] == 6
    assert quant.resolve("model.layers.12.self_attn.q_proj")["bits"] == 6
    assert quant.resolve("model.layers.0.mlp.switch_mlp.down_proj")["bits"] == 4
    assert quant.resolve("model.layers.3.mlp.experts.0.up_proj")["bits"] == 4
    assert quant.resolve("model.layers.88.mlp.switch_mlp.gate_proj")["bits"] == 4
    assert quant.resolve("model.layers.91.mlp.switch_mlp.down_proj")["bits"] == 4
    mid = quant.resolve("model.layers.40.mlp.switch_mlp.down_proj")
    assert mid["bits"] == 2 and mid["group_size"] == 32

    # Verify recover_lora targets max_bits=2 with rank=16 and package links to it
    lora = plans[6].stage
    assert lora.max_bits == 2
    assert lora.rank == 16
    assert plans[-1].adapter == lora.id


# ------------------------------------------------------------------ guild tests


def test_guild_pull_verifies_and_stages_craft(hub: LocalHubFixture, bundle: Bundle, tmp_path: Path):
    author_priv, _ = _gen_ed25519_keypair()
    craft_dir = make_craft(
        tmp_path / "authored",
        name="rust-nostd",
        version="0.1.0",
        base=BASE,
        domains=("rust", "embedded"),
        keywords=("no_std", "cortex-m"),
    )
    craft_hash = hub.publish_craft(craft_dir, channel="canary", author_priv_hex=author_priv)

    client = GuildClient(hub.url, trusted_keys=[hub.pub_key])

    info = client.fetch_hub_info()
    assert info["hub"] == "test-guild-hub"
    assert info["public_key"] == hub.pub_key

    hits = client.search("no_std", channel="canary", domain="rust")
    assert len(hits) == 1
    assert hits[0]["hash"] == craft_hash
    assert client.search("no_std", channel="stable", domain="rust") == []

    staged = client.pull("rust-nostd", bundle, channel="canary")
    expected_path = bundle.root / "staging" / "pulled" / "rust-nostd@0.1.0.craft"
    assert staged == expected_path
    assert staged.is_dir()

    # Verify full contract integrity of the pulled craft.
    verified = sc.verify_craft_dir(staged, expect_hash=craft_hash, base_hash=BASE["hash"])
    assert verified["name"] == "rust-nostd"

    # Pull must never auto-promote: active epoch remains epoch 0 with no crafts.
    assert bundle.active()["epoch"] == 0
    assert bundle.active().get("crafts", []) == []


def test_guild_rejects_unpinned_or_untrusted_hub_key(hub: LocalHubFixture, bundle: Bundle, tmp_path: Path):
    craft_dir = make_craft(tmp_path / "authored", name="rust-nostd", version="0.1.0", base=BASE)
    hub.publish_craft(craft_dir, channel="canary")

    _, other_pub = _gen_ed25519_keypair()

    # Empty trusted_keys must fail closed.
    no_pin = GuildClient(hub.url, trusted_keys=[])
    with pytest.raises(GuildError, match="trusted"):
        no_pin.fetch_index()
    with pytest.raises(GuildError, match="trusted"):
        no_pin.fetch_revocations()

    # Wrong/unpinned key must be rejected on index, revocations, and pull.
    untrusted = GuildClient(hub.url, trusted_keys=[other_pub])
    with pytest.raises(GuildError, match="signature verification failed"):
        untrusted.fetch_index()
    with pytest.raises(GuildError, match="signature verification failed"):
        untrusted.fetch_revocations()
    with pytest.raises(GuildError, match="signature verification failed"):
        untrusted.pull("rust-nostd", bundle, channel="canary")


def test_guild_refuses_revoked_craft_and_audits_live_bundle(
    hub: LocalHubFixture, bundle: Bundle, tmp_path: Path
):
    craft_dir = make_craft(tmp_path / "authored", name="rust-nostd", version="0.1.0", base=BASE)
    craft_hash = hub.publish_craft(craft_dir, channel="canary")

    client = GuildClient(hub.url, trusted_keys=[hub.pub_key])

    # Pull while clean, then promote into the bundle (bootstrap without receipt for test).
    staged = client.pull("rust-nostd", bundle, channel="canary")
    doc = sc.load(staged / "craft.toml", "craft")
    cand = bundle.propose(
        add_crafts=[{"name": doc["name"], "version": doc["version"], "hash": craft_hash}],
        reason="install rust-nostd",
    )
    bundle.promote(cand, staged_crafts=[staged], require_receipt=False)
    assert client.audit_bundle_revocations(bundle) == []

    # Hub revokes the craft.
    hub.revoke(craft_hash, reason="security vulnerability in adapter")
    assert craft_hash in client.fetch_revocations()

    # Pulling a revoked craft must fail.
    with pytest.raises(GuildError, match="revoked"):
        client.pull("rust-nostd", bundle, channel="canary")

    # Auditing the live bundle must flag the revoked craft with its reason.
    flagged = client.audit_bundle_revocations(bundle)
    assert len(flagged) == 1
    assert flagged[0]["name"] == "rust-nostd"
    assert flagged[0]["hash"] == craft_hash
    assert flagged[0]["reason"] == "security vulnerability in adapter"


def test_guild_pull_fails_closed_and_cleans_up_on_tampered_payload(
    hub: LocalHubFixture, bundle: Bundle, tmp_path: Path
):
    craft_dir = make_craft(tmp_path / "authored", name="rust-nostd", version="0.1.0", base=BASE)
    craft_hash = hub.publish_craft(craft_dir, channel="canary")

    # Tamper with the served adapter weights after publication.
    served_weights = hub.v0 / "crafts" / craft_hash[7:] / "craft" / "adapters" / "adapters.safetensors"
    served_weights.write_bytes(b"\xff" * 32)

    client = GuildClient(hub.url, trusted_keys=[hub.pub_key])
    with pytest.raises(GuildError, match="verification failed"):
        client.pull("rust-nostd", bundle, channel="canary")

    # Staging directory must have no leftover craft or .partial directory.
    pulled_dir = bundle.root / "staging" / "pulled"
    assert list(pulled_dir.iterdir()) == []
