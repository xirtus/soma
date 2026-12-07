# Leeloo Multipass E2EE Multi-Machine Bootstrap

Sync your **Anthropic**, **Tailor**, **Vegavis**, and **Soma** credentials across Macs (for example, from your primary workstation to a brand-new M5 Ultra or laptop) with **zero plaintext secrets on the server**.

All encryption happens locally using Leeloo Multipass's `/v1/media-sync` wire format (`e2ee-aes-256-gcm` with `PBKDF2-SHA256`, `210,000` iterations, 12-byte random IV, and `leeloo-multipass:media-sync:v1` AAD). The server only sees opaque ciphertext and issues scoped `mpd_...` device tokens via short-code pairing.

---

## 1. Store Your Credentials Once (Primary Mac)

Create a temporary local bundle file (never commit it, and delete it after pushing):

```json
{
  "anthropic": {
    "api_key": "sk-ant-..."
  },
  "vegavis": {
    "api_key": "sk-ant-..."
  },
  "tailor": {
    "codex": { "api_key": "sk-..." },
    "proxy": {
      "enabled": false,
      "base_url": "http://127.0.0.1:8317",
      "api_key": ""
    }
  },
  "soma": {
    "hub_url": "https://soma-hub.example:9443",
    "monthly_cap_usd": 200.0
  }
}
```

Pair your primary Mac (with `read_write` scope) and encrypt/upload the bundle client-side:

```python
from pathlib import Path
import json
from soma.multipass_sync import MultipassVaultClient

client = MultipassVaultClient("https://passport.example")
pair = client.pair_start("Mac-Studio-Primary", scope="read_write")
print("Approve code in Passport UI:", pair["pair_code"])
client.pair_wait(pair["poll_token"])  # stores mpd_... on client

bundle = json.loads(Path("bundle.json").read_text(encoding="utf-8"))
client.push_vault(bundle, passphrase="YOUR-STRONG-E2EE-PASSPHRASE", expected_revision=0)
```

Or via CLI once you have an `mpd_...` token:

```zsh
PYTHONPATH=/Users/xmacbookm5/Projects/soma/macq-src/packages/soma-contract:/Users/xmacbookm5/Projects/soma/macq-src/packages/soma-harness \
  /Users/xmacbookm5/Projects/soma/soma-sleep/.venv-sleep/bin/python -m soma.multipass_sync push \
  --server https://passport.example \
  --bundle ./bundle.json \
  --expected-revision 0
```

Delete `./bundle.json` once uploaded.

---

## 2. Bootstrap a New Mac (e.g., M5 Ultra) in One Command

Run `soma.multipass_sync bootstrap` on the new Mac. It requests a short 8-character pairing code (`POST /v1/media-sync/pair/start`), waits for you to approve it in your Passport browser session, pulls the encrypted vault (`GET /v1/media-sync`), decrypts it locally with your E2EE passphrase, and writes:

- `~/.config/tailor/credentials.json` (`0600`) for Tailor (`claude.api_key`, `codex`, `proxy`, etc.)
- `~/.soma/multipass.env` (`0600`) exporting `ANTHROPIC_API_KEY`, `VEGAVIS_API_KEY`, `SOMA_HUB_URL`, and `SOMA_MONTHLY_CAP_USD`

```zsh
PYTHONPATH=/Users/xmacbookm5/Projects/soma/macq-src/packages/soma-contract:/Users/xmacbookm5/Projects/soma/macq-src/packages/soma-harness \
  /Users/xmacbookm5/Projects/soma/soma-sleep/.venv-sleep/bin/python -m soma.multipass_sync bootstrap \
  --server https://passport.example \
  --device-name "Mac-M5-Ultra" \
  --token-out ~/.soma/multipass_device_token
```

Load the environment into your shell (or source `~/.soma/multipass.env` from `~/.zshrc`):

```zsh
source ~/.soma/multipass.env
```

---

## 3. Programmatic Bootstrap & Rotation

```python
from pathlib import Path
from soma.multipass_sync import MultipassVaultClient, bootstrap_machine_from_vault

client = MultipassVaultClient("https://passport.example", device_token="mpd_...")
payload, revision = client.pull_vault("YOUR-STRONG-E2EE-PASSPHRASE")

summary = bootstrap_machine_from_vault(
    payload,
    tailor_creds_path=Path.home() / ".config" / "tailor" / "credentials.json",
    env_out_path=Path.home() / ".soma" / "multipass.env",
)
print(f"Bootstrapped revision {revision}: {summary['providers_configured']}")
```

### Security Notes

- **Zero-knowledge server:** `encrypt_e2ee_envelope` and `decrypt_e2ee_envelope` perform all PBKDF2-SHA256 key derivation and AES-256-GCM encryption/authentication locally; passphrases and plaintext keys never leave your Mac.
- **Optimistic concurrency:** Pass `expected_revision` to `push_vault(...)` to prevent two Macs from overwriting each other's updates (`MultipassConflictError` on HTTP `409`).
- **Least privilege & instant revocation:** Bootstrap targets only need `scope="read"` (`media_sync:read`). If a laptop is lost, revoke its `mpd_...` token in Leeloo Multipass (`/v1/media-sync/devices/revoke`).
