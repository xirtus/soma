# Leeloo Multipass E2EE Multi-Machine Bootstrap

Sync your **Anthropic**, **Tailor**, **Vegavis**, and **Soma** credentials across Macs (for example, from your primary workstation to a brand-new M5 Ultra or laptop) with **zero plaintext secrets on the server**.

All encryption happens locally using Leeloo Multipass's `/v1/media-sync` wire format (`e2ee-aes-256-gcm` with `PBKDF2-SHA256`, `210,000` iterations, 12-byte random IV, and `leeloo-multipass:media-sync:v1` AAD). The server only sees opaque ciphertext and issues scoped `mpd_...` device tokens via short-code device pairing (`/v1/networks/ui?pair=...`).

---

## 1. Zero-Friction One-Command Setup (Primary Mac)

Run `soma.multipass_sync setup` on your primary Mac — no manual JSON editing or URL hunting required:

```zsh
PYTHONPATH=/Users/xmacbookm5/Projects/soma/macq-src/packages/soma-contract:/Users/xmacbookm5/Projects/soma/macq-src/packages/soma-harness \
  /Users/xmacbookm5/Projects/soma/soma-sleep/.venv-sleep/bin/python -m soma.multipass_sync setup \
  --server https://passport.example \
  --token-out ~/.soma/multipass_device_token
```

What `setup` does automatically:
1. Checks `ANTHROPIC_API_KEY` and `~/.config/tailor/credentials.json`. If missing, pops open `https://console.anthropic.com/settings/keys` in your browser and reads your key silently via `getpass` (never echoed or logged).
2. Starts Leeloo Multipass pairing, prints a crisp **Unicode terminal QR code** (scan with your phone) alongside the short code and clickable approval URL, and automatically pops open the approval page in your default browser.
3. Encrypts your local Anthropic/Tailor/Vegavis/Soma bundle client-side and pushes it to the E2EE vault (`/v1/media-sync`).
4. Materializes `~/.config/tailor/credentials.json` (`0600`) and `~/.soma/multipass.env` (`0600`).

> Use `--no-browser` and/or `--no-qr` on headless or SSH sessions to disable browser pop-ups or terminal QR output.

---

## 2. Bootstrap a New Mac (e.g., M5 Ultra) in One Command

Run `soma.multipass_sync bootstrap` on the new Mac. It renders the **terminal QR code** (scan from your phone) and pops open the Passport approval URL in your browser (unless `--no-browser` / `--no-qr` is passed), waits for approval, pulls and decrypts the E2EE vault locally, and writes:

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

## 3. Manual Bundle Push (Optional)

If you prefer pushing a custom JSON bundle (never commit it, and delete it after pushing):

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

Push via CLI (pairs interactively via QR + browser pop-up if `--device-token` / `MULTIPASS_DEVICE_TOKEN` is omitted; supports `--no-browser` and `--no-qr`):

```zsh
PYTHONPATH=/Users/xmacbookm5/Projects/soma/macq-src/packages/soma-contract:/Users/xmacbookm5/Projects/soma/macq-src/packages/soma-harness \
  /Users/xmacbookm5/Projects/soma/soma-sleep/.venv-sleep/bin/python -m soma.multipass_sync push \
  --server https://passport.example \
  --bundle ./bundle.json \
  --expected-revision 0
```

Delete `./bundle.json` once uploaded.

---

## 4. Programmatic Bootstrap & Rotation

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
