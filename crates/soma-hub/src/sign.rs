// SPDX-License-Identifier: Apache-2.0
//! The contract's signatures: Ed25519 over
//! `"soma-sig-v0.1:" + <schema string> + ":" + <32 raw bytes of the content hash>`,
//! stored as `[signature] alg = "ed25519", public_key = "ed25519:<hex>", value = "<hex>"`.
//!
//! A valid signature only says which key signed. Trust comes from pinning keys:
//! a client lists the hub keys it accepts, and a hub lists the author keys it
//! has seen (or accepts any author key and records it).

use crate::{obj, s};
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use soma_core::bundle::content_hash;
use soma_core::value::Value;
use std::path::Path;

pub const PREFIX: &str = "soma-sig-v0.1:";

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn unhex(h: &str) -> Result<Vec<u8>, String> {
    if !h.len().is_multiple_of(2) || !h.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err(format!("not hex: {h}"));
    }
    (0..h.len()).step_by(2).map(|i| u8::from_str_radix(&h[i..i + 2], 16).map_err(|e| e.to_string())).collect()
}

/// The bytes that get signed for a document.
pub fn message(doc: &Value) -> Result<Vec<u8>, String> {
    let schema = doc.get("schema").and_then(|v| v.str()).ok_or("document has no schema")?;
    let h = content_hash(doc)?;
    let digest = unhex(crate::hex_of(&h)?)?;
    let mut m = format!("{PREFIX}{schema}:").into_bytes();
    m.extend_from_slice(&digest);
    Ok(m)
}

pub fn public_key_string(k: &SigningKey) -> String {
    format!("ed25519:{}", hex(k.verifying_key().as_bytes()))
}

pub fn parse_public_key(s: &str) -> Result<VerifyingKey, String> {
    let h = s.strip_prefix("ed25519:").ok_or_else(|| format!("{s}: public keys look like ed25519:<64 hex>"))?;
    let b: [u8; 32] = unhex(h)?.try_into().map_err(|_| format!("{s}: not 32 bytes"))?;
    VerifyingKey::from_bytes(&b).map_err(|e| format!("{s}: {e}"))
}

/// The `[signature]` table for `doc`.
pub fn signature_table(doc: &Value, key: &SigningKey) -> Result<Value, String> {
    let sig = key.sign(&message(doc)?);
    Ok(obj(vec![("alg", s("ed25519")), ("public_key", s(public_key_string(key))), ("value", s(hex(&sig.to_bytes())))]))
}

/// Adds or replaces the document's signature.
pub fn sign(doc: &mut Value, key: &SigningKey) -> Result<(), String> {
    let t = signature_table(doc, key)?;
    crate::set(doc, "signature", t);
    Ok(())
}

/// Checks the document's signature and returns the key that made it.
pub fn verify(doc: &Value) -> Result<String, String> {
    let sig = doc.get("signature").ok_or("not signed")?;
    if crate::str_at(sig, &["alg"]) != "ed25519" {
        return Err("signature alg is not ed25519".into());
    }
    let pk_s = crate::str_at(sig, &["public_key"]);
    let pk = parse_public_key(pk_s)?;
    let v: [u8; 64] = unhex(crate::str_at(sig, &["value"]))?.try_into().map_err(|_| "signature is not 64 bytes")?;
    pk.verify(&message(doc)?, &Signature::from_bytes(&v)).map_err(|_| "signature does not match the document".to_string())?;
    Ok(pk_s.to_string())
}

/// Checks the signature and that it was made by one of `trusted`.
pub fn verify_by(doc: &Value, trusted: &[String]) -> Result<String, String> {
    let k = verify(doc)?;
    if trusted.contains(&k) {
        Ok(k)
    } else {
        Err(format!("signed by {k}, which is not a trusted key"))
    }
}

/// A key file holds the 32-byte seed as 64 hex digits.
pub fn load_key(path: &Path) -> Result<SigningKey, String> {
    let t = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let b: [u8; 32] = unhex(t.trim())?.try_into().map_err(|_| format!("{}: not a 32-byte seed", path.display()))?;
    Ok(SigningKey::from_bytes(&b))
}

/// Makes a new key from the OS random source and writes it (mode 0600 on Unix).
pub fn new_key(path: &Path) -> Result<SigningKey, String> {
    use std::io::Read;
    if path.exists() {
        return Err(format!("{}: already exists; not overwriting a key", path.display()));
    }
    let mut seed = [0u8; 32];
    std::fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut seed)).map_err(|e| format!("/dev/urandom: {e}"))?;
    let key = SigningKey::from_bytes(&seed);
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    use std::io::Write;
    let mut f = opts.open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    f.write_all(format!("{}\n", hex(&seed)).as_bytes()).map_err(|e| e.to_string())?;
    Ok(key)
}

/// Signs a craft.toml in place, keeping its text: any existing `[signature]`
/// table is cut out and a new one is appended. The craft hash does not change,
/// because the hash leaves the signature out.
pub fn sign_craft_toml(path: &Path, key: &SigningKey) -> Result<String, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut kept = String::new();
    let mut skipping = false;
    for line in text.lines() {
        let t = line.trim();
        if t.starts_with('[') {
            skipping = t == "[signature]";
        }
        if !skipping {
            kept.push_str(line);
            kept.push('\n');
        }
    }
    let doc = soma_core::toml::parse(&kept).map_err(|e| format!("{}: {e}", path.display()))?;
    crate::check_craft_doc(&doc).map_err(|e| format!("{}: {e}", path.display()))?;
    let sig = signature_table(&doc, key)?;
    let body = soma_core::toml::write(&sig)?;
    let out = format!("{}\n[signature]\n{body}", kept.trim_end());
    // Check the result reads back to the same hash with a good signature.
    let back = soma_core::toml::parse(&out)?;
    if content_hash(&back)? != content_hash(&doc)? {
        return Err("signing changed the craft hash; not writing".into());
    }
    verify(&back)?;
    // A 0.2 craft must still pass the contract with its signature in place.
    crate::check_craft_doc(&back).map_err(|e| format!("{}: signed: {e}", path.display()))?;
    crate::write_atomic(path, out.as_bytes())?;
    content_hash(&doc)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sign_and_verify() {
        let key = SigningKey::from_bytes(&[7u8; 32]);
        let mut d = obj(vec![("schema", s("soma.receipt/0.1")), ("x", Value::Int(1))]);
        sign(&mut d, &key).unwrap();
        let pk = verify(&d).unwrap();
        assert_eq!(pk, public_key_string(&key));
        assert!(verify_by(&d, std::slice::from_ref(&pk)).is_ok());
        assert!(verify_by(&d, &["ed25519:00".into()]).is_err());
        crate::set(&mut d, "x", Value::Int(2));
        assert!(verify(&d).is_err());
    }
}
