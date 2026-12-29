//! Bridges to soma-core: hashes and craft verification over `serde_json` values.

use anyhow::{anyhow, Result};
use serde_json::Value as J;
use soma_core::bundle::{self, Fs};
use soma_core::host::Dir;
use soma_core::value::Value as V;
use std::path::Path;

pub fn to_soma(v: &J) -> Result<V> {
    match v {
        J::Null => Ok(V::Null),
        J::Bool(b) => Ok(V::Bool(*b)),
        J::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(V::Int(i))
            } else if let Some(u) = n.as_u64() {
                let i = i64::try_from(u)
                    .map_err(|_| anyhow!("integer {u} is outside the signed 64-bit range of contract values"))?;
                Ok(V::Int(i))
            } else {
                let f = n.as_f64().ok_or_else(|| anyhow!("number {n} cannot be represented"))?;
                if !f.is_finite() {
                    return Err(anyhow!("non-finite number {n} is not valid contract JSON"));
                }
                Ok(V::Float(f))
            }
        }
        J::String(s) => Ok(V::Str(s.clone())),
        J::Array(a) => Ok(V::Arr(a.iter().map(to_soma).collect::<Result<_>>()?)),
        J::Object(o) => Ok(V::Obj(o.iter().map(|(k, v)| Ok((k.clone(), to_soma(v)?))).collect::<Result<_>>()?)),
    }
}

/// RFC 8785 canonical JSON bytes, as the contract hashes them.
pub fn canonical(v: &J) -> Result<String> {
    to_soma(v)?.canonical().map_err(|e| anyhow!(e))
}

pub fn hash_bytes(b: &[u8]) -> String {
    bundle::hash_bytes(b)
}

/// Content hash of a contract document (without its `signature`).
pub fn content_hash(doc: &J) -> Result<String> {
    bundle::content_hash(&to_soma(doc)?).map_err(|e| anyhow!(e))
}

fn split(p: &Path) -> (Dir, String) {
    let parent = p.parent().filter(|x| !x.as_os_str().is_empty()).unwrap_or(Path::new("."));
    (Dir::new(parent), p.file_name().unwrap().to_string_lossy().into_owned())
}

/// `[base].hash` of a base model folder: its tree hash without base.toml and weights.toml,
/// the documents that describe the folder (contract A2).
pub fn base_hash(dir: &Path) -> Result<String> {
    let (fs, name) = split(dir);
    bundle::base_hash(&fs, &name).map_err(|e| anyhow!(e))
}

/// Tree hash of a folder (handbooks).
pub fn tree_hash(dir: &Path) -> Result<String> {
    let (fs, name) = split(dir);
    bundle::tree_hash(&fs, &name).map_err(|e| anyhow!(e))
}

/// The craft's `files` entries: every file but dotfiles, `craft.toml` and `receipts/`, sorted by path bytes.
pub fn craft_files(dir: &Path) -> Result<Vec<(String, u64, String)>> {
    let fs = Dir::new(dir);
    let mut paths: Vec<String> = fs
        .files(".")
        .map_err(|e| anyhow!(e))?
        .into_iter()
        .map(|p| p.trim_start_matches('/').to_string())
        .filter(|p| !p.split('/').any(|x| x.starts_with('.')))
        .filter(|p| !matches!(p.split('/').next(), Some("craft.toml" | "receipts")))
        .collect();
    paths.sort_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
    paths
        .into_iter()
        .map(|p| {
            let (size, d) = fs.digest(&p).map_err(|e| anyhow!(e))?;
            Ok((p, size, bundle::hash_string(&d)))
        })
        .collect()
}

/// Verify a craft folder with soma-core; returns its hash.
pub fn verify_craft(dir: &Path, base_hash: &str) -> Result<String> {
    let (fs, name) = split(dir);
    let doc = bundle::load(&fs, &format!("{name}/craft.toml"), "craft").map_err(|e| anyhow!(e))?;
    let h = bundle::content_hash(&doc).map_err(|e| anyhow!(e))?;
    bundle::verify_craft(&fs, &name, &h, base_hash).map_err(|e| anyhow!(e))?;
    Ok(h)
}

/// RFC 3339 UTC timestamp of now, to the second.
pub fn now_utc() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() as i64;
    let (days, rem) = (secs.div_euclid(86400), secs.rem_euclid(86400));
    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn large_unsigned_integers_are_rejected_not_rounded() {
        let max = json!({"n": i64::MAX});
        assert!(matches!(to_soma(&max).unwrap(), V::Obj(_)));
        assert!(canonical(&max).is_ok());
        let big = json!({"n": u64::MAX});
        assert!(to_soma(&big).is_err());
        assert!(canonical(&big).is_err());
        assert!(content_hash(&big).is_err());
    }
}
