// SPDX-License-Identifier: Apache-2.0
//! Soma Contract v1.0 lineage validation, deterministic Merkle root, and v1.0
//! content hashing (`no_std` + `alloc`, zero external dependencies).

use crate::bundle::{content_hash, hash_bytes, is_hash};
use crate::value::Value;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

/// Schema identifier for Soma v1.0 lineage documents.
pub const LINEAGE_SCHEMA_V1: &str = "soma.lineage/1.0";

/// Content hash of a v1.0 document: drops top-level `"signature"` if present,
/// serializes to RFC 8785 canonical JSON, and BLAKE3-hashes to `"blake3:<64-hex>"`.
///
/// Byte-for-byte identical to Python `soma_contract.v1_types.canonical_hash_v1`.
pub fn content_hash_v1(doc: &Value) -> Result<String, String> {
    content_hash(doc)
}

/// Deterministic BLAKE3 digest over the RFC 8785 canonical JSON of
/// `{bundle, spine_hash, active_epoch, epochs, crafts}`.
///
/// Drops `merkle_root`, `signature`, `schema`, and any optional metadata so Rust
/// `soma-core` and Python `soma_contract.v1_types.compute_lineage_merkle_root`
/// produce the exact same `"blake3:<64-hex>"` digest.
pub fn compute_merkle_root(doc: &Value) -> Result<String, String> {
    if doc.obj().is_none() {
        return Err("invalid lineage: document must be a JSON object".into());
    }
    const REQUIRED: [&str; 5] = ["bundle", "spine_hash", "active_epoch", "epochs", "crafts"];
    let mut missing: Vec<&str> = Vec::new();
    for key in REQUIRED {
        if doc.get(key).is_none() {
            missing.push(key);
        }
    }
    if !missing.is_empty() {
        return Err(format!(
            "lineage document missing required merkle payload fields: {}",
            missing.join(", ")
        ));
    }

    let payload = Value::Obj(vec![
        ("bundle".into(), doc.get("bundle").unwrap().clone()),
        ("spine_hash".into(), doc.get("spine_hash").unwrap().clone()),
        ("active_epoch".into(), doc.get("active_epoch").unwrap().clone()),
        ("epochs".into(), doc.get("epochs").unwrap().clone()),
        ("crafts".into(), doc.get("crafts").unwrap().clone()),
    ]);
    let canonical = payload.canonical()?;
    Ok(hash_bytes(canonical.as_bytes()))
}

struct EpochEntry<'a> {
    hash: &'a str,
    parent: Option<i64>,
    parent_hash: Option<&'a str>,
}

fn is_identifier(s: &str) -> bool {
    let bytes = s.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= 64
        && matches!(bytes[0], b'a'..=b'z' | b'0'..=b'9')
        && bytes
            .iter()
            .all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'.' | b'_' | b'-'))
}

fn dfs_craft<'a>(
    node: &'a str,
    craft_parents: &BTreeMap<&'a str, Vec<&'a str>>,
    color: &mut BTreeMap<&'a str, u8>,
) -> Result<(), String> {
    color.insert(node, 1);
    if let Some(parents) = craft_parents.get(node) {
        for &parent_h in parents {
            let state = color.get(parent_h).copied().unwrap_or(0);
            if state == 1 {
                return Err(format!(
                    "invalid lineage: cycle detected in craft ancestry involving {parent_h}"
                ));
            }
            if state == 0 && craft_parents.contains_key(parent_h) {
                dfs_craft(parent_h, craft_parents, color)?;
            }
        }
    }
    color.insert(node, 2);
    Ok(())
}

/// Parses and validates a `soma.lineage/1.0` JSON [`Value`] document fail-closed.
///
/// Checks:
/// 1. `schema == "soma.lineage/1.0"`
/// 2. Required fields (`bundle`, `spine_hash`, `active_epoch`, `epochs`, `crafts`, `merkle_root`)
///    and their types/formats
/// 3. Epoch uniqueness, `active_epoch` membership, `parent`/`parent_hash` consistency & linkage
/// 4. Epoch ancestry acyclicity
/// 5. Craft hash uniqueness and craft ancestry acyclicity
/// 6. Exact `merkle_root` match against [`compute_merkle_root`]
pub fn validate_lineage(doc: &Value) -> Result<(), String> {
    if doc.obj().is_none() {
        return Err("invalid lineage: document must be a JSON object".into());
    }

    // 1. Schema version
    match doc.get("schema").and_then(Value::str) {
        Some(s) if s == LINEAGE_SCHEMA_V1 => {}
        Some(s) => {
            return Err(format!(
                "invalid lineage: bad schema version {s:?} (expected {LINEAGE_SCHEMA_V1:?})"
            ));
        }
        None => {
            return Err(format!(
                "invalid lineage: missing or non-string schema (expected {LINEAGE_SCHEMA_V1:?})"
            ));
        }
    }

    // 2. Required top-level fields
    let bundle = doc
        .get("bundle")
        .and_then(Value::str)
        .ok_or_else(|| String::from("invalid lineage: missing or non-string bundle"))?;
    if !is_identifier(bundle) {
        return Err(format!("invalid lineage: invalid bundle identifier {bundle:?}"));
    }

    let spine_hash = doc
        .get("spine_hash")
        .and_then(Value::str)
        .ok_or_else(|| String::from("invalid lineage: missing or non-string spine_hash"))?;
    if !is_hash(spine_hash) {
        return Err(format!("invalid lineage: spine_hash is not a blake3 hash: {spine_hash:?}"));
    }

    let active_epoch = doc
        .get("active_epoch")
        .and_then(Value::int)
        .filter(|&n| n >= 0)
        .ok_or_else(|| String::from("invalid lineage: missing or invalid active_epoch"))?;

    let epochs = doc
        .get("epochs")
        .and_then(Value::arr)
        .ok_or_else(|| String::from("invalid lineage: missing or non-array epochs"))?;

    let crafts = doc
        .get("crafts")
        .and_then(Value::arr)
        .ok_or_else(|| String::from("invalid lineage: missing or non-array crafts"))?;

    let merkle_root = doc
        .get("merkle_root")
        .and_then(Value::str)
        .ok_or_else(|| String::from("invalid lineage: missing or non-string merkle_root"))?;
    if !is_hash(merkle_root) {
        return Err(format!(
            "invalid lineage: merkle_root is not a blake3 hash: {merkle_root:?}"
        ));
    }

    // 3. Parse epochs and check uniqueness
    let mut epoch_by_num: BTreeMap<i64, EpochEntry<'_>> = BTreeMap::new();
    for (idx, entry) in epochs.iter().enumerate() {
        if entry.obj().is_none() {
            return Err(format!("invalid lineage: epochs[{idx}] must be an object"));
        }
        let num = entry
            .get("epoch")
            .and_then(Value::int)
            .filter(|&n| n >= 0)
            .ok_or_else(|| format!("invalid lineage: epochs[{idx}].epoch must be a non-negative integer"))?;
        let hash = entry
            .get("hash")
            .and_then(Value::str)
            .filter(|h| is_hash(h))
            .ok_or_else(|| format!("invalid lineage: epochs[{idx}].hash must be a blake3 hash"))?;

        let parent = match entry.get("parent") {
            None | Some(Value::Null) => None,
            Some(Value::Int(p)) if *p >= 0 => Some(*p),
            Some(_) => {
                return Err(format!(
                    "invalid lineage: epoch {num} parent must be a non-negative integer or null"
                ));
            }
        };

        let parent_hash = match entry.get("parent_hash") {
            None | Some(Value::Null) => None,
            Some(Value::Str(h)) if is_hash(h) => Some(h.as_str()),
            Some(_) => {
                return Err(format!(
                    "invalid lineage: epoch {num} parent_hash must be a blake3 hash or null"
                ));
            }
        };

        if epoch_by_num
            .insert(num, EpochEntry { hash, parent, parent_hash })
            .is_some()
        {
            return Err(format!("invalid lineage: duplicate epoch {num}"));
        }
    }

    if !epochs.is_empty() && !epoch_by_num.contains_key(&active_epoch) {
        return Err(format!(
            "invalid lineage: active_epoch {active_epoch} not present in epochs"
        ));
    }

    // 4. Verify parent/parent_hash presence, self-loops, parent existence, and parent_hash linkage
    for (&num, entry) in &epoch_by_num {
        if entry.parent.is_some() != entry.parent_hash.is_some() {
            return Err(format!(
                "invalid lineage: epoch {num} must set both parent and parent_hash or neither"
            ));
        }
        if let (Some(parent_num), Some(parent_hash)) = (entry.parent, entry.parent_hash) {
            if parent_num == num {
                return Err(format!(
                    "invalid lineage: cycle detected at epoch {num} (self-parent)"
                ));
            }
            let parent_entry = epoch_by_num.get(&parent_num).ok_or_else(|| {
                format!("invalid lineage: epoch {num} references missing parent epoch {parent_num}")
            })?;
            if parent_hash != parent_entry.hash {
                return Err(format!(
                    "invalid lineage: epoch {num} parent_hash {parent_hash} != epoch {parent_num} hash {}",
                    parent_entry.hash
                ));
            }
        }
    }

    // 5. Verify epoch parent graph is acyclic
    for &start in epoch_by_num.keys() {
        let mut visited: BTreeSet<i64> = BTreeSet::new();
        let mut cur = Some(start);
        while let Some(c) = cur {
            if !visited.insert(c) {
                return Err(format!(
                    "invalid lineage: cycle detected in epoch ancestry involving epoch {c}"
                ));
            }
            cur = epoch_by_num.get(&c).and_then(|e| e.parent);
        }
    }

    // 6. Verify craft graph has unique hashes and is acyclic
    let mut craft_parents: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (idx, craft) in crafts.iter().enumerate() {
        if craft.obj().is_none() {
            return Err(format!("invalid lineage: crafts[{idx}] must be an object"));
        }
        let name = craft
            .get("name")
            .and_then(Value::str)
            .ok_or_else(|| format!("invalid lineage: crafts[{idx}].name must be a string"))?;
        if !is_identifier(name) {
            return Err(format!("invalid lineage: crafts[{idx}].name is invalid: {name:?}"));
        }
        let version = craft
            .get("version")
            .and_then(Value::str)
            .ok_or_else(|| format!("invalid lineage: crafts[{idx}].version must be a string"))?;
        if version.is_empty() {
            return Err(format!("invalid lineage: crafts[{idx}].version must not be empty"));
        }
        let hash = craft
            .get("hash")
            .and_then(Value::str)
            .filter(|h| is_hash(h))
            .ok_or_else(|| format!("invalid lineage: crafts[{idx}].hash must be a blake3 hash"))?;
        let parents_arr = craft
            .get("parents")
            .and_then(Value::arr)
            .ok_or_else(|| format!("invalid lineage: crafts[{idx}].parents must be an array"))?;

        let mut parents: Vec<&str> = Vec::with_capacity(parents_arr.len());
        for (pidx, p) in parents_arr.iter().enumerate() {
            let ph = p
                .str()
                .filter(|h| is_hash(h))
                .ok_or_else(|| {
                    format!("invalid lineage: crafts[{idx}].parents[{pidx}] must be a blake3 hash")
                })?;
            parents.push(ph);
        }

        if craft_parents.insert(hash, parents).is_some() {
            return Err(format!("invalid lineage: duplicate craft hash {hash}"));
        }
    }

    let mut color: BTreeMap<&str, u8> = BTreeMap::new();
    for &ch in craft_parents.keys() {
        if color.get(ch).copied().unwrap_or(0) == 0 {
            dfs_craft(ch, &craft_parents, &mut color)?;
        }
    }

    // 7. Verify deterministic Merkle root
    let expected_root = compute_merkle_root(doc)?;
    if merkle_root != expected_root {
        return Err(format!(
            "invalid lineage: merkle_root {merkle_root} != computed {expected_root}"
        ));
    }

    Ok(())
}
