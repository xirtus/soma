// SPDX-License-Identifier: Apache-2.0
//! Wave 38: Rust `soma-core` v0.2 Organ, Crossover & Epigenetics Parity Suite.
//!
//! Verifies that the `no_std`-core `soma-core` crate natively opens, validates,
//! and BLAKE3-verifies:
//! 1. A `soma.craft/0.2` `kind = "organ"` craft with a GGUF v3 header,
//!    `router_trigger.vec`, `[runtime]`, `[organ]`, and `[ext.epigenetics]`.
//! 2. A `soma.craft/0.2` `provenance.method = "merge"` crossover craft with
//!    2 `provenance.parents` entries and valid v0.2 `lora-targets`.
//! 3. A `.soma` bundle mounting BOTH an organ craft and a `.handbook` directory
//!    with atomic epoch promotion and instant rollback (`epoch::rollback`).
//! 4. Rejection of a tampered organ GGUF byte and an organ craft missing
//!    `organ.weights` (both schema-level omission and `organ-weights` rule).

use soma_core::bundle::{content_hash, hash_bytes, open, verify_craft};
use soma_core::contract::{check, validate};
use soma_core::epoch::{history, journal, rollback};
use soma_core::handbook::{handbook_ref, load_handbooks};
use soma_core::host::Dir;
use soma_core::promote::{promote, propose, stage_craft, Change, Promotion};
use soma_core::toml as soma_toml;
use soma_core::value::Value;
use std::path::{Path, PathBuf};
use std::time::Instant;

const BASE_MODEL_ID: &str = "mlx-community/Qwen2.5-7B-Instruct-4bit";
const BASE_HASH: &str = "blake3:187caec50138ffb1062206e0a5e2e9d64de0e580a76b49fdba63e8924b793ed2";
const PARENT_A_HASH: &str = "blake3:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const PARENT_B_HASH: &str = "blake3:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
const SUITE_HASH: &str = "blake3:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";

/// Temporary directory cleaned up automatically on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("soma-megawave-parity-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn write(&self, rel: &str, bytes: &[u8]) {
        let full = self.0.join(rel);
        if let Some(parent) = full.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(full, bytes).unwrap();
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Minimal valid GGUF v3 binary payload (`GGUF` magic + version 3 LE + zero counts + body).
fn gguf_v3_bytes() -> Vec<u8> {
    let mut out = Vec::with_capacity(64);
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes()); // GGUF version 3
    out.extend_from_slice(&0u64.to_le_bytes()); // tensor_count = 0
    out.extend_from_slice(&0u64.to_le_bytes()); // metadata_kv_count = 0
    out.extend_from_slice(b"egm.struct_layout.weights.v3\0\0\0\0");
    out
}

/// Deterministic 8-dim float32 router trigger vector.
fn router_trigger_bytes() -> Vec<u8> {
    let mut out = Vec::with_capacity(32);
    for i in 0..8u32 {
        let val = (i as f32 + 1.0) / 8.0;
        out.extend_from_slice(&val.to_le_bytes());
    }
    out
}

/// Writes a complete, valid `soma.craft/0.2` organ craft into `root` and returns
/// `(parsed_craft_toml, content_hash)`.
fn build_organ_craft(root: &TempDir) -> (Value, String) {
    let gguf = gguf_v3_bytes();
    let trigger = router_trigger_bytes();
    let gguf_hash = hash_bytes(&gguf);
    let trigger_hash = hash_bytes(&trigger);

    root.write("organ/struct_layout.gguf", &gguf);
    root.write("router_trigger.vec", &trigger);

    let craft_toml = format!(
        r#"schema = "soma.craft/0.2"
name = "struct-layout-organ"
version = "0.2.0"
kind = "organ"
description = "EGM energy organ for C/Rust repr(C) struct layout verification"
license = "Apache-2.0"
created_at = "2026-12-07T03:50:00Z"

[base]
model_id = "{BASE_MODEL_ID}"
hash = "{BASE_HASH}"
quantization = "mlx-4bit"

[runtime]
id = "zebra-egm"
version = "0.2.0"

[organ]
name = "struct_layout"
format = "gguf"
architecture = "egm"
weights = "organ/struct_layout.gguf"
verifier = "repr_c_layout"
domains = ["systems", "abi"]

[organ.settle]
restarts = 4
steps = 32

[router]
domains = ["systems"]
keywords = ["repr(C)", "struct", "alignment", "offsetof"]
trigger_vec = "router_trigger.vec"
exclusive_group = "layout"

[[files]]
path = "organ/struct_layout.gguf"
size = {gguf_size}
hash = "{gguf_hash}"
role = "weights"

[[files]]
path = "router_trigger.vec"
size = {trigger_size}
hash = "{trigger_hash}"
role = "router_trigger"

[ext.epigenetics]
methylation_rate = 0.04
fitness_ema = 0.96
generation = 4
active_loci = ["repr_c", "packed_align"]
"#,
        gguf_size = gguf.len(),
        trigger_size = trigger.len(),
    );

    root.write("craft.toml", craft_toml.as_bytes());
    let doc = soma_toml::parse(&craft_toml).expect("valid TOML");
    let hash = content_hash(&doc).expect("content hash");
    (doc, hash)
}

#[test]
fn organ_craft_v02_validates_and_verifies() {
    let dir = TempDir::new("organ-v02");
    let (doc, hash) = build_organ_craft(&dir);

    // 1. Contract schema + v0.2 rules pass with zero issues.
    let (kind, issues) = check(&doc, false).expect("check organ craft");
    assert_eq!(kind, "craft");
    assert!(issues.is_empty(), "unexpected contract issues: {issues:?}");
    assert_eq!(validate(&doc, false).unwrap(), "craft");

    // 2. Full on-disk BLAKE3 verification passes.
    let fs = Dir::new(dir.path());
    let verified = verify_craft(&fs, ".", &hash, BASE_HASH).expect("verify organ craft");
    assert_eq!(content_hash(&verified).unwrap(), hash);

    // 3. Verify GGUF v3 header bytes on disk.
    let gguf_bytes = std::fs::read(dir.path().join("organ/struct_layout.gguf")).unwrap();
    assert_eq!(&gguf_bytes[..4], b"GGUF");
    assert_eq!(u32::from_le_bytes(gguf_bytes[4..8].try_into().unwrap()), 3);

    // 4. Verify [runtime], [organ], router_trigger, and [ext.epigenetics] metadata.
    assert_eq!(verified.at(&["kind"]).and_then(|v| v.str()), Some("organ"));
    assert_eq!(verified.at(&["runtime", "id"]).and_then(|v| v.str()), Some("zebra-egm"));
    assert_eq!(verified.at(&["organ", "name"]).and_then(|v| v.str()), Some("struct_layout"));
    assert_eq!(verified.at(&["organ", "format"]).and_then(|v| v.str()), Some("gguf"));
    assert_eq!(verified.at(&["organ", "architecture"]).and_then(|v| v.str()), Some("egm"));
    assert_eq!(verified.at(&["organ", "weights"]).and_then(|v| v.str()), Some("organ/struct_layout.gguf"));
    assert_eq!(verified.at(&["router", "trigger_vec"]).and_then(|v| v.str()), Some("router_trigger.vec"));
    assert_eq!(verified.at(&["ext", "epigenetics", "generation"]).and_then(|v| v.int()), Some(4));
    assert_eq!(verified.at(&["ext", "epigenetics", "methylation_rate"]).and_then(|v| v.num()), Some(0.04));
}

#[test]
fn crossover_merge_craft_v02_validates_and_verifies() {
    let dir = TempDir::new("crossover-merge-v02");
    let safetensors = b"{\"__metadata__\":{\"format\":\"mlx-lora\",\"merge\":\"slerp\"}}";
    let st_hash = hash_bytes(safetensors);
    dir.write("adapters/adapters.safetensors", safetensors);

    let craft_toml = format!(
        r#"schema = "soma.craft/0.2"
name = "rust-systems-crossover"
version = "0.3.0"
kind = "lora"
description = "SLERP crossover of rust-nostd and abi-verifier LoRA parents"
license = "Apache-2.0"
created_at = "2026-12-07T03:51:00Z"

[base]
model_id = "{BASE_MODEL_ID}"
hash = "{BASE_HASH}"
quantization = "mlx-4bit"

[adapter]
format = "mlx-lora"
rank = 16
alpha = 32.0
target_modules = [
  "self_attn.q_proj",
  "self_attn.k_proj",
  "self_attn.v_proj",
  "self_attn.o_proj",
  "mlp.gate_proj",
  "mlp.up_proj",
  "mlp.down_proj"
]
fused = false
scaling = "standard"

[provenance]
author = "soma-evo"
method = "merge"
tool = "soma-crossover 0.2.0"

[[provenance.parents]]
name = "rust-nostd"
version = "0.1.0"
hash = "{PARENT_A_HASH}"

[[provenance.parents]]
name = "abi-verifier"
version = "0.2.0"
hash = "{PARENT_B_HASH}"

[[files]]
path = "adapters/adapters.safetensors"
size = {st_size}
hash = "{st_hash}"
role = "weights"

[ext.epigenetics]
crossover_alpha = 0.5
generation = 5
"#,
        st_size = safetensors.len(),
    );

    dir.write("craft.toml", craft_toml.as_bytes());
    let doc = soma_toml::parse(&craft_toml).expect("valid TOML");
    let hash = content_hash(&doc).expect("content hash");

    // Valid merge craft passes schema + v0.2 rules + BLAKE3 file verification.
    let (kind, issues) = check(&doc, false).expect("check merge craft");
    assert_eq!(kind, "craft");
    assert!(issues.is_empty(), "unexpected issues: {issues:?}");
    assert_eq!(validate(&doc, false).unwrap(), "craft");

    let fs = Dir::new(dir.path());
    let verified = verify_craft(&fs, ".", &hash, BASE_HASH).expect("verify merge craft");
    assert_eq!(verified.at(&["provenance", "method"]).and_then(|v| v.str()), Some("merge"));
    assert_eq!(verified.at(&["provenance", "parents"]).and_then(|v| v.arr()).map(|a| a.len()), Some(2));

    // Negative parity checks: merge with < 2 parents violates `merge-parents`,
    // and targeting `lm_head` violates `lora-targets`.
    let bad_merge = craft_toml.replace(
        &format!(
            r#"[[provenance.parents]]
name = "abi-verifier"
version = "0.2.0"
hash = "{PARENT_B_HASH}""#
        ),
        "",
    );
    let bad_merge_doc = soma_toml::parse(&bad_merge).unwrap();
    let (_, merge_issues) = check(&bad_merge_doc, false).unwrap();
    assert!(
        merge_issues.iter().any(|i| i.rule == "merge-parents"),
        "expected merge-parents rule failure, got: {merge_issues:?}"
    );

    let bad_target = craft_toml.replace("mlp.down_proj", "lm_head");
    let bad_target_doc = soma_toml::parse(&bad_target).unwrap();
    let (_, target_issues) = check(&bad_target_doc, false).unwrap();
    assert!(
        target_issues.iter().any(|i| i.rule == "lora-targets"),
        "expected lora-targets rule failure, got: {target_issues:?}"
    );
}

#[test]
fn bundle_mounts_organ_and_handbook_with_atomic_promote_and_rollback() {
    let bundle_dir = TempDir::new("bundle-organ-handbook");
    let organ_src = TempDir::new("organ-src");
    let (organ_doc, organ_hash) = build_organ_craft(&organ_src);
    assert_eq!(validate(&organ_doc, false).unwrap(), "craft");

    // 1. Initialize epoch 0 in a fresh .soma bundle.
    let epoch0 = Value::Obj(vec![
        ("schema".into(), Value::Str("soma.epoch/0.1".into())),
        ("epoch".into(), Value::Int(0)),
        ("created_at".into(), Value::Str("2026-12-07T03:00:00Z".into())),
        ("reason".into(), Value::Str("bootstrap".into())),
        (
            "spine".into(),
            Value::Obj(vec![
                ("model_id".into(), Value::Str(BASE_MODEL_ID.into())),
                ("hash".into(), Value::Str(BASE_HASH.into())),
                ("quantization".into(), Value::Str("mlx-4bit".into())),
            ]),
        ),
    ]);
    let epoch0_hash = content_hash(&epoch0).unwrap();
    bundle_dir.write("epochs/epoch_0000.toml", soma_toml::write(&epoch0).unwrap().as_bytes());
    bundle_dir.write(
        "epochs/journal.jsonl",
        b"{\"action\":\"init\",\"reason\":\"bootstrap\",\"to\":0,\"ts\":\"2026-12-07T03:00:00Z\"}\n",
    );

    let manifest0 = Value::Obj(vec![
        ("schema".into(), Value::Str("soma.manifest/0.1".into())),
        ("bundle".into(), Value::Str("megawave-parity".into())),
        ("active_epoch".into(), Value::Int(0)),
        ("active_epoch_hash".into(), Value::Str(epoch0_hash.clone())),
        ("updated_at".into(), Value::Str("2026-12-07T03:00:00Z".into())),
    ]);
    bundle_dir.write("manifest.toml", soma_toml::write(&manifest0).unwrap().as_bytes());

    let fs = Dir::new(bundle_dir.path());
    let b0 = open(&fs).expect("open epoch 0");
    assert_eq!(b0.epoch, 0);
    assert_eq!(b0.epoch_hash, epoch0_hash);
    assert!(b0.crafts.is_empty());
    assert!(b0.handbooks.is_empty());

    // 2. Stage the v0.2 organ craft and add a .handbook directory.
    let (staged_doc, staged_path) = stage_craft(&fs, &Dir::new(organ_src.path()), ".").expect("stage organ craft");
    assert_eq!(content_hash(&staged_doc).unwrap(), organ_hash);

    bundle_dir.write(
        "handbooks/abi-layout.handbook/sysv.toml",
        b"pointer_size = 8\nmax_align = 16\n",
    );
    bundle_dir.write(
        "handbooks/abi-layout.handbook/rules.md",
        b"# repr(C) ABI Rules\nFields are aligned to their natural alignment.\n",
    );
    let hb_ref = handbook_ref(&fs, "abi-layout", "0.1.0", "handbooks/abi-layout.handbook").expect("handbook ref");

    // 3. Build a passing v0.2 receipt for the organ craft on the exact base hash.
    let receipt = Value::Obj(vec![
        ("schema".into(), Value::Str("soma.receipt/0.2".into())),
        ("issued_at".into(), Value::Str("2026-12-07T03:52:00Z".into())),
        (
            "subject".into(),
            Value::Obj(vec![
                ("kind".into(), Value::Str("craft".into())),
                ("name".into(), Value::Str("struct-layout-organ".into())),
                ("version".into(), Value::Str("0.2.0".into())),
                ("hash".into(), Value::Str(organ_hash.clone())),
            ]),
        ),
        (
            "base".into(),
            Value::Obj(vec![
                ("model_id".into(), Value::Str(BASE_MODEL_ID.into())),
                ("hash".into(), Value::Str(BASE_HASH.into())),
            ]),
        ),
        (
            "suite".into(),
            Value::Obj(vec![
                ("id".into(), Value::Str("repr-c-layout".into())),
                ("version".into(), Value::Str("1.0.0".into())),
                ("hash".into(), Value::Str(SUITE_HASH.into())),
                ("visibility".into(), Value::Str("public".into())),
            ]),
        ),
        (
            "attestation".into(),
            Value::Obj(vec![
                ("level".into(), Value::Str("self".into())),
                ("verifier_id".into(), Value::Str("rust-parity-verifier".into())),
            ]),
        ),
        (
            "results".into(),
            Value::Obj(vec![
                ("primary_metric".into(), Value::Str("pass_rate".into())),
                ("baseline".into(), Value::Obj(vec![("pass_rate".into(), Value::Float(0.72))])),
                ("candidate".into(), Value::Obj(vec![("pass_rate".into(), Value::Float(0.95))])),
            ]),
        ),
        (
            "gate".into(),
            Value::Obj(vec![
                ("passed".into(), Value::Bool(true)),
                (
                    "policy".into(),
                    Value::Obj(vec![
                        ("min_delta".into(), Value::Float(0.05)),
                        ("max_regression".into(), Value::Float(0.01)),
                    ]),
                ),
            ]),
        ),
    ]);
    assert_eq!(validate(&receipt, false).unwrap(), "receipt");

    // 4. Propose and atomically promote epoch 1 mounting BOTH the organ craft and handbook.
    let craft_ref = Value::Obj(vec![
        ("name".into(), Value::Str("struct-layout-organ".into())),
        ("version".into(), Value::Str("0.2.0".into())),
        ("hash".into(), Value::Str(organ_hash.clone())),
        ("mount".into(), Value::Str("on_demand".into())),
    ]);
    let candidate = propose(
        &fs,
        &Change {
            add_crafts: &[craft_ref],
            add_handbooks: &[hb_ref],
            reason: "mount struct-layout organ and abi-layout handbook",
            ..Default::default()
        },
        "2026-12-07T03:52:10Z",
    )
    .expect("propose epoch 1");

    let promoted = promote(
        &fs,
        &candidate,
        &Promotion {
            receipts: &[receipt],
            staged: &[staged_path.as_str()],
            require_receipt: true,
            scores: None,
        },
        "2026-12-07T03:52:11Z",
    )
    .expect("promote epoch 1");
    assert_eq!(promoted.get("epoch").and_then(|v| v.int()), Some(1));

    // 5. Open and verify epoch 1 in full (BLAKE3 hashes, organ craft, receipt, handbook).
    let b1 = open(&fs).expect("open promoted epoch 1");
    assert_eq!(b1.epoch, 1);
    assert_eq!(b1.previous_epoch, Some(0));
    assert_eq!(b1.crafts.len(), 1);
    let c = &b1.crafts[0];
    assert_eq!(c.name, "struct-layout-organ");
    assert_eq!(c.kind, "organ");
    assert_eq!(c.hash, organ_hash);
    assert_eq!(c.weights, vec!["organ/struct_layout.gguf"]);
    assert_eq!(c.receipts.len(), 1);
    assert!(c.receipts[0].verified.is_ok());
    assert!(c.receipts[0].gate_passed);

    assert_eq!(b1.handbooks.len(), 1);
    assert_eq!(b1.handbooks[0].0, "abi-layout");
    let hbs = load_handbooks(&fs, &b1).expect("load handbooks");
    assert_eq!(hbs.len(), 1);
    assert_eq!(hbs[0].get("sysv.pointer_size").and_then(|v| v.int()), Some(8));
    assert!(!hbs[0].search("alignment", 5).is_empty());

    let hist = history(&fs).expect("epoch history");
    assert_eq!(hist.live, 1);
    assert!(hist.live_ok);
    assert!(hist.epochs.iter().all(|e| e.chain_ok));

    // 6. Atomic rollback back to epoch 0 via `epoch::rollback`.
    let t0 = Instant::now();
    let rolled = rollback(&fs, "2026-12-07T03:52:12Z", "verify atomic rollback").expect("rollback to epoch 0");
    let elapsed = t0.elapsed();
    assert_eq!(rolled.epoch, 0);
    assert_eq!(rolled.epoch_hash, epoch0_hash);
    assert_eq!(rolled.previous_epoch, Some(1));
    assert!(elapsed.as_secs() < 2, "rollback should be instantaneous, took {elapsed:?}");

    // Re-open confirms live epoch is 0 and journal recorded init -> promote -> rollback.
    let reopened = open(&fs).expect("re-open after rollback");
    assert_eq!(reopened.epoch, 0);
    assert!(reopened.crafts.is_empty());
    assert!(reopened.handbooks.is_empty());

    let j = journal(&fs).expect("read journal");
    let actions: Vec<&str> = j.iter().map(|e| e.action.as_str()).collect();
    assert_eq!(actions, vec!["init", "promote", "rollback"]);
    assert_eq!(j[2].from, Some(1));
    assert_eq!(j[2].to, 0);
}

#[test]
fn rejects_tampered_organ_gguf_and_missing_organ_weights() {
    // A. Tampered organ craft: modifying a single byte of organ/struct_layout.gguf fails BLAKE3 verification.
    let dir = TempDir::new("tampered-organ");
    let (_, hash) = build_organ_craft(&dir);
    let gguf_path = dir.path().join("organ/struct_layout.gguf");
    let mut bytes = std::fs::read(&gguf_path).unwrap();
    bytes[12] ^= 0xff;
    std::fs::write(&gguf_path, &bytes).unwrap();

    let fs = Dir::new(dir.path());
    let err = verify_craft(&fs, ".", &hash, BASE_HASH).expect_err("tampered GGUF must fail");
    assert!(
        err.contains("content does not match craft.toml"),
        "expected BLAKE3 mismatch error, got: {err}"
    );

    // B. Organ craft missing `organ.weights` field fails v0.2 schema validation.
    let missing_weights_toml = format!(
        r#"schema = "soma.craft/0.2"
name = "broken-organ"
version = "0.2.0"
kind = "organ"
license = "Apache-2.0"

[base]
model_id = "{BASE_MODEL_ID}"
hash = "{BASE_HASH}"

[runtime]
id = "zebra-egm"
version = "0.2.0"

[organ]
name = "struct_layout"
format = "gguf"
architecture = "egm"
verifier = "repr_c_layout"

[[files]]
path = "organ/struct_layout.gguf"
size = 48
hash = "{PARENT_A_HASH}"
role = "weights"
"#
    );
    let missing_doc = soma_toml::parse(&missing_weights_toml).unwrap();
    let (_, missing_issues) = check(&missing_doc, false).unwrap();
    assert!(
        !missing_issues.is_empty() && missing_issues.iter().all(|i| i.rule == "schema"),
        "expected schema failure for missing organ.weights, got: {missing_issues:?}"
    );
    assert!(validate(&missing_doc, false).is_err());

    // C. Organ craft whose `organ.weights` is not declared in `files` fails `organ-weights` rule.
    let undeclared_weights_toml = missing_weights_toml.replace(
        "verifier = \"repr_c_layout\"",
        "weights = \"organ/missing.gguf\"\nverifier = \"repr_c_layout\"",
    );
    let undeclared_doc = soma_toml::parse(&undeclared_weights_toml).unwrap();
    let (_, rule_issues) = check(&undeclared_doc, false).unwrap();
    assert!(
        rule_issues.iter().any(|i| i.rule == "organ-weights"),
        "expected organ-weights rule failure, got: {rule_issues:?}"
    );
}
