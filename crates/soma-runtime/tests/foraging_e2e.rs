// SPDX-License-Identifier: Apache-2.0
//! End-to-end verification tests for the autonomous foraging gate:
//! `PolicyGate` -> `ReviewQueue` -> `soma-review` CLI -> atomic epoch promotion
//! & `CraftPager` `< 1 ms` rollback.

use soma_core::blake3;
use soma_core::bundle::{content_hash, hash_string, open as open_bundle};
use soma_core::host::Dir;
use soma_core::policy::{
    ApprovalTier, CapsuleMetadata, CuriosityTicket, MutationScope, PolicyGate, SimVerdict,
    SourceTier, VerifierKind,
};
use soma_core::toml::parse as parse_core_toml;
use soma_runtime::pager::CraftPager;
use soma_runtime::review_queue::{ReviewQueue, SimRefutationRecord, StagedProvenance};
use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::Instant;
use tempfile::TempDir;
use toml::Value as TomlValue;

fn init_epoch_zero_bundle(root: &Path) {
    let epochs_dir = root.join("epochs");
    fs::create_dir_all(&epochs_dir).expect("create epochs dir");

    let spine_hash = format!("blake3:{:064x}", 0x11u8);
    let epoch_zero_toml = format!(
        "schema = \"soma.epoch/0.1\"\n\
         epoch = 0\n\
         created_at = \"2026-12-07T00:00:00Z\"\n\
         reason = \"genesis: base only\"\n\n\
         [spine]\n\
         model_id = \"soma/test-spine\"\n\
         hash = \"{spine_hash}\"\n"
    );
    let epoch_zero_path = epochs_dir.join("epoch_0000.toml");
    fs::write(&epoch_zero_path, &epoch_zero_toml).expect("write epoch_0000.toml");

    let parsed_epoch = parse_core_toml(&epoch_zero_toml).expect("parse epoch_0000");
    let epoch_zero_hash = content_hash(&parsed_epoch).expect("hash epoch_0000");

    let manifest_toml = format!(
        "schema = \"soma.manifest/0.1\"\n\
         bundle = \"foraging-e2e\"\n\
         active_epoch = 0\n\
         active_epoch_hash = \"{epoch_zero_hash}\"\n\
         updated_at = \"2026-12-07T00:00:00Z\"\n"
    );
    fs::write(root.join("manifest.toml"), manifest_toml).expect("write manifest.toml");
}

fn read_active_epoch_num(root: &Path) -> i64 {
    let raw = fs::read_to_string(root.join("manifest.toml")).expect("read manifest.toml");
    let doc: TomlValue = toml::from_str(&raw).expect("parse manifest.toml");
    doc.get("active_epoch")
        .and_then(|v| v.as_integer())
        .expect("manifest.toml missing active_epoch")
}

fn digest_of(s: &str) -> String {
    hash_string(&blake3::hash(s.as_bytes()))
}

#[test]
fn foraging_policy_review_queue_and_tamper_fail_closed_e2e() {
    let tmp = TempDir::new().expect("create tempdir");
    let root = tmp.path();
    init_epoch_zero_bundle(root);

    let pager = CraftPager::open(root, 4).expect("open CraftPager at epoch_0000");
    assert_eq!(pager.active_epoch().epoch_id, "epoch_0000");
    assert_eq!(
        open_bundle(&Dir::new(root)).expect("open soma-core bundle").epoch,
        0
    );

    let gate = PolicyGate::new();
    let queue = ReviewQueue::new(root);

    // -------------------------------------------------------------------------
    // 1. Ticket #1: AutoPromote (unknown Rust struct layout from docs.rs,
    //    CargoTest passed, Egm16Kb, zero SIM regression) -> epoch_0001
    // -------------------------------------------------------------------------
    let ticket1 = CuriosityTicket::new(
        SourceTier::Tier2EgmUnsettled,
        0.84,
        digest_of("subgraph:rust-repr-c-layout"),
        "layout-mismatch: #[repr(C)] padding invariant".to_string(),
        "epoch_0000".to_string(),
        vec!["rust".to_string(), "docs.rs".to_string()],
        VerifierKind::CargoTest,
    );
    assert!(gate.should_forage(&ticket1));

    let capsule1_json = serde_json::json!({
        "schema": "soma.capsule/0.1",
        "capsule_id": "rust-repr-c-layout-001",
        "scope": "Egm16Kb",
        "fact": "#[repr(C)] fields align to max field alignment without reordering"
    })
    .to_string();
    let meta1 = CapsuleMetadata {
        capsule_hash: digest_of(&capsule1_json),
        source_domain: "docs.rs".to_string(),
        mutation_scope: MutationScope::Egm16Kb,
        verifier_kind: VerifierKind::CargoTest,
        verifier_passed: true,
        compute_minutes: 4,
        sanitization_clean: true,
    };
    let sim1 = SimVerdict {
        locked_split_delta_bps: 18,
        max_regression_bps: 0,
        passed: true,
    };
    let prov1 = StagedProvenance {
        source_urls: vec!["https://docs.rs/nomicon/repr-c".to_string()],
        sandbox_log: "cargo test layout_repr_c ... ok (3 passed, 0 failed)".to_string(),
        sanitization_clean: true,
        stripped_lines: 0,
        blast_radius: "Egm16Kb (isolated 16KB organ delta)".to_string(),
    };

    let outcome1 = queue
        .route_candidate(
            &gate,
            &ticket1,
            &meta1,
            &sim1,
            &capsule1_json,
            &prov1,
            "### Diff Summary\n- Add #[repr(C)] alignment invariant to EGM-16KB slot 42.\n",
        )
        .expect("route auto-promote candidate");

    assert_eq!(outcome1.decision.tier, ApprovalTier::AutoPromote);
    assert_eq!(outcome1.promoted_epoch.as_deref(), Some("epoch_0001"));
    assert!(outcome1.staged_dir.is_none());
    assert_eq!(read_active_epoch_num(root), 1);
    assert!(root.join("epochs/epoch_0001.toml").is_file());

    let report_after_1 = fs::read_to_string(root.join("REPORT.md")).expect("read REPORT.md");
    assert!(report_after_1.contains("epoch_0001"));
    assert!(report_after_1.contains(&meta1.capsule_hash));
    assert!(report_after_1.contains("AutoPromote"));

    assert!(pager.reload_if_changed().expect("pager reload epoch_0001"));
    assert_eq!(pager.active_epoch().epoch_id, "epoch_0001");
    assert_eq!(
        open_bundle(&Dir::new(root))
            .expect("validate epoch_0001 bundle")
            .epoch,
        1
    );

    // -------------------------------------------------------------------------
    // 2. Ticket #2: Subjective/unverified source -> parked in pending_approval/
    //    -> list_staged() shows it -> approve_staged() promotes to epoch_0002
    // -------------------------------------------------------------------------
    let ticket2 = CuriosityTicket::new(
        SourceTier::Tier3TensionSpike,
        0.67,
        digest_of("subgraph:subjective-style-heuristic"),
        "style-heuristic: subjective-comment-density".to_string(),
        "epoch_0001".to_string(),
        vec!["style".to_string()],
        VerifierKind::SubjectiveText,
    );
    let capsule2_json = serde_json::json!({
        "schema": "soma.capsule/0.1",
        "capsule_id": "subjective-heuristic-002",
        "scope": "CraftCapsule",
        "fact": "Prefer concise module headers for readability"
    })
    .to_string();
    let meta2 = CapsuleMetadata {
        capsule_hash: digest_of(&capsule2_json),
        source_domain: "forum.unverified.example".to_string(),
        mutation_scope: MutationScope::CraftCapsule,
        verifier_kind: VerifierKind::SubjectiveText,
        verifier_passed: true,
        compute_minutes: 3,
        sanitization_clean: true,
    };
    let sim2 = SimVerdict {
        locked_split_delta_bps: 4,
        max_regression_bps: 0,
        passed: true,
    };
    let prov2 = StagedProvenance {
        source_urls: vec!["https://forum.unverified.example/thread/99".to_string()],
        sandbox_log: "subjective heuristic lint check completed".to_string(),
        sanitization_clean: true,
        stripped_lines: 2,
        blast_radius: "CraftCapsule (single craft metadata)".to_string(),
    };

    let outcome2 = queue
        .route_candidate(
            &gate,
            &ticket2,
            &meta2,
            &sim2,
            &capsule2_json,
            &prov2,
            "### Diff Summary\n- Add subjective documentation heuristic.\n",
        )
        .expect("route human-signoff candidate");

    assert_eq!(outcome2.decision.tier, ApprovalTier::RequireHumanSignoff);
    assert!(outcome2.promoted_epoch.is_none());
    let staged2 = outcome2.staged_dir.expect("staged dir for ticket #2");
    assert!(staged2
        .parent()
        .is_some_and(|p| p.ends_with("staging/pending_approval")));
    for fname in [
        "capsule.json",
        "sim_verdict.json",
        "provenance.json",
        "diff_summary.md",
    ] {
        assert!(staged2.join(fname).is_file(), "missing {fname}");
    }

    let listed = queue.list_staged().expect("list_staged");
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].capsule_hash, meta2.capsule_hash);
    assert_eq!(listed[0].queue, "pending_approval");
    assert_eq!(listed[0].source_urls, prov2.source_urls);
    assert_eq!(listed[0].sim_delta_bps, 4);
    assert_eq!(listed[0].blast_radius, prov2.blast_radius);

    let inspected = queue
        .inspect_staged(&meta2.capsule_hash)
        .expect("inspect_staged");
    assert!(inspected.contains("VERIFIED"));
    assert!(inspected.contains("subjective documentation heuristic"));
    assert!(inspected.contains("https://forum.unverified.example/thread/99"));

    let promoted2 = queue
        .approve_staged(&meta2.capsule_hash)
        .expect("approve_staged promotes to epoch_0002");
    assert_eq!(promoted2, "epoch_0002");
    assert!(!staged2.exists(), "staged dir must be removed after approval");
    assert_eq!(read_active_epoch_num(root), 2);
    assert!(root.join("epochs/epoch_0002.toml").is_file());

    let report_after_2 = fs::read_to_string(root.join("REPORT.md")).expect("read REPORT.md");
    assert!(report_after_2.contains("epoch_0002"));
    assert!(report_after_2.contains(&meta2.capsule_hash));
    assert!(report_after_2.contains("HumanApproved"));

    assert!(pager.reload_if_changed().expect("pager reload epoch_0002"));
    assert_eq!(pager.active_epoch().epoch_id, "epoch_0002");
    assert_eq!(
        open_bundle(&Dir::new(root))
            .expect("validate epoch_0002 bundle")
            .epoch,
        2
    );

    // Rollback must persist atomically to manifest.toml (surviving reload/restart).
    let rb_t0 = Instant::now();
    let rolled = pager.rollback_epoch().expect("rollback to epoch_0001");
    let rb_elapsed = rb_t0.elapsed();
    assert_eq!(rolled.epoch_id, "epoch_0001");
    assert!(
        rb_elapsed.as_millis() < 100,
        "persisted rollback took {:?}",
        rb_elapsed
    );
    assert_eq!(read_active_epoch_num(root), 1);
    assert!(!pager.reload_if_changed().expect("post-rollback reload check"));
    assert_eq!(pager.active_epoch().epoch_id, "epoch_0001");

    // -------------------------------------------------------------------------
    // 3. Ticket #3: Parked -> reject_staged() writes sim_refutations.jsonl
    //    and removes staged dir from queue
    // -------------------------------------------------------------------------
    let ticket3 = CuriosityTicket::new(
        SourceTier::Tier1JepaSurprise,
        0.91,
        digest_of("subgraph:unverified-pointer-guess"),
        "panic:null-deref-hypothesis".to_string(),
        "epoch_0002".to_string(),
        vec!["ffi".to_string()],
        VerifierKind::CargoTest,
    );
    let capsule3_json = serde_json::json!({
        "schema": "soma.capsule/0.1",
        "capsule_id": "bad-ffi-hypothesis-003",
        "fact": "unverified pointer cast rule"
    })
    .to_string();
    let meta3 = CapsuleMetadata {
        capsule_hash: digest_of(&capsule3_json),
        source_domain: "blog.random.invalid".to_string(),
        mutation_scope: MutationScope::CraftCapsule,
        verifier_kind: VerifierKind::CargoTest,
        verifier_passed: false,
        compute_minutes: 6,
        sanitization_clean: true,
    };
    let sim3 = SimVerdict {
        locked_split_delta_bps: -25,
        max_regression_bps: 25,
        passed: false,
    };
    let prov3 = StagedProvenance {
        source_urls: vec!["https://blog.random.invalid/ffi-hack".to_string()],
        sandbox_log: "cargo test failed with SIGSEGV".to_string(),
        sanitization_clean: true,
        stripped_lines: 0,
        blast_radius: "CraftCapsule".to_string(),
    };

    let outcome3 = queue
        .route_candidate(
            &gate,
            &ticket3,
            &meta3,
            &sim3,
            &capsule3_json,
            &prov3,
            "### Diff Summary\n- Rejectable FFI guess.\n",
        )
        .expect("route rejectable candidate");
    assert_eq!(outcome3.decision.tier, ApprovalTier::RequireHumanSignoff);
    let staged3 = outcome3.staged_dir.expect("staged dir for ticket #3");
    assert!(staged3.exists());

    queue
        .reject_staged(&meta3.capsule_hash, "SIM regressed -25 bps and verifier failed")
        .expect("reject_staged");

    assert!(!staged3.exists(), "rejected dir must be removed");
    assert!(queue.list_staged().expect("list_staged empty").is_empty());

    let refutations_raw =
        fs::read_to_string(root.join("sim_refutations.jsonl")).expect("read sim_refutations.jsonl");
    let ref_lines: Vec<&str> = refutations_raw.lines().collect();
    assert_eq!(ref_lines.len(), 1);
    let ref_rec: SimRefutationRecord =
        serde_json::from_str(ref_lines[0]).expect("parse SimRefutationRecord");
    assert_eq!(ref_rec.capsule_hash, meta3.capsule_hash);
    assert_eq!(ref_rec.ticket_id, ticket3.ticket_id);
    assert_eq!(ref_rec.subgraph_hash, ticket3.subgraph_hash);
    assert_eq!(ref_rec.failure_signature, ticket3.failure_signature);
    assert_eq!(
        ref_rec.rejection_reason,
        "SIM regressed -25 bps and verifier failed"
    );

    // -------------------------------------------------------------------------
    // 4. Tampered capsule.json in pending_approval/ is rejected fail-closed
    // -------------------------------------------------------------------------
    let ticket4 = CuriosityTicket::new(
        SourceTier::Tier2EgmUnsettled,
        0.75,
        digest_of("subgraph:tamper-target"),
        "tamper-check".to_string(),
        "epoch_0002".to_string(),
        vec!["handbook".to_string()],
        VerifierKind::CargoTest,
    );
    let capsule4_json = serde_json::json!({
        "schema": "soma.capsule/0.1",
        "capsule_id": "tamper-target-004",
        "fact": "original verified axiom candidate"
    })
    .to_string();
    let meta4 = CapsuleMetadata {
        capsule_hash: digest_of(&capsule4_json),
        source_domain: "docs.rs".to_string(),
        mutation_scope: MutationScope::HandbookAxioms,
        verifier_kind: VerifierKind::CargoTest,
        verifier_passed: true,
        compute_minutes: 2,
        sanitization_clean: true,
    };
    let sim4 = SimVerdict {
        locked_split_delta_bps: 10,
        max_regression_bps: 0,
        passed: true,
    };
    let prov4 = StagedProvenance {
        source_urls: vec!["https://docs.rs/soma/axioms".to_string()],
        sandbox_log: "cargo test ... ok".to_string(),
        sanitization_clean: true,
        stripped_lines: 0,
        blast_radius: "HandbookAxioms".to_string(),
    };

    let outcome4 = queue
        .route_candidate(
            &gate,
            &ticket4,
            &meta4,
            &sim4,
            &capsule4_json,
            &prov4,
            "### Diff Summary\n- Axiom update.\n",
        )
        .expect("route tamper candidate");
    let staged4 = outcome4.staged_dir.expect("staged dir for ticket #4");

    // Simulate post-staging tampering of capsule.json on disk.
    fs::write(
        staged4.join("capsule.json"),
        r#"{"schema":"soma.capsule/0.1","capsule_id":"tamper-target-004","fact":"TAMPERED PAYLOAD"}"#,
    )
    .expect("tamper capsule.json");

    let inspect_tampered = queue
        .inspect_staged(&meta4.capsule_hash)
        .expect("inspect tampered staged dir");
    assert!(inspect_tampered.contains("MISMATCH"));

    let tamper_err = queue
        .approve_staged(&meta4.capsule_hash)
        .expect_err("tampered capsule.json MUST fail-closed");
    let err_msg = format!("{tamper_err:#}");
    assert!(
        err_msg.contains("fail-closed") || err_msg.contains("mismatch"),
        "unexpected tamper error message: {err_msg}"
    );
    assert_eq!(
        read_active_epoch_num(root),
        1,
        "manifest.toml must remain unchanged at the rolled-back epoch 1"
    );
    assert!(
        !root.join("epochs/epoch_0003.toml").exists(),
        "epoch_0003.toml must not be created when integrity check fails"
    );
    assert!(staged4.exists());
}

#[test]
fn soma_review_cli_exercises_ready_and_pending_queues_e2e() {
    let tmp = TempDir::new().expect("create tempdir");
    let root = tmp.path();
    init_epoch_zero_bundle(root);

    let gate = PolicyGate::new();
    let queue = ReviewQueue::new(root);

    // StageAndNotify candidate -> staging/ready/
    let ticket_ready = CuriosityTicket::new(
        SourceTier::Tier1JepaSurprise,
        0.61,
        digest_of("subgraph:cross-domain-rule"),
        "cross-domain-aliasing".to_string(),
        "epoch_0000".to_string(),
        vec!["rust".to_string(), "c-abi".to_string()],
        VerifierKind::FormalInvariant,
    );
    let capsule_ready = r#"{"schema":"soma.capsule/0.1","capsule_id":"cross-domain-01"}"#;
    let meta_ready = CapsuleMetadata {
        capsule_hash: digest_of(capsule_ready),
        source_domain: "rust-lang.org".to_string(),
        mutation_scope: MutationScope::CrossDomainRules,
        verifier_kind: VerifierKind::FormalInvariant,
        verifier_passed: true,
        compute_minutes: 5,
        sanitization_clean: true,
    };
    let sim_ready = SimVerdict {
        locked_split_delta_bps: 9,
        max_regression_bps: 0,
        passed: true,
    };
    let prov_ready = StagedProvenance {
        source_urls: vec!["https://rust-lang.org/nomicon/aliasing".to_string()],
        sandbox_log: "formal invariant proved".to_string(),
        sanitization_clean: true,
        stripped_lines: 0,
        blast_radius: "CrossDomainRules".to_string(),
    };
    let out_ready = queue
        .route_candidate(
            &gate,
            &ticket_ready,
            &meta_ready,
            &sim_ready,
            capsule_ready,
            &prov_ready,
            "### Diff Summary\n- Cross-domain aliasing invariant.\n",
        )
        .expect("route ready candidate");
    assert_eq!(out_ready.decision.tier, ApprovalTier::StageAndNotify);

    // RequireHumanSignoff candidate -> staging/pending_approval/
    let ticket_drop = CuriosityTicket::new(
        SourceTier::Tier3TensionSpike,
        0.55,
        digest_of("subgraph:drop-candidate"),
        "drop-me".to_string(),
        "epoch_0000".to_string(),
        vec!["misc".to_string()],
        VerifierKind::SubjectiveText,
    );
    let capsule_drop = r#"{"schema":"soma.capsule/0.1","capsule_id":"drop-me-02"}"#;
    let meta_drop = CapsuleMetadata {
        capsule_hash: digest_of(capsule_drop),
        source_domain: "github.com".to_string(),
        mutation_scope: MutationScope::CraftCapsule,
        verifier_kind: VerifierKind::SubjectiveText,
        verifier_passed: true,
        compute_minutes: 2,
        sanitization_clean: true,
    };
    queue
        .route_candidate(
            &gate,
            &ticket_drop,
            &meta_drop,
            &sim_ready,
            capsule_drop,
            &prov_ready,
            "### Diff Summary\n- Drop candidate.\n",
        )
        .expect("route drop candidate");

    let bin = env!("CARGO_BIN_EXE_soma-review");

    // 1. `soma-review --bundle <path> list`
    let list_out = Command::new(bin)
        .arg("--bundle")
        .arg(root)
        .arg("list")
        .output()
        .expect("run soma-review list");
    assert!(
        list_out.status.success(),
        "list failed: {}",
        String::from_utf8_lossy(&list_out.stderr)
    );
    let list_stdout = String::from_utf8_lossy(&list_out.stdout);
    assert!(list_stdout.contains("[ready]"));
    assert!(list_stdout.contains("[pending_approval]"));
    assert!(list_stdout.contains(&meta_ready.capsule_hash));
    assert!(list_stdout.contains(&meta_drop.capsule_hash));

    // 2. `soma-review --bundle <path> inspect <id>`
    let inspect_out = Command::new(bin)
        .arg("--bundle")
        .arg(root)
        .arg("inspect")
        .arg(&meta_ready.capsule_hash)
        .output()
        .expect("run soma-review inspect");
    assert!(inspect_out.status.success());
    let inspect_stdout = String::from_utf8_lossy(&inspect_out.stdout);
    assert!(inspect_stdout.contains("Cross-domain aliasing invariant"));
    assert!(inspect_stdout.contains("VERIFIED"));

    // 3. `soma-review --bundle <path> approve <id>`
    let approve_out = Command::new(bin)
        .arg("--bundle")
        .arg(root)
        .arg("approve")
        .arg(&meta_ready.capsule_hash)
        .output()
        .expect("run soma-review approve");
    assert!(
        approve_out.status.success(),
        "approve failed: {}",
        String::from_utf8_lossy(&approve_out.stderr)
    );
    let approve_stdout = String::from_utf8_lossy(&approve_out.stdout);
    assert!(approve_stdout.contains("epoch_0001"));
    assert_eq!(read_active_epoch_num(root), 1);

    // 4. `soma-review --bundle <path> drop <id> --reason <text>`
    let drop_out = Command::new(bin)
        .arg("--bundle")
        .arg(root)
        .arg("drop")
        .arg(&meta_drop.capsule_hash)
        .arg("--reason")
        .arg("redundant subjective note")
        .output()
        .expect("run soma-review drop");
    assert!(
        drop_out.status.success(),
        "drop failed: {}",
        String::from_utf8_lossy(&drop_out.stderr)
    );
    let refutations =
        fs::read_to_string(root.join("sim_refutations.jsonl")).expect("read sim_refutations.jsonl");
    assert!(refutations.contains(&meta_drop.capsule_hash));
    assert!(refutations.contains("redundant subjective note"));
    assert!(queue.list_staged().expect("list_staged empty").is_empty());
}
