// SPDX-License-Identifier: Apache-2.0
//! soma-core answers as the Python packages do, on vectors the Python side
//! wrote (packages/soma-harness/tests/gen_parity_vectors.py): signatures, the
//! receipt gate, verifier command templates, handbooks and promotion.

use soma_core::bundle::content_hash;
use soma_core::gate::{build_receipt, check_receipt_matches, evaluate_gate, run_gate, Run, Terms, Verifier};
use soma_core::handbook::{handbook_ref, Handbook};
use soma_core::host::Dir;
use soma_core::promote::{discard_staged, promote, propose, stage_craft, Change, Promotion};
use soma_core::sig;
use soma_core::value::{parse_json, Value};
use soma_core::verifier;
use std::path::{Path, PathBuf};

fn s<'v>(v: &'v Value, k: &str) -> &'v str {
    v.get(k).and_then(|x| x.str()).unwrap_or_else(|| panic!("no string {k}"))
}

fn list<'v>(v: &'v Value, k: &str) -> &'v [Value] {
    v.get(k).and_then(|x| x.arr()).unwrap_or(&[])
}

fn num(v: &Value, k: &str) -> f64 {
    v.get(k).and_then(|x| x.num()).unwrap_or_else(|| panic!("no number {k}"))
}

fn strs(v: &Value, k: &str) -> Vec<String> {
    list(v, k).iter().filter_map(|x| x.str()).map(String::from).collect()
}

fn canon(v: &Value) -> String {
    v.canonical().unwrap()
}

fn bytes(hex: &str) -> Vec<u8> {
    (0..hex.len() / 2).map(|i| u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).unwrap()).collect()
}

fn present(v: &Value, k: &str) -> Option<Value> {
    v.get(k).filter(|x| **x != Value::Null).cloned()
}

// ---------------------------------------------------------------- signatures

#[test]
fn rfc_8032_test_1() {
    let key: [u8; 32] = sig::unhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60").unwrap();
    assert_eq!(sig::hex(&sig::public_key(&key)), "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a");
    assert_eq!(
        sig::hex(&sig::sign(&key, b"")),
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
    );
    assert_eq!(
        sig::hex(&sig::sha512(&[b"abc"])),
        "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"
    );
}

#[test]
fn signs_and_verifies_like_openssl() {
    let doc = parse_json(include_str!("data/sig_cases.json")).unwrap();
    let signs = list(&doc, "sign");
    assert!(signs.len() >= 20);
    for c in signs {
        let key: [u8; 32] = sig::unhex(s(c, "private_key")).unwrap();
        let msg = bytes(s(c, "message"));
        assert_eq!(sig::hex(&sig::public_key(&key)), s(c, "public_key"));
        assert_eq!(sig::hex(&sig::sign(&key, &msg)), s(c, "signature"), "message of {} bytes", msg.len());
    }
    let raw = list(&doc, "raw");
    assert!(raw.len() >= 200);
    let mut wrong = Vec::new();
    for c in raw {
        let (pk, sg): ([u8; 32], [u8; 64]) = (sig::unhex(s(c, "public_key")).unwrap(), sig::unhex(s(c, "signature")).unwrap());
        let note = s(c, "note");
        let openssl_ok = c.get("ok").and_then(|b| b.bool()).unwrap();
        // OpenSSL accepts some degenerate small-order equations (identity,
        // order 2 and order 4 points) that strict Ed25519 verification rejects.
        let strict_rejects = note.ends_with("S zero")
            && (note.contains("identity") || note.contains("order 2 point") || note.contains("order 4 point"));
        let want = openssl_ok && !strict_rejects;
        if sig::verify(&pk, &bytes(s(c, "message")), &sg) != want {
            wrong.push(format!("{} (message {:?}): strict verification says {want} (OpenSSL says {openssl_ok})", note, s(c, "message")));
        }
    }
    assert!(wrong.is_empty(), "{} of {} differ:\n{}", wrong.len(), raw.len(), wrong.join("\n"));
}

#[test]
fn signs_and_checks_documents_like_soma_contract() {
    let doc = parse_json(include_str!("data/sig_cases.json")).unwrap();
    for c in list(&doc, "docs") {
        let signed = sig::sign_doc(c.get("doc").unwrap(), s(c, "private_key")).unwrap();
        assert_eq!(canon(&signed), canon(c.get("signed").unwrap()));
        assert_eq!(content_hash(&signed).unwrap(), content_hash(c.get("doc").unwrap()).unwrap(), "a signature is outside the content hash");
    }
    let checks = list(&doc, "checks");
    assert!(checks.len() >= 40);
    for c in checks {
        let trusted = c.get("trusted").and_then(|t| t.arr()).map(|a| a.iter().filter_map(|x| x.str()).collect::<Vec<&str>>());
        let got = sig::verify_doc(c.get("doc").unwrap(), trusted.as_deref());
        match c.get("error").and_then(|e| e.str()) {
            Some(e) => assert_eq!(got.as_ref().err().map(|x| x.as_str()), Some(e), "{}", s(c, "note")),
            None => assert_eq!(got.as_deref(), Ok(s(c, "signer")), "{}", s(c, "note")),
        }
    }
}

// ---------------------------------------------------------------------- gate

fn terms<'a>(c: &'a Value, level: &'a str, issued_at: &'a str) -> Terms<'a> {
    Terms {
        subject: c.get("subject").unwrap(),
        base: c.get("base").unwrap(),
        primary_metric: s(c, "primary_metric"),
        min_delta: num(c, "min_delta"),
        max_regression: num(c, "max_regression"),
        verifier_id: s(c, "verifier_id"),
        level,
        issued_at,
        reproduce: c.get("reproduce"),
    }
}

#[test]
fn the_gate_decides_like_soma_contract() {
    let doc = parse_json(include_str!("data/gate_cases.json")).unwrap();
    let gates = list(&doc, "gates");
    assert!(gates.len() >= 50);
    for g in gates {
        let (passed, reasons) = evaluate_gate(g.get("baseline").unwrap(), g.get("candidate").unwrap(), s(g, "primary_metric"), num(g, "min_delta"), num(g, "max_regression"));
        assert_eq!((passed, reasons), (g.get("passed").unwrap().bool().unwrap(), strs(g, "reasons")), "{}", canon(g));
    }
}

#[test]
fn receipts_hash_like_soma_contract() {
    let doc = parse_json(include_str!("data/gate_cases.json")).unwrap();
    for c in list(&doc, "receipts") {
        let got = build_receipt(&terms(c, s(c, "level"), s(c, "issued_at")), c.get("baseline_report").unwrap(), c.get("candidate_report").unwrap());
        match c.get("error") {
            Some(_) => assert!(got.is_err(), "{}", s(c, "note")),
            None => {
                let r = got.unwrap_or_else(|e| panic!("{}: {e}", s(c, "note")));
                assert_eq!(canon(&r), canon(c.get("receipt").unwrap()), "{}", s(c, "note"));
                assert_eq!(content_hash(&r).unwrap(), s(c, "receipt_hash"));
            }
        }
    }
    for c in list(&doc, "matches") {
        let got = check_receipt_matches(c.get("receipt").unwrap(), s(c, "subject_hash"), s(c, "base_hash"));
        match c.get("error").and_then(|e| e.str()) {
            Some(e) if e.starts_with("invalid receipt") => assert!(got.is_err(), "{}", s(c, "note")),
            Some(e) => assert_eq!(got.as_ref().err().map(|x| x.as_str()), Some(e), "{}", s(c, "note")),
            None => assert_eq!(got, Ok(()), "{}", s(c, "note")),
        }
    }
}

/// Answers from a table of endpoint to report (or to the error it fails with).
struct Stub<'a>(&'a Value);

impl Verifier for Stub<'_> {
    fn run(&self, endpoint: &str, _model: &str, _seed: i64) -> Result<Value, String> {
        match self.0.get(endpoint) {
            Some(Value::Str(e)) => Err(e.clone()),
            Some(r) => Ok(r.clone()),
            None => Err(format!("no endpoint {endpoint}")),
        }
    }
}

#[test]
fn a_gate_run_writes_the_receipt_the_harness_writes() {
    let doc = parse_json(include_str!("data/gate_cases.json")).unwrap();
    let issued_at = s(&doc, "issued_at");
    let runs = list(&doc, "runs");
    assert!(runs.len() >= 12);
    for c in runs {
        let note = s(c, "note");
        let mounted = strs(c, "mounted");
        let mounted: Vec<&str> = mounted.iter().map(|m| m.as_str()).collect();
        let saved = present(c, "baseline_report");
        let run = Run { terms: terms(c, "hub", issued_at), baseline_endpoint: "base", candidate_endpoint: "cand", model: s(c, "model"), seed: c.get("seed").unwrap().int().unwrap(), baseline_report: saved.as_ref(), mounted: &mounted };
        let got = run_gate(&Stub(c.get("reports").unwrap()), &run);
        match c.get("error").and_then(|e| e.str()) {
            Some(e) => assert_eq!(got.as_ref().err().map(|x| x.as_str()), Some(e), "{note}"),
            None => {
                let (r, b, cand) = got.unwrap_or_else(|e| panic!("{note}: {e}"));
                assert_eq!(canon(&r), canon(c.get("receipt").unwrap()), "{note}");
                assert_eq!(content_hash(&r).unwrap(), s(c, "receipt_hash"), "{note}");
                assert_eq!(content_hash(&b).unwrap(), s(c, "baseline_hash"), "{note}");
                assert_eq!(content_hash(&cand).unwrap(), s(c, "candidate_hash"), "{note}");
                assert_eq!(r.at(&["attestation", "level"]).and_then(|l| l.str()), Some("self"), "a gate run only ever claims for itself");
            }
        }
    }
}

// ------------------------------------------------------------------ verifier

#[test]
fn templates_split_and_fill_like_the_harness() {
    let doc = parse_json(include_str!("data/verifier_cases.json")).unwrap();
    let split = list(&doc, "split");
    assert!(split.len() >= 30);
    for c in split {
        let got = verifier::split(s(c, "line"));
        match c.get("error").and_then(|e| e.str()) {
            Some(e) => assert_eq!(got.as_ref().err().map(|x| x.as_str()), Some(e), "{:?}", s(c, "line")),
            None => assert_eq!(got, Ok(strs(c, "argv")), "{:?}", s(c, "line")),
        }
    }
    for c in list(&doc, "fill") {
        let got = verifier::argv(s(c, "template"), s(c, "endpoint"), s(c, "model"), s(c, "out"), c.get("seed").unwrap().int().unwrap());
        match c.get("error") {
            Some(_) => assert!(got.is_err(), "{:?} gave {got:?}", s(c, "template")),
            None => assert_eq!(got, Ok(strs(c, "argv")), "{:?}", s(c, "template")),
        }
    }
}

// --------------------------------------------------------------------- files

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Scratch {
        let dir = std::env::temp_dir().join(format!("soma-core-parity-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn put(root: &Path, rel: &str, data: &[u8]) {
    let p = root.join(rel);
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, data).unwrap();
}

fn copy(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        let dest = to.join(e.file_name());
        if e.file_type().unwrap().is_dir() { copy(&e.path(), &dest) } else { std::fs::copy(e.path(), dest).map(|_| ()).unwrap() }
    }
}

fn walk(dir: &Path, prefix: &str, out: &mut Vec<String>) {
    for e in std::fs::read_dir(dir).unwrap() {
        let e = e.unwrap();
        let name = e.file_name().into_string().unwrap();
        let rel = if prefix.is_empty() { name.clone() } else { format!("{prefix}/{name}") };
        if e.file_type().unwrap().is_dir() {
            walk(&e.path(), &rel, out)
        } else if name != ".lock" {
            out.push(rel)
        }
    }
}

// ----------------------------------------------------------------- handbooks

#[test]
fn handbooks_answer_like_the_harness() {
    let doc = parse_json(include_str!("data/handbook_cases.json")).unwrap();
    for (i, b) in list(&doc, "books").iter().enumerate() {
        let tmp = Scratch::new(&format!("handbook-{i}"));
        let (name, dir) = (s(b, "name"), format!("{}.handbook", s(b, "name")));
        for (rel, text) in b.get("files").unwrap().obj().unwrap() {
            put(&tmp.0.join(&dir), rel, text.str().unwrap().as_bytes());
        }
        let fs = Dir::new(&tmp.0);
        assert!(Handbook::load(&fs, name, &dir, Some("blake3:0000000000000000000000000000000000000000000000000000000000000000")).is_err());
        let hb = Handbook::load(&fs, name, &dir, Some(s(b, "hash"))).unwrap();
        assert_eq!(canon(&handbook_ref(&fs, name, "0.1.0", &dir).unwrap()), canon(b.get("ref").unwrap()));
        assert_eq!(hb.tables.iter().map(|t| t.0.clone()).collect::<Vec<_>>(), strs(b, "table_keys"));
        assert_eq!(hb.texts.iter().map(|t| t.0.clone()).collect::<Vec<_>>(), strs(b, "text_keys"));
        for g in list(b, "gets") {
            let key = s(g, "key");
            match g.get("value") {
                Some(want) => assert_eq!(hb.get(key).map(canon), Some(canon(want)), "get {key:?}"),
                None => assert_eq!(hb.get(key), None, "get {key:?}"),
            }
        }
        for q in list(b, "searches") {
            let (term, limit) = (s(q, "term"), q.get("limit").unwrap().int().unwrap() as usize);
            let want: Vec<(String, String)> = list(q, "hits").iter().map(|h| (h.arr().unwrap()[0].str().unwrap().to_string(), h.arr().unwrap()[1].str().unwrap().to_string())).collect();
            assert_eq!(hb.search(term, limit), want, "search {term:?} limit {limit}");
        }
    }
}

// ----------------------------------------------------------------- promotion

fn demo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../packages/soma-contract/examples/demo.soma")
}

fn materialise(files: &Value, root: &Path) {
    for (rel, hex) in files.obj().unwrap() {
        put(root, rel, &bytes(hex.str().unwrap()));
    }
}

#[test]
fn promotion_replays_the_harness_scenarios() {
    let doc = parse_json(include_str!("data/promote_cases.json")).unwrap();
    let now = s(&doc, "now");
    let scenarios = list(&doc, "scenarios");
    assert!(scenarios.len() >= 25);
    for (i, sc) in scenarios.iter().enumerate() {
        let name = s(sc, "name");
        let tmp = Scratch::new(&format!("promote-{i}"));
        let root = tmp.0.join("demo.soma");
        copy(&demo(), &root);
        let fs = Dir::new(&root);
        let mut cand: Option<Value> = None;
        for (j, step) in list(sc, "steps").iter().enumerate() {
            let at = format!("{name}, step {j} ({})", s(step, "op"));
            let got: Result<(), String> = (|| {
                match s(step, "op") {
                    "stage" => {
                        let src = tmp.0.join("src").join(s(step, "craft"));
                        let _ = std::fs::remove_dir_all(&src);
                        materialise(doc.at(&["crafts", s(step, "craft")]).unwrap(), &src);
                        let (craft, staged) = stage_craft(&fs, &Dir::new(&src), ".")?;
                        assert_eq!((staged.as_str(), content_hash(&craft).unwrap().as_str()), (s(step, "staged"), s(step, "hash")), "{at}");
                    }
                    "discard" => discard_staged(&fs, s(step, "staged"))?,
                    "handbook" => {
                        materialise(doc.at(&["handbooks", s(step, "name")]).unwrap(), &root.join(s(step, "dir")));
                        assert_eq!(canon(&handbook_ref(&fs, s(step, "name"), s(step, "version"), s(step, "dir"))?), canon(step.get("ref").unwrap()), "{at}");
                    }
                    "write" => put(&root, s(step, "path"), &bytes(s(step, "hex"))),
                    "propose" => {
                        let (rc, rh) = (strs(step, "remove_crafts"), strs(step, "remove_handbooks"));
                        let (rc, rh): (Vec<&str>, Vec<&str>) = (rc.iter().map(|x| x.as_str()).collect(), rh.iter().map(|x| x.as_str()).collect());
                        let change = Change { add_crafts: list(step, "add_crafts"), remove_crafts: &rc, add_handbooks: list(step, "add_handbooks"), remove_handbooks: &rh, reason: step.get("reason").and_then(|r| r.str()).unwrap_or("") };
                        let c = propose(&fs, &change, now)?;
                        assert_eq!(canon(&c), canon(step.get("candidate").unwrap()), "{at}");
                        assert_eq!(content_hash(&c).unwrap(), s(step, "candidate_hash"), "{at}");
                        cand = Some(c);
                    }
                    "promote" => {
                        let mut c = cand.clone().expect("a candidate");
                        for (k, v) in step.get("patch").and_then(|p| p.obj()).unwrap_or(&[]) {
                            c.set(k, v.clone());
                        }
                        let staged = strs(step, "staged");
                        let staged: Vec<&str> = staged.iter().map(|x| x.as_str()).collect();
                        let with = Promotion { receipts: list(step, "receipts"), staged: &staged, require_receipt: step.get("require_receipt").and_then(|b| b.bool()).unwrap_or(true), scores: step.get("scores") };
                        let new = promote(&fs, &c, &with, now)?;
                        assert_eq!(canon(&new), canon(step.get("epoch").unwrap()), "{at}");
                        assert_eq!(content_hash(&new).unwrap(), s(step, "epoch_hash"), "{at}");
                        soma_core::bundle::open(&fs).unwrap_or_else(|e| panic!("{at}: the bundle no longer opens: {e}"));
                    }
                    "rollback" => {
                        let b = soma_core::epoch::rollback(&fs, now, step.get("reason").and_then(|r| r.str()).unwrap_or(""))?;
                        assert_eq!(b.epoch as i64, step.get("to").unwrap().int().unwrap(), "{at}");
                    }
                    op => panic!("unknown step {op}"),
                }
                Ok(())
            })();
            match (step.get("error").and_then(|e| e.str()), step.get("error_kind").and_then(|e| e.str())) {
                // The harness's own refusals are matched word for word; the
                // contract's validation errors only as refusals.
                (Some(e), Some("BundleError")) => assert_eq!(got.as_ref().err().map(|x| x.as_str()), Some(e), "{at}"),
                (Some(e), _) => assert!(got.is_err(), "{at}: the harness refused with {e:?}"),
                (None, _) => got.unwrap_or_else(|e| panic!("{at}: {e}")),
            }
            let after = step.get("after").unwrap();
            let m = soma_core::toml::parse(&std::fs::read_to_string(root.join("manifest.toml")).unwrap()).unwrap();
            for k in ["active_epoch", "active_epoch_hash", "previous_epoch", "updated_at"] {
                assert_eq!(m.get(k).map(canon), present(after, k).as_ref().map(canon), "{at}: manifest {k}");
            }
            let mut files = Vec::new();
            walk(&root, "", &mut files);
            files.sort();
            assert_eq!(files, strs(after, "files"), "{at}: files");
            let journal = std::fs::read_to_string(root.join("epochs/journal.jsonl")).unwrap_or_default();
            let last = journal.lines().last().map(|l| canon(&parse_json(l).unwrap()));
            assert_eq!(last, present(after, "journal").as_ref().map(canon), "{at}: journal");
        }
    }
}

// ------------------------------------------------------- the verifier command

#[cfg(unix)]
#[test]
fn the_command_verifier_runs_a_suite_and_reports_failures() {
    use soma_core::verifier::CommandVerifier;
    let tmp = Scratch::new("verifier");
    let report = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../packages/soma-contract/examples/eval_report.baseline.json");
    let want = parse_json(&std::fs::read_to_string(&report).unwrap()).unwrap();
    // The endpoint and the output path arrive as single arguments, spaces and quotes included.
    put(&tmp.0, "seen", b"");
    let ok = CommandVerifier::new(&format!("sh -c 'printf \"%s|%s|%s\" \"$1\" \"$3\" \"$4\" > \"{}/seen\"; cat \"{}\" > \"$2\"' _ {{endpoint}} {{out}} {{model}} {{seed}}", tmp.0.display(), report.display())).unwrap();
    let got = ok.run("http://h/v1?a=b c'd", "m \"x\"", -3).unwrap();
    assert_eq!(content_hash(&got).unwrap(), content_hash(&want).unwrap());
    assert_eq!(std::fs::read_to_string(tmp.0.join("seen")).unwrap(), "http://h/v1?a=b c'd|m \"x\"|-3");

    assert_eq!(CommandVerifier::new("run {endpoint}").err().as_deref(), Some("verifier template needs {out}"));
    assert_eq!(CommandVerifier::new("run {out}").err().as_deref(), Some("verifier template needs {endpoint}"));
    let run = |t: &str| CommandVerifier::new(t).unwrap().run("e", "m", 0).unwrap_err();
    assert_eq!(run("sh -c 'echo oops >&2; exit 3' {endpoint} {out}"), "verifier exited 3: oops");
    assert_eq!(run("sh -c 'exit 0' {endpoint} {out}"), "verifier exited 0 but wrote no report");
    assert!(run("sh -c 'echo \"{{}}\" > \"$1\"' _ {out} {endpoint}").starts_with("verifier wrote an invalid report: "));
    assert!(run("sh -c 'echo nope > \"$1\"' _ {out} {endpoint}").starts_with("verifier wrote an invalid report: "));
    assert!(run("/no/such/soma-verifier {endpoint} {out}").starts_with("verifier did not complete: "));
    let mut slow = CommandVerifier::new("sh -c 'sleep 30' {endpoint} {out}").unwrap();
    slow.timeout = std::time::Duration::from_millis(200);
    let start = std::time::Instant::now();
    assert!(slow.run("e", "m", 0).unwrap_err().starts_with("verifier did not complete: timed out"));
    assert!(start.elapsed() < std::time::Duration::from_secs(10));
    // A command that fills the stderr pipe does not stall.
    let noisy = run("sh -c 'i=0; while [ $i -lt 20000 ]; do echo 0123456789abcdef >&2; i=$((i+1)); done; exit 1' {endpoint} {out}");
    assert!(noisy.starts_with("verifier exited 1: ") && noisy.chars().count() == "verifier exited 1: ".len() + 2000);
}

// ------------------------------------------------------------------- writing

#[test]
fn toml_written_here_reads_back_to_the_same_document() {
    let demo = demo();
    for rel in ["manifest.toml", "epochs/epoch_0000.toml", "epochs/epoch_0001.toml", "crafts/rust-nostd.craft/craft.toml"] {
        let doc = soma_core::toml::parse(&std::fs::read_to_string(demo.join(rel)).unwrap()).unwrap();
        let text = soma_core::toml::write(&doc).unwrap();
        assert_eq!(canon(&soma_core::toml::parse(&text).unwrap()), canon(&doc), "{rel}:\n{text}");
    }
    let odd = parse_json(r#"{"a key": "quo\"te\n", "f": 1e-7, "big": 1e300, "neg": -2, "empty": [], "nest": [[1, 2], []], "mixed": [1, {"x": {"y": [true]}}], "t": {"deep": {"er": {"k": "v"}}, "list": [{"n": 1, "sub": {"z": 0.5}}, {"n": 2}]}, "none": {}}"#).unwrap();
    let text = soma_core::toml::write(&odd).unwrap();
    assert_eq!(canon(&soma_core::toml::parse(&text).unwrap()), canon(&odd), "{text}");
    assert!(soma_core::toml::write(&parse_json(r#"{"a": null}"#).unwrap()).is_err());
}
