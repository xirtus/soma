// SPDX-License-Identifier: Apache-2.0
//! End to end through the CLI, with a stand-in model server and eval suite
//! (python3): author signs a craft, the hub measures it in the sandbox,
//! signs receipts, publishes it, and a node pulls it from the folder and over
//! HTTP. Then the ways it must fail: untrusted key, low channel, tampered
//! file, overclaimed score, revocation, wrong base.

use soma_core::bundle::{content_hash, hash_bytes, tree_hash};
use soma_core::host::Dir;
use soma_core::value::parse_json;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const SERVER: &str = r#"
import http.server, json, socketserver, sys
port = int(sys.argv[1]); crafts = [a for a in sys.argv[2:] if a.startswith("--craft")]
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"data": [{"id": "default"}], "crafts": len(crafts)}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def log_message(self, *a): pass
class S(http.server.HTTPServer):
    # HTTPServer.server_bind does a reverse DNS lookup that can stall ~30 s on macOS runners.
    def server_bind(self):
        socketserver.TCPServer.server_bind(self); self.server_name = "127.0.0.1"; self.server_port = port
S(("127.0.0.1", port), H).serve_forever()
"#;

// Pass rate 0.5 bare, 0.75 with a craft. Also records whether it could reach
// a listener on the host's loopback (it must not, inside the sandbox).
const EVAL: &str = r#"
import json, os, socket, sys, urllib.request
endpoint, out = sys.argv[1], sys.argv[2]
m = json.load(urllib.request.urlopen(endpoint + "/models", timeout=10))
p = 0.75 if m["crafts"] else 0.5
reached = False
try:
    socket.create_connection(("127.0.0.1", int(os.environ["PROBE_PORT"])), timeout=2).close(); reached = True
except OSError:
    pass
json.dump({"schema": "soma.eval_report/0.1",
  "suite": {"id": "toy", "version": "0.1.0", "hash": "blake3:" + "ab" * 32, "visibility": "public", "tasks": 40},
  "target": {"model": "default", "sampling": {"temperature": 0.0, "seed": 0, "max_tokens": 64, "samples": 1}},
  "environment": {"runner": "toy", "sandbox": {"kind": "toy-inner", "network": False}}, "metrics": {"pass_rate": p, "general_pass_rate": 0.8},
  "tasks": [], "ext": {"reached_host": reached},
  "started_at": "2026-12-05T00:00:00Z", "finished_at": "2026-12-05T00:00:01Z"}, open(out, "w"))
"#;

fn hub_bin() -> &'static str {
    env!("CARGO_BIN_EXE_soma-hub")
}

fn cli(args: &[&str]) -> Output {
    Command::new(hub_bin()).args(args).output().unwrap()
}

fn ok(args: &[&str]) -> String {
    let o = cli(args);
    let out = String::from_utf8_lossy(&o.stdout).to_string();
    assert!(o.status.success(), "soma-hub {args:?} failed:\n{out}\n{}", String::from_utf8_lossy(&o.stderr));
    out
}

fn fails(args: &[&str], needle: &str) {
    let o = cli(args);
    let err = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    assert!(!o.status.success(), "soma-hub {args:?} should fail");
    assert!(err.contains(needle), "soma-hub {args:?}: expected {needle:?} in:\n{err}");
}

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("soma-hub-{tag}-{}", soma_core::host::new_id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write(p: &Path, s: impl AsRef<[u8]>) {
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, s).unwrap();
}

/// A craft folder with one weights file; returns its hash.
fn make_craft(dir: &Path, base: &str, version: &str, weights: &[u8], claim: Option<f64>) -> String {
    make_craft_as(dir, "0.1", "q_proj", base, version, weights, claim)
}

/// The same for a given contract version and LoRA target.
fn make_craft_as(dir: &Path, contract: &str, target: &str, base: &str, version: &str, weights: &[u8], claim: Option<f64>) -> String {
    write(&dir.join("adapters/adapters.safetensors"), weights);
    let toml = format!(
        "schema = \"soma.craft/{contract}\"\nname = \"toy\"\nversion = \"{version}\"\nkind = \"lora\"\ndescription = \"toy craft for rust tests\"\nlicense = \"Apache-2.0\"\ncreated_at = \"2026-12-05T00:00:00Z\"\n\n[base]\nmodel_id = \"toy/base\"\nhash = \"{base}\"\n\n[adapter]\nformat = \"mlx-lora\"\nrank = 8\nalpha = 16.0\ntarget_modules = [\"{target}\"]\nlayers = \"all\"\nfused = false\n\n[[files]]\npath = \"adapters/adapters.safetensors\"\nsize = {}\nhash = \"{}\"\nrole = \"weights\"\n\n[router]\ndomains = [\"rust\"]\nkeywords = [\"no_std\"]\n",
        weights.len(),
        hash_bytes(weights)
    );
    write(&dir.join("craft.toml"), &toml);
    let hash = content_hash(&soma_core::toml::parse(&toml).unwrap()).unwrap();
    if let Some(p) = claim {
        let r = format!(
            r#"{{"schema":"soma.receipt/0.1","subject":{{"kind":"craft","name":"toy","version":"{version}","hash":"{hash}"}},"base":{{"model_id":"toy/base","hash":"{base}"}},"suite":{{"id":"toy","version":"0.1.0","hash":"blake3:{}","visibility":"public","tasks":40}},"attestation":{{"level":"self","verifier_id":"author"}},"results":{{"primary_metric":"pass_rate","baseline":{{"pass_rate":0.5}},"candidate":{{"pass_rate":{p}}}}},"gate":{{"passed":true,"policy":{{"min_delta":0.0,"max_regression":0.0}}}},"issued_at":"2026-12-05T00:00:00Z"}}"#,
            "ab".repeat(32)
        );
        write(&dir.join("receipts/self.json"), r);
    }
    hash
}

fn make_bundle(dir: &Path, base: &str) {
    let epoch = format!("schema = \"soma.epoch/0.1\"\nepoch = 0\ncreated_at = \"2026-12-05T00:00:00Z\"\nreason = \"genesis\"\n\n[spine]\nmodel_id = \"toy/base\"\nhash = \"{base}\"\n");
    write(&dir.join("epochs/epoch_0000.toml"), &epoch);
    let h = content_hash(&soma_core::toml::parse(&epoch).unwrap()).unwrap();
    write(&dir.join("manifest.toml"), format!("schema = \"soma.manifest/0.1\"\nbundle = \"node\"\nactive_epoch = 0\nactive_epoch_hash = \"{h}\"\nupdated_at = \"2026-12-05T00:00:00Z\"\n"));
}

#[test]
fn hub_end_to_end() {
    let t = tmpdir("e2e");
    let p = |x: &str| t.join(x).to_string_lossy().to_string();
    write(&t.join("server.py"), SERVER);
    write(&t.join("eval.py"), EVAL);
    write(&t.join("base/model.safetensors"), b"base weights");
    let base = tree_hash(&Dir::new(&t), "base").unwrap();
    // A listener on the host's loopback that the sandboxed eval must not reach.
    let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    std::env::set_var("PROBE_PORT", probe.local_addr().unwrap().port().to_string());

    // Author.
    let author_pk = ok(&["keygen", &p("author.key")]).trim().to_string();
    let good = make_craft(&t.join("toy.craft"), &base, "0.1.0", b"good weights", Some(0.75));
    let signed = ok(&["sign-craft", &p("toy.craft"), "--key", &p("author.key")]);
    assert!(signed.starts_with(&good), "signing must not change the hash");

    // Hub.
    let init = ok(&["init", &p("hub"), "--id", "test-hub"]);
    let hub_pk = init.lines().find_map(|l| l.strip_prefix("public key ")).unwrap().to_string();
    let sandbox = if std::env::var("SOMA_HUB_TEST_NO_SANDBOX").is_ok() { "none" } else { "auto" };
    write(
        &t.join("hub/hub.toml"),
        format!(
            "[hub]\nid = \"test-hub\"\nsandbox = \"{sandbox}\"\nallow_unsandboxed = true\nauthors = [\"{author_pk}\"]\n\n[serve]\ncommand = \"python3 {} {{port}} {{crafts}}\"\ncraft_arg = \"--craft {{craft_hash}}={{craft_dir}}\"\nstartup_timeout_s = 30\n\n[[bases]]\nmodel_id = \"toy/base\"\nhash = \"{base}\"\npath = \"{}\"\n\n[[suites]]\nid = \"toy\"\ncommand = \"python3 {} {{endpoint}} {{out}}\"\nmin_delta = 0.1\nmax_regression = 0.01\ntimeout_s = 60\n\n[channels]\ncanary_hours = 0\nbeta_hours = 1000\n",
            p("server.py"),
            p("base"),
            p("eval.py")
        ),
    );

    // Unsigned crafts are refused at intake; so are foreign authors.
    make_craft(&t.join("unsigned.craft"), &base, "0.0.1", b"x", None);
    fails(&["submit", &p("hub"), &p("unsigned.craft")], "not signed");

    let out = ok(&["submit", &p("hub"), &p("toy.craft"), "--verify"]);
    assert!(out.contains("VERIFIED"), "{out}");
    // Only a network namespace hides the host's own loopback; sandbox-exec allows localhost.
    let sandboxed = out.contains("sandbox netns");
    // Receipt: signed by the hub, level hub, the claim reproduced.
    let hex = &good["blake3:".len()..];
    let rpath = t.join(format!("hub/public/crafts/{hex}/craft/receipts/hub-toy.json"));
    let r = parse_json(&std::fs::read_to_string(&rpath).unwrap()).unwrap();
    assert_eq!(soma_hub::sign::verify(&r).unwrap(), hub_pk);
    assert_eq!(soma_hub::str_at(&r, &["attestation", "level"]), "hub");
    soma_hub::pull::check_receipt(&r, &good, &base, std::slice::from_ref(&hub_pk)).unwrap();
    // Contract v0.2: a signed hub attestation that passes every rule.
    assert_eq!(soma_hub::str_at(&r, &["schema"]), "soma.receipt/0.2");
    soma_core::contract::validate(&r, false).unwrap();
    let rep = r.at(&["attestation", "hub", "reproduced"]).unwrap().arr().unwrap();
    assert_eq!(rep[0].get("agrees").unwrap().bool(), Some(true));
    assert_eq!(soma_hub::str_at(&r, &["attestation", "hub", "role"]), "public");
    let cand = parse_json(&std::fs::read_to_string(t.join(format!("hub/public/crafts/{hex}/reports/toy-candidate.json"))).unwrap()).unwrap();
    if sandboxed {
        assert_eq!(cand.get("ext").unwrap().get("reached_host").unwrap().bool(), Some(false), "sandbox let the eval reach the host");
    }

    // Search.
    let l = ok(&["list", &p("hub"), "--q", "no_std", "--trust", &hub_pk]);
    assert!(l.contains(&good), "{l}");
    assert!(ok(&["list", &p("hub"), "--q", "python"]).trim().is_empty());

    // Pulls that must fail.
    fails(&["pull", &p("hub"), &good, "--into", &p("node")], "no hub key pinned");
    fails(&["pull", &p("hub"), &good, "--into", &p("node"), "--trust", &author_pk], "not one you trust");
    fails(&["pull", &p("hub"), "toy", "--into", &p("node"), "--trust", &hub_pk], "you asked for stable");

    // Pull into a bundle on the right base; then a bundle on another base refuses it.
    make_bundle(&t.join("node.soma"), &base);
    let o = ok(&["pull", &p("hub"), "toy@0.1.0", "--bundle", &p("node.soma"), "--trust", &hub_pk, "--channel", "canary"]);
    assert!(o.contains("staging/pulled/toy@0.1.0.craft"), "{o}");
    soma_core::bundle::verify_craft(&Dir::new(t.join("node.soma/staging/pulled/toy@0.1.0.craft")), ".", &good, &base).unwrap();
    make_bundle(&t.join("other.soma"), &format!("blake3:{}", "cd".repeat(32)));
    fails(&["pull", &p("hub"), &good, "--bundle", &p("other.soma"), "--trust", &hub_pk, "--channel", "canary"], "this bundle runs");

    // Over HTTP.
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let mut server = Command::new(hub_bin()).args(["serve", &p("hub"), "--listen", &format!("127.0.0.1:{port}")]).spawn().unwrap();
    let url = format!("http://127.0.0.1:{port}");
    let mut up = false;
    for _ in 0..50 {
        if std::net::TcpStream::connect(("127.0.0.1", port)).is_ok() {
            up = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    assert!(up);
    ok(&["pull", &url, &good, "--into", &p("node-http"), "--trust", &hub_pk, "--channel", "canary"]);
    assert!(t.join("node-http/toy@0.1.0.craft/receipts/hub-toy.json").exists());
    // The server does not hand out private files or climb out of public/.
    let src = soma_hub::net::Source::parse(&url).unwrap();
    assert!(src.get("../private/hub.key").is_err());

    // Promotion respects dwell time.
    ok(&["promote", &p("hub"), &good]);
    fails(&["promote", &p("hub"), &good], "needs 1000 h");

    // A tampered public file is caught by the client.
    write(&t.join(format!("hub/public/crafts/{hex}/craft/adapters/adapters.safetensors")), b"evil weights");
    fails(&["pull", &url, &good, "--into", &p("node2"), "--trust", &hub_pk, "--channel", "canary"], "does not match");
    let _ = server.kill();

    // An overclaimed score is not reproduced: rejected, not published.
    let liar = make_craft(&t.join("liar.craft"), &base, "0.2.0", b"other weights", Some(0.95));
    ok(&["sign-craft", &p("liar.craft"), "--key", &p("author.key")]);
    let o = cli(&["submit", &p("hub"), &p("liar.craft"), "--verify"]);
    let text = String::from_utf8_lossy(&o.stdout);
    assert!(!o.status.success() && text.contains("REJECTED") && text.contains("author claimed"), "{text}");
    assert!(!t.join(format!("hub/public/crafts/{}", &liar[7..])).exists());

    // Contract v0.2 crafts (what the nightly loop and Fnords write) go the same way.
    let v2 = make_craft_as(&t.join("v2.craft"), "0.2", "model.layers.3.self_attn.q_proj", &base, "0.3.0", b"v0.2 weights", None);
    let signed = ok(&["sign-craft", &p("v2.craft"), "--key", &p("author.key")]);
    assert!(signed.starts_with(&v2), "signing must not change a 0.2 craft's hash");
    let out = ok(&["submit", &p("hub"), &p("v2.craft"), "--verify"]);
    assert!(out.contains("VERIFIED"), "{out}");
    let st = parse_json(&std::fs::read_to_string(t.join(format!("hub/public/crafts/{}/state.json", &v2[7..]))).unwrap()).unwrap();
    assert_eq!(soma_hub::str_at(&st, &["schema"]), "soma.craft/0.2");
    let r = parse_json(&std::fs::read_to_string(t.join(format!("hub/public/crafts/{}/craft/receipts/hub-toy.json", &v2[7..]))).unwrap()).unwrap();
    soma_hub::pull::check_receipt(&r, &v2, &base, std::slice::from_ref(&hub_pk)).unwrap();
    // The hub hashed the folder it served before it signed for that base.
    assert_eq!(soma_hub::str_at(&r, &["ext", "hub", "base_check"]), "tree-hash");
    // The verifier's own sandbox report survives beside the hub's.
    assert_eq!(soma_hub::str_at(&r, &["ext", "hub", "verifier_sandbox", "kind"]), "toy-inner");
    let o = ok(&["pull", &p("hub"), "toy@0.3.0", "--bundle", &p("node.soma"), "--trust", &hub_pk, "--channel", "canary"]);
    assert!(o.contains("staging/pulled/toy@0.3.0.craft"), "{o}");
    soma_core::bundle::verify_craft(&Dir::new(t.join("node.soma/staging/pulled/toy@0.3.0.craft")), ".", &v2, &base).unwrap();

    // A 0.2 craft that breaks a contract rule is refused when signing and at intake;
    // a version this hub does not read is refused by name.
    make_craft_as(&t.join("head.craft"), "0.2", "lm_head", &base, "0.4.0", b"head weights", None);
    fails(&["sign-craft", &p("head.craft"), "--key", &p("author.key")], "lora-targets");
    fails(&["submit", &p("hub"), &p("head.craft")], "lora-targets");
    make_craft_as(&t.join("future.craft"), "0.9", "q_proj", &base, "0.5.0", b"future weights", None);
    fails(&["submit", &p("hub"), &p("future.craft")], "this hub reads soma.craft/0.1 and soma.craft/0.2");

    // Revocation: signed, and pull and sync refuse it.
    ok(&["revoke", &p("hub"), &good, "--reason", "test"]);
    fails(&["pull", &p("hub"), &good, "--into", &p("node3"), "--trust", &hub_pk, "--channel", "canary"], "revoked");
    fails(&["submit", &p("hub"), &p("toy.craft")], "revoked");

    // Base weights that are not the base hub.toml names: no measurement, no receipt.
    let drift = make_craft_as(&t.join("drift.craft"), "0.2", "q_proj", &base, "0.6.0", b"drift weights", None);
    ok(&["sign-craft", &p("drift.craft"), "--key", &p("author.key")]);
    write(&t.join("base/model.safetensors"), b"other base weights");
    fails(&["submit", &p("hub"), &p("drift.craft"), "--verify"], "hub.toml says");
    assert!(!t.join(format!("hub/public/crafts/{}", &drift[7..])).exists());

    let _ = std::fs::remove_dir_all(&t);
}
