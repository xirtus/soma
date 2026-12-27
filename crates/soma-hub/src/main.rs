// SPDX-License-Identifier: Apache-2.0
//! `soma-hub`: the community craft hub, run locally.

use soma_hub::net::{search, summary, Source};
use soma_hub::pull::{pull, revoked_in_bundle, Pull};
use soma_hub::replay_proof::{verify_replay_proof, verify_replay_proof_against_bin, ReplayProof, VerifyExpectation};
use soma_hub::store::{self, Hub};
use soma_hub::{norm_hash, run, sign, str_at};
use std::path::{Path, PathBuf};

const USAGE: &str = "soma-hub: verify, sign and share crafts (CONTRACT.md, community sharing)

Authors:
  soma-hub keygen <key-file>                         new Ed25519 key, prints the public key
  soma-hub sign-craft <dir.craft> --key <key-file>   sign craft.toml (its hash does not change)

Running a hub (a folder; no service needed):
  soma-hub init <hub-dir> [--id NAME]                template hub.toml + hub key
  soma-hub submit <hub-dir> <dir.craft> [--verify]   intake checks, then optionally measure
  soma-hub verify <hub-dir> <hash>                   sandboxed suites, hub receipts, publish to canary
  soma-hub verify-proof <proof.json> [--verifier-bin <path>] [--trust ed25519:<hex>]... [--craft-hash <h>] [--base-hash <h>] [--suite-hash <h>]
  soma-hub status <hub-dir> [<hash>]                 every submission, or one in full
  soma-hub promote <hub-dir> <hash>                  canary -> beta -> stable, after the dwell time
  soma-hub revoke <hub-dir> <hash> --reason TEXT     signed revocation; clients refuse it
  soma-hub serve <hub-dir> [--listen ADDR]           read-only HTTP for public/

Nodes (SOURCE is a hub folder, its public/ folder, or http://host:port):
  soma-hub list <SOURCE> [--q WORDS] [--base HASH] [--channel C] [--trust KEY]...
  soma-hub pull <SOURCE> <hash|name[@version]> --trust KEY... [--channel stable] (--bundle B.soma | --into DIR)
  soma-hub sync <SOURCE> --bundle B.soma --trust KEY...   live crafts the hub has revoked

After `pull --bundle`, the craft sits in B.soma/staging/pulled/; your own gate decides:
  soma promote -C B.soma B.soma/staging/pulled/<name>@<version>.craft --verifier ... --candidate ...
";

struct Args {
    pos: Vec<String>,
    opts: Vec<(String, String)>,
    flags: Vec<String>,
}

impl Args {
    fn parse(v: &[String]) -> Result<Args, String> {
        let with_value = [
            "--id",
            "--key",
            "--reason",
            "--listen",
            "--q",
            "--base",
            "--channel",
            "--trust",
            "--bundle",
            "--into",
            "--verifier-bin",
            "--craft-hash",
            "--base-hash",
            "--suite-hash",
        ];
        let (mut pos, mut opts, mut flags) = (vec![], vec![], vec![]);
        let mut i = 0;
        while i < v.len() {
            let a = &v[i];
            if with_value.contains(&a.as_str()) {
                if i + 1 >= v.len() || v[i + 1].starts_with("--") {
                    return Err(format!("flag {a} requires a value"));
                }
                opts.push((a.clone(), v[i + 1].clone()));
                i += 2;
                continue;
            } else if a.starts_with("--") {
                flags.push(a.clone());
            } else {
                pos.push(a.clone());
            }
            i += 1;
        }
        Ok(Args { pos, opts, flags })
    }
    fn opt(&self, k: &str) -> Option<&str> {
        self.opts.iter().rev().find(|(n, _)| n == k).map(|(_, v)| v.as_str())
    }
    fn all(&self, k: &str) -> Vec<String> {
        self.opts.iter().filter(|(n, _)| n == k).map(|(_, v)| v.clone()).collect()
    }
    fn flag(&self, k: &str) -> bool {
        self.flags.iter().any(|f| f == k)
    }
    fn need(&self, i: usize, what: &str) -> Result<&str, String> {
        self.pos.get(i).map(|s| s.as_str()).ok_or_else(|| format!("missing {what}\n\n{USAGE}"))
    }
}

fn print_outcome(o: &run::Outcome) {
    println!("{} {} (sandbox {})", if o.verified { "VERIFIED" } else { "REJECTED" }, o.hash, o.sandbox);
    for s in &o.suites {
        println!("  {:<24} {}  receipt {}", s.suite, if s.passed { "pass" } else { "fail" }, s.receipt);
        for r in &s.reasons {
            println!("      {r}");
        }
    }
    if o.verified {
        println!("published to channel canary");
    }
}

fn main_() -> Result<i32, String> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = argv.first().cloned() else {
        print!("{USAGE}");
        return Ok(2);
    };
    let a = Args::parse(&argv[1..])?;
    match cmd.as_str() {
        "sandbox-job" => Ok(run::sandbox_job(Path::new(a.need(0, "job file")?), a.flag("--lo-up"))),
        "keygen" => {
            let k = sign::new_key(Path::new(a.need(0, "key file")?))?;
            println!("{}", sign::public_key_string(&k));
            Ok(0)
        }
        "sign-craft" => {
            let dir = PathBuf::from(a.need(0, "craft folder")?);
            let key = sign::load_key(Path::new(a.opt("--key").ok_or("--key is required")?))?;
            let h = sign::sign_craft_toml(&dir.join("craft.toml"), &key)?;
            println!("{h}  signed by {}", sign::public_key_string(&key));
            Ok(0)
        }
        "init" => {
            let dir = PathBuf::from(a.need(0, "hub folder")?);
            let pk = store::init(&dir, a.opt("--id").unwrap_or("local-hub"))?;
            println!("hub created at {}\npublic key {pk}\nedit {}/hub.toml (bases, serve command, suites) before verifying", dir.display(), dir.display());
            Ok(0)
        }
        "submit" => {
            let hub = Hub::open(Path::new(a.need(0, "hub folder")?))?;
            let h = hub.submit(Path::new(a.need(1, "craft folder")?))?;
            println!("submitted {h}");
            if a.flag("--verify") {
                let o = run::verify(&hub, &h)?;
                print_outcome(&o);
                return Ok(if o.verified { 0 } else { 1 });
            }
            Ok(0)
        }
        "verify" => {
            let hub = Hub::open(Path::new(a.need(0, "hub folder")?))?;
            let o = run::verify(&hub, &norm_hash(a.need(1, "craft hash")?)?)?;
            print_outcome(&o);
            Ok(if o.verified { 0 } else { 1 })
        }
        "verify-proof" => {
            if a.flag("--help") || argv[1..].iter().any(|x| x == "-h") {
                println!(
                    "usage: soma-hub verify-proof <proof.json> [--verifier-bin <path>] [--trust ed25519:<hex>]... [--craft-hash <h>] [--base-hash <h>] [--suite-hash <h>]\n\nVerifies a soma.replay_proof/0.1 deterministic replay receipt (Merkle root, pins, task status, optional verifier binary hash, and Ed25519 signature)."
                );
                return Ok(0);
            }
            // Fail closed on unknown flags or extra positional args so typos never bypass --trust / pins.
            for f in &a.flags {
                if f != "--help" {
                    return Err(format!("unknown flag for verify-proof: {f}"));
                }
            }
            if a.pos.len() != 1 {
                return Err(format!(
                    "verify-proof expects exactly 1 proof path, got {}",
                    a.pos.len()
                ));
            }
            let proof_path = Path::new(&a.pos[0]);
            let proof = ReplayProof::load_json(proof_path).map_err(|e| e.to_string())?;
            let craft_hash = match a.opt("--craft-hash") {
                Some(h) => norm_hash(h)?,
                None => proof.craft_hash.clone(),
            };
            let base_hash = match a.opt("--base-hash") {
                Some(h) => norm_hash(h)?,
                None => proof.base_hash.clone(),
            };
            let suite_hash = match a.opt("--suite-hash") {
                Some(h) => norm_hash(h)?,
                None => proof.suite_hash.clone(),
            };
            let trusted_owned = a.all("--trust");
            let trusted_refs: Vec<&str> = trusted_owned.iter().map(|s| s.as_str()).collect();
            let trusted = if trusted_refs.is_empty() {
                eprintln!("(signature trust not pinned: pass --trust ed25519:<hex> to enforce signer)");
                None
            } else {
                Some(trusted_refs.as_slice())
            };
            let verified = if let Some(bin) = a.opt("--verifier-bin") {
                verify_replay_proof_against_bin(&proof, Path::new(bin), &craft_hash, &base_hash, &suite_hash, proof.seed, trusted, true)
                    .map_err(|e| e.to_string())?
            } else {
                let expected = VerifyExpectation {
                    craft_hash: &craft_hash,
                    base_hash: &base_hash,
                    suite_hash: &suite_hash,
                    verifier_bin_hash: &proof.verifier_bin_hash,
                    seed: proof.seed,
                    trusted_keys: trusted,
                    require_all_passed: true,
                };
                verify_replay_proof(&proof, &expected).map_err(|e| e.to_string())?
            };
            let signer = verified.signer.as_deref().unwrap_or("unsigned");
            println!(
                "VERIFIED proof {}/{} passed  root {}  signer {signer}  duration {}us",
                verified.passed_count, verified.task_count, verified.merkle_root, verified.total_duration_us
            );
            Ok(0)
        }
        "status" => {
            let hub = Hub::open(Path::new(a.need(0, "hub folder")?))?;
            if let Some(h) = a.pos.get(1) {
                let st = hub.state(&norm_hash(h)?)?;
                println!("{}", st.canonical()?);
            } else {
                println!("hub {} key {}", hub.cfg.id, hub.public_key());
                for st in hub.all()? {
                    println!("{:<9} {:<7} {}@{}  {}", str_at(&st, &["status"]), str_at(&st, &["channel"]), str_at(&st, &["name"]), str_at(&st, &["version"]), str_at(&st, &["hash"]));
                }
            }
            Ok(0)
        }
        "promote" => {
            let hub = Hub::open(Path::new(a.need(0, "hub folder")?))?;
            let c = hub.promote(&norm_hash(a.need(1, "craft hash")?)?)?;
            println!("now in {c}");
            Ok(0)
        }
        "revoke" => {
            let hub = Hub::open(Path::new(a.need(0, "hub folder")?))?;
            let reason = a.opt("--reason").ok_or("--reason is required")?;
            hub.revoke(&norm_hash(a.need(1, "craft hash")?)?, reason)?;
            println!("revoked");
            Ok(0)
        }
        "serve" => {
            let root = PathBuf::from(a.need(0, "hub folder")?);
            let listen = match a.opt("--listen") {
                Some(l) => l.to_string(),
                None => Hub::open(&root).map(|h| h.cfg.listen).unwrap_or_else(|_| "127.0.0.1:7878".into()),
            };
            soma_hub::net::serve(&root, &listen)?;
            Ok(0)
        }
        "list" => {
            let src = Source::parse(a.need(0, "hub source")?)?;
            let trusted = a.all("--trust");
            let idx = if trusted.is_empty() {
                eprintln!("(index signature not checked: pass --trust KEY to check it)");
                src.get_json("index.json")?
            } else {
                soma_hub::pull::index(&src, &trusted)?
            };
            let base = a.opt("--base").map(norm_hash).transpose()?.unwrap_or_default();
            for e in search(&idx, a.opt("--q").unwrap_or(""), &base, a.opt("--channel").unwrap_or("")) {
                println!("{}", summary(&e));
            }
            Ok(0)
        }
        "pull" => {
            let src = Source::parse(a.need(0, "hub source")?)?;
            let want = a.need(1, "craft hash or name")?;
            let opt = Pull {
                trusted: a.all("--trust"),
                channel: a.opt("--channel").unwrap_or("stable").into(),
                bundle: a.opt("--bundle").map(PathBuf::from),
                into: PathBuf::from(a.opt("--into").unwrap_or(".")),
            };
            if opt.bundle.is_none() && a.opt("--into").is_none() {
                return Err("pass --bundle B.soma (stages it there) or --into DIR".into());
            }
            let dest = pull(&src, want, &opt)?;
            println!("staged {}", dest.display());
            if let Some(b) = &opt.bundle {
                println!("not live yet. Your own gate decides:\n  soma promote -C {} {} --verifier '<eval command>' --candidate <url serving base + craft>", b.display(), dest.display());
            }
            Ok(0)
        }
        "sync" => {
            let src = Source::parse(a.need(0, "hub source")?)?;
            let bundle = PathBuf::from(a.opt("--bundle").ok_or("--bundle is required")?);
            let bad = revoked_in_bundle(&bundle, &src, &a.all("--trust"))?;
            if bad.is_empty() {
                println!("no live craft is revoked");
                return Ok(0);
            }
            for (n, h, why) in &bad {
                println!("REVOKED live craft {n} {h}: {why}");
            }
            println!("roll back or promote an epoch without them (soma rollback -C {})", bundle.display());
            Ok(3)
        }
        "-h" | "--help" | "help" => {
            print!("{USAGE}");
            Ok(0)
        }
        other => Err(format!("unknown command {other:?}\n\n{USAGE}")),
    }
}

fn main() {
    match main_() {
        Ok(c) => std::process::exit(c),
        Err(e) => {
            eprintln!("soma-hub: {e}");
            std::process::exit(1);
        }
    }
}
