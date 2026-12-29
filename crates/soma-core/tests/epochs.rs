// SPDX-License-Identifier: Apache-2.0
//! Epoch history, receipts beside crafts, rolling back and forward, and the
//! experience log, on copies of the contract's example bundle.

use soma_core::bundle::open;
use soma_core::epoch::{activate, history, journal, rollback};
use soma_core::experience::{self, Filter, Record};
use soma_core::host::{new_id, now, Dir};
use soma_core::value::{parse_json, Value};
use std::path::{Path, PathBuf};

fn demo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../packages/soma-contract/examples/demo.soma")
}

fn copy(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        let dest = to.join(e.file_name());
        if e.file_type().unwrap().is_dir() { copy(&e.path(), &dest) } else { std::fs::copy(e.path(), dest).map(|_| ()).unwrap() }
    }
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Scratch {
        let dir = std::env::temp_dir().join(format!("soma-core-epochs-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        copy(&demo(), &dir);
        Scratch(dir)
    }
    fn fs(&self) -> Dir {
        Dir::new(&self.0)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const CRAFT: &str = "crafts/rust-nostd.craft";
const T: &str = "2026-12-05T19:00:00Z";

#[test]
fn history_lists_every_epoch() {
    let h = history(&Dir::new(demo())).unwrap();
    assert_eq!((h.live, h.live_ok, h.previous), (1, true, Some(0)));
    assert_eq!(h.epochs.iter().map(|e| e.n).collect::<Vec<_>>(), [0, 1]);
    let (e0, e1) = (&h.epochs[0], &h.epochs[1]);
    assert!(e0.chain_ok && e1.chain_ok, "{} {}", e0.problem, e1.problem);
    assert_eq!((e0.parent, e1.parent), (None, Some(0)));
    assert_eq!(e1.hash, "blake3:6ff32cace856460503f3802e3668f9de359da7820d8c876783a522bb2f8b8eb2");
    assert_eq!(e1.reason, "mount rust-nostd 0.1.0");
    assert_eq!(e1.created_at, "2026-12-05T17:06:00Z");
    assert_eq!(e1.crafts.len(), 1);
    assert_eq!((e1.crafts[0].name.as_str(), e1.crafts[0].version.as_str()), ("rust-nostd", "0.1.0"));
    assert_eq!(e1.scores, [("pass_rate".to_string(), 0.625), ("general_pass_rate".to_string(), 0.81)]);
    assert!(e0.crafts.is_empty());

    // A broken link shows on the epoch that has it; the list still reads.
    let s = Scratch::new("history-broken");
    let p = s.0.join("epochs/epoch_0000.toml");
    std::fs::write(&p, std::fs::read_to_string(&p).unwrap().replace("genesis: base only", "genesis")).unwrap();
    std::fs::write(s.0.join("epochs/epoch_0009.toml"), "not toml").unwrap();
    std::fs::write(s.0.join("epochs/notes.toml"), "x = 1").unwrap();
    let h = history(&s.fs()).unwrap();
    assert_eq!(h.epochs.iter().map(|e| e.n).collect::<Vec<_>>(), [0, 1, 9]);
    assert!(h.epochs[0].chain_ok);
    assert!(!h.epochs[1].chain_ok && h.epochs[1].problem.contains("parent hash"), "{}", h.epochs[1].problem);
    assert!(!h.epochs[2].chain_ok && !h.epochs[2].problem.is_empty());
    assert!(h.live_ok);
}

#[test]
fn receipts_beside_a_craft_are_read_and_checked() {
    let b = open(&Dir::new(demo())).unwrap();
    assert_eq!(b.previous_epoch, Some(0));
    let r = &b.crafts[0].receipts;
    assert_eq!(r.len(), 1);
    let r = &r[0];
    assert_eq!(r.path, format!("{CRAFT}/receipts/self.json"));
    assert_eq!(r.hash, "blake3:a6212688c684ebc0efc82c30e0b080a17fcd66176c6b7cdf198e62742d919625");
    assert_eq!((r.suite.as_str(), r.level.as_str(), r.primary_metric.as_str(), r.gate_passed), ("soma-coding@0.1.0", "self", "pass_rate", true));
    assert_eq!(r.baseline, [("pass_rate".to_string(), 0.5), ("general_pass_rate".to_string(), 0.81)]);
    assert_eq!(r.candidate[0], ("pass_rate".to_string(), 0.625));
    assert_eq!(r.verified, Ok(()));

    // A receipt the epoch does not list is shown with what is wrong with it;
    // it does not stop the bundle from opening.
    let s = Scratch::new("receipts");
    let text = std::fs::read_to_string(s.0.join(CRAFT).join("receipts/self.json")).unwrap();
    std::fs::write(s.0.join(CRAFT).join("receipts/peer-other-base.json"), text.replace("blake3:187caec5", "blake3:000caec5")).unwrap();
    std::fs::write(s.0.join(CRAFT).join("receipts/peer-lying.json"), text.replace("\"pass_rate\": 0.625", "\"pass_rate\": 0.5")).unwrap();
    std::fs::write(s.0.join(CRAFT).join("receipts/junk.json"), "{}").unwrap();
    let b = open(&s.fs()).unwrap();
    let by = |n: &str| b.crafts[0].receipts.iter().find(|r| r.path.ends_with(n)).unwrap().verified.clone();
    assert_eq!(b.crafts[0].receipts.len(), 4);
    assert!(by("peer-other-base.json").unwrap_err().contains("another base"));
    assert!(by("peer-lying.json").unwrap_err().contains("own numbers"));
    assert!(by("junk.json").unwrap_err().contains("schema"));
    assert_eq!(by("self.json"), Ok(()));

    // Non-.json entries in receipts/ are rejected by craft verification.
    std::fs::write(s.0.join(CRAFT).join("receipts/notes.txt"), "not a receipt").unwrap();
    assert!(open(&s.fs()).unwrap_err().contains("top-level .json"));
}

#[test]
fn rollback_and_forward_again() {
    let s = Scratch::new("rollback");
    let fs = s.fs();
    let b = rollback(&fs, T, "try the bare base").unwrap();
    assert_eq!((b.epoch, b.previous_epoch), (0, Some(1)));
    assert!(b.crafts.is_empty());
    let live = open(&fs).unwrap();
    assert_eq!((live.epoch, live.previous_epoch), (0, Some(1)));
    let m = std::fs::read_to_string(s.0.join("manifest.toml")).unwrap();
    assert!(m.contains("updated_at = \"2026-12-05T19:00:00Z\""), "{m}");
    // Nothing was deleted, and the way back is open.
    assert_eq!(history(&fs).unwrap().epochs.len(), 2);
    assert!(activate(&fs, 0, T, "").unwrap_err().contains("already live"));
    let b = activate(&fs, 1, "2026-12-05T19:01:00.5Z", "").unwrap();
    assert_eq!((b.epoch, b.crafts.len()), (1, 1));
    let j = journal(&fs).unwrap();
    assert_eq!(j.len(), 2);
    assert_eq!((j[0].action.as_str(), j[0].to, j[0].from, j[0].reason.as_str()), ("rollback", 0, Some(1), "try the bare base"));
    // With no reason given the journal carries the target epoch's own, as the harness writes it.
    assert_eq!((j[1].to, j[1].from, j[1].reason.as_str()), (1, Some(0), "mount rust-nostd 0.1.0"));
    assert!(activate(&fs, 0, "yesterday", "").unwrap_err().contains("RFC 3339"));
    assert!(activate(&fs, 7, T, "").unwrap_err().contains("epoch_0007.toml"));
    assert!(!s.0.join(".manifest.toml.tmp").exists());
}

#[test]
fn zero_padded_epoch_names_do_not_alias() {
    let s = Scratch::new("epoch-padding");
    std::fs::copy(s.0.join("epochs/epoch_0001.toml"), s.0.join("epochs/epoch_00001.toml")).unwrap();
    let h = history(&s.fs()).unwrap();
    assert_eq!(h.epochs.iter().map(|e| e.n).collect::<Vec<_>>(), [0, 1]);
}

#[test]
fn a_damaged_epoch_is_never_made_live() {
    let s = Scratch::new("damaged");
    let fs = s.fs();
    rollback(&fs, T, "").unwrap();
    std::fs::write(s.0.join(CRAFT).join("adapters/adapters.safetensors"), [9u8; 64]).unwrap();
    let before = std::fs::read(s.0.join("manifest.toml")).unwrap();
    assert!(activate(&fs, 1, T, "").unwrap_err().contains("content does not match"));
    assert_eq!(std::fs::read(s.0.join("manifest.toml")).unwrap(), before);
    assert_eq!(journal(&fs).unwrap().len(), 1);
}

#[test]
fn experience_log_round_trip() {
    let s = Scratch::new("experience");
    std::fs::create_dir_all(s.0.join("experience")).unwrap();
    let fs = s.fs();
    let turn = Record {
        id: new_id(),
        ts: "2026-12-05T19:00:00Z".into(),
        kind: "turn".into(),
        session: "chat-1".into(),
        data: parse_json(r#"{"prompt":"no_std alloc","reply":"use alloc::vec::Vec;"}"#).unwrap(),
        epoch: Some(1),
        crafts: vec!["blake3:65af".into()],
        reference: None,
    };
    experience::append(&fs, &turn).unwrap();
    let verdict = Record { id: new_id(), ts: "2026-12-06T08:00:00Z".into(), kind: "verdict".into(), data: parse_json(r#"{"passed":true,"verifier":"cargo test"}"#).unwrap(), crafts: vec![], reference: Some(turn.id.clone()), ..turn.clone() };
    experience::append(&fs, &verdict).unwrap();
    let other = Record { id: new_id(), kind: "note".into(), session: "chat-2".into(), data: Value::Obj(vec![]), ..turn.clone() };
    experience::append(&fs, &other).unwrap();
    // A torn last line after a crash is skipped.
    std::fs::OpenOptions::new().append(true).open(s.0.join("experience/2026-12-05.jsonl")).and_then(|mut f| std::io::Write::write_all(&mut f, b"{\"id\":\"x\",\"ts")).unwrap();
    assert_ne!(turn.id, verdict.id);
    assert_eq!(turn.id.len(), 32);
    assert_eq!(experience::read(&fs, &Filter::default()).unwrap().len(), 3);
    assert_eq!(experience::read(&fs, &Filter { session: "chat-1", ..Filter::default() }).unwrap().len(), 2);
    assert_eq!(experience::read(&fs, &Filter { since: "2026-12-06T00:00:00Z", ..Filter::default() }).unwrap(), [verdict.clone()]);
    let pairs = experience::verified_turns(&fs, Some(true), "").unwrap();
    assert_eq!(pairs, [(turn.clone(), verdict)]);
    assert!(experience::verified_turns(&fs, Some(false), "").unwrap().is_empty());
    assert!(experience::append(&fs, &Record { kind: "gossip".into(), ..turn.clone() }).unwrap_err().contains("unknown"));
    assert!(experience::append(&fs, &Record { ts: "2026-12-05T19:00:00Zjunk".into(), ..turn.clone() }).unwrap_err().contains("RFC 3339"));
    assert!(experience::append(&fs, &Record { ts: "2026-13-05T19:00:00Z".into(), ..turn.clone() }).unwrap_err().contains("RFC 3339"));
    let n = now();
    assert!(n.len() == 20 && n.starts_with("20") && n.ends_with('Z'), "{n}");
}
