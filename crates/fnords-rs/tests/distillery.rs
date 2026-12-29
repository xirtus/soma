//! The distillery must do what the Python `mlx_recover.distillery` does on scripted teachers:
//! same values, same file bytes. `tests/fixtures/distillery.json` is written by
//! `scripts/distillery_fixtures.py` from the Python package.

use fnords::distillery::craft::{self, OffPolicy};
use fnords::distillery::handbook::{self as hb, Check, Entry, Level, Seal, SealRefused};
use fnords::distillery::py::{self, Dumps, Py, PyRandom};
use fnords::distillery::teacher::{self, Ask, PolicyError, Teacher, TeacherSpec};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

fn fixture() -> Py {
    py::loads(include_str!("fixtures/distillery.json")).unwrap()
}

trait PyExt {
    fn at(&self, key: &str) -> &Py;
    fn list(&self) -> &[Py];
    fn s(&self) -> &str;
    fn n(&self) -> usize;
    fn strs(&self) -> Vec<String>;
}

impl PyExt for Py {
    fn at(&self, key: &str) -> &Py {
        self.get(key).unwrap_or_else(|| panic!("fixture has no {key:?}"))
    }
    fn list(&self) -> &[Py] {
        match self {
            Py::List(a) => a,
            other => panic!("not a list: {other:?}"),
        }
    }
    fn s(&self) -> &str {
        self.as_str().unwrap_or_else(|| panic!("not a string: {self:?}"))
    }
    fn n(&self) -> usize {
        self.as_i64().unwrap_or_else(|| panic!("not an int: {self:?}")) as usize
    }
    fn strs(&self) -> Vec<String> {
        self.list().iter().map(|x| x.s().to_string()).collect()
    }
}

/// Canonical text of a value, for comparing whole structures (key order aside).
fn canon(v: &Py) -> String {
    py::dumps(v, Dumps { indent: Some(1), sort_keys: true, unicode: true })
}

/// Text of a value with its key order, for outputs where order is part of the format.
fn ordered(v: &Py) -> String {
    py::dumps(v, Dumps { indent: Some(1), sort_keys: false, unicode: true })
}

fn strs(v: &[&str]) -> Py {
    Py::List(v.iter().map(|s| Py::str(*s)).collect())
}

/// Replies in a fixed cycle, recording every call (the Python tests' `Scripted`).
struct Scripted {
    replies: Vec<String>,
    calls: Vec<Py>,
}

impl Scripted {
    fn new(replies: Vec<String>) -> Self {
        Scripted { replies, calls: Vec::new() }
    }
    fn of(replies: &[&str]) -> Self {
        Self::new(replies.iter().map(|s| s.to_string()).collect())
    }
}

impl Teacher for Scripted {
    fn name(&self) -> &str {
        "scripted"
    }
    fn ask(&mut self, prompt: &str, o: Ask) -> anyhow::Result<String> {
        self.calls.push(Py::dict([
            ("prompt", Py::str(prompt)),
            ("system", Py::str(o.system)),
            ("temperature", Py::Float(o.temperature)),
            ("seed", o.seed.map_or(Py::Null, Py::int)),
        ]));
        Ok(self.replies[(self.calls.len() - 1) % self.replies.len()].clone())
    }
}

fn entry_in(d: &Py) -> Entry {
    Entry {
        key: d.at("key").s().into(),
        value: d.at("value").clone(),
        origin: d.at("origin").s().into(),
        quote: d.at("quote").s().into(),
        source: d.at("source").s().into(),
        checks: d.at("checks").list().iter().map(|c| Check { kind: c.at("kind").s().into(), passed: *c.at("passed") == Py::Bool(true), detail: c.at("detail").s().into() }).collect(),
        level: Level::parse(d.at("level").s()).unwrap(),
    }
}

fn entries_out(es: &[Entry]) -> Py {
    Py::List(es.iter().map(|e| e.to_py(false)).collect())
}

/// Files under `root`, by relative path.
fn tree(root: &Path) -> BTreeMap<String, String> {
    fn walk(dir: &Path, root: &Path, out: &mut BTreeMap<String, String>) {
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                walk(&p, root, out);
            } else {
                out.insert(p.strip_prefix(root).unwrap().to_string_lossy().into_owned(), std::fs::read_to_string(&p).unwrap());
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(root, root, &mut out);
    out
}

fn dirs(root: &Path) -> Vec<String> {
    fn walk(dir: &Path, root: &Path, out: &mut Vec<String>) {
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                out.push(p.strip_prefix(root).unwrap().to_string_lossy().into_owned());
                walk(&p, root, out);
            }
        }
    }
    let mut out = Vec::new();
    walk(root, root, &mut out);
    out.sort();
    out
}

fn expected_files(v: &Py) -> BTreeMap<String, String> {
    match v {
        Py::Dict(d) => d.iter().map(|(k, v)| (k.clone(), v.s().to_string())).collect(),
        _ => panic!("files"),
    }
}

// ---- the Python it leans on ---------------------------------------------------------------------

#[test]
fn text_helpers_match_python() {
    let fx = fixture();
    for c in fx.at("small").at("text").list() {
        let s = c.at("s").s();
        assert_eq!(hb::norm(s), c.at("norm").s(), "norm {s:?}");
        assert_eq!(hb::norm_quote(s), c.at("norm_quote").s(), "norm_quote {s:?}");
        assert_eq!(hb::slug_key(s), c.at("slug_key").s(), "slug_key {s:?}");
        assert_eq!(Py::Bool(hb::valid_key(s)), *c.at("key_ok"), "key {s:?}");
        assert_eq!(ordered(&Py::List(hb::parse_objects(s))), ordered(c.at("parse_objects")), "parse_objects {s:?}");
        assert_eq!(hb::parse_value(s), *c.at("parse_value"), "parse_value {s:?}");
        assert_eq!(strs(&py::splitlines(s)), *c.at("splitlines"), "splitlines {s:?}");
        assert_eq!(py::strip(s), c.at("strip").s(), "strip {s:?}");
        assert_eq!(py::tail_chars(s, 5), c.at("tail5").s(), "tail {s:?}");
    }
    for c in fx.at("small").at("str").list() {
        assert_eq!(py::loads(c.at("json").s()).unwrap().py_str(), c.at("str").s());
    }
    for c in fx.at("small").at("paths").list() {
        assert_eq!(py::path_str(Path::new(c.at("p").s())), c.at("str").s(), "{:?}", c.at("p"));
    }
    for c in fx.at("small").at("hostname").list() {
        assert_eq!(py::url_hostname(c.at("url").s()), c.at("host").s(), "{:?}", c.at("url"));
    }
}

#[test]
fn shlex_json_and_toml_match_python() {
    let fx = fixture();
    for c in fx.at("small").at("shlex").list() {
        let s = c.at("s").s();
        match (py::shlex_split(s), c.at("argv")) {
            (Ok(argv), want @ Py::List(_)) => assert_eq!(Py::List(argv.iter().map(Py::str).collect()), *want, "{s:?}"),
            (Err(e), Py::Null) => assert_eq!(e.to_string(), c.at("error").s(), "{s:?}"),
            (got, want) => panic!("shlex {s:?}: {got:?} vs {want:?}"),
        }
    }
    for c in fx.at("small").at("dumps").list() {
        let v = py::loads(c.at("json").s()).unwrap();
        assert_eq!(py::dumps(&v, Dumps::default()), c.at("compact").s());
        assert_eq!(py::dumps(&v, Dumps { unicode: true, ..Default::default() }), c.at("unicode").s());
        assert_eq!(py::dumps_indent(&v), c.at("indent").s());
        assert_eq!(py::dumps(&v, Dumps { indent: Some(1), sort_keys: true, unicode: false }), c.at("indent_sorted").s());
    }
    for c in fx.at("small").at("toml").list() {
        let text = py::toml_dumps(c.at("doc")).unwrap();
        assert_eq!(text, c.at("text").s());
        let _: toml::Value = toml::from_str(&text).unwrap();
    }
}

#[test]
fn random_matches_cpython() {
    for c in fixture().at("small").at("random").list() {
        let (seed, n, k) = (c.at("seed").as_i64().unwrap() as u64, c.at("n").n(), c.at("k").n());
        let mut r = PyRandom::new(seed);
        let picked = r.sample(n, k);
        let mut order: Vec<usize> = (0..n).collect();
        r.shuffle(&mut order);
        let ints = |v: &[usize]| Py::List(v.iter().map(|i| Py::int(*i)).collect());
        assert_eq!(ints(&picked), *c.at("sample"), "sample seed={seed} n={n} k={k}");
        assert_eq!(ints(&order), *c.at("shuffle"), "shuffle seed={seed} n={n}");
    }
}

// ---- handbook -----------------------------------------------------------------------------------

#[test]
fn extraction_matches_python() {
    for c in fixture().at("handbook").at("extract").list() {
        let mut t = Scripted::new(c.at("replies").strs());
        let entries = hb::extract_from_source(&mut t, "spec.md", c.at("source").s(), c.at("chunk_chars").n()).unwrap();
        assert_eq!(ordered(&entries_out(&entries)), ordered(c.at("entries")));
        assert_eq!(canon(&Py::List(t.calls)), canon(c.at("calls")));
    }
}

#[test]
fn proposals_match_python() {
    for c in fixture().at("handbook").at("propose").list() {
        let mut t = Scripted::new(c.at("replies").strs());
        let Py::Float(min_agree) = *c.at("min_agree") else { panic!() };
        let e = hb::propose_from_teacher(&mut t, c.at("key").s(), c.at("question").s(), c.at("samples").n(), min_agree).unwrap();
        assert_eq!(ordered(&e.to_py(false)), ordered(c.at("entry")));
        assert_eq!(canon(&Py::List(t.calls)), canon(c.at("calls")));
    }
}

#[test]
fn resolution_matches_python() {
    for c in fixture().at("handbook").at("resolve").list() {
        let entries = c.at("entries").list().iter().map(entry_in).collect();
        let (sealed, rejected) = hb::resolve(entries, Level::parse(c.at("min_level").s()).unwrap());
        assert_eq!(ordered(&entries_out(&sealed)), ordered(c.at("sealed")));
        assert_eq!(ordered(&entries_out(&rejected)), ordered(c.at("rejected")));
    }
}

/// Tests that change the working directory take this, so relative paths do not race.
static CWD: Mutex<()> = Mutex::new(());

#[test]
fn sealed_handbooks_are_byte_identical_to_python() {
    let _guard = CWD.lock().unwrap_or_else(|e| e.into_inner());
    let home = std::env::current_dir().unwrap();
    for (i, c) in fixture().at("handbook").at("seal").list().iter().enumerate() {
        let tmp = tempfile::tempdir().unwrap();
        std::env::set_current_dir(tmp.path()).unwrap();
        let out = Path::new(c.at("out").s());
        let mut seal = Seal::new(out, c.at("name").s(), c.at("version").s(), c.at("license").s(), c.at("entries").list().iter().map(entry_in).collect());
        if let Py::Dict(d) = c.at("sources") {
            seal.sources = d.iter().map(|(k, v)| (k.clone(), v.s().to_string())).collect();
        }
        seal.teacher = Some(c.at("teacher").clone()).filter(|t| *t != Py::Null);
        seal.min_level = Level::parse(c.at("min_level").s()).unwrap();
        seal.verify = c.at("verify").as_str();
        seal.created_at = Some(c.at("created_at").s().to_string());
        let got = hb::seal(seal);
        std::env::set_current_dir(&home).unwrap();
        match (got, c.at("error")) {
            (Ok(summary), Py::Null) => {
                assert_eq!(ordered(&summary), ordered(c.at("summary")), "case {i}: summary");
                let root = tmp.path().join(out);
                let book = fnords::distillery::handbook::read_fact(&root, "facts").unwrap();
                assert!(matches!(book, Py::Dict(_)));
            }
            (Err(e), Py::Str(want)) => {
                assert!(e.is::<SealRefused>(), "case {i}: {e:#}");
                assert_eq!(e.to_string(), *want, "case {i}");
            }
            (got, want) => panic!("case {i}: got {got:?}, python gave {want:?}"),
        }
        assert_eq!(tree(tmp.path()), expected_files(c.at("files")), "case {i}: files");
    }
}

#[test]
fn entry_commands_match_python() {
    // Spawns shells: without the lock one can start in a test's temporary cwd as it is deleted.
    let _guard = CWD.lock().unwrap_or_else(|e| e.into_inner());
    for c in fixture().at("handbook").at("command").list() {
        let mut e = Entry::new("hda.corbsize.offset", c.at("value").clone(), "teacher_proposed");
        let ok = hb::check_command(&mut e, c.at("command").s(), Duration::from_secs(120)).unwrap();
        assert_eq!(Py::Bool(ok), *c.at("ok"), "{:?}", c.at("command"));
        assert_eq!(ordered(e.to_py(false).at("checks")), ordered(c.at("checks")), "{:?}", c.at("command"));
    }
    let mut slow = Entry::new("k", Py::int(1), "source");
    assert!(!hb::check_command(&mut slow, "sleep 5", Duration::from_millis(50)).unwrap());
    assert_eq!(slow.checks[0].detail, "TimeoutExpired(['sleep', '5'], 0.05)");
}

// ---- craft and teachers -------------------------------------------------------------------------

#[test]
fn offpolicy_datasets_are_byte_identical_to_python() {
    for (i, c) in fixture().at("craft").list().iter().enumerate() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().join("d").join("train.jsonl");
        let mut t = Scripted::new(c.at("replies").strs());
        let drop = c.at("drop").strs();
        let keep = |_: &str, a: &str| !drop.iter().any(|d| d == a);
        let Py::Float(ratio) = *c.at("ratio") else { panic!() };
        let replay: Vec<Py> = py::splitlines(c.at("replay").s()).into_iter().filter(|l| !py::strip(l).is_empty()).map(|l| py::loads(l).unwrap()).collect();
        let opts = OffPolicy { replay, replay_ratio: ratio, keep: (!drop.is_empty()).then_some(&keep), system: c.at("system").s(), seed: c.at("seed").as_i64().unwrap() as u64 };
        let mut summary = craft::build_offpolicy_dataset(&c.at("prompts").strs(), &mut t, &out, opts).unwrap();
        assert_eq!(std::fs::read_to_string(&out).unwrap(), c.at("train").s(), "case {i}: train.jsonl");
        assert_eq!(summary.at("dataset").s(), py::path_str(&out));
        summary.set("dataset", Py::str("d/train.jsonl"));
        assert_eq!(ordered(&summary), ordered(c.at("summary")), "case {i}: summary");
        assert_eq!(canon(&Py::List(t.calls)), canon(c.at("calls")), "case {i}: calls");
    }
    let err = craft::build_offpolicy_dataset(&[], &mut Scripted::of(&["a"]), Path::new("/nonexistent/x.jsonl"), OffPolicy { replay_ratio: 1.0, ..Default::default() });
    assert_eq!(err.unwrap_err().to_string(), "replay_ratio must be in [0, 1)");
}

#[test]
fn mode_selection_matches_python() {
    let fx = fixture();
    let tmp = tempfile::tempdir().unwrap();
    let Py::Dict(toks) = fx.at("tokenizers") else { panic!() };
    for (name, body) in toks {
        let p = tmp.path().join(name);
        if name.ends_with(".json") {
            std::fs::write(p, body.s()).unwrap();
        } else {
            std::fs::create_dir(&p).unwrap();
            std::fs::write(p.join("tokenizer.json"), body.s()).unwrap();
        }
    }
    let path = |v: &Py| v.as_str().map(|s| if s.is_empty() { String::new() } else { tmp.path().join(s).to_string_lossy().into_owned() });
    for c in fx.at("modes").list() {
        let (t, s) = (path(c.at("teacher")), path(c.at("student")));
        let (mode, reason) = craft::choose_mode(t.as_deref(), s.as_deref(), *c.at("scores") == Py::Bool(true), *c.at("has_teacher") == Py::Bool(true));
        assert_eq!((mode, reason), (c.at("mode").s(), c.at("reason").s()));
    }
}

#[test]
fn teacher_policy_matches_python() {
    for c in fixture().at("teachers").list() {
        let parsed = teacher::parse_teachers(c.at("toml").s());
        let Py::Dict(want) = c.at("specs") else {
            let e = parsed.expect_err("python refused this teachers.toml");
            assert!(e.is::<PolicyError>(), "{e:#}");
            if c.at("error").s() != "TypeError" {
                assert_eq!(e.to_string(), c.at("error").s());
            }
            continue;
        };
        let specs = parsed.unwrap();
        assert_eq!(specs.len(), want.len());
        for (name, w) in want {
            let spec = &specs[name];
            assert_eq!(ordered(&spec.record()), ordered(w.at("record")), "{name}");
            assert_eq!(Py::Bool(spec.scores_tokens), *w.at("scores_tokens"), "{name}");
            assert_eq!(spec.tokenizer(), w.at("tokenizer").s(), "{name}");
            for (override_, want) in [false, true].into_iter().zip(w.at("trainable").list()) {
                let got = spec.require_trainable(override_).map_or_else(|e| Py::str(e.to_string()), |_| Py::Null);
                assert_eq!(got, *want, "{name} override={override_}");
            }
        }
    }
    // Closed, API-only models do not load at all.
    assert!(TeacherSpec::new("closed", "", "proprietary").unwrap_err().to_string().contains("open-weight"));
    assert!(TeacherSpec::new("x", "org/model", "").unwrap_err().to_string().contains("licence"));
    let mut vendor = TeacherSpec::new("nemotron", "nvidia/some-nemotron", "nvidia-open-model-license").unwrap();
    assert!(vendor.require_trainable(false).unwrap_err().to_string().contains("not one of the plainly permissive"));
    vendor.outputs_trainable = "yes".into();
    vendor.require_trainable(false).unwrap();
    assert!(vendor.scores_tokens);
}

// ---- the Python unit tests that fixtures do not already cover -----------------------------------

const SOURCE: &str = "## HDA controller registers\nGCAP   offset 0x00, 2 bytes   Global Capabilities\nGCTL   offset 0x08, 4 bytes   Global Control\nThe CORB size register CORBSIZE lives at offset 0x4E.\n";

#[test]
fn quotes_survive_dropped_backticks_and_trailing_ellipsis() {
    let src = "Merging produces a new craft with `provenance.method = \"merge\"` and parents listed.";
    let mut e = Entry::new("provenance.method", Py::str("merge"), "source").quoted("new craft with provenance.method = \"merge\"...", "");
    assert!(hb::check_source_match(&mut e, src));
}

#[test]
fn seal_keeps_only_what_earned_its_level() {
    let tmp = tempfile::tempdir().unwrap();
    let mut good = Entry::new("hda.gctl.offset", Py::str("0x08"), "source").quoted("GCTL   offset 0x08", "spec.md");
    assert!(hb::check_source_match(&mut good, SOURCE));
    good.level = Level::Verified;
    let guess = hb::propose_from_teacher(&mut Scripted::of(&[r#"{"value": "0x4E"}"#]), "hda.corbsize.offset", "?", 5, 0.8).unwrap();
    assert_eq!((guess.level, &guess.value), (Level::Consistent, &Py::str("0x4E")));
    let junk = Entry::new("hda.statests.offset", Py::str("0x0E"), "source").quoted("nope", "spec.md");
    let out = tmp.path().join("amd-hda.handbook");
    let all = vec![good, guess, junk];

    let mut seal = Seal::new(&out, "amd-hda", "0.1.0", "Apache-2.0", all.clone());
    seal.sources = vec![("spec.md".into(), fnords::contract::hash_bytes(SOURCE.as_bytes()))];
    let s = hb::seal(seal).unwrap();
    assert_eq!((s.at("sealed").n(), s.at("rejected").n()), (1, 2));
    assert_eq!(hb::read_fact(&out, "facts.hda.gctl.offset").unwrap(), Py::str("0x08"));
    assert_eq!(hb::read_fact(&out, "evidence").unwrap().at("hda.gctl.offset").at("level").s(), "verified");
    assert_eq!(s.at("hash").s(), fnords::contract::tree_hash(&out).unwrap());
    let rejected = py::loads(&std::fs::read_to_string(tmp.path().join("amd-hda.handbook.rejected.json")).unwrap()).unwrap();
    let mut keys: Vec<&str> = rejected.list().iter().map(|r| r.at("key").s()).collect();
    keys.sort();
    assert_eq!(keys, ["hda.corbsize.offset", "hda.statests.offset"]);
    assert_eq!(tree(&out).into_keys().collect::<Vec<_>>(), ["evidence.json", "facts.json", "handbook.toml"]);

    // Opting in lets self-consistent teacher knowledge through, labelled as such.
    let mut seal = Seal::new(&out, "amd-hda", "0.1.0", "Apache-2.0", all);
    seal.min_level = Level::Consistent;
    let s = hb::seal(seal).unwrap();
    assert_eq!(py::dumps(s.at("levels"), Dumps::default()), r#"{"verified": 1, "consistent": 1}"#);
}

#[test]
fn empty_values_are_not_sealed_facts() {
    let mut e = Entry::new("empty.value", Py::str("  \t "), "source").quoted("GCTL offset 0x08", "spec.md");
    assert!(!hb::check_source_match(&mut e, SOURCE));
    let mut t = Scripted::of(&[r#"[{"key":"empty.value","value":"","quote":"GCTL offset 0x08"}]"#]);
    let entries = hb::extract_from_source(&mut t, "spec.md", SOURCE, 2000).unwrap();
    assert!(entries.is_empty(), "{entries:?}");
    let (sealed, rejected) = hb::resolve(vec![Entry::new("k", Py::str(""), "source").at(Level::Verified)], Level::Verified);
    assert!(sealed.is_empty());
    assert_eq!(rejected.len(), 1);
    assert!(hb::extract_from_source(&mut Scripted::of(&[""]), "spec.md", SOURCE, 0).is_err());
}

#[test]
fn failed_verify_preserves_existing_handbook() {
    let tmp = tempfile::tempdir().unwrap();
    let out = tmp.path().join("h.handbook");
    let entry = || vec![Entry::new("k", Py::int(1), "source").at(Level::Verified)];
    hb::seal(Seal::new(&out, "h", "0.1.0", "MIT", entry())).unwrap();
    let before = tree(&out);
    let mut seal = Seal::new(&out, "h", "0.2.0", "MIT", entry());
    seal.verify = Some("sh -c 'exit 1'");
    let err = hb::seal(seal).unwrap_err();
    assert!(err.is::<SealRefused>() && err.to_string().contains("verify command failed"), "{err:#}");
    assert_eq!(tree(&out), before);
}

#[test]
fn failed_verify_seals_nothing() {
    let tmp = tempfile::tempdir().unwrap();
    let out = tmp.path().join("h.handbook");
    let entry = || vec![Entry::new("k", Py::int(1), "source").at(Level::Verified)];
    for verify in ["sh -c 'exit 1'", "definitely-not-a-command-fnords"] {
        let mut seal = Seal::new(&out, "h", "0.1.0", "MIT", entry());
        seal.verify = Some(verify);
        let e = hb::seal(seal).unwrap_err();
        assert!(e.is::<SealRefused>() && e.to_string().contains("verify command failed"), "{e:#}");
        assert!(!out.exists());
    }
    let e = hb::seal(Seal::new(&out, "h", "0.1.0", "MIT", vec![Entry::new("k", Py::int(1), "source")])).unwrap_err();
    assert!(e.to_string().contains("nothing to seal"));
}

#[test]
fn source_paths_with_dotdot_are_read() {
    let _guard = CWD.lock().unwrap_or_else(|e| e.into_inner());
    let home = std::env::current_dir().unwrap();
    let tmp = tempfile::tempdir().unwrap();
    for d in ["docs/.hidden", "docs/sub", "work"] {
        std::fs::create_dir_all(tmp.path().join(d)).unwrap();
    }
    for f in ["docs/a.md", "docs/.hidden/b.md", "docs/sub/z.rs", "docs/sub/B.TXT", "docs/c.png", "docs/.d.md", "docs/noext"] {
        std::fs::write(tmp.path().join(f), "x").unwrap();
    }
    std::env::set_current_dir(tmp.path().join("work")).unwrap();
    let names = |p: &str| fnords::distillery::cli::source_files(&[p.into()]).map(|v| v.iter().map(|f| py::path_str(f)).collect::<Vec<_>>());
    let got = (names("../docs/a.md"), names("../docs"), names("../docs/c.png"), names("../nope.md"));
    std::env::set_current_dir(home).unwrap();
    assert_eq!(got.0.unwrap(), ["../docs/a.md"]);
    assert_eq!(got.1.unwrap(), ["../docs/a.md", "../docs/sub/B.TXT", "../docs/sub/z.rs"]);
    assert_eq!(got.2.unwrap(), ["../docs/c.png"]); // a file named outright is always read
    assert_eq!(got.3.unwrap_err().to_string(), "--source ../nope.md does not exist");
}

// ---- the CLI against a mock OpenAI-compatible endpoint ------------------------------------------

struct Mock {
    base: String,
    log: Arc<Mutex<Vec<Py>>>,
}

/// Serves `/v1/chat/completions`: the reply is the first rule whose `contains` is in the user message.
fn mock_server(rules: &Py, default_reply: &str) -> Mock {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://127.0.0.1:{}/v1", listener.local_addr().unwrap().port());
    let log = Arc::new(Mutex::new(Vec::new()));
    let (rules, default_reply, shared) = (rules.clone(), default_reply.to_string(), log.clone());
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let path = line.split_whitespace().nth(1).unwrap_or("").to_string();
            let mut headers = BTreeMap::new();
            loop {
                line.clear();
                reader.read_line(&mut line).unwrap();
                match line.trim_end().split_once(':') {
                    Some((k, v)) => headers.insert(k.to_lowercase(), v.trim().to_string()),
                    None => break,
                };
            }
            let mut body = vec![0u8; headers["content-length"].parse().unwrap()];
            reader.read_exact(&mut body).unwrap();
            let body = String::from_utf8(body).unwrap();
            let user = py::loads(&body).unwrap().at("messages").list().last().unwrap().at("content").s().to_string();
            let reply = rules.list().iter().find(|r| user.contains(r.at("contains").s())).map_or(default_reply.as_str(), |r| r.at("reply").s());
            shared.lock().unwrap().push(Py::dict([
                ("path", Py::str(path)),
                ("authorization", headers.get("authorization").map_or(Py::Null, Py::str)),
                ("content_type", headers.get("content-type").map_or(Py::Null, Py::str)),
                ("body", Py::str(body)),
            ]));
            let msg = Py::dict([("role", Py::str("assistant")), ("content", Py::str(reply))]);
            let data = py::dumps(&Py::dict([("choices", Py::List(vec![Py::dict([("message", msg)])]))]), Dumps::default());
            let _ = write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{data}", data.len());
        }
    });
    Mock { base, log }
}

fn mask(text: &str) -> String {
    let hashes = regex::Regex::new("blake3:[0-9a-f]{64}").unwrap();
    let created = regex::Regex::new(r#"created_at = "[^"]*""#).unwrap();
    created.replace_all(&hashes.replace_all(text, "<hash>"), "created_at = \"<now>\"").into_owned()
}

#[test]
fn cli_matches_python_against_a_mock_endpoint() {
    let fx = fixture();
    let cli = fx.at("cli");
    for (i, c) in cli.at("cases").list().iter().enumerate() {
        let argv = c.at("argv").strs();
        let server = mock_server(c.at("rules"), cli.at("default_reply").s());
        let tmp = tempfile::tempdir().unwrap();
        let Py::Dict(inputs) = cli.at("inputs") else { panic!() };
        for (name, text) in inputs {
            let p = tmp.path().join(name);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, text.s()).unwrap();
        }
        std::fs::write(tmp.path().join("teachers.toml"), cli.at("teachers").s().replace("{BASE}", &server.base)).unwrap();
        let before = tree(tmp.path());
        let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_fnords"));
        cmd.arg("distillery").args(&argv).current_dir(tmp.path()).env("TEACHER_API_KEY", "sk-test");
        for (k, _) in std::env::vars().filter(|(k, _)| k.to_lowercase().contains("proxy")) {
            cmd.env_remove(k);
        }
        let out = cmd.output().unwrap();
        let (stdout, stderr) = (String::from_utf8(out.stdout).unwrap(), String::from_utf8(out.stderr).unwrap());
        assert_eq!(out.status.code(), Some(c.at("code").n() as i32), "case {i} {argv:?}: exit code\n{stderr}");
        assert_eq!(mask(&stdout), c.at("stdout").s(), "case {i} {argv:?}: stdout");
        assert_eq!(stderr, c.at("stderr").s(), "case {i} {argv:?}: stderr");
        let new: BTreeMap<String, String> = tree(tmp.path()).into_iter().filter(|(k, _)| !before.contains_key(k)).map(|(k, v)| (k, mask(&v))).collect();
        assert_eq!(new, expected_files(c.at("files")), "case {i} {argv:?}: files");
        assert_eq!(Py::List(dirs(tmp.path()).iter().map(Py::str).collect()), *c.at("dirs"), "case {i} {argv:?}: directories");
        assert_eq!(ordered(&Py::List(server.log.lock().unwrap().clone())), ordered(c.at("requests")), "case {i} {argv:?}: requests sent to the teacher");

        // What the masks hid: the summary's hash is the handbook's tree hash, and every source hash is real.
        if argv[0] == "handbook" && out.status.code() == Some(0) {
            let summary = py::loads(&stdout).unwrap();
            let book = tmp.path().join(summary.at("handbook").s());
            assert_eq!(summary.at("hash").s(), fnords::contract::tree_hash(&book).unwrap());
            let meta: toml::Value = toml::from_str(&std::fs::read_to_string(book.join("handbook.toml")).unwrap()).unwrap();
            let sources = meta["sources"].as_array().unwrap();
            assert!(!sources.is_empty());
            for s in sources {
                let bytes = std::fs::read(tmp.path().join(s["path"].as_str().unwrap())).unwrap();
                assert_eq!(s["hash"].as_str().unwrap(), fnords::contract::hash_bytes(&bytes));
            }
            assert_eq!(meta["created_at"].as_str().unwrap().len(), 20);
        }
    }
}

#[test]
fn endpoint_errors_are_reported() {
    let mut spec = TeacherSpec::new("down", "org/open", "MIT").unwrap();
    spec.base_url = "http://127.0.0.1:9/v1".into();
    let mut t = teacher::OpenAICompatTeacher::with_timeout(spec.clone(), Duration::from_secs(2));
    assert!(t.ask("hi", Ask::default()).unwrap_err().to_string().contains("teacher 'down'"));
    spec.api_key_env = "FNORDS_TEST_KEY_THAT_IS_NOT_SET".into();
    let mut t = teacher::OpenAICompatTeacher::new(spec);
    assert!(t.ask("hi", Ask::default()).unwrap_err().to_string().contains("FNORDS_TEST_KEY_THAT_IS_NOT_SET"));
}
