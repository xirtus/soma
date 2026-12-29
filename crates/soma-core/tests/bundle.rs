// SPDX-License-Identifier: Apache-2.0
//! The contract's example bundle (packages/soma-contract/examples/demo.soma,
//! written by the Python package) opens and verifies; every kind of tampering
//! is caught.

use soma_core::bundle::{base_hash, open, tree_hash};
use soma_core::host::Dir;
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

/// A copy of the example bundle to break.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Scratch {
        let dir = std::env::temp_dir().join(format!("soma-core-test-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        copy(&demo(), &dir);
        Scratch(dir)
    }
    fn edit(&self, path: &str, from: &str, to: &str) {
        let p = self.0.join(path);
        let text = std::fs::read_to_string(&p).unwrap();
        assert!(text.contains(from), "{path} has no {from}");
        std::fs::write(p, text.replacen(from, to, 1)).unwrap();
    }
    fn error(&self) -> String {
        open(&Dir::new(&self.0)).err().unwrap_or_default()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const CRAFT: &str = "crafts/rust-nostd.craft";

#[test]
fn example_bundle_verifies() {
    let b = open(&Dir::new(demo())).unwrap();
    assert_eq!((b.name.as_str(), b.epoch), ("demo", 1));
    assert_eq!(b.epoch_hash, "blake3:6ff32cace856460503f3802e3668f9de359da7820d8c876783a522bb2f8b8eb2");
    assert_eq!(b.spine.hash, "blake3:187caec50138ffb1062206e0a5e2e9d64de0e580a76b49fdba63e8924b793ed2");
    assert_eq!(b.spine.quantization, "mlx-4bit");
    assert_eq!(b.crafts.len(), 1);
    let c = &b.crafts[0];
    assert_eq!((c.name.as_str(), c.version.as_str(), c.kind.as_str(), c.mount.as_str()), ("rust-nostd", "0.1.0", "lora", "on_demand"));
    assert_eq!(c.hash, "blake3:65afb293a177fb0e366a4c9e8b3394a7d62e70165049126db7075fbc3887bf37");
    assert_eq!(c.dir, CRAFT);
    assert_eq!(c.weights, ["adapters/adapters.safetensors"]);
    assert_eq!(c.domains, ["rust"]);
    assert_eq!(c.keywords, ["no_std", "panic_handler", "alloc"]);
    assert_eq!(c.exclusive_group, "lang");
}

#[test]
fn reformatting_changes_nothing() {
    // The hash is of the parsed document, so comments, spacing and key order
    // on disk do not matter.
    let s = Scratch::new("reformat");
    s.edit("epochs/epoch_0001.toml", "epoch = 1\nparent = 0\n", "# moved\nparent    =   0\nepoch = 1\n");
    s.edit(&format!("{CRAFT}/craft.toml"), "rank = 16", "rank = 1_6 # same number");
    assert_eq!(s.error(), "");
}

#[test]
fn tampering_is_caught() {
    let cases: [(&str, &dyn Fn(&Scratch), &str); 13] = [
        ("epoch-edited", &|s| s.edit("epochs/epoch_0001.toml", "mount rust-nostd 0.1.0", "mount rust-nostd 0.1.1"), "manifest.toml says"),
        ("parent-edited", &|s| s.edit("epochs/epoch_0000.toml", "genesis: base only", "genesis"), "parent hash does not match"),
        ("epoch-number", &|s| s.edit("manifest.toml", "active_epoch = 1", "active_epoch = 0"), "manifest.toml says"),
        ("craft-edited", &|s| s.edit(&format!("{CRAFT}/craft.toml"), "rank = 16", "rank = 64"), "craft hash is"),
        ("weights-changed", &|s| std::fs::write(s.0.join(CRAFT).join("adapters/adapters.safetensors"), [7u8; 64]).unwrap(), "content does not match"),
        ("file-missing", &|s| std::fs::remove_file(s.0.join(CRAFT).join("adapters/adapter_config.json")).unwrap(), "missing"),
        ("file-added", &|s| std::fs::write(s.0.join(CRAFT).join("adapters/extra.json"), "{}").unwrap(), "not declared"),
        ("code-added", &|s| std::fs::write(s.0.join(CRAFT).join("run.py"), "print(1)").unwrap(), "not declared"),
        ("receipt-edited", &|s| s.edit(&format!("{CRAFT}/receipts/self.json"), "\"pass_rate\": 0.625", "\"pass_rate\": 0.9"), "receipt hash is"),
        ("schema-version", &|s| s.edit("manifest.toml", "soma.manifest/0.1", "soma.manifest/9.0"), "this reader wants"),
        ("no-epoch-file", &|s| std::fs::remove_file(s.0.join("epochs/epoch_0001.toml")).unwrap(), "epoch_0001.toml"),
        ("datetime", &|s| s.edit("manifest.toml", "updated_at = \"2026-12-05T17:06:01Z\"", "updated_at = 2026-12-05T17:06:01Z"), "dates and times"),
        ("bad-hash", &|s| s.edit("manifest.toml", "blake3:6ff3", "sha256:6ff3"), "invalid manifest"),
    ];
    for (name, f, want) in cases {
        let s = Scratch::new(name);
        f(&s);
        let e = s.error();
        assert!(e.contains(want), "{name}: {e:?}");
    }
    // Valid top-level .json receipts are still accepted beside a craft.
    let s = Scratch::new("receipt-added");
    std::fs::write(s.0.join(CRAFT).join("receipts/hub.json"), "{}").unwrap();
    assert_eq!(s.error(), "");

    // Dotfiles and non-receipt entries in receipts/ are rejected.
    let s = Scratch::new("dotfile");
    std::fs::write(s.0.join(CRAFT).join(".DS_Store"), "x").unwrap();
    assert!(s.error().contains("dotfiles are not allowed"), "{}", s.error());

    let s = Scratch::new("bad-receipt-name");
    std::fs::write(s.0.join(CRAFT).join("receipts/notes.txt"), "x").unwrap();
    assert!(s.error().contains("top-level .json"), "{}", s.error());
}

#[test]
fn signed_manifest_verifies_and_tampering_is_rejected() {
    let s = Scratch::new("signed-manifest");
    let path = s.0.join("manifest.toml");
    let doc = soma_core::toml::parse(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let signed = soma_core::sig::sign_doc(&doc, &"11".repeat(32)).unwrap();
    std::fs::write(&path, soma_core::toml::write(&signed).unwrap()).unwrap();
    assert_eq!(s.error(), "");
    let text = std::fs::read_to_string(&path).unwrap().replace("2026-12-05T17:06:01Z", "2026-12-05T17:06:02Z");
    std::fs::write(&path, text).unwrap();
    assert!(s.error().contains("bad signature"), "{}", s.error());

    let s = Scratch::new("signed-epoch");
    let epath = s.0.join("epochs/epoch_0001.toml");
    let doc = soma_core::toml::parse(&std::fs::read_to_string(&epath).unwrap()).unwrap();
    let signed = soma_core::sig::sign_doc(&doc, &"22".repeat(32)).unwrap();
    std::fs::write(&epath, soma_core::toml::write(&signed).unwrap()).unwrap();
    assert_eq!(s.error(), "");
    let text = std::fs::read_to_string(&epath).unwrap().replace("mount rust-nostd 0.1.0", "mount rust-nostd 0.1.0 ");
    std::fs::write(&epath, text).unwrap();
    assert!(s.error().contains("bad signature"), "{}", s.error());
}

#[cfg(unix)]
#[test]
fn symlinks_are_refused() {
    let s = Scratch::new("symlink");
    std::os::unix::fs::symlink("/etc/hosts", s.0.join(CRAFT).join("adapters/link.json")).unwrap();
    assert!(s.error().contains("symbolic links"), "{}", s.error());
}

#[test]
fn tree_hash_matches_python() {
    // soma-contract hash packages/soma-contract/examples/demo.soma/crafts/rust-nostd.craft/adapters
    let got = tree_hash(&Dir::new(demo()), "crafts/rust-nostd.craft/adapters").unwrap();
    assert_eq!(got, "blake3:f446bcbda16f6d5dcc45e5b4c72c27a27062e63758d618f26b77794e811a9858");
}

#[test]
fn base_hash_leaves_out_the_documents_that_describe_the_folder() {
    // Contract A2: base.toml states the folder's hash, so it is not part of it (weights.toml: 0.3 draft).
    // A folder without them hashes as before. Same cases as the Python test of the same name.
    let root = std::env::temp_dir().join(format!("soma-core-base-hash-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join("base/sub")).unwrap();
    std::fs::write(root.join("base/model.safetensors"), b"weights").unwrap();
    std::fs::write(root.join("base/config.json"), "{}").unwrap();
    std::fs::write(root.join("base/sub/base.toml"), "not at the top level: hashed like any file").unwrap();
    let fs = Dir::new(&root);
    let plain = tree_hash(&fs, "base").unwrap();
    // The value Python computes for the same three files.
    assert_eq!(plain, "blake3:d58952ec8c0bbaba1d83de72761d3facd216af6c4f2e3706c30562b03b590172");
    assert_eq!(base_hash(&fs, "base").unwrap(), plain);
    std::fs::write(root.join("base/base.toml"), "schema = \"soma.base/0.2\"").unwrap();
    std::fs::write(root.join("base/weights.toml"), "schema = \"soma.weights/0.3\"").unwrap();
    assert_eq!(base_hash(&fs, "base").unwrap(), plain);
    assert_ne!(tree_hash(&fs, "base").unwrap(), plain);
    std::fs::write(root.join("base/config.json"), "{ }").unwrap();
    assert_ne!(base_hash(&fs, "base").unwrap(), plain);
    let _ = std::fs::remove_dir_all(&root);
}
