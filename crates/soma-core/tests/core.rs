// SPDX-License-Identifier: Apache-2.0
//! BLAKE3 against the reference implementation's digests, canonical JSON and
//! TOML against what the Python contract package (soma-contract) produces.

use soma_core::blake3::{hash, Hasher};
use soma_core::bundle::{content_hash, hash_bytes};
use soma_core::value::{parse_json, Value};

fn hex(d: &[u8; 32]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn blake3_matches_the_reference() {
    // Lengths around block (64) and chunk (1024) edges and several tree shapes;
    // byte i of the input is i % 251. Digests from the `blake3` Python package.
    let want = [
        (0, "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"),
        (1, "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213"),
        (63, "e9bc37a594daad83be9470df7f7b3798297c3d834ce80ba85d6e207627b7db7b"),
        (64, "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98"),
        (65, "de1e5fa0be70df6d2be8fffd0e99ceaa8eb6e8c93a63f2d8d1c30ecb6b263dee"),
        (1023, "10108970eeda3eb932baac1428c7a2163b0e924c9a9e25b35bba72b28f70bd11"),
        (1024, "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7"),
        (1025, "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444"),
        (2048, "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a"),
        (2049, "5f4d72f40d7a5f82b15ca2b2e44b1de3c2ef86c426c95c1af0b6879522563030"),
        (3072, "b98cb0ff3623be03326b373de6b9095218513e64f1ee2edd2525c7ad1e5cffd2"),
        (5000, "ee78d92070de3df1c57c37002abf0a6b1a6589acdeef4d8ffac7cf3d9e8f2836"),
        (8192, "aae792484c8efe4f19e2ca7d371d8c467ffb10748d8a5a1ae579948f718a2a63"),
        (31744, "62b6960e1a44bcc1eb1a611a8d6235b6b4b78f32e7abc4fb4c6cdcce94895c47"),
        (100000, "d93c23eedaf165a7e0be908ba86f1a7a520d568d2d13cde787c8580c5c72cc54"),
    ];
    for (n, digest) in want {
        let data: Vec<u8> = (0..n).map(|i| (i % 251) as u8).collect();
        assert_eq!(hex(&hash(&data)), digest, "{n} bytes at once");
        // The same bytes in uneven pieces.
        for piece in [1usize, 7, 64, 1000, 1024, 4097] {
            let mut h = Hasher::new();
            data.chunks(piece).for_each(|c| h.update(c));
            assert_eq!(hex(&h.finalize()), digest, "{n} bytes in pieces of {piece}");
        }
    }
}

#[test]
fn numbers_print_as_ecmascript_does() {
    let cases: [(f64, &str); 14] = [
        (0.625, "0.625"),
        (32.0, "32"),
        (1e21, "1e+21"),
        (1e-7, "1e-7"),
        (123456789012345680000.0, "123456789012345680000"),
        (1.5e-6, "0.0000015"),
        (0.000001, "0.000001"),
        (100.0, "100"),
        (-0.1, "-0.1"),
        (5e-324, "5e-324"),
        (1.7976931348623157e308, "1.7976931348623157e+308"),
        (0.1 + 0.2, "0.30000000000000004"),
        (1e20, "100000000000000000000"),
        (123.456, "123.456"),
    ];
    for (x, want) in cases {
        assert_eq!(Value::Float(x).canonical().unwrap(), want);
    }
    assert_eq!(Value::Float(-0.0).canonical().unwrap(), "0");
    assert!(Value::Float(f64::NAN).canonical().is_err());
    assert!(Value::Float(f64::INFINITY).canonical().is_err());
}

#[test]
fn canonical_json_matches_python() {
    // Keys sort by UTF-16 code units (the euro sign before the emoji), strings
    // escape only what RFC 8785 says, whole floats print as whole numbers.
    let doc = parse_json("{\"b\":[1,2.5,true,null],\"a\":\"q\\\"\\\\\\n\\u0001é\",\"€\":1,\"\\ud83d\\ude00\":2,\"aa\":{\"z\":1e21,\"y\":-0.0}}").unwrap();
    let want = "{\"a\":\"q\\\"\\\\\\n\\u0001é\",\"aa\":{\"y\":0,\"z\":1e+21},\"b\":[1,2.5,true,null],\"€\":1,\"😀\":2}";
    assert_eq!(doc.canonical().unwrap(), want);
    assert_eq!(hash_bytes(want.as_bytes()), "blake3:cc8b4fa0db1d1a2b22b28a781bece217c1ea2094d598c5fec381b2ffb0cfc3ff");
    for bad in ["{\"a\":1,\"a\":2}", "[1,]", "{\"a\":1} x", "\"\\q\"", "01x", "[1 2]", "1e400", "-1e400", "{\"x\":1e400}"] {
        assert!(parse_json(bad).is_err(), "{bad}");
    }
}

#[test]
fn toml_and_json_of_one_document_hash_alike() {
    let toml = r#"
# a comment
schema = "soma.test/0.1"   # trailing
"quoted key" = 'literal \n stays'
n = 1_000
neg = -7
hex = 0xff
f = 6.25e-1
whole = 32.0
flag = true
list = [
    "a",
    "b",   # with a comment
]
inline = { x = 1, y = { z = "deep" } }
text = """
first
second \
    joined"""

[signature]
alg = "ed25519"

[table.sub]
k = "v"

[[items]]
name = "one"
[items.more]
a = 1

[[items]]
name = "two"
"#;
    let json = r#"{"schema":"soma.test/0.1","quoted key":"literal \\n stays","n":1000,"neg":-7,"hex":255,"f":0.625,"whole":32,
        "flag":true,"list":["a","b"],"inline":{"x":1,"y":{"z":"deep"}},"text":"first\nsecond joined",
        "table":{"sub":{"k":"v"}},"items":[{"name":"one","more":{"a":1}},{"name":"two"}]}"#;
    let (t, j) = (soma_core::toml::parse(toml).unwrap(), parse_json(json).unwrap());
    // The signature table is left out of the hash.
    assert!(t.get("signature").is_some());
    assert_eq!(content_hash(&t).unwrap(), content_hash(&j).unwrap());
    assert_eq!(t.get("items").and_then(|i| i.arr()).map(|a| a.len()), Some(2));

    for (bad, why) in [
        ("when = 2026-12-05T17:00:00Z", "dates and times"),
        ("at = 17:00:00", "dates and times"),
        ("a = 1\na = 2", "twice"),
        ("[t]\n[t]", "twice"),
        ("a = inf", "inf and nan"),
        ("a = 01", "start with 0"),
        ("a = \"open", "does not end"),
        ("a = 1 2", "after the value"),
        ("a 1", "expected ="),
        ("a = 1\n[a]", "not a table"),
        ("a = +", "cannot read"),
        ("a = -", "cannot read"),
        ("a = -0xff", "may not carry a sign"),
        ("a = +0xff", "may not carry a sign"),
        ("a = 1e400", "not finite"),
        ("a = { x = 1, }", "trailing comma"),
        ("[[a]]\n[a]", "twice"),
    ] {
        let e = soma_core::toml::parse(bad).unwrap_err();
        assert!(e.contains(why), "{bad}: {e}");
    }
}
