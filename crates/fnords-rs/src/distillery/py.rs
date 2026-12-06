// SPDX-License-Identifier: Apache-2.0
//! The pieces of Python the distillery's outputs depend on, so the Rust port writes the same
//! bytes as `mlx_recover.distillery`: an order-preserving JSON value with `json.dumps`,
//! `str()`, `str.strip`/`splitlines`, `shlex.split`, `tomli_w.dumps`, and `random.Random`.

use crate::pyjson::float_repr;
use anyhow::{bail, Result};
use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use std::fmt;
use std::path::Path;

/// A JSON value whose objects keep insertion order, like a Python `dict`.
#[derive(Clone, Debug, PartialEq)]
pub enum Py {
    Null,
    Bool(bool),
    Int(i128),
    Float(f64),
    Str(String),
    List(Vec<Py>),
    Dict(Vec<(String, Py)>),
}

impl Py {
    pub fn str(s: impl Into<String>) -> Py {
        Py::Str(s.into())
    }
    pub fn int(i: impl TryInto<i128>) -> Py {
        Py::Int(i.try_into().ok().expect("integer fits i128"))
    }
    /// `{k: v, ...}` in the order given.
    pub fn dict<K: Into<String>>(items: impl IntoIterator<Item = (K, Py)>) -> Py {
        Py::Dict(items.into_iter().map(|(k, v)| (k.into(), v)).collect())
    }
    pub fn get(&self, key: &str) -> Option<&Py> {
        match self {
            Py::Dict(d) => d.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Py::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Py::Int(i) => i64::try_from(*i).ok(),
            _ => None,
        }
    }
    pub fn is_container(&self) -> bool {
        matches!(self, Py::List(_) | Py::Dict(_))
    }
    /// `dict[key] = value`: replaces in place, or appends.
    pub fn set(&mut self, key: &str, value: Py) {
        if let Py::Dict(d) = self {
            match d.iter_mut().find(|(k, _)| k == key) {
                Some(slot) => slot.1 = value,
                None => d.push((key.to_string(), value)),
            }
        }
    }

    /// Python's `str(value)` for a decoded JSON value.
    pub fn py_str(&self) -> String {
        match self {
            Py::Str(s) => s.clone(),
            other => other.repr(),
        }
    }

    fn repr(&self) -> String {
        match self {
            Py::Null => "None".into(),
            Py::Bool(b) => if *b { "True" } else { "False" }.into(),
            Py::Int(i) => i.to_string(),
            Py::Float(f) => py_float(*f),
            // Approximate inside containers (no escapes); only reaches slugged keys and quotes.
            Py::Str(s) => format!("'{s}'"),
            Py::List(a) => format!("[{}]", a.iter().map(Py::repr).collect::<Vec<_>>().join(", ")),
            Py::Dict(d) => format!("{{{}}}", d.iter().map(|(k, v)| format!("'{k}': {}", v.repr())).collect::<Vec<_>>().join(", ")),
        }
    }
}

fn py_float(f: f64) -> String {
    if f.is_nan() {
        "nan".into()
    } else if f.is_infinite() {
        if f > 0.0 { "inf".into() } else { "-inf".into() }
    } else {
        float_repr(f)
    }
}

impl<'de> Deserialize<'de> for Py {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Py, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Py;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a JSON value")
            }
            fn visit_bool<E>(self, v: bool) -> Result<Py, E> {
                Ok(Py::Bool(v))
            }
            fn visit_i64<E>(self, v: i64) -> Result<Py, E> {
                Ok(Py::Int(v as i128))
            }
            fn visit_u64<E>(self, v: u64) -> Result<Py, E> {
                Ok(Py::Int(v as i128))
            }
            fn visit_f64<E>(self, v: f64) -> Result<Py, E> {
                Ok(Py::Float(v))
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Py, E> {
                Ok(Py::Str(v.to_string()))
            }
            fn visit_string<E>(self, v: String) -> Result<Py, E> {
                Ok(Py::Str(v))
            }
            fn visit_unit<E>(self) -> Result<Py, E> {
                Ok(Py::Null)
            }
            fn visit_none<E>(self) -> Result<Py, E> {
                Ok(Py::Null)
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> Result<Py, A::Error> {
                let mut out = Vec::new();
                while let Some(x) = a.next_element()? {
                    out.push(x);
                }
                Ok(Py::List(out))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> Result<Py, A::Error> {
                let mut out = Py::Dict(Vec::new());
                while let Some((k, v)) = a.next_entry::<String, Py>()? {
                    out.set(&k, v); // a repeated key keeps its first position and its last value
                }
                Ok(out)
            }
        }
        d.deserialize_any(V)
    }
}

/// `json.loads(text)`.
pub fn loads(text: &str) -> Result<Py> {
    Ok(serde_json::from_str(text)?)
}

/// `JSONDecoder().raw_decode(text, at)`: one value starting exactly at byte `at`, and where it ends.
pub fn raw_decode(text: &str, at: usize) -> Option<(Py, usize)> {
    let mut it = serde_json::Deserializer::from_str(&text[at..]).into_iter::<Py>();
    match it.next() {
        Some(Ok(v)) => Some((v, at + it.byte_offset())),
        _ => None,
    }
}

/// How `json.dumps` is called.
#[derive(Clone, Copy, Default)]
pub struct Dumps {
    pub indent: Option<usize>,
    pub sort_keys: bool,
    /// `ensure_ascii=False`
    pub unicode: bool,
}

fn json_string(s: &str, unicode: bool, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || (!unicode && (c as u32) > 0x7e) => {
                let mut buf = [0u16; 2];
                for u in c.encode_utf16(&mut buf) {
                    out.push_str(&format!("\\u{u:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn dump(v: &Py, o: Dumps, level: usize, out: &mut String) {
    let newline = |out: &mut String, level: usize| {
        if let Some(n) = o.indent {
            out.push('\n');
            out.push_str(&" ".repeat(n * level));
        }
    };
    let sep = if o.indent.is_some() { "," } else { ", " };
    match v {
        Py::Null => out.push_str("null"),
        Py::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Py::Int(i) => out.push_str(&i.to_string()),
        Py::Float(f) => out.push_str(&float_repr(*f)),
        Py::Str(s) => json_string(s, o.unicode, out),
        Py::List(a) if a.is_empty() => out.push_str("[]"),
        Py::Dict(d) if d.is_empty() => out.push_str("{}"),
        Py::List(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(sep);
                }
                newline(out, level + 1);
                dump(x, o, level + 1, out);
            }
            newline(out, level);
            out.push(']');
        }
        Py::Dict(d) => {
            let mut items: Vec<&(String, Py)> = d.iter().collect();
            if o.sort_keys {
                items.sort_by(|a, b| a.0.cmp(&b.0)); // code point order, as Python compares str
            }
            out.push('{');
            for (i, (k, x)) in items.into_iter().enumerate() {
                if i > 0 {
                    out.push_str(sep);
                }
                newline(out, level + 1);
                json_string(k, o.unicode, out);
                out.push_str(": ");
                dump(x, o, level + 1, out);
            }
            newline(out, level);
            out.push('}');
        }
    }
}

/// `json.dumps(v, indent=..., sort_keys=..., ensure_ascii=...)`.
pub fn dumps(v: &Py, o: Dumps) -> String {
    let mut s = String::new();
    dump(v, o, 0, &mut s);
    s
}

/// `json.dumps(v, indent=1)`.
pub fn dumps_indent(v: &Py) -> String {
    dumps(v, Dumps { indent: Some(1), ..Default::default() })
}

// ---- str methods ---------------------------------------------------------------------------

/// `str.isspace()` for one character (also what `\s` matches in `re`).
pub fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// `s.strip()`.
pub fn strip(s: &str) -> &str {
    s.trim_matches(is_space)
}

/// `s.splitlines()`.
pub fn splitlines(s: &str) -> Vec<&str> {
    let is_break = |c: char| matches!(c, '\n' | '\r' | '\u{0b}' | '\u{0c}' | '\u{1c}' | '\u{1d}' | '\u{1e}' | '\u{85}' | '\u{2028}' | '\u{2029}');
    let (mut out, mut start) = (Vec::new(), 0);
    let mut it = s.char_indices().peekable();
    while let Some((i, c)) = it.next() {
        if is_break(c) {
            out.push(&s[start..i]);
            start = i + c.len_utf8();
            if c == '\r' && matches!(it.peek(), Some((_, '\n'))) {
                it.next();
                start += 1;
            }
        }
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

/// What text-mode `read_text()` does to line endings: `\r\n` and `\r` become `\n`.
pub fn universal_newlines(s: &str) -> String {
    s.replace("\r\n", "\n").replace('\r', "\n")
}

/// The last `n` characters, as `s[-n:]`.
pub fn tail_chars(s: &str, n: usize) -> &str {
    let count = s.chars().count();
    match s.char_indices().nth(count.saturating_sub(n)) {
        Some((i, _)) => &s[i..],
        None => "",
    }
}

/// `str(Path(p))`: separators collapsed, `.` parts and a trailing slash dropped.
pub fn path_str(p: &Path) -> String {
    use std::path::Component as C;
    let mut out = String::new();
    for c in p.components() {
        match c {
            C::CurDir => {}
            C::RootDir => out.push('/'),
            c => {
                if !out.is_empty() && !out.ends_with('/') {
                    out.push('/');
                }
                out.push_str(&c.as_os_str().to_string_lossy());
            }
        }
    }
    if out.is_empty() { ".".into() } else { out }
}

/// `urlparse(url).hostname or ""`.
pub fn url_hostname(url: &str) -> String {
    let Some(i) = url.find("//") else { return String::new() };
    // urlsplit only reads a netloc straight after the scheme.
    let scheme = &url[..i];
    if !(scheme.is_empty() || scheme.ends_with(':') && !scheme[..scheme.len() - 1].contains(['/', '?', '#'])) {
        return String::new();
    }
    let rest = &url[i + 2..];
    let netloc = &rest[..rest.find(['/', '?', '#']).unwrap_or(rest.len())];
    let host = netloc.rsplit_once('@').map_or(netloc, |(_, h)| h);
    let host = match host.strip_prefix('[') {
        Some(v6) => v6.split(']').next().unwrap_or(""),
        None => host.split(':').next().unwrap_or(""),
    };
    host.to_lowercase()
}

/// `shlex.split(s)` (POSIX mode, no comments).
pub fn shlex_split(s: &str) -> Result<Vec<String>> {
    let (mut out, mut cur, mut have) = (Vec::new(), String::new(), false);
    let mut it = s.chars();
    while let Some(c) = it.next() {
        match c {
            ' ' | '\t' | '\r' | '\n' => {
                if have {
                    out.push(std::mem::take(&mut cur));
                    have = false;
                }
            }
            '\\' => match it.next() {
                Some(n) => {
                    cur.push(n);
                    have = true;
                }
                None => bail!("No escaped character"),
            },
            '\'' => {
                have = true;
                loop {
                    match it.next() {
                        Some('\'') => break,
                        Some(n) => cur.push(n),
                        None => bail!("No closing quotation"),
                    }
                }
            }
            '"' => {
                have = true;
                loop {
                    match it.next() {
                        Some('"') => break,
                        Some('\\') => match it.next() {
                            Some(n @ ('"' | '\\')) => cur.push(n),
                            Some(n) => {
                                cur.push('\\');
                                cur.push(n);
                            }
                            None => bail!("No closing quotation"),
                        },
                        Some(n) => cur.push(n),
                        None => bail!("No closing quotation"),
                    }
                }
            }
            c => {
                cur.push(c);
                have = true;
            }
        }
    }
    if have {
        out.push(cur);
    }
    Ok(out)
}

// ---- tomli_w -------------------------------------------------------------------------------

const TOML_MAX_LINE: usize = 100;

fn toml_string(s: &str) -> String {
    let mut out = String::from('"');
    for c in s.chars() {
        match c {
            '\u{08}' => out.push_str("\\b"),
            '\n' => out.push_str("\\n"),
            '\u{0c}' => out.push_str("\\f"),
            '\r' => out.push_str("\\r"),
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\t' => out.push('\t'),
            c if (c as u32) < 0x20 || c == '\u{7f}' => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn toml_key(k: &str) -> String {
    if !k.is_empty() && k.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_') {
        k.to_string()
    } else {
        toml_string(k)
    }
}

fn toml_inline_table(d: &[(String, Py)]) -> Result<String> {
    if d.is_empty() {
        return Ok("{}".into());
    }
    let parts: Result<Vec<String>> = d.iter().map(|(k, v)| Ok(format!("{} = {}", toml_key(k), toml_literal(v, 0)?))).collect();
    Ok(format!("{{ {} }}", parts?.join(", ")))
}

fn toml_literal(v: &Py, nest: usize) -> Result<String> {
    Ok(match v {
        Py::Bool(b) => if *b { "true" } else { "false" }.into(),
        Py::Int(i) => i.to_string(),
        Py::Float(f) => py_float(*f),
        Py::Str(s) => toml_string(s),
        Py::List(a) if a.is_empty() => "[]".into(),
        Py::List(a) => {
            let mut out = String::from("[\n");
            for x in a {
                out.push_str(&"    ".repeat(nest + 1));
                out.push_str(&toml_literal(x, nest + 1)?);
                out.push_str(",\n");
            }
            out.push_str(&"    ".repeat(nest));
            out.push(']');
            out
        }
        Py::Dict(d) => toml_inline_table(d)?,
        Py::Null => bail!("Object of type 'NoneType' is not TOML serializable"),
    })
}

fn toml_table(table: &[(String, Py)], name: &str, inside_aot: bool, out: &mut String) -> Result<()> {
    let mut literals: Vec<(&String, &Py)> = Vec::new();
    let mut tables: Vec<(&String, &[(String, Py)], bool)> = Vec::new();
    for (k, v) in table {
        match v {
            Py::Dict(d) => tables.push((k, d, false)),
            Py::List(a) if !a.is_empty() && a.iter().all(|x| matches!(x, Py::Dict(_))) => {
                let mut inline = true;
                for x in a {
                    let Py::Dict(d) = x else { unreachable!() };
                    let line = format!("    {},", toml_inline_table(d)?);
                    inline &= line.chars().count() <= TOML_MAX_LINE && !line.contains('\n');
                }
                if inline {
                    literals.push((k, v));
                } else {
                    for x in a {
                        let Py::Dict(d) = x else { unreachable!() };
                        tables.push((k, d, true));
                    }
                }
            }
            _ => literals.push((k, v)),
        }
    }
    let mut yielded = false;
    if inside_aot || (!name.is_empty() && (!literals.is_empty() || tables.is_empty())) {
        yielded = true;
        out.push_str(&if inside_aot { format!("[[{name}]]\n") } else { format!("[{name}]\n") });
    }
    for (k, v) in &literals {
        yielded = true;
        out.push_str(&format!("{} = {}\n", toml_key(k), toml_literal(v, 0)?));
    }
    for (k, d, in_aot) in tables {
        if yielded {
            out.push('\n');
        } else {
            yielded = true;
        }
        let key = toml_key(k);
        let display = if name.is_empty() { key } else { format!("{name}.{key}") };
        toml_table(d, &display, in_aot, out)?;
    }
    Ok(())
}

/// `tomli_w.dumps(doc)` (1.x defaults: no multi-line strings, indent 4).
pub fn toml_dumps(doc: &Py) -> Result<String> {
    let Py::Dict(d) = doc else { bail!("a TOML document is a table") };
    let mut out = String::new();
    toml_table(d, "", false, &mut out)?;
    Ok(out)
}

// ---- random.Random -------------------------------------------------------------------------

/// CPython's `random.Random(seed)` for a non-negative integer seed: `sample` and `shuffle`.
pub struct PyRandom {
    mt: [u32; 624],
    idx: usize,
}

impl PyRandom {
    pub fn new(seed: u64) -> Self {
        let mut key = vec![seed as u32];
        if seed >> 32 != 0 {
            key.push((seed >> 32) as u32);
        }
        let mut mt = [0u32; 624];
        mt[0] = 19650218;
        for i in 1..624 {
            mt[i] = 1812433253u32.wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_add(i as u32);
        }
        let (mut i, mut j) = (1usize, 0usize);
        for _ in 0..624.max(key.len()) {
            mt[i] = (mt[i] ^ (mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1664525)).wrapping_add(key[j]).wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= 624 {
                mt[0] = mt[623];
                i = 1;
            }
            if j >= key.len() {
                j = 0;
            }
        }
        for _ in 0..623 {
            mt[i] = (mt[i] ^ (mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1566083941)).wrapping_sub(i as u32);
            i += 1;
            if i >= 624 {
                mt[0] = mt[623];
                i = 1;
            }
        }
        mt[0] = 0x8000_0000;
        PyRandom { mt, idx: 624 }
    }

    fn next_u32(&mut self) -> u32 {
        if self.idx >= 624 {
            for k in 0..624 {
                let y = (self.mt[k] & 0x8000_0000) | (self.mt[(k + 1) % 624] & 0x7fff_ffff);
                self.mt[k] = self.mt[(k + 397) % 624] ^ (y >> 1) ^ if y & 1 != 0 { 0x9908_b0df } else { 0 };
            }
            self.idx = 0;
        }
        let mut y = self.mt[self.idx];
        self.idx += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// `_randbelow(n)` for `0 < n < 2**32`.
    pub fn randbelow(&mut self, n: usize) -> usize {
        assert!(n > 0 && (n as u64) < (1u64 << 32), "randbelow range");
        let k = usize::BITS - n.leading_zeros();
        loop {
            let r = (self.next_u32() >> (32 - k)) as usize;
            if r < n {
                return r;
            }
        }
    }

    /// `random.sample(range(n), k)`: the chosen indices, in order.
    pub fn sample(&mut self, n: usize, k: usize) -> Vec<usize> {
        assert!(k <= n, "Sample larger than population");
        let mut setsize = 21usize;
        if k > 5 {
            setsize += 4usize.pow(((k as f64 * 3.0).ln() / 4f64.ln()).ceil() as u32);
        }
        let mut result = Vec::with_capacity(k);
        if n <= setsize {
            let mut pool: Vec<usize> = (0..n).collect();
            for i in 0..k {
                let j = self.randbelow(n - i);
                result.push(pool[j]);
                pool[j] = pool[n - i - 1];
            }
        } else {
            let mut selected = std::collections::HashSet::new();
            for _ in 0..k {
                let mut j = self.randbelow(n);
                while !selected.insert(j) {
                    j = self.randbelow(n);
                }
                result.push(j);
            }
        }
        result
    }

    /// `random.shuffle(x)`.
    pub fn shuffle<T>(&mut self, x: &mut [T]) {
        for i in (1..x.len()).rev() {
            let j = self.randbelow(i + 1);
            x.swap(i, j);
        }
    }
}
