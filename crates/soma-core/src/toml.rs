// SPDX-License-Identifier: Apache-2.0
//! A TOML reader for contract documents: tables, arrays of tables, dotted and
//! quoted keys, strings of all four kinds, whole numbers, floats, booleans,
//! arrays and inline tables. Dates and times are refused: the contract keeps
//! timestamps as strings so that every language parses a document to the same
//! value.

use crate::value::Value;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

pub fn parse(text: &str) -> Result<Value, String> {
    let mut p = P { s: text.as_bytes(), i: 0, line: 1 };
    let mut root = Value::Obj(Vec::new());
    // The table the following `key = value` lines go into.
    let mut at: Vec<String> = Vec::new();
    // Tables written as `[name]`, which may appear once.
    let mut headers: Vec<Vec<String>> = Vec::new();
    // Arrays of tables written as `[[name]]`.
    let mut arrays: Vec<Vec<String>> = Vec::new();
    loop {
        p.skip_lines();
        match p.peek() {
            None => break,
            Some(b'[') => {
                p.i += 1;
                let many = p.peek() == Some(b'[');
                if many {
                    p.i += 1;
                }
                let path = p.key_path()?;
                p.space();
                if !p.eat(if many { "]]" } else { "]" }) {
                    return Err(p.err("table header does not close"));
                }
                p.end_of_line()?;
                if many {
                    if headers.contains(&path) {
                        return Err(p.err("table conflicts with an array of tables"));
                    }
                    let (last, parents) = path.split_last().unwrap();
                    let t = descend(&mut root, parents).map_err(|e| p.err(&e))?;
                    match entry(t, last) {
                        Value::Null => *entry(t, last) = Value::Arr(alloc::vec![Value::Obj(Vec::new())]),
                        Value::Arr(a) if a.iter().all(|v| matches!(v, Value::Obj(_))) => a.push(Value::Obj(Vec::new())),
                        _ => return Err(p.err("this name already holds something else")),
                    }
                    if !arrays.contains(&path) {
                        arrays.push(path.clone());
                    }
                    // Sub-tables of the new element may be given again.
                    headers.retain(|h| !h.starts_with(&path));
                } else {
                    if headers.contains(&path) || arrays.contains(&path) {
                        return Err(p.err("table given twice"));
                    }
                    headers.push(path.clone());
                    descend(&mut root, &path).map_err(|e| p.err(&e))?;
                }
                at = path;
            }
            Some(_) => {
                let path = p.key_path()?;
                p.space();
                if !p.eat("=") {
                    return Err(p.err("expected ="));
                }
                p.space();
                let v = p.value(0)?;
                p.end_of_line()?;
                let t = descend(&mut root, &at).map_err(|e| p.err(&e))?;
                let (last, parents) = path.split_last().unwrap();
                let t = descend(t, parents).map_err(|e| p.err(&e))?;
                let slot = entry(t, last);
                if *slot != Value::Null {
                    return Err(p.err("key given twice"));
                }
                *slot = v;
            }
        }
    }
    Ok(root)
}

/// The slot for `key` in table `t`, made (as Null) when absent.
fn entry<'v>(t: &'v mut Value, key: &str) -> &'v mut Value {
    let Value::Obj(o) = t else { unreachable!("descend returns tables") };
    let i = match o.iter().position(|(k, _)| k == key) {
        Some(i) => i,
        None => {
            o.push((key.into(), Value::Null));
            o.len() - 1
        }
    };
    &mut o[i].1
}

/// The table at `path` under `t`, made when absent; an array of tables stands
/// for its last element.
fn descend<'v>(mut t: &'v mut Value, path: &[String]) -> Result<&'v mut Value, String> {
    for k in path {
        let slot = entry(t, k);
        if *slot == Value::Null {
            *slot = Value::Obj(Vec::new());
        }
        t = match slot {
            Value::Obj(_) => slot,
            Value::Arr(a) if matches!(a.last(), Some(Value::Obj(_))) => a.last_mut().unwrap(),
            _ => return Err(format!("{k} is not a table")),
        };
    }
    Ok(t)
}

struct P<'a> {
    s: &'a [u8],
    i: usize,
    line: usize,
}

impl P<'_> {
    fn err(&self, what: &str) -> String {
        format!("TOML line {}: {what}", self.line)
    }
    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }
    fn eat(&mut self, lit: &str) -> bool {
        if self.s[self.i..].starts_with(lit.as_bytes()) {
            self.i += lit.len();
            true
        } else {
            false
        }
    }
    fn space(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t')) {
            self.i += 1;
        }
    }
    fn comment(&mut self) {
        if self.peek() == Some(b'#') {
            while !matches!(self.peek(), None | Some(b'\n')) {
                self.i += 1;
            }
        }
    }
    /// Past blank lines and comments, to the next thing or the end.
    fn skip_lines(&mut self) {
        loop {
            self.space();
            self.comment();
            match self.peek() {
                Some(b'\n') => {
                    self.i += 1;
                    self.line += 1;
                }
                Some(b'\r') => self.i += 1,
                _ => break,
            }
        }
    }
    fn end_of_line(&mut self) -> Result<(), String> {
        self.space();
        self.comment();
        self.eat("\r");
        match self.peek() {
            None => Ok(()),
            Some(b'\n') => {
                self.i += 1;
                self.line += 1;
                Ok(())
            }
            _ => Err(self.err("text after the value")),
        }
    }
    fn key_path(&mut self) -> Result<Vec<String>, String> {
        let mut path = Vec::new();
        loop {
            self.space();
            let k = match self.peek() {
                Some(b'"') => self.basic()?,
                Some(b'\'') => self.literal()?,
                _ => {
                    let start = self.i;
                    while matches!(self.peek(), Some(c) if c.is_ascii_alphanumeric() || c == b'_' || c == b'-') {
                        self.i += 1;
                    }
                    if start == self.i {
                        return Err(self.err("expected a key"));
                    }
                    String::from_utf8_lossy(&self.s[start..self.i]).into_owned()
                }
            };
            path.push(k);
            self.space();
            if !self.eat(".") {
                return Ok(path);
            }
        }
    }
    fn value(&mut self, depth: usize) -> Result<Value, String> {
        if depth > 64 {
            return Err(self.err("nested too deep"));
        }
        match self.peek() {
            Some(b'"') => (if self.s[self.i..].starts_with(b"\"\"\"") { self.multi(b'"') } else { self.basic() }).map(Value::Str),
            Some(b'\'') => (if self.s[self.i..].starts_with(b"'''") { self.multi(b'\'') } else { self.literal() }).map(Value::Str),
            Some(b'[') => {
                self.i += 1;
                let mut a = Vec::new();
                loop {
                    self.skip_lines();
                    if self.eat("]") {
                        break;
                    }
                    if !a.is_empty() {
                        if !self.eat(",") {
                            return Err(self.err("expected , or ]"));
                        }
                        self.skip_lines();
                        if self.eat("]") {
                            break;
                        }
                    }
                    a.push(self.value(depth + 1)?);
                }
                Ok(Value::Arr(a))
            }
            Some(b'{') => {
                self.i += 1;
                let mut t = Value::Obj(Vec::new());
                loop {
                    self.space();
                    if self.eat("}") {
                        break;
                    }
                    if self.peek() == Some(b',') {
                        return Err(self.err("expected a key in an inline table"));
                    }
                    let path = self.key_path()?;
                    self.space();
                    if !self.eat("=") {
                        return Err(self.err("expected ="));
                    }
                    self.space();
                    let v = self.value(depth + 1)?;
                    let (last, parents) = path.split_last().unwrap();
                    let inner = descend(&mut t, parents).map_err(|e| self.err(&e))?;
                    let slot = entry(inner, last);
                    if *slot != Value::Null {
                        return Err(self.err("key given twice"));
                    }
                    *slot = v;
                    self.space();
                    if self.eat("}") {
                        break;
                    }
                    if !self.eat(",") {
                        return Err(self.err("expected , or }"));
                    }
                    self.space();
                    if self.peek() == Some(b'}') {
                        return Err(self.err("trailing comma in an inline table"));
                    }
                }
                Ok(t)
            }
            Some(_) => {
                let start = self.i;
                while !matches!(self.peek(), None | Some(b',' | b']' | b'}' | b'#' | b'\n' | b'\r' | b' ' | b'\t')) {
                    self.i += 1;
                }
                let raw = core::str::from_utf8(&self.s[start..self.i]).map_err(|_| self.err("not UTF-8"))?;
                self.scalar(raw)
            }
            None => Err(self.err("expected a value")),
        }
    }
    fn scalar(&self, raw: &str) -> Result<Value, String> {
        match raw {
            "true" => return Ok(Value::Bool(true)),
            "false" => return Ok(Value::Bool(false)),
            "" => return Err(self.err("expected a value")),
            _ => {}
        }
        let b = raw.as_bytes();
        if b.len() >= 5 && b[..4].iter().all(u8::is_ascii_digit) && b[4] == b'-' || b.len() >= 3 && b[2] == b':' {
            return Err(self.err("dates and times are not allowed: write the timestamp as a string"));
        }
        if raw.contains("__") || raw.starts_with('_') || raw.ends_with('_') {
            return Err(self.err("bad number"));
        }
        let t: String = raw.chars().filter(|c| *c != '_').collect();
        let signed = t.starts_with('-') || t.starts_with('+');
        let (neg, body) = match t.strip_prefix('-') {
            Some(r) => (true, r),
            None => (false, t.strip_prefix('+').unwrap_or(&t)),
        };
        for (prefix, radix) in [("0x", 16), ("0o", 8), ("0b", 2)] {
            if let Some(d) = body.strip_prefix(prefix) {
                if signed {
                    return Err(self.err("a radix number may not carry a sign"));
                }
                if d.is_empty() {
                    return Err(self.err("bad number"));
                }
                return i64::from_str_radix(d, radix).map(Value::Int).map_err(|_| self.err("bad number"));
            }
        }
        if !body.is_empty() && body.bytes().all(|c| c.is_ascii_digit()) {
            if body.len() > 1 && body.starts_with('0') {
                return Err(self.err("a number may not start with 0"));
            }
            return t.trim_start_matches('+').parse::<i64>().map(Value::Int).map_err(|_| self.err("whole number out of range"));
        }
        if !body.is_empty()
            && body.bytes().all(|c| c.is_ascii_digit() || matches!(c, b'.' | b'e' | b'E' | b'+' | b'-'))
            && body.as_bytes()[0].is_ascii_digit()
        {
            let f: f64 = body.parse().map_err(|_| self.err("bad number"))?;
            if !f.is_finite() {
                return Err(self.err("number is not finite (inf and nan are not allowed)"));
            }
            return Ok(Value::Float(if neg { -f } else { f }));
        }
        Err(self.err(&format!("cannot read the value {raw} (inf and nan are not allowed)")))
    }
    fn literal(&mut self) -> Result<String, String> {
        self.i += 1;
        let start = self.i;
        while !matches!(self.peek(), None | Some(b'\'' | b'\n')) {
            self.i += 1;
        }
        if self.peek() != Some(b'\'') {
            return Err(self.err("string does not end"));
        }
        self.i += 1;
        core::str::from_utf8(&self.s[start..self.i - 1]).map(String::from).map_err(|_| self.err("not UTF-8"))
    }
    fn escape(&mut self, out: &mut Vec<u8>) -> Result<(), String> {
        let e = self.peek().ok_or_else(|| self.err("string does not end"))?;
        self.i += 1;
        let ch = match e {
            b'b' => '\u{8}',
            b't' => '\t',
            b'n' => '\n',
            b'f' => '\u{c}',
            b'r' => '\r',
            b'"' => '"',
            b'\\' => '\\',
            b'u' | b'U' => {
                let n = if e == b'u' { 4 } else { 8 };
                let h = self.s.get(self.i..self.i + n).and_then(|h| core::str::from_utf8(h).ok()).and_then(|h| u32::from_str_radix(h, 16).ok()).and_then(char::from_u32).ok_or_else(|| self.err("bad \\u escape"))?;
                self.i += n;
                h
            }
            _ => return Err(self.err("bad escape")),
        };
        out.extend_from_slice(ch.encode_utf8(&mut [0; 4]).as_bytes());
        Ok(())
    }
    fn basic(&mut self) -> Result<String, String> {
        self.i += 1;
        let mut out = Vec::new();
        loop {
            let c = self.peek().ok_or_else(|| self.err("string does not end"))?;
            self.i += 1;
            match c {
                b'"' => break,
                b'\n' => return Err(self.err("string does not end")),
                b'\\' => self.escape(&mut out)?,
                c => out.push(c),
            }
        }
        String::from_utf8(out).map_err(|_| self.err("not UTF-8"))
    }
    /// `"""…"""` or `'''…'''`.
    fn multi(&mut self, q: u8) -> Result<String, String> {
        self.i += 3;
        self.eat("\r");
        if self.eat("\n") {
            self.line += 1;
        }
        let close = [q, q, q];
        let mut out = Vec::new();
        loop {
            if self.s[self.i..].starts_with(&close) {
                self.i += 3;
                // Up to two more quotes belong to the text.
                for _ in 0..2 {
                    if self.peek() == Some(q) {
                        out.push(q);
                        self.i += 1;
                    }
                }
                break;
            }
            let c = self.peek().ok_or_else(|| self.err("string does not end"))?;
            self.i += 1;
            match c {
                b'\n' => {
                    self.line += 1;
                    out.push(c)
                }
                b'\\' if q == b'"' => {
                    // A backslash at the end of a line joins it to the next text.
                    let mut j = self.i;
                    while matches!(self.s.get(j), Some(b' ' | b'\t' | b'\r')) {
                        j += 1;
                    }
                    if self.s.get(j) == Some(&b'\n') {
                        self.i = j;
                        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
                            if self.peek() == Some(b'\n') {
                                self.line += 1;
                            }
                            self.i += 1;
                        }
                    } else {
                        self.escape(&mut out)?
                    }
                }
                c => out.push(c),
            }
        }
        String::from_utf8(out).map_err(|_| self.err("not UTF-8"))
    }
}

fn key(k: &str, out: &mut String) {
    if !k.is_empty() && k.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-') {
        out.push_str(k);
    } else {
        string(k, out);
    }
}

fn string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            c if (c as u32) < 0x20 || c as u32 == 0x7f => out.push_str(&format!("\\u{:04X}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// A value on one line: what follows `key = `, or sits inside an array.
fn inline(v: &Value, out: &mut String) -> Result<(), String> {
    match v {
        Value::Str(s) => string(s, out),
        Value::Int(i) => out.push_str(&format!("{i}")),
        Value::Float(f) if f.is_finite() => out.push_str(&format!("{f:?}")),
        Value::Float(_) => return Err("NaN and Infinity are not written".into()),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Null => return Err("TOML has no null".into()),
        Value::Arr(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                inline(x, out)?;
            }
            out.push(']');
        }
        Value::Obj(o) => {
            out.push('{');
            for (i, (k, x)) in o.iter().enumerate() {
                out.push_str(if i > 0 { ", " } else { " " });
                key(k, out);
                out.push_str(" = ");
                inline(x, out)?;
            }
            out.push_str(if o.is_empty() { "}" } else { " }" });
        }
    }
    Ok(())
}

/// An array whose items are all tables is written as `[[name]]` blocks.
fn tables(v: &Value) -> bool {
    matches!(v, Value::Arr(a) if !a.is_empty() && a.iter().all(|x| matches!(x, Value::Obj(_))))
}

fn table(o: &[(String, Value)], path: &str, out: &mut String) -> Result<(), String> {
    for (k, v) in o.iter().filter(|(_, v)| !matches!(v, Value::Obj(_)) && !tables(v)) {
        key(k, out);
        out.push_str(" = ");
        inline(v, out).map_err(|e| format!("{k}: {e}"))?;
        out.push('\n');
    }
    for (k, v) in o {
        let mut name = String::from(path);
        if !name.is_empty() {
            name.push('.');
        }
        key(k, &mut name);
        match v {
            Value::Obj(inner) => {
                out.push_str(&format!("\n[{name}]\n"));
                table(inner, &name, out)?;
            }
            Value::Arr(items) if tables(v) => {
                for item in items {
                    out.push_str(&format!("\n[[{name}]]\n"));
                    if let Value::Obj(inner) = item {
                        table(inner, &name, out)?;
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// Writes a document as TOML: plain keys first, then `[tables]` and
/// `[[arrays of tables]]`, as every contract document is laid out. What it
/// writes parses back (here and in Python's tomllib) to the same values, so to
/// the same content hash. Null, NaN and infinities are refused.
pub fn write(doc: &Value) -> Result<String, String> {
    let Value::Obj(o) = doc else { return Err("a document is a table".into()) };
    let mut out = String::new();
    table(o, "", &mut out)?;
    Ok(out)
}
