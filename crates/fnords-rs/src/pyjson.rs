//! Python-compatible JSON text, so digests match the Python Fnords byte for byte.
//!
//! `json.dumps(obj, sort_keys=True)`: `", "` and `": "` separators, ASCII only,
//! floats as Python's `repr` (`1e-06`, `10.0`). A run started by one
//! implementation can be resumed or inspected by the other.

use serde_json::Value;
use sha2::{Digest, Sha256};

/// Python's `repr(float)`.
pub fn float_repr(x: f64) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity".into() } else { "-Infinity".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    // Shortest round-trip digits and exponent, as `{:e}` gives them: "1.2345e-6".
    let sci = format!("{:e}", x.abs());
    let (mant, exp) = sci.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let sign = if x < 0.0 { "-" } else { "" };
    if (-4..16).contains(&exp) {
        let n = exp + 1; // digits before the point
        let s = if n <= 0 {
            format!("0.{}{}", "0".repeat((-n) as usize), digits)
        } else if (n as usize) >= digits.len() {
            format!("{}{}.0", digits, "0".repeat(n as usize - digits.len()))
        } else {
            format!("{}.{}", &digits[..n as usize], &digits[n as usize..])
        };
        format!("{sign}{s}")
    } else {
        let m = if digits.len() > 1 { format!("{}.{}", &digits[..1], &digits[1..]) } else { digits };
        format!("{sign}{m}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
    }
}

fn string(s: &str, out: &mut String) {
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
            c if (c as u32) < 0x20 || (c as u32) > 0x7e => {
                let mut buf = [0u16; 2];
                for u in c.encode_utf16(&mut buf) {
                    out.push_str(&format!("\\u{:04x}", u));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if n.is_f64() {
                out.push_str(&float_repr(n.as_f64().unwrap()))
            } else {
                out.push_str(&n.to_string())
            }
        }
        Value::String(s) => string(s, out),
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write(x, out);
            }
            out.push(']');
        }
        Value::Object(o) => {
            let mut keys: Vec<&String> = o.keys().collect();
            keys.sort(); // Python sorts str keys by code point; UTF-8 byte order is the same
            out.push('{');
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                string(k, out);
                out.push_str(": ");
                write(&o[*k], out);
            }
            out.push('}');
        }
    }
}

/// `json.dumps(v, sort_keys=True)`.
pub fn dumps(v: &Value) -> String {
    let mut s = String::new();
    write(v, &mut s);
    s
}

/// Fnords' digest: the first 16 hex digits of SHA-256 over `dumps(v)`.
pub fn digest(v: &Value) -> String {
    let h = Sha256::digest(dumps(v).as_bytes());
    h.iter().take(8).map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_like_python() {
        for (x, s) in [
            (1e-6, "1e-06"), (1e-4, "0.0001"), (10.0, "10.0"), (0.25, "0.25"), (2.0, "2.0"),
            (1e16, "1e+16"), (1.5e16, "1.5e+16"), (123456.789, "123456.789"), (-0.5, "-0.5"),
            (2e-5, "2e-05"), (1e15, "1000000000000000.0"), (0.1, "0.1"), (1.25, "1.25"),
        ] {
            assert_eq!(float_repr(x), s, "{x}");
        }
    }

    #[test]
    fn dumps_like_python() {
        let v: Value = serde_json::from_str(r#"{"b": [1, 2.0, null], "a": "é\n", "c": {"z": true}}"#).unwrap();
        assert_eq!(dumps(&v), r#"{"a": "\u00e9\n", "b": [1, 2.0, null], "c": {"z": true}}"#);
    }
}
