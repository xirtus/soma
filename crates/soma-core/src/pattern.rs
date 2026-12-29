// SPDX-License-Identifier: Apache-2.0
//! The regular expressions the contract's JSON Schemas use in `pattern`, matched
//! as Python's `re.search` matches them (what the reference validator does): not
//! anchored unless the pattern says `^`, and `$` also matches before a final
//! newline. A small backtracking matcher, enough for the schema patterns:
//! literals, `.`, classes (`[a-z0-9._-]`, `[^...]`, `\d`, `\w`, `\s`), groups,
//! `|`, lookahead `(?=...)` and `(?!...)`, and the quantifiers `? * + {n} {n,}
//! {n,m}`. Anything else is an error, so a schema can never be read differently
//! here than in Python without a test failing.

use alloc::boxed::Box;
use alloc::collections::BTreeSet;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

#[derive(Debug, Clone)]
enum Node {
    Char(char),
    Any,
    Class(Vec<(char, char)>, bool),
    Start,
    End,
    Group(Vec<Vec<Node>>),
    Look(bool, Vec<Vec<Node>>),
    Repeat(Box<Node>, usize, Option<usize>),
}

/// A compiled pattern.
#[derive(Debug, Clone)]
pub struct Pattern(Vec<Vec<Node>>);

struct Parser<'a> {
    s: &'a [char],
    i: usize,
}

impl Parser<'_> {
    fn peek(&self) -> Option<char> {
        self.s.get(self.i).copied()
    }
    fn next(&mut self) -> Result<char, String> {
        let c = self.peek().ok_or("pattern ends early")?;
        self.i += 1;
        Ok(c)
    }
    fn alt(&mut self) -> Result<Vec<Vec<Node>>, String> {
        let mut out = alloc::vec![self.seq()?];
        while self.peek() == Some('|') {
            self.i += 1;
            out.push(self.seq()?);
        }
        Ok(out)
    }
    fn seq(&mut self) -> Result<Vec<Node>, String> {
        let mut out = Vec::new();
        while let Some(c) = self.peek() {
            if c == '|' || c == ')' {
                break;
            }
            let atom = self.atom()?;
            out.push(self.quant(atom)?);
        }
        Ok(out)
    }
    fn number(&mut self) -> Result<Option<usize>, String> {
        let start = self.i;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.i += 1;
        }
        if start == self.i {
            return Ok(None);
        }
        let t: String = self.s[start..self.i].iter().collect();
        t.parse().map(Some).map_err(|_| format!("bad count {t}"))
    }
    fn quant(&mut self, atom: Node) -> Result<Node, String> {
        let (min, max) = match self.peek() {
            Some('?') => (0, Some(1)),
            Some('*') => (0, None),
            Some('+') => (1, None),
            Some('{') => {
                self.i += 1;
                let min = self.number()?.ok_or("{ without a count")?;
                let max = if self.peek() == Some(',') {
                    self.i += 1;
                    self.number()?
                } else {
                    Some(min)
                };
                if self.peek() != Some('}') {
                    return Err("unclosed {".into());
                }
                if max.is_some_and(|m| min > m) {
                    return Err("repetition minimum is above its maximum".into());
                }
                (min, max)
            }
            _ => return Ok(atom),
        };
        self.i += 1;
        if matches!(self.peek(), Some('?' | '+' | '*' | '{')) {
            return Err("lazy, possessive or stacked quantifiers are not supported".into());
        }
        if matches!(atom, Node::Start | Node::End | Node::Look(..)) {
            return Err("quantified anchor or lookahead".into());
        }
        Ok(Node::Repeat(Box::new(atom), min, max))
    }
    fn escape(&mut self) -> Result<Result<char, Node>, String> {
        let c = self.next()?;
        Ok(match c {
            'd' => Err(Node::Class(alloc::vec![('0', '9')], false)),
            'w' => Err(Node::Class(alloc::vec![('a', 'z'), ('A', 'Z'), ('0', '9'), ('_', '_')], false)),
            's' => Err(Node::Class(alloc::vec![(' ', ' '), ('\t', '\r')], false)),
            'n' => Ok('\n'),
            't' => Ok('\t'),
            c if c.is_ascii_alphanumeric() => return Err(format!("unsupported escape \\{c}")),
            c => Ok(c),
        })
    }
    fn class(&mut self) -> Result<Node, String> {
        let neg = self.peek() == Some('^');
        if neg {
            self.i += 1;
        }
        let mut ranges = Vec::new();
        let mut first = true;
        loop {
            let c = self.next()?;
            if c == ']' && !first {
                break;
            }
            first = false;
            let lo = if c == '\\' {
                match self.escape()? {
                    Ok(c) => c,
                    Err(Node::Class(r, false)) => {
                        ranges.extend(r);
                        continue;
                    }
                    Err(_) => return Err("bad escape in class".into()),
                }
            } else {
                c
            };
            if self.peek() == Some('-') && self.s.get(self.i + 1).is_some_and(|c| *c != ']') {
                self.i += 1;
                let mut hi = self.next()?;
                if hi == '\\' {
                    hi = self.escape()?.map_err(|_| String::from("bad range end"))?;
                }
                if hi < lo {
                    return Err("reversed range".into());
                }
                ranges.push((lo, hi));
            } else {
                ranges.push((lo, lo));
            }
        }
        Ok(Node::Class(ranges, neg))
    }
    fn atom(&mut self) -> Result<Node, String> {
        let c = self.next()?;
        Ok(match c {
            '^' => Node::Start,
            '$' => Node::End,
            '.' => Node::Any,
            '[' => self.class()?,
            '\\' => match self.escape()? {
                Ok(c) => Node::Char(c),
                Err(n) => n,
            },
            '(' => {
                let look = if self.peek() == Some('?') {
                    self.i += 1;
                    match self.next()? {
                        ':' => None,
                        '=' => Some(false),
                        '!' => Some(true),
                        c => return Err(format!("unsupported group (?{c}")),
                    }
                } else {
                    None
                };
                let inner = self.alt()?;
                if self.next()? != ')' {
                    return Err("unclosed group".into());
                }
                match look {
                    None => Node::Group(inner),
                    Some(neg) => Node::Look(neg, inner),
                }
            }
            '?' | '*' | '+' | '{' | ')' => return Err(format!("unexpected {c}")),
            c => Node::Char(c),
        })
    }
}

impl Pattern {
    pub fn new(src: &str) -> Result<Pattern, String> {
        let chars: Vec<char> = src.chars().collect();
        let mut p = Parser { s: &chars, i: 0 };
        let alt = p.alt().map_err(|e| format!("pattern {src:?}: {e}"))?;
        if p.i != chars.len() {
            return Err(format!("pattern {src:?}: unexpected )"));
        }
        Ok(Pattern(alt))
    }

    /// True if the pattern matches anywhere in `text` (Python's `re.search`).
    pub fn search(&self, text: &str) -> bool {
        let s: Vec<char> = text.chars().collect();
        // Every branch anchored at `^` can only match at the start.
        let anchored = self.0.iter().all(|q| matches!(q.first(), Some(Node::Start)));
        if anchored {
            return !alt_ends(&self.0, &s, 0).is_empty();
        }
        (0..=s.len()).any(|start| !alt_ends(&self.0, &s, start).is_empty())
    }
}

// The matcher computes the set of positions a node or sequence can end at,
// iteratively. Repeat never recurses per matched character, so long inputs do
// not overflow the stack.
fn alt_ends(a: &[Vec<Node>], s: &[char], pos: usize) -> Vec<usize> {
    let mut out = BTreeSet::new();
    for q in a {
        for e in seq_ends(q, s, pos) {
            out.insert(e);
        }
    }
    out.into_iter().collect()
}

fn seq_ends(q: &[Node], s: &[char], start: usize) -> Vec<usize> {
    let mut positions = alloc::vec![start];
    for n in q {
        let mut next = BTreeSet::new();
        for &p in &positions {
            for e in node_ends(n, s, p) {
                next.insert(e);
            }
        }
        positions = next.into_iter().collect();
        if positions.is_empty() {
            break;
        }
    }
    positions
}

fn node_ends(n: &Node, s: &[char], pos: usize) -> Vec<usize> {
    match n {
        Node::Char(c) => if s.get(pos) == Some(c) { alloc::vec![pos + 1] } else { Vec::new() },
        Node::Any => if s.get(pos).is_some_and(|c| *c != '\n') { alloc::vec![pos + 1] } else { Vec::new() },
        Node::Class(r, neg) => {
            if s.get(pos).is_some_and(|c| r.iter().any(|(lo, hi)| lo <= c && c <= hi) != *neg) {
                alloc::vec![pos + 1]
            } else {
                Vec::new()
            }
        }
        Node::Start => if pos == 0 { alloc::vec![pos] } else { Vec::new() },
        Node::End => {
            if pos == s.len() || (pos + 1 == s.len() && s[pos] == '\n') {
                alloc::vec![pos]
            } else {
                Vec::new()
            }
        }
        Node::Group(a) => alt_ends(a, s, pos),
        Node::Look(neg, a) => {
            let hit = !alt_ends(a, s, pos).is_empty();
            if hit != *neg { alloc::vec![pos] } else { Vec::new() }
        }
        Node::Repeat(inner, min, max) => repeat_ends(inner, *min, *max, s, pos),
    }
}

fn repeat_ends(n: &Node, min: usize, max: Option<usize>, s: &[char], pos: usize) -> Vec<usize> {
    let mut out = BTreeSet::new();
    if min == 0 {
        out.insert(pos);
    }
    let mut frontier: BTreeSet<usize> = BTreeSet::new();
    frontier.insert(pos);
    let mut count = 0usize;
    while max.is_none_or(|m| count < m) {
        let mut next = BTreeSet::new();
        for &p in &frontier {
            for e in node_ends(n, s, p) {
                next.insert(e);
            }
        }
        if next.is_empty() {
            break;
        }
        count += 1;
        if count >= min {
            out.extend(next.iter().copied());
        }
        if next == frontier {
            // Repeating the same frontier is a fixed point; every further
            // repetition stays inside it.
            if count < min && max.is_none_or(|m| m >= min) {
                out.extend(next.iter().copied());
            }
            break;
        }
        frontier = next;
    }
    out.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::Pattern;

    fn m(p: &str, t: &str) -> bool {
        Pattern::new(p).unwrap().search(t)
    }

    #[test]
    fn contract_patterns() {
        let h = "^blake3:[0-9a-f]{64}$";
        assert!(m(h, &alloc::format!("blake3:{}", "a".repeat(64))));
        assert!(m(h, &alloc::format!("blake3:{}\n", "a".repeat(64))), "Python's $ matches before a final newline");
        assert!(!m(h, &alloc::format!("blake3:{}", "a".repeat(63))));
        assert!(!m(h, &alloc::format!("blake3:{}", "A".repeat(64))));
        let path = "^(?!/)(?!.*\\.\\.)[A-Za-z0-9._/-]+$";
        assert!(m(path, "adapters/a.safetensors"));
        assert!(!m(path, "/etc/passwd"));
        assert!(!m(path, "a/../b"));
        assert!(!m(path, "a b"));
        let semver = "^[0-9]+\\.[0-9]+\\.[0-9]+(-[0-9A-Za-z.-]+)?$";
        assert!(m(semver, "0.1.0") && m(semver, "1.2.3-rc.1") && !m(semver, "1.2") && !m(semver, "1.2.3-"));
        let name = "^[a-z0-9][a-z0-9._-]{0,63}$";
        assert!(m(name, "rust-nostd") && !m(name, "-x") && !m(name, &"a".repeat(65)) && m(name, &"a".repeat(64)));
        assert!(m("b", "abc") && !m("^b", "abc"), "search, not match");
        assert!(m("^(a|bc)+$", "abca") && !m("^(a|bc)+$", "ab"));
        assert!(m("^[^/]+$", "x") && !m("^[^/]+$", "a/b"));
        assert!(m("^\\d{4}-\\w+\\s?$", "2026-ab_ "));
        assert!(Pattern::new("a+?").is_err() && Pattern::new("\\p{L}").is_err() && Pattern::new("(?<n>a)").is_err() && Pattern::new("a)").is_err());
    }

    #[test]
    fn long_inputs_do_not_overflow_the_stack() {
        let text = "a".repeat(120_000);
        assert!(m("^a*$", &text));
        assert!(!m("^a*$", &alloc::format!("{text}b")));
        assert!(m("a+", &text));
        assert!(m("^[a]{120000}$", &text));
    }
}
