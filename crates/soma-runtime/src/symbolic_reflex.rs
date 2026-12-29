// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust Inline Symbolic Reflex Engine (`SymbolicReflexEngine`).
//!
//! A tiny local model (0.6B–1.7B) does not need to *be* a calculator, constraint
//! solver, or encyclopedia — it only needs calibrated metacognition (knowing its
//! competence boundary) plus microsecond in-process symbolic organ dispatch.
//!
//! This module implements a zero-external-dependency symbolic reflex layer that
//! executes inline organs in `< 50 µs` and splices exact results back into the
//! generation stream:
//! 1. [`SymbolicMathOrgan`]: recursive-descent exact `i128` + `f64` calculator
//!    supporting decimal/hex/binary/octal/float literals, bitwise & alignment
//!    builtins, and implicit hallucinated-equation interception.
//! 2. [`SymbolicConstraintOrgan`]: exact `#[repr(C)]` struct layout solver and
//!    relational constraint checker.
//! 3. [`CompetenceRouter`]: pure-Rust linear classifier over mid-layer hidden
//!    states (`h_mid`) trained by `competence_distill.py` (with out-of-the-box
//!    heuristic fallback).
//! 4. [`SymbolicReflexEngine`]: three-path dispatcher (explicit metacognitive
//!    tags, implicit interception with [`GroundedCoDecoder`], and zero-overhead
//!    `SelfCompute` pass-through).

use std::collections::BTreeMap;
use std::fmt;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::grounded_decode::{GroundedCoDecoder, GroundingDecision};

// ---------------------------------------------------------------------------
// 1. SymbolicOrganKind
// ---------------------------------------------------------------------------

/// Dispatch target for the competence router and symbolic reflex engine.
///
/// The integer index (`0..6`) maps 1-to-1 with weights exported from Python's
/// `competence_distill.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SymbolicOrganKind {
    /// Model is inside its competence boundary — let it answer neurally.
    SelfCompute,
    /// Exact arithmetic, hex/binary, bitwise, alignment, and modular math.
    MathOrgan,
    /// `.handbook` / 16 KB EGM / `SpanArchive` exact factual lookup.
    HandbookOrgan,
    /// Exact struct layout, alignment, interval, and linear constraint solving.
    EgmConstraintOrgan,
    /// Deterministic code/type/compiler verification.
    VerifierOrgan,
    /// Unknown external world state requiring a structured tool call.
    ExternalTool,
}

impl SymbolicOrganKind {
    /// Canonical ordered list matching `index()` (`0..6`).
    pub const ALL: [SymbolicOrganKind; 6] = [
        Self::SelfCompute,
        Self::MathOrgan,
        Self::HandbookOrgan,
        Self::EgmConstraintOrgan,
        Self::VerifierOrgan,
        Self::ExternalTool,
    ];

    /// Stable 0-based class index matching `competence_distill.py` export order.
    #[inline]
    pub const fn index(self) -> usize {
        match self {
            Self::SelfCompute => 0,
            Self::MathOrgan => 1,
            Self::HandbookOrgan => 2,
            Self::EgmConstraintOrgan => 3,
            Self::VerifierOrgan => 4,
            Self::ExternalTool => 5,
        }
    }

    /// Convert a 0-based class index back into a [`SymbolicOrganKind`].
    #[inline]
    pub const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::SelfCompute),
            1 => Some(Self::MathOrgan),
            2 => Some(Self::HandbookOrgan),
            3 => Some(Self::EgmConstraintOrgan),
            4 => Some(Self::VerifierOrgan),
            5 => Some(Self::ExternalTool),
            _ => None,
        }
    }

    /// Canonical inline XML-style tag name emitted by a metacognitive Spine/lobe.
    #[inline]
    pub const fn tag_name(self) -> &'static str {
        match self {
            Self::SelfCompute => "self",
            Self::MathOrgan => "calc",
            Self::HandbookOrgan => "handbook",
            Self::EgmConstraintOrgan => "egm",
            Self::VerifierOrgan => "verify",
            Self::ExternalTool => "tool",
        }
    }

    /// Parse an inline tag name (case-insensitive) into its [`SymbolicOrganKind`].
    pub fn from_tag_name(tag: &str) -> Option<Self> {
        match tag.trim().to_ascii_lowercase().as_str() {
            "self" => Some(Self::SelfCompute),
            "calc" => Some(Self::MathOrgan),
            "handbook" => Some(Self::HandbookOrgan),
            "egm" => Some(Self::EgmConstraintOrgan),
            "verify" => Some(Self::VerifierOrgan),
            "tool" => Some(Self::ExternalTool),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// 2. SymbolicMathOrgan
// ---------------------------------------------------------------------------

/// Result of evaluating a symbolic math expression.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MathValue {
    /// Exact signed 128-bit integer formatted in decimal.
    Int(i128),
    /// Exact signed 128-bit integer formatted in uppercase hexadecimal (`0x...`).
    Hex(i128),
    /// IEEE-754 double-precision float fallback for fractional/real values.
    Float(f64),
}

impl MathValue {
    /// Deterministic canonical string formatting.
    pub fn format(&self) -> String {
        match *self {
            Self::Int(v) => v.to_string(),
            Self::Hex(v) => {
                if v < 0 {
                    format!("-0x{:X}", v.unsigned_abs())
                } else {
                    format!("0x{:X}", v)
                }
            }
            Self::Float(v) => {
                if v == 0.0 {
                    // Normalize -0.0 to 0
                    "0".to_string()
                } else {
                    format!("{v}")
                }
            }
        }
    }

    /// Return the exact `i128` value if this is an integer or hex variant.
    #[inline]
    pub fn as_i128(&self) -> Option<i128> {
        match *self {
            Self::Int(v) | Self::Hex(v) => Some(v),
            Self::Float(_) => None,
        }
    }

    /// Convert to `f64` for mixed float arithmetic or comparison.
    #[inline]
    pub fn as_f64(&self) -> f64 {
        match *self {
            Self::Int(v) | Self::Hex(v) => v as f64,
            Self::Float(v) => v,
        }
    }

    /// Returns `true` if this value should preserve hexadecimal formatting.
    #[inline]
    pub fn is_hex(&self) -> bool {
        matches!(self, Self::Hex(_))
    }

    /// Numeric equality across `Int`, `Hex`, and `Float` representations.
    pub fn numeric_eq(&self, other: &Self) -> bool {
        match (self.as_i128(), other.as_i128()) {
            (Some(a), Some(b)) => a == b,
            _ => {
                let a = self.as_f64();
                let b = other.as_f64();
                if !a.is_finite() || !b.is_finite() {
                    return false;
                }
                let scale = 1.0_f64.max(a.abs()).max(b.abs());
                (a - b).abs() <= 1e-9 * scale
            }
        }
    }

    fn make_int(v: i128, hex: bool) -> Self {
        if hex {
            Self::Hex(v)
        } else {
            Self::Int(v)
        }
    }
}

impl fmt::Display for MathValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.format())
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Int(i128),
    Hex(i128),
    Float(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    StarStar,
    Slash,
    SlashSlash,
    Percent,
    Tilde,
    Amp,
    Caret,
    Pipe,
    Shl,
    Shr,
    LParen,
    RParen,
    Comma,
}

fn tokenize_math(input: &str) -> Result<Vec<Token>, String> {
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    let mut tokens = Vec::with_capacity(16);

    while i < len {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }

        // Numbers: 0x..., 0b..., 0o..., decimal, float
        if b.is_ascii_digit() || (b == b'.' && i + 1 < len && bytes[i + 1].is_ascii_digit()) {
            if b == b'0' && i + 1 < len {
                match bytes[i + 1] {
                    b'x' | b'X' => {
                        let start = i + 2;
                        let mut j = start;
                        let mut buf = String::new();
                        while j < len && (bytes[j].is_ascii_hexdigit() || bytes[j] == b'_') {
                            if bytes[j] != b'_' {
                                buf.push(bytes[j] as char);
                            }
                            j += 1;
                        }
                        if buf.is_empty() {
                            return Err("empty hex literal".to_string());
                        }
                        let v = i128::from_str_radix(&buf, 16)
                            .map_err(|e| format!("invalid hex literal '0x{buf}': {e}"))?;
                        tokens.push(Token::Hex(v));
                        i = j;
                        continue;
                    }
                    b'b' | b'B' => {
                        let start = i + 2;
                        let mut j = start;
                        let mut buf = String::new();
                        while j < len && (bytes[j] == b'0' || bytes[j] == b'1' || bytes[j] == b'_')
                        {
                            if bytes[j] != b'_' {
                                buf.push(bytes[j] as char);
                            }
                            j += 1;
                        }
                        if buf.is_empty() {
                            return Err("empty binary literal".to_string());
                        }
                        let v = i128::from_str_radix(&buf, 2)
                            .map_err(|e| format!("invalid binary literal '0b{buf}': {e}"))?;
                        tokens.push(Token::Int(v));
                        i = j;
                        continue;
                    }
                    b'o' | b'O' => {
                        let start = i + 2;
                        let mut j = start;
                        let mut buf = String::new();
                        while j < len && ((b'0'..=b'7').contains(&bytes[j]) || bytes[j] == b'_') {
                            if bytes[j] != b'_' {
                                buf.push(bytes[j] as char);
                            }
                            j += 1;
                        }
                        if buf.is_empty() {
                            return Err("empty octal literal".to_string());
                        }
                        let v = i128::from_str_radix(&buf, 8)
                            .map_err(|e| format!("invalid octal literal '0o{buf}': {e}"))?;
                        tokens.push(Token::Int(v));
                        i = j;
                        continue;
                    }
                    _ => {}
                }
            }

            let mut j = i;
            let mut buf = String::new();
            let mut is_float = false;

            while j < len && (bytes[j].is_ascii_digit() || bytes[j] == b'_') {
                if bytes[j] != b'_' {
                    buf.push(bytes[j] as char);
                }
                j += 1;
            }
            if j < len && bytes[j] == b'.' {
                is_float = true;
                buf.push('.');
                j += 1;
                while j < len && (bytes[j].is_ascii_digit() || bytes[j] == b'_') {
                    if bytes[j] != b'_' {
                        buf.push(bytes[j] as char);
                    }
                    j += 1;
                }
            }
            if j < len && (bytes[j] == b'e' || bytes[j] == b'E') {
                is_float = true;
                buf.push('e');
                j += 1;
                if j < len && (bytes[j] == b'+' || bytes[j] == b'-') {
                    buf.push(bytes[j] as char);
                    j += 1;
                }
                let exp_start = j;
                while j < len && (bytes[j].is_ascii_digit() || bytes[j] == b'_') {
                    if bytes[j] != b'_' {
                        buf.push(bytes[j] as char);
                    }
                    j += 1;
                }
                if j == exp_start {
                    return Err(format!("invalid float exponent in '{buf}'"));
                }
            }

            if is_float {
                let v: f64 = buf
                    .parse()
                    .map_err(|e| format!("invalid float literal '{buf}': {e}"))?;
                tokens.push(Token::Float(v));
            } else {
                let v: i128 = buf
                    .parse()
                    .map_err(|e| format!("invalid integer literal '{buf}': {e}"))?;
                tokens.push(Token::Int(v));
            }
            i = j;
            continue;
        }

        // Identifiers (builtin function names)
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            tokens.push(Token::Ident(input[start..i].to_string()));
            continue;
        }

        // Two-character operators
        if i + 1 < len {
            let two = (b, bytes[i + 1]);
            match two {
                (b'*', b'*') => {
                    tokens.push(Token::StarStar);
                    i += 2;
                    continue;
                }
                (b'/', b'/') => {
                    tokens.push(Token::SlashSlash);
                    i += 2;
                    continue;
                }
                (b'<', b'<') => {
                    tokens.push(Token::Shl);
                    i += 2;
                    continue;
                }
                (b'>', b'>') => {
                    tokens.push(Token::Shr);
                    i += 2;
                    continue;
                }
                _ => {}
            }
        }

        // Single-character operators and punctuation
        let tok = match b {
            b'+' => Token::Plus,
            b'-' => Token::Minus,
            b'*' => Token::Star,
            b'/' => Token::Slash,
            b'%' => Token::Percent,
            b'~' => Token::Tilde,
            b'&' => Token::Amp,
            b'^' => Token::Caret,
            b'|' => Token::Pipe,
            b'(' => Token::LParen,
            b')' => Token::RParen,
            b',' => Token::Comma,
            _ => return Err(format!("unexpected character '{}'", b as char)),
        };
        tokens.push(tok);
        i += 1;
    }

    Ok(tokens)
}

struct MathParser<'a> {
    tokens: &'a [Token],
    pos: usize,
}

impl<'a> MathParser<'a> {
    fn new(tokens: &'a [Token]) -> Self {
        Self { tokens, pos: 0 }
    }

    #[inline]
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    #[inline]
    fn next(&mut self) -> Option<&Token> {
        let tok = self.tokens.get(self.pos);
        if tok.is_some() {
            self.pos += 1;
        }
        tok
    }

    fn parse_expr(&mut self) -> Result<MathValue, String> {
        self.parse_bit_or()
    }

    fn parse_bit_or(&mut self) -> Result<MathValue, String> {
        let mut lhs = self.parse_bit_xor()?;
        while matches!(self.peek(), Some(Token::Pipe)) {
            self.next();
            let rhs = self.parse_bit_xor()?;
            lhs = eval_bitwise_binop(lhs, rhs, |a, b| a | b, "|")?;
        }
        Ok(lhs)
    }

    fn parse_bit_xor(&mut self) -> Result<MathValue, String> {
        let mut lhs = self.parse_bit_and()?;
        while matches!(self.peek(), Some(Token::Caret)) {
            self.next();
            let rhs = self.parse_bit_and()?;
            lhs = eval_bitwise_binop(lhs, rhs, |a, b| a ^ b, "^")?;
        }
        Ok(lhs)
    }

    fn parse_bit_and(&mut self) -> Result<MathValue, String> {
        let mut lhs = self.parse_shift()?;
        while matches!(self.peek(), Some(Token::Amp)) {
            self.next();
            let rhs = self.parse_shift()?;
            lhs = eval_bitwise_binop(lhs, rhs, |a, b| a & b, "&")?;
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<MathValue, String> {
        let mut lhs = self.parse_add()?;
        loop {
            match self.peek() {
                Some(Token::Shl) => {
                    self.next();
                    let rhs = self.parse_add()?;
                    lhs = eval_shift(lhs, rhs, true)?;
                }
                Some(Token::Shr) => {
                    self.next();
                    let rhs = self.parse_add()?;
                    lhs = eval_shift(lhs, rhs, false)?;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<MathValue, String> {
        let mut lhs = self.parse_mul()?;
        loop {
            match self.peek() {
                Some(Token::Plus) => {
                    self.next();
                    let rhs = self.parse_mul()?;
                    lhs = eval_add_sub(lhs, rhs, true);
                }
                Some(Token::Minus) => {
                    self.next();
                    let rhs = self.parse_mul()?;
                    lhs = eval_add_sub(lhs, rhs, false);
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<MathValue, String> {
        let mut lhs = self.parse_unary()?;
        loop {
            match self.peek() {
                Some(Token::Star) => {
                    self.next();
                    let rhs = self.parse_unary()?;
                    lhs = eval_mul(lhs, rhs);
                }
                Some(Token::Slash) => {
                    self.next();
                    let rhs = self.parse_unary()?;
                    lhs = eval_div(lhs, rhs)?;
                }
                Some(Token::SlashSlash) => {
                    self.next();
                    let rhs = self.parse_unary()?;
                    lhs = eval_floor_div(lhs, rhs)?;
                }
                Some(Token::Percent) => {
                    self.next();
                    let rhs = self.parse_unary()?;
                    lhs = eval_rem(lhs, rhs)?;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<MathValue, String> {
        match self.peek() {
            Some(Token::Plus) => {
                self.next();
                self.parse_unary()
            }
            Some(Token::Minus) => {
                self.next();
                let v = self.parse_unary()?;
                Ok(match v {
                    MathValue::Int(x) => match x.checked_neg() {
                        Some(n) => MathValue::Int(n),
                        None => MathValue::Float(-(x as f64)),
                    },
                    MathValue::Hex(x) => match x.checked_neg() {
                        Some(n) => MathValue::Hex(n),
                        None => MathValue::Float(-(x as f64)),
                    },
                    MathValue::Float(x) => MathValue::Float(-x),
                })
            }
            Some(Token::Tilde) => {
                self.next();
                let v = self.parse_unary()?;
                match v {
                    MathValue::Int(x) => Ok(MathValue::Int(!x)),
                    MathValue::Hex(x) => Ok(MathValue::Hex(!x)),
                    MathValue::Float(_) => {
                        Err("bitwise '~' is only valid on integer values".to_string())
                    }
                }
            }
            _ => self.parse_power(),
        }
    }

    fn parse_power(&mut self) -> Result<MathValue, String> {
        let base = self.parse_primary()?;
        if matches!(self.peek(), Some(Token::StarStar)) {
            self.next();
            let exp = self.parse_unary()?;
            return eval_pow(base, exp);
        }
        Ok(base)
    }

    fn parse_primary(&mut self) -> Result<MathValue, String> {
        match self.next().cloned() {
            Some(Token::Int(v)) => Ok(MathValue::Int(v)),
            Some(Token::Hex(v)) => Ok(MathValue::Hex(v)),
            Some(Token::Float(v)) => Ok(MathValue::Float(v)),
            Some(Token::LParen) => {
                let inner = self.parse_expr()?;
                match self.next() {
                    Some(Token::RParen) => Ok(inner),
                    _ => Err("expected closing ')'".to_string()),
                }
            }
            Some(Token::Ident(name)) => {
                if !matches!(self.peek(), Some(Token::LParen)) {
                    return Err(format!("unknown identifier '{name}'"));
                }
                self.next(); // consume '('
                let mut args = Vec::new();
                if !matches!(self.peek(), Some(Token::RParen)) {
                    loop {
                        args.push(self.parse_expr()?);
                        match self.peek() {
                            Some(Token::Comma) => {
                                self.next();
                            }
                            Some(Token::RParen) => break,
                            _ => return Err(format!("expected ',' or ')' in call to '{name}'")),
                        }
                    }
                }
                self.next(); // consume ')'
                eval_builtin(&name, &args)
            }
            Some(tok) => Err(format!("unexpected token {tok:?}")),
            None => Err("unexpected end of expression".to_string()),
        }
    }
}

fn eval_bitwise_binop<F>(
    lhs: MathValue,
    rhs: MathValue,
    op: F,
    sym: &str,
) -> Result<MathValue, String>
where
    F: FnOnce(i128, i128) -> i128,
{
    let hex = lhs.is_hex() || rhs.is_hex();
    match (lhs.as_i128(), rhs.as_i128()) {
        (Some(a), Some(b)) => Ok(MathValue::make_int(op(a, b), hex)),
        _ => Err(format!("bitwise '{sym}' requires integer operands")),
    }
}

fn eval_shift(lhs: MathValue, rhs: MathValue, left: bool) -> Result<MathValue, String> {
    let hex = lhs.is_hex();
    let (Some(a), Some(b)) = (lhs.as_i128(), rhs.as_i128()) else {
        return Err("shift operator requires integer operands".to_string());
    };
    if !(0..128).contains(&b) {
        return Err(format!("shift count {b} out of range 0..128"));
    }
    let res = if left {
        a.wrapping_shl(b as u32)
    } else {
        a.wrapping_shr(b as u32)
    };
    Ok(MathValue::make_int(res, hex))
}

fn eval_add_sub(lhs: MathValue, rhs: MathValue, is_add: bool) -> MathValue {
    let hex = lhs.is_hex() || rhs.is_hex();
    if let (Some(a), Some(b)) = (lhs.as_i128(), rhs.as_i128()) {
        let checked = if is_add {
            a.checked_add(b)
        } else {
            a.checked_sub(b)
        };
        if let Some(v) = checked {
            return MathValue::make_int(v, hex);
        }
    }
    let a = lhs.as_f64();
    let b = rhs.as_f64();
    MathValue::Float(if is_add { a + b } else { a - b })
}

fn eval_mul(lhs: MathValue, rhs: MathValue) -> MathValue {
    let hex = lhs.is_hex() || rhs.is_hex();
    if let (Some(a), Some(b)) = (lhs.as_i128(), rhs.as_i128()) {
        if let Some(v) = a.checked_mul(b) {
            return MathValue::make_int(v, hex);
        }
    }
    MathValue::Float(lhs.as_f64() * rhs.as_f64())
}

fn eval_div(lhs: MathValue, rhs: MathValue) -> Result<MathValue, String> {
    let hex = lhs.is_hex() || rhs.is_hex();
    if let (Some(a), Some(b)) = (lhs.as_i128(), rhs.as_i128()) {
        if b == 0 {
            return Err("division by zero".to_string());
        }
        // Guard `i128::MIN / -1` before computing the remainder: `%` itself
        // overflows for that pair, so only take the exact-integer path when
        // both remainder and quotient are representable.
        if let (Some(r), Some(q)) = (a.checked_rem(b), a.checked_div(b)) {
            if r == 0 {
                return Ok(MathValue::make_int(q, hex));
            }
        }
        return Ok(MathValue::Float((a as f64) / (b as f64)));
    }
    let b = rhs.as_f64();
    if b == 0.0 {
        return Err("division by zero".to_string());
    }
    Ok(MathValue::Float(lhs.as_f64() / b))
}

fn eval_floor_div(lhs: MathValue, rhs: MathValue) -> Result<MathValue, String> {
    let hex = lhs.is_hex() || rhs.is_hex();
    if let (Some(a), Some(b)) = (lhs.as_i128(), rhs.as_i128()) {
        if b == 0 {
            return Err("integer division by zero".to_string());
        }
        // Floor division matching Python `//`.
        let q = a.checked_div(b).ok_or_else(|| "integer division overflow".to_string())?;
        let r = a % b;
        let floored = if r != 0 && ((a < 0) != (b < 0)) {
            q - 1
        } else {
            q
        };
        return Ok(MathValue::make_int(floored, hex));
    }
    let b = rhs.as_f64();
    if b == 0.0 {
        return Err("division by zero".to_string());
    }
    Ok(MathValue::Float((lhs.as_f64() / b).floor()))
}

fn eval_rem(lhs: MathValue, rhs: MathValue) -> Result<MathValue, String> {
    let hex = lhs.is_hex() || rhs.is_hex();
    if let (Some(a), Some(b)) = (lhs.as_i128(), rhs.as_i128()) {
        if b == 0 {
            return Err("modulo by zero".to_string());
        }
        if let Some(r) = a.checked_rem(b) {
            return Ok(MathValue::make_int(r, hex));
        }
        return Ok(MathValue::Float((a as f64) % (b as f64)));
    }
    let b = rhs.as_f64();
    if b == 0.0 {
        return Err("modulo by zero".to_string());
    }
    Ok(MathValue::Float(lhs.as_f64() % b))
}

fn eval_pow(base: MathValue, exp: MathValue) -> Result<MathValue, String> {
    let hex = base.is_hex();
    if let (Some(a), Some(b)) = (base.as_i128(), exp.as_i128()) {
        if b >= 0 && b <= u32::MAX as i128 {
            if let Some(v) = a.checked_pow(b as u32) {
                return Ok(MathValue::make_int(v, hex));
            }
        }
    }
    let res = base.as_f64().powf(exp.as_f64());
    if !res.is_finite() {
        return Err("exponentiation overflow or domain error".to_string());
    }
    Ok(MathValue::Float(res))
}

fn exact_gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn exact_align_up(x: i128, a: i128) -> Result<i128, String> {
    if a <= 0 {
        return Err(format!("align_up alignment must be > 0, got {a}"));
    }
    let rem = x.rem_euclid(a);
    if rem == 0 {
        Ok(x)
    } else {
        x.checked_add(a - rem)
            .ok_or_else(|| "align_up overflow".to_string())
    }
}

fn exact_align_down(x: i128, a: i128) -> Result<i128, String> {
    if a <= 0 {
        return Err(format!("align_down alignment must be > 0, got {a}"));
    }
    let rem = x.rem_euclid(a);
    x.checked_sub(rem)
        .ok_or_else(|| "align_down overflow".to_string())
}

fn eval_builtin(name: &str, args: &[MathValue]) -> Result<MathValue, String> {
    match name {
        "align_up" => {
            if args.len() != 2 {
                return Err("align_up expects 2 arguments".to_string());
            }
            let (Some(x), Some(a)) = (args[0].as_i128(), args[1].as_i128()) else {
                return Err("align_up requires integer arguments".to_string());
            };
            let v = exact_align_up(x, a)?;
            Ok(MathValue::make_int(v, args[0].is_hex()))
        }
        "align_down" => {
            if args.len() != 2 {
                return Err("align_down expects 2 arguments".to_string());
            }
            let (Some(x), Some(a)) = (args[0].as_i128(), args[1].as_i128()) else {
                return Err("align_down requires integer arguments".to_string());
            };
            let v = exact_align_down(x, a)?;
            Ok(MathValue::make_int(v, args[0].is_hex()))
        }
        "is_pow2" => {
            if args.len() != 1 {
                return Err("is_pow2 expects 1 argument".to_string());
            }
            let Some(x) = args[0].as_i128() else {
                return Err("is_pow2 requires an integer argument".to_string());
            };
            let ok = x > 0 && (x & (x - 1)) == 0;
            Ok(MathValue::Int(i128::from(ok)))
        }
        "gcd" => {
            if args.len() != 2 {
                return Err("gcd expects 2 arguments".to_string());
            }
            let (Some(a), Some(b)) = (args[0].as_i128(), args[1].as_i128()) else {
                return Err("gcd requires integer arguments".to_string());
            };
            let g = exact_gcd(a.unsigned_abs(), b.unsigned_abs()) as i128;
            Ok(MathValue::make_int(g, args[0].is_hex() && args[1].is_hex()))
        }
        "lcm" => {
            if args.len() != 2 {
                return Err("lcm expects 2 arguments".to_string());
            }
            let (Some(a), Some(b)) = (args[0].as_i128(), args[1].as_i128()) else {
                return Err("lcm requires integer arguments".to_string());
            };
            let ua = a.unsigned_abs();
            let ub = b.unsigned_abs();
            if ua == 0 || ub == 0 {
                return Ok(MathValue::Int(0));
            }
            let g = exact_gcd(ua, ub);
            let l = (ua / g)
                .checked_mul(ub)
                .and_then(|v| i128::try_from(v).ok())
                .ok_or_else(|| "lcm overflow".to_string())?;
            Ok(MathValue::make_int(l, args[0].is_hex() && args[1].is_hex()))
        }
        "popcount" => {
            if args.len() != 1 {
                return Err("popcount expects 1 argument".to_string());
            }
            let Some(x) = args[0].as_i128() else {
                return Err("popcount requires an integer argument".to_string());
            };
            Ok(MathValue::Int((x as u128).count_ones() as i128))
        }
        "clz" => {
            if args.len() != 1 {
                return Err("clz expects 1 argument".to_string());
            }
            let Some(x) = args[0].as_i128() else {
                return Err("clz requires an integer argument".to_string());
            };
            if x < 0 {
                return Err("clz requires a non-negative integer".to_string());
            }
            let ux = x as u128;
            let lz = if ux <= u64::MAX as u128 {
                (ux as u64).leading_zeros() as i128
            } else {
                ux.leading_zeros() as i128
            };
            Ok(MathValue::Int(lz))
        }
        "log2" => {
            if args.len() != 1 {
                return Err("log2 expects 1 argument".to_string());
            }
            if let Some(x) = args[0].as_i128() {
                if x <= 0 {
                    return Err("log2 requires a positive argument".to_string());
                }
                if (x & (x - 1)) == 0 {
                    return Ok(MathValue::Int(x.ilog2() as i128));
                }
                return Ok(MathValue::Float((x as f64).log2()));
            }
            let x = args[0].as_f64();
            if x <= 0.0 || !x.is_finite() {
                return Err("log2 requires a positive finite argument".to_string());
            }
            Ok(MathValue::Float(x.log2()))
        }
        "abs" => {
            if args.len() != 1 {
                return Err("abs expects 1 argument".to_string());
            }
            match args[0] {
                MathValue::Int(x) => match x.checked_abs() {
                    Some(v) => Ok(MathValue::Int(v)),
                    None => Ok(MathValue::Float((x as f64).abs())),
                },
                MathValue::Hex(x) => match x.checked_abs() {
                    Some(v) => Ok(MathValue::Hex(v)),
                    None => Ok(MathValue::Float((x as f64).abs())),
                },
                MathValue::Float(x) => Ok(MathValue::Float(x.abs())),
            }
        }
        "min" => {
            if args.len() != 2 {
                return Err("min expects 2 arguments".to_string());
            }
            if let (Some(a), Some(b)) = (args[0].as_i128(), args[1].as_i128()) {
                let hex = if a <= b {
                    args[0].is_hex()
                } else {
                    args[1].is_hex()
                };
                return Ok(MathValue::make_int(a.min(b), hex));
            }
            Ok(MathValue::Float(args[0].as_f64().min(args[1].as_f64())))
        }
        "max" => {
            if args.len() != 2 {
                return Err("max expects 2 arguments".to_string());
            }
            if let (Some(a), Some(b)) = (args[0].as_i128(), args[1].as_i128()) {
                let hex = if a >= b {
                    args[0].is_hex()
                } else {
                    args[1].is_hex()
                };
                return Ok(MathValue::make_int(a.max(b), hex));
            }
            Ok(MathValue::Float(args[0].as_f64().max(args[1].as_f64())))
        }
        "hex" => {
            if args.len() != 1 {
                return Err("hex expects 1 argument".to_string());
            }
            let Some(x) = args[0].as_i128() else {
                return Err("hex requires an integer argument".to_string());
            };
            Ok(MathValue::Hex(x))
        }
        _ => Err(format!("unknown builtin function '{name}'")),
    }
}

/// Pure-Rust, zero-dependency exact arithmetic, bitwise, and alignment organ.
#[derive(Debug, Clone, Copy, Default)]
pub struct SymbolicMathOrgan;

impl SymbolicMathOrgan {
    /// Create a new [`SymbolicMathOrgan`].
    #[inline]
    pub const fn new() -> Self {
        Self
    }

    /// Parse and evaluate an arithmetic/bitwise/alignment expression.
    pub fn eval(&self, expr: &str) -> Result<MathValue, String> {
        let trimmed = expr.trim();
        if trimmed.is_empty() {
            return Err("empty math expression".to_string());
        }
        let tokens = tokenize_math(trimmed)?;
        if tokens.is_empty() {
            return Err("empty math expression".to_string());
        }
        let mut parser = MathParser::new(&tokens);
        let value = parser.parse_expr()?;
        if parser.pos != tokens.len() {
            return Err(format!(
                "unexpected trailing token {:?}",
                tokens[parser.pos]
            ));
        }
        Ok(value)
    }

    /// Detect uncalibrated inline mental-math guesses such as
    /// `0x1000 + 27 * 16 = 0x11A0` or `347 * 89 = 30893` and return
    /// `(expr, wrong_guess, exact_value)` when the guess disagrees with exact
    /// evaluation.
    pub fn detect_and_verify_inline_equation(&self, text: &str) -> Option<(String, String, String)> {
        self.find_first_wrong_equation_span(text)
            .map(|m| (m.expr, m.wrong_guess, m.exact_value))
    }

    fn find_first_wrong_equation_span(&self, text: &str) -> Option<WrongEquationSpan> {
        let bytes = text.as_bytes();
        let len = bytes.len();
        let mut i = 0;

        while i < len {
            if bytes[i] == b'=' {
                // Skip ==, !=, <=, >=
                let prev_is_rel = i > 0 && matches!(bytes[i - 1], b'=' | b'!' | b'<' | b'>');
                let next_is_eq = i + 1 < len && bytes[i + 1] == b'=';
                if prev_is_rel || next_is_eq {
                    i += 1;
                    continue;
                }

                // Extract candidate RHS literal immediately after '='.
                if let Some((rhs_start, rhs_end)) = extract_rhs_number_span(text, i + 1) {
                    let rhs_str = text[rhs_start..rhs_end].trim();
                    if let Ok(rhs_val) = self.eval(rhs_str) {
                        // Extract longest valid computable LHS expression before '='.
                        if let Some((lhs_start, lhs_end, lhs_val)) =
                            self.extract_lhs_expr_before(text, i)
                        {
                            if !lhs_val.numeric_eq(&rhs_val) {
                                let want_hex = lhs_val.is_hex()
                                    || rhs_str.starts_with("0x")
                                    || rhs_str.starts_with("0X")
                                    || rhs_str.starts_with("-0x")
                                    || rhs_str.starts_with("-0X");
                                let formatted = match lhs_val.as_i128() {
                                    Some(v) if want_hex => MathValue::Hex(v).format(),
                                    _ => lhs_val.format(),
                                };
                                return Some(WrongEquationSpan {
                                    rhs_start,
                                    rhs_end,
                                    expr: text[lhs_start..lhs_end].trim().to_string(),
                                    wrong_guess: rhs_str.to_string(),
                                    exact_value: formatted,
                                });
                            }
                        }
                    }
                }
            }
            i += 1;
        }
        None
    }

    fn extract_lhs_expr_before(
        &self,
        text: &str,
        eq_pos: usize,
    ) -> Option<(usize, usize, MathValue)> {
        let bytes = text.as_bytes();
        let mut end = eq_pos;
        while end > 0 && bytes[end - 1].is_ascii_whitespace() {
            end -= 1;
        }
        if end == 0 {
            return None;
        }

        // Walk backward over characters that can legally appear inside a math expression.
        let mut scan = end;
        while scan > 0 {
            let b = bytes[scan - 1];
            let allowed = b.is_ascii_alphanumeric()
                || b.is_ascii_whitespace()
                || matches!(
                    b,
                    b'+' | b'-'
                        | b'*'
                        | b'/'
                        | b'%'
                        | b'&'
                        | b'^'
                        | b'|'
                        | b'<'
                        | b'>'
                        | b'~'
                        | b'('
                        | b')'
                        | b','
                        | b'_'
                        | b'.'
                );
            if !allowed {
                break;
            }
            scan -= 1;
        }

        // Collect candidate start offsets (beginning of region and after whitespace)
        // and try from leftmost to rightmost so we capture the full expression
        // (e.g. "0x1000 + 27 * 16" rather than just "27 * 16").
        let mut starts = Vec::new();
        let mut pos = scan;
        while pos < end {
            while pos < end && bytes[pos].is_ascii_whitespace() {
                pos += 1;
            }
            if pos < end {
                starts.push(pos);
            }
            while pos < end && !bytes[pos].is_ascii_whitespace() {
                pos += 1;
            }
        }

        for start in starts {
            let candidate = text[start..end].trim();
            if candidate.is_empty() || !expr_has_computation(candidate) {
                continue;
            }
            if let Ok(val) = self.eval(candidate) {
                return Some((start, end, val));
            }
        }
        None
    }
}

struct WrongEquationSpan {
    rhs_start: usize,
    rhs_end: usize,
    expr: String,
    wrong_guess: String,
    exact_value: String,
}

fn expr_has_computation(expr: &str) -> bool {
    let bytes = expr.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'+' | b'*' | b'/' | b'%' | b'&' | b'^' | b'|' | b'<' | b'>' | b'~' | b'(' => {
                return true;
            }
            b'-' => {
                // Ignore a lone leading unary minus on a single literal (e.g. "-5").
                if i > 0 {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn extract_rhs_number_span(text: &str, start: usize) -> Option<(usize, usize)> {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = start;
    while i < len && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if i >= len {
        return None;
    }
    let num_start = i;
    if bytes[i] == b'-' || bytes[i] == b'+' {
        i += 1;
        if i >= len {
            return None;
        }
    }
    if bytes[i] == b'0' && i + 1 < len {
        match bytes[i + 1] {
            b'x' | b'X' => {
                i += 2;
                let digits_start = i;
                while i < len && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
                    i += 1;
                }
                return (i > digits_start).then_some((num_start, i));
            }
            b'b' | b'B' => {
                i += 2;
                let digits_start = i;
                while i < len && (bytes[i] == b'0' || bytes[i] == b'1' || bytes[i] == b'_') {
                    i += 1;
                }
                return (i > digits_start).then_some((num_start, i));
            }
            b'o' | b'O' => {
                i += 2;
                let digits_start = i;
                while i < len && ((b'0'..=b'7').contains(&bytes[i]) || bytes[i] == b'_') {
                    i += 1;
                }
                return (i > digits_start).then_some((num_start, i));
            }
            _ => {}
        }
    }
    if !bytes[i].is_ascii_digit() {
        return None;
    }
    while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
        i += 1;
    }
    // Consume fractional part only if '.' is followed by a digit (avoid sentence period).
    if i + 1 < len && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
        i += 1;
        while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
            i += 1;
        }
    }
    Some((num_start, i))
}

// ---------------------------------------------------------------------------
// 3. SymbolicConstraintOrgan
// ---------------------------------------------------------------------------

/// Result of evaluating a struct-layout or relational constraint query.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConstraintResult {
    pub satisfied: bool,
    pub summary: String,
    pub computed_values: BTreeMap<String, String>,
}

/// Pure-Rust exact struct-layout (`#[repr(C)]`) and relational constraint organ.
#[derive(Debug, Clone, Copy, Default)]
pub struct SymbolicConstraintOrgan {
    math: SymbolicMathOrgan,
}

impl SymbolicConstraintOrgan {
    /// Create a new [`SymbolicConstraintOrgan`].
    #[inline]
    pub const fn new() -> Self {
        Self {
            math: SymbolicMathOrgan::new(),
        }
    }

    /// Evaluate either `layout(field1:size:align, ...)` or
    /// `check(expr1 <op> expr2)`.
    pub fn eval(&self, spec: &str) -> Result<ConstraintResult, String> {
        let trimmed = spec.trim();
        if let Some(inner) = strip_call(trimmed, "layout") {
            return self.eval_layout(inner);
        }
        if let Some(inner) = strip_call(trimmed, "check") {
            return self.eval_check(inner);
        }
        // Allow direct relational expression without outer `check(...)`.
        if find_comparison_op(trimmed).is_some() {
            return self.eval_check(trimmed);
        }
        Err(format!(
            "unsupported constraint expression '{trimmed}' (expected layout(...) or check(...))"
        ))
    }

    /// Compute exact C / Rust `#[repr(C)]` field offsets, total size (aligned to
    /// max alignment), alignment, and padding bytes.
    ///
    /// Input format: `field1:size:align, field2:size:align, ...`
    pub fn eval_layout(&self, fields_spec: &str) -> Result<ConstraintResult, String> {
        let trimmed = fields_spec.trim();
        if trimmed.is_empty() {
            return Err("empty layout specification".to_string());
        }

        let mut offset: i128 = 0;
        let mut max_align: i128 = 1;
        let mut total_padding: i128 = 0;
        let mut computed = BTreeMap::new();
        let mut field_summaries = Vec::new();

        for raw_field in trimmed.split(',') {
            let entry = raw_field.trim();
            if entry.is_empty() {
                continue;
            }
            let parts: Vec<&str> = entry.split(':').map(str::trim).collect();
            if parts.len() != 3 {
                return Err(format!(
                    "invalid layout field '{entry}' (expected name:size:align)"
                ));
            }
            let name = parts[0];
            if name.is_empty() {
                return Err(format!("empty field name in '{entry}'"));
            }
            let size = self
                .math
                .eval(parts[1])?
                .as_i128()
                .ok_or_else(|| format!("size for '{name}' must be an integer"))?;
            let align = self
                .math
                .eval(parts[2])?
                .as_i128()
                .ok_or_else(|| format!("align for '{name}' must be an integer"))?;
            if size < 0 {
                return Err(format!("size for '{name}' must be >= 0, got {size}"));
            }
            if align <= 0 || (align & (align - 1)) != 0 {
                return Err(format!(
                    "alignment for '{name}' must be a positive power of 2, got {align}"
                ));
            }

            let aligned_offset = exact_align_up(offset, align)?;
            let pad = aligned_offset - offset;
            total_padding += pad;
            max_align = max_align.max(align);

            computed.insert(format!("{name}.offset"), aligned_offset.to_string());
            computed.insert(format!("{name}.size"), size.to_string());
            computed.insert(format!("{name}.align"), align.to_string());
            field_summaries.push(format!("{name}@{aligned_offset}"));

            offset = aligned_offset
                .checked_add(size)
                .ok_or_else(|| "layout size overflow".to_string())?;
        }

        if field_summaries.is_empty() {
            return Err("layout specification contained no fields".to_string());
        }

        let total_size = exact_align_up(offset, max_align)?;
        let tail_pad = total_size - offset;
        total_padding += tail_pad;

        computed.insert("total_size".to_string(), total_size.to_string());
        computed.insert("align".to_string(), max_align.to_string());
        computed.insert("padding_bytes".to_string(), total_padding.to_string());

        let summary = format!(
            "repr(C) layout: {} | size={} align={} padding={}",
            field_summaries.join(", "),
            total_size,
            max_align,
            total_padding
        );

        Ok(ConstraintResult {
            satisfied: true,
            summary,
            computed_values: computed,
        })
    }

    /// Evaluate a relational constraint (`==`, `!=`, `<=`, `>=`, `<`, `>`)
    /// using [`SymbolicMathOrgan`] for exact arithmetic.
    pub fn eval_check(&self, expr: &str) -> Result<ConstraintResult, String> {
        let trimmed = expr.trim();
        let (op_pos, op) = find_comparison_op(trimmed)
            .ok_or_else(|| format!("no comparison operator found in '{trimmed}'"))?;
        let lhs_str = trimmed[..op_pos].trim();
        let rhs_str = trimmed[op_pos + op.len()..].trim();
        if lhs_str.is_empty() || rhs_str.is_empty() {
            return Err(format!("incomplete comparison '{trimmed}'"));
        }

        let lhs_val = self.math.eval(lhs_str)?;
        let rhs_val = self.math.eval(rhs_str)?;

        let satisfied = match (lhs_val.as_i128(), rhs_val.as_i128()) {
            (Some(a), Some(b)) => match op {
                "==" => a == b,
                "!=" => a != b,
                "<=" => a <= b,
                ">=" => a >= b,
                "<" => a < b,
                ">" => a > b,
                _ => unreachable!(),
            },
            _ => {
                let a = lhs_val.as_f64();
                let b = rhs_val.as_f64();
                match op {
                    "==" => lhs_val.numeric_eq(&rhs_val),
                    "!=" => !lhs_val.numeric_eq(&rhs_val),
                    "<=" => a <= b,
                    ">=" => a >= b,
                    "<" => a < b,
                    ">" => a > b,
                    _ => unreachable!(),
                }
            }
        };

        let mut computed = BTreeMap::new();
        computed.insert("lhs".to_string(), lhs_val.format());
        computed.insert("rhs".to_string(), rhs_val.format());
        computed.insert("op".to_string(), op.to_string());
        computed.insert("satisfied".to_string(), satisfied.to_string());

        let status = if satisfied { "SAT" } else { "UNSAT" };
        let summary = format!(
            "{status}: {} {op} {} (lhs={}, rhs={})",
            lhs_str,
            rhs_str,
            lhs_val.format(),
            rhs_val.format()
        );

        Ok(ConstraintResult {
            satisfied,
            summary,
            computed_values: computed,
        })
    }
}

fn strip_call<'a>(input: &'a str, fn_name: &str) -> Option<&'a str> {
    let rest = input.strip_prefix(fn_name)?;
    let rest = rest.trim_start();
    let rest = rest.strip_prefix('(')?;
    let rest = rest.strip_suffix(')')?;
    Some(rest)
}

fn find_comparison_op(s: &str) -> Option<(usize, &'static str)> {
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut depth: usize = 0;
    let mut i = 0;

    while i < len {
        match bytes[i] {
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            _ if depth == 0 => {
                if i + 1 < len {
                    match (bytes[i], bytes[i + 1]) {
                        (b'=', b'=') => return Some((i, "==")),
                        (b'!', b'=') => return Some((i, "!=")),
                        (b'<', b'=') => return Some((i, "<=")),
                        (b'>', b'=') => return Some((i, ">=")),
                        (b'<', b'<') | (b'>', b'>') => {
                            // Skip bitwise shift operators.
                            i += 2;
                            continue;
                        }
                        _ => {}
                    }
                }
                if bytes[i] == b'<' {
                    return Some((i, "<"));
                }
                if bytes[i] == b'>' {
                    return Some((i, ">"));
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

// ---------------------------------------------------------------------------
// 4. CompetenceRouterWeights & CompetenceRouter
// ---------------------------------------------------------------------------

/// Linear classifier weights exported from Python `competence_distill.py`
/// mapping mid-layer hidden states `h_mid` (`[input_dim]`) to the 6
/// [`SymbolicOrganKind`] classes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompetenceRouterWeights {
    /// Weight matrix of shape `[6][input_dim]`.
    pub weights: Vec<Vec<f32>>,
    /// Per-class bias vector `[6]`.
    pub bias: [f32; 6],
    /// Logit-Lens epistemic surprise threshold above which ungrounded neural
    /// outputs are routed to a symbolic organ or abstained.
    pub surprise_threshold: f32,
    /// Minimum softmax confidence required to trust the linear classifier's
    /// top prediction before falling back to heuristic arbitration.
    pub confidence_threshold: f32,
}

impl CompetenceRouterWeights {
    /// Serialize weights to JSON.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }

    /// Deserialize weights from JSON produced by `competence_distill.py`.
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }

    /// Expected hidden-state input dimension (`0` if empty/malformed).
    pub fn input_dim(&self) -> usize {
        if self.weights.len() != 6 {
            return 0;
        }
        let dim = self.weights[0].len();
        if dim > 0 && self.weights.iter().all(|row| row.len() == dim) {
            dim
        } else {
            0
        }
    }
}

/// Output of [`CompetenceRouter::route`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RouteDecision {
    pub organ: SymbolicOrganKind,
    pub confidence: f32,
    pub reason: String,
}

/// Calibrated metacognitive router deciding whether the local model should
/// self-compute neurally or dispatch to a deterministic symbolic organ.
#[derive(Debug, Clone)]
pub struct CompetenceRouter {
    weights: Option<CompetenceRouterWeights>,
    surprise_threshold: f32,
    confidence_threshold: f32,
}

impl Default for CompetenceRouter {
    fn default() -> Self {
        Self::default_heuristic()
    }
}

impl CompetenceRouter {
    /// Construct a heuristic router that works out of the box before trained
    /// `competence_distill.py` weights are loaded.
    pub fn default_heuristic() -> Self {
        Self {
            weights: None,
            surprise_threshold: 0.45,
            confidence_threshold: 0.55,
        }
    }

    /// Construct a router backed by trained linear probe weights.
    pub fn from_weights(weights: CompetenceRouterWeights) -> Self {
        let surprise_threshold = weights.surprise_threshold;
        let confidence_threshold = weights.confidence_threshold;
        Self {
            weights: Some(weights),
            surprise_threshold,
            confidence_threshold,
        }
    }

    /// Access the loaded linear weights, if any.
    #[inline]
    pub fn weights(&self) -> Option<&CompetenceRouterWeights> {
        self.weights.as_ref()
    }

    /// Current Logit-Lens epistemic surprise threshold.
    #[inline]
    pub fn surprise_threshold(&self) -> f32 {
        self.surprise_threshold
    }

    /// Route `(prompt, h_mid, logit_lens_surprise)` to the optimal organ.
    pub fn route(&self, prompt: &str, h_mid: &[f32], logit_lens_surprise: f32) -> RouteDecision {
        let surprise = if logit_lens_surprise.is_finite() {
            logit_lens_surprise.max(0.0)
        } else {
            1.0
        };

        // 1. Linear probe over `h_mid` when trained weights match input dimension.
        if let Some(w) = &self.weights {
            let dim = w.input_dim();
            if dim > 0 && h_mid.len() == dim {
                let mut logits = [0.0_f32; 6];
                for cls in 0..6 {
                    let mut acc = w.bias[cls];
                    let row = &w.weights[cls];
                    for (wi, hi) in row.iter().zip(h_mid.iter()) {
                        acc += wi * hi;
                    }
                    logits[cls] = acc;
                }
                let probs = softmax6(logits);
                let mut best_idx = 0usize;
                let mut best_prob = probs[0];
                for (idx, &p) in probs.iter().enumerate().skip(1) {
                    if p > best_prob {
                        best_prob = p;
                        best_idx = idx;
                    }
                }
                let organ = SymbolicOrganKind::from_index(best_idx)
                    .unwrap_or(SymbolicOrganKind::SelfCompute);
                if best_prob >= self.confidence_threshold {
                    return RouteDecision {
                        organ,
                        confidence: best_prob,
                        reason: format!(
                            "linear h_mid probe -> {:?} (p={best_prob:.3}, surprise={surprise:.3})",
                            organ
                        ),
                    };
                }
            }
        }

        // 2. Heuristic fallback combining lexical triggers, `h_mid` energy, and
        //    Logit-Lens epistemic surprise.
        self.route_heuristic(prompt, h_mid, surprise)
    }

    fn route_heuristic(&self, prompt: &str, h_mid: &[f32], surprise: f32) -> RouteDecision {
        let lower = prompt.to_ascii_lowercase();
        let h_energy = rms_norm(h_mid);

        // Constraint / struct layout triggers.
        if lower.contains("layout(")
            || lower.contains("repr(c)")
            || lower.contains("struct layout")
            || lower.contains("field offset")
            || lower.contains("padding bytes")
            || lower.contains("check(")
        {
            return RouteDecision {
                organ: SymbolicOrganKind::EgmConstraintOrgan,
                confidence: 0.90,
                reason: format!(
                    "heuristic layout/constraint trigger (surprise={surprise:.3}, h_rms={h_energy:.3})"
                ),
            };
        }

        // Math / hex / bitwise / alignment triggers.
        if has_math_lexical_trigger(&lower) {
            return RouteDecision {
                organ: SymbolicOrganKind::MathOrgan,
                confidence: 0.88,
                reason: format!(
                    "heuristic math/hex/alignment trigger (surprise={surprise:.3}, h_rms={h_energy:.3})"
                ),
            };
        }

        // Code/type verifier triggers.
        if lower.contains("<verify>")
            || lower.contains("typecheck")
            || lower.contains("borrow check")
            || lower.contains("cargo check")
            || lower.contains("verify code")
        {
            return RouteDecision {
                organ: SymbolicOrganKind::VerifierOrgan,
                confidence: 0.82,
                reason: format!("heuristic verifier trigger (surprise={surprise:.3})"),
            };
        }

        // External world state triggers.
        if lower.contains("weather")
            || lower.contains("current time")
            || lower.contains("stock price")
            || lower.contains("latest news")
            || lower.contains("http://")
            || lower.contains("https://")
            || lower.contains("live status")
        {
            return RouteDecision {
                organ: SymbolicOrganKind::ExternalTool,
                confidence: 0.85,
                reason: format!("heuristic external-world trigger (surprise={surprise:.3})"),
            };
        }

        // Handbook / factual lookup triggers or elevated epistemic surprise.
        let factual_trigger = lower.contains("handbook")
            || lower.contains("port")
            || lower.contains("endpoint")
            || lower.contains("blake3")
            || lower.contains("sha256")
            || lower.contains("register")
            || lower.contains("config");

        if surprise >= self.surprise_threshold || (factual_trigger && surprise >= 0.25) {
            let conf = (0.60 + 0.35 * surprise.min(1.0)).clamp(0.0, 0.99);
            return RouteDecision {
                organ: SymbolicOrganKind::HandbookOrgan,
                confidence: conf,
                reason: format!(
                    "epistemic surprise ({surprise:.3} >= {:.3}) / factual trigger (h_rms={h_energy:.3})",
                    self.surprise_threshold
                ),
            };
        }

        let self_conf = (1.0 - surprise.min(0.95)).clamp(0.05, 0.99);
        RouteDecision {
            organ: SymbolicOrganKind::SelfCompute,
            confidence: self_conf,
            reason: format!(
                "within competence boundary (surprise={surprise:.3}, h_rms={h_energy:.3})"
            ),
        }
    }
}

fn softmax6(logits: [f32; 6]) -> [f32; 6] {
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps = [0.0_f32; 6];
    let mut sum = 0.0_f32;
    for (i, &x) in logits.iter().enumerate() {
        let e = (x - max_v).exp();
        exps[i] = e;
        sum += e;
    }
    if sum > 0.0 && sum.is_finite() {
        for slot in &mut exps {
            *slot /= sum;
        }
    } else {
        exps = [1.0 / 6.0; 6];
    }
    exps
}

fn rms_norm(v: &[f32]) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = v.iter().map(|&x| x * x).sum();
    (sum_sq / (v.len() as f32)).sqrt()
}

fn has_math_lexical_trigger(lower: &str) -> bool {
    if lower.contains("0x")
        || lower.contains("0b")
        || lower.contains("align_up")
        || lower.contains("align_down")
        || lower.contains("is_pow2")
        || lower.contains("popcount")
        || lower.contains("gcd(")
        || lower.contains("lcm(")
        || lower.contains("clz(")
        || lower.contains("log2(")
        || lower.contains("<<")
        || lower.contains(">>")
    {
        return true;
    }
    // Check for arithmetic operator accompanied by digits.
    let has_digit = lower.bytes().any(|b| b.is_ascii_digit());
    if !has_digit {
        return false;
    }
    lower.bytes().any(|b| matches!(b, b'+' | b'*' | b'/' | b'%' | b'^'))
}

// ---------------------------------------------------------------------------
// 4B. EpistemicFailureVector (3L/4 Universal Early-Abort Sensor)
// ---------------------------------------------------------------------------

fn default_epistemic_schema() -> String {
    EpistemicFailureVector::SCHEMA.to_string()
}

fn default_epistemic_threshold() -> f32 {
    0.5
}

/// Universal `3L/4` Epistemic Failure Vector (4–8 KB early-abort sensor).
///
/// Extracted at `layer_fraction = 0.75` (e.g., Layer 21 of 28, 0-based index `20`),
/// this standardized linear probe (`dot((h - mean) / std, direction) + bias`)
/// predicts epistemic failure zero-shot across unseen domains and teleports
/// across Spines via Plato's Key. Matches Python `soma.epistemic_vector/0.1`
/// JSON 1-to-1.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpistemicFailureVector {
    #[serde(default = "default_epistemic_schema")]
    pub schema: String,
    pub layer_index: usize,
    pub total_layers: usize,
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
    pub direction: Vec<f32>,
    pub bias: f32,
    #[serde(default = "default_epistemic_threshold")]
    pub threshold: f32,
    #[serde(default)]
    pub blake3: Option<String>,
}

impl EpistemicFailureVector {
    /// Canonical JSON schema identifier.
    pub const SCHEMA: &'static str = "soma.epistemic_vector/0.1";

    /// Deserialize an [`EpistemicFailureVector`] from `soma.epistemic_vector/0.1` JSON.
    pub fn from_json(json: &str) -> Result<Self, String> {
        serde_json::from_str(json).map_err(|e| format!("invalid EpistemicFailureVector JSON: {e}"))
    }

    /// Serialize this [`EpistemicFailureVector`] to JSON.
    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string(self)
            .map_err(|e| format!("failed to serialize EpistemicFailureVector: {e}"))
    }

    /// Compute the exact standardized dot product `dot((h - mean) / std, direction) + bias`.
    ///
    /// Returns `0.0` if `h_q3` is empty or does not match the vector dimensionality.
    #[inline]
    pub fn score(&self, h_q3: &[f32]) -> f32 {
        let dim = self.direction.len();
        if dim == 0
            || h_q3.len() != dim
            || self.mean.len() != dim
            || self.std.len() != dim
        {
            return 0.0;
        }
        let mut acc = self.bias;
        for i in 0..dim {
            let s = self.std[i];
            let z = if s != 0.0 {
                (h_q3[i] - self.mean[i]) / s
            } else {
                0.0
            };
            acc += z * self.direction[i];
        }
        acc
    }

    /// Returns `true` when the `3L/4` failure score meets or exceeds [`Self::threshold`].
    #[inline]
    pub fn should_early_abort(&self, h_q3: &[f32]) -> bool {
        self.score(h_q3) >= self.threshold
    }

    /// Fraction of transformer layers skipped when early-aborting after `layer_index`.
    ///
    /// Computed as `(total_layers - (layer_index + 1)) / total_layers`
    /// (e.g., `0.25` for 0-based `layer_index = 20` in a 28-layer Spine).
    #[inline]
    pub fn layers_saved_fraction(&self) -> f32 {
        if self.total_layers == 0 {
            return 0.0;
        }
        let executed = self.layer_index.saturating_add(1);
        let saved = self.total_layers.saturating_sub(executed);
        (saved as f32) / (self.total_layers as f32)
    }
}

/// Multi-stage cascaded epistemic early-abort gate (e.g. `L4(0.80) -> L11(0.65) -> L21(0.50)`).
///
/// Empirically tuned on real `Qwen3-1.7B-4bit-fnords` weights on Apple M5 Metal GPU (Moonshot 10):
/// - Aborts 83% of failures at Layer 4 of 28 (`14.3%` depth — skipping `85.7%` of transformer layers!)
/// - Holds `93.3%` accuracy (`0%` accuracy loss vs. single-stage L21) while cutting average layers
///   executed from `28.0 -> 12.6` and lifting wall-clock speedup from `2.08x -> 3.67x`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct CascadedEpistemicGate {
    pub stages: Vec<EpistemicFailureVector>,
}

impl CascadedEpistemicGate {
    /// Construct a cascaded gate sorted ascending by `layer_index`.
    pub fn new(mut stages: Vec<EpistemicFailureVector>) -> Self {
        stages.sort_by_key(|s| s.layer_index);
        Self { stages }
    }

    /// Check if `layer_index` has a configured epistemic stage and whether it triggers early abort.
    /// Returns `Some((failure_score, layers_saved_fraction))` when `score >= stage.threshold`.
    #[inline]
    pub fn check_stage(&self, layer_index: usize, h_layer: &[f32]) -> Option<(f32, f32)> {
        let stage = self.stages.iter().find(|s| s.layer_index == layer_index)?;
        let s = stage.score(h_layer);
        if s >= stage.threshold {
            Some((s, stage.layers_saved_fraction()))
        } else {
            None
        }
    }
}

// ---------------------------------------------------------------------------
// 5. SymbolicReflexEngine, SymbolicReflexResult & SymbolicReflexMetrics
// ---------------------------------------------------------------------------

/// Cumulative telemetry for [`SymbolicReflexEngine`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct SymbolicReflexMetrics {
    pub total_calls: u64,
    pub inline_math_calls: u64,
    pub inline_handbook_calls: u64,
    pub inline_constraint_calls: u64,
    pub external_tool_routes: u64,
    pub implicit_interceptions: u64,
    pub self_compute_passes: u64,
    pub errors_prevented: u64,
    pub total_latency_us: u64,
    pub mean_latency_us: f64,
}

impl SymbolicReflexMetrics {
    fn record_latency(&mut self, latency_us: u64) {
        self.total_calls = self.total_calls.saturating_add(1);
        self.total_latency_us = self.total_latency_us.saturating_add(latency_us);
        self.mean_latency_us = (self.total_latency_us as f64) / (self.total_calls as f64);
    }
}

/// Output of a single [`SymbolicReflexEngine::process_output`] dispatch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SymbolicReflexResult {
    pub final_text: String,
    pub proposed_text: String,
    pub route: RouteDecision,
    pub organ_invoked: SymbolicOrganKind,
    pub was_modified: bool,
    pub explicit_tags_resolved: usize,
    pub implicit_interception: bool,
    pub errors_prevented: u64,
    pub grounding_decision: Option<GroundingDecision>,
    pub latency_us: u64,
}

/// Inline Symbolic Reflex Engine composing [`SymbolicMathOrgan`],
/// [`SymbolicConstraintOrgan`], [`CompetenceRouter`], optional
/// [`EpistemicFailureVector`], and optional [`GroundedCoDecoder`].
#[derive(Debug, Clone, Default)]
pub struct SymbolicReflexEngine {
    pub math: SymbolicMathOrgan,
    pub constraint: SymbolicConstraintOrgan,
    pub router: CompetenceRouter,
    pub epistemic_vector: Option<EpistemicFailureVector>,
    pub epistemic_cascade: Option<CascadedEpistemicGate>,
    metrics: SymbolicReflexMetrics,
}

impl SymbolicReflexEngine {
    /// Create a new [`SymbolicReflexEngine`] with the given [`CompetenceRouter`].
    pub fn new(router: CompetenceRouter) -> Self {
        Self {
            math: SymbolicMathOrgan::new(),
            constraint: SymbolicConstraintOrgan::new(),
            router,
            epistemic_vector: None,
            epistemic_cascade: None,
            metrics: SymbolicReflexMetrics::default(),
        }
    }

    /// Attach a multi-stage [`CascadedEpistemicGate`] (e.g. `L4 -> L11 -> L21`).
    pub fn with_epistemic_cascade(mut self, cascade: CascadedEpistemicGate) -> Self {
        self.epistemic_cascade = Some(cascade);
        self
    }

    /// Evaluate the cascaded early-abort gate at `layer_index`.
    #[inline]
    pub fn check_cascade_abort(&self, layer_index: usize, h_layer: &[f32]) -> Option<(f32, f32)> {
        self.epistemic_cascade
            .as_ref()
            .and_then(|c| c.check_stage(layer_index, h_layer))
    }

    /// Create an engine using [`CompetenceRouter::default_heuristic`].
    pub fn default_engine() -> Self {
        Self::new(CompetenceRouter::default_heuristic())
    }

    /// Create an engine backed by trained [`CompetenceRouterWeights`].
    pub fn with_router_weights(weights: CompetenceRouterWeights) -> Self {
        Self::new(CompetenceRouter::from_weights(weights))
    }

    /// Attach a `3L/4` [`EpistemicFailureVector`] early-abort sensor to this engine.
    pub fn with_epistemic_vector(mut self, vec: EpistemicFailureVector) -> Self {
        self.epistemic_vector = Some(vec);
        self
    }

    /// Check the attached `3L/4` [`EpistemicFailureVector`] for early abort.
    ///
    /// Returns `Some((failure_score, layers_saved_fraction))` when the sensor
    /// fires (`score >= threshold`), or `None` if no sensor is attached or the
    /// activation is within competence bounds.
    #[inline]
    pub fn check_early_abort(&self, h_q3: &[f32]) -> Option<(f32, f32)> {
        let vec = self.epistemic_vector.as_ref()?;
        let score = vec.score(h_q3);
        if score >= vec.threshold {
            Some((score, vec.layers_saved_fraction()))
        } else {
            None
        }
    }

    /// Snapshot cumulative reflex telemetry.
    #[inline]
    pub fn metrics(&self) -> &SymbolicReflexMetrics {
        &self.metrics
    }

    /// Reset cumulative reflex telemetry counters to zero.
    pub fn reset_metrics(&mut self) {
        self.metrics = SymbolicReflexMetrics::default();
    }

    /// Process a proposed model output through the three-path Symbolic Reflex
    /// pipeline:
    /// - **Path 1 (Explicit Metacognitive Tags):** Resolve `<calc>`, `<egm>`,
    ///   `<handbook>`, `<verify>`, and `<tool>` tags in-place.
    /// - **Path 2 (Implicit Interception):** Catch uncalibrated mental-math
    ///   hallucinations or ungrounded high-surprise factual guesses and splice
    ///   exact symbolic/grounded results.
    /// - **Path 3 (SelfCompute Pass-Through):** Leave outputs inside the
    ///   competence boundary untouched at near-zero overhead.
    pub fn process_output(
        &mut self,
        prompt: &str,
        proposed_text: &str,
        h_mid: &[f32],
        logit_lens_surprise: f32,
        mut grounded: Option<&mut GroundedCoDecoder>,
    ) -> SymbolicReflexResult {
        let t0 = Instant::now();
        let route = self.router.route(prompt, h_mid, logit_lens_surprise);

        // --- Path 1: Explicit Metacognitive Tags ---
        if has_any_explicit_tag(proposed_text) {
            let (spliced, resolved_count, primary_organ, grounding_decision) =
                self.resolve_explicit_tags(proposed_text, logit_lens_surprise, grounded.as_deref_mut());
            if resolved_count > 0 {
                let latency_us = t0.elapsed().as_micros() as u64;
                self.metrics.record_latency(latency_us);
                let was_modified = spliced != proposed_text;
                return SymbolicReflexResult {
                    final_text: spliced,
                    proposed_text: proposed_text.to_string(),
                    route,
                    organ_invoked: primary_organ,
                    was_modified,
                    explicit_tags_resolved: resolved_count,
                    implicit_interception: false,
                    errors_prevented: 0,
                    grounding_decision,
                    latency_us,
                };
            }
        }

        // --- Path 2A: Implicit Math Hallucination Interception ---
        let mut working = proposed_text.to_string();
        let mut math_fixes: u64 = 0;
        // Bounded loop prevents pathological self-rewriting; typically 1 iteration.
        for _ in 0..8 {
            let Some(m) = self.math.find_first_wrong_equation_span(&working) else {
                break;
            };
            working.replace_range(m.rhs_start..m.rhs_end, &m.exact_value);
            math_fixes += 1;
        }
        if math_fixes > 0 {
            self.metrics.inline_math_calls =
                self.metrics.inline_math_calls.saturating_add(math_fixes);
            self.metrics.implicit_interceptions =
                self.metrics.implicit_interceptions.saturating_add(1);
            self.metrics.errors_prevented =
                self.metrics.errors_prevented.saturating_add(math_fixes);
            let latency_us = t0.elapsed().as_micros() as u64;
            self.metrics.record_latency(latency_us);
            return SymbolicReflexResult {
                final_text: working,
                proposed_text: proposed_text.to_string(),
                route,
                organ_invoked: SymbolicOrganKind::MathOrgan,
                was_modified: true,
                explicit_tags_resolved: 0,
                implicit_interception: true,
                errors_prevented: math_fixes,
                grounding_decision: None,
                latency_us,
            };
        }

        // --- Path 2B: Implicit Handbook / GroundedCoDecoder Interception ---
        let high_surprise = logit_lens_surprise >= self.router.surprise_threshold();
        if let Some(dec) = grounded {
            if route.organ == SymbolicOrganKind::HandbookOrgan || high_surprise {
                let span_res =
                    dec.verify_and_ground_span(prompt, proposed_text, logit_lens_surprise);
                if span_res.was_corrected {
                    self.metrics.inline_handbook_calls =
                        self.metrics.inline_handbook_calls.saturating_add(1);
                    self.metrics.implicit_interceptions =
                        self.metrics.implicit_interceptions.saturating_add(1);
                    let prevented = u64::from(span_res.hallucination_prevented);
                    self.metrics.errors_prevented =
                        self.metrics.errors_prevented.saturating_add(prevented);
                    let latency_us = t0.elapsed().as_micros() as u64;
                    self.metrics.record_latency(latency_us);
                    return SymbolicReflexResult {
                        final_text: span_res.grounded_text,
                        proposed_text: proposed_text.to_string(),
                        route,
                        organ_invoked: SymbolicOrganKind::HandbookOrgan,
                        was_modified: true,
                        explicit_tags_resolved: 0,
                        implicit_interception: true,
                        errors_prevented: prevented,
                        grounding_decision: Some(span_res.decision),
                        latency_us,
                    };
                }
            }
        }

        // --- Path 2C: Implicit External Tool Escalation ---
        if route.organ == SymbolicOrganKind::ExternalTool && high_surprise {
            self.metrics.external_tool_routes =
                self.metrics.external_tool_routes.saturating_add(1);
            self.metrics.implicit_interceptions =
                self.metrics.implicit_interceptions.saturating_add(1);
            self.metrics.errors_prevented = self.metrics.errors_prevented.saturating_add(1);
            let latency_us = t0.elapsed().as_micros() as u64;
            self.metrics.record_latency(latency_us);
            return SymbolicReflexResult {
                final_text: format!("<tool>{}</tool>", prompt.trim()),
                proposed_text: proposed_text.to_string(),
                route,
                organ_invoked: SymbolicOrganKind::ExternalTool,
                was_modified: true,
                explicit_tags_resolved: 0,
                implicit_interception: true,
                errors_prevented: 1,
                grounding_decision: None,
                latency_us,
            };
        }

        // --- Path 3: SelfCompute Pass-Through ---
        self.metrics.self_compute_passes = self.metrics.self_compute_passes.saturating_add(1);
        let latency_us = t0.elapsed().as_micros() as u64;
        self.metrics.record_latency(latency_us);
        SymbolicReflexResult {
            final_text: proposed_text.to_string(),
            proposed_text: proposed_text.to_string(),
            route,
            organ_invoked: SymbolicOrganKind::SelfCompute,
            was_modified: false,
            explicit_tags_resolved: 0,
            implicit_interception: false,
            errors_prevented: 0,
            grounding_decision: None,
            latency_us,
        }
    }

    fn resolve_explicit_tags(
        &mut self,
        text: &str,
        logit_lens_surprise: f32,
        mut grounded: Option<&mut GroundedCoDecoder>,
    ) -> (String, usize, SymbolicOrganKind, Option<GroundingDecision>) {
        let mut out = String::with_capacity(text.len());
        let mut cursor = 0usize;
        let mut resolved_count = 0usize;
        let mut primary_organ = SymbolicOrganKind::SelfCompute;
        let mut last_grounding: Option<GroundingDecision> = None;

        while cursor < text.len() {
            let Some(next_tag) = find_next_explicit_tag(text, cursor) else {
                out.push_str(&text[cursor..]);
                break;
            };

            out.push_str(&text[cursor..next_tag.open_start]);
            let inner = text[next_tag.body_start..next_tag.body_end].trim();

            if resolved_count == 0 {
                primary_organ = next_tag.organ;
            }
            resolved_count += 1;

            match next_tag.organ {
                SymbolicOrganKind::MathOrgan => {
                    self.metrics.inline_math_calls =
                        self.metrics.inline_math_calls.saturating_add(1);
                    match self.math.eval(inner) {
                        Ok(v) => out.push_str(&v.format()),
                        Err(e) => out.push_str(&format!("<calc_error>{e}</calc_error>")),
                    }
                }
                SymbolicOrganKind::EgmConstraintOrgan => {
                    self.metrics.inline_constraint_calls =
                        self.metrics.inline_constraint_calls.saturating_add(1);
                    match self.constraint.eval(inner) {
                        Ok(res) => out.push_str(&res.summary),
                        Err(e) => out.push_str(&format!("<egm_error>{e}</egm_error>")),
                    }
                }
                SymbolicOrganKind::HandbookOrgan => {
                    self.metrics.inline_handbook_calls =
                        self.metrics.inline_handbook_calls.saturating_add(1);
                    if let Some(dec) = grounded.as_deref_mut() {
                        let span_res =
                            dec.verify_and_ground_span(inner, "", logit_lens_surprise);
                        out.push_str(&span_res.grounded_text);
                        last_grounding = Some(span_res.decision);
                    } else {
                        out.push_str(&format!("<query>{inner}</query>"));
                    }
                }
                SymbolicOrganKind::VerifierOrgan => {
                    if let Ok(res) = self.constraint.eval(inner) {
                        self.metrics.inline_constraint_calls =
                            self.metrics.inline_constraint_calls.saturating_add(1);
                        out.push_str(&res.summary);
                    } else if let Ok(v) = self.math.eval(inner) {
                        self.metrics.inline_math_calls =
                            self.metrics.inline_math_calls.saturating_add(1);
                        out.push_str(&v.format());
                    } else {
                        out.push_str(&format!("<verify>{inner}</verify>"));
                    }
                }
                SymbolicOrganKind::ExternalTool => {
                    self.metrics.external_tool_routes =
                        self.metrics.external_tool_routes.saturating_add(1);
                    out.push_str(&format!("<tool>{inner}</tool>"));
                }
                SymbolicOrganKind::SelfCompute => {
                    out.push_str(inner);
                }
            }

            cursor = next_tag.close_end;
        }

        (out, resolved_count, primary_organ, last_grounding)
    }
}

struct ExplicitTagMatch {
    organ: SymbolicOrganKind,
    open_start: usize,
    body_start: usize,
    body_end: usize,
    close_end: usize,
}

const EXPLICIT_TAGS: [(SymbolicOrganKind, &str, &str); 5] = [
    (SymbolicOrganKind::MathOrgan, "<calc>", "</calc>"),
    (SymbolicOrganKind::EgmConstraintOrgan, "<egm>", "</egm>"),
    (SymbolicOrganKind::HandbookOrgan, "<handbook>", "</handbook>"),
    (SymbolicOrganKind::VerifierOrgan, "<verify>", "</verify>"),
    (SymbolicOrganKind::ExternalTool, "<tool>", "</tool>"),
];

fn has_any_explicit_tag(text: &str) -> bool {
    EXPLICIT_TAGS
        .iter()
        .any(|(_, open, _)| text.contains(open))
}

fn find_next_explicit_tag(text: &str, from: usize) -> Option<ExplicitTagMatch> {
    let slice = &text[from..];
    let mut best: Option<ExplicitTagMatch> = None;

    for &(organ, open, close) in &EXPLICIT_TAGS {
        if let Some(rel_open) = slice.find(open) {
            let open_start = from + rel_open;
            let body_start = open_start + open.len();
            if let Some(rel_close) = text[body_start..].find(close) {
                let body_end = body_start + rel_close;
                let close_end = body_end + close.len();
                let replace = match &best {
                    None => true,
                    Some(prev) => open_start < prev.open_start,
                };
                if replace {
                    best = Some(ExplicitTagMatch {
                        organ,
                        open_start,
                        body_start,
                        body_end,
                        close_end,
                    });
                }
            }
        }
    }

    best
}

// ---------------------------------------------------------------------------
// 6. Comprehensive Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clamp::HandbookClamper;
    use crate::grounded_decode::EpistemicAbstentionPolicy;

    #[test]
    fn organ_kind_index_and_tag_roundtrip() {
        assert_eq!(SymbolicOrganKind::ALL.len(), 6);
        for (i, &organ) in SymbolicOrganKind::ALL.iter().enumerate() {
            assert_eq!(organ.index(), i);
            assert_eq!(SymbolicOrganKind::from_index(i), Some(organ));
            assert_eq!(SymbolicOrganKind::from_tag_name(organ.tag_name()), Some(organ));
        }
        assert_eq!(SymbolicOrganKind::from_index(6), None);
        assert_eq!(SymbolicOrganKind::from_tag_name("unknown"), None);
    }

    #[test]
    fn math_organ_exact_hex_bitwise_alignment_and_precedence() {
        let math = SymbolicMathOrgan::new();

        // Exact hex arithmetic
        let v = math.eval("0x1000 + 27 * 16").unwrap();
        assert_eq!(v, MathValue::Hex(0x11B0));
        assert_eq!(v.format(), "0x11B0");

        // Precedence & parentheses
        assert_eq!(math.eval("2 + 3 * 4").unwrap(), MathValue::Int(14));
        assert_eq!(math.eval("(2 + 3) * 4").unwrap(), MathValue::Int(20));
        assert_eq!(math.eval("2 ** 10").unwrap(), MathValue::Int(1024));
        assert_eq!(math.eval("-2 ** 2").unwrap(), MathValue::Int(-4));
        assert_eq!(math.eval("(-2) ** 2").unwrap(), MathValue::Int(4));
        assert_eq!(math.eval("1_000 + 0b1010 + 0o755").unwrap(), MathValue::Int(1503));

        // Bitwise & shifts
        assert_eq!(math.eval("(1 << 12) | 0x3F").unwrap(), MathValue::Hex(0x103F));
        assert_eq!(math.eval("0xFF & 0x0F").unwrap(), MathValue::Hex(0x0F));
        assert_eq!(math.eval("0xF0 ^ 0xFF").unwrap(), MathValue::Hex(0x0F));
        assert_eq!(math.eval("0x100 >> 4").unwrap(), MathValue::Hex(0x10));
        assert_eq!(math.eval("~0").unwrap(), MathValue::Int(-1));

        // Division: exact integer vs float fallback vs floor div
        assert_eq!(math.eval("100 / 4").unwrap(), MathValue::Int(25));
        assert_eq!(math.eval("7 / 2").unwrap(), MathValue::Float(3.5));
        assert_eq!(math.eval("7 // 2").unwrap(), MathValue::Int(3));
        assert_eq!(math.eval("-7 // 2").unwrap(), MathValue::Int(-4));
        assert_eq!(math.eval("17 % 5").unwrap(), MathValue::Int(2));

        // Alignment & number-theoretic builtins
        assert_eq!(math.eval("align_up(0x1003, 4096)").unwrap(), MathValue::Hex(0x2000));
        assert_eq!(math.eval("align_up(0x1000, 4096)").unwrap(), MathValue::Hex(0x1000));
        assert_eq!(math.eval("align_down(0x1FFF, 4096)").unwrap(), MathValue::Hex(0x1000));
        assert_eq!(math.eval("is_pow2(4096)").unwrap(), MathValue::Int(1));
        assert_eq!(math.eval("is_pow2(4095)").unwrap(), MathValue::Int(0));
        assert_eq!(math.eval("gcd(84, 36)").unwrap(), MathValue::Int(12));
        assert_eq!(math.eval("lcm(12, 18)").unwrap(), MathValue::Int(36));
        assert_eq!(math.eval("popcount(0xF0F0)").unwrap(), MathValue::Int(8));
        assert_eq!(math.eval("clz(1)").unwrap(), MathValue::Int(63));
        assert_eq!(math.eval("log2(4096)").unwrap(), MathValue::Int(12));
        assert_eq!(math.eval("abs(-42)").unwrap(), MathValue::Int(42));
        assert_eq!(math.eval("min(10, 3)").unwrap(), MathValue::Int(3));
        assert_eq!(math.eval("max(10, 3)").unwrap(), MathValue::Int(10));
        assert_eq!(math.eval("hex(4528)").unwrap(), MathValue::Hex(0x11B0));
    }

    #[test]
    fn constraint_organ_repr_c_layout_and_checks() {
        let organ = SymbolicConstraintOrgan::new();

        let layout = organ.eval("layout(u8:1:1, u64:8:8, u16:2:2)").unwrap();
        assert!(layout.satisfied);
        assert_eq!(layout.computed_values.get("u8.offset").unwrap(), "0");
        assert_eq!(layout.computed_values.get("u64.offset").unwrap(), "8");
        assert_eq!(layout.computed_values.get("u16.offset").unwrap(), "16");
        assert_eq!(layout.computed_values.get("total_size").unwrap(), "24");
        assert_eq!(layout.computed_values.get("align").unwrap(), "8");
        assert_eq!(layout.computed_values.get("padding_bytes").unwrap(), "13");

        let ok = organ.eval("check(0x1000 + 27 * 16 == 0x11B0)").unwrap();
        assert!(ok.satisfied);
        assert!(ok.summary.starts_with("SAT:"));

        let fail = organ.eval("check(align_up(0x1003, 4096) < 0x2000)").unwrap();
        assert!(!fail.satisfied);
        assert!(fail.summary.starts_with("UNSAT:"));

        let shift_cmp = organ.eval("check((1 << 12) >= 4096)").unwrap();
        assert!(shift_cmp.satisfied);
    }

    #[test]
    fn explicit_calc_egm_and_handbook_tag_splicing() {
        let mut engine = SymbolicReflexEngine::default_engine();

        // <calc> tag
        let r1 = engine.process_output(
            "compute address",
            "The target address is <calc>0x1000 + 27 * 16</calc> bytes.",
            &[],
            0.10,
            None,
        );
        assert_eq!(r1.final_text, "The target address is 0x11B0 bytes.");
        assert!(r1.was_modified);
        assert_eq!(r1.explicit_tags_resolved, 1);
        assert_eq!(r1.organ_invoked, SymbolicOrganKind::MathOrgan);

        // <egm> tag
        let r2 = engine.process_output(
            "compute struct layout",
            "Layout: <egm>layout(u8:1:1, u64:8:8, u16:2:2)</egm>",
            &[],
            0.10,
            None,
        );
        assert!(r2.final_text.contains("u8@0, u64@8, u16@16"));
        assert!(r2.final_text.contains("size=24 align=8 padding=13"));
        assert_eq!(r2.organ_invoked, SymbolicOrganKind::EgmConstraintOrgan);

        // <handbook> tag backed by GroundedCoDecoder
        let mut decoder = GroundedCoDecoder::new(
            HandbookClamper::from_rules(vec![], vec![], b"hb_test_hash"),
            EpistemicAbstentionPolicy::default(),
        );
        decoder.register_handbook_fact("soma.grpc_port", "50051", vec!["8080".to_string()]);

        let r3 = engine.process_output(
            "What is soma.grpc_port?",
            "Connect to port <handbook>soma.grpc_port</handbook>.",
            &[],
            0.20,
            Some(&mut decoder),
        );
        assert_eq!(r3.final_text, "Connect to port 50051.");
        assert_eq!(r3.organ_invoked, SymbolicOrganKind::HandbookOrgan);
        assert!(matches!(
            r3.grounding_decision,
            Some(GroundingDecision::ForceClamp(_))
        ));

        // Implicit handbook interception at high surprise (Path 2B)
        let r4 = engine.process_output(
            "soma.grpc_port",
            "8080",
            &[],
            0.85,
            Some(&mut decoder),
        );
        assert_eq!(r4.final_text, "50051");
        assert!(r4.was_modified);
        assert!(r4.implicit_interception);
        assert_eq!(r4.organ_invoked, SymbolicOrganKind::HandbookOrgan);
        assert_eq!(r4.errors_prevented, 1);

        let m = engine.metrics();
        assert_eq!(m.inline_math_calls, 1);
        assert_eq!(m.inline_constraint_calls, 1);
        assert_eq!(m.inline_handbook_calls, 2);
    }

    #[test]
    fn implicit_interception_catches_100_percent_of_wrong_mental_math() {
        let mut engine = SymbolicReflexEngine::default_engine();

        let cases = [
            (
                "The address is 0x1000 + 27 * 16 = 0x11A0.",
                "The address is 0x1000 + 27 * 16 = 0x11B0.",
            ),
            ("347 * 89 = 30893", "347 * 89 = 30883"),
            (
                "Aligned page: align_up(0x1003, 4096) = 0x1000",
                "Aligned page: align_up(0x1003, 4096) = 0x2000",
            ),
            ("Mask: (1 << 8) - 1 = 256", "Mask: (1 << 8) - 1 = 255"),
            (
                "Total: (12 + 8) * 3 = 50 units",
                "Total: (12 + 8) * 3 = 60 units",
            ),
        ];

        for (wrong, expected) in cases {
            let res = engine.process_output("calculate", wrong, &[], 0.15, None);
            assert!(res.was_modified, "expected interception for '{wrong}'");
            assert!(res.implicit_interception);
            assert_eq!(res.organ_invoked, SymbolicOrganKind::MathOrgan);
            assert_eq!(res.final_text, expected);
            assert_eq!(res.errors_prevented, 1);
        }

        // Already-correct equation passes through untouched.
        let ok = engine.process_output(
            "calculate",
            "Verified: 0x1000 + 27 * 16 = 0x11B0.",
            &[],
            0.10,
            None,
        );
        assert!(!ok.was_modified);
        assert!(!ok.implicit_interception);
        assert_eq!(ok.organ_invoked, SymbolicOrganKind::SelfCompute);
        assert_eq!(engine.metrics().errors_prevented, cases.len() as u64);
        assert_eq!(engine.metrics().implicit_interceptions, cases.len() as u64);
        assert_eq!(engine.metrics().self_compute_passes, 1);
    }

    #[test]
    fn competence_router_weights_json_roundtrip_and_h_mid_routing() {
        // 6-class identity linear probe over 6-dim synthetic h_mid.
        let mut weights = vec![vec![0.0_f32; 6]; 6];
        for i in 0..6 {
            weights[i][i] = 6.0;
        }
        let trained = CompetenceRouterWeights {
            weights,
            bias: [0.0; 6],
            surprise_threshold: 0.45,
            confidence_threshold: 0.60,
        };

        let json = trained.to_json().unwrap();
        let decoded = CompetenceRouterWeights::from_json(&json).unwrap();
        assert_eq!(decoded, trained);

        let router = CompetenceRouter::from_weights(decoded);
        for &organ in &SymbolicOrganKind::ALL {
            let mut h_mid = [0.0_f32; 6];
            h_mid[organ.index()] = 1.0;
            let decision = router.route("ambiguous prompt", &h_mid, 0.20);
            assert_eq!(decision.organ, organ);
            assert!(decision.confidence > 0.90);
        }
    }

    #[test]
    fn inline_symbolic_math_latency_is_well_under_50us() {
        let mut engine = SymbolicReflexEngine::default_engine();
        let iterations = 500;
        let t0 = Instant::now();
        for _ in 0..iterations {
            let res = engine.process_output(
                "compute",
                "Result = <calc>align_up(0x1000 + 27 * 16, 4096)</calc>",
                &[],
                0.10,
                None,
            );
            assert_eq!(res.final_text, "Result = 0x2000");
        }
        let elapsed_us = t0.elapsed().as_micros() as f64;
        let per_call_us = elapsed_us / (iterations as f64);
        assert!(
            per_call_us < 50.0,
            "expected < 50 µs/call, got {per_call_us:.2} µs/call"
        );
    }

    #[test]
    fn epistemic_failure_vector_json_roundtrip_and_layers_saved() {
        let vec = EpistemicFailureVector {
            schema: EpistemicFailureVector::SCHEMA.to_string(),
            layer_index: 20,
            total_layers: 28,
            mean: vec![1.0, -2.0, 0.5, 4.0],
            std: vec![2.0, 0.5, 1.0, 4.0],
            direction: vec![0.5, -0.5, 0.5, 0.5],
            bias: 0.1,
            threshold: 0.5,
            blake3: Some("deadbeef".to_string()),
        };

        let json = vec.to_json().unwrap();
        let decoded = EpistemicFailureVector::from_json(&json).unwrap();
        assert_eq!(decoded, vec);
        assert_eq!(decoded.schema, "soma.epistemic_vector/0.1");
        assert!((decoded.layers_saved_fraction() - 0.25).abs() < 1e-6);

        // Default threshold (0.5) and optional blake3 when omitted from JSON.
        let minimal_json = r#"{
            "schema": "soma.epistemic_vector/0.1",
            "layer_index": 20,
            "total_layers": 28,
            "mean": [0.0, 0.0],
            "std": [1.0, 1.0],
            "direction": [1.0, 0.0],
            "bias": 0.0
        }"#;
        let minimal = EpistemicFailureVector::from_json(minimal_json).unwrap();
        assert!((minimal.threshold - 0.5).abs() < 1e-6);
        assert_eq!(minimal.blake3, None);
    }

    #[test]
    fn epistemic_failure_vector_scoring_and_engine_early_abort() {
        let vec = EpistemicFailureVector {
            schema: EpistemicFailureVector::SCHEMA.to_string(),
            layer_index: 20,
            total_layers: 28,
            mean: vec![1.0, -2.0, 0.5, 4.0],
            std: vec![2.0, 0.5, 1.0, 4.0],
            direction: vec![0.5, -0.5, 0.5, 0.5],
            bias: 0.1,
            threshold: 0.5,
            blake3: None,
        };

        // Failure activation:
        // z = [(3-1)/2, (-3-(-2))/0.5, (1.5-0.5)/1, (8-4)/4] = [1.0, -2.0, 1.0, 1.0]
        // dot(z, [0.5, -0.5, 0.5, 0.5]) + 0.1 = 0.5 + 1.0 + 0.5 + 0.5 + 0.1 = 2.6
        let failure_h = [3.0_f32, -3.0, 1.5, 8.0];
        let fail_score = vec.score(&failure_h);
        assert!((fail_score - 2.6).abs() < 1e-5, "got {fail_score}");
        assert!(vec.should_early_abort(&failure_h));

        // Competent activation:
        // z = [(-1-1)/2, (-1-(-2))/0.5, (0.5-0.5)/1, (4-4)/4] = [-1.0, 2.0, 0.0, 0.0]
        // dot(z, [0.5, -0.5, 0.5, 0.5]) + 0.1 = -0.5 - 1.0 + 0.0 + 0.0 + 0.1 = -1.4
        let competent_h = [-1.0_f32, -1.0, 0.5, 4.0];
        let comp_score = vec.score(&competent_h);
        assert!((comp_score - (-1.4)).abs() < 1e-5, "got {comp_score}");
        assert!(!vec.should_early_abort(&competent_h));

        // Dimension mismatch returns 0.0 and does not abort (threshold = 0.5).
        assert_eq!(vec.score(&[1.0, 2.0]), 0.0);
        assert!(!vec.should_early_abort(&[1.0, 2.0]));

        // Engine without attached vector returns None.
        let plain_engine = SymbolicReflexEngine::default_engine();
        assert_eq!(plain_engine.check_early_abort(&failure_h), None);

        // Engine with attached vector fires on failure and passes through on competent.
        let engine = SymbolicReflexEngine::default_engine().with_epistemic_vector(vec);
        let abort = engine.check_early_abort(&failure_h).expect("expected early abort");
        assert!((abort.0 - 2.6).abs() < 1e-5);
        assert!((abort.1 - 0.25).abs() < 1e-6);
        assert_eq!(engine.check_early_abort(&competent_h), None);
    }

    #[test]
    fn epistemic_failure_vector_1024d_scoring_latency_under_2us() {
        let dim = 1024;
        let vec = EpistemicFailureVector {
            schema: EpistemicFailureVector::SCHEMA.to_string(),
            layer_index: 20,
            total_layers: 28,
            mean: (0..dim).map(|i| (i as f32) * 0.001).collect(),
            std: vec![1.25_f32; dim],
            direction: (0..dim)
                .map(|i| if i % 2 == 0 { 0.03125 } else { -0.03125 })
                .collect(),
            bias: 0.05,
            threshold: 0.5,
            blake3: None,
        };
        let h_q3: Vec<f32> = (0..dim).map(|i| ((i % 17) as f32) * 0.1).collect();

        // Warm-up
        let _ = std::hint::black_box(vec.score(std::hint::black_box(&h_q3)));

        let iterations = 10_000;
        let t0 = Instant::now();
        let mut acc = 0.0_f32;
        for _ in 0..iterations {
            acc += vec.score(std::hint::black_box(&h_q3));
        }
        let _ = std::hint::black_box(acc);
        let elapsed_ns = t0.elapsed().as_nanos() as f64;
        let per_call_us = (elapsed_ns / (iterations as f64)) / 1000.0;
        // Load-fence test is calibrated for optimized builds; unoptimized debug
        // builds are allowed a looser budget.
        let budget_us = if cfg!(debug_assertions) { 50.0 } else { 2.0 };
        assert!(
            per_call_us < budget_us,
            "expected < {budget_us:.1} µs/call for 1024-d scoring, got {per_call_us:.3} µs/call"
        );
    }

    #[test]
    fn cascaded_epistemic_gate_aborts_at_l4_l11_or_l21() {
        let mk = |layer_index: usize, threshold: f32| EpistemicFailureVector {
            schema: EpistemicFailureVector::SCHEMA.to_string(),
            layer_index,
            total_layers: 28,
            mean: vec![0.0; 4],
            std: vec![1.0; 4],
            direction: vec![1.0, 0.0, 0.0, 0.0],
            bias: 0.0,
            threshold,
            blake3: None,
        };
        let cascade = CascadedEpistemicGate::new(vec![mk(20, 0.50), mk(3, 0.80), mk(10, 0.65)]);
        assert_eq!(cascade.stages[0].layer_index, 3);
        let engine = SymbolicReflexEngine::default_engine().with_epistemic_cascade(cascade);

        // Obvious failure (score=0.90) aborts at Layer 4 (index 3), saving 24/28 = 85.7% layers!
        let (s4, saved4) = engine
            .check_cascade_abort(3, &[0.90, 0.0, 0.0, 0.0])
            .expect("should abort at L4");
        assert!((s4 - 0.90).abs() < 1e-6);
        assert!((saved4 - (24.0 / 28.0)).abs() < 1e-6);

        // Ambiguous at L4 (0.70 < 0.80) continues -> aborts at L11 (0.70 >= 0.65), saving 17/28 layers
        assert!(engine.check_cascade_abort(3, &[0.70, 0.0, 0.0, 0.0]).is_none());
        let (_, saved11) = engine
            .check_cascade_abort(10, &[0.70, 0.0, 0.0, 0.0])
            .expect("should abort at L11");
        assert!((saved11 - (17.0 / 28.0)).abs() < 1e-6);

        // Competent (0.20) passes all stages
        assert!(engine.check_cascade_abort(3, &[0.20, 0.0, 0.0, 0.0]).is_none());
        assert!(engine.check_cascade_abort(10, &[0.20, 0.0, 0.0, 0.0]).is_none());
        assert!(engine.check_cascade_abort(20, &[0.20, 0.0, 0.0, 0.0]).is_none());
    }
}
