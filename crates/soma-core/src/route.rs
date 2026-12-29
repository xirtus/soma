// SPDX-License-Identifier: Apache-2.0
//! Which crafts to mount for a prompt: the same hard routing by keywords and
//! domains as the Python harness's `CraftRouter`, so both pick the same crafts
//! (tests/data/route_cases.json holds the shared cases).
//!
//! `always` crafts are always picked. An `on_demand` craft is picked when the
//! prompt hits one of its keywords (+1 each) or domains (+2 each). Higher
//! scores first, ties by name; within an exclusive group only the first is
//! kept; at most `max_on_demand` on-demand crafts.

use crate::bundle::{Craft, Fs};
use crate::value::parse_json;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

/// What the Python harness uses.
pub const MAX_ON_DEMAND: usize = 4;

/// A craft to mount, and why.
#[derive(Clone, Debug, PartialEq)]
pub struct Pick {
    pub name: String,
    /// The id to send Zebra: `"crafts": [{"id": hash, "scale": scale}]`.
    pub hash: String,
    pub scale: f32,
    /// `"always"`, or what the prompt hit: `keyword "no_std", domain "rust"`.
    pub why: String,
    /// Infinite for `always`.
    pub score: f64,
}

/// The words of a prompt as the harness splits them (`[A-Za-z0-9_#+.:-]+`), lowercased.
fn words(prompt: &str) -> Vec<String> {
    prompt.split(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '#' | '+' | '.' | ':' | '-'))).filter(|w| !w.is_empty()).map(|w| w.to_lowercase()).collect()
}

/// Square root without std (Newton iteration); returns 0 for non-positive or non-finite inputs.
fn sqrt(x: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        return 0.0;
    }
    let mut g = if x > 1.0 { x / 2.0 } else { (x + 1.0) / 2.0 };
    for _ in 0..64 {
        let next = 0.5 * (g + x / g);
        if (next - g).abs() <= f64::EPSILON * next.max(1.0) {
            return next;
        }
        g = next;
    }
    g
}

/// Cosine similarity, matching the Python harness's `_cosine_similarity`.
pub fn cosine_similarity(a: &[f64], b: &[f64]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if !dot.is_finite() || !na.is_finite() || !nb.is_finite() {
        return 0.0;
    }
    let (na, nb) = (sqrt(na), sqrt(nb));
    if na <= 0.0 || nb <= 0.0 {
        return 0.0;
    }
    dot / (na * nb)
}

/// A craft's score for a prompt, including optional trigger-vector cosine similarity.
pub fn score_with_vectors(
    craft: &Craft,
    prompt: &str,
    domains: &[&str],
    prompt_vec: Option<&[f64]>,
    trigger_vec: Option<&[f64]>,
) -> (f64, Vec<String>) {
    let text = prompt.to_lowercase();
    let ws = words(prompt);
    let doms: Vec<String> = domains.iter().map(|d| d.to_lowercase()).collect();
    let (mut s, mut hits) = (0.0, Vec::new());
    for kw in &craft.keywords {
        let k = kw.to_lowercase();
        if ws.contains(&k) || (k.chars().count() > 3 && text.contains(&k)) {
            s += 1.0;
            hits.push(format!("keyword {kw:?}"));
        }
    }
    for d in &craft.domains {
        let k = d.to_lowercase();
        if doms.contains(&k) || ws.contains(&k) {
            s += 2.0;
            hits.push(format!("domain {d:?}"));
        }
    }
    if let (Some(pv), Some(tv)) = (prompt_vec, trigger_vec) {
        if pv.len() == tv.len() && !pv.is_empty() {
            let cos = cosine_similarity(pv, tv);
            if cos > 0.0 {
                s += cos * 2.0;
                hits.push("trigger_vec".into());
            }
        }
    }
    (s, hits)
}

/// A craft's score for a prompt and what it hit.
pub fn score(craft: &Craft, prompt: &str, domains: &[&str]) -> (f64, Vec<String>) {
    score_with_vectors(craft, prompt, domains, None, None)
}

fn route_internal(
    crafts: &[Craft],
    prompt: &str,
    domains: &[&str],
    max_on_demand: usize,
    prompt_vec: Option<&[f64]>,
    trigger_vectors: &[Option<Vec<f64>>],
) -> Vec<Pick> {
    let mut scored: Vec<(f64, &Craft, String)> = Vec::new();
    for (idx, c) in crafts.iter().enumerate() {
        if c.mount == "always" {
            scored.push((f64::INFINITY, c, "always".into()));
        } else {
            let tv = trigger_vectors.get(idx).and_then(|t| t.as_deref());
            let (s, hits) = score_with_vectors(c, prompt, domains, prompt_vec, tv);
            if s > 0.0 {
                scored.push((s, c, hits.join(", ")));
            }
        }
    }
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(core::cmp::Ordering::Equal).then_with(|| a.1.name.cmp(&b.1.name)));
    let (mut picked, mut groups, mut on_demand): (Vec<Pick>, Vec<&str>, usize) = (Vec::new(), Vec::new(), 0);
    for (s, c, why) in scored {
        let g = c.exclusive_group.as_str();
        if !g.is_empty() && groups.contains(&g) {
            continue;
        }
        if c.mount != "always" {
            if on_demand >= max_on_demand {
                continue;
            }
            on_demand += 1;
        }
        if !g.is_empty() {
            groups.push(g);
        }
        picked.push(Pick { name: c.name.clone(), hash: c.hash.clone(), scale: 1.0, why, score: s });
    }
    picked
}

/// The crafts to mount for `prompt`; `domains` are ones the caller already
/// knows (the chat's project, say). A dry run: nothing is mounted.
pub fn route(crafts: &[Craft], prompt: &str, domains: &[&str], max_on_demand: usize) -> Vec<Pick> {
    route_internal(crafts, prompt, domains, max_on_demand, None, &[])
}

/// Reads a craft's `router.trigger_vec` JSON float array through `fs`.
pub fn trigger_vec(fs: &dyn Fs, craft: &Craft) -> Option<Vec<f64>> {
    let rel = craft.doc.at(&["router", "trigger_vec"]).and_then(|v| v.str())?;
    if !crate::bundle::safe(rel) {
        return None;
    }
    let path = if craft.dir.is_empty() || craft.dir == "." { rel.to_string() } else { format!("{}/{}", craft.dir, rel) };
    let bytes = fs.read(&path).ok()?;
    let text = core::str::from_utf8(&bytes).ok()?;
    let doc = parse_json(text).ok()?;
    let arr = doc.arr()?;
    if arr.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let value = item.num()?;
        if !value.is_finite() {
            return None;
        }
        out.push(value);
    }
    Some(out)
}

/// Like [`route`], also scoring positive cosine similarity against each craft's
/// `router.trigger_vec` when `prompt_vec` is supplied.
pub fn route_with_fs(
    fs: &dyn Fs,
    crafts: &[Craft],
    prompt: &str,
    domains: &[&str],
    max_on_demand: usize,
    prompt_vec: Option<&[f64]>,
) -> Vec<Pick> {
    let triggers: Vec<Option<Vec<f64>>> = if prompt_vec.is_some() {
        crafts.iter().map(|c| trigger_vec(fs, c)).collect()
    } else {
        Vec::new()
    };
    route_internal(crafts, prompt, domains, max_on_demand, prompt_vec, &triggers)
}

/// Like [`route`], using trigger vectors supplied by the caller keyed by craft
/// name or hash.
pub fn route_with_vectors(
    crafts: &[Craft],
    prompt: &str,
    domains: &[&str],
    max_on_demand: usize,
    prompt_vec: Option<&[f64]>,
    trigger_vectors: &[(&str, Vec<f64>)],
) -> Vec<Pick> {
    let triggers: Vec<Option<Vec<f64>>> = crafts
        .iter()
        .map(|c| trigger_vectors.iter().find(|(k, _)| *k == c.name.as_str() || *k == c.hash.as_str()).map(|(_, v)| v.clone()))
        .collect();
    route_internal(crafts, prompt, domains, max_on_demand, prompt_vec, &triggers)
}
