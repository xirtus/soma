// SPDX-License-Identifier: Apache-2.0
//! Which crafts to mount for a prompt: the same hard routing by keywords and
//! domains as the Python harness's `CraftRouter`, so both pick the same crafts
//! (tests/data/route_cases.json holds the shared cases).
//!
//! `always` crafts are always picked. An `on_demand` craft is picked when the
//! prompt hits one of its keywords (+1 each) or domains (+2 each). Higher
//! scores first, ties by name; within an exclusive group only the first is
//! kept; at most `max_on_demand` on-demand crafts.

use crate::bundle::Craft;
use alloc::format;
use alloc::string::String;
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

/// A craft's score for a prompt and what it hit.
pub fn score(craft: &Craft, prompt: &str, domains: &[&str]) -> (f64, Vec<String>) {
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
    (s, hits)
}

/// The crafts to mount for `prompt`; `domains` are ones the caller already
/// knows (the chat's project, say). A dry run: nothing is mounted.
pub fn route(crafts: &[Craft], prompt: &str, domains: &[&str], max_on_demand: usize) -> Vec<Pick> {
    let mut scored: Vec<(f64, &Craft, String)> = Vec::new();
    for c in crafts {
        if c.mount == "always" {
            scored.push((f64::INFINITY, c, "always".into()));
        } else {
            let (s, hits) = score(c, prompt, domains);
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
