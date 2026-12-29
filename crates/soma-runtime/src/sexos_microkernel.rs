// SPDX-License-Identifier: Apache-2.0
//! SexOS Weights-Based Microkernel Service Runtime (`SexOSMicrokernelRuntime`).
//!
//! Wires together Soma's 3 zero-copy weight subsystems into one evolutionary microkernel bus:
//! 1. **Deterministic Analytical ReGLU FFN Gate** ([`MmapAnalyticalOrgan`]):
//!    Validates `FrameHeader`, 8-bit capability ACLs, and unified-diff anchors in **`< 1 us`**
//!    via Sparse CSR execution over `.egm.safetensors` weights — rejecting bad requests before
//!    any neural spine or `.craft` compute is spent.
//! 2. **1.58-Bit Ternary Spectral `.craft` Bank** ([`SpectralCraftBank`]):
//!    Routes accepted `route_port`s directly to 5–10 byte skill codes with **0.00% catastrophic
//!    forgetting** and live **12-scalar Spectral TTT** adaptation for unseen SexOS services.
//! 3. **Zero-Copy `mmap` Spine** (optional [`MmapModelDir`]):
//!    Maps Fnords mixed-bit MLX / P9B `Had128 + AWQ` safetensors shards directly with zero GGUF
//!    conversion and zero full-matrix dequantization allocations.

use crate::spectral_craft::SpectralCraftBank;
use crate::zero_copy_weights::{MmapAnalyticalOrgan, MmapModelDir};
use anyhow::{bail, Result};
use std::collections::HashMap;
use std::time::Instant;

/// Structured outcome of routing a request through the SexOS Weights Microkernel.
#[derive(Debug, Clone)]
pub struct MicrokernelDecision {
    pub accepted: bool,
    pub route_port: usize,
    pub fault_bits: [bool; 8],
    pub gate_latency_ns: u64,
    pub skill_delta: Option<Vec<f32>>,
}

/// Structured outcome of routing a unified-diff patch through the SexOS analytical gate.
#[derive(Debug, Clone)]
pub struct PatchGateReport {
    pub decision: MicrokernelDecision,
    /// Compact P11 Turn-2 repair diagnostic when `ERR_DIFF_ANCHOR_MISMATCH` fires.
    pub repair_diagnostic: Option<String>,
}

fn blake3_line_anchor(line: &str) -> i32 {
    let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
    let digest = soma_core::blake3::hash(trimmed.as_bytes());
    u16::from_le_bytes([digest[0], digest[1]]) as i32
}

/// Pure-Rust unified-diff anchor encoder for `MmapAnalyticalOrgan` (zero Python at runtime).
///
/// Parses the first `@@ -old_start,... @@` hunk, hashes up to 4 context/removed lines against
/// `source_text`, and returns `(request_vec_22, optional_first_mismatch_diagnostic)`.
pub fn encode_unified_diff_request_rs(
    source_text: &str,
    unified_diff: &str,
    service_id: u32,
    caller_caps: u8,
) -> (Vec<f32>, Option<String>) {
    let src_lines: Vec<&str> = source_text.lines().collect();
    let diff_lines: Vec<&str> = unified_diff.lines().collect();

    // Parse ALL hunks; the analytical organ can only encode 4 anchor lines, so
    // anything larger is validated here and rejected fail-closed below.
    let mut hunks: Vec<(usize, usize, usize)> = Vec::new();
    let mut malformed_hunk = false;
    for (idx, ln) in diff_lines.iter().enumerate() {
        if let Some(rest) = ln.strip_prefix("@@ -") {
            if let Some(end) = rest.find(" @@") {
                let header = &rest[..end];
                let old_part = header.split_whitespace().next().unwrap_or("1");
                let mut old_iter = old_part.split(',');
                let old_start_1based: usize = old_iter
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(1);
                let old_count: usize = old_iter
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(1);
                hunks.push((
                    idx,
                    old_start_1based.saturating_sub(1),
                    old_count,
                ));
            } else {
                malformed_hunk = true;
            }
        }
    }
    let hunk_count = hunks.len();

    let mut patch_anchors = [0i32; 4];
    let mut file_anchors = [0i32; 4];
    let mut diag: Option<String> = None;
    let mut total_anchor_lines = 0usize;
    let mut fail_closed = false;

    if !hunks.is_empty() {
        for &(hdr_idx, old_start, old_count) in &hunks {
            let mut cur_src = old_start;
            let mut seen_old = 0usize;
            for ln in &diff_lines[hdr_idx + 1..] {
                if ln.starts_with("@@ ") {
                    break;
                }
                if ln.starts_with("--- ") || ln.starts_with("+++ ") {
                    break;
                }
                if ln.starts_with('+') && !ln.starts_with("+++") {
                    continue;
                }
                if ln.starts_with("\\ No newline") {
                    continue;
                }
                if ln.starts_with(' ') || (ln.starts_with('-') && !ln.starts_with("---")) {
                    let patch_line = &ln[1..];
                    let pa = blake3_line_anchor(patch_line);
                    let fa = src_lines.get(cur_src).map(|line| {
                        let value = blake3_line_anchor(line);
                        (value, line.trim().to_string())
                    });
                    match fa {
                        Some((fa, src_trimmed)) => {
                            if pa != fa && diag.is_none() {
                                diag = Some(format!(
                                    "apply_failed at line {}: expected `{}`, patch had `{}`",
                                    cur_src + 1,
                                    src_trimmed,
                                    patch_line.trim()
                                ));
                            }
                            if total_anchor_lines < 4 {
                                patch_anchors[total_anchor_lines] = pa;
                                file_anchors[total_anchor_lines] = fa;
                            } else {
                                // Exceeds the 4-anchor analytical request capacity.
                                fail_closed = true;
                                if pa != fa {
                                    // Keep a mismatch marker even if all 4 recorded slots match.
                                    patch_anchors[0] = (patch_anchors[0] + 1) % 65536;
                                }
                            }
                        }
                        None => {
                            if diag.is_none() {
                                diag = Some(format!(
                                    "apply_failed at line {}: out of bounds (file has {} lines)",
                                    cur_src + 1,
                                    src_lines.len()
                                ));
                            }
                            if total_anchor_lines < 4 {
                                patch_anchors[total_anchor_lines] = pa;
                                file_anchors[total_anchor_lines] = (pa + 1) % 65536;
                            } else {
                                fail_closed = true;
                                patch_anchors[0] = (patch_anchors[0] + 1) % 65536;
                            }
                        }
                    }
                    total_anchor_lines += 1;
                    seen_old += 1;
                    cur_src += 1;
                }
            }
            if seen_old != old_count {
                fail_closed = true;
                if diag.is_none() {
                    diag = Some(format!(
                        "apply_failed: hunk at line {} is truncated/malformed (expected {} old lines, saw {})",
                        old_start + 1,
                        old_count,
                        seen_old
                    ));
                }
            }
        }
        if hunks.len() > 1 {
            fail_closed = true;
            if diag.is_none() {
                diag = Some(format!(
                    "apply_failed: multi-hunk patch ({} hunks) exceeds single-hunk analytical anchor capacity",
                    hunks.len()
                ));
            }
        }
        if malformed_hunk {
            fail_closed = true;
            if diag.is_none() {
                diag = Some("apply_failed: malformed unified diff hunk header".to_string());
            }
        }
        if fail_closed {
            // Guarantee rejection by the analytical gate if no recorded anchor
            // slot already encodes a mismatch.
            if patch_anchors == file_anchors {
                patch_anchors[0] = (patch_anchors[0] + 1) % 65536;
            }
            if diag.is_none() {
                diag = Some("apply_failed: patch exceeds analytical anchor capacity".to_string());
            }
        }
    } else {
        diag = Some("apply_failed: no valid unified diff `@@ -L,N +L,N @@` hunk found".to_string());
    }

    let mut x = vec![0.0f32; 22];
    x[0] = service_id as f32;
    x[1] = (16 + unified_diff.len()) as f32;
    x[2] = 0x41 as f32;
    x[3] = 0x4D as f32;
    x[4] = 0x4F as f32;
    x[5] = 0x53 as f32;
    x[6] = unified_diff.len() as f32;
    x[7] = 0.0;
    for b in 0..8 {
        x[8 + b] = ((caller_caps >> b) & 1) as f32;
    }
    x[16] = hunk_count as f32;
    for i in 0..4 {
        x[17 + i] = (patch_anchors[i] - file_anchors[i]) as f32;
    }
    x[21] = 1.0;
    (x, diag)
}

/// Live efficiency telemetry for the SexOS Weights Microkernel.
#[derive(Debug, Default, Clone)]
pub struct MicrokernelTelemetry {
    pub total_requests: u64,
    pub accepted_requests: u64,
    pub blocked_by_analytical_gate: u64,
    pub dispatched_to_spectral_craft: u64,
    pub ttt_adaptations: u64,
    pub total_gate_ns: u64,
}

impl MicrokernelTelemetry {
    pub fn avg_gate_ns(&self) -> f64 {
        if self.total_requests == 0 {
            0.0
        } else {
            self.total_gate_ns as f64 / self.total_requests as f64
        }
    }

    pub fn gate_block_rate(&self) -> f64 {
        if self.total_requests == 0 {
            0.0
        } else {
            self.blocked_by_analytical_gate as f64 / self.total_requests as f64
        }
    }
}

/// Unified SexOS Weights-Based Microkernel Service Runtime.
pub struct SexOSMicrokernelRuntime {
    pub gate: MmapAnalyticalOrgan,
    pub crafts: SpectralCraftBank,
    pub spine: Option<MmapModelDir>,
    port_to_skill: HashMap<usize, usize>,
    pub telemetry: MicrokernelTelemetry,
}

impl SexOSMicrokernelRuntime {
    pub fn new(
        gate: MmapAnalyticalOrgan,
        crafts: SpectralCraftBank,
        spine: Option<MmapModelDir>,
    ) -> Self {
        Self {
            gate,
            crafts,
            spine,
            port_to_skill: HashMap::new(),
            telemetry: MicrokernelTelemetry::default(),
        }
    }

    /// Bind a SexOS `route_port` emitted by the analytical FFN gate to a 1.58-bit spectral skill.
    pub fn bind_port(&mut self, route_port: usize, skill_id: usize) -> Result<()> {
        if skill_id >= self.crafts.skills.len() {
            bail!(
                "skill_id {skill_id} out of range (bank has {} skills)",
                self.crafts.skills.len()
            );
        }
        self.port_to_skill.insert(route_port, skill_id);
        Ok(())
    }

    /// Route a request through the `< 1 us` analytical FFN gate; only if `ACCEPT == 1.0`
    /// does it invoke the bound 1.58-bit spectral `.craft` skill.
    pub fn handle_request(
        &mut self,
        request_vec: &[f32],
        hidden_state: &[f32],
    ) -> Result<MicrokernelDecision> {
        let t0 = Instant::now();
        let verdict = self.gate.forward(request_vec)?;
        let gate_ns = t0.elapsed().as_nanos() as u64;
        if verdict.len() < 10 {
            bail!(
                "analytical gate returned short verdict ({} elements, need at least 10)",
                verdict.len()
            );
        }

        self.telemetry.total_requests += 1;
        self.telemetry.total_gate_ns += gate_ns;

        let accepted = verdict[0] == 1.0;
        let route_port = verdict[9] as usize;
        let mut fault_bits = [false; 8];
        for i in 0..8 {
            fault_bits[i] = verdict[1 + i] == 1.0;
        }

        if !accepted {
            self.telemetry.blocked_by_analytical_gate += 1;
            return Ok(MicrokernelDecision {
                accepted: false,
                route_port: 0,
                fault_bits,
                gate_latency_ns: gate_ns,
                skill_delta: None,
            });
        }

        self.telemetry.accepted_requests += 1;
        let skill_delta = if let Some(&skill_id) = self.port_to_skill.get(&route_port) {
            self.telemetry.dispatched_to_spectral_craft += 1;
            Some(self.crafts.forward_skill(skill_id, hidden_state)?)
        } else {
            None
        };

        Ok(MicrokernelDecision {
            accepted: true,
            route_port,
            fault_bits,
            gate_latency_ns: gate_ns,
            skill_delta,
        })
    }

    /// Evolve a new SexOS service skill online via 12-scalar Spectral TTT (0.00% forgetting
    /// on all existing services) and bind it immediately to `route_port`.
    pub fn evolve_service_skill_ttt(
        &mut self,
        route_port: usize,
        skill_name: impl Into<String>,
        xs: &[Vec<f32>],
        ys: &[Vec<f32>],
        steps: usize,
        lr: f32,
    ) -> Result<(usize, f32, f32)> {
        let (skill_id, init_mse, final_mse) =
            self.crafts.spectral_ttt_adapt(skill_name, xs, ys, steps, lr)?;
        self.bind_port(route_port, skill_id)?;
        self.telemetry.ttt_adaptations += 1;
        Ok((skill_id, init_mse, final_mse))
    }

    /// Atomically hot-swap the compiled analytical FFN gate (e.g., after Dream-Time
    /// Kolmogorov Crystallization or applying a 1 KB `KolmoWeightPR`), preserving all
    /// existing spectral skills with 0.00% forgetting.
    pub fn hot_swap_gate(&mut self, new_gate: MmapAnalyticalOrgan) {
        self.gate = new_gate;
    }

    /// Gate a real unified-diff patch in pure Rust through the `< 1 us` compiled ReGLU FFN
    /// organ, emitting a compact P11 Turn-2 repair diagnostic when `ERR_DIFF_ANCHOR_MISMATCH` fires.
    pub fn gate_unified_diff(
        &mut self,
        source_text: &str,
        unified_diff: &str,
        caller_caps: u8,
        hidden_state: &[f32],
    ) -> Result<PatchGateReport> {
        let (req, diag) = encode_unified_diff_request_rs(source_text, unified_diff, 2, caller_caps);
        let decision = self.handle_request(&req, hidden_state)?;
        let repair_diagnostic = if !decision.accepted && decision.fault_bits[7] {
            diag
        } else {
            None
        };
        Ok(PatchGateReport {
            decision,
            repair_diagnostic,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn make_atoms(dim: usize, m: usize) -> Vec<Vec<f32>> {
        let mut s: u64 = 0x5345_584F_5300_0001;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32) / 16_777_216.0 - 0.5
        };
        (0..m)
            .map(|_| (0..(dim * dim)).map(|_| next() * 0.25).collect())
            .collect()
    }

    #[test]
    fn test_sexos_microkernel_runtime_full_lifecycle_and_evolution() {
        let py = PathBuf::from("/Users/xmacbookm5/Projects/soma/soma-repo/.venv-fnords/bin/python");
        let egm_dir = PathBuf::from("/Users/xmacbookm5/Projects/soma/reap-src/egm");
        if !py.exists() || !egm_dir.join("egm/analytical_organ.py").exists() {
            return;
        }
        let td = tempfile::tempdir().unwrap();
        let organ_path = td.path().join("sexos_gate.egm.safetensors");
        let status = std::process::Command::new(&py)
            .current_dir(&egm_dir)
            .arg("-c")
            .arg(format!(
                "from egm.analytical_organ import AnalyticalReGLUOrgan; AnalyticalReGLUOrgan.compile().save(r'{}')",
                organ_path.display()
            ))
            .status()
            .unwrap();
        assert!(status.success());

        let gate = MmapAnalyticalOrgan::open(&organ_path).unwrap();
        let mut bank = SpectralCraftBank::from_fp32_atoms(32, 32, &make_atoms(32, 12)).unwrap();
        let s_patch = bank.add_skill("fs.patch_apply", &[0.5; 12]).unwrap();

        let mut rt = SexOSMicrokernelRuntime::new(gate, bank, None);
        rt.bind_port(30, s_patch).unwrap();

        let hidden: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.13).sin()).collect();
        let mut req_patch = vec![0.0f32; 22];
        req_patch[0] = 2.0; // fs.patch_apply -> port 30
        req_patch[1] = 64.0;
        req_patch[2] = 0x41 as f32;
        req_patch[3] = 0x4D as f32;
        req_patch[4] = 0x4F as f32;
        req_patch[5] = 0x53 as f32;
        req_patch[6] = 256.0;
        req_patch[8] = 1.0;
        req_patch[9] = 1.0;
        req_patch[10] = 1.0;
        req_patch[16] = 1.0;
        req_patch[21] = 1.0;

        // 1. Accepted patch request dispatches to port 30's 10-byte spectral craft
        let d_ok = rt.handle_request(&req_patch, &hidden).unwrap();
        assert!(d_ok.accepted);
        assert_eq!(d_ok.route_port, 30);
        let patch_before = d_ok.skill_delta.unwrap();

        // 2. Malformed diff anchor blocked by <1us analytical gate (0 craft compute)
        let mut req_bad = req_patch.clone();
        req_bad[17] = 9.0;
        let d_bad = rt.handle_request(&req_bad, &hidden).unwrap();
        assert!(!d_bad.accepted);
        assert!(d_bad.fault_bits[7]); // ERR_DIFF_ANCHOR_MISMATCH
        assert!(d_bad.skill_delta.is_none());

        // 3. Evolve a brand-new skill for soma.sleep_job (port 50) online via 12-scalar TTT
        let target_c = vec![0.8, -0.4, 0.2, 0.7, -0.5, 0.3, -0.1, 0.6, -0.3, 0.4, -0.2, 0.5];
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for i in 0..16 {
            let x: Vec<f32> = (0..32).map(|j| (((i * 19 + j * 5) as f32) * 0.11).cos()).collect();
            let y = rt.crafts.forward_with_coeffs(&target_c, &x).unwrap();
            xs.push(x);
            ys.push(y);
        }
        let (_new_id, init_mse, final_mse) = rt
            .evolve_service_skill_ttt(50, "soma.sleep_job", &xs, &ys, 80, 0.08)
            .unwrap();
        assert!(final_mse < init_mse * 0.02);

        // 4. Route a soma.sleep_job request to port 50 AND verify port 30 has 0.00% forgetting
        let mut req_sleep = req_patch.clone();
        req_sleep[0] = 4.0; // soma.sleep_job -> port 50
        req_sleep[12] = 1.0; // cap bit 4 required
        let d_sleep = rt.handle_request(&req_sleep, &hidden).unwrap();
        assert!(d_sleep.accepted);
        assert_eq!(d_sleep.route_port, 50);
        assert!(d_sleep.skill_delta.is_some());

        let d_patch_after = rt.handle_request(&req_patch, &hidden).unwrap();
        assert_eq!(patch_before, d_patch_after.skill_delta.unwrap());
        assert_eq!(rt.telemetry.total_requests, 4);
        assert_eq!(rt.telemetry.blocked_by_analytical_gate, 1);
        assert_eq!(rt.telemetry.ttt_adaptations, 1);

        // 5. Pure-Rust unified-diff anchor gate + P11 Turn-2 repair diagnostic
        let rust_src = "pub fn align_up(a: usize, align: usize) -> usize {\n    debug_assert!(align.is_power_of_two());\n    (a + align - 1) & !(align - 1)\n}\n";
        let good_diff = "--- a/lib.rs\n+++ b/lib.rs\n@@ -1,4 +1,4 @@\n pub fn align_up(a: usize, align: usize) -> usize {\n-    debug_assert!(align.is_power_of_two());\n+    assert!(align.is_power_of_two());\n     (a + align - 1) & !(align - 1)\n }\n";
        let bad_diff = good_diff.replace(
            "-    debug_assert!(align.is_power_of_two());",
            "-    debug_assert!(align > 0);",
        );

        let r_ok = rt.gate_unified_diff(rust_src, good_diff, 0b0000_0111, &hidden).unwrap();
        assert!(r_ok.decision.accepted);
        assert_eq!(r_ok.decision.route_port, 30);
        assert!(r_ok.repair_diagnostic.is_none());

        let r_bad = rt.gate_unified_diff(rust_src, &bad_diff, 0b0000_0111, &hidden).unwrap();
        assert!(!r_bad.decision.accepted);
        assert!(r_bad.decision.fault_bits[7]);
        let diag_msg = r_bad.repair_diagnostic.expect("expected P11 diagnostic");
        assert!(diag_msg.contains("line 2") && diag_msg.contains("is_power_of_two"));
    }
}
