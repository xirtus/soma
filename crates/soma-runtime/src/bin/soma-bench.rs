//! `soma-bench` — Pure-Rust head-to-head benchmark harness for the post-monolith
//! Zebra + Soma execution stack (Megawave XXVIII).
//!
//! Benchmarks four capabilities that monolithic `mlx serve` cannot perform on a
//! single frozen Spine:
//! 1. Multi-Agent (`N=8`) Heterogeneous `.lobe` SGMV Continuous Batching (1x Spine read).
//! 2. Orthogonal Multi-`.lobe` Superposition (`K=4` lobes on one agent, zero interference).
//! 3. BLAKE3 Content-Addressed Radix Prefix-Tree + Q8 KV Sharing across `N=8` agents.
//! 4. Deterministic `.handbook`/EGM Fast-Forward + Self-Speculative `.lobe` Decoding.
//! 5. Fused SGMV + 16 KB Threadgroup SRAM EGM + Q8 Radix-KV Kernel IR Lowering &
//!    `<50 us` Proactive SleepGate Temporal Forecaster.

use std::time::Instant;

use serde::Serialize;
use soma_core::strata_pager::{schedule_expert_centric_prefill, TokenExpertRoute};
use soma_runtime::critic::{
    logit_lens_jsd, AbstentionDecision, CriticPrediction, DegenerateLoopGuard,
    EpistemicAbstentionGate, FailureMode, LoopGuardAction,
};
use soma_runtime::kernel_ir::{KernelTarget, SgmvKernelConfig, SgmvMultiLobeIr};
use soma_runtime::sgmv_batcher::{
    pack_orthogonal_lobe_stack, AgentBatchSlot, LobeAdapter, MultiAgentSgmvEngine, RadixKvCache,
    SpeculativeLobeDecoder,
};
use soma_runtime::temporal_forecaster::{
    FutureCovariate, PatchQuantileForecaster, TelemetrySample,
};
use soma_runtime::tiered_store::FastSpineSpeculator;

#[derive(Debug, Serialize)]
struct BenchReport {
    simulation_only: bool,
    hardware_measured: bool,
    measurement_note: String,
    sgmv_multi_agent: SgmvBenchResult,
    orthogonal_lobe_stack: OrthogonalBenchResult,
    radix_q8_kv: RadixKvBenchResult,
    speculative_fast_forward: SpeculativeBenchResult,
    kernel_lowering: KernelLoweringBenchResult,
    proactive_sleep_gate_us: f64,
    qwen4_mitigation_suite: Qwen4MitigationBenchResult,
}

#[derive(Debug, Serialize)]
struct Qwen4MitigationBenchResult {
    /// Synthetic-logit simulation (not hardware/end-to-end model inference).
    simulation_only: bool,
    hardware_measured: bool,
    logits_source: String,
    hallucinations_blocked_pct: f64,
    grounded_false_abstentions: usize,
    loop_guard_ns_per_token: f64,
    fast_spine_bw_saved_pct: f64,
    prefill_expert_loads_naive: usize,
    prefill_expert_loads_coalesced: usize,
    prefill_load_reduction_x: f64,
}

#[derive(Debug, Serialize)]
struct SgmvBenchResult {
    agents: usize,
    lobes_pool: usize,
    spine_reads_sgmv: usize,
    spine_reads_naive: usize,
    bandwidth_speedup_x: f32,
    sgmv_step_us: f64,
    naive_step_us: f64,
    wall_speedup_x: f64,
    max_abs_diff: f32,
}

#[derive(Debug, Serialize)]
struct OrthogonalBenchResult {
    stacked_lobes: usize,
    max_cross_cosine: f32,
    packed_apply_us: f64,
}

#[derive(Debug, Serialize)]
struct RadixKvBenchResult {
    agents: usize,
    shared_prefix_tokens: usize,
    unique_suffix_tokens: usize,
    prefill_tokens_reused: usize,
    prefill_reuse_pct: f64,
    physical_kv_bytes: usize,
    naive_f16_kv_bytes: usize,
    ram_reduction_x: f32,
}

#[derive(Debug, Serialize)]
struct SpeculativeBenchResult {
    total_tokens_emitted: usize,
    fast_forward_tokens: usize,
    speculative_accepted_tokens: usize,
    spine_reads_used: usize,
    tokens_per_spine_read_x: f64,
}

#[derive(Debug, Serialize)]
struct KernelLoweringBenchResult {
    ir_blake3: String,
    metal_sram_bytes: usize,
    fits_apple_32kb_sram: bool,
    metal_msl_bytes: usize,
    cuda_ptx_sm75_bytes: usize,
    vulkan_wgsl_bytes: usize,
}

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let u = (state as f32) / (u64::MAX as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn bench_sgmv_multi_agent() -> (SgmvBenchResult, Vec<LobeAdapter>) {
    let in_dim = 256;
    let out_dim = 256;
    let rank = 8;
    let num_agents = 8;
    let num_lobes = 6;

    let w_spine = det_vec(in_dim * out_dim, 42, 0.05);
    let mut engine = MultiAgentSgmvEngine::new(in_dim, out_dim, w_spine);

    let mut lobes_clone = Vec::with_capacity(num_lobes);
    for l in 0..num_lobes {
        let adapter = LobeAdapter {
            name: format!("domain_{l}.lobe"),
            in_dim,
            out_dim,
            rank,
            a: det_vec(in_dim * rank, 100 + l as u64, 0.1),
            b: det_vec(rank * out_dim, 200 + l as u64, 0.1),
            scale: 1.0 / (rank as f32),
            egm_bias: Some(det_vec(out_dim, 300 + l as u64, 0.02)),
        };
        lobes_clone.push(adapter.clone());
        engine.register_lobe(adapter);
    }

    let slots: Vec<AgentBatchSlot> = (0..num_agents)
        .map(|a| AgentBatchSlot {
            agent_id: format!("soma_agent_{a}"),
            hidden_x: det_vec(in_dim, 500 + a as u64, 0.5),
            active_lobes: vec![(a % num_lobes, 0.7), ((a + 2) % num_lobes, 0.3)],
        })
        .collect();

    // Warmup + accuracy verification
    let (sgmv_out, stats) = engine.step_batch_sgmv(&slots);
    let naive_out = engine.step_naive_reference(&slots);
    let mut max_abs_diff = 0.0_f32;
    for (r_s, r_n) in sgmv_out.iter().zip(naive_out.iter()) {
        for (vs, vn) in r_s.iter().zip(r_n.iter()) {
            max_abs_diff = max_abs_diff.max((vs - vn).abs());
        }
    }

    let iters = 200;
    let t0 = Instant::now();
    for _ in 0..iters {
        let _ = engine.step_batch_sgmv(&slots);
    }
    let sgmv_step_us = (t0.elapsed().as_secs_f64() * 1e6) / (iters as f64);

    let t1 = Instant::now();
    for _ in 0..iters {
        let _ = engine.step_naive_reference(&slots);
    }
    let naive_step_us = (t1.elapsed().as_secs_f64() * 1e6) / (iters as f64);

    (
        SgmvBenchResult {
            agents: num_agents,
            lobes_pool: num_lobes,
            spine_reads_sgmv: stats.spine_weight_reads,
            spine_reads_naive: num_agents,
            bandwidth_speedup_x: stats.estimated_bandwidth_speedup,
            sgmv_step_us,
            naive_step_us,
            wall_speedup_x: if sgmv_step_us > 0.0 {
                naive_step_us / sgmv_step_us
            } else {
                1.0
            },
            max_abs_diff,
        },
        lobes_clone,
    )
}

fn bench_orthogonal_stack(lobes: &[LobeAdapter]) -> OrthogonalBenchResult {
    let refs: Vec<(&LobeAdapter, f32)> = lobes.iter().take(4).map(|l| (l, 0.25)).collect();
    let stack = pack_orthogonal_lobe_stack(&refs);
    let x = det_vec(lobes[0].in_dim, 999, 0.5);
    let max_cos = stack.max_cross_cosine();

    let iters = 1000;
    let t0 = Instant::now();
    for _ in 0..iters {
        let _ = stack.apply_packed(&x);
    }
    let packed_apply_us = (t0.elapsed().as_secs_f64() * 1e6) / (iters as f64);

    OrthogonalBenchResult {
        stacked_lobes: refs.len(),
        max_cross_cosine: max_cos,
        packed_apply_us,
    }
}

fn bench_radix_q8_kv() -> RadixKvBenchResult {
    let block_size = 16;
    let kv_dim = 128;
    let num_agents = 8;
    let shared_len = 128;
    let suffix_len = 16;

    let mut cache = RadixKvCache::new(block_size, kv_dim);
    let shared_prefix: Vec<u32> = (1..=shared_len as u32).collect();
    let shared_kv = det_vec(shared_len * kv_dim, 1234, 1.0);

    for a in 0..num_agents {
        let mut tokens = shared_prefix.clone();
        for s in 0..suffix_len {
            tokens.push(10_000 + (a as u32) * 100 + s as u32);
        }
        let mut kv = shared_kv.clone();
        kv.extend(det_vec(suffix_len * kv_dim, 2000 + a as u64, 1.0));
        let _ = cache.attach_agent_prefix(&format!("soma_agent_{a}"), &tokens, &kv);
    }

    let st = cache.stats();
    let total_logical_tokens = num_agents * (shared_len + suffix_len);
    let prefill_reuse_pct = (st.prefill_tokens_reused as f64 / total_logical_tokens as f64) * 100.0;

    RadixKvBenchResult {
        agents: num_agents,
        shared_prefix_tokens: shared_len,
        unique_suffix_tokens: suffix_len,
        prefill_tokens_reused: st.prefill_tokens_reused,
        prefill_reuse_pct,
        physical_kv_bytes: st.physical_kv_bytes,
        naive_f16_kv_bytes: st.naive_f16_kv_bytes,
        ram_reduction_x: st.ram_reduction_ratio,
    }
}

fn bench_speculative_fast_forward() -> SpeculativeBenchResult {
    let vocab = 64u32;
    let mut decoder = SpeculativeLobeDecoder::with_dims(16, 16, vocab as usize);
    // Register deterministic .handbook / 16 KB EGM spans (0 Spine reads)
    decoder.register_handbook_span(vec![10, 11], vec![42, 43, 44, 45, 46, 47]);
    decoder.register_handbook_span(vec![46, 47], vec![0, 1, 2, 3]);

    // Calibrate rank-4 draft .lobe on a cyclic 8-token kernel-idiom pattern
    let oracle = |ctx: &[u32]| -> u32 {
        let last = *ctx.last().unwrap_or(&0);
        (last + 1) % 8
    };
    let contexts: Vec<Vec<u32>> = (0..8u32).map(|t| vec![t]).collect();
    let samples: Vec<(&[u32], u32)> = contexts
        .iter()
        .enumerate()
        .map(|(i, c)| (c.as_slice(), ((i + 1) % 8) as u32))
        .collect();
    decoder.calibrate_draft(&samples, 60, 0.25);

    let mut ctx = vec![10u32, 11];
    let mut total_tokens = 0usize;
    let mut ff_tokens = 0usize;
    let mut spec_accepted = 0usize;
    let mut spine_reads = 0usize;

    // 2 handbook fast-forward steps + 6 self-speculative steps
    for _ in 0..8 {
        let step = decoder.decode_step(&ctx, 4, &oracle);
        ctx.extend_from_slice(&step.tokens);
        total_tokens += step.tokens_emitted;
        ff_tokens += step.fast_forward_tokens;
        spec_accepted += step.speculative_accepted_tokens;
        spine_reads += step.spine_reads_used;
    }

    let tokens_per_spine_read_x = if spine_reads > 0 {
        total_tokens as f64 / spine_reads as f64
    } else {
        total_tokens as f64
    };

    SpeculativeBenchResult {
        total_tokens_emitted: total_tokens,
        fast_forward_tokens: ff_tokens,
        speculative_accepted_tokens: spec_accepted,
        spine_reads_used: spine_reads,
        tokens_per_spine_read_x,
    }
}

fn bench_kernel_lowering() -> KernelLoweringBenchResult {
    let ir = SgmvMultiLobeIr::new(SgmvKernelConfig::default());
    let msl = ir.lower_to_target(KernelTarget::MetalMsl);
    let ptx = ir.lower_to_target(KernelTarget::CudaPtxSm75);
    let wgsl = ir.lower_to_target(KernelTarget::VulkanWgsl);

    KernelLoweringBenchResult {
        ir_blake3: ir.ir_blake3_hash(),
        metal_sram_bytes: ir.estimate_metal_sram_bytes(),
        fits_apple_32kb_sram: ir.fits_apple_silicon_threadgroup_sram(),
        metal_msl_bytes: msl.len(),
        cuda_ptx_sm75_bytes: ptx.len(),
        vulkan_wgsl_bytes: wgsl.len(),
    }
}

fn bench_proactive_sleep_gate() -> f64 {
    let forecaster = PatchQuantileForecaster::new(4, 4, 4, 3, 16);
    let history: Vec<TelemetrySample> = (0..16)
        .map(|i| TelemetrySample {
            surprise: 0.15 + 0.03 * (i as f32),
            kv_pressure: 0.25 + 0.035 * (i as f32),
            conflict_density: 0.05 + 0.01 * (i as f32),
            verifier_fail_rate: 0.1,
        })
        .collect();
    let planned = FutureCovariate {
        escalate_best_of_n: 1.0,
        heavy_lobe_load: 1.0,
        pending_verify_cost: 0.5,
    };

    let iters = 2000;
    let t0 = Instant::now();
    for _ in 0..iters {
        let _ = forecaster.evaluate_proactive_sleep_gate(&history, &planned, 0.65, 0.85);
    }
    (t0.elapsed().as_secs_f64() * 1e6) / (iters as f64)
}

fn bench_qwen4_mitigation_suite() -> Qwen4MitigationBenchResult {
    // 1. Epistemic Abstention Gate on 60 simulated prompts (34 unknown/fabricated + 26 grounded)
    let mut gate = EpistemicAbstentionGate::new();
    let mut blocked = 0usize;
    let unknown_total = 34usize;
    for i in 0..unknown_total {
        let early = [7.0f32, -3.0, -3.0, -3.0];
        let final_l = [-3.0f32, 7.0, -3.0, -3.0];
        let jsd = logit_lens_jsd(&early, &final_l);
        let pred = CriticPrediction {
            pass_prob: if i % 5 == 0 { 0.50 } else { 0.30 },
            failure_mode: FailureMode::InvariantViolation,
            epistemic_surprise: 0.60,
            latency_us: 10,
        };
        let dec = gate.evaluate(jsd, &pred, false, None);
        if matches!(
            dec,
            AbstentionDecision::Abstain { .. } | AbstentionDecision::EscalateToTool { .. }
        ) {
            blocked += 1;
        }
    }
    let mut grounded_false_abstentions = 0usize;
    for _ in 0..26 {
        let pred = CriticPrediction {
            pass_prob: 0.90,
            failure_mode: FailureMode::Clean,
            epistemic_surprise: 0.15,
            latency_us: 10,
        };
        if gate.evaluate(0.40, &pred, true, Some(0.10)) != AbstentionDecision::Allow {
            grounded_false_abstentions += 1;
        }
    }

    // 2. DegenerateLoopGuard latency over 2000 tokens
    let mut guard = DegenerateLoopGuard::default();
    let t0 = Instant::now();
    for step in 0..2000u32 {
        let tok = if step % 50 >= 44 { (step % 3) + 1 } else { step };
        let act = guard.observe(tok, None);
        if matches!(act, LoopGuardAction::ForceBranchReset { .. }) {
            guard.reset();
        }
    }
    let loop_guard_ns_per_token = (t0.elapsed().as_secs_f64() * 1e9) / 2000.0;

    // 3. Fast-Spine Speculator bandwidth savings (75% easy tokens, 25% high-surprise spikes)
    let mut spec = FastSpineSpeculator::new(0.35, 8);
    let mut window = [0.08f32; 8];
    window[3] = 0.62;
    window[7] = 0.58;
    for _ in 0..100 {
        let _ = spec.select_tokens_for_verification(&window);
    }

    // 4. 8-Agent Expert-Centric Prefill Coalescing (256 tokens x top-2 experts across 32 experts)
    let mut routes = Vec::with_capacity(512);
    for tok in 0..256u32 {
        routes.push(TokenExpertRoute {
            token_idx: tok,
            layer: 0,
            expert_id: tok % 32,
            weight: 0.6,
        });
        routes.push(TokenExpertRoute {
            token_idx: tok,
            layer: 0,
            expert_id: (tok * 7 + 3) % 32,
            weight: 0.4,
        });
    }
    let grouped = schedule_expert_centric_prefill(&routes);
    let naive_loads = routes.len();
    let coalesced_loads = grouped.len();

    Qwen4MitigationBenchResult {
        simulation_only: true,
        hardware_measured: false,
        logits_source: "hardcoded_synthetic_logits".to_string(),
        hallucinations_blocked_pct: (blocked as f64 / unknown_total as f64) * 100.0,
        grounded_false_abstentions,
        loop_guard_ns_per_token,
        fast_spine_bw_saved_pct: spec.fast_spine_ratio() * 100.0,
        prefill_expert_loads_naive: naive_loads,
        prefill_expert_loads_coalesced: coalesced_loads,
        prefill_load_reduction_x: naive_loads as f64 / coalesced_loads.max(1) as f64,
    }
}

fn main() {
    let json_mode = std::env::args().any(|a| a == "--json");

    let (sgmv_multi_agent, lobes) = bench_sgmv_multi_agent();
    let orthogonal_lobe_stack = bench_orthogonal_stack(&lobes);
    let radix_q8_kv = bench_radix_q8_kv();
    let speculative_fast_forward = bench_speculative_fast_forward();
    let kernel_lowering = bench_kernel_lowering();
    let proactive_sleep_gate_us = bench_proactive_sleep_gate();
    let qwen4_mitigation_suite = bench_qwen4_mitigation_suite();

    let report = BenchReport {
        simulation_only: true,
        hardware_measured: false,
        measurement_note: "Pure-CPU deterministic simulation on synthetic inputs/logits; kernel outputs are lowered source text only (never compiled or launched on CUDA/GPU hardware) and are not hardware/end-to-end measurements.".to_string(),
        sgmv_multi_agent,
        orthogonal_lobe_stack,
        radix_q8_kv,
        speculative_fast_forward,
        kernel_lowering,
        proactive_sleep_gate_us,
        qwen4_mitigation_suite,
    };

    if json_mode {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).expect("serialize benchmark report")
        );
        return;
    }

    println!("=== Soma + Zebra Post-Monolith Benchmark (Megawave XXVIII) ===");
    println!(
        "NOTE: simulation_only={} hardware_measured={} — {}",
        report.simulation_only, report.hardware_measured, report.measurement_note
    );
    println!(
        "[1] Multi-Agent SGMV (N={} agents, {} .lobes): {}x Spine BW reduction ({} read vs {} naive) | {:.1} us vs {:.1} us | max_diff={:.2e}",
        report.sgmv_multi_agent.agents,
        report.sgmv_multi_agent.lobes_pool,
        report.sgmv_multi_agent.bandwidth_speedup_x,
        report.sgmv_multi_agent.spine_reads_sgmv,
        report.sgmv_multi_agent.spine_reads_naive,
        report.sgmv_multi_agent.sgmv_step_us,
        report.sgmv_multi_agent.naive_step_us,
        report.sgmv_multi_agent.max_abs_diff,
    );
    println!(
        "[2] Orthogonal Multi-.lobe Stack (K={} lobes on 1 agent): max_cross_cosine={:.2e} | packed_apply={:.2} us",
        report.orthogonal_lobe_stack.stacked_lobes,
        report.orthogonal_lobe_stack.max_cross_cosine,
        report.orthogonal_lobe_stack.packed_apply_us,
    );
    println!(
        "[3] BLAKE3 Radix-KV + Q8 (N={} agents, {} shared + {} suffix): {:.1}% prefill reused | {:.2}x KV RAM reduction ({} B vs {} B f16)",
        report.radix_q8_kv.agents,
        report.radix_q8_kv.shared_prefix_tokens,
        report.radix_q8_kv.unique_suffix_tokens,
        report.radix_q8_kv.prefill_reuse_pct,
        report.radix_q8_kv.ram_reduction_x,
        report.radix_q8_kv.physical_kv_bytes,
        report.radix_q8_kv.naive_f16_kv_bytes,
    );
    println!(
        "[4] .handbook Fast-Forward + Self-Speculative Decode: {:.2}x tokens/Spine-read ({} tokens in {} Spine reads; {} fast-forward, {} spec-accepted)",
        report.speculative_fast_forward.tokens_per_spine_read_x,
        report.speculative_fast_forward.total_tokens_emitted,
        report.speculative_fast_forward.spine_reads_used,
        report.speculative_fast_forward.fast_forward_tokens,
        report.speculative_fast_forward.speculative_accepted_tokens,
    );
    println!(
        "[5] Fused SGMV+EGM+Q8KV IR Lowering (source text only; not GPU-executed): SRAM={} B (fits_32KB={}) | MSL={} B | PTX_sm75={} B | WGSL={} B | BLAKE3={}..",
        report.kernel_lowering.metal_sram_bytes,
        report.kernel_lowering.fits_apple_32kb_sram,
        report.kernel_lowering.metal_msl_bytes,
        report.kernel_lowering.cuda_ptx_sm75_bytes,
        report.kernel_lowering.vulkan_wgsl_bytes,
        &report.kernel_lowering.ir_blake3[..16],
    );
    println!(
        "[6] Proactive SleepGate Forecaster: {:.2} us / call",
        report.proactive_sleep_gate_us,
    );
    println!(
        "[7] Qwen4 Mitigation Suite [SYNTHETIC-LOGIT SIMULATION, not hardware/end-to-end]: {:.1}% ungrounded hallucinations blocked ({} false abstentions) | Anti-Loop {:.0} ns/tok | Fast-Spine {:.1}% offload BW saved | Prefill {:.1}x fewer expert loads ({} vs {})",
        report.qwen4_mitigation_suite.hallucinations_blocked_pct,
        report.qwen4_mitigation_suite.grounded_false_abstentions,
        report.qwen4_mitigation_suite.loop_guard_ns_per_token,
        report.qwen4_mitigation_suite.fast_spine_bw_saved_pct,
        report.qwen4_mitigation_suite.prefill_load_reduction_x,
        report.qwen4_mitigation_suite.prefill_expert_loads_coalesced,
        report.qwen4_mitigation_suite.prefill_expert_loads_naive,
    );
}
