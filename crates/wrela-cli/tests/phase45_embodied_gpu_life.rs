//! Phase 45 Option B M18 — Hard Cutover Single-Source Checked-`.Wrela` Full-Trunk GPU+Wasm
//! Verification (`0-LSB` Apple M4 Metal / Vulkan == Wasmtime, 2D Dispatch Past WebGPU 65535,
//! Exact Integer muP Width-Transfer, Pure Binary `WMIND04`, E4 Fail-Closed, Live Tier-C!).
//!
//! ZERO `real_mind::*` imports. ZERO hand-written Rust neural math. ZERO floats.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use wrela_gpu::mind_gpu::{
    dispatch_2d_wg64, eval_compiled_mup_bytes, mup_hidden_fwd_scale_q12, mup_hidden_radius,
    mup_readout_fwd_scale_q12,
    run_compiled_mup_sleep_step, ParADGpuTrainer, ParADWasmRunner, WrelaComputeBackend,
    WrelaTrunkMomenta, WrelaTrunkSyncDiffs,
};
use wrela_gpu::{validate_wgsl_zero_float, GpuContext};
use wrela_host::wmind04_io::{
    decode_wmind04_slabs, init_wmind04_tabula_rasa, Cascade4Slab, Wmind04Config, BYTE_VOCAB,
    load_wmind04_slabs, Wmind04Checkpoint, WMIND04_DEVELOPMENT_MAGIC, WMIND04_MAGIC,
};
use wrela_host::{HostConfig, ReturnVal, WrelaHost, WrelaInstance};
use wrela_tune::oracle::{Operation, OracleClient};

const PARAD_CARTRIDGE_WRELA: &str = r#"
import "std/mind_trainer.Wrela" as MindTrainer;
import "std/byte_latent_mind.Wrela" as ByteLatentMind;

world ParADByteCeWorld {
  clock fast = @1x;
  index Agent = fin(8);

  field h[Agent] : i32 = 0 @mind;
  field u[Agent] : i32 = 16 @mind;

  dynamics policy @fast blanket(a) (locality: 0, rewind: none) {
    for a: Agent {
      shear h[a] += clamp(u[a], 0, 32767);
    }
  }

  probe loss_probe { reduce(+, 0, for a: Agent => h[a]); }
}
"#;

fn repo_anchor() -> PathBuf {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../cartridges/showcase/EmbodiedFrontier.Wrela");
    assert!(p.exists(), "missing anchor {}", p.display());
    p
}

fn compile_parad_wgsl_and_wasm() -> (String, Vec<u8>) {
    let client = OracleClient::discover(None).expect("discover wrela-oracle");
    let mut worker = client.spawn_worker().expect("spawn oracle worker");
    let anchor = repo_anchor();
    let linked = worker
        .link_file(&anchor, PARAD_CARTRIDGE_WRELA.as_bytes())
        .expect("link mind_trainer + byte_latent_mind");
    assert!(linked.accepted, "link rejected: {}", linked.metadata);

    let wgsl_rep = worker
        .request(Operation::Inspect, &linked.artifact, "parad:wgsl:Agent:loss_probe:4")
        .expect("parad:wgsl");
    assert!(wgsl_rep.accepted, "parad:wgsl rejected: {}", wgsl_rep.metadata);
    assert_eq!(wgsl_rep.metadata["adMode"], "agentInternal");
    assert_eq!(wgsl_rep.metadata["zeroFloat"], true);
    let wgsl = String::from_utf8(wgsl_rep.artifact).expect("wgsl utf8");

    let wasm_rep = worker
        .request(Operation::Inspect, &linked.artifact, "parad:wasm:Agent:loss_probe:4")
        .expect("parad:wasm");
    assert!(wasm_rep.accepted, "parad:wasm rejected: {}", wasm_rep.metadata);
    (wgsl, wasm_rep.artifact)
}

// Run with WRELA_ORACLE pointing to the newly built checked oracle:
// cargo test -p wrela-cli --test phase45_embodied_gpu_life dense_work_probe_counts_executed_taps
// CPU-only. Counts logical forward dot-product taps, not all instructions,
// hardware work/time, simulated energy, or eligibility for resident training.
#[test]
fn dense_work_probe_counts_executed_taps() {
    let mut oracle = OracleClient::discover(None).unwrap().spawn_worker().unwrap();
    let linked = oracle.link_file(&repo_anchor(), PARAD_CARTRIDGE_WRELA.as_bytes()).unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    let mut inspect = |mode| {
        let opts = format!("parad:{mode}:Agent:loss_probe:4");
        let result = oracle.request(Operation::Inspect, &linked.artifact, &opts).unwrap();
        assert!(result.accepted, "{}", result.metadata);
        result
    };
    let plain = inspect("wasm");
    let meter = inspect("wasm-dense-work");
    assert_eq!(meter.metadata["scope"], "diagnostic-logical-dense-forward-visits");
    assert_eq!(meter.metadata["adMode"], "agentInternal");

    const FWD: &str = "parad_dense_q12_fwd";
    const WORK: &str = "parad_probe_dense_q12_work";
    const CAPPED: &str = "parad_probe_dense_q12_work_cap";
    assert_eq!(meter.metadata["entries"].as_array().unwrap().iter()
        .filter_map(|entry| entry.as_str()).collect::<Vec<_>>(), [WORK, CAPPED]);
    const SENTINEL: u32 = 0x5a5a;
    let host = WrelaHost::new(HostConfig {
        max_instances: 2,
        max_memory_bytes: 64 * 65_536,
        ..HostConfig::default()
    }).unwrap();
    let plain = host.compile(&plain.artifact).unwrap();
    let meter = host.compile(&meter.artifact).unwrap();
    for export in [WORK, CAPPED] {
        assert!(!plain.exported_functions().iter().any(|name| name == export));
        assert!(meter.exported_functions().iter().any(|name| name == export));
    }
    let mut plain = plain.instantiate().unwrap();
    let mut meter = meter.instantiate().unwrap();

    fn put(memory: &mut [u8], word: usize, val: u32) {
        memory[word * 4..word * 4 + 4].copy_from_slice(&val.to_le_bytes());
    }
    let prepare = |vm: &mut WrelaInstance, t: u32, m: u32, k: u32, bias, beta| {
        let nw = (m * k) as usize;
        let nx = (t * k) as usize;
        let no = (t * m) as usize;
        let wb = 16_384;
        let xb = wb + nw + 4;
        let bb = xb + nx + 4;
        let ob = bb + m as usize + 4;
        let memory = vm.linear_memory_mut();
        for (i, v) in [m, k, t, 10, 0, 0, 0, 0, beta, 0, 32_767, u32::from(bias)]
            .into_iter().enumerate()
        {
            put(memory, i, v);
        }
        for (i, off) in [wb, xb, bb, ob].into_iter().enumerate() {
            put(memory, 16 + i, (off * 4) as u32);
        }
        // Deterministic nonzero test operands; no Rust dot product or sampler.
        for (len, base, stride, modulus, offset) in [
            (nw, wb, 1627, 3853, 1850), (nx, xb, 641, 3137, 1600),
            (m as usize, bb, 95, 97, 32),
        ] {
            for i in 0..len {
                put(memory, base + i, ((i * stride % modulus) as i32 - offset) as u32);
            }
        }
        for i in 0..no + 4 {
            put(memory, ob + i, SENTINEL);
        }
        (ob, no)
    };
    let run = |vm: &mut WrelaInstance, export, args: &[ReturnVal], t, m, k, bias, beta| {
        let (ob, no) = prepare(vm, t, m, k, bias, beta);
        let ret = vm.call_args(export, args, 2_000_000_000).unwrap().return_val;
        let memory = vm.linear_memory();
        for i in 0..4 {
            let at = (ob + no + i) * 4;
            assert_eq!(memory[at..at + 4], SENTINEL.to_le_bytes());
        }
        (ret, memory[ob * 4..(ob + no) * 4].to_vec())
    };
    for (t, m, k, bias, beta, expected) in [
        (2, 128, 128, false, 4096, 32_768), (33, 128, 128, false, 4096, 540_672),
        (129, 128, 128, false, 4096, 2_113_536), (2, 256, 128, true, 32, 65_536),
        (33, 256, 128, true, 32, 1_081_344), (129, 256, 128, true, 32, 4_227_072),
        (9, 7, 1, false, 0, 63), (9, 7, 13, true, 4096, 819), (1, 1, 1024, false, 0, 1024),
    ] {
        let (before, ref_out) = run(&mut plain, FWD, &[], t, m, k, bias, beta);
        let (default, out) = run(&mut meter, FWD, &[], t, m, k, bias, beta);
        let (visits, checked_out) = run(&mut meter, WORK, &[], t, m, k, bias, beta);
        assert_eq!(before, Some(ReturnVal::I32(0)));
        assert_eq!(default, before);
        assert_eq!(out, ref_out);
        assert_eq!(checked_out, ref_out);
        assert!(ref_out.len() == 4 || ref_out.chunks_exact(4).any(|x| x != &ref_out[..4]));
        assert_eq!(visits, Some(ReturnVal::I32(expected)), "shape {t}×{m}×{k}");
    }
    // Four selected live draft rows, each reading a 128-wide byte head
    // with 256 outputs. Admission is not physical energy or a whole reply.
    const TAPS: u32 = 131_072;
    let (_, reference) = run(&mut plain, FWD, &[], 4, 256, 128, true, 32);
    assert!(reference.chunks_exact(4).any(|x| x != &reference[..4]));
    prepare(&mut meter, 4, 256, 128, true, 32);
    let before = meter.linear_memory().to_vec();
    for cap in [TAPS - 1, 0, u32::MAX, i32::MIN as u32] {
        // This fuel fits the admission check but not even one output row.
        let denied = meter.call_args(CAPPED, &[ReturnVal::I32(cap)], 1024).unwrap();
        assert_eq!(denied.return_val, Some(ReturnVal::I32((-2i32) as u32)));
        assert_eq!(meter.linear_memory(), before);
    }
    for cap in [TAPS, TAPS + 1] {
        let (visits, out) = run(&mut meter, CAPPED, &[ReturnVal::I32(cap)], 4, 256, 128, true, 32);
        assert_eq!(visits, Some(ReturnVal::I32(TAPS)));
        assert_eq!(out, reference);
    }

    // The same insufficient budget must refuse even if any attempt to
    // read the payload would trap. Use a valid shape and poison only pointers.
    for word in 16..20 {
        put(meter.linear_memory_mut(), word, u32::MAX);
    }
    let denied = meter.call_args(CAPPED, &[ReturnVal::I32(TAPS - 1)], 1024).unwrap();
    assert_eq!(denied.return_val, Some(ReturnVal::I32((-2i32) as u32)));

    for dimensions in [[0, 1, 1], [1, 0, 1], [1, 1, 0], [1, 1, 1025], [1, u32::MAX, 1]] {
        let memory = meter.linear_memory_mut();
        for (i, val) in dimensions.into_iter().enumerate() {
            put(memory, i, val);
        }
        for word in 16..20 {
            put(memory, word, u32::MAX);
        }
        // Returning -1 (not a Wasm trap) proves checks run before payload reads.
        let result = meter.call_args(WORK, &[], 2_000_000_000).unwrap();
        assert_eq!(result.return_val, Some(ReturnVal::I32(u32::MAX)));
        let before = meter.linear_memory().to_vec();
        let denied = meter.call_args(CAPPED, &[ReturnVal::I32(i32::MAX as u32)], 1024).unwrap();
        assert_eq!(denied.return_val, Some(ReturnVal::I32(u32::MAX)));
        assert_eq!(meter.linear_memory(), before);
    }
}

#[test]
fn s4_reset_cuts_only_the_previous_episode() {
    let (_, wasm) = compile_parad_wgsl_and_wasm();
    let mut backend = WrelaComputeBackend::Wasm(ParADWasmRunner::new(&wasm).unwrap());

    // At a = 1/2, the second token contributes 1/4 of its gradient to the
    // first projection in each episode. No contribution crosses bit 8.
    let dx = [0, 4096, -2048, -4096];
    let meta = [1 << 8, 0, 1 << 8, 0];
    let packed = backend
        .s4_fast_episode_bwd(&dx, &meta, &[16384], 1, 4, 1)
        .unwrap();
    let separate = backend
        .s4_fast_episode_bwd(&dx, &meta, &[16384], 2, 2, 1)
        .unwrap();
    assert_eq!(packed, separate);
    assert_eq!(packed.0, [1024, 2048, -2048, -2048]);
    assert_eq!(packed.1, [1024, 6144, -4096, -6144]);
}

// Exercise the emitted trainer kernel, not ByteLatentMindWorld's scalar probe.
// These are synthetic logits, not measurements of any learned model.
fn assert_byte_ce_controls(backend: &mut WrelaComputeBackend) -> (Vec<i32>, Vec<i32>) {
    let mut low = [4352; BYTE_VOCAB];
    low[0] = -4352;
    let mut permuted = low;
    permuted.swap(0, 255);
    let mut high = [-4352; BYTE_VOCAB];
    high[0] = 4352;
    let rows = [[0; BYTE_VOCAB], low, low, permuted, low, high];
    let meta = [0, 0, 1, 255, 1 << 8, 0];
    let (grad, ce) = backend
        .softmax_ce_salient(rows.as_flattened(), &meta, rows.len())
        .unwrap();
    let g = |i: usize| &grad[i * BYTE_VOCAB..(i + 1) * BYTE_VOCAB];

    assert_eq!(ce[0], 8 << 12, "uniform byte loss must be eight bits");
    // Gap -8704: target weight 3914 vs 255 weights of 32768. Normalizing
    // gives p_q15 = 15; MindTrainer.neg_log2_q12(15) = 45441.
    assert_eq!(ce[1], 45441, "low-target fixed-point witness");
    assert!(ce[1] > ce[2] && ce[0] > ce[5]);
    assert!(g(1)[0] < 0 && g(1)[1] > 0);
    assert!(g(2)[0] > 0 && g(2)[1] < 0, "retargeting must move the gradient");

    // Renaming byte classes and their target must commute with the kernel.
    let mut renamed = g(1).to_vec();
    renamed.swap(0, 255);
    assert_eq!(ce[1], ce[3]);
    assert_eq!(renamed, g(3));

    // The salience bit doubles these unsaturated gradients, not the loss.
    assert_eq!(ce[1], ce[4]);
    for (&ordinary, &salient) in g(1).iter().zip(g(4)) {
        assert_eq!(salient, 2 * ordinary);
    }
    (grad, ce)
}

#[test]
fn batched_byte_ce_is_target_sensitive_and_class_equivariant() {
    let (_, wasm) = compile_parad_wgsl_and_wasm();
    let mut backend = WrelaComputeBackend::Wasm(ParADWasmRunner::new(&wasm).unwrap());
    assert_byte_ce_controls(&mut backend);
}

fn exercise_clock_broadcast_pullback(backend: &mut WrelaComputeBackend) -> Vec<Vec<i32>> {
    let mut results = Vec::new();
    let open = [256, 0, 0, 0, 0, 0, 0, 0];
    let stopped = [256, 0, 0, 0, 0, 256, 0, 0];
    // Before any completed coarse window the forward value is zero. A
    // gradient at t=4 belongs to coarse row 0, not to its current row 1.
    let early = [4096, 0, 0, 0, 0, 0, 0, 0];
    let first = [0, 0, 0, 0, 4096, 0, 0, 0];
    let row = |backend: &mut WrelaComputeBackend, g: &[i32], meta: &[i32], shift| {
        backend.clock_broadcast_pullback(g, meta, 1, 2, meta.len(), 1, shift).unwrap()
    };
    assert_eq!(row(backend, &early, &open, 0), [0, 0]);
    assert_eq!(row(backend, &first, &open, 0), [4096, 0]);
    let reset_edge = [0, 0, 0, 0, -7, 16, 16, 16];
    assert_eq!(row(backend, &reset_edge, &stopped, 2), [-2, 0]);
    let tail = [0, 0, 0, 0, 0, 0, 0, 0, 91];
    assert_eq!(row(backend, &tail, &[256, 0, 0, 0, 0, 0, 0, 0, 0], 0), [0, 91]);
    assert_eq!(row(backend, &tail, &[256, 0, 0, 0, 0, 0, 0, 0, 256], 0), [0, 0]);

    // Check the operator against each basis of the compiled *forward*, not
    // a second Rust implementation of the inverse interval. Include ragged,
    // same-rate and the active 64->16->4->2 scales. On shifted tests inputs
    // are divisible by four so neither side of the equality rounds.
    let dot = |x: &[i32], y: &[i32]| -> i64 {
        x.iter().zip(y).map(|(&a, &b)| i64::from(a) * i64::from(b)).sum()
    };
    for (fine, coarse, shift) in [(9, 2, 0), (3, 3, 0), (64, 16, 2), (16, 4, 0), (4, 2, 0)] {
        let (batch, dim) = (2, 2);
        let meta: Vec<i32> = (0..batch * fine).map(|i| {
            let t = i % fine;
            (t % 256) as i32 | if t == 0 || (i >= fine && t + 2 >= fine) { 256 } else { 0 }
        }).collect();
        let grad: Vec<i32> = (0..batch * fine * dim).map(|i| (1 << shift) * ((i % 11) as i32 - 5)).collect();
        let pull = backend.clock_broadcast_pullback(&grad, &meta, batch, coarse, fine, dim, shift).unwrap();
        let plan: Vec<i32> = (0..batch * coarse * dim).map(|i| (1 << shift) * ((i % 13) as i32 - 6)).collect();
        let y = backend.clock_broadcast_causal(&plan, &meta, batch, coarse, fine, dim, shift).unwrap();
        assert_eq!(dot(&y, &grad), dot(&plan, &pull), "dot {fine}->{coarse}");
        for j in 0..pull.len() {
            let mut basis = vec![0; pull.len()];
            basis[j] = 1 << shift;
            let y = backend.clock_broadcast_causal(&basis, &meta, batch, coarse, fine, dim, shift).unwrap();
            assert_eq!(dot(&y, &grad), i64::from(pull[j]) << shift, "basis {j} for {fine}->{coarse}");
        }
        results.push(pull);
    }
    results
}

#[test]
fn clock_broadcast_pullback_matches_the_executed_causal_map() {
    let (_, wasm) = compile_parad_wgsl_and_wasm();
    let mut backend = WrelaComputeBackend::Wasm(ParADWasmRunner::new(&wasm).unwrap());
    exercise_clock_broadcast_pullback(&mut backend);
}

// Old strict-improvement fold, retained only as an independent test oracle.
// Every lane can be the winner. Masked scores may be strictly better.
fn exercise_draft_rank8(backend: &mut WrelaComputeBackend, exhaustive: bool) {
    for scores in [
        [0; 8],
        [i32::MAX; 8],
        [i32::MAX, -1, 0, 16, i32::MIN, 1, -1, i32::MIN],
        [7, 6, 5, 4, 3, 2, 1, 0],
    ] {
        for mask in 0u8..=255 {
            if !exhaustive && mask.count_ones() != 1 && !matches!(mask, 0 | 3 | 126 | 170 | 255) {
                continue;
            }
            let mut expected = None;
            let mut best = i32::MAX;
            for (i, &loss) in scores.iter().enumerate() {
                if mask & (1 << i) != 0 && loss < best {
                    expected = Some(i);
                    best = loss;
                }
            }
            assert_eq!(backend.draft_rank8(&scores, mask).unwrap(), expected, "mask={mask}");
        }
    }
}

#[test]
fn checked_draft_rank8_preserves_visibility_ties_and_abstention() {
    let (_, wasm) = compile_parad_wgsl_and_wasm();
    let mut wsm = WrelaComputeBackend::Wasm(ParADWasmRunner::new(&wasm).unwrap());
    exercise_draft_rank8(&mut wsm, true);
}

// The old host inverse CDF is a test oracle, not a second production draw.
fn exercise_checked_draw8(backend: &mut WrelaComputeBackend) -> Vec<usize> {
    let mut result = Vec::new();
    for (logits, temperature) in [
        ([0; 8], 4096),
        ([-1, -2, -3, -4, -4096, -8192, -16384, -32768], 7168),
        ([32767, 1, 0, -1, -2, -1024, -16384, -32768], 16384),
        ([-32768, 42, -13, 42, -5, 0, 1, -2], 256),
    ] {
        let (weights, mass) = backend.boltzmann_cdf_weights(&logits, temperature).unwrap();
        assert!(mass > 0);
        let mut probes = vec![0, 1, (1 << 32) - 1, 1 << 32, 1 << 63, u64::MAX,
            0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210];
        let mut edge = 0u64;
        for &w in &weights {
            edge += w as u64;
            probes.extend([edge - 1, edge, edge + 1]);
        }
        for z in probes {
            let residue = (z % mass as u64) as i32;
            let expected = weights.iter().scan(0, |acc, &w| {
                *acc += w;
                Some(*acc)
            }).position(|c| c > residue).unwrap();
            let actual = backend.boltzmann_draw8(&logits, temperature, z).unwrap();
            assert_eq!(actual, expected, "draw {z:#018x} at mass {mass}");
            result.push(actual);
        }
    }
    assert!(backend.boltzmann_draw8(&[i32::MIN, 0, 0, 0, 0, 0, 0, 0], 4096, 0).is_err());
    assert!(backend.boltzmann_draw8(&[0, 0, 0, 0, 0, 0, 0, i32::MAX], 4096, 0).is_err());
    result
}

#[test]
fn boltzmann_draw8_checked_selection_rejects_invalid_or_empty_mass() {
    let mut worker = OracleClient::discover(None).unwrap().spawn_worker().unwrap();
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../cartridges/bench_v2/ByteDrawGuardProbe.Wrela");
    let compiled = wrela_cli::dialogue_cmd::CompiledWrelaCartridge::compile_path(&mut worker, &path)
        .expect("checked selector through ordinary cartridge route");
    let mut vm = compiled.spawn_vm().unwrap();
    vm.step_v2(1_000_000).unwrap();
    let result: [i32; 6] = std::array::from_fn(|i| vm.read_field::<i32>("slot", i).unwrap());
    // Empty mass, one occupied slot, negative weight, oversized weight,
    // nonzero high entropy word, and all high bits set.
    assert_eq!(result, [-1, 5, -1, -1, 5, 7]);
}

#[test]
fn boltzmann_draw8_matches_existing_ordered_cdf_and_entropy_words() {
    let (_, wasm) = compile_parad_wgsl_and_wasm();
    let mut backend = WrelaComputeBackend::Wasm(ParADWasmRunner::new(&wasm).unwrap());
    assert!(!exercise_checked_draw8(&mut backend).is_empty());
}

#[test]
fn phase45_m18_all_kernels_zero_lsb_gpu_equals_wasm_and_2d_dispatch_past_65535() {
    let (wgsl, wasm) = compile_parad_wgsl_and_wasm();
    let audit = validate_wgsl_zero_float(&wgsl).expect("zero-float WGSL audit");
    assert!(audit.zero_float_certified);
    assert_eq!(audit.workgroup_shared_bytes, 772);
    for ep in [
        "bptt_fwd_bwd_main",
        "grad_reduce_main",
        "muon_ortho_update_main",
        "e8_requant_main",
        "benna_fusi_reconcile_main",
        "benna_fusi_momentum_main",
        "mup_benna_fusi_momentum_main",
        "dense_q12_fwd_main",
        "dense_q12_bwd_in_main",
        "dense_q12_outer_grad_main",
        "rms_norm_fwd_main",
        "rms_norm_bwd_main",
        "swiglu_fwd_bwd_main",
        "softmax_ce_salient_main",
        "bias_lyapunov_update_main",
        "conv8_gather_fwd_main",
        "conv8_scatter_update_main",
        "embed_gather_fwd_main",
        "embed_scatter_update_main",
        "s4_fast_episode_fwd_main",
        "s4_fast_episode_bwd_main",
        "deltanet_episode_fwd_main",
        "clock_pool_mean_main",
        "clock_broadcast_causal_main",
        "adjoint_target_shift_main",
        "vec_add_clamp_main",
        "boltzmann_cdf_weights_main",
        "draft_rank8_main",
    ] {
        assert!(
            audit.entry_points.iter().any(|p| p == ep),
            "missing compiled WGSL entry point {ep}"
        );
    }

    let ctx = GpuContext::acquire().expect("Apple M4 Metal / Vulkan GPU required");
    let mut gpu = WrelaComputeBackend::Gpu(ParADGpuTrainer::new(ctx, &wgsl).expect("ParADGpuTrainer"));
    let mut wsm = WrelaComputeBackend::Wasm(ParADWasmRunner::new(&wasm).expect("ParADWasmRunner"));

    // 1. Dense fwd (with exact muP beta_q12), bwd_in, outer_grad
    let w: Vec<i32> = (0..16 * 8).map(|i| ((i as i32 * 37) % 511) - 255).collect();
    let x: Vec<i32> = (0..4 * 8).map(|i| ((i as i32 * 53) % 4095) - 2048).collect();
    let b: Vec<i32> = (0..16).map(|i| (i as i32 - 8) * 19).collect();
    let sc_ro = mup_readout_fwd_scale_q12(256);
    assert_eq!(sc_ro, 2048);
    assert_eq!(mup_hidden_fwd_scale_q12(256), 2896);
    let g_fwd = gpu.dense_fwd(&w, &x, Some(&b), 4, 16, 8, 12, sc_ro, 32767).unwrap();
    let w_fwd = wsm.dense_fwd(&w, &x, Some(&b), 4, 16, 8, 12, sc_ro, 32767).unwrap();
    assert_eq!(g_fwd, w_fwd, "dense_q12_fwd muP 0-LSB mismatch");

    let g_bwd = gpu.dense_bwd_in(&w, &g_fwd, 4, 16, 8, 12, sc_ro, 16384).unwrap();
    let w_bwd = wsm.dense_bwd_in(&w, &w_fwd, 4, 16, 8, 12, sc_ro, 16384).unwrap();
    assert_eq!(g_bwd, w_bwd, "dense_q12_bwd_in muP 0-LSB mismatch");

    let g_og = gpu.dense_outer_grad(&g_fwd, &x, 4, 16, 8, 12, 524_287).unwrap();
    let w_og = wsm.dense_outer_grad(&w_fwd, &x, 4, 16, 8, 12, 524_287).unwrap();
    assert_eq!(g_og, w_og, "dense_q12_outer_grad 0-LSB mismatch");

    // 2. RMSNorm fwd/bwd + SwiGLU fwd/bwd
    let (g_rn, g_inv) = gpu.rms_norm_fwd(&x, 4, 8, 2048).unwrap();
    let (w_rn, w_inv) = wsm.rms_norm_fwd(&x, 4, 8, 2048).unwrap();
    assert_eq!(g_rn, w_rn);
    assert_eq!(g_inv, w_inv);
    assert_eq!(
        gpu.rms_norm_bwd(&g_bwd, &g_rn, &g_inv, 4, 8, 2048).unwrap(),
        wsm.rms_norm_bwd(&w_bwd, &w_rn, &w_inv, 4, 8, 2048).unwrap()
    );
    assert_eq!(
        gpu.swiglu_fwd_bwd(&g_fwd, &g_fwd, Some(&g_fwd)).unwrap(),
        wsm.swiglu_fwd_bwd(&w_fwd, &w_fwd, Some(&w_fwd)).unwrap()
    );

    // 3. Softmax CE + 2x reply salience + bias Lyapunov update
    let logits: Vec<i32> = (0..4 * 256).map(|i| ((i as i32 * 97) % 16000) - 8000).collect();
    let tgt_meta = vec![b'a' as i32, (b' ' as i32) | 256, b'e' as i32, (b'.' as i32) | 256];
    let (g_dl, g_ce) = gpu.softmax_ce_salient(&logits, &tgt_meta, 4).unwrap();
    let (w_dl, w_ce) = wsm.softmax_ce_salient(&logits, &tgt_meta, 4).unwrap();
    assert_eq!(g_dl, w_dl, "softmax_ce_salient d_logit 0-LSB mismatch");
    assert_eq!(g_ce, w_ce, "softmax_ce_salient ce_q12 0-LSB mismatch");
    assert_eq!(
        exercise_clock_broadcast_pullback(&mut gpu),
        exercise_clock_broadcast_pullback(&mut wsm),
        "clock broadcast pullback 0-LSB mismatch",
    );
    assert_eq!(assert_byte_ce_controls(&mut gpu), assert_byte_ce_controls(&mut wsm));

    let mut gb = vec![12i16; 256];
    let mut wb = vec![12i16; 256];
    assert_eq!(
        gpu.bias_lyapunov_update(&mut gb, &g_dl, 4, 3, 256, 6, 3, 512).unwrap(),
        wsm.bias_lyapunov_update(&mut wb, &w_dl, 4, 3, 256, 6, 3, 512).unwrap()
    );
    assert_eq!(gb, wb, "bias_lyapunov_update 0-LSB mismatch");

    // 4. Exact Integer muP Benna-Fusi Momentum (including d=2048 error-feedback lower wall!)
    let mut g_cas = Cascade4Slab::from_init_weights(&vec![25i16; 64], 256);
    let mut w_cas = g_cas.clone();
    let mut g_mom = vec![0i32; 64];
    let mut w_mom = vec![0i32; 64];
    let small_grad: Vec<i32> = (0..64).map(|i| if i % 2 == 0 { 256 } else { -256 }).collect();
    let mut fired = 0u64;
    for _ in 0..16 {
        let dg = gpu
            .mup_benna_fusi_momentum(&mut g_cas, &mut g_mom, &small_grad, 1024, 16, 2048, 7, 2, 256, 8192, true)
            .unwrap();
        let dw = wsm
            .mup_benna_fusi_momentum(&mut w_cas, &mut w_mom, &small_grad, 1024, 16, 2048, 7, 2, 256, 8192, true)
            .unwrap();
        assert_eq!(dg, dw);
        fired += dg;
    }
    assert_eq!(g_cas, w_cas, "mup_benna_fusi_momentum 0-LSB mismatch");
    assert_eq!(g_mom, w_mom);
    assert!(fired > 0, "d=2048 muP error-feedback lower wall MUST fire non-zero steps!");
    assert!(g_cas.max_abs_u0() <= 256);

    // 5. Conv8, Embed, S4 fwd/bwd, DeltaNet, Clock pool/broadcast, Adjoint/VecAdd, Boltzmann
    let token_meta: Vec<i32> = (0..32)
        .map(|i| ((b'a' as i32) + (i % 13)) | if i % 16 == 0 { 256 } else { 0 })
        .collect();
    let conv_emb: Vec<i16> = (0..32_768).map(|i| ((i as i32 * 13) % 511 - 255) as i16).collect();
    let g_uc = gpu.conv8_gather_fwd(&conv_emb, &token_meta, 2, 16).unwrap();
    let w_uc = wsm.conv8_gather_fwd(&conv_emb, &token_meta, 2, 16).unwrap();
    assert_eq!(g_uc, w_uc, "conv8_gather_fwd 0-LSB mismatch");

    let mut g_ce_w = conv_emb.clone();
    let mut w_ce_w = conv_emb.clone();
    assert_eq!(
        gpu.conv8_scatter_update(&mut g_ce_w, &g_uc, &token_meta, 2, 16, 256, 8, 4, 2048).unwrap(),
        wsm.conv8_scatter_update(&mut w_ce_w, &w_uc, &token_meta, 2, 16, 256, 8, 4, 2048).unwrap()
    );
    assert_eq!(g_ce_w, w_ce_w, "conv8_scatter_update 0-LSB mismatch");

    let a_s4: Vec<i16> = (0..8).map(|i| 20000 + (i as i16) * 1000).collect();
    let s4_in: Vec<i32> = (0..32 * 8).map(|i| ((i as i32 * 29) % 4000) - 2000).collect();
    let g_h = gpu.s4_fast_episode_fwd(&s4_in, &token_meta, &a_s4, 2, 16, 8).unwrap();
    let w_h = wsm.s4_fast_episode_fwd(&s4_in, &token_meta, &a_s4, 2, 16, 8).unwrap();
    assert_eq!(g_h, w_h, "s4_fast_episode_fwd 0-LSB mismatch");
    assert_eq!(
        gpu.s4_fast_episode_bwd(&g_h, &token_meta, &a_s4, 2, 16, 8).unwrap(),
        wsm.s4_fast_episode_bwd(&w_h, &token_meta, &a_s4, 2, 16, 8).unwrap()
    );

    let qkv: Vec<i32> = (0..32 * 32).map(|i| ((i as i32 * 41) % 3000) - 1500).collect();
    assert_eq!(
        gpu.deltanet_episode_fwd(&qkv, &qkv, &qkv, &token_meta, 2, 16).unwrap(),
        wsm.deltanet_episode_fwd(&qkv, &qkv, &qkv, &token_meta, 2, 16).unwrap()
    );

    let g_pool = gpu.clock_pool_mean(&g_h, 2, 16, 4, 8, 0).unwrap();
    let w_pool = wsm.clock_pool_mean(&w_h, 2, 16, 4, 8, 0).unwrap();
    assert_eq!(g_pool, w_pool, "clock_pool_mean 0-LSB mismatch");
    assert_eq!(
        gpu.clock_broadcast_causal(&g_pool, &token_meta, 2, 4, 16, 8, 0).unwrap(),
        wsm.clock_broadcast_causal(&w_pool, &token_meta, 2, 4, 16, 8, 0).unwrap()
    );
    assert_eq!(
        gpu.adjoint_target_shift(&g_h, &s4_in, 4, 4096).unwrap(),
        wsm.adjoint_target_shift(&w_h, &s4_in, 4, 4096).unwrap()
    );
    assert_eq!(
        gpu.boltzmann_cdf_weights(&[4096, 3000, 1200, -500], 4096).unwrap(),
        wsm.boltzmann_cdf_weights(&[4096, 3000, 1200, -500], 4096).unwrap()
    );

    assert_eq!(exercise_checked_draw8(&mut gpu), exercise_checked_draw8(&mut wsm));
    exercise_draft_rank8(&mut gpu, false);

    // 6. MANDATORY 2D Workgroup Dispatch Overflow Test:
    //    `batch=32, seq=256, d_ff=512` = 4,194,304 elems = 65,536 workgroups (> WebGPU 65,535 1D limit!)
    let big_n = 32 * 256 * 512;
    let (gx, gy) = dispatch_2d_wg64(big_n);
    assert_eq!((gx, gy), (32_768, 2), "65,536 workgroups MUST split into (32768, 2)!");
    let mut big_g = vec![2048i32; big_n];
    let mut big_u = vec![1024i32; big_n];
    big_g[big_n - 1] = 3072;
    big_u[big_n - 1] = 2048;
    let big_out = gpu.swiglu_fwd_bwd(&big_g, &big_u, None).expect("2D dispatch past 65535 MUST succeed!");
    assert_eq!(big_out.len(), big_n);
    assert_eq!(big_out[0], (2048 * 1024) >> 12);
    assert_eq!(big_out[big_n / 2], (2048 * 1024) >> 12);
    assert_eq!(big_out[big_n - 1], (3072 * 2048) >> 12);

    println!(
        "[M18 TEST 1 PASS] ALL 14+ new compiled .Wrela kernels 0-LSB ({} == Wasmtime) + 2D dispatch (4,194,304 elems = 65,536 wg -> (32768, 2)) PASS!",
        gpu.label()
    );
}

// Query the actual emitted event planner. Count complete deepest events
// and trace the composed (fast -> med -> slow -> deep) delayed holds.
// Completion alone is not a consumer. Rows are independent by design.
fn m18_deep_exposure(
    backend: &mut WrelaComputeBackend, meta: &[i32], width: usize,
) -> (usize, Vec<Option<usize>>) {
    let mut active = 0;
    let mut first = Vec::new();
    assert_eq!(meta.len() % width, 0);
    for row in meta.chunks_exact(width) {
        let mut tape = row.to_vec();
        let mut holds = Vec::new();
        for level in 0..3 {
            let t = tape.len();
            if t == 0 {
                holds.push(Vec::new());
                continue;
            }
            let cfg = [0, 0, 1, t as u32, 0, 0, 0, 0, 0, 0, 0, 0];
            let (record, _) = backend.dispatch(
                "clock_tape4_plan_main", "parad_clock_tape4_plan", &cfg, &tape, &[],
                None, None, 1 + 10 * t, 0, 1, 1,
            ).unwrap();
            let n = usize::try_from(record[0]).unwrap();
            assert!(n <= t);
            if level == 2 { active += n; }
            holds.push(record[1..1 + t].to_vec());
            tape = record[1 + t..1 + t + n].to_vec();
        }
        first.push((0..width).find(|&t| {
            let mut slot = Some(t);
            for level in &holds {
                slot = slot.and_then(|i| level.get(i).copied())
                    .and_then(|i| usize::try_from(i).ok());
            }
            slot.is_some()
        }));
    }
    (active, first)
}

fn m18_diff_counts(d: &WrelaTrunkSyncDiffs) -> [u64; 15] {
    [
        d.byte_head, d.b_byte_head, d.ffn_down, d.ffn_gate, d.ffn_up,
        d.conv_proj, d.fast_in, d.byte_embed, d.conv_embed, d.fast_to_med,
        d.med_to_fast, d.med_to_slow, d.slow_to_med, d.slow_to_deep, d.deep_to_slow,
    ]
}

fn m18_zero_cotangent(
    backend: &mut WrelaComputeBackend, before: &Wmind04Checkpoint, momentum: &WrelaTrunkMomenta,
    active: usize, ce: i32,
) -> [(Cascade4Slab, Vec<i32>); 2] {
    assert!(active > 0, "this control is for a real deepest event");
    let ds = before.cfg.d_slow;
    let dd = before.cfg.d_deep;
    [
        (&before.cas_slow_to_deep, &momentum.slow_to_deep, ds, 8, 2, mup_hidden_radius(1024, ds)),
        (&before.cas_deep_to_slow, &momentum.deep_to_slow, dd, 7, 1, mup_hidden_radius(256, dd)),
    ].map(|(slab, mom, fan_in, decay, max_step, radius)| {
        let mut slab = slab.clone();
        let mut mom = mom.clone();
        let zero = vec![0; slab.len()];
        // The exact emitted optimizer does the work. Hold the real event
        // count, entering momentum, measured CE/gain and rates fixed;
        // only the deep cotangent is replaced.
        backend.mup_benna_fusi_momentum(
            &mut slab, &mut mom, &zero, 512, active, fan_in, decay, max_step, radius, ce, true,
        ).unwrap();
        (slab, mom)
    })
}

fn m18_run_step_pair(
    gpu: &mut WrelaComputeBackend, wasm: &mut WrelaComputeBackend,
    g_ck: &mut Wmind04Checkpoint, w_ck: &mut Wmind04Checkpoint,
    g_mom: &mut WrelaTrunkMomenta, w_mom: &mut WrelaTrunkMomenta,
    tokens: &[i32], targets: &[i32], batch: usize, width: usize,
) -> (i32, WrelaTrunkSyncDiffs) {
    let g = run_compiled_mup_sleep_step(gpu, g_ck, g_mom, tokens, targets, batch, width, 1024).unwrap();
    let w = run_compiled_mup_sleep_step(wasm, w_ck, w_mom, tokens, targets, batch, width, 1024).unwrap();
    assert_eq!(g.mean_ce_q12, w.mean_ce_q12, "full {width}-row CE GPU != Wasm");
    assert_eq!(g.bytes_trained, batch * width);
    assert_eq!(g.bytes_trained, w.bytes_trained);
    assert_eq!(m18_diff_counts(&g.diffs), m18_diff_counts(&w.diffs));
    assert_eq!(g_ck, w_ck, "full {width}-row checkpoint GPU != Wasm");
    assert_eq!(g_mom, w_mom, "all {width}-row momentum planes must be 0-LSB");
    (w.mean_ce_q12, w.diffs)
}

fn m18_deviates_from_zero(
    trained: &Wmind04Checkpoint, momentum: &WrelaTrunkMomenta, zero: &[(Cascade4Slab, Vec<i32>); 2],
) -> [bool; 2] {
    let learned = [
        (&trained.cas_slow_to_deep, &momentum.slow_to_deep),
        (&trained.cas_deep_to_slow, &momentum.deep_to_slow),
    ];
    std::array::from_fn(|i| {
        let (slab, mom) = learned[i];
        let (z_slab, z_mom) = &zero[i];
        slab != z_slab || mom != z_mom
    })
}

#[test]
fn phase45_m18_full_4clock_step_zero_lsb_gpu_equals_wasm() {
    let (wgsl, wasm) = compile_parad_wgsl_and_wasm();
    let ctx = GpuContext::acquire().expect("GPU required");
    let mut gpu = WrelaComputeBackend::Gpu(ParADGpuTrainer::new(ctx, &wgsl).expect("ParADGpuTrainer"));
    let mut wsm = WrelaComputeBackend::Wasm(ParADWasmRunner::new(&wasm).expect("ParADWasmRunner"));

    let cfg = Wmind04Config::scale_default(2026, 10240);
    let mut g_ck = init_wmind04_tabula_rasa(0, "Parity", cfg);
    let mut w_ck = g_ck.clone();
    let mut g_mom = WrelaTrunkMomenta::zeros_for(&g_ck);
    let mut w_mom = g_mom.clone();

    // Keep the original 64-row exposure, two updates, salience, seed and
    // evaluation. A completed deepest event has not fed the fast row.
    let text = b"\x02water flows downhill through stone channels into the clear mountain valley\x1Fwater flows downhill\x03";
    let batch_size = 2usize;
    let seq_len = 64usize;
    let mut token_meta = vec![0i32; batch_size * seq_len];
    let mut tgt_meta = vec![0i32; batch_size * seq_len];
    for b in 0..batch_size {
        for t in 0..seq_len {
            let p = (b * 13 + t) % (text.len() - 1);
            token_meta[b * seq_len + t] = (text[p] as i32) | if t == 0 { 256 } else { 0 };
            tgt_meta[b * seq_len + t] = (text[p + 1] as i32) | if t >= 32 { 256 } else { 0 };
        }
    }

    let (active, first) = m18_deep_exposure(&mut wsm, &token_meta, seq_len);
    assert_eq!((active, first), (2, vec![None, None]));
    let mut short = WrelaTrunkSyncDiffs::default();
    for _ in 0..2 {
        let before = w_ck.clone();
        let before_mom = w_mom.clone();
        let (ce, diffs) = m18_run_step_pair(
            &mut gpu, &mut wsm, &mut g_ck, &mut w_ck, &mut g_mom, &mut w_mom,
            &token_meta, &tgt_meta, batch_size, seq_len,
        );
        let zero = m18_zero_cotangent(&mut wsm, &before, &before_mom, active, ce);
        assert_eq!(m18_deviates_from_zero(&w_ck, &w_mom, &zero), [false; 2],
            "a 64-byte window may decay on completion but must not learn through a nonexistent deep consumer");
        short.add_assign(&diffs);
    }
    assert!(m18_diff_counts(&short)[..13].iter().all(|&n| n > 0), "{short:?}");

    let g_ev = eval_compiled_mup_bytes(&mut gpu, &g_ck, text, 64, false).unwrap();
    let w_ev = eval_compiled_mup_bytes(&mut wsm, &w_ck, text, 64, false).unwrap();
    assert_eq!(g_ev.mean_bpb_q12, w_ev.mean_bpb_q12);
    assert_eq!(g_ev.top1_hits, w_ev.top1_hits);
    assert_eq!(g_ev.last_logits, w_ev.last_logits);
    assert!(g_ev.mean_bpb_q12 < 32_768, "eval bpb must drop below uniform 8.0 bpb!");

    // Positive control: two contiguous 112-byte slices, with a single
    // reset at the start of each. Use the same organically warmed readout
    // (it is initially zero) and keep the same exact 15-way update demand.
    let passage = b"Two people stood on the riverbank and followed the water past the bend. During the afternoon the current exposed a row of stones; they sketched where the banks narrowed and returned the next morning to check.";
    let width = 112;
    let mut long_tokens = Vec::new();
    let mut long_targets = Vec::new();
    for offset in [0, 13] {
        for (t, pair) in passage[offset..=offset + width].windows(2).enumerate() {
            long_tokens.push(i32::from(pair[0]) | if t == 0 { 256 } else { 0 });
            long_targets.push(i32::from(pair[1]) | if t >= 32 { 256 } else { 0 });
        }
    }
    let (active, first) = m18_deep_exposure(&mut wsm, &long_tokens, width);
    assert_eq!((active, first), (2, vec![Some(84), Some(84)]));
    let mut long = WrelaTrunkSyncDiffs::default();
    let mut signal = [false; 2];
    for _ in 0..2 {
        let before = w_ck.clone();
        let before_mom = w_mom.clone();
        let (ce, diffs) = m18_run_step_pair(
            &mut gpu, &mut wsm, &mut g_ck, &mut w_ck, &mut g_mom, &mut w_mom,
            &long_tokens, &long_targets, batch_size, width,
        );
        let zero = m18_zero_cotangent(&mut wsm, &before, &before_mom, active, ce);
        for (ever, now) in signal.iter_mut().zip(m18_deviates_from_zero(&w_ck, &w_mom, &zero)) {
            *ever |= now;
        }
        long.add_assign(&diffs);
    }
    assert!(long.all_15_nonzero(), "all 15 tensors must update once deep has a real consumer: {long:?}");
    assert_eq!(signal, [true; 2], "both deepest projections must differ from the exact zero-cotangent rival");
    println!(
        "[M18 TEST 2 PASS] 64-row counterfactual and 112-row all15 + deep signal, GPU == Wasmtime, eval_bpb_q12={}",
        g_ev.mean_bpb_q12
    );
}

fn m18_unique_root(label: &str) -> PathBuf {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    std::env::temp_dir().join(format!("wrela_m18_{label}_{}_{nonce}", std::process::id()))
}

#[test]
fn phase45_m18_scripted_training_requires_opt_in_before_any_io() {
    let wrela_bin = PathBuf::from(env!("CARGO_BIN_EXE_wrela"));
    let root = m18_unique_root("no_opt_in");
    let out = root.join("output");
    let forbidden_read = root.join("unavailable-development-library");
    assert!(!root.exists(), "negative test root must not exist");
    for command in ["train", "life-raise"] {
        for flag_as_value in [false, true] {
            let mut run = Command::new(&wrela_bin);
            run.args([command, "--cpu", "--library"])
                .arg(&forbidden_read)
                .arg("--out-dir")
                .arg(&out);
            if flag_as_value {
                run.args(["--resident-name", "--scripted-development"]);
            }
            let result = run.output().expect("spawn missing-opt-in CLI");
            let stderr = String::from_utf8_lossy(&result.stderr);
            assert_eq!(result.status.code(), Some(2), "{command}: {stderr}");
            assert!(stderr.contains("--scripted-development is required"), "{command}: {stderr}");
            assert!(result.stdout.is_empty(), "{command} started reporting a run");
            assert!(!root.exists(), "{command} touched its requested output directory");
        }
    }
}

#[test]
fn phase45_m18_opted_in_development_rejects_e4_contamination_before_backend() {
    let wrela_bin = PathBuf::from(env!("CARGO_BIN_EXE_wrela"));
    let root = m18_unique_root("e4_control");
    fs::create_dir(&root).unwrap();
    let library = root.join("library");
    fs::create_dir(&library).unwrap();
    // Synthetic contamination marker, not content from the protected evaluation.
    fs::write(library.join("contamination.txt"), "ARC-AGI-3 synthetic rejection marker").unwrap();
    for backend in ["--cpu", "--gpu"] {
        let out = root.join(&backend[2..]);
        let bad = Command::new(&wrela_bin)
            .args(["life-raise", "--scripted-development", backend, "--library"])
            .arg(&library)
            .arg("--out-dir")
            .arg(&out)
            .output()
            .expect("spawn tainted life-raise");
        let stderr = String::from_utf8_lossy(&bad.stderr);
        assert_eq!(bad.status.code(), Some(1), "E4 must abort the opted-in run: {stderr}");
        assert!(stderr.contains("E4 contamination rejected fail-closed"), "{stderr}");
        assert!(bad.stdout.is_empty(), "contamination must not produce a training report");
        assert!(!out.exists() || fs::read_dir(&out).unwrap().next().is_none());
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn phase45_m18_life_raise_cli_gpu_equals_cpu_zero_lsb_wmind04_and_tier_c() {
    for width in ["64", "112"] {
        m18_scripted_life(width);
    }
}

fn m18_scripted_life(width: &str) {
    let wrela_bin = PathBuf::from(env!("CARGO_BIN_EXE_wrela"));
    let tmp_root = m18_unique_root(&format!("life_{width}"));
    fs::create_dir(&tmp_root).unwrap();
    let gpu_dir = tmp_root.join("gpu_out");
    let cpu_dir = tmp_root.join("cpu_out");
    let heldout_val_path = tmp_root.join("strict_heldout_val.txt");
    fs::write(
        &heldout_val_path,
        "Clear streams carve smooth channels along the granite slope while afternoon wind bends the alder branches beside mossy stones. An attentive student measures each visible shadow twice before choosing which trail crosses the timber bridge safely.",
    )
    .unwrap();

    let common_args = [
        "--scripted-development",
        "--byte-scale",
        "default",
        "--residents",
        "1",
        "--days",
        "2",
        "--pages-per-day",
        "4",
        "--gpu-steps",
        "3",
        "--checkpoint-every",
        "1",
        "--heldout-val",
        heldout_val_path.to_str().unwrap(),
        "--batch",
        "4",
        "--seq",
        width,
        "--lr",
        "1024",
        "--seed",
        "2026",
        "--resident-name",
        "M18Embodied",
        "--tier-c-calibrate",
    ];

    let gpu_out = Command::new(&wrela_bin)
        .arg("life-raise")
        .arg("--gpu")
        .args(common_args)
        .args(["--out-dir", gpu_dir.to_str().unwrap()])
        .output()
        .expect("spawn life-raise --gpu");
    assert!(
        gpu_out.status.success(),
        "life-raise --gpu failed:\n{}",
        String::from_utf8_lossy(&gpu_out.stderr)
    );
    let cpu_out = Command::new(&wrela_bin)
        .arg("life-raise")
        .arg("--cpu")
        .args(common_args)
        .args(["--out-dir", cpu_dir.to_str().unwrap()])
        .output()
        .expect("spawn life-raise --cpu");
    assert!(
        cpu_out.status.success(),
        "life-raise --cpu failed:\n{}",
        String::from_utf8_lossy(&cpu_out.stderr)
    );

    let gpu_json: serde_json::Value = serde_json::from_slice(&gpu_out.stdout).expect("gpu json");
    let cpu_json: serde_json::Value = serde_json::from_slice(&cpu_out.stdout).expect("cpu json");
    for report in [&gpu_json, &cpu_json] {
        assert_eq!(report["zeroOfflineTextInjection"], false);
        assert_eq!(report["evidenceScope"]["provenance"], "scriptedDevelopment");
        assert_eq!(report["evidenceScope"]["sensoryLifeObserved"], false);
        assert_eq!(report["evidenceScope"]["deploymentAuthority"], false);
        assert_eq!(report["evidenceScope"]["independentValidation"], false);
        assert_eq!(report["evidenceScope"]["validationUsedForLrSelection"], true);
        assert_eq!(report["checkpoint"]["provenance"], "scriptedDevelopment");
        assert!(report.get("heldOutSource").is_none());
    }
    assert_eq!(gpu_json["zeroRustNeuralMath"], true);
    assert_eq!(gpu_json["checkpoint"]["format"], "WMDEVEL");
    assert_eq!(gpu_json["checkpoint"]["payloadFormat"], "WMIND04");
    assert_eq!(gpu_json["tierCSelectionDiagnostic"]["oracleReceipt"]["tier"], "C");
    let gpu_resident = &gpu_json["residents"][0];
    let cpu_resident = &cpu_json["residents"][0];
    let diffs = &gpu_resident["syncDiffs"];
    assert_eq!(diffs, &cpu_resident["syncDiffs"]);
    for key in [
        "byteHead", "bByteHead", "ffnDown", "ffnGate", "ffnUp", "convProj", "fastIn",
        "byteEmbed", "convEmbed", "fastToMed", "medToFast", "medToSlow", "slowToMed",
    ] {
        assert!(diffs[key].as_u64().unwrap() > 0, "width {width}: inactive {key}");
    }
    // 112 consumes the existing contiguous starter shelf episodes (>=112
    // real next-byte pairs in the three shelf lanes on each of these steps).
    // The CLI's counts alone do not separate decay from learned signal;
    // the direct two-arm gate above applies that independent control.
    if width == "112" {
        assert_eq!(diffs["all15Nonzero"], true, "scripted long-window all15 regression");
    }
    assert_eq!(gpu_resident["scriptedDays"], 2);
    assert_eq!(gpu_resident["scriptedCitationCount"], 8);
    assert_eq!(gpu_resident["scriptedTrainingBytesTotal"], cpu_resident["scriptedTrainingBytesTotal"]);

    let g_before = gpu_json["residents"][0]["validationBpbBeforeQ12"].as_i64().unwrap();
    let g_after = gpu_json["residents"][0]["validationBpbAfterQ12"].as_i64().unwrap();
    assert!(g_after < g_before, "scripted development validation bpb MUST drop: {g_before} -> {g_after}");
    assert_eq!(
        gpu_json["residents"][0]["validationBpbAfterQ12"],
        cpu_json["residents"][0]["validationBpbAfterQ12"]
    );

    for dir in [&gpu_dir, &cpu_dir] {
        assert!(!dir.join("M18Embodied.wmind").exists(), "must not emit unlabelled fixture");
    }
    let gpu_bytes = fs::read(gpu_dir.join("M18Embodied.scripted-development.wmind"))
        .expect("read gpu development wmind04");
    let cpu_bytes = fs::read(cpu_dir.join("M18Embodied.scripted-development.wmind"))
        .expect("read cpu development wmind04");
    assert_eq!(&gpu_bytes[..8], WMIND04_DEVELOPMENT_MAGIC);
    assert_eq!(&cpu_bytes[..8], WMIND04_DEVELOPMENT_MAGIC);
    assert_eq!(
        gpu_bytes, cpu_bytes,
        "wrela life-raise --gpu and --cpu MUST emit byte-identical development archives and 0-LSB WMIND04 payloads!"
    );
    let payload = gpu_bytes.strip_prefix(WMIND04_DEVELOPMENT_MAGIC).expect("development wrapper");
    assert_eq!(&payload[..8], WMIND04_MAGIC);
    let dec = decode_wmind04_slabs(payload).expect("decode inner WMIND04 in test");
    assert_eq!(dec.days_lived, 2);
    let renamed = gpu_dir.join("resident_0_hearth.wmind");
    fs::rename(gpu_dir.join("M18Embodied.scripted-development.wmind"), &renamed).unwrap();
    assert_eq!(load_wmind04_slabs(&renamed).unwrap_err(), "WMIND04 bad magic");

    let _ = fs::remove_dir_all(&tmp_root);
    println!(
        "[M18 TEST 3 PASS] CLI --seq {width} --gpu == --cpu 0-LSB WMIND04 ({} B) | bpb_q12 {} -> {} | development Tier-C summary",
        gpu_bytes.len(),
        g_before,
        g_after
    );
}
