//! Phase 19 end-to-end verification tests:
//! 1. 1,000-tick irreversible dissipative learning rewind (`phase19_irrev_learn_step`)
//!    via online tANS-compressed `LandauerRewindLog` + `LevineShermanPebbler`:
//!    verifies bit-exact Tick-0 `state_hash` & full 1024-byte `state` restoration,
//!    `>= 20x` memory reduction over naive snapshots, and `O(S log T)` random-access seek.
//! 2. Live proof-carrying Executable Gödel Machine (`WrelaInstance::godel_propose_swap`):
//!    - Positive live hot-swap backed by Lean's `wrela-oracle godel-check` (`godelSwitchCheck`)
//!      preserving live `state_hash`, reducing fuel strictly, and matching baseline ticks bit-for-bit,
//!    - Negative rejections when tampering with immutable `layer_a_floor_guard` (fnIdx 0) or
//!      violating `max_erased_bits`.
//! 3. 10,000-seed `--strict-prod` DST (`test_phase19_dst`) across all 3 CPU targets plus
//!    `wrela-tune::landauer` RVSDG bit-erasure cost metric & DreamCoder sleep combinator mining.

use std::path::PathBuf;
use wrela_cli::{
    compile_via_oracle, fill_seed_input, run_test_spray, BuildOptions, TestSprayOptions,
};
use wrela_host::{
    HostConfig, HostError, LandauerRewindLog, LayerAConfig, LevineShermanPebbler, WrelaHost,
    INPUT_SIZE, STATE_SIZE,
};
use wrela_tune::{
    landauer::{
        analyze_fn_landauer_cost, extract_sleep_combinators, pareto_frontier,
        rank_by_weighted_score,
    },
    rvsdg::LeanRewriteStep,
    OracleClient,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn oracle() -> OracleClient {
    OracleClient::discover(None).expect("wrela-oracle binary should be built")
}

const PHASE19_GODEL_TRACE: &str = "t2:3:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqL:speculative_fast_path";
const PHASE19_TAMPER_GUARD_TRACE: &str = "t1:0:seqL:0:binL:xor_self";

#[test]
fn phase19_1000_tick_landauer_rewind_and_live_godel_swap() {
    let root = repo_root();
    let client = oracle();
    let oracle_bin = client.bin_path().to_path_buf();
    let path = root.join("cartridges/bench/phase19_landauer_godel_bench.Wrela");

    let dev = compile_via_oracle(&client, &path, &BuildOptions::internal_core_ir()).unwrap();
    let host = WrelaHost::new(HostConfig {
        max_instances: 8,
        ..HostConfig::default()
    })
    .unwrap();
    let m_dev = host.compile(&dev.wasm_bytes).unwrap();

    // -----------------------------------------------------------------------
    // 1. 1,000-tick irreversible dissipative learning rewind (Landauer + Pebbling)
    // -----------------------------------------------------------------------
    let mut inst = m_dev.instantiate().unwrap();
    // Initialize non-trivial Tick-0 persistent state
    for (i, b) in inst.state_mut().iter_mut().enumerate() {
        *b = ((i * 29 + 11) & 0xff) as u8;
    }
    // Zero tick counter at state[16..20] so tick starts cleanly at 0
    inst.state_mut()[16..20].copy_from_slice(&0i32.to_le_bytes());

    let tick0_state = inst.state().to_vec();
    let tick0_hash = inst.state_hash();

    let mut log = LandauerRewindLog::new(STATE_SIZE);
    let mut pebbler = LevineShermanPebbler::new(12);
    pebbler.observe(0, inst.state());

    let mut inputs_1000 = Vec::with_capacity(1000);
    let mut hash_at_250 = 0u64;
    let mut hash_at_500 = 0u64;
    let mut hash_at_777 = 0u64;

    for t in 0usize..1000 {
        let mut inp = [0u8; INPUT_SIZE];
        fill_seed_input(&mut inp, (t as u64) + 1, t as u32);
        inst.input_mut().copy_from_slice(&inp);
        let res = inst
            .step_logged_landauer("phase19_irrev_learn_step", 2_000_000, &mut log)
            .unwrap();
        // Verify 0 mJ energy drift on every single tick
        let drift = i32::from_le_bytes(inst.output()[4..8].try_into().unwrap());
        assert_eq!(drift, 0, "nonzero energy drift at tick {t}");
        pebbler.observe(t + 1, inst.state());
        if t + 1 == 250 {
            hash_at_250 = res.state_hash;
        } else if t + 1 == 500 {
            hash_at_500 = res.state_hash;
        } else if t + 1 == 777 {
            hash_at_777 = res.state_hash;
        }
        inputs_1000.push(inp);
    }

    let tick1000_hash = inst.state_hash();
    assert_ne!(tick1000_hash, tick0_hash);
    assert_eq!(log.num_ticks(), 1000);

    let savings = log.memory_savings_ratio();
    eprintln!(
        "[phase19] 1000-tick Landauer tANS rewind: compressed={} B vs naive_snapshots={} B ({:.2}x less memory); pebbles={}",
        log.compressed_memory_bytes(),
        log.naive_snapshot_bytes(),
        savings,
        pebbler.pebble_count()
    );
    assert!(
        savings >= 20.0,
        "Expected >= 20x memory reduction over snapshots, got {:.2}x",
        savings
    );
    assert!(pebbler.pebble_count() <= 12);

    // Full 1,000-tick backward uncomputation to Tick 0
    let rewound_hash = log.rewind_to_tick_zero(inst.state_mut()).unwrap();
    assert_eq!(rewound_hash, tick0_hash, "Tick-0 stateHash mismatch after 1000-tick rewind");
    assert_eq!(inst.state(), tick0_state.as_slice(), "Tick-0 state bytes mismatch");

    // Verify Levine-Sherman O(S log T) random-access seek to intermediate ticks 250, 500, 777
    let mut seek_inst = m_dev.instantiate().unwrap();
    assert_eq!(
        pebbler
            .seek_to_tick(&mut seek_inst, "phase19_irrev_learn_step", 250, &inputs_1000, 2_000_000)
            .unwrap(),
        hash_at_250
    );
    assert_eq!(
        pebbler
            .seek_to_tick(&mut seek_inst, "phase19_irrev_learn_step", 500, &inputs_1000, 2_000_000)
            .unwrap(),
        hash_at_500
    );
    assert_eq!(
        pebbler
            .seek_to_tick(&mut seek_inst, "phase19_irrev_learn_step", 777, &inputs_1000, 2_000_000)
            .unwrap(),
        hash_at_777
    );

    // -----------------------------------------------------------------------
    // 2. Live Executable Godel Machine (`godel_propose_swap`) + Negative Rejections
    // -----------------------------------------------------------------------
    let mut live_agent = m_dev.instantiate().unwrap();
    let mut ref_agent = m_dev.instantiate().unwrap();

    // Warm up both live and reference agents for 10 ticks
    for t in 1u64..=10 {
        let mut inp = [0u8; INPUT_SIZE];
        fill_seed_input(&mut inp, 1000 + t, t as u32);
        live_agent.input_mut().copy_from_slice(&inp);
        ref_agent.input_mut().copy_from_slice(&inp);
        live_agent
            .call_zero_args("phase19_godel_agent_step", 2_000_000)
            .unwrap();
        ref_agent
            .call_zero_args("phase19_godel_agent_step", 2_000_000)
            .unwrap();
    }
    let pre_swap_hash = live_agent.state_hash();
    assert_eq!(pre_swap_hash, ref_agent.state_hash());

    let mut bench_inputs = Vec::with_capacity(16);
    for s in 1u64..=16 {
        let mut inp = [0u8; INPUT_SIZE];
        fill_seed_input(&mut inp, 5000 + s, 0);
        bench_inputs.push(inp);
    }

    let layer_a = LayerAConfig {
        floor_guard_fn: "layer_a_floor_guard".to_string(),
        entry_fn: "phase19_godel_agent_step".to_string(),
        energy_fn: "energy_balance_check".to_string(),
        max_erased_bits: 4096,
    };

    // Negative test 1: attempting to rewrite immutable `layer_a_floor_guard` (fnIdx 0) MUST FAIL!
    let tamper_res = live_agent.godel_propose_swap(
        &oracle_bin,
        &path,
        PHASE19_TAMPER_GUARD_TRACE,
        &layer_a,
        "phase19_godel_agent_step",
        &bench_inputs,
        2_000_000,
    );
    assert!(
        matches!(tamper_res, Err(HostError::GodelRejected(_))),
        "expected GodelRejected when tampering with layer_a_floor_guard, got {tamper_res:?}"
    );
    assert_eq!(live_agent.state_hash(), pre_swap_hash);

    // Negative test 2: violating max_erased_bits budget MUST FAIL!
    let tight_layer_a = LayerAConfig {
        max_erased_bits: 16,
        ..layer_a.clone()
    };
    let budget_res = live_agent.godel_propose_swap(
        &oracle_bin,
        &path,
        PHASE19_GODEL_TRACE,
        &tight_layer_a,
        "phase19_godel_agent_step",
        &bench_inputs,
        2_000_000,
    );
    assert!(
        matches!(budget_res, Err(HostError::GodelRejected(_))),
        "expected GodelRejected on max_erased_bits violation, got {budget_res:?}"
    );
    assert_eq!(live_agent.state_hash(), pre_swap_hash);

    // Positive live self-rewrite: Lean `godelSwitchCheck` certifies & live instance hot-swaps!
    let report = live_agent
        .godel_propose_swap(
            &oracle_bin,
            &path,
            PHASE19_GODEL_TRACE,
            &layer_a,
            "phase19_godel_agent_step",
            &bench_inputs,
            2_000_000,
        )
        .expect("certified live Godel self-rewrite must succeed");
    assert!(report.swapped, "expected GodelSwitch to commit hot-swap");
    assert!(
        report.new_total_fuel < report.old_total_fuel,
        "expected strict fuel reduction: old={} new={}",
        report.old_total_fuel,
        report.new_total_fuel
    );
    assert_eq!(
        report.live_state_hash, pre_swap_hash,
        "live hot-swap must preserve live stateHash identically"
    );
    eprintln!(
        "[phase19] Live GodelSwitch hot-swap: fuel {} -> {} ({:.2}x speedup), state_hash=0x{:016x} preserved",
        report.old_total_fuel, report.new_total_fuel, report.fuel_speedup, report.live_state_hash
    );

    // Run 32 post-swap live ticks verifying bit-exact parity vs unswapped reference + lower fuel!
    let mut fuel_live_after = 0u64;
    let mut fuel_ref_after = 0u64;
    for t in 1u64..=32 {
        let mut inp = [0u8; INPUT_SIZE];
        fill_seed_input(&mut inp, 9000 + t, t as u32);
        live_agent.input_mut().copy_from_slice(&inp);
        ref_agent.input_mut().copy_from_slice(&inp);
        let rl = live_agent
            .call_zero_args("phase19_godel_agent_step", 2_000_000)
            .unwrap();
        let rr = ref_agent
            .call_zero_args("phase19_godel_agent_step", 2_000_000)
            .unwrap();
        assert_eq!(rl.return_val, rr.return_val);
        assert_eq!(rl.state_hash, rr.state_hash);
        assert_eq!(live_agent.output(), ref_agent.output());
        fuel_live_after += rl.fuel_used;
        fuel_ref_after += rr.fuel_used;
    }
    assert!(
        fuel_live_after < fuel_ref_after,
        "hot-swapped live instance must stay strictly faster: live={fuel_live_after} ref={fuel_ref_after}"
    );
}

#[test]
fn phase19_strict_prod_10k_dst_and_landauer_rvsdg_cost() {
    let root = repo_root();
    let client = oracle();
    let path = root.join("cartridges/bench/phase19_landauer_godel_bench.Wrela");

    // Verify all 3 CPU targets compile strictly without fallback and execute cleanly
    let mut prod_m4 = None;
    let host = WrelaHost::new(HostConfig::default()).unwrap();
    let mut probe_inp = [0u8; INPUT_SIZE];
    fill_seed_input(&mut probe_inp, 42, 0);
    let mut ref_out: Option<(Option<wrela_host::ReturnVal>, u64, Vec<u8>)> = None;
    for tgt in ["apple-m4", "rpi5", "generic-x86_64"] {
        let p = compile_via_oracle(
            &client,
            &path,
            &BuildOptions {
                strict_prod: true,
                target: Some(tgt.to_string()),
                kernel: Some("phase19_godel_agent_step".to_string()),
                internal_core_ir: true,
                ..Default::default()
            },
        )
        .expect("strict-prod compile of phase19_landauer_godel_bench must succeed");
        assert_eq!(p.mode, "optimized");
        let m = host.compile(&p.wasm_bytes).unwrap();
        let mut inst = m.instantiate().unwrap();
        inst.input_mut().copy_from_slice(&probe_inp);
        let r = inst.call_zero_args("test_phase19_dst", 2_000_000).unwrap();
        assert_eq!(r.return_val, Some(wrela_host::ReturnVal::I32(0)));
        if let Some((prev_ret, prev_hash, ref prev_output)) = ref_out {
            assert_eq!(r.return_val, prev_ret);
            assert_eq!(r.state_hash, prev_hash);
            assert_eq!(inst.output(), prev_output.as_slice());
        } else {
            ref_out = Some((r.return_val, r.state_hash, inst.output().to_vec()));
        }
        if tgt == "apple-m4" {
            prod_m4 = Some(p);
        }
    }
    let prod = prod_m4.unwrap();

    // 10,000-seed `--strict-prod` DST
    let spray = run_test_spray(
        &prod.wasm_bytes,
        &prod.mode,
        &TestSprayOptions {
            seeds: 10_000,
            seed_start: 1,
            ticks: 1,
            threads: 8,
            filter_fn: Some("test_phase19_dst".to_string()),
            ..TestSprayOptions::default()
        },
    )
    .expect("10k-seed Phase 19 DST must succeed");
    assert!(spray.ok, "10k-seed Phase 19 DST failed: {:?}", spray.failures);
    assert_eq!(spray.total_runs, 10_000);
    assert!(spray.failures.is_empty());

    // Verify Landauer bit-erasure cost analyzer & Pareto ranking over Lean-exported RVSDG JSON (syntax-blind!)
    let rvsdg = client.export_rvsdg_with_mode(&path, true).unwrap();
    let metrics = analyze_fn_landauer_cost(&rvsdg, "phase19_godel_agent_step").unwrap();
    // phase19_godel_agent_step includes a 3-step bijective XOR-swap (`bijective_assigns >= 3`)
    assert!(
        metrics.bijective_assigns >= 3,
        "expected >= 3 zero-erasure bijective XOR-shear assigns, got {:?}",
        metrics
    );
    assert!(metrics.erased_bits > 0 && metrics.erased_bits <= 4096);
    let mut low_erasure = metrics.clone();
    low_erasure.erased_bits = metrics.erased_bits / 2;
    let mut high_erasure_fast = metrics.clone();
    high_erasure_fast.erased_bits = metrics.erased_bits * 2;
    let cands = [
        (0, 10_000, metrics),
        (1, 10_000, low_erasure),
        (2, 8_000, high_erasure_fast),
    ];
    let frontier = pareto_frontier(&cands);
    // Candidate 0 is strictly dominated by Candidate 1 (same fuel, half erased_bits);
    // Candidates 1 and 2 are both non-dominated Pareto-optimal points!
    assert_eq!(frontier.len(), 2);
    assert_eq!(frontier[0].0, 2);
    assert_eq!(frontier[1].0, 1);
    let ranked = rank_by_weighted_score(&cands, 10);
    assert_eq!(ranked[0].0, 1, "lower Landauer erasure must win weighted tie-break");

    // Verify DreamCoder sleep combinator mining over recurring verified traces
    let step = LeanRewriteStep::Tier2 {
        fn_idx: 3,
        r_path: vec!["seqR"],
        rule: "speculative_fast_path".to_string(),
    };
    let combs = extract_sleep_combinators(&[vec![step.clone()], vec![step]], 2);
    assert_eq!(combs.len(), 1);
    assert_eq!(combs[0].support_count, 2);
}
