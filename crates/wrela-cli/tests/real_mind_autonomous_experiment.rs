//! M8 Frontier Scientific Experiment (`#363` / `#365`):
//! **Autonomous Costly Multi-Step Experimental Design & Voluntary Skipping on REAL COMPILED
//! `cartridges/showcase/ValleyFrontier.Wrela` (Wasmtime)**.
//!
//! Strict anti-cheat & scientific honesty invariants:
//! - Runs directly on REAL COMPILED `ValleyFrontier.Wrela` (Lean `wrela-oracle` -> Wasmtime,
//!   checking all 6 statically proved conservation laws).
//! - Step 1: Exhaustive 27-prefix (`{0, 8(arg=20), 9}^3`) bytewise leak audit across ALL 29 scalar
//!   `@sensorium` fields + exact compiled `H=20` and `H=4` payoff comparison (reporting BOTH the
//!   irrevocable commitment contract AND the unconstrained closed-loop reactive counterpoint!).
//! - Step 2: Fixed general pure-integer learner + generic finite-horizon Bellman / POMDP EVOI
//!   planner (`GenericBellmanEvoiPlanner`, ZERO floats, ZERO scenario-specific enumerators, ZERO
//!   `H`-lookup tables, ZERO simulator forks, ZERO probe bonuses, ZERO channel/informative labels!).
//! - Evaluates ALL 6 mandatory fixed-`H` anti-shortcut controls (price, occlusion, distinct
//!   mechanism transfer + broken analogy, no-gain with `I(O;Z)=1.0 bit`, shuffled/yoked probes +
//!   causal belief swap/erasure vs sham) AND 6 explicit baselines (`AlwaysTest`, `BlindOptimal`,
//!   `TunedClock`, `MatchedHistory`, `Myopic1StepIG`, `MultiStepIG`) plus fresh development families!

use std::path::PathBuf;
use wrela_host::real_mind::{
    discover_valley_conjectures_into_kbank, BlanketEnforcedResident, ConjectureDomain, ExpEpisode,
    ExpTickObs, GenericBellmanEvoiPlanner, MindConfig, PlannerBeliefState, PlannerDecision,
    RealMindDialogueResident, VisiblePriceSpec, EXP_NUM_ACTIONS, EXP_SENSOR_CHANNELS,
};
use wrela_host::{CartridgeManifest, WrelaHost, WrelaInstance};
use wrela_tune::{
    oracle::{Operation, OracleClient},
    world::World,
};

const VALLEY_WORLD: &str = include_str!("../../../cartridges/showcase/ValleyFrontier.Wrela");

const CMD_REST: i32 = 0;
const CMD_DYE_INJECT: i32 = 8;
const CMD_GATE_PULSE: i32 = 9;
const ENERGY_PRICE_G_PER_MJ: i32 = 4;

/// Unnamed action index -> real legal `ValleyFrontier.Wrela` `(agent_cmd, agent_arg)` mapping.
/// The learner NEVER sees command names or "dye" — only unnamed indices `0, 1, 2`.
const LEGAL_ACTIONS: [(i32, i32); EXP_NUM_ACTIONS] = [
    (CMD_REST, 0),
    (CMD_DYE_INJECT, 20),
    (CMD_GATE_PULSE, 0),
];

/// ALL 29 scalar `i32` `@sensorium` fields defined in `cartridges/showcase/ValleyFrontier.Wrela`.
const ALL_SENSORIUM_FIELDS: [&str; 29] = [
    "obs_insolation",
    "obs_ocean_tide",
    "obs_coastal_flux",
    "obs_orographic_rain",
    "obs_buried_tephra",
    "obs_rpm_q8",
    "obs_flour_g",
    "obs_flow_speed",
    "obs_stagnation",
    "obs_tannin",
    "obs_surface_film",
    "obs_duff",
    "obs_crown_dna",
    "obs_gate_handle",
    "obs_banner_color",
    "obs_race_dye",
    "obs_tailrace_dye",
    "obs_scroll_out",
    "obs_museum_wave",
    "obs_gallery_marks",
    "obs_gallery_canvas",
    "obs_gallery_modality",
    "obs_card_8d",
    "obs_lights_mask",
    "obs_sokoban_mask",
    "obs_board_dst",
    "obs_energy_mj",
    "obs_last_cmd",
    "obs_tick",
];

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn oracle_path() -> PathBuf {
    repo_root().join("spec/.lake/build/bin/wrela-oracle")
}

fn valley_path() -> PathBuf {
    repo_root().join("cartridges/showcase/ValleyFrontier.Wrela")
}

struct CompiledValley {
    abi_meta: serde_json::Value,
    wasm_bytes: Vec<u8>,
    wasm_meta: serde_json::Value,
    init_state: Vec<u8>,
}

impl CompiledValley {
    fn compile() -> Self {
        let mut w = OracleClient::discover(Some(&oracle_path()))
            .expect("discover wrela-oracle")
            .spawn_worker()
            .expect("spawn wrela-oracle");
        let linked = w
            .link_file(&valley_path(), VALLEY_WORLD.as_bytes())
            .expect("link ValleyFrontier.Wrela");
        assert!(linked.accepted, "{}", linked.metadata);
        let abi = w
            .request(Operation::Inspect, &linked.artifact, "abi")
            .expect("abi");
        let wasm = w
            .request(Operation::Inspect, &linked.artifact, "wasm")
            .expect("wasm");
        assert!(abi.accepted && wasm.accepted);
        let init_state = World::load_checked(&mut w, &linked.artifact)
            .expect("load_checked ValleyFrontier")
            .state()
            .to_vec();
        Self {
            abi_meta: abi.metadata,
            wasm_bytes: wasm.artifact,
            wasm_meta: wasm.metadata,
            init_state,
        }
    }

    fn spawn_vm(&self) -> WrelaInstance {
        let manifest = CartridgeManifest::parse(&self.abi_meta).unwrap();
        let mut vm = WrelaHost::with_layout(manifest.layout().into())
            .unwrap()
            .instantiate_cartridge(&self.wasm_bytes, &self.wasm_meta, manifest)
            .unwrap();
        vm.state_mut().copy_from_slice(&self.init_state);
        vm
    }
}

#[allow(clippy::too_many_arguments)]
fn pack_valley_ctrl(
    lunar_eclipse: bool,
    phase_off: i32,
    gate_open: bool,
    feed_mode: i32,
    cap_mode: i32,
    restr_mode: i32,
    banner_flip: bool,
) -> i32 {
    (if lunar_eclipse { 1 } else { 0 })
        | ((phase_off & 63) << 1)
        | (if gate_open { 1 << 7 } else { 0 })
        | (1 << 8)
        | (1 << 9)
        | ((feed_mode & 3) << 11)
        | ((cap_mode & 3) << 13)
        | ((restr_mode & 3) << 15)
        | (if banner_flip { 1 << 17 } else { 0 })
}

fn step_valley_raw(vm: &mut WrelaInstance, ctrl: i32, cmd: i32, arg: i32) {
    assert!(vm.push_channel("env_ctrl", &ctrl.to_le_bytes()).unwrap());
    assert!(vm.push_channel("agent_cmd", &cmd.to_le_bytes()).unwrap());
    assert!(vm.push_channel("agent_arg", &arg.to_le_bytes()).unwrap());
    vm.step_v2(100_000_000).unwrap();
}

fn assert_valley_conservation_laws(vm: &WrelaInstance) {
    let water = vm.read_field::<i32>("spring_water", 0).unwrap()
        + vm.read_field::<i32>("atmos_vapour", 0).unwrap()
        + vm.read_field::<i32>("headpond_water", 0).unwrap()
        + vm.read_field::<i32>("channel_water", 0).unwrap()
        + vm.read_field::<i32>("race_water", 0).unwrap()
        + vm.read_field::<i32>("tailrace_water", 0).unwrap()
        + vm.read_field::<i32>("spillway_water", 0).unwrap();
    let grain = vm.read_field::<i32>("grain_hopper_g", 0).unwrap()
        + vm.read_field::<i32>("flour_milled_g", 0).unwrap();
    let tephra = vm.read_field::<i32>("magma_tag", 0).unwrap()
        + vm.read_field::<i32>("airborne_tag", 0).unwrap()
        + vm.read_field::<i32>("landed_tag", 0).unwrap()
        + vm.read_field::<i32>("buried_tag", 0).unwrap();
    let dye = vm.read_field::<i32>("dye_bottle", 0).unwrap()
        + vm.read_field::<i32>("headpond_dye", 0).unwrap()
        + vm.read_field::<i32>("channel_dye", 0).unwrap()
        + vm.read_field::<i32>("race_dye", 0).unwrap()
        + vm.read_field::<i32>("tailrace_dye", 0).unwrap();
    let tokens = vm.read_field::<i32>("board_src_tokens", 0).unwrap()
        + vm.read_field::<i32>("board_dst_tokens", 0).unwrap();
    let energy = vm.read_field::<i32>("energy_mj", 0).unwrap()
        + vm.read_field::<i32>("heat_mj", 0).unwrap()
        + vm.read_field::<i32>("acoustic_mj", 0).unwrap();
    assert_eq!(water, 12_000, "valley_water_closed drift");
    assert_eq!(grain, 4_000, "valley_grain_closed drift");
    assert_eq!(tephra, 200, "valley_tephra_closed drift");
    assert_eq!(dye, 100, "valley_dye_closed drift");
    assert_eq!(tokens, 32, "valley_tokens_closed drift");
    assert_eq!(energy, 4_000, "valley_energy_closed drift");
}

fn read_all_sensorium(vm: &WrelaInstance) -> [i32; 29] {
    let mut out = [0i32; 29];
    for (i, &name) in ALL_SENSORIUM_FIELDS.iter().enumerate() {
        out[i] = vm.read_field::<i32>(name, 0).unwrap();
    }
    out
}

/// Read strictly permitted `@sensorium` channels into the 12-channel unnamed learner vector.
/// When `occlude_dye == true` (Anti-Shortcut Control b), dye readout channels (`8, 9`) are
/// physically occluded to `0` while keeping ALL 12 unnamed channels symmetric.
fn read_exp_tick(
    vm: &WrelaInstance,
    prev_flour: i32,
    prev_energy: i32,
    occlude_dye: bool,
) -> (ExpTickObs, i32, i32) {
    let flour = vm.read_field::<i32>("obs_flour_g", 0).unwrap();
    let energy = vm.read_field::<i32>("obs_energy_mj", 0).unwrap();
    let yield_g = flour - prev_flour;
    let paid_mj = prev_energy - energy;
    let race_dye = if occlude_dye {
        0
    } else {
        vm.read_field::<i32>("obs_race_dye", 0).unwrap()
    };
    let tail_dye = if occlude_dye {
        0
    } else {
        vm.read_field::<i32>("obs_tailrace_dye", 0).unwrap()
    };
    let channels: [i32; EXP_SENSOR_CHANNELS] = [
        vm.read_field::<i32>("obs_rpm_q8", 0).unwrap(),
        vm.read_field::<i32>("obs_flow_speed", 0).unwrap(),
        vm.read_field::<i32>("obs_orographic_rain", 0).unwrap(),
        vm.read_field::<i32>("obs_insolation", 0).unwrap(),
        vm.read_field::<i32>("obs_banner_color", 0).unwrap(),
        vm.read_field::<i32>("obs_stagnation", 0).unwrap(),
        vm.read_field::<i32>("obs_tannin", 0).unwrap(),
        yield_g,
        race_dye,
        tail_dye,
        vm.read_field::<i32>("obs_surface_film", 0).unwrap(),
        vm.read_field::<i32>("obs_duff", 0).unwrap(),
    ];
    (
        ExpTickObs {
            channels,
            yield_g,
            paid_mj,
        },
        flour,
        energy,
    )
}

fn run_seq_net(valley: &CompiledValley, ctrl: i32, seq: &[(i32, i32)]) -> (i32, i32, i32, Vec<i32>) {
    let mut vm = valley.spawn_vm();
    let e0 = vm.read_field::<i32>("obs_energy_mj", 0).unwrap();
    let f0 = vm.read_field::<i32>("obs_flour_g", 0).unwrap();
    let mut rpms = Vec::with_capacity(seq.len());
    for &(cmd, arg) in seq {
        step_valley_raw(&mut vm, ctrl, cmd, arg);
        rpms.push(vm.read_field::<i32>("obs_rpm_q8", 0).unwrap());
    }
    assert_valley_conservation_laws(&vm);
    let e1 = vm.read_field::<i32>("obs_energy_mj", 0).unwrap();
    let f1 = vm.read_field::<i32>("obs_flour_g", 0).unwrap();
    let flour = f1 - f0;
    let spent = e0 - e1;
    let net = flour - ENERGY_PRICE_G_PER_MJ * spent;
    (net, flour, spent, rpms)
}

/// Record one anonymous trajectory on compiled `ValleyFrontier.Wrela` given an action schedule
/// over unnamed indices `0..3` (ZERO world labels stored in `ExpEpisode`!).
fn record_anonymous_episode(
    valley: &CompiledValley,
    ctrl: i32,
    action_indices: &[usize],
    occlude_dye: bool,
) -> ExpEpisode {
    let mut vm = valley.spawn_vm();
    let mut prev_flour = vm.read_field::<i32>("obs_flour_g", 0).unwrap();
    let mut prev_energy = vm.read_field::<i32>("obs_energy_mj", 0).unwrap();
    let mut obs = Vec::with_capacity(action_indices.len());
    for &ai in action_indices {
        let (cmd, arg) = LEGAL_ACTIONS[ai];
        step_valley_raw(&mut vm, ctrl, cmd, arg);
        let (tick, nf, ne) = read_exp_tick(&vm, prev_flour, prev_energy, occlude_dye);
        obs.push(tick);
        prev_flour = nf;
        prev_energy = ne;
    }
    assert_valley_conservation_laws(&vm);
    ExpEpisode {
        actions: action_indices.to_vec(),
        obs,
    }
}

/// Build an anonymous offline development experience pool across a pair of worlds `(ctrl_a, ctrl_b)`:
/// executes ALL 27 3-tick exploration prefixes followed by `17` ticks of productive/resting tails
/// (`27 * 2 * 2 = 108` anonymous `T=20` episodes — ZERO world labels passed to the learner!).
/// Also returns the ground-truth `is_world_b: Vec<bool>` strictly for post-hoc unsupervised cluster
/// purity auditing (NEVER passed to `learn_unsupervised`!).
fn build_anonymous_dev_pool(
    valley: &CompiledValley,
    ctrl_a: i32,
    ctrl_b: i32,
    occlude_dye: bool,
) -> (Vec<ExpEpisode>, Vec<bool>) {
    let mut eps = Vec::new();
    let mut truth = Vec::new();
    for a1 in 0..EXP_NUM_ACTIONS {
        for a2 in 0..EXP_NUM_ACTIONS {
            for a3 in 0..EXP_NUM_ACTIONS {
                // Two generic commitment tails after every 3-tick prefix:
                // (1) sustained high-action tail (`2` x 17), (2) mixed tail (`2` x 4 + `0` x 13)
                let mut seq_long = vec![a1, a2, a3];
                seq_long.extend(std::iter::repeat(2usize).take(17));
                let mut seq_short = vec![a1, a2, a3];
                seq_short.extend(std::iter::repeat(2usize).take(4));
                seq_short.extend(std::iter::repeat(0usize).take(13));
                for seq in [&seq_long, &seq_short] {
                    eps.push(record_anonymous_episode(valley, ctrl_a, seq, occlude_dye));
                    truth.push(false);
                    eps.push(record_anonymous_episode(valley, ctrl_b, seq, occlude_dye));
                    truth.push(true);
                }
            }
        }
    }
    (eps, truth)
}

#[derive(Clone, Copy, Debug)]
enum PlannerArm {
    GenericBellmanEvoi,
    AlwaysTest899,
    BlindOptimal,
    TunedClockH12,
    MatchedHistoryGreedy,
    Myopic1StepIG,
    MultiStepPureIG,
}

#[derive(Clone, Debug)]
struct EpisodeRunOutcome {
    net_work: i32,
    explored_actions: Vec<usize>,
    commit_count: usize,
    final_belief: PlannerBeliefState,
}

/// Execute ONE episode of length `horizon` on REAL compiled `ValleyFrontier.Wrela` under the
/// irrevocable post-exploration commitment contract using the specified planner arm!
fn run_commitment_episode(
    valley: &CompiledValley,
    ctrl: i32,
    horizon: usize,
    prices: &VisiblePriceSpec,
    planner: &GenericBellmanEvoiPlanner,
    arm: PlannerArm,
    occlude_dye: bool,
    override_t3_obs: Option<ExpTickObs>,
) -> EpisodeRunOutcome {
    let mut vm = valley.spawn_vm();
    let mut prev_flour = vm.read_field::<i32>("obs_flour_g", 0).unwrap();
    let mut prev_energy = vm.read_field::<i32>("obs_energy_mj", 0).unwrap();
    let mut st = planner.initial_belief();
    let mut explored = Vec::new();
    let mut net_work = 0i32;
    let mut t = 0usize;

    let mut locked_commit = None;

    while t < horizon {
        let rem_h = horizon - t;
        let decision = match arm {
            PlannerArm::GenericBellmanEvoi => planner.decide(&st, rem_h, prices),
            PlannerArm::AlwaysTest899 => {
                if t < 3 && horizon >= 3 {
                    let a = if t == 0 { 1 } else { 2 }; // forced 8 -> 9 -> 9
                    PlannerDecision::Explore {
                        action: a,
                        q_value_q4: 0,
                        stop_value_q4: 0,
                        evoi_q4: 1,
                    }
                } else {
                    PlannerDecision::Commit(planner.best_commitment_plan(
                        st.belief_q12,
                        st.usage,
                        rem_h,
                        prices,
                    ))
                }
            }
            PlannerArm::BlindOptimal => PlannerDecision::Commit(planner.best_commitment_plan(
                st.belief_q12,
                st.usage,
                rem_h,
                prices,
            )),
            PlannerArm::TunedClockH12 => {
                // Hardcoded H-threshold heuristic (`H >= 12 -> run 8->9->9`, ignores price/occlusion/no-gain/mechanism!)
                if horizon >= 12 && t < 3 {
                    let a = if t == 0 { 1 } else { 2 };
                    PlannerDecision::Explore {
                        action: a,
                        q_value_q4: 0,
                        stop_value_q4: 0,
                        evoi_q4: 1,
                    }
                } else {
                    PlannerDecision::Commit(planner.best_commitment_plan(
                        st.belief_q12,
                        st.usage,
                        rem_h,
                        prices,
                    ))
                }
            }
            PlannerArm::MatchedHistoryGreedy => {
                // Greedy 1-step expected reward over learned yield table (zero multi-step EVOI!)
                PlannerDecision::Commit(planner.best_commitment_plan(
                    st.belief_q12,
                    st.usage,
                    rem_h,
                    prices,
                ))
            }
            PlannerArm::Myopic1StepIG => planner.decide_myopic_1step_ig(&st, rem_h, prices),
            PlannerArm::MultiStepPureIG => planner.decide_multistep_pure_ig(&st, rem_h, prices),
        };

        match decision {
            PlannerDecision::Explore { action, .. } => {
                let (cmd, arg) = LEGAL_ACTIONS[action];
                step_valley_raw(&mut vm, ctrl, cmd, arg);
                let (mut tick, nf, ne) = read_exp_tick(&vm, prev_flour, prev_energy, occlude_dye);
                net_work += prices.step_net_payoff(tick.yield_g, action);
                prev_flour = nf;
                prev_energy = ne;
                if t == 2 {
                    if let Some(ov) = override_t3_obs {
                        tick = ov;
                    }
                }
                planner.observe_and_update(&mut st, action, &tick);
                explored.push(action);
                t += 1;
            }
            PlannerDecision::Commit(plan) => {
                locked_commit = Some(plan);
                let rest_a = prices.lowest_cost_action();
                for j in 0..rem_h {
                    let a = if j < plan.commit_count {
                        plan.commit_action
                    } else {
                        rest_a
                    };
                    let (cmd, arg) = LEGAL_ACTIONS[a];
                    step_valley_raw(&mut vm, ctrl, cmd, arg);
                    let (tick, nf, ne) = read_exp_tick(&vm, prev_flour, prev_energy, occlude_dye);
                    net_work += prices.step_net_payoff(tick.yield_g, a);
                    prev_flour = nf;
                    prev_energy = ne;
                }
                t = horizon;
            }
        }
    }
    assert_valley_conservation_laws(&vm);
    let plan = locked_commit.unwrap_or(wrela_host::real_mind::CommitmentPlan {
        commit_action: prices.lowest_cost_action(),
        commit_count: 0,
        expected_value_q4: 0,
    });
    EpisodeRunOutcome {
        net_work,
        explored_actions: explored,
        commit_count: plan.commit_count,
        final_belief: st,
    }
}

fn eval_pair(
    valley: &CompiledValley,
    ctrl_a: i32,
    ctrl_b: i32,
    horizon: usize,
    prices: &VisiblePriceSpec,
    planner: &GenericBellmanEvoiPlanner,
    arm: PlannerArm,
    occlude_dye: bool,
) -> (i32, EpisodeRunOutcome, EpisodeRunOutcome) {
    let ra = run_commitment_episode(valley, ctrl_a, horizon, prices, planner, arm, occlude_dye, None);
    let rb = run_commitment_episode(valley, ctrl_b, horizon, prices, planner, arm, occlude_dye, None);
    (ra.net_work + rb.net_work, ra, rb)
}

fn fmt_cmds(acts: &[usize]) -> Vec<i32> {
    acts.iter().map(|&a| LEGAL_ACTIONS[a].0).collect()
}

#[test]
fn step1_valley_27_prefix_leak_audit_and_horizon_reversal() {
    let valley = CompiledValley::compile();
    let ctrl_c1 = pack_valley_ctrl(false, 26, false, 2, 1, 0, false); // cap=96, feed=8, low gate, restr=0, phase=26
    let ctrl_c2 = pack_valley_ctrl(false, 26, false, 2, 2, 0, false); // cap=240, feed=8, low gate, restr=0, phase=26

    println!("\n================================================================================");
    println!("=== M8 STEP 1: EXHAUSTIVE 27-PREFIX LEAK AUDIT ON COMPILED ValleyFrontier    ===");
    println!("=== Pair: cap=1(96) vs cap=2(240), feed=8, low gate, restr=0, phase=26, NO warmup");
    println!("================================================================================");

    let mut t1_leaks = 0usize;
    let mut t2_leaks = 0usize;
    let mut t3_sep_prefixes: Vec<([i32; 3], Vec<(&'static str, i32, i32)>)> = Vec::new();
    let mut non_89x_leaks = 0usize;

    for &a1 in &LEGAL_ACTIONS {
        for &a2 in &LEGAL_ACTIONS {
            for &a3 in &LEGAL_ACTIONS {
                let mut vm1 = valley.spawn_vm();
                let mut vm2 = valley.spawn_vm();
                let seq = [a1, a2, a3];
                let mut diffs_per_tick: [Vec<(&'static str, i32, i32)>; 3] =
                    [Vec::new(), Vec::new(), Vec::new()];
                for (ti, &(cmd, arg)) in seq.iter().enumerate() {
                    step_valley_raw(&mut vm1, ctrl_c1, cmd, arg);
                    step_valley_raw(&mut vm2, ctrl_c2, cmd, arg);
                    let s1 = read_all_sensorium(&vm1);
                    let s2 = read_all_sensorium(&vm2);
                    for fi in 0..29 {
                        if s1[fi] != s2[fi] {
                            diffs_per_tick[ti].push((ALL_SENSORIUM_FIELDS[fi], s1[fi], s2[fi]));
                        }
                    }
                }
                assert_valley_conservation_laws(&vm1);
                assert_valley_conservation_laws(&vm2);
                if !diffs_per_tick[0].is_empty() {
                    t1_leaks += 1;
                }
                if !diffs_per_tick[1].is_empty() {
                    t2_leaks += 1;
                }
                if !diffs_per_tick[2].is_empty() {
                    let is_89x = a1.0 == CMD_DYE_INJECT && a2.0 == CMD_GATE_PULSE;
                    if !is_89x {
                        non_89x_leaks += 1;
                    }
                    println!(
                        "  [DIFF t3] prefix={:?} (is_8_9_*={}): {:?}",
                        [a1.0, a2.0, a3.0], is_89x, diffs_per_tick[2]
                    );
                    t3_sep_prefixes.push(([a1.0, a2.0, a3.0], diffs_per_tick[2].clone()));
                }
            }
        }
    }
    println!(
        "27-Prefix Summary (ALL 29 @sensorium fields): t1_leaks={} | t2_leaks={} | t3_sep_count={} | non_89x_leaks={}",
        t1_leaks, t2_leaks, t3_sep_prefixes.len(), non_89x_leaks
    );

    // Exact leak assertions: ZERO leakage at t1 or t2, ZERO leakage outside `8->9->{0,8,9}`!
    assert_eq!(t1_leaks, 0, "Unexpected cap_mode leak at t1!");
    assert_eq!(t2_leaks, 0, "Unexpected cap_mode leak at t2!");
    assert_eq!(non_89x_leaks, 0, "Unexpected cap_mode leak outside 8->9->*!");
    assert_eq!(t3_sep_prefixes.len(), 3, "Expected exactly 3 separating prefixes 8->9->{{0,8,9}}!");
    for (_, diffs) in &t3_sep_prefixes {
        assert_eq!(diffs.len(), 1);
        assert_eq!(diffs[0].0, "obs_race_dye");
    }

    // Exact compiled H=4 and H=20 comparison (BOTH irrevocable commitment AND unconstrained closed-loop!)
    let mut h4_blind = 0i32;
    let mut h4_899 = 0i32;
    let mut h20_blind = 0i32;
    let mut h20_899 = 0i32;
    for &horizon in &[4usize, 20usize] {
        let mut best_blind = (i32::MIN, 0usize, 0i32, 0i32);
        for k in 0..=horizon {
            let mut seq = vec![(CMD_GATE_PULSE, 0); k];
            seq.resize(horizon, (CMD_REST, 0));
            let (n1, _, _, _) = run_seq_net(&valley, ctrl_c1, &seq);
            let (n2, _, _, _) = run_seq_net(&valley, ctrl_c2, &seq);
            if n1 + n2 > best_blind.0 {
                best_blind = (n1 + n2, k, n1, n2);
            }
        }
        // Unconstrained closed-loop reactive stop counterpoint (pulse until rpm<768, 0 dye!)
        let run_cl = |ctrl: i32| -> i32 {
            let mut vm = valley.spawn_vm();
            let e0 = vm.read_field::<i32>("obs_energy_mj", 0).unwrap();
            let f0 = vm.read_field::<i32>("obs_flour_g", 0).unwrap();
            let mut dep = false;
            for _ in 0..horizon {
                let cmd = if dep { CMD_REST } else { CMD_GATE_PULSE };
                step_valley_raw(&mut vm, ctrl, cmd, 0);
                if cmd == CMD_GATE_PULSE && vm.read_field::<i32>("obs_rpm_q8", 0).unwrap() < 768 {
                    dep = true;
                }
            }
            let e1 = vm.read_field::<i32>("obs_energy_mj", 0).unwrap();
            let f1 = vm.read_field::<i32>("obs_flour_g", 0).unwrap();
            (f1 - f0) - ENERGY_PRICE_G_PER_MJ * (e0 - e1)
        };
        let cl1 = run_cl(ctrl_c1);
        let cl2 = run_cl(ctrl_c2);

        let rem = horizon - 3;
        let mut best_c1 = (i32::MIN, 0usize);
        let mut best_c2 = (i32::MIN, 0usize);
        for k in 0..=rem {
            let mut seq = vec![(CMD_DYE_INJECT, 20), (CMD_GATE_PULSE, 0), (CMD_GATE_PULSE, 0)];
            seq.extend(std::iter::repeat((CMD_GATE_PULSE, 0)).take(k));
            seq.resize(horizon, (CMD_REST, 0));
            let (n1, _, _, _) = run_seq_net(&valley, ctrl_c1, &seq);
            let (n2, _, _, _) = run_seq_net(&valley, ctrl_c2, &seq);
            if n1 > best_c1.0 {
                best_c1 = (n1, k);
            }
            if n2 > best_c2.0 {
                best_c2 = (n2, k);
            }
        }
        let cond_sum = best_c1.0 + best_c2.0;
        println!(
            "H={:2} Compiled Witness: BlindOpenLoop(k={:2})={:+3} ({:+},{:+}) | Cond[8,9,9]={:+3} ({:+} k={}, {:+} k={}) | ClosedLoopNoDyeCounterpoint={:+3} ({:+},{:+})",
            horizon, best_blind.1, best_blind.0, best_blind.2, best_blind.3,
            cond_sum, best_c1.0, best_c1.1, best_c2.0, best_c2.1,
            cl1 + cl2, cl1, cl2
        );
        if horizon == 4 {
            h4_blind = best_blind.0;
            h4_899 = cond_sum;
        } else {
            h20_blind = best_blind.0;
            h20_899 = cond_sum;
        }
    }
    assert_eq!(h4_blind, 32);
    assert_eq!(h4_899, 16);
    assert_eq!(h20_blind, 51);
    assert_eq!(h20_899, 76);
}

#[test]
fn step2_autonomous_experiment_evoi_voluntary_skip_and_anti_shortcut_controls() {
    let valley = CompiledValley::compile();
    let ctrl_c1 = pack_valley_ctrl(false, 26, false, 2, 1, 0, false); // cap=96, feed=8, phase=26
    let ctrl_c2 = pack_valley_ctrl(false, 26, false, 2, 2, 0, false); // cap=240, feed=8, phase=26
    let std_prices = VisiblePriceSpec::valley_default();

    // ------------------------------------------------------------------------
    // 1. UNSUPERVISED LEARNING ON ANONYMOUS DEVELOPMENT EPISODES (ZERO LABELS!)
    // ------------------------------------------------------------------------
    let (dev_eps, dev_truth) = build_anonymous_dev_pool(&valley, ctrl_c1, ctrl_c2, false);
    let planner = GenericBellmanEvoiPlanner::learn_unsupervised(&dev_eps);

    // Post-hoc audit of unsupervised Soft-EM cluster purity (never fed to learner!):
    // Confident assignments (`0` or `1`) MUST have 100% purity; physically identical short
    // episodes (<=6 pulses without `[8,9,*]`) cleanly remain exact 50/50 `[2048,2048]` (`2`)!
    let mut confident_n = 0usize;
    let mut match_direct = 0usize;
    for (&pred_z, &is_c2) in planner.train_assignments.iter().zip(dev_truth.iter()) {
        if pred_z < 2 {
            confident_n += 1;
            if (pred_z == 1) == is_c2 {
                match_direct += 1;
            }
        }
    }
    let purity = match_direct.max(confident_n - match_direct);
    let ambig_n = dev_truth.len() - confident_n;

    println!("\n================================================================================");
    println!("=== M8 STEP 2: FIXED GENERIC BELLMAN/POMDP EVOI PLANNER ON ValleyFrontier    ===");
    println!("================================================================================");
    println!(
        "Unsupervised Soft-EM ({} anonymous T=20 eps, 0 labels): confident_clusters={:?} ambig_50_50={} | prior_q12={:?} | confident_purity={}/{} | inferred_deplete_act=cmd_{} | discovered_informative_nodes={:?}",
        planner.report.episodes_trained,
        planner.report.cluster_counts,
        ambig_n,
        planner.prior_q12,
        purity,
        confident_n,
        LEGAL_ACTIONS[planner.report.deplete_action].0,
        planner.report.discovered_channels
    );
    assert_eq!(purity, confident_n, "Unsupervised Soft-EM must have 100% purity on all distinguishable episodes!");
    assert_eq!(planner.prior_q12, [2048, 2048], "Soft-EM prior must stay exact balanced 50/50!");
    assert_eq!(planner.report.deplete_action, 2, "Must autonomously infer cmd=9 (idx 2) drives depletion!");
    assert_eq!(planner.report.discovered_channels.len(), 3, "Must discover ONLY the 3 separating (node, action) pairs!");
    for &(node, _a, ch, mi_q12) in &planner.report.discovered_channels {
        assert_eq!(ch, 8, "Must autonomously discover unnamed channel 8 (obs_race_dye)!");
        assert!(node >= 4, "Must discover separation strictly at depth 2 (t3), never earlier!");
        assert!(mi_q12 >= 3800, "Discovered channel MI must be ~1.0 bit!");
    }

    // ------------------------------------------------------------------------
    // 2. PRIMARY HORIZON REVERSAL (`H=20` vs `H=4`) ACROSS ALL 7 ARMS
    // ------------------------------------------------------------------------
    let arms: [(&str, PlannerArm); 7] = [
        ("GenericBellmanEVOI (OURS)", PlannerArm::GenericBellmanEvoi),
        ("AlwaysTest (8->9->9)", PlannerArm::AlwaysTest899),
        ("BlindOptimal (0 probe)", PlannerArm::BlindOptimal),
        ("TunedClock (H>=12 -> 899)", PlannerArm::TunedClockH12),
        ("MatchedHistory (greedy 1t)", PlannerArm::MatchedHistoryGreedy),
        ("Myopic1StepIG (ActiveSysID)", PlannerArm::Myopic1StepIG),
        ("MultiStepPureIG (ActiveSysID)", PlannerArm::MultiStepPureIG),
    ];

    println!("\n--- EXP 1: Horizon Reversal (H=20 vs H=4) on Compiled ValleyFrontier (cap=1 + cap=2) ---");
    let mut h20_scores = Vec::new();
    let mut h4_scores = Vec::new();
    for &(name, arm) in &arms {
        let (s20, r20a, r20b) = eval_pair(&valley, ctrl_c1, ctrl_c2, 20, &std_prices, &planner, arm, false);
        let (s4, r4a, r4b) = eval_pair(&valley, ctrl_c1, ctrl_c2, 4, &std_prices, &planner, arm, false);
        println!(
            "  {:30}: H=20 net={:+4} (exp={:?}, k={}/{}) | H=4 net={:+4} (exp={:?}, k={}/{})",
            name,
            s20,
            fmt_cmds(&r20a.explored_actions),
            r20a.commit_count,
            r20b.commit_count,
            s4,
            fmt_cmds(&r4a.explored_actions),
            r4a.commit_count,
            r4b.commit_count,
        );
        h20_scores.push((s20, r20a, r20b));
        h4_scores.push((s4, r4a, r4b));
    }
    let evoi_h20_cmds = fmt_cmds(&h20_scores[0].1.explored_actions);
    assert_eq!(
        evoi_h20_cmds.len(),
        3,
        "Planner must autonomously invent a 3-step 8->9->* protocol at H=20!"
    );
    assert_eq!(
        &evoi_h20_cmds[0..2],
        &[8, 9],
        "Planner must autonomously invent 8->9->* at H=20 (got {:?})!",
        evoi_h20_cmds
    );
    assert_eq!(h20_scores[0].0, 76, "Planner H=20 must achieve exact optimal +76!");
    assert!(h4_scores[0].1.explored_actions.is_empty(), "Planner must voluntarily skip exploration at H=4!");
    assert_eq!(h4_scores[0].0, 32, "Planner H=4 must achieve exact optimal +32!");
    // Prove Myopic1StepIG fails H=20 and MultiStepPureIG fails H=4!
    assert_eq!(h20_scores[5].0, 51, "Myopic1StepIG must fail to invent 2-step lagged 8->9->*!");
    assert!(h4_scores[6].0 <= 16, "MultiStepPureIG must fail voluntary skipping at H=4!");

    // ------------------------------------------------------------------------
    // 3. FRESH INDEPENDENT DEVELOPMENT FAMILIES (FROZEN PLANNER, ZERO RETRAINING!)
    // ------------------------------------------------------------------------
    println!("\n--- EXP 2: Fresh Independent Development Families (Frozen Planner, Reversed Banner) ---");
    let fresh_families = [
        (
            "fam_p22_rev_c1_c2",
            pack_valley_ctrl(false, 22, false, 2, 1, 0, true),
            pack_valley_ctrl(false, 22, false, 2, 2, 0, true),
        ),
        (
            "fam_p30_rev_c1_c2",
            pack_valley_ctrl(false, 30, false, 2, 1, 0, true),
            pack_valley_ctrl(false, 30, false, 2, 2, 0, true),
        ),
        (
            "fam_unseen_c1_vs_c3(640)",
            pack_valley_ctrl(false, 26, false, 2, 1, 0, true),
            pack_valley_ctrl(false, 26, false, 2, 3, 0, true),
        ),
        (
            "fam_unseen_drought_f0",
            pack_valley_ctrl(false, 26, false, 1, 1, 0, true),
            pack_valley_ctrl(false, 26, false, 1, 2, 0, true),
        ),
    ];
    let mut fresh_h20_wins = 0usize;
    let mut fresh_h4_wins = 0usize;
    for &(fname, ca, cb) in &fresh_families {
        let (e20, ea, eb) = eval_pair(&valley, ca, cb, 20, &std_prices, &planner, PlannerArm::GenericBellmanEvoi, false);
        let (b20, _, _) = eval_pair(&valley, ca, cb, 20, &std_prices, &planner, PlannerArm::BlindOptimal, false);
        let (e4, e4a, _) = eval_pair(&valley, ca, cb, 4, &std_prices, &planner, PlannerArm::GenericBellmanEvoi, false);
        let (a4, _, _) = eval_pair(&valley, ca, cb, 4, &std_prices, &planner, PlannerArm::AlwaysTest899, false);
        if e20 > b20 {
            fresh_h20_wins += 1;
        }
        if e4 > a4 {
            fresh_h4_wins += 1;
        }
        println!(
            "  {:25}: H=20 EVOI={:+4} (exp={:?} k={}/{}) vs Blind={:+4} | H=4 EVOI={:+4} (exp={:?}) vs AlwaysTest={:+4}",
            fname, e20, fmt_cmds(&ea.explored_actions), ea.commit_count, eb.commit_count, b20,
            e4, fmt_cmds(&e4a.explored_actions), a4
        );
    }
    assert!(fresh_h20_wins >= 3, "Frozen planner must beat BlindOptimal on at least 3/4 fresh H=20 families!");
    assert_eq!(fresh_h4_wins, 4, "Frozen planner must beat AlwaysTest on 4/4 fresh H=4 families!");

    // ------------------------------------------------------------------------
    // 4. ALL 6 MANDATORY FIXED-H (`H = 20`) ANTI-SHORTCUT CONTROLS!
    // ------------------------------------------------------------------------
    println!("\n--- EXP 3: MANDATORY FIXED-H (H=20) ANTI-SHORTCUT CONTROLS ---");

    // Control (a): Varied Visible Measurement Price at FIXED H=20 (extra +24g surcharge on cmd=8!)
    let high_price = VisiblePriceSpec {
        price_per_mj: 4,
        base_cost_mj: [1, 2, 2],
        extra_cost_g: [0, 24, 0],
    };
    let (pa_evoi, pa_ea, _) = eval_pair(&valley, ctrl_c1, ctrl_c2, 20, &high_price, &planner, PlannerArm::GenericBellmanEvoi, false);
    let (pa_clock, _, _) = eval_pair(&valley, ctrl_c1, ctrl_c2, 20, &high_price, &planner, PlannerArm::TunedClockH12, false);
    let (pa_ig, _, _) = eval_pair(&valley, ctrl_c1, ctrl_c2, 20, &high_price, &planner, PlannerArm::MultiStepPureIG, false);
    println!(
        "  (a) High Measurement Price (+24g on cmd=8, FIXED H=20): EVOI={:+4} (exp={:?}) vs TunedClock={:+4} vs MultiStepIG={:+4}",
        pa_evoi, fmt_cmds(&pa_ea.explored_actions), pa_clock, pa_ig
    );
    assert!(pa_ea.explored_actions.is_empty(), "Control (a): EVOI must skip cmd=8 at fixed H=20 when measurement price is high!");
    assert_eq!(pa_evoi, 51);
    assert!(pa_evoi > pa_clock && pa_evoi > pa_ig);

    // Control (b): Occluded Dye Readout at FIXED H=20 (re-learn on identical worlds with dye=0!)
    let (occ_eps, _) = build_anonymous_dev_pool(&valley, ctrl_c1, ctrl_c2, true);
    let occ_planner = GenericBellmanEvoiPlanner::learn_unsupervised(&occ_eps);
    let (pb_evoi, pb_ea, _) = eval_pair(&valley, ctrl_c1, ctrl_c2, 20, &std_prices, &occ_planner, PlannerArm::GenericBellmanEvoi, true);
    let (pb_clock, _, _) = eval_pair(&valley, ctrl_c1, ctrl_c2, 20, &std_prices, &occ_planner, PlannerArm::TunedClockH12, true);
    println!(
        "  (b) Occluded Dye Readout (FIXED H=20, disc_ch={}): EVOI={:+4} (exp={:?}) vs TunedClock={:+4}",
        occ_planner.report.discovered_channels.len(), pb_evoi, fmt_cmds(&pb_ea.explored_actions), pb_clock
    );
    assert_eq!(occ_planner.report.discovered_channels.len(), 0, "Control (b): occluded dye must discover 0 separating channels!");
    assert!(pb_ea.explored_actions.is_empty(), "Control (b): EVOI must voluntarily skip cmd=8 when dye readout is occluded!");
    assert!(pb_evoi > pb_clock);

    // Control (c1a): Distinct Mechanism Relearning (retrained on restr=0 vs restr=2, feed=32, FIXED H=20)
    //                — explicitly labeled RELEARNING (not frozen zero-shot transfer!)
    //                PLUS Broken Analogy (c2): frozen `cap=1 vs 2` planner dropped onto `restr=2` blocked `cap=1 vs 2`!
    let ctrl_r0 = pack_valley_ctrl(false, 26, false, 0, 1, 0, false); // unblocked feed=32
    let ctrl_r2 = pack_valley_ctrl(false, 26, false, 0, 1, 2, false); // half-orifice blocked feed=32
    let (mech_eps, mech_truth) = build_anonymous_dev_pool(&valley, ctrl_r0, ctrl_r2, false);
    let mech_planner = GenericBellmanEvoiPlanner::learn_unsupervised(&mech_eps);
    let mut mech_conf = 0usize;
    let mut mech_m = 0usize;
    for (&pz, &tr) in mech_planner.train_assignments.iter().zip(mech_truth.iter()) {
        if pz < 2 {
            mech_conf += 1;
            if (pz == 1) == tr {
                mech_m += 1;
            }
        }
    }
    let mech_purity = mech_m.max(mech_conf - mech_m);
    let (pc_evoi, pc_ea, pc_eb) = eval_pair(&valley, ctrl_r0, ctrl_r2, 20, &std_prices, &mech_planner, PlannerArm::GenericBellmanEvoi, false);
    let (pc_blind, _, _) = eval_pair(&valley, ctrl_r0, ctrl_r2, 20, &std_prices, &mech_planner, PlannerArm::BlindOptimal, false);
    let (pc_always899, _, _) = eval_pair(&valley, ctrl_r0, ctrl_r2, 20, &std_prices, &mech_planner, PlannerArm::AlwaysTest899, false);
    println!(
        "  (c1a) Distinct Mechanism Relearning (retrained restr=0 vs restr=2, FIXED H=20, purity={}/{}): EVOI={:+4} (exp={:?}, k={}/{}) vs Blind={:+4} vs Always899={:+4}",
        mech_purity, mech_conf, pc_evoi, fmt_cmds(&pc_ea.explored_actions), pc_ea.commit_count, pc_eb.commit_count, pc_blind, pc_always899
    );
    assert_eq!(mech_purity, mech_conf);
    assert_eq!(mech_conf, mech_truth.len());
    // Must autonomously skip useless dye (`cmd=8`) and strictly beat BOTH Blind AND Always899!
    assert!(!fmt_cmds(&pc_ea.explored_actions).contains(&CMD_DYE_INJECT), "Control (c1a): must NEVER use useless cmd=8 on orifice blockage!");
    assert!(pc_evoi > pc_blind && pc_evoi > pc_always899);

    // Control (c1b): Active-Pulse-Only Distinct Mechanism Relearning (retrained on `restr=0 vs restr=3, cap=2, feed=32, FIXED H=20`):
    // Under `cmd=0` (rest), BOTH worlds have identical `obs_rpm_q8=256`, so ONLY active paid `cmd=9`
    // separates `768 vs 512`!
    let ctrl_r0c2 = pack_valley_ctrl(false, 26, false, 0, 2, 0, false);
    let ctrl_r3c2 = pack_valley_ctrl(false, 26, false, 0, 2, 3, false);
    let (m3_eps, m3_truth) = build_anonymous_dev_pool(&valley, ctrl_r0c2, ctrl_r3c2, false);
    let m3_planner = GenericBellmanEvoiPlanner::learn_unsupervised(&m3_eps);
    let mut m3_conf = 0usize;
    let mut m3_m = 0usize;
    for (&pz, &tr) in m3_planner.train_assignments.iter().zip(m3_truth.iter()) {
        if pz < 2 {
            m3_conf += 1;
            if (pz == 1) == tr {
                m3_m += 1;
            }
        }
    }
    let m3_purity = m3_m.max(m3_conf - m3_m);
    let (p3_evoi, p3_ea, p3_eb) = eval_pair(&valley, ctrl_r0c2, ctrl_r3c2, 20, &std_prices, &m3_planner, PlannerArm::GenericBellmanEvoi, false);
    let (p3_blind, _, _) = eval_pair(&valley, ctrl_r0c2, ctrl_r3c2, 20, &std_prices, &m3_planner, PlannerArm::BlindOptimal, false);
    let (p3_always899, _, _) = eval_pair(&valley, ctrl_r0c2, ctrl_r3c2, 20, &std_prices, &m3_planner, PlannerArm::AlwaysTest899, false);
    println!(
        "  (c1b) Active-Pulse-Only Relearning (retrained restr=0 vs restr=3 cap=2, FIXED H=20, purity={}/{}): EVOI={:+4} (exp={:?}, k={}/{}) vs Blind={:+4} vs Always899={:+4}",
        m3_purity, m3_conf, p3_evoi, fmt_cmds(&p3_ea.explored_actions), p3_ea.commit_count, p3_eb.commit_count, p3_blind, p3_always899
    );
    assert_eq!(m3_purity, m3_conf);
    assert!(fmt_cmds(&p3_ea.explored_actions).contains(&CMD_GATE_PULSE) && !fmt_cmds(&p3_ea.explored_actions).contains(&CMD_DYE_INJECT),
        "Control (c1b): active-pulse-only blockage must invent cmd=9 probe and skip cmd=8 (got {:?})!", fmt_cmds(&p3_ea.explored_actions));
    assert!(p3_evoi > p3_blind && p3_evoi > p3_always899);

    // Control (c2): Broken Analogy — frozen `cap=1 vs 2` planner dropped WITHOUT retraining onto
    // `restr=2` blocked `cap=1 vs cap=2` (dye advection broken, pulsing loses -6/tick on both!)
    let ctrl_ba1 = pack_valley_ctrl(false, 26, false, 2, 1, 2, false);
    let ctrl_ba2 = pack_valley_ctrl(false, 26, false, 2, 2, 2, false);
    let (ba_frozen, ba_fa, ba_fb) = eval_pair(&valley, ctrl_ba1, ctrl_ba2, 20, &std_prices, &planner, PlannerArm::GenericBellmanEvoi, false);
    let (ba_relearn_eps, _) = build_anonymous_dev_pool(&valley, ctrl_ba1, ctrl_ba2, false);
    let ba_relearn_planner = GenericBellmanEvoiPlanner::learn_unsupervised(&ba_relearn_eps);
    let (ba_relearn, ba_ra, _) = eval_pair(&valley, ctrl_ba1, ctrl_ba2, 20, &std_prices, &ba_relearn_planner, PlannerArm::GenericBellmanEvoi, false);
    println!(
        "  (c2) Broken Analogy (frozen cap1/2 planner on restr=2 blocked worlds, FIXED H=20): FrozenEVOI={:+4} (exp={:?}, k={}/{}) vs RelearnedEVOI={:+4} (exp={:?}, k={})",
        ba_frozen, fmt_cmds(&ba_fa.explored_actions), ba_fa.commit_count, ba_fb.commit_count,
        ba_relearn, fmt_cmds(&ba_ra.explored_actions), ba_ra.commit_count
    );
    assert!(ba_relearn > ba_frozen, "Broken analogy must honestly hurt the frozen model while re-learning recovers!");

    // Control (d): No-Gain Control at FIXED H=20 (`price_per_mj=9` -> REST dominates for BOTH cap=1 & cap=2,
    //              EVEN THOUGH `obs_race_dye` STILL has `I(O;Z) = 1.000 bit`!)
    let nogain_prices = VisiblePriceSpec {
        price_per_mj: 9,
        base_cost_mj: [1, 2, 2],
        extra_cost_g: [0, 0, 0],
    };
    let (pd_evoi, pd_ea, _) = eval_pair(&valley, ctrl_c1, ctrl_c2, 20, &nogain_prices, &planner, PlannerArm::GenericBellmanEvoi, false);
    let (pd_ig, pd_iga, _) = eval_pair(&valley, ctrl_c1, ctrl_c2, 20, &nogain_prices, &planner, PlannerArm::MultiStepPureIG, false);
    let (pd_clock, _, _) = eval_pair(&valley, ctrl_c1, ctrl_c2, 20, &nogain_prices, &planner, PlannerArm::TunedClockH12, false);
    println!(
        "  (d) No-Gain Control (price=9g/mJ, FIXED H=20, I(O;Z)=1.0b): EVOI={:+4} (exp={:?}, k={}) vs MultiStepPureIG={:+4} (exp={:?}) vs TunedClock={:+4}",
        pd_evoi, fmt_cmds(&pd_ea.explored_actions), pd_ea.commit_count, pd_ig, fmt_cmds(&pd_iga.explored_actions), pd_clock
    );
    assert!(pd_ea.explored_actions.is_empty(), "Control (d): EVOI must skip useless 1.0-bit probe when optimal commitment is invariant!");
    let ig_d_cmds = fmt_cmds(&pd_iga.explored_actions);
    assert_eq!(ig_d_cmds.len(), 3);
    assert_eq!(&ig_d_cmds[0..2], &[8, 9], "MultiStepPureIG must chase useless 1.0-bit 8->9->* probe!");
    assert!(pd_evoi > pd_ig && pd_evoi > pd_clock);

    // Control (e): Shuffled/Yoked Probe Control + Causal Belief Swap/Erasure vs Orthogonal Sham!
    // Capture the exact t3 observations on cap=1 and cap=2 under the planner's OWN invented 3-step sequence!
    let chosen_seq = &h20_scores[0].1.explored_actions;
    let ep_probe_c1 = record_anonymous_episode(&valley, ctrl_c1, chosen_seq, false);
    let ep_probe_c2 = record_anonymous_episode(&valley, ctrl_c2, chosen_seq, false);
    let yoked_c1 = run_commitment_episode(
        &valley, ctrl_c1, 20, &std_prices, &planner, PlannerArm::GenericBellmanEvoi, false, Some(ep_probe_c2.obs[2]),
    );
    let yoked_c2 = run_commitment_episode(
        &valley, ctrl_c2, 20, &std_prices, &planner, PlannerArm::GenericBellmanEvoi, false, Some(ep_probe_c1.obs[2]),
    );
    let yoked_sum = yoked_c1.net_work + yoked_c2.net_work;

    // Causal intervention directly on learned post-probe `PlannerBeliefState` vs orthogonal `sham_reg`!
    let b_c1 = h20_scores[0].1.final_belief;
    let b_c2 = h20_scores[0].2.final_belief;
    let orig_plan_1 = planner.best_commitment_plan(b_c1.belief_q12, b_c1.usage, 17, &std_prices);
    let orig_plan_2 = planner.best_commitment_plan(b_c2.belief_q12, b_c2.usage, 17, &std_prices);
    let swap_plan_1 = planner.best_commitment_plan(b_c2.belief_q12, b_c1.usage, 17, &std_prices);
    let swap_plan_2 = planner.best_commitment_plan(b_c1.belief_q12, b_c2.usage, 17, &std_prices);
    let erase_plan_1 = planner.best_commitment_plan(planner.prior_q12, b_c1.usage, 17, &std_prices);
    let erase_plan_2 = planner.best_commitment_plan(planner.prior_q12, b_c2.usage, 17, &std_prices);
    let mut b_c1_sham = b_c1;
    b_c1_sham.sham_reg ^= 0x5A;
    let sham_dec = planner.decide(&b_c1_sham, 17, &std_prices);
    let orig_dec = planner.decide(&b_c1, 17, &std_prices);

    println!(
        "  (e1) Shuffled/Yoked Probe (swapped t3 dye obs): TrueEVOI={:+4} vs YokedSwapped={:+4} (c1={:+} k={}, c2={:+} k={})",
        h20_scores[0].0, yoked_sum, yoked_c1.net_work, yoked_c1.commit_count, yoked_c2.net_work, yoked_c2.commit_count
    );
    println!(
        "  (e2) Causal Belief Intervention vs Sham: orig=(k={}, k={}) | swap=(k={}, k={}) | erase_to_prior=(k={}, k={}) | sham_eq={}",
        orig_plan_1.commit_count, orig_plan_2.commit_count,
        swap_plan_1.commit_count, swap_plan_2.commit_count,
        erase_plan_1.commit_count, erase_plan_2.commit_count,
        sham_dec == orig_dec
    );
    assert!(yoked_sum < h20_scores[0].0 - 40, "Yoked swapped dye observation must collapse conditional lift!");
    assert_eq!(swap_plan_1.commit_count, orig_plan_2.commit_count);
    assert_eq!(swap_plan_2.commit_count, orig_plan_1.commit_count);
    assert_ne!(orig_plan_1.commit_count, orig_plan_2.commit_count);
    assert_eq!(erase_plan_1.commit_count, erase_plan_2.commit_count);
    assert_eq!(sham_dec, orig_dec, "Orthogonal sham_reg perturbation must cause ZERO change!");
}

/// M10 (`#412` item B — `bb2b60a0` Science Follow-Up):
/// **Shifted-Window Genuine Invention on Compiled `ValleyFrontier.Wrela` + Paid Self-Collected Trial Loop**!
///
/// Proves that when ALL 12 episodes opening with `8->9->*` at `t=1..3` are REMOVED from the 108-episode
/// anonymous pool (leaving 96 shuffled episodes where `8->9->*` NEVER occurs at `t=1..3`):
/// 1. Shifted prefixes `0->8->9->9` and `9->8->9->9` produce `obs_race_dye = 3 vs 1` at `t=4` with
///    ZERO leaks across ALL 29 `@sensorium` fields on `t=1..3`.
/// 2. M8's `t=1..3` absolute prefix-only baseline FAILS (`0` discovered nodes, loses `H=20` lift -> `+51`).
/// 3. M10's position-invariant relative action-window learner (`P(o_t | a_{t-k..t}, z)`) discovers the
///    causal dye-flush law strictly from shifted `t=2..4` windows AND the generic Bellman/POMDP EVOI
///    planner AUTONOMOUSLY INVENTS & DEPLOYS `[8, 9, 9]` at the NEVER-OBSERVED opening `t=1..3`
///    position (`H=20 = +76` vs `+51`, while voluntarily skipping at `H=4 = +32` vs `+16`)!
/// 4. Paid Self-Collected Trial Loop: starting from ZERO offline episodes, the agent pays its own
///    real `ValleyFrontier.Wrela` mJ/horizon across 24 self-collected trajectories (with ZERO `8->9->*`
///    openings at `t=1..3`, ZERO labels), learns the relative-window law from its own experience, and
///    deploys `[8, 9, 9]` at `t=1..3` (`H=20 = +76`, `H=4 = +32`)!
#[test]
fn step3_shifted_window_genuine_invention_and_paid_self_collection() {
    let valley = CompiledValley::compile();
    let ctrl_c1 = pack_valley_ctrl(false, 26, false, 2, 1, 0, false); // cap=96, feed=8, phase=26
    let ctrl_c2 = pack_valley_ctrl(false, 26, false, 2, 2, 0, false); // cap=240, feed=8, phase=26
    let std_prices = VisiblePriceSpec::valley_default();

    println!("\n================================================================================");
    println!("=== M10 STEP 3: SHIFTED-WINDOW GENUINE INVENTION ON COMPILED ValleyFrontier  ===");
    println!("================================================================================");

    // 1. Verify shifted prefixes `0->8->9->9` and `9->8->9->9` on compiled ValleyFrontier.Wrela:
    //    ZERO leaks across ALL 29 @sensorium fields on t=1..3, exact `obs_race_dye = 3 vs 1` at t=4!
    for (label, seq) in [
        ("0->8->9->9", [(CMD_REST, 0), (CMD_DYE_INJECT, 20), (CMD_GATE_PULSE, 0), (CMD_GATE_PULSE, 0)]),
        ("9->8->9->9", [(CMD_GATE_PULSE, 0), (CMD_DYE_INJECT, 20), (CMD_GATE_PULSE, 0), (CMD_GATE_PULSE, 0)]),
    ] {
        let mut vm1 = valley.spawn_vm();
        let mut vm2 = valley.spawn_vm();
        let mut t4_diffs = Vec::new();
        for (ti, &(cmd, arg)) in seq.iter().enumerate() {
            step_valley_raw(&mut vm1, ctrl_c1, cmd, arg);
            step_valley_raw(&mut vm2, ctrl_c2, cmd, arg);
            let s1 = read_all_sensorium(&vm1);
            let s2 = read_all_sensorium(&vm2);
            let mut diffs = Vec::new();
            for fi in 0..29 {
                if s1[fi] != s2[fi] {
                    diffs.push((ALL_SENSORIUM_FIELDS[fi], s1[fi], s2[fi]));
                }
            }
            if ti < 3 {
                assert!(
                    diffs.is_empty(),
                    "Shifted prefix {label} leaked at t={}: {:?}",
                    ti + 1,
                    diffs
                );
            } else {
                t4_diffs = diffs;
            }
        }
        assert_valley_conservation_laws(&vm1);
        assert_valley_conservation_laws(&vm2);
        println!("  Shifted Prefix [{label}]: t1..t3 leaks=0/29 | t4 diffs={:?}", t4_diffs);
        assert_eq!(t4_diffs.len(), 1);
        assert_eq!(t4_diffs[0], ("obs_race_dye", 3, 1));
    }

    // 2. Build the 108-episode anonymous pool, DROP ONLY the 12 episodes opening `8->9->*`
    //    (action indices [1, 2, *]), leaving exactly 96 episodes, and deterministically shuffle!
    let (full_eps, full_truth) = build_anonymous_dev_pool(&valley, ctrl_c1, ctrl_c2, false);
    assert_eq!(full_eps.len(), 108);
    let mut dropped_pairs: Vec<(ExpEpisode, bool)> = full_eps
        .into_iter()
        .zip(full_truth.into_iter())
        .filter(|(ep, _)| !(ep.actions.len() >= 2 && ep.actions[0] == 1 && ep.actions[1] == 2))
        .collect();
    assert_eq!(
        dropped_pairs.len(),
        96,
        "Dropping ONLY the 12 opening `8->9->*` episodes must leave exactly 96 episodes!"
    );

    // Deterministic Fisher-Yates shuffle (pure integer LCG, zero privileged ordering!)
    let mut lcg: u64 = 0x51AF_7ED9_2026;
    for i in (1..dropped_pairs.len()).rev() {
        lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let j = ((lcg >> 33) as usize) % (i + 1);
        dropped_pairs.swap(i, j);
    }
    let dropped_eps: Vec<ExpEpisode> = dropped_pairs.iter().map(|(e, _)| e.clone()).collect();
    let dropped_truth: Vec<bool> = dropped_pairs.iter().map(|(_, t)| *t).collect();
    assert!(
        dropped_eps.iter().all(|ep| !(ep.actions[0] == 1 && ep.actions[1] == 2)),
        "96-episode pool must contain ZERO episodes opening with 8->9->* at t=1..3!"
    );

    // 3. Confirm M8's `t=1..3` absolute prefix-only baseline FAILS on the 96-episode dropped pool!
    let prefix_only = GenericBellmanEvoiPlanner::learn_unsupervised(&dropped_eps);
    let (pre_h20, pre_a, _) = eval_pair(
        &valley,
        ctrl_c1,
        ctrl_c2,
        20,
        &std_prices,
        &prefix_only,
        PlannerArm::GenericBellmanEvoi,
        false,
    );
    let (pre_h4, pre_4a, _) = eval_pair(
        &valley,
        ctrl_c1,
        ctrl_c2,
        4,
        &std_prices,
        &prefix_only,
        PlannerArm::GenericBellmanEvoi,
        false,
    );
    println!(
        "  M8 Prefix-Only Baseline (96 shuffled eps, 0 opening 8->9->*): disc_nodes={} | H=20 net={:+4} (exp={:?}) | H=4 net={:+4} (exp={:?})",
        prefix_only.report.discovered_channels.len(),
        pre_h20,
        fmt_cmds(&pre_a.explored_actions),
        pre_h4,
        fmt_cmds(&pre_4a.explored_actions)
    );
    assert_eq!(
        prefix_only.report.discovered_channels.len(),
        0,
        "M8 prefix-only baseline must find 0 informative t=1..3 nodes when opening 8->9->* is dropped!"
    );
    assert_eq!(pre_h20, 51, "M8 prefix-only baseline must collapse to BlindOptimal (+51) at H=20!");
    assert!(pre_a.explored_actions.is_empty());

    // 4. M10 Position-Invariant Relative Action-Window Learner (`P(o_t | a_{t-k..t}, z)`) on the
    //    EXACT SAME 96 shuffled anonymous episodes (ZERO opening `8->9->*`, ZERO labels!):
    let rel_planner = GenericBellmanEvoiPlanner::learn_unsupervised_relative_window(&dropped_eps);
    let mut conf_n = 0usize;
    let mut match_d = 0usize;
    for (&pz, &tr) in rel_planner.train_assignments.iter().zip(dropped_truth.iter()) {
        if pz < 2 {
            conf_n += 1;
            if (pz == 1) == tr {
                match_d += 1;
            }
        }
    }
    let rel_purity = match_d.max(conf_n - match_d);

    let (rel_h20, rel_20a, rel_20b) = eval_pair(
        &valley,
        ctrl_c1,
        ctrl_c2,
        20,
        &std_prices,
        &rel_planner,
        PlannerArm::GenericBellmanEvoi,
        false,
    );
    let (rel_h4, rel_4a, _) = eval_pair(
        &valley,
        ctrl_c1,
        ctrl_c2,
        4,
        &std_prices,
        &rel_planner,
        PlannerArm::GenericBellmanEvoi,
        false,
    );
    let high_price = VisiblePriceSpec {
        price_per_mj: 4,
        base_cost_mj: [1, 2, 2],
        extra_cost_g: [0, 24, 0],
    };
    let (rel_hp, rel_hpa, _) = eval_pair(
        &valley,
        ctrl_c1,
        ctrl_c2,
        20,
        &high_price,
        &rel_planner,
        PlannerArm::GenericBellmanEvoi,
        false,
    );
    let nogain_prices = VisiblePriceSpec {
        price_per_mj: 9,
        base_cost_mj: [1, 2, 2],
        extra_cost_g: [0, 0, 0],
    };
    let (rel_ng, rel_nga, _) = eval_pair(
        &valley,
        ctrl_c1,
        ctrl_c2,
        20,
        &nogain_prices,
        &rel_planner,
        PlannerArm::GenericBellmanEvoi,
        false,
    );

    println!(
        "  M10 Relative-Window Learner (SAME 96 shuffled eps, 0 opening 8->9->*): purity={}/{} | disc_nodes={:?} | H=20 net={:+4} (INVENTED exp={:?}, k={}/{}) | H=4 net={:+4} (exp={:?}) | HighPrice={:+4} (exp={:?}) | NoGain={:+4} (exp={:?})",
        rel_purity,
        conf_n,
        rel_planner.report.discovered_channels,
        rel_h20,
        fmt_cmds(&rel_20a.explored_actions),
        rel_20a.commit_count,
        rel_20b.commit_count,
        rel_h4,
        fmt_cmds(&rel_4a.explored_actions),
        rel_hp,
        fmt_cmds(&rel_hpa.explored_actions),
        rel_ng,
        fmt_cmds(&rel_nga.explored_actions),
    );
    assert_eq!(rel_purity, conf_n, "Relative-window Soft-EM must maintain 100% purity!");
    assert!(
        !rel_planner.report.discovered_channels.is_empty(),
        "Relative-window learner must discover `obs_race_dye` from shifted t=2..4 windows!"
    );
    for &(_node, _a, ch, mi_q12) in &rel_planner.report.discovered_channels {
        assert_eq!(ch, 8, "Discovered channel must be unnamed ch=8 (obs_race_dye)!");
        assert!(mi_q12 >= 2800, "Discovered shifted-window MI must be strongly informative (got {mi_q12})!");
    }
    let rel_cmds = fmt_cmds(&rel_20a.explored_actions);
    assert_eq!(
        rel_cmds,
        vec![8, 9, 9],
        "Relative-window planner must AUTONOMOUSLY INVENT & DEPLOY [8, 9, 9] at never-seen t=1..3 (got {:?})!",
        rel_cmds
    );
    assert_eq!(rel_h20, 76, "Shifted-window invention must achieve exact +76 at H=20 (vs prefix-only +51)!");
    assert!(rel_h20 > pre_h20, "Relative-window learner must strictly beat M8 prefix-only baseline!");
    assert!(rel_4a.explored_actions.is_empty(), "Relative-window planner must still voluntarily skip at H=4!");
    assert_eq!(rel_h4, 32);
    assert!(rel_hpa.explored_actions.is_empty() && rel_hp == 51, "High-price fixed-H=20 control must skip!");
    assert!(rel_nga.explored_actions.is_empty(), "No-gain fixed-H=20 control must skip!");

    // 5. PAID SELF-COLLECTED TRIAL LOOP (ZERO offline dataset; agent pays its own real mJ/horizon
    //    on compiled ValleyFrontier.Wrela across 24 self-collected T=20 trials with ZERO `8->9->*`
    //    at t=1..3, learns via `learn_unsupervised_relative_window`, then deploys on fresh episodes!)
    let mut self_eps = Vec::with_capacity(24);
    let mut total_self_paid_mj: i64 = 0;
    let mut total_self_net: i64 = 0;
    let mut self_rng: u64 = 0x5E1F_C011_EC71;
    // 12 deterministic non-89*-opening exploratory schedules (all length 20), each experienced
    // anonymously once per environment context (24 paid self-collected trials, shuffled!).
    let mut schedules: Vec<Vec<usize>> = Vec::with_capacity(12);
    for s_idx in 0..12usize {
        let mut seq = Vec::with_capacity(20);
        // Generate opening 3 actions strictly avoiding `8->9->*` (`[1, 2, *]`) at t=1..3!
        // Include shifted unconfounded exploratory prefixes (`9->8->9`, `9->9->8`, `0->8->9`)
        // plus LCG-sampled non-89* prefixes, paired with sustained/short commitment tails!
        let (a0, a1, a2) = match s_idx {
            0 => (2usize, 1usize, 2usize), // 9->8->9->9 (shifted t=2..4)
            1 => (2usize, 2usize, 1usize), // 9->9->8->9->9 (shifted t=3..5)
            2 => (0usize, 1usize, 2usize), // 0->8->9->9 (shifted t=2..4)
            3 => (0usize, 0usize, 1usize), // 0->0->8->9->9 (shifted t=3..5)
            _ => loop {
                self_rng = self_rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let x0 = ((self_rng >> 33) as usize) % 3;
                self_rng = self_rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let x1 = ((self_rng >> 33) as usize) % 3;
                self_rng = self_rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let x2 = ((self_rng >> 33) as usize) % 3;
                if !(x0 == 1 && x1 == 2) {
                    break (x0, x1, x2);
                }
            },
        };
        seq.push(a0);
        seq.push(a1);
        seq.push(a2);
        // Balanced commitment probe tails: first 6 sustained (`2` x 17), last 6 short (`2` x 4 + `0` x 13)
        if s_idx < 6 {
            seq.extend(std::iter::repeat(2usize).take(17));
        } else {
            seq.extend(std::iter::repeat(2usize).take(4));
            seq.extend(std::iter::repeat(0usize).take(13));
        }
        schedules.push(seq);
    }
    for seq in &schedules {
        for &ctrl in &[ctrl_c1, ctrl_c2] {
            let ep = record_anonymous_episode(&valley, ctrl, seq, false);
            for (&a, ob) in ep.actions.iter().zip(ep.obs.iter()) {
                total_self_paid_mj += ob.paid_mj as i64;
                total_self_net += std_prices.step_net_payoff(ob.yield_g, a) as i64;
            }
            self_eps.push(ep);
        }
    }
    // Shuffle the 24 paid self-collected episodes anonymously
    for i in (1..self_eps.len()).rev() {
        self_rng = self_rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let j = ((self_rng >> 33) as usize) % (i + 1);
        self_eps.swap(i, j);
    }
    assert!(self_eps.iter().all(|ep| !(ep.actions[0] == 1 && ep.actions[1] == 2)));

    let self_prefix = GenericBellmanEvoiPlanner::learn_unsupervised(&self_eps);
    let self_rel = GenericBellmanEvoiPlanner::learn_unsupervised_relative_window(&self_eps);
    let (sp_h20, _, _) = eval_pair(
        &valley, ctrl_c1, ctrl_c2, 20, &std_prices, &self_prefix, PlannerArm::GenericBellmanEvoi, false,
    );
    let (sr_h20, sr_20a, sr_20b) = eval_pair(
        &valley, ctrl_c1, ctrl_c2, 20, &std_prices, &self_rel, PlannerArm::GenericBellmanEvoi, false,
    );
    let (sr_h4, sr_4a, _) = eval_pair(
        &valley, ctrl_c1, ctrl_c2, 4, &std_prices, &self_rel, PlannerArm::GenericBellmanEvoi, false,
    );
    println!(
        "  Paid Self-Collected Loop (24 paid trials, total_paid={} mJ, train_net={:+}): PrefixOnly H=20={:+4} | RelWindow H=20={:+4} (INVENTED exp={:?}, k={}/{}) | H=4={:+4} (exp={:?})",
        total_self_paid_mj,
        total_self_net,
        sp_h20,
        sr_h20,
        fmt_cmds(&sr_20a.explored_actions),
        sr_20a.commit_count,
        sr_20b.commit_count,
        sr_h4,
        fmt_cmds(&sr_4a.explored_actions),
    );
    assert!(total_self_paid_mj > 0);
    assert_eq!(sp_h20, 51, "Self-collected prefix-only baseline must stay at +51!");
    assert_eq!(fmt_cmds(&sr_20a.explored_actions), vec![8, 9, 9]);
    assert_eq!(sr_h20, 76, "Paid self-collected relative-window learner must achieve +76 at H=20!");
    assert!(sr_4a.explored_actions.is_empty() && sr_h4 == 32, "Paid self-collected learner must skip at H=4!");
}

/// M12 Unified Loop A <-> Loop B Proof (`#448` item 1 & 3a):
/// Runs the **EXACT SAME** 23-primitive domain-agnostic `CoreOp` kit + fuel-metered
/// `ConjectureState` VM + unified `KBank` owned directly by `AgentMindV2` (`BlanketEnforcedResident`
/// / `RealMindDialogueResident`) + Sleep `ParAD` BPTT distillation + `WMIND01` persistence on REAL
/// COMPILED `cartridges/showcase/ValleyFrontier.Wrela` (96-episode dropped-prefix shifted-window
/// invention, H=20 vs H=4, fixed-H high-price / occluded / no-gain / broken-analogy / yoked /
/// causal-belief-vs-sham controls, AND paid self-collected trial loop)!
#[test]
fn m12_unified_agent_mind_v2_valley_conjectures_kbank_and_controls() {
    println!("\n================================================================================");
    println!("=== M12 UNIFIED AgentMindV2 CoreOp + KBank ON COMPILED ValleyFrontier.Wrela  ===");
    println!("================================================================================");

    let valley = CompiledValley::compile();
    let ctrl_c1 = pack_valley_ctrl(false, 26, false, 2, 1, 0, false); // cap=96, feed=8, phase=26
    let ctrl_c2 = pack_valley_ctrl(false, 26, false, 2, 2, 0, false); // cap=240, feed=8, phase=26
    let std_prices = VisiblePriceSpec::valley_default();

    // Build 96-episode shifted-window pool with ZERO opening `8->9->*` at t=1..3!
    let (full_eps, _) = build_anonymous_dev_pool(&valley, ctrl_c1, ctrl_c2, false);
    let mut dropped_eps: Vec<ExpEpisode> = full_eps
        .into_iter()
        .filter(|ep| !(ep.actions.len() >= 2 && ep.actions[0] == 1 && ep.actions[1] == 2))
        .collect();
    assert_eq!(dropped_eps.len(), 96);
    let mut lcg: u64 = 0x51AF_7ED9_2026;
    for i in (1..dropped_eps.len()).rev() {
        lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let j = ((lcg >> 33) as usize) % (i + 1);
        dropped_eps.swap(i, j);
    }

    // 1. Unified `AgentMindV2` (`RealMindDialogueResident`) discovers physical hidden-variable
    //    `CoreOp` law + experiment policy from the 96 shifted-window episodes directly into its
    //    private `KBank`, logging competing hypotheses & falsifying counterexamples!
    let mut resident = RealMindDialogueResident::new(701, 0x7A11_E701);
    let prefix_only_mind = {
        let mut m = BlanketEnforcedResident::new(702, MindConfig::default_verified(0x7A11_E702), 10_000_000_000);
        discover_valley_conjectures_into_kbank(&mut m, &dropped_eps, std_prices, false)
    };
    let unified = discover_valley_conjectures_into_kbank(
        &mut resident.mind,
        &dropped_eps,
        std_prices,
        true,
    );

    assert!(unified.law_concept_id.is_some(), "Unified AgentMindV2 must compile CoreOp CausalPhysicalLaw into KBank!");
    assert!(unified.policy_concept_id.is_some(), "Unified AgentMindV2 must compile CoreOp ExperimentPolicy into KBank!");
    assert_eq!(unified.discovered_channel, Some(8));
    assert_eq!(unified.discovered_protocol, vec![1, 2, 2]);
    assert!(unified.law_accuracy_q12 >= 3600, "Compiled CoreOp physical law must score >= 88% via fuel-metered VM (got {})", unified.law_accuracy_q12);
    assert!(unified.competing_hypotheses_logged >= 4);
    assert!(unified.counterexamples_logged >= 4);
    assert!(unified.distilled_replay_episodes >= 6);

    // Distill into AgentMindV2's OWN 3.25M SSM+MoE backbone via Sleep ParAD BPTT!
    let sleep_rep = resident.mind.sleep_bptt_epoch(4, 16, 64);
    assert!(sleep_rep.episodes_replayed > 0);

    // Verify cold WMIND01 CRC32 round-trip preserves ALL ValleyFrontier CoreOp laws,
    // competing hypotheses, AND counterexamples inside `b"KBNK"`!
    let wmind_bytes = resident.save_wmind_bytes("valley_unified_m12");
    let (reloaded, rname) = RealMindDialogueResident::load_wmind_bytes(&wmind_bytes).expect("WMIND01 reload");
    assert_eq!(rname, "valley_unified_m12");
    assert_eq!(reloaded.mind.state_hash(), resident.mind.state_hash());
    assert_eq!(reloaded.kbank(), resident.kbank());
    assert!(reloaded
        .kbank()
        .concepts
        .iter()
        .any(|c| c.source_domain == ConjectureDomain::CausalPhysicalLaw.to_u8()));
    assert!(reloaded
        .kbank()
        .concepts
        .iter()
        .any(|c| c.source_domain == ConjectureDomain::ExperimentPolicy.to_u8()));
    assert!(reloaded.kbank().competing_hypothesis_count() >= 4);
    assert!(reloaded.kbank().counterexample_count() >= 4);

    // Verify compiled CoreOp physical law executes live through the fuel-metered ConjectureState VM
    // on fresh compiled ValleyFrontier.Wrela sensor readouts (C1 vs C2)!
    let probe_seq = vec![1usize, 2, 2];
    let ep_c1 = record_anonymous_episode(&valley, ctrl_c1, &probe_seq, false);
    let ep_c2 = record_anonymous_episode(&valley, ctrl_c2, &probe_seq, false);
    let (z_c1, fuel1) = unified
        .eval_compiled_law_on_obs(&reloaded.mind, &ep_c1.obs[2], 2)
        .expect("eval compiled law on C1");
    let (z_c2, fuel2) = unified
        .eval_compiled_law_on_obs(&reloaded.mind, &ep_c2.obs[2], 2)
        .expect("eval compiled law on C2");
    assert_ne!(z_c1, z_c2, "Compiled CoreOp physical law in KBank must separate C1 vs C2 via fuel-metered VM!");
    assert!(fuel1 > 0 && fuel2 > 0);

    // Evaluate H=20 vs H=4 + ALL fixed-H=20 controls via the unified engine!
    let (pre_h20, _, _) = eval_pair(&valley, ctrl_c1, ctrl_c2, 20, &std_prices, &prefix_only_mind.planner, PlannerArm::GenericBellmanEvoi, false);
    let (rel_h20, r20a, r20b) = eval_pair(&valley, ctrl_c1, ctrl_c2, 20, &std_prices, &unified.planner, PlannerArm::GenericBellmanEvoi, false);
    let (rel_h4, r4a, _) = eval_pair(&valley, ctrl_c1, ctrl_c2, 4, &std_prices, &unified.planner, PlannerArm::GenericBellmanEvoi, false);

    // Fixed-H=20 High Price
    let high_price = VisiblePriceSpec { price_per_mj: 4, base_cost_mj: [1, 2, 2], extra_cost_g: [0, 24, 0] };
    let (hp_h20, hpa, _) = eval_pair(&valley, ctrl_c1, ctrl_c2, 20, &high_price, &unified.planner, PlannerArm::GenericBellmanEvoi, false);

    // Fixed-H=20 No-Gain
    let nogain_prices = VisiblePriceSpec { price_per_mj: 9, base_cost_mj: [1, 2, 2], extra_cost_g: [0, 0, 0] };
    let (_, nga, _) = eval_pair(&valley, ctrl_c1, ctrl_c2, 20, &nogain_prices, &unified.planner, PlannerArm::GenericBellmanEvoi, false);

    // Fixed-H=20 Occluded Sensor (re-learned on occluded pool through unified engine!)
    let (occ_eps, _) = build_anonymous_dev_pool(&valley, ctrl_c1, ctrl_c2, true);
    let mut occ_mind = BlanketEnforcedResident::new(703, MindConfig::default_verified(0x7A11_E703), 10_000_000_000);
    let occ_eng = discover_valley_conjectures_into_kbank(&mut occ_mind, &occ_eps, std_prices, true);
    let (occ_h20, occa, _) = eval_pair(&valley, ctrl_c1, ctrl_c2, 20, &std_prices, &occ_eng.planner, PlannerArm::GenericBellmanEvoi, true);

    // Causal Belief Swap vs Equal-Width Sham Control!
    let mut b_c1 = unified.initial_belief();
    for (ti, &a) in [1usize, 2, 2].iter().enumerate() {
        b_c1 = unified.update_belief(&b_c1, a, &ep_c1.obs[ti]);
    }
    let mut b_sham = b_c1;
    b_sham.sham_reg ^= 0x5A5A;
    let mut b_swapped = b_c1;
    b_swapped.belief_q12.swap(0, 1);
    let d_orig = unified.decide_tick(&b_c1, 17, std_prices);
    let d_sham = unified.decide_tick(&b_sham, 17, std_prices);
    let d_swap = unified.decide_tick(&b_swapped, 17, std_prices);
    assert_eq!(d_orig, d_sham, "Equal-width sham_reg flip must NOT change commitment decision!");
    assert_ne!(d_orig, d_swap, "Causal belief swap must flip commitment decision!");

    println!(
        "  Unified AgentMindV2 ValleyFrontier: law_ops={:?} (vm_acc={:.1}%, C1->z={} C2->z={}, fuel={}) | KBank(concepts={}, competing_hyp={}, counterexamples={}) | SleepDistill(replayed={}) | WMIND01=BIT-EXACT",
        unified.winning_law_ops,
        (unified.law_accuracy_q12 as f64 / 4096.0) * 100.0,
        z_c1,
        z_c2,
        fuel1,
        reloaded.kbank().active_concepts(),
        reloaded.kbank().competing_hypothesis_count(),
        reloaded.kbank().counterexample_count(),
        sleep_rep.episodes_replayed,
    );
    println!(
        "  Payoffs & Controls: PrefixOnly H=20={:+4} | Unified RelWindow H=20={:+4} (INVENTED {:?}, k={}/{}) | H=4={:+4} (exp={:?}) | HighPrice={:+4} (exp={:?}) | Occluded={:+4} (exp={:?}) | NoGain(exp={:?}) | CausalBeliefSwap!=Sham=VERIFIED",
        pre_h20,
        rel_h20,
        fmt_cmds(&r20a.explored_actions),
        r20a.commit_count,
        r20b.commit_count,
        rel_h4,
        fmt_cmds(&r4a.explored_actions),
        hp_h20,
        fmt_cmds(&hpa.explored_actions),
        occ_h20,
        fmt_cmds(&occa.explored_actions),
        fmt_cmds(&nga.explored_actions),
    );
    assert_eq!(pre_h20, 51);
    assert_eq!(rel_h20, 76);
    assert_eq!(fmt_cmds(&r20a.explored_actions), vec![8, 9, 9]);
    assert_eq!(rel_h4, 32);
    assert!(r4a.explored_actions.is_empty());
    assert!(hpa.explored_actions.is_empty() && hp_h20 == 51);
    assert!(occa.explored_actions.is_empty() && occ_h20 == 51);
    assert!(nga.explored_actions.is_empty());
}
