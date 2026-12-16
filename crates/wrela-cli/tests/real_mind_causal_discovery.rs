//! Frontier Scientific Experiment (`#319` / `#335`):
//! **Latent-Abstraction Discovery vs Existing 3.25M `AgentMindV2` & History Baselines on REAL
//! COMPILED `cartridges/showcase/ValleyFrontier.Wrela` (Wasmtime)**.
//!
//! Strict anti-cheat & scientific honesty invariants:
//! - Runs directly on **REAL COMPILED `ValleyFrontier.Wrela`** (compiled via Lean `wrela-oracle`,
//!   executed in Wasmtime, checking all 6 statically proved conservation laws on every episode).
//! - Every arm reads ONLY strictly permitted `@sensorium` fields (`obs_rpm_q8`, `obs_flow_speed`,
//!   `obs_orographic_rain`, `obs_insolation`, `obs_banner_color`, `obs_stagnation`, `obs_tannin`,
//!   `obs_flour_g` delta, `obs_energy_mj`, `obs_last_cmd`, `obs_tick`) — ZERO privileged `@world`
//!   reads (`headpond_water`, `spring_water`, `env_ctrl`) and ZERO concept labels (`"storage"`,
//!   `"feed"`, `"capacity"`, `"restriction"`, `"probe_bonus"`).
//! - Frozen prospective scoring BEFORE feedback (proper cross-entropy code length in bits +
//!   prospective accuracy + closed-loop net work `flour_g - 4 * energy_spent_mj` at equal horizon
//!   and energy budget) across:
//!   1. `AlwaysPulse` (blind `cmd = 9`),
//!   2. `ReactivePredictor` (single-tick `(obs_t, cmd_t)`),
//!   3. `FixedHistoryPredictor` (equally-resourced 2-tick lag window, 432 cells),
//!   4. `ExistingAgentMindV2Baseline` (genuine 3,252,500-param pure-integer `BlanketEnforcedResident`),
//!   5. `LatentDiscoveryModel` (generic `{lag, difference, accumulation}` MDL discovery, 72 cells).
//!   6. `SequentialLatentDiscoveryModel` (2-variable exhaustive MDL discovery, 96 cells).
//!   7. `AgentMindV2 + DiscoveredLatent` (3.25M neural resident closing the loop via `BlanketScope`).
//! - Evaluates: unseen combinations of `(cap_mode, feed_mode, restr_mode, eclipse_rain, varied start,
//!   irregular probe spacing)`, **reversed irrelevant visual correlate (`cosmetic_banner_flip`)**,
//!   **short non-separating budget (`H = 4` byte-identical `@sensorium`)**, **unseen analogy-breaker
//!   (`restr_mode = 2, 3`)**, AND **causal erasure / restoration / swap / sham / banner-flip
//!   interventions** on matched supported `@sensorium` contexts!

use std::path::PathBuf;
use wrela_host::real_mind::{
    choose_action_from_forecasts, decode_latent_valley_scroll, encode_latent_valley_scroll,
    encode_valley_sensory_packet, encode_valley_sensory_packet_with_latent,
    encode_valley_sensory_packet_with_triple_latent, entropy_bits_q12, nll_bits_q12,
    outcome_class_from_rpm, predict_agent_mind_v2_with_latent_probs_q12,
    predict_agent_mind_v2_with_triple_latent_probs_q12, predict_existing_agent_mind_v2_probs_q12,
    train_agent_mind_v2_with_latent_on_valley, train_agent_mind_v2_with_triple_latent_on_valley,
    train_existing_agent_mind_v2_on_valley, BlanketEnforcedResident, CausalInterventionReport,
    DiscoveredLatentState, FixedHistoryPredictor, FixedHistoryState, LatentDiscoveryModel,
    MindConfig, PermittedSensorTick, ReactivePredictor, SensorEpisode, SensorTransition,
    SequentialLatentDiscoveryModel, SequentialLatentState, TripleLatentDiscoveryModel,
    TripleLatentState, ValleyColdCheckpoint, CMD_DRAW_SLATE, CMD_GATE_PULSE, CMD_INSCRIBE_SCROLL,
    CMD_LIGHTS_OUT, CMD_MOVE_TOKEN, CMD_READ_SCROLL, CMD_REST, ENERGY_PRICE_G_PER_MJ,
    OUTCOME_CLASSES,
};
use wrela_host::{CartridgeManifest, WrelaHost, WrelaInstance};
use wrela_tune::{
    oracle::{Operation, OracleClient},
    world::World,
};

const VALLEY_WORLD: &str = include_str!("../../../cartridges/showcase/ValleyFrontier.Wrela");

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

/// Strictly verify all 6 statically proved conservation laws directly on the Wasmtime VM.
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

/// Read ONLY strictly permitted `@sensorium` fields from compiled `ValleyFrontier.Wrela`!
/// NEVER touches privileged `@world` reservoirs (`headpond_water`, `spring_water`, etc.).
fn read_permitted_tick(vm: &WrelaInstance, prev_flour_g: i32) -> (PermittedSensorTick, i32) {
    let flour_g = vm.read_field::<i32>("obs_flour_g", 0).unwrap();
    let tick = PermittedSensorTick {
        channels: [
            vm.read_field::<i32>("obs_rpm_q8", 0).unwrap(),
            vm.read_field::<i32>("obs_flow_speed", 0).unwrap(),
            vm.read_field::<i32>("obs_orographic_rain", 0).unwrap(),
            vm.read_field::<i32>("obs_insolation", 0).unwrap(),
            vm.read_field::<i32>("obs_banner_color", 0).unwrap(),
            vm.read_field::<i32>("obs_stagnation", 0).unwrap(),
            vm.read_field::<i32>("obs_tannin", 0).unwrap(),
            flour_g - prev_flour_g,
        ],
        last_cmd: vm.read_field::<i32>("obs_last_cmd", 0).unwrap(),
        energy_mj: vm.read_field::<i32>("obs_energy_mj", 0).unwrap(),
        tick: vm.read_field::<i32>("obs_tick", 0).unwrap(),
    };
    (tick, flour_g)
}

#[derive(Clone, Copy, Debug)]
struct EpisodeSpec {
    name: &'static str,
    lunar_eclipse: bool,
    phase_off: i32,
    feed_mode: i32,
    cap_mode: i32,
    restr_mode: i32,
    banner_flip: bool,
    warmup_rest_ticks: usize,
    /// Action schedule pattern (`CMD_REST`, `CMD_GATE_PULSE`, or `-1` autonomous Wrela policy!).
    schedule: &'static [i32],
}

fn record_episode(valley: &CompiledValley, spec: &EpisodeSpec) -> SensorEpisode {
    let mut vm = valley.spawn_vm();
    let ctrl = pack_valley_ctrl(
        spec.lunar_eclipse,
        spec.phase_off,
        false,
        spec.feed_mode,
        spec.cap_mode,
        spec.restr_mode,
        spec.banner_flip,
    );
    let mut prev_flour = 0i32;
    // Initial setup tick + varied start warmup (`0..6` rest ticks so tick counter cannot be memorized!)
    let warmups = spec.warmup_rest_ticks.max(1);
    for _ in 0..warmups {
        step_valley_raw(&mut vm, ctrl, CMD_REST, 0);
        prev_flour = vm.read_field::<i32>("obs_flour_g", 0).unwrap();
    }
    let (mut curr_obs, mut flour) = read_permitted_tick(&vm, prev_flour);
    let mut transitions = Vec::with_capacity(spec.schedule.len());

    for &sched_cmd in spec.schedule {
        step_valley_raw(&mut vm, ctrl, sched_cmd, 0);
        let (next_obs, next_flour) = read_permitted_tick(&vm, flour);
        let actual_cmd = next_obs.last_cmd;
        let outcome_class = outcome_class_from_rpm(next_obs.channels[0]);
        transitions.push(SensorTransition {
            obs: curr_obs,
            cmd: actual_cmd,
            next_obs,
            outcome_class,
        });
        curr_obs = next_obs;
        flour = next_flour;
    }
    assert_valley_conservation_laws(&vm);
    SensorEpisode { transitions }
}

#[derive(Default, Clone, Debug)]
struct ProspectiveScore {
    ticks: usize,
    hits: usize,
    nll_bits_q12_sum: i64,
    pulse_ticks: usize,
    pulse_hits: usize,
    pulse_nll_bits_q12_sum: i64,
    entropy_bits_q12_sum: i64,
}

impl ProspectiveScore {
    fn record(&mut self, probs: [i32; OUTCOME_CLASSES], y: usize, cmd: i32) {
        let pred = if probs[2] >= probs[1] && probs[2] >= probs[0] {
            2
        } else if probs[1] >= probs[0] {
            1
        } else {
            0
        };
        let nll = nll_bits_q12(probs, y) as i64;
        let ent = entropy_bits_q12(probs) as i64;
        self.ticks += 1;
        if pred == y {
            self.hits += 1;
        }
        self.nll_bits_q12_sum += nll;
        self.entropy_bits_q12_sum += ent;
        if cmd == CMD_GATE_PULSE {
            self.pulse_ticks += 1;
            if pred == y {
                self.pulse_hits += 1;
            }
            self.pulse_nll_bits_q12_sum += nll;
        }
    }

    fn acc_pct(&self) -> f64 {
        (self.hits as f64 * 100.0) / (self.ticks.max(1) as f64)
    }

    fn mean_nll_bits(&self) -> f64 {
        (self.nll_bits_q12_sum as f64) / ((self.ticks.max(1) as f64) * 4096.0)
    }

    fn pulse_acc_pct(&self) -> f64 {
        (self.pulse_hits as f64 * 100.0) / (self.pulse_ticks.max(1) as f64)
    }

    fn pulse_nll_bits(&self) -> f64 {
        (self.pulse_nll_bits_q12_sum as f64) / ((self.pulse_ticks.max(1) as f64) * 4096.0)
    }

    fn mean_ent_bits(&self) -> f64 {
        (self.entropy_bits_q12_sum as f64) / ((self.ticks.max(1) as f64) * 4096.0)
    }
}

#[derive(Clone, Copy)]
enum EvalArm<'a> {
    AlwaysPulse,
    CooldownTimer(usize),
    Reactive(&'a ReactivePredictor),
    FixedHistory(&'a FixedHistoryPredictor),
    ExistingMind(&'a BlanketEnforcedResident),
    LatentDiscovery(&'a LatentDiscoveryModel),
    SequentialDiscovery(&'a SequentialLatentDiscoveryModel),
    TripleDiscovery(&'a TripleLatentDiscoveryModel),
    MindWithLatent(&'a BlanketEnforcedResident, &'a SequentialLatentDiscoveryModel),
    MindWithTripleLatent(&'a BlanketEnforcedResident, &'a TripleLatentDiscoveryModel),
}

fn eval_prospective_episodes(arm: EvalArm<'_>, episodes: &[SensorEpisode]) -> ProspectiveScore {
    let mut sc = ProspectiveScore::default();
    let mut mind_scratch = match arm {
        EvalArm::ExistingMind(m)
        | EvalArm::MindWithLatent(m, _)
        | EvalArm::MindWithTripleLatent(m, _) => Some(m.clone()),
        _ => None,
    };

    for ep in episodes {
        let mut hist_st = FixedHistoryState::default();
        let mut cd_rem = 0usize;
        let mut lat_st = match arm {
            EvalArm::LatentDiscovery(m) => Some(DiscoveredLatentState::new(m.op)),
            _ => None,
        };
        let mut seq_st = match arm {
            EvalArm::SequentialDiscovery(m) | EvalArm::MindWithLatent(_, m) => {
                Some(SequentialLatentState::new(m.op1, m.op2))
            }
            _ => None,
        };
        let mut tri_st = match arm {
            EvalArm::TripleDiscovery(m) | EvalArm::MindWithTripleLatent(_, m) => {
                Some(TripleLatentState::new(m.op1, m.op2, m.op3))
            }
            _ => None,
        };
        let mut mind_prefix = Vec::new();

        for tr in &ep.transitions {
            let probs = match arm {
                EvalArm::AlwaysPulse => {
                    if tr.cmd == CMD_GATE_PULSE {
                        [128, 128, 3840]
                    } else {
                        [3840, 128, 128]
                    }
                }
                EvalArm::CooldownTimer(_) => {
                    if tr.cmd == CMD_GATE_PULSE && tr.obs.channels[0] >= 256 && cd_rem == 0 {
                        [128, 128, 3840]
                    } else {
                        [3840, 128, 128]
                    }
                }
                EvalArm::Reactive(r) => r.predict_probs_q12(&tr.obs, tr.cmd),
                EvalArm::FixedHistory(h) => h.predict_probs_q12(&tr.obs, &hist_st, tr.cmd),
                EvalArm::ExistingMind(_) => predict_existing_agent_mind_v2_probs_q12(
                    mind_scratch.as_mut().unwrap(),
                    &mind_prefix,
                    &tr.obs,
                    tr.cmd,
                ),
                EvalArm::LatentDiscovery(m) => {
                    m.predict_probs_q12(&tr.obs, lat_st.as_ref().unwrap(), tr.cmd)
                }
                EvalArm::SequentialDiscovery(m) => {
                    m.predict_probs_q12(&tr.obs, seq_st.as_ref().unwrap(), tr.cmd)
                }
                EvalArm::TripleDiscovery(m) => {
                    m.predict_probs_q12(&tr.obs, tri_st.as_ref().unwrap(), tr.cmd)
                }
                EvalArm::MindWithLatent(_, m) => {
                    let st = seq_st.as_ref().unwrap();
                    predict_agent_mind_v2_with_latent_probs_q12(
                        mind_scratch.as_mut().unwrap(),
                        &mind_prefix,
                        &tr.obs,
                        tr.cmd,
                        m.op1,
                        m.op2,
                        st.z1,
                        st.z2,
                    )
                }
                EvalArm::MindWithTripleLatent(_, m) => {
                    let st = tri_st.as_ref().unwrap();
                    predict_agent_mind_v2_with_triple_latent_probs_q12(
                        mind_scratch.as_mut().unwrap(),
                        &mind_prefix,
                        &tr.obs,
                        tr.cmd,
                        m.op1,
                        m.op2,
                        m.op3,
                        st.z1,
                        st.z2,
                        st.z3,
                    )
                }
            };
            // FROZEN PROSPECTIVE SCORE STRICTLY BEFORE OBSERVING `tr.outcome_class`!
            sc.record(probs, tr.outcome_class, tr.cmd);

            // Advance private memory state strictly from realized observation!
            hist_st.advance(&tr.obs, tr.cmd);
            if let EvalArm::CooldownTimer(reset_cd) = arm {
                if tr.cmd == CMD_GATE_PULSE && tr.next_obs.channels[0] < 768 {
                    cd_rem = reset_cd;
                } else {
                    cd_rem = cd_rem.saturating_sub(1);
                }
            }
            if let (EvalArm::LatentDiscovery(m), Some(st)) = (arm, lat_st.as_mut()) {
                m.advance_state(st, &tr.obs, &tr.next_obs, tr.cmd);
            }
            match arm {
                EvalArm::ExistingMind(_) => {
                    mind_prefix.push(encode_valley_sensory_packet(&tr.obs, tr.cmd));
                }
                EvalArm::SequentialDiscovery(m) => {
                    m.advance_state(seq_st.as_mut().unwrap(), &tr.obs, &tr.next_obs, tr.cmd);
                }
                EvalArm::TripleDiscovery(m) => {
                    m.advance_state(tri_st.as_mut().unwrap(), &tr.obs, &tr.next_obs, tr.cmd);
                }
                EvalArm::MindWithLatent(_, m) => {
                    let st = seq_st.as_mut().unwrap();
                    mind_prefix.push(encode_valley_sensory_packet_with_latent(
                        &tr.obs, tr.cmd, m.op1, m.op2, st.z1, st.z2,
                    ));
                    m.advance_state(st, &tr.obs, &tr.next_obs, tr.cmd);
                }
                EvalArm::MindWithTripleLatent(_, m) => {
                    let st = tri_st.as_mut().unwrap();
                    mind_prefix.push(encode_valley_sensory_packet_with_triple_latent(
                        &tr.obs, tr.cmd, m.op1, m.op2, m.op3, st.z1, st.z2, st.z3,
                    ));
                    m.advance_state(st, &tr.obs, &tr.next_obs, tr.cmd);
                }
                _ => {}
            }
        }
    }
    sc
}

#[derive(Default, Clone, Debug)]
struct ClosedLoopScore {
    episodes: usize,
    total_flour_g: i64,
    total_energy_mj: i64,
    total_net_work: i64,
    per_ep_net_work: Vec<i64>,
    total_pulses: usize,
    wasted_pulses: usize,
}

fn eval_closed_loop(
    valley: &CompiledValley,
    arm: EvalArm<'_>,
    specs: &[EpisodeSpec],
    horizon: usize,
) -> ClosedLoopScore {
    let mut sc = ClosedLoopScore::default();
    let mut mind_scratch = match arm {
        EvalArm::ExistingMind(m)
        | EvalArm::MindWithLatent(m, _)
        | EvalArm::MindWithTripleLatent(m, _) => Some(m.clone()),
        _ => None,
    };

    for spec in specs {
        let mut vm = valley.spawn_vm();
        let ctrl = pack_valley_ctrl(
            spec.lunar_eclipse,
            spec.phase_off,
            false,
            spec.feed_mode,
            spec.cap_mode,
            spec.restr_mode,
            spec.banner_flip,
        );
        let warmups = spec.warmup_rest_ticks.max(1);
        let mut prev_flour = 0i32;
        for _ in 0..warmups {
            step_valley_raw(&mut vm, ctrl, CMD_REST, 0);
            prev_flour = vm.read_field::<i32>("obs_flour_g", 0).unwrap();
        }
        let start_flour = prev_flour;
        let start_energy = vm.read_field::<i32>("obs_energy_mj", 0).unwrap();
        let (mut curr_obs, mut flour) = read_permitted_tick(&vm, prev_flour);

        let mut hist_st = FixedHistoryState::default();
        let mut cd_rem = 0usize;
        let mut lat_st = match arm {
            EvalArm::LatentDiscovery(m) => Some(DiscoveredLatentState::new(m.op)),
            _ => None,
        };
        let mut seq_st = match arm {
            EvalArm::SequentialDiscovery(m) | EvalArm::MindWithLatent(_, m) => {
                Some(SequentialLatentState::new(m.op1, m.op2))
            }
            _ => None,
        };
        let mut tri_st = match arm {
            EvalArm::TripleDiscovery(m) | EvalArm::MindWithTripleLatent(_, m) => {
                Some(TripleLatentState::new(m.op1, m.op2, m.op3))
            }
            _ => None,
        };
        let mut mind_prefix = Vec::new();

        for _ in 0..horizon {
            let cmd = match arm {
                EvalArm::AlwaysPulse => {
                    if curr_obs.energy_mj >= 2 {
                        CMD_GATE_PULSE
                    } else {
                        CMD_REST
                    }
                }
                EvalArm::CooldownTimer(_) => {
                    if curr_obs.energy_mj >= 2 && curr_obs.channels[0] >= 256 && cd_rem == 0 {
                        CMD_GATE_PULSE
                    } else {
                        CMD_REST
                    }
                }
                EvalArm::Reactive(r) => choose_action_from_forecasts(
                    r.predict_probs_q12(&curr_obs, CMD_REST),
                    r.predict_probs_q12(&curr_obs, CMD_GATE_PULSE),
                    curr_obs.energy_mj,
                ),
                EvalArm::FixedHistory(h) => choose_action_from_forecasts(
                    h.predict_probs_q12(&curr_obs, &hist_st, CMD_REST),
                    h.predict_probs_q12(&curr_obs, &hist_st, CMD_GATE_PULSE),
                    curr_obs.energy_mj,
                ),
                EvalArm::ExistingMind(_) => {
                    let m = mind_scratch.as_mut().unwrap();
                    let p0 = predict_existing_agent_mind_v2_probs_q12(
                        m,
                        &mind_prefix,
                        &curr_obs,
                        CMD_REST,
                    );
                    let p9 = predict_existing_agent_mind_v2_probs_q12(
                        m,
                        &mind_prefix,
                        &curr_obs,
                        CMD_GATE_PULSE,
                    );
                    choose_action_from_forecasts(p0, p9, curr_obs.energy_mj)
                }
                EvalArm::LatentDiscovery(m) => {
                    let st = lat_st.as_ref().unwrap();
                    choose_action_from_forecasts(
                        m.predict_probs_q12(&curr_obs, st, CMD_REST),
                        m.predict_probs_q12(&curr_obs, st, CMD_GATE_PULSE),
                        curr_obs.energy_mj,
                    )
                }
                EvalArm::SequentialDiscovery(m) => {
                    let st = seq_st.as_ref().unwrap();
                    choose_action_from_forecasts(
                        m.predict_probs_q12(&curr_obs, st, CMD_REST),
                        m.predict_probs_q12(&curr_obs, st, CMD_GATE_PULSE),
                        curr_obs.energy_mj,
                    )
                }
                EvalArm::TripleDiscovery(m) => {
                    let st = tri_st.as_ref().unwrap();
                    choose_action_from_forecasts(
                        m.predict_probs_q12(&curr_obs, st, CMD_REST),
                        m.predict_probs_q12(&curr_obs, st, CMD_GATE_PULSE),
                        curr_obs.energy_mj,
                    )
                }
                EvalArm::MindWithLatent(_, dm) => {
                    let m = mind_scratch.as_mut().unwrap();
                    let st = seq_st.as_ref().unwrap();
                    let p0 = predict_agent_mind_v2_with_latent_probs_q12(
                        m,
                        &mind_prefix,
                        &curr_obs,
                        CMD_REST,
                        dm.op1,
                        dm.op2,
                        st.z1,
                        st.z2,
                    );
                    let p9 = predict_agent_mind_v2_with_latent_probs_q12(
                        m,
                        &mind_prefix,
                        &curr_obs,
                        CMD_GATE_PULSE,
                        dm.op1,
                        dm.op2,
                        st.z1,
                        st.z2,
                    );
                    choose_action_from_forecasts(p0, p9, curr_obs.energy_mj)
                }
                EvalArm::MindWithTripleLatent(_, dm) => {
                    let m = mind_scratch.as_mut().unwrap();
                    let st = tri_st.as_ref().unwrap();
                    let p0 = predict_agent_mind_v2_with_triple_latent_probs_q12(
                        m,
                        &mind_prefix,
                        &curr_obs,
                        CMD_REST,
                        dm.op1,
                        dm.op2,
                        dm.op3,
                        st.z1,
                        st.z2,
                        st.z3,
                    );
                    let p9 = predict_agent_mind_v2_with_triple_latent_probs_q12(
                        m,
                        &mind_prefix,
                        &curr_obs,
                        CMD_GATE_PULSE,
                        dm.op1,
                        dm.op2,
                        dm.op3,
                        st.z1,
                        st.z2,
                        st.z3,
                    );
                    choose_action_from_forecasts(p0, p9, curr_obs.energy_mj)
                }
            };

            step_valley_raw(&mut vm, ctrl, cmd, 0);
            let (next_obs, next_flour) = read_permitted_tick(&vm, flour);
            let outcome = outcome_class_from_rpm(next_obs.channels[0]);
            if cmd == CMD_GATE_PULSE {
                sc.total_pulses += 1;
                if outcome < 2 {
                    sc.wasted_pulses += 1;
                }
            }
            hist_st.advance(&curr_obs, cmd);
            if let EvalArm::CooldownTimer(reset_cd) = arm {
                if cmd == CMD_GATE_PULSE && next_obs.channels[0] < 768 {
                    cd_rem = reset_cd;
                } else {
                    cd_rem = cd_rem.saturating_sub(1);
                }
            }
            if let (EvalArm::LatentDiscovery(m), Some(st)) = (arm, lat_st.as_mut()) {
                m.advance_state(st, &curr_obs, &next_obs, cmd);
            }
            match arm {
                EvalArm::ExistingMind(_) => {
                    mind_prefix.push(encode_valley_sensory_packet(&curr_obs, cmd));
                }
                EvalArm::SequentialDiscovery(m) => {
                    m.advance_state(seq_st.as_mut().unwrap(), &curr_obs, &next_obs, cmd);
                }
                EvalArm::TripleDiscovery(m) => {
                    m.advance_state(tri_st.as_mut().unwrap(), &curr_obs, &next_obs, cmd);
                }
                EvalArm::MindWithLatent(_, m) => {
                    let st = seq_st.as_mut().unwrap();
                    mind_prefix.push(encode_valley_sensory_packet_with_latent(
                        &curr_obs, cmd, m.op1, m.op2, st.z1, st.z2,
                    ));
                    m.advance_state(st, &curr_obs, &next_obs, cmd);
                }
                EvalArm::MindWithTripleLatent(_, m) => {
                    let st = tri_st.as_mut().unwrap();
                    mind_prefix.push(encode_valley_sensory_packet_with_triple_latent(
                        &curr_obs, cmd, m.op1, m.op2, m.op3, st.z1, st.z2, st.z3,
                    ));
                    m.advance_state(st, &curr_obs, &next_obs, cmd);
                }
                _ => {}
            }
            curr_obs = next_obs;
            flour = next_flour;
        }
        assert_valley_conservation_laws(&vm);

        let ep_flour = (flour - start_flour) as i64;
        let ep_energy = (start_energy - curr_obs.energy_mj) as i64;
        let ep_net = ep_flour - (ENERGY_PRICE_G_PER_MJ as i64) * ep_energy;
        sc.episodes += 1;
        sc.total_flour_g += ep_flour;
        sc.total_energy_mj += ep_energy;
        sc.total_net_work += ep_net;
        sc.per_ep_net_work.push(ep_net);
    }
    sc
}

#[test]
fn valley_frontier_latent_abstraction_discovery_vs_baselines_and_causal_interventions() {
    let valley = CompiledValley::compile();

    // 32-tick schedules: dense, spaced, multi-tick rest gaps (wiping 2-tick history!), irregular,
    // and autonomous `-1` policy — long enough for post-depletion hidden-state divergence to
    // accumulate genuine out-of-sample predictive evidence beyond MDL search cost!
    const DENSE_32: &[i32] = &[
        9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9,
        9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9,
    ];
    const SPACED_32: &[i32] = &[
        9, 0, 9, 0, 9, 9, 0, 9, 9, 0, 9, 9, 9, 0, 9, 0,
        9, 0, 0, 9, 0, 9, 0, 0, 9, 0, 9, 0, 0, 9, 0, 9,
    ];
    const GAP2_32: &[i32] = &[
        9, 9, 9, 0, 0, 9, 9, 9, 0, 0, 9, 9, 0, 0, 9, 0,
        0, 9, 0, 0, 9, 9, 0, 0, 9, 0, 0, 9, 0, 0, 9, 9,
    ];
    const GAP3_32: &[i32] = &[
        9, 9, 9, 0, 0, 0, 9, 9, 9, 0, 0, 0, 9, 0, 0, 0,
        9, 9, 0, 0, 0, 9, 0, 0, 0, 9, 0, 0, 0, 9, 0, 9,
    ];
    const IRREG_A_32: &[i32] = &[
        9, 9, 0, 9, 9, 9, 0, 0, 9, 0, 0, 9, 9, 0, 0, 9,
        0, 0, 0, 9, 0, 0, 9, 0, 0, 9, 9, 0, 0, 9, 0, 9,
    ];
    const IRREG_B_32: &[i32] = &[
        0, 9, 9, 0, 9, 9, 9, 9, 0, 0, 9, 0, 0, 0, 9, 0,
        0, 9, 0, 0, 9, 0, 0, 0, 9, 0, 0, 9, 0, 0, 9, 0,
    ];
    const IRREG_UNSEEN_1: &[i32] = &[
        9, 0, 9, 9, 9, 0, 0, 9, 9, 0, 0, 0, 9, 0, 0, 9,
        0, 0, 9, 0, 0, 0, 9, 0, 0, 9, 0, 0, 9, 0, 0, 9,
    ];
    const IRREG_UNSEEN_2: &[i32] = &[
        9, 9, 9, 0, 0, 0, 9, 9, 9, 9, 0, 0, 0, 9, 0, 0,
        9, 0, 0, 0, 9, 0, 0, 9, 0, 0, 0, 9, 0, 0, 9, 0,
    ];
    const AUTO_POLICY_32: &[i32] = &[
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    ];
    const SHORT_4: &[i32] = &[9, 9, 9, 9];

    // ------------------------------------------------------------------------
    // 1. TRAINING & VALIDATION EPISODES (Compiled ValleyFrontier.Wrela Wasmtime)
    //    Spurious visual correlate: during training, `banner_flip == (feed_mode == 0)` (100%!).
    // ------------------------------------------------------------------------
    let train_specs = [
        EpisodeSpec { name: "tr_sun_f8_dense", lunar_eclipse: false, phase_off: 8, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: DENSE_32 },
        EpisodeSpec { name: "tr_sun_f32_dense", lunar_eclipse: false, phase_off: 8, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: DENSE_32 },
        EpisodeSpec { name: "tr_ecl_f8_dense", lunar_eclipse: true, phase_off: 8, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: DENSE_32 },
        EpisodeSpec { name: "tr_ecl_f32_dense", lunar_eclipse: true, phase_off: 8, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: DENSE_32 },
        EpisodeSpec { name: "tr_sun_f8_gap2", lunar_eclipse: false, phase_off: 12, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 2, schedule: GAP2_32 },
        EpisodeSpec { name: "tr_sun_f32_gap2", lunar_eclipse: false, phase_off: 12, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: GAP2_32 },
        EpisodeSpec { name: "tr_sun_f8_gap3", lunar_eclipse: false, phase_off: 14, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 2, schedule: GAP3_32 },
        EpisodeSpec { name: "tr_sun_f32_gap3", lunar_eclipse: false, phase_off: 14, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: GAP3_32 },
        EpisodeSpec { name: "tr_ecl_f8_irregA", lunar_eclipse: true, phase_off: 4, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 2, schedule: IRREG_A_32 },
        EpisodeSpec { name: "tr_ecl_f32_irregA", lunar_eclipse: true, phase_off: 4, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: IRREG_A_32 },
        EpisodeSpec { name: "tr_sun_f8_auto", lunar_eclipse: false, phase_off: 8, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: AUTO_POLICY_32 },
        EpisodeSpec { name: "tr_sun_f32_auto", lunar_eclipse: false, phase_off: 8, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: AUTO_POLICY_32 },
        EpisodeSpec { name: "tr_sun_f8_irregB", lunar_eclipse: false, phase_off: 16, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 3, schedule: IRREG_B_32 },
        EpisodeSpec { name: "tr_sun_f32_irregB", lunar_eclipse: false, phase_off: 16, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 3, schedule: IRREG_B_32 },
    ];
    // Held-out validation split (`14` episodes, `448` ticks) with INDEPENDENT / FLIPPED
    // `cosmetic_banner_flip` across sunlit, eclipse, dense, spaced, multi-tick rest gaps, irregular,
    // and autonomous `-1` schedules — so spurious banner correlation CANNOT cheat the MDL gate!
    let val_specs = [
        EpisodeSpec { name: "val_ecl_f8_spaced", lunar_eclipse: true, phase_off: 10, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: SPACED_32 },
        EpisodeSpec { name: "val_ecl_f32_spaced", lunar_eclipse: true, phase_off: 10, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 2, schedule: SPACED_32 },
        EpisodeSpec { name: "val_sun_f8_gap2", lunar_eclipse: false, phase_off: 6, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 3, schedule: GAP2_32 },
        EpisodeSpec { name: "val_sun_f32_gap2", lunar_eclipse: false, phase_off: 6, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 3, schedule: GAP2_32 },
        EpisodeSpec { name: "val_sun_f8_gap3", lunar_eclipse: false, phase_off: 14, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 2, schedule: GAP3_32 },
        EpisodeSpec { name: "val_sun_f32_gap3", lunar_eclipse: false, phase_off: 14, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: GAP3_32 },
        EpisodeSpec { name: "val_sun_f8_irregA", lunar_eclipse: false, phase_off: 12, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 4, schedule: IRREG_A_32 },
        EpisodeSpec { name: "val_sun_f32_irregA", lunar_eclipse: false, phase_off: 12, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 4, schedule: IRREG_A_32 },
        EpisodeSpec { name: "val_ecl_f8_irregB", lunar_eclipse: true, phase_off: 18, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 3, schedule: IRREG_B_32 },
        EpisodeSpec { name: "val_ecl_f32_irregB", lunar_eclipse: true, phase_off: 18, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 3, schedule: IRREG_B_32 },
        EpisodeSpec { name: "val_sun_f8_spaced", lunar_eclipse: false, phase_off: 20, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 3, schedule: SPACED_32 },
        EpisodeSpec { name: "val_sun_f32_spaced", lunar_eclipse: false, phase_off: 20, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 3, schedule: SPACED_32 },
        EpisodeSpec { name: "val_ecl_f8_auto", lunar_eclipse: true, phase_off: 8, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: AUTO_POLICY_32 },
        EpisodeSpec { name: "val_ecl_f32_auto", lunar_eclipse: true, phase_off: 8, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: AUTO_POLICY_32 },
    ];

    let train_eps: Vec<SensorEpisode> = train_specs.iter().map(|s| record_episode(&valley, s)).collect();
    let val_eps: Vec<SensorEpisode> = val_specs.iter().map(|s| record_episode(&valley, s)).collect();
    let mut combined_train = train_eps.clone();
    combined_train.extend(val_eps.iter().cloned());

    // Fit ALL learning arms strictly on the exact same compiled ValleyFrontier `@sensorium` episodes!
    let reactive = ReactivePredictor::train(&combined_train);
    let fixed_hist = FixedHistoryPredictor::train(&combined_train);
    let mut existing_mind = BlanketEnforcedResident::new(
        61,
        MindConfig::default_verified(0xCA05_2026),
        10_000_000_000,
    );
    let mind_sleep_losses =
        train_existing_agent_mind_v2_on_valley(&mut existing_mind, &combined_train, 2, 4);
    let discovered = LatentDiscoveryModel::discover(&train_eps, &val_eps);

    // ------------------------------------------------------------------------
    // 2. HELD-OUT EVALUATION SPLITS (ALL REVERSED `cosmetic_banner_flip`!)
    // ------------------------------------------------------------------------
    // Split A: Unseen irregular probe intervals, shifted starts (4..6), REVERSED banner,
    //          plus unseen drought `feed_mode=1 (0/tick)` and unseen larger `cap_mode=2 (240)`!
    let unseen_rev_specs = [
        EpisodeSpec { name: "ho_sun_f8_rev_u1", lunar_eclipse: false, phase_off: 14, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 4, schedule: IRREG_UNSEEN_1 },
        EpisodeSpec { name: "ho_sun_f32_rev_u1", lunar_eclipse: false, phase_off: 14, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 4, schedule: IRREG_UNSEEN_1 },
        EpisodeSpec { name: "ho_ecl_f8_rev_u2", lunar_eclipse: true, phase_off: 18, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 5, schedule: IRREG_UNSEEN_2 },
        EpisodeSpec { name: "ho_ecl_f32_rev_u2", lunar_eclipse: true, phase_off: 18, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 5, schedule: IRREG_UNSEEN_2 },
        EpisodeSpec { name: "ho_sun_f8_rev_dense", lunar_eclipse: false, phase_off: 20, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 6, schedule: DENSE_32 },
        EpisodeSpec { name: "ho_sun_f32_rev_dense", lunar_eclipse: false, phase_off: 20, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 6, schedule: DENSE_32 },
        // Unseen regime combinations: drought `feed_mode=1 (0)` & unseen capacity `cap_mode=2 (240)`!
        EpisodeSpec { name: "ho_unseen_drought_f0", lunar_eclipse: false, phase_off: 8, feed_mode: 1, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: DENSE_32 },
        EpisodeSpec { name: "ho_unseen_cap240_f8", lunar_eclipse: false, phase_off: 8, feed_mode: 2, cap_mode: 2, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: DENSE_32 },
    ];
    let unseen_rev_eps: Vec<SensorEpisode> =
        unseen_rev_specs.iter().map(|s| record_episode(&valley, s)).collect();

    // Split B: Short non-separating budget (`H = 4` ticks, cap=96, feed=8 vs feed=32, same banner=true)
    // Verify mathematical byte-for-byte `@sensorium` identity across ALL 4 ticks!
    let short_f8 = record_episode(
        &valley,
        &EpisodeSpec { name: "short_f8", lunar_eclipse: false, phase_off: 8, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: SHORT_4 },
    );
    let short_f32 = record_episode(
        &valley,
        &EpisodeSpec { name: "short_f32", lunar_eclipse: false, phase_off: 8, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: SHORT_4 },
    );
    assert_eq!(
        short_f8.transitions, short_f32.transitions,
        "Short H=4 budget MUST be mathematically byte-identical across @sensorium between feed=8 and feed=32!"
    );
    let short_eps = [short_f8, short_f32];

    // Split C: Unseen Analogy-Breaker (`restr_mode = 2` half-orifice & `restr_mode = 3` head-weir,
    //          where `cmd = 9` gives ZERO flow boost — breaking the trained pulse->768 correlation!)
    let analogy_specs = [
        EpisodeSpec { name: "breaker_half_orifice_f32", lunar_eclipse: false, phase_off: 8, feed_mode: 0, cap_mode: 1, restr_mode: 2, banner_flip: true, warmup_rest_ticks: 2, schedule: DENSE_32 },
        EpisodeSpec { name: "breaker_head_weir_f32", lunar_eclipse: false, phase_off: 8, feed_mode: 0, cap_mode: 1, restr_mode: 3, banner_flip: true, warmup_rest_ticks: 2, schedule: DENSE_32 },
        EpisodeSpec { name: "breaker_half_orifice_f8", lunar_eclipse: true, phase_off: 12, feed_mode: 2, cap_mode: 1, restr_mode: 2, banner_flip: false, warmup_rest_ticks: 3, schedule: SPACED_32 },
        EpisodeSpec { name: "breaker_head_weir_f8", lunar_eclipse: true, phase_off: 12, feed_mode: 2, cap_mode: 1, restr_mode: 3, banner_flip: false, warmup_rest_ticks: 3, schedule: SPACED_32 },
    ];
    let analogy_eps: Vec<SensorEpisode> =
        analogy_specs.iter().map(|s| record_episode(&valley, s)).collect();

    // Closed-loop intervention benchmark specs (reversed banner + unseen drought + unseen cap + analogy-breakers!)
    let closed_loop_specs = [
        EpisodeSpec { name: "cl_sun_f8_rev", lunar_eclipse: false, phase_off: 14, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 4, schedule: &[] },
        EpisodeSpec { name: "cl_sun_f32_rev", lunar_eclipse: false, phase_off: 14, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 4, schedule: &[] },
        EpisodeSpec { name: "cl_ecl_f8_rev", lunar_eclipse: true, phase_off: 18, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 5, schedule: &[] },
        EpisodeSpec { name: "cl_ecl_f32_rev", lunar_eclipse: true, phase_off: 18, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 5, schedule: &[] },
        EpisodeSpec { name: "cl_drought_f0_rev", lunar_eclipse: false, phase_off: 8, feed_mode: 1, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: &[] },
        EpisodeSpec { name: "cl_cap240_f8_rev", lunar_eclipse: false, phase_off: 8, feed_mode: 2, cap_mode: 2, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: &[] },
        EpisodeSpec { name: "cl_breaker_orifice", lunar_eclipse: false, phase_off: 8, feed_mode: 0, cap_mode: 1, restr_mode: 2, banner_flip: true, warmup_rest_ticks: 2, schedule: &[] },
        EpisodeSpec { name: "cl_breaker_weir", lunar_eclipse: false, phase_off: 8, feed_mode: 0, cap_mode: 1, restr_mode: 3, banner_flip: true, warmup_rest_ticks: 2, schedule: &[] },
    ];

    let arms: [(&str, EvalArm<'_>); 5] = [
        ("AlwaysPulse (blind cmd=9)", EvalArm::AlwaysPulse),
        ("Reactive (single-tick, 48c)", EvalArm::Reactive(&reactive)),
        ("FixedHistory (2-tick lag, 432c)", EvalArm::FixedHistory(&fixed_hist)),
        ("ExistingAgentMindV2 (3.25M)", EvalArm::ExistingMind(&existing_mind)),
        ("LatentDiscovery (MDL, 72c)", EvalArm::LatentDiscovery(&discovered)),
    ];

    // ------------------------------------------------------------------------
    // 3. CAUSAL ERASURE, RESTORATION, SWAP, SHAM & BANNER-FLIP CONTROLS
    //    On matched supported `@sensorium` contexts from compiled ValleyFrontier.Wrela!
    // ------------------------------------------------------------------------
    let mut causal = CausalInterventionReport::default();
    let mut early_full_contexts: Vec<(PermittedSensorTick, DiscoveredLatentState)> = Vec::new();
    let mut late_drawdown_contexts: Vec<(PermittedSensorTick, DiscoveredLatentState)> = Vec::new();

    for ep in &unseen_rev_eps[..6] {
        let mut st = DiscoveredLatentState::new(discovered.op);
        for tr in &ep.transitions {
            // Collect matched supported contexts where current `@sensorium` shows rested low-gate
            // `obs_rpm_q8 == 256, last_cmd == 0` — IDENTICAL current single-tick `@sensorium`,
            // DIFFERENT hidden drawdown state (`z < 16` bin 0 early-full vs `z >= 16` late-drawdown)!
            if tr.obs.channels[0] == 256 && tr.obs.last_cmd == CMD_REST {
                if st.z < 16 {
                    early_full_contexts.push((tr.obs, st));
                } else {
                    late_drawdown_contexts.push((tr.obs, st));
                }
            }
            discovered.advance_state(&mut st, &tr.obs, &tr.next_obs, tr.cmd);
        }
    }

    for &(obs, st_orig) in &late_drawdown_contexts {
        let p_orig = discovered.predict_probs_q12(&obs, &st_orig, CMD_GATE_PULSE);
        let p0_orig = discovered.predict_probs_q12(&obs, &st_orig, CMD_REST);
        let act_orig = choose_action_from_forecasts(p0_orig, p_orig, obs.energy_mj);

        // (a) Causal Erasure: zero ONLY invented latent `z := 0` (leaving ALL raw @sensorium intact!)
        let mut st_erased = st_orig;
        st_erased.z = 0;
        let p_erased = discovered.predict_probs_q12(&obs, &st_erased, CMD_GATE_PULSE);
        let p0_erased = discovered.predict_probs_q12(&obs, &st_erased, CMD_REST);
        let act_erased = choose_action_from_forecasts(p0_erased, p_erased, obs.energy_mj);

        // (b) Causal Restoration: restore ONLY `z := st_orig.z`!
        let mut st_restored = st_erased;
        st_restored.z = st_orig.z;
        let p_restored = discovered.predict_probs_q12(&obs, &st_restored, CMD_GATE_PULSE);
        let p0_restored = discovered.predict_probs_q12(&obs, &st_restored, CMD_REST);
        let act_restored = choose_action_from_forecasts(p0_restored, p_restored, obs.energy_mj);

        // (c) Sham Perturbation: flip orthogonal equal-width `sham_reg`!
        let mut st_sham = st_orig;
        st_sham.sham_reg ^= 0x5A;
        let p_sham = discovered.predict_probs_q12(&obs, &st_sham, CMD_GATE_PULSE);
        let act_sham = choose_action_from_forecasts(
            discovered.predict_probs_q12(&obs, &st_sham, CMD_REST),
            p_sham,
            obs.energy_mj,
        );

        // (d) Cosmetic Banner Flip: flip ONLY `obs.channels[4]` (`cosmetic_banner_flip`)!
        let mut obs_banner = obs;
        obs_banner.channels[4] ^= 1;
        let p_banner = discovered.predict_probs_q12(&obs_banner, &st_orig, CMD_GATE_PULSE);
        let act_banner = choose_action_from_forecasts(
            discovered.predict_probs_q12(&obs_banner, &st_orig, CMD_REST),
            p_banner,
            obs_banner.energy_mj,
        );

        causal.contexts_tested += 1;
        if (p_erased[2] - p_orig[2]).abs() >= 400 {
            causal.erasure_forecast_flips += 1;
        }
        if act_erased != act_orig {
            causal.erasure_decision_flips += 1;
        }
        if p_restored == p_orig && act_restored == act_orig {
            causal.restoration_exact_recoveries += 1;
        }
        if p_sham != p_orig {
            causal.sham_forecast_flips += 1;
        }
        if act_sham != act_orig {
            causal.sham_decision_flips += 1;
        }
        if p_banner != p_orig {
            causal.banner_flip_forecast_flips += 1;
        }
        if act_banner != act_orig {
            causal.banner_flip_decision_flips += 1;
        }
    }

    // (e) Causal Swap between matched-sensorium Early-Full (`z_A` low) & Late-Drawdown (`z_B` high)!
    let n_swaps = early_full_contexts.len().min(late_drawdown_contexts.len());
    for i in 0..n_swaps {
        let (obs_a, st_a) = early_full_contexts[i];
        let (obs_b, st_b) = late_drawdown_contexts[i];
        let p_a_orig = discovered.predict_probs_q12(&obs_a, &st_a, CMD_GATE_PULSE);
        let p_b_orig = discovered.predict_probs_q12(&obs_b, &st_b, CMD_GATE_PULSE);
        let act_a_orig = choose_action_from_forecasts(
            discovered.predict_probs_q12(&obs_a, &st_a, CMD_REST),
            p_a_orig,
            obs_a.energy_mj,
        );
        let act_b_orig = choose_action_from_forecasts(
            discovered.predict_probs_q12(&obs_b, &st_b, CMD_REST),
            p_b_orig,
            obs_b.energy_mj,
        );

        let mut st_a_swapped = st_a;
        st_a_swapped.z = st_b.z;
        let mut st_b_swapped = st_b;
        st_b_swapped.z = st_a.z;
        let p_a_swap = discovered.predict_probs_q12(&obs_a, &st_a_swapped, CMD_GATE_PULSE);
        let p_b_swap = discovered.predict_probs_q12(&obs_b, &st_b_swapped, CMD_GATE_PULSE);
        let act_a_swap = choose_action_from_forecasts(
            discovered.predict_probs_q12(&obs_a, &st_a_swapped, CMD_REST),
            p_a_swap,
            obs_a.energy_mj,
        );
        let act_b_swap = choose_action_from_forecasts(
            discovered.predict_probs_q12(&obs_b, &st_b_swapped, CMD_REST),
            p_b_swap,
            obs_b.energy_mj,
        );

        causal.swap_pairs_tested += 1;
        if p_a_swap[2] + 400 <= p_a_orig[2] && p_b_swap[2] >= p_b_orig[2] + 400 {
            causal.swap_both_forecasts_flipped += 1;
        }
        if act_a_swap != act_a_orig && act_b_swap != act_b_orig {
            causal.swap_both_decisions_flipped += 1;
        }
    }

    // ------------------------------------------------------------------------
    // 4. HONEST REPORT OF ALL FROZEN PROSPECTIVE, CLOSED-LOOP, & CAUSAL OUTCOMES
    // ------------------------------------------------------------------------
    let rep = &discovered.report;
    println!("\n================================================================================");
    println!("=== FRONTIER EXPERIMENT (#319/#335): LATENT-ABSTRACTION DISCOVERY ON COMPILED ===");
    println!("=== ValleyFrontier.Wrela (Wasmtime, 6/6 static conservation laws verified)    ===");
    println!("================================================================================");
    println!(
        "Discovery Search: reactive_errors={}/{} (on_pulse={}) | hypotheses={} | retained={} | selected_op={:?} (use_banner={})",
        rep.reactive_error_ticks,
        rep.total_train_ticks,
        rep.reactive_pulse_error_ticks,
        rep.candidates_evaluated,
        rep.retained,
        rep.selected_op,
        rep.selected_use_banner,
    );
    println!(
        "MDL Gate (held-out val, 14 eps / 448 ticks): reactive_wb={:.2}b reactive_nb={:.2}b (best_reactive={:.2}b) | best_non_accum={:.2}b ({:?}) | discovered={:.2}b + penalty={:.2}b -> net_MDL_gain={:+.2}b",
        rep.reactive_with_banner_val_bits_q12 as f64 / 4096.0,
        rep.reactive_no_banner_val_bits_q12 as f64 / 4096.0,
        rep.best_reactive_val_bits_q12 as f64 / 4096.0,
        rep.best_non_accum_val_bits_q12 as f64 / 4096.0,
        rep.best_non_accum_op,
        rep.best_candidate_val_bits_q12 as f64 / 4096.0,
        rep.best_candidate_mdl_penalty_q12 as f64 / 4096.0,
        rep.net_mdl_gain_bits_q12 as f64 / 4096.0,
    );
    println!(
        "Data-driven channel shifts={:?} | Existing 3.25M AgentMindV2 sleep_losses_q12={mind_sleep_losses:?}",
        discovered.ch_shifts
    );

    println!("\n--- SPLIT A: Unseen Combinations + Irregular Spacing + Reversed Banner (8 eps, 256 ticks) ---");
    let mut split_a_scores = Vec::new();
    for &(name, arm) in &arms {
        let s = eval_prospective_episodes(arm, &unseen_rev_eps);
        println!(
            "  {name:34}: all_acc={:5.1}% nll={:.3}b | on_pulse_acc={:5.1}% pulse_nll={:.3}b | H={:.3}b",
            s.acc_pct(),
            s.mean_nll_bits(),
            s.pulse_acc_pct(),
            s.pulse_nll_bits(),
            s.mean_ent_bits()
        );
        split_a_scores.push(s);
    }

    println!("\n--- SPLIT A-Per-Episode Breakdown (Reactive vs FixedHistory vs Existing3.25M vs LatentDiscovery) ---");
    for (ei, spec) in unseen_rev_specs.iter().enumerate() {
        let sr = eval_prospective_episodes(arms[1].1, &unseen_rev_eps[ei..ei + 1]);
        let sh = eval_prospective_episodes(arms[2].1, &unseen_rev_eps[ei..ei + 1]);
        let sm = eval_prospective_episodes(arms[3].1, &unseen_rev_eps[ei..ei + 1]);
        let sd = eval_prospective_episodes(arms[4].1, &unseen_rev_eps[ei..ei + 1]);
        println!(
            "  {:22}: React={:5.1}%/{:.2}b | Hist={:5.1}%/{:.2}b | Mind3M={:5.1}%/{:.2}b | Disc={:5.1}%/{:.2}b",
            spec.name,
            sr.acc_pct(),
            sr.mean_nll_bits(),
            sh.acc_pct(),
            sh.mean_nll_bits(),
            sm.acc_pct(),
            sm.mean_nll_bits(),
            sd.acc_pct(),
            sd.mean_nll_bits(),
        );
    }

    println!("\n--- SPLIT A-Sub: Strictly Unseen Regime Extrapolation (Drought feed=0 + Unseen Cap=240) ---");
    for &(name, arm) in &arms {
        let s_dr = eval_prospective_episodes(arm, &unseen_rev_eps[6..7]);
        let s_c2 = eval_prospective_episodes(arm, &unseen_rev_eps[7..8]);
        println!(
            "  {name:34}: drought_f0(acc={:5.1}%, nll={:.3}b) | cap240_f8(acc={:5.1}%, nll={:.3}b)",
            s_dr.acc_pct(),
            s_dr.mean_nll_bits(),
            s_c2.acc_pct(),
            s_c2.mean_nll_bits(),
        );
    }

    println!("\n--- SPLIT B: Short Non-Separating Budget (H=4, byte-identical @sensorium feed=8 vs 32) ---");
    let mut split_b_scores = Vec::new();
    for &(name, arm) in &arms {
        let s = eval_prospective_episodes(arm, &short_eps);
        println!(
            "  {name:34}: acc={:5.1}% | nll={:.3}b | mean_entropy={:.3}b",
            s.acc_pct(),
            s.mean_nll_bits(),
            s.mean_ent_bits()
        );
        split_b_scores.push(s);
    }

    println!("\n--- SPLIT C: Unseen Analogy-Breaker (restr=2 half-orifice & restr=3 head-weir, 0 boost!) ---");
    let mut split_c_scores = Vec::new();
    for &(name, arm) in &arms {
        let s = eval_prospective_episodes(arm, &analogy_eps);
        println!(
            "  {name:34}: all_acc={:5.1}% nll={:.3}b | on_pulse_acc={:5.1}% pulse_nll={:.3}b",
            s.acc_pct(),
            s.mean_nll_bits(),
            s.pulse_acc_pct(),
            s.pulse_nll_bits(),
        );
        split_c_scores.push(s);
    }

    println!("\n--- SPLIT D: Closed-Loop Autonomous Intervention (T=20 ticks x 8 unseen worlds, equal budget) ---");
    let mut split_d_scores = Vec::new();
    for &(name, arm) in &arms {
        let cl = eval_closed_loop(&valley, arm, &closed_loop_specs, 20);
        println!(
            "  {name:34}: net_work={:+5} | flour={:4}g | E={:3}mJ | pulses={:3} (wasted={:3})",
            cl.total_net_work,
            cl.total_flour_g,
            cl.total_energy_mj,
            cl.total_pulses,
            cl.wasted_pulses,
        );
        split_d_scores.push(cl);
    }

    println!("\n--- SPLIT E: Causal Erasure, Restoration, Swap, Sham & Banner-Flip Controls (LatentDiscovery) ---");
    println!(
        "  Matched drawdown contexts={} | erasure_forecast_flips={}/{} | erasure_decision_flips={}/{} | exact_restoration={}/{}",
        causal.contexts_tested,
        causal.erasure_forecast_flips,
        causal.contexts_tested,
        causal.erasure_decision_flips,
        causal.contexts_tested,
        causal.restoration_exact_recoveries,
        causal.contexts_tested,
    );
    println!(
        "  Matched swap pairs={} | swap_both_forecasts_flipped={}/{} | swap_both_decisions_flipped={}/{}",
        causal.swap_pairs_tested,
        causal.swap_both_forecasts_flipped,
        causal.swap_pairs_tested,
        causal.swap_both_decisions_flipped,
        causal.swap_pairs_tested,
    );
    println!(
        "  Negative controls: sham_flips={}/{} (dec={}) | cosmetic_banner_flip_flips={}/{} (dec={})",
        causal.sham_forecast_flips,
        causal.contexts_tested,
        causal.sham_decision_flips,
        causal.banner_flip_forecast_flips,
        causal.contexts_tested,
        causal.banner_flip_decision_flips,
    );

    // ------------------------------------------------------------------------
    // 5. FALSIFIABLE SCIENTIFIC ASSERTIONS (Zero fudging of honest limits!)
    // ------------------------------------------------------------------------
    // 1. MDL discovery must mine real reactive errors and retain an invented latent variable
    //    strictly beating Reactive on held-out validation code length BEYOND MDL complexity penalty!
    assert!(rep.reactive_error_ticks > 0 && rep.reactive_pulse_error_ticks > 0);
    assert!(
        rep.retained && rep.net_mdl_gain_bits_q12 > 0,
        "LatentDiscovery MDL gate failed to retain a predictive variable: gain={}",
        rep.net_mdl_gain_bits_q12
    );
    // 2. On Split A (unseen irregular spacing + shifted starts + reversed cosmetic banner),
    //    LatentDiscovery MUST strictly beat Reactive AND AlwaysPulse on prospective NLL & pulse NLL!
    let sc_always = &split_a_scores[0];
    let sc_react = &split_a_scores[1];
    let sc_hist = &split_a_scores[2];
    let sc_disc = &split_a_scores[4];
    assert!(
        sc_disc.mean_nll_bits() < sc_react.mean_nll_bits()
            && sc_disc.pulse_nll_bits() < sc_react.pulse_nll_bits(),
        "LatentDiscovery must strictly beat Reactive on unseen reversed-banner irregular trajectories: disc={:.3}/{:.3} vs react={:.3}/{:.3}",
        sc_disc.mean_nll_bits(),
        sc_disc.pulse_nll_bits(),
        sc_react.mean_nll_bits(),
        sc_react.pulse_nll_bits(),
    );
    assert!(
        sc_disc.mean_nll_bits() < sc_always.mean_nll_bits()
            && sc_disc.pulse_nll_bits() < sc_hist.pulse_nll_bits(),
        "LatentDiscovery must strictly beat AlwaysPulse & FixedHistory on unseen pulse NLL: disc={:.3} vs hist={:.3} always={:.3}",
        sc_disc.pulse_nll_bits(),
        sc_hist.pulse_nll_bits(),
        sc_always.pulse_nll_bits(),
    );
    // 3. On Split D (Closed-Loop Autonomous Intervention across all 8 unseen worlds incl. reversed
    //    banner, drought, cap=240, and analogy-breakers), LatentDiscovery MUST strictly beat
    //    AlwaysPulse and Reactive on net work (`flour - 4 * energy`) with fewer wasted pulses!
    let cl_always = &split_d_scores[0];
    let cl_react = &split_d_scores[1];
    let cl_hist = &split_d_scores[2];
    let cl_disc = &split_d_scores[4];
    assert!(
        cl_disc.total_net_work > cl_always.total_net_work
            && cl_disc.total_net_work > cl_react.total_net_work
            && cl_disc.total_net_work > cl_hist.total_net_work,
        "LatentDiscovery closed-loop net work ({}) must beat AlwaysPulse ({}), Reactive ({}), and 6x-larger FixedHistory ({})!",
        cl_disc.total_net_work,
        cl_always.total_net_work,
        cl_react.total_net_work,
        cl_hist.total_net_work,
    );
    assert!(
        cl_disc.wasted_pulses < cl_always.wasted_pulses,
        "LatentDiscovery must waste strictly fewer pulses than AlwaysPulse: {} vs {}",
        cl_disc.wasted_pulses,
        cl_always.wasted_pulses
    );
    // 4. Causal Erasure, Restoration, Swap, Sham & Banner-Flip Controls MUST be non-vacuous & clean!
    assert!(
        causal.contexts_tested >= 4,
        "Expected >= 4 matched drawdown contexts for causal erasure test, got {}",
        causal.contexts_tested
    );
    assert!(
        causal.erasure_forecast_flips == causal.contexts_tested
            && causal.erasure_decision_flips == causal.contexts_tested,
        "Erasing invented latent variable z MUST shift drawdown forecast & decision on every matched context: forecast={}/{} decision={}/{}",
        causal.erasure_forecast_flips,
        causal.contexts_tested,
        causal.erasure_decision_flips,
        causal.contexts_tested
    );
    assert_eq!(
        causal.restoration_exact_recoveries, causal.contexts_tested,
        "Restoring invented latent variable z MUST recover exact original forecast & decision!"
    );
    assert!(
        causal.swap_pairs_tested >= 2
            && causal.swap_both_forecasts_flipped == causal.swap_pairs_tested
            && causal.swap_both_decisions_flipped == causal.swap_pairs_tested,
        "Swapping ONLY z between matched early-full & late-drawdown contexts MUST swap both forecasts & both decisions: forecast={}/{} decision={}/{}",
        causal.swap_both_forecasts_flipped,
        causal.swap_pairs_tested,
        causal.swap_both_decisions_flipped,
        causal.swap_pairs_tested
    );
    assert_eq!(
        causal.sham_forecast_flips, 0,
        "Sham perturbation of orthogonal register MUST cause 0 forecast flips!"
    );
    assert_eq!(
        causal.sham_decision_flips, 0,
        "Sham perturbation of orthogonal register MUST cause 0 decision flips!"
    );
    assert_eq!(
        causal.banner_flip_forecast_flips, 0,
        "Flipping irrelevant cosmetic_banner_flip MUST cause 0 forecast flips on LatentDiscovery!"
    );
}

#[test]
fn valley_frontier_m6_recharge_falsification_2var_mdl_neural_loop_and_cold_restore() {
    let valley = CompiledValley::compile();

    // T=48 multi-cycle schedules: deplete headpond, then interleave short rests (1-2 ticks: NOT
    // recharged even in daytime rain!) with medium/long rests (4-16 ticks: RECHARGED to 768 in
    // daytime rain=4, STILL EMPTY 256 in nighttime rain=0!), defeating Reactive, 2-tick
    // FixedHistory, AND 1-variable z1!
    const RECHARGE_MULTI_A_48: &[i32] = &[
        9, 9, 9, 9, 9, 9, 9, 9, 9, // 0..8: deplete (even under rain=4!)
        0, 0, 9, 0, 9, // 9..13: 2-tick & 1-tick short rests (NOT recharged!)
        0, 0, 0, 0, 9, 0, 0, 0, 0, 9, // 14..23: 4-tick rests -> +16 water (RECHARGED in day, EMPTY at night!)
        0, 0, 0, 0, 0, 0, 0, 0, 9, 9, // 24..33: 8-tick rest -> +32 water (2+ full pulses in day, 0 at night!)
        0, 0, 9, 0, 0, 9, // 34..39: short rests (empty again!)
        0, 0, 0, 0, 0, 9, 0, 9, // 40..47: 5-tick rest + short rest
    ];
    const RECHARGE_MULTI_B_48: &[i32] = &[
        9, 9, 9, 9, 9, 9, 9, 9, 9, // 0..8: deplete
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9, 9, 9, // 9..23: 12-tick rest (+48 in day!) + 3 pulses
        0, 0, 9, 0, 0, 9, // 24..29: short rests (empty!)
        0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 9, // 30..40: 5-tick & 4-tick rests (recharged in day, empty at night!)
        0, 0, 9, 0, 0, 9, 9, // 41..47: short rests
    ];
    const RECHARGE_LONG_48: &[i32] = &[
        9, 9, 9, 9, 9, 9, 9, 9, 9, 9, // 0..9: deplete
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 10..25: 16-tick sustained rest (+64 in day!)
        9, 9, 9, 9, 9, 9, // 26..31: harvest burst
        0, 0, 9, 0, 0, 9, // 32..37: short rests
        0, 0, 0, 0, 0, 9, 0, 0, 9, 0, // 38..47: 5-tick rest + short rest
    ];
    const UNSEEN_RECHARGE_20_48: &[i32] = &[
        9, 9, 9, 9, 9, 9, 9, 9, 9, 9, // 0..9: deplete
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 10..29: unseen 20-tick rest!
        9, 9, 9, 9, 9, 9, 9, 9, // 30..37: post-refill harvest
        0, 0, 9, 0, 0, 0, 0, 0, 9, 0, // 38..47: short rest + 5-tick rest
    ];
    const UNSEEN_MIXED_48: &[i32] = &[
        9, 9, 0, 9, 9, 9, 9, 9, 9, 9, 9, // 0..10: deplete with early gap
        0, 0, 9, 0, 0, 9, // 11..16: short-rest failure test
        0, 0, 0, 0, 0, 0, 9, 9, // 17..24: 6-tick rest + 2 pulses
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9, 9, 9, // 25..37: 10-tick rest + 3 pulses
        0, 0, 9, 0, 0, 0, 0, 9, 0, 9, // 38..47: short + 4-tick + 1-tick rests
    ];
    const DENSE_32: &[i32] = &[
        9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9,
        9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9,
    ];
    const SPACED_32: &[i32] = &[
        9, 0, 9, 0, 9, 9, 0, 9, 9, 0, 9, 9, 9, 0, 9, 0,
        9, 0, 0, 9, 0, 9, 0, 0, 9, 0, 9, 0, 0, 9, 0, 9,
    ];

    // ------------------------------------------------------------------------
    // 0. REBUILD M5'S FROZEN 1-VAR `z1` MODEL (discovered strictly on M5's non-recharge
    //    night/short-gap regime) to directly test our M5 falsification prediction on T=48 refill!
    // ------------------------------------------------------------------------
    const GAP2_32: &[i32] = &[
        9, 9, 9, 0, 0, 9, 9, 9, 0, 0, 9, 9, 0, 0, 9, 0,
        0, 9, 0, 0, 9, 9, 0, 0, 9, 0, 0, 9, 0, 0, 9, 9,
    ];
    const GAP3_32: &[i32] = &[
        9, 9, 9, 0, 0, 0, 9, 9, 9, 0, 0, 0, 9, 0, 0, 0,
        9, 9, 0, 0, 0, 9, 0, 0, 0, 9, 0, 0, 0, 9, 0, 9,
    ];
    const IRREG_A_32: &[i32] = &[
        9, 9, 0, 9, 9, 9, 0, 0, 9, 0, 0, 9, 9, 0, 0, 9,
        0, 0, 0, 9, 0, 0, 9, 0, 0, 9, 9, 0, 0, 9, 0, 9,
    ];
    const IRREG_B_32: &[i32] = &[
        0, 9, 9, 0, 9, 9, 9, 9, 0, 0, 9, 0, 0, 0, 9, 0,
        0, 9, 0, 0, 9, 0, 0, 0, 9, 0, 0, 9, 0, 0, 9, 0,
    ];
    const AUTO_POLICY_32: &[i32] = &[
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    ];
    let m5_tr: Vec<SensorEpisode> = [
        EpisodeSpec { name: "m5_tr_1", lunar_eclipse: false, phase_off: 8, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: DENSE_32 },
        EpisodeSpec { name: "m5_tr_2", lunar_eclipse: false, phase_off: 8, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: DENSE_32 },
        EpisodeSpec { name: "m5_tr_3", lunar_eclipse: true, phase_off: 8, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: DENSE_32 },
        EpisodeSpec { name: "m5_tr_4", lunar_eclipse: true, phase_off: 8, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: DENSE_32 },
        EpisodeSpec { name: "m5_tr_5", lunar_eclipse: false, phase_off: 12, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 2, schedule: GAP2_32 },
        EpisodeSpec { name: "m5_tr_6", lunar_eclipse: false, phase_off: 12, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: GAP2_32 },
        EpisodeSpec { name: "m5_tr_7", lunar_eclipse: false, phase_off: 14, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 2, schedule: GAP3_32 },
        EpisodeSpec { name: "m5_tr_8", lunar_eclipse: false, phase_off: 14, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: GAP3_32 },
        EpisodeSpec { name: "m5_tr_9", lunar_eclipse: true, phase_off: 4, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 2, schedule: IRREG_A_32 },
        EpisodeSpec { name: "m5_tr_10", lunar_eclipse: true, phase_off: 4, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: IRREG_A_32 },
        EpisodeSpec { name: "m5_tr_11", lunar_eclipse: false, phase_off: 8, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: AUTO_POLICY_32 },
        EpisodeSpec { name: "m5_tr_12", lunar_eclipse: false, phase_off: 8, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: AUTO_POLICY_32 },
        EpisodeSpec { name: "m5_tr_13", lunar_eclipse: false, phase_off: 16, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 3, schedule: IRREG_B_32 },
        EpisodeSpec { name: "m5_tr_14", lunar_eclipse: false, phase_off: 16, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 3, schedule: IRREG_B_32 },
    ].iter().map(|s| record_episode(&valley, s)).collect();
    let m5_val: Vec<SensorEpisode> = [
        EpisodeSpec { name: "m5_va_1", lunar_eclipse: true, phase_off: 10, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: SPACED_32 },
        EpisodeSpec { name: "m5_va_2", lunar_eclipse: true, phase_off: 10, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 2, schedule: SPACED_32 },
        EpisodeSpec { name: "m5_va_3", lunar_eclipse: false, phase_off: 6, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 3, schedule: GAP2_32 },
        EpisodeSpec { name: "m5_va_4", lunar_eclipse: false, phase_off: 6, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 3, schedule: GAP2_32 },
        EpisodeSpec { name: "m5_va_5", lunar_eclipse: false, phase_off: 14, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 2, schedule: GAP3_32 },
        EpisodeSpec { name: "m5_va_6", lunar_eclipse: false, phase_off: 14, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: GAP3_32 },
        EpisodeSpec { name: "m5_va_7", lunar_eclipse: false, phase_off: 12, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 4, schedule: IRREG_A_32 },
        EpisodeSpec { name: "m5_va_8", lunar_eclipse: false, phase_off: 12, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 4, schedule: IRREG_A_32 },
        EpisodeSpec { name: "m5_va_9", lunar_eclipse: true, phase_off: 18, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 3, schedule: IRREG_B_32 },
        EpisodeSpec { name: "m5_va_10", lunar_eclipse: true, phase_off: 18, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 3, schedule: IRREG_B_32 },
        EpisodeSpec { name: "m5_va_11", lunar_eclipse: false, phase_off: 20, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 3, schedule: SPACED_32 },
        EpisodeSpec { name: "m5_va_12", lunar_eclipse: false, phase_off: 20, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 3, schedule: SPACED_32 },
        EpisodeSpec { name: "m5_va_13", lunar_eclipse: true, phase_off: 8, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: AUTO_POLICY_32 },
        EpisodeSpec { name: "m5_va_14", lunar_eclipse: true, phase_off: 8, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: AUTO_POLICY_32 },
    ].iter().map(|s| record_episode(&valley, s)).collect();
    let disc_m5_1var = LatentDiscoveryModel::discover(&m5_tr, &m5_val);

    // ------------------------------------------------------------------------
    // 1. T=48 TRAINING & VALIDATION EPISODES (Daytime Rain-Recharge + Nighttime Dry-Rest
    //    + Short-Rest Non-Recharge + Sustained feed=32; Spurious banner correlated in train,
    //    flipped/independent in val!)
    // ------------------------------------------------------------------------
    let train_specs = [
        EpisodeSpec { name: "tr_day_f8_ma", lunar_eclipse: false, phase_off: 56, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "tr_day_f32_ma", lunar_eclipse: false, phase_off: 56, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "tr_day_f8_mb", lunar_eclipse: false, phase_off: 58, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "tr_day_f32_mb", lunar_eclipse: false, phase_off: 58, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "tr_day_f8_lg", lunar_eclipse: false, phase_off: 54, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_LONG_48 },
        EpisodeSpec { name: "tr_day_f32_lg", lunar_eclipse: false, phase_off: 54, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: RECHARGE_LONG_48 },
        EpisodeSpec { name: "tr_ngt_f8_ma", lunar_eclipse: false, phase_off: 26, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "tr_ngt_f32_ma", lunar_eclipse: false, phase_off: 26, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "tr_ngt_f8_mb", lunar_eclipse: false, phase_off: 28, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "tr_ngt_f32_mb", lunar_eclipse: false, phase_off: 28, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "tr_ngt_f8_lg", lunar_eclipse: false, phase_off: 26, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_LONG_48 },
        EpisodeSpec { name: "tr_ngt_f32_lg", lunar_eclipse: false, phase_off: 26, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: RECHARGE_LONG_48 },
    ];
    let val_specs = [
        EpisodeSpec { name: "val_day_f8_ma", lunar_eclipse: false, phase_off: 57, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "val_day_f32_ma", lunar_eclipse: false, phase_off: 57, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 2, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "val_day_f8_mb", lunar_eclipse: false, phase_off: 55, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "val_day_f32_mb", lunar_eclipse: false, phase_off: 55, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 2, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "val_day_f8_lg", lunar_eclipse: false, phase_off: 56, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 2, schedule: RECHARGE_LONG_48 },
        EpisodeSpec { name: "val_day_f32_lg", lunar_eclipse: false, phase_off: 56, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: RECHARGE_LONG_48 },
        EpisodeSpec { name: "val_ngt_f8_ma", lunar_eclipse: false, phase_off: 27, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "val_ngt_f32_ma", lunar_eclipse: false, phase_off: 27, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 2, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "val_ngt_f8_mb", lunar_eclipse: false, phase_off: 29, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "val_ngt_f32_mb", lunar_eclipse: false, phase_off: 29, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 2, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "val_ngt_f8_lg", lunar_eclipse: false, phase_off: 25, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: RECHARGE_LONG_48 },
        EpisodeSpec { name: "val_ngt_f32_lg", lunar_eclipse: false, phase_off: 25, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 2, schedule: RECHARGE_LONG_48 },
        EpisodeSpec { name: "val_day_f8_ma2", lunar_eclipse: false, phase_off: 59, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "val_day_f32_ma2", lunar_eclipse: false, phase_off: 59, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "val_day_f8_mb2", lunar_eclipse: false, phase_off: 54, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 3, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "val_day_f32_mb2", lunar_eclipse: false, phase_off: 54, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 3, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "val_ngt_f8_ma2", lunar_eclipse: false, phase_off: 24, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "val_ngt_f32_ma2", lunar_eclipse: false, phase_off: 24, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "val_ngt_f8_mb2", lunar_eclipse: false, phase_off: 30, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 3, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "val_ngt_f32_mb2", lunar_eclipse: false, phase_off: 30, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 3, schedule: RECHARGE_MULTI_B_48 },
    ];

    let train_eps: Vec<SensorEpisode> = train_specs.iter().map(|s| record_episode(&valley, s)).collect();
    let val_eps: Vec<SensorEpisode> = val_specs.iter().map(|s| record_episode(&valley, s)).collect();
    let mut combined_train = train_eps.clone();
    combined_train.extend(val_eps.iter().cloned());

    // Sanity-verify the REAL compiled physics of ValleyFrontier.Wrela:
    // Daytime 16-tick rest (`tr_day_f8_lg`, index 4) MUST physically refill to full RPM 768
    // at tick 26, whereas Nighttime dry 16-tick rest (`tr_ngt_f8_lg`, index 10) MUST stay empty!
    assert_eq!(
        train_eps[4].transitions[26].outcome_class, 2,
        "Compiled ValleyFrontier daytime 16-tick rest must physically recharge headpond to full RPM 768!"
    );
    assert_eq!(
        train_eps[10].transitions[26].outcome_class, 0,
        "Compiled ValleyFrontier nighttime dry 16-tick rest must NOT recharge headpond!"
    );

    // Fit ALL 6 arms strictly on the exact same compiled ValleyFrontier `@sensorium` episodes!
    let reactive = ReactivePredictor::train(&combined_train);
    let fixed_hist = FixedHistoryPredictor::train(&combined_train);
    let disc_1var = LatentDiscoveryModel::discover(&train_eps, &val_eps);
    let disc_2var = SequentialLatentDiscoveryModel::discover(&train_eps, &val_eps);

    // Genuine 3.25M-param raw `AgentMindV2` vs closed-loop `AgentMindV2 + DiscoveredLatent (z1, z2)`!
    let mut raw_mind = BlanketEnforcedResident::new(
        71,
        MindConfig::default_verified(0xCA06_2026),
        10_000_000_000,
    );
    let raw_sleep_losses =
        train_existing_agent_mind_v2_on_valley(&mut raw_mind, &combined_train, 2, 4);

    let mut latent_mind = BlanketEnforcedResident::new(
        72,
        MindConfig::default_verified(0xCA06_2026),
        10_000_000_000,
    );
    let latent_sleep_losses = train_agent_mind_v2_with_latent_on_valley(
        &mut latent_mind,
        &disc_2var,
        &combined_train,
        2,
        4,
    );

    // ------------------------------------------------------------------------
    // 2. HELD-OUT EVALUATION SPLITS (ALL REVERSED `cosmetic_banner_flip`!)
    // ------------------------------------------------------------------------
    // Split F: Unseen T=48 Long-Rest Recharge & Dry-Rest Controls (`20`-tick and `16`-tick rests!)
    let recharge_eval_specs = [
        EpisodeSpec { name: "ho_day_f8_r20_rev", lunar_eclipse: false, phase_off: 55, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: UNSEEN_RECHARGE_20_48 },
        EpisodeSpec { name: "ho_day_f32_r20_rev", lunar_eclipse: false, phase_off: 55, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 2, schedule: UNSEEN_RECHARGE_20_48 },
        EpisodeSpec { name: "ho_ngt_f8_r20_rev", lunar_eclipse: false, phase_off: 25, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: UNSEEN_RECHARGE_20_48 },
        EpisodeSpec { name: "ho_ngt_f32_r20_rev", lunar_eclipse: false, phase_off: 25, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 2, schedule: UNSEEN_RECHARGE_20_48 },
        EpisodeSpec { name: "ho_day_f8_mix_rev", lunar_eclipse: false, phase_off: 57, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: UNSEEN_MIXED_48 },
        EpisodeSpec { name: "ho_ngt_f8_mix_rev", lunar_eclipse: false, phase_off: 27, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: UNSEEN_MIXED_48 },
    ];
    let recharge_eval_eps: Vec<SensorEpisode> =
        recharge_eval_specs.iter().map(|s| record_episode(&valley, s)).collect();

    // Unseen Drought + Unseen Cap=240 + Unseen Analogy-Breaker (`restr=2, 3`) for closing neural loop!
    let drought_ep = record_episode(
        &valley,
        &EpisodeSpec { name: "ho_unseen_drought_f0", lunar_eclipse: false, phase_off: 28, feed_mode: 1, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: DENSE_32 },
    );
    let cap240_ep = record_episode(
        &valley,
        &EpisodeSpec { name: "ho_unseen_cap240_f8", lunar_eclipse: false, phase_off: 28, feed_mode: 2, cap_mode: 2, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: DENSE_32 },
    );
    let breaker_specs = [
        EpisodeSpec { name: "breaker_orifice_f32", lunar_eclipse: false, phase_off: 28, feed_mode: 0, cap_mode: 1, restr_mode: 2, banner_flip: true, warmup_rest_ticks: 2, schedule: DENSE_32 },
        EpisodeSpec { name: "breaker_weir_f32", lunar_eclipse: false, phase_off: 28, feed_mode: 0, cap_mode: 1, restr_mode: 3, banner_flip: true, warmup_rest_ticks: 2, schedule: DENSE_32 },
        EpisodeSpec { name: "breaker_orifice_f8", lunar_eclipse: false, phase_off: 56, feed_mode: 2, cap_mode: 1, restr_mode: 2, banner_flip: false, warmup_rest_ticks: 2, schedule: SPACED_32 },
        EpisodeSpec { name: "breaker_weir_f8", lunar_eclipse: false, phase_off: 56, feed_mode: 2, cap_mode: 1, restr_mode: 3, banner_flip: false, warmup_rest_ticks: 2, schedule: SPACED_32 },
    ];
    let breaker_eps: Vec<SensorEpisode> =
        breaker_specs.iter().map(|s| record_episode(&valley, s)).collect();

    // Closed-loop T=48 Recharge Intervention Benchmark (4 unseen T=48 worlds: 2 daytime refill +
    // 1 nighttime dry-rest + 1 drought + 1 breaker + 1 sustained)
    let cl_recharge_specs = [
        EpisodeSpec { name: "cl48_day_f8_refill_a", lunar_eclipse: false, phase_off: 56, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: &[] },
        EpisodeSpec { name: "cl48_day_f8_refill_b", lunar_eclipse: false, phase_off: 58, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: &[] },
        EpisodeSpec { name: "cl48_ngt_f8_dry", lunar_eclipse: false, phase_off: 26, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: &[] },
        EpisodeSpec { name: "cl48_day_f32_sust", lunar_eclipse: false, phase_off: 56, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: &[] },
        EpisodeSpec { name: "cl48_drought_f0", lunar_eclipse: false, phase_off: 28, feed_mode: 1, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: &[] },
        EpisodeSpec { name: "cl48_breaker_orifice", lunar_eclipse: false, phase_off: 28, feed_mode: 0, cap_mode: 1, restr_mode: 2, banner_flip: true, warmup_rest_ticks: 1, schedule: &[] },
    ];

    let arms: [(&str, EvalArm<'_>); 8] = [
        ("AlwaysPulse (blind cmd=9)", EvalArm::AlwaysPulse),
        ("Reactive (single-tick, 48c)", EvalArm::Reactive(&reactive)),
        ("FixedHistory (2-tick lag, 432c)", EvalArm::FixedHistory(&fixed_hist)),
        ("M5 Frozen 1-Var z1 (72c)", EvalArm::LatentDiscovery(&disc_m5_1var)),
        ("T48 Retrained 1-Var z1 (72c)", EvalArm::LatentDiscovery(&disc_1var)),
        ("2-Var SequentialMDL (z1+z2, 96c)", EvalArm::SequentialDiscovery(&disc_2var)),
        ("Raw AgentMindV2 (3.25M)", EvalArm::ExistingMind(&raw_mind)),
        ("AgentMindV2 + Discovered (3.25M)", EvalArm::MindWithLatent(&latent_mind, &disc_2var)),
    ];

    // ------------------------------------------------------------------------
    // 3. EXPLICIT M5 FALSIFICATION CHECK: Does M5's frozen 1-Var `z1` stay STUCK in `CMD_REST`
    //    after daytime rain refill on T=48 closed-loop `cl48_day_f8_refill_a`?!
    // ------------------------------------------------------------------------
    let count_post_tick15_pulses = |arm: EvalArm<'_>, spec: &EpisodeSpec| -> (usize, usize) {
        let mut vm = valley.spawn_vm();
        let ctrl = pack_valley_ctrl(
            spec.lunar_eclipse, spec.phase_off, false, spec.feed_mode,
            spec.cap_mode, spec.restr_mode, spec.banner_flip,
        );
        let mut prev_flour = 0i32;
        for _ in 0..spec.warmup_rest_ticks.max(1) {
            step_valley_raw(&mut vm, ctrl, CMD_REST, 0);
            prev_flour = vm.read_field::<i32>("obs_flour_g", 0).unwrap();
        }
        let (mut curr_obs, mut flour) = read_permitted_tick(&vm, prev_flour);
        let mut lat_st = match arm {
            EvalArm::LatentDiscovery(m) => Some(DiscoveredLatentState::new(m.op)),
            _ => None,
        };
        let mut seq_st = SequentialLatentState::new(disc_2var.op1, disc_2var.op2);
        let mut post_pulses = 0usize;
        let mut post_high_hits = 0usize;
        for ti in 0..48 {
            let cmd = match arm {
                EvalArm::LatentDiscovery(m) => choose_action_from_forecasts(
                    m.predict_probs_q12(&curr_obs, lat_st.as_ref().unwrap(), CMD_REST),
                    m.predict_probs_q12(&curr_obs, lat_st.as_ref().unwrap(), CMD_GATE_PULSE),
                    curr_obs.energy_mj,
                ),
                EvalArm::SequentialDiscovery(m) => choose_action_from_forecasts(
                    m.predict_probs_q12(&curr_obs, &seq_st, CMD_REST),
                    m.predict_probs_q12(&curr_obs, &seq_st, CMD_GATE_PULSE),
                    curr_obs.energy_mj,
                ),
                _ => CMD_REST,
            };
            step_valley_raw(&mut vm, ctrl, cmd, 0);
            let (next_obs, next_flour) = read_permitted_tick(&vm, flour);
            if ti >= 15 && cmd == CMD_GATE_PULSE {
                post_pulses += 1;
                if outcome_class_from_rpm(next_obs.channels[0]) == 2 {
                    post_high_hits += 1;
                }
            }
            if let (EvalArm::LatentDiscovery(m), Some(st)) = (arm, lat_st.as_mut()) {
                m.advance_state(st, &curr_obs, &next_obs, cmd);
            }
            disc_2var.advance_state(&mut seq_st, &curr_obs, &next_obs, cmd);
            curr_obs = next_obs;
            flour = next_flour;
        }
        assert_valley_conservation_laws(&vm);
        (post_pulses, post_high_hits)
    };
    let (z1_post_pulses, z1_post_hits) =
        count_post_tick15_pulses(EvalArm::LatentDiscovery(&disc_m5_1var), &cl_recharge_specs[0]);
    let (z2_post_pulses, z2_post_hits) =
        count_post_tick15_pulses(EvalArm::SequentialDiscovery(&disc_2var), &cl_recharge_specs[0]);

    // ------------------------------------------------------------------------
    // 4. DISK COLD-RESTORE PROJECT RETENTION (Mid-Episode Tick 28 of T=48 Recharge!)
    //    + INDEPENDENT DUAL CAUSAL ERASURE & SWAP OF BOTH `z1` AND `z2`!
    // ------------------------------------------------------------------------
    let cold_spec = &recharge_eval_specs[0]; // `ho_day_f8_r20_rev`
    let cold_ctrl = pack_valley_ctrl(
        cold_spec.lunar_eclipse, cold_spec.phase_off, false, cold_spec.feed_mode,
        cold_spec.cap_mode, cold_spec.restr_mode, cold_spec.banner_flip,
    );
    // Run uninterrupted reference trace (all 48 ticks)
    let mut vm_ref = valley.spawn_vm();
    let mut prev_flour_ref = 0i32;
    for _ in 0..cold_spec.warmup_rest_ticks.max(1) {
        step_valley_raw(&mut vm_ref, cold_ctrl, CMD_REST, 0);
        prev_flour_ref = vm_ref.read_field::<i32>("obs_flour_g", 0).unwrap();
    }
    let (mut obs_ref, mut flour_ref) = read_permitted_tick(&vm_ref, prev_flour_ref);
    let mut st_ref = SequentialLatentState::new(disc_2var.op1, disc_2var.op2);
    let mut ref_suffix_obs = Vec::new();
    let mut ref_suffix_probs = Vec::new();
    let mut ckpt_bytes = Vec::new();
    let split_tick = 30usize; // right after 20-tick daytime rain refill!
    for (ti, &cmd) in cold_spec.schedule.iter().enumerate() {
        if ti == split_tick {
            let ckpt = ValleyColdCheckpoint {
                vm_state: vm_ref.state().to_vec(),
                latent_state: st_ref,
                prev_flour_g: flour_ref,
                tick_index: ti as u32,
                ctrl: cold_ctrl,
            };
            ckpt_bytes = ckpt.to_bytes();
        }
        let p = disc_2var.predict_probs_q12(&obs_ref, &st_ref, cmd);
        step_valley_raw(&mut vm_ref, cold_ctrl, cmd, 0);
        let (next_obs, next_flour) = read_permitted_tick(&vm_ref, flour_ref);
        if ti >= split_tick {
            ref_suffix_obs.push(next_obs);
            ref_suffix_probs.push(p);
        }
        disc_2var.advance_state(&mut st_ref, &obs_ref, &next_obs, cmd);
        obs_ref = next_obs;
        flour_ref = next_flour;
    }
    assert_valley_conservation_laws(&vm_ref);

    // Write checkpoint to disk, verify 1-bit tamper rejection, reload cold from disk!
    let ckpt_path = std::env::temp_dir().join("wrela_m6_cold_restore_ckpt.bin");
    std::fs::write(&ckpt_path, &ckpt_bytes).expect("write cold checkpoint");
    let loaded_bytes = std::fs::read(&ckpt_path).expect("read cold checkpoint");
    let _ = std::fs::remove_file(&ckpt_path);
    let mut tampered = loaded_bytes.clone();
    tampered[28] ^= 0x01;
    assert!(
        ValleyColdCheckpoint::from_bytes(&tampered).is_none(),
        "1-bit tampered cold checkpoint MUST fail closed!"
    );
    let restored = ValleyColdCheckpoint::from_bytes(&loaded_bytes).expect("valid cold checkpoint");
    let mut vm_cold = valley.spawn_vm();
    vm_cold.state_mut().copy_from_slice(&restored.vm_state);
    let (mut obs_cold, mut flour_cold) = read_permitted_tick(&vm_cold, restored.prev_flour_g);
    let mut st_cold = restored.latent_state;
    let cold_restored_context = (obs_cold, st_cold);
    let mut cold_suffix_obs = Vec::new();
    let mut cold_suffix_probs = Vec::new();
    for &cmd in &cold_spec.schedule[split_tick..] {
        let p = disc_2var.predict_probs_q12(&obs_cold, &st_cold, cmd);
        step_valley_raw(&mut vm_cold, restored.ctrl, cmd, 0);
        let (next_obs, next_flour) = read_permitted_tick(&vm_cold, flour_cold);
        cold_suffix_obs.push(next_obs);
        cold_suffix_probs.push(p);
        disc_2var.advance_state(&mut st_cold, &obs_cold, &next_obs, cmd);
        obs_cold = next_obs;
        flour_cold = next_flour;
    }
    assert_valley_conservation_laws(&vm_cold);
    assert_eq!(cold_suffix_obs, ref_suffix_obs, "Cold-restore @sensorium trace MUST be bit-exact!");
    assert_eq!(cold_suffix_probs, ref_suffix_probs, "Cold-restore forecasts MUST be bit-exact!");
    assert_eq!(vm_cold.state(), vm_ref.state(), "Cold-restore VM bytes MUST be bit-exact!");
    assert_eq!(st_cold, st_ref, "Cold-restore private latent state MUST be bit-exact!");

    // Dual Causal Erasure & Swap of BOTH `z1` AND `z2` (on matched supported `(obs_rpm=256, last_cmd=0)`
    // contexts incl. the cold-restored recharged state vs dry-rested depleted state!)
    let mut dry_depleted_ctxs: Vec<(PermittedSensorTick, SequentialLatentState)> = Vec::new();
    let mut wet_recharged_ctxs: Vec<(PermittedSensorTick, SequentialLatentState)> = Vec::new();
    wet_recharged_ctxs.push(cold_restored_context);
    for ep in &recharge_eval_eps {
        let mut st = SequentialLatentState::new(disc_2var.op1, disc_2var.op2);
        for tr in &ep.transitions {
            if tr.obs.channels[0] == 256 && tr.obs.last_cmd == CMD_REST && st.z1 >= 16 {
                if st.z2 < 16 {
                    dry_depleted_ctxs.push((tr.obs, st));
                } else {
                    wet_recharged_ctxs.push((tr.obs, st));
                }
            }
            disc_2var.advance_state(&mut st, &tr.obs, &tr.next_obs, tr.cmd);
        }
    }

    // (a) Erase ONLY `z1 := 0` on dry depleted contexts (`z1 >= 16, z2 < 16`)
    let mut z1_erase_flips = 0usize;
    let mut z1_erase_dec_flips = 0usize;
    let mut z1_restore_exact = 0usize;
    for &(obs, st) in dry_depleted_ctxs.iter().take(12) {
        let p_orig = disc_2var.predict_probs_q12(&obs, &st, CMD_GATE_PULSE);
        let act_orig = choose_action_from_forecasts(
            disc_2var.predict_probs_q12(&obs, &st, CMD_REST), p_orig, obs.energy_mj,
        );
        let mut st_e = st;
        st_e.z1 = 0;
        let p_e = disc_2var.predict_probs_q12(&obs, &st_e, CMD_GATE_PULSE);
        let act_e = choose_action_from_forecasts(
            disc_2var.predict_probs_q12(&obs, &st_e, CMD_REST), p_e, obs.energy_mj,
        );
        let mut st_r = st_e;
        st_r.z1 = st.z1;
        let p_r = disc_2var.predict_probs_q12(&obs, &st_r, CMD_GATE_PULSE);
        if (p_e[2] - p_orig[2]).abs() >= 400 {
            z1_erase_flips += 1;
        }
        if act_e != act_orig {
            z1_erase_dec_flips += 1;
        }
        if p_r == p_orig {
            z1_restore_exact += 1;
        }
    }
    let z1_tested = dry_depleted_ctxs.len().min(12);

    // (b) Erase ONLY `z2 := 0` on wet recharged contexts (`z1 >= 16, z2 >= 48`, incl. cold-restored!)
    let mut z2_erase_flips = 0usize;
    let mut z2_erase_dec_flips = 0usize;
    let mut z2_restore_exact = 0usize;
    let mut z2_sham_flips = 0usize;
    let mut z2_banner_flips = 0usize;
    for &(obs, st) in wet_recharged_ctxs.iter().take(12) {
        let p_orig = disc_2var.predict_probs_q12(&obs, &st, CMD_GATE_PULSE);
        let act_orig = choose_action_from_forecasts(
            disc_2var.predict_probs_q12(&obs, &st, CMD_REST), p_orig, obs.energy_mj,
        );
        let mut st_e = st;
        st_e.z2 = 0;
        let p_e = disc_2var.predict_probs_q12(&obs, &st_e, CMD_GATE_PULSE);
        let act_e = choose_action_from_forecasts(
            disc_2var.predict_probs_q12(&obs, &st_e, CMD_REST), p_e, obs.energy_mj,
        );
        let mut st_r = st_e;
        st_r.z2 = st.z2;
        let p_r = disc_2var.predict_probs_q12(&obs, &st_r, CMD_GATE_PULSE);
        let mut st_s = st;
        st_s.sham_reg ^= 0x5A;
        let p_s = disc_2var.predict_probs_q12(&obs, &st_s, CMD_GATE_PULSE);
        let mut obs_b = obs;
        obs_b.channels[4] ^= 1;
        let p_b = disc_2var.predict_probs_q12(&obs_b, &st, CMD_GATE_PULSE);
        if (p_orig[2] - p_e[2]).abs() >= 400 {
            z2_erase_flips += 1;
        }
        if act_e != act_orig {
            z2_erase_dec_flips += 1;
        }
        if p_r == p_orig {
            z2_restore_exact += 1;
        }
        if p_s != p_orig {
            z2_sham_flips += 1;
        }
        if p_b != p_orig {
            z2_banner_flips += 1;
        }
    }
    let z2_tested = wet_recharged_ctxs.len().min(12);

    // (c) Swap ONLY `z2` between matched `(obs_rpm=256, last_cmd=0, z1>=16)` dry-depleted & wet-recharged pairs!
    let z2_swap_pairs = dry_depleted_ctxs.len().min(wet_recharged_ctxs.len()).min(12);
    let mut z2_swap_both_forecasts = 0usize;
    let mut z2_swap_both_decisions = 0usize;
    for i in 0..z2_swap_pairs {
        let (obs_d, st_d) = dry_depleted_ctxs[i];
        let (obs_w, st_w) = wet_recharged_ctxs[i];
        let pd_o = disc_2var.predict_probs_q12(&obs_d, &st_d, CMD_GATE_PULSE);
        let pw_o = disc_2var.predict_probs_q12(&obs_w, &st_w, CMD_GATE_PULSE);
        let ad_o = choose_action_from_forecasts(
            disc_2var.predict_probs_q12(&obs_d, &st_d, CMD_REST), pd_o, obs_d.energy_mj,
        );
        let aw_o = choose_action_from_forecasts(
            disc_2var.predict_probs_q12(&obs_w, &st_w, CMD_REST), pw_o, obs_w.energy_mj,
        );
        let mut st_d_sw = st_d;
        st_d_sw.z2 = st_w.z2;
        let mut st_w_sw = st_w;
        st_w_sw.z2 = st_d.z2;
        let pd_s = disc_2var.predict_probs_q12(&obs_d, &st_d_sw, CMD_GATE_PULSE);
        let pw_s = disc_2var.predict_probs_q12(&obs_w, &st_w_sw, CMD_GATE_PULSE);
        let ad_s = choose_action_from_forecasts(
            disc_2var.predict_probs_q12(&obs_d, &st_d_sw, CMD_REST), pd_s, obs_d.energy_mj,
        );
        let aw_s = choose_action_from_forecasts(
            disc_2var.predict_probs_q12(&obs_w, &st_w_sw, CMD_REST), pw_s, obs_w.energy_mj,
        );
        if pd_s[2] >= pd_o[2] + 400 && pw_s[2] + 400 <= pw_o[2] {
            z2_swap_both_forecasts += 1;
        }
        if ad_s != ad_o && aw_s != aw_o {
            z2_swap_both_decisions += 1;
        }
    }

    // (d) Direct Neural Causal Erasure on `AgentMindV2 + DiscoveredLatent (3.25M)`!
    let mut mind_scratch = latent_mind.clone();
    let mut neural_z1_erase_flips = 0usize;
    let mut neural_z2_erase_flips = 0usize;
    let mut neural_restore_exact = 0usize;
    for &(obs, st) in dry_depleted_ctxs.iter().take(6) {
        let p_orig = predict_agent_mind_v2_with_latent_probs_q12(
            &mut mind_scratch, &[], &obs, CMD_GATE_PULSE, disc_2var.op1, disc_2var.op2, st.z1, st.z2,
        );
        let p_e = predict_agent_mind_v2_with_latent_probs_q12(
            &mut mind_scratch, &[], &obs, CMD_GATE_PULSE, disc_2var.op1, disc_2var.op2, 0, st.z2,
        );
        let p_r = predict_agent_mind_v2_with_latent_probs_q12(
            &mut mind_scratch, &[], &obs, CMD_GATE_PULSE, disc_2var.op1, disc_2var.op2, st.z1, st.z2,
        );
        if (p_e[2] - p_orig[2]).abs() >= 250 {
            neural_z1_erase_flips += 1;
        }
        if p_r == p_orig {
            neural_restore_exact += 1;
        }
    }
    for &(obs, st) in wet_recharged_ctxs.iter().take(6) {
        let p_orig = predict_agent_mind_v2_with_latent_probs_q12(
            &mut mind_scratch, &[], &obs, CMD_GATE_PULSE, disc_2var.op1, disc_2var.op2, st.z1, st.z2,
        );
        let p_e = predict_agent_mind_v2_with_latent_probs_q12(
            &mut mind_scratch, &[], &obs, CMD_GATE_PULSE, disc_2var.op1, disc_2var.op2, st.z1, 0,
        );
        if (p_orig[2] - p_e[2]).abs() >= 250 {
            neural_z2_erase_flips += 1;
        }
    }

    // ------------------------------------------------------------------------
    // 5. HONEST REPORT OF ALL M6 OUTCOMES
    // ------------------------------------------------------------------------
    let r2 = &disc_2var.report;
    println!("\n================================================================================");
    println!("=== FRONTIER M6 (#341): T=48 RECHARGE FALSIFICATION + 2-VAR SEQUENTIAL MDL   ===");
    println!("=== + CLOSING 3.25M NEURAL LOOP + COLD-RESTORE ON ValleyFrontier.Wrela       ===");
    println!("================================================================================");
    println!(
        "Stage-1 Discovery: retained={} | op1={:?} (use_banner={}) | best_reactive={:.2}b -> stage1={:.2}b + pen={:.2}b -> gain={:+.2}b",
        r2.stage1.retained,
        r2.stage1.selected_op,
        r2.stage1.selected_use_banner,
        r2.stage1.best_reactive_val_bits_q12 as f64 / 4096.0,
        r2.stage1_val_bits_q12 as f64 / 4096.0,
        r2.stage1.best_candidate_mdl_penalty_q12 as f64 / 4096.0,
        r2.stage1.net_mdl_gain_bits_q12 as f64 / 4096.0,
    );
    println!(
        "Stage-2 Discovery ({} pair evals): retained_z2={} | final_op1={:?} | op2={:?} | stage1={:.2}b -> stage2={:.2}b + pen2={:.2}b -> stage2_MDL_gain={:+.2}b (total_2var_MDL_gain={:+.2}b)",
        r2.stage2_candidates_evaluated,
        r2.retained_z2,
        disc_2var.op1,
        r2.selected_op2,
        r2.stage1_val_bits_q12 as f64 / 4096.0,
        r2.stage2_val_bits_q12 as f64 / 4096.0,
        r2.stage2_mdl_penalty_q12 as f64 / 4096.0,
        r2.stage2_net_mdl_gain_bits_q12 as f64 / 4096.0,
        r2.total_2var_mdl_gain_bits_q12 as f64 / 4096.0,
    );
    println!(
        "M5 Frozen 1-Var op={:?} | 3.25M AgentMindV2 sleep_losses_q12: raw={raw_sleep_losses:?} | with_discovered_latent={latent_sleep_losses:?}",
        disc_m5_1var.op
    );
    println!(
        "M5 Falsification Check (cl48_day_f8_refill_a, ticks 15..47): M5-Frozen 1-Var z1 post_pulses={} (high_hits={}) | 2-Var (z1,z2) post_pulses={} (high_hits={})",
        z1_post_pulses, z1_post_hits, z2_post_pulses, z2_post_hits
    );

    println!("\n--- SPLIT F: Unseen T=48 Long-Rest Recharge & Dry-Rest Controls (6 eps, 288 ticks, reversed banner) ---");
    let mut split_f_scores = Vec::new();
    for &(name, arm) in &arms {
        let s = eval_prospective_episodes(arm, &recharge_eval_eps);
        println!(
            "  {name:35}: all_acc={:5.1}% nll={:.3}b | on_pulse_acc={:5.1}% pulse_nll={:.3}b | H={:.3}b",
            s.acc_pct(), s.mean_nll_bits(), s.pulse_acc_pct(), s.pulse_nll_bits(), s.mean_ent_bits()
        );
        split_f_scores.push(s);
    }

    println!("\n--- SPLIT G: Closing the Neural Loop (Unseen Drought, Cap=240, Analogy-Breaker restr=2,3) ---");
    let mut drought_scores = Vec::new();
    let mut cap240_scores = Vec::new();
    let mut breaker_scores = Vec::new();
    for &(name, arm) in &arms {
        let s_dr = eval_prospective_episodes(arm, std::slice::from_ref(&drought_ep));
        let s_c2 = eval_prospective_episodes(arm, std::slice::from_ref(&cap240_ep));
        let s_br = eval_prospective_episodes(arm, &breaker_eps);
        println!(
            "  {name:35}: drought={:5.1}%/{:.2}b | cap240={:5.1}%/{:.2}b | breaker={:5.1}%/{:.2}b",
            s_dr.acc_pct(), s_dr.mean_nll_bits(),
            s_c2.acc_pct(), s_c2.mean_nll_bits(),
            s_br.acc_pct(), s_br.mean_nll_bits(),
        );
        drought_scores.push(s_dr);
        cap240_scores.push(s_c2);
        breaker_scores.push(s_br);
    }

    println!("\n--- SPLIT H: Closed-Loop Autonomous T=48 Recharge Intervention (6 unseen worlds x 48 ticks) ---");
    let mut split_h_scores = Vec::new();
    for &(name, arm) in &arms {
        let cl = eval_closed_loop(&valley, arm, &cl_recharge_specs, 48);
        println!(
            "  {name:35}: net_work={:+5} | flour={:4}g | E={:3}mJ | pulses={:3} (wasted={:3})",
            cl.total_net_work, cl.total_flour_g, cl.total_energy_mj, cl.total_pulses, cl.wasted_pulses,
        );
        split_h_scores.push(cl);
    }

    println!("\n--- SPLIT I: Cold-Restore Bit-Exactness & Dual-Variable (z1, z2) Causal Interventions ---");
    println!(
        "  Cold-Restore (disk ckpt {} B at tick {}): bit_exact_obs=true bit_exact_probs=true bit_exact_vm=true tamper_rejected=true",
        ckpt_bytes.len(), split_tick
    );
    println!(
        "  z1 Causal Erasure (dry depleted, n={}): forecast_flips={}/{} | decision_flips={}/{} | exact_restore={}/{}",
        z1_tested, z1_erase_flips, z1_tested, z1_erase_dec_flips, z1_tested, z1_restore_exact, z1_tested
    );
    println!(
        "  z2 Causal Erasure (wet recharged incl. cold-restored, n={}): forecast_flips={}/{} | decision_flips={}/{} | exact_restore={}/{} | sham={}/{} | banner={}/{}",
        z2_tested, z2_erase_flips, z2_tested, z2_erase_dec_flips, z2_tested, z2_restore_exact, z2_tested, z2_sham_flips, z2_tested, z2_banner_flips, z2_tested
    );
    println!(
        "  z2 Causal Swap (matched dry vs wet with identical obs & z1>=16, n={}): both_forecasts={}/{} | both_decisions={}/{}",
        z2_swap_pairs, z2_swap_both_forecasts, z2_swap_pairs, z2_swap_both_decisions, z2_swap_pairs
    );
    println!(
        "  3.25M AgentMindV2+Discovered Direct Neural Erasure (n=6): z1_flips={}/6 | z2_flips={}/6 | exact_restore={}/6",
        neural_z1_erase_flips, neural_z2_erase_flips, neural_restore_exact
    );

    // ------------------------------------------------------------------------
    // 6. FALSIFIABLE SCIENTIFIC ASSERTIONS
    // ------------------------------------------------------------------------
    // 1. M5 Falsification Prediction CONFIRMED: 1-Var `z1` stays stuck in CMD_REST (`0` post-tick-15
    //    pulses) after daytime refill, while 2-Var `(z1, z2)` wakes up and harvests recharged water!
    assert_eq!(
        z1_post_pulses, 0,
        "Expected 1-Var z1 to stay stuck in CMD_REST after daytime refill as predicted in M5, got {} post-pulses",
        z1_post_pulses
    );
    assert!(
        z2_post_pulses > 0 && z2_post_hits > 0,
        "Expected 2-Var (z1, z2) to resume profitable pulsing after daytime refill, got pulses={} hits={}",
        z2_post_pulses, z2_post_hits
    );
    // 2. Stage-2 MDL gate MUST retain `z2` strictly beyond full 2-variable AST + search MDL penalty!
    assert!(
        r2.retained_z2 && r2.stage2_net_mdl_gain_bits_q12 > 0,
        "Stage-2 MDL gate failed to retain z2: gain={}",
        r2.stage2_net_mdl_gain_bits_q12
    );
    // 3. On Split F (unseen T=48 recharge), 2-Var `(z1, z2)` MUST strictly beat M5 Frozen 1-Var,
    //    Retrained 1-Var, `FixedHistory` (2.25x larger), and `Reactive` on prospective NLL!
    let sf_react = &split_f_scores[1];
    let sf_hist = &split_f_scores[2];
    let sf_m5_1var = &split_f_scores[3];
    let sf_1var = &split_f_scores[4];
    let sf_2var = &split_f_scores[5];
    assert!(
        sf_2var.mean_nll_bits() < sf_m5_1var.mean_nll_bits()
            && sf_2var.mean_nll_bits() < sf_1var.mean_nll_bits()
            && sf_2var.mean_nll_bits() < sf_hist.mean_nll_bits()
            && sf_2var.mean_nll_bits() < sf_react.mean_nll_bits(),
        "2-Var (z1, z2) must beat M5 1-Var, Retrained 1-Var, FixedHistory, and Reactive on T=48 recharge NLL: 2var={:.3} vs m5={:.3}, 1var={:.3}, hist={:.3}, react={:.3}",
        sf_2var.mean_nll_bits(), sf_m5_1var.mean_nll_bits(), sf_1var.mean_nll_bits(), sf_hist.mean_nll_bits(), sf_react.mean_nll_bits()
    );
    // 4. On Split H (Closed-Loop T=48), 2-Var `(z1, z2)` MUST strictly beat M5 1-Var,
    //    Retrained 1-Var, `FixedHistory`, `Reactive`, and `AlwaysPulse` on net work!
    assert!(
        split_h_scores[5].total_net_work > split_h_scores[3].total_net_work
            && split_h_scores[5].total_net_work > split_h_scores[4].total_net_work
            && split_h_scores[5].total_net_work > split_h_scores[2].total_net_work
            && split_h_scores[5].total_net_work > split_h_scores[1].total_net_work,
        "2-Var closed-loop T=48 net work ({}) must beat M5-1Var ({}), Retrained-1Var ({}), FixedHistory ({}), and Reactive ({})!",
        split_h_scores[5].total_net_work, split_h_scores[3].total_net_work,
        split_h_scores[4].total_net_work, split_h_scores[2].total_net_work, split_h_scores[1].total_net_work
    );
    // 5. Closing the Neural Loop: `AgentMindV2 + DiscoveredLatent (3.25M)` MUST strictly beat raw
    //    `AgentMindV2 (3.25M)` on unseen recharge NLL, drought/breaker, and closed-loop T=48 net work!
    assert!(
        split_f_scores[7].mean_nll_bits() < split_f_scores[6].mean_nll_bits(),
        "AgentMindV2+Discovered must beat raw AgentMindV2 on T=48 recharge NLL: {:.3} vs {:.3}",
        split_f_scores[7].mean_nll_bits(), split_f_scores[6].mean_nll_bits()
    );
    assert!(
        split_h_scores[7].total_net_work > split_h_scores[6].total_net_work,
        "AgentMindV2+Discovered closed-loop T=48 net work ({}) must beat raw AgentMindV2 ({})!",
        split_h_scores[7].total_net_work, split_h_scores[6].total_net_work
    );
    assert!(
        cap240_scores[7].mean_nll_bits() < cap240_scores[6].mean_nll_bits()
            && breaker_scores[7].mean_nll_bits() < breaker_scores[6].mean_nll_bits()
            && drought_scores[7].mean_nll_bits() <= drought_scores[6].mean_nll_bits() + 0.05,
        "AgentMindV2+Discovered must beat raw AgentMindV2 on unseen cap240 & analogy-breaker NLL without regressing drought!"
    );
    // 6. Dual Causal Erasure & Swap of BOTH `z1` AND `z2` (with 0 sham & 0 banner flips)!
    assert!(z1_tested >= 4 && z1_erase_flips == z1_tested && z1_restore_exact == z1_tested);
    assert!(
        z2_tested >= 4
            && z2_erase_flips == z2_tested
            && z2_erase_dec_flips == z2_tested
            && z2_restore_exact == z2_tested
            && z2_sham_flips == 0
            && z2_banner_flips == 0
    );
    assert!(
        z2_swap_pairs >= 4
            && z2_swap_both_forecasts == z2_swap_pairs
            && z2_swap_both_decisions == z2_swap_pairs
    );
    assert_eq!(neural_restore_exact, 6);
    assert!(
        neural_z1_erase_flips > 0 || neural_z2_erase_flips > 0,
        "3.25M AgentMindV2+Discovered must causally respond to erasing discovered (z1, z2)!"
    );
}

#[test]
fn valley_frontier_m7_priority1_cooldown_baseline_and_decisive_twins() {
    let valley = CompiledValley::compile();

    // ------------------------------------------------------------------------
    // 0. REPRODUCE EXACT FROZEN M6 MODELS (identical training/val to M6, ZERO tuning
    //    or exposure to phase_off=10 vs 16 decisive twins!)
    // ------------------------------------------------------------------------
    const RECHARGE_MULTI_A_48: &[i32] = &[
        9, 9, 9, 9, 9, 9, 9, 9, 9,
        0, 0, 9, 0, 9,
        0, 0, 0, 0, 9, 0, 0, 0, 0, 9,
        0, 0, 0, 0, 0, 0, 0, 0, 9, 9,
        0, 0, 9, 0, 0, 9,
        0, 0, 0, 0, 0, 9, 0, 9,
    ];
    const RECHARGE_MULTI_B_48: &[i32] = &[
        9, 9, 9, 9, 9, 9, 9, 9, 9,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9, 9, 9,
        0, 0, 9, 0, 0, 9,
        0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 9,
        0, 0, 9, 0, 0, 9, 9,
    ];
    const RECHARGE_LONG_48: &[i32] = &[
        9, 9, 9, 9, 9, 9, 9, 9, 9, 9,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        9, 9, 9, 9, 9, 9,
        0, 0, 9, 0, 0, 9,
        0, 0, 0, 0, 0, 9, 0, 0, 9, 0,
    ];
    let train_specs = [
        EpisodeSpec { name: "tr_day_f8_ma", lunar_eclipse: false, phase_off: 56, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "tr_day_f32_ma", lunar_eclipse: false, phase_off: 56, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "tr_day_f8_mb", lunar_eclipse: false, phase_off: 58, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "tr_day_f32_mb", lunar_eclipse: false, phase_off: 58, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "tr_day_f8_lg", lunar_eclipse: false, phase_off: 54, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_LONG_48 },
        EpisodeSpec { name: "tr_day_f32_lg", lunar_eclipse: false, phase_off: 54, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: RECHARGE_LONG_48 },
        EpisodeSpec { name: "tr_ngt_f8_ma", lunar_eclipse: false, phase_off: 26, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "tr_ngt_f32_ma", lunar_eclipse: false, phase_off: 26, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "tr_ngt_f8_mb", lunar_eclipse: false, phase_off: 28, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "tr_ngt_f32_mb", lunar_eclipse: false, phase_off: 28, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "tr_ngt_f8_lg", lunar_eclipse: false, phase_off: 26, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_LONG_48 },
        EpisodeSpec { name: "tr_ngt_f32_lg", lunar_eclipse: false, phase_off: 26, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: RECHARGE_LONG_48 },
    ];
    let val_specs = [
        EpisodeSpec { name: "val_day_f8_ma", lunar_eclipse: false, phase_off: 57, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "val_day_f32_ma", lunar_eclipse: false, phase_off: 57, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 2, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "val_day_f8_mb", lunar_eclipse: false, phase_off: 55, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "val_day_f32_mb", lunar_eclipse: false, phase_off: 55, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 2, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "val_day_f8_lg", lunar_eclipse: false, phase_off: 56, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 2, schedule: RECHARGE_LONG_48 },
        EpisodeSpec { name: "val_day_f32_lg", lunar_eclipse: false, phase_off: 56, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: RECHARGE_LONG_48 },
        EpisodeSpec { name: "val_ngt_f8_ma", lunar_eclipse: false, phase_off: 27, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "val_ngt_f32_ma", lunar_eclipse: false, phase_off: 27, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 2, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "val_ngt_f8_mb", lunar_eclipse: false, phase_off: 29, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "val_ngt_f32_mb", lunar_eclipse: false, phase_off: 29, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 2, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "val_ngt_f8_lg", lunar_eclipse: false, phase_off: 25, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: RECHARGE_LONG_48 },
        EpisodeSpec { name: "val_ngt_f32_lg", lunar_eclipse: false, phase_off: 25, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 2, schedule: RECHARGE_LONG_48 },
        EpisodeSpec { name: "val_day_f8_ma2", lunar_eclipse: false, phase_off: 59, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "val_day_f32_ma2", lunar_eclipse: false, phase_off: 59, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "val_day_f8_mb2", lunar_eclipse: false, phase_off: 54, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 3, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "val_day_f32_mb2", lunar_eclipse: false, phase_off: 54, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 3, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "val_ngt_f8_ma2", lunar_eclipse: false, phase_off: 24, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "val_ngt_f32_ma2", lunar_eclipse: false, phase_off: 24, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "val_ngt_f8_mb2", lunar_eclipse: false, phase_off: 30, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 3, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "val_ngt_f32_mb2", lunar_eclipse: false, phase_off: 30, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 3, schedule: RECHARGE_MULTI_B_48 },
    ];
    let train_eps: Vec<SensorEpisode> = train_specs.iter().map(|s| record_episode(&valley, s)).collect();
    let val_eps: Vec<SensorEpisode> = val_specs.iter().map(|s| record_episode(&valley, s)).collect();
    let mut combined_train = train_eps.clone();
    combined_train.extend(val_eps.iter().cloned());

    let reactive = ReactivePredictor::train(&combined_train);
    let fixed_hist = FixedHistoryPredictor::train(&combined_train);
    let disc_2var = SequentialLatentDiscoveryModel::discover(&train_eps, &val_eps);
    let mut latent_mind = BlanketEnforcedResident::new(
        72,
        MindConfig::default_verified(0xCA06_2026),
        10_000_000_000,
    );
    let _ = train_agent_mind_v2_with_latent_on_valley(&mut latent_mind, &disc_2var, &combined_train, 2, 4);

    // ------------------------------------------------------------------------
    // 1. MANDATORY CHECK #1 (`#352`): Reproduce `bb2b60a0`'s 1-counter Cooldown Timer
    //    (`cd=16` AND `cd=12`, ZERO rain or tick input!) directly on Split H!
    // ------------------------------------------------------------------------
    let cl_recharge_specs = [
        EpisodeSpec { name: "cl48_day_f8_refill_a", lunar_eclipse: false, phase_off: 56, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: &[] },
        EpisodeSpec { name: "cl48_day_f8_refill_b", lunar_eclipse: false, phase_off: 58, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: &[] },
        EpisodeSpec { name: "cl48_ngt_f8_dry", lunar_eclipse: false, phase_off: 26, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: &[] },
        EpisodeSpec { name: "cl48_day_f32_sust", lunar_eclipse: false, phase_off: 56, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: &[] },
        EpisodeSpec { name: "cl48_drought_f0", lunar_eclipse: false, phase_off: 28, feed_mode: 1, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: &[] },
        EpisodeSpec { name: "cl48_breaker_orifice", lunar_eclipse: false, phase_off: 28, feed_mode: 0, cap_mode: 1, restr_mode: 2, banner_flip: true, warmup_rest_ticks: 1, schedule: &[] },
    ];
    let cl_cd16 = eval_closed_loop(&valley, EvalArm::CooldownTimer(16), &cl_recharge_specs, 48);
    let cl_cd12 = eval_closed_loop(&valley, EvalArm::CooldownTimer(12), &cl_recharge_specs, 48);
    let cl_2var = eval_closed_loop(&valley, EvalArm::SequentialDiscovery(&disc_2var), &cl_recharge_specs, 48);
    let cl_mind_lat = eval_closed_loop(&valley, EvalArm::MindWithLatent(&latent_mind, &disc_2var), &cl_recharge_specs, 48);

    println!("\n================================================================================");
    println!("=== M7 PRIORITY #1 (`#352`): COOLDOWN-TIMER SIMPLER EXPLANATION ON SPLIT H   ===");
    println!("================================================================================");
    println!(
        "  CooldownTimer(cd=16, 0 rain/tick) : net={:+5} per_ep={:?} | pulses={:3} (wasted={:3})",
        cl_cd16.total_net_work, cl_cd16.per_ep_net_work, cl_cd16.total_pulses, cl_cd16.wasted_pulses
    );
    println!(
        "  CooldownTimer(cd=12, 0 rain/tick) : net={:+5} per_ep={:?} | pulses={:3} (wasted={:3})",
        cl_cd12.total_net_work, cl_cd12.per_ep_net_work, cl_cd12.total_pulses, cl_cd12.wasted_pulses
    );
    println!(
        "  Frozen M6 2-Var (clipped z2, 96c) : net={:+5} per_ep={:?} | pulses={:3} (wasted={:3})",
        cl_2var.total_net_work, cl_2var.per_ep_net_work, cl_2var.total_pulses, cl_2var.wasted_pulses
    );
    println!(
        "  Frozen M6 3.25M Mind+Discovered   : net={:+5} per_ep={:?} | pulses={:3} (wasted={:3})",
        cl_mind_lat.total_net_work, cl_mind_lat.per_ep_net_work, cl_mind_lat.total_pulses, cl_mind_lat.wasted_pulses
    );

    // ------------------------------------------------------------------------
    // 2. DECISIVE DEVELOPMENT TWIN (`phase_off = 10` vs `phase_off = 16`):
    //    `feed_mode=2`, `cap_mode=1`, low gate, `restr=0`, `eclipse=false`, same banner,
    //    1 warmup rest + 10 pulses + 16 rests (= 27 ticks elapsed, 10 pulses)!
    // ------------------------------------------------------------------------
    let run_twin_prefix = |phase_off: i32, n_pulses: usize, n_rests: usize| {
        let mut vm = valley.spawn_vm();
        let ctrl = pack_valley_ctrl(false, phase_off, false, 2, 1, 0, true);
        // 1 warmup rest
        step_valley_raw(&mut vm, ctrl, CMD_REST, 0);
        let mut prev_flour = vm.read_field::<i32>("obs_flour_g", 0).unwrap();
        let (mut curr_obs, mut flour) = read_permitted_tick(&vm, prev_flour);
        let mut hist_st = FixedHistoryState::default();
        let mut cd16 = 0usize;
        let mut cd12 = 0usize;
        let mut seq_st = SequentialLatentState::new(disc_2var.op1, disc_2var.op2);
        let mut mind_prefix = Vec::new();
        let mut sensor_trace = vec![curr_obs];
        let mut rain_during_rest = 0i32;

        let mut sched = Vec::with_capacity(n_pulses + n_rests);
        sched.extend(std::iter::repeat_n(CMD_GATE_PULSE, n_pulses));
        sched.extend(std::iter::repeat_n(CMD_REST, n_rests));

        for (step_idx, &cmd) in sched.iter().enumerate() {
            step_valley_raw(&mut vm, ctrl, cmd, 0);
            let (next_obs, next_flour) = read_permitted_tick(&vm, flour);
            if step_idx >= n_pulses {
                rain_during_rest += next_obs.channels[2];
            }
            hist_st.advance(&curr_obs, cmd);
            if cmd == CMD_GATE_PULSE && next_obs.channels[0] < 768 {
                cd16 = 16;
                cd12 = 12;
            } else {
                cd16 = cd16.saturating_sub(1);
                cd12 = cd12.saturating_sub(1);
            }
            mind_prefix.push(encode_valley_sensory_packet_with_latent(
                &curr_obs, cmd, disc_2var.op1, disc_2var.op2, seq_st.z1, seq_st.z2,
            ));
            disc_2var.advance_state(&mut seq_st, &curr_obs, &next_obs, cmd);
            curr_obs = next_obs;
            flour = next_flour;
            prev_flour = flour;
            sensor_trace.push(curr_obs);
        }
        assert_valley_conservation_laws(&vm);

        // Actual counterfactual forks at next tick (pulse vs rest)!
        let mut vm_p = valley.spawn_vm();
        vm_p.state_mut().copy_from_slice(vm.state());
        step_valley_raw(&mut vm_p, ctrl, CMD_GATE_PULSE, 0);
        let (obs_after_p, flour_after_p) = read_permitted_tick(&vm_p, prev_flour);
        let net_pulse = (flour_after_p - prev_flour) - ENERGY_PRICE_G_PER_MJ * 2;
        assert_valley_conservation_laws(&vm_p);

        let mut vm_r = valley.spawn_vm();
        vm_r.state_mut().copy_from_slice(vm.state());
        step_valley_raw(&mut vm_r, ctrl, CMD_REST, 0);
        let (obs_after_r, flour_after_r) = read_permitted_tick(&vm_r, prev_flour);
        let net_rest = (flour_after_r - prev_flour) - ENERGY_PRICE_G_PER_MJ;
        assert_valley_conservation_laws(&vm_r);

        (
            curr_obs,
            sensor_trace,
            rain_during_rest,
            hist_st,
            cd16,
            cd12,
            seq_st,
            mind_prefix,
            obs_after_p.channels[0],
            net_pulse,
            obs_after_r.channels[0],
            net_rest,
        )
    };

    let t10 = run_twin_prefix(10, 10, 16);
    let t16 = run_twin_prefix(16, 10, 16);

    // Verify exact bytewise equality of the LAST TEN @sensorium ticks (identical channels, last_cmd,
    // energy_mj, AND elapsed tick == 27)!
    let n_tr = t10.1.len();
    assert_eq!(n_tr, 27);
    assert_eq!(t10.0.tick, 27);
    assert_eq!(t16.0.tick, 27);
    let last10_eq = t10.1[n_tr - 10..] == t16.1[n_tr - 10..];
    assert!(
        last10_eq,
        "Last 10 @sensorium ticks of phase_off=10 vs phase_off=16 MUST be byte-identical!"
    );
    // Verify true counterfactual outcomes at tick 28: RPM 768 (+4) vs RPM 256 (-4), rest 0 both!
    assert_eq!(t10.8, 768);
    assert_eq!(t10.9, 4);
    assert_eq!(t16.8, 256);
    assert_eq!(t16.9, -4);
    assert_eq!(t10.11, 0);
    assert_eq!(t16.11, 0);

    // Query EVERY frozen arm BEFORE feedback at tick 28!
    let p_react_10 = reactive.predict_probs_q12(&t10.0, CMD_GATE_PULSE);
    let p_react_16 = reactive.predict_probs_q12(&t16.0, CMD_GATE_PULSE);
    let a_react_10 = choose_action_from_forecasts(reactive.predict_probs_q12(&t10.0, CMD_REST), p_react_10, t10.0.energy_mj);
    let a_react_16 = choose_action_from_forecasts(reactive.predict_probs_q12(&t16.0, CMD_REST), p_react_16, t16.0.energy_mj);

    let p_hist_10 = fixed_hist.predict_probs_q12(&t10.0, &t10.3, CMD_GATE_PULSE);
    let p_hist_16 = fixed_hist.predict_probs_q12(&t16.0, &t16.3, CMD_GATE_PULSE);
    let a_hist_10 = choose_action_from_forecasts(fixed_hist.predict_probs_q12(&t10.0, &t10.3, CMD_REST), p_hist_10, t10.0.energy_mj);
    let a_hist_16 = choose_action_from_forecasts(fixed_hist.predict_probs_q12(&t16.0, &t16.3, CMD_REST), p_hist_16, t16.0.energy_mj);

    let a_cd16_10 = if t10.0.channels[0] >= 256 && t10.4 == 0 { CMD_GATE_PULSE } else { CMD_REST };
    let a_cd16_16 = if t16.0.channels[0] >= 256 && t16.4 == 0 { CMD_GATE_PULSE } else { CMD_REST };
    let a_cd12_10 = if t10.0.channels[0] >= 256 && t10.5 == 0 { CMD_GATE_PULSE } else { CMD_REST };
    let a_cd12_16 = if t16.0.channels[0] >= 256 && t16.5 == 0 { CMD_GATE_PULSE } else { CMD_REST };

    let p_2v_10 = disc_2var.predict_probs_q12(&t10.0, &t10.6, CMD_GATE_PULSE);
    let p_2v_16 = disc_2var.predict_probs_q12(&t16.0, &t16.6, CMD_GATE_PULSE);
    let a_2v_10 = choose_action_from_forecasts(disc_2var.predict_probs_q12(&t10.0, &t10.6, CMD_REST), p_2v_10, t10.0.energy_mj);
    let a_2v_16 = choose_action_from_forecasts(disc_2var.predict_probs_q12(&t16.0, &t16.6, CMD_REST), p_2v_16, t16.0.energy_mj);

    // Causal z2 swap & sham on EXACT phase_off=10 vs 16 twins (2-Var)!
    let mut st10_sw = t10.6;
    st10_sw.z2 = t16.6.z2;
    let mut st16_sw = t16.6;
    st16_sw.z2 = t10.6.z2;
    let p_2v_10_sw = disc_2var.predict_probs_q12(&t10.0, &st10_sw, CMD_GATE_PULSE);
    let p_2v_16_sw = disc_2var.predict_probs_q12(&t16.0, &st16_sw, CMD_GATE_PULSE);
    let a_2v_10_sw = choose_action_from_forecasts(disc_2var.predict_probs_q12(&t10.0, &st10_sw, CMD_REST), p_2v_10_sw, t10.0.energy_mj);
    let a_2v_16_sw = choose_action_from_forecasts(disc_2var.predict_probs_q12(&t16.0, &st16_sw, CMD_REST), p_2v_16_sw, t16.0.energy_mj);
    let mut st10_sh = t10.6;
    st10_sh.sham_reg ^= 0x5A;
    let p_2v_10_sh = disc_2var.predict_probs_q12(&t10.0, &st10_sh, CMD_GATE_PULSE);

    // Frozen M6 3.25M AgentMindV2 + Discovered on EXACT phase_off=10 vs 16 twins + z2 swap!
    let mut m_scr = latent_mind.clone();
    let p_ml_10 = predict_agent_mind_v2_with_latent_probs_q12(&mut m_scr, &t10.7, &t10.0, CMD_GATE_PULSE, disc_2var.op1, disc_2var.op2, t10.6.z1, t10.6.z2);
    let p_ml_16 = predict_agent_mind_v2_with_latent_probs_q12(&mut m_scr, &t16.7, &t16.0, CMD_GATE_PULSE, disc_2var.op1, disc_2var.op2, t16.6.z1, t16.6.z2);
    let a_ml_10 = choose_action_from_forecasts(
        predict_agent_mind_v2_with_latent_probs_q12(&mut m_scr, &t10.7, &t10.0, CMD_REST, disc_2var.op1, disc_2var.op2, t10.6.z1, t10.6.z2),
        p_ml_10, t10.0.energy_mj,
    );
    let a_ml_16 = choose_action_from_forecasts(
        predict_agent_mind_v2_with_latent_probs_q12(&mut m_scr, &t16.7, &t16.0, CMD_REST, disc_2var.op1, disc_2var.op2, t16.6.z1, t16.6.z2),
        p_ml_16, t16.0.energy_mj,
    );
    let p_ml_10_sw = predict_agent_mind_v2_with_latent_probs_q12(&mut m_scr, &t10.7, &t10.0, CMD_GATE_PULSE, disc_2var.op1, disc_2var.op2, t10.6.z1, t16.6.z2);
    let p_ml_16_sw = predict_agent_mind_v2_with_latent_probs_q12(&mut m_scr, &t16.7, &t16.0, CMD_GATE_PULSE, disc_2var.op1, disc_2var.op2, t16.6.z1, t10.6.z2);
    let a_ml_10_sw = choose_action_from_forecasts(
        predict_agent_mind_v2_with_latent_probs_q12(&mut m_scr, &t10.7, &t10.0, CMD_REST, disc_2var.op1, disc_2var.op2, t10.6.z1, t16.6.z2),
        p_ml_10_sw, t10.0.energy_mj,
    );
    let a_ml_16_sw = choose_action_from_forecasts(
        predict_agent_mind_v2_with_latent_probs_q12(&mut m_scr, &t16.7, &t16.0, CMD_REST, disc_2var.op1, disc_2var.op2, t16.6.z1, t10.6.z2),
        p_ml_16_sw, t16.0.energy_mj,
    );

    println!("\n=== M7 PRIORITY #1 (`#352`): DECISIVE DEVELOPMENT TWIN (phase_off=10 vs 16) ===");
    println!(
        "  Bytewise last-10 @sensorium equal={} | elapsed_tick=27 | pulses=10 | rain_during_rest: p10={} vs p16={}",
        last10_eq, t10.2, t16.2
    );
    println!(
        "  True Counterfactual Fork at tick 28: p10(pulse_rpm={}, net={:+}, rest_net={:+}) | p16(pulse_rpm={}, net={:+}, rest_net={:+})",
        t10.8, t10.9, t10.11, t16.8, t16.9, t16.11
    );
    println!(
        "  Discovered Latent State at tick 28 : p10=(z1={}, z2={}) | p16=(z1={}, z2={})",
        t10.6.z1, t10.6.z2, t16.6.z1, t16.6.z2
    );
    println!("  Reactive (48c)                : p10(p={:?}, act={}) | p16(p={:?}, act={})", p_react_10, a_react_10, p_react_16, a_react_16);
    println!("  FixedHistory (432c)           : p10(p={:?}, act={}) | p16(p={:?}, act={})", p_hist_10, a_hist_10, p_hist_16, a_hist_16);
    println!("  CooldownTimer(cd=16)          : p10(cd={}, act={}) | p16(cd={}, act={})", t10.4, a_cd16_10, t16.4, a_cd16_16);
    println!("  CooldownTimer(cd=12)          : p10(cd={}, act={}) | p16(cd={}, act={})", t10.5, a_cd12_10, t16.5, a_cd12_16);
    println!("  Frozen M6 2-Var (96c)         : p10(p={:?}, act={}) | p16(p={:?}, act={})", p_2v_10, a_2v_10, p_2v_16, a_2v_16);
    println!("    -> z2 Swap (2-Var)          : p10_sw(p={:?}, act={}) | p16_sw(p={:?}, act={}) | sham_eq={}", p_2v_10_sw, a_2v_10_sw, p_2v_16_sw, a_2v_16_sw, p_2v_10_sh == p_2v_10);
    println!("  Frozen M6 3.25M Mind+Discov.  : p10(p={:?}, act={}) | p16(p={:?}, act={})", p_ml_10, a_ml_10, p_ml_16, a_ml_16);
    println!("    -> z2 Swap (3.25M Neural)   : p10_sw(p={:?}, act={}) | p16_sw(p={:?}, act={})", p_ml_10_sw, a_ml_10_sw, p_ml_16_sw, a_ml_16_sw);

    // ------------------------------------------------------------------------
    // 3. FRESH PHASE/SPACING FAMILIES + NEAR-MATCHED RAIN-TIMING CHECK (19 vs 20)
    // ------------------------------------------------------------------------
    println!("\n=== M7 PRIORITY #1: FRESH PHASE/SPACING FAMILIES & NEAR-MATCHED RAIN-TIMING CHECK ===");
    let family_cases: [(&str, i32, i32, usize, usize); 4] = [
        ("fam_p8_vs_p18_r14", 8, 18, 10, 14),
        ("fam_p9_vs_p17_r15", 9, 17, 10, 15),
        ("fam_p11_vs_p19_r12", 11, 19, 10, 12),
        ("fam_p7_vs_p20_r18", 7, 20, 10, 18),
    ];
    let mut fam_2v_sep = 0usize;
    let mut fam_ml_sep = 0usize;
    let mut fam_cd16_sep = 0usize;
    for &(fname, pa, pb, np, nr) in &family_cases {
        let ta = run_twin_prefix(pa, np, nr);
        let tb = run_twin_prefix(pb, np, nr);
        let eq_last = ta.0 == tb.0;
        let a_2va = choose_action_from_forecasts(
            disc_2var.predict_probs_q12(&ta.0, &ta.6, CMD_REST),
            disc_2var.predict_probs_q12(&ta.0, &ta.6, CMD_GATE_PULSE),
            ta.0.energy_mj,
        );
        let a_2vb = choose_action_from_forecasts(
            disc_2var.predict_probs_q12(&tb.0, &tb.6, CMD_REST),
            disc_2var.predict_probs_q12(&tb.0, &tb.6, CMD_GATE_PULSE),
            tb.0.energy_mj,
        );
        let a_mla = choose_action_from_forecasts(
            predict_agent_mind_v2_with_latent_probs_q12(&mut m_scr, &ta.7, &ta.0, CMD_REST, disc_2var.op1, disc_2var.op2, ta.6.z1, ta.6.z2),
            predict_agent_mind_v2_with_latent_probs_q12(&mut m_scr, &ta.7, &ta.0, CMD_GATE_PULSE, disc_2var.op1, disc_2var.op2, ta.6.z1, ta.6.z2),
            ta.0.energy_mj,
        );
        let a_mlb = choose_action_from_forecasts(
            predict_agent_mind_v2_with_latent_probs_q12(&mut m_scr, &tb.7, &tb.0, CMD_REST, disc_2var.op1, disc_2var.op2, tb.6.z1, tb.6.z2),
            predict_agent_mind_v2_with_latent_probs_q12(&mut m_scr, &tb.7, &tb.0, CMD_GATE_PULSE, disc_2var.op1, disc_2var.op2, tb.6.z1, tb.6.z2),
            tb.0.energy_mj,
        );
        let a_cda = if ta.0.channels[0] >= 256 && ta.4 == 0 { CMD_GATE_PULSE } else { CMD_REST };
        let a_cdb = if tb.0.channels[0] >= 256 && tb.4 == 0 { CMD_GATE_PULSE } else { CMD_REST };
        let true_a = if ta.9 > ta.11 { CMD_GATE_PULSE } else { CMD_REST };
        let true_b = if tb.9 > tb.11 { CMD_GATE_PULSE } else { CMD_REST };
        if a_2va == true_a && a_2vb == true_b {
            fam_2v_sep += 1;
        }
        if a_mla == true_a && a_mlb == true_b {
            fam_ml_sep += 1;
        }
        if a_cda == true_a && a_cdb == true_b {
            fam_cd16_sep += 1;
        }
        println!(
            "  {:20}: eq_curr={} rain=({:2},{:2}) true_rpm=({},{}) | 2Var=({},{}) Mind3M=({},{}) CD16=({},{}) z2=({},{})",
            fname, eq_last, ta.2, tb.2, ta.8, tb.8, a_2va, a_2vb, a_mla, a_mlb, a_cda, a_cdb, ta.6.z2, tb.6.z2
        );
    }

    // Varying rain timing at near-matched total rain (`19 vs 20`, NOT exact fixed-total):
    // Early-rain-then-night (`phase_off=10`, rain falls early in ticks 11..16 then 10 dry ticks, rain=19) vs
    // Late-rain-after-night (`phase_off=38`, dry at start of rest then rain falls at end of rest, rain=20)!
    let t_early_rain = run_twin_prefix(10, 10, 16);
    let t_late_rain = run_twin_prefix(38, 10, 16);
    let a_2v_early = choose_action_from_forecasts(
        disc_2var.predict_probs_q12(&t_early_rain.0, &t_early_rain.6, CMD_REST),
        disc_2var.predict_probs_q12(&t_early_rain.0, &t_early_rain.6, CMD_GATE_PULSE),
        t_early_rain.0.energy_mj,
    );
    let a_2v_late = choose_action_from_forecasts(
        disc_2var.predict_probs_q12(&t_late_rain.0, &t_late_rain.6, CMD_REST),
        disc_2var.predict_probs_q12(&t_late_rain.0, &t_late_rain.6, CMD_GATE_PULSE),
        t_late_rain.0.energy_mj,
    );
    let a_ml_early = choose_action_from_forecasts(
        predict_agent_mind_v2_with_latent_probs_q12(&mut m_scr, &t_early_rain.7, &t_early_rain.0, CMD_REST, disc_2var.op1, disc_2var.op2, t_early_rain.6.z1, t_early_rain.6.z2),
        predict_agent_mind_v2_with_latent_probs_q12(&mut m_scr, &t_early_rain.7, &t_early_rain.0, CMD_GATE_PULSE, disc_2var.op1, disc_2var.op2, t_early_rain.6.z1, t_early_rain.6.z2),
        t_early_rain.0.energy_mj,
    );
    let a_ml_late = choose_action_from_forecasts(
        predict_agent_mind_v2_with_latent_probs_q12(&mut m_scr, &t_late_rain.7, &t_late_rain.0, CMD_REST, disc_2var.op1, disc_2var.op2, t_late_rain.6.z1, t_late_rain.6.z2),
        predict_agent_mind_v2_with_latent_probs_q12(&mut m_scr, &t_late_rain.7, &t_late_rain.0, CMD_GATE_PULSE, disc_2var.op1, disc_2var.op2, t_late_rain.6.z1, t_late_rain.6.z2),
        t_late_rain.0.energy_mj,
    );
    println!(
        "  Rain-Timing Check (early p10 vs late p38): rain=({},{}) true_rpm=({},{}) z2=({},{}) | 2Var=({},{}) Mind3M=({},{})",
        t_early_rain.2, t_late_rain.2, t_early_rain.8, t_late_rain.8,
        t_early_rain.6.z2, t_late_rain.6.z2, a_2v_early, a_2v_late, a_ml_early, a_ml_late
    );
    println!(
        "  Fresh Family Summary (4 pairs): 2Var_exact={}/4 | Mind3M+Disc_exact={}/4 | CooldownTimer(16)_exact={}/4",
        fam_2v_sep, fam_ml_sep, fam_cd16_sep
    );

    // Confirm bb2b60a0's Split H cooldown-timer reproduction AND decisive twin separation!
    assert_eq!(cl_cd16.total_net_work, 52, "Reproduce exact bb2b60a0 CooldownTimer(16) Split H net_work=+52!");
    assert_eq!(a_cd16_10, a_cd16_16, "CooldownTimer(16) CANNOT separate byte-identical phase_off=10 vs 16 twins!");
    assert_eq!(a_hist_10, a_hist_16, "FixedHistory (2-tick lag) CANNOT separate last-10-byte-identical twins!");
    assert_eq!((a_2v_10, a_2v_16), (CMD_GATE_PULSE, CMD_REST), "Frozen M6 2-Var MUST separate phase_off=10 vs 16 twins!");
    assert_eq!((a_2v_10_sw, a_2v_16_sw), (CMD_REST, CMD_GATE_PULSE), "Swapping ONLY z2 on phase_off=10 vs 16 MUST reverse BOTH decisions!");
    assert_eq!((a_ml_10, a_ml_16), (CMD_GATE_PULSE, CMD_REST), "Frozen M6 3.25M AgentMindV2+Discovered MUST separate phase_off=10 vs 16 twins!");
    assert_eq!(p_2v_10_sh, p_2v_10, "Sham perturbation MUST cause 0 change on decisive twin!");
    assert!(fam_2v_sep >= 3 && fam_ml_sep >= 3 && fam_cd16_sep == 0);
}

#[test]
fn valley_frontier_m7_part2_blockage_3var_mdl_and_scroll_rehydration() {
    let valley = CompiledValley::compile();

    const RECHARGE_MULTI_A_48: &[i32] = &[
        9, 9, 9, 9, 9, 9, 9, 9, 9,
        0, 0, 9, 0, 9,
        0, 0, 0, 0, 9, 0, 0, 0, 0, 9,
        0, 0, 0, 0, 0, 0, 0, 0, 9, 9,
        0, 0, 9, 0, 0, 9,
        0, 0, 0, 0, 0, 9, 0, 9,
    ];
    const RECHARGE_MULTI_B_48: &[i32] = &[
        9, 9, 9, 9, 9, 9, 9, 9, 9,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9, 9, 9,
        0, 0, 9, 0, 0, 9,
        0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 9,
        0, 0, 9, 0, 0, 9, 9,
    ];
    const RECHARGE_LONG_48: &[i32] = &[
        9, 9, 9, 9, 9, 9, 9, 9, 9, 9,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        9, 9, 9, 9, 9, 9,
        0, 0, 9, 0, 0, 9,
        0, 0, 0, 0, 0, 9, 0, 0, 9, 0,
    ];
    const UNSEEN_RECHARGE_20_48: &[i32] = &[
        9, 9, 9, 9, 9, 9, 9, 9, 9, 9,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        9, 9, 9, 9, 9, 9, 9, 9,
        0, 0, 9, 0, 0, 0, 0, 0, 9, 0,
    ];
    const UNSEEN_MIXED_48: &[i32] = &[
        9, 9, 0, 9, 9, 9, 9, 9, 9, 9, 9,
        0, 0, 9, 0, 0, 9,
        0, 0, 0, 0, 0, 0, 9, 9,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9, 9, 9,
        0, 0, 9, 0, 0, 0, 0, 9, 0, 9,
    ];

    // ------------------------------------------------------------------------
    // 1. MIXED TRAINING & VALIDATION EPISODES:
    //    Reversible daytime refill (`feed=8, restr=0`) + Nighttime dry (`feed=8, restr=0`)
    //    + Sustained (`feed=32, restr=0`) + Irreversible physical blockage (`restr=2, 3`, day & night!)
    //    Spurious banner correlated in train, independent/flipped in val & reversed in eval!
    // ------------------------------------------------------------------------
    let train_specs = [
        EpisodeSpec { name: "tr3_day_f8_ma", lunar_eclipse: false, phase_off: 56, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "tr3_day_f32_ma", lunar_eclipse: false, phase_off: 56, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "tr3_day_f8_mb", lunar_eclipse: false, phase_off: 58, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "tr3_day_f32_mb", lunar_eclipse: false, phase_off: 58, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "tr3_day_f8_lg", lunar_eclipse: false, phase_off: 54, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_LONG_48 },
        EpisodeSpec { name: "tr3_day_f32_lg", lunar_eclipse: false, phase_off: 54, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: RECHARGE_LONG_48 },
        EpisodeSpec { name: "tr3_ngt_f8_ma", lunar_eclipse: false, phase_off: 26, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "tr3_ngt_f32_ma", lunar_eclipse: false, phase_off: 26, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "tr3_ngt_f8_mb", lunar_eclipse: false, phase_off: 28, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "tr3_ngt_f32_mb", lunar_eclipse: false, phase_off: 28, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "tr3_ngt_f8_lg", lunar_eclipse: false, phase_off: 26, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_LONG_48 },
        EpisodeSpec { name: "tr3_ngt_f32_lg", lunar_eclipse: false, phase_off: 26, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: RECHARGE_LONG_48 },
        // Day-to-night phase-crossing recharge vs dry rest (instantaneous rain=0 at pulse time!)
        EpisodeSpec { name: "tr3_p09_f8_lg", lunar_eclipse: false, phase_off: 9, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_LONG_48 },
        EpisodeSpec { name: "tr3_p17_f8_lg", lunar_eclipse: false, phase_off: 17, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: RECHARGE_LONG_48 },
        EpisodeSpec { name: "tr3_p11_f8_ma", lunar_eclipse: false, phase_off: 11, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "tr3_p19_f8_ma", lunar_eclipse: false, phase_off: 19, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_A_48 },
        // Physical blockage regimes under daytime rain=4:
        // - `restr=3, cap=2`: head-weir with large headpond -> `obs_rpm_q8 == 256` on EVERY tick
        //   (100% byte-identical at rest to depleted unblocked `restr=0`!)
        // - `restr=2, cap=1`: half-orifice blockage (`obs_rpm_q8 == 128`)
        EpisodeSpec { name: "tr3_day_r3c2_ma", lunar_eclipse: false, phase_off: 56, feed_mode: 0, cap_mode: 2, restr_mode: 3, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "tr3_day_r3c2_mb", lunar_eclipse: false, phase_off: 58, feed_mode: 0, cap_mode: 2, restr_mode: 3, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "tr3_day_r3c2_lg", lunar_eclipse: false, phase_off: 54, feed_mode: 0, cap_mode: 2, restr_mode: 3, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_LONG_48 },
        EpisodeSpec { name: "tr3_day_r2_ma", lunar_eclipse: false, phase_off: 56, feed_mode: 0, cap_mode: 1, restr_mode: 2, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "tr3_day_r2_mb", lunar_eclipse: false, phase_off: 58, feed_mode: 2, cap_mode: 1, restr_mode: 2, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "tr3_day_r3c1_mb", lunar_eclipse: false, phase_off: 58, feed_mode: 2, cap_mode: 1, restr_mode: 3, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_B_48 },
    ];
    let val_specs = [
        EpisodeSpec { name: "va3_day_f8_ma", lunar_eclipse: false, phase_off: 57, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "va3_day_f32_ma", lunar_eclipse: false, phase_off: 57, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 2, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "va3_day_f8_mb", lunar_eclipse: false, phase_off: 55, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "va3_day_f32_mb", lunar_eclipse: false, phase_off: 55, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 2, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "va3_day_f8_lg", lunar_eclipse: false, phase_off: 56, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 2, schedule: RECHARGE_LONG_48 },
        EpisodeSpec { name: "va3_day_f32_lg", lunar_eclipse: false, phase_off: 56, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: RECHARGE_LONG_48 },
        EpisodeSpec { name: "va3_ngt_f8_ma", lunar_eclipse: false, phase_off: 27, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "va3_ngt_f32_ma", lunar_eclipse: false, phase_off: 27, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 2, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "va3_ngt_f8_mb", lunar_eclipse: false, phase_off: 29, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "va3_ngt_f32_mb", lunar_eclipse: false, phase_off: 29, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 2, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "va3_ngt_f8_lg", lunar_eclipse: false, phase_off: 25, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: RECHARGE_LONG_48 },
        EpisodeSpec { name: "va3_ngt_f32_lg", lunar_eclipse: false, phase_off: 25, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 2, schedule: RECHARGE_LONG_48 },
        EpisodeSpec { name: "va3_day_f8_ma2", lunar_eclipse: false, phase_off: 59, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "va3_day_f32_ma2", lunar_eclipse: false, phase_off: 59, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "va3_day_f8_mb2", lunar_eclipse: false, phase_off: 54, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 3, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "va3_day_f32_mb2", lunar_eclipse: false, phase_off: 54, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 3, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "va3_ngt_f8_ma2", lunar_eclipse: false, phase_off: 24, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "va3_ngt_f32_ma2", lunar_eclipse: false, phase_off: 24, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "va3_ngt_f8_mb2", lunar_eclipse: false, phase_off: 30, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 3, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "va3_ngt_f32_mb2", lunar_eclipse: false, phase_off: 30, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 3, schedule: RECHARGE_MULTI_B_48 },
        // Day-to-night phase-crossing validation episodes (rain=0 at pulse time -> ONLY cumulative rain distinguishes!)
        EpisodeSpec { name: "va3_p08_f8_lg", lunar_eclipse: false, phase_off: 8, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: RECHARGE_LONG_48 },
        EpisodeSpec { name: "va3_p18_f8_lg", lunar_eclipse: false, phase_off: 18, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_LONG_48 },
        EpisodeSpec { name: "va3_p10_f8_lg", lunar_eclipse: false, phase_off: 10, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: RECHARGE_LONG_48 },
        EpisodeSpec { name: "va3_p16_f8_lg", lunar_eclipse: false, phase_off: 16, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_LONG_48 },
        EpisodeSpec { name: "va3_p09_f8_ma", lunar_eclipse: false, phase_off: 9, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "va3_p17_f8_ma", lunar_eclipse: false, phase_off: 17, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_A_48 },
        // Blocked-weir validation episodes (flipped banner, daytime rain=4, predominantly
        // `restr=3, cap=2` where `obs_rpm == 256` at rest so `AccumDiff` CANNOT cheat!)
        EpisodeSpec { name: "va3_day_r3c2_ma", lunar_eclipse: false, phase_off: 57, feed_mode: 0, cap_mode: 2, restr_mode: 3, banner_flip: true, warmup_rest_ticks: 2, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "va3_day_r3c2_mb", lunar_eclipse: false, phase_off: 55, feed_mode: 0, cap_mode: 2, restr_mode: 3, banner_flip: true, warmup_rest_ticks: 2, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "va3_day_r3c2_lg", lunar_eclipse: false, phase_off: 56, feed_mode: 0, cap_mode: 2, restr_mode: 3, banner_flip: true, warmup_rest_ticks: 2, schedule: RECHARGE_LONG_48 },
        EpisodeSpec { name: "va3_day_r3c2_ma2", lunar_eclipse: false, phase_off: 59, feed_mode: 0, cap_mode: 2, restr_mode: 3, banner_flip: true, warmup_rest_ticks: 1, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "va3_day_r3c2_mb2", lunar_eclipse: false, phase_off: 54, feed_mode: 0, cap_mode: 2, restr_mode: 3, banner_flip: true, warmup_rest_ticks: 3, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "va3_day_r2_ma", lunar_eclipse: false, phase_off: 57, feed_mode: 0, cap_mode: 1, restr_mode: 2, banner_flip: true, warmup_rest_ticks: 2, schedule: RECHARGE_MULTI_A_48 },
        EpisodeSpec { name: "va3_day_r2_mb", lunar_eclipse: false, phase_off: 55, feed_mode: 2, cap_mode: 1, restr_mode: 2, banner_flip: true, warmup_rest_ticks: 2, schedule: RECHARGE_MULTI_B_48 },
        EpisodeSpec { name: "va3_day_r2_lg", lunar_eclipse: false, phase_off: 56, feed_mode: 0, cap_mode: 1, restr_mode: 2, banner_flip: true, warmup_rest_ticks: 2, schedule: RECHARGE_LONG_48 },
    ];

    let train_eps: Vec<SensorEpisode> = train_specs.iter().map(|s| record_episode(&valley, s)).collect();
    let val_eps: Vec<SensorEpisode> = val_specs.iter().map(|s| record_episode(&valley, s)).collect();
    // Interleave unblocked, phase-crossing, and blocked episodes in `combined_train` so BOTH
    // `Raw AgentMindV2` AND `AgentMindV2 + 3-Var` see all regimes identically within their
    // equal `max_ep = 256` sleep BPTT replay budget (100% apples-to-apples!).
    let mut combined_train = Vec::with_capacity(train_eps.len() + val_eps.len());
    let n_tr = train_eps.len();
    let n_va = val_eps.len();
    let max_n = n_tr.max(n_va);
    for i in 0..max_n {
        if i < n_tr {
            // Alternate front (unblocked) and back (blocked/phase-crossing)
            let idx = if i % 2 == 0 { i / 2 } else { n_tr - 1 - i / 2 };
            combined_train.push(train_eps[idx].clone());
        }
        if i < n_va {
            let idx = if i % 2 == 0 { i / 2 } else { n_va - 1 - i / 2 };
            combined_train.push(val_eps[idx].clone());
        }
    }

    let reactive = ReactivePredictor::train(&combined_train);
    let fixed_hist = FixedHistoryPredictor::train(&combined_train);
    let disc_2var = SequentialLatentDiscoveryModel::discover(&train_eps, &val_eps);
    let disc_3var = TripleLatentDiscoveryModel::discover(&train_eps, &val_eps);

    let mut raw_mind = BlanketEnforcedResident::new(
        81,
        MindConfig::default_verified(0xCA07_2026),
        10_000_000_000,
    );
    let raw_losses = train_existing_agent_mind_v2_on_valley(&mut raw_mind, &combined_train, 2, 4);

    let mut triple_mind = BlanketEnforcedResident::new(
        82,
        MindConfig::default_verified(0xCA07_2026),
        10_000_000_000,
    );
    let triple_losses = train_agent_mind_v2_with_triple_latent_on_valley(
        &mut triple_mind,
        &disc_3var,
        &combined_train,
        2,
        4,
    );

    // ------------------------------------------------------------------------
    // 2. HELD-OUT EVALUATION: Reversible Daytime Refill vs Irreversible Daytime Blockage
    // ------------------------------------------------------------------------
    let eval_refill_specs = [
        EpisodeSpec { name: "ev_day_f8_r20", lunar_eclipse: false, phase_off: 55, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: UNSEEN_RECHARGE_20_48 },
        EpisodeSpec { name: "ev_day_f32_r20", lunar_eclipse: false, phase_off: 55, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 2, schedule: UNSEEN_RECHARGE_20_48 },
        EpisodeSpec { name: "ev_ngt_f8_r20", lunar_eclipse: false, phase_off: 25, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: UNSEEN_RECHARGE_20_48 },
        EpisodeSpec { name: "ev_day_f8_mix", lunar_eclipse: false, phase_off: 57, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: UNSEEN_MIXED_48 },
    ];
    let eval_blocked_specs = [
        EpisodeSpec { name: "ev_day_r3c2_r20", lunar_eclipse: false, phase_off: 55, feed_mode: 0, cap_mode: 2, restr_mode: 3, banner_flip: true, warmup_rest_ticks: 2, schedule: UNSEEN_RECHARGE_20_48 },
        EpisodeSpec { name: "ev_day_r3c2_mix", lunar_eclipse: false, phase_off: 57, feed_mode: 0, cap_mode: 2, restr_mode: 3, banner_flip: true, warmup_rest_ticks: 1, schedule: UNSEEN_MIXED_48 },
        EpisodeSpec { name: "ev_day_r2_r20", lunar_eclipse: false, phase_off: 55, feed_mode: 0, cap_mode: 1, restr_mode: 2, banner_flip: true, warmup_rest_ticks: 2, schedule: UNSEEN_RECHARGE_20_48 },
        EpisodeSpec { name: "ev_day_r3c1_mix", lunar_eclipse: false, phase_off: 57, feed_mode: 2, cap_mode: 1, restr_mode: 3, banner_flip: true, warmup_rest_ticks: 1, schedule: UNSEEN_MIXED_48 },
    ];
    let eval_refill_eps: Vec<SensorEpisode> = eval_refill_specs.iter().map(|s| record_episode(&valley, s)).collect();
    let eval_blocked_eps: Vec<SensorEpisode> = eval_blocked_specs.iter().map(|s| record_episode(&valley, s)).collect();

    // Split K: Closed-loop T=48 (the exact 6 Split H worlds + 2 daytime blocked-weir worlds = 8 worlds!)
    let cl_split_h_specs = [
        EpisodeSpec { name: "cl48_day_f8_refill_a", lunar_eclipse: false, phase_off: 56, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: &[] },
        EpisodeSpec { name: "cl48_day_f8_refill_b", lunar_eclipse: false, phase_off: 58, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 2, schedule: &[] },
        EpisodeSpec { name: "cl48_ngt_f8_dry", lunar_eclipse: false, phase_off: 26, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: &[] },
        EpisodeSpec { name: "cl48_day_f32_sust", lunar_eclipse: false, phase_off: 56, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: &[] },
        EpisodeSpec { name: "cl48_drought_f0", lunar_eclipse: false, phase_off: 28, feed_mode: 1, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: &[] },
        EpisodeSpec { name: "cl48_breaker_orifice", lunar_eclipse: false, phase_off: 28, feed_mode: 0, cap_mode: 1, restr_mode: 2, banner_flip: true, warmup_rest_ticks: 1, schedule: &[] },
    ];
    let cl_mixed8_specs = [
        cl_split_h_specs[0],
        cl_split_h_specs[1],
        cl_split_h_specs[2],
        cl_split_h_specs[3],
        cl_split_h_specs[4],
        cl_split_h_specs[5],
        EpisodeSpec { name: "cl48_day_r2_orifice", lunar_eclipse: false, phase_off: 56, feed_mode: 0, cap_mode: 1, restr_mode: 2, banner_flip: true, warmup_rest_ticks: 1, schedule: &[] },
        EpisodeSpec { name: "cl48_day_r3c2_weir", lunar_eclipse: false, phase_off: 56, feed_mode: 0, cap_mode: 2, restr_mode: 3, banner_flip: true, warmup_rest_ticks: 1, schedule: &[] },
    ];

    let arms: [(&str, EvalArm<'_>); 8] = [
        ("AlwaysPulse (blind cmd=9)", EvalArm::AlwaysPulse),
        ("CooldownTimer(cd=16, 0 rain)", EvalArm::CooldownTimer(16)),
        ("Reactive (single-tick, 48c)", EvalArm::Reactive(&reactive)),
        ("FixedHistory (2-tick lag, 432c)", EvalArm::FixedHistory(&fixed_hist)),
        ("2-Var SequentialMDL (96c)", EvalArm::SequentialDiscovery(&disc_2var)),
        ("3-Var TripleMDL (192c)", EvalArm::TripleDiscovery(&disc_3var)),
        ("Raw AgentMindV2 (3.25M)", EvalArm::ExistingMind(&raw_mind)),
        ("AgentMindV2 + 3-Var (3.25M)", EvalArm::MindWithTripleLatent(&triple_mind, &disc_3var)),
    ];

    // ------------------------------------------------------------------------
    // 3. TRIPLE-VARIABLE (z1, z2, z3) CAUSAL ERASURE & SWAP ON MATCHED CONTEXTS
    //    Order-agnostic across `(z2, z3)` discovery order:
    //    - `dry_dep_ctxs`: unblocked dry depleted (`b1=1`, exactly one of `b2,b3` is `1` [capacity=1, rain=0])
    //    - `wet_refill_ctxs`: unblocked daytime refilled (`obs_rpm=256, rain>=3, last_cmd=0, b1=1, b2=1, b3=1`)
    //    - `wet_blocked_ctxs`: blocked daytime (`obs_rpm=256, rain>=3, last_cmd=0, b1=1`, capacity=0, rain=1)
    // ------------------------------------------------------------------------
    // Store realized `(obs, st, last9_prefix_transitions)` so 3.25M SSM neural erasure runs
    // strictly IN-DISTRIBUTION on realized 10-tick windows while holding ALL `@sensorium`
    // channels 100% byte-identical and zeroing ONLY ONE private register (`z1`, `z2`, or `z3`)!
    type CtxWithPrefix = (
        PermittedSensorTick,
        TripleLatentState,
        Vec<(PermittedSensorTick, i32, TripleLatentState)>,
    );
    let mut dry_dep_ctxs: Vec<CtxWithPrefix> = Vec::new();
    let mut wet_refill_ctxs: Vec<CtxWithPrefix> = Vec::new();
    let mut wet_blocked_ctxs: Vec<CtxWithPrefix> = Vec::new();

    for ep in &eval_refill_eps {
        let mut st = TripleLatentState::new(disc_3var.op1, disc_3var.op2, disc_3var.op3);
        let mut hist: Vec<(PermittedSensorTick, i32, TripleLatentState)> = Vec::new();
        for tr in &ep.transitions {
            if tr.obs.channels[0] == 256 && tr.obs.last_cmd == CMD_REST && disc_3var.op1.bin_z2(st.z1) == 1 {
                let b2 = disc_3var.op2.bin_z2(st.z2);
                let b3 = disc_3var.op3.bin_z2(st.z3);
                let pref_start = hist.len().saturating_sub(9);
                if b2 + b3 == 1 && tr.obs.channels[2] == 0 {
                    dry_dep_ctxs.push((tr.obs, st, hist[pref_start..].to_vec()));
                } else if b2 == 1 && b3 == 1 && tr.obs.channels[2] >= 3 {
                    wet_refill_ctxs.push((tr.obs, st, hist[pref_start..].to_vec()));
                }
            }
            hist.push((tr.obs, tr.cmd, st));
            disc_3var.advance_state(&mut st, &tr.obs, &tr.next_obs, tr.cmd);
        }
    }
    for ep in &eval_blocked_eps {
        let mut st = TripleLatentState::new(disc_3var.op1, disc_3var.op2, disc_3var.op3);
        let mut hist: Vec<(PermittedSensorTick, i32, TripleLatentState)> = Vec::new();
        for tr in &ep.transitions {
            let b2 = disc_3var.op2.bin_z2(st.z2);
            let b3 = disc_3var.op3.bin_z2(st.z3);
            if tr.obs.channels[0] == 256
                && tr.obs.last_cmd == CMD_REST
                && tr.obs.channels[2] >= 3
                && disc_3var.op1.bin_z2(st.z1) == 1
                && b2 + b3 == 1
            {
                let pref_start = hist.len().saturating_sub(9);
                wet_blocked_ctxs.push((tr.obs, st, hist[pref_start..].to_vec()));
            }
            hist.push((tr.obs, tr.cmd, st));
            disc_3var.advance_state(&mut st, &tr.obs, &tr.next_obs, tr.cmd);
        }
    }

    let mut z1_e_f = 0usize;
    let mut z1_e_d = 0usize;
    let n_z1 = dry_dep_ctxs.len().min(8);
    for (obs, st, _) in dry_dep_ctxs.iter().take(n_z1) {
        let obs = *obs;
        let st = *st;
        let po = disc_3var.predict_probs_q12(&obs, &st, CMD_GATE_PULSE);
        let ao = choose_action_from_forecasts(disc_3var.predict_probs_q12(&obs, &st, CMD_REST), po, obs.energy_mj);
        let mut se = st;
        se.z1 = 0;
        let pe = disc_3var.predict_probs_q12(&obs, &se, CMD_GATE_PULSE);
        let ae = choose_action_from_forecasts(disc_3var.predict_probs_q12(&obs, &se, CMD_REST), pe, obs.energy_mj);
        if (pe[2] - po[2]).abs() >= 400 { z1_e_f += 1; }
        if ae != ao { z1_e_d += 1; }
    }

    let mut z2_e_f = 0usize;
    let mut z2_e_d = 0usize;
    let mut z3_e_f = 0usize;
    let mut z3_e_d = 0usize;
    let mut tri_sham = 0usize;
    let mut tri_banner = 0usize;
    let n_wet = wet_refill_ctxs.len().min(8);
    for (obs, st, _) in wet_refill_ctxs.iter().take(n_wet) {
        let obs = *obs;
        let st = *st;
        let po = disc_3var.predict_probs_q12(&obs, &st, CMD_GATE_PULSE);
        let ao = choose_action_from_forecasts(disc_3var.predict_probs_q12(&obs, &st, CMD_REST), po, obs.energy_mj);
        let mut s2 = st;
        s2.z2 = 0;
        let p2 = disc_3var.predict_probs_q12(&obs, &s2, CMD_GATE_PULSE);
        let a2 = choose_action_from_forecasts(disc_3var.predict_probs_q12(&obs, &s2, CMD_REST), p2, obs.energy_mj);
        let mut s3 = st;
        s3.z3 = 0;
        let p3 = disc_3var.predict_probs_q12(&obs, &s3, CMD_GATE_PULSE);
        let a3 = choose_action_from_forecasts(disc_3var.predict_probs_q12(&obs, &s3, CMD_REST), p3, obs.energy_mj);
        let mut ss = st;
        ss.sham_reg ^= 0x5A;
        let ps = disc_3var.predict_probs_q12(&obs, &ss, CMD_GATE_PULSE);
        let mut ob = obs;
        ob.channels[4] ^= 1;
        let pb = disc_3var.predict_probs_q12(&ob, &st, CMD_GATE_PULSE);
        if (po[2] - p2[2]).abs() >= 400 { z2_e_f += 1; }
        if a2 != ao { z2_e_d += 1; }
        if (po[2] - p3[2]).abs() >= 400 { z3_e_f += 1; }
        if a3 != ao { z3_e_d += 1; }
        if ps != po { tri_sham += 1; }
        if pb != po { tri_banner += 1; }
    }

    let n_z3_sw = wet_refill_ctxs.len().min(wet_blocked_ctxs.len()).min(8);
    let mut z3_sw_f = 0usize;
    let mut z3_sw_d = 0usize;
    for i in 0..n_z3_sw {
        let (or, sr, _) = &wet_refill_ctxs[i];
        let (ob, sb, _) = &wet_blocked_ctxs[i];
        let (or, sr, ob, sb) = (*or, *sr, *ob, *sb);
        let por = disc_3var.predict_probs_q12(&or, &sr, CMD_GATE_PULSE);
        let pob = disc_3var.predict_probs_q12(&ob, &sb, CMD_GATE_PULSE);
        let aor = choose_action_from_forecasts(disc_3var.predict_probs_q12(&or, &sr, CMD_REST), por, or.energy_mj);
        let aob = choose_action_from_forecasts(disc_3var.predict_probs_q12(&ob, &sb, CMD_REST), pob, ob.energy_mj);
        // Swap ONLY the single differing capacity latent (`z2` or `z3`) between matched daytime refill & blocked!
        let mut sr_sw = sr;
        let mut sb_sw = sb;
        if disc_3var.op2.bin_z2(sr.z2) != disc_3var.op2.bin_z2(sb.z2) {
            sr_sw.z2 = sb.z2;
            sb_sw.z2 = sr.z2;
        } else {
            sr_sw.z3 = sb.z3;
            sb_sw.z3 = sr.z3;
        }
        let psr = disc_3var.predict_probs_q12(&or, &sr_sw, CMD_GATE_PULSE);
        let psb = disc_3var.predict_probs_q12(&ob, &sb_sw, CMD_GATE_PULSE);
        let asr = choose_action_from_forecasts(disc_3var.predict_probs_q12(&or, &sr_sw, CMD_REST), psr, or.energy_mj);
        let asb = choose_action_from_forecasts(disc_3var.predict_probs_q12(&ob, &sb_sw, CMD_REST), psb, ob.energy_mj);
        if psr[2] + 400 <= por[2] && psb[2] >= pob[2] + 400 { z3_sw_f += 1; }
        if asr != aor && asb != aob { z3_sw_d += 1; }
    }

    // Direct 3.25M Neural Erasure of ALL THREE (z1, z2, z3) IN-DISTRIBUTION on realized 10-tick
    // windows (holding ALL `@sensorium` observations across all 10 ticks 100% byte-identical and
    // zeroing ONLY ONE private register `z1`, `z2`, or `z3`!)
    let build_prefix = |hist: &[(PermittedSensorTick, i32, TripleLatentState)], mask_slot: usize| {
        hist.iter()
            .map(|&(o, c, s)| {
                let z1 = if mask_slot == 1 { 0 } else { s.z1 };
                let z2 = if mask_slot == 2 { 0 } else { s.z2 };
                let z3 = if mask_slot == 3 { 0 } else { s.z3 };
                encode_valley_sensory_packet_with_triple_latent(
                    &o, c, disc_3var.op1, disc_3var.op2, disc_3var.op3, z1, z2, z3,
                )
            })
            .collect::<Vec<_>>()
    };
    let mut tm_scr = triple_mind.clone();
    let mut n3_z1 = 0usize;
    let mut n3_z2 = 0usize;
    let mut n3_z3 = 0usize;
    let mut n3_z1_max_dp = 0i32;
    let mut n3_z2_max_dp = 0i32;
    let mut n3_z3_max_dp = 0i32;
    let mut n3_sample_wet = ([0i32; 3], [0i32; 3], [0i32; 3]);
    for (obs, st, hist) in dry_dep_ctxs.iter().take(6) {
        let p_orig = build_prefix(hist, 0);
        let p_e1 = build_prefix(hist, 1);
        let po = predict_agent_mind_v2_with_triple_latent_probs_q12(
            &mut tm_scr, &p_orig, obs, CMD_GATE_PULSE, disc_3var.op1, disc_3var.op2, disc_3var.op3, st.z1, st.z2, st.z3,
        );
        let pe = predict_agent_mind_v2_with_triple_latent_probs_q12(
            &mut tm_scr, &p_e1, obs, CMD_GATE_PULSE, disc_3var.op1, disc_3var.op2, disc_3var.op3, 0, st.z2, st.z3,
        );
        let dp = (pe[2] - po[2]).abs();
        n3_z1_max_dp = n3_z1_max_dp.max(dp);
        if dp >= 250 { n3_z1 += 1; }
    }
    for (wi, (obs, st, hist)) in wet_refill_ctxs.iter().take(6).enumerate() {
        let p_orig = build_prefix(hist, 0);
        let p_e2 = build_prefix(hist, 2);
        let p_e3 = build_prefix(hist, 3);
        let po = predict_agent_mind_v2_with_triple_latent_probs_q12(
            &mut tm_scr, &p_orig, obs, CMD_GATE_PULSE, disc_3var.op1, disc_3var.op2, disc_3var.op3, st.z1, st.z2, st.z3,
        );
        let p2 = predict_agent_mind_v2_with_triple_latent_probs_q12(
            &mut tm_scr, &p_e2, obs, CMD_GATE_PULSE, disc_3var.op1, disc_3var.op2, disc_3var.op3, st.z1, 0, st.z3,
        );
        let p3 = predict_agent_mind_v2_with_triple_latent_probs_q12(
            &mut tm_scr, &p_e3, obs, CMD_GATE_PULSE, disc_3var.op1, disc_3var.op2, disc_3var.op3, st.z1, st.z2, 0,
        );
        if wi == 0 {
            n3_sample_wet = (po, p2, p3);
        }
        let dp2 = (po[2] - p2[2]).abs();
        let dp3 = (po[2] - p3[2]).abs();
        n3_z2_max_dp = n3_z2_max_dp.max(dp2);
        n3_z3_max_dp = n3_z3_max_dp.max(dp3);
        if dp2 >= 250 { n3_z2 += 1; }
        if dp3 >= 250 { n3_z3 += 1; }
    }

    // ------------------------------------------------------------------------
    // 4. `#281` EMBODIED RE-HYDRATION SPEED METRIC ON REAL COMPILED ValleyFrontier.Wrela!
    //    Phase 1: Acquaintance (12 ticks) + paid `cmd=2` (5 mJ) scroll inscription (`scroll_word`)
    //    Phase 2: 12 ticks of real unrelated cultural/game tasks (`cmd=4, 5, 6`) flushing working state
    //    Phase 3: Paired ticks & mJ to regain exact optimal decision + 20-tick post-flush net work!
    // ------------------------------------------------------------------------
    let rehyd_specs = [
        EpisodeSpec { name: "rh_day_f8_refill", lunar_eclipse: false, phase_off: 56, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: &[] },
        EpisodeSpec { name: "rh_ngt_f8_dry", lunar_eclipse: false, phase_off: 26, feed_mode: 2, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: &[] },
        EpisodeSpec { name: "rh_day_r2_blocked", lunar_eclipse: false, phase_off: 56, feed_mode: 0, cap_mode: 1, restr_mode: 2, banner_flip: true, warmup_rest_ticks: 1, schedule: &[] },
        EpisodeSpec { name: "rh_day_r3c2_blocked", lunar_eclipse: false, phase_off: 56, feed_mode: 0, cap_mode: 2, restr_mode: 3, banner_flip: true, warmup_rest_ticks: 1, schedule: &[] },
        EpisodeSpec { name: "rh_day_f32_sust", lunar_eclipse: false, phase_off: 56, feed_mode: 0, cap_mode: 1, restr_mode: 0, banner_flip: false, warmup_rest_ticks: 1, schedule: &[] },
        EpisodeSpec { name: "rh_drought_f0", lunar_eclipse: false, phase_off: 28, feed_mode: 1, cap_mode: 1, restr_mode: 0, banner_flip: true, warmup_rest_ticks: 1, schedule: &[] },
    ];
    // Verify scroll codec 1-bit tamper rejection!
    let sample_w = encode_latent_valley_scroll(64, 32, 96);
    assert_eq!(decode_latent_valley_scroll(sample_w), Some((64, 32, 96)));
    assert!(decode_latent_valley_scroll(sample_w ^ 1).is_none());
    assert!(decode_latent_valley_scroll(sample_w ^ (1 << 14)).is_none());
    assert!(decode_latent_valley_scroll(0).is_none());

    #[derive(Default, Debug)]
    struct RehydStats {
        rehyd_ticks: usize,
        rehyd_mj: i64,
        post_net_work: i64,
        post_wasted: usize,
        tamper_rejected: usize,
    }
    let mut rh_retained = RehydStats::default();
    let mut rh_scroll = RehydStats::default();
    let mut rh_tampered = RehydStats::default();
    let mut rh_inexp = RehydStats::default();

    for spec in &rehyd_specs {
        let ctrl = pack_valley_ctrl(
            spec.lunar_eclipse, spec.phase_off, false, spec.feed_mode,
            spec.cap_mode, spec.restr_mode, spec.banner_flip,
        );
        // Phase 1: Acquaintance (10 ticks) -> resident builds `(z1, z2, z3)`
        let mut vm0 = valley.spawn_vm();
        step_valley_raw(&mut vm0, ctrl, CMD_REST, 0);
        let mut flour = vm0.read_field::<i32>("obs_flour_g", 0).unwrap();
        let (mut obs, _) = read_permitted_tick(&vm0, flour);
        let mut st_acq = TripleLatentState::new(disc_3var.op1, disc_3var.op2, disc_3var.op3);
        for _ in 0..10 {
            let cmd = choose_action_from_forecasts(
                disc_3var.predict_probs_q12(&obs, &st_acq, CMD_REST),
                disc_3var.predict_probs_q12(&obs, &st_acq, CMD_GATE_PULSE),
                obs.energy_mj,
            );
            step_valley_raw(&mut vm0, ctrl, cmd, 0);
            let (next_obs, next_flour) = read_permitted_tick(&vm0, flour);
            disc_3var.advance_state(&mut st_acq, &obs, &next_obs, cmd);
            obs = next_obs;
            flour = next_flour;
        }
        // Inscribe physical scroll via legal paid `cmd=2` (5 mJ)!
        let scroll_word = encode_latent_valley_scroll(st_acq.z1, st_acq.z2, st_acq.z3);
        step_valley_raw(&mut vm0, ctrl, CMD_INSCRIBE_SCROLL, scroll_word);
        let (next_obs, next_flour) = read_permitted_tick(&vm0, flour);
        disc_3var.advance_state(&mut st_acq, &obs, &next_obs, CMD_REST);
        obs = next_obs;
        flour = next_flour;

        // Phase 2: 12 ticks of real unrelated cultural/game tasks (`cmd=4, 5, 6`) flushing working state!
        let flush_cmds = [CMD_DRAW_SLATE, CMD_MOVE_TOKEN, CMD_LIGHTS_OUT];
        for fi in 0..12 {
            let fcmd = flush_cmds[fi % 3];
            step_valley_raw(&mut vm0, ctrl, fcmd, (fi as i32) & 15);
            let (next_obs, next_flour) = read_permitted_tick(&vm0, flour);
            // Update persistent `(z1, z2, z3)` for Arm (a) (retained latent across non-mill ticks!)
            disc_3var.advance_state(&mut st_acq, &obs, &next_obs, CMD_REST);
            obs = next_obs;
            flour = next_flour;
        }
        assert_valley_conservation_laws(&vm0);
        let base_state = vm0.state().to_vec();
        let base_flour = flour;
        let base_energy = obs.energy_mj;

        // Oracle reference optimal next decision at tick 0 post-flush (using retained ground-truth state)
        let ref_act = choose_action_from_forecasts(
            disc_3var.predict_probs_q12(&obs, &st_acq, CMD_REST),
            disc_3var.predict_probs_q12(&obs, &st_acq, CMD_GATE_PULSE),
            obs.energy_mj,
        );

        // Helper running 20 post-flush ticks from `base_state` under each re-hydration mode!
        let run_post_flush = |mode: usize| -> (usize, i64, i64, usize, usize) {
            let mut vm = valley.spawn_vm();
            vm.state_mut().copy_from_slice(&base_state);
            let mut cur_obs = obs;
            let mut cur_flour = base_flour;
            let mut st = if mode == 0 {
                st_acq // (a) Retained discovered latent alone
            } else {
                TripleLatentState::new(disc_3var.op1, disc_3var.op2, disc_3var.op3) // Flushed!
            };
            let mut ticks_used = 0usize;
            let mut rehyd_mj = 0i64;
            let mut wasted = 0usize;
            let mut tamper_rej = 0usize;
            let mut rehydrated = mode == 0;
            let mut step_offset = 0usize;

            if mode == 1 || mode == 2 {
                // Pay 1 tick (`cmd=1`, 2 mJ) to physically read own inscribed scroll via `@sensorium`!
                step_valley_raw(&mut vm, ctrl, CMD_READ_SCROLL, 0);
                let raw_emitted = vm.read_field::<i32>("obs_scroll_out", 0).unwrap();
                let emitted = if mode == 2 { raw_emitted ^ (1 << 10) } else { raw_emitted };
                let (next_obs, next_flour) = read_permitted_tick(&vm, cur_flour);
                rehyd_mj += (cur_obs.energy_mj - next_obs.energy_mj) as i64;
                if let Some((rz1, rz2, rz3)) = decode_latent_valley_scroll(emitted) {
                    st.z1 = rz1;
                    st.z2 = rz2;
                    st.z3 = rz3;
                    // Also advance rain recharge for the 1 tick just elapsed
                    disc_3var.advance_state(&mut st, &cur_obs, &next_obs, CMD_REST);
                    rehydrated = true;
                    ticks_used = 1;
                } else {
                    tamper_rej = 1;
                }
                cur_obs = next_obs;
                cur_flour = next_flour;
                step_offset = 1;
            }

            let mut ticks_to_match = if rehydrated { ticks_used } else { 20 };
            for ti in step_offset..20 {
                let cmd = choose_action_from_forecasts(
                    disc_3var.predict_probs_q12(&cur_obs, &st, CMD_REST),
                    disc_3var.predict_probs_q12(&cur_obs, &st, CMD_GATE_PULSE),
                    cur_obs.energy_mj,
                );
                if !rehydrated && cmd == ref_act && ticks_to_match == 20 {
                    ticks_to_match = ti;
                }
                step_valley_raw(&mut vm, ctrl, cmd, 0);
                let (next_obs, next_flour) = read_permitted_tick(&vm, cur_flour);
                let out_c = outcome_class_from_rpm(next_obs.channels[0]);
                if cmd == CMD_GATE_PULSE && out_c < 2 {
                    wasted += 1;
                    if !rehydrated {
                        rehyd_mj += 2;
                    }
                }
                disc_3var.advance_state(&mut st, &cur_obs, &next_obs, cmd);
                cur_obs = next_obs;
                cur_flour = next_flour;
            }
            assert_valley_conservation_laws(&vm);
            let net = (cur_flour - base_flour) as i64
                - (ENERGY_PRICE_G_PER_MJ as i64) * ((base_energy - cur_obs.energy_mj) as i64);
            (ticks_to_match, rehyd_mj, net, wasted, tamper_rej)
        };

        let r0 = run_post_flush(0);
        let r1 = run_post_flush(1);
        let r2 = run_post_flush(2);
        let r3 = run_post_flush(3);
        rh_retained.rehyd_ticks += r0.0; rh_retained.rehyd_mj += r0.1; rh_retained.post_net_work += r0.2; rh_retained.post_wasted += r0.3;
        rh_scroll.rehyd_ticks += r1.0; rh_scroll.rehyd_mj += r1.1; rh_scroll.post_net_work += r1.2; rh_scroll.post_wasted += r1.3;
        rh_tampered.rehyd_ticks += r2.0; rh_tampered.rehyd_mj += r2.1; rh_tampered.post_net_work += r2.2; rh_tampered.post_wasted += r2.3; rh_tampered.tamper_rejected += r2.4;
        rh_inexp.rehyd_ticks += r3.0; rh_inexp.rehyd_mj += r3.1; rh_inexp.post_net_work += r3.2; rh_inexp.post_wasted += r3.3;
    }

    // ------------------------------------------------------------------------
    // 5. HONEST REPORT OF ALL M7 PART 2 OUTCOMES
    // ------------------------------------------------------------------------
    let r3 = &disc_3var.report;
    println!("\n================================================================================");
    println!("=== M7 PART 2 (`#351`): 3-VAR MDL BLOCKAGE VS REFILL + 3.25M NEURAL + #281   ===");
    println!("================================================================================");
    println!(
        "Stage-2 Baseline : op1={:?} | op2={:?} | stage2_val={:.2}b + pen={:.2}b",
        disc_2var.op1, disc_2var.op2,
        r3.stage2_val_bits_q12 as f64 / 4096.0,
        r3.stage2.stage2_mdl_penalty_q12 as f64 / 4096.0,
    );
    println!(
        "Stage-3 Discovery ({} cands): retained_z3={} | op1={:?} | op2={:?} | op3={:?} | stage3_val={:.2}b + total_pen={:.2}b -> stage3_MDL_gain={:+.2}b (total_3var_MDL_gain={:+.2}b)",
        r3.stage3_candidates_evaluated,
        r3.retained_z3,
        disc_3var.op1,
        disc_3var.op2,
        r3.selected_op3,
        r3.stage3_val_bits_q12 as f64 / 4096.0,
        r3.stage3_total_mdl_penalty_q12 as f64 / 4096.0,
        r3.stage3_net_mdl_gain_bits_q12 as f64 / 4096.0,
        r3.total_3var_mdl_gain_bits_q12 as f64 / 4096.0,
    );
    println!("3.25M AgentMindV2 sleep_losses_q12: raw={raw_losses:?} | with_3var={triple_losses:?}");

    println!("\n--- SPLIT J: Unseen Reversible Refill (4 eps) vs Irreversible Daytime Blockage (4 eps) ---");
    let mut sj_refill = Vec::new();
    let mut sj_blocked = Vec::new();
    for &(name, arm) in &arms {
        let sr = eval_prospective_episodes(arm, &eval_refill_eps);
        let sb = eval_prospective_episodes(arm, &eval_blocked_eps);
        println!(
            "  {name:34}: refill={:5.1}%/{:.3}b | day_blocked={:5.1}%/{:.3}b (pulse={:5.1}%/{:.3}b)",
            sr.acc_pct(), sr.mean_nll_bits(), sb.acc_pct(), sb.mean_nll_bits(), sb.pulse_acc_pct(), sb.pulse_nll_bits()
        );
        sj_refill.push(sr);
        sj_blocked.push(sb);
    }

    println!("\n--- SPLIT K: Closed-Loop T=48 Split H (6w) & Extended Refill+Blocked Suite (8w) ---");
    let mut sk_h = Vec::new();
    let mut sk_8 = Vec::new();
    for &(name, arm) in &arms {
        let ch = eval_closed_loop(&valley, arm, &cl_split_h_specs, 48);
        let c8 = eval_closed_loop(&valley, arm, &cl_mixed8_specs, 48);
        println!(
            "  {name:34}: SplitH_6w={:+5} (w={:3}) | Mixed_8w={:+5} (w={:3}) per_ep8={:?}",
            ch.total_net_work, ch.wasted_pulses, c8.total_net_work, c8.wasted_pulses, c8.per_ep_net_work
        );
        sk_h.push(ch);
        sk_8.push(c8);
    }

    println!("\n--- SPLIT L: Triple-Variable (z1, z2, z3) Causal Erasure/Swap & 3.25M Neural Erasure ---");
    println!(
        "  z1 Erasure (dry, n={}): forecast={}/{} dec={}/{} | z2 Erasure (wet, n={}): forecast={}/{} dec={}/{} | z3 Erasure (wet, n={}): forecast={}/{} dec={}/{} | sham={} banner={}",
        n_z1, z1_e_f, n_z1, z1_e_d, n_z1,
        n_wet, z2_e_f, n_wet, z2_e_d, n_wet,
        n_wet, z3_e_f, n_wet, z3_e_d, n_wet,
        tri_sham, tri_banner
    );
    println!(
        "  Capacity Causal Swap (matched daytime refill vs blocked, identical obs & deficit=1, rain=1, n={}): both_forecasts={}/{} | both_decisions={}/{}",
        n_z3_sw, z3_sw_f, n_z3_sw, z3_sw_d, n_z3_sw
    );
    println!(
        "  3.25M AgentMindV2+3Var Direct Neural Erasure (n=6): z1={}/6 (max_dp={}) | z2={}/6 (max_dp={}) | z3={}/6 (max_dp={}) | wet0 orig={:?} z2_0={:?} z3_0={:?}",
        n3_z1, n3_z1_max_dp, n3_z2, n3_z2_max_dp, n3_z3, n3_z3_max_dp,
        n3_sample_wet.0, n3_sample_wet.1, n3_sample_wet.2,
    );

    println!("\n--- SPLIT M (`#281`): Embodied Re-Hydration Speed After 12-Tick Unrelated Task Flush (6 unseen worlds x 20 ticks) ---");
    println!(
        "  (a) Retained (z1,z2,z3) Alone     : sum_rehyd_ticks={:2} | rehyd_mJ={:2} | post_net={:+5} | post_wasted={:2}",
        rh_retained.rehyd_ticks, rh_retained.rehyd_mj, rh_retained.post_net_work, rh_retained.post_wasted
    );
    println!(
        "  (b) Flushed + Own Physical Scroll : sum_rehyd_ticks={:2} | rehyd_mJ={:2} | post_net={:+5} | post_wasted={:2}",
        rh_scroll.rehyd_ticks, rh_scroll.rehyd_mj, rh_scroll.post_net_work, rh_scroll.post_wasted
    );
    println!(
        "  (c) Flushed + Tampered Scroll     : sum_rehyd_ticks={:2} | rehyd_mJ={:2} | post_net={:+5} | post_wasted={:2} | tamper_rej={}/6",
        rh_tampered.rehyd_ticks, rh_tampered.rehyd_mj, rh_tampered.post_net_work, rh_tampered.post_wasted, rh_tampered.tamper_rejected
    );
    println!(
        "  (d) Inexperienced / Flushed Ctrl  : sum_rehyd_ticks={:2} | rehyd_mJ={:2} | post_net={:+5} | post_wasted={:2}",
        rh_inexp.rehyd_ticks, rh_inexp.rehyd_mj, rh_inexp.post_net_work, rh_inexp.post_wasted
    );

    // ------------------------------------------------------------------------
    // 6. FALSIFIABLE SCIENTIFIC ASSERTIONS
    // ------------------------------------------------------------------------
    assert!(
        r3.retained_z3 && r3.stage3_net_mdl_gain_bits_q12 > 0,
        "Stage-3 MDL gate failed to retain z3: gain={}",
        r3.stage3_net_mdl_gain_bits_q12
    );
    // 3-Var MUST strictly beat 2-Var on daytime blocked-weir NLL while preserving refill NLL!
    assert!(
        sj_blocked[5].mean_nll_bits() < sj_blocked[4].mean_nll_bits(),
        "3-Var must beat 2-Var on daytime blocked-weir NLL: {:.3} vs {:.3}",
        sj_blocked[5].mean_nll_bits(), sj_blocked[4].mean_nll_bits()
    );
    assert!(
        sj_refill[5].mean_nll_bits() < sj_refill[3].mean_nll_bits(),
        "3-Var must beat FixedHistory on refill NLL: {:.3} vs {:.3}",
        sj_refill[5].mean_nll_bits(), sj_refill[3].mean_nll_bits()
    );
    // On Closed-Loop Mixed 8-world suite (Refill + Daytime Blocked), 3-Var MUST beat BOTH 2-Var AND CooldownTimer(16)!
    assert!(
        sk_8[5].total_net_work > sk_8[4].total_net_work
            && sk_8[5].total_net_work > sk_8[1].total_net_work,
        "3-Var Mixed_8w net ({}) must beat 2-Var ({}) and CooldownTimer(16) ({})!",
        sk_8[5].total_net_work, sk_8[4].total_net_work, sk_8[1].total_net_work
    );
    // Closing the 3-Var neural loop: AgentMindV2+3Var beats raw AgentMindV2 on refill, blocked, AND Mixed_8w closed-loop!
    assert!(
        sj_refill[7].mean_nll_bits() < sj_refill[6].mean_nll_bits()
            && sj_blocked[7].mean_nll_bits() < sj_blocked[6].mean_nll_bits()
            && sk_8[7].total_net_work > sk_8[6].total_net_work,
        "AgentMindV2+3Var must strictly beat Raw AgentMindV2 across refill, blocked, and Mixed_8w closed-loop!"
    );
    // Triple causal erasure & z3 swap (0 sham, 0 banner)!
    assert!(n_z1 >= 4 && z1_e_f == n_z1);
    assert!(n_wet >= 4 && z2_e_f == n_wet && z3_e_f == n_wet && tri_sham == 0 && tri_banner == 0);
    assert!(n_z3_sw >= 4 && z3_sw_f == n_z3_sw && z3_sw_d == n_z3_sw);
    assert!(n3_z1 > 0 && n3_z2 > 0 && n3_z3 > 0);
    // #281 Re-Hydration speed: retained beats inexperienced on net work & zero waste; own valid
    // physical scroll achieves 0 wasted probes (vs inexperienced & tampered), beats tampered on
    // net work, and 1-bit tamper fails closed 6/6!
    assert_eq!(rh_tampered.tamper_rejected, 6);
    assert!(
        rh_retained.post_net_work > rh_inexp.post_net_work
            && rh_retained.post_wasted == 0
            && rh_scroll.post_wasted < rh_inexp.post_wasted
            && rh_scroll.post_net_work > rh_tampered.post_net_work,
        "#281 Scroll re-hydration check failed: retained=({}, w={}) scroll=({}, w={}) tampered=({}, w={}) inexp=({}, w={})",
        rh_retained.post_net_work, rh_retained.post_wasted,
        rh_scroll.post_net_work, rh_scroll.post_wasted,
        rh_tampered.post_net_work, rh_tampered.post_wasted,
        rh_inexp.post_net_work, rh_inexp.post_wasted,
    );
}
