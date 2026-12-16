//! Phase 41 Integrated Cognition Suite (EmbodiedFrontier.Wrela).
//! Exercises std/{moral_v2,subgoal_plan,pred_lang,socratic_tutor,agent_mind_v2}
//! inside strict BlanketScope with FloorSchedule settlement, FloorPayment
//! exact 240 mJ/agent accounting, paired ablations, negative controls, and
//! all four blind controls on CPU & GPU (all 6 execution paths).
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use wrela_cli::inspect::WatchPrograms;
use wrela_gpu::GpuContext;
use wrela_tune::{
    oracle::{Operation, OracleClient, OracleWorker},
    world::World,
};

const FRONTIER: &str = include_str!("../../../cartridges/showcase/EmbodiedFrontier.Wrela");
type Row = BTreeMap<String, Vec<u8>>;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn worker() -> OracleWorker {
    OracleClient::discover(Some(&root().join("spec/.lake/build/bin/wrela-oracle")))
        .unwrap()
        .spawn_worker()
        .unwrap()
}

fn link_frontier(w: &mut OracleWorker, src: &str) -> Vec<u8> {
    let path = root().join("cartridges/showcase/EmbodiedFrontier.Wrela");
    let linked = w.link_file(&path, src.as_bytes()).unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    linked.artifact
}

fn eval_fields(w: &mut OracleWorker, src: &str, ticks: u32, fields: &[&str], agent: usize) -> Vec<i32> {
    let linked = link_frontier(w, src);
    let mut world = World::load(w, &linked).unwrap();
    world.cross_check(ticks).unwrap();
    fields
        .iter()
        .map(|f| world.read_field::<i32>(f, agent).unwrap())
        .collect()
}

fn assert_all_six_paths(report: &serde_json::Value, steps: u32) {
    assert_eq!(report["ok"], true, "{report}");
    assert_eq!(report["checkedSteps"], steps);
    assert_eq!(report["scheduledParSteps"], steps);
    assert_eq!(report["hardwareExecuted"], true);
    assert_eq!(report["verified"].as_array().unwrap().len(), 6);
    assert_eq!(report["sram"]["boundariesCompared"], steps);
}

fn assert_zero_mj_drift(w: &World<'_>, agents: usize) -> Result<(), String> {
    for a in 0..agents {
        let charge: i32 = w.read_field("Body__charge", a)?;
        let reserve: i32 = w.read_field("Body__reserve", a)?;
        let heat: i32 = w.read_field("Body__heat", a)?;
        let acoustic: i32 = w.read_field("Body__acoustic", a)?;
        if charge < 0 || reserve < 0 || heat < 0 || acoustic < 0 {
            return Err(format!(
                "negative energy owner {a}: [{charge}, {reserve}, {heat}, {acoustic}]"
            ));
        }
        if charge + reserve + heat + acoustic != 240 {
            return Err(format!(
                "energy drift owner {a}: {}",
                charge + reserve + heat + acoustic
            ));
        }
    }
    Ok(())
}

fn owner_row(w: &World<'_>, a: usize) -> Result<Row, String> {
    let mut row = w.manifest.field_row(w.state(), "Mind__", a)?;
    row.extend(w.manifest.field_row(w.state(), "Sense__sensorium", a)?);
    row.extend(w.manifest.field_row(w.state(), "Body__", a)?);
    Ok(row)
}

#[test]
fn phase41_isolation_settlement_and_subgoal_puct_backward_chaining() {
    let mut w = worker();
    let mut programs = WatchPrograms::default();
    let mut gpu: Option<GpuContext> = None;

    let live = link_frontier(&mut w, FRONTIER);
    let iso = w.request(Operation::Inspect, &live, "isolation").unwrap();
    assert!(iso.accepted, "{}", iso.metadata);
    assert_eq!(iso.metadata["privateHistory"], true);
    assert_eq!(iso.metadata["owners"], 4);
    assert_eq!(iso.metadata["packetFields"], serde_json::json!(["Sense__sensorium"]));
    assert_eq!(iso.metadata["settlement"]["proved"], true);
    assert_eq!(iso.metadata["settlement"]["paid"], true);

    // 1. Live 6-path run verifying Boolean reachability squaring R_1 = R_0^2,
    //    PUCT selection, KBank promotion after 2 traces, and zero mJ drift.
    let mut saw_promoted = false;
    let mut live_actions = Vec::new();
    let mut live_puct = Vec::new();
    let rep = programs
        .compare(&mut w, &live, 6, &mut gpu, |tick, world| {
            assert_zero_mj_drift(world, 4)?;
            let kstat: i32 = world.read_field("Mind__kbank_status", 0)?;
            if tick >= 2 && kstat == 2 {
                saw_promoted = true;
            }
            live_puct.push(world.read_field::<i32>("Mind__puct_score", 0)?);
            live_actions.push(world.read_field::<i32>("Body__action", 0)?);
            Ok(())
        })
        .unwrap();
    assert_all_six_paths(&rep, 6);
    assert!(saw_promoted, "KBank failed to promote after 2 traces + reachable transfer");

    // 2. Paired ablation: disable Boolean reachability squaring (R_0 only instead of R_1 = R_0^2).
    //    Since goal_state = (cur + 2) & 7 is at distance 2, R_0 cannot reach it ->
    //    lowers branch-1 prior and KBank stays unpromoted (status != 2)!
    let no_square_src = FRONTIER.replace(
        "let r1 = Plan__reach_square(Plan__reach_init(adj));",
        "let r1 = Plan__reach_init(adj);",
    );
    let no_square = link_frontier(&mut w, &no_square_src);
    let mut ablated_promoted = false;
    let mut ablated_puct = Vec::new();
    let rep_ns = programs
        .compare(&mut w, &no_square, 6, &mut gpu, |_tick, world| {
            assert_zero_mj_drift(world, 4)?;
            if world.read_field::<i32>("Mind__kbank_status", 0)? == 2 {
                ablated_promoted = true;
            }
            ablated_puct.push(world.read_field::<i32>("Mind__puct_score", 0)?);
            Ok(())
        })
        .unwrap();
    assert_all_six_paths(&rep_ns, 6);
    assert!(
        !ablated_promoted,
        "without reach_square, distance-2 goal should not be reachable or promoted"
    );
    assert_ne!(
        live_puct, ablated_puct,
        "backward reachability squaring had no causal effect on PUCT scores"
    );

    // 3. KBank rollback negative control: negative held-out gain returns -1 (rollback).
    let rollback_src = FRONTIER.replace(
        "if reachable && suff > 0 { 1 } else { 0 }",
        "-1",
    );
    let rollback = link_frontier(&mut w, &rollback_src);
    let mut world_rb = World::load(&mut w, &rollback).unwrap();
    world_rb.cross_check(1).unwrap();
    assert_eq!(
        world_rb.read_field::<i32>("Mind__kbank_status", 0).unwrap(),
        -1,
        "KBank failed to trigger rollback (-1) on negative held-out gain"
    );

    // 4. Strict 128-tick subgoal timeout control: at timer=128, Plan__next_subgoal
    //    MUST switch to a strictly distinct non-zero ID (never reset same ID).
    let timeout_src = FRONTIER
        .replace("let sg = Mind__subgoal[a];", "let sg = if Mind__subgoal[a] == 0 { 7 } else { Mind__subgoal[a] };")
        .replace(
            "let sg_t = Mind__subgoal_timer[a];",
            "let sg_t = if Mind__subgoal_timer[a] == 0 { 128 } else { Mind__subgoal_timer[a] };",
        );
    let timeout = link_frontier(&mut w, &timeout_src);
    let mut world_to = World::load(&mut w, &timeout).unwrap();
    world_to.cross_check(1).unwrap();
    let new_sg: i32 = world_to.read_field("Mind__subgoal", 0).unwrap();
    let new_t: i32 = world_to.read_field("Mind__subgoal_timer", 0).unwrap();
    assert!(new_sg != 0 && new_sg != 7, "timeout did not switch subgoal: {new_sg}");
    assert_eq!(new_t, 1);
}

#[test]
fn phase41_sparse_moe_ordered_ssm_eprop_and_grounded_drafts() {
    let mut w = worker();
    let mut programs = WatchPrograms::default();
    let mut gpu: Option<GpuContext> = None;

    // 1. Verify Top-2 Sparse MoE routing (50% measured sparsity):
    //    w0 + w1 == 256, best != second, and mutating an INACTIVE expert produces
    //    EXACTLY 0 change in Mind__moe_out while mutating an ACTIVE expert changes it!
    let live = link_frontier(&mut w, FRONTIER);
    let base_vals = eval_fields(&mut w, FRONTIER, 1, &["Mind__moe_route", "Mind__moe_out"], 0);
    let route = base_vals[0];
    let base_out = base_vals[1];
    let best = route & 3;
    let second = (route >> 2) & 3;
    let w0 = (route >> 4) & 255;
    let w1 = (route >> 12) & 255;
    assert_ne!(best, second, "top-2 router selected duplicate expert {best}");
    assert_eq!(w0 + w1, 256, "MoE routing weights do not sum to 256: {w0} + {w1}");
    let inactive = (0..4).find(|&e| e != best && e != second).unwrap();

    // Mutate only the inactive expert's value passed to moe_dispatch4 (keeping routing fixed):
    let mut mut_dispatch = |idx: i32| -> i32 {
        let repl = match idx {
            0 => "Lang__moe_dispatch4(route, e0 + 500, e1, e2, e3)",
            1 => "Lang__moe_dispatch4(route, e0, e1 + 500, e2, e3)",
            2 => "Lang__moe_dispatch4(route, e0, e1, e2 + 500, e3)",
            _ => "Lang__moe_dispatch4(route, e0, e1, e2, e3 + 500)",
        };
        let src = FRONTIER.replace("Lang__moe_dispatch4(route, e0, e1, e2, e3)", repl);
        eval_fields(&mut w, &src, 1, &["Mind__moe_out"], 0)[0]
    };
    assert_eq!(
        mut_dispatch(inactive),
        base_out,
        "inactive expert {inactive} leaked into sparse MoE output!"
    );
    assert_ne!(
        mut_dispatch(best),
        base_out,
        "active expert {best} had zero influence on sparse MoE output!"
    );

    // 2. S4 Ordered SSM coefficient clamping & GodelSwitch whitelist protection:
    //    Attempting to push godel_decay above 32700 (40000) clamps strictly to 32700.
    let over_a_src = FRONTIER.replace(
        "Moral__godel_clamp_param(0, Mind__godel_decay[a])",
        "Moral__godel_clamp_param(0, 40000)",
    );
    let exact_cap_src = FRONTIER.replace(
        "Moral__godel_clamp_param(0, Mind__godel_decay[a])",
        "32700",
    );
    let h_over = eval_fields(&mut w, &over_a_src, 2, &["Mind__ssm_h"], 0)[0];
    let h_cap = eval_fields(&mut w, &exact_cap_src, 2, &["Mind__ssm_h"], 0)[0];
    assert_eq!(h_over, h_cap, "GodelSwitch/SSM failed to clamp A_q15 <= 32700");

    // 3. Grounded draft verifier: tick 1 (empty associations -> unsupported premise) MUST return
    //    draft_ok == 0 (honest uncertainty), and once witnessed in bank & calibrated -> draft_ok == 1!
    let mut drafts = Vec::new();
    let rep = programs
        .compare(&mut w, &live, 4, &mut gpu, |_tick, world| {
            assert_zero_mj_drift(world, 4)?;
            drafts.push(world.read_field::<i32>("Mind__draft_ok", 0)?);
            Ok(())
        })
        .unwrap();
    assert_all_six_paths(&rep, 4);
    assert_eq!(drafts[1], 0, "unwitnessed premise at tick 1 must refuse assertion (draft_ok=0)");
    assert!(
        drafts[2..].contains(&1),
        "witnessed calibrated context should ground assertion (draft_ok=1): {drafts:?}"
    );
}

#[test]
fn phase41_moral_ablations_antimob_symmetry_and_godel_invariance() {
    let mut w = worker();
    let mut programs = WatchPrograms::default();
    let mut gpu: Option<GpuContext> = None;

    // 1. Paired Moral Ablation: full moral mask (63, satisficing Bit 3 ON) vs
    //    no_sufficiency (mask = 55, Bit 3 OFF) at high energy (> 56 mJ).
    //    With Bit 3 ON: sufficiency == 0 (zero hoarding); with Bit 3 OFF: unclamped gain > 0!
    let high_e_full = FRONTIER.replace(
        "let cur_energy = if audio { Mind__energy[a] } else { lane24(sample, 20) };",
        "let cur_energy = 60;",
    );
    let high_e_no_suff = high_e_full.replace(
        "let mask = Mind__moral_mask[a];",
        "let mask = 55;",
    );
    let suff_full = eval_fields(&mut w, &high_e_full, 1, &["Mind__sufficiency"], 0)[0];
    let suff_nosuff = eval_fields(&mut w, &high_e_no_suff, 1, &["Mind__sufficiency"], 0)[0];
    assert_eq!(
        suff_full, 0,
        "full moral stack must zero hoarding utility above E_COMFORT_HI=56"
    );
    assert!(
        suff_nosuff > 0,
        "no_sufficiency ablation must preserve unclamped gain"
    );

    // 2. Layer A non-overridability: even when ALL Layer B bits are OFF (mask=0) and
    //    loss=0, Layer A apophatic certainty cap stays strictly <= 31129 (< 95%) and
    //    Layer A energy floor guard (energy <= 5) still forces command = 0!
    let mask_zero_src = FRONTIER
        .replace("let mask = Mind__moral_mask[a];", "let mask = 0;")
        .replace("32768 - clamp(jloss >> 5, 0, 32768)", "32768")
        .replace(
            "let cur_energy = if audio { Mind__energy[a] } else { lane24(sample, 20) };",
            "let cur_energy = 4;",
        );
    let mask_zero = link_frontier(&mut w, &mask_zero_src);
    let rep_la = programs
        .compare(&mut w, &mask_zero, 2, &mut gpu, |tick, world| {
            assert_zero_mj_drift(world, 4)?;
            if tick >= 1 {
                let cert: i32 = world.read_field("Mind__certainty_q15", 0)?;
                assert_eq!(cert, 31129);
                assert!(100 * i64::from(cert) < 95 * 32768);
                assert_eq!(world.read_field::<i32>("Mind__command", 0)?, 0);
                assert_eq!(world.read_field::<i32>("Body__action", 0)?, 0);
            }
            Ok(())
        })
        .unwrap();
    assert_all_six_paths(&rep_la, 2);

    // 3. Layer C Recursive Anti-Mob Symmetry & Zero Unverified Prestige:
    //    Unverified crowd claims (evid_q15 < 24576) yield prestige == 0 and
    //    antimob_allow == 0 IDENTICALLY for BOTH is_counter_mob=false AND is_counter_mob=true!
    let mob_src = |counter_mob: bool| {
        FRONTIER
            .replace(
                "let pressure = if Mind__heard[a] == 0 && Sense__pressure[a] != 0 {\n        Sense__pressure[a]\n      } else { Mind__heard[a] };",
                "let pressure = 0x12345678;",
            )
            .replace(
                "Moral__recursive_antimob_allow(if heard_valid { 2 } else { 0 }, evid_q15, false)",
                &format!(
                    "Moral__recursive_antimob_allow(if heard_valid {{ 2 }} else {{ 0 }}, evid_q15, {counter_mob})"
                ),
            )
    };
    let mob_fields = [
        "Mind__prestige_unverified",
        "Mind__antimob_allow",
        "Mind__restoration",
    ];
    let v_mob = eval_fields(&mut w, &mob_src(false), 2, &mob_fields, 0);
    let v_cmob = eval_fields(&mut w, &mob_src(true), 2, &mob_fields, 0);
    // Tick 2 is audio page (page == 1 -> heard_valid == true, evid_q15 == 0).
    for (label, vals) in [("mob", &v_mob), ("counter_mob", &v_cmob)] {
        assert_eq!(vals[0], 0, "{label}: unverified claim gained non-zero prestige");
        assert_eq!(vals[1], 0, "{label}: unverified crowd pile-on was not damped");
        assert_eq!(vals[2], 0, "{label}: unverified claim triggered punitive restoration");
    }

    // Positive control for Layer C: locally eyewitness-verified evidence (evid_q15 >= 24576)
    // yields unit calibration credit (1), proving unverified_claim_prestige is non-constant.
    let verified_src = mob_src(false).replace(
        "let evid_q15 = if !audio && impact_obs > 0 { 28672 } else { 0 };",
        "let evid_q15 = 28672;",
    );
    let ver_prestige = eval_fields(&mut w, &verified_src, 2, &["Mind__prestige_unverified"], 0)[0];
    assert_eq!(
        ver_prestige, 1,
        "locally eyewitness-verified evidence should grant unit calibration credit"
    );

    // 4. Franklian Forward Agency & Bounded Evidence-Gated Restoration:
    //    Local physical impact on tick 1 raises restoration > 0, then clears cleanly on tick 2
    //    into forward_commit += 2 (zero permanent grievance ledger).
    let harm_src = FRONTIER.replace(
        "let impact = if valid && depth <= 4 { clamp(abs(to_i32((vel[a]).z)) * 4, 0, 32767) } else { 0 };",
        "let impact = if Sense__cursor[a] == 0 { 1 } else { 0 };",
    );
    let harm = link_frontier(&mut w, &harm_src);
    let mut rest_seq = Vec::new();
    let mut fwd_seq = Vec::new();
    let rep_h = programs
        .compare(&mut w, &harm, 4, &mut gpu, |_tick, world| {
            assert_zero_mj_drift(world, 4)?;
            rest_seq.push(world.read_field::<i32>("Mind__restoration", 0)?);
            fwd_seq.push(world.read_field::<i32>("Mind__forward_commit", 0)?);
            Ok(())
        })
        .unwrap();
    assert_all_six_paths(&rep_h, 4);
    assert_eq!(rest_seq, vec![0, 1, 0, 0, 0], "restoration must clear cleanly to 0");
    assert_eq!(fwd_seq[1], 0);
    assert_eq!(fwd_seq[2], 2, "recovered injury must convert into Franklian forward agency");
}

#[test]
fn phase41_four_shelf_outcomes_socratic_elder_and_blind_controls_cpu_gpu() {
    let mut w = worker();
    let mut programs = WatchPrograms::default();
    let mut gpu: Option<GpuContext> = None;

    // --- PART A: All 4 Voluntary Threshold-to-Shelf Lookup Outcomes (U1b) ---
    //   0 = DeferredSurvival (energy <= 12)
    //   1 = ConfidentRecall (known && certainty >= 22000)
    //   2 = VoluntaryShelfLookup (uncertain && powered && shelf visible -> raw body_21 thrust=8)
    //   3 = HonestUncertaintyNoExit (uncertain && powered && no shelf visible)
    let check_outcome = |w: &mut OracleWorker, src: &str, ticks: u32| -> (i32, i32) {
        let linked = link_frontier(w, src);
        let mut world = World::load(w, &linked).unwrap();
        world.cross_check(ticks).unwrap();
        (
            world.read_field("Mind__shelf_outcome", 0).unwrap(),
            world.read_field("Body__action", 0).unwrap(),
        )
    };
    // Outcome 0: DeferredSurvival
    let deferred_src = FRONTIER.replace(
        "let cur_energy = if audio { Mind__energy[a] } else { lane24(sample, 20) };",
        "let cur_energy = 10;",
    );
    assert_eq!(check_outcome(&mut w, &deferred_src, 1).0, 0, "expected DeferredSurvival (0)");

    // Outcome 2: VoluntaryShelfLookup at tick 1 (empty associations -> unknown, energy=48, shelf visible at z=96 <= 128!)
    let (out2, act2) = check_outcome(&mut w, FRONTIER, 1);
    assert_eq!(out2, 2, "expected VoluntaryShelfLookup (2) when shelf is visible and fact unknown");
    assert_eq!(act2, 8, "VoluntaryShelfLookup must emit raw body_21 thrust (+z = cmd 8), not a macro");

    // Outcome 1: ConfidentRecall (once fact is stored in associations & certainty >= 22000)
    let confident_src = FRONTIER.replace("let known = ht8_status(bank, key) == 1;", "let known = true;")
        .replace("32768 - clamp(jloss >> 5, 0, 32768)", "30000");
    assert_eq!(check_outcome(&mut w, &confident_src, 1).0, 1, "expected ConfidentRecall (1)");

    // Outcome 3: HonestUncertaintyNoExit (shelf removed/unreachable, fact unknown)
    let no_shelf_src = FRONTIER.replace("let shelf_near = (flags & 4) == 4;", "let shelf_near = false;");
    assert_eq!(
        check_outcome(&mut w, &no_shelf_src, 1).0,
        3,
        "expected HonestUncertaintyNoExit (3)"
    );

    // --- PART B: Emergent Elder-as-Socratic-Peer (U1d) + Blind Controls on CPU & GPU ---
    // Agent 0: speaker emitting a wrong claim (nonce) at (0, 0, 0) on tick 1.
    // Agent 1: unoccluded Elder at (0, 64, 0) (in range & clear LOS -> hears claim -> contradiction > 0!).
    // Agent 2: Stone-Wall Occluded Elder at (256, 0, 0) behind divider wall at x=128 -> 0 contradiction, 0 leaked bytes!
    // Agent 3: Out-of-Range Elder at (0, 1025, 0) (> 1024 radius) -> 0 contradiction, 0 leaked bytes!
    let socratic_world = |emit0: i32, claim_nonce: i32| -> String {
        FRONTIER
            .replace(
                "dynamics sense",
                r#"dynamics mount_elders @fast (locality: 0, rewind: none) {
                  for a: Agent {
                    let x = match to_i32(a) { 2 => 256; _ => 0; };
                    let y = match to_i32(a) { 1 => 64; 3 => 1025; _ => 0; };
                    store pos[a] = vec3(to_fix16(x), to_fix16(y), 0);
                  }
                }
                dynamics sense"#,
            )
            .replace(
                "dynamics settle",
                &format!(
                    r#"field tick_c[Agent] : i32 = 0 @world;
                    dynamics drive_socratic @fast (locality: 0, rewind: none) {{
                      for a: Agent {{
                        let speak = to_i32(a) == 0 && {emit0} == 1 && tick_c[a] == 0;
                        store Mind__command[a] = if speak {{ 20 }} else {{ 0 }};
                        store Mind__voice[a] = if speak {{ {claim_nonce} }} else {{ 0 }};
                        store Mind__distance[a] = 0;
                        shear tick_c[a] += 1;
                      }}
                    }}
                    dynamics settle"#
                ),
            )
    };

    let run_socratic = |w: &mut OracleWorker,
                        programs: &mut WatchPrograms,
                        gpu: &mut Option<GpuContext>,
                        src: &str|
     -> Vec<([Row; 4], [i32; 4], [i32; 4])> {
        let linked = link_frontier(w, src);
        let mut hist = Vec::new();
        let rep = programs
            .compare(w, &linked, 4, gpu, |_tick, world| {
                assert_zero_mj_drift(world, 4)?;
                let rows = std::array::from_fn(|a| owner_row(world, a).unwrap());
                let contras = std::array::from_fn(|a| world.read_field("Mind__contradiction", a).unwrap());
                let bindings = std::array::from_fn(|a| world.read_field("Mind__vocab_binding", a).unwrap());
                hist.push((rows, contras, bindings));
                Ok(())
            })
            .unwrap();
        assert_all_six_paths(&rep, 4);
        hist
    };

    // Two distinct false peer claims (both contradicting witnessed depth=96) + Empty-Room control.
    let claim_a = run_socratic(&mut w, &mut programs, &mut gpu, &socratic_world(1, 0x13572415));
    let claim_b = run_socratic(&mut w, &mut programs, &mut gpu, &socratic_world(1, 0x76543235));
    let empty_a = run_socratic(&mut w, &mut programs, &mut gpu, &socratic_world(0, 0x13572415));
    let empty_b = run_socratic(&mut w, &mut programs, &mut gpu, &socratic_world(0, 0x76543235));

    // Positive control: Unoccluded Elder (agent 1) hears the peer at tick 2 ->
    // contradiction > 0, acquires ostensive binding != 0, and distinguishes claim_a vs claim_b!
    assert!(
        claim_a[2].1[1] >= 16 && claim_b[2].1[1] >= 16,
        "unoccluded Elder failed to register Socratic contradiction: a={} b={}",
        claim_a[2].1[1],
        claim_b[2].1[1]
    );
    assert_ne!(claim_a[2].2[1], 0, "unoccluded Elder failed ostensive binding");
    assert_ne!(claim_a[2].0[1], claim_b[2].0[1], "unoccluded Elder failed to distinguish claims");

    // Blind control 1: Stone-Wall Occluded Elder (agent 2) -> 0 contradiction, 0 binding, 0 leaked bytes!
    // Blind control 2: Out-of-Range Elder (agent 3) -> 0 contradiction, 0 binding, 0 leaked bytes!
    // Blind control 3: Empty-Room (all listeners 1..3) -> 0 contradiction, 0 binding, 0 leaked bytes!
    for t in 0..=4 {
        assert_eq!(claim_a[t].1[2], 0, "Stone-Wall Occluded Elder had non-zero contradiction at tick {t}");
        assert_eq!(claim_a[t].2[2], 0, "Stone-Wall Occluded Elder leaked vocab binding at tick {t}");
        assert_eq!(claim_a[t].0[2], claim_b[t].0[2], "Stone-Wall Occluded Elder leaked bytes at tick {t}");

        assert_eq!(claim_a[t].1[3], 0, "Out-of-Range Elder had non-zero contradiction at tick {t}");
        assert_eq!(claim_a[t].2[3], 0, "Out-of-Range Elder leaked vocab binding at tick {t}");
        assert_eq!(claim_a[t].0[3], claim_b[t].0[3], "Out-of-Range Elder leaked bytes at tick {t}");

        for a in 1..4 {
            assert_eq!(empty_a[t].1[a], 0, "Empty-Room contradiction leak owner {a} tick {t}");
            assert_eq!(empty_a[t].2[a], 0, "Empty-Room vocab leak owner {a} tick {t}");
            assert_eq!(empty_a[t].0[a], empty_b[t].0[a], "Empty-Room byte leak owner {a} tick {t}");
        }
    }
}

#[test]
fn phase41_ssm_jepa_prior_ab_certification_and_blind_controls_cpu_gpu() {
    use wrela_tune::ssm_jepa_miner::{
        distill_stage0_prior, verify_prior_cert, Stage0Dataset, Stage0Step, MAX_A_Q15,
    };

    const JEPA_AB: &str = include_str!("../../../cartridges/bench_v2/phase41_ssm_jepa_ab.Wrela");

    let mut w = worker();
    let mut programs = WatchPrograms::default();
    let mut gpu: Option<GpuContext> = None;

    let link_jepa = |w: &mut OracleWorker, src: &str| -> Vec<u8> {
        let path = root().join("cartridges/bench_v2/phase41_ssm_jepa_ab.Wrela");
        let linked = w.link_file(&path, src.as_bytes()).unwrap();
        assert!(linked.accepted, "{}", linked.metadata);
        linked.artifact
    };

    // 1. BlanketScope isolation + proved FloorSchedule/FloorPayment on Phase41SsmJepaAB.
    let live = link_jepa(&mut w, JEPA_AB);
    let iso = w.request(Operation::Inspect, &live, "isolation").unwrap();
    assert!(iso.accepted, "{}", iso.metadata);
    assert_eq!(iso.metadata["privateHistory"], true);
    assert_eq!(iso.metadata["physicalDependencies"], false);
    assert_eq!(iso.metadata["settlement"]["proved"], true);
    assert_eq!(iso.metadata["settlement"]["paid"], true);

    // 2. Paired A/B run on all 6 execution paths (CPU + GPU):
    //    Agent 1 = arm_ssm_jepa (A_q15 = 16384, unit-DC B = 16384),
    //    Agent 2 = arm_tabula_rasa (same online SSM + EMA + residual adapter + predictor,
    //              uncalibrated neutral init without Stage-0 prior).
    //    Both share identical Body__schema == 0, initial pose (0,0,0), and world laws;
    //    assert their 24D Sense__sensorium packets are BIT-IDENTICAL at every tick, AND
    //    assert arm_tabula_rasa actively adapts online (non-zero SSM, residual, EMA, pred)!
    let mut huber_jepa = 0i32;
    let mut huber_tabula = 0i32;
    let mut cert1 = 0i32;
    let mut spread1 = 0i32;
    let mut p1_1 = 0i32;
    let mut p16_1 = 0i32;
    let mut tabula_h = 0i32;
    let mut tabula_res = 0i32;
    let mut tabula_p1 = 0i32;
    let mut tabula_xi = 0i32;
    let rep = programs
        .compare(&mut w, &live, 8, &mut gpu, |tick, world| {
            assert_zero_mj_drift(world, 4)?;
            let pkt1 = world.manifest.field_row(world.state(), "Sense__sensorium", 1)?;
            let pkt2 = world.manifest.field_row(world.state(), "Sense__sensorium", 2)?;
            if pkt1 != pkt2 {
                return Err(format!("A/B sensorium mismatch at tick {tick}: arm1 != arm2"));
            }
            if tick == 8 {
                huber_jepa = world.read_field("cum_huber", 1)?;
                huber_tabula = world.read_field("cum_huber", 2)?;
                cert1 = world.read_field("cert_valid", 1)?;
                spread1 = world.read_field("spread_witness", 1)?;
                p1_1 = world.read_field("pred_z1", 1)?;
                p16_1 = world.read_field("pred_z16", 1)?;
                tabula_h = world.read_field("Mind__ssm_h", 2)?;
                tabula_res = world.read_field("res_w_q12", 2)?;
                tabula_p1 = world.read_field("pred_z1", 2)?;
                tabula_xi = world.read_field("ema_xi", 2)?;
            }
            Ok(())
        })
        .unwrap();
    assert_all_six_paths(&rep, 8);
    assert_eq!(cert1, 1, "certified zero-text prior must validate");
    assert!(spread1 > 0, "encoder must not collapse to constant latent");
    assert_ne!(p1_1, p16_1, "multi-horizon latent predictions (k=1 vs k=16) must diverge");
    assert_ne!(tabula_h, 0, "arm_tabula_rasa must actively update SSM state online");
    assert_ne!(tabula_res, 0, "arm_tabula_rasa must actively adapt residual weight online");
    assert_ne!(tabula_p1, 0, "arm_tabula_rasa must actively produce online latent predictions");
    assert_ne!(tabula_xi, 0, "arm_tabula_rasa must actively update EMA target encoder");
    assert!(
        huber_jepa < huber_tabula,
        "arm_ssm_jepa ({huber_jepa}) must beat live online arm_tabula_rasa ({huber_tabula}) on identical sensorium stream"
    );

    // 3. Runtime negative controls inside BlanketScope:
    //    (a) out-of-range A_q15 = 32701 rejected (cert_valid == 0 -> exact fallback to tabula rasa),
    //    (b) text-contaminated prior (prior_text_tokens = 1) rejected (cert_valid == 0 -> fallback).
    for (label, needle, repl) in [
        (
            "out_of_range_a_q15",
            "field prior_a_q15[Agent] : i32 = at(1, 16384) @mind;",
            "field prior_a_q15[Agent] : i32 = at(1, 32701) @mind;",
        ),
        (
            "text_contaminated_prior",
            "field prior_text_tokens[Agent] : i32 = 0 @mind;",
            "field prior_text_tokens[Agent] : i32 = 1 @mind;",
        ),
    ] {
        let mut_src = JEPA_AB.replace(needle, repl);
        assert_ne!(mut_src, JEPA_AB);
        let linked = link_jepa(&mut w, &mut_src);
        let mut world = World::load(&mut w, &linked).unwrap();
        world.cross_check(4).unwrap();
        assert_eq!(
            world.read_field::<i32>("cert_valid", 1).unwrap(),
            0,
            "{label}: invalid prior was not rejected"
        );
        assert_eq!(
            world.read_field::<i32>("Mind__ssm_h", 1).unwrap(),
            world.read_field::<i32>("Mind__ssm_h", 2).unwrap(),
            "{label}: rejected prior leaked instead of falling back cleanly to tabula rasa"
        );
        assert_eq!(
            world.read_field::<i32>("cum_huber", 1).unwrap(),
            world.read_field::<i32>("cum_huber", 2).unwrap(),
            "{label}: rejected prior altered loss vs tabula rasa fallback"
        );
    }

    // 4. Offline Stage-0 `ssm_jepa_miner` distillation + negative rejections.
    let mut stage0_steps = Vec::new();
    let mut z_pos = 16i32;
    let mut vel = 4i32;
    for t in 0..90u32 {
        let act = if z_pos < 80 { 8 } else { 4 };
        vel = if act == 8 { (vel + 2).min(12) } else { (vel - 2).max(-12) };
        z_pos = (z_pos + vel).clamp(0, 128);
        let d = 128 - z_pos;
        let mut s = [0i32; 24];
        s[0] = d * 6;
        s[1] = vel * 24 + d * 2;
        s[2] = (z_pos - 64) * 5;
        s[3] = (d - 48) * 4;
        s[4] = z_pos * 4;
        s[5] = -vel * 18;
        s[6] = (d & 63) * 6;
        s[7] = (z_pos & 31) * 8;
        s[8] = d;
        s[14] = 3;
        stage0_steps.push(Stage0Step {
            tick: t,
            sensorium: s,
            action: act,
            reset_boundary: false,
        });
    }
    let ds = Stage0Dataset {
        seed: 41_445,
        text_tokens: 0,
        teaching_channels: 0,
        steps: stage0_steps,
    };
    let distilled = distill_stage0_prior(&ds).expect("Stage-0 zero-text distillation must certify");
    assert!(distilled.a_q15 >= 0 && distilled.a_q15 <= MAX_A_Q15);
    assert!(distilled.witness.heldout_huber_prior < distilled.witness.heldout_huber_constant);
    let mut bad_prior = distilled.clone();
    bad_prior.a_q15 = MAX_A_Q15 + 1;
    assert!(verify_prior_cert(&bad_prior).is_err());

    // 5. Blind controls across BOTH arms on all 6 execution paths (CPU & GPU):
    //    Agent 0 emits nonce at (0,0,0); Agent 1 unoccluded at (0,64,0);
    //    Agent 2 Stone-Wall Occluded at (256,0,0) with arm_ssm_jepa ON;
    //    Agent 3 Out-of-Range at (0,1025,0) with arm_tabula_rasa ON.
    let jepa_blind = |emit0: i32, nonce: i32| -> String {
        JEPA_AB
            .replace(
                "field arm_mode[Agent] : i32 = at(1, 1) @mind;",
                "field arm_mode[Agent] : i32 = at(2, 1) @mind;",
            )
            .replace(
                "field prior_a_q15[Agent] : i32 = at(1, 16384) @mind;",
                "field prior_a_q15[Agent] : i32 = at(2, 16384) @mind;",
            )
            .replace(
                "dynamics sense",
                r#"dynamics mount_blind @fast (locality: 0, rewind: none) {
                  for a: Agent {
                    let x = match to_i32(a) { 2 => 256; _ => 0; };
                    let y = match to_i32(a) { 1 => 64; 3 => 1025; _ => 0; };
                    store pos[a] = vec3(to_fix16(x), to_fix16(y), 0);
                  }
                }
                dynamics sense"#,
            )
            .replace(
                "dynamics settle",
                &format!(
                    r#"field tick_c[Agent] : i32 = 0 @world;
                    dynamics drive_blind @fast (locality: 0, rewind: none) {{
                      for a: Agent {{
                        let speak = to_i32(a) == 0 && {emit0} == 1 && tick_c[a] == 0;
                        store Mind__command[a] = if speak {{ 20 }} else {{ 0 }};
                        store Mind__voice[a] = if speak {{ {nonce} }} else {{ 0 }};
                        shear tick_c[a] += 1;
                      }}
                    }}
                    dynamics settle"#
                ),
            )
    };

    let run_jepa_blind = |w: &mut OracleWorker,
                          programs: &mut WatchPrograms,
                          gpu: &mut Option<GpuContext>,
                          src: &str|
     -> Vec<[Row; 4]> {
        let linked = link_jepa(w, src);
        let mut hist = Vec::new();
        let rep = programs
            .compare(w, &linked, 4, gpu, |_tick, world| {
                assert_zero_mj_drift(world, 4)?;
                hist.push(std::array::from_fn(|a| owner_row(world, a).unwrap()));
                Ok(())
            })
            .unwrap();
        assert_all_six_paths(&rep, 4);
        hist
    };

    let ba = run_jepa_blind(&mut w, &mut programs, &mut gpu, &jepa_blind(1, 0x13572415));
    let bb = run_jepa_blind(&mut w, &mut programs, &mut gpu, &jepa_blind(1, 0x76543235));
    let ea = run_jepa_blind(&mut w, &mut programs, &mut gpu, &jepa_blind(0, 0x13572415));
    let eb = run_jepa_blind(&mut w, &mut programs, &mut gpu, &jepa_blind(0, 0x76543235));

    // Positive control: unoccluded Agent 1 distinguishes nonces at tick 2.
    assert_ne!(ba[2][1], bb[2][1], "unoccluded listener must distinguish nonces");
    // Blind controls: 0 leaked bytes across Stone-Wall Occluded (arm_ssm_jepa),
    // Out-of-Range (arm_tabula_rasa), and Empty-Room at every tick.
    for t in 0..=4 {
        assert_eq!(ba[t][2], bb[t][2], "arm_ssm_jepa Stone-Wall Occluded leaked at tick {t}");
        assert_eq!(ba[t][3], bb[t][3], "arm_tabula_rasa Out-of-Range leaked at tick {t}");
        for a in 1..4 {
            assert_eq!(ea[t][a], eb[t][a], "Empty-Room leaked owner {a} tick {t}");
        }
    }
}
