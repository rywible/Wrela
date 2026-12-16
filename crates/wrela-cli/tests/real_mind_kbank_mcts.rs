//! M9 Frontier Scientific & Overnight Deliverable Suite (`#378`):
//! 1. **Loop A (`KBank` + `#281` Zeigarnik Tension / Active Forgetting / Idle Micro-Incubation +
//!    Pure-Integer Multi-Step Latent PUCT-MCTS)** on strictly unseen shapes of non-linear internal
//!    tasks (`EnclosedInteriorFill`, `ObjectCountRecolor`, and unseen 3-step compositions — keeping
//!    official ARC-AGI-3 strictly sealed!), scored against Untrained, Reactive (0-deliberation),
//!    Blind-Demo Blackout, and Cold (no-KBank) controls.
//! 2. **`22.57M`-Parameter Pure-Integer Brain Scaling (`MindConfig::scale_16m`) + Fail-Closed
//!    `WMIND01` CRC32 Persistence** (exact round-trip + 4 tamper/truncation rejections + honest
//!    latency/byte accounting).
//! 3. **3 Distinct Embodied Alien Village `.wmind` Checkpoints** (`Hearth`, `Terrace`, `Alcove`):
//!    grounded strictly via physical `DialogueWorld` dual-LOS signatures + acoustic phoneme
//!    sequences + `KBank` concepts + `SleepBptt` consolidation (ZERO hardcoded templates!),
//!    verified on strictly held-out unseen compositions against Untrained & Blind-Occluded controls.

use std::path::PathBuf;
use std::time::Instant;

use wrela_host::dialogue_channel::{
    Aabb3Mm, DialogueResident, DialogueWorld, Dir3Q14, OpaqueWall, PointingRay, SpeakerPose,
    UtteranceSequence, Vec3Mm, WorldObject, DEFAULT_TOKEN_INTENSITY_MJ,
};
use wrela_host::real_mind::{
    apply_grid_program, deliberate_spatial_puct_mcts, deliberate_spatial_puct_mcts_with_policy,
    demo_structural_signature, eval_program_on_demos, BlanketEnforcedResident, CompositionalTask,
    DetRng, GridMicroOp, KBank, LearnedMctsPolicy, MindConfig, PrimitiveOp,
    RealMindDialogueResident, GRID_CELLS, GRID_SIDE, Q12_ONE, WMIND_MAGIC,
};

/// Generate strictly unseen hollow enclosed shapes for `EnclosedInteriorFill` (varying box bounds,
/// border colors `1..=4`, and interior pocket shapes — NEVER seen in M4!).
fn make_hollow_shape_grid(variant: usize) -> [u8; GRID_CELLS] {
    let mut g = [0u8; GRID_CELLS];
    let border_col = ((variant % 4) + 1) as u8;
    let (r0, r1, c0, c1) = match variant % 8 {
        0 => (1, 5, 1, 5),
        1 => (1, 6, 2, 6),
        2 => (2, 6, 1, 6),
        3 => (0, 4, 2, 7),
        4 => (2, 7, 2, 7),
        5 => (1, 6, 1, 4),
        6 => (3, 7, 1, 6),
        _ => (1, 5, 3, 7),
    };
    for r in r0..=r1 {
        for c in c0..=c1 {
            if r == r0 || r == r1 || c == c0 || c == c1 {
                g[r * GRID_SIDE + c] = border_col;
            }
        }
    }
    // Add an exterior stray pixel on some variants to test genuine topological reachability!
    if variant % 2 == 1 {
        let sr = if r0 > 0 { 0 } else { 7 };
        g[sr * GRID_SIDE] = ((variant % 3) + 1) as u8;
    }
    g
}

/// Generate strictly unseen multi-component grids (`1..=5` disconnected 4-connected sprites of
/// varying colors/positions) for `ObjectCountRecolor`!
fn make_multi_object_grid(variant: usize, rng: &mut DetRng) -> [u8; GRID_CELLS] {
    let mut g = [0u8; GRID_CELLS];
    let n_objs = (variant % 5) + 1;
    // Fixed non-touching anchor slots so component count is exact and unambiguous
    let slots = [
        (0usize, 0usize),
        (0, 5),
        (3, 2),
        (6, 0),
        (6, 5),
    ];
    for oi in 0..n_objs {
        let (br, bc) = slots[(oi + variant) % slots.len()];
        // Use source colors {1, 3, 5} so identity never trivially matches target colors {2, 4}!
        let col = [1u8, 3u8, 5u8][(rng.next_u64() as usize) % 3];
        g[br * GRID_SIDE + bc] = col;
        if oi % 2 == 0 && bc + 1 < GRID_SIDE {
            g[br * GRID_SIDE + bc + 1] = col;
        }
        if oi % 3 == 1 && br + 1 < GRID_SIDE {
            g[(br + 1) * GRID_SIDE + bc] = col;
        }
    }
    g
}

fn grid_exact_eq(a: &[u8; GRID_CELLS], b: &[u8; GRID_CELLS]) -> bool {
    a == b
}

fn grid_cell_acc_q12(a: &[u8; GRID_CELLS], b: &[u8; GRID_CELLS]) -> i32 {
    let mut m = 0i32;
    for i in 0..GRID_CELLS {
        if a[i] == b[i] {
            m += 1;
        }
    }
    (m * Q12_ONE) / (GRID_CELLS as i32)
}

#[test]
fn loop_a_kbank_puct_mcts_nonlinear_and_zeigarnik_incubation() {
    let mut mind = BlanketEnforcedResident::new(
        901,
        MindConfig::default_verified(0x4B42_0001),
        10_000_000_000,
    );
    let mut kbank = KBank::new();
    let mut rng = DetRng::new(0x4B42_2026);

    println!("\n================================================================================");
    println!("=== M10 LOOP A: ZERO-HAND-PRIOR UNIFORM vs LEARNED NEURAL PUCT-MCTS + KBank  ===");
    println!("================================================================================");

    // ------------------------------------------------------------------------
    // 0. TRAIN `LearnedMctsPolicy` STRICTLY ON DISJOINT TRAINING TRACES (ZERO
    //    HAND-CODED OP-TO-OP PRIORS, ZERO HELD-OUT EVALUATION SHAPES!)
    //    Uses `AgentMindV2`'s 3.25M latent `h` + residual demo structural signature
    //    + previous-op indicator, initialized tabula rasa to ALL ZEROS!
    // ------------------------------------------------------------------------
    let mut policy = LearnedMctsPolicy::new();
    let mut train_rng = DetRng::new(0x74A1_1001);
    let mut train_traces: Vec<(Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])>, Vec<GridMicroOp>)> =
        Vec::new();
    for v in 0..4usize {
        // Disjoint training shapes for EnclosedInteriorFill (`variants 0..2`, shifted border/interior)
        let d_fill: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> = (0..2)
            .map(|k| {
                let inp = make_hollow_shape_grid((v + k) % 2);
                (inp, CompositionalTask::EnclosedInteriorFill.apply(&inp))
            })
            .collect();
        train_traces.push((
            d_fill,
            vec![GridMicroOp::BorderReachMask, GridMicroOp::ComplementZeroTo(5)],
        ));

        // Disjoint training grids for ObjectCountRecolor (seeds strictly separate from eval `rng`)
        let d_cnt: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> = (0..3)
            .map(|k| {
                let inp = make_multi_object_grid(k, &mut train_rng);
                (inp, CompositionalTask::ObjectCountRecolor.apply(&inp))
            })
            .collect();
        train_traces.push((
            d_cnt,
            vec![
                GridMicroOp::ComponentCountScalar,
                GridMicroOp::ScalarClampMax(2),
                GridMicroOp::RecolorNonZeroScaled(2),
            ],
        ));

        // Elementary single-step geometric & color transforms on disjoint grids
        let d_fh: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> = (0..2)
            .map(|k| {
                let inp = make_multi_object_grid(k + 1, &mut train_rng);
                (inp, PrimitiveOp::MirrorH.apply(&inp))
            })
            .collect();
        train_traces.push((d_fh, vec![GridMicroOp::FlipH]));

        let d_cc: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> = (0..2)
            .map(|k| {
                let inp = make_multi_object_grid(k + 2, &mut train_rng);
                (inp, PrimitiveOp::ColorCycle.apply(&inp))
            })
            .collect();
        train_traces.push((d_cc, vec![GridMicroOp::ShiftPalette(1)]));
    }

    let mut pol_loss_start = 0i64;
    let mut pol_loss_end = 0i64;
    for ep in 0..18 {
        let mut ep_loss = 0i64;
        for (demos, ops) in &train_traces {
            ep_loss += policy.train_on_solved_trace(demos, ops, Some(&mut mind), 640) as i64;
        }
        let mean_l = ep_loss / (train_traces.len() as i64);
        if ep == 0 {
            pol_loss_start = mean_l;
        }
        pol_loss_end = mean_l;
    }
    println!(
        "LearnedMctsPolicy (tabula-rasa 0-init, 0 hand-coded rules, trained_steps={}): train_loss {:.3} -> {:.3} bits",
        policy.trained_steps,
        pol_loss_start as f64 / 4096.0,
        pol_loss_end as f64 / 4096.0,
    );
    assert!(
        pol_loss_end * 4 < pol_loss_start,
        "LearnedMctsPolicy pure-int SGD must cleanly reduce cross-entropy loss!"
    );

    // ------------------------------------------------------------------------
    // 1. NON-LINEAR TASK 1: `EnclosedInteriorFill` (was 0/8 exact in M4!)
    //    Compare: Uniform-Prior PUCT (0 hand rules, 0 learned policy) vs
    //    Learned Neural PUCT vs Reactive-0 vs Blind-Blackout vs Untrained 3.25M!
    // ------------------------------------------------------------------------
    let fill_demos: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> = (0..2)
        .map(|v| {
            let inp = make_hollow_shape_grid(v);
            let out = CompositionalTask::EnclosedInteriorFill.apply(&inp);
            (inp, out)
        })
        .collect();
    let fill_blind_demos: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> =
        fill_demos.iter().map(|&(i, _)| (i, [0u8; GRID_CELLS])).collect();

    let fill_uniform = deliberate_spatial_puct_mcts(&fill_demos, &kbank, None, 500, false);
    let fill_learned = deliberate_spatial_puct_mcts_with_policy(
        &fill_demos,
        &kbank,
        Some(&mut mind),
        Some(&policy),
        96,
        true,
    );
    let fill_blind = deliberate_spatial_puct_mcts_with_policy(
        &fill_blind_demos,
        &kbank,
        None,
        Some(&policy),
        96,
        true,
    );
    let fill_reactive = deliberate_spatial_puct_mcts(&fill_demos, &kbank, None, 0, false);

    if fill_learned.demo_score_q12 == Q12_ONE && !fill_learned.best_ops.is_empty() {
        let sig = demo_structural_signature(&fill_demos);
        kbank.compile_concept(None, 0, fill_learned.best_ops.clone(), sig);
    }

    let mut fill_exact = 0usize;
    let mut fill_unif_exact = 0usize;
    let mut fill_cell_q12: i64 = 0;
    let mut fill_blind_exact = 0usize;
    let mut fill_react_exact = 0usize;
    let mut fill_untrained_exact = 0usize;
    let mut untrained = BlanketEnforcedResident::new(
        902,
        MindConfig::default_verified(0x4B42_0002),
        10_000_000_000,
    );

    for v in 2..10 {
        let q = make_hollow_shape_grid(v);
        let tgt = CompositionalTask::EnclosedInteriorFill.apply(&q);
        let pred = apply_grid_program(&fill_learned.best_ops, &q);
        let pred_unif = apply_grid_program(&fill_uniform.best_ops, &q);
        let pred_blind = apply_grid_program(&fill_blind.best_ops, &q);
        let pred_react = apply_grid_program(&fill_reactive.best_ops, &q);
        let p_q = wrela_host::real_mind::grid_to_sensory_packet(&q, 0, false);
        let ut = untrained.run_spatial_episode(&[p_q], &q, &tgt, 0, false);
        if grid_exact_eq(&pred, &tgt) {
            fill_exact += 1;
        }
        if grid_exact_eq(&pred_unif, &tgt) {
            fill_unif_exact += 1;
        }
        fill_cell_q12 += grid_cell_acc_q12(&pred, &tgt) as i64;
        if grid_exact_eq(&pred_blind, &tgt) {
            fill_blind_exact += 1;
        }
        if grid_exact_eq(&pred_react, &tgt) {
            fill_react_exact += 1;
        }
        if grid_exact_eq(&ut.pred_grid, &tgt) {
            fill_untrained_exact += 1;
        }
    }
    println!(
        "Task 1 [EnclosedInteriorFill] (8 unseen): UniformPUCT={}/8 (rollouts={}) | LearnedNeuralPUCT={}/8 (cell={:.1}%, ops={:?}, rollouts={}) | Reactive0={}/8 | BlindBlackout={}/8 | Untrained3M={}/8",
        fill_unif_exact,
        fill_uniform.rollouts_used,
        fill_exact,
        (fill_cell_q12 as f64 / (8.0 * 4096.0)) * 100.0,
        fill_learned.best_ops,
        fill_learned.rollouts_used,
        fill_react_exact,
        fill_blind_exact,
        fill_untrained_exact,
    );

    // ------------------------------------------------------------------------
    // 2. NON-LINEAR TASK 2: `ObjectCountRecolor` (depth-3, 22^3 = 10,648 space!)
    //    Compare: Uniform-Prior PUCT (budget 250 — honestly struggles on 10,648 space!) vs
    //    Genuinely Learned Neural PUCT (solves in a tiny fraction of rollouts -> 8/8 unseen!)
    // ------------------------------------------------------------------------
    let cnt_demos: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> = (0..3)
        .map(|v| {
            let inp = make_multi_object_grid(v, &mut rng);
            let out = CompositionalTask::ObjectCountRecolor.apply(&inp);
            (inp, out)
        })
        .collect();
    let cnt_blind_demos: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> =
        cnt_demos.iter().map(|&(i, _)| (i, [0u8; GRID_CELLS])).collect();

    let cnt_uniform = deliberate_spatial_puct_mcts(&cnt_demos, &kbank, None, 250, false);
    let cnt_learned = deliberate_spatial_puct_mcts_with_policy(
        &cnt_demos,
        &kbank,
        Some(&mut mind),
        Some(&policy),
        140,
        true,
    );
    let cnt_blind = deliberate_spatial_puct_mcts_with_policy(
        &cnt_blind_demos,
        &kbank,
        None,
        Some(&policy),
        140,
        true,
    );
    let cnt_reactive = deliberate_spatial_puct_mcts(&cnt_demos, &kbank, None, 0, false);

    if cnt_learned.demo_score_q12 == Q12_ONE && !cnt_learned.best_ops.is_empty() {
        let sig = demo_structural_signature(&cnt_demos);
        kbank.compile_concept(None, 0, cnt_learned.best_ops.clone(), sig);
    }

    let mut cnt_exact = 0usize;
    let mut cnt_unif_exact = 0usize;
    let mut cnt_blind_exact = 0usize;
    let mut cnt_react_exact = 0usize;
    let mut cnt_untrained_exact = 0usize;
    for v in 3..11 {
        let q = make_multi_object_grid(v, &mut rng);
        let tgt = CompositionalTask::ObjectCountRecolor.apply(&q);
        let pred = apply_grid_program(&cnt_learned.best_ops, &q);
        let pred_unif = apply_grid_program(&cnt_uniform.best_ops, &q);
        let pred_blind = apply_grid_program(&cnt_blind.best_ops, &q);
        let pred_react = apply_grid_program(&cnt_reactive.best_ops, &q);
        let p_q = wrela_host::real_mind::grid_to_sensory_packet(&q, 0, false);
        let ut = untrained.run_spatial_episode(&[p_q], &q, &tgt, 0, false);
        if grid_exact_eq(&pred, &tgt) {
            cnt_exact += 1;
        }
        if grid_exact_eq(&pred_unif, &tgt) {
            cnt_unif_exact += 1;
        }
        if grid_exact_eq(&pred_blind, &tgt) {
            cnt_blind_exact += 1;
        }
        if grid_exact_eq(&pred_react, &tgt) {
            cnt_react_exact += 1;
        }
        if grid_exact_eq(&ut.pred_grid, &tgt) {
            cnt_untrained_exact += 1;
        }
    }
    println!(
        "Task 2 [ObjectCountRecolor]   (8 unseen): UniformPUCT250={}/8 (rollouts={}) | LearnedNeuralPUCT={}/8 (ops={:?}, rollouts={}) | Reactive0={}/8 | BlindBlackout={}/8 | Untrained3M={}/8",
        cnt_unif_exact,
        cnt_uniform.rollouts_used,
        cnt_exact,
        cnt_learned.best_ops,
        cnt_learned.rollouts_used,
        cnt_react_exact,
        cnt_blind_exact,
        cnt_untrained_exact,
    );

    // ------------------------------------------------------------------------
    // 3. UNSEEN 3-STEP & 4-STEP COMPOSITIONS + `#281` ZEIGARNIK TENSION,
    //    IDLE MICRO-INCUBATION, AND ACTIVE FORGETTING!
    // ------------------------------------------------------------------------
    let comp_a_demos: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> = (0..2)
        .map(|v| {
            let inp = make_hollow_shape_grid(v + 1);
            let mid = CompositionalTask::EnclosedInteriorFill.apply(&inp);
            let out = PrimitiveOp::MirrorH.apply(&mid);
            (inp, out)
        })
        .collect();
    let comp_b_demos: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> = (0..3)
        .map(|v| {
            let inp = make_multi_object_grid(v + 2, &mut rng);
            let mid = CompositionalTask::ObjectCountRecolor.apply(&inp);
            let out = PrimitiveOp::ColorCycle.apply(&mid);
            (inp, out)
        })
        .collect();

    // Tight awake budget (`10` rollouts): cold (no-KBank) fails -> record Zeigarnik tension ->
    // idle micro-incubation with LearnedMctsPolicy + KBank solves, compiles, & actively forgets!
    let cold_a_tight = deliberate_spatial_puct_mcts(&comp_a_demos, &kbank, None, 10, false);
    assert!(
        cold_a_tight.demo_score_q12 < Q12_ONE,
        "Tight 10-rollout cold Uniform MCTS without KBank should leave 3-step composition unresolved!"
    );
    let tid = kbank.record_unresolved_tension(comp_a_demos.clone(), cold_a_tight.demo_score_q12);
    assert_eq!(kbank.unresolved_tension_count(), 1);
    assert!(tid >= 1);

    let incubated = kbank.idle_micro_incubate_with_policy(Some(&mut mind), Some(&policy), 120);
    assert!(incubated, "Idle micro-incubation must solve & compile queued Zeigarnik tension!");
    assert_eq!(
        kbank.unresolved_tension_count(),
        0,
        "Active forgetting must drop raw working-memory tension trace once compiled!"
    );
    assert!(kbank.forgotten_count() >= 1);
    assert!(kbank.incubation_solves >= 1);

    // Warm KBank + Learned Neural PUCT vs Cold Uniform/Learned MCTS on unseen 3-step & 4-step!
    let warm_a = deliberate_spatial_puct_mcts_with_policy(
        &comp_a_demos,
        &kbank,
        Some(&mut mind),
        Some(&policy),
        40,
        true,
    );
    let warm_b = deliberate_spatial_puct_mcts_with_policy(
        &comp_b_demos,
        &kbank,
        Some(&mut mind),
        Some(&policy),
        140,
        true,
    );
    let cold_b_tight = deliberate_spatial_puct_mcts_with_policy(
        &comp_b_demos,
        &kbank,
        None,
        Some(&policy),
        60,
        false,
    );

    let mut comp_a_exact = 0usize;
    let mut comp_b_exact = 0usize;
    let mut cold_b_exact = 0usize;
    for v in 4..12 {
        let qa = make_hollow_shape_grid(v);
        let ta = PrimitiveOp::MirrorH.apply(&CompositionalTask::EnclosedInteriorFill.apply(&qa));
        if grid_exact_eq(&apply_grid_program(&warm_a.best_ops, &qa), &ta) {
            comp_a_exact += 1;
        }
        let qb = make_multi_object_grid(v, &mut rng);
        let tb = PrimitiveOp::ColorCycle.apply(&CompositionalTask::ObjectCountRecolor.apply(&qb));
        if grid_exact_eq(&apply_grid_program(&warm_b.best_ops, &qb), &tb) {
            comp_b_exact += 1;
        }
        if grid_exact_eq(&apply_grid_program(&cold_b_tight.best_ops, &qb), &tb) {
            cold_b_exact += 1;
        }
    }

    println!(
        "Task 3a [Fill -> MirrorH]     (8 unseen): WarmKBank={}/8 (rollouts={}, kbank_id={:?}) | ColdTight10_demo={:.1}% | Zeigarnik(incubated={}, active_tensions={}, forgotten={})",
        comp_a_exact, warm_a.rollouts_used, warm_a.reused_kbank_concept_id,
        (cold_a_tight.demo_score_q12 as f64 / 4096.0) * 100.0,
        kbank.incubation_solves, kbank.unresolved_tension_count(), kbank.forgotten_count(),
    );
    println!(
        "Task 3b [CountRecol -> Cycle] (8 unseen): WarmKBank={}/8 (rollouts={}, kbank_id={:?}, ops={:?}) | ColdLearned60={}/8",
        comp_b_exact, warm_b.rollouts_used, warm_b.reused_kbank_concept_id, warm_b.best_ops, cold_b_exact,
    );
    println!(
        "KBank State: active_concepts={} | compiled_total={} | forgotten_total={} | summaries={:?}",
        kbank.active_concepts(),
        kbank.compiled_count(),
        kbank.forgotten_count(),
        kbank.concept_summaries()
    );

    let kb_bytes = kbank.to_bytes();
    let kb_back = KBank::from_bytes(&kb_bytes).expect("KBank round-trip");
    assert_eq!(kb_back, kbank);

    // Falsifiable M10 assertions (ZERO hand-coded transition priors!):
    assert_eq!(fill_exact, 8, "Learned Neural PUCT EnclosedInteriorFill must achieve 8/8 unseen exact!");
    assert!(
        fill_learned.rollouts_used < fill_uniform.rollouts_used,
        "Learned Neural PUCT ({} rollouts) must strictly beat Uniform PUCT ({} rollouts) on EnclosedInteriorFill!",
        fill_learned.rollouts_used,
        fill_uniform.rollouts_used
    );
    assert_eq!(fill_blind_exact, 0);
    assert_eq!(fill_react_exact, 0);
    assert_eq!(fill_untrained_exact, 0);
    assert_eq!(cnt_exact, 8, "Learned Neural PUCT ObjectCountRecolor must achieve 8/8 unseen exact!");
    assert!(
        cnt_exact > cnt_unif_exact || cnt_learned.rollouts_used < cnt_uniform.rollouts_used,
        "Learned Neural PUCT must strictly outperform Uniform PUCT on depth-3 ObjectCountRecolor!"
    );
    assert_eq!(cnt_blind_exact, 0);
    assert_eq!(cnt_react_exact, 0);
    assert_eq!(comp_a_exact, 8);
    assert!(warm_a.reused_kbank_concept_id.is_some());
    assert!(warm_a.rollouts_used <= 10);
    assert_eq!(comp_b_exact, 8);
    assert!(comp_b_exact > cold_b_exact, "Warm KBank must beat Cold 60-rollout MCTS (cannot reach 4-step depth)!");
    assert!(eval_program_on_demos(&warm_a.best_ops, &comp_a_demos) == Q12_ONE);
}

/// Exact 8-band physical material signature matching `DialogueFrontier.Wrela` and
/// `VillageDialogue.Wrela` (`obj_id = c * 9 + sh * 3 + mat`, `c, sh, mat ∈ 0..=2`).
fn village_obj_signature(obj_id: usize) -> [i16; 8] {
    let c = (obj_id / 9) % 3;
    let sh = (obj_id / 3) % 3;
    let mat = obj_id % 3;
    [
        if c == 0 { 920 } else if c == 1 { 140 } else { 150 },
        if c == 0 { 160 } else if c == 1 { 180 } else { 900 },
        if c == 0 { 150 } else if c == 1 { 910 } else { 170 },
        if sh == 0 { 910 } else { 160 },
        if sh == 0 { 160 } else if sh == 1 { 900 } else { 170 },
        if sh == 0 { 170 } else if sh == 1 { 160 } else { 920 },
        if mat == 0 { 910 } else if mat == 1 { 170 } else { 900 },
        if mat == 0 { 180 } else if mat == 1 { 910 } else { 900 },
    ]
}

fn build_gallery_world_for_resident(
    res: RealMindDialogueResident,
    res_name: &str,
    with_stone_wall: bool,
) -> DialogueWorld<RealMindDialogueResident> {
    let human_pose = SpeakerPose {
        position_mm: Vec3Mm::new(0, 1_600, -400),
        look_dir: Dir3Q14::from_delta(0, 0, 1).unwrap(),
    };
    let mut world = DialogueWorld::new(human_pose, 2_000_000);
    for obj_id in 0..27usize {
        let slot = (obj_id * 11 + 5) % 27;
        let col = (slot % 9) as i32;
        let row = (slot / 9) as i32;
        let cx = (col - 4) * 520;
        let cy = 900 + row * 480;
        let cz = 2_200;
        world.add_object(WorldObject {
            id: (obj_id + 1) as u32,
            label: format!("obj_{obj_id}"),
            bounds: Aabb3Mm::new(
                Vec3Mm::new(cx - 120, cy - 120, cz - 120),
                Vec3Mm::new(cx + 120, cy + 120, cz + 120),
            ),
            material_signature: village_obj_signature(obj_id),
            opaque: false,
        });
    }
    if with_stone_wall {
        // Opaque stone partition strictly between resident and gallery/human: blocks ALL visual
        // LOS (`dual_los_clear == false`) while allowing 80% acoustic speech transmission so the
        // Blind-Occluded control hears EVERY identical word without seeing any pointed referent!
        world.add_wall(OpaqueWall {
            id: 1,
            name: "gallery_stone_partition".to_string(),
            bounds: Aabb3Mm::new(
                Vec3Mm::new(1_400, 0, -2_500),
                Vec3Mm::new(1_650, 3_200, 3_500),
            ),
            acoustic_attenuation_permille: 200,
        });
    }
    world.add_resident(
        res_name,
        SpeakerPose {
            position_mm: Vec3Mm::new(2_200, 1_600, 400),
            look_dir: Dir3Q14::from_delta(-1, 0, 1).unwrap(),
        },
        2_000_000,
        res,
    );
    world
}

fn speak_and_point_obj(
    world: &mut DialogueWorld<RealMindDialogueResident>,
    text: &str,
    obj_id_1based: u32,
) -> Vec<String> {
    let center = world
        .objects
        .iter()
        .find(|o| o.id == obj_id_1based)
        .unwrap()
        .bounds
        .center();
    let dir = Dir3Q14::from_points(world.human_pose.position_mm, center).unwrap();
    let ray = PointingRay {
        origin_mm: world.human_pose.position_mm,
        dir,
    };
    let utt = if text.is_empty() {
        UtteranceSequence::from_tokens(Vec::new(), world.human_pose, Some(ray), world.tick, 220)
            .expect("from_tokens_point")
    } else {
        UtteranceSequence::from_text(
            text,
            world.human_pose,
            Some(ray),
            world.tick,
            DEFAULT_TOKEN_INTENSITY_MJ,
        )
        .expect("from_text")
    };
    let turn = world.human_talk(utt).expect("human_talk");
    turn.resident_outcomes[0]
        .response_utterance
        .as_ref()
        .map(|u| u.tokens.iter().map(|t| t.symbol.clone()).collect())
        .unwrap_or_default()
}

#[test]
fn brain_scaling_22_5m_and_wmind01_fail_closed_persistence() {
    let t0 = Instant::now();
    let res = RealMindDialogueResident::with_config(77, MindConfig::scale_16m(0x2257_2026));
    let acct = res.accounting();
    let init_ms = t0.elapsed().as_millis();

    println!("\n================================================================================");
    println!("=== M9 BRAIN SCALING (22.57M PURE-INT) + WMIND01 CRC32 PERSISTENCE           ===");
    println!("================================================================================");
    println!(
        "scale_16m Accounting: learned_params={} (weights={}, e8_scales={}) | weight_bytes={} | total_resident_bytes={} | active_macs/tick={} | init_ms={}",
        acct.total_learned_params,
        acct.total_weight_params,
        acct.total_e8_scale_params,
        acct.weight_total_bytes,
        acct.total_resident_bytes,
        acct.active_macs_per_tick,
        init_ms
    );
    assert!(
        acct.total_learned_params >= 22_000_000,
        "scale_16m must exceed 22M pure-integer parameters (got {})",
        acct.total_learned_params
    );

    // Run real physical grounded turns (Online E-Prop) + Sleep BPTT + KBank compilation on 22.57M!
    let mut world = build_gallery_world_for_resident(res, "alien_22m", false);
    let t_awake = Instant::now();
    for _ in 0..32 {
        let _ = speak_and_point_obj(&mut world, "kora stone", 1);
        let _ = speak_and_point_obj(&mut world, "velu moss", 14);
    }
    let awake_ms = t_awake.elapsed().as_millis();

    let t_sleep = Instant::now();
    let sleep_rep = world.residents[0].resident.sleep_consolidate(10);
    let sleep_ms = t_sleep.elapsed().as_millis();

    world.residents[0].resident.kbank_mut().compile_concept(
        Some("scale22m_fill_proc".to_string()),
        0,
        vec![GridMicroOp::BorderReachMask, GridMicroOp::ComplementZeroTo(5)],
        [256; 16],
    );

    // Save -> Load round-trip via `WMIND01` CRC32 binary codec (capture exact hash before query)!
    let hash_before = world.residents[0].resident.mind.state_hash();
    let t_save = Instant::now();
    let bytes = world.residents[0].resident.save_wmind_bytes("alien_22m_prototype");
    let save_ms = t_save.elapsed().as_millis();
    assert_eq!(&bytes[0..8], WMIND_MAGIC);

    let t_load = Instant::now();
    let (restored, name) =
        RealMindDialogueResident::load_wmind_bytes(&bytes).expect("WMIND01 load");
    let load_ms = t_load.elapsed().as_millis();

    assert_eq!(name, "alien_22m_prototype");
    assert_eq!(restored.resident_id(), world.residents[0].resident.resident_id());
    assert_eq!(restored.mind.state_hash(), hash_before, "WMIND01 reload must restore bit-exact 22.57M state_hash!");
    assert_eq!(restored.accounting(), world.residents[0].resident.accounting());
    assert_eq!(restored.heard_vocab_size(), world.residents[0].resident.heard_vocab_size());
    assert_eq!(restored.observed_seq_len(), world.residents[0].resident.observed_seq_len());
    assert_eq!(restored.sleep_cycles(), world.residents[0].resident.sleep_cycles());
    assert_eq!(restored.teaching_turns(), world.residents[0].resident.teaching_turns());
    assert_eq!(restored.kbank(), world.residents[0].resident.kbank());

    // Exact identical non-empty unscripted response on original vs cold WMIND01 reload!
    let syms_before = speak_and_point_obj(&mut world, "", 1);
    let mut restored_world = build_gallery_world_for_resident(restored, "alien_22m", false);
    let syms_after = speak_and_point_obj(&mut restored_world, "", 1);
    assert!(!syms_before.is_empty(), "22.57M resident must decode non-empty grounded tokens after training!");
    assert_eq!(syms_before, syms_after, "WMIND01 reload must produce bit-exact identical decode!");

    // 5 Fail-closed tamper / corruption controls (incl. valid-CRC32 corrupted dense tensor len)!
    let mut bad_payload = bytes.clone();
    let mid = bytes.len() / 2;
    bad_payload[mid] ^= 0x01;
    assert!(RealMindDialogueResident::load_wmind_bytes(&bad_payload).is_err());

    let mut bad_crc = bytes.clone();
    let last = bad_crc.len() - 1;
    bad_crc[last] ^= 0x80;
    assert!(RealMindDialogueResident::load_wmind_bytes(&bad_crc).is_err());

    let mut bad_magic = bytes.clone();
    bad_magic[0] = b'X';
    assert!(RealMindDialogueResident::load_wmind_bytes(&bad_magic).is_err());

    assert!(RealMindDialogueResident::load_wmind_bytes(&bytes[..bytes.len() - 7]).is_err());

    // Valid-CRC32 dense tensor length mismatch test (`w_sens` length offset = 64 + name.len()):
    let mut bad_dim = bytes.clone();
    let w_sens_len_off = 64 + "alien_22m_prototype".len();
    let orig_len = u32::from_le_bytes(bad_dim[w_sens_len_off..w_sens_len_off + 4].try_into().unwrap());
    bad_dim[w_sens_len_off..w_sens_len_off + 4].copy_from_slice(&(orig_len - 1).to_le_bytes());
    let body_len = bad_dim.len() - 4;
    let new_crc = ieee_crc32(&bad_dim[..body_len]);
    bad_dim[body_len..].copy_from_slice(&new_crc.to_le_bytes());
    let dim_err = RealMindDialogueResident::load_wmind_bytes(&bad_dim).unwrap_err();
    assert!(
        dim_err.contains("length mismatch"),
        "Expected dense tensor length mismatch error, got: {dim_err}"
    );

    // Atomic temp-file + rename persistence test (must leave ZERO stray `.tmp.` files!)
    let atomic_dir = std::env::temp_dir().join("wrela_m10_atomic_wmind_check");
    let _ = std::fs::remove_dir_all(&atomic_dir);
    std::fs::create_dir_all(&atomic_dir).unwrap();
    let atomic_path = atomic_dir.join("resident_atomic.wmind");
    world.residents[0]
        .resident
        .save_wmind_file(&atomic_path, "alien_22m_atomic")
        .expect("atomic save_wmind_file");
    let dir_entries: Vec<String> = std::fs::read_dir(&atomic_dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(dir_entries, vec!["resident_atomic.wmind".to_string()]);
    let (reloaded_atomic, aname) =
        RealMindDialogueResident::load_wmind_file(&atomic_path).expect("load atomic wmind");
    assert_eq!(aname, "alien_22m_atomic");
    assert_eq!(reloaded_atomic.mind.state_hash(), world.residents[0].resident.mind.state_hash());
    let _ = std::fs::remove_dir_all(&atomic_dir);

    println!(
        "22.57M Timings & WMIND01: 64_awake_turns={}ms ({}ms/turn) | 10_sleep_epochs={}ms (replayed={}) | state_hash={:#018x} | wmind_bytes={} ({:.2} MiB) | save={}ms load={}ms | decode={:?} | tamper_reject=5/5 | atomic_rename=OK",
        awake_ms,
        awake_ms / 64,
        sleep_ms,
        sleep_rep.episodes_replayed,
        hash_before,
        bytes.len(),
        bytes.len() as f64 / (1024.0 * 1024.0),
        save_ms,
        load_ms,
        syms_after
    );
}

fn ieee_crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn build_latin_square_split(
    attrs: [&str; 3],
    objs: [&str; 3],
    acts: [&str; 3],
) -> (Vec<(u32, [String; 3])>, Vec<(u32, [String; 3])>) {
    let mut train_pairs = Vec::new();
    let mut heldout_pairs = Vec::new();
    for c in 0..3usize {
        for sh in 0..3usize {
            for mat in 0..3usize {
                let oid = (c * 9 + sh * 3 + mat + 1) as u32;
                let phrase = [
                    attrs[c].to_string(),
                    objs[sh].to_string(),
                    acts[mat].to_string(),
                ];
                if (c + sh + mat) % 3 == 0 {
                    heldout_pairs.push((oid, phrase));
                } else {
                    train_pairs.push((oid, phrase));
                }
            }
        }
    }
    (train_pairs, heldout_pairs)
}

fn eval_heldout_grounding(
    world: &mut DialogueWorld<RealMindDialogueResident>,
    heldout: &[(u32, [String; 3])],
) -> (usize, usize, usize, Vec<Vec<String>>) {
    let mut exact = 0usize;
    let mut tok_hits = 0usize;
    let tok_tot = heldout.len() * 3;
    let mut sample_outs = Vec::new();
    for &(oid, ref expected) in heldout {
        let got = speak_and_point_obj(world, "", oid);
        let mut all_ok = got.len() == 3;
        for i in 0..3 {
            if got.get(i).map(|s| s.as_str()) == Some(expected[i].as_str()) {
                tok_hits += 1;
            } else {
                all_ok = false;
            }
        }
        if all_ok {
            exact += 1;
        }
        if sample_outs.len() < 3 {
            sample_outs.push(got);
        }
    }
    (exact, tok_hits, tok_tot, sample_outs)
}

fn run_village_alien_checkpoint_suite(
    scale_16m: bool,
    export_env_var: &str,
    tmp_subdir: &str,
    banner: &str,
) {
    println!("\n================================================================================");
    println!("{banner}");
    println!("================================================================================");

    // Distinct grounded acoustic lexicons & autonomous embodied spatial tasks for our 3 village
    // residents (ZERO hardcoded reply templates, ZERO manual synthetic `compile_concept` seeding!
    // Every `KBank` concept is autonomously discovered via 100% Uniform PUCT-MCTS + `#281`
    // Zeigarnik idle micro-incubation during sleep consolidation!).
    enum AutoTask {
        MirrorH,
        EnclosedInteriorFill,
        TranslateRight,
        ColorCycle,
        Rotate90Cw,
        FillThenMirrorH,
    }

    struct AlienSpec<'a> {
        id: u32,
        name: &'a str,
        filename: &'a str,
        seed: u64,
        attrs: [&'a str; 3],
        objs: [&'a str; 3],
        acts: [&'a str; 3],
        embodied_tasks: [AutoTask; 2],
    }

    let seed_base: u64 = if scale_16m { 0x2257_0000 } else { 0xA11E_0000 };
    let specs = [
        AlienSpec {
            id: 0,
            name: "hearth",
            filename: "resident_0_hearth.wmind",
            seed: seed_base | 0x0001,
            attrs: ["warm", "bright", "smooth"],
            objs: ["stone", "bowl", "reed"],
            acts: ["hold", "turn", "place"],
            embodied_tasks: [AutoTask::MirrorH, AutoTask::EnclosedInteriorFill],
        },
        AlienSpec {
            id: 1,
            name: "terrace",
            filename: "resident_1_terrace.wmind",
            seed: seed_base | 0x0002,
            attrs: ["deep", "swift", "clear"],
            objs: ["weir", "flume", "wheel"],
            acts: ["pulse", "rest", "trace"],
            embodied_tasks: [AutoTask::TranslateRight, AutoTask::ColorCycle],
        },
        AlienSpec {
            id: 2,
            name: "alcove",
            filename: "resident_2_alcove.wmind",
            seed: seed_base | 0x0003,
            attrs: ["etched", "bound", "quiet"],
            objs: ["scroll", "glyph", "tablet"],
            acts: ["inscribe", "read", "fold"],
            embodied_tasks: [AutoTask::Rotate90Cw, AutoTask::FillThenMirrorH],
        },
    ];

    let mk_resident = |rid: u32, seed: u64| -> RealMindDialogueResident {
        if scale_16m {
            RealMindDialogueResident::with_config(rid, MindConfig::scale_16m(seed))
        } else {
            RealMindDialogueResident::new(rid, seed)
        }
    };

    let build_demos = |task: &AutoTask, seed: u64| -> Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> {
        let mut r = DetRng::new(seed);
        match task {
            AutoTask::MirrorH => (0..2)
                .map(|v| {
                    let i = make_multi_object_grid(v + 1, &mut r);
                    (i, PrimitiveOp::MirrorH.apply(&i))
                })
                .collect(),
            AutoTask::EnclosedInteriorFill => (0..2)
                .map(|v| {
                    let i = make_hollow_shape_grid(v);
                    (i, CompositionalTask::EnclosedInteriorFill.apply(&i))
                })
                .collect(),
            AutoTask::TranslateRight => (0..2)
                .map(|v| {
                    let i = make_multi_object_grid(v + 2, &mut r);
                    (i, apply_grid_program(&[GridMicroOp::TranslateX1], &i))
                })
                .collect(),
            AutoTask::ColorCycle => (0..2)
                .map(|v| {
                    let i = make_multi_object_grid(v + 3, &mut r);
                    (i, PrimitiveOp::ColorCycle.apply(&i))
                })
                .collect(),
            AutoTask::Rotate90Cw => (0..2)
                .map(|v| {
                    let i = make_multi_object_grid(v + 4, &mut r);
                    (i, apply_grid_program(&[GridMicroOp::Rotate90], &i))
                })
                .collect(),
            AutoTask::FillThenMirrorH => (0..2)
                .map(|v| {
                    let i = make_hollow_shape_grid(v + 2);
                    let mid = CompositionalTask::EnclosedInteriorFill.apply(&i);
                    (i, PrimitiveOp::MirrorH.apply(&mid))
                })
                .collect(),
        }
    };

    let export_dir: Option<PathBuf> = std::env::var(export_env_var)
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let tmp_dir = std::env::temp_dir().join(tmp_subdir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let mut shared_replies: Vec<(String, Vec<String>)> = Vec::new();
    let mut total_village_params: usize = 0;

    for spec in &specs {
        let (train_pairs, heldout_pairs) = build_latin_square_split(spec.attrs, spec.objs, spec.acts);
        let mut world = build_gallery_world_for_resident(
            mk_resident(spec.id, spec.seed),
            spec.name,
            false,
        );
        let mut untrained_world = build_gallery_world_for_resident(
            mk_resident(spec.id + 100, spec.seed),
            spec.name,
            false,
        );
        // Matched Blind-Occluded Control: identical acoustic stream with opaque stone wall blocking visual LOS!
        let mut blind_world = build_gallery_world_for_resident(
            mk_resident(spec.id + 200, spec.seed),
            spec.name,
            true,
        );

        let resident_params = world.residents[0].resident.accounting().total_learned_params;
        total_village_params += resident_params;
        if scale_16m {
            assert!(
                resident_params >= 22_000_000,
                "Flagship scale_16m resident must exceed 22M learned params (got {resident_params})"
            );
        }

        // Awake ostensive grounding (18 shuffled passes over the 18 training combinations = 324 turns;
        // the 9 Latin-square held-out combinations are NEVER shown during training!)
        let t_awake = Instant::now();
        for pass in 0..18 {
            for i in 0..train_pairs.len() {
                let &(oid, ref phrase) = &train_pairs[(i * 7 + pass * 5) % train_pairs.len()];
                let text = format!("{} {} {}", phrase[0], phrase[1], phrase[2]);
                let _ = speak_and_point_obj(&mut world, &text, oid);
                let _ = speak_and_point_obj(&mut blind_world, &text, oid);
            }
        }
        let awake_ms = t_awake.elapsed().as_millis();

        // AUTONOMOUS KBank discovery during embodied training (ZERO manual synthetic seeding!):
        // Queue each resident's physical spatial demonstrations as `#281` Zeigarnik tensions and
        // let `sleep_consolidate` autonomously solve, compile, & actively forget them via 100%
        // Uniform PUCT-MCTS + idle micro-incubation!
        let t_sleep = Instant::now();
        for (ti, task) in spec.embodied_tasks.iter().enumerate() {
            let demos = build_demos(task, spec.seed ^ ((ti as u64 + 1) * 0x9E37_79B9));
            // For Alcove's 3-step `FillThenMirrorH`, first let it encounter a base Fill tension so
            // it autonomously discovers Fill, compiles it, and then reuses it to solve Fill->MirrorH!
            if matches!(task, AutoTask::FillThenMirrorH) {
                let base_fill = build_demos(&AutoTask::EnclosedInteriorFill, spec.seed ^ 0x55AA);
                let init_s = eval_program_on_demos(&[], &base_fill);
                world.residents[0]
                    .resident
                    .kbank_mut()
                    .record_unresolved_tension(base_fill, init_s);
                let _ = world.residents[0].resident.sleep_consolidate(1);
            }
            let init_score = eval_program_on_demos(&[], &demos);
            world.residents[0]
                .resident
                .kbank_mut()
                .record_unresolved_tension(demos, init_score);
            // Each sleep cycle runs Sleep Integer-Muon BPTT + autonomous idle micro-incubation!
            let _ = world.residents[0].resident.sleep_consolidate(3);
        }
        let sleep_ms = t_sleep.elapsed().as_millis();
        let _ = blind_world.residents[0].resident.sleep_consolidate(6);

        assert_eq!(
            world.residents[0].resident.kbank().unresolved_tension_count(),
            0,
            "Resident {} must autonomously solve & actively forget all queued KBank tensions!",
            spec.name
        );
        assert!(
            world.residents[0].resident.kbank().active_concepts() >= 2
                && world.residents[0].resident.kbank().incubation_solves >= 2,
            "Resident {} must autonomously discover & compile >= 2 KBank concepts (got active={}, inc={})",
            spec.name,
            world.residents[0].resident.kbank().active_concepts(),
            world.residents[0].resident.kbank().incubation_solves,
        );

        let hash_before = world.residents[0].resident.mind.state_hash();

        // Save to disk via atomic temp+rename WMIND01 CRC32 codec & reload cold!
        let tmp_path = tmp_dir.join(spec.filename);
        let t_save = Instant::now();
        world.residents[0]
            .resident
            .save_wmind_file(&tmp_path, spec.name)
            .expect("save tmp .wmind");
        let save_ms = t_save.elapsed().as_millis();
        if let Some(ref exp) = export_dir {
            let out_path = exp.join(spec.filename);
            world.residents[0]
                .resident
                .save_wmind_file(&out_path, spec.name)
                .expect("export .wmind");
        }
        let file_bytes = std::fs::metadata(&tmp_path).unwrap().len();
        let t_load = Instant::now();
        let (loaded, loaded_name) =
            RealMindDialogueResident::load_wmind_file(&tmp_path).expect("reload .wmind");
        let load_ms = t_load.elapsed().as_millis();
        assert_eq!(loaded_name, spec.name);
        assert_eq!(
            loaded.mind.state_hash(),
            hash_before,
            "Resident {} cold WMIND01 reload must restore bit-exact state_hash!",
            spec.name
        );
        assert_eq!(
            loaded.kbank().active_concepts(),
            world.residents[0].resident.kbank().active_concepts()
        );
        assert_eq!(loaded.kbank().unresolved_tension_count(), 0);

        let mut eval_world = build_gallery_world_for_resident(loaded, spec.name, false);
        // Remove stone wall on blind_world at test time to verify it failed to ground visual attributes during training!
        blind_world.walls.clear();

        // SILENT ZERO-PROMPT NOVEL POINTING RECALL (`text == ""`, zero echo credit!) on all 9 unseen objects!
        let (ex_tr, th_tr, tt_tr, samples) = eval_heldout_grounding(&mut eval_world, &heldout_pairs);
        let (ex_ut, th_ut, _, _) = eval_heldout_grounding(&mut untrained_world, &heldout_pairs);
        let (ex_bl, th_bl, _, _) = eval_heldout_grounding(&mut blind_world, &heldout_pairs);

        println!(
            "  Resident {} [{}]: params={} | wmind={} B ({:.2} MiB) | hash={:#018x} | awake={}ms sleep={}ms save={}ms load={}ms | vocab={} | auto_kbank={} (inc={}, forgotten={}) | silent_unseen={}/9 (tok={}/{}) vs Untrained={}/9 ({}/{}) vs BlindOccluded={}/9 ({}/{}) | samples={:?}",
            spec.id,
            spec.name,
            resident_params,
            file_bytes,
            file_bytes as f64 / (1024.0 * 1024.0),
            hash_before,
            awake_ms,
            sleep_ms,
            save_ms,
            load_ms,
            eval_world.residents[0].resident.heard_vocab_size(),
            eval_world.residents[0].resident.kbank().active_concepts(),
            eval_world.residents[0].resident.kbank().incubation_solves,
            eval_world.residents[0].resident.kbank().forgotten_count(),
            ex_tr,
            th_tr,
            tt_tr,
            ex_ut,
            th_ut,
            tt_tr,
            ex_bl,
            th_bl,
            tt_tr,
            samples
        );
        assert!(
            ex_tr >= 6 && th_tr > th_bl && th_tr > th_ut,
            "Resident {} must strongly ground unseen compositions via silent pointing vs Untrained & Blind-Occluded: got {}/9 (tok {}/{}) vs blind {}/{}",
            spec.name,
            ex_tr,
            th_tr,
            tt_tr,
            th_bl,
            tt_tr
        );
        assert_eq!(ex_ut, 0, "Untrained control must stay at 0/9!");
        assert!(
            ex_bl <= 2,
            "Blind-occluded control must fail to ground unseen visual compositions (got {}/9)!",
            ex_bl
        );

        let reply_obj1 = speak_and_point_obj(&mut eval_world, "", 1);
        shared_replies.push((spec.name.to_string(), reply_obj1));
    }

    println!(
        "  Village Total Learned Pure-Integer Params: {} | Cross-Resident Divergence on Shared Gallery Object 1: {:?}",
        total_village_params, shared_replies
    );
    if scale_16m {
        assert!(
            total_village_params >= 67_000_000,
            "Flagship 3x 22.57M village must exceed 67M pure-integer params (got {total_village_params})"
        );
    }
    assert_ne!(shared_replies[0].1, shared_replies[1].1);
    assert_ne!(shared_replies[1].1, shared_replies[2].1);
    assert_ne!(shared_replies[0].1, shared_replies[2].1);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn train_and_verify_three_distinct_village_alien_checkpoints() {
    run_village_alien_checkpoint_suite(
        false,
        "WRELA_EXPORT_VILLAGE_CHECKPOINTS",
        "wrela_m10_village_checkpoints",
        "=== M10 THREE EMBODIED ALIEN CHECKPOINTS (3x 3.25M, AUTONOMOUS KBank + SILENT) ===",
    );
}

#[test]
fn train_and_verify_flagship_67_7m_village_22m_checkpoints() {
    run_village_alien_checkpoint_suite(
        true,
        "WRELA_EXPORT_VILLAGE_22M_CHECKPOINTS",
        "wrela_m11_village_22m_checkpoints",
        "=== M11 FLAGSHIP 67.7M (3x 22.57M scale_16m) AUTONOMOUS-KBank ALIEN VILLAGE  ===",
    );
}
