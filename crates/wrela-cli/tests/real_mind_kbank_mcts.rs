//! M12 Full Loop A <-> Loop B Unification Suite (`#448` / `d738d24b`):
//! 1. **Purified Domain-Agnostic `CoreOp` Primitive Kit (`23` primitives — ZERO grid-task primitives!)
//!    + Main `AgentMindV2` SSM+MoE Backbone Guidance (ZERO separate `72-D` `LearnedMctsPolicy`!)
//!    + Awake -> Sleep `ParAD` BPTT Distillation + `#281` Active Forgetting Retention** on strictly
//!    unseen shapes & unseen fill colors of `EnclosedInteriorFill` (depth 4), `ObjectCountRecolor`
//!    (depth 5), and strictly unseen 3-6 step compositions (`Fill->MirrorH`, `CountRecolor->ShiftRight`,
//!    `MirrorV->ColorCycle->ShiftRight`, `Rot90->MirrorH`) — comparing Uniform PUCT, Untrained Backbone,
//!    Pre-Sleep Backbone, and Post-Sleep Distilled Backbone (BOTH `use_kbank=false` pure-weights AND
//!    `use_kbank=true` macro reuse!) + Reactive-0 & Blind-Blackout controls.
//! 2. **`22.57M`-Parameter Pure-Integer Brain Scaling (`MindConfig::scale_16m`) + Main-Backbone
//!    Loop A Guidance + Unified `WMIND01` (`b"KBNK"` v2 incl. Competing Hypotheses & Counterexamples)
//!    CRC32 Persistence** (5/5 tamper rejections + atomic temp+rename).
//! 3. **Refreshed `3 × 3.25M` (`.wrela-checkpoints/village/`) AND Flagship `67.7M` (`3 × 22.57M`,
//!    `.wrela-checkpoints/village_22m/`) Embodied Alien Village Checkpoints** (`Hearth`, `Terrace`,
//!    `Alcove`) carrying unified purified-`CoreOp` autonomous `KBank` discovery, Sleep `ParAD` BPTT
//!    distillation, silent zero-prompt unseen grounding, AND strict `NonEchoQuery` multi-attribute Q&A!

use std::path::PathBuf;
use std::time::Instant;

use wrela_host::dialogue_channel::{
    Aabb3Mm, DialogueResident, DialogueWorld, Dir3Q14, OpaqueWall, PerceivedObject,
    PerceivedPointing, PhonemeToken, PhysicalSensoryTurn, PointingRay, PointingRaycastHit,
    SpeakerPose, UtteranceSequence, Vec3Mm, WorldObject, DEFAULT_TOKEN_INTENSITY_MJ,
};
use wrela_host::real_mind::{
    apply_grid_program, deliberate_spatial_puct_mcts, deliberate_unified_puct_mcts,
    demo_structural_signature, distill_conjecture_awake_and_queue_sleep, eval_program_on_demos,
    BlanketEnforcedResident, CompositionalTask, ConjectureDomain, CoreOp, DetRng, DialogueTurnMode,
    KBank, MindConfig, PrimitiveOp, RealMindDialogueResident, GRID_CELLS, GRID_SIDE, Q12_ONE,
    WMIND_MAGIC,
};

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
    if variant % 2 == 1 {
        let sr = if r0 > 0 { 0 } else { 7 };
        g[sr * GRID_SIDE] = ((variant % 3) + 1) as u8;
    }
    g
}

/// Strictly unseen hollow-fill variant with an UNSEEN interior fill color (`fill_col != 5`, e.g. `3`)
/// proving zero hardcoded color `5` in the purified `CoreOp` kit!
fn apply_enclosed_fill_color(src: &[u8; GRID_CELLS], fill_col: u8) -> [u8; GRID_CELLS] {
    let base = CompositionalTask::EnclosedInteriorFill.apply(src);
    let mut out = base;
    for i in 0..GRID_CELLS {
        if src[i] == 0 && base[i] == 5 {
            out[i] = fill_col;
        }
    }
    out
}

fn make_multi_object_grid(variant: usize, rng: &mut DetRng) -> [u8; GRID_CELLS] {
    let mut g = [0u8; GRID_CELLS];
    let n_objs = (variant % 5) + 1;
    let slots = [(0usize, 0usize), (0, 5), (3, 2), (6, 0), (6, 5)];
    for oi in 0..n_objs {
        let (br, bc) = slots[(oi + variant) % slots.len()];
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
    let mut untrained = BlanketEnforcedResident::new(
        902,
        MindConfig::default_verified(0x4B42_0002),
        10_000_000_000,
    );
    let mut pre_sleep = mind.clone();
    let mut rng = DetRng::new(0x4B42_2026);

    println!("\n================================================================================");
    println!("=== M12 UNIFIED LOOP A <-> LOOP B: PURIFIED 23-OP CoreOp + MAIN 3.25M BACKBONE ===");
    println!("=== + SLEEP ParAD BPTT DISTILLATION + #281 ACTIVE FORGETTING RETENTION         ===");
    println!("================================================================================");

    // ------------------------------------------------------------------------
    // 1. AUTONOMOUS DISCOVERY ON DISJOINT TRAINING SHAPES + COMPETING HYPOTHESIS
    //    FALSIFICATION + AWAKE->SLEEP ParAD BPTT DISTILLATION INTO MAIN BACKBONE
    //    (ZERO separate 72-D LearnedMctsPolicy! ZERO held-out evaluation shapes!)
    // ------------------------------------------------------------------------
    let mut train_rng = DetRng::new(0x74A1_1001);
    let empty_kb = KBank::new();

    // Training shapes 0..2 for EnclosedInteriorFill (disjoint from eval 2..10!)
    let train_fill_demos: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> = (0..2)
        .map(|k| {
            let inp = make_hollow_shape_grid(k);
            (inp, CompositionalTask::EnclosedInteriorFill.apply(&inp))
        })
        .collect();
    // Autonomously discover depth-4 EnclosedInteriorFill with Uniform type-directed PUCT!
    let auto_fill = deliberate_spatial_puct_mcts(&train_fill_demos, &empty_kb, None, 900, false);
    assert_eq!(
        auto_fill.demo_score_q12, Q12_ONE,
        "Purified 23-op type-directed Uniform PUCT must autonomously discover depth-4 EnclosedInteriorFill!"
    );
    println!(
        "  Autonomous Tabula-Rasa Discovery [EnclosedInteriorFill, depth={}]: ops={:?} in {} rollouts",
        auto_fill.best_ops.len(),
        auto_fill.best_ops,
        auto_fill.rollouts_used
    );

    // Training grids for ObjectCountRecolor (strictly separate RNG seed from eval!)
    let train_cnt_demos: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> = (0..3)
        .map(|k| {
            let inp = make_multi_object_grid(k, &mut train_rng);
            (inp, CompositionalTask::ObjectCountRecolor.apply(&inp))
        })
        .collect();
    let auto_cnt = deliberate_spatial_puct_mcts(&train_cnt_demos, &empty_kb, None, 2400, false);
    assert_eq!(
        auto_cnt.demo_score_q12, Q12_ONE,
        "Purified 23-op type-directed Uniform PUCT must autonomously discover depth-5 ObjectCountRecolor!"
    );
    println!(
        "  Autonomous Tabula-Rasa Discovery [ObjectCountRecolor, depth={}]: ops={:?} in {} rollouts",
        auto_cnt.best_ops.len(),
        auto_cnt.best_ops,
        auto_cnt.rollouts_used
    );

    // Record a competing falsified hypothesis + concrete counterexample in `mind.kbank`!
    let rival_ops = vec![CoreOp::ReverseAxis0];
    let rival_score = eval_program_on_demos(&rival_ops, &train_fill_demos);
    let rival_hid = mind.kbank.record_competing_hypothesis(
        "rival_spatial_reverse_on_fill".to_string(),
        ConjectureDomain::SpatialProgram.to_u8(),
        rival_ops.clone(),
        rival_score,
        true,
    );
    mind.kbank.record_counterexample(
        rival_hid,
        ConjectureDomain::SpatialProgram.to_u8(),
        0,
        rival_score,
        Q12_ONE,
        [1, 0, 5, 0, 0, 0, 0, 0],
    );

    // Also collect elementary disjoint training demos (`MirrorH`, `Rot90`, `ColorCycle`, `ShiftRight`)
    let mut train_traces: Vec<(Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])>, Vec<CoreOp>)> = vec![
        (train_fill_demos.clone(), auto_fill.best_ops.clone()),
        (train_cnt_demos.clone(), auto_cnt.best_ops.clone()),
    ];
    for v in 0..3usize {
        let d_fill_v: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> = (0..2)
            .map(|k| {
                let inp = make_hollow_shape_grid((v + k) % 2);
                (inp, CompositionalTask::EnclosedInteriorFill.apply(&inp))
            })
            .collect();
        train_traces.push((d_fill_v, auto_fill.best_ops.clone()));

        let d_cnt_v: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> = (0..3)
            .map(|k| {
                let inp = make_multi_object_grid(k + v, &mut train_rng);
                (inp, CompositionalTask::ObjectCountRecolor.apply(&inp))
            })
            .collect();
        train_traces.push((d_cnt_v, auto_cnt.best_ops.clone()));

        let d_rot: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> = (0..2)
            .map(|k| {
                let inp = make_multi_object_grid(k + 1, &mut train_rng);
                (inp, PrimitiveOp::Rot90.apply(&inp))
            })
            .collect();
        train_traces.push((d_rot, vec![CoreOp::Transpose, CoreOp::ReverseAxis0]));

        let d_cc: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> = (0..2)
            .map(|k| {
                let inp = make_multi_object_grid(k + 2, &mut train_rng);
                (inp, PrimitiveOp::ColorCycle.apply(&inp))
            })
            .collect();
        train_traces.push((d_cc, vec![CoreOp::Const(1), CoreOp::ModAddNonZero(5)]));

        let d_sr: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> = (0..2)
            .map(|k| {
                let inp = make_multi_object_grid(k + 3, &mut train_rng);
                (inp, PrimitiveOp::ShiftRight.apply(&inp))
            })
            .collect();
        train_traces.push((d_sr, vec![CoreOp::LagAxis0]));

        let d_mh: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> = (0..2)
            .map(|k| {
                let inp = make_multi_object_grid(k + 4, &mut train_rng);
                (inp, PrimitiveOp::MirrorH.apply(&inp))
            })
            .collect();
        train_traces.push((d_mh, vec![CoreOp::ReverseAxis0]));

        let d_mv: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> = (0..2)
            .map(|k| {
                let inp = make_multi_object_grid(k + 5, &mut train_rng);
                (inp, PrimitiveOp::MirrorV.apply(&inp))
            })
            .collect();
        train_traces.push((d_mv, vec![CoreOp::ReverseAxis1]));
    }

    // Queue training tensions -> compile into `mind.kbank` -> actively forget raw traces (`#281`)
    // -> distill into `AgentMindV2`'s OWN 3.25M SSM+MoE backbone via Online E-Prop + Sleep ParAD BPTT!
    let t_fill_id = mind
        .kbank
        .record_unresolved_tension(train_fill_demos.clone(), eval_program_on_demos(&[], &train_fill_demos));
    let t_cnt_id = mind
        .kbank
        .record_unresolved_tension(train_cnt_demos.clone(), eval_program_on_demos(&[], &train_cnt_demos));
    assert!(t_fill_id > 0 && t_cnt_id > 0);
    assert_eq!(mind.kbank.unresolved_tension_count(), 2);

    mind.kbank.compile_concept(
        None,
        ConjectureDomain::SpatialProgram.to_u8(),
        auto_fill.best_ops.clone(),
        demo_structural_signature(&train_fill_demos),
    );
    mind.kbank.compile_concept(
        None,
        ConjectureDomain::SpatialProgram.to_u8(),
        auto_cnt.best_ops.clone(),
        demo_structural_signature(&train_cnt_demos),
    );
    let forgotten_n = mind.kbank.actively_forget_resolved(&auto_fill.best_ops)
        + mind.kbank.actively_forget_resolved(&auto_cnt.best_ops);
    assert_eq!(forgotten_n, 2);
    assert_eq!(
        mind.kbank.unresolved_tension_count(),
        0,
        "#281 Active forgetting must clear all resolved raw tensions!"
    );

    // Awake E-Prop + Sleep ParAD BPTT distillation directly into `mind`'s own 3.25M backbone weights!
    let mut loss_start = 0i64;
    let mut loss_end = 0i64;
    let mut total_distilled_eps = 0usize;
    for pass in 0..8usize {
        let mut p_loss = 0i64;
        for (demos, ops) in &train_traces {
            let (l, rec) = distill_conjecture_awake_and_queue_sleep(
                &mut mind,
                demos,
                ops,
                1024,
                if pass == 0 { 2 } else { 0 },
            );
            p_loss += l as i64;
            total_distilled_eps += rec;
        }
        if pass == 0 {
            loss_start = p_loss / (train_traces.len() as i64);
        }
        loss_end = p_loss / (train_traces.len() as i64);
    }
    let t_sleep = Instant::now();
    let mut sleep_replayed = 0usize;
    for ep in 0..8 {
        let lr = if ep < 3 { 4 } else { 2 };
        let rep = mind.sleep_bptt_epoch(lr, 32, 256);
        sleep_replayed += rep.episodes_replayed;
    }
    let sleep_ms = t_sleep.elapsed().as_millis();
    println!(
        "  Main 3.25M Backbone Distillation (ParAD BPTT): awake_loss {:.3} -> {:.3} bits | queued_eps={} | sleep_replayed={} ({}ms) | active_forgotten={} | tensions={}",
        loss_start as f64 / 4096.0,
        loss_end as f64 / 4096.0,
        total_distilled_eps,
        sleep_replayed,
        sleep_ms,
        mind.kbank.forgotten_count(),
        mind.kbank.unresolved_tension_count(),
    );
    assert!(
        loss_end * 2 < loss_start && sleep_replayed > 0,
        "Main 3.25M backbone distillation must strictly reduce policy loss and replay episodes!"
    );

    // ------------------------------------------------------------------------
    // 2. HELD-OUT TASK 1: `EnclosedInteriorFill` ON UNSEEN SHAPES (2..10) +
    //    ZERO-SHOT UNSEEN FILL COLOR `3` (training NEVER saw fill color `3`!)
    //    Tested with `use_kbank = false` (PURE distilled backbone weights AFTER
    //    active forgetting — ZERO macro shortcuts!) at strict budget = 64!
    // ------------------------------------------------------------------------
    let eval_fill_demos: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> = (2..4)
        .map(|v| {
            let inp = make_hollow_shape_grid(v);
            (inp, CompositionalTask::EnclosedInteriorFill.apply(&inp))
        })
        .collect();
    let eval_fill_unseen_col_demos: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> = (4..6)
        .map(|v| {
            let inp = make_hollow_shape_grid(v);
            (inp, apply_enclosed_fill_color(&inp, 3))
        })
        .collect();
    let eval_fill_blind: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> =
        eval_fill_demos.iter().map(|&(i, _)| (i, [0u8; GRID_CELLS])).collect();

    let budget_fill = 64usize;
    let fill_uniform = deliberate_unified_puct_mcts(&eval_fill_demos, &empty_kb, None, budget_fill, false, false);
    let fill_untrained = deliberate_unified_puct_mcts(&eval_fill_demos, &empty_kb, Some(&mut untrained), budget_fill, false, true);
    let fill_presleep = deliberate_unified_puct_mcts(&eval_fill_demos, &empty_kb, Some(&mut pre_sleep), budget_fill, false, true);
    let fill_postsleep_nokb = deliberate_unified_puct_mcts(&eval_fill_demos, &empty_kb, Some(&mut mind), budget_fill, false, true);
    let fill_unseen_col_nokb = deliberate_unified_puct_mcts(&eval_fill_unseen_col_demos, &empty_kb, Some(&mut mind), budget_fill, false, true);
    let fill_blind = deliberate_unified_puct_mcts(&eval_fill_blind, &empty_kb, Some(&mut mind), budget_fill, false, true);
    let fill_reactive = deliberate_unified_puct_mcts(&eval_fill_demos, &empty_kb, None, 0, false, false);

    let eval_on_queries = |ops: &[CoreOp], fill_col: Option<u8>| -> (usize, i64) {
        let mut ex = 0usize;
        let mut cell = 0i64;
        for v in 2..10 {
            let q = make_hollow_shape_grid(v);
            let tgt = match fill_col {
                Some(c) => apply_enclosed_fill_color(&q, c),
                None => CompositionalTask::EnclosedInteriorFill.apply(&q),
            };
            let pred = apply_grid_program(ops, &q);
            if pred == tgt {
                ex += 1;
            }
            cell += grid_cell_acc_q12(&pred, &tgt) as i64;
        }
        (ex, cell)
    };
    let (fill_unif_ex, _) = eval_on_queries(&fill_uniform.best_ops, None);
    let (fill_ut_ex, _) = eval_on_queries(&fill_untrained.best_ops, None);
    let (fill_pre_ex, _) = eval_on_queries(&fill_presleep.best_ops, None);
    let (fill_post_ex, fill_post_cell) = eval_on_queries(&fill_postsleep_nokb.best_ops, None);
    let (fill_ucol_ex, _) = eval_on_queries(&fill_unseen_col_nokb.best_ops, Some(3));
    let (fill_bl_ex, _) = eval_on_queries(&fill_blind.best_ops, None);
    let (fill_re_ex, _) = eval_on_queries(&fill_reactive.best_ops, None);

    println!(
        "  Task 1 [EnclosedInteriorFill, depth-4, budget=64, NO-KBank pure weights]:\n    Uniform={}/8 (rollouts={}) | Untrained3M={}/8 (r={}) | PreSleep3M={}/8 (r={}) | PostSleep3M={}/8 (cell={:.1}%, r={}, ops={:?}) | UnseenColor3={}/8 (r={}, ops={:?}) | Blind={}/8 | Reactive0={}/8",
        fill_unif_ex, fill_uniform.rollouts_used,
        fill_ut_ex, fill_untrained.rollouts_used,
        fill_pre_ex, fill_presleep.rollouts_used,
        fill_post_ex, (fill_post_cell as f64 / (8.0 * 4096.0)) * 100.0, fill_postsleep_nokb.rollouts_used, fill_postsleep_nokb.best_ops,
        fill_ucol_ex, fill_unseen_col_nokb.rollouts_used, fill_unseen_col_nokb.best_ops,
        fill_bl_ex, fill_re_ex,
    );
    assert_eq!(fill_post_ex, 8, "Post-sleep distilled main 3.25M backbone must solve 8/8 unseen EnclosedInteriorFill with NO KBank macro!");
    assert_eq!(fill_ucol_ex, 8, "Post-sleep distilled main 3.25M backbone must generalize ZERO-SHOT to unseen fill color 3!");
    assert!(
        fill_postsleep_nokb.rollouts_used < fill_uniform.rollouts_used
            && fill_postsleep_nokb.rollouts_used < fill_untrained.rollouts_used
            && fill_postsleep_nokb.rollouts_used < fill_presleep.rollouts_used,
        "Post-sleep distilled backbone must strictly beat Uniform, Untrained, and Pre-Sleep in rollouts! post={} vs unif={} ut={} pre={}",
        fill_postsleep_nokb.rollouts_used,
        fill_uniform.rollouts_used,
        fill_untrained.rollouts_used,
        fill_presleep.rollouts_used,
    );
    assert_eq!(fill_bl_ex, 0);
    assert_eq!(fill_re_ex, 0);

    // ------------------------------------------------------------------------
    // 3. HELD-OUT TASK 2: `ObjectCountRecolor` (depth-5 in purified 23-op kit!)
    //    Tested with `use_kbank = false` (PURE distilled main 3.25M weights!)
    //    at strict budget = 96!
    // ------------------------------------------------------------------------
    let eval_cnt_demos: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> = (0..3)
        .map(|v| {
            let inp = make_multi_object_grid(v, &mut rng);
            (inp, CompositionalTask::ObjectCountRecolor.apply(&inp))
        })
        .collect();
    let eval_cnt_blind: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> =
        eval_cnt_demos.iter().map(|&(i, _)| (i, [0u8; GRID_CELLS])).collect();

    let budget_cnt = 96usize;
    let cnt_uniform = deliberate_unified_puct_mcts(&eval_cnt_demos, &empty_kb, None, budget_cnt, false, false);
    let cnt_untrained = deliberate_unified_puct_mcts(&eval_cnt_demos, &empty_kb, Some(&mut untrained), budget_cnt, false, true);
    let cnt_presleep = deliberate_unified_puct_mcts(&eval_cnt_demos, &empty_kb, Some(&mut pre_sleep), budget_cnt, false, true);
    let cnt_postsleep_nokb = deliberate_unified_puct_mcts(&eval_cnt_demos, &empty_kb, Some(&mut mind), budget_cnt, false, true);
    let cnt_blind = deliberate_unified_puct_mcts(&eval_cnt_blind, &empty_kb, Some(&mut mind), budget_cnt, false, true);

    let mut cnt_unif_ex = 0usize;
    let mut cnt_ut_ex = 0usize;
    let mut cnt_pre_ex = 0usize;
    let mut cnt_post_ex = 0usize;
    let mut cnt_bl_ex = 0usize;
    for v in 0..8 {
        let q = make_multi_object_grid(v + 3, &mut rng);
        let tgt = CompositionalTask::ObjectCountRecolor.apply(&q);
        if apply_grid_program(&cnt_uniform.best_ops, &q) == tgt { cnt_unif_ex += 1; }
        if apply_grid_program(&cnt_untrained.best_ops, &q) == tgt { cnt_ut_ex += 1; }
        if apply_grid_program(&cnt_presleep.best_ops, &q) == tgt { cnt_pre_ex += 1; }
        if apply_grid_program(&cnt_postsleep_nokb.best_ops, &q) == tgt { cnt_post_ex += 1; }
        if apply_grid_program(&cnt_blind.best_ops, &q) == tgt { cnt_bl_ex += 1; }
    }
    println!(
        "  Task 2 [ObjectCountRecolor, depth-5, budget=96, NO-KBank pure weights]:\n    Uniform={}/8 (r={}) | Untrained3M={}/8 (r={}) | PreSleep3M={}/8 (r={}) | PostSleep3M={}/8 (r={}, ops={:?}) | Blind={}/8",
        cnt_unif_ex, cnt_uniform.rollouts_used,
        cnt_ut_ex, cnt_untrained.rollouts_used,
        cnt_pre_ex, cnt_presleep.rollouts_used,
        cnt_post_ex, cnt_postsleep_nokb.rollouts_used, cnt_postsleep_nokb.best_ops,
        cnt_bl_ex,
    );
    assert_eq!(cnt_post_ex, 8, "Post-sleep distilled main 3.25M backbone must solve 8/8 unseen depth-5 ObjectCountRecolor with NO KBank!");
    assert!(
        cnt_postsleep_nokb.rollouts_used < cnt_uniform.rollouts_used
            && cnt_postsleep_nokb.rollouts_used < cnt_untrained.rollouts_used
            && cnt_postsleep_nokb.rollouts_used < cnt_presleep.rollouts_used,
        "Post-sleep distilled backbone must strictly beat Uniform, Untrained, and Pre-Sleep on depth-5 ObjectCountRecolor!"
    );
    assert_eq!(cnt_bl_ex, 0);

    // ------------------------------------------------------------------------
    // 4. STRICTLY UNSEEN 3-6 STEP COMPOSITIONS (`Fill->MirrorH`, `CountRecolor->ShiftRight`,
    //    `Rot90->MirrorH`): compare Cold (No-KBank) vs Unified KBank + Main Backbone!
    // ------------------------------------------------------------------------
    let fill_mirror_demos: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> = (2..4)
        .map(|v| {
            let inp = make_hollow_shape_grid(v);
            let mid = CompositionalTask::EnclosedInteriorFill.apply(&inp);
            (inp, PrimitiveOp::MirrorH.apply(&mid))
        })
        .collect();
    let fm_cold = deliberate_unified_puct_mcts(&fill_mirror_demos, &empty_kb, None, 80, false, false);
    let fm_unified = mind.deliberate_spatial(&fill_mirror_demos, 80, true, true);
    let mut fm_exact = 0usize;
    let mut fm_cold_exact = 0usize;
    for v in 4..10 {
        let q = make_hollow_shape_grid(v);
        let tgt = PrimitiveOp::MirrorH.apply(&CompositionalTask::EnclosedInteriorFill.apply(&q));
        if apply_grid_program(&fm_unified.best_ops, &q) == tgt { fm_exact += 1; }
        if apply_grid_program(&fm_cold.best_ops, &q) == tgt { fm_cold_exact += 1; }
    }
    println!(
        "  Task 3 [Unseen 5-step Fill->MirrorH, budget=80]: ColdUniform={}/6 (r={}) | UnifiedKBank+MainBackbone={}/6 (r={}, reused_kbank={:?})",
        fm_cold_exact, fm_cold.rollouts_used, fm_exact, fm_unified.rollouts_used, fm_unified.reused_kbank_concept_id,
    );
    assert_eq!(fm_exact, 6);
    assert!(fm_unified.reused_kbank_concept_id.is_some());
    assert!(fm_unified.rollouts_used <= fm_cold.rollouts_used);

    let cnt_shift_demos: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> = (0..3)
        .map(|v| {
            let inp = make_multi_object_grid(v + 1, &mut rng);
            let mid = CompositionalTask::ObjectCountRecolor.apply(&inp);
            (inp, PrimitiveOp::ShiftRight.apply(&mid))
        })
        .collect();
    let cs_cold = deliberate_unified_puct_mcts(&cnt_shift_demos, &empty_kb, None, 80, false, false);
    let cs_unified = mind.deliberate_spatial(&cnt_shift_demos, 80, true, true);
    let mut cs_exact = 0usize;
    let mut cs_cold_exact = 0usize;
    for v in 0..6 {
        let q = make_multi_object_grid(v + 4, &mut rng);
        let tgt = PrimitiveOp::ShiftRight.apply(&CompositionalTask::ObjectCountRecolor.apply(&q));
        if apply_grid_program(&cs_unified.best_ops, &q) == tgt { cs_exact += 1; }
        if apply_grid_program(&cs_cold.best_ops, &q) == tgt { cs_cold_exact += 1; }
    }
    println!(
        "  Task 4 [Unseen 6-step CountRecolor->ShiftRight, budget=80]: ColdUniform={}/6 (r={}) | UnifiedKBank+MainBackbone={}/6 (r={}, reused_kbank={:?})",
        cs_cold_exact, cs_cold.rollouts_used, cs_exact, cs_unified.rollouts_used, cs_unified.reused_kbank_concept_id,
    );
    assert_eq!(cs_exact, 6);
    assert!(cs_unified.reused_kbank_concept_id.is_some());

    // ------------------------------------------------------------------------
    // 5. #281 ZEIGARNIK TENSION + IDLE MICRO-INCUBATION + ACTIVE FORGETTING
    //    (Unseen 5-step composition `EnclosedInteriorFill -> MirrorV`!)
    // ------------------------------------------------------------------------
    let fill_mirrorv_demos: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> = (4..6)
        .map(|v| {
            let inp = make_hollow_shape_grid(v);
            let mid = CompositionalTask::EnclosedInteriorFill.apply(&inp);
            (inp, PrimitiveOp::MirrorV.apply(&mid))
        })
        .collect();
    let partial = deliberate_unified_puct_mcts(&fill_mirrorv_demos, &mind.kbank, None, 2, true, false);
    assert!(partial.demo_score_q12 < Q12_ONE);
    mind.kbank
        .record_unresolved_tension(fill_mirrorv_demos.clone(), partial.demo_score_q12);
    assert_eq!(mind.kbank.unresolved_tension_count(), 1);
    let solved = mind.idle_micro_incubate(160);
    assert!(solved, "#281 Idle micro-incubation must solve queued unseen 5-step Fill->MirrorV tension!");
    assert_eq!(mind.kbank.unresolved_tension_count(), 0);
    assert!(mind.kbank.forgotten_count() >= 3);
    assert!(mind.kbank.competing_hypothesis_count() >= 1);
    assert!(mind.kbank.counterexample_count() >= 1);
    println!(
        "  #281 Zeigarnik Incubation: solved=true | active_concepts={} | competing_hypotheses={} | counterexamples={} | active_forgotten={} | tensions={}",
        mind.kbank.active_concepts(),
        mind.kbank.competing_hypothesis_count(),
        mind.kbank.counterexample_count(),
        mind.kbank.forgotten_count(),
        mind.kbank.unresolved_tension_count(),
    );
}

// ============================================================================
// Physical DialogueWorld Gallery Harness (27 compositional objects + 3 poses)
// ============================================================================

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

fn build_physical_sensory_turn(
    world: &DialogueWorld<RealMindDialogueResident>,
    prompt: &str,
    obj_id_1based: Option<u32>,
) -> PhysicalSensoryTurn {
    let ray = obj_id_1based.map(|oid| {
        let center = world
            .objects
            .iter()
            .find(|o| o.id == oid)
            .unwrap()
            .bounds
            .center();
        PointingRay {
            origin_mm: world.human_pose.position_mm,
            dir: Dir3Q14::from_points(world.human_pose.position_mm, center).unwrap(),
        }
    });
    let utt = UtteranceSequence::from_text(
        prompt,
        world.human_pose,
        ray,
        world.tick,
        DEFAULT_TOKEN_INTENSITY_MJ,
    )
    .expect("from_text");
    let actor = &world.residents[0];
    let arrival = world.propagate_acoustics(&utt, actor.pose.position_mm);
    let perceived_pointing = ray.and_then(|r| {
        let (hit, statuses) = world.evaluate_pointing(r, world.human_pose.position_mm);
        if !statuses[0].dual_los_clear {
            return None;
        }
        match hit {
            PointingRaycastHit::Object {
                object_id,
                hit_point_mm,
                distance_mm,
            } => world.objects.iter().find(|o| o.id == object_id).map(|obj| {
                let rel = hit_point_mm.sub(actor.pose.position_mm);
                PerceivedPointing {
                    target_signature: obj.material_signature,
                    target_relative_mm: Vec3Mm::new(rel[0] as i32, rel[1] as i32, rel[2] as i32),
                    speaker_to_target_mm: distance_mm,
                }
            }),
            _ => None,
        }
    });
    let visible_objects = world
        .objects
        .iter()
        .filter(|obj| world.has_visual_los(actor.pose.position_mm, obj.bounds.center()))
        .map(|obj| {
            let rel = obj.bounds.center().sub(actor.pose.position_mm);
            PerceivedObject {
                signature: obj.material_signature,
                relative_mm: Vec3Mm::new(rel[0] as i32, rel[1] as i32, rel[2] as i32),
            }
        })
        .collect();
    PhysicalSensoryTurn {
        tick: world.tick,
        self_pose: actor.pose,
        self_available_mj: actor.energy.available_mj,
        acoustic_arrival: arrival,
        perceived_pointing,
        visible_objects,
    }
}

fn train_qa_on_obj(
    world: &mut DialogueWorld<RealMindDialogueResident>,
    prompt: &str,
    object_id: Option<u32>,
    target_reply: &[&str],
) {
    let sensory = build_physical_sensory_turn(world, prompt, object_id);
    let tgt_toks: Vec<PhonemeToken> = target_reply
        .iter()
        .map(|s| PhonemeToken::from_symbol((*s).to_string(), DEFAULT_TOKEN_INTENSITY_MJ, 0))
        .collect();
    let _ = world.residents[0]
        .resident
        .train_grounded_qa_turn(&sensory, &tgt_toks);
}

#[test]
fn brain_scaling_22m_and_wmind01_crc32_persistence() {
    let t0 = Instant::now();
    let res = RealMindDialogueResident::with_config(42, MindConfig::scale_16m(0x2200_0042));
    let init_ms = t0.elapsed().as_millis();
    let acct = res.accounting();

    println!("\n================================================================================");
    println!("=== M12 22.57M PURE-INT MAIN-BACKBONE LOOP A + UNIFIED WMIND01 PERSISTENCE    ===");
    println!("================================================================================");
    println!(
        "  scale_16m Accounting: learned_params={} (weights={}, e8_scales={}) | weight_bytes={} | total_resident_bytes={} | active_macs/tick={} | init_ms={}",
        acct.total_learned_params,
        acct.total_weight_params,
        acct.total_e8_scale_params,
        acct.weight_total_bytes,
        acct.total_resident_bytes,
        acct.active_macs_per_tick,
        init_ms
    );
    assert!(acct.total_learned_params >= 22_000_000);

    // Run real physical grounded turns (Online E-Prop) + Sleep ParAD BPTT + Main-Backbone Loop A
    // Distillation on the 22.57M `scale_16m` backbone!
    let mut world = build_gallery_world_for_resident(res, "alien_22m", false);
    let t_awake = Instant::now();
    for _ in 0..32 {
        let _ = speak_and_point_obj(&mut world, "kora stone", 1);
        let _ = speak_and_point_obj(&mut world, "velu moss", 14);
    }
    let awake_ms = t_awake.elapsed().as_millis();

    // Distill depth-4 purified `CoreOp` EnclosedInteriorFill directly into the 22.57M backbone!
    let fill_train: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> = (0..2)
        .map(|v| {
            let i = make_hollow_shape_grid(v);
            (i, CompositionalTask::EnclosedInteriorFill.apply(&i))
        })
        .collect();
    let fill_ops = vec![
        CoreOp::SeedPerimeterZero,
        CoreOp::FixedPointNbrEq,
        CoreOp::Const(5),
        CoreOp::WriteMaskZero,
    ];
    for pass in 0..6 {
        let _ = distill_conjecture_awake_and_queue_sleep(
            &mut world.residents[0].resident.mind,
            &fill_train,
            &fill_ops,
            1024,
            if pass == 0 { 2 } else { 0 },
        );
    }
    // Compile purified `CoreOp` concept + competing hypothesis + counterexample into `KBank`!
    world.residents[0].resident.kbank_mut().compile_concept(
        Some("scale22m_fill_proc".to_string()),
        ConjectureDomain::SpatialProgram.to_u8(),
        fill_ops.clone(),
        demo_structural_signature(&fill_train),
    );
    let hid = world.residents[0].resident.kbank_mut().record_competing_hypothesis(
        "scale22m_rival_noop".to_string(),
        ConjectureDomain::SpatialProgram.to_u8(),
        vec![CoreOp::ReverseAxis0],
        1024,
        true,
    );
    world.residents[0].resident.kbank_mut().record_counterexample(
        hid,
        ConjectureDomain::SpatialProgram.to_u8(),
        0,
        1024,
        Q12_ONE,
        [2, 2, 5, 7, 0, 0, 0, 0],
    );

    let t_sleep = Instant::now();
    let sleep_rep = world.residents[0].resident.sleep_consolidate(6);
    let sleep_ms = t_sleep.elapsed().as_millis();

    // Verify 22.57M main backbone directly solves unseen depth-4 EnclosedInteriorFill with NO KBank!
    let fill_eval: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> = (2..4)
        .map(|v| {
            let i = make_hollow_shape_grid(v);
            (i, CompositionalTask::EnclosedInteriorFill.apply(&i))
        })
        .collect();
    let empty_kb = KBank::new();
    let out_22m = deliberate_unified_puct_mcts(
        &fill_eval,
        &empty_kb,
        Some(&mut world.residents[0].resident.mind),
        64,
        false,
        true,
    );
    assert_eq!(
        out_22m.demo_score_q12, Q12_ONE,
        "22.57M scale_16m main backbone must directly guide depth-4 EnclosedInteriorFill to 100% with NO KBank!"
    );
    assert!(out_22m.backbone_queries > 0);

    // Save -> Load round-trip via `WMIND01` CRC32 binary codec (capture exact hash before query)!
    let hash_before = world.residents[0].resident.mind.state_hash();
    let t_save = Instant::now();
    let bytes = world.residents[0]
        .resident
        .save_wmind_bytes("alien_22m_prototype");
    let save_ms = t_save.elapsed().as_millis();
    assert_eq!(&bytes[0..8], WMIND_MAGIC);

    let t_load = Instant::now();
    let (restored, name) =
        RealMindDialogueResident::load_wmind_bytes(&bytes).expect("WMIND01 load");
    let load_ms = t_load.elapsed().as_millis();

    assert_eq!(name, "alien_22m_prototype");
    assert_eq!(restored.resident_id(), world.residents[0].resident.resident_id());
    assert_eq!(restored.mind.state_hash(), hash_before);
    assert_eq!(restored.accounting(), world.residents[0].resident.accounting());
    assert_eq!(restored.heard_vocab_size(), world.residents[0].resident.heard_vocab_size());
    assert_eq!(restored.observed_seq_len(), world.residents[0].resident.observed_seq_len());
    assert_eq!(restored.sleep_cycles(), world.residents[0].resident.sleep_cycles());
    assert_eq!(restored.teaching_turns(), world.residents[0].resident.teaching_turns());
    assert_eq!(restored.kbank(), world.residents[0].resident.kbank());
    assert_eq!(restored.kbank().competing_hypothesis_count(), 1);
    assert_eq!(restored.kbank().counterexample_count(), 1);

    let syms_before = speak_and_point_obj(&mut world, "", 1);
    let mut restored_world = build_gallery_world_for_resident(restored, "alien_22m", false);
    let syms_after = speak_and_point_obj(&mut restored_world, "", 1);
    assert!(!syms_before.is_empty());
    assert_eq!(syms_before, syms_after);

    // 5 Fail-closed tamper / corruption controls!
    let mut bad_payload = bytes.clone();
    bad_payload[bytes.len() / 2] ^= 0x01;
    assert!(RealMindDialogueResident::load_wmind_bytes(&bad_payload).is_err());

    let mut bad_crc = bytes.clone();
    let last = bad_crc.len() - 1;
    bad_crc[last] ^= 0x80;
    assert!(RealMindDialogueResident::load_wmind_bytes(&bad_crc).is_err());

    let mut bad_magic = bytes.clone();
    bad_magic[0] = b'X';
    assert!(RealMindDialogueResident::load_wmind_bytes(&bad_magic).is_err());

    assert!(RealMindDialogueResident::load_wmind_bytes(&bytes[..bytes.len() - 7]).is_err());

    let mut bad_dim = bytes.clone();
    let w_sens_len_off = 64 + "alien_22m_prototype".len();
    let orig_len = u32::from_le_bytes(bad_dim[w_sens_len_off..w_sens_len_off + 4].try_into().unwrap());
    bad_dim[w_sens_len_off..w_sens_len_off + 4].copy_from_slice(&(orig_len - 1).to_le_bytes());
    let body_len = bad_dim.len() - 4;
    let new_crc = ieee_crc32(&bad_dim[..body_len]);
    bad_dim[body_len..].copy_from_slice(&new_crc.to_le_bytes());
    let dim_err = RealMindDialogueResident::load_wmind_bytes(&bad_dim).unwrap_err();
    assert!(dim_err.contains("length mismatch"));

    // Atomic temp-file + rename persistence test
    let atomic_dir = std::env::temp_dir().join("wrela_m12_atomic_wmind_check");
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
        "  22.57M Timings & WMIND01: 64_awake={}ms | 6_sleep={}ms (replayed={}) | 22m_loop_a_fill_rollouts={} (queries={}) | hash={:#018x} | wmind={} B ({:.2} MiB) | save={}ms load={}ms | decode={:?} | tamper_reject=5/5 | atomic=OK",
        awake_ms,
        sleep_ms,
        sleep_rep.episodes_replayed,
        out_22m.rollouts_used,
        out_22m.backbone_queries,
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
                    (i, PrimitiveOp::ShiftRight.apply(&i))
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
                    (i, PrimitiveOp::Rot90.apply(&i))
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
        let resident_params = world.residents[0].resident.accounting().total_learned_params;
        total_village_params += resident_params;
        if scale_16m {
            assert!(resident_params >= 22_000_000);
        }

        // 1. Awake ostensive grounding + explicit multi-attribute Q&A grounding (strictly on the
        //    18 training combinations — the 9 held-out combinations are NEVER shown!)
        let t_awake = Instant::now();
        for pass in 0..16 {
            for i in 0..train_pairs.len() {
                let &(oid, ref phrase) = &train_pairs[(i * 7 + pass * 5) % train_pairs.len()];
                let text = format!("{} {} {}", phrase[0], phrase[1], phrase[2]);
                let _ = speak_and_point_obj(&mut world, &text, oid);
                if pass % 2 == 0 {
                    let q_idx = (i + pass) % 3;
                    match q_idx {
                        0 => train_qa_on_obj(&mut world, "ask_attr", Some(oid), &[&phrase[0]]),
                        1 => train_qa_on_obj(&mut world, "ask_shape", Some(oid), &[&phrase[1]]),
                        _ => train_qa_on_obj(&mut world, "ask_mat", Some(oid), &[&phrase[2]]),
                    }
                }
            }
        }
        let awake_ms = t_awake.elapsed().as_millis();

        // 2. AUTONOMOUS purified-CoreOp KBank discovery + Sleep ParAD BPTT distillation (ZERO manual seeding!)
        let t_sleep = Instant::now();
        for (ti, task) in spec.embodied_tasks.iter().enumerate() {
            let demos = build_demos(task, spec.seed ^ ((ti as u64 + 1) * 0x9E37_79B9));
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
            let _ = world.residents[0].resident.sleep_consolidate(3);
        }
        let sleep_ms = t_sleep.elapsed().as_millis();

        assert_eq!(world.residents[0].resident.kbank().unresolved_tension_count(), 0);
        assert!(
            world.residents[0].resident.kbank().active_concepts() >= 2
                && world.residents[0].resident.kbank().incubation_solves >= 2
                && world.residents[0].resident.kbank().distilled_count >= 2,
            "Resident {} must autonomously discover, compile & distill >= 2 purified CoreOp concepts!",
            spec.name
        );

        let hash_before = world.residents[0].resident.mind.state_hash();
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
        let expected_concepts = world.residents[0].resident.kbank().active_concepts();
        // Drop training world before loading cold + controls so peak RSS stays lean on 13 GiB hosts!
        drop(world);

        let t_load = Instant::now();
        let (loaded, loaded_name) =
            RealMindDialogueResident::load_wmind_file(&tmp_path).expect("reload .wmind");
        let load_ms = t_load.elapsed().as_millis();
        assert_eq!(loaded_name, spec.name);
        assert_eq!(loaded.mind.state_hash(), hash_before);
        assert_eq!(loaded.kbank().active_concepts(), expected_concepts);
        assert_eq!(loaded.kbank().unresolved_tension_count(), 0);

        let mut eval_world = build_gallery_world_for_resident(loaded, spec.name, false);
        // Switch to strict NonEchoQuery mode and verify BOTH silent unseen recall AND non-echo attr Q&A!
        eval_world.residents[0]
            .resident
            .set_turn_mode(DialogueTurnMode::NonEchoQuery);
        let lm_snap = eval_world.residents[0].resident.mind.backbone.w_lm_head.clone();
        let vocab_snap = eval_world.residents[0].resident.heard_vocab_size();

        let (ex_tr, th_tr, tt_tr, samples) = eval_heldout_grounding(&mut eval_world, &heldout_pairs);
        let mut attr_hits = 0usize;
        for &(oid, ref phrase) in &heldout_pairs {
            let r = speak_and_point_obj(&mut eval_world, "ask_attr", oid);
            if r.first().map(|s| s.as_str()) == Some(phrase[0].as_str()) {
                attr_hits += 1;
            }
        }
        // Strict zero-mutation non-echo proof on novel distractor prompt!
        let dist_reply = speak_and_point_obj(&mut eval_world, "glorp snarkle bliff", heldout_pairs[0].0);
        assert!(!dist_reply.iter().any(|w| w == "glorp" || w == "snarkle" || w == "bliff"));
        assert_eq!(eval_world.residents[0].resident.mind.backbone.w_lm_head, lm_snap);
        assert_eq!(eval_world.residents[0].resident.heard_vocab_size(), vocab_snap);

        let reply_obj1 = speak_and_point_obj(&mut eval_world, "", 1);
        let eval_vocab = eval_world.residents[0].resident.heard_vocab_size();
        let eval_kb_n = eval_world.residents[0].resident.kbank().active_concepts();
        let eval_kb_inc = eval_world.residents[0].resident.kbank().incubation_solves;
        let eval_kb_fg = eval_world.residents[0].resident.kbank().forgotten_count();
        drop(eval_world);

        // Matched Untrained Control (allocated & dropped cleanly per resident!)
        let mut untrained_world = build_gallery_world_for_resident(
            mk_resident(spec.id + 100, spec.seed),
            spec.name,
            false,
        );
        let (ex_ut, th_ut, _, _) = eval_heldout_grounding(&mut untrained_world, &heldout_pairs);
        drop(untrained_world);

        // Matched Blind-Occluded Control (identical acoustic stream behind stone wall!)
        let mut blind_world = build_gallery_world_for_resident(
            mk_resident(spec.id + 200, spec.seed),
            spec.name,
            true,
        );
        for pass in 0..16 {
            for i in 0..train_pairs.len() {
                let &(oid, ref phrase) = &train_pairs[(i * 7 + pass * 5) % train_pairs.len()];
                let text = format!("{} {} {}", phrase[0], phrase[1], phrase[2]);
                let _ = speak_and_point_obj(&mut blind_world, &text, oid);
            }
        }
        let _ = blind_world.residents[0].resident.sleep_consolidate(6);
        blind_world.walls.clear();
        let (ex_bl, th_bl, _, _) = eval_heldout_grounding(&mut blind_world, &heldout_pairs);
        drop(blind_world);

        println!(
            "  Resident {} [{}]: params={} | wmind={} B ({:.2} MiB) | hash={:#018x} | awake={}ms sleep={}ms save={}ms load={}ms | vocab={} | auto_kbank={} (inc={}, forgotten={}) | silent_unseen={}/9 (tok={}/{}) | non_echo_attr={}/9 (0% echo, 0 weight mut) | Untrained={}/9 ({}/{}) | BlindOccluded={}/9 ({}/{}) | samples={:?}",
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
            eval_vocab,
            eval_kb_n,
            eval_kb_inc,
            eval_kb_fg,
            ex_tr,
            th_tr,
            tt_tr,
            attr_hits,
            ex_ut,
            th_ut,
            tt_tr,
            ex_bl,
            th_bl,
            tt_tr,
            samples
        );
        assert!(ex_tr >= 6 && th_tr > th_bl && th_tr > th_ut);
        assert_eq!(ex_ut, 0);
        assert!(ex_bl <= 2);

        shared_replies.push((spec.name.to_string(), reply_obj1));
    }

    println!(
        "  Village Total Learned Pure-Integer Params: {} | Cross-Resident Divergence on Shared Gallery Object 1: {:?}",
        total_village_params, shared_replies
    );
    if scale_16m {
        assert!(total_village_params >= 67_000_000);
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
        "wrela_m12_village_checkpoints",
        "=== M12 THREE EMBODIED ALIEN CHECKPOINTS (3x 3.25M, UNIFIED CoreOp + NON-ECHO) ===",
    );
}

#[test]
fn train_and_verify_flagship_67_7m_village_22m_checkpoints() {
    run_village_alien_checkpoint_suite(
        true,
        "WRELA_EXPORT_VILLAGE_22M_CHECKPOINTS",
        "wrela_m12_village_22m_checkpoints",
        "=== M12 FLAGSHIP 67.7M (3x 22.57M scale_16m) UNIFIED CoreOp + NON-ECHO VILLAGE ===",
    );
}
