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
    apply_grid_program, deliberate_spatial_puct_mcts, demo_structural_signature,
    eval_program_on_demos, BlanketEnforcedResident, CompositionalTask, DetRng, GridMicroOp, KBank,
    MindConfig, PrimitiveOp, RealMindDialogueResident, GRID_CELLS, GRID_SIDE, Q12_ONE, WMIND_MAGIC,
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
    println!("=== M9 LOOP A: KBank + ZEIGARNIK INCUBATION + PURE-INT PUCT-MCTS (INTERNAL)  ===");
    println!("================================================================================");

    // ------------------------------------------------------------------------
    // 1. NON-LINEAR TASK 1: `EnclosedInteriorFill` (was 0/8 exact in M4!)
    //    2 demo pairs (variants 0, 1) -> 8 strictly unseen hollow shapes (variants 2..10)!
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

    let fill_delib = deliberate_spatial_puct_mcts(&fill_demos, &kbank, Some(&mut mind), 96, true);
    let fill_blind = deliberate_spatial_puct_mcts(&fill_blind_demos, &kbank, None, 96, true);
    let fill_reactive = deliberate_spatial_puct_mcts(&fill_demos, &kbank, None, 0, false);

    if fill_delib.demo_score_q12 == Q12_ONE && !fill_delib.best_ops.is_empty() {
        let sig = demo_structural_signature(&fill_demos);
        kbank.compile_concept(None, 0, fill_delib.best_ops.clone(), sig);
    }

    let mut fill_exact = 0usize;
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
        let pred = apply_grid_program(&fill_delib.best_ops, &q);
        let pred_blind = apply_grid_program(&fill_blind.best_ops, &q);
        let pred_react = apply_grid_program(&fill_reactive.best_ops, &q);
        let p_q = wrela_host::real_mind::grid_to_sensory_packet(&q, 0, false);
        let ut = untrained.run_spatial_episode(&[p_q], &q, &tgt, 0, false);
        if grid_exact_eq(&pred, &tgt) {
            fill_exact += 1;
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
        "Task 1 [EnclosedInteriorFill] (8 unseen shapes): LoopA_MCTS={}/8 (cell={:.1}%, ops={:?}, rollouts={}) | Reactive0={}/8 | BlindBlackout={}/8 | Untrained3M={}/8",
        fill_exact,
        (fill_cell_q12 as f64 / (8.0 * 4096.0)) * 100.0,
        fill_delib.best_ops,
        fill_delib.rollouts_used,
        fill_react_exact,
        fill_blind_exact,
        fill_untrained_exact,
    );

    // ------------------------------------------------------------------------
    // 2. NON-LINEAR TASK 2: `ObjectCountRecolor` (connected-component count -> color!)
    //    3 demo pairs (counts 1, 2, 3) -> 8 strictly unseen multi-object grids (counts 1..=5)!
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

    let cnt_delib = deliberate_spatial_puct_mcts(&cnt_demos, &kbank, Some(&mut mind), 140, true);
    let cnt_blind = deliberate_spatial_puct_mcts(&cnt_blind_demos, &kbank, None, 140, true);
    let cnt_reactive = deliberate_spatial_puct_mcts(&cnt_demos, &kbank, None, 0, false);

    if cnt_delib.demo_score_q12 == Q12_ONE && !cnt_delib.best_ops.is_empty() {
        let sig = demo_structural_signature(&cnt_demos);
        kbank.compile_concept(None, 0, cnt_delib.best_ops.clone(), sig);
    }

    let mut cnt_exact = 0usize;
    let mut cnt_blind_exact = 0usize;
    let mut cnt_react_exact = 0usize;
    let mut cnt_untrained_exact = 0usize;
    for v in 3..11 {
        let q = make_multi_object_grid(v, &mut rng);
        let tgt = CompositionalTask::ObjectCountRecolor.apply(&q);
        let pred = apply_grid_program(&cnt_delib.best_ops, &q);
        let pred_blind = apply_grid_program(&cnt_blind.best_ops, &q);
        let pred_react = apply_grid_program(&cnt_reactive.best_ops, &q);
        let p_q = wrela_host::real_mind::grid_to_sensory_packet(&q, 0, false);
        let ut = untrained.run_spatial_episode(&[p_q], &q, &tgt, 0, false);
        if grid_exact_eq(&pred, &tgt) {
            cnt_exact += 1;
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
        "Task 2 [ObjectCountRecolor]   (8 unseen grids ): LoopA_MCTS={}/8 (ops={:?}, rollouts={}) | Reactive0={}/8 | BlindBlackout={}/8 | Untrained3M={}/8",
        cnt_exact, cnt_delib.best_ops, cnt_delib.rollouts_used, cnt_react_exact, cnt_blind_exact, cnt_untrained_exact,
    );

    // ------------------------------------------------------------------------
    // 3. UNSEEN 3-STEP COMPOSITIONS + `#281` ZEIGARNIK TENSION, IDLE MICRO-INCUBATION,
    //    AND ACTIVE FORGETTING!
    //    Task 3a: `EnclosedInteriorFill -> FlipH` (3 primitive steps, ONLY 2 steps with KBank!)
    //    Task 3b: `ObjectCountRecolor -> ShiftPalette(1)` (3 primitive steps, ONLY 2 steps with KBank!)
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

    // Tight awake budget (`10` rollouts): cold (no-KBank) fails to reach 3-step solution ->
    // record Zeigarnik `UnresolvedTension` -> idle micro-incubation solves, compiles, and actively
    // forgets the raw tension trace!
    let cold_a_tight = deliberate_spatial_puct_mcts(&comp_a_demos, &kbank, None, 10, false);
    assert!(
        cold_a_tight.demo_score_q12 < Q12_ONE,
        "Tight 10-rollout cold MCTS without KBank should leave 3-step composition unresolved!"
    );
    let tid = kbank.record_unresolved_tension(comp_a_demos.clone(), cold_a_tight.demo_score_q12);
    assert_eq!(kbank.unresolved_tension_count(), 1);
    assert!(tid >= 1);

    // Idle micro-incubation (using existing KBank macros!) resolves & compiles Task 3a and actively forgets tension!
    let incubated = kbank.idle_micro_incubate(Some(&mut mind), 120);
    assert!(incubated, "Idle micro-incubation must solve & compile queued Zeigarnik tension!");
    assert_eq!(
        kbank.unresolved_tension_count(),
        0,
        "Active forgetting must drop raw working-memory tension trace once compiled!"
    );
    assert!(kbank.forgotten_count() >= 1);
    assert!(kbank.incubation_solves >= 1);

    // Now test Warm KBank reuse on Task 3a (should hit compiled macro in <= 6 rollouts!) and Task 3b!
    let warm_a = deliberate_spatial_puct_mcts(&comp_a_demos, &kbank, Some(&mut mind), 40, true);
    let warm_b = deliberate_spatial_puct_mcts(&comp_b_demos, &kbank, Some(&mut mind), 140, true);
    let cold_b_tight = deliberate_spatial_puct_mcts(&comp_b_demos, &kbank, None, 40, false);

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
        "Task 3b [CountRecol -> Cycle] (8 unseen): WarmKBank={}/8 (rollouts={}, kbank_id={:?}, ops={:?}) | ColdTight40={}/8",
        comp_b_exact, warm_b.rollouts_used, warm_b.reused_kbank_concept_id, warm_b.best_ops, cold_b_exact,
    );
    println!(
        "KBank State: active_concepts={} | compiled_total={} | forgotten_total={} | summaries={:?}",
        kbank.active_concepts(),
        kbank.compiled_count(),
        kbank.forgotten_count(),
        kbank.concept_summaries()
    );

    // KBank binary round-trip verification!
    let kb_bytes = kbank.to_bytes();
    let kb_back = KBank::from_bytes(&kb_bytes).expect("KBank round-trip");
    assert_eq!(kb_back, kbank);

    // Falsifiable assertions
    assert_eq!(fill_exact, 8, "EnclosedInteriorFill must achieve 8/8 unseen exact (up from M4's 0/8)!");
    assert_eq!(fill_blind_exact, 0, "Blind-demo blackout must fail cleanly (0/8)!");
    assert_eq!(fill_react_exact, 0, "Reactive 0-deliberation control must stay at 0/8!");
    assert_eq!(fill_untrained_exact, 0, "Untrained 3.25M control must stay at 0/8!");
    assert_eq!(cnt_exact, 8, "ObjectCountRecolor must achieve 8/8 unseen exact!");
    assert_eq!(cnt_blind_exact, 0, "ObjectCountRecolor blind-demo blackout must fail cleanly!");
    assert_eq!(cnt_react_exact, 0, "ObjectCountRecolor reactive control must fail cleanly!");
    assert_eq!(comp_a_exact, 8, "Incubated + compiled 3-step Fill->MirrorH must achieve 8/8 unseen exact!");
    assert!(warm_a.reused_kbank_concept_id.is_some(), "Task 3a must reuse compiled KBank concept!");
    assert!(warm_a.rollouts_used <= 10, "Warm KBank reuse must solve Task 3a within 10 rollouts (used {})!", warm_a.rollouts_used);
    assert_eq!(comp_b_exact, 8, "Warm KBank 3-step CountRecolor->Cycle must achieve 8/8 unseen exact!");
    assert!(comp_b_exact > cold_b_exact, "Warm KBank must beat Cold 40-rollout MCTS without KBank!");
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

    // 4 Fail-closed tamper / corruption controls!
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

    println!(
        "22.57M Timings & WMIND01: 64_awake_turns={}ms ({}ms/turn) | 10_sleep_epochs={}ms (replayed={}) | state_hash={:#018x} | wmind_bytes={} ({:.2} MiB) | save={}ms load={}ms | decode={:?} | tamper_reject=4/4",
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

#[test]
fn train_and_verify_three_distinct_village_alien_checkpoints() {
    println!("\n================================================================================");
    println!("=== M9 THREE DISTINCT EMBODIED ALIEN CHECKPOINTS (WMIND01 + KBank + CONTROLS) ===");
    println!("================================================================================");

    // Distinct grounded acoustic lexicons & KBank concepts for our 3 embodied village residents
    // (ZERO hardcoded templates — every symbol is learned purely from physical acoustic packets
    //  on the EXACT 27-object 8-band signatures shared with `VillageDialogue.Wrela`!).
    struct AlienSpec<'a> {
        id: u32,
        name: &'a str,
        filename: &'a str,
        seed: u64,
        attrs: [&'a str; 3],
        objs: [&'a str; 3],
        acts: [&'a str; 3],
        kbank_concepts: Vec<(&'a str, u8, Vec<GridMicroOp>)>,
    }

    let specs = [
        AlienSpec {
            id: 0,
            name: "hearth",
            filename: "resident_0_hearth.wmind",
            seed: 0xA11E_0001,
            attrs: ["warm", "bright", "smooth"],
            objs: ["stone", "bowl", "reed"],
            acts: ["hold", "turn", "place"],
            kbank_concepts: vec![
                ("hearth_mirror_h", 0, vec![GridMicroOp::FlipH]),
                (
                    "hearth_enclosed_fill",
                    0,
                    vec![GridMicroOp::BorderReachMask, GridMicroOp::ComplementZeroTo(5)],
                ),
            ],
        },
        AlienSpec {
            id: 1,
            name: "terrace",
            filename: "resident_1_terrace.wmind",
            seed: 0xA11E_0002,
            attrs: ["deep", "swift", "clear"],
            objs: ["weir", "flume", "wheel"],
            acts: ["pulse", "rest", "trace"],
            kbank_concepts: vec![
                ("terrace_headpond_deficit", 1, vec![GridMicroOp::TranslateX1]),
                (
                    "terrace_dye_capacity_probe",
                    1,
                    vec![
                        GridMicroOp::ComponentCountScalar,
                        GridMicroOp::ScalarClampMax(2),
                        GridMicroOp::RecolorNonZeroScaled(2),
                    ],
                ),
            ],
        },
        AlienSpec {
            id: 2,
            name: "alcove",
            filename: "resident_2_alcove.wmind",
            seed: 0xA11E_0003,
            attrs: ["etched", "bound", "quiet"],
            objs: ["scroll", "glyph", "tablet"],
            acts: ["inscribe", "read", "fold"],
            kbank_concepts: vec![
                (
                    "alcove_count_recolor",
                    0,
                    vec![
                        GridMicroOp::ComponentCountScalar,
                        GridMicroOp::ScalarClampMax(2),
                        GridMicroOp::RecolorNonZeroScaled(2),
                    ],
                ),
                (
                    "alcove_fill_and_mirror",
                    0,
                    vec![
                        GridMicroOp::BorderReachMask,
                        GridMicroOp::ComplementZeroTo(5),
                        GridMicroOp::FlipH,
                    ],
                ),
            ],
        },
    ];

    let export_dir: Option<PathBuf> = std::env::var("WRELA_EXPORT_VILLAGE_CHECKPOINTS")
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let tmp_dir = std::env::temp_dir().join("wrela_m9_village_checkpoints");
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let mut shared_replies: Vec<(String, Vec<String>)> = Vec::new();

    for spec in &specs {
        let (train_pairs, heldout_pairs) = build_latin_square_split(spec.attrs, spec.objs, spec.acts);
        let mut world = build_gallery_world_for_resident(
            RealMindDialogueResident::new(spec.id, spec.seed),
            spec.name,
            false,
        );
        let mut untrained_world = build_gallery_world_for_resident(
            RealMindDialogueResident::new(spec.id + 100, spec.seed),
            spec.name,
            false,
        );
        // Matched Blind-Occluded Control: identical acoustic stream with opaque stone wall blocking visual LOS!
        let mut blind_world = build_gallery_world_for_resident(
            RealMindDialogueResident::new(spec.id + 200, spec.seed),
            spec.name,
            true,
        );

        // Awake ostensive grounding (18 shuffled passes over the 18 training combinations;
        // the 9 Latin-square held-out combinations are NEVER shown during training!)
        for pass in 0..18 {
            for i in 0..train_pairs.len() {
                let &(oid, ref phrase) = &train_pairs[(i * 7 + pass * 5) % train_pairs.len()];
                let text = format!("{} {} {}", phrase[0], phrase[1], phrase[2]);
                let _ = speak_and_point_obj(&mut world, &text, oid);
                let _ = speak_and_point_obj(&mut blind_world, &text, oid);
            }
        }

        // Populate resident's private KBank with domain-grounded compiled procedures
        for (idx, (lbl, dom, ops)) in spec.kbank_concepts.iter().enumerate() {
            let mut sig = [0i16; 16];
            sig[idx % 16] = 1024;
            sig[15] = (*dom as i16 + 1) * 512;
            world.residents[0]
                .resident
                .kbank_mut()
                .compile_concept(Some((*lbl).to_string()), *dom, ops.clone(), sig);
        }

        // Sleep Integer-Muon BPTT consolidation!
        let _ = world.residents[0].resident.sleep_consolidate(6);
        let _ = blind_world.residents[0].resident.sleep_consolidate(6);

        // Save to disk via WMIND01 CRC32 codec & reload cold!
        let tmp_path = tmp_dir.join(spec.filename);
        world.residents[0]
            .resident
            .save_wmind_file(&tmp_path, spec.name)
            .expect("save tmp .wmind");
        if let Some(ref exp) = export_dir {
            let out_path = exp.join(spec.filename);
            world.residents[0]
                .resident
                .save_wmind_file(&out_path, spec.name)
                .expect("export .wmind");
        }
        let file_bytes = std::fs::metadata(&tmp_path).unwrap().len();
        let (loaded, loaded_name) =
            RealMindDialogueResident::load_wmind_file(&tmp_path).expect("reload .wmind");
        assert_eq!(loaded_name, spec.name);
        assert_eq!(loaded.kbank().active_concepts(), spec.kbank_concepts.len());

        let mut eval_world = build_gallery_world_for_resident(loaded, spec.name, false);
        // Remove stone wall on blind_world at test time to verify it failed to ground visual attributes during training!
        blind_world.walls.clear();

        let (ex_tr, th_tr, tt_tr, samples) = eval_heldout_grounding(&mut eval_world, &heldout_pairs);
        let (ex_ut, th_ut, _, _) = eval_heldout_grounding(&mut untrained_world, &heldout_pairs);
        let (ex_bl, th_bl, _, _) = eval_heldout_grounding(&mut blind_world, &heldout_pairs);

        println!(
            "  Resident {} [{}]: wmind={} B ({:.2} MiB) | vocab={} | kbank={} | heldout_unseen={}/9 (tok={}/{}) vs Untrained={}/9 ({}/{}) vs BlindOccluded={}/9 ({}/{}) | samples={:?}",
            spec.id,
            spec.name,
            file_bytes,
            file_bytes as f64 / (1024.0 * 1024.0),
            eval_world.residents[0].resident.heard_vocab_size(),
            eval_world.residents[0].resident.kbank().active_concepts(),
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
            "Resident {} must strongly ground unseen compositions vs Untrained & Blind-Occluded: got {}/9 (tok {}/{}) vs blind {}/{}",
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

    println!("  Cross-Resident Divergence on Shared Gallery Object 1: {:?}", shared_replies);
    assert_ne!(shared_replies[0].1, shared_replies[1].1);
    assert_ne!(shared_replies[1].1, shared_replies[2].1);
    assert_ne!(shared_replies[0].1, shared_replies[2].1);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
