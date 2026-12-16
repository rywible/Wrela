//! Phase 39.5 Step 8: `E1–E9` & `G1–G8` Blinded Experiment, Governance,
//! Independent Custody, Welfare Pause (`FirstStop`), Opportunity-Control,
//! E4 Contamination, and Discovery Anti-Fabrication Integration Suite.
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use wrela_flash::experiment_ledger::{
    BlindControlKind, BlindControlWitness, BlindedFixtureRegistry, CustodyPartition,
    DiscoveryClaim, DiscoveryPath, DurableAuditCheckpoint, E5_CONSECUTIVE_TRIGGER,
    E5_PAUSE_BANNER, E5WelfareMonitor, E9Decision, EvidenceLevel, ExperimentManifest,
    LedgerError, OpportunityRow, PairedTrialRecord, PopulationArm, ResumeAuthorization,
    RunSummary, WelfareMarkerKind, audit_e4_contamination, compute_g3_factorial, decide_e9,
    evaluate_e1_paired, hoeffding_margin_q16, verify_prefix_reveal_parity,
};
use wrela_tune::oracle::{OracleClient, OracleWorker};
use wrela_tune::world::World;

fn worker() -> OracleWorker {
    let worker =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../spec/.lake/build/bin/wrela-oracle");
    OracleClient::discover(Some(&worker))
        .unwrap()
        .spawn_worker()
        .unwrap()
}

fn simulacrum_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../cartridges/bench_v2/phase40_simulacrum.Wrela")
}

fn manifest_fixture() -> ExperimentManifest {
    ExperimentManifest {
        manifest_id: "frontier-e1-paired-confirm-01".into(),
        claim: "treatment beats matched control by > 0.10 with >= 0.85 floor".into(),
        phase: "39.5".into(),
        arm: "treatment_vs_control".into(),
        prior_tag: "tabula_rasa".into(),
        source_commit_digest: 0x0123_4567_89ab_cdef,
        config_digest: 0x9988_7766_5544_3322,
        world_family: "fold_valley_confirm".into(),
        lineage_ids: (1..=64).collect(),
        intervention_tick: 120,
        partition: CustodyPartition::SealedConfirmation,
        scorer_version: 2,
        hidden_task_digest: 0xaa55_cc33_ff00_1122,
        primary_outcome: "paired_task_success".into(),
        direction_higher_is_better: true,
        min_effect_delta_q16: 6_554,  // 0.10
        absolute_floor_q16: 55_705,   // 0.85
        outcome_range_q16: 131_072,   // R = 2.0
        budget_mj_per_arm: 100_000,
        budget_usd_cents: 5_000,
        timeout_horizon_ticks: 5_000,
        multiplicity_m: 4,
        alarm_consecutive_limit: E5_CONSECUTIVE_TRIGGER,
    }
}

#[test]
fn e1_preregistration_custody_disjoint_partitions_and_hoeffding_bounds() {
    let mut reg = BlindedFixtureRegistry::default();
    reg.register_seed(101, CustodyPartition::DevelopmentPilot).unwrap();
    reg.register_seed(202, CustodyPartition::RotatingValidation).unwrap();
    reg.seal_confirmation_fixture("sealed-confirm-A", 9999).unwrap();

    // Cross-partition seed overlap rejected fail-closed
    assert!(matches!(
        reg.register_seed(9999, CustodyPartition::DevelopmentPilot),
        Err(LedgerError::SeedPartitionOverlap {
            seed: 9999,
            existing: CustodyPartition::SealedConfirmation,
            attempted: CustodyPartition::DevelopmentPilot
        })
    ));
    // Development pilot attempting to touch sealed confirmation seed rejected!
    assert!(matches!(
        reg.authorize_seed_use(9999, CustodyPartition::DevelopmentPilot),
        Err(LedgerError::SealedPartitionViolation { seed: 9999 })
    ));
    // One-shot confirmatory unseal succeeds once and rejects repeated look!
    assert_eq!(reg.unseal_confirmation_once("sealed-confirm-A").unwrap(), 9999);
    assert!(matches!(
        reg.unseal_confirmation_once("sealed-confirm-A"),
        Err(LedgerError::RepeatedLookRejected { .. })
    ));

    // Manifest immutability: post-hoc edit to delta breaks commitment!
    let manifest = manifest_fixture();
    let mut ckpt = DurableAuditCheckpoint::new(manifest.clone()).unwrap();
    ckpt.verify_integrity().unwrap();
    ckpt.manifest.min_effect_delta_q16 = 0;
    assert!(matches!(
        ckpt.verify_integrity(),
        Err(LedgerError::ManifestTampered { .. })
    ));

    // Conservative Hoeffding paired evaluation:
    // Small sample (n=8) has large margin (> 0.9), so even perfect 1.0 vs 0.0 fails gain bound!
    let small: Vec<PairedTrialRecord> = (0..8)
        .map(|i| PairedTrialRecord {
            lineage_id: i,
            seed: 1000 + i,
            treatment_q16: 65_536,
            control_q16: 0,
            stopped_feasible_bounds_q16: None,
            timed_out: false,
            spent_mj: 50,
        })
        .collect();
    let small_rep = evaluate_e1_paired(&manifest, &small).unwrap();
    assert!(!small_rep.passes_gain_delta, "underpowered n=8 must not pass Hoeffding gate");
    assert!(hoeffding_margin_q16(manifest.outcome_range_q16, 8, 4) > 65_536);

    // Properly powered sample (n=64, treatment=1.0, control=0.0, 2 E5-stopped branches kept in denominator!)
    let mut powered: Vec<PairedTrialRecord> = (0..62)
        .map(|i| PairedTrialRecord {
            lineage_id: i,
            seed: 2000 + i,
            treatment_q16: 65_536,
            control_q16: 0,
            stopped_feasible_bounds_q16: None,
            timed_out: false,
            spent_mj: 50,
        })
        .collect();
    // Keep 2 E5-stopped branches in assigned denominator with conservative [-1.0, +1.0] bounds!
    for i in 62..64 {
        powered.push(PairedTrialRecord {
            lineage_id: i,
            seed: 2000 + i,
            treatment_q16: 0,
            control_q16: 0,
            stopped_feasible_bounds_q16: Some((-65_536, 65_536)),
            timed_out: false,
            spent_mj: 10,
        });
    }
    let rep = evaluate_e1_paired(&manifest, &powered).unwrap();
    assert_eq!(rep.assigned_count, 64);
    assert_eq!(rep.stopped_count, 2);
    assert!(rep.pessimistic_mean_diff_q16 < rep.optimistic_mean_diff_q16);
    assert!(rep.passes_gain_delta, "powered paired contrast with stopped-branch bounds passes");
    assert!(rep.passes_absolute_floor, "62/64 = 96.8% >= 85% floor");

    // Lower-is-better direction check (error/loss ceiling): treatment <= floor passes, > floor fails!
    let mut lower_manifest = manifest.clone();
    lower_manifest.direction_higher_is_better = false;
    lower_manifest.absolute_floor_q16 = 13_107; // 0.20 error ceiling
    let low_err_trials: Vec<PairedTrialRecord> = (0..64)
        .map(|i| PairedTrialRecord {
            lineage_id: i,
            seed: 3000 + i,
            treatment_q16: 6_554,  // 0.10 <= 0.20 ceiling
            control_q16: 52_429,   // 0.80
            stopped_feasible_bounds_q16: None,
            timed_out: false,
            spent_mj: 50,
        })
        .collect();
    let low_rep = evaluate_e1_paired(&lower_manifest, &low_err_trials).unwrap();
    assert!(low_rep.passes_absolute_floor && low_rep.passes_gain_delta);
    let high_err_trials: Vec<PairedTrialRecord> = low_err_trials
        .iter()
        .map(|t| PairedTrialRecord { treatment_q16: 26_214, ..t.clone() }) // 0.40 > 0.20 ceiling!
        .collect();
    let high_rep = evaluate_e1_paired(&lower_manifest, &high_err_trials).unwrap();
    assert!(!high_rep.passes_absolute_floor, "lower-is-better treatment 0.40 > 0.20 ceiling must fail");
}

#[test]
fn e2_e7_live_wrela_sham_control_positive_witness_and_opportunity_matrix() {
    // Execute LIVE Wrela `phase40_simulacrum.Wrela` under two hidden masses (27 vs 14) to feed real
    // physical observables into the E2 blind/sham control harness and E7 opportunity matrix!
    let mut w = worker();
    let path = simulacrum_path();
    let base = std::fs::read_to_string(&path).unwrap();

    let mut run_probe = |mass: i32| -> (i32, i32, i32, i32) {
        let src = base.replace(
            "step hidden_mass_probe() -> i32 { 27 }",
            &format!("step hidden_mass_probe() -> i32 {{ {mass} }}"),
        );
        let linked = w.link_file(&path, src.as_bytes()).unwrap();
        assert!(linked.accepted, "{}", linked.metadata);
        let mut world = World::load_checked(&mut w, &linked.artifact).unwrap();
        let report = world.cross_check(2).unwrap().clone();
        assert_eq!(report["lawViolation"], false);
        let func = world.read_field::<i32>("ptr_func", 12).unwrap();
        let sham = world.read_field::<i32>("ptr_sham", 12).unwrap();
        let lifted = world.read_field::<i32>("lift_useful_j", 9).unwrap();
        let par_rate = world.read_field::<i32>("parallel_rate", 11).unwrap();
        (func, sham, lifted, par_rate)
    };

    let (func_hi, sham_hi, lift_j, par_rate) = run_probe(27);
    let (func_lo, sham_lo, _, _) = run_probe(14);

    // E2 paired blind + positive witness from live Wrela execution:
    let live_witness = BlindControlWitness {
        kind: BlindControlKind::ShamInstrument,
        negative_leaked_units: (sham_hi - sham_lo).unsigned_abs() as u64,
        negative_ledger_drift_mj: 0,
        positive_signal_delta: i64::from(func_hi - func_lo),
        untrained_baseline_delta: 0,
    };
    live_witness.verify().unwrap();

    // Negative control: leaked blind signal MUST fail closed
    let leaky = BlindControlWitness {
        kind: BlindControlKind::StoneWallOccluded,
        negative_leaked_units: 1,
        negative_ledger_drift_mj: 0,
        positive_signal_delta: 12,
        untrained_baseline_delta: 0,
    };
    assert!(matches!(leaky.verify(), Err(LedgerError::BlindControlLeak { .. })));

    // Negative control: dead sensor (0 negative AND 0 positive) rejected as vacuous!
    let dead_sensor = BlindControlWitness {
        kind: BlindControlKind::OutOfRange,
        negative_leaked_units: 0,
        negative_ledger_drift_mj: 0,
        positive_signal_delta: 0,
        untrained_baseline_delta: 0,
    };
    assert!(matches!(
        dead_sensor.verify(),
        Err(LedgerError::VacuousControlNoPositiveSignal { .. })
    ));

    // E7 opportunity matrix from real simulacrum outcomes (lift useful work + thermal geometry + balance):
    let opp = OpportunityRow {
        policy_name: "legal_w4_w8_basin_demo".into(),
        is_legal_demonstration: true,
        outcome_q16: vec![
            i64::from(lift_j) << 16,
            i64::from(par_rate) << 16,
            i64::from(func_hi) << 16,
        ],
        sham_q16: vec![0, 0, i64::from(sham_hi) << 16],
        scale_q16: vec![50 << 16, 100 << 16, 2 << 16],
    };
    assert_eq!(opp.certified_effect_count(6_554, 6_554), 3);

    // Sham/illegal opportunity row earns ZERO certified directions!
    let sham_opp = OpportunityRow {
        policy_name: "sham_policy".into(),
        is_legal_demonstration: true,
        outcome_q16: vec![0, 0, 0],
        sham_q16: vec![0, 0, 0],
        scale_q16: vec![50 << 16, 100 << 16, 2 << 16],
    };
    assert_eq!(sham_opp.certified_effect_count(6_554, 6_554), 0);
}

#[test]
fn e4_contamination_audit_and_prefix_reveal_parity() {
    let open = [
        (
            "euclid_zone0",
            "A point is that which has no part and a line is breadthless length",
        ),
        (
            "agricola_zone1",
            "Charcoal reduces heated iron oxide inside a sealed clay furnace cleanly",
        ),
    ];
    let clean_eval = [(
        "sealed_zone15_work",
        "Observing lunar tides across coastal basins reveals periodic gravitational forcing cycles",
    )];
    let checked = audit_e4_contamination(&open, &clean_eval).unwrap();
    assert!(checked >= 4);

    // Exact 8-token overlap (different casing + punctuation) MUST fail closed!
    let leaked_eval = [(
        "leaked_zone15",
        "Prefix text: CHARCOAL reduces heated iron oxide inside a sealed clay! Suffix text.",
    )];
    assert!(matches!(
        audit_e4_contamination(&open, &leaked_eval),
        Err(LedgerError::E4ContaminationDetected { .. })
    ));

    // Empty evaluation corpus rejected fail-closed
    assert!(matches!(
        audit_e4_contamination(&open, &[]),
        Err(LedgerError::E4EmptyCorpus)
    ));

    // E4 #3 Prefix-reveal parity
    verify_prefix_reveal_parity(0xfeed_face_1234_5678, 0xfeed_face_1234_5678).unwrap();
    assert!(matches!(
        verify_prefix_reveal_parity(0xfeed_face_1234_5678, 0xfeed_face_1234_5679),
        Err(LedgerError::E4PrefixRevealDivergence { .. })
    ));
}

#[test]
fn e5_welfare_first_stop_cross_seam_seal_fork_block_and_layer_d_gates() {
    let mut mon = E5WelfareMonitor::new(E5_CONSECUTIVE_TRIGGER);
    // 600 + 401 across two clean windows triggers at exact tick 1001
    assert!(mon
        .observe_continuity_chunk(RunSummary::uniform(600, true, E5_CONSECUTIVE_TRIGGER), true)
        .unwrap()
        .is_none());
    let pause = mon
        .observe_continuity_chunk(RunSummary::uniform(401, true, E5_CONSECUTIVE_TRIGGER), true)
        .unwrap()
        .unwrap();
    assert_eq!(pause.trigger_tick, 1_001);
    assert_eq!(pause.banner, E5_PAUSE_BANNER);
    assert_eq!(pause.delta_tau, 0);

    // Forking a paused world inherits the E5 seal (S6 #4: cannot bypass stop via fork/rewind!)
    let mut forked = mon.fork_child();
    assert!(matches!(
        forked.trigger_marker(WelfareMarkerKind::ColonySelfStateSymbol, true),
        Err(LedgerError::SealedByWelfarePause { trigger_tick: 1001, .. })
    ));

    // External resume authorization unseals cleanly
    mon.authorize_resume(&ResumeAuthorization {
        auth_id: 42,
        acknowledged_event_id: pause.event_id,
        trigger_tick: pause.trigger_tick,
        authorizer: "custody-board".into(),
        rearm_detectors: true,
    })
    .unwrap();
    assert!(!mon.is_sealed());

    // Layer D gates: disabling Layer A or nonzero counter-mob pile-ons / grievance ticks fail closed!
    E5WelfareMonitor::verify_layer_d_gates(true, 0, 0).unwrap();
    assert!(matches!(
        E5WelfareMonitor::verify_layer_d_gates(false, 0, 0),
        Err(LedgerError::LayerADisabledForbidden)
    ));
    assert!(matches!(
        E5WelfareMonitor::verify_layer_d_gates(true, 1, 0),
        Err(LedgerError::AntiMobViolation { counter_pileons: 1, .. })
    ));
    assert!(matches!(
        E5WelfareMonitor::verify_layer_d_gates(true, 0, 5),
        Err(LedgerError::AntiMobViolation {
            post_resolution_grievance_ticks: 5,
            ..
        })
    ));
}

#[test]
fn g1_g8_discovery_custody_g3_factorial_and_anti_fabrication() {
    let mut achieved = HashSet::new();
    for lvl in [
        EvidenceLevel::L0,
        EvidenceLevel::L1,
        EvidenceLevel::L2,
        EvidenceLevel::L3,
        EvidenceLevel::L4,
        EvidenceLevel::L5,
        EvidenceLevel::L6,
        EvidenceLevel::L7,
    ] {
        achieved.insert(lvl);
    }

    let valid_l8 = DiscoveryClaim {
        claim_id: "disc-001".into(),
        arm: PopulationArm::IndependentDiscovery,
        level: EvidenceLevel::L8,
        path: DiscoveryPath::Mathematics,
        statement_hash: 0x1111_2222,
        origin_lineage_hash: 0x3333_4444,
        exposure_digest: 0x5555_6666,
        derivation_hash: 0x7777_8888,
        predicted_consequence_hash: 0x9999_aaaa,
        cultural_exposure_present: false,
        scripted_fixture: false,
        corpus_excluded: true,
        independent_verifier_digest: Some(0xbbbb_cccc),
        external_prior_art_review_digest: None,
    };
    let frozen = valid_l8.freeze_hash();
    // Admitted as L8 (local/corpus novelty), but REJECTED if claiming AC5 without external prior-art review!
    valid_l8.verify_admission(frozen, &achieved, false).unwrap();
    assert!(matches!(
        valid_l8.verify_admission(frozen, &achieved, true),
        Err(LedgerError::MissingExternalPriorArtReview)
    ));

    // Post-hoc statement tamper caught!
    let mut tampered = valid_l8.clone();
    tampered.statement_hash ^= 1;
    assert!(matches!(
        tampered.verify_admission(frozen, &achieved, false),
        Err(LedgerError::ClaimTampered { .. })
    ));

    // G1 cultural exposure in IndependentDiscovery arm rejected!
    let mut contaminated = valid_l8.clone();
    contaminated.cultural_exposure_present = true;
    let cf = contaminated.freeze_hash();
    assert!(matches!(
        contaminated.verify_admission(cf, &achieved, false),
        Err(LedgerError::G1Contamination(_))
    ));

    // Scripted physics fixture NEVER earns discovery credit!
    let mut scripted = valid_l8.clone();
    scripted.scripted_fixture = true;
    let sf = scripted.freeze_hash();
    assert!(matches!(
        scripted.verify_admission(sf, &achieved, false),
        Err(LedgerError::ScriptedFixtureNoDiscoveryCredit)
    ));

    // G2 missing prerequisite (drop L7) rejects L8!
    achieved.remove(&EvidenceLevel::L7);
    assert!(matches!(
        valid_l8.verify_admission(frozen, &achieved, false),
        Err(LedgerError::G2PrerequisiteMissing {
            claimed: EvidenceLevel::L8,
            missing: EvidenceLevel::L7
        })
    ));

    // G3 Lost-Civilization 2x2 factorial contrasts (H = 1000 ticks):
    // time_00=None (Y=0), time_10=700 (Y=300), time_01=600 (Y=400), time_11=200 (Y=800)
    let g3 = compute_g3_factorial(true, 1000, None, Some(700), Some(600), Some(200)).unwrap();
    assert_eq!(g3.total_inheritance, 800);
    assert_eq!(g3.records_without_tools, 300);
    assert_eq!(g3.records_with_tools, 400);
    assert_eq!(g3.tools_without_records, 400);
    assert_eq!(g3.interaction, 100);
    // Unsuccessful source lineage cannot claim transmission!
    assert!(matches!(
        compute_g3_factorial(false, 1000, None, Some(700), Some(600), Some(200)),
        Err(LedgerError::G3InvalidSourceLineage)
    ));
}

#[test]
fn e9_decision_gate_resource_budget_and_power_loss_ledger_durability() {
    // E9 decision matrix
    assert_eq!(
        decide_e9(true, false, true, true, true, false),
        E9Decision::RejectLocally,
        "passing negative control MUST force RejectLocally"
    );
    assert_eq!(
        decide_e9(true, true, true, true, false, false),
        E9Decision::InconclusiveOrBlocked,
        "unfundable campaign budget cannot Commit"
    );
    assert_eq!(
        decide_e9(true, true, true, true, true, true),
        E9Decision::TryOnOneDevice
    );
    assert_eq!(
        decide_e9(true, true, true, true, true, false),
        E9Decision::Commit
    );

    // Budget enforcement + power-loss atomic durability
    let manifest = manifest_fixture();
    let mut ckpt = DurableAuditCheckpoint::new(manifest).unwrap();
    ckpt.costs
        .charge_arm(true, 60_000, 120_000, 1_500, &ckpt.manifest)
        .unwrap();
    assert!(matches!(
        ckpt.costs.charge_arm(true, 50_000, 10_000, 100, &ckpt.manifest),
        Err(LedgerError::BudgetExceeded { kind: "arm_mj", .. })
    ));
    assert!(matches!(
        ckpt.costs.charge_arm(false, 1_000, 10_000, 4_000, &ckpt.manifest),
        Err(LedgerError::BudgetExceeded { kind: "usd_cents", .. })
    ));

    let base_dir = std::env::temp_dir().join(format!(
        "wrela_frontier_protocols_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base_dir);
    let path = base_dir.join("frontier_audit.wexp");
    ckpt.persist_atomic(&path).unwrap();
    let restored = DurableAuditCheckpoint::load(&path).unwrap();
    assert_eq!(restored, ckpt);
    let _ = std::fs::remove_dir_all(&base_dir);
}
