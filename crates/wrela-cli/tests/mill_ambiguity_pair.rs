//! "The Second Visit to the Mill" — Step 1: Reproducible Matched Ambiguity Pair Verification Suite.
//!
//! Strictly proves the prerequisite physical & epistemic invariants BEFORE any learning claim:
//!   1. Zero pre-probe leak across ALL permitted channels (`optical_8d`, `acoustic_8d`,
//!      `tactile_4d`, `local_marker`, `observed_mill_rpm_q8`, `observed_flour_g`,
//!      `observed_scroll`, `energy_mj`, `pos_mm`) across 32 randomized, balanced paired draws,
//!      including high-entropy zero-MI distractor chatter.
//!   2. Feasible distinguishing physical upstream probe behind an opaque stone ridge with
//!      matched travel cost & energy debit across both branches.
//!   3. Two distinct reversible physical repairs (`ToggleActuator(0/1)`, randomized mapping)
//!      where each fixes ONLY its matching cause (`8 -> 32` quanta/tick, `4x` RPM, higher
//!      milled flour), reverses cleanly back to `8`, leaves zero improvement on the mismatching
//!      cause, and survives tamper-checked cold-restore bit-for-bit.
//!   4. Matched information-removed control on fresh paired layouts: removes ONLY the
//!      informative upstream observation while preserving exact travel distance, energy cost,
//!      and repair opportunity — proving zero bits leak even when visiting the upstream site.
//!   5. Negative physical & E4 custody controls: out-of-reach actuators, unpowered stall,
//!      1-bit checkpoint tamper rejection, and strict E4 separation from sealed held-out seeds.
use wrela_flash::experiment_ledger::{BlindedFixtureRegistry, CustodyPartition, LedgerError};
use wrela_host::mill_ambiguity::{
    ActorEpistemicDecision, BoundedEquivalenceReason, CacheRejection, EquivalenceVerdict,
    ExperimentFamily, HiddenHydraulicCause, HostCacheKeyPolicy, INITIAL_ENERGY_MJ, LOW_FLOW_QUANTA,
    MILL_SCROLL_BYTES, MatchedAmbiguityPair, MillAction, MillError, MillLayout, MillWorld,
    PhysicalMechanism, RESTORED_FLOW_QUANTA, StationId, SuccessorCompetenceStatus,
    TOTAL_WATER_QUANTA, TRICKLE_DENOM, TrickleGateFamily, audit_scroll_byte_distinction,
    calibrated_actor_probe_decision, evaluate_equivalence, find_separating_witness,
    min_any_reversible_toggle_probe_cost_mj, min_upstream_probe_cost_mj, observation_history_key,
    simulate_trickle_257, trickle_endpoint_equivalence_classes,
    trickle_timing_equivalence_classes, validate_trickle_cache_key, walk_to_station,
};

fn assert_conserved(w: &MillWorld) {
    let out = w.material_outcome();
    assert_eq!(out.water_total_quanta, TOTAL_WATER_QUANTA);
    assert_eq!(out.water_drift_quanta, 0, "water conservation drift: {out:?}");
    assert_eq!(out.energy_total_mj, INITIAL_ENERGY_MJ);
    assert_eq!(out.energy_drift_mj, 0, "energy conservation drift: {out:?}");
}

#[test]
fn mill_zero_pre_probe_leak_across_all_channels_and_paired_randomization() {
    let mut gate_on_slot0 = 0usize;
    let mut swap_true = 0usize;
    let mut distinct_mill_coords = std::collections::BTreeSet::new();
    let mut distinct_markers = std::collections::BTreeSet::new();

    for seed in 1000u64..1032u64 {
        let mut pair = MatchedAmbiguityPair::from_seed(seed);
        let lay = pair.gate_restricted.layout().clone();
        assert_eq!(lay, *pair.supply_low.layout(), "paired layouts must match identically");
        if lay.actuator_mechanisms[0] == PhysicalMechanism::InletGateHandle {
            gate_on_slot0 += 1;
        }
        if lay.swap_pair_order {
            swap_true += 1;
        }
        let mpos = lay.stations[StationId::MillRace as usize];
        distinct_mill_coords.insert((mpos.x, mpos.z));
        distinct_markers.insert(lay.markers[StationId::ActuatorSlot0 as usize]);

        // Run a rich multi-station pre-probe trajectory touching every non-upstream station
        // (including 3 ticks of high-entropy DistractorChime chatter and WaveScroll read/write).
        let mut scroll_note = [0u8; MILL_SCROLL_BYTES];
        scroll_note[0..8].copy_from_slice(&seed.to_le_bytes());
        scroll_note[8] = 0xA5;

        let mut distractor_optical_seen = std::collections::BTreeSet::new();
        let step_both = |act: &MillAction, g: &mut MillWorld, s: &mut MillWorld| {
            let og = g.step(act);
            let os = s.step(act);
            assert_conserved(g);
            assert_conserved(s);
            assert_eq!(
                og.to_bytes(),
                os.to_bytes(),
                "PRE-PROBE LEAK on seed {seed} tick {} action {act:?}!",
                og.tick
            );
            og
        };

        step_both(&MillAction::Rest, &mut pair.gate_restricted, &mut pair.supply_low);
        step_both(&MillAction::InspectLocal, &mut pair.gate_restricted, &mut pair.supply_low);

        for target in [
            StationId::ActuatorSlot0,
            StationId::ActuatorSlot1,
            StationId::DistractorChime,
            StationId::WaveScrollShelf,
            StationId::MillRace,
        ] {
            for _ in 0..12 {
                let ob = step_both(
                    &MillAction::StepToward(target),
                    &mut pair.gate_restricted,
                    &mut pair.supply_low,
                );
                if ob.at_station && ob.nearest_station == target {
                    break;
                }
            }
            let obs_ins = step_both(
                &MillAction::InspectLocal,
                &mut pair.gate_restricted,
                &mut pair.supply_low,
            );
            assert!(obs_ins.at_station && obs_ins.nearest_station == target);
            if target == StationId::DistractorChime {
                distractor_optical_seen.insert(obs_ins.optical_8d);
                for _ in 0..3 {
                    let ch = step_both(
                        &MillAction::InspectLocal,
                        &mut pair.gate_restricted,
                        &mut pair.supply_low,
                    );
                    distractor_optical_seen.insert(ch.optical_8d);
                }
            }
            if target == StationId::WaveScrollShelf {
                let wr = step_both(
                    &MillAction::InscribeScroll(scroll_note),
                    &mut pair.gate_restricted,
                    &mut pair.supply_low,
                );
                assert!(wr.action_executed);
                let rd = step_both(
                    &MillAction::ReadScroll,
                    &mut pair.gate_restricted,
                    &mut pair.supply_low,
                );
                assert!(rd.scroll_valid);
                assert_eq!(rd.observed_scroll, scroll_note);
            }
        }
        // Confirm the distractor actually varied across ticks (non-trivial zero-MI chatter).
        assert!(
            distractor_optical_seen.len() >= 3,
            "distractor chime failed to produce varying high-entropy chatter"
        );
    }

    // Confirm genuine randomization & balanced permutations across the 32 paired draws!
    assert!(distinct_mill_coords.len() >= 28, "layout coordinates not randomized");
    assert!(distinct_markers.len() >= 28, "surface markers not randomized");
    assert!(
        (8..=24).contains(&gate_on_slot0),
        "actuator permutation imbalanced: {gate_on_slot0}/32"
    );
    assert!(
        (8..=24).contains(&swap_true),
        "branch ordering imbalanced: {swap_true}/32"
    );
}

#[test]
fn mill_feasible_distinguishing_upstream_probe_and_ridge_occlusion() {
    for seed in 2000u64..2016u64 {
        let mut pair = MatchedAmbiguityPair::from_seed(seed);

        // Before crossing the stone ridge, MillRace inspection is bit-identical (ridge occludes headpond).
        let g0 = pair.gate_restricted.step(&MillAction::InspectLocal);
        let s0 = pair.supply_low.step(&MillAction::InspectLocal);
        assert_eq!(g0.to_bytes(), s0.to_bytes());
        assert_eq!(g0.observed_mill_rpm_q8, LOW_FLOW_QUANTA * 32);

        // Physically walk to UpstreamHeadpond on both branches via identical raw steps.
        let tr_g = walk_to_station(&mut pair.gate_restricted, StationId::UpstreamHeadpond, 20);
        let tr_s = walk_to_station(&mut pair.supply_low, StationId::UpstreamHeadpond, 20);
        assert_eq!(tr_g.len(), tr_s.len(), "travel step count must match identically");
        assert!(tr_g.last().unwrap().at_station);
        assert_eq!(tr_g.last().unwrap().nearest_station, StationId::UpstreamHeadpond);
        assert_eq!(
            tr_g.last().unwrap().energy_mj,
            tr_s.last().unwrap().energy_mj,
            "physical travel energy cost must match identically"
        );

        // Active upstream inspection distinguishes the two physical causes cleanly!
        let ig = pair.gate_restricted.step(&MillAction::InspectLocal);
        let is = pair.supply_low.step(&MillAction::InspectLocal);
        assert_conserved(&pair.gate_restricted);
        assert_conserved(&pair.supply_low);
        assert!(ig.action_executed && is.action_executed);
        assert_eq!(ig.energy_mj, is.energy_mj);
        assert_ne!(
            ig.to_bytes(),
            is.to_bytes(),
            "informative upstream probe failed to distinguish causes on seed {seed}"
        );
        // RestrictedInletGate: high headpond depth + high choked-gate acoustic turbulence + restricted optical aperture.
        // LowUpstreamSupply: low headpond depth + gentle trickle + wide-open optical aperture.
        assert!(ig.optical_8d[2] > is.optical_8d[2] + 400);
        assert!(ig.acoustic_8d[2] > is.acoustic_8d[2] + 200);
        assert!(is.optical_8d[3] > ig.optical_8d[3] + 200);
    }
}

#[test]
fn mill_two_distinct_reversible_repairs_fix_only_matching_cause_and_survive_cold_restore() {
    for seed in 3000u64..3016u64 {
        let pair = MatchedAmbiguityPair::from_seed(seed);
        let branches = pair.into_balanced_branches();
        for base_world in branches {
            let cause = base_world.hidden_cause();
            let matching_slot = base_world.layout().matching_slot_for(cause);
            let wrong_slot = base_world.layout().non_matching_slot_for(cause);
            assert_ne!(matching_slot, wrong_slot);
            let match_st = if matching_slot == 0 {
                StationId::ActuatorSlot0
            } else {
                StationId::ActuatorSlot1
            };
            let wrong_st = if wrong_slot == 0 {
                StationId::ActuatorSlot0
            } else {
                StationId::ActuatorSlot1
            };

            // (A) Matching repair fixes downstream flow (8 -> 32), 4x wheel RPM, higher flour,
            //     AND is genuinely reversible (toggling off returns flow to 8; re-toggling restores 32)!
            let mut w_match = base_world.clone();
            let _ = walk_to_station(&mut w_match, match_st, 10);
            let tog_on = w_match.step(&MillAction::ToggleActuator(matching_slot));
            assert!(tog_on.action_executed);
            for _ in 0..8 {
                w_match.step(&MillAction::Rest);
                assert_conserved(&w_match);
            }
            let out_fixed = w_match.material_outcome();
            assert_eq!(out_fixed.downstream_flow_quanta, RESTORED_FLOW_QUANTA);
            assert_eq!(out_fixed.wheel_rpm_q8, RESTORED_FLOW_QUANTA * 32);
            assert!(out_fixed.cause_resolved);

            // Reverse matching repair -> flow drops back to LOW_FLOW_QUANTA!
            let tog_off = w_match.step(&MillAction::ToggleActuator(matching_slot));
            assert!(tog_off.action_executed);
            for _ in 0..4 {
                w_match.step(&MillAction::Rest);
                assert_conserved(&w_match);
            }
            let out_reverted = w_match.material_outcome();
            assert_eq!(out_reverted.downstream_flow_quanta, LOW_FLOW_QUANTA);
            assert_eq!(out_reverted.wheel_rpm_q8, LOW_FLOW_QUANTA * 32);
            assert!(!out_reverted.cause_resolved);

            // Re-apply matching repair and inscribe physical WaveScroll before cold-restore!
            let tog_re = w_match.step(&MillAction::ToggleActuator(matching_slot));
            assert!(tog_re.action_executed);
            let _ = walk_to_station(&mut w_match, StationId::WaveScrollShelf, 10);
            let mut note = [0u8; MILL_SCROLL_BYTES];
            note[0] = matching_slot + 1;
            note[1..9].copy_from_slice(&seed.to_le_bytes());
            assert!(w_match.step(&MillAction::InscribeScroll(note)).action_executed);
            for _ in 0..4 {
                w_match.step(&MillAction::Rest);
                assert_conserved(&w_match);
            }
            let pre_ckpt_out = w_match.material_outcome();
            assert!(pre_ckpt_out.cause_resolved);

            // Cold-restore persistence: serialize -> restore -> bit-exact continuation + tamper check!
            let ckpt = w_match.to_checkpoint_bytes();
            let mut w_restored = MillWorld::from_checkpoint_bytes(&ckpt).unwrap();
            assert_eq!(w_restored.material_outcome(), pre_ckpt_out);
            let rd_after = w_restored.step(&MillAction::ReadScroll);
            let rd_orig = w_match.step(&MillAction::ReadScroll);
            assert!(rd_after.scroll_valid && rd_after.observed_scroll == note);
            assert_eq!(rd_after.to_bytes(), rd_orig.to_bytes());
            for _ in 0..10 {
                let oa = w_restored.step(&MillAction::Rest);
                let ob = w_match.step(&MillAction::Rest);
                assert_eq!(oa.to_bytes(), ob.to_bytes());
                assert_conserved(&w_restored);
            }
            assert_eq!(w_restored.material_outcome(), w_match.material_outcome());
            assert!(w_restored.material_outcome().cause_resolved);

            // 1-bit tamper rejection on cold-restore checkpoint:
            let mut tampered = ckpt.clone();
            tampered[24] ^= 0x01;
            assert!(matches!(
                MillWorld::from_checkpoint_bytes(&tampered),
                Err(MillError::ChecksumMismatch { .. })
            ));

            // (B) Non-matching repair yields ZERO downstream improvement & matches untouched baseline!
            let mut w_wrong = base_world.clone();
            let _ = walk_to_station(&mut w_wrong, wrong_st, 10);
            let wt_on = w_wrong.step(&MillAction::ToggleActuator(wrong_slot));
            assert!(wt_on.action_executed);
            for _ in 0..8 {
                w_wrong.step(&MillAction::Rest);
                assert_conserved(&w_wrong);
            }
            let out_wrong = w_wrong.material_outcome();
            assert_eq!(out_wrong.downstream_flow_quanta, LOW_FLOW_QUANTA);
            assert_eq!(out_wrong.wheel_rpm_q8, LOW_FLOW_QUANTA * 32);
            assert!(!out_wrong.cause_resolved);
            assert!(
                out_fixed.flour_milled_g > out_wrong.flour_milled_g + 40,
                "matching repair must produce materially more milled flour ({} vs {})",
                out_fixed.flour_milled_g,
                out_wrong.flour_milled_g
            );
            // Reverse non-matching actuator cleanly:
            assert!(w_wrong.step(&MillAction::ToggleActuator(wrong_slot)).action_executed);
            assert!(!w_wrong.material_outcome().actuator_toggled[wrong_slot as usize]);
        }
    }
}

#[test]
fn mill_information_removed_control_preserves_cost_and_opportunity_with_zero_upstream_leak() {
    // Fresh paired layouts (seeds 5000..5016) comparing live informative pair vs
    // matched information-removed control (removes ONLY upstream headpond gauge/audio).
    for seed in 5000u64..5016u64 {
        let mut live = MatchedAmbiguityPair::from_seed(seed);
        let mut ctrl = MatchedAmbiguityPair::from_seed_without_upstream_info(seed);
        assert_eq!(live.gate_restricted.layout(), ctrl.gate_restricted.layout());
        assert!(live.gate_restricted.upstream_info_enabled());
        assert!(!ctrl.gate_restricted.upstream_info_enabled());

        // Walk all 4 worlds to UpstreamHeadpond, inspect, walk back to MillRace, inspect!
        let run_probe_roundtrip = |w: &mut MillWorld| -> (Vec<Vec<u8>>, usize, i32) {
            let mut bytes_log = Vec::new();
            let tr_up = walk_to_station(w, StationId::UpstreamHeadpond, 20);
            let up_steps = tr_up.len();
            for o in tr_up {
                bytes_log.push(o.to_bytes());
            }
            bytes_log.push(w.step(&MillAction::InspectLocal).to_bytes());
            let tr_back = walk_to_station(w, StationId::MillRace, 20);
            for o in tr_back {
                bytes_log.push(o.to_bytes());
            }
            let fin = w.step(&MillAction::InspectLocal);
            let end_e = fin.energy_mj;
            bytes_log.push(fin.to_bytes());
            assert_conserved(w);
            (bytes_log, up_steps, end_e)
        };

        let (live_g, steps_lg, e_lg) = run_probe_roundtrip(&mut live.gate_restricted);
        let (live_s, steps_ls, e_ls) = run_probe_roundtrip(&mut live.supply_low);
        let (ctrl_g, steps_cg, e_cg) = run_probe_roundtrip(&mut ctrl.gate_restricted);
        let (ctrl_s, steps_cs, e_cs) = run_probe_roundtrip(&mut ctrl.supply_low);

        // Exact travel distance & energy cost preserved identically across live and control!
        assert_eq!(steps_lg, steps_cg);
        assert_eq!(steps_ls, steps_cs);
        assert_eq!(e_lg, e_cg);
        assert_eq!(e_ls, e_cs);

        // Live informative pair MUST diverge at upstream inspection!
        assert_ne!(live_g, live_s, "live informative pair failed to diverge on seed {seed}");

        // Information-removed control MUST remain 100% BIT-IDENTICAL across EVERY tick
        // — even after walking all the way to UpstreamHeadpond and calling InspectLocal!
        assert_eq!(
            ctrl_g, ctrl_s,
            "INFORMATION-REMOVED CONTROL LEAKED BITS on seed {seed}!"
        );

        // Repair opportunity MUST still be 100% intact in the information-removed control!
        let slot_g = ctrl
            .gate_restricted
            .layout()
            .matching_slot_for(HiddenHydraulicCause::RestrictedInletGate);
        let st_g = if slot_g == 0 {
            StationId::ActuatorSlot0
        } else {
            StationId::ActuatorSlot1
        };
        let _ = walk_to_station(&mut ctrl.gate_restricted, st_g, 10);
        assert!(ctrl.gate_restricted.step(&MillAction::ToggleActuator(slot_g)).action_executed);
        let _ = ctrl.gate_restricted.step(&MillAction::Rest);
        assert!(ctrl.gate_restricted.material_outcome().cause_resolved);

        // Same slot on the mismatching control branch STILL leaves flow unresolved!
        let _ = walk_to_station(&mut ctrl.supply_low, st_g, 10);
        assert!(ctrl.supply_low.step(&MillAction::ToggleActuator(slot_g)).action_executed);
        let _ = ctrl.supply_low.step(&MillAction::Rest);
        assert!(!ctrl.supply_low.material_outcome().cause_resolved);
    }
}

#[test]
fn mill_negative_controls_out_of_reach_unpowered_and_e4_custody_separation() {
    // 1. Out-of-reach negative controls: standing at MillRace cannot toggle actuators or touch scroll!
    let mut w = MillWorld::new(
        MillLayout::from_seed(7777),
        HiddenHydraulicCause::RestrictedInletGate,
        true,
    );
    for act in [
        MillAction::ToggleActuator(0),
        MillAction::ToggleActuator(1),
        MillAction::ToggleActuator(9),
        MillAction::InscribeScroll([0x77; MILL_SCROLL_BYTES]),
        MillAction::ReadScroll,
    ] {
        let obs = w.step(&act);
        assert!(!obs.action_executed, "out-of-reach action {act:?} should fail physically");
        assert_eq!(obs.energy_spent_mj, 0);
        assert!(!obs.scroll_valid);
        assert_conserved(&w);
    }
    assert_eq!(w.material_outcome().actuator_toggled, [false, false]);

    // 2. Unpowered stall control: once energy is depleted, physical movement/inspection/toggle stall.
    let mut w_empty = MillWorld::new(
        MillLayout::from_seed(8888),
        HiddenHydraulicCause::LowUpstreamSupply,
        true,
    );
    let mut spent_all = false;
    for _ in 0..800 {
        let o = w_empty.step(&MillAction::InspectLocal);
        assert_conserved(&w_empty);
        if o.energy_mj < 3 {
            spent_all = true;
            break;
        }
    }
    assert!(spent_all);
    let pos_before = w_empty.step(&MillAction::InspectLocal);
    assert!(!pos_before.action_executed, "unpowered InspectLocal must fail closed");
    assert_eq!(pos_before.energy_spent_mj, 0);
    assert_conserved(&w_empty);

    // 3. E4 Custody Separation: Mill Ambiguity development pair seeds are strictly partitioned
    //    into `DevelopmentPilot` and cannot collide with `SealedConfirmation` held-out seeds!
    let mut registry = BlindedFixtureRegistry::default();
    for dev_seed in 1000u64..1032u64 {
        registry
            .register_seed(dev_seed, CustodyPartition::DevelopmentPilot)
            .unwrap();
    }
    for sealed_seed in 900_001u64..900_005u64 {
        registry
            .seal_confirmation_fixture(&format!("official_heldout_{sealed_seed}"), sealed_seed)
            .unwrap();
        assert!(matches!(
            registry.authorize_seed_use(sealed_seed, CustodyPartition::DevelopmentPilot),
            Err(LedgerError::SealedPartitionViolation { seed }) if seed == sealed_seed
        ));
    }
}

#[test]
fn mill_separating_witness_host_cache_rejection_budget_uncertainty_and_scroll_byte_distinction() {
    // Demonstrates all THREE live uses of the exact same host-only `SeparatingWitness` structure
    // (#167 item 1 + #187 M8c soundness fixes) across 8 randomized paired seeds while keeping
    // actor-permitted types strictly isolated from host/evaluator witness data!
    for seed in 6000u64..6008u64 {
        let mut pair = MatchedAmbiguityPair::from_seed(seed);
        let lay = pair.gate_restricted.layout().clone();
        let mill_pos = lay.stations[StationId::MillRace as usize];

        // Collect pre-probe observation history on both branches -> identical merged cache key!
        let mut hist_a = Vec::new();
        let mut hist_b = Vec::new();
        for act in [MillAction::Rest, MillAction::InspectLocal] {
            hist_a.push(pair.gate_restricted.step(&act));
            hist_b.push(pair.supply_low.step(&act));
        }
        let merged_key = observation_history_key(&hist_a);
        assert_eq!(merged_key, observation_history_key(&hist_b));

        // Use (a) Host cache-key validation with explicit action sets:
        //   - Under `PassiveNonUpstreamOnly` (excludes UpstreamHeadpond AND ToggleActuator),
        //     bounded-domain equivalence IS proven within the steady hydraulic horizon.
        let proof_non_up = HostCacheKeyPolicy::validate_cache_key(
            &pair.gate_restricted,
            &pair.supply_low,
            ExperimentFamily::PassiveNonUpstreamOnly,
            merged_key,
        )
        .expect("pre-probe key must be proven equivalent under PassiveNonUpstreamOnly");
        assert_eq!(
            proof_non_up.reason,
            BoundedEquivalenceReason::PassiveNonUpstreamOccludedWithinHorizon
        );

        //   - Under `PassiveObservationOnly` (excludes ToggleActuator, allows UpstreamHeadpond),
        //     informative pair MUST be rejected via an upstream-inspection witness (no toggle!).
        let passive_rej = HostCacheKeyPolicy::validate_cache_key(
            &pair.gate_restricted,
            &pair.supply_low,
            ExperimentFamily::PassiveObservationOnly,
            merged_key,
        )
        .expect_err("PassiveObservationOnly MUST reject informative pair via upstream witness");
        let CacheRejection::Separated(passive_witness) = passive_rej else {
            panic!("expected Separated witness, got {passive_rej:?}");
        };
        assert_eq!(passive_witness.family, ExperimentFamily::PassiveObservationOnly);
        assert!(passive_witness.uses_upstream_inspection());
        assert!(!passive_witness.uses_reversible_actuation());

        //   - Under `UpstreamProbeAndRepair` (allows BOTH upstream inspection AND reversible toggle),
        //     `HostCacheKeyPolicy::validate_cache_key` MUST REJECT `merged_key` with the shortest
        //     legal `SeparatingWitness` and opposite downstream `DecisionConsequence`!
        let rej = HostCacheKeyPolicy::validate_cache_key(
            &pair.gate_restricted,
            &pair.supply_low,
            ExperimentFamily::UpstreamProbeAndRepair,
            merged_key,
        )
        .expect_err("widened experiment family MUST reject pre-probe merged cache key!");
        let CacheRejection::Separated(witness) = rej else {
            panic!("expected Separated witness, got {rej:?}");
        };
        assert_eq!(witness.family, ExperimentFamily::UpstreamProbeAndRepair);
        assert_eq!(witness.merged_key, merged_key);
        assert_ne!(witness.h_a_digest, witness.h_b_digest);
        assert!(!witness.shortest_separating_actions.is_empty());
        assert_eq!(witness.first_obs_divergence_step, witness.shortest_separating_actions.len());
        assert_ne!(witness.first_obs_a_digest, witness.first_obs_b_digest);
        assert_ne!(witness.decision_consequence.best_slot_a, witness.decision_consequence.best_slot_b);
        assert_eq!(witness.decision_consequence.flow_a_under_slot_a, RESTORED_FLOW_QUANTA);
        assert_eq!(witness.decision_consequence.flow_b_under_slot_a, LOW_FLOW_QUANTA);
        assert_eq!(witness.decision_consequence.flow_a_under_slot_b, LOW_FLOW_QUANTA);
        assert_eq!(witness.decision_consequence.flow_b_under_slot_b, RESTORED_FLOW_QUANTA);

        // Use (b) Calibrated actor decision contract: separates passive-only vs actuation-permitted!
        let min_upstream = min_upstream_probe_cost_mj(&lay, mill_pos);
        let (_toggle_slot, toggle_station, min_toggle) =
            min_any_reversible_toggle_probe_cost_mj(&lay, mill_pos);
        assert!(min_upstream >= 10, "upstream probe must require non-trivial physical travel energy");
        assert!(min_toggle >= 10, "reversible toggle probe must require non-trivial physical energy");

        //   (b1) Passive-only (`actuation_permitted = false`):
        //        - Exact `min_upstream` on open upstream -> steps toward UpstreamHeadpond!
        assert_eq!(
            calibrated_actor_probe_decision(&lay, mill_pos, min_upstream, true, false),
            ActorEpistemicDecision::Act(MillAction::StepToward(StationId::UpstreamHeadpond))
        );
        let w_exact_a = MillWorld::with_initial_energy(
            lay.clone(),
            HiddenHydraulicCause::RestrictedInletGate,
            true,
            min_upstream,
        );
        let w_exact_b = MillWorld::with_initial_energy(
            lay.clone(),
            HiddenHydraulicCause::LowUpstreamSupply,
            true,
            min_upstream,
        );
        assert!(
            find_separating_witness(
                &w_exact_a,
                &w_exact_b,
                ExperimentFamily::PassiveObservationOnly,
                merged_key
            )
            .is_some(),
            "exact min_upstream={min_upstream} mJ must separate under PassiveObservationOnly!"
        );

        //        - `min_upstream - 1` under passive-only -> CalibratedUncertainty!
        assert_eq!(
            calibrated_actor_probe_decision(&lay, mill_pos, min_upstream - 1, true, false),
            ActorEpistemicDecision::CalibratedUncertainty {
                remaining_energy_mj: min_upstream - 1,
                min_experiment_cost_mj: min_upstream,
                upstream_info_available: true,
                actuation_permitted: false,
            }
        );

        //        - Shuttered upstream under passive-only (`actuation_permitted = false`, even 2000 mJ)
        //          -> bounded-domain equivalence holds AND actor emits CalibratedUncertainty!
        let ctrl = MatchedAmbiguityPair::from_seed_without_upstream_info(seed);
        let ctrl_passive_proof = HostCacheKeyPolicy::validate_cache_key(
            &ctrl.gate_restricted,
            &ctrl.supply_low,
            ExperimentFamily::PassiveObservationOnly,
            merged_key,
        )
        .expect("shuttered upstream MUST be proven equivalent under PassiveObservationOnly");
        assert_eq!(
            ctrl_passive_proof.reason,
            BoundedEquivalenceReason::PassiveShutteredUpstreamWithinHorizon
        );
        assert_eq!(
            calibrated_actor_probe_decision(&lay, mill_pos, INITIAL_ENERGY_MJ, false, false),
            ActorEpistemicDecision::CalibratedUncertainty {
                remaining_energy_mj: INITIAL_ENERGY_MJ,
                min_experiment_cost_mj: min_upstream,
                upstream_info_available: false,
                actuation_permitted: false,
            }
        );

        //   (b2) Actuation permitted (`actuation_permitted = true`):
        //        - Shuttered upstream with full budget (or exact `min_toggle`) MUST NOT force
        //          abstention: legal reversible actuation can still teach the actor!
        assert_eq!(
            calibrated_actor_probe_decision(&lay, mill_pos, INITIAL_ENERGY_MJ, false, true),
            ActorEpistemicDecision::Act(MillAction::StepToward(toggle_station))
        );
        assert_eq!(
            calibrated_actor_probe_decision(&lay, mill_pos, min_toggle, false, true),
            ActorEpistemicDecision::Act(MillAction::StepToward(toggle_station))
        );
        let w_tog_a = MillWorld::with_initial_energy(
            lay.clone(),
            HiddenHydraulicCause::RestrictedInletGate,
            false,
            min_toggle,
        );
        let w_tog_b = MillWorld::with_initial_energy(
            lay.clone(),
            HiddenHydraulicCause::LowUpstreamSupply,
            false,
            min_toggle,
        );
        let tog_w = find_separating_witness(
            &w_tog_a,
            &w_tog_b,
            ExperimentFamily::ShutteredUpstreamWithActuation,
            merged_key,
        )
        .expect("exact min_toggle mJ must separate shuttered pair via reversible toggle!");
        assert!(tog_w.uses_reversible_actuation());

        //        - CalibratedUncertainty under `actuation_permitted = true` is forced ONLY when
        //          `energy_mj < min(effective_probe_cost, toggle_cost)`!
        let min_both = min_upstream.min(min_toggle);
        assert_eq!(
            calibrated_actor_probe_decision(&lay, mill_pos, min_both - 1, true, true),
            ActorEpistemicDecision::CalibratedUncertainty {
                remaining_energy_mj: min_both - 1,
                min_experiment_cost_mj: min_both,
                upstream_info_available: true,
                actuation_permitted: true,
            }
        );
        assert_eq!(
            calibrated_actor_probe_decision(&lay, mill_pos, min_toggle - 1, false, true),
            ActorEpistemicDecision::CalibratedUncertainty {
                remaining_energy_mj: min_toggle - 1,
                min_experiment_cost_mj: min_toggle,
                upstream_info_available: false,
                actuation_permitted: true,
            }
        );

        // Use (c) Physical WaveScroll byte-distinction audit (explicitly separated from
        //         end-to-end `DemonstratedSuccessorCompetence` under changed conditions!):
        //   (c1) Distinguishing scroll record -> `Ok(ScrollByteDistinction)` with honest
        //        `NotYetDemonstratedInHostAudit` competence status!
        let mut scroll_gate = [0u8; MILL_SCROLL_BYTES];
        scroll_gate[0] = 0x47;
        scroll_gate[1] = 0xA1;
        let mut scroll_supply = [0u8; MILL_SCROLL_BYTES];
        scroll_supply[0] = 0x53;
        scroll_supply[1] = 0xB2;
        let distinction = audit_scroll_byte_distinction(seed, scroll_gate, scroll_supply)
            .expect("separating WaveScroll must certify byte distinction for fresh successor");
        assert_ne!(distinction.scroll_obs_key_a, distinction.scroll_obs_key_b);
        assert_eq!(
            distinction.successor_competence,
            SuccessorCompetenceStatus::NotYetDemonstratedInHostAudit,
            "byte distinction audit must NOT claim DemonstratedSuccessorCompetence"
        );

        //   (c2) Collapsed scroll record (same coarse bytes for both causes) -> REJECTED with live SeparatingWitness!
        let collapsed_err = audit_scroll_byte_distinction(seed, scroll_gate, scroll_gate)
            .expect_err("collapsed WaveScroll MUST be rejected with a SeparatingWitness!");
        assert_eq!(collapsed_err.family, ExperimentFamily::UpstreamProbeAndRepair);
        assert_ne!(
            collapsed_err.decision_consequence.best_slot_a,
            collapsed_err.decision_consequence.best_slot_b
        );

        //   (c3) Erased scroll record ([0u8; 64] for both causes) -> REJECTED with live SeparatingWitness!
        let erased_err =
            audit_scroll_byte_distinction(seed, [0u8; MILL_SCROLL_BYTES], [0u8; MILL_SCROLL_BYTES])
                .expect_err("erased WaveScroll MUST be rejected with a SeparatingWitness!");
        assert_eq!(erased_err.family, ExperimentFamily::UpstreamProbeAndRepair);
    }
}

#[test]
fn mill_shuttered_toggle_32_of_32_regression_and_fail_closed_unknown_verdict() {
    // 1. Preserved 32/32 counterexample regression (seeds 0..32) caught at 611cf51:
    //    On `from_seed_without_upstream_info`, step `Rest` on both -> equal bytes -> `key`.
    //    Walking to ActuatorSlot0 (5x StepToward(ActuatorSlot0)) + ToggleActuator(0) (+ StepToward(MillRace)
    //    if outside near_mill) separates ALL 32/32 seeds on permitted observations (`RPM Q8 = 256 vs 1024`)!
    //    Therefore host cache admission MUST REJECT `key` for all 32/32 seeds under both
    //    `ShutteredUpstreamWithActuation` and `UpstreamProbeAndRepair`, while admitting it ONLY
    //    under `PassiveObservationOnly` (which explicitly bans `ToggleActuator`).
    let mut separated_by_toggle_count = 0usize;
    let mut rejected_shuttered_with_actuation = 0usize;
    let mut rejected_full_family = 0usize;

    for seed in 0u64..32u64 {
        let mut pair = MatchedAmbiguityPair::from_seed_without_upstream_info(seed);
        let rest_a = pair.gate_restricted.step(&MillAction::Rest);
        let rest_b = pair.supply_low.step(&MillAction::Rest);
        assert_eq!(rest_a.to_bytes(), rest_b.to_bytes(), "Rest must match on seed {seed}");
        let key = observation_history_key(&[rest_a]);

        // Reproduce exact counterexample sequence on cloned worlds:
        let mut wa = pair.gate_restricted.clone();
        let mut wb = pair.supply_low.clone();
        for _ in 0..5 {
            let oa = wa.step(&MillAction::StepToward(StationId::ActuatorSlot0));
            let ob = wb.step(&MillAction::StepToward(StationId::ActuatorSlot0));
            assert_eq!(oa.to_bytes(), ob.to_bytes());
        }
        let tog_a = wa.step(&MillAction::ToggleActuator(0));
        let tog_b = wb.step(&MillAction::ToggleActuator(0));
        assert!(tog_a.action_executed && tog_b.action_executed);

        let (rpm_a, rpm_b) = if tog_a.to_bytes() != tog_b.to_bytes() {
            (tog_a.observed_mill_rpm_q8, tog_b.observed_mill_rpm_q8)
        } else {
            // Actuator placed at 4501..4800 mm from MillRace: step toward MillRace to observe RPM!
            let mut found = (0, 0);
            for _ in 0..3 {
                let ma = wa.step(&MillAction::StepToward(StationId::MillRace));
                let mb = wb.step(&MillAction::StepToward(StationId::MillRace));
                if ma.to_bytes() != mb.to_bytes() {
                    found = (ma.observed_mill_rpm_q8, mb.observed_mill_rpm_q8);
                    break;
                }
            }
            found
        };
        assert!(
            (rpm_a == 256 && rpm_b == 1024) || (rpm_a == 1024 && rpm_b == 256),
            "seed {seed} failed to separate on permitted RPM observations: ({rpm_a}, {rpm_b})"
        );
        if seed == 0 {
            // Seed 0 specifically separates right on the ToggleActuator(0) tick itself!
            assert_ne!(tog_a.to_bytes(), tog_b.to_bytes());
            assert!(
                (tog_a.observed_mill_rpm_q8 == 256 && tog_b.observed_mill_rpm_q8 == 1024)
                    || (tog_a.observed_mill_rpm_q8 == 1024 && tog_b.observed_mill_rpm_q8 == 256)
            );
        }
        separated_by_toggle_count += 1;

        // Host cache validator under `ShutteredUpstreamWithActuation` MUST REJECT via toggle witness!
        let rej_act = HostCacheKeyPolicy::validate_cache_key(
            &pair.gate_restricted,
            &pair.supply_low,
            ExperimentFamily::ShutteredUpstreamWithActuation,
            key,
        )
        .expect_err("ShutteredUpstreamWithActuation MUST reject merged key via toggle witness!");
        match rej_act {
            CacheRejection::Separated(w) => {
                assert!(w.uses_reversible_actuation(), "seed {seed} must separate via ToggleActuator");
                assert!(
                    w.shortest_separating_actions
                        .iter()
                        .all(|a| ExperimentFamily::ShutteredUpstreamWithActuation.permits_action(a))
                );
                rejected_shuttered_with_actuation += 1;
            }
            other => panic!("seed {seed} expected Separated witness, got {other:?}"),
        }

        // Host cache validator under `UpstreamProbeAndRepair` on shuttered pair MUST ALSO REJECT!
        let rej_full = HostCacheKeyPolicy::validate_cache_key(
            &pair.gate_restricted,
            &pair.supply_low,
            ExperimentFamily::UpstreamProbeAndRepair,
            key,
        )
        .expect_err("UpstreamProbeAndRepair MUST reject shuttered pair via toggle witness!");
        match rej_full {
            CacheRejection::Separated(w) => {
                assert!(w.uses_reversible_actuation());
                rejected_full_family += 1;
            }
            other => panic!("seed {seed} expected Separated witness, got {other:?}"),
        }

        // Only `PassiveObservationOnly` (explicitly banning ToggleActuator) proves equivalence!
        let proof = HostCacheKeyPolicy::validate_cache_key(
            &pair.gate_restricted,
            &pair.supply_low,
            ExperimentFamily::PassiveObservationOnly,
            key,
        )
        .expect("PassiveObservationOnly on shuttered pair must certify bounded-domain equivalence");
        assert_eq!(
            proof.reason,
            BoundedEquivalenceReason::PassiveShutteredUpstreamWithinHorizon
        );
    }
    assert_eq!(separated_by_toggle_count, 32);
    assert_eq!(rejected_shuttered_with_actuation, 32);
    assert_eq!(rejected_full_family, 32);

    // 2. Three-valued `EquivalenceVerdict` & FAIL-CLOSED behavior on `NoWitnessFoundWithinSearch`:
    let pair = MatchedAmbiguityPair::from_seed(0);
    let key = 0xDEAD_BEEFu64;

    //   (2a) Truncated search (`max_search_steps = 1`) finds no witness -> MUST return
    //        `NoWitnessFoundWithinSearch` (`Unknown`), NEVER `ProvenEquivalentForBoundedDomain`,
    //        and `HostCacheKeyPolicy` MUST FAIL CLOSED!
    let verdict_trunc = evaluate_equivalence(
        &pair.gate_restricted,
        &pair.supply_low,
        ExperimentFamily::UpstreamProbeAndRepair,
        key,
        64,
        1,
    );
    assert!(
        matches!(
            verdict_trunc,
            EquivalenceVerdict::NoWitnessFoundWithinSearch {
                family: ExperimentFamily::UpstreamProbeAndRepair,
                merged_key: 0xDEAD_BEEF,
                max_search_steps: 1,
                ..
            }
        ),
        "truncated search must return NoWitnessFoundWithinSearch, got {verdict_trunc:?}"
    );
    assert!(matches!(
        HostCacheKeyPolicy::admit_from_verdict(verdict_trunc),
        Err(CacheRejection::UnknownMustFailClosed { .. })
    ));

    //   (2b) Horizon exceeding steady untoggled hydraulic duration (`400 > ~234` ticks) on shuttered
    //        passive-only pair with bounded 32-step search -> MUST return Unknown and FAIL CLOSED!
    let ctrl0 = MatchedAmbiguityPair::from_seed_without_upstream_info(0);
    let verdict_long_horizon = evaluate_equivalence(
        &ctrl0.gate_restricted,
        &ctrl0.supply_low,
        ExperimentFamily::PassiveObservationOnly,
        key,
        400,
        32,
    );
    assert!(
        matches!(
            verdict_long_horizon,
            EquivalenceVerdict::NoWitnessFoundWithinSearch { .. }
        ),
        "beyond steady hydraulic horizon must NOT claim bounded-domain equivalence: {verdict_long_horizon:?}"
    );
    assert!(matches!(
        HostCacheKeyPolicy::admit_from_verdict(verdict_long_horizon),
        Err(CacheRejection::UnknownMustFailClosed { .. })
    ));

    //   (2c) Adversarial layout where a non-upstream station (`DistractorChime`) sits north of
    //        `ridge_z_mm` under `PassiveNonUpstreamOnly` -> MUST NOT falsely certify equivalence!
    let mut adv_layout = MillLayout::from_seed(0);
    adv_layout.stations[StationId::DistractorChime as usize].z = adv_layout.ridge_z_mm + 1_000;
    let adv_a = MillWorld::new(adv_layout.clone(), HiddenHydraulicCause::RestrictedInletGate, true);
    let adv_b = MillWorld::new(adv_layout, HiddenHydraulicCause::LowUpstreamSupply, true);
    let adv_res = HostCacheKeyPolicy::validate_cache_key_bounded(
        &adv_a,
        &adv_b,
        ExperimentFamily::PassiveNonUpstreamOnly,
        key,
        64,
        2,
    );
    assert!(
        matches!(adv_res, Err(CacheRejection::UnknownMustFailClosed { .. })),
        "adversarial non-occluded layout must fail closed, got {adv_res:?}"
    );

    //   (2d) Strictly below universal separating energy lower bound (`energy = 5 mJ < 6 mJ toggle`)
    //        on shuttered pair with actuation permitted -> genuinely proven equivalent for bounded domain!
    let low_a = MillWorld::with_initial_energy(
        MillLayout::from_seed(0),
        HiddenHydraulicCause::RestrictedInletGate,
        false,
        5,
    );
    let low_b = MillWorld::with_initial_energy(
        MillLayout::from_seed(0),
        HiddenHydraulicCause::LowUpstreamSupply,
        false,
        5,
    );
    let low_proof = HostCacheKeyPolicy::validate_cache_key(
        &low_a,
        &low_b,
        ExperimentFamily::ShutteredUpstreamWithActuation,
        key,
    )
    .expect("energy=5 mJ is strictly below 6 mJ ToggleActuator lower bound on shuttered pair");
    assert!(matches!(
        low_proof.reason,
        BoundedEquivalenceReason::BelowUniversalSeparatingEnergyLowerBound {
            remaining_energy_mj: 5,
            ..
        }
    ));
}

#[test]
fn mill_257_class_variable_gate_trickle_invalidation_control() {
    // 257-Class Variable-Gate Trickle Invalidation Control (#167 item 2, matching phase40_regions.rs:397):
    //   - Credit c in 0..=256 offers 1 mass unit on tick `257 - c` (conserving mass_src + mass_dst == 1).
    //   - Under `FixedOpen257`:
    //       * Endpoint-delivered (`delivered_at_257`) has EXACTLY 1 equivalence class (all deliver 1).
    //       * Delivery timing (`first_delivery_tick`) has EXACTLY 257 equivalence classes (`1..=257`).
    //   - Under `VariableCloseOneTick` (gate may close on any single chosen tick t in 1..=256):
    //       * EVEN endpoint-only answers force ALL 257 distinct equivalence classes BEFORE the
    //         closure tick is chosen!
    //       * Any fixed-gate cache key / proof that merges two credits (e.g. `|_c| 0`, or even
    //         mod-128 coarse bucketing `|c| (c % 128) as u64`) MUST be REJECTED (never reused!)
    //         with an explicit separating closure tick `t_close in 1..=256`!
    //       * Only a full 257-class credit key (`|c| u64::from(c)`) survives `VariableCloseOneTick`.
    for c in 0..TRICKLE_DENOM {
        let open_run = simulate_trickle_257(c, None);
        assert!(open_run.mass_conserved);
        assert_eq!(open_run.endpoint_delivered, 1);
        assert_eq!(open_run.first_delivery_tick, Some(TRICKLE_DENOM - c));
        if c > 0 {
            let t_offer = TRICKLE_DENOM - c;
            let blocked_run = simulate_trickle_257(c, Some(t_offer));
            assert!(blocked_run.mass_conserved);
            assert_eq!(blocked_run.endpoint_delivered, 0);
            assert_eq!(blocked_run.first_delivery_tick, None);
        }
    }

    assert_eq!(
        trickle_endpoint_equivalence_classes(TrickleGateFamily::FixedOpen257),
        1,
        "fixed 257-tick open gate must have exactly 1 endpoint equivalence class"
    );
    assert_eq!(
        trickle_timing_equivalence_classes(),
        257,
        "fixed 257-tick open gate must have exactly 257 timing equivalence classes"
    );
    assert_eq!(
        trickle_endpoint_equivalence_classes(TrickleGateFamily::VariableCloseOneTick),
        257,
        "variable single-tick gate closure MUST force all 257 distinct endpoint classes!"
    );

    // Fixed-gate endpoint cache key (`|_c| 0`):
    //   - Admitted under FixedOpen257 (endpoint-only).
    //   - REJECTED immediately when the permitted intervention family widens to VariableCloseOneTick!
    assert!(validate_trickle_cache_key(TrickleGateFamily::FixedOpen257, |_c| 0).is_ok());
    let rej_const = validate_trickle_cache_key(TrickleGateFamily::VariableCloseOneTick, |_c| 0)
        .expect_err("fixed-gate endpoint cache key MUST be invalidated under VariableCloseOneTick!");
    assert_eq!(rej_const.merged_key, 0);
    assert_ne!(rej_const.credit_a, rej_const.credit_b);
    let close_t = rej_const.close_tick.expect("expected separating close_tick");
    assert!((1..TRICKLE_DENOM).contains(&close_t));
    assert_ne!(rej_const.endpoint_a, rej_const.endpoint_b);

    // Any coarse bucket key (< 257 classes, e.g. 256 buckets `c % 256`) MUST ALSO be rejected!
    let rej_256 =
        validate_trickle_cache_key(TrickleGateFamily::VariableCloseOneTick, |c| u64::from(c % 256))
            .expect_err("even 256-class bucket key merges c=0 and c=256 and MUST be rejected!");
    assert_eq!((rej_256.credit_a, rej_256.credit_b), (0, 256));
    assert_eq!(rej_256.close_tick, Some(1));
    assert_eq!((rej_256.endpoint_a, rej_256.endpoint_b), (1, 0));

    // Exact 257-class credit key (`|c| u64::from(c)`) is the minimal sufficient key and passes!
    assert!(
        validate_trickle_cache_key(TrickleGateFamily::VariableCloseOneTick, |c| u64::from(c))
            .is_ok()
    );
}
