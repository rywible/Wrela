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
    HiddenHydraulicCause, INITIAL_ENERGY_MJ, LOW_FLOW_QUANTA, MILL_SCROLL_BYTES,
    MatchedAmbiguityPair, MillAction, MillError, MillLayout, MillWorld, PhysicalMechanism,
    RESTORED_FLOW_QUANTA, StationId, TOTAL_WATER_QUANTA, walk_to_station,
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
