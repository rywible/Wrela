//! Phase 44 M3 (§7.6 Bit-Sliced Execution + AC7 Spatial OS / Home World & Alternate Histories).
//!
//! Tests:
//! 1. `bitslice64_bit_exact_parity_and_negative_mutation_controls`
//! 2. `bitslice64_honest_cold_warm_throughput_vs_scalar`
//! 3. `spatial_os_home_lookback_cow_branch_diff_and_return_home_invariance`
//! 4. `spatial_os_control_state_outside_rewind_e5_stop_revocation_and_power_loss`
//! 5. `spatial_os_pi5_ram_flash_envelope_and_negative_overflows`

use std::collections::BTreeMap;
use wrela_host::archipelago::SharedBasePages;
use wrela_host::bitslice_exec::{
    run_membrane_parity_benchmark, run_ternary_parity_benchmark, BitSlice64, BitSliceError,
    Hv4kPlane, TritPlane64,
};
use wrela_host::spatial_os::{
    DeskDocument, DualSuperblock, HomeWorldSession, PhysicalIntent, Pi5ResourceEnvelope,
    SpatialOsError, PI5_MAX_ACTIVE_RAM_BYTES, PI5_MIN_HEADROOM_BYTES,
};

// ============================================================================
// 1. §7.6 Bit-Sliced 64-Lane Parity & Negative Mutation Controls
// ============================================================================

#[test]
fn bitslice64_bit_exact_parity_and_negative_mutation_controls() {
    // 1. Signed ternary 64-lane parity across all 27 (a, b, c) combinations repeated.
    let mut a = [0i8; 64];
    let mut b = [0i8; 64];
    let mut c = [0i8; 64];
    for i in 0..64 {
        a[i] = ((i % 3) as i8) - 1;
        b[i] = (((i / 3) % 3) as i8) - 1;
        c[i] = (((i / 9) % 3) as i8) - 1;
    }
    let pa = TritPlane64::pack(&a).unwrap();
    let pb = TritPlane64::pack(&b).unwrap();
    let pc = TritPlane64::pack(&c).unwrap();
    let pmul = pa.mul(pb).unpack();
    let padd = pa.sat_add(pb).unpack();
    let pmaj = TritPlane64::majority3(pa, pb, pc).unpack();
    let mut dot_ref = 0i32;
    for i in 0..64 {
        assert_eq!(pmul[i], a[i] * b[i]);
        assert_eq!(padd[i], (a[i] + b[i]).clamp(-1, 1));
        let sum = a[i] + b[i] + c[i];
        assert_eq!(pmaj[i], sum.signum());
        dot_ref += (a[i] as i32) * (b[i] as i32);
    }
    assert_eq!(pa.dot_sum_i32(pb), dot_ref);

    // 2. Signed 16-bit bit-sliced arithmetic across i16::MIN/MAX extrema & carry chains.
    let extrema = [-32768, -32767, -1025, -1, 0, 1, 1024, 32766, 32767];
    let mut x = [0i32; 64];
    let mut y = [0i32; 64];
    for i in 0..64 {
        x[i] = extrema[i % extrema.len()];
        y[i] = extrema[(i * 7 + 2) % extrema.len()];
    }
    let bx = BitSlice64::<16>::pack_i32(&x);
    let by = BitSlice64::<16>::pack_i32(&y);
    let add_w = bx.add_wrapping(by).unpack_i32();
    let sub_w = bx.sub_wrapping(by).unpack_i32();
    let add_s = bx.add_saturating(by).unpack_i32();
    let lt = bx.lt_signed(by);
    let clamped = bx
        .clamp_signed(BitSlice64::<16>::splat(-500), BitSlice64::<16>::splat(500))
        .unpack_i32();
    for i in 0..64 {
        let xi = x[i] as i16;
        let yi = y[i] as i16;
        assert_eq!(add_w[i], xi.wrapping_add(yi) as i32);
        assert_eq!(sub_w[i], xi.wrapping_sub(yi) as i32);
        assert_eq!(add_s[i], xi.saturating_add(yi) as i32);
        assert_eq!(((lt >> i) & 1) == 1, xi < yi);
        assert_eq!(clamped[i], x[i].clamp(-500, 500));
    }

    // 3. Hv4kPlane exactness.
    let mut h1 = Hv4kPlane::default();
    let mut h2 = Hv4kPlane::default();
    for w in 0..64 {
        h1.words[w] = 0x5555_5555_5555_5555u64.rotate_left(w as u32);
        h2.words[w] = 0x3333_3333_3333_3333u64.rotate_right(w as u32);
    }
    assert_eq!(h1.bind(&h2).bind(&h2), h1);
    assert_eq!(Hv4kPlane::bundle_majority3(&h1, &h1, &h2), h1);

    // 4. Negative mutation controls:
    //    (a) Corrupted ternary plane (pos & neg != 0) rejected fail-closed!
    assert!(matches!(
        TritPlane64::from_raw(0x0001_0001, 0x0000_0001),
        Err(BitSliceError::CorruptedTritPlane { overlap_mask: 1 })
    ));
    //    (b) Dropped carry-bit mutation diverges visibly from exact bit-sliced addition!
    let mut broken_no_carry = [0u64; 16];
    for bit in 0..16 {
        broken_no_carry[bit] = bx.planes[bit] ^ by.planes[bit]; // XOR without carry!
    }
    let broken_out = BitSlice64::<16> {
        planes: broken_no_carry,
    }
    .unpack_i32();
    assert_ne!(
        broken_out, add_w,
        "dropped-carry adder mutation MUST visibly diverge from exact BitSlice64"
    );
}

// ============================================================================
// 2. §7.6 Honest Cold vs Warm Bit-Sliced Throughput Benchmark
// ============================================================================

#[test]
fn bitslice64_honest_cold_warm_throughput_vs_scalar() {
    let n_lanes = 4_096usize; // 64 groups of 64 lanes

    // 1. Signed Ternary 64-lane cortical update (exact §7.6 target workload, matched Vec<i8> output):
    let a: Vec<i8> = (0..n_lanes).map(|i| ((i % 3) as i8) - 1).collect();
    let b: Vec<i8> = (0..n_lanes).map(|i| (((i / 3) % 3) as i8) - 1).collect();
    let c: Vec<i8> = (0..n_lanes).map(|i| (((i / 9) % 3) as i8) - 1).collect();
    let wt: Vec<i8> = (0..n_lanes).map(|i| (((i * 7 + 1) % 3) as i8) - 1).collect();

    let (_, trit_cold) = run_ternary_parity_benchmark(&a, &b, &c, &wt, 1).unwrap();
    let (trit_out, trit_warm) = run_ternary_parity_benchmark(&a, &b, &c, &wt, 200).unwrap();
    assert_eq!(trit_out.len(), n_lanes);
    println!(
        "[PHASE44-TRIT64-COLD-1T] lanes={} scalar_ns={} pack_ns={} compute_ns={} unpack_ns={} total_ns={} cold_speedup={}.{:02}x",
        trit_cold.num_lanes,
        trit_cold.scalar_ns,
        trit_cold.pack_ns,
        trit_cold.compute_ns,
        trit_cold.unpack_ns,
        trit_cold.total_bitsliced_ns,
        trit_cold.cold_speedup_x100 / 100,
        trit_cold.cold_speedup_x100 % 100
    );
    println!(
        "[PHASE44-TRIT64-WARM-200T] lanes={} scalar_ns={} pack_ns={} compute_ns={} unpack_ns={} total_ns={} total_speedup={}.{:02}x warm_compute_speedup={}.{:02}x",
        trit_warm.num_lanes,
        trit_warm.scalar_ns,
        trit_warm.pack_ns,
        trit_warm.compute_ns,
        trit_warm.unpack_ns,
        trit_warm.total_bitsliced_ns,
        trit_warm.cold_speedup_x100 / 100,
        trit_warm.cold_speedup_x100 % 100,
        trit_warm.warm_speedup_x100 / 100,
        trit_warm.warm_speedup_x100 % 100
    );
    assert!(
        trit_warm.warm_speedup_x100 > 500,
        "expected warm TritPlane64 cortical speedup > 5.0x on 4,096 lanes, got {}.{:02}x",
        trit_warm.warm_speedup_x100 / 100,
        trit_warm.warm_speedup_x100 % 100
    );

    // 2. 12-bit ripple-carry BitSlice64<12> membrane workload (matched Vec<i32> output):
    //    Honestly reports full ripple-carry + saturation + transpose cost!
    let init: Vec<i32> = (0..n_lanes)
        .map(|i| ((i as i32 * 53) % 4096) - 2048)
        .collect();
    let w: Vec<i8> = (0..n_lanes).map(|i| ((i % 3) as i8) - 1).collect();
    let u: Vec<i8> = (0..n_lanes).map(|i| (((i / 3) % 3) as i8) - 1).collect();
    let bias: Vec<i32> = (0..n_lanes).map(|i| ((i as i32) % 7) - 3).collect();

    let (_, cold_rep) = run_membrane_parity_benchmark(&init, &w, &u, &bias, 1).unwrap();
    let (warm_out, warm_rep) = run_membrane_parity_benchmark(&init, &w, &u, &bias, 200).unwrap();
    assert_eq!(warm_out.len(), n_lanes);

    println!(
        "[PHASE44-BITSLICE12-COLD-1T] lanes={} scalar_ns={} pack_ns={} compute_ns={} unpack_ns={} total_ns={} cold_speedup={}.{:02}x",
        cold_rep.num_lanes,
        cold_rep.scalar_ns,
        cold_rep.pack_ns,
        cold_rep.compute_ns,
        cold_rep.unpack_ns,
        cold_rep.total_bitsliced_ns,
        cold_rep.cold_speedup_x100 / 100,
        cold_rep.cold_speedup_x100 % 100
    );
    println!(
        "[PHASE44-BITSLICE12-WARM-200T] lanes={} scalar_ns={} pack_ns={} compute_ns={} unpack_ns={} total_ns={} total_speedup={}.{:02}x warm_compute_speedup={}.{:02}x",
        warm_rep.num_lanes,
        warm_rep.scalar_ns,
        warm_rep.pack_ns,
        warm_rep.compute_ns,
        warm_rep.unpack_ns,
        warm_rep.total_bitsliced_ns,
        warm_rep.cold_speedup_x100 / 100,
        warm_rep.cold_speedup_x100 % 100,
        warm_rep.warm_speedup_x100 / 100,
        warm_rep.warm_speedup_x100 % 100
    );
}

// ============================================================================
// 3. AC7 Spatial OS: Home World, Look-Back, O(delta) CoW Branching & Return Home
// ============================================================================

#[test]
fn spatial_os_home_lookback_cow_branch_diff_and_return_home_invariance() {
    let base = SharedBasePages::new(16, 64, |p, w| (p * 10 + w) as i32);
    let mut residents = BTreeMap::new();
    residents.insert(1, vec![100, 200]);
    residents.insert(2, vec![300, 400]);

    let mut session = HomeWorldSession::new(base, residents);

    // Advance Home 20 ticks with physical intents and a Sovereign Desk document.
    for t in 0..20u64 {
        let intent = Some(PhysicalIntent {
            page: (t % 4) as usize,
            offset: (t % 8) as usize,
            delta_value: 3,
            resident_stimulus: 2,
        });
        let doc = if t == 5 {
            Some(DeskDocument {
                title: "northlight_notes".to_string(),
                body: "Initial field observations at Fold Valley.".to_string(),
                caret_pos: 18,
                shared_with: vec![], // Private by default!
            })
        } else {
            None
        };
        session.step_branch("home", intent, doc).unwrap();
    }

    let home_head_before = session.branches["home"].clone();
    let home_phys_before = home_head_before.physics_hash(16, 64);

    // Presentation-only UI churn + Look-Back scrubbing across ticks 0..20 MUST NOT
    // perturb Home physics or resident minds (History.Sufficient)!
    session.set_presentation_camera([449, 422, 285, -140, 711, -711]);
    session.set_blueprint_mode(true);
    session.edit_private_unsent_draft("secret_diary", "Never enters resident packets.");
    for t in [0, 5, 10, 15, 20] {
        let view = session.look_back("home", t, &[(0, 0), (1, 1)]).unwrap();
        assert_eq!(view.tick, t);
        assert!(view.blueprint_reading_mode);
        assert_eq!(view.visible_docs.contains(&"northlight_notes".to_string()), t >= 6);
    }
    assert_eq!(
        session.branches["home"], home_head_before,
        "look_back or presentation UI churn mutated Home!"
    );
    assert_eq!(session.branches["home"].physics_hash(16, 64), home_phys_before);

    // Fork an O(delta) CoW alternate history at tick 10!
    let lca = session.branch_here("home", 10, "alt_river_dam").unwrap();
    assert_eq!(session.active_branch, "alt_river_dam");
    assert_eq!(session.branches["alt_river_dam"].tick, 10);
    assert_eq!(session.branches["alt_river_dam"].fork_lca_node_id, Some(lca));

    // Apply a DIFFERENT physical intervention on the alternate branch for 5 ticks!
    for _ in 0..5 {
        session
            .step_branch(
                "alt_river_dam",
                Some(PhysicalIntent {
                    page: 7,
                    offset: 3,
                    delta_value: 50,
                    resident_stimulus: 11,
                }),
                Some(DeskDocument {
                    title: "dam_blueprint".to_string(),
                    body: "Counterfactual weir height +2m.".to_string(),
                    caret_pos: 5,
                    shared_with: vec![],
                }),
            )
            .unwrap();
    }

    // Side-by-side branch diff MUST pinpoint exact divergence tick 10 and changed words/docs!
    let diff = session.diff_branches("home", "alt_river_dam").unwrap();
    assert_eq!(diff.divergence_tick, 10);
    assert_eq!(diff.lca_node_id, lca);
    assert!(diff.world_word_diffs.iter().any(|&(p, o, _, vb)| p == 7 && o == 3 && vb == 73 + 250));
    assert!(diff.doc_diffs.contains(&"dam_blueprint".to_string()));
    assert!(!diff.resident_diffs.is_empty());

    // Return Home: pauses child with PAUSED (Δτ = 0) and leaves Home 100% untouched!
    let receipt = session.return_home().unwrap();
    assert_eq!(receipt.paused_child_branch.as_deref(), Some("alt_river_dam"));
    assert!(receipt.child_paused_delta_tau_zero);
    assert!(session.branches["alt_river_dam"].paused_delta_tau_zero);
    assert_eq!(receipt.home_tick, 20);
    assert_eq!(receipt.home_physics_hash, home_phys_before);
    assert_eq!(session.branches["home"], home_head_before);
    assert!(!session.branches["home"].desk_docs.contains_key("dam_blueprint"));

    // Close office -> PAUSED (Δτ = 0), reopen adds ZERO simulated ticks!
    let paused_tick = session.close_office_pause().unwrap();
    assert!(session.branches["home"].paused_delta_tau_zero);
    let resumed_tick = session.reopen_office_resume().unwrap();
    assert_eq!(paused_tick, resumed_tick);
    assert_eq!(session.branches["home"].physics_hash(16, 64), home_phys_before);
}

// ============================================================================
// 4. Control State Outside Rewind: E5 Stop Seal, Present-Day Revocation & Crash Safety
// ============================================================================

#[test]
fn spatial_os_control_state_outside_rewind_e5_stop_revocation_and_power_loss() {
    let base = SharedBasePages::new(8, 32, |_, _| 0);
    let mut residents = BTreeMap::new();
    residents.insert(1, vec![10]);
    let mut session = HomeWorldSession::new(base, residents);

    // Tick 1: create private doc -> resident 1 denied by default (AC7 Trust)!
    session
        .step_branch(
            "home",
            None,
            Some(DeskDocument {
                title: "essay_draft".to_string(),
                body: "Private draft v1".to_string(),
                caret_pos: 0,
                shared_with: vec![],
            }),
        )
        .unwrap();
    assert!(matches!(
        session.check_resident_doc_access("home", 1, 1, "essay_draft"),
        Err(SpatialOsError::AccessDenied { resident_id: 1, .. })
    ));

    // Explicitly share with resident 1, advance to tick 2 -> resident 1 can read at tick 2!
    session.share_desk_doc("home", "essay_draft", 1).unwrap();
    session
        .step_branch(
            "home",
            None,
            Some(DeskDocument {
                title: "essay_draft".to_string(),
                body: "Shared revision v2".to_string(),
                caret_pos: 4,
                shared_with: vec![1],
            }),
        )
        .unwrap();
    assert_eq!(
        session.check_resident_doc_access("home", 2, 1, "essay_draft").unwrap(),
        "Shared revision v2"
    );

    // Revoke access in the present -> S6 §4 guarantees historical tick 2 ALSO rejects!
    session.revoke_desk_access(1, "essay_draft");
    assert!(matches!(
        session.check_resident_doc_access("home", 2, 1, "essay_draft"),
        Err(SpatialOsError::PermissionRevoked { resident_id: 1, .. })
    ));

    // Trigger mandatory E5 stop at tick 2 -> even forking from earlier tick 0 CANNOT bypass it!
    session.trigger_e5_stop("e5_marker_triggered");
    assert!(matches!(
        session.step_branch("home", None, None),
        Err(SpatialOsError::E5StopSealed { stop_tick: 2, .. })
    ));
    session.branch_here("home", 0, "bypass_attempt").unwrap();
    assert!(matches!(
        session.step_branch("bypass_attempt", None, None),
        Err(SpatialOsError::E5StopSealed { stop_tick: 2, .. })
    ));

    // Explicit external resume authorization lifts the seal cleanly.
    session.authorize_external_e5_resume();
    assert_eq!(session.step_branch("bypass_attempt", None, None).unwrap(), 1);

    // ACID Ping-Pong DualSuperblock torn-write power-loss recovery!
    let mut sb = DualSuperblock::init(0xAAAA, 1, 1);
    sb.commit_flip(0xBBBB, 2, 1).unwrap();
    sb.commit_flip(0xCCCC, 3, 2).unwrap();
    assert_eq!(sb.recover_highest_valid().unwrap().gen_seq, 3);
    // Simulate power loss tearing Slot 0 (gen 3): cleanly recovers Slot 1 (gen 2)!
    sb.slots[0].wal_head ^= 0xFF;
    let recovered = sb.recover_highest_valid().unwrap();
    assert_eq!(recovered.gen_seq, 2);
    assert_eq!(recovered.root_hash, 0xBBBB);
}

// ============================================================================
// 5. Pi 5 Hardware Envelope Validation (1 GB RAM / 32 GB Flash / <= 2 MB Seed)
// ============================================================================

#[test]
fn spatial_os_pi5_ram_flash_envelope_and_negative_overflows() {
    let nominal = Pi5ResourceEnvelope::nominal_northlight();
    let report = nominal.validate().unwrap();
    assert!(report.active_ram_bytes <= PI5_MAX_ACTIVE_RAM_BYTES);
    assert!(report.free_headroom_bytes >= PI5_MIN_HEADROOM_BYTES);
    println!(
        "[PHASE44-PI5-ENVELOPE] active_ram={} MiB free_headroom={} MiB flash={} GiB seed_bundle={} KB",
        report.active_ram_bytes / (1024 * 1024),
        report.free_headroom_bytes / (1024 * 1024),
        report.flash_used_bytes / (1024 * 1024 * 1024),
        report.seed_bundle_bytes / 1024
    );

    // Negative controls: reject > 300 MB active RAM, > 32 GB flash, > 2 MB SeedBundle!
    let mut bad_ram = nominal;
    bad_ram.active_world_bytes = 200 * 1024 * 1024;
    assert!(matches!(
        bad_ram.validate(),
        Err(SpatialOsError::Pi5BudgetExceeded { resource: "active_ram", .. })
    ));

    let mut bad_flash = nominal;
    bad_flash.flash_used_bytes = 33 * 1024 * 1024 * 1024;
    assert!(matches!(
        bad_flash.validate(),
        Err(SpatialOsError::Pi5BudgetExceeded { resource: "flash_microsd", .. })
    ));

    let mut bad_seed = nominal;
    bad_seed.seed_bundle_bytes = 2 * 1024 * 1024 + 1;
    assert!(matches!(
        bad_seed.validate(),
        Err(SpatialOsError::Pi5BudgetExceeded { resource: "seed_bundle", .. })
    ));
}
