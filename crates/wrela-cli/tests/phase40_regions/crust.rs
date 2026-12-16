//! Phase 40 §3.3.2: Stratified 6-mineral morton3d crust extraction, bounded
//! structural support collapse, deferred pending work, Rust/Wrela parity,
//! and mass/energy leak rejection across all six execution paths.
use super::*;
use wrela_flash::chunk_pager::{generate_mineral, morton3d_decode, morton3d_encode, Mineral};

const CRUST_FILE: &str = "phase40_crust.Wrela";

#[test]
fn stratified_crust_extraction_collapse_and_rust_parity() {
    let mut w = worker();
    let mut device = None;
    let path = entry(CRUST_FILE);
    let src = std::fs::read_to_string(&path).unwrap();
    let bytes = link(&mut w, &path, &src);

    // Seed matching `seed_lo = 0x1234_5678 = 305419896`, `seed_hi = 0x51a7_9c03 = 1369930755`.
    let seed: u64 = (1369930755u64 << 32) | 305419896u64;
    let m_base = morton3d_encode(1, 1, 1) as usize;
    let m_mid = morton3d_encode(1, 2, 1) as usize;
    let m_top = morton3d_encode(1, 3, 1) as usize;

    let mut checked_ticks = 0;
    let report = verify_tiled(&mut w, &bytes, 4, &mut device, |tick, world| {
        if tick == 0 {
            return Ok(());
        }
        checked_ticks += 1;
        let read = |f: &str, i: usize| world.read_field::<i32>(f, i);
        let mut total_mass = 0i64;
        let mut total_init_mass = 0i64;
        let mut total_energy = 0i64;
        let mut total_init_energy = 0i64;
        for m in 0..64usize {
            let (x, y, z) = morton3d_decode(m as u16);
            // Bit-for-bit parity between Wrela Geology__stratum3d and Rust chunk_pager::generate_mineral.
            let expected_seeded =
                generate_mineral(seed, i32::from(x), i32::from(y) + 1, i32::from(z)) as i32;
            assert_eq!(
                read("seeded", m)?,
                expected_seeded,
                "Wrela/Rust stratum3d mismatch at ({x},{y},{z})"
            );
            let k = Mineral::from_u8(read("mineral", m)? as u8).unwrap();
            total_mass += i64::from(k.mass_units()) + i64::from(read("frag_mass", m)?);
            total_init_mass += i64::from(read("initial_mass", m)?);
            total_energy += k.formation_energy_mj() as i64 + i64::from(read("frag_energy", m)?);
            total_init_energy += i64::from(read("initial_energy", m)?);
        }
        assert_eq!(total_mass, total_init_mass, "mass conservation at tick {tick}");
        assert_eq!(
            total_energy, total_init_energy,
            "energy conservation at tick {tick}"
        );
        // (1,1,1) mined at tick 1; (1,2,1) Clay had load 20+52=72 > cap 64 and collapsed;
        // (1,3,1) IronOxide has load 52 <= cap 224 and remains solid.
        assert_eq!(read("mined", m_base)?, 1);
        assert_eq!(read("mineral", m_base)?, Mineral::Air as i32);
        assert_eq!(read("frag_mass", m_base)?, 20);
        assert_eq!(read("frag_energy", m_base)?, 8);
        assert_eq!(read("collapsed", m_mid)?, 1);
        assert_eq!(read("mineral", m_mid)?, Mineral::Air as i32);
        assert_eq!(read("frag_mass", m_mid)?, 20);
        assert_eq!(read("frag_energy", m_mid)?, 8);
        assert_eq!(read("collapsed", m_top)?, 0);
        assert_eq!(read("mineral", m_top)?, Mineral::IronOxide as i32);
        // Causal pass-by-pass stress propagation: at tick 1, (1,2,1) was still solid
        // during support_eval so (1,3,1) had stress 0; after (1,2,1) collapses,
        // from tick 2 onward (1,3,1) sees Air below and carries stress 52 <= cap 224.
        assert_eq!(read("stress", m_top)?, if tick == 1 { 0 } else { 52 });
        assert_eq!(read("pending", m_mid)?, 0);
        Ok(())
    })
    .unwrap();

    assert_eq!(checked_ticks, 4);
    assert_eq!(report["lawViolation"], false);
    assert_eq!(report["hardwareExecuted"], true);
    assert_eq!(report["verified"].as_array().unwrap().len(), 6);

    // Non-blocking follow-up: also exercise `pillar_mode() == 0` mining the actual
    // seeded 6-mineral stratigraphy across all 6 execution paths!
    let seeded_src = src.replace("step pillar_mode() -> i32 { 1 }", "step pillar_mode() -> i32 { 0 }");
    assert_ne!(seeded_src, src);
    let seeded_bytes = link(&mut w, &path, &seeded_src);
    let seeded_m = generate_mineral(seed, 1, 2, 1);
    assert!(seeded_m.is_solid() && seeded_m != Mineral::Bedrock);
    let seeded_report = verify_tiled(&mut w, &seeded_bytes, 4, &mut device, |tick, world| {
        if tick == 0 {
            return Ok(());
        }
        assert_eq!(world.read_field::<i32>("mined", m_base)?, 1);
        assert_eq!(world.read_field::<i32>("mineral", m_base)?, Mineral::Air as i32);
        assert_eq!(
            world.read_field::<i32>("frag_mass", m_base)?,
            seeded_m.mass_units() as i32
        );
        assert_eq!(
            world.read_field::<i32>("frag_energy", m_base)?,
            seeded_m.formation_energy_mj() as i32
        );
        Ok(())
    })
    .unwrap();
    assert_eq!(seeded_report["lawViolation"], false);
    assert_eq!(seeded_report["hardwareExecuted"], true);
    assert_eq!(seeded_report["verified"].as_array().unwrap().len(), 6);
}

#[test]
fn crust_rejects_mass_leak_and_defers_when_fragment_slots_exhausted() {
    let mut w = worker();
    let mut device = None;
    let path = entry(CRUST_FILE);
    let original = std::fs::read_to_string(&path).unwrap();
    let m_base = morton3d_encode(1, 1, 1) as usize;
    let m_mid = morton3d_encode(1, 2, 1) as usize;

    // 1. Negative control: zero fragment capacity blocks extraction without losing mass.
    let no_slots = original.replace("step slot_budget() -> i32 { 1 }", "step slot_budget() -> i32 { 0 }");
    assert_ne!(no_slots, original);
    let bytes = link(&mut w, &path, &no_slots);
    let report = verify_tiled(&mut w, &bytes, 2, &mut device, |tick, world| {
        if tick == 1 {
            assert_eq!(world.read_field::<i32>("mined", m_base)?, 0);
            assert_eq!(world.read_field::<i32>("mineral", m_base)?, Mineral::Clay as i32);
            assert_eq!(world.read_field::<i32>("frag_mass", m_base)?, 0);
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(report["lawViolation"], false);
    assert_eq!(report["hardwareExecuted"], true);

    // 2. Deferred pending support: base (y==1) has a slot, mid (y==2) has 0 slots.
    // Base mines, mid becomes unstable (stress 72 > 64) and records pending == 1 without dropping mass!
    let deferred = original.replace(
        "if start { slot_budget() } else { frag_slots[v] }",
        "if start { if y == 1 { 1 } else { 0 } } else { frag_slots[v] }",
    );
    assert_ne!(deferred, original);
    let bytes = link(&mut w, &path, &deferred);
    let report = verify_tiled(&mut w, &bytes, 2, &mut device, |tick, world| {
        if tick == 1 {
            assert_eq!(world.read_field::<i32>("mined", m_base)?, 1);
            assert_eq!(world.read_field::<i32>("mineral", m_mid)?, Mineral::Clay as i32);
            assert_eq!(world.read_field::<i32>("stress", m_mid)?, 72);
            assert_eq!(world.read_field::<i32>("collapsed", m_mid)?, 0);
            assert_eq!(world.read_field::<i32>("pending", m_mid)?, 1);
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(report["lawViolation"], false);
    assert_eq!(report["hardwareExecuted"], true);

    // 3. Mass leak & energy leak mutants MUST fail closed at tick 1.
    for (needle, replacement, failed_law) in [
        (
            "store frag_mass[v] = frag_mass[v] + drop_mass;",
            "store frag_mass[v] = frag_mass[v];",
            "mass_closed",
        ),
        (
            "store frag_energy[v] = frag_energy[v] + drop_energy;",
            "store frag_energy[v] = frag_energy[v];",
            "energy_closed",
        ),
    ] {
        let mutated = original.replace(needle, replacement);
        assert_ne!(mutated, original);
        let bytes = link(&mut w, &path, &mutated);
        let bad = verify_tiled(&mut w, &bytes, 2, &mut device, |_, _| Ok(())).unwrap();
        assert_eq!(bad["lawViolation"], true, "{failed_law} must fail");
        assert_eq!(bad["lawMonitor"][failed_law]["firstFailedStep"], 1);
        assert_eq!(bad["hardwareExecuted"], true);
    }
}
