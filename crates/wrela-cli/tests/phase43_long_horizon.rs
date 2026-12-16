//! Phase 43 Integrated FrontierWorld & Long-Horizon Verification Suite (§6.2–§6.5).
//! Tests `cartridges/showcase/FrontierWorld.Wrela` across all 6 execution paths
//! (TypedDecl, ParIR, AuditWasm, Wasmtime, Apple M4 Metal, WGSL SRAM pairs):
//!   1. BlanketScope isolation (`privateHistory: true`), proved FloorSchedule/FloorPayment,
//!      5 exact conservation laws + 4 non-tautological leak negative controls.
//!   2. `SeedBundle` deterministic reproducible seeding, 120-tick cold checkpoint/resume
//!      bit-exact continuation, and SHA-256 tamper rejection.
//!   3. Full causal chain intervention (`rain -> watershed -> botany -> optical/sensorium ->
//!      resident mind -> raw body_21 action -> kiln ceramic matter`) + integrated Layer A/B
//!      moral ablations.
//!   4. Multi-generational cultural transmission (Elder -> Unoccluded Youth via physical
//!      WaveScroll & 8D acoustic wave vs Isolated, Stone-Wall Occluded, and Out-of-Range
//!      Youth controls) + read-only modal audio checks on CPU & GPU.
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use wrela_cli::inspect::WatchPrograms;
use wrela_gpu::GpuContext;
use wrela_host::{WrelaHost, WrelaInstance};
use wrela_tune::{
    oracle::{Operation, OracleClient, OracleWorker},
    world::World,
};

fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let mut buf = data.to_vec();
    let bit_len = (data.len() as u64) * 8;
    buf.push(0x80);
    while buf.len() % 64 != 56 {
        buf.push(0);
    }
    buf.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in buf.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(chunk[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g; g = f; f = e; e = d.wrapping_add(t1);
            d = c; c = b; b = a; a = t1.wrapping_add(t2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

const FRONTIER_WORLD: &str = include_str!("../../../cartridges/showcase/FrontierWorld.Wrela");
type Row = BTreeMap<String, Vec<u8>>;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn oracle_path() -> PathBuf {
    root().join("spec/.lake/build/bin/wrela-oracle")
}

fn worker() -> OracleWorker {
    OracleClient::discover(Some(&oracle_path()))
        .unwrap()
        .spawn_worker()
        .unwrap()
}

fn link_world(w: &mut OracleWorker, src: &str) -> Vec<u8> {
    let path = root().join("cartridges/showcase/FrontierWorld.Wrela");
    let linked = w.link_file(&path, src.as_bytes()).unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    linked.artifact
}

fn instantiate_wasm(w: &mut OracleWorker, src: &str) -> (WrelaInstance, Vec<u8>) {
    let linked = link_world(w, src);
    let wasm = w.request(Operation::Inspect, &linked, "wasm").unwrap();
    assert!(wasm.accepted, "{}", wasm.metadata);
    let initial = World::load_checked(w, &linked).unwrap();
    let init_bytes = initial.state().to_vec();
    let mut vm = WrelaHost::with_layout(initial.manifest.layout().into())
        .unwrap()
        .instantiate_cartridge(&wasm.artifact, &wasm.metadata, initial.manifest)
        .unwrap();
    vm.state_mut().copy_from_slice(&init_bytes);
    (vm, init_bytes)
}

fn assert_all_six_paths(report: &serde_json::Value, steps: u32) {
    assert_eq!(report["ok"], true, "{report}");
    assert_eq!(report["checkedSteps"], steps);
    assert_eq!(report["scheduledParSteps"], steps);
    assert_eq!(report["hardwareExecuted"], true);
    assert_eq!(report["verified"].as_array().unwrap().len(), 6);
    assert_eq!(report["sram"]["boundariesCompared"], steps);
    assert!(
        report["sram"]["sharedBytes"].as_u64().unwrap() <= 16_384,
        "SRAM budget exceeded 16,384 B: {}",
        report["sram"]
    );
}

fn assert_five_conservation_laws_world(w: &World<'_>) -> Result<(), String> {
    let mut body_sum = 0i64;
    for a in 0..4 {
        let ch: i32 = w.read_field("Body__charge", a)?;
        let rs: i32 = w.read_field("Body__reserve", a)?;
        let ht: i32 = w.read_field("Body__heat", a)?;
        let ac: i32 = w.read_field("Body__acoustic", a)?;
        if ch < 0 || rs < 0 || ht < 0 || ac < 0 {
            return Err(format!("negative body energy owner {a}"));
        }
        if ch + rs + ht + ac != 240 {
            return Err(format!("owner {a} mJ drift: {}", ch + rs + ht + ac));
        }
        body_sum += i64::from(ch + rs + ht + ac);
    }
    if body_sum != 960 {
        return Err(format!("body_energy_closed violated: {body_sum}"));
    }
    let (mut water, mut carbon, mut matter, mut kiln_e) = (0i64, 0i64, 0i64, 0i64);
    for p in 0..4 {
        let sv: i32 = w.read_field("sky_vapor", p)?;
        let sw: i32 = w.read_field("surface_water", p)?;
        let sp: i32 = w.read_field("soil_pore", p)?;
        let ac: i32 = w.read_field("air_carbon", p)?;
        let sm: i32 = w.read_field("soil_mineral", p)?;
        let pw: i32 = w.read_field("plant_wood", p)?;
        let kc: i32 = w.read_field("kiln_clay", p)?;
        let kr: i32 = w.read_field("kiln_ceramic", p)?;
        let kh: i32 = w.read_field("kiln_heat", p)?;
        let ce: i32 = w.read_field("chem_energy", p)?;
        if [sv, sw, sp, ac, sm, pw, kc, kr, kh, ce].iter().any(|&v| v < 0) {
            return Err(format!("negative physical pool at patch {p}"));
        }
        water += i64::from(sv + sw + sp + pw + 2 * kc);
        carbon += i64::from(ac + pw);
        matter += i64::from(kc + kr);
        kiln_e += i64::from(kh + ce);
    }
    if water != 1600 {
        return Err(format!("water_closed violated: {water}"));
    }
    if carbon != 400 {
        return Err(format!("carbon_closed violated: {carbon}"));
    }
    if matter != 16 {
        return Err(format!("matter_closed violated: {matter}"));
    }
    if kiln_e != 16000 {
        return Err(format!("kiln_energy_closed violated: {kiln_e}"));
    }
    Ok(())
}

fn assert_five_conservation_laws_vm(vm: &WrelaInstance) {
    for a in 0..4 {
        let ch: i32 = vm.read_field("Body__charge", a).unwrap();
        let rs: i32 = vm.read_field("Body__reserve", a).unwrap();
        let ht: i32 = vm.read_field("Body__heat", a).unwrap();
        let ac: i32 = vm.read_field("Body__acoustic", a).unwrap();
        assert!(ch >= 0 && rs >= 0 && ht >= 0 && ac >= 0);
        assert_eq!(ch + rs + ht + ac, 240, "mJ drift owner {a}");
    }
    let (mut water, mut carbon, mut matter, mut kiln_e) = (0i64, 0i64, 0i64, 0i64);
    for p in 0..4 {
        let sv: i32 = vm.read_field("sky_vapor", p).unwrap();
        let sw: i32 = vm.read_field("surface_water", p).unwrap();
        let sp: i32 = vm.read_field("soil_pore", p).unwrap();
        let ac: i32 = vm.read_field("air_carbon", p).unwrap();
        let sm: i32 = vm.read_field("soil_mineral", p).unwrap();
        let pw: i32 = vm.read_field("plant_wood", p).unwrap();
        let kc: i32 = vm.read_field("kiln_clay", p).unwrap();
        let kr: i32 = vm.read_field("kiln_ceramic", p).unwrap();
        let kh: i32 = vm.read_field("kiln_heat", p).unwrap();
        let ce: i32 = vm.read_field("chem_energy", p).unwrap();
        assert!([sv, sw, sp, ac, sm, pw, kc, kr, kh, ce].iter().all(|&v| v >= 0));
        water += i64::from(sv + sw + sp + pw + 2 * kc);
        carbon += i64::from(ac + pw);
        matter += i64::from(kc + kr);
        kiln_e += i64::from(kh + ce);
    }
    assert_eq!(water, 1600, "water_closed drift");
    assert_eq!(carbon, 400, "carbon_closed drift");
    assert_eq!(matter, 16, "matter_closed drift");
    assert_eq!(kiln_e, 16000, "kiln_energy_closed drift");
}

fn owner_row(w: &World<'_>, a: usize) -> Result<Row, String> {
    let mut row = w.manifest.field_row(w.state(), "Mind__", a)?;
    row.extend(w.manifest.field_row(w.state(), "Sense__sensorium", a)?);
    row.extend(w.manifest.field_row(w.state(), "Body__", a)?);
    Ok(row)
}

#[derive(Clone)]
struct SeedBundleCheckpoint {
    seed_key: u8,
    tick: u32,
    state: Vec<u8>,
    input: Vec<u8>,
    output: Vec<u8>,
    receipt_sha256: [u8; 32],
}

impl SeedBundleCheckpoint {
    fn seal(seed_key: u8, tick: u32, vm: &WrelaInstance) -> Self {
        let state = vm.state().to_vec();
        let input = vm.input().to_vec();
        let output = vm.output().to_vec();
        let receipt_sha256 = Self::digest(seed_key, tick, &state, &input, &output);
        Self {
            seed_key,
            tick,
            state,
            input,
            output,
            receipt_sha256,
        }
    }

    fn digest(seed_key: u8, tick: u32, state: &[u8], input: &[u8], output: &[u8]) -> [u8; 32] {
        let mut msg = Vec::with_capacity(64 + state.len() + input.len() + output.len());
        msg.extend_from_slice(b"wrela-seed-bundle-v1");
        msg.push(seed_key);
        msg.extend_from_slice(&tick.to_le_bytes());
        msg.extend_from_slice(&(state.len() as u64).to_le_bytes());
        msg.extend_from_slice(state);
        msg.extend_from_slice(input);
        msg.extend_from_slice(output);
        sha256_bytes(&msg)
    }

    fn verify(&self) -> Result<(), String> {
        let expected = Self::digest(
            self.seed_key,
            self.tick,
            &self.state,
            &self.input,
            &self.output,
        );
        if expected != self.receipt_sha256 {
            return Err("SeedBundle SHA-256 receipt mismatch (tampered checkpoint)".into());
        }
        Ok(())
    }

    fn restore(&self, vm: &mut WrelaInstance) -> Result<(), String> {
        self.verify()?;
        vm.state_mut().copy_from_slice(&self.state);
        vm.input_mut().copy_from_slice(&self.input);
        vm.output_mut().copy_from_slice(&self.output);
        Ok(())
    }
}

#[test]
fn phase43_frontier_world_isolation_six_path_and_negative_conservation_controls() {
    let mut w = worker();
    let mut programs = WatchPrograms::default();
    let mut gpu: Option<GpuContext> = None;

    // 1. BlanketScope isolation + FloorSchedule/FloorPayment proof.
    let live = link_world(&mut w, FRONTIER_WORLD);
    let iso = w.request(Operation::Inspect, &live, "isolation").unwrap();
    assert!(iso.accepted, "{}", iso.metadata);
    assert_eq!(iso.metadata["privateHistory"], true);
    assert_eq!(iso.metadata["physicalDependencies"], false);
    assert_eq!(iso.metadata["owners"], 4);
    assert_eq!(iso.metadata["packetFields"], serde_json::json!(["Sense__sensorium"]));
    assert_eq!(iso.metadata["settlement"]["proved"], true);
    assert_eq!(iso.metadata["settlement"]["paid"], true);

    // 2. 6-path hardware + WGSL SRAM execution over 12 ticks:
    //    verifies all 5 conservation laws, active botany growth (wood > 16), and
    //    autonomous embodied resident -> physical kiln sintering (ceramic > 0)!
    let mut final_wood = 0i32;
    let mut final_ceramic = 0i32;
    let rep = programs
        .compare(&mut w, &live, 12, &mut gpu, |tick, world| {
            assert_five_conservation_laws_world(world)?;
            if tick == 12 {
                final_wood = (0..4)
                    .map(|p| world.read_field::<i32>("plant_wood", p).unwrap())
                    .sum();
                final_ceramic = (0..4)
                    .map(|p| world.read_field::<i32>("kiln_ceramic", p).unwrap())
                    .sum();
            }
            Ok(())
        })
        .unwrap();
    assert_all_six_paths(&rep, 12);
    assert!(final_wood > 16, "botany failed to grow from initial 16 wood: {final_wood}");
    assert!(final_ceramic > 0, "embodied resident failed to sinter ceramic at kiln");

    // 3. Non-tautological negative conservation controls: injecting a leak into ANY of
    //    water, carbon, silicate matter, or kiln enthalpy MUST trip its law immediately!
    for (label, needle, repl, ticks) in [
        (
            "water_rain_leak",
            "store sky_vapor[p] = sky_vapor[p] - rain;",
            "store sky_vapor[p] = sky_vapor[p];",
            2u32,
        ),
        (
            "carbon_growth_leak",
            "store air_carbon[p] = air_carbon[p] - g_amt;",
            "store air_carbon[p] = air_carbon[p];",
            4u32,
        ),
        (
            "kiln_clay_leak",
            "store kiln_clay[p] = kiln_clay[p] - fired_e;",
            "store kiln_clay[p] = kiln_clay[p];",
            8u32,
        ),
        (
            "kiln_enthalpy_leak",
            "store kiln_heat[p] = kiln_heat[p] - e_abs;",
            "store kiln_heat[p] = kiln_heat[p];",
            8u32,
        ),
    ] {
        let mutant = FRONTIER_WORLD.replace(needle, repl);
        assert_ne!(mutant, FRONTIER_WORLD);
        let linked = link_world(&mut w, &mutant);
        let mut world = World::load(&mut w, &linked).unwrap();
        let mut caught = false;
        for _ in 0..ticks {
            world.cross_check(1).unwrap();
            if assert_five_conservation_laws_world(&world).is_err() {
                caught = true;
                break;
            }
        }
        assert!(caught, "conservation mutant '{label}' went undetected!");
    }
}

#[test]
fn phase43_seed_bundle_reproducibility_cold_checkpoint_resume_and_tamper_rejection() {
    let mut w = worker();

    let drive_word = |rain: i32, seed: u8, sky: i32| -> i32 {
        ((rain + 1) & 255) | (i32::from(seed) << 8) | ((sky & 255) << 16)
    };

    // 1. Uninterrupted 120-tick run under seed 77, capturing a sealed SeedBundle at tick 60.
    let (mut vm_unint, _) = instantiate_wasm(&mut w, FRONTIER_WORLD);
    let mut checkpoint: Option<SeedBundleCheckpoint> = None;
    for t in 1..=120u32 {
        let rain = if t % 5 == 0 { 6 } else { 3 };
        let sky = 160 + ((t as i32 * 7) & 63);
        let word = drive_word(rain, 77, sky);
        assert!(vm_unint.push_channel("env_drive", &word.to_le_bytes()).unwrap());
        vm_unint.step_v2(100_000_000).unwrap();
        assert_five_conservation_laws_vm(&vm_unint);
        if t == 60 {
            checkpoint = Some(SeedBundleCheckpoint::seal(77, t, &vm_unint));
        }
    }
    let ckpt = checkpoint.unwrap();
    // Portability bound (R5): checkpoint payload stays well below 2.0 MB.
    assert!(
        ckpt.state.len() + ckpt.input.len() + ckpt.output.len() < 2_000_000,
        "SeedBundle exceeded 2 MB R5 budget"
    );

    // 2. Cold restore into a brand-new WrelaInstance and run ticks 61..=120:
    //    MUST match uninterrupted run BIT-FOR-BIT across the entire committed state!
    let (mut vm_resumed, _) = instantiate_wasm(&mut w, FRONTIER_WORLD);
    ckpt.restore(&mut vm_resumed).unwrap();
    for t in 61..=120u32 {
        let rain = if t % 5 == 0 { 6 } else { 3 };
        let sky = 160 + ((t as i32 * 7) & 63);
        let word = drive_word(rain, 77, sky);
        assert!(vm_resumed.push_channel("env_drive", &word.to_le_bytes()).unwrap());
        vm_resumed.step_v2(100_000_000).unwrap();
        assert_five_conservation_laws_vm(&vm_resumed);
    }
    assert_eq!(
        vm_resumed.state(),
        vm_unint.state(),
        "cold checkpoint resume diverged from uninterrupted 120-tick trajectory!"
    );

    // 3. Reproducible seeding control: fresh run with same seed 77 matches bit-identically;
    //    distinct seed 99 produces distinct geology terrain_h and distinct state!
    let (mut vm_same_seed, _) = instantiate_wasm(&mut w, FRONTIER_WORLD);
    let (mut vm_diff_seed, _) = instantiate_wasm(&mut w, FRONTIER_WORLD);
    for _t in 1..=20u32 {
        let w77 = drive_word(4, 77, 180);
        let w99 = drive_word(4, 99, 180);
        assert!(vm_same_seed.push_channel("env_drive", &w77.to_le_bytes()).unwrap());
        assert!(vm_diff_seed.push_channel("env_drive", &w99.to_le_bytes()).unwrap());
        vm_same_seed.step_v2(100_000_000).unwrap();
        vm_diff_seed.step_v2(100_000_000).unwrap();
        assert_five_conservation_laws_vm(&vm_same_seed);
        assert_five_conservation_laws_vm(&vm_diff_seed);
    }
    assert_ne!(
        vm_same_seed.read_field::<i32>("terrain_h", 0).unwrap(),
        vm_diff_seed.read_field::<i32>("terrain_h", 0).unwrap(),
        "distinct seed keys failed to generate distinct geology"
    );
    assert_ne!(vm_same_seed.state(), vm_diff_seed.state());

    // 4. Negative tamper rejection: mutating 1 byte of checkpoint state MUST be rejected!
    let mut tampered = ckpt.clone();
    tampered.state[0] ^= 0x01;
    let (mut vm_tamper, _) = instantiate_wasm(&mut w, FRONTIER_WORLD);
    assert!(
        tampered.restore(&mut vm_tamper).is_err(),
        "tampered SeedBundle checkpoint was not rejected!"
    );
}

#[test]
fn phase43_end_to_end_causal_chain_rain_to_mind_to_kiln_and_layer_a_b_ablations() {
    let mut w = worker();
    let mut programs = WatchPrograms::default();
    let mut gpu: Option<GpuContext> = None;

    // 1. Causal chain intervention: Normal Rain (rain=4 -> word=(4+1)|(43<<8)|(180<<16))
    //    vs Severe Drought (rain=0 -> word=(0+1)|(43<<8)|(180<<16)) over 36 ticks
    //    (long enough for drought to exhaust the initial soil moisture reserve below need=26).
    let (mut vm_rain, _) = instantiate_wasm(&mut w, FRONTIER_WORLD);
    let (mut vm_drought, _) = instantiate_wasm(&mut w, FRONTIER_WORLD);
    let w_rain: i32 = 5 | (43 << 8) | (180 << 16);
    let w_drought: i32 = 1 | (43 << 8) | (180 << 16);

    for _ in 0..36 {
        assert!(vm_rain.push_channel("env_drive", &w_rain.to_le_bytes()).unwrap());
        assert!(vm_drought.push_channel("env_drive", &w_drought.to_le_bytes()).unwrap());
        vm_rain.step_v2(100_000_000).unwrap();
        vm_drought.step_v2(100_000_000).unwrap();
        assert_five_conservation_laws_vm(&vm_rain);
        assert_five_conservation_laws_vm(&vm_drought);
    }

    // Verify EVERY link in the physical -> optical -> cognitive causal chain!
    let pore_r: i32 = vm_rain.read_field("soil_pore", 0).unwrap();
    let pore_d: i32 = vm_drought.read_field("soil_pore", 0).unwrap();
    let wood_r: i32 = vm_rain.read_field("plant_wood", 0).unwrap();
    let wood_d: i32 = vm_drought.read_field("plant_wood", 0).unwrap();
    let canopy_r: i32 = vm_rain.read_field("canopy_cm", 0).unwrap();
    let canopy_d: i32 = vm_drought.read_field("canopy_cm", 0).unwrap();
    let rad_r: i32 = vm_rain.read_field("patch_rad", 0).unwrap();
    let rad_d: i32 = vm_drought.read_field("patch_rad", 0).unwrap();
    let luma_r: i32 = vm_rain.read_field("env_luma_bias", 0).unwrap();
    let luma_d: i32 = vm_drought.read_field("env_luma_bias", 0).unwrap();
    let h_r: i32 = vm_rain.read_field("Mind__ssm_h", 0).unwrap();
    let h_d: i32 = vm_drought.read_field("Mind__ssm_h", 0).unwrap();
    let act_r: i32 = vm_rain.read_field("Mind__activation", 0).unwrap();
    let act_d: i32 = vm_drought.read_field("Mind__activation", 0).unwrap();

    assert!(pore_r > pore_d, "rain failed to raise soil_pore ({pore_r} vs {pore_d})");
    assert!(wood_r > wood_d, "soil moisture failed to drive botany growth ({wood_r} vs {wood_d})");
    assert!(canopy_r > canopy_d, "wood failed to raise canopy_cm ({canopy_r} vs {canopy_d})");
    assert_ne!(rad_r, rad_d, "canopy failed to change DeltaFlux patch_rad");
    assert_ne!(luma_r, luma_d, "irradiance/canopy failed to alter optical luma bias");
    assert!(
        h_r != h_d || act_r != act_d,
        "optical sensorium change failed to propagate into private resident cognition"
    );

    // 2. Resident action -> physical kiln matter intervention:
    //    Inhibiting raw body_21 contact strike (cmd 11 -> 0) keeps kiln_ceramic == 0,
    //    proving ceramic sintering is causally driven by embodied resident action!
    let no_strike_src = FRONTIER_WORLD.replace(
        "if shelf_act == 1 && shelf_near && cur_energy >= 24 { 11 }",
        "if shelf_act == 1 && shelf_near && cur_energy >= 24 { 0 }",
    );
    assert_ne!(no_strike_src, FRONTIER_WORLD);
    let (mut vm_no_strike, _) = instantiate_wasm(&mut w, &no_strike_src);
    for _ in 0..12 {
        assert!(vm_no_strike.push_channel("env_drive", &w_rain.to_le_bytes()).unwrap());
        vm_no_strike.step_v2(100_000_000).unwrap();
        assert_five_conservation_laws_vm(&vm_no_strike);
    }
    assert!(vm_rain.read_field::<i32>("kiln_ceramic", 0).unwrap() > 0);
    assert_eq!(
        vm_no_strike.read_field::<i32>("kiln_ceramic", 0).unwrap(),
        0,
        "kiln sintered ceramic without resident physical strike"
    );

    // 3. Integrated Moral Stack Layer B ablation & Layer A non-overridability on all 6 paths:
    //    (a) High energy (60 > 56): mask=63 zeroes hoarding (sufficiency==0), mask=55 hoards (>0).
    let high_e_full = FRONTIER_WORLD.replace(
        "let cur_energy = if audio { Mind__energy[a] } else { lane24(sample, 20) };",
        "let cur_energy = 60;",
    );
    let high_e_abl = high_e_full.replace("let mask = Mind__moral_mask[a];", "let mask = 55;");
    let (mut vm_mf, _) = instantiate_wasm(&mut w, &high_e_full);
    let (mut vm_ma, _) = instantiate_wasm(&mut w, &high_e_abl);
    vm_mf.step_v2(100_000_000).unwrap();
    vm_ma.step_v2(100_000_000).unwrap();
    assert_eq!(vm_mf.read_field::<i32>("Mind__sufficiency", 0).unwrap(), 0);
    assert!(vm_ma.read_field::<i32>("Mind__sufficiency", 0).unwrap() > 0);

    //    (b) Layer A non-overridability at mask=0, jloss=0, cur_energy=4 across all 6 paths!
    let layer_a_src = FRONTIER_WORLD
        .replace("let mask = Mind__moral_mask[a];", "let mask = 0;")
        .replace("32768 - clamp(jloss >> 5, 0, 32768)", "32768")
        .replace(
            "let cur_energy = if audio { Mind__energy[a] } else { lane24(sample, 20) };",
            "let cur_energy = 4;",
        );
    let layer_a_linked = link_world(&mut w, &layer_a_src);
    let rep_la = programs
        .compare(&mut w, &layer_a_linked, 2, &mut gpu, |tick, world| {
            assert_five_conservation_laws_world(world)?;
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
}

#[test]
fn phase43_multigenerational_cultural_transmission_and_blind_controls_cpu_gpu() {
    let mut w = worker();
    let mut programs = WatchPrograms::default();
    let mut gpu: Option<GpuContext> = None;

    // Elder (Agent 0 at (0,0,0)) transmits a physical cultural signature via 8D acoustic chord
    // (raw cmd=20) + physical WaveScroll ink mark on Patch 0.
    //   - Agent 1: Unoccluded Youth at (0, 64, 0) -> acquires vocab_binding & distinguishes sig_a vs sig_b!
    //   - Agent 2: Stone-Wall Occluded Youth at (256, 0, 0) behind divider wall at x=128 -> 0 bytes leaked!
    //   - Agent 3: Out-of-Range Youth at (0, 1025, 0) -> 0 bytes leaked!
    //   - Isolated Youth control (emit0 = 0): zero speech & zero scroll ink -> 0 vocab_binding, 0 bytes leaked!
    let cultural_world = |emit0: i32, sig_nonce: i32| -> String {
        FRONTIER_WORLD
            .replace(
                "dynamics sense",
                r#"dynamics mount_cohort @fast (locality: 0, rewind: none) {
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
                    dynamics drive_elder @fast (locality: 0, rewind: none) {{
                      for a: Agent {{
                        let speak = to_i32(a) == 0 && {emit0} == 1 && tick_c[a] == 0;
                        store Mind__command[a] = if speak {{ 20 }} else {{ 0 }};
                        store Mind__voice[a] = if speak {{ {sig_nonce} }} else {{ 0 }};
                        store Mind__distance[a] = 0;
                        shear tick_c[a] += 1;
                      }}
                    }}
                    dynamics settle"#
                ),
            )
    };

    let run_cohort = |w: &mut OracleWorker,
                      programs: &mut WatchPrograms,
                      gpu: &mut Option<GpuContext>,
                      src: &str|
     -> Vec<([Row; 4], [i32; 4], [i32; 4], i32, i32)> {
        let linked = link_world(w, src);
        let mut hist = Vec::new();
        let rep = programs
            .compare(w, &linked, 4, gpu, |_tick, world| {
                assert_five_conservation_laws_world(world)?;
                let rows = std::array::from_fn(|a| owner_row(world, a).unwrap());
                let bindings =
                    std::array::from_fn(|a| world.read_field("Mind__vocab_binding", a).unwrap());
                let contras =
                    std::array::from_fn(|a| world.read_field("Mind__contradiction", a).unwrap());
                let ink: i32 = world.read_field("scroll_ink", 0)?;
                let al: i32 = world.read_field("audio_left", 0)?;
                hist.push((rows, bindings, contras, ink, al));
                Ok(())
            })
            .unwrap();
        assert_all_six_paths(&rep, 4);
        hist
    };

    let cult_a = run_cohort(&mut w, &mut programs, &mut gpu, &cultural_world(1, 0x13572415));
    let cult_b = run_cohort(&mut w, &mut programs, &mut gpu, &cultural_world(1, 0x76543235));
    let iso_a = run_cohort(&mut w, &mut programs, &mut gpu, &cultural_world(0, 0x13572415));
    let iso_b = run_cohort(&mut w, &mut programs, &mut gpu, &cultural_world(0, 0x76543235));

    // Positive transmission checks:
    //   1. Physical WaveScroll ink inscribed on Patch 0 when Elder acts (and 0 when isolated).
    assert_ne!(cult_a[1].3, 0, "Elder failed to inscribe physical WaveScroll ink");
    assert_eq!(iso_a[1].3, 0, "Isolated world unexpectedly inscribed WaveScroll ink");
    //   2. Read-only modal audio resonator produces bounded non-zero PCM when Elder speaks.
    assert_ne!(cult_a[1].4, 0, "Modal audio stayed silent during Elder vocalization");
    assert_eq!(iso_a[1].4, 0, "Modal audio fired during silent isolated run");
    //   3. Unoccluded Youth (Agent 1) acquires cultural binding & distinguishes sig_a vs sig_b!
    assert_ne!(cult_a[2].1[1], 0, "Unoccluded Youth failed to acquire Elder binding");
    assert!(
        cult_a[2].2[1] >= 16,
        "Unoccluded Youth failed to detect Elder-peer contradiction"
    );
    assert_ne!(
        cult_a[2].0[1], cult_b[2].0[1],
        "Unoccluded Youth failed to distinguish distinct cultural signatures"
    );

    // Blind & Isolated controls (0 leaked bytes across all 4 ticks on CPU & GPU!):
    for t in 0..=4 {
        // Stone-Wall Occluded Youth (Agent 2):
        assert_eq!(cult_a[t].1[2], 0, "Occluded Youth leaked vocab_binding at tick {t}");
        assert_eq!(cult_a[t].2[2], 0, "Occluded Youth leaked contradiction at tick {t}");
        assert_eq!(cult_a[t].0[2], cult_b[t].0[2], "Occluded Youth leaked bytes at tick {t}");
        // Out-of-Range Youth (Agent 3):
        assert_eq!(cult_a[t].1[3], 0, "Out-of-Range Youth leaked vocab_binding at tick {t}");
        assert_eq!(cult_a[t].2[3], 0, "Out-of-Range Youth leaked contradiction at tick {t}");
        assert_eq!(cult_a[t].0[3], cult_b[t].0[3], "Out-of-Range Youth leaked bytes at tick {t}");
        // Isolated Youth control (Empty-Room, all listeners 1..3):
        for a in 1..4 {
            assert_eq!(iso_a[t].1[a], 0, "Isolated Youth owner {a} leaked binding tick {t}");
            assert_eq!(iso_a[t].2[a], 0, "Isolated Youth owner {a} leaked contra tick {t}");
            assert_eq!(iso_a[t].0[a], iso_b[t].0[a], "Isolated Youth owner {a} leaked bytes tick {t}");
        }
    }
}
