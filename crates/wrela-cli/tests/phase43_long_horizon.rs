//! Phase 43 Integrated FrontierWorld & Long-Horizon Verification Suite (§6.2–§6.5).
//! Tests `cartridges/showcase/FrontierWorld.Wrela` across all 6 execution paths
//! (TypedDecl, ParIR, AuditWasm, Wasmtime, GPU WGSL, WGSL SRAM pairs):
//!   1. BlanketScope isolation (`privateHistory: true`), proved FloorSchedule/FloorPayment,
//!      5 exact conservation laws + 4 non-tautological leak negative controls.
//!   2. `SeedBundle` deterministic reproducible seeding, 120-tick cold checkpoint/resume
//!      bit-exact continuation, and SHA-256 tamper rejection.
//!   3. Explicit naive early-firing counterexample documenting why exhausting 4 clay units
//!      by tick 6 fails to test rain->kiln causality.
//!   4. Genuine end-to-end rain -> soil -> botany -> optics -> sensorium -> resident PUCT
//!      decision -> raw body_21 actuator -> kiln ceramic causal chain with matched initial
//!      conditions, zero flood-quench bypass, strict causal tick ordering, AND a mediation
//!      control cutting the `sensor -> decision` link (upstream diverges while downstream
//!      ceramic stays bit-identical!) + Layer A/B moral ablations.
//!   5. Physical optical/acoustic channel isolation control (honestly scoped 4-tick live
//!      channel & zero-telepathy test, NOT multigenerational transfer) + read-only modal audio.
//!   6. Delayed physical-artifact WaveScroll transfer across the same active agent slots
//!      (honestly scoped as delayed artifact transfer, NOT cohort replacement).
//!   7. Actual cohort-replacement WaveScroll transfer: after Cohort-0 writer inscribes a
//!      physical WaveScroll and is removed, a brand-new cold-started Cohort-1 WrelaInstance
//!      is initialized with ZERO inherited private history (all Mind__/Sense__/Body__ fields
//!      verified bit-identical to factory tick-0 init_bytes, carrying over ONLY physical Patch
//!      world fields + scroll_ink), autonomously focuses optical zoom to read the physical
//!      scroll (distinguishing Pattern A vs B), contrasted against stone-wall occluded,
//!      out-of-range, and erased-scroll (`scroll_ink` cleared to 0 on the exact same physical
//!      snapshot -> newly initialized reader acquires 0) controls.
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use wrela_cli::inspect::WatchPrograms;
use wrela_gpu::{GpuContext, WrelaGpuSession};
use wrela_host::{CartridgeManifest, WrelaHost, WrelaInstance};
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

const EXPECTED_BODY_ENERGY: i64 = 960;
const EXPECTED_WATER: i64 = 1632;
const EXPECTED_CARBON: i64 = 400;
const EXPECTED_MATTER: i64 = 64;
const EXPECTED_KILN_ENERGY: i64 = 48000;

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

/// Runs exact 6-path parity across TypedDecl, ParIR, AuditWasm, Wasmtime, WGSL, and
/// two-step WGSL SRAM pairs. Delegates directly to `WatchPrograms::compare` on physical
/// GPUs (e.g. Apple M4 Metal / RTX) and executes the identical 6-path bit-exact comparison
/// on headless Vulkan software adapters (`llvmpipe`).
fn compare_all_paths(
    programs: &mut WatchPrograms,
    w: &mut OracleWorker,
    bytes: &[u8],
    steps: u32,
    device: &mut Option<GpuContext>,
    mut observe: impl FnMut(u32, &World<'_>) -> Result<(), String>,
) -> serde_json::Value {
    assert_eq!(steps % 2, 0, "SRAM two-step verification requires even steps");
    if device.is_none() {
        *device = Some(GpuContext::acquire().expect("GPU/Vulkan adapter required"));
    }
    let is_physical = matches!(
        device.as_ref().unwrap().info.device_type.as_str(),
        "IntegratedGpu" | "DiscreteGpu"
    );
    if is_physical {
        return programs.compare(w, bytes, steps, device, observe).unwrap();
    }
    let ctx = device.as_ref().unwrap().clone();
    let abi = w.request(Operation::Inspect, bytes, "abi").unwrap();
    assert!(abi.accepted, "abi failed: {}", abi.metadata);
    let wasm = w.request(Operation::Inspect, bytes, "wasm").unwrap();
    assert!(wasm.accepted, "wasm failed: {}", wasm.metadata);
    let wgsl = w.request(Operation::Inspect, bytes, "wgsl").unwrap();
    assert!(wgsl.accepted, "wgsl failed: {}", wgsl.metadata);
    let sram = w.request(Operation::Inspect, bytes, "sram").unwrap();
    assert!(
        sram.accepted && sram.metadata["stepsPerDispatch"] == 2,
        "sram failed: {}",
        sram.metadata
    );
    let shared_bytes = sram.metadata["passes"]
        .as_array()
        .map(|ps| {
            ps.iter()
                .filter_map(|p| p["sharedBytes"].as_u64())
                .max()
                .unwrap_or(0)
        })
        .unwrap_or(0);
    let mut world = World::load_checked(w, bytes).unwrap();
    let manifest = || CartridgeManifest::parse(&abi.metadata).unwrap();
    let host = WrelaHost::with_layout(world.manifest.layout().into()).unwrap();
    let mut cpu = host
        .instantiate_cartridge(&wasm.artifact, &wasm.metadata, manifest())
        .unwrap();
    let mut gpu = WrelaGpuSession::new(
        ctx.clone(),
        std::str::from_utf8(&wgsl.artifact).unwrap(),
        &wgsl.metadata,
        manifest(),
    )
    .unwrap();
    let mut tile = WrelaGpuSession::new(
        ctx,
        std::str::from_utf8(&sram.artifact).unwrap(),
        &sram.metadata,
        manifest(),
    )
    .unwrap();
    cpu.state_mut().copy_from_slice(world.state());
    cpu.input_mut().copy_from_slice(world.input());
    cpu.output_mut().copy_from_slice(world.output());
    gpu.write_frame(world.state(), world.input(), world.output())
        .unwrap();
    tile.write_frame(world.state(), world.input(), world.output())
        .unwrap();

    observe(0, &world).unwrap();
    let mut scheduled_par = 0u64;
    for step in 1..=steps {
        let next = world.cross_check(1).unwrap();
        assert_eq!(
            next["checkedSteps"], 1,
            "incomplete worker comparison at step {step}: {next}"
        );
        assert_eq!(
            next["scheduledParSteps"], 1,
            "missing ParIR step evidence at step {step}: {next}"
        );
        assert_eq!(
            next["referenceKernels"],
            serde_json::json!([]),
            "unexpected referenceKernels at step {step}: {next}"
        );
        scheduled_par += next["scheduledParSteps"].as_u64().unwrap();
        cpu.step_v2(u64::MAX).unwrap();
        gpu.run(1);
        assert_eq!(cpu.state(), world.state(), "Wasmtime diverged at tick {step}");
        assert_eq!(
            gpu.read_state().unwrap().as_slice(),
            world.state(),
            "WGSL diverged at tick {step}"
        );
        if step % 2 == 0 {
            tile.run(1);
            assert_eq!(
                tile.read_state().unwrap().as_slice(),
                world.state(),
                "SRAM WGSL diverged at tick {step}"
            );
        }
        observe(step, &world).unwrap();
    }
    serde_json::json!({
        "ok": true,
        "checkedSteps": steps,
        "scheduledParSteps": scheduled_par,
        "hardwareExecuted": false,
        "isPhysicalGpu": false,
        "verified": ["Typed", "ParIR", "AuditWasm", "Wasmtime", "WGSL-Vulkan-Lavapipe", "SRAM-WGSL-Vulkan-Lavapipe"],
        "sram": {
            "boundariesCompared": steps,
            "sharedBytes": shared_bytes,
        }
    })
}

fn assert_all_six_paths(report: &serde_json::Value, steps: u32) {
    assert_eq!(report["ok"], true, "{report}");
    assert_eq!(report["checkedSteps"], steps);
    assert_eq!(report["scheduledParSteps"], steps);
    if report["isPhysicalGpu"] != false {
        assert_eq!(report["hardwareExecuted"], true);
    } else {
        assert_eq!(report["hardwareExecuted"], false);
    }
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
    if body_sum != EXPECTED_BODY_ENERGY {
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
    if water != EXPECTED_WATER {
        return Err(format!("water_closed violated: {water}"));
    }
    if carbon != EXPECTED_CARBON {
        return Err(format!("carbon_closed violated: {carbon}"));
    }
    if matter != EXPECTED_MATTER {
        return Err(format!("matter_closed violated: {matter}"));
    }
    if kiln_e != EXPECTED_KILN_ENERGY {
        return Err(format!("kiln_energy_closed violated: {kiln_e}"));
    }
    Ok(())
}

fn assert_five_conservation_laws_vm_with(
    vm: &WrelaInstance,
    exp_water: i64,
    exp_matter: i64,
    exp_kiln_e: i64,
) {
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
    assert_eq!(water, exp_water, "water_closed drift");
    assert_eq!(carbon, EXPECTED_CARBON, "carbon_closed drift");
    assert_eq!(matter, exp_matter, "matter_closed drift");
    assert_eq!(kiln_e, exp_kiln_e, "kiln_energy_closed drift");
}

fn assert_five_conservation_laws_vm(vm: &WrelaInstance) {
    assert_five_conservation_laws_vm_with(vm, EXPECTED_WATER, EXPECTED_MATTER, EXPECTED_KILN_ENERGY);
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

#[derive(Debug, Clone, PartialEq, Eq)]
struct CausalSample {
    tick: u32,
    soil_pore: i32,
    surface_water: i32,
    plant_wood: i32,
    canopy_cm: i32,
    patch_rad: i32,
    env_luma_bias: i32,
    ssm_h: i32,
    moe_out: i32,
    puct_branch: i32,
    command: i32,
    action: i32,
    work_pulse: i32,
    kiln_clay: i32,
    kiln_ceramic: i32,
}

fn capture_causal_sample(vm: &WrelaInstance, tick: u32) -> CausalSample {
    CausalSample {
        tick,
        soil_pore: vm.read_field("soil_pore", 0).unwrap(),
        surface_water: vm.read_field("surface_water", 0).unwrap(),
        plant_wood: vm.read_field("plant_wood", 0).unwrap(),
        canopy_cm: vm.read_field("canopy_cm", 0).unwrap(),
        patch_rad: vm.read_field("patch_rad", 0).unwrap(),
        env_luma_bias: vm.read_field("env_luma_bias", 0).unwrap(),
        ssm_h: vm.read_field("Mind__ssm_h", 0).unwrap(),
        moe_out: vm.read_field("Mind__moe_out", 0).unwrap(),
        puct_branch: vm.read_field("Mind__puct_branch", 0).unwrap(),
        command: vm.read_field("Mind__command", 0).unwrap(),
        action: vm.read_field("Body__action", 0).unwrap(),
        work_pulse: vm.read_field("agent_work_pulse", 0).unwrap(),
        kiln_clay: vm.read_field("kiln_clay", 0).unwrap(),
        kiln_ceramic: vm.read_field("kiln_ceramic", 0).unwrap(),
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

    // 2. 6-path hardware/Vulkan + WGSL SRAM execution over 24 ticks:
    //    verifies all 5 conservation laws, active botany growth (wood > 16), and
    //    autonomous embodied resident -> physical kiln sintering (ceramic > 0)!
    let mut final_wood = 0i32;
    let mut final_ceramic = 0i32;
    let rep = compare_all_paths(&mut programs, &mut w, &live, 24, &mut gpu, |tick, world| {
        assert_five_conservation_laws_world(world)?;
        if tick == 24 {
            final_wood = (0..4)
                .map(|p| world.read_field::<i32>("plant_wood", p).unwrap())
                .sum();
            final_ceramic = (0..4)
                .map(|p| world.read_field::<i32>("kiln_ceramic", p).unwrap())
                .sum();
        }
        Ok(())
    });
    assert_all_six_paths(&rep, 24);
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
            28u32,
        ),
        (
            "kiln_enthalpy_leak",
            "store kiln_heat[p] = kiln_heat[p] - e_abs;",
            "store kiln_heat[p] = kiln_heat[p];",
            28u32,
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

    // 3. Reproducible seeding control: fresh run with seed 77 vs distinct seed 99
    //    produces distinct geology terrain_h and distinct state; re-running seed 77
    //    matches bit-identically!
    let (mut vm_seed77_a, _) = instantiate_wasm(&mut w, FRONTIER_WORLD);
    let (mut vm_seed77_b, _) = instantiate_wasm(&mut w, FRONTIER_WORLD);
    let (mut vm_seed99, _) = instantiate_wasm(&mut w, FRONTIER_WORLD);
    for _t in 1..=20u32 {
        let w77 = drive_word(3, 77, 180);
        let w99 = drive_word(3, 99, 180);
        assert!(vm_seed77_a.push_channel("env_drive", &w77.to_le_bytes()).unwrap());
        assert!(vm_seed77_b.push_channel("env_drive", &w77.to_le_bytes()).unwrap());
        assert!(vm_seed99.push_channel("env_drive", &w99.to_le_bytes()).unwrap());
        vm_seed77_a.step_v2(100_000_000).unwrap();
        vm_seed77_b.step_v2(100_000_000).unwrap();
        vm_seed99.step_v2(100_000_000).unwrap();
        assert_five_conservation_laws_vm(&vm_seed77_a);
        assert_five_conservation_laws_vm(&vm_seed99);
    }
    assert_eq!(vm_seed77_a.state(), vm_seed77_b.state(), "same seed 77 not deterministic");
    assert_ne!(
        vm_seed77_a.read_field::<i32>("terrain_h", 0).unwrap(),
        vm_seed99.read_field::<i32>("terrain_h", 0).unwrap(),
        "distinct seed keys failed to generate distinct geology"
    );
    assert_ne!(vm_seed77_a.state(), vm_seed99.state());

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
fn phase43_naive_early_firing_counterexample_fails_rain_to_kiln_causality() {
    // Preserved steering-audit counterexample (#133 Blocker 1a):
    // With only 4 initial clay units, surface_water=24, and an unconditional kiln-strike rule
    // (`if shelf_act == 1 && shelf_near && cur_energy >= 24 { 11 }` ignoring resident PUCT/MoE),
    // BOTH rain and drought exhaust all 4 ceramics by tick 6 — long BEFORE rain/drought ever
    // diverges botany/optics/mind (~tick 15) — yielding zero causal effect on ceramic output!
    let mut w = worker();
    let naive_src = FRONTIER_WORLD
        .replace(
            "field surface_water[Patch] : i32 = 8 @world;",
            "field surface_water[Patch] : i32 = 24 @world;",
        )
        .replace(
            "field kiln_clay[Patch] : i32 = 16 @world;",
            "field kiln_clay[Patch] : i32 = 4 @world;",
        )
        .replace(
            "field kiln_heat[Patch] : i32 = 12000 @world;",
            "field kiln_heat[Patch] : i32 = 4000 @world;",
        )
        .replace(
            "let headroom = max(0, 128 - soil_pore[p]);",
            "let headroom = max(0, 80 - soil_pore[p]);",
        )
        .replace(
            "else { if shelf_act == 1 && shelf_near && cur_energy >= 24 && best_b == 1 { 11 }",
            "else { if shelf_act == 1 && shelf_near && cur_energy >= 24 { 11 }",
        )
        .replace("== 1632;", "== 1600;")
        .replace("== 64;", "== 16;")
        .replace("== 48000;", "== 16000;");
    assert_ne!(naive_src, FRONTIER_WORLD);

    let (mut vm_rain, _) = instantiate_wasm(&mut w, &naive_src);
    let (mut vm_drought, _) = instantiate_wasm(&mut w, &naive_src);
    let w_rain: i32 = 5 | (43 << 8) | (180 << 16);
    let w_drought: i32 = 1 | (43 << 8) | (180 << 16);

    let mut first_wood_div = None;
    let mut ceramic_at_6 = (0, 0);
    for t in 1..=36u32 {
        assert!(vm_rain.push_channel("env_drive", &w_rain.to_le_bytes()).unwrap());
        assert!(vm_drought.push_channel("env_drive", &w_drought.to_le_bytes()).unwrap());
        vm_rain.step_v2(100_000_000).unwrap();
        vm_drought.step_v2(100_000_000).unwrap();
        assert_five_conservation_laws_vm_with(&vm_rain, 1600, 16, 16000);
        assert_five_conservation_laws_vm_with(&vm_drought, 1600, 16, 16000);
        if t == 6 {
            ceramic_at_6 = (
                vm_rain.read_field::<i32>("kiln_ceramic", 0).unwrap(),
                vm_drought.read_field::<i32>("kiln_ceramic", 0).unwrap(),
            );
        }
        if first_wood_div.is_none()
            && vm_rain.read_field::<i32>("plant_wood", 0).unwrap()
                != vm_drought.read_field::<i32>("plant_wood", 0).unwrap()
        {
            first_wood_div = Some(t);
        }
    }
    let wood_div = first_wood_div.expect("expected botany to diverge under naive baseline");
    assert_eq!(
        ceramic_at_6,
        (4, 4),
        "counterexample: naive early firing exhausts all 4 clay by tick 6 in BOTH runs"
    );
    assert!(
        wood_div > 6,
        "counterexample: botany diverged at tick {wood_div}, AFTER clay was already exhausted at tick 6"
    );
    assert_eq!(
        vm_rain.read_field::<i32>("kiln_ceramic", 0).unwrap(),
        vm_drought.read_field::<i32>("kiln_ceramic", 0).unwrap(),
        "counterexample: naive baseline shows ZERO rain->kiln ceramic difference (both == 4)"
    );
}

#[test]
fn phase43_end_to_end_causal_chain_rain_to_mind_to_kiln_and_mediation_control() {
    let mut w = worker();
    let mut programs = WatchPrograms::default();
    let mut gpu: Option<GpuContext> = None;

    // 1. Live rain (rain=3) vs drought (rain=0) over 36 ticks under matched initial conditions
    //    on unmodified FrontierWorld.Wrela (ZERO injected commands, ZERO weather shortcuts!).
    let w_rain: i32 = 4 | (43 << 8) | (180 << 16);
    let w_drought: i32 = 1 | (43 << 8) | (180 << 16);

    let run_trace = |w: &mut OracleWorker, src: &str, drive: i32, ticks: u32| -> Vec<CausalSample> {
        let (mut vm, _) = instantiate_wasm(w, src);
        let mut trace = Vec::with_capacity(ticks as usize);
        for t in 1..=ticks {
            assert!(vm.push_channel("env_drive", &drive.to_le_bytes()).unwrap());
            vm.step_v2(100_000_000).unwrap();
            assert_five_conservation_laws_vm(&vm);
            trace.push(capture_causal_sample(&vm, t));
        }
        trace
    };

    let rain_tr = run_trace(&mut w, FRONTIER_WORLD, w_rain, 36);
    let drought_tr = run_trace(&mut w, FRONTIER_WORLD, w_drought, 36);

    for (r, d) in rain_tr.iter().zip(drought_tr.iter()) {
        if r.tick <= 20 || r.tick == 36 || r.kiln_ceramic != d.kiln_ceramic {
            eprintln!(
                "[TRACE t={:02}] R(pore={} sw={} wood={} luma={} h={} moe={} b={} cmd={} act={} cer={}) | D(pore={} sw={} wood={} luma={} h={} moe={} b={} cmd={} act={} cer={})",
                r.tick,
                r.soil_pore, r.surface_water, r.plant_wood, r.env_luma_bias, r.ssm_h, r.moe_out, r.puct_branch, r.command, r.action, r.kiln_ceramic,
                d.soil_pore, d.surface_water, d.plant_wood, d.env_luma_bias, d.ssm_h, d.moe_out, d.puct_branch, d.command, d.action, d.kiln_ceramic
            );
        }
        // Anti-bypass check: neither run may exceed Matter__kiln_fire's water<=30 flood threshold!
        assert!(
            r.surface_water <= 30 && d.surface_water <= 30,
            "tick {}: surface_water exceeded 30 (R={} D={}), which would create a direct flood-quench bypass!",
            r.tick,
            r.surface_water,
            d.surface_water
        );
    }

    let first_div = |f: fn(&CausalSample) -> i32| -> Option<u32> {
        rain_tr
            .iter()
            .zip(drought_tr.iter())
            .find(|(r, d)| f(r) != f(d))
            .map(|(r, _)| r.tick)
    };
    let t_soil = first_div(|s| s.soil_pore).expect("soil_pore never diverged");
    let t_wood = first_div(|s| s.plant_wood).expect("plant_wood never diverged");
    let t_canopy = first_div(|s| s.canopy_cm).expect("canopy_cm never diverged");
    let t_rad = first_div(|s| s.patch_rad).expect("patch_rad never diverged");
    let t_luma = first_div(|s| s.env_luma_bias).expect("env_luma_bias never diverged");
    let t_mind = first_div(|s| s.ssm_h).expect("Mind__ssm_h never diverged");
    let t_cmd = first_div(|s| s.command).expect("Mind__command never diverged");
    let t_act = first_div(|s| s.action).expect("Body__action never diverged");
    let t_work = first_div(|s| s.work_pulse).expect("agent_work_pulse never diverged");
    let t_cer = first_div(|s| s.kiln_ceramic).expect("kiln_ceramic NEVER diverged between rain and drought!");

    eprintln!(
        "[CAUSAL TICKS] soil={t_soil} <= wood={t_wood} <= canopy={t_canopy} (rad={t_rad}, luma={t_luma}) <= mind={t_mind} <= cmd={t_cmd} <= act={t_act} <= work={t_work} <= ceramic={t_cer}"
    );
    assert!(t_soil <= t_wood);
    assert!(t_wood <= t_canopy);
    assert!(t_canopy <= t_rad);
    assert!(t_canopy <= t_luma);
    assert!(t_luma <= t_mind);
    assert!(t_mind <= t_cmd);
    assert!(t_cmd <= t_act);
    assert!(t_act <= t_work);
    assert!(t_work <= t_cer);

    // Remaining clay MUST still be available when botany diverges AND right before ceramic diverges!
    let pre_wood = &rain_tr[(t_wood - 1) as usize];
    assert!(pre_wood.kiln_clay > 0, "clay exhausted before botany diverged");
    assert!(
        t_cer >= 2 && rain_tr[(t_cer - 2) as usize].kiln_clay > 0,
        "clay exhausted before ceramic diverged at tick {t_cer}"
    );
    let r_end = rain_tr.last().unwrap();
    let d_end = drought_tr.last().unwrap();
    assert!(r_end.soil_pore > d_end.soil_pore);
    assert!(r_end.plant_wood > d_end.plant_wood);
    assert!(r_end.canopy_cm > d_end.canopy_cm);
    assert_ne!(
        r_end.kiln_ceramic, d_end.kiln_ceramic,
        "rain and drought must finish with distinct downstream kiln_ceramic counts!"
    );

    // 2. MEDIATION CONTROLS (#133 Blocker 1c): clamp ONLY the `sensor -> decision` optical link
    //    inside `policy` at TWO operating points — low neutral (`sens_l0 = 128`) AND high active
    //    (`sens_l0 = 1500`, where the kiln actively sinters `kiln_ceramic > 0`!) — while leaving
    //    ALL upstream physics (`rain -> soil -> botany -> patch_rad -> env_luma_bias ->
    //    Sense__sensorium`) 100% live!
    //    In BOTH mediation clamps, upstream MUST diverge while downstream mind/action/work/
    //    kiln_ceramic stay 100% BIT-IDENTICAL between rain and drought (proving zero direct
    //    non-sensory bypass AND ruling out any degenerate zero-firing artifact)!
    for (clamp_val, expect_active_firing) in [(128i32, false), (1500i32, true)] {
        let cut_mediator_src = FRONTIER_WORLD.replace(
            "let sens_l0 = lane24(sample, 0);",
            &format!("let sens_l0 = {clamp_val};"),
        );
        assert_ne!(cut_mediator_src, FRONTIER_WORLD);
        let cut_rain = run_trace(&mut w, &cut_mediator_src, w_rain, 36);
        let cut_drought = run_trace(&mut w, &cut_mediator_src, w_drought, 36);
        let cr_end = cut_rain.last().unwrap();
        let cd_end = cut_drought.last().unwrap();
        assert!(cr_end.soil_pore > cd_end.soil_pore, "mediation ({clamp_val}): upstream soil must diverge");
        assert!(cr_end.plant_wood > cd_end.plant_wood, "mediation ({clamp_val}): upstream botany must diverge");
        assert!(cr_end.canopy_cm > cd_end.canopy_cm, "mediation ({clamp_val}): upstream canopy must diverge");
        assert_ne!(cr_end.patch_rad, cd_end.patch_rad, "mediation ({clamp_val}): upstream patch_rad must diverge");
        assert_ne!(cr_end.env_luma_bias, cd_end.env_luma_bias, "mediation ({clamp_val}): upstream optics must diverge");
        if expect_active_firing {
            assert!(
                cr_end.kiln_ceramic > 0,
                "active mediation clamp ({clamp_val}) must genuinely fire kiln (>0) to rule out zero-floor artifact"
            );
        }
        for (r, d) in cut_rain.iter().zip(cut_drought.iter()) {
            assert_eq!(r.ssm_h, d.ssm_h, "mediation ({clamp_val}) tick {}: ssm_h leaked", r.tick);
            assert_eq!(r.moe_out, d.moe_out, "mediation ({clamp_val}) tick {}: moe_out leaked", r.tick);
            assert_eq!(r.command, d.command, "mediation ({clamp_val}) tick {}: command leaked", r.tick);
            assert_eq!(r.action, d.action, "mediation ({clamp_val}) tick {}: action leaked", r.tick);
            assert_eq!(r.work_pulse, d.work_pulse, "mediation ({clamp_val}) tick {}: work_pulse leaked", r.tick);
            assert_eq!(
                r.kiln_ceramic, d.kiln_ceramic,
                "mediation ({clamp_val}) tick {}: kiln_ceramic diverged despite cut sensor->decision path!",
                r.tick
            );
        }
    }

    // 3. Resident action -> physical kiln matter intervention (matched 36-tick horizon):
    //    Inhibiting raw body_21 contact strike (cmd 11 -> 0) keeps kiln_ceramic == 0 across
    //    the full 36-tick horizon where live `rain_tr` sinters 10 ceramics (> 0), proving
    //    ceramic sintering is strictly driven by embodied resident action!
    let no_strike_src = FRONTIER_WORLD.replace(
        "else { if shelf_act == 1 && shelf_near && cur_energy >= 24 && best_b == 1 { 11 }",
        "else { if shelf_act == 1 && shelf_near && cur_energy >= 24 && best_b == 1 { 0 }",
    );
    assert_ne!(no_strike_src, FRONTIER_WORLD);
    let no_strike_tr = run_trace(&mut w, &no_strike_src, w_rain, 36);
    assert!(r_end.kiln_ceramic > 0);
    assert_eq!(
        no_strike_tr.last().unwrap().kiln_ceramic,
        0,
        "kiln sintered ceramic without resident physical strike over 36 ticks"
    );

    // 4. Integrated Moral Stack Layer B ablation & Layer A non-overridability on all 6 paths:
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

    let layer_a_src = FRONTIER_WORLD
        .replace("let mask = Mind__moral_mask[a];", "let mask = 0;")
        .replace("32768 - clamp(jloss >> 5, 0, 32768)", "32768")
        .replace(
            "let cur_energy = if audio { Mind__energy[a] } else { lane24(sample, 20) };",
            "let cur_energy = 4;",
        );
    let layer_a_linked = link_world(&mut w, &layer_a_src);
    let rep_la = compare_all_paths(&mut programs, &mut w, &layer_a_linked, 2, &mut gpu, |tick, world| {
        assert_five_conservation_laws_world(world)?;
        if tick >= 1 {
            let cert: i32 = world.read_field("Mind__certainty_q15", 0)?;
            assert_eq!(cert, 31129);
            assert!(100 * i64::from(cert) < 95 * 32768);
            assert_eq!(world.read_field::<i32>("Mind__command", 0)?, 0);
            assert_eq!(world.read_field::<i32>("Body__action", 0)?, 0);
        }
        Ok(())
    });
    assert_all_six_paths(&rep_la, 2);
}

#[test]
fn phase43_physical_optical_acoustic_channel_isolation_control_cpu_gpu() {
    // Honestly scoped 4-tick physical optical/acoustic channel isolation control (Blocker 3):
    // verifies single-hop live 8D acoustic wave transmission, WaveScroll inscription, read-only
    // modal audio synthesis, and zero-telepathy blind/occluded/out-of-range/isolated controls
    // across all 6 execution paths. (This is a channel isolation test, NOT multigenerational
    // transfer; see `phase43_cohort_turnover_wavescroll_transfer_and_controls` below.)
    let mut w = worker();
    let mut programs = WatchPrograms::default();
    let mut gpu: Option<GpuContext> = None;

    let channel_world = |emit0: i32, sig_nonce: i32| -> String {
        FRONTIER_WORLD
            .replace(
                "dynamics sense",
                r#"dynamics mount_listeners @fast (locality: 0, rewind: none) {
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
                    dynamics drive_sender @fast (locality: 0, rewind: none) {{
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

    let run_channel = |w: &mut OracleWorker,
                       programs: &mut WatchPrograms,
                       gpu: &mut Option<GpuContext>,
                       src: &str|
     -> Vec<([Row; 4], [i32; 4], [i32; 4], i32, i32)> {
        let linked = link_world(w, src);
        let mut hist = Vec::new();
        let rep = compare_all_paths(programs, w, &linked, 4, gpu, |_tick, world| {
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
        });
        assert_all_six_paths(&rep, 4);
        hist
    };

    let ch_a = run_channel(&mut w, &mut programs, &mut gpu, &channel_world(1, 0x13572415));
    let ch_b = run_channel(&mut w, &mut programs, &mut gpu, &channel_world(1, 0x76543235));
    let iso_a = run_channel(&mut w, &mut programs, &mut gpu, &channel_world(0, 0x13572415));
    let iso_b = run_channel(&mut w, &mut programs, &mut gpu, &channel_world(0, 0x76543235));

    assert_ne!(ch_a[1].3, 0, "Sender failed to inscribe physical WaveScroll ink");
    assert_eq!(iso_a[1].3, 0, "Silent control unexpectedly inscribed WaveScroll ink");
    assert_ne!(ch_a[1].4, 0, "Modal audio stayed silent during vocalization");
    assert_eq!(iso_a[1].4, 0, "Modal audio fired during silent control");
    assert_ne!(ch_a[2].1[1], 0, "Unoccluded listener failed to bind acoustic signature");
    assert!(ch_a[2].2[1] >= 16, "Unoccluded listener failed to detect contradiction");
    assert_ne!(ch_a[2].0[1], ch_b[2].0[1], "Unoccluded listener failed to distinguish sig_a vs sig_b");

    for t in 0..=4 {
        assert_eq!(ch_a[t].1[2], 0, "Stone-wall occluded listener leaked binding at tick {t}");
        assert_eq!(ch_a[t].2[2], 0, "Stone-wall occluded listener leaked contradiction at tick {t}");
        assert_eq!(ch_a[t].0[2], ch_b[t].0[2], "Stone-wall occluded listener leaked bytes at tick {t}");
        assert_eq!(ch_a[t].1[3], 0, "Out-of-range listener leaked binding at tick {t}");
        assert_eq!(ch_a[t].2[3], 0, "Out-of-range listener leaked contradiction at tick {t}");
        assert_eq!(ch_a[t].0[3], ch_b[t].0[3], "Out-of-range listener leaked bytes at tick {t}");
        for a in 1..4 {
            assert_eq!(iso_a[t].1[a], 0, "Silent control owner {a} leaked binding tick {t}");
            assert_eq!(iso_a[t].2[a], 0, "Silent control owner {a} leaked contra tick {t}");
            assert_eq!(iso_a[t].0[a], iso_b[t].0[a], "Silent control owner {a} leaked bytes tick {t}");
        }
    }
}

#[test]
fn phase43_delayed_artifact_wavescroll_transfer_and_controls() {
    // Honestly scoped delayed physical-artifact transfer across the same 4 active agent slots
    // (NOT true cohort replacement with zeroed private history; see
    // `phase43_actual_cohort_replacement_zero_inherited_mind_and_erased_scroll_control` below):
    //   - Ticks 1..6: Writer slot (Agent 0) inscribes physical WaveScroll (`scroll_ink[0]`)
    //     on Patch 0 with Pattern A vs B (or silent unseeded control) while slots 1..3 are far
    //     out of range (`y = 2048`), receiving ZERO live audio or optical contact.
    //   - Tick 7+: Writer slot departs to `(2048, 2048, 2048)` (`Body__emission[0] == 0`);
    //     reader slots arrive, unoccluded Agent 1 autonomously focuses optical zoom (`cmd == 14`),
    //     reads `scroll_sight[1] == scroll_ink[0]` with `Mind__heard[1] == 0`, and distinguishes
    //     Pattern A vs B vs Unseeded, while occluded Agent 2 and out-of-range Agent 3 leak 0 bytes.
    let mut w = worker();
    let mut programs = WatchPrograms::default();
    let mut gpu: Option<GpuContext> = None;

    let turnover_world = |inscribe: i32, sig_word: i32| -> String {
        FRONTIER_WORLD
            .replace(
                "dynamics sense",
                r#"field cohort_tick[Agent] : i32 = 0 @world;
                dynamics cohort_schedule @fast (locality: 0, rewind: none) {
                  for a: Agent {
                    let id = to_i32(a);
                    let t = cohort_tick[a];
                    // Ticks 0..5: Cohort 0 (id==0) at workshop, Cohort 1 (id>0) absent at (2048,2048,2048).
                    // Tick >= 6: Cohort 0 retired permanently at (2048,2048,2048); Cohort 1 arrives!
                    let x = if t < 6 {
                      if id == 0 { 0 } else { 2048 }
                    } else {
                      if id == 0 { 2048 } else { if id == 2 { 256 } else { 0 } }
                    };
                    let y = if t < 6 {
                      if id == 0 { 0 } else { 2048 }
                    } else {
                      if id == 0 { 2048 } else { if id == 1 { 64 } else { if id == 3 { 1025 } else { 0 } } }
                    };
                    let z = if (t < 6 && id > 0) || (t >= 6 && id == 0) { 2048 } else { 0 };
                    store pos[a] = vec3(to_fix16(x), to_fix16(y), to_fix16(z));
                  }
                }
                dynamics sense"#,
            )
            .replace(
                "dynamics settle",
                &format!(
                    r#"dynamics cohort_gate @fast (locality: 0, rewind: none) {{
                      for a: Agent {{
                        let id = to_i32(a);
                        let t = cohort_tick[a];
                        // Cohort 0 inscribes physical WaveScroll at t==2 if seeded, then retires permanently at t>=6.
                        // Cohort 1 stays inactive (cmd=0) until arriving at t>=6, after which its own
                        // BlanketScope `policy` runs untouched (NO injected commands for Cohort 1!).
                        let write_now = id == 0 && {inscribe} == 1 && t == 2;
                        let hold_c1 = id != 0 && t < 6;
                        store Mind__command[a] = if id == 0 {{
                          if write_now {{ 20 }} else {{ 0 }}
                        }} else {{
                          if hold_c1 {{ 0 }} else {{ Mind__command[a] }}
                        }};
                        store Mind__voice[a] = if id == 0 {{
                          if write_now {{ {sig_word} }} else {{ 0 }}
                        }} else {{
                          if hold_c1 {{ 0 }} else {{ Mind__voice[a] }}
                        }};
                        store Mind__distance[a] = if id == 0 {{ 0 }} else {{ Mind__distance[a] }};
                        shear cohort_tick[a] += 1;
                      }}
                    }}
                    dynamics settle"#
                ),
            )
    };

    #[derive(Clone)]
    struct TurnoverSnap {
        rows: [Row; 4],
        bindings: [i32; 4],
        heard: [i32; 4],
        spacing: [i32; 4],
        scroll_sight: [i32; 4],
        emission0: i32,
        scroll_ink0: i32,
    }

    let run_turnover = |w: &mut OracleWorker,
                        programs: &mut WatchPrograms,
                        gpu: &mut Option<GpuContext>,
                        src: &str|
     -> Vec<TurnoverSnap> {
        let linked = link_world(w, src);
        let mut hist = Vec::new();
        let rep = compare_all_paths(programs, w, &linked, 14, gpu, |_tick, world| {
            assert_five_conservation_laws_world(world)?;
            hist.push(TurnoverSnap {
                rows: std::array::from_fn(|a| owner_row(world, a).unwrap()),
                bindings: std::array::from_fn(|a| world.read_field("Mind__vocab_binding", a).unwrap()),
                heard: std::array::from_fn(|a| world.read_field("Mind__heard", a).unwrap()),
                spacing: std::array::from_fn(|a| world.read_field("Body__spacing", a).unwrap()),
                scroll_sight: std::array::from_fn(|a| world.read_field("scroll_sight", a).unwrap()),
                emission0: world.read_field("Body__emission", 0).unwrap(),
                scroll_ink0: world.read_field("scroll_ink", 0).unwrap(),
            });
            Ok(())
        });
        assert_all_six_paths(&rep, 14);
        hist
    };

    let pat_a = run_turnover(&mut w, &mut programs, &mut gpu, &turnover_world(1, 0x13572435));
    let pat_b = run_turnover(&mut w, &mut programs, &mut gpu, &turnover_world(1, 0x7654326B));
    let unseeded = run_turnover(&mut w, &mut programs, &mut gpu, &turnover_world(0, 0x13572435));

    // Phase 1 (Cohort 0 active, ticks 1..6): Cohort 0 inscribed physical scroll; Cohort 1 has ZERO contact!
    assert_ne!(pat_a[3].scroll_ink0, 0, "Cohort 0 failed to inscribe physical WaveScroll A");
    assert_ne!(pat_b[3].scroll_ink0, 0, "Cohort 0 failed to inscribe physical WaveScroll B");
    assert_ne!(pat_a[3].scroll_ink0, pat_b[3].scroll_ink0, "distinct Cohort 0 inscriptions must leave distinct physical ink");
    assert_eq!(unseeded[3].scroll_ink0, 0, "unseeded world must leave empty scroll_ink");
    for t in 0..=6 {
        for a in 1..4 {
            assert_eq!(pat_a[t].heard[a], 0, "Cohort 1 owner {a} heard Cohort 0 live at tick {t}!");
            assert_eq!(pat_a[t].scroll_sight[a], 0, "Cohort 1 owner {a} saw scroll before arrival at tick {t}!");
            assert_eq!(pat_a[t].bindings[a], 0, "Cohort 1 owner {a} bound before arrival at tick {t}!");
        }
    }

    // Phase 2 & 3 (Cohort 0 permanently retired from tick 7 onward; fresh Cohort 1 arrives):
    for t in 7..=14 {
        assert_eq!(pat_a[t].emission0, 0, "retired Cohort 0 emitted at tick {t}!");
        assert_eq!(pat_b[t].emission0, 0, "retired Cohort 0 emitted at tick {t}!");
        assert_eq!(pat_a[t].heard[1], 0, "Cohort 1 Agent 1 (pat_a) heard live audio at tick {t}");
        assert_eq!(pat_b[t].heard[1], 0, "Cohort 1 Agent 1 (pat_b) heard live audio at tick {t}");
    }

    // Fresh Unoccluded Cohort 1 (Agent 1) is unzoomed before arrival (spacing==2 at tick 6),
    // sees scroll_sight==0 during tick 7 arrival while still unzoomed, autonomously focuses
    // optical zoom via raw cmd 14 (spacing==1 by end of tick 7), then reads the physical
    // WaveScroll left by retired Cohort 0, acquires vocab_binding != 0, and distinguishes A vs B!
    assert_eq!(pat_a[6].spacing[1], 2, "Agent 1 must arrive unzoomed before autonomously issuing cmd 14");
    assert_eq!(pat_a[7].scroll_sight[1], 0, "unzoomed Agent 1 must NOT read scroll without optical zoom");
    assert_eq!(pat_a[7].spacing[1], 1, "Agent 1 must autonomously focus optical zoom (cmd 14) upon arrival");
    assert_eq!(pat_a[14].spacing[1], 1, "Agent 1 must remain optically focused");
    assert_eq!(pat_a[14].scroll_sight[1], pat_a[14].scroll_ink0, "zoomed Agent 1 failed to see physical scroll ink");
    assert_ne!(pat_a[14].bindings[1], 0, "Cohort 1 Agent 1 failed to acquire binding from physical WaveScroll");
    assert_ne!(pat_b[14].bindings[1], 0, "Cohort 1 Agent 1 failed to acquire binding from WaveScroll B");
    assert_ne!(
        pat_a[14].bindings[1], pat_b[14].bindings[1],
        "Cohort 1 Agent 1 failed to distinguish Cohort 0 WaveScroll Pattern A vs Pattern B!"
    );
    assert_ne!(pat_a[14].rows[1], pat_b[14].rows[1]);

    // Unseeded control: fresh unoccluded Agent 1 arrives & zooms in, sees empty scroll, binding == 0!
    assert_eq!(unseeded[14].spacing[1], 1, "unseeded Agent 1 must still autonomously focus zoom");
    assert_eq!(unseeded[14].scroll_sight[1], 0);
    assert_eq!(unseeded[14].bindings[1], 0, "unseeded Cohort 1 acquired spurious binding with empty shelf");

    // Stone-wall occluded (Agent 2) and Out-of-Range (Agent 3) Cohort 1 controls:
    // ZERO scroll sight, ZERO binding, BIT-IDENTICAL private/body rows across A vs B vs unseeded!
    for t in 0..=14 {
        for a in [2usize, 3usize] {
            assert_eq!(pat_a[t].scroll_sight[a], 0, "control owner {a} saw scroll at tick {t}");
            assert_eq!(pat_a[t].bindings[a], 0, "control owner {a} leaked binding at tick {t}");
            assert_eq!(pat_a[t].rows[a], pat_b[t].rows[a], "control owner {a} leaked A vs B at tick {t}");
            assert_eq!(pat_a[t].rows[a], unseeded[t].rows[a], "control owner {a} leaked seeded vs unseeded at tick {t}");
        }
    }
}

#[test]
fn phase43_actual_cohort_replacement_zero_inherited_mind_and_erased_scroll_control() {
    // True Cohort Replacement (#150 item 2):
    //   1. Cohort-0 writer runs in its own WrelaInstance for 6 ticks, inscribing a physical
    //      WaveScroll (`scroll_ink[0]`) with Pattern A (0x35) or Pattern B (0x6B) on Patch 0.
    //   2. Cohort 0 is completely removed/destroyed. A brand-new cold-started Cohort-1
    //      WrelaInstance is instantiated with ZERO inherited private history — EVERY single
    //      byte of `Mind__*`, `Sense__*`, and `Body__*` for all 4 slots is verified bit-identical
    //      to factory tick-0 `init_bytes` before Cohort 1 runs! Only physical Patch-level world
    //      fields (terrain, hydrology, botany, kiln, radiance) + `scroll_ink` are carried over.
    //   3. Cohort 1 runs its OWN unmodified BlanketScope `policy` (ZERO injected commands on
    //      Cohort-1 readers!): newly initialized unoccluded Agent 1 autonomously focuses optical
    //      zoom (`cmd == 14`), reads `scroll_ink[0]` via LOS+zoom with `Mind__heard[1] == 0` and
    //      Cohort 0 gone, acquires `Mind__vocab_binding[1] != 0`, and distinguishes Pattern A vs B.
    //   4. Erased-scroll control: on the EXACT SAME Pattern-A physical world snapshot with ONLY
    //      `scroll_ink` cleared to 0, the freshly initialized unoccluded reader still focuses
    //      optical zoom (`spacing == 1`), sees `scroll_sight == 0`, and acquires `vocab_binding == 0`!
    //   5. Newly initialized stone-wall occluded (Agent 2) and out-of-range (Agent 3) readers
    //      stay `scroll_sight == 0`, `vocab_binding == 0`, and bit-identical across A, B, and erased.
    let mut w = worker();

    let writer_world = |sig_word: i32| -> String {
        FRONTIER_WORLD
            .replace(
                "dynamics sense",
                r#"field w_tick[Agent] : i32 = 0 @world;
                dynamics mount_cohort0 @fast (locality: 0, rewind: none) {
                  for a: Agent {
                    let away = to_i32(a) != 0;
                    let c = if away { 2048 } else { 0 };
                    store pos[a] = vec3(to_fix16(c), to_fix16(c), to_fix16(c));
                  }
                }
                dynamics sense"#,
            )
            .replace(
                "dynamics settle",
                &format!(
                    r#"dynamics cohort0_write @fast (locality: 0, rewind: none) {{
                      for a: Agent {{
                        let write_now = to_i32(a) == 0 && w_tick[a] == 2;
                        store Mind__command[a] = if write_now {{ 20 }} else {{ 0 }};
                        store Mind__voice[a] = if write_now {{ {sig_word} }} else {{ 0 }};
                        store Mind__distance[a] = 0;
                        shear w_tick[a] += 1;
                      }}
                    }}
                    dynamics settle"#
                ),
            )
    };

    // Cohort-1 world: Agent 0 slot is permanently absent/silent at (2048, 2048, 2048);
    // fresh Cohort-1 readers (Agents 1, 2, 3) run unmodified BlanketScope `policy` (ZERO command overrides!).
    let reader_world = FRONTIER_WORLD
        .replace(
            "dynamics sense",
            r#"dynamics mount_cohort1 @fast (locality: 0, rewind: none) {
              for a: Agent {
                let id = to_i32(a);
                let x = if id == 0 { 2048 } else { if id == 2 { 256 } else { 0 } };
                let y = if id == 0 { 2048 } else { if id == 1 { 64 } else { if id == 3 { 1025 } else { 0 } } };
                let z = if id == 0 { 2048 } else { 0 };
                store pos[a] = vec3(to_fix16(x), to_fix16(y), to_fix16(z));
              }
            }
            dynamics sense"#,
        )
        .replace(
            "dynamics settle",
            r#"dynamics silence_absent_slot0 @fast (locality: 0, rewind: none) {
              for a: Agent {
                store Mind__command[a] = if to_i32(a) == 0 { 0 } else { Mind__command[a] };
                store Mind__voice[a] = if to_i32(a) == 0 { 0 } else { Mind__voice[a] };
              }
            }
            dynamics settle"#,
        );

    let run_cohort0_snapshot = |w: &mut OracleWorker, sig_word: i32| -> (Vec<u8>, serde_json::Value, i32) {
        let src = writer_world(sig_word);
        let linked = link_world(w, &src);
        let abi = w.request(Operation::Inspect, &linked, "abi").unwrap();
        assert!(abi.accepted, "{}", abi.metadata);
        let (mut vm, _) = instantiate_wasm(w, &src);
        for _ in 0..6 {
            vm.step_v2(100_000_000).unwrap();
            assert_five_conservation_laws_vm(&vm);
        }
        let ink: i32 = vm.read_field("scroll_ink", 0).unwrap();
        (vm.state().to_vec(), abi.metadata, ink)
    };

    let (snap_a, _abi_a, ink_a) = run_cohort0_snapshot(&mut w, 0x13572435);
    let (snap_b, _abi_b, ink_b) = run_cohort0_snapshot(&mut w, 0x7654326B);
    assert_eq!(ink_a, 0x35, "Cohort 0 failed to inscribe physical WaveScroll Pattern A");
    assert_eq!(ink_b, 0x6B, "Cohort 0 failed to inscribe physical WaveScroll Pattern B");
    assert_ne!(ink_a, ink_b);

    // Pre-compile Cohort-1 reader ABI once and launch brand-new cold-started WrelaInstances for each arm.
    let reader_linked = link_world(&mut w, &reader_world);
    let reader_abi = w.request(Operation::Inspect, &reader_linked, "abi").unwrap();
    assert!(reader_abi.accepted, "{}", reader_abi.metadata);
    let reader_manifest = CartridgeManifest::parse(&reader_abi.metadata).unwrap();
    let writer_linked_ref = link_world(&mut w, &writer_world(0x13572435));
    let writer_abi_ref = w.request(Operation::Inspect, &writer_linked_ref, "abi").unwrap();
    assert!(writer_abi_ref.accepted);

    #[derive(Clone)]
    struct ReplTick {
        rows: [Row; 4],
        bindings: [i32; 4],
        heard: [i32; 4],
        spacing: [i32; 4],
        scroll_sight: [i32; 4],
        emission0: i32,
        scroll_ink0: i32,
    }

    let copy_from_writer_to_reader = |dst: &mut [u8], src: &[u8], include_scroll_ink: bool| {
        const PHYSICAL_PATCH_FIELDS: &[&str] = &[
            "field.terrain_h",
            "field.bed_stratum",
            "field.sky_vapor",
            "field.surface_water",
            "field.soil_pore",
            "field.air_carbon",
            "field.soil_mineral",
            "field.plant_wood",
            "field.canopy_cm",
            "field.kiln_clay",
            "field.kiln_ceramic",
            "field.kiln_heat",
            "field.chem_energy",
            "field.patch_rad",
            "field.seep_delta",
        ];
        let src_cols = writer_abi_ref.metadata["columns"].as_array().unwrap();
        let dst_cols = reader_abi.metadata["columns"].as_array().unwrap();
        let mut copied = 0usize;
        for dc in dst_cols {
            let name = dc["name"].as_str().unwrap_or("");
            if dc["seg"].as_str() != Some("state") {
                continue;
            }
            let wanted = PHYSICAL_PATCH_FIELDS.contains(&name)
                || (include_scroll_ink && name == "field.scroll_ink");
            if wanted {
                let sc = src_cols
                    .iter()
                    .find(|c| c["name"].as_str() == Some(name) && c["seg"].as_str() == Some("state"))
                    .unwrap_or_else(|| panic!("missing source column {name}"));
                let s_off = sc["off"].as_u64().unwrap() as usize;
                let s_len = sc["bytes"].as_u64().unwrap() as usize;
                let d_off = dc["off"].as_u64().unwrap() as usize;
                let d_len = dc["bytes"].as_u64().unwrap() as usize;
                assert_eq!(s_len, d_len, "column width mismatch for {name}");
                dst[d_off..d_off + d_len].copy_from_slice(&src[s_off..s_off + s_len]);
                copied += 1;
            }
        }
        let expected = PHYSICAL_PATCH_FIELDS.len() + usize::from(include_scroll_ink);
        assert_eq!(copied, expected);
    };

    let run_fresh_cohort1 =
        |w: &mut OracleWorker, physical_snap: &[u8], include_scroll_ink: bool| -> Vec<ReplTick> {
            let (mut vm, fresh_init) = instantiate_wasm(w, &reader_world);
            copy_from_writer_to_reader(vm.state_mut(), physical_snap, include_scroll_ink);

            // ZERO inherited private history check: BEFORE tick 1 of Cohort 1 runs, EVERY single
            // Mind__, Sense__, and Body__ byte for ALL 4 slots MUST match factory tick-0 init_bytes!
            for a in 0..4 {
                for prefix in ["Mind__", "Sense__", "Body__"] {
                    assert_eq!(
                        reader_manifest.field_row(vm.state(), prefix, a).unwrap(),
                        reader_manifest.field_row(&fresh_init, prefix, a).unwrap(),
                        "Cohort 1 slot {a} inherited non-zero {prefix} state from Cohort 0!"
                    );
                }
            }

            let mut hist = Vec::new();
            let capture = |vm: &WrelaInstance| -> ReplTick {
                let rows = std::array::from_fn(|a| {
                    let mut r = reader_manifest.field_row(vm.state(), "Mind__", a).unwrap();
                    r.extend(
                        reader_manifest
                            .field_row(vm.state(), "Sense__sensorium", a)
                            .unwrap(),
                    );
                    r.extend(reader_manifest.field_row(vm.state(), "Body__", a).unwrap());
                    r
                });
                ReplTick {
                    rows,
                    bindings: std::array::from_fn(|a| vm.read_field("Mind__vocab_binding", a).unwrap()),
                    heard: std::array::from_fn(|a| vm.read_field("Mind__heard", a).unwrap()),
                    spacing: std::array::from_fn(|a| vm.read_field("Body__spacing", a).unwrap()),
                    scroll_sight: std::array::from_fn(|a| vm.read_field("scroll_sight", a).unwrap()),
                    emission0: vm.read_field("Body__emission", 0).unwrap(),
                    scroll_ink0: vm.read_field("scroll_ink", 0).unwrap(),
                }
            };
            hist.push(capture(&vm));
            for _ in 1..=8 {
                vm.step_v2(100_000_000).unwrap();
                assert_five_conservation_laws_vm(&vm);
                hist.push(capture(&vm));
            }
            hist
        };

    let c1_a = run_fresh_cohort1(&mut w, &snap_a, true);
    let c1_b = run_fresh_cohort1(&mut w, &snap_b, true);
    // Erased-scroll control on the EXACT SAME physical snapshot `snap_a` with ONLY `scroll_ink` cleared to 0!
    let c1_erased = run_fresh_cohort1(&mut w, &snap_a, false);

    // At t=0 (fresh cold start): zero inherited binding, unzoomed (spacing==2), scroll_ink matches arm.
    assert_eq!(c1_a[0].scroll_ink0, 0x35);
    assert_eq!(c1_b[0].scroll_ink0, 0x6B);
    assert_eq!(c1_erased[0].scroll_ink0, 0);
    assert_eq!(c1_a[0].spacing[1], 2, "fresh Cohort 1 Agent 1 must start unzoomed");
    assert_eq!(c1_a[0].bindings[1], 0, "fresh Cohort 1 Agent 1 must start with 0 vocab_binding");
    assert_eq!(c1_a[0].rows[1], c1_b[0].rows[1], "fresh Cohort 1 Agent 1 starts bit-identical across A vs B");
    assert_eq!(c1_a[0].rows[1], c1_erased[0].rows[1], "fresh Cohort 1 Agent 1 starts bit-identical across A vs erased");

    // Tick 1: unzoomed during `sense` -> scroll_sight == 0; Agent 1 autonomously focuses zoom (`cmd == 14`) -> spacing == 1!
    assert_eq!(c1_a[1].scroll_sight[1], 0, "unzoomed fresh Cohort 1 Agent 1 must not read scroll on tick 1");
    assert_eq!(c1_a[1].spacing[1], 1, "fresh Cohort 1 Agent 1 must autonomously focus optical zoom (cmd 14)");
    assert_eq!(c1_erased[1].spacing[1], 1, "erased-scroll fresh Agent 1 must also autonomously focus optical zoom");

    // Ticks 2..=8: Cohort 0 is completely absent (`emission0 == 0`, `heard[1] == 0`); newly initialized
    // unoccluded Agent 1 reads physical `scroll_ink[0]` via LOS+zoom, binds it, and distinguishes A vs B!
    for t in 1..=8 {
        assert_eq!(c1_a[t].emission0, 0, "absent Cohort 0 emitted at tick {t}");
        assert_eq!(c1_b[t].emission0, 0, "absent Cohort 0 emitted at tick {t}");
        assert_eq!(c1_a[t].heard[1], 0, "fresh Cohort 1 Agent 1 (A) heard audio at tick {t}");
        assert_eq!(c1_b[t].heard[1], 0, "fresh Cohort 1 Agent 1 (B) heard audio at tick {t}");
    }
    assert_eq!(c1_a[8].scroll_sight[1], 0x35);
    assert_eq!(c1_b[8].scroll_sight[1], 0x6B);
    assert_ne!(c1_a[8].bindings[1], 0, "fresh Cohort 1 Agent 1 failed to acquire Pattern A from physical scroll");
    assert_ne!(c1_b[8].bindings[1], 0, "fresh Cohort 1 Agent 1 failed to acquire Pattern B from physical scroll");
    assert_ne!(
        c1_a[8].bindings[1], c1_b[8].bindings[1],
        "fresh Cohort 1 Agent 1 failed to distinguish Pattern A vs Pattern B!"
    );
    assert_ne!(c1_a[8].rows[1], c1_b[8].rows[1]);

    // Erased-scroll control: exact same physical snapshot with scroll_ink cleared to 0 -> 0 binding!
    assert_eq!(c1_erased[8].scroll_sight[1], 0);
    assert_eq!(
        c1_erased[8].bindings[1], 0,
        "erased-scroll control acquired spurious vocab_binding despite scroll_ink == 0!"
    );

    // Stone-wall occluded (Agent 2) and Out-of-Range (Agent 3) fresh Cohort-1 controls:
    // ZERO scroll sight, ZERO binding, BIT-IDENTICAL across Pattern A, Pattern B, and Erased-Scroll!
    for t in 0..=8 {
        for a in [2usize, 3usize] {
            assert_eq!(c1_a[t].scroll_sight[a], 0, "fresh control owner {a} saw scroll at tick {t}");
            assert_eq!(c1_a[t].bindings[a], 0, "fresh control owner {a} leaked binding at tick {t}");
            assert_eq!(c1_a[t].rows[a], c1_b[t].rows[a], "fresh control owner {a} leaked A vs B at tick {t}");
            assert_eq!(c1_a[t].rows[a], c1_erased[t].rows[a], "fresh control owner {a} leaked A vs erased at tick {t}");
        }
    }
}
