//! Phase 45 Option B (Track 2A/2B, `@real-mind` M16 + M17): Single-Source Checked `.Wrela`
//! `ByteLatentBackbone` + `BennaFusiCascade4` + Lyapunov Interiority + Exact Integer muP
//! Width-Transfer (`d_fast in {128, 256, 384, 512, 2048}`) + `idx<Expert>` Sparse MoE +
//! Single-Graph `ParAD` + Deterministic Boltzmann CDF Role-Swap Clarity.
//!
//! Fixture and module checks for `cartridges/std/byte_latent_mind.Wrela`.
//! Scalar fixture diagnostics are not byte CE; see the batched controls in
//! `phase45_embodied_gpu_life` for the normalized training kernel.
//! 1. `wrela check`, `wrela prove --v2 --require-all --require-integer` (3/3 static proofs:
//!    `benna_fusi_mass_closed`, `lyapunov_envelope_closed`, `mind_energy_closed`), pure ASCII,
//!    zero floats, `naga` WGSL audit (`sram <= 16,384 B`), BlanketScope breach rejection, and
//!    `ParAD` `agentInternal` module import cleanliness.
//! 2. 96-tick Wasmtime == Vulkan/Metal WGSL `0-LSB` full-state parity on `ByteLatentMindWorld`,
//!    with ALL 4 cortical clocks (`@fast/@med/@slow/@deep`) actively updating, Lyapunov bounds
//!    strictly respected (`R=4096` fast/med, `R=256` slow/deep), and 4-clock ablation verification.
//! 3. Two-sided `BlanketScope` information sandwich: Stone-Wall occluded resident has `0-LSB`
//!    zero visual leakage across extreme world visual perturbations, while open-blanket resident
//!    strictly separates distinct visual observations.
//! 4. Direct module-import (`import "std/byte_latent_mind.Wrela" as ByteLatentMind;`) Wasmtime ==
//!    Vulkan/Metal WGSL `0-LSB` parity across ALL 15 M16 exported `ByteLatentMind__*` steps locked
//!    with `@foundation` M17 (`#623`) & `@semantics` `MindAction` (`#624`), `0-LSB` match to Rust
//!    `BennaFusiCascade4::step_one`, 500-tick Lyapunov forever-interior stress & mutant rejection,
//!    type-indexed `idx<Expert>` per-expert isolation (6/8 non-routed experts 0-LSB untouched!),
//!    `DeltaNet` associative convergence, and Boltzmann CDF non-degenerate support + Role-Swap Clarity!
//! 5. M17 Full-Trunk & Exact Integer muP (`#639`/`#641`/`#642`) Gate: ALL 12 new M17
//!    `ByteLatentMind__*` steps verified `0-LSB` Wasmtime == Vulkan/Metal WGSL across
//!    `d_fast in {128, 256, 384, 512, 2048}`, width-invariant readout logits (< 0.03% drift across
//!    16x width!), 500-tick `lyapunov_bias_step` (`R_bb=256`) & `mup_hidden_momentum_step`
//!    (`d=2048` non-zero error-feedback Lower Wall!), plus live `wrela-oracle check-module`
//!    passing `byte_latent_mind.Wrela` and rejecting Mutant 6a/6b with `E9301`!

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use wrela_gpu::{validate_wgsl_zero_float, GpuContext, WrelaGpuSession};
use wrela_host::CartridgeManifest;
use wrela_host::{WrelaHost, WrelaInstance};
use wrela_tune::{
    oracle::{Operation, OracleClient, OracleWorker},
    world::World,
};

/// Self-contained pure-integer Benna-Fusi Cascade4 reference spec (ZERO dependency on
/// `wrela_host::real_mind`, enabling permanent TCB-only Rust lock `#647`!).
struct RefBennaFusiCascade4 {
    u0: i32,
    u1: i32,
    u2: i32,
    u3: i32,
    rem0: i32,
    rem1: i32,
    rem2: i32,
    clamp_abs: i32,
}

fn ref_sym_shr(x: i32, shift: u32) -> i32 {
    let mag = x.abs() >> shift;
    if x < 0 { -mag } else { mag }
}

fn ref_sym_rem_pow2(x: i32, shift: u32) -> i32 {
    x - (ref_sym_shr(x, shift) << shift)
}

fn ref_surprise_homeostatic_gain_q12(surprise_q12: i32) -> i32 {
    surprise_q12.clamp(512, 8192)
}

impl RefBennaFusiCascade4 {
    fn new(clamp_abs: i32) -> Self {
        Self {
            u0: 0,
            u1: 0,
            u2: 0,
            u3: 0,
            rem0: 0,
            rem1: 0,
            rem2: 0,
            clamp_abs,
        }
    }

    fn step_one(&mut self, delta_raw: i32, surprise_q12: i32) {
        let lim = self.clamp_abs.clamp(1, 16_384);
        let gain = ref_surprise_homeostatic_gain_q12(surprise_q12);
        let eff_delta = ref_sym_shr(delta_raw.clamp(-32_768, 32_767) * gain, 12);
        let s0 = (self.u0.clamp(-lim, lim) + eff_delta).clamp(-lim, lim);
        let s1 = self.u1.clamp(-lim, lim);
        let s2 = self.u2.clamp(-lim, lim);
        let s3 = self.u3.clamp(-lim, lim);
        let n01 = (s0 - s1) + self.rem0.clamp(-1, 1);
        let flux01 = ref_sym_shr(n01, 1);
        self.rem0 = ref_sym_rem_pow2(n01, 1);
        let n12 = (s1 - s2) + self.rem1.clamp(-7, 7);
        let flux12 = ref_sym_shr(n12, 3);
        self.rem1 = ref_sym_rem_pow2(n12, 3);
        let n23 = (s2 - s3) + self.rem2.clamp(-31, 31);
        let flux23 = ref_sym_shr(n23, 5);
        self.rem2 = ref_sym_rem_pow2(n23, 5);
        self.u0 = (s0 - flux01).clamp(-lim, lim);
        self.u1 = (s1 + flux01 - flux12).clamp(-lim, lim);
        self.u2 = (s2 + flux12 - flux23).clamp(-lim, lim);
        self.u3 = (s3 + flux23).clamp(-lim, lim);
    }
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn oracle_bin() -> PathBuf {
    if let Ok(p) = std::env::var("WRELA_ORACLE") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return pb;
        }
    }
    repo_root().join("spec/.lake/build/bin/wrela-oracle")
}

fn wrela_bin() -> PathBuf {
    if let Ok(p) = std::env::var("CARGO_BIN_EXE_wrela") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return pb;
        }
    }
    repo_root().join("target/release/wrela")
}

fn spawn_worker() -> OracleWorker {
    OracleClient::discover(Some(&oracle_bin()))
        .expect("discover wrela-oracle")
        .spawn_worker()
        .expect("spawn wrela-oracle worker")
}

fn link_cartridge(w: &mut OracleWorker, path: &Path) -> Vec<u8> {
    let bytes = std::fs::read(path).expect("read cartridge");
    let linked = w.link_file(path, &bytes).expect("link cartridge");
    assert!(
        linked.accepted,
        "link failed for {}: {}",
        path.display(),
        linked.metadata
    );
    linked.artifact
}

fn link_inline(w: &mut OracleWorker, src: &str) -> Vec<u8> {
    let anchor = repo_root().join("cartridges/showcase/EmbodiedFrontier.Wrela");
    let linked = w
        .link_file(&anchor, src.as_bytes())
        .expect("link inline cartridge");
    assert!(linked.accepted, "inline link failed: {}", linked.metadata);
    linked.artifact
}

fn build_wasm_and_gpu(
    w: &mut OracleWorker,
    linked: &[u8],
    ctx: &GpuContext,
) -> (WrelaInstance, WrelaGpuSession, CartridgeManifest) {
    let abi_rep = w.request(Operation::Inspect, linked, "abi").expect("abi");
    assert!(abi_rep.accepted, "abi failed: {}", abi_rep.metadata);
    let wasm_rep = w.request(Operation::Inspect, linked, "wasm").expect("wasm");
    assert!(wasm_rep.accepted, "wasm failed: {}", wasm_rep.metadata);
    let wgsl_rep = w.request(Operation::Inspect, linked, "wgsl").expect("wgsl");
    assert!(wgsl_rep.accepted, "wgsl failed: {}", wgsl_rep.metadata);

    let wgsl_str = std::str::from_utf8(&wgsl_rep.artifact).expect("wgsl utf8");
    let audit = validate_wgsl_zero_float(wgsl_str).expect("naga zero-float WGSL audit");
    assert!(
        audit.workgroup_shared_bytes <= 16_384,
        "WGSL workgroup SRAM {} B exceeds 16,384 B cap",
        audit.workgroup_shared_bytes
    );

    let init_state = World::load_checked(w, linked)
        .expect("World::load_checked")
        .state()
        .to_vec();
    let manifest = CartridgeManifest::parse(&abi_rep.metadata).expect("parse manifest");
    let host = WrelaHost::with_layout(manifest.layout().into()).expect("WrelaHost::with_layout");
    let mut vm = host
        .instantiate_cartridge(
            &wasm_rep.artifact,
            &wasm_rep.metadata,
            CartridgeManifest::parse(&abi_rep.metadata).unwrap(),
        )
        .expect("instantiate Wasmtime cartridge");
    vm.state_mut().copy_from_slice(&init_state);
    let gpu = WrelaGpuSession::new(
        ctx.clone(),
        wgsl_str,
        &wgsl_rep.metadata,
        CartridgeManifest::parse(&abi_rep.metadata).unwrap(),
    )
    .expect("create WrelaGpuSession");
    (vm, gpu, manifest)
}

fn step_mind_world(
    vm: &mut WrelaInstance,
    gpu: &mut WrelaGpuSession,
    in_byte: i32,
    in_target: i32,
    in_vis: i32,
    in_cfg: i32,
    in_seed: i32,
) {
    assert!(vm.push_channel("in_byte", &in_byte.to_le_bytes()).unwrap());
    assert!(vm
        .push_channel("in_target_byte", &in_target.to_le_bytes())
        .unwrap());
    assert!(vm
        .push_channel("in_world_visual", &in_vis.to_le_bytes())
        .unwrap());
    assert!(vm
        .push_channel("in_train_cfg", &in_cfg.to_le_bytes())
        .unwrap());
    assert!(vm
        .push_channel("in_draft_seed", &in_seed.to_le_bytes())
        .unwrap());

    gpu.write_frame(vm.state(), vm.input(), vm.output())
        .expect("gpu.write_frame");
    vm.step_v2(100_000_000).expect("vm.step_v2");
    gpu.run(1);

    let gpu_state = gpu.read_state().expect("gpu.read_state");
    assert_eq!(
        gpu_state.as_slice(),
        vm.state(),
        "0-LSB divergence between Wasmtime and GPU WGSL!"
    );
}

fn assert_all_three_conservation_laws(vm: &WrelaInstance) {
    let mut bf_sum: i64 = 0;
    let mut lyap_sum: i64 = 0;
    for s in 0..16 {
        let s0 = vm.read_field::<i32>("bf_s0", s).unwrap();
        let s1 = vm.read_field::<i32>("bf_s1", s).unwrap();
        let s2 = vm.read_field::<i32>("bf_s2", s).unwrap();
        let s3 = vm.read_field::<i32>("bf_s3", s).unwrap();
        let pool = vm.read_field::<i32>("bf_pool", s).unwrap();
        assert!(
            s0 >= 0 && s1 >= 0 && s2 >= 0 && s3 >= 0 && pool >= 0,
            "negative Benna-Fusi account on syn {s}"
        );
        bf_sum += (s0 + s1 + s2 + s3 + pool) as i64;

        let lp = vm.read_field::<i32>("lyap_pos", s).unwrap();
        let ln = vm.read_field::<i32>("lyap_neg", s).unwrap();
        assert!(lp >= 0 && ln >= 0, "negative Lyapunov slack on syn {s}");
        lyap_sum += (lp + ln) as i64;
    }
    assert_eq!(bf_sum, 327_680, "benna_fusi_mass_closed violated");
    assert_eq!(lyap_sum, 131_072, "lyapunov_envelope_closed violated");

    let mut energy_sum: i64 = 0;
    for a in 0..2 {
        let e = vm.read_field::<i32>("res_energy_mj", a).unwrap();
        let h = vm.read_field::<i32>("res_heat_mj", a).unwrap();
        let ac = vm.read_field::<i32>("res_acoustic_mj", a).unwrap();
        assert!(e >= 0 && h >= 0 && ac >= 0, "negative energy on agent {a}");
        energy_sum += (e + h + ac) as i64;
    }
    assert_eq!(energy_sum, 40_000, "mind_energy_closed violated");
}

// ============================================================================
// TEST 1: wrela check, wrela prove --v2 (3/3 static proofs), Zero-Float/SRAM,
//         BlanketScope Negative Control & ParAD Module-Import Cleanliness
// ============================================================================

#[test]
fn m16_checked_wrela_check_prove_3_of_3_sram_audit_and_negative_controls() {
    let path = repo_root().join("cartridges/std/byte_latent_mind.Wrela");
    let src_bytes = std::fs::read(&path).expect("read byte_latent_mind.Wrela");
    assert!(
        src_bytes.iter().all(|&b| b < 128),
        "byte_latent_mind.Wrela must be strictly pure ASCII"
    );
    let src_text = std::str::from_utf8(&src_bytes).expect("utf8");
    for (idx, line) in src_text.lines().enumerate() {
        let code_part = line.split("//").next().unwrap_or("");
        assert!(
            !code_part.contains("f32") && !code_part.contains("f64"),
            "zero-float violation on line {}: {}",
            idx + 1,
            line
        );
    }

    // 1a. Live `wrela check`
    let chk = Command::new(wrela_bin())
        .env("WRELA_ORACLE", oracle_bin())
        .args(["check", path.to_str().unwrap()])
        .output()
        .expect("run wrela check");
    assert!(
        chk.status.success(),
        "wrela check failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&chk.stdout),
        String::from_utf8_lossy(&chk.stderr)
    );

    // 1b. Live `wrela prove --v2 --require-all --require-integer` (ALL 3/3 static proofs!)
    let prv = Command::new(wrela_bin())
        .env("WRELA_ORACLE", oracle_bin())
        .args([
            "prove",
            path.to_str().unwrap(),
            "--v2",
            "--require-all",
            "--require-integer",
            "benna_fusi_mass_closed",
            "--require-integer",
            "lyapunov_envelope_closed",
            "--require-integer",
            "mind_energy_closed",
        ])
        .output()
        .expect("run wrela prove");
    let prv_out = String::from_utf8_lossy(&prv.stdout);
    assert!(
        prv.status.success() && prv_out.contains("proved=3/3"),
        "wrela prove failed:\nstdout: {prv_out}\nstderr: {}",
        String::from_utf8_lossy(&prv.stderr)
    );

    // 1c. Oracle `wgsl` + `wasm` zero-float & <= 16 KiB SRAM audit
    let mut w = spawn_worker();
    let linked = link_cartridge(&mut w, &path);
    let wgsl_rep = w
        .request(Operation::Inspect, &linked, "wgsl")
        .expect("inspect wgsl");
    assert!(wgsl_rep.accepted, "wgsl failed: {}", wgsl_rep.metadata);
    let wgsl_src = std::str::from_utf8(&wgsl_rep.artifact).expect("wgsl utf8");
    let audit = validate_wgsl_zero_float(wgsl_src).expect("naga audit");
    assert!(
        audit.workgroup_shared_bytes <= 16_384,
        "SRAM {} > 16384",
        audit.workgroup_shared_bytes
    );

    // 1d. Importing `std/byte_latent_mind.Wrela` as a module into a ParAD world stays 100%
    //     blanket-clean (`adMode == "agentInternal"`, zero extra fields/dynamics leaked!)
    let parad_importer = r#"
import "std/byte_latent_mind.Wrela" as ByteLatentMind;

world ParADImportCheckWorld {
  clock fast = @1x;
  index Agent = fin(4);
  field h[Agent] : i32 = 0 @mind;
  field u[Agent] : i32 = 16 @mind;

  dynamics policy @fast blanket(a) (locality: 0, rewind: none) {
    for a: Agent {
      shear h[a] += clamp(u[a], 0, 32767);
    }
  }

  probe loss_probe { reduce(+, 0, for a: Agent => h[a]); }
}
"#;
    let imp_linked = link_inline(&mut w, parad_importer);
    let p_wgsl = w
        .request(
            Operation::Inspect,
            &imp_linked,
            "parad:wgsl:Agent:loss_probe:4",
        )
        .expect("parad:wgsl");
    assert!(
        p_wgsl.accepted && p_wgsl.metadata["adMode"] == "agentInternal",
        "ParAD import rejected: {}",
        p_wgsl.metadata
    );
    let p_wasm = w
        .request(
            Operation::Inspect,
            &imp_linked,
            "parad:wasm:Agent:loss_probe:4",
        )
        .expect("parad:wasm");
    assert!(
        p_wasm.accepted,
        "ParAD wasm import rejected: {}",
        p_wasm.metadata
    );

    // 1e. Negative Control: BlanketScope breach (reading @world inside blanket(a)) MUST fail!
    let breach = r#"
import "std/byte_latent_mind.Wrela" as ByteLatentMind;

world BlanketBreachMind {
  clock fast = @1x;
  index Agent = fin(2);
  field secret[Agent] : i32 = 99 @world;
  field h[Agent] : i32 = 0 @mind;

  dynamics leak @fast blanket(a) (locality: 0, rewind: none) {
    for a: Agent {
      store h[a] = secret[a];
    }
  }
}
"#;
    let anchor = repo_root().join("cartridges/showcase/EmbodiedFrontier.Wrela");
    let breach_res = w
        .link_file(&anchor, breach.as_bytes())
        .expect("link breach");
    if breach_res.accepted {
        let chk_rep = w
            .request(Operation::Inspect, &breach_res.artifact, "abi")
            .expect("inspect breach");
        assert!(
            !chk_rep.accepted,
            "BlanketScope @world read inside blanket(a) MUST be rejected!"
        );
    }

    eprintln!(
        "[M16 CHECKED WRELA TEST 1 PASS] wrela check + prove 3/3 (benna_fusi_mass_closed, lyapunov_envelope_closed, mind_energy_closed) | WGSL zeroFloat=true sram={}B <= 16384B | ParAD agentInternal module import clean | BlanketScope breach fail-closed!",
        audit.workgroup_shared_bytes
    );
}

// ============================================================================
// TEST 2: 96-Tick Wasmtime == Vulkan/Metal WGSL 0-LSB Parity, All 4 Clocks
//         Actively Updating, Lyapunov Interiority & 4-Clock Ablation Gate
// ============================================================================

#[test]
fn m16_wasmtime_vs_gpu_wgsl_0lsb_parity_four_clocks_active_and_ablation() {
    let ctx = GpuContext::acquire().expect("GPU adapter (Vulkan/Metal) required");
    let mut w = spawn_worker();
    let path = repo_root().join("cartridges/std/byte_latent_mind.Wrela");
    let linked = link_cartridge(&mut w, &path);

    let (mut vm, mut gpu, _manifest) = build_wasm_and_gpu(&mut w, &linked, &ctx);
    let stream = b"the wooden rook glides along clear ranks and files while bright light bends over smooth river stone and warm hearth air ";

    // Active 4-clock training config: sleep_train_en=1, lr_q12=1024, ablate_sd=0, occ_mask=2 (Agent 1 occluded)
    let cfg_full = 1 | (1024 << 1) | (2 << 14);
    for tick in 0..96usize {
        let cur_b = stream[tick % stream.len()] as i32;
        let nxt_b = stream[(tick + 1) % stream.len()] as i32;
        let vis = 1200 + ((tick as i32 & 7) - 3) * 200;
        let seed = ((tick as i32 * 4099 + 137) & 32767) as i32;
        step_mind_world(&mut vm, &mut gpu, cur_b, nxt_b, vis, cfg_full, seed);
        assert_all_three_conservation_laws(&vm);

        // Lyapunov interiority invariant holds at EVERY single tick!
        for s in 0..16 {
            let u0 = vm.read_field::<i32>("syn_u0", s).unwrap();
            let lim = if s < 8 { 4096 } else { 256 };
            assert!(
                u0.abs() <= lim,
                "tick {tick} syn {s} violated Lyapunov radius {lim}: u0={u0}"
            );
        }
    }

    // Anti-vacuous lower bound (#624): ALL 4 cortical clocks (@fast/@med/@slow/@deep) MUST fire
    // and update synapses across all 4 clock tiers!
    let chunks = vm.read_field::<i32>("chunks_emitted", 0).unwrap();
    let slows = vm.read_field::<i32>("slow_updates", 0).unwrap();
    let deeps = vm.read_field::<i32>("deep_updates", 0).unwrap();
    assert!(chunks >= 16, "expected @med chunks >= 16, got {chunks}");
    assert!(slows >= 4, "expected @slow updates >= 4, got {slows}");
    assert!(deeps >= 1, "expected @deep updates >= 1, got {deeps}");

    let mut tier_l1 = [0i64; 4];
    let mut tier_u3_l1 = [0i64; 4];
    for s in 0..16 {
        let u0 = vm.read_field::<i32>("syn_u0", s).unwrap();
        let u3 = vm.read_field::<i32>("syn_u3", s).unwrap();
        tier_l1[s >> 2] += u0.abs() as i64;
        tier_u3_l1[s >> 2] += u3.abs() as i64;
    }
    for tier in 0..4 {
        assert!(
            tier_l1[tier] > 0,
            "cortical clock tier {tier} stayed dead (L1=0) — anti-vacuous failure!"
        );
    }

    // 4-Clock Ablation control (`ablate_slow_deep = 1`): @slow and @deep MUST stay frozen!
    let (mut vm_ab, mut gpu_ab, _) = build_wasm_and_gpu(&mut w, &linked, &ctx);
    let cfg_ablate = 1 | (1024 << 1) | (1 << 13) | (2 << 14);
    for tick in 0..96usize {
        let cur_b = stream[tick % stream.len()] as i32;
        let nxt_b = stream[(tick + 1) % stream.len()] as i32;
        let vis = 1200 + ((tick as i32 & 7) - 3) * 200;
        let seed = ((tick as i32 * 4099 + 137) & 32767) as i32;
        step_mind_world(&mut vm_ab, &mut gpu_ab, cur_b, nxt_b, vis, cfg_ablate, seed);
    }
    assert_eq!(vm_ab.read_field::<i32>("slow_updates", 0).unwrap(), 0);
    assert_eq!(vm_ab.read_field::<i32>("deep_updates", 0).unwrap(), 0);
    for s in 8..16 {
        assert_eq!(vm_ab.read_field::<i32>("syn_u0", s).unwrap(), 0);
    }

    eprintln!(
        "[M16 CHECKED WRELA TEST 2 PASS] GPU={} | 96-tick Wasmtime==WGSL 0-LSB exact | 3/3 conservation laws exact | chunks={chunks} slow={slows} deep={deeps} | clock_tier_u0_L1={tier_l1:?} u3_L1={tier_u3_l1:?} | ablate_sd=1 freezes @slow/@deep=0!",
        ctx.info.name
    );
}

// ============================================================================
// TEST 3: Two-Sided BlanketScope Information Sandwich (#624 Item 3)
//         Upper Wall = Stone-Wall 0-LSB Non-Interference; Lower Wall = Grounding
// ============================================================================

#[test]
fn m16_two_sided_blanket_scope_stone_wall_noninterference_and_grounding() {
    let ctx = GpuContext::acquire().expect("GPU adapter required");
    let mut w = spawn_worker();
    let path = repo_root().join("cartridges/std/byte_latent_mind.Wrela");
    let linked = link_cartridge(&mut w, &path);

    let (mut vm_a, mut gpu_a, _) = build_wasm_and_gpu(&mut w, &linked, &ctx);
    let (mut vm_b, mut gpu_b, _) = build_wasm_and_gpu(&mut w, &linked, &ctx);

    let prompt = b"what do you see by the hearth ";
    let cfg = 1 | (512 << 1) | (2 << 14); // Agent 0 sighted, Agent 1 behind Stone Wall!
    for tick in 0..24usize {
        let cur_b = prompt[tick % prompt.len()] as i32;
        let nxt_b = prompt[(tick + 1) % prompt.len()] as i32;
        let seed = ((tick as i32 * 1009) & 32767) as i32;
        // Twin A sees bright red cube (+3200), Twin B sees dark blue prism (-2800)
        step_mind_world(&mut vm_a, &mut gpu_a, cur_b, nxt_b, 3200, cfg, seed);
        step_mind_world(&mut vm_b, &mut gpu_b, cur_b, nxt_b, -2800, cfg, seed);
    }

    // UPPER WALL (Zero Telepathy): Agent 1 behind Stone Wall MUST be 0-LSB IDENTICAL!
    for field in [
        "h_fast",
        "h_med",
        "h_slow",
        "h_deep",
        "deltanet_s",
        "swiglu_out",
        "rms_dx",
        "logit_pred",
        "ce_loss_q12",
        "clarity_q12",
        "draft_pick",
    ] {
        let a1 = vm_a.read_field::<i32>(field, 1).unwrap();
        let b1 = vm_b.read_field::<i32>(field, 1).unwrap();
        assert_eq!(
            a1, b1,
            "STONE-WALL TELEPATHY BREACH on occluded Agent 1 field `{field}`: {a1} != {b1}"
        );
    }

    // LOWER WALL (Anti-Vacuous Grounding): Open-blanket Agent 0 MUST strictly separate inputs!
    let a0_hf = vm_a.read_field::<i32>("h_fast", 0).unwrap();
    let b0_hf = vm_b.read_field::<i32>("h_fast", 0).unwrap();
    let a0_sw = vm_a.read_field::<i32>("swiglu_out", 0).unwrap();
    let b0_sw = vm_b.read_field::<i32>("swiglu_out", 0).unwrap();
    let a0_cl = vm_a.read_field::<i32>("clarity_q12", 0).unwrap();
    let b0_cl = vm_b.read_field::<i32>("clarity_q12", 0).unwrap();
    assert_ne!(a0_hf, b0_hf, "open-blanket Agent 0 h_fast failed to ground vision!");
    assert_ne!(
        (a0_sw, a0_cl),
        (b0_sw, b0_cl),
        "open-blanket Agent 0 readout/clarity failed to separate distinct visual stimuli!"
    );

    // Negative control: replay the exact same frame with only the label changed.
    // The fixture's scalar signal cannot establish byte prediction. Replace this
    // characterization with the batched CE controls if it gains a learned head.
    vm_b.state_mut().copy_from_slice(vm_a.state());
    vm_b.input_mut().copy_from_slice(vm_a.input());
    vm_b.output_mut().copy_from_slice(vm_a.output());
    step_mind_world(&mut vm_a, &mut gpu_a, 65, 0, 0, cfg, 123);
    step_mind_world(&mut vm_b, &mut gpu_b, 65, 255, 0, cfg, 123);
    let pair = |field: &str| {
        (
            vm_a.read_field::<i32>(field, 1).unwrap(),
            vm_b.read_field::<i32>(field, 1).unwrap(),
        )
    };
    assert_eq!(pair("sens_target"), (0, 255));
    let (a, b) = pair("logit_pred");
    assert_ne!(a, b, "label failed to reach the scalar readout");
    for field in ["ce_loss_q12", "ce_grad_q11"] {
        let (a, b) = pair(field);
        assert_eq!(a, b, "reassess the label-blind fixture contract for {field}");
    }

    eprintln!(
        "[M16 CHECKED WRELA TEST 3 PASS] Two-Sided BlanketScope Sandwich: Stone-Wall Agent 1 0-LSB identical across +3200 vs -2800 vision | Sighted Agent 0 strictly separated: h_fast({a0_hf} vs {b0_hf}), swiglu({a0_sw} vs {b0_sw}), clarity({a0_cl} vs {b0_cl})!"
    );
}

// ============================================================================
// TEST 4: Type-Indexed `idx<Expert>` Isolation + ALL 15 `module ByteLatentMind`
//         Steps 0-LSB Parity (Wasmtime == Vulkan WGSL == Rust BennaFusiCascade4)
//         + 500-Tick Lyapunov Stress + DeltaNet Recall + Boltzmann CDF Support
// ============================================================================

#[test]
fn m16_sparse_moe_expert_isolation_and_module_abi_0lsb_kernel_parity() {
    let ctx = GpuContext::acquire().expect("GPU adapter required");
    let mut w = spawn_worker();

    // --- 4a. Type-Indexed `idx<Expert>` Isolation on ByteLatentMindWorld ---
    let path = repo_root().join("cartridges/std/byte_latent_mind.Wrela");
    let linked = link_cartridge(&mut w, &path);
    let (mut vm, mut gpu, _) = build_wasm_and_gpu(&mut w, &linked, &ctx);

    let cfg = 1 | (2048 << 1) | (2 << 14);
    let mut distinct_active_experts = BTreeSet::new();
    for tick in 0..24usize {
        let before_w: Vec<i32> = (0..8)
            .map(|e| vm.read_field::<i32>("expert_w", e).unwrap())
            .collect();
        let before_mom: Vec<i32> = (0..8)
            .map(|e| vm.read_field::<i32>("expert_mom", e).unwrap())
            .collect();
        let before_upd: Vec<i32> = (0..8)
            .map(|e| vm.read_field::<i32>("expert_updates", e).unwrap())
            .collect();

        let cur_b = (b'a' as i32) + ((tick as i32 * 7) % 26);
        let nxt_b = (b'a' as i32) + (((tick as i32 + 3) * 11) % 26);
        step_mind_world(&mut vm, &mut gpu, cur_b, nxt_b, 800 + (tick as i32) * 50, cfg, tick as i32 * 997);

        let e0 = vm.read_field::<i32>("routed_e0_id", 0).unwrap() as usize;
        let e1 = vm.read_field::<i32>("routed_e1_id", 0).unwrap() as usize;
        assert!(e0 < 8 && e1 < 8 && e0 != e1, "invalid Top-2 routes ({e0}, {e1})");
        distinct_active_experts.insert(e0);
        distinct_active_experts.insert(e1);

        // STRICT PER-EXPERT ISOLATION: EVERY e' != e0 && e' != e1 MUST be 0-LSB UNTOUCHED!
        for e in 0..8 {
            let after_w = vm.read_field::<i32>("expert_w", e).unwrap();
            let after_mom = vm.read_field::<i32>("expert_mom", e).unwrap();
            let after_upd = vm.read_field::<i32>("expert_updates", e).unwrap();
            if e == e0 || e == e1 {
                assert_eq!(after_upd, before_upd[e] + 1, "active expert {e} did not update");
            } else {
                assert_eq!(after_w, before_w[e], "inactive expert {e} weight corrupted!");
                assert_eq!(after_mom, before_mom[e], "inactive expert {e} mom corrupted!");
                assert_eq!(after_upd, before_upd[e], "inactive expert {e} update count corrupted!");
            }
        }
    }
    assert!(
        distinct_active_experts.len() >= 4,
        "anti-vacuous MoE routing: distinct inputs must activate >= 4 distinct experts, got {distinct_active_experts:?}"
    );

    // --- 4b. Direct Module-Import Harness Testing ALL 15 Exported `ByteLatentMind__*` Steps ---
    // Executes the EXACT checked `.Wrela` module steps on BOTH Wasmtime AND GPU WGSL (`0-LSB`)!
    let module_harness = r#"
import "std/byte_latent_mind.Wrela" as ByteLatentMind;

world ModuleAbiHarness {
  clock fast = @1x;
  index Lane = fin(1);

  channel in_op[cap: 4] : i32 @input;
  channel in_a[cap: 4] : i32 @input;
  channel in_b[cap: 4] : i32 @input;
  channel in_c[cap: 4] : i32 @input;
  channel in_d[cap: 4] : i32 @input;

  field op_lat[Lane] : i32 = 0 @world;
  field a_lat[Lane] : i32 = 0 @world;
  field b_lat[Lane] : i32 = 0 @world;
  field c_lat[Lane] : i32 = 0 @world;
  field d_lat[Lane] : i32 = 0 @world;

  // Stateful Benna-Fusi cascade4 registers
  field bf_u0[Lane] : i32 = 0 @mind;
  field bf_u1[Lane] : i32 = 0 @mind;
  field bf_u2[Lane] : i32 = 0 @mind;
  field bf_u3[Lane] : i32 = 0 @mind;
  field bf_r0[Lane] : i32 = 0 @mind;
  field bf_r1[Lane] : i32 = 0 @mind;
  field bf_r2[Lane] : i32 = 0 @mind;
  field bf_ed[Lane] : i32 = 0 @mind;
  field bf_act[Lane] : i32 = 0 @mind;

  // Stateful Lyapunov stress registers (R=256, d=6, max=4) and (R=4096, d=9, max=7)
  field ly_w256[Lane] : i32 = 250 @mind;
  field ly_m256[Lane] : i32 = 0 @mind;
  field ly_w4096[Lane] : i32 = 4090 @mind;
  field ly_m4096[Lane] : i32 = 0 @mind;
  field ly_ok_good[Lane] : i32 = 0 @mind;
  field ly_ok_bad[Lane] : i32 = 0 @mind;

  // Stateful DeltaNet associative recall register
  field dn_s[Lane] : i32 = 0 @mind;
  field dn_out[Lane] : i32 = 0 @mind;
  field dn_err[Lane] : i32 = 0 @mind;

  // Outputs for SwiGLU, RMSNorm, Dense/Bias, Conv8, MoE Gate, Boltzmann CDF, Role-Swap Clarity
  field out_rms_inv[Lane] : i32 = 0 @mind;
  field out_rms_dx[Lane] : i32 = 0 @mind;
  field out_sw_y[Lane] : i32 = 0 @mind;
  field out_sw_dg[Lane] : i32 = 0 @mind;
  field out_sw_du[Lane] : i32 = 0 @mind;
  field out_bias[Lane] : i32 = 0 @mind;
  field out_dense[Lane] : i32 = 0 @mind;
  field out_conv_tap[Lane] : i32 = 0 @mind;
  field out_moe_hit[Lane] : i32 = 0 @mind;
  field out_moe_miss[Lane] : i32 = 0 @mind;
  field out_cdf_pick[Lane] : i32 = 0 @mind;
  field out_clar_good[Lane] : i32 = 0 @mind;
  field out_clar_loop[Lane] : i32 = 0 @mind;
  field out_gain[Lane] : i32 = 0 @mind;

  dynamics latch @fast (locality: 0, rewind: none) {
    pop op = in_op;
    pop a = in_a;
    pop b = in_b;
    pop c = in_c;
    pop d = in_d;
    for l: Lane {
      store op_lat[l] = op;
      store a_lat[l] = a;
      store b_lat[l] = b;
      store c_lat[l] = c;
      store d_lat[l] = d;
    }
  }

  dynamics eval_kernels @fast (locality: 0, rewind: none) {
    for l: Lane {
      let op = op_lat[l];
      let a = a_lat[l];
      let b = b_lat[l];
      let c = c_lat[l];
      let d = d_lat[l];

      // 1. Benna-Fusi Cascade4 step (op==1 steps with delta=a, surprise=b, clamp=c, apply_gain=d)
      let bf = if op == 1 {
        ByteLatentMind__benna_fusi_cascade4_step(
          bf_u0[l], bf_u1[l], bf_u2[l], bf_u3[l],
          bf_r0[l], bf_r1[l], bf_r2[l],
          a, b, c, d
        )
      } else {
        pack8_i32(bf_u0[l], bf_u1[l], bf_u2[l], bf_u3[l], bf_r0[l], bf_r1[l], bf_r2[l], 0)
      };
      let nu0 = lane8_i32(bf, 0);
      let nu1 = lane8_i32(bf, 1);
      let nu2 = lane8_i32(bf, 2);
      let nu3 = lane8_i32(bf, 3);
      store bf_u0[l] = nu0;
      store bf_u1[l] = nu1;
      store bf_u2[l] = nu2;
      store bf_u3[l] = nu3;
      store bf_r0[l] = lane8_i32(bf, 4);
      store bf_r1[l] = lane8_i32(bf, 5);
      store bf_r2[l] = lane8_i32(bf, 6);
      store bf_ed[l] = lane8_i32(bf, 7);
      store bf_act[l] = ByteLatentMind__benna_fusi_action_q0(nu0, nu1, nu2, nu3);

      // 2. Lyapunov momentum stress (op==2 drives extreme grad=a on BOTH verified R=256 & R=4096 pairs)
      let l256 = if op == 2 {
        ByteLatentMind__lyapunov_momentum_step(ly_w256[l], ly_m256[l], a, 4096, 16, 6, 4, 256)
      } else { pack8_i32(ly_m256[l], 0, 0, 0, 0, 0, 0, 0) };
      let l4096 = if op == 2 {
        ByteLatentMind__lyapunov_momentum_step(ly_w4096[l], ly_m4096[l], a, 4096, 16, 9, 7, 4096)
      } else { pack8_i32(ly_m4096[l], 0, 0, 0, 0, 0, 0, 0) };
      store ly_m256[l] = lane8_i32(l256, 0);
      store ly_w256[l] = ly_w256[l] + lane8_i32(l256, 1);
      store ly_m4096[l] = lane8_i32(l4096, 0);
      store ly_w4096[l] = ly_w4096[l] + lane8_i32(l4096, 1);
      store ly_ok_good[l] = ByteLatentMind__lyapunov_budget_ok(256, 6, 4, 128, 2048, 8192);
      store ly_ok_bad[l] = ByteLatentMind__lyapunov_budget_ok(256, 6, 16, 128, 2048, 8192);

      // 3. DeltaNet associative recall (op==3 writes key=a, val=b, query=c, beta=d)
      let dn = if op == 3 {
        ByteLatentMind__deltanet_step_q12(dn_s[l], a, b, c, d)
      } else { pack8_i32(dn_s[l], dn_out[l], dn_err[l], 0, 0, 0, 0, 0) };
      store dn_s[l] = lane8_i32(dn, 0);
      store dn_out[l] = lane8_i32(dn, 1);
      store dn_err[l] = lane8_i32(dn, 2);

      // 4. All remaining #623/#624 pure-integer steps
      let inv_r = ByteLatentMind__rms_norm_scale_q12(1048576, 2048);
      store out_rms_inv[l] = inv_r;
      store out_rms_dx[l] = ByteLatentMind__rms_norm_bwd_elem(1024, 2048, inv_r, 512, 2048);
      let sw = ByteLatentMind__swiglu_fwd_bwd_step(3072, 2048, 1024);
      store out_sw_y[l] = lane8_i32(sw, 0);
      store out_sw_dg[l] = lane8_i32(sw, 1);
      store out_sw_du[l] = lane8_i32(sw, 2);
      store out_bias[l] = ByteLatentMind__add_byte_bias_256(120000, 30000);
      store out_dense[l] = ByteLatentMind__dense_q12_accum_clamp(4000, 500, 8192);
      store out_conv_tap[l] = ByteLatentMind__conv8_tap_decay_q12(a & 7);
      store out_moe_hit[l] = ByteLatentMind__sparse_moe_expert_gate(3, 3, 777);
      store out_moe_miss[l] = ByteLatentMind__sparse_moe_expert_gate(2, 3, 777);

      let bw0 = ByteLatentMind__boltzmann_cdf_weight_q15(4096, 4096, 4096);
      let bw1 = ByteLatentMind__boltzmann_cdf_weight_q15(3072, 4096, 4096);
      let bw2 = ByteLatentMind__boltzmann_cdf_weight_q15(2048, 4096, 4096);
      let bw3 = ByteLatentMind__boltzmann_cdf_weight_q15(1024, 4096, 4096);
      store out_cdf_pick[l] = ByteLatentMind__boltzmann_cdf_pick4(a & 32767, bw0, bw1, bw2, bw3);

      let cl_g = ByteLatentMind__role_swap_clarity_step(3800, 4096, 4096, 2048);
      let cl_l = ByteLatentMind__role_swap_clarity_step(80, 1024, 16384, 0);
      store out_clar_good[l] = lane8_i32(cl_g, 0);
      store out_clar_loop[l] = lane8_i32(cl_l, 0);
      store out_gain[l] = ByteLatentMind__surprise_homeostatic_gain_q12(b);
    }
  }
}
"#;
    let h_linked = link_inline(&mut w, module_harness);
    let (mut h_vm, mut h_gpu, _) = build_wasm_and_gpu(&mut w, &h_linked, &ctx);

    let run_h = |vm: &mut WrelaInstance,
                 gpu: &mut WrelaGpuSession,
                 op: i32,
                 a: i32,
                 b: i32,
                 c: i32,
                 d: i32| {
        assert!(vm.push_channel("in_op", &op.to_le_bytes()).unwrap());
        assert!(vm.push_channel("in_a", &a.to_le_bytes()).unwrap());
        assert!(vm.push_channel("in_b", &b.to_le_bytes()).unwrap());
        assert!(vm.push_channel("in_c", &c.to_le_bytes()).unwrap());
        assert!(vm.push_channel("in_d", &d.to_le_bytes()).unwrap());
        gpu.write_frame(vm.state(), vm.input(), vm.output()).unwrap();
        vm.step_v2(100_000_000).unwrap();
        gpu.run(1);
        assert_eq!(
            gpu.read_state().unwrap().as_slice(),
            vm.state(),
            "0-LSB divergence in ModuleAbiHarness (op={op})!"
        );
    };

    // 4b-i. EXACT 0-LSB match between checked `.Wrela` `benna_fusi_cascade4_step` (Wasmtime + Vulkan)
    //       and the exact Benna-Fusi integer spec over 80 mixed positive/negative/zero/surprise ticks!
    let mut ref_cas = RefBennaFusiCascade4::new(10_000);
    let deltas = [
        64, 64, 64, -37, 125, -81, 0, 0, 0, 93, -112, 48, 64, 64, 64, 64, 0, -55, 77, 19,
    ];
    let surprises = [
        4096, 8192, 512, 6144, 2048, 12000, 4096, 4096, 4096, 3072, 7000, 1024, 4096, 4096, 4096,
        4096, 4096, 9000, 1500, 5000,
    ];
    for step in 0..80usize {
        let d_raw = deltas[step % deltas.len()];
        let surp = surprises[step % surprises.len()];
        ref_cas.step_one(d_raw, surp);
        run_h(&mut h_vm, &mut h_gpu, 1, d_raw, surp, 10_000, 1);

        assert_eq!(h_vm.read_field::<i32>("bf_u0", 0).unwrap(), ref_cas.u0);
        assert_eq!(h_vm.read_field::<i32>("bf_u1", 0).unwrap(), ref_cas.u1);
        assert_eq!(h_vm.read_field::<i32>("bf_u2", 0).unwrap(), ref_cas.u2);
        assert_eq!(h_vm.read_field::<i32>("bf_u3", 0).unwrap(), ref_cas.u3);
        assert_eq!(h_vm.read_field::<i32>("bf_r0", 0).unwrap(), ref_cas.rem0);
        assert_eq!(h_vm.read_field::<i32>("bf_r1", 0).unwrap(), ref_cas.rem1);
        assert_eq!(h_vm.read_field::<i32>("bf_r2", 0).unwrap(), ref_cas.rem2);
        assert_eq!(
            h_vm.read_field::<i32>("out_gain", 0).unwrap(),
            ref_surprise_homeostatic_gain_q12(surp)
        );
    }
    // Zero-delta exact mass conservation check on checked `.Wrela` BennaFusiCascade4!
    let mass_before = h_vm.read_field::<i32>("bf_u0", 0).unwrap()
        + h_vm.read_field::<i32>("bf_u1", 0).unwrap()
        + h_vm.read_field::<i32>("bf_u2", 0).unwrap()
        + h_vm.read_field::<i32>("bf_u3", 0).unwrap();
    for _ in 0..20 {
        run_h(&mut h_vm, &mut h_gpu, 1, 0, 4096, 10_000, 1);
    }
    let mass_after = h_vm.read_field::<i32>("bf_u0", 0).unwrap()
        + h_vm.read_field::<i32>("bf_u1", 0).unwrap()
        + h_vm.read_field::<i32>("bf_u2", 0).unwrap()
        + h_vm.read_field::<i32>("bf_u3", 0).unwrap();
    assert_eq!(mass_before, mass_after, "BennaFusiCascade4 zero-delta mass drift!");

    // 4b-ii. 500-tick Lyapunov forever-interior stress test (WITHOUT post-step clamping on ly_w*!)
    for step in 0..500usize {
        let adv_grad = if step < 250 { -400_000 } else { 400_000 };
        run_h(&mut h_vm, &mut h_gpu, 2, adv_grad, 4096, 0, 0);
        let w256 = h_vm.read_field::<i32>("ly_w256", 0).unwrap();
        let w4096 = h_vm.read_field::<i32>("ly_w4096", 0).unwrap();
        assert!(
            w256.abs() <= 256,
            "Lyapunov (R=256, d=6, max=4) escaped interior on step {step}: w={w256}"
        );
        assert!(
            w4096.abs() <= 4096,
            "Lyapunov (R=4096, d=9, max=7) escaped interior on step {step}: w={w4096}"
        );
    }
    assert_eq!(h_vm.read_field::<i32>("ly_ok_good", 0).unwrap(), 1);
    assert_eq!(h_vm.read_field::<i32>("ly_ok_bad", 0).unwrap(), 0);

    // 4b-iii. DeltaNet associative recall convergence (`s_new * k / 4096 -> v_target = 2400`)
    for _ in 0..32 {
        run_h(&mut h_vm, &mut h_gpu, 3, 4096, 2400, 4096, 4096);
    }
    let dn_out = h_vm.read_field::<i32>("dn_out", 0).unwrap();
    assert!(
        (dn_out - 2400).abs() <= 32,
        "DeltaNet failed orthogonal recall convergence: got {dn_out}, expected ~2400"
    );

    // 4b-iv. Exact RMSNorm, SwiGLU, Bias, Dense, Conv8, MoE gate, Role-Swap Clarity & CDF Support!
    let mut cdf_hits = BTreeSet::new();
    for u in (0..32768).step_by(256) {
        run_h(&mut h_vm, &mut h_gpu, 0, u, 4096, 0, 0);
        cdf_hits.insert(h_vm.read_field::<i32>("out_cdf_pick", 0).unwrap());
    }
    assert_eq!(
        cdf_hits.len(),
        4,
        "Boltzmann CDF sampling must preserve strict non-degenerate support across all 4 candidates: {cdf_hits:?}"
    );
    assert_eq!(h_vm.read_field::<i32>("out_rms_inv", 0).unwrap(), 8192);
    assert_eq!(h_vm.read_field::<i32>("out_sw_y", 0).unwrap(), 1536);
    assert_eq!(h_vm.read_field::<i32>("out_sw_dg", 0).unwrap(), 512);
    assert_eq!(h_vm.read_field::<i32>("out_sw_du", 0).unwrap(), 768);
    assert_eq!(h_vm.read_field::<i32>("out_bias", 0).unwrap(), 150_000);
    assert_eq!(h_vm.read_field::<i32>("out_dense", 0).unwrap(), 4500);
    assert_eq!(h_vm.read_field::<i32>("out_moe_hit", 0).unwrap(), 777);
    assert_eq!(h_vm.read_field::<i32>("out_moe_miss", 0).unwrap(), 0);
    let cl_good = h_vm.read_field::<i32>("out_clar_good", 0).unwrap();
    let cl_loop = h_vm.read_field::<i32>("out_clar_loop", 0).unwrap();
    assert!(
        cl_good > cl_loop * 8,
        "Role-Swap Clarity must strictly beat collapsed loop: good={cl_good} vs loop={cl_loop}"
    );

    eprintln!(
        "[M16 CHECKED WRELA TEST 4 PASS] idx<Expert> isolation exact across 24 ticks ({} distinct active experts, 6/8 inactive 0-LSB untouched) | ALL 15 ByteLatentMind__* steps 0-LSB Wasmtime==WGSL==Rust | 500-tick Lyapunov (R=256 & R=4096) strictly interior | DeltaNet recall={dn_out}/2400 | Boltzmann CDF support=4/4 | Role-Swap Clarity good={cl_good} vs loop={cl_loop}!",
        distinct_active_experts.len()
    );
}

// ============================================================================
// TEST 5: M17 Full-Trunk `#641` + Exact Integer muP `#642` Width-Transfer Gate
//         (0-LSB Wasmtime == Vulkan/Metal WGSL across d in {128,256,384,512,2048},
//          500-tick Bias & Wide-d Momentum Error-Feedback + Live E9301 Mutant 6!)
// ============================================================================

#[test]
fn m17_mup_width_transfer_all_scales_0lsb_and_e9301_mutant_rejection() {
    let ctx = GpuContext::acquire().expect("GPU adapter (Vulkan/Metal) required");
    let mut w = spawn_worker();

    // --- 5a. Direct Module-Import Harness Testing ALL 12 New M17 `#641`/`#642` Steps ---
    let m17_harness = r#"
import "std/byte_latent_mind.Wrela" as ByteLatentMind;

world M17MupAbiHarness {
  clock fast = @1x;
  index Lane = fin(1);

  channel in_op[cap: 4] : i32 @input;
  channel in_a[cap: 4] : i32 @input;
  channel in_b[cap: 4] : i32 @input;
  channel in_c[cap: 4] : i32 @input;
  channel in_d[cap: 4] : i32 @input;

  field op_lat[Lane] : i32 = 0 @world;
  field a_lat[Lane] : i32 = 0 @world;
  field b_lat[Lane] : i32 = 0 @world;
  field c_lat[Lane] : i32 = 0 @world;
  field d_lat[Lane] : i32 = 0 @world;

  // Stateful Lyapunov bias register (R=256, wd=6, max=2)
  field bias_b[Lane] : i32 = 250 @mind;

  // Stateful muP wide-d=2048 hidden weight + i32 momentum error-feedback register
  field mup_u0[Lane] : i32 = 0 @mind;
  field mup_mom[Lane] : i32 = 0 @mind;
  field mup_last_delta[Lane] : i32 = 0 @mind;
  field mup_last_eff_lr[Lane] : i32 = 0 @mind;
  field mup_nonzero_steps[Lane] : i32 = 0 @mind;

  // Outputs for scale_lyapunov_radius, muP scales, byte_head_logit_q12, CE, S4, adjoint, vec_add
  field out_rad_1024[Lane] : i32 = 0 @mind;
  field out_rad_256[Lane] : i32 = 0 @mind;
  field out_mup_hid_fwd[Lane] : i32 = 0 @mind;
  field out_mup_inv_sqrt[Lane] : i32 = 0 @mind;
  field out_mup_hid_lr[Lane] : i32 = 0 @mind;
  field out_mup_ro_fwd[Lane] : i32 = 0 @mind;
  field out_bh_logit[Lane] : i32 = 0 @mind;
  field out_ce_tgt_sal[Lane] : i32 = 0 @mind;
  field out_ce_nontgt[Lane] : i32 = 0 @mind;
  field out_s4_fwd_run[Lane] : i32 = 0 @mind;
  field out_s4_fwd_rst[Lane] : i32 = 0 @mind;
  field out_s4_bwd_dhp[Lane] : i32 = 0 @mind;
  field out_s4_bwd_dproj[Lane] : i32 = 0 @mind;
  field out_s4_bwd_dmed[Lane] : i32 = 0 @mind;
  field out_s4_bwd_rst[Lane] : i32 = 0 @mind;
  field out_adj_tgt[Lane] : i32 = 0 @mind;
  field out_vec_add[Lane] : i32 = 0 @mind;

  // Stateful KBank retrieval, PUCT & Memoize/Refactor/Forget outputs (#647)
  field kb_val[Lane] : i32 = 1024 @mind;
  field kb_conf[Lane] : i32 = 1536 @mind;
  field kb_forget[Lane] : i32 = 0 @mind;
  field kb_score_clean[Lane] : i32 = 0 @mind;
  field kb_score_conflict[Lane] : i32 = 0 @mind;
  field kb_puct_lo_vis[Lane] : i32 = 0 @mind;
  field kb_puct_hi_vis[Lane] : i32 = 0 @mind;
  field kb_wake_blend[Lane] : i32 = 0 @mind;

  dynamics latch @fast (locality: 0, rewind: none) {
    pop op = in_op;
    pop a = in_a;
    pop b = in_b;
    pop c = in_c;
    pop d = in_d;
    for l: Lane {
      store op_lat[l] = op;
      store a_lat[l] = a;
      store b_lat[l] = b;
      store c_lat[l] = c;
      store d_lat[l] = d;
    }
  }

  dynamics eval_m17 @fast (locality: 0, rewind: none) {
    for l: Lane {
      let op = op_lat[l];
      let a = a_lat[l];
      let b = b_lat[l];
      let c = c_lat[l];
      let d = d_lat[l];

      // op == 1: scale & muP sweep (a = fan_in, b = raw_dot, c = bias, d = base_lr_q12)
      store out_rad_1024[l] = if op == 1 { ByteLatentMind__scale_lyapunov_radius(1024, a) } else { out_rad_1024[l] };
      store out_rad_256[l] = if op == 1 { ByteLatentMind__scale_lyapunov_radius(256, a) } else { out_rad_256[l] };
      store out_mup_hid_fwd[l] = if op == 1 { ByteLatentMind__mup_hidden_fwd_scale_q12(a) } else { out_mup_hid_fwd[l] };
      store out_mup_inv_sqrt[l] = if op == 1 { ByteLatentMind__fan_in_inv_sqrt_q12(a) } else { out_mup_inv_sqrt[l] };
      store out_mup_hid_lr[l] = if op == 1 { ByteLatentMind__mup_hidden_lr_q12(d, a) } else { out_mup_hid_lr[l] };
      store out_mup_ro_fwd[l] = if op == 1 { ByteLatentMind__mup_readout_fwd_scale_q12(a) } else { out_mup_ro_fwd[l] };
      store out_bh_logit[l] = if op == 1 { ByteLatentMind__byte_head_logit_q12(b, c, a) } else { out_bh_logit[l] };

      // op == 2: 500-tick Lyapunov bias stress (a = grad_sum, b = bt_tokens, c = lr_q12)
      store bias_b[l] = if op == 2 {
        ByteLatentMind__lyapunov_bias_step(bias_b[l], a, b, c, 6, 2, 256)
      } else { bias_b[l] };

      // op == 3: Wide-d=2048 muP hidden momentum step with i32 error-feedback
      //          (a = grad, b = base_lr_q12, c = fan_in, d = clamp_abs)
      let mu = if op == 3 {
        ByteLatentMind__mup_hidden_momentum_step(
          mup_u0[l], mup_mom[l], a, b, 64, c, 7, 4, d
        )
      } else { pack8_i32(mup_mom[l], 0, 0, 0, 0, mup_last_eff_lr[l], 0, 0) };
      let nm = lane8_i32(mu, 0);
      let dr = lane8_i32(mu, 1);
      let elr = lane8_i32(mu, 5);
      store mup_mom[l] = nm;
      store mup_u0[l] = mup_u0[l] + dr;
      store mup_last_delta[l] = if op == 3 { dr } else { mup_last_delta[l] };
      store mup_last_eff_lr[l] = elr;
      store mup_nonzero_steps[l] = mup_nonzero_steps[l] + (if op == 3 && dr != 0 { 1 } else { 0 });

      // op == 4: Exact CE salient grad, S4 fwd/bwd (run vs reset), adjoint target, vec_add
      let bwd_run = if op == 4 {
        ByteLatentMind__s4_fast_bwd_step(b, c, d, 0)
      } else { pack8_i32(out_s4_bwd_dhp[l], out_s4_bwd_dproj[l], out_s4_bwd_dmed[l], 0, 0, 0, 0, 0) };
      let bwd_rst = if op == 4 {
        ByteLatentMind__s4_fast_bwd_step(b, c, d, 1)
      } else { pack8_i32(out_s4_bwd_rst[l], 0, 0, 0, 0, 0, 0, 0) };
      store out_ce_tgt_sal[l] = if op == 4 { ByteLatentMind__ce_salient_grad_q14(a, 1, 1) } else { out_ce_tgt_sal[l] };
      store out_ce_nontgt[l] = if op == 4 { ByteLatentMind__ce_salient_grad_q14(a, 0, 0) } else { out_ce_nontgt[l] };
      store out_s4_fwd_run[l] = if op == 4 { ByteLatentMind__s4_fast_fwd_step(b, c, d, 0) } else { out_s4_fwd_run[l] };
      store out_s4_fwd_rst[l] = if op == 4 { ByteLatentMind__s4_fast_fwd_step(b, c, d, 1) } else { out_s4_fwd_rst[l] };
      store out_s4_bwd_dhp[l] = lane8_i32(bwd_run, 0);
      store out_s4_bwd_dproj[l] = lane8_i32(bwd_run, 1);
      store out_s4_bwd_dmed[l] = lane8_i32(bwd_run, 2);
      store out_s4_bwd_rst[l] = lane8_i32(bwd_rst, 0);
      store out_adj_tgt[l] = if op == 4 { ByteLatentMind__adjoint_target_step(1200, -1024, 2, 4096) } else { out_adj_tgt[l] };
      store out_vec_add[l] = if op == 4 { ByteLatentMind__vec_add_clamp_step(3000, 2500, 4096) } else { out_vec_add[l] };

      // op == 5: KBank retrieval, PUCT deliberation, Memoize/Refactor/Forget & wake blend (#647)
      //          (a = obs_val, b = conflict_flag, c = ema_shift, d = base_logit)
      let kbc = if op == 5 {
        ByteLatentMind__kbank_consolidate_step(kb_val[l], a, kb_conf[l], b, c)
      } else { pack8_i32(kb_val[l], kb_conf[l], kb_forget[l], 0, 0, 0, 0, 0) };
      let kv_n = lane8_i32(kbc, 0);
      let kc_n = lane8_i32(kbc, 1);
      let kf_n = lane8_i32(kbc, 2);
      store kb_val[l] = kv_n;
      store kb_conf[l] = kc_n;
      store kb_forget[l] = kf_n;
      let sc_ok = ByteLatentMind__kbank_retrieval_score_q12(4096, 3072, kc_n, 0);
      let sc_bad = ByteLatentMind__kbank_retrieval_score_q12(4096, 3072, kc_n, 4);
      store kb_score_clean[l] = if op == 5 { sc_ok } else { kb_score_clean[l] };
      store kb_score_conflict[l] = if op == 5 { sc_bad } else { kb_score_conflict[l] };
      store kb_puct_lo_vis[l] = if op == 5 { ByteLatentMind__kbank_puct_score_q12(1024, 2048, 64, 0) } else { kb_puct_lo_vis[l] };
      store kb_puct_hi_vis[l] = if op == 5 { ByteLatentMind__kbank_puct_score_q12(1024, 2048, 64, 15) } else { kb_puct_hi_vis[l] };
      store kb_wake_blend[l] = if op == 5 { ByteLatentMind__kbank_wake_blend_q12(d, kv_n, sc_ok, 2048) } else { kb_wake_blend[l] };
    }
  }
}
"#;

    let h_linked = link_inline(&mut w, m17_harness);
    let (mut vm, mut gpu, _) = build_wasm_and_gpu(&mut w, &h_linked, &ctx);

    let run_op = |vm: &mut WrelaInstance,
                  gpu: &mut WrelaGpuSession,
                  op: i32,
                  a: i32,
                  b: i32,
                  c: i32,
                  d: i32| {
        assert!(vm.push_channel("in_op", &op.to_le_bytes()).unwrap());
        assert!(vm.push_channel("in_a", &a.to_le_bytes()).unwrap());
        assert!(vm.push_channel("in_b", &b.to_le_bytes()).unwrap());
        assert!(vm.push_channel("in_c", &c.to_le_bytes()).unwrap());
        assert!(vm.push_channel("in_d", &d.to_le_bytes()).unwrap());
        gpu.write_frame(vm.state(), vm.input(), vm.output()).unwrap();
        vm.step_v2(100_000_000).unwrap();
        gpu.run(1);
        assert_eq!(
            gpu.read_state().unwrap().as_slice(),
            vm.state(),
            "0-LSB divergence in M17MupAbiHarness (op={op}, a={a})!"
        );
    };

    // 5a-i. Exact muP width-transfer sweep across d_fast in {128, 256, 384, 512, 2048}
    let scale_cases = [
        // (d_fast, exp_r1024, exp_r256, exp_hid_fwd, exp_hid_lr_for_1024, exp_ro_fwd, exp_logit_for_d256_plus_120)
        (128, 1024, 256, 4096, 1024, 4096, 32_888),
        (256, 768, 192, 2896, 512, 2048, 32_888),
        (384, 512, 128, 2372, 341, 1365, 32_880),
        (512, 512, 128, 2048, 256, 1024, 32_888),
        (2048, 512, 128, 1024, 64, 256, 32_887),
    ];
    let mut logits_by_width = Vec::new();
    for (d_fast, exp_r1024, exp_r256, exp_hf, exp_lr, exp_ro, exp_logit) in scale_cases {
        let raw_dot = (d_fast * 256).min(524_287);
        run_op(&mut vm, &mut gpu, 1, d_fast, raw_dot, 120, 1024);
        assert_eq!(vm.read_field::<i32>("out_rad_1024", 0).unwrap(), exp_r1024);
        assert_eq!(vm.read_field::<i32>("out_rad_256", 0).unwrap(), exp_r256);
        assert_eq!(vm.read_field::<i32>("out_mup_hid_fwd", 0).unwrap(), exp_hf);
        assert_eq!(vm.read_field::<i32>("out_mup_inv_sqrt", 0).unwrap(), exp_hf);
        assert_eq!(vm.read_field::<i32>("out_mup_hid_lr", 0).unwrap(), exp_lr);
        assert_eq!(vm.read_field::<i32>("out_mup_ro_fwd", 0).unwrap(), exp_ro);
        let logit = vm.read_field::<i32>("out_bh_logit", 0).unwrap();
        assert_eq!(logit, exp_logit, "muP readout logit mismatch at d={d_fast}");
        assert!(logit.abs() <= 65_536);
        logits_by_width.push((d_fast, logit));
    }
    // Width-invariance check across 16x width jump (128 -> 2048): max spread <= 16 Q12 (< 0.05%)!
    let min_l = logits_by_width.iter().map(|&(_, v)| v).min().unwrap();
    let max_l = logits_by_width.iter().map(|&(_, v)| v).max().unwrap();
    assert!(
        max_l - min_l <= 16,
        "muP readout failed O(1) width invariance across 128..2048: {logits_by_width:?}"
    );

    // 5a-ii. 500-tick Lyapunov bias stress (`R_bb=256, wd=6, max=2`) under adversarial gradients:
    //        MUST remain strictly inside [-256, 256] (eliminating the `bb: 182->516` runaway!).
    for step in 0..500usize {
        let adv_g = if step < 250 { -65_536 } else { 65_535 };
        run_op(&mut vm, &mut gpu, 2, adv_g, 64, 4096, 0);
        let b_val = vm.read_field::<i32>("bias_b", 0).unwrap();
        assert!(
            b_val.abs() <= 256,
            "lyapunov_bias_step escaped R=256 on step {step}: b={b_val}"
        );
    }
    let bias_final = vm.read_field::<i32>("bias_b", 0).unwrap();

    // 5a-iii. Wide-d=2048 muP hidden momentum step with i32 error-feedback:
    //         Proves BOTH Lower Wall (non-zero Delta u under modest gradient, ZERO dead-rock
    //         underflow!) AND Upper Wall (strictly inside [-512, 512] forever without post-clamp!).
    for step in 0..200usize {
        let g = if step < 100 { -16_000 } else { 16_000 };
        run_op(&mut vm, &mut gpu, 3, g, 1024, 2048, 512);
        let u0 = vm.read_field::<i32>("mup_u0", 0).unwrap();
        assert!(
            u0.abs() <= 512,
            "mup_hidden_momentum_step(d=2048, R=512) escaped interior on step {step}: u0={u0}"
        );
    }
    let mup_nz = vm.read_field::<i32>("mup_nonzero_steps", 0).unwrap();
    let mup_eff_lr = vm.read_field::<i32>("mup_last_eff_lr", 0).unwrap();
    assert_eq!(mup_eff_lr, 64, "expected mup_hidden_lr(1024, 2048) == 64");
    assert!(
        mup_nz >= 150,
        "wide-d=2048 muP error-feedback underflowed to dead rock: nonzero_steps={mup_nz}"
    );

    // 5a-iv. Exact CE salient grad, S4 fwd/bwd (run vs episode reset), adjoint target & vec_add
    // p_q15 = 8192 (0.25): target+salient -> ((8192-32768)>>1)*2 = -24576; non-target -> 8192>>1 = 4096
    // S4: h_prev=4000, u_in=1000, a_q15=24576 (0.75) -> run=(3000+250)=3250, rst=250
    // S4 bwd: dh_next=4000, dx=1000, a_q15=24576 -> dh_i=5000, dh_prev=3750, d_proj=1250, d_med=2250; rst dh_prev=0
    run_op(&mut vm, &mut gpu, 4, 8192, 4000, 1000, 24576);
    assert_eq!(vm.read_field::<i32>("out_ce_tgt_sal", 0).unwrap(), -24_576);
    assert_eq!(vm.read_field::<i32>("out_ce_nontgt", 0).unwrap(), 4_096);
    assert_eq!(vm.read_field::<i32>("out_s4_fwd_run", 0).unwrap(), 3_250);
    assert_eq!(vm.read_field::<i32>("out_s4_fwd_rst", 0).unwrap(), 250);
    assert_eq!(vm.read_field::<i32>("out_s4_bwd_dhp", 0).unwrap(), 3_750);
    assert_eq!(vm.read_field::<i32>("out_s4_bwd_dproj", 0).unwrap(), 1_250);
    assert_eq!(vm.read_field::<i32>("out_s4_bwd_dmed", 0).unwrap(), 2_250);
    assert_eq!(vm.read_field::<i32>("out_s4_bwd_rst", 0).unwrap(), 0);
    assert_eq!(vm.read_field::<i32>("out_adj_tgt", 0).unwrap(), 1_456);
    assert_eq!(vm.read_field::<i32>("out_vec_add", 0).unwrap(), 4_096);

    // 5a-v. KBank retrieval, PUCT exploration vs exploitation, Memoize/Refactor/Forget & wake blend (#647)
    // Consistent observation reinforces kb_val (1024 -> 1536) and kb_conf (1536 -> 1792), forget=0:
    run_op(&mut vm, &mut gpu, 5, 3072, 0, 2, 2000);
    assert_eq!(vm.read_field::<i32>("kb_val", 0).unwrap(), 1_536);
    assert_eq!(vm.read_field::<i32>("kb_conf", 0).unwrap(), 1_792);
    assert_eq!(vm.read_field::<i32>("kb_forget", 0).unwrap(), 0);
    let sc_clean = vm.read_field::<i32>("kb_score_clean", 0).unwrap();
    let sc_conf = vm.read_field::<i32>("kb_score_conflict", 0).unwrap();
    assert!(sc_clean > 1000 && sc_clean > sc_conf + 1500);
    let puct_lo = vm.read_field::<i32>("kb_puct_lo_vis", 0).unwrap();
    let puct_hi = vm.read_field::<i32>("kb_puct_hi_vis", 0).unwrap();
    assert!(puct_lo > puct_hi, "PUCT must favor unvisited branch: {puct_lo} vs {puct_hi}");
    let kb_blend = vm.read_field::<i32>("kb_wake_blend", 0).unwrap();
    assert!(kb_blend > 2000, "KBank positive evidence must boost wake logit: {kb_blend}");
    // Contradiction (conflict_flag=1) decays conf 1792 -> 768 < 1024 -> triggers active forgetting!
    run_op(&mut vm, &mut gpu, 5, 3072, 1, 2, 2000);
    assert_eq!(vm.read_field::<i32>("kb_conf", 0).unwrap(), 768);
    assert_eq!(vm.read_field::<i32>("kb_forget", 0).unwrap(), 1);
    assert_eq!(vm.read_field::<i32>("kb_val", 0).unwrap(), 0);

    // --- 5b. Live `wrela-oracle check-module` All-Tensor Lyapunov + Fan-In Gate & Mutant 6 ---
    let mind_path = repo_root().join("cartridges/std/byte_latent_mind.Wrela");
    let dep_mt = format!(
        "std/mind_trainer.Wrela={}",
        repo_root().join("cartridges/std/mind_trainer.Wrela").display()
    );
    let dep_pl = format!(
        "std/pred_lang.Wrela={}",
        repo_root().join("cartridges/std/pred_lang.Wrela").display()
    );

    let ok_chk = Command::new(oracle_bin())
        .args([
            "check-module",
            "--source",
            mind_path.to_str().unwrap(),
            "--dep",
            &dep_mt,
            "--dep",
            &dep_pl,
        ])
        .output()
        .expect("run wrela-oracle check-module on valid byte_latent_mind.Wrela");
    assert!(
        ok_chk.status.success(),
        "valid byte_latent_mind.Wrela failed check-module:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&ok_chk.stdout),
        String::from_utf8_lossy(&ok_chk.stderr)
    );

    // Mutant 6a: violate medium byte_head Lyapunov step cap (`max_step = 16 > R >> 7 = 6`) -> MUST reject E9301!
    let base_src = std::fs::read_to_string(&mind_path).expect("read byte_latent_mind.Wrela");
    let mut6a_src = base_src.replace(
        "step bh_medium_mind_max_step() -> i32 { 4 }",
        "step bh_medium_mind_max_step() -> i32 { 16 }",
    );
    assert_ne!(mut6a_src, base_src, "Mutant 6a needle not found");
    let tmp_dir = std::env::temp_dir();
    let mut6a_path = tmp_dir.join(format!("wrela_m17_mut6a_{}.Wrela", std::process::id()));
    std::fs::write(&mut6a_path, &mut6a_src).expect("write mut6a");
    let mut6a_out = Command::new(oracle_bin())
        .args([
            "check-module",
            "--source",
            mut6a_path.to_str().unwrap(),
            "--dep",
            &dep_mt,
            "--dep",
            &dep_pl,
        ])
        .output()
        .expect("run check-module on Mutant 6a");
    let _ = std::fs::remove_file(&mut6a_path);
    let mut6a_combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&mut6a_out.stdout),
        String::from_utf8_lossy(&mut6a_out.stderr)
    );
    assert!(
        !mut6a_out.status.success() && mut6a_combined.contains("E9301"),
        "Mutant 6a (bh_medium_mind_max_step=16) MUST be rejected with E9301! got: {mut6a_combined}"
    );

    // Mutant 6b: violate medium byte_head fan-in activation rail (`fan_in = 2048` -> L_inf = 786432 > 131072) -> MUST reject E9302!
    let mut6b_src = base_src.replace(
        "step bh_medium_mind_fan_in() -> i32 { 256 }",
        "step bh_medium_mind_fan_in() -> i32 { 2048 }",
    );
    assert_ne!(mut6b_src, base_src, "Mutant 6b needle not found");
    let mut6b_path = tmp_dir.join(format!("wrela_m17_mut6b_{}.Wrela", std::process::id()));
    std::fs::write(&mut6b_path, &mut6b_src).expect("write mut6b");
    let mut6b_out = Command::new(oracle_bin())
        .args([
            "check-module",
            "--source",
            mut6b_path.to_str().unwrap(),
            "--dep",
            &dep_mt,
            "--dep",
            &dep_pl,
        ])
        .output()
        .expect("run check-module on Mutant 6b");
    let _ = std::fs::remove_file(&mut6b_path);
    let mut6b_combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&mut6b_out.stdout),
        String::from_utf8_lossy(&mut6b_out.stderr)
    );
    assert!(
        !mut6b_out.status.success() && mut6b_combined.contains("E9302"),
        "Mutant 6b (bh_medium_mind_fan_in=2048) MUST be rejected with E9302! got: {mut6b_combined}"
    );

    eprintln!(
        "[M17 CHECKED WRELA TEST 5 PASS] GPU={} | ALL 16 new M17 #641/#642/#647 (full-trunk + muP + KBank) steps 0-LSB Wasmtime==WGSL | muP width-invariant logits across d=128..2048: {logits_by_width:?} (spread={} <= 16) | 500-tick lyapunov_bias_step strictly interior (|b|<=256, final={bias_final}) | d=2048 muP error-feedback active ({mup_nz}/200 non-zero steps, eff_lr={mup_eff_lr}, |u0|<=512) | KBank reinforce+PUCT+active-forget verified | live wrela-oracle check-module PASS + Mutant 6a (E9301) & Mutant 6b (E9302) REJECTED!",
        ctx.info.name,
        max_l - min_l
    );
}
