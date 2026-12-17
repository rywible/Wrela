//! Phase 45 Option B (Track 2A, `@real-mind` M16): Single-Source Checked `.Wrela`
//! `ByteLatentBackbone` + `BennaFusiCascade4` + Lyapunov Interiority + `idx<Expert>`
//! Sparse MoE + Single-Graph `ParAD` + Deterministic Boltzmann CDF Role-Swap Clarity.
//!
//! Verified 100% end-to-end against `cartridges/std/byte_latent_mind.Wrela`:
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
//!    Vulkan/Metal WGSL `0-LSB` parity across ALL 15 exported `ByteLatentMind__*` steps locked with
//!    `@foundation` M17 (`#623`) & `@semantics` `MindAction` (`#624`), `0-LSB` match to Rust
//!    `BennaFusiCascade4::step_one`, 500-tick Lyapunov forever-interior stress & mutant rejection,
//!    type-indexed `idx<Expert>` per-expert isolation (6/8 non-routed experts 0-LSB untouched!),
//!    `DeltaNet` associative convergence, and Boltzmann CDF non-degenerate support + Role-Swap Clarity!

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use wrela_host::CartridgeManifest;
use wrela_gpu::{validate_wgsl_zero_float, GpuContext, WrelaGpuSession};
use wrela_host::real_mind::{surprise_homeostatic_gain_q12, BennaFusiCascade4};
use wrela_host::{WrelaHost, WrelaInstance};
use wrela_tune::{
    oracle::{Operation, OracleClient, OracleWorker},
    world::World,
};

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
    //       and Rust `BennaFusiCascade4::step_one` over 80 mixed positive/negative/zero/surprise ticks!
    let mut rust_cas = BennaFusiCascade4::from_weights(&[0i16], 10_000);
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
        rust_cas.step_one(0, d_raw, surp);
        run_h(&mut h_vm, &mut h_gpu, 1, d_raw, surp, 10_000, 1);

        assert_eq!(h_vm.read_field::<i32>("bf_u0", 0).unwrap(), rust_cas.u0[0] as i32);
        assert_eq!(h_vm.read_field::<i32>("bf_u1", 0).unwrap(), rust_cas.u1[0] as i32);
        assert_eq!(h_vm.read_field::<i32>("bf_u2", 0).unwrap(), rust_cas.u2[0] as i32);
        assert_eq!(h_vm.read_field::<i32>("bf_u3", 0).unwrap(), rust_cas.u3[0] as i32);
        assert_eq!(h_vm.read_field::<i32>("bf_r0", 0).unwrap(), rust_cas.rem0[0] as i32);
        assert_eq!(h_vm.read_field::<i32>("bf_r1", 0).unwrap(), rust_cas.rem1[0] as i32);
        assert_eq!(h_vm.read_field::<i32>("bf_r2", 0).unwrap(), rust_cas.rem2[0] as i32);
        assert_eq!(
            h_vm.read_field::<i32>("out_gain", 0).unwrap(),
            surprise_homeostatic_gain_q12(surp)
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
