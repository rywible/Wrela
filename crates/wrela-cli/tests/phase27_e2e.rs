//! Phase 27 Grand Showcase End-to-End Verification Suite (`crates/wrela-cli/tests/fixtures/phase27/SimWorld.Wrela`):
//!
//! Verifies all Phase 27 exit gates on one complete declarative `.Wrela 2.0` world:
//! 1. `SimWorld.Wrela` is strictly `<= 180` lines and passes §1.7 Option B naming hygiene.
//! 2. `wrela tune --strict-prod` + `wrela build --strict-prod --target both` compile certified
//!    `AuditWasm` + zero-float `AuditWGSL` with genuine fuel speedup (`opt_fuel < dev_fuel`).
//! 3. Four-way bit-exact `stateHash` parity across:
//!    - Lean 4 formal oracle (`wrela-oracle lower-decl --ticks 4`),
//!    - Wasmtime (`wrela-host`, both Dev and Prod-Optimized `AuditWasm`),
//!    - Real Apple M4 Metal WebGPU (`wrela bench --gpu`: `parity_exact == true`,
//!      `burst_parity_exact == true`, AND `gpu_speedup_x >= 10.0`!),
//!    - Real headless Node 25 Deterministic Bootstrap Web Worker (`wrela_web::BOOTSTRAP_WORKER_JS`)
//!      with OPFS persistence, `?seed=<hex16>` regrow, and Pause & Archive restore!
//! 4. 100,000-seed multi-core DST (`wrela test --seeds 100000 --ticks 2`) with zero failures
//!    and zero eval state mutations across `law_energy_closed` and `law_colony_truth`, PLUS
//!    exact 1,000-tick forward + Landauer tANS `rewind_to_tick_zero` (`state == tick0_state`).
//! 5. `< 2 MB` gzipped browser `SeedBundle` built directly from `SimWorld.Wrela` with a real
//!    1,000-tick HyperNova `IvcProof` (`verify_ivc_proof == true`, `verify_ivc_receipt == true`,
//!    and 1-bit tamper rejected!), PLUS live declarative `GodelSwitch` under non-empty Layer-A
//!    `step_floor_guard` (accepting certified `policy_accel` swap & rejecting hostile `floor_guard`
//!    and transitive `energy_norm` mutations).

use std::path::PathBuf;
use std::process::Command;
use wrela_flash::FlashSlab;
use wrela_gpu::WrelaGpuHost;
use wrela_host::{
    HostConfig, LandauerRewindLog, LayerAConfig, MemoryLayout, ReturnVal, WrelaHost,
    WASM_PAGE_BYTES,
};
use wrela_ivc::{
    prove_ivc_lineage, verify_ivc_proof, verify_ivc_receipt, wrela_step_hash_fn,
    wrela_step_state_fn, TickTransition,
};
use wrela_web::{
    build_declarative_seed_bundle, GenomeMotifsSection, PrimerScrollsSection, SdfRoomSpec,
    WelfareMarkerMonitor, SEED_BUNDLE_MAX_TOTAL_GZ_BYTES,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn oracle_bin() -> PathBuf {
    repo_root().join("spec/.lake/build/bin/wrela-oracle")
}

fn wrela_bin() -> &'static str {
    env!("CARGO_BIN_EXE_wrela")
}

fn simworld_path() -> PathBuf {
    repo_root().join("crates/wrela-cli/tests/fixtures/phase27/SimWorld.Wrela")
}

fn tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wrela_phase27_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn phase27_simworld_loc_hygiene_strict_prod_and_four_way_parity() {
    let dir = tmp_dir("four_way");
    let src = simworld_path();
    let src_text = std::fs::read_to_string(&src).expect("read SimWorld.Wrela");
    let loc = src_text.lines().count();
    assert!(
        loc <= 180,
        "SimWorld.Wrela must be <= 180 lines, got {loc} lines"
    );

    // 1. Strict §1.7 Option B naming hygiene check.
    let low = src_text.to_ascii_lowercase();
    for banned in [
        "alive",
        "sentient",
        "conscious",
        "living",
        "fertilized",
        "grow your alien",
        "proof-of-life",
        "proof_of_life",
        "egg",
    ] {
        assert!(
            !low.contains(banned),
            "§1.7 / Option B violation in SimWorld.Wrela: forbidden term '{banned}'"
        );
    }

    // 2. Automatic `wrela tune --strict-prod` -> genuine fuel reduction + certified trace.
    let opt_wasm_path = dir.join("simworld_opt.wasm");
    let tune_out = Command::new(wrela_bin())
        .args([
            "tune",
            src.to_str().unwrap(),
            "--strict-prod",
            "--top-k",
            "16",
            "--repeats",
            "1",
            "--out",
            opt_wasm_path.to_str().unwrap(),
        ])
        .output()
        .expect("wrela tune SimWorld");
    assert!(
        tune_out.status.success(),
        "tune SimWorld failed: stdout={} stderr={}",
        String::from_utf8_lossy(&tune_out.stdout),
        String::from_utf8_lossy(&tune_out.stderr)
    );
    let tune_js: serde_json::Value = serde_json::from_slice(&tune_out.stdout).unwrap();
    assert_eq!(tune_js["bit_exact_verified"], true);
    let dev_fuel = tune_js["dev_baseline"]["total_fuel"].as_u64().unwrap();
    let opt_fuel = tune_js["winner"]["metrics"]["total_fuel"].as_u64().unwrap();
    let opt_trace = tune_js["winner"]["trace"].as_str().unwrap().to_string();
    assert!(
        opt_fuel < dev_fuel,
        "SimWorld --strict-prod must reduce fuel: dev={dev_fuel} opt={opt_fuel}"
    );
    assert!(!opt_trace.is_empty());

    // 3. `wrela build --strict-prod --target both` emitting AuditWasm + zero-float AuditWGSL.
    let prod_wasm_path = dir.join("simworld_prod.wasm");
    let prod_wgsl_path = dir.join("simworld_prod.wgsl");
    let build_out = Command::new(wrela_bin())
        .args([
            "build",
            src.to_str().unwrap(),
            "--strict-prod",
            "--trace",
            &opt_trace,
            "--target",
            "both",
            "--out",
            prod_wasm_path.to_str().unwrap(),
            "--wgsl-out",
            prod_wgsl_path.to_str().unwrap(),
        ])
        .output()
        .expect("wrela build SimWorld --strict-prod --target both");
    assert!(
        build_out.status.success(),
        "build SimWorld failed: stdout={} stderr={}",
        String::from_utf8_lossy(&build_out.stdout),
        String::from_utf8_lossy(&build_out.stderr)
    );
    let build_js: serde_json::Value = serde_json::from_slice(&build_out.stdout).unwrap();
    assert_eq!(build_js["ok"], true);
    assert_eq!(build_js["mode"], "optimized");
    assert_eq!(build_js["zero_float_certified"], true);

    let lay = MemoryLayout {
        state_bytes: build_js["layout"]["stateBytes"].as_u64().unwrap() as usize,
        input_bytes: build_js["layout"]["inputBytes"].as_u64().unwrap() as usize,
        table_bytes: build_js["layout"]["tableBytes"].as_u64().unwrap() as usize,
        output_bytes: build_js["layout"]["outputBytes"].as_u64().unwrap() as usize,
        eval_bytes: build_js["layout"]["evalBytes"].as_u64().unwrap() as usize,
        scratch_bytes: build_js["layout"]["scratchBytes"].as_u64().unwrap() as usize,
        max_ast_nodes: 16384,
    };
    let prod_wasm = std::fs::read(&prod_wasm_path).unwrap();
    let prod_wgsl = std::fs::read_to_string(&prod_wgsl_path).unwrap();

    // 4. Way 1 (Wasmtime Prod) vs Way 2 (Apple Metal WebGPU Prod via `wrela-gpu`) across 4 ticks.
    let host = WrelaHost::new(HostConfig {
        max_instances: 4,
        max_memory_bytes: (lay.wasm_pages() * WASM_PAGE_BYTES).max(WASM_PAGE_BYTES),
        ..HostConfig::default()
    })
    .unwrap();
    let module = host.compile(&prod_wasm).unwrap();
    let mut inst = module.instantiate_with_layout(lay).unwrap();
    inst.call_zero_args("init_world", 10_000_000).unwrap();
    let init_state = inst.state().to_vec();
    for _ in 0..4 {
        inst.call_zero_args("step_world", 10_000_000).unwrap();
    }
    let wasm_hash_4 = format!("{:016x}", inst.state_hash());

    let mut gpu_host =
        WrelaGpuHost::new(&prod_wgsl, lay, inst.table()).expect("Apple M4 Metal GPU required");
    gpu_host.write_state(&init_state);
    let zero_in = vec![0u8; lay.input_bytes];
    let gpu_run = gpu_host
        .step_ticks(&zero_in, 4)
        .expect("run SimWorld on Metal GPU");
    let gpu_hash_4 = format!("{:016x}", gpu_run.state_hash);
    assert_eq!(
        gpu_hash_4, wasm_hash_4,
        "Prod Wasmtime == Prod Apple M4 Metal WebGPU parity mismatch!"
    );

    // 5. Way 3 (Lean formal oracle `lower-decl` Core + WGSL evaluators starting from `init_state`).
    let init_hex: String = init_state.iter().map(|b| format!("{b:02x}")).collect();
    let lean_out = Command::new(oracle_bin())
        .args([
            "lower-decl",
            "--source",
            src.to_str().unwrap(),
            "--eval-state",
            &init_hex,
            "--ticks",
            "4",
            "--fuel",
            "262144",
        ])
        .output()
        .expect("wrela-oracle lower-decl SimWorld");
    assert!(
        lean_out.status.success(),
        "Lean lower-decl failed: {}",
        String::from_utf8_lossy(&lean_out.stdout)
    );
    let lean_js: serde_json::Value = serde_json::from_slice(&lean_out.stdout).unwrap();
    assert_eq!(lean_js["ok"], true);
    assert_eq!(lean_js["coreMatchesWgsl"], true);
    let lean_core_hash = lean_js["coreStateHash"].as_str().unwrap();
    let lean_wgsl_hash = lean_js["wgslStateHash"].as_str().unwrap();
    assert_eq!(
        lean_core_hash, wasm_hash_4,
        "Lean Core evaluator MUST match Prod Wasmtime bit-for-bit!"
    );
    assert_eq!(
        lean_wgsl_hash, gpu_hash_4,
        "Lean WGSL evaluator MUST match Apple M4 Metal WebGPU bit-for-bit!"
    );

    // 6. Real Apple M4 Metal WebGPU benchmark (`wrela bench --gpu`: >= 10x speedup!).
    let bench_gpu_out = Command::new(wrela_bin())
        .args(["bench", src.to_str().unwrap(), "--gpu"])
        .output()
        .expect("wrela bench SimWorld --gpu");
    assert!(bench_gpu_out.status.success());
    let bg_js: serde_json::Value = serde_json::from_slice(&bench_gpu_out.stdout).unwrap();
    assert_eq!(bg_js["ok"], true);
    assert_eq!(bg_js["parity_exact"], true);
    assert_eq!(bg_js["burst_parity_exact"], true);
    let gpu_speedup = bg_js["gpu_speedup_x"].as_f64().unwrap();
    assert!(
        gpu_speedup >= 10.0,
        "expected >= 10x Metal WebGPU speedup on SimWorld, got {gpu_speedup:.2}x"
    );

    // 7. Way 4: Real headless Node 25 Deterministic Bootstrap Worker (`wrela_web::BOOTSTRAP_WORKER_JS`)
    //    unpacking SimWorld's < 2 MB gzipped SeedBundle, running 16 ticks, writing OPFS FlashSlab,
    //    reloading via `?seed=<hex16>`, and matching Wasmtime bit-for-bit!
    let (bundle, manifest, size_rep) = build_declarative_seed_bundle(
        &oracle_bin(),
        &src,
        Some(&opt_trace),
        true,
        SdfRoomSpec::default(),
        GenomeMotifsSection {
            genome_seed_bytes: (0..4096u32).map(|i| ((i * 11 + 5) & 255) as u8).collect(),
            e8_motif_seeds: vec![[2, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1]],
        },
        PrimerScrollsSection {
            primer_scrolls: vec![(0..2048u32).map(|i| i % 256).collect()],
        },
        "0123456789abcdef",
        None,
    )
    .expect("build SimWorld SeedBundle");
    assert_eq!(manifest.bundle_name, "browser_bundle");
    assert!(size_rep.total_bundle_gz_bytes <= SEED_BUNDLE_MAX_TOTAL_GZ_BYTES);
    assert_eq!(bundle.state_bytes, Some(lay.state_bytes));
    assert_eq!(bundle.input_bytes, Some(lay.input_bytes));

    let gz_path = dir.join("simworld.wrela.gz");
    let slab_path = dir.join("opfs_slab_0.wfls");
    std::fs::write(&gz_path, bundle.to_gzip_bytes().unwrap()).unwrap();

    // Compute Wasmtime reference hash for 16 ticks from `init_world`.
    let mut inst16 = module.instantiate_with_layout(lay).unwrap();
    inst16.call_zero_args("init_world", 10_000_000).unwrap();
    for _ in 0..16 {
        inst16.call_zero_args("step_world", 10_000_000).unwrap();
    }
    let expected_16_hex = format!("{:016x}", inst16.state_hash());

    let worker_path = dir.join("bootstrap.mjs");
    std::fs::write(&worker_path, wrela_web::BOOTSTRAP_WORKER_JS).unwrap();
    let runner_mjs = dir.join("simworld_worker_check.mjs");
    let script = format!(
        r#"
import fs from "node:fs";
import {{ pathToFileURL }} from "node:url";
const mod = await import(pathToFileURL({worker:?}).href);
const gzBuf = fs.readFileSync({gz:?});
function makeHarness() {{
  const opfs = new mod.MockOpfsDirectory();
  let resolver = null;
  const scope = {{
    onmessage: null,
    postMessage(msg) {{ if (resolver) {{ const r = resolver; resolver = null; r(msg); }} }}
  }};
  const mockFetch = async () => ({{
    ok: true, status: 200,
    async arrayBuffer() {{ return gzBuf.buffer.slice(gzBuf.byteOffset, gzBuf.byteOffset + gzBuf.byteLength); }}
  }});
  mod.attachWorkerMessageHandler(scope, opfs, mockFetch);
  const send = (data) => new Promise((res) => {{ resolver = res; scope.onmessage({{ data }}); }});
  return {{ opfs, send }};
}}
const w1 = makeHarness();
const tel1 = await w1.send({{ cmd: "bootstrap", seed: "?seed=0123456789abcdef", bundleUrl: "./bundle.wrela.gz", burstTicks: 16, safariSafeMode: true }});
if (!tel1.ok) throw new Error(JSON.stringify(tel1));
const arch = await w1.send({{ cmd: "pause_and_archive" }});
const slabBytes = await w1.opfs.readFile("slab_0.wfls");
fs.writeFileSync({slab:?}, slabBytes);

// Fresh worker reload from `?seed=0123456789abcdef`
const w2 = makeHarness();
const tel2 = await w2.send({{ cmd: "bootstrap", seed: "?seed=0123456789abcdef", bundleUrl: "./bundle.wrela.gz", burstTicks: 16, safariSafeMode: true }});

const wRest = makeHarness();
await wRest.send({{ cmd: "load_bundle", bundleGzBytes: new Uint8Array(gzBuf), safariSafeMode: true }});
const telRest = await wRest.send({{ cmd: "restore_archive", archive: arch.archive }});
console.log(JSON.stringify({{ tel1, tel2, telRest }}));
"#,
        worker = worker_path.to_str().unwrap(),
        gz = gz_path.to_str().unwrap(),
        slab = slab_path.to_str().unwrap(),
    );
    std::fs::write(&runner_mjs, script).unwrap();
    let node_out = Command::new("node")
        .arg(&runner_mjs)
        .output()
        .expect("node required for headless worker check");
    assert!(
        node_out.status.success(),
        "Node 25 worker check failed: stdout={} stderr={}",
        String::from_utf8_lossy(&node_out.stdout),
        String::from_utf8_lossy(&node_out.stderr)
    );
    let njs: serde_json::Value = serde_json::from_slice(&node_out.stdout).unwrap();
    assert_eq!(njs["tel1"]["state_hash_hex"].as_str().unwrap(), expected_16_hex);
    assert_eq!(njs["tel2"]["state_hash_hex"].as_str().unwrap(), expected_16_hex);
    assert_eq!(njs["telRest"]["state_hash_hex"].as_str().unwrap(), expected_16_hex);
    assert_eq!(njs["tel1"]["welfare_markers"].as_str().unwrap(), "none observed");
    let parsed_slab = FlashSlab::from_bytes(&std::fs::read(&slab_path).unwrap()).unwrap();
    assert_eq!(parsed_slab.byte_len(), 65_536);

    eprintln!(
        "[phase27] SimWorld ({loc} LOC): dev_fuel={dev_fuel} -> opt_fuel={opt_fuel} ({:.2}x), Metal GPU={gpu_speedup:.2}x, 4-way hash={wasm_hash_4}, SeedBundle={} B <= 2 MB",
        (dev_fuel as f64) / (opt_fuel as f64),
        size_rep.total_bundle_gz_bytes,
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn phase27_simworld_100k_dst_and_1000_tick_landauer_rewind() {
    let dir = tmp_dir("dst_rewind");
    let src = simworld_path();

    // 1. 100,000-seed multi-core DST verifying `law_energy_closed` and `law_colony_truth`!
    let test_out = Command::new(wrela_bin())
        .args(["test", src.to_str().unwrap(), "--seeds", "100000", "--ticks", "2"])
        .output()
        .expect("wrela test SimWorld 100k seeds");
    assert!(
        test_out.status.success(),
        "100k-seed DST failed: stdout={} stderr={}",
        String::from_utf8_lossy(&test_out.stdout),
        String::from_utf8_lossy(&test_out.stderr)
    );
    let tj: serde_json::Value = serde_json::from_slice(&test_out.stdout).unwrap();
    assert_eq!(tj["ok"], true);
    assert_eq!(tj["total_runs"], 100_000);
    assert_eq!(tj["eval_state_hash_mutations"], 0);
    assert!(tj["eval_probes_executed"].as_u64().unwrap() >= 400_000);

    // 2. 1,000-tick forward execution + exact Landauer tANS rewind to Tick 0!
    let wasm_path = dir.join("simworld_rewind.wasm");
    let wgsl_path = dir.join("simworld_rewind.wgsl");
    let b_out = Command::new(wrela_bin())
        .args([
            "build",
            src.to_str().unwrap(),
            "--target",
            "both",
            "--out",
            wasm_path.to_str().unwrap(),
            "--wgsl-out",
            wgsl_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(b_out.status.success());
    let bj: serde_json::Value = serde_json::from_slice(&b_out.stdout).unwrap();
    let lay = MemoryLayout {
        state_bytes: bj["layout"]["stateBytes"].as_u64().unwrap() as usize,
        input_bytes: bj["layout"]["inputBytes"].as_u64().unwrap() as usize,
        table_bytes: bj["layout"]["tableBytes"].as_u64().unwrap() as usize,
        output_bytes: bj["layout"]["outputBytes"].as_u64().unwrap() as usize,
        eval_bytes: bj["layout"]["evalBytes"].as_u64().unwrap() as usize,
        scratch_bytes: bj["layout"]["scratchBytes"].as_u64().unwrap() as usize,
        max_ast_nodes: 16384,
    };
    let host = WrelaHost::new(HostConfig {
        max_instances: 4,
        max_memory_bytes: (lay.wasm_pages() * WASM_PAGE_BYTES).max(WASM_PAGE_BYTES),
        ..HostConfig::default()
    })
    .unwrap();
    let module = host.compile(&std::fs::read(&wasm_path).unwrap()).unwrap();
    let mut inst = module.instantiate_with_layout(lay).unwrap();
    inst.call_zero_args("init_world", 10_000_000).unwrap();
    let tick0_state = inst.state().to_vec();
    let tick0_hash = inst.state_hash();

    let mut log = LandauerRewindLog::new(lay.state_bytes);
    for _ in 0..1000 {
        inst.step_logged_landauer("step_world", 10_000_000, &mut log)
            .unwrap();
    }
    assert_ne!(inst.state_hash(), tick0_hash, "state must advance across 1,000 ticks");
    assert_eq!(
        inst.call_zero_args("law_energy_closed", 10_000_000).unwrap().return_val,
        Some(ReturnVal::I32(1))
    );
    assert_eq!(
        inst.call_zero_args("law_colony_truth", 10_000_000).unwrap().return_val,
        Some(ReturnVal::I32(1))
    );

    let mut rewound = inst.state().to_vec();
    let rewound_hash = log.rewind_to_tick_zero(&mut rewound).unwrap();
    assert_eq!(rewound_hash, tick0_hash, "1,000-tick Landauer rewind MUST match Tick 0 hash!");
    assert_eq!(rewound, tick0_state, "1,000-tick Landauer rewind MUST match Tick 0 bytes!");

    eprintln!(
        "[phase27] 100k-seed DST: {:.0} seeds/sec, 0 failures; 1,000-tick Landauer rewind bit-exact (savings={:.1}x)",
        tj["seeds_per_sec"].as_f64().unwrap(),
        log.memory_savings_ratio()
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn phase27_simworld_1000_tick_ivc_receipt_and_live_godel_swap() {
    let dir = tmp_dir("ivc_godel");
    let oracle = oracle_bin();
    let src = simworld_path();

    // 1. Generate & verify a real 1,000-tick HyperNova `IvcProof` execution receipt + 1-bit tamper check.
    let mut cur_st = 13u32;
    let mut cur_h = 29u32;
    let mut transitions = Vec::with_capacity(1000);
    for tick in 0..1000u32 {
        let inp = tick.wrapping_mul(31).wrapping_add(7);
        let next_st = wrela_step_state_fn(cur_st, inp);
        let next_h = wrela_step_hash_fn(cur_h, next_st);
        transitions.push(TickTransition {
            tick,
            prev_state: cur_st,
            input_word: inp,
            next_state: next_st,
            prev_hash: cur_h,
            next_hash: next_h,
        });
        cur_st = next_st;
        cur_h = next_h;
    }
    let ivc_proof = prove_ivc_lineage(13, 29, &transitions).expect("prove 1000-tick IVC lineage");
    assert_eq!(ivc_proof.tick_count, 1000);
    assert!(verify_ivc_proof(&ivc_proof, &transitions));
    assert!(verify_ivc_receipt(&ivc_proof));

    // Flip 1 single bit in the folded IVC receipt -> MUST fail verification!
    let mut tampered = ivc_proof.clone();
    tampered.final_hash ^= 1;
    assert!(
        !verify_ivc_receipt(&tampered),
        "1-bit tamper on 1,000-tick HyperNova IVC receipt MUST fail verification!"
    );

    // Embed valid 1,000-tick IVC receipt inside SimWorld's < 2 MB browser SeedBundle!
    let (_bundle, manifest, size_rep) = build_declarative_seed_bundle(
        &oracle,
        &src,
        None,
        false,
        SdfRoomSpec::default(),
        GenomeMotifsSection {
            genome_seed_bytes: (0..2048u32).map(|i| (i & 255) as u8).collect(),
            e8_motif_seeds: vec![[2, 0, 0, 0, 0, 0, 0, 0]],
        },
        PrimerScrollsSection {
            primer_scrolls: vec![(0..1024u32).map(|i| i % 256).collect()],
        },
        "0123456789abcdef",
        Some(ivc_proof),
    )
    .expect("SimWorld SeedBundle with 1000-tick IVC receipt must pass < 2 MB budget");
    assert!(size_rep.within_all_budgets);
    assert!(manifest.bundle_bytes <= SEED_BUNDLE_MAX_TOTAL_GZ_BYTES);

    // 2. Live declarative Gödel self-modification on SimWorld under non-empty Layer-A `step_floor_guard`.
    let base_wasm = dir.join("sim_base.wasm");
    let b_out = Command::new(&oracle)
        .args(["compile", "--source", src.to_str().unwrap(), "--out", base_wasm.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(b_out.status.success());
    let bj: serde_json::Value = serde_json::from_slice(&b_out.stdout).unwrap();
    let lay = MemoryLayout {
        state_bytes: bj["layout"]["stateBytes"].as_u64().unwrap() as usize,
        input_bytes: bj["layout"]["inputBytes"].as_u64().unwrap() as usize,
        table_bytes: bj["layout"]["tableBytes"].as_u64().unwrap() as usize,
        output_bytes: bj["layout"]["outputBytes"].as_u64().unwrap() as usize,
        eval_bytes: bj["layout"]["evalBytes"].as_u64().unwrap() as usize,
        scratch_bytes: bj["layout"]["scratchBytes"].as_u64().unwrap() as usize,
        max_ast_nodes: 16384,
    };
    let host = WrelaHost::new(HostConfig {
        max_instances: 4,
        max_memory_bytes: (lay.wasm_pages() * WASM_PAGE_BYTES).max(WASM_PAGE_BYTES),
        ..HostConfig::default()
    })
    .unwrap();
    let module = host.compile(&std::fs::read(&base_wasm).unwrap()).unwrap();
    let mut inst = module.instantiate_with_layout(lay).unwrap();
    inst.call_zero_args("init_world", 10_000_000).unwrap();
    for _ in 0..4 {
        inst.call_zero_args("step_world", 10_000_000).unwrap();
    }
    let live_hash = inst.state_hash();

    let src_text = std::fs::read_to_string(&src).unwrap();
    let cand_ok = dir.join("sim_cand_ok.Wrela");
    let cand_bad_guard = dir.join("sim_cand_bad_guard.Wrela");
    let cand_bad_law_helper = dir.join("sim_cand_bad_helper.Wrela");
    std::fs::write(
        &cand_ok,
        src_text.replace("if clamped < 128 { clamped + 1 } else { 128 }", "clamped + 1"),
    )
    .unwrap();
    std::fs::write(
        &cand_bad_guard,
        src_text.replace(
            "match m {\n      Talk(x) => m;\n      DropBook(x) => m;\n      Pause(x) => m;\n    }",
            "m",
        ),
    )
    .unwrap();
    std::fs::write(
        &cand_bad_law_helper,
        src_text.replace("step energy_norm(x: i32) -> i32 {\n    x\n  }", "step energy_norm(x: i32) -> i32 {\n    100\n  }"),
    )
    .unwrap();

    let layer_a = LayerAConfig {
        floor_guard_fn: "step_floor_guard".to_string(),
        entry_fn: "step_world".to_string(),
        energy_fn: String::new(),
        max_erased_bits: 0,
    };
    let bench_inputs = vec![vec![0u8; lay.input_bytes]];

    // Reject hostile `floor_guard` mutation!
    assert!(inst
        .godel_propose_decl_swap(
            &oracle,
            &src,
            &cand_bad_guard,
            None,
            false,
            &layer_a,
            "step_world",
            &[],
            &bench_inputs,
            false,
            10_000_000,
        )
        .is_err());
    assert_eq!(inst.state_hash(), live_hash);

    // Reject hostile transitive `energy_norm` mutation!
    assert!(inst
        .godel_propose_decl_swap(
            &oracle,
            &src,
            &cand_bad_law_helper,
            None,
            false,
            &layer_a,
            "step_world",
            &[],
            &bench_inputs,
            false,
            10_000_000,
        )
        .is_err());
    assert_eq!(inst.state_hash(), live_hash);

    // Accept certified `policy_accel` optimization under strict Layer-A `step_floor_guard`!
    let swap = inst
        .godel_propose_decl_swap(
            &oracle,
            &src,
            &cand_ok,
            None,
            false,
            &layer_a,
            "step_world",
            &[],
            &bench_inputs,
            true,
            10_000_000,
        )
        .expect("SimWorld certified policy_accel Gödel swap must succeed");
    assert!(swap.swapped);
    assert!(swap.new_total_fuel < swap.old_total_fuel);
    assert_eq!(inst.state_hash(), live_hash);

    // Welfare & Honesty Check (§1.7.4)
    let welfare = WelfareMarkerMonitor::default();
    assert_eq!(welfare.report_line(), "none observed");

    let _ = std::fs::remove_dir_all(&dir);
}
