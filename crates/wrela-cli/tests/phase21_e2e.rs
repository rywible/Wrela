//! Phase 21 End-to-End Verification Suite:
//! 1. Part A: FactoredBrain lazy decay == dense, 64-256 KB NVMe/OPFS FlashSlab,
//!    RAM-resident HoloTree defectMask zero-SSD bypass, deterministic T+K tick
//!    delay contract, persistent WideHv4k episodic index.
//! 2. Part B: <= 2.0 MB gzipped Deterministic Seed Bundle (`EggBundle`), headless
//!    Node 25 worker execution with WebAssembly + DecompressionStream('gzip') +
//!    OPFS persistence + ?seed=<hex16> bit-exact regrow + Safari <= 128 MB safe
//!    mode + Pause & Archive snapshot export + §1.7 anti-delusion copy check.
//! 3. Part C: Live 1,000-tick Cryptographic Proof-of-Lineage / Execution Receipt
//!    (`IvcProof` via HyperNova CCS + multilinear sum-check) + single-bit tamper
//!    and skipped-tick rejection.
//! 4. Part D: Stage-2 self-certifying supercompiler (`cartridges/std/wrelac.Wrela`):
//!    Gen-0 `compileDev` (`wrelac_gen0.wasm`) vs Lean-certified `--strict-prod`
//!    (`wrelac_gen1.wasm`) byte-identical across 1,000 RVSDG test programs with
//!    `>= 1.5x` lower fuel!

use std::collections::HashSet;
use std::path::PathBuf;
use std::process::Command;
use wrela_cli::{
    compile_via_oracle, compile_wgsl_via_oracle, fill_seed_input, BuildOptions,
};
use wrela_flash::{
    BoundedLruSlabCache, DeterministicDelayEngine, EpisodicHvIndex, EpisodicRecord,
    FactoredBrain, FlashSlab, HoloDefectHeader, HoloDefectIndex, NvmeSlabStore, PlasticNeuron,
    SlabStorageBackend, WideHv4k,
};
use wrela_host::{WrelaHost, INPUT_SIZE};
use wrela_ivc::{
    prove_ivc_lineage, verify_ivc_proof, verify_ivc_proof_succinct, TickTransition,
};
use wrela_web::{
    format_url_seed, parse_url_seed, ArchiveSnapshot, EggBundle, SafariSafeModeConfig,
    SdfRoomSpec, BOOTSTRAP_INDEX_HTML, BOOTSTRAP_WORKER_JS, EGG_MAX_TOTAL_GZ_BYTES,
};
use wrela_tune::OracleClient;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn phase21_egg_bench_source() -> PathBuf {
    repo_root().join("cartridges/bench/phase21_egg_ivc_bench.Wrela")
}

fn wrelac_source() -> PathBuf {
    repo_root().join("cartridges/std/wrelac.Wrela")
}

#[test]
fn phase21_part_a_flash_offloading_lazy_decay_and_delay_contract() {
    // 1. Lazy decay == dense per-tick decay across 500 ticks
    let init = FactoredBrain {
        procedural_gen: 0x0123_4567_89AB_CDEF,
        shared_motifs: vec![vec![2, 0, 0, 0, 0, 0, 0, 0], vec![1, 1, 1, 1, 1, 1, 1, 1]],
        plastic_deltas: (0..64u32)
            .map(|i| PlasticNeuron {
                neuron_id: i,
                value: 2048 + i * 97,
                last_tick: 0,
            })
            .collect(),
        decay_shift: 3,
        cur_tick: 0,
    };
    let mut dense = init.clone();
    let mut lazy = init;
    for tick in 0..500u64 {
        let ev = if tick % 11 == 0 {
            Some(((tick % 64) as u32, ((tick * 31 + 7) & 0x3FF) as u32))
        } else {
            None
        };
        dense.dense_advance(ev);
        lazy.lazy_advance(ev);
        assert_eq!(lazy.state_hash(), dense.state_hash(), "lazy vs dense mismatch at tick {tick}");
    }

    // 2. NVMe 64-256 KB FlashSlab + zero-SSD HoloTree defectMask bypass + T+K delay contract
    let dir = std::env::temp_dir().join(format!("phase21_flash_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut nvme = NvmeSlabStore::open(&dir).expect("NvmeSlabStore open");

    let mut payload0 = vec![0u8; 65_536];
    let mut payload1 = vec![0u8; 131_072];
    for (i, b) in payload0.iter_mut().enumerate() {
        *b = ((i * 7 + 13) & 0xFF) as u8;
    }
    for (i, b) in payload1.iter_mut().enumerate() {
        *b = ((i * 11 + 29) & 0xFF) as u8;
    }
    let slab0 = FlashSlab::new(0, 64, 256, payload0).unwrap();
    let slab1 = FlashSlab::new(1, 128, 256, payload1).unwrap();
    nvme.write_slab(&slab0).unwrap();
    nvme.write_slab(&slab1).unwrap();

    let mut defect_idx = HoloDefectIndex::default();
    defect_idx.register(HoloDefectHeader {
        slab_id: 0,
        defect_mask: 0,
        envelope_word: slab0.payload_word(),
    });
    defect_idx.register(HoloDefectHeader {
        slab_id: 1,
        defect_mask: 0x0000_0004,
        envelope_word: 0,
    });
    let mut lru = BoundedLruSlabCache::new(262_144);
    for _ in 0..20 {
        assert_eq!(
            defect_idx.resolve_word(0, &nvme, &mut lru).unwrap(),
            slab0.payload_word()
        );
    }
    assert_eq!(defect_idx.io_reads_bypassed, 20);
    assert_eq!(defect_idx.io_reads_performed, 0);
    assert_eq!(
        defect_idx.resolve_word(1, &nvme, &mut lru).unwrap(),
        slab1.payload_word()
    );
    assert_eq!(defect_idx.io_reads_performed, 1);

    // Deterministic T+K delay contract: 2 us NVMe vs 100,000 us stalled disk
    let mut eng_fast = DeterministicDelayEngine::new(4, 262_144, 0xcbf2_9ce4_8422_2325);
    let mut eng_slow = DeterministicDelayEngine::new(4, 262_144, 0xcbf2_9ce4_8422_2325);
    let schedule = [
        Some(0), None, Some(1), None, None, None, Some(1), Some(0), None, None, None, None,
    ];
    for (t, &req) in schedule.iter().enumerate() {
        eng_fast.step_tick(&nvme, req, 2).unwrap();
        eng_slow.step_tick(&nvme, req, 100_000 + (t as u64) * 999).unwrap();
        assert_eq!(eng_fast.accum_hash, eng_slow.accum_hash, "delay contract drift at tick {t}");
    }

    // Persistent WideHv4k episodic index
    let ep_path = dir.join("episodic_hv4k.bin");
    let query = WideHv4k::from_seed(2026);
    {
        let mut idx = EpisodicHvIndex::open(&ep_path).unwrap();
        for i in 0..32u64 {
            idx.append(EpisodicRecord {
                episode_id: i,
                tick: i * 5,
                tag: (i % 4) as u32,
                hv: WideHv4k::from_seed(if i == 19 { 2026 } else { i + 500 }),
            })
            .unwrap();
        }
    }
    let idx_reloaded = EpisodicHvIndex::open(&ep_path).unwrap();
    assert_eq!(idx_reloaded.len(), 32);
    assert_eq!(idx_reloaded.query_top_k(&query, 1), vec![(19, 0)]);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn phase21_part_b_egg_bundle_under_2mb_and_headless_worker_regrow() {
    // §1.7 Anti-Delusion Honesty audit on browser UI & worker copy
    for (name, text) in [
        ("index.html", BOOTSTRAP_INDEX_HTML),
        ("worker.js", BOOTSTRAP_WORKER_JS),
    ] {
        let low = text.to_ascii_lowercase();
        for banned in ["alive", "sentient", "conscious", "living", "grow your alien"] {
            assert!(!low.contains(banned), "§1.7 violation in {name}: '{banned}'");
        }
    }

    let oracle = OracleClient::discover(None).expect("wrela-oracle required");
    let src = phase21_egg_bench_source();
    let built_wasm =
        compile_via_oracle(&oracle, &src, &BuildOptions::default()).expect("Wasm compile failed");
    let built_wgsl = compile_wgsl_via_oracle(
        &oracle,
        &src,
        Some("phase21_egg_ivc_step"),
        &BuildOptions::default(),
    )
    .expect("WGSL compile failed");
    assert!(built_wgsl.audit_report.zero_float_certified);

    // Build realistic EggBundle with compiled AuditWasm, AuditWGSL, E8 motif seeds, and primer scrolls
    let e8_motifs: Vec<[i8; 8]> = (0..240)
        .map(|i| {
            let mut v = [0i8; 8];
            v[i % 8] = if (i & 1) == 0 { 2 } else { -2 };
            v[(i + 1) % 8] = if (i & 2) == 0 { 2 } else { -2 };
            v
        })
        .collect();
    let primer_scrolls: Vec<Vec<u32>> = (0..16)
        .map(|s| (0..1024u32).map(|k| (s * 131 + k * 17) & 0xFFFF).collect())
        .collect();
    let bundle = EggBundle {
        schema: "wrela_egg_bundle_v1".to_string(),
        entry_fn: "phase21_egg_ivc_step".to_string(),
        default_seed_hex: "0123456789abcdef".to_string(),
        runtime_wasm_bytes: built_wasm.wasm_bytes.clone(),
        runtime_wgsl_source: built_wgsl.wgsl_source.clone(),
        sdf_room: SdfRoomSpec::default(),
        genome_seed_bytes: (0..8192u32).map(|i| ((i * 7 + 3) & 255) as u8).collect(),
        e8_motif_seeds: e8_motifs,
        primer_scrolls,
        safari_safe_mode: SafariSafeModeConfig::default_mobile_safari(),
    };

    let size_rep = bundle.audit_budgets().expect("EggBundle budgets must pass");
    assert!(size_rep.within_all_budgets);
    assert!(size_rep.total_bundle_gz_bytes <= EGG_MAX_TOTAL_GZ_BYTES);
    let gz_bytes = bundle.to_gzip_bytes().expect("gzip EggBundle");

    // Compute exact Wasmtime reference stateHash for 64 ticks with seed 0x0123456789abcdef
    let seed_u64 = parse_url_seed("?seed=0123456789abcdef").unwrap();
    assert_eq!(format_url_seed(seed_u64), "?seed=0123456789abcdef");

    let host = WrelaHost::new_default().expect("WrelaHost");
    let module = host.compile(&built_wasm.wasm_bytes).expect("compile");
    let mut inst = module.instantiate().expect("instantiate");
    for tick in 0..64u32 {
        let mut inp = [0u8; INPUT_SIZE];
        fill_seed_input(&mut inp, seed_u64, tick);
        inst.input_mut().copy_from_slice(&inp);
        let _ = inst.call_zero_args("phase21_egg_ivc_step", 50_000_000).unwrap();
    }
    let expected_hash_hex = format!("{:016x}", inst.state_hash());

    // Pause & Archive integrity check in Rust
    let archive = ArchiveSnapshot::create_paused(seed_u64, 64, 65_536, inst.state().to_vec());
    assert_eq!(archive.state_hash_hex, expected_hash_hex);
    assert_eq!(archive.verify_integrity().unwrap(), inst.state_hash());

    // Execute REAL `crates/wrela-web/web/worker.js` headlessly in Node 25:
    // DecompressionStream('gzip') + WebAssembly.instantiate + OPFS persistence + ?seed=<hex16> regrow + Pause & Archive!
    let tmp_dir = std::env::temp_dir().join(format!("phase21_web_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let gz_path = tmp_dir.join("bundle.egg.gz");
    std::fs::write(&gz_path, &gz_bytes).unwrap();

    let worker_path = repo_root().join("crates/wrela-web/web/worker.js");
    let runner_mjs = tmp_dir.join("headless_check.mjs");
    let script = format!(
        r#"
import fs from "node:fs";
import {{ pathToFileURL }} from "node:url";
const mod = await import(pathToFileURL({worker:?}).href);
const gz = fs.readFileSync({gz:?});

// Run 1: Bootstrap with ?seed=0123456789abcdef + OPFS persistence
const opfs1 = new mod.MockOpfsDirectory();
const rt1 = new mod.DeterministicBootstrapRuntime(opfs1);
await rt1.loadGzippedBundle(gz, true);
const tel1 = await rt1.runDeepTimeBootstrap("?seed=0123456789abcdef", 64);

// Pause & Archive + Restore verification
const arch = await rt1.pauseAndArchive();
const opfsRestore = new mod.MockOpfsDirectory();
const rtRestore = new mod.DeterministicBootstrapRuntime(opfsRestore);
await rtRestore.loadGzippedBundle(gz, true);
const telRestore = rtRestore.restoreArchive(arch);

// Run 2: Independent fresh regrow from the SAME 16-char URL seed
const opfs2 = new mod.MockOpfsDirectory();
const rt2 = new mod.DeterministicBootstrapRuntime(opfs2);
await rt2.loadGzippedBundle(gz, true);
const tel2 = await rt2.runDeepTimeBootstrap("?seed=0123456789abcdef", 64);

// Run 3: Different 16-char URL seed must yield distinct stateHash
const opfs3 = new mod.MockOpfsDirectory();
const rt3 = new mod.DeterministicBootstrapRuntime(opfs3);
await rt3.loadGzippedBundle(gz, true);
const tel3 = await rt3.runDeepTimeBootstrap("?seed=fedcba9876543210", 64);

console.log(JSON.stringify({{
  tel1, tel2, tel3, telRestore,
  opfs_state_len: (await opfs1.readFile("wrela_state.bin")).length,
  arch_paused: arch.paused,
  arch_ticks: arch.tick_count
}}));
"#,
        worker = worker_path.to_str().unwrap(),
        gz = gz_path.to_str().unwrap(),
    );
    std::fs::write(&runner_mjs, script).unwrap();

    let node_out = Command::new("node")
        .arg(&runner_mjs)
        .output()
        .expect("node required for headless browser worker verification");
    assert!(
        node_out.status.success(),
        "headless Node worker failed: stdout={} stderr={}",
        String::from_utf8_lossy(&node_out.stdout),
        String::from_utf8_lossy(&node_out.stderr)
    );
    let res: serde_json::Value = serde_json::from_slice(&node_out.stdout).unwrap();
    let h1 = res["tel1"]["state_hash_hex"].as_str().unwrap();
    let h2 = res["tel2"]["state_hash_hex"].as_str().unwrap();
    let h3 = res["tel3"]["state_hash_hex"].as_str().unwrap();
    let h_rest = res["telRestore"]["state_hash_hex"].as_str().unwrap();

    assert_eq!(h1, expected_hash_hex, "Browser Wasm worker must match Wasmtime bit-for-bit!");
    assert_eq!(h1, h2, "16-char URL seed regrow must be bit-identical!");
    assert_eq!(h1, h_rest, "Pause & Archive restore must preserve exact stateHash!");
    assert_ne!(h1, h3, "Distinct URL seeds must produce distinct stateHashes!");
    assert_eq!(res["opfs_state_len"].as_u64().unwrap(), 1024);
    assert_eq!(res["arch_paused"].as_bool().unwrap(), true);
    assert_eq!(res["arch_ticks"].as_u64().unwrap(), 64);

    eprintln!(
        "[phase21] EggBundle total_gz={} B (rt={} B, gm={} B, primer={} B) <= 2 MB, headless worker == Wasmtime bit-exact stateHash={h1}",
        size_rep.total_bundle_gz_bytes,
        size_rep.runtime_and_sdf_gz_bytes,
        size_rep.genome_and_motifs_gz_bytes,
        size_rep.primer_scrolls_gz_bytes
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn phase21_part_c_live_1000_tick_ivc_proof_of_lineage_and_tamper_rejection() {
    let oracle = OracleClient::discover(None).expect("wrela-oracle required");
    let src = phase21_egg_bench_source();
    let built = compile_via_oracle(&oracle, &src, &BuildOptions::default()).expect("compile");
    let host = WrelaHost::new_default().expect("WrelaHost");
    let module = host.compile(&built.wasm_bytes).expect("compile");
    let mut inst = module.instantiate().expect("instantiate");

    let seed_hash = inst.state_hash();
    let mut transitions = Vec::with_capacity(1000);
    let mut prev_h = seed_hash;

    for tick in 0..1000u32 {
        let mut inp = [0u8; INPUT_SIZE];
        fill_seed_input(&mut inp, 0xCAFE_BABE_0000_0021, tick);
        inst.input_mut().copy_from_slice(&inp);
        let res = inst.call_zero_args("phase21_egg_ivc_step", 50_000_000).unwrap();
        let next_h = inst.state_hash();
        let ret_u32 = match res.return_val {
            Some(wrela_host::ReturnVal::I32(v)) => v as u32,
            Some(wrela_host::ReturnVal::I64(v)) => v as u32,
            _ => 0,
        };
        let mix_word = ret_u32 ^ u32::from_le_bytes(inp[16..20].try_into().unwrap());
        transitions.push(TickTransition {
            tick,
            prev_state_hash: prev_h,
            next_state_hash: next_h,
            mix_word,
        });
        prev_h = next_h;
    }

    let proof = prove_ivc_lineage(seed_hash, &transitions).expect("prove 1000-tick lineage");
    assert_eq!(proof.tick_count, 1000);
    assert_eq!(proof.final_hash, prev_h);
    assert_ne!(proof.final_hash, seed_hash);
    assert!(verify_ivc_proof(&proof, &transitions), "valid 1000-tick IVC proof must verify");
    assert!(verify_ivc_proof_succinct(&proof), "succinct HyperNova verifier must pass");

    // Negative mutant 1: single-bit weight/transition tamper at tick 500
    let mut tampered_trace = transitions.clone();
    tampered_trace[500].mix_word ^= 1;
    assert!(!verify_ivc_proof(&proof, &tampered_trace), "single-bit trace tamper MUST fail");

    // Negative mutant 2: single-bit final_hash tamper
    let mut tampered_proof = proof.clone();
    tampered_proof.final_hash ^= 1;
    assert!(!verify_ivc_proof(&tampered_proof, &transitions));
    assert!(!verify_ivc_proof_succinct(&tampered_proof));

    // Negative mutant 3: skipped tick (tick 500 dropped)
    let mut skipped = transitions.clone();
    skipped.remove(500);
    assert!(!verify_ivc_proof(&proof, &skipped), "skipped tick MUST fail");

    eprintln!(
        "[phase21] 1,000-tick Cryptographic Proof-of-Lineage (IVC) PASSED: seed={seed_hash:016x} -> final={:016x} (sumcheck rounds={})",
        proof.final_hash,
        proof.sumcheck.rounds.len()
    );
}

#[test]
fn phase21_part_d_stage2_wrelac_bootstrap_1000_programs_ge_1_5x_speedup() {
    let oracle = OracleClient::discover(None).expect("wrela-oracle required");
    let src = wrelac_source();

    // 1. Compile wrelac.Wrela with Gen-0 Lean `compileDev` -> `wrelac_gen0.wasm`
    let gen0 = compile_via_oracle(&oracle, &src, &BuildOptions::default())
        .expect("wrelac_gen0.wasm compileDev failed");

    // 2. Run `wrela tune --strict-prod` on wrelac.Wrela -> certify trace with Lean's 3-axiom kernel -> `wrelac_gen1.wasm`
    let wrela_bin = env!("CARGO_BIN_EXE_wrela");
    let gen1_path = std::env::temp_dir().join(format!("wrelac_gen1_{}.wasm", std::process::id()));
    let tune_out = Command::new(wrela_bin)
        .args([
            "tune",
            src.to_str().unwrap(),
            "--strict-prod",
            "--out",
            gen1_path.to_str().unwrap(),
        ])
        .output()
        .expect("wrela tune --strict-prod failed to spawn");
    assert!(
        tune_out.status.success(),
        "wrela tune --strict-prod on wrelac.Wrela failed: stdout={} stderr={}",
        String::from_utf8_lossy(&tune_out.stdout),
        String::from_utf8_lossy(&tune_out.stderr)
    );
    let gen1_wasm = std::fs::read(&gen1_path).expect("read wrelac_gen1.wasm");
    let _ = std::fs::remove_file(&gen1_path);

    let host = WrelaHost::new_default().expect("WrelaHost");
    let m0 = host.compile(&gen0.wasm_bytes).expect("compile gen0");
    let m1 = host.compile(&gen1_wasm).expect("compile gen1");
    let mut inst0 = m0.instantiate().expect("inst gen0");
    let mut inst1 = m1.instantiate().expect("inst gen1");

    // 3. Verify bit-exact fixed-point output across 1,000 diverse RVSDG test programs + >= 1.5x fuel reduction!
    let mut total_fuel_gen0: u64 = 0;
    let mut total_fuel_gen1: u64 = 0;
    let mut distinct_hashes: HashSet<u64> = HashSet::with_capacity(1000);

    for prog_id in 0..1000u64 {
        let mut inp = [0u8; INPUT_SIZE];
        fill_seed_input(&mut inp, prog_id.wrapping_mul(0x517C_C1B7_2722_0A95).wrapping_add(7), (prog_id & 0xFF) as u32);
        // Ensure valid opcodes 0..7 and active rewrite flags so matchers genuinely fire
        for node in 0..32usize {
            let off = node * 16;
            let op = ((prog_id as u32).wrapping_add(node as u32) % 7) as i32;
            inp[off..off + 4].copy_from_slice(&op.to_le_bytes());
            let rhs_choices = [0i32, 1, 2, 4, 8, (prog_id as i32) & 31];
            let rhs = rhs_choices[(node + (prog_id as usize)) % rhs_choices.len()];
            inp[off + 8..off + 12].copy_from_slice(&rhs.to_le_bytes());
            let flags = 1i32;
            inp[off + 12..off + 16].copy_from_slice(&flags.to_le_bytes());
        }

        inst0.state_mut().fill(0);
        inst0.output_mut().fill(0);
        inst0.input_mut().copy_from_slice(&inp);
        let r0 = inst0
            .call_zero_args("wrelac_compile_step", 50_000_000)
            .expect("gen0 step failed");

        inst1.state_mut().fill(0);
        inst1.output_mut().fill(0);
        inst1.input_mut().copy_from_slice(&inp);
        let r1 = inst1
            .call_zero_args("wrelac_compile_step", 50_000_000)
            .expect("gen1 step failed");

        assert_eq!(
            r0.return_val, r1.return_val,
            "wrelac_gen1 vs gen0 return mismatch on test program {prog_id}"
        );
        assert_eq!(
            inst0.state_hash(),
            inst1.state_hash(),
            "wrelac_gen1 vs gen0 stateHash mismatch on test program {prog_id}"
        );
        assert_eq!(
            inst0.output(),
            inst1.output(),
            "wrelac_gen1 vs gen0 output bytes mismatch on test program {prog_id}"
        );
        distinct_hashes.insert(inst1.state_hash());
        total_fuel_gen0 += r0.fuel_used;
        total_fuel_gen1 += r1.fuel_used;
    }

    assert!(
        distinct_hashes.len() > 900,
        "expected > 900 distinct outputs across 1,000 test programs, got {}",
        distinct_hashes.len()
    );
    let speedup = (total_fuel_gen0 as f64) / (total_fuel_gen1.max(1) as f64);
    eprintln!(
        "[phase21] Stage-2 wrelac.Wrela bootstrap: gen0_fuel={} gen1_fuel={} speedup={:.2}x (1,000/1,000 byte-identical, {} distinct hashes)",
        total_fuel_gen0,
        total_fuel_gen1,
        speedup,
        distinct_hashes.len()
    );
    assert!(
        speedup >= 1.5,
        "expected >= 1.5x fuel reduction on wrelac_gen1.wasm vs wrelac_gen0.wasm, got {speedup:.2}x"
    );
}
