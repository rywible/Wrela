//! Phase 21 End-to-End Verification Suite (Option B Non-Vitalist Hygiene + Round 3 Fixes):
//! 1. Part A: FactoredBrain lazy decay == dense (full state hash), 64-256 KB NVMe/OPFS
//!    FlashSlab, certified HoloDefectIndex syndrome bypass (`defectMask = cold ^ env`),
//!    deterministic T+max(1,K) delay contract, persistent WideHv4k episodic index.
//! 2. Part B: <= 2.0 MB gzipped Deterministic Seed Bundle (`SeedBundle`), runnable
//!    browser worker (`attachWorkerMessageHandler` via `onmessage`/`postMessage` + mock
//!    `fetch("./bundle.wrela.gz")`) executing WebAssembly + DecompressionStream('gzip') +
//!    OPFS inflated 64 KB FlashSlab persistence + ?seed=<hex16> bit-exact regrow +
//!    Safari <= 128 MB safe mode + Pause & Archive + §1.7/Option B anti-delusion audit.
//! 3. Part C: Live 1,000-tick Cryptographic Proof-of-Lineage / Execution Receipt
//!    (`IvcProof` via exact Lean 8-column `wrelaStepCcs` + HyperNova multilinear sum-check),
//!    strictly rejecting fabricated re-proves, single-bit header/witness tampers, and skipped ticks.
//! 4. Part D: Stage-2 self-certifying supercompiler (`cartridges/std/wrelac.Wrela`):
//!    Gen-0 `compileDev` vs Lean-certified `--strict-prod` Gen-1 byte-identical across
//!    1,000 RVSDG test programs, zero rewrite mismatches (`mismatch_count == 0`), active
//!    rewrites (`rewrite_count > 0`), and `>= 1.5x` lower fuel!

use std::collections::HashSet;
use std::path::PathBuf;
use std::process::Command;
use wrela_cli::{
    compile_via_oracle, compile_wgsl_via_oracle, fill_seed_input, BuildOptions,
};
use wrela_flash::{
    BoundedLruSlabCache, DeterministicDelayEngine, EpisodicHvIndex, EpisodicRecord,
    FactoredBrain, FlashSlab, HoloDefectIndex, NvmeSlabStore, PlasticNeuron,
    SlabStorageBackend, WideHv4k,
};
use wrela_host::{WrelaHost, INPUT_SIZE};
use wrela_ivc::{
    commit_witness, prove_ivc_lineage, verify_ivc_proof, verify_ivc_receipt, IvcProof,
    SumCheckProof, TickTransition,
};
use wrela_web::{
    format_url_seed, parse_url_seed, ArchiveSnapshot, GenomeMotifsSection, PrimerScrollsSection,
    RuntimeSdfSection, SafariSafeModeConfig, SdfRoomSpec, SeedBundle, WelfareMarkerMonitor,
    BOOTSTRAP_INDEX_HTML, BOOTSTRAP_WORKER_JS, SEED_BUNDLE_MAX_TOTAL_GZ_BYTES,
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

fn phase21_bundle_bench_source() -> PathBuf {
    repo_root().join("cartridges/bench/phase21_bundle_ivc_bench.Wrela")
}

fn wrelac_source() -> PathBuf {
    repo_root().join("cartridges/std/wrelac.Wrela")
}

#[test]
fn phase21_part_a_flash_offloading_lazy_decay_and_certified_bypass() {
    // 1. Lazy decay == dense per-tick decay across 500 ticks (full canonical hash)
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

    // 2. NVMe 64-256 KB FlashSlab + certified HoloDefectIndex syndrome bypass + T+K delay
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

    // Certified construction directly from backing store (Major 4 fix)
    let mut defect_idx = HoloDefectIndex::build_from_store(&nvme, &[0, 1], |id| {
        if id == 0 { slab0.payload_word() } else { 0 }
    })
    .unwrap();
    assert_eq!(defect_idx.header(0).unwrap().defect_mask(), 0);
    assert_ne!(defect_idx.header(1).unwrap().defect_mask(), 0);
    assert!(defect_idx.audit_header_against_store(0, &nvme).unwrap());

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
fn phase21_part_b_seed_bundle_under_2mb_and_runnable_worker_onmessage() {
    // §1.7 + Option B Anti-Delusion Honesty audit on browser UI & worker copy
    for (name, text) in [
        ("index.html", BOOTSTRAP_INDEX_HTML),
        ("worker.js", BOOTSTRAP_WORKER_JS),
    ] {
        let low = text.to_ascii_lowercase();
        for banned in [
            "alive",
            "sentient",
            "conscious",
            "living",
            "fertilized",
            "grow your alien",
            "proof-of-life",
            "proof of life",
            "egg",
        ] {
            assert!(!low.contains(banned), "§1.7/Option B violation in {name}: '{banned}'");
        }
    }

    let oracle = OracleClient::discover(None).expect("wrela-oracle required");
    let src = phase21_bundle_bench_source();
    let built_wasm =
        compile_via_oracle(&oracle, &src, &BuildOptions::internal_core_ir()).expect("Wasm compile failed");
    let built_wgsl = compile_wgsl_via_oracle(
        &oracle,
        &src,
        Some("phase21_bundle_ivc_step"),
        &BuildOptions::internal_core_ir(),
    )
    .expect("WGSL compile failed");
    assert!(built_wgsl.audit_report.zero_float_certified);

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
    let bundle = SeedBundle {
        schema: "wrela_seed_bundle_v1".to_string(),
        entry_fn: "phase21_bundle_ivc_step".to_string(),
        default_seed_hex: "0123456789abcdef".to_string(),
        state_bytes: None,
        input_bytes: None,
        runtime_and_sdf: RuntimeSdfSection {
            runtime_wasm_bytes: built_wasm.wasm_bytes.clone(),
            runtime_wgsl_source: built_wgsl.wgsl_source.clone(),
            sdf_room: SdfRoomSpec::default(),
        },
        genome_and_motifs: GenomeMotifsSection {
            genome_seed_bytes: (0..8192u32).map(|i| ((i * 7 + 3) & 255) as u8).collect(),
            e8_motif_seeds: e8_motifs,
        },
        primer_scrolls: PrimerScrollsSection { primer_scrolls },
        safari_safe_mode: SafariSafeModeConfig::default_mobile_safari(),
        lineage_receipt: None,
    };

    let size_rep = bundle.audit_budgets().expect("SeedBundle budgets must pass");
    assert!(size_rep.within_all_budgets);
    assert!(size_rep.total_bundle_gz_bytes <= SEED_BUNDLE_MAX_TOTAL_GZ_BYTES);
    let gz_bytes = bundle.to_gzip_bytes().expect("gzip SeedBundle");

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
        let _ = inst.call_zero_args("phase21_bundle_ivc_step", 50_000_000).unwrap();
    }
    let expected_hash_hex = format!("{:016x}", inst.state_hash());

    let archive = ArchiveSnapshot::create_paused(seed_u64, 64, 65_536, inst.state().to_vec());
    assert_eq!(archive.state_hash_hex, expected_hash_hex);
    assert_eq!(archive.verify_integrity().unwrap(), inst.state_hash());
    let monitor = WelfareMarkerMonitor::default();
    assert_eq!(monitor.report_line(), "none observed");

    // Exercise the ACTUAL browser worker `onmessage` / `postMessage` + `fetch("./bundle.wrela.gz")`
    // protocol inside Node 25 (Major 2 fix!), verifying OPFS state + 64 KB FlashSlab + regrow!
    let tmp_dir = std::env::temp_dir().join(format!("phase21_web_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let gz_path = tmp_dir.join("bundle.wrela.gz");
    let slab_out_path = tmp_dir.join("opfs_slab_0.wfls");
    std::fs::write(&gz_path, &gz_bytes).unwrap();

    let worker_path = tmp_dir.join("bootstrap.mjs");
    std::fs::write(&worker_path, wrela_web::BOOTSTRAP_WORKER_JS).unwrap();
    let runner_mjs = tmp_dir.join("headless_worker_check.mjs");
    let script = format!(
        r#"
import fs from "node:fs";
import {{ pathToFileURL }} from "node:url";
const mod = await import(pathToFileURL({worker:?}).href);
const gzBuf = fs.readFileSync({gz:?});

function makeWorkerHarness() {{
  const opfs = new mod.MockOpfsDirectory();
  const responses = [];
  let resolver = null;
  const scope = {{
    onmessage: null,
    postMessage(msg) {{
      responses.push(msg);
      if (resolver) {{ const r = resolver; resolver = null; r(msg); }}
    }}
  }};
  const mockFetch = async (url) => ({{
    ok: url === "./bundle.wrela.gz",
    status: url === "./bundle.wrela.gz" ? 200 : 404,
    async arrayBuffer() {{ return gzBuf.buffer.slice(gzBuf.byteOffset, gzBuf.byteOffset + gzBuf.byteLength); }}
  }});
  mod.attachWorkerMessageHandler(scope, opfs, mockFetch);
  const send = (data) => new Promise((resolve) => {{
    resolver = resolve;
    scope.onmessage({{ data }});
  }});
  return {{ send, opfs }};
}}

// Worker 1: exact browser index.html message sequence (fetch bundleUrl -> bootstrap -> pause_and_archive)
const w1 = makeWorkerHarness();
const tel1 = await w1.send({{ cmd: "bootstrap", seed: "?seed=0123456789abcdef", bundleUrl: "./bundle.wrela.gz", burstTicks: 64, safariSafeMode: true }});
const pausedMsg = await w1.send({{ cmd: "pause_and_archive" }});

// Export inflated 64 KB FlashSlab written to OPFS so Rust verifies its WFLS header & checksum!
fs.writeFileSync({slab_out:?}, await w1.opfs.readFile("slab_0.wfls"));

// Worker 2: independent fresh worker restoring the paused archive (+ rejecting tick_count: 0)
const wRestore = makeWorkerHarness();
await wRestore.send({{ cmd: "load_bundle", bundleGzBytes: new Uint8Array(gzBuf), safariSafeMode: true }});
const telRestore = await wRestore.send({{ cmd: "restore_archive", archive: pausedMsg.archive }});
const zeroTickArchive = Object.assign({{}}, pausedMsg.archive, {{ tick_count: 0 }});
const zeroTickRejected = await wRestore.send({{ cmd: "restore_archive", archive: zeroTickArchive }});

// Worker 3: independent regrow from the SAME 16-char URL seed
const w2 = makeWorkerHarness();
const tel2 = await w2.send({{ cmd: "bootstrap", seed: "?seed=0123456789abcdef", bundleUrl: "./bundle.wrela.gz", burstTicks: 64, safariSafeMode: true }});

// Worker 4: distinct 16-char URL seed
const w3 = makeWorkerHarness();
const tel3 = await w3.send({{ cmd: "bootstrap", seed: "?seed=fedcba9876543210", bundleUrl: "./bundle.wrela.gz", burstTicks: 64, safariSafeMode: true }});

console.log(JSON.stringify({{
  tel1, tel2, tel3, telRestore,
  zero_tick_ok: zeroTickRejected.ok,
  opfs_files: await w1.opfs.listFiles(),
  arch_paused: pausedMsg.archive.paused,
  arch_ticks: pausedMsg.archive.tick_count
}}));
"#,
        worker = worker_path.to_str().unwrap(),
        gz = gz_path.to_str().unwrap(),
        slab_out = slab_out_path.to_str().unwrap(),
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
    assert_eq!(res["tel1"]["ok"], true);
    let h1 = res["tel1"]["state_hash_hex"].as_str().unwrap();
    let h2 = res["tel2"]["state_hash_hex"].as_str().unwrap();
    let h3 = res["tel3"]["state_hash_hex"].as_str().unwrap();
    let h_rest = res["telRestore"]["state_hash_hex"].as_str().unwrap();

    assert_eq!(h1, expected_hash_hex, "Browser Wasm worker must match Wasmtime bit-for-bit!");
    assert_eq!(h1, h2, "16-char URL seed regrow must be bit-identical!");
    assert_eq!(h1, h_rest, "Pause & Archive restore must preserve exact stateHash!");
    assert_ne!(h1, h3, "Distinct URL seeds must produce distinct stateHashes!");
    assert_eq!(res["tel1"]["welfare_markers"].as_str().unwrap(), "none observed");
    assert_eq!(res["zero_tick_ok"].as_bool().unwrap(), false, "worker.js restoreArchive MUST reject tick_count == 0");
    assert_eq!(res["arch_paused"].as_bool().unwrap(), true);
    assert_eq!(res["arch_ticks"].as_u64().unwrap(), 64);

    // Verify the 64 KB FlashSlab persisted by worker.js into OPFS passes Rust's FlashSlab checksum & header validation!
    let slab_raw = std::fs::read(&slab_out_path).expect("read opfs slab_0.wfls");
    let parsed_slab = FlashSlab::from_bytes(&slab_raw).expect("OPFS slab_0.wfls must be a valid 64KB FlashSlab");
    assert_eq!(parsed_slab.byte_len(), 65_536);

    eprintln!(
        "[phase21] SeedBundle total_gz={} B (rt={} B, gm={} B, primer={} B) <= 2 MB, runnable worker onmessage == Wasmtime bit-exact stateHash={h1}, OPFS slab_0.wfls=65536 B verified",
        size_rep.total_bundle_gz_bytes,
        size_rep.runtime_and_sdf_gz_bytes,
        size_rep.genome_and_motifs_gz_bytes,
        size_rep.primer_scrolls_gz_bytes
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn phase21_part_c_live_1000_tick_ivc_proof_of_lineage_and_reprove_rejection() {
    let oracle = OracleClient::discover(None).expect("wrela-oracle required");
    let src = phase21_bundle_bench_source();
    let built = compile_via_oracle(&oracle, &src, &BuildOptions::internal_core_ir()).expect("compile");
    let host = WrelaHost::new_default().expect("WrelaHost");
    let module = host.compile(&built.wasm_bytes).expect("compile");
    let mut inst = module.instantiate().expect("instantiate");

    // Initialize deterministic non-zero seedState (state[8]) & seedHash (state[12])
    let seed_state: u32 = 0x1357_2468;
    let seed_hash: u32 = 0x811C_9DC5;
    inst.state_mut()[8..12].copy_from_slice(&seed_state.to_le_bytes());
    inst.state_mut()[12..16].copy_from_slice(&seed_hash.to_le_bytes());

    let mut transitions = Vec::with_capacity(1000);
    let mut prev_s = seed_state;
    let mut prev_h = seed_hash;

    for tick in 0..1000u32 {
        let mut inp = [0u8; INPUT_SIZE];
        fill_seed_input(&mut inp, 0xCAFE_BABE_0000_0021, tick);
        let input_word = u32::from_le_bytes(inp[16..20].try_into().unwrap());
        inst.input_mut().copy_from_slice(&inp);
        let _ = inst.call_zero_args("phase21_bundle_ivc_step", 50_000_000).unwrap();
        let next_s = u32::from_le_bytes(inst.state()[8..12].try_into().unwrap());
        let next_h = u32::from_le_bytes(inst.state()[12..16].try_into().unwrap());
        transitions.push(TickTransition {
            tick,
            prev_state: prev_s,
            input_word,
            next_state: next_s,
            prev_hash: prev_h,
            next_hash: next_h,
        });
        prev_s = next_s;
        prev_h = next_h;
    }

    let proof =
        prove_ivc_lineage(seed_state, seed_hash, &transitions).expect("prove 1000-tick lineage");
    assert_eq!(proof.tick_count, 1000);
    assert_eq!(proof.final_state, prev_s);
    assert_eq!(proof.final_hash, prev_h);
    assert_ne!(proof.final_hash, seed_hash);
    assert!(verify_ivc_proof(&proof, &transitions), "valid 1000-tick IVC proof must verify");
    assert!(verify_ivc_receipt(&proof), "unforgeable standalone IVC receipt verifier must pass");

    // Verify SeedBundle::audit_budgets accepts the genuine 1,000-tick receipt and rejects forged ones
    let mut receipt_bundle = SeedBundle {
        schema: "wrela_seed_bundle_v1".to_string(),
        entry_fn: "phase21_bundle_ivc_step".to_string(),
        default_seed_hex: "0123456789abcdef".to_string(),
        state_bytes: None,
        input_bytes: None,
        runtime_and_sdf: RuntimeSdfSection {
            runtime_wasm_bytes: built.wasm_bytes.clone(),
            runtime_wgsl_source: "// parity".to_string(),
            sdf_room: SdfRoomSpec::default(),
        },
        genome_and_motifs: GenomeMotifsSection {
            genome_seed_bytes: vec![1, 2, 3, 4],
            e8_motif_seeds: vec![[2, 2, 0, 0, 0, 0, 0, 0]],
        },
        primer_scrolls: PrimerScrollsSection {
            primer_scrolls: vec![vec![1, 2, 3, 4]],
        },
        safari_safe_mode: SafariSafeModeConfig::default_mobile_safari(),
        lineage_receipt: Some(proof.clone()),
    };
    assert!(
        receipt_bundle.audit_budgets().is_ok(),
        "SeedBundle::audit_budgets must accept genuine 1,000-tick IVC receipt"
    );

    // Critical 1 anti-vacuity: attempting to RE-PROVE a fabricated transition MUST fail!
    let mut fabricated = transitions.clone();
    fabricated[500].next_hash ^= 1;
    fabricated[501].prev_hash ^= 1;
    assert!(
        prove_ivc_lineage(seed_state, seed_hash, &fabricated).is_err(),
        "re-proving fabricated next_hash MUST fail wrelaStepCcs!"
    );
    let mut fabricated_state = transitions.clone();
    fabricated_state[500].next_state ^= 1;
    fabricated_state[501].prev_state ^= 1;
    assert!(
        prove_ivc_lineage(seed_state, seed_hash, &fabricated_state).is_err(),
        "re-proving fabricated next_state MUST fail wrelaStepCcs!"
    );

    // Critical 1 anti-vacuity: standalone receipt verifier & SeedBundle::audit_budgets MUST reject
    // tampered seed_hash / final_hash / tick_count / input_words AND forged-from-scratch receipts!
    let mut bad_seed = proof.clone();
    bad_seed.seed_hash ^= 1;
    assert!(!verify_ivc_receipt(&bad_seed));
    assert!(!verify_ivc_proof(&bad_seed, &transitions));

    let mut bad_final = proof.clone();
    bad_final.final_hash ^= 1;
    assert!(!verify_ivc_receipt(&bad_final));
    assert!(!verify_ivc_proof(&bad_final, &transitions));
    receipt_bundle.lineage_receipt = Some(bad_final);
    assert!(
        receipt_bundle.audit_budgets().is_err(),
        "SeedBundle::audit_budgets MUST reject tampered lineage_receipt"
    );

    let mut bad_ticks = proof.clone();
    bad_ticks.tick_count = 999;
    assert!(!verify_ivc_receipt(&bad_ticks));

    let mut bad_input = proof.clone();
    bad_input.input_words[500] ^= 1;
    assert!(!verify_ivc_receipt(&bad_input));

    let trivial_w = vec![1, 0, 0, 1, 0, 0, 2, 0];
    let forged = IvcProof {
        seed_state: 0xDEAD_BEEF,
        seed_hash: 0x1111_2222,
        final_state: 0x9999_8888,
        final_hash: 0x7777_6666,
        tick_count: 16,
        input_words: vec![0u32; 16],
        inputs_digest: [0xAB; 32],
        folded_witness: trivial_w.clone(),
        folded_witness_commit: commit_witness(&trivial_w),
        folded_commitment: [0xCD; 32],
        lineage_chain_digest: [0xEF; 32],
        transcript_root: [0x12; 32],
        sumcheck: SumCheckProof {
            num_vars: 2,
            beta: vec![1, 1],
            rounds: vec![],
            final_eval: 0,
        },
    };
    assert!(!verify_ivc_receipt(&forged));
    receipt_bundle.lineage_receipt = Some(forged);
    assert!(
        receipt_bundle.audit_budgets().is_err(),
        "SeedBundle::audit_budgets MUST reject forged-from-scratch lineage_receipt"
    );

    // Skipped tick MUST fail both verify and re-prove!
    let mut skipped = transitions.clone();
    skipped.remove(500);
    assert!(!verify_ivc_proof(&proof, &skipped));
    assert!(prove_ivc_lineage(seed_state, seed_hash, &skipped).is_err());

    eprintln!(
        "[phase21] 1,000-tick exact wrelaStepCcs Proof-of-Lineage (IVC) PASSED: ({seed_state:08x},{seed_hash:08x}) -> ({prev_s:08x},{prev_h:08x}) (fabricated re-prove, forged receipt & SeedBundle tamper rejected!)"
    );
}

#[test]
fn phase21_part_d_stage2_wrelac_bootstrap_1000_programs_ge_1_5x_speedup() {
    let oracle = OracleClient::discover(None).expect("wrela-oracle required");
    let src = wrelac_source();

    // 1. Compile wrelac.Wrela with Gen-0 Lean `compileDev` -> `wrelac_gen0.wasm`
    let gen0 = compile_via_oracle(&oracle, &src, &BuildOptions::internal_core_ir())
        .expect("wrelac_gen0.wasm compileDev failed");

    // 2. Run `wrela tune --strict-prod` on wrelac.Wrela -> Lean-certified `wrelac_gen1.wasm`
    let wrela_bin = env!("CARGO_BIN_EXE_wrela");
    let gen1_path = std::env::temp_dir().join(format!("wrelac_gen1_{}.wasm", std::process::id()));
    let tune_out = Command::new(wrela_bin)
        .args([
            "tune",
            src.to_str().unwrap(),
            "--internal-core-ir",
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

    // 3. Verify bit-exact fixed-point output AND semantic preservation (`mismatch_count == 0`,
    //    `rewrite_count > 0`) across 1,000 diverse RVSDG test programs + >= 1.5x fuel reduction!
    let mut total_fuel_gen0: u64 = 0;
    let mut total_fuel_gen1: u64 = 0;
    let mut total_rewrites: u64 = 0;
    let mut distinct_hashes: HashSet<u64> = HashSet::with_capacity(1000);

    for prog_id in 0..1000u64 {
        let mut inp = [0u8; INPUT_SIZE];
        fill_seed_input(
            &mut inp,
            prog_id.wrapping_mul(0x517C_C1B7_2722_0A95).wrapping_add(7),
            (prog_id & 0xFF) as u32,
        );
        for node in 0..32usize {
            let off = node * 16;
            let op = ((prog_id as u32).wrapping_add(node as u32) % 7) as i32;
            inp[off..off + 4].copy_from_slice(&op.to_le_bytes());
            // Mix non-overflowing positive lhs values (to exercise range-guarded Mul->Shl)
            // with explicit negative & near-INT32_MAX signed i32s (to stress saturation safety!).
            let lhs: i32 = if (node & 1) == 0 {
                (((prog_id as u32).wrapping_mul(37).wrapping_add(node as u32 * 13)) & 0xFFFF) as i32
            } else {
                match (prog_id as usize + node) % 4 {
                    0 => -1_000_000_000i32.wrapping_add(prog_id as i32),
                    1 => 0x7FFF_FF00u32 as i32 - (node as i32),
                    2 => -((prog_id as i32) * 1024 + (node as i32) + 1),
                    _ => ((prog_id as u32)
                        .wrapping_mul(0x9E37_79B9)
                        .wrapping_add((node as u32).wrapping_mul(0x85EB_CA6B))) as i32,
                }
            };
            inp[off + 4..off + 8].copy_from_slice(&lhs.to_le_bytes());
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
        let rewrite_count = i32::from_le_bytes(inst1.output()[516..520].try_into().unwrap());
        let mismatch_count = i32::from_le_bytes(inst1.output()[520..524].try_into().unwrap());
        assert_eq!(
            mismatch_count, 0,
            "Major 3 check: wrelac.Wrela rewrites MUST preserve canonical semantics on program {prog_id}"
        );
        total_rewrites += rewrite_count as u64;
        distinct_hashes.insert(inst1.state_hash());
        total_fuel_gen0 += r0.fuel_used;
        total_fuel_gen1 += r1.fuel_used;
    }

    assert!(
        total_rewrites > 5_000,
        "expected > 5,000 certified RVSDG rewrites fired across 1,000 programs, got {total_rewrites}"
    );
    assert!(
        distinct_hashes.len() > 900,
        "expected > 900 distinct outputs across 1,000 test programs, got {}",
        distinct_hashes.len()
    );
    let speedup = (total_fuel_gen0 as f64) / (total_fuel_gen1.max(1) as f64);
    eprintln!(
        "[phase21] Stage-2 wrelac.Wrela bootstrap: gen0_fuel={} gen1_fuel={} speedup={:.2}x (1,000/1,000 byte-identical, {} rewrites, 0 semantic mismatches, {} distinct hashes)",
        total_fuel_gen0,
        total_fuel_gen1,
        speedup,
        total_rewrites,
        distinct_hashes.len()
    );
    assert!(
        speedup >= 1.5,
        "expected >= 1.5x fuel reduction on wrelac_gen1.wasm vs wrelac_gen0.wasm, got {speedup:.2}x"
    );
}
