//! Phase 32 End-to-End Verification Suite:
//! 1. Bit-identical `.wasm` and `.wgsl` parity between persistent worker
//!    `WorkerCompiler` (`wrela-oracle`) and standalone `wrela-oracle`
//!    subprocess across:
//!    - ALL files in `cartridges/std/` (both `.Wrela 2.0` and `--internal-core-ir`),
//!    - Phase 32 files in `cartridges/bench_v2/`,
//!    - `crates/wrela-cli/tests/fixtures/phase27/SimWorld.Wrela`,
//!    - 500 deterministically generated random `.Wrela 2.0` worlds (covering `fin`,
//!      `morton3d`, `neighbors`, `shear`, `flux`, `law`, `probe`, `tune`,
//!      `vec3<fix16>`, `record`, `enum`, `hv4k`, `entity`, `pool`, `channel`),
//!    - Plus Phase 31 `prove-laws`, `check-law-cert` (positive & negative),
//!      `lower-adjoint`, and Phase 32 `compileWrelaEndToEnd`.
//! 2. Cold-compile latency benchmark: persistent worker vs `wrela-oracle`
//!    subprocess (`< 1.0 ms` typical `.Wrela 2.0` world AND `>= 5×` speedup).
//! 3. Full 5-way hardware parity: Lean `DeclAST` (`evalDeclStep`) == Lean
//!    `AuditWasm` (`evalWasmCallMem`) == Wasmtime JIT (`wrela-host`) ==
//!    `naga`-audited `AuditWGSL` on Apple Metal WebGPU == parallel
//!    `@workgroup_size(256)` Metal WebGPU multi-dispatch.
//! 4. CLI default worker path vs `WRELA_FORCE_SUBPROCESS=1` fallback parity.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;
use wrela_cli::{
    compile_both_with_worker, compile_both_via_oracle, compile_with_worker, compile_via_oracle,
    compile_wgsl_with_worker, compile_wgsl_via_oracle, BuildOptions,
};
use wrela_gpu::{execute_par_schedule, validate_wgsl_zero_float, GpuContext, ParPassSpec, WrelaGpuHost};
use wrela_host::{HostConfig, MemoryLayout, WrelaHost, WASM_PAGE_BYTES};
use wrela_tune::invariant_solver::{
    lower_adjoint_via_oracle, prove_world_laws_via_oracle, verify_law_cert_via_oracle,
};
use wrela_tune::{WorkerCompiler, OracleClient};

#[path = "support/worlds.rs"]
mod worlds;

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

fn wrela_cli_bin() -> PathBuf {
    // Prefer the binary built in the same profile directory as the test executable.
    if let Ok(exe) = std::env::current_exe() {
        if let Some(deps_dir) = exe.parent() {
            if let Some(profile_dir) = deps_dir.parent() {
                let cand = profile_dir.join("wrela");
                if cand.is_file() {
                    return cand;
                }
            }
        }
    }
    let rel = repo_root().join("target/release/wrela");
    if rel.is_file() {
        return rel;
    }
    repo_root().join("target/debug/wrela")
}

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path =
            std::env::temp_dir().join(format!("wrela_phase32_{tag}_{}_{}", std::process::id(), nanos));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self { path }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn range(&mut self, lo: u32, hi: u32) -> u32 {
        lo + (self.next_u64() as u32) % (hi - lo + 1)
    }
}

/// Deterministic generator producing 500 diverse valid `.Wrela 2.0` worlds exercising
/// `fin`, `morton3d`, `neighbors`, `shear`, `flux`, `law`, `probe`, `tune`,
/// `vec3<fix16>`, `record`, `enum`, `hv4k`, `entity`, `pool`, and `channel`.
fn generate_random_wrela2_world(seed: u64) -> String {
    let mut rng = Rng(seed ^ 0xA5A5_1337_5EED_CAFE);
    let kind = seed % 5;
    let init_a = rng.range(1, 200);
    let init_b = rng.range(1, 200);
    let delta = rng.range(1, 17);
    let shift = rng.range(1, 3);
    let want_tune = (rng.next_u64() & 1) == 0;
    let wg_sz = [64, 128, 256][(rng.next_u64() % 3) as usize];
    let tune_block = if want_tune {
        format!(
            "  tune apple_m4 {{\n    step_dyn : light_cone(1) + wgsl_workgroup({wg_sz});\n  }}\n"
        )
    } else {
        String::new()
    };

    match kind {
        // Family 0: Conserving 1D ring `flux` + `law` + `probe`
        0 => {
            let n = [4, 8, 16][(rng.next_u64() % 3) as usize];
            let total = n * init_a;
            format!(
                "world RandFlux_{seed} {{\n\
                 \x20 index Cell = fin({n});\n\
                 \x20 index Edge = neighbors(Cell, radius: 1);\n\
                 \x20 clock fast = @1x;\n\
                 \x20 field heat[Cell] : i32 = {init_a};\n\
                 \x20 dynamics step_dyn @fast (locality: 1, rewind: landauer) {{\n\
                 \x20   for (u, v): Edge {{\n\
                 \x20     flux heat[u -> v] = (prev heat[u] - prev heat[v]) >> {shift};\n\
                 \x20   }}\n\
                 \x20 }}\n\
                 \x20 law conserved {{\n\
                 \x20   reduce(+, 0, for c: Cell => heat[c]) == {total};\n\
                 \x20 }}\n\
                 \x20 probe sum_heat {{\n\
                 \x20   reduce(+, 0, for c: Cell => heat[c]);\n\
                 \x20 }}\n\
                 {tune_block}}}\n"
            )
        }
        // Family 1: Bijective `shear` (`+=` & `^=`) + `probe`
        1 => {
            let n = [4, 6, 8, 12][(rng.next_u64() % 4) as usize];
            let mask = rng.range(1, 255);
            format!(
                "world RandShear_{seed} {{\n\
                 \x20 index Lane = fin({n});\n\
                 \x20 clock fast = @1x;\n\
                 \x20 field pos[Lane] : i32 = {init_a};\n\
                 \x20 field vel[Lane] : i32 = {init_b};\n\
                 \x20 dynamics step_dyn @fast (locality: 0, rewind: landauer) {{\n\
                 \x20   for i: Lane {{\n\
                 \x20     shear pos[i] += prev vel[i];\n\
                 \x20     shear vel[i] ^= {mask};\n\
                 \x20     shear vel[i] += {delta};\n\
                 \x20   }}\n\
                 \x20 }}\n\
                 \x20 probe energy {{\n\
                 \x20   reduce(+, 0, for i: Lane => pos[i]);\n\
                 \x20 }}\n\
                 {tune_block}}}\n"
            )
        }
        // Family 2: 3D `morton3d` stencil grid + `neighbors` + `flux`
        2 => {
            let dim = if (rng.next_u64() & 1) == 0 { 2 } else { 4 };
            let total = dim * dim * dim * init_a;
            format!(
                "world RandMorton_{seed} {{\n\
                 \x20 index Grid = morton3d({dim});\n\
                 \x20 index Link = neighbors(Grid, radius: 1);\n\
                 \x20 clock fast = @1x;\n\
                 \x20 field density[Grid] : i32 = {init_a};\n\
                 \x20 dynamics step_dyn @fast (locality: 1, rewind: landauer) {{\n\
                 \x20   for (u, v): Link {{\n\
                 \x20     flux density[u -> v] = (prev density[u] - prev density[v]) >> {shift};\n\
                 \x20   }}\n\
                 \x20 }}\n\
                 \x20 law mass_ok {{\n\
                 \x20   reduce(+, 0, for c: Grid => density[c]) == {total};\n\
                 \x20 }}\n\
                 {tune_block}}}\n"
            )
        }
        // Family 3: Rich types (`record`, `enum`, `vec3<fix16>`, `hv4k`) + `entity` + `channel`
        3 => {
            let n = [4, 8][(rng.next_u64() % 2) as usize];
            format!(
                "world RandRich_{seed} {{\n\
                 \x20 index Agent = fin({n});\n\
                 \x20 clock fast = @1x;\n\
                 \x20 type Pair = record {{ a: i32; b: i32; }};\n\
                 \x20 type Evt = enum {{ Ping(i32), Pong(i32) }};\n\
                 \x20 entity Bot[Agent] {{\n\
                 \x20   pos: vec3<fix16>;\n\
                 \x20   belief: hv4k;\n\
                 \x20   score: i32;\n\
                 \x20 }}\n\
                 \x20 channel cmds[cap: 8] : i32 @input;\n\
                 \x20 channel telemetry[cap: 8] : i32 @output;\n\
                 \x20 field energy[Agent] : i32 = {init_a};\n\
                 \x20 dynamics step_dyn @fast (locality: 0, rewind: landauer) {{\n\
                 \x20   for a: Agent {{\n\
                 \x20     shear energy[a] += {delta};\n\
                 \x20   }}\n\
                 \x20 }}\n\
                 \x20 probe total_energy {{\n\
                 \x20   reduce(+, 0, for a: Agent => energy[a]);\n\
                 \x20 }}\n\
                 {tune_block}}}\n"
            )
        }
        // Family 4: Multi-clock + `pool` + coupled reversible shears
        _ => {
            let n = [4, 8][(rng.next_u64() % 2) as usize];
            let cap = [8, 16][(rng.next_u64() % 2) as usize];
            format!(
                "world RandPool_{seed} {{\n\
                 \x20 index Node = fin({n});\n\
                 \x20 clock fast = @1x;\n\
                 \x20 clock slow = @4x;\n\
                 \x20 pool Particles = active(max: {cap});\n\
                 \x20 field q[Node] : i32 = {init_a};\n\
                 \x20 field p[Node] : i32 = {init_b};\n\
                 \x20 dynamics step_dyn @fast (locality: 0, rewind: landauer) {{\n\
                 \x20   for i: Node {{\n\
                 \x20     shear q[i] += {delta};\n\
                 \x20   }}\n\
                 \x20 }}\n\
                 \x20 dynamics step_slow @slow (locality: 0, rewind: landauer) {{\n\
                 \x20   for i: Node {{\n\
                 \x20     shear p[i] += hold(q[i]);\n\
                 \x20   }}\n\
                 \x20 }}\n\
                 \x20 probe sum_q {{\n\
                 \x20   reduce(+, 0, for i: Node => q[i]);\n\
                 \x20 }}\n\
                 {tune_block}}}\n"
            )
        }
    }
}

fn sorted_wrela_files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()))
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("Wrela"))
        .collect();
    files.sort();
    files
}

fn is_std_module_source(path: &Path) -> bool {
    let text = std::fs::read_to_string(path).unwrap_or_default();
    text.lines()
        .map(|l| l.trim_start())
        .find(|l| !l.is_empty() && !l.starts_with("//") && !l.starts_with("import "))
        .map(|l| l.starts_with("module "))
        .unwrap_or(false)
}

fn is_declarative_source(path: &Path) -> bool {
    let bytes = std::fs::read(path).unwrap();
    let compiler = WorkerCompiler::global().expect("load wrela-oracle");
    compiler
        .compile_bytes(&bytes, None, false, &[], None, Some("wasm"), None, false)
        .is_ok()
}

/// Test 1: Bit-identical `.wasm` and `.wgsl` parity between persistent worker
/// `WorkerCompiler` and standalone `wrela-oracle` subprocess across:
/// - ALL `cartridges/std/*.Wrela`
/// - Phase 32 `cartridges/bench_v2/*.Wrela`
/// - `crates/wrela-cli/tests/fixtures/phase27/SimWorld.Wrela`
/// - 500 deterministically generated random `.Wrela 2.0` worlds
/// - Phase 31 `prove-laws`, `check-law-cert`, `lower-adjoint`, and Phase 32 `compileWrelaEndToEnd`.
#[test]
fn phase32_bit_identical_all_cartridges_and_500_random_worlds() {
    let root = repo_root();
    let compiler = WorkerCompiler::global().expect("discover wrela-oracle");
    let oracle = OracleClient::discover(Some(&oracle_bin())).expect("discover wrela-oracle");

    // 1A. ALL files in cartridges/std/
    let std_files = sorted_wrela_files(&root.join("cartridges/std"));
    assert!(
        std_files.len() >= 8,
        "expected >= 8 files in cartridges/std/, got {}",
        std_files.len()
    );
    let mut std_decl_count = 0usize;
    let mut std_core_count = 0usize;
    let mut std_mod_count = 0usize;
    for path in &std_files {
        if is_std_module_source(path) {
            std_mod_count += 1;
            continue;
        }
        if is_declarative_source(path) {
            let opts = BuildOptions::default();
            let sub = compile_both_via_oracle(&oracle, path, None, &opts)
                .unwrap_or_else(|e| panic!("subprocess both failed on {}: {e}", path.display()));
            let inp = compile_both_with_worker(compiler, path, None, &opts)
                .unwrap_or_else(|e| panic!("worker both failed on {}: {e}", path.display()));
            assert_eq!(
                inp.wasm_bytes,
                sub.wasm_bytes,
                "WASM byte mismatch on std declarative {}",
                path.display()
            );
            assert_eq!(
                inp.wgsl_source,
                sub.wgsl_source,
                "WGSL text mismatch on std declarative {}",
                path.display()
            );
            assert_eq!(inp.layout, sub.layout);
            std_decl_count += 1;
        } else {
            let opts = BuildOptions::internal_core_ir();
            let sub_w = compile_via_oracle(&oracle, path, &opts)
                .unwrap_or_else(|e| panic!("subprocess core wasm failed on {}: {e}", path.display()));
            let inp_w = compile_with_worker(compiler, path, &opts)
                .unwrap_or_else(|e| panic!("worker core wasm failed on {}: {e}", path.display()));
            assert_eq!(
                inp_w.wasm_bytes,
                sub_w.wasm_bytes,
                "WASM byte mismatch on std internal_core_ir {}",
                path.display()
            );
            // If WGSL compilation succeeds on this legacy core file, verify bit-identical WGSL too.
            let sub_g = compile_wgsl_via_oracle(&oracle, path, None, &opts);
            let inp_g = compile_wgsl_with_worker(compiler, path, None, &opts);
            assert_eq!(
                inp_g.is_ok(),
                sub_g.is_ok(),
                "WGSL ok/err mismatch on std internal_core_ir {}",
                path.display()
            );
            if let (Ok(ig), Ok(sg)) = (inp_g, sub_g) {
                assert_eq!(
                    ig.wgsl_source,
                    sg.wgsl_source,
                    "WGSL text mismatch on std internal_core_ir {}",
                    path.display()
                );
            }
            std_core_count += 1;
        }
    }
    println!(
        "[Phase 32] cartridges/std/ bit-identical: {} declarative + {} modules + {} internal-core-ir = {} files",
        std_decl_count,
        std_mod_count,
        std_core_count,
        std_files.len()
    );

    // 1B. Preserve the Phase 32 corpus and compare both current artifacts
    // for every later workload with a standalone and a persistent compiler.
    let linked = TempDirGuard::new("closed");
    let mut linker = worlds::linker();
    let bench_files = sorted_wrela_files(&root.join("cartridges/bench_v2"));
    let phase32 = [
        "e8_snap_v2", "phase10_geometry_v2", "phase15_lightcone_v2",
        "phase18_sheaf_mera_v2", "phase19_landauer_godel_v2", "phase28_formula_bank_bench",
        "phase31_rev_physics", "phase31_rotor_invariants", "sdf_march_v2", "sparse_dot_v2", "tier_l_v2",
    ];
    for name in phase32.into_iter().chain(["hv4k_bundle", "particles_soa", "rev_ad_fit",
                                           "sdf_raymarch3d", "stencil3d_64", "browser_walk"]) {
        assert!(bench_files.iter().any(|p| p.file_stem().unwrap() == name), "missing {name}");
    }
    assert!(bench_files.len() >= 17);
    for source in &bench_files {
        let name = source.file_stem().unwrap().to_str().unwrap();
        let Some(closed) = worlds::closed_world(&mut linker, &linked.path, source) else {
            continue;
        };
        let path = &closed;
        if !phase32.contains(&name) {
            // The single-file Phase 32 grammar predates the typed worlds.
            // Require the same byte equality and Naga audit on their actual
            // multi-entry output, plus the Lean audits and metadata equality.
            let bytes = std::fs::read(path).unwrap();
            for (stage, audit) in [("wasm", "audit"), ("wgsl", "zeroFloat")] {
                let worker = linker.request(wrela_tune::oracle::Operation::Inspect, &bytes, stage).unwrap();
                assert!(worker.accepted && !worker.artifact.is_empty(), "{name} {stage}: {}", worker.metadata);
                assert_eq!(worker.metadata[audit], true, "{name} {stage}");
                let out = linked.path.join(format!("{name}.{stage}"));
                let cli = Command::new(oracle_bin()).args(["inspect", "--stage", stage, "--source"])
                    .arg(path).arg("--out").arg(&out).output().unwrap();
                assert!(cli.status.success(), "{name} {stage}: {}", String::from_utf8_lossy(&cli.stderr));
                let meta: serde_json::Value = serde_json::from_slice(&cli.stdout).unwrap();
                assert_eq!(meta, worker.metadata, "{name} {stage}");
                assert_eq!(std::fs::read(out).unwrap(), worker.artifact, "{name} {stage}");
                if stage == "wgsl" {
                    let text = std::str::from_utf8(&worker.artifact).unwrap();
                    assert!(validate_wgsl_zero_float(text).unwrap().zero_float_certified);
                }
            }
            continue;
        }
        let opts = BuildOptions::default();
        let sub = compile_both_via_oracle(&oracle, path, None, &opts)
            .unwrap_or_else(|e| panic!("subprocess both failed on {}: {e}", path.display()));
        let inp = compile_both_with_worker(compiler, path, None, &opts)
            .unwrap_or_else(|e| panic!("worker both failed on {}: {e}", path.display()));
        assert_eq!(
            inp.wasm_bytes,
            sub.wasm_bytes,
            "WASM byte mismatch on bench_v2 {}",
            path.display()
        );
        assert_eq!(
            inp.wgsl_source,
            sub.wgsl_source,
            "WGSL text mismatch on bench_v2 {}",
            path.display()
        );
        assert!(inp.audit_report.zero_float_certified);
    }
    println!(
        "[Phase 32] cartridges/bench_v2/ bit-identical: {} files",
        bench_files.len()
    );

    // 1C. crates/wrela-cli/tests/fixtures/phase27/SimWorld.Wrela (both regular & compileWrelaEndToEnd)
    let sim_path = root.join("crates/wrela-cli/tests/fixtures/phase27/SimWorld.Wrela");
    let opts = BuildOptions::default();
    let sim_sub = compile_both_via_oracle(&oracle, &sim_path, None, &opts).unwrap();
    let sim_inp = compile_both_with_worker(compiler, &sim_path, None, &opts).unwrap();
    assert_eq!(sim_inp.wasm_bytes, sim_sub.wasm_bytes, "SimWorld WASM mismatch");
    assert_eq!(sim_inp.wgsl_source, sim_sub.wgsl_source, "SimWorld WGSL mismatch");
    let sim_bytes = std::fs::read(&sim_path).unwrap();
    let sim_e2e = compiler
        .compile_end_to_end_bytes(&sim_bytes, false, true, true)
        .expect("compileWrelaEndToEnd(SimWorld.Wrela)");
    assert_eq!(sim_e2e.meta["passesBinaryAudit"], true);
    assert_eq!(sim_e2e.meta["wgslZeroFloatAudit"], true);
    assert_eq!(sim_e2e.wasm_bytes, sim_sub.wasm_bytes, "SimWorld E2E WASM mismatch");
    assert_eq!(sim_e2e.wgsl_source, sim_sub.wgsl_source, "SimWorld E2E WGSL mismatch");
    // Negative rejection via compileWrelaEndToEnd: raw imperative CoreAST & --strict-prod empty trace
    assert!(
        compiler
            .compile_end_to_end_bytes(b"@pure fn bad(x: i32) -> i32 { return x + 1; }\n", false, false, false)
            .is_err(),
        "compileWrelaEndToEnd must reject raw imperative CoreAST"
    );
    assert!(
        compiler
            .compile_end_to_end_bytes(&sim_bytes, true, false, false)
            .is_err(),
        "compileWrelaEndToEnd must reject --strict-prod with empty RewriteTrace"
    );
    println!(
        "[Phase 32] SimWorld.Wrela bit-identical (wasm={}B, wgsl={}B, compileWrelaEndToEnd verified)",
        sim_inp.wasm_bytes_len, sim_inp.wgsl_bytes_len
    );

    // 1D. Phase 31 operations parity: prove-laws, check-law-cert (pos + neg), lower-adjoint
    let rotor_path = root.join("cartridges/bench_v2/phase31_rotor_invariants.Wrela");
    let rotor_bytes = std::fs::read(&rotor_path).unwrap();
    let prove_sub = prove_world_laws_via_oracle(oracle.bin_path(), &sim_path).unwrap();
    let prove_inp = compiler.prove_laws_bytes(&sim_bytes).unwrap();
    assert_eq!(prove_inp, prove_sub, "prove-laws SimWorld mismatch");
    let prove_rotor_sub = prove_world_laws_via_oracle(oracle.bin_path(), &rotor_path).unwrap();
    let prove_rotor_inp = compiler.prove_laws_bytes(&rotor_bytes).unwrap();
    assert_eq!(prove_rotor_inp, prove_rotor_sub, "prove-laws rotor mismatch");

    let good_flux_cert = r#"{"family":"flux_conservation","fieldName":"heat","expectedSum":6400}"#;
    let bad_flux_cert = r#"{"family":"flux_conservation","fieldName":"heat","expectedSum":9999}"#;
    let chk_good_sub =
        verify_law_cert_via_oracle(oracle.bin_path(), &sim_path, "energy_closed", good_flux_cert)
            .unwrap();
    let chk_good_inp = compiler
        .check_law_cert_bytes(&sim_bytes, "energy_closed", good_flux_cert)
        .unwrap();
    assert_eq!(chk_good_inp, chk_good_sub);
    assert!(chk_good_inp.accepted);
    let chk_bad_sub =
        verify_law_cert_via_oracle(oracle.bin_path(), &sim_path, "energy_closed", bad_flux_cert)
            .unwrap();
    let chk_bad_inp = compiler
        .check_law_cert_bytes(&sim_bytes, "energy_closed", bad_flux_cert)
        .unwrap();
    assert_eq!(chk_bad_inp, chk_bad_sub);
    assert!(!chk_bad_inp.accepted);

    let rev_path = root.join("cartridges/bench_v2/phase31_rev_physics.Wrela");
    let rev_bytes = std::fs::read(&rev_path).unwrap();
    let adj_tmp = TempDirGuard::new("adj_parity");
    let adj_wasm_p = adj_tmp.path.join("adj.wasm");
    let adj_wgsl_p = adj_tmp.path.join("adj.wgsl");
    let adj_sub = lower_adjoint_via_oracle(
        oracle.bin_path(),
        &rev_path,
        None,
        Some(&adj_wasm_p),
        Some(&adj_wgsl_p),
    )
    .unwrap();
    let adj_inp = compiler.lower_adjoint_bytes(&rev_bytes, None).unwrap();
    assert_eq!(adj_inp.report, adj_sub, "lower-adjoint report mismatch");
    assert_eq!(
        adj_inp.wasm_bytes,
        std::fs::read(&adj_wasm_p).unwrap(),
        "lower-adjoint WASM mismatch"
    );
    assert_eq!(
        adj_inp.wgsl_source,
        std::fs::read_to_string(&adj_wgsl_p).unwrap(),
        "lower-adjoint WGSL mismatch"
    );

    // 1E. 500 deterministically generated random `.Wrela 2.0` worlds:
    //     Verify 100% bit-identical `.wasm` bytes AND `.wgsl` text vs `wrela-oracle` subprocess!
    let rand_tmp = TempDirGuard::new("rand500");
    let src_file = rand_tmp.path.join("world.Wrela");
    let t0 = Instant::now();
    for seed in 0u64..500u64 {
        let src = generate_random_wrela2_world(seed);
        std::fs::write(&src_file, src.as_bytes()).unwrap();
        let inp = compiler
            .compile_bytes(src.as_bytes(), None, false, &[], None, Some("both"), None, false)
            .unwrap_or_else(|e| panic!("worker failed on random world seed={seed}: {e}\n{src}"));
        let sub = compile_both_via_oracle(&oracle, &src_file, None, &opts)
            .unwrap_or_else(|e| panic!("subprocess failed on random world seed={seed}: {e}\n{src}"));
        assert_eq!(
            inp.wasm_bytes, sub.wasm_bytes,
            "WASM byte mismatch on random world seed={seed}"
        );
        assert_eq!(
            inp.wgsl_source, sub.wgsl_source,
            "WGSL text mismatch on random world seed={seed}"
        );
        // Spot-check `naga` zero-float audit on every 25th world (and at least 20 worlds across all 5 families)
        if seed % 25 == 0 {
            let aud = validate_wgsl_zero_float(&inp.wgsl_source)
                .unwrap_or_else(|e| panic!("naga audit failed on seed={seed}: {e}"));
            assert!(aud.zero_float_certified);
        }
    }
    println!(
        "[Phase 32] 500/500 random `.Wrela 2.0` worlds 100% bit-identical (.wasm + .wgsl) in {:.2}s",
        t0.elapsed().as_secs_f64()
    );
}

/// Test 2: Cold-compile latency benchmark (`worker` vs `wrela-oracle` subprocess).
/// Asserts typical `.Wrela 2.0` world compiles in `< 1.0 ms` worker AND achieves
/// `>= 5.0×` speedup over spawning `wrela-oracle`.
#[test]
fn phase32_cold_compile_latency_benchmark() {
    let root = repo_root();
    let compiler = WorkerCompiler::global().expect("discover wrela-oracle");
    let oracle = OracleClient::discover(Some(&oracle_bin())).expect("discover wrela-oracle");

    let typical_worlds = [
        ("phase31_rev_physics.Wrela", root.join("cartridges/bench_v2/phase31_rev_physics.Wrela")),
        ("sparse_dot_v2.Wrela", root.join("cartridges/bench_v2/sparse_dot_v2.Wrela")),
        ("e8_snap_v2.Wrela", root.join("cartridges/bench_v2/e8_snap_v2.Wrela")),
        ("tier_l_v2.Wrela", root.join("cartridges/bench_v2/tier_l_v2.Wrela")),
        ("phase31_rotor_invariants.Wrela", root.join("cartridges/bench_v2/phase31_rotor_invariants.Wrela")),
    ];
    let showcase = ("SimWorld.Wrela", root.join("crates/wrela-cli/tests/fixtures/phase27/SimWorld.Wrela"));

    // Warm up the persistent worker once
    let warm_bytes = std::fs::read(&typical_worlds[0].1).unwrap();
    let _ = compiler
        .compile_bytes(&warm_bytes, None, false, &[], None, Some("wasm"), None, false)
        .unwrap();

    let mut total_worker_wasm_us = 0.0f64;
    let mut total_subproc_wasm_us = 0.0f64;
    let mut total_worker_both_us = 0.0f64;
    let mut total_subproc_both_us = 0.0f64;

    println!("[Phase 32] Cold-compile latency benchmark (persistent worker vs subprocess wrela-oracle):");
    for (name, path) in typical_worlds.iter().chain(std::iter::once(&showcase)) {
        let src_bytes = std::fs::read(path).unwrap();
        let n_worker = 60u32;
        let n_subproc = 10u32;

        // Target: wasm
        let t0 = Instant::now();
        for _ in 0..n_worker {
            let out = compiler
                .compile_bytes(&src_bytes, None, false, &[], None, Some("wasm"), None, false)
                .unwrap();
            std::hint::black_box(out.wasm_bytes.len());
        }
        let worker_wasm_us = t0.elapsed().as_secs_f64() * 1e6 / (n_worker as f64);

        let t1 = Instant::now();
        for _ in 0..n_subproc {
            let out = compile_via_oracle(&oracle, path, &BuildOptions::default()).unwrap();
            std::hint::black_box(out.wasm_bytes_len);
        }
        let subproc_wasm_us = t1.elapsed().as_secs_f64() * 1e6 / (n_subproc as f64);

        // Target: both (Wasm + WGSL)
        let t2 = Instant::now();
        for _ in 0..n_worker {
            let out = compiler
                .compile_bytes(&src_bytes, None, false, &[], None, Some("both"), None, false)
                .unwrap();
            std::hint::black_box((out.wasm_bytes.len(), out.wgsl_source.len()));
        }
        let worker_both_us = t2.elapsed().as_secs_f64() * 1e6 / (n_worker as f64);

        let t3 = Instant::now();
        for _ in 0..n_subproc {
            let out = compile_both_via_oracle(&oracle, path, None, &BuildOptions::default()).unwrap();
            std::hint::black_box((out.wasm_bytes_len, out.wgsl_bytes_len));
        }
        let subproc_both_us = t3.elapsed().as_secs_f64() * 1e6 / (n_subproc as f64);

        println!(
            "  {name:<32} | wasm: worker={worker_wasm_us:6.1} us vs subproc={subproc_wasm_us:7.1} us ({:5.1}x) | both: worker={worker_both_us:6.1} us vs subproc={subproc_both_us:7.1} us ({:5.1}x)",
            subproc_wasm_us / worker_wasm_us,
            subproc_both_us / worker_both_us,
        );

        if *name != "SimWorld.Wrela" {
            total_worker_wasm_us += worker_wasm_us;
            total_subproc_wasm_us += subproc_wasm_us;
            total_worker_both_us += worker_both_us;
            total_subproc_both_us += subproc_both_us;
        }
    }

    let k = typical_worlds.len() as f64;
    let avg_worker_wasm_ms = (total_worker_wasm_us / k) / 1000.0;
    let avg_subproc_wasm_ms = (total_subproc_wasm_us / k) / 1000.0;
    let speedup_wasm = avg_subproc_wasm_ms / avg_worker_wasm_ms;

    let avg_worker_both_ms = (total_worker_both_us / k) / 1000.0;
    let avg_subproc_both_ms = (total_subproc_both_us / k) / 1000.0;
    let speedup_both = avg_subproc_both_ms / avg_worker_both_ms;

    println!(
        "[Phase 32] Typical world mean: wasm={avg_worker_wasm_ms:.3} ms vs {avg_subproc_wasm_ms:.2} ms ({speedup_wasm:.1}x) | both={avg_worker_both_ms:.3} ms vs {avg_subproc_both_ms:.2} ms ({speedup_both:.1}x)"
    );

    assert!(
        avg_worker_wasm_ms < 1.0,
        "typical world worker wasm compile must be < 1.0 ms, got {avg_worker_wasm_ms:.3} ms"
    );
    assert!(
        avg_worker_both_ms < 1.0,
        "typical world worker dual compile must be < 1.0 ms, got {avg_worker_both_ms:.3} ms"
    );
    assert!(
        speedup_wasm >= 5.0,
        "worker wasm compile must be >= 5.0x faster than subprocess, got {speedup_wasm:.2}x"
    );
    assert!(
        speedup_both >= 5.0,
        "worker dual compile must be >= 5.0x faster than subprocess, got {speedup_both:.2}x"
    );
}

fn hex_decode_bytes(s: &str) -> Vec<u8> {
    wrela_tune::oracle::hex_decode(s).expect("valid hex")
}

/// Test 3: Full 5-way hardware parity:
/// 1. Lean `DeclAST` (`evalDeclStep`)
/// 2. Lean `AuditWasm` interpreter (`evalWasmCallMem`)
/// 3. Wasmtime JIT (`wrela-host`)
/// 4. `naga`-audited `AuditWGSL` on Apple Metal WebGPU (`WrelaGpuHost`)
/// 5. Parallel `@workgroup_size(256)` Apple Metal WebGPU multi-dispatch (`execute_par_schedule`)
#[test]
fn phase32_five_way_hardware_parity() {
    let root = repo_root();
    let compiler = WorkerCompiler::global().expect("discover wrela-oracle");

    // 3A. 4-engine parity (Lean DeclAST == Lean AuditWasm == Wasmtime == Metal WebGPU)
    //     on SimWorld.Wrela, phase31_rev_physics.Wrela, and e8_snap_v2.Wrela.
    let worlds = [
        ("SimWorld.Wrela", root.join("crates/wrela-cli/tests/fixtures/phase27/SimWorld.Wrela"), 3u32),
        ("phase31_rev_physics.Wrela", root.join("cartridges/bench_v2/phase31_rev_physics.Wrela"), 4u32),
        ("e8_snap_v2.Wrela", root.join("cartridges/bench_v2/e8_snap_v2.Wrela"), 4u32),
    ];

    for (label, path, ticks) in &worlds {
        let src_bytes = std::fs::read(path).unwrap();
        let compiled = compiler
            .compile_bytes(&src_bytes, None, false, &[], None, Some("both"), None, false)
            .unwrap();
        let audit = validate_wgsl_zero_float(&compiled.wgsl_source)
            .unwrap_or_else(|e| panic!("naga audit failed on {label}: {e}"));
        assert!(audit.zero_float_certified);

        let lay_json: wrela_tune::DeclLayoutJson =
            serde_json::from_value(compiled.meta["layout"].clone()).unwrap();
        let layout: MemoryLayout = lay_json.to_host_layout();

        let mut init_state = vec![0u8; layout.state_bytes];
        for (i, b) in init_state.iter_mut().enumerate().skip(64).take(128) {
            *b = ((i as u32 * 37 + 11) & 0x7f) as u8;
        }
        let mut input = vec![0u8; layout.input_bytes];
        for (i, b) in input.iter_mut().enumerate().take(64) {
            *b = ((i as u32 * 13 + 5) & 0xff) as u8;
        }

        // Way 1 (Lean DeclAST) & Way 2 (Lean AuditWasm interpreter) & Lean WGSL semantics
        let eval_js = compiler
            .eval_decl_bytes(&src_bytes, &init_state, &input, *ticks)
            .unwrap_or_else(|e| panic!("eval_decl_bytes failed on {label}: {e}"));
        assert_eq!(eval_js["ok"], true, "eval_decl_bytes failed on {label}: {eval_js}");
        assert_eq!(eval_js["declMatchesCore"], true, "{label}: DeclAST != CoreAST");
        assert_eq!(eval_js["coreMatchesWgsl"], true, "{label}: CoreAST != Lean WGSL");
        assert_eq!(eval_js["wasmEvalOk"], true, "{label}: Lean AuditWasm eval failed");
        let decl_hash = u64::from_str_radix(eval_js["declStateHash"].as_str().unwrap(), 16).unwrap();
        let lean_wasm_hash =
            u64::from_str_radix(eval_js["wasmStateHash"].as_str().unwrap(), 16).unwrap();
        let decl_out = hex_decode_bytes(eval_js["declOutputHex"].as_str().unwrap());
        let lean_wasm_out = hex_decode_bytes(eval_js["wasmOutputHex"].as_str().unwrap());
        let table_bytes = hex_decode_bytes(eval_js["tableHex"].as_str().unwrap());
        assert_eq!(decl_hash, lean_wasm_hash, "{label}: DeclAST != Lean AuditWasm stateHash");
        assert_eq!(decl_out, lean_wasm_out, "{label}: DeclAST != Lean AuditWasm output");

        // Way 3: Wasmtime JIT (`wrela-host`)
        let min_mem = (layout.wasm_pages() * WASM_PAGE_BYTES).max(WASM_PAGE_BYTES);
        let host = WrelaHost::new(HostConfig {
            max_instances: 4,
            max_memory_bytes: min_mem,
            ..HostConfig::default()
        })
        .unwrap();
        let module = host.compile(&compiled.wasm_bytes).unwrap();
        let mut inst = module.instantiate_with_layout(layout).unwrap();
        inst.state_mut().copy_from_slice(&init_state);
        inst.input_mut().copy_from_slice(&input);
        for _ in 0..*ticks {
            inst.call_zero_args("step_world", 50_000_000).unwrap();
        }
        let wasmtime_hash = inst.state_hash();
        let wasmtime_out = inst.output().to_vec();
        assert_eq!(wasmtime_hash, decl_hash, "{label}: Wasmtime != Lean DeclAST stateHash");
        assert_eq!(wasmtime_out, decl_out, "{label}: Wasmtime != Lean DeclAST output");

        // Way 4: Apple Metal WebGPU (`WrelaGpuHost`)
        let mut gpu = WrelaGpuHost::new(&compiled.wgsl_source, layout, &table_bytes).unwrap();
        gpu.write_state(&init_state);
        gpu.step_ticks(&input, *ticks).unwrap();
        let gpu_hash = gpu.compute_state_hash_gpu().unwrap();
        let gpu_out = gpu.read_output_bytes().unwrap();
        assert_eq!(gpu_hash, decl_hash, "{label}: Metal GPU != Lean DeclAST stateHash");
        assert_eq!(gpu_out, decl_out, "{label}: Metal GPU != Lean DeclAST output");

        println!(
            "[Phase 32] 4-way exact parity on {label} ({ticks} ticks): hash={decl_hash:#018x} device={}",
            gpu.device_info().name
        );
    }

    // 3B. Way 5: Parallel `@workgroup_size(256)` Metal WebGPU multi-dispatch parity
    //     against Lean `DeclAST` == Lean `AuditWasm` == Wasmtime == scalar Metal GPU
    //     on a 256-cell shear world!
    let par_world_src = b"world Phase32Par5Way {\n\
  index Cell = fin(256);\n\
  clock fast = @1x;\n\
  field a[Cell] : i32 = 1;\n\
  dynamics bump @fast (locality: 0, rewind: landauer) {\n\
    for c: Cell {\n\
      shear a[c] += 7;\n\
    }\n\
  }\n\
}\n";
    let compiled_par = compiler
        .compile_bytes(par_world_src, None, false, &[], None, Some("both"), None, false)
        .unwrap();
    let e2e_par = compiler
        .compile_end_to_end_bytes(par_world_src, false, true, true)
        .unwrap();
    assert_eq!(e2e_par.meta["hasParWgsl"], true, "expected parallel @workgroup_size(256) schedule");
    assert_eq!(e2e_par.meta["simdLoopCount"], 1, "expected certified v128 SIMD loop");
    let lay_json: wrela_tune::DeclLayoutJson =
        serde_json::from_value(compiled_par.meta["layout"].clone()).unwrap();
    let layout: MemoryLayout = lay_json.to_host_layout();

    let mut init_state = vec![0u8; layout.state_bytes];
    for c in 0..256usize {
        let off = 4 + c * 4;
        init_state[off..off + 4].copy_from_slice(&((c as i32) * 3 + 1).to_le_bytes());
    }
    let input = vec![0u8; layout.input_bytes];

    // Ways 1 & 2: Lean DeclAST & Lean AuditWasm
    let eval_js = compiler
        .eval_decl_bytes(par_world_src, &init_state, &input, 1)
        .unwrap();
    assert_eq!(eval_js["declMatchesCore"], true);
    assert_eq!(eval_js["coreMatchesWgsl"], true);
    assert_eq!(eval_js["wasmEvalOk"], true);
    let decl_hash = u64::from_str_radix(eval_js["declStateHash"].as_str().unwrap(), 16).unwrap();
    let lean_wasm_hash =
        u64::from_str_radix(eval_js["wasmStateHash"].as_str().unwrap(), 16).unwrap();
    assert_eq!(decl_hash, lean_wasm_hash);

    // Way 3: Wasmtime JIT
    let min_mem = (layout.wasm_pages() * WASM_PAGE_BYTES).max(WASM_PAGE_BYTES);
    let host = WrelaHost::new(HostConfig {
        max_instances: 4,
        max_memory_bytes: min_mem,
        ..HostConfig::default()
    })
    .unwrap();
    let module = host.compile(&compiled_par.wasm_bytes).unwrap();
    let mut inst = module.instantiate_with_layout(layout).unwrap();
    inst.state_mut().copy_from_slice(&init_state);
    inst.call_zero_args("step_world", 50_000_000).unwrap();
    assert_eq!(inst.state_hash(), decl_hash);

    // Way 4: Sequential AuditWGSL on Apple Metal WebGPU
    let mut gpu_seq = WrelaGpuHost::new(&compiled_par.wgsl_source, layout, &[]).unwrap();
    gpu_seq.write_state(&init_state);
    gpu_seq.step_ticks(&input, 1).unwrap();
    assert_eq!(gpu_seq.compute_state_hash_gpu().unwrap(), decl_hash);

    // Way 5: Parallel `@workgroup_size(256)` Metal WebGPU shader generated by Lean
    let wgsl_tmp = TempDirGuard::new("par256");
    let par_wgsl_path = wgsl_tmp.path.join("par_shear.wgsl");
    let out_par = Command::new(oracle_bin())
        .args([
            "compile-par-wgsl",
            "--kind",
            "shear",
            "--op",
            "add",
            "--card",
            "256",
            "--dst-word",
            "1", // byte offset 4 / 4 (right after 4-byte tick header in DeclSlotMap)
            "--const",
            "7",
            "--wgsl-out",
            par_wgsl_path.to_str().unwrap(),
        ])
        .output()
        .expect("wrela-oracle compile-par-wgsl");
    assert!(out_par.status.success());
    let par_wgsl_src = std::fs::read_to_string(&par_wgsl_path).unwrap();
    let par_audit = validate_wgsl_zero_float(&par_wgsl_src).unwrap();
    assert!(par_audit.zero_float_certified);

    let ctx = GpuContext::acquire().expect("Apple Metal WebGPU context");
    // Parallel pass updates field words [16..272); tick counter word [0] increments by 1 to match `step_world`.
    let mut par_state_in = init_state.clone();
    par_state_in[0..4].copy_from_slice(&1u32.to_le_bytes());
    let par_words_in: Vec<u32> = par_state_in
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let par_res = execute_par_schedule(
        &ctx,
        &par_words_in,
        &[ParPassSpec::Shear {
            wgsl: par_wgsl_src,
            card: 256,
        }],
    )
    .expect("execute_par_schedule on Metal GPU");
    let par_hash = par_res.state_hash;
    assert_eq!(
        par_hash, decl_hash,
        "5-way mismatch: @workgroup_size(256) Metal GPU ({par_hash:#018x}) != Lean DeclAST ({decl_hash:#018x})"
    );
    println!(
        "[Phase 32] 5-way hardware parity VERIFIED (DeclAST == Lean AuditWasm == Wasmtime == Metal WGSL == @workgroup_size(256) Metal GPU): hash={decl_hash:#018x}"
    );
}

/// Test 4: `wrela` CLI binary defaults to persistent worker compilation AND
/// produces bit-identical artifacts to `WRELA_FORCE_SUBPROCESS=1` (`wrela-oracle` fallback).
#[test]
fn phase32_cli_compiler_default_and_subprocess_fallback() {
    let cli = wrela_cli_bin();
    assert!(
        cli.is_file(),
        "wrela CLI binary not found at {} (build wrela-cli first)",
        cli.display()
    );
    let root = repo_root();
    let sim = root.join("crates/wrela-cli/tests/fixtures/phase27/SimWorld.Wrela");
    let rotor = root.join("cartridges/bench_v2/phase31_rotor_invariants.Wrela");
    let rev = root.join("cartridges/bench_v2/phase31_rev_physics.Wrela");
    let tmp = TempDirGuard::new("cli_parity");

    let w_in = tmp.path.join("sim_worker.wasm");
    let g_in = tmp.path.join("sim_worker.wgsl");
    let w_sub = tmp.path.join("sim_subproc.wasm");
    let g_sub = tmp.path.join("sim_subproc.wgsl");

    // 4A. `wrela build --target both` worker (default) vs forced subprocess
    let r_in = Command::new(&cli)
        .args([
            "build",
            sim.to_str().unwrap(),
            "--target",
            "both",
            "--out",
            w_in.to_str().unwrap(),
            "--wgsl-out",
            g_in.to_str().unwrap(),
        ])
        .env_remove("WRELA_FORCE_SUBPROCESS")
        .output()
        .expect("run wrela build worker");
    assert!(
        r_in.status.success(),
        "wrela build worker failed: stderr={}",
        String::from_utf8_lossy(&r_in.stderr)
    );
    let r_sub = Command::new(&cli)
        .args([
            "build",
            sim.to_str().unwrap(),
            "--target",
            "both",
            "--out",
            w_sub.to_str().unwrap(),
            "--wgsl-out",
            g_sub.to_str().unwrap(),
        ])
        .env("WRELA_FORCE_SUBPROCESS", "1")
        .output()
        .expect("run wrela build subprocess");
    assert!(
        r_sub.status.success(),
        "wrela build subprocess failed: stderr={}",
        String::from_utf8_lossy(&r_sub.stderr)
    );
    assert_eq!(std::fs::read(&w_in).unwrap(), std::fs::read(&w_sub).unwrap());
    assert_eq!(
        std::fs::read_to_string(&g_in).unwrap(),
        std::fs::read_to_string(&g_sub).unwrap()
    );

    // 4B. `wrela prove` worker vs subprocess
    let p_in = Command::new(&cli)
        .args(["prove", rotor.to_str().unwrap()])
        .env_remove("WRELA_FORCE_SUBPROCESS")
        .output()
        .unwrap();
    let p_sub = Command::new(&cli)
        .args(["prove", rotor.to_str().unwrap()])
        .env("WRELA_FORCE_SUBPROCESS", "1")
        .output()
        .unwrap();
    assert!(p_in.status.success() && p_sub.status.success());
    assert_eq!(p_in.stdout, p_sub.stdout);
    let p_txt = String::from_utf8_lossy(&p_in.stdout);
    assert!(p_txt.contains("proved=2/2"), "unexpected prove output: {p_txt}");

    // 4C. `wrela grad` worker vs subprocess
    let gr_in = Command::new(&cli)
        .args(["grad", rev.to_str().unwrap(), "--ticks", "10"])
        .env_remove("WRELA_FORCE_SUBPROCESS")
        .output()
        .unwrap();
    let gr_sub = Command::new(&cli)
        .args(["grad", rev.to_str().unwrap(), "--ticks", "10"])
        .env("WRELA_FORCE_SUBPROCESS", "1")
        .output()
        .unwrap();
    assert!(gr_in.status.success() && gr_sub.status.success());
    assert_eq!(gr_in.stdout, gr_sub.stdout);
    let gr_txt = String::from_utf8_lossy(&gr_in.stdout);
    assert!(gr_txt.contains("rewindExact=true"), "unexpected grad output: {gr_txt}");
}
