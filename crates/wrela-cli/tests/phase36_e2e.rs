//! Phase 36 End-to-End Verification Suite:
//! 1. `EndToEndArtifact` contains ZERO detached sidecar fields (`parWgsl?`, `polyTile?`, `simdLoops`).
//! 2. Compiled `wasmBytes` embeds REAL `0xFD` `v128` SIMD instructions directly inside the single
//!    audited `.wasm` module for eligible SoA loops, runs cleanly on Wasmtime, and stays bit-exact
//!    against Lean `DeclEval`.
//! 3. `wrela-oracle par-v2` proves 3-way bit-identical multi-tick parity (`DeclEval == ParIR ==
//!    ParToWgsl(reversed workgroup permutation)`) with `@workgroup_size(256)` and zero floats across
//!    `parShear`, 3D `morton3d` `parEdgeFlux`, and `std/observe.Wrela` worlds.
//! 4. Real `ParIR`-driven Rust certificate dispatch (`dispatch_from_par_ir`) consumes `par-v2`'s
//!    `parStmtSummary` and emits valid `<= 16,384 B` SRAM `ParPolyTileProposal` + verified Light-Cone certs.
//! 5. Combined LOC of `WrelaVerify/ParLawVerify.lean` + `WrelaVerify/ParAD.lean` drops by > 40%
//!    compared to legacy `WrelaSpec/DeclVerify.lean` + `WrelaSpec/DeclAD.lean`.

use std::path::PathBuf;
use std::process::Command;
use wrela_host::{HostConfig, MemoryLayout, WrelaHost, WASM_PAGE_BYTES};
use wrela_tune::{dispatch_from_par_ir, CpuTarget, DeclLayoutJson, ParIRProgDesc, WorkerCompiler};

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

struct TempDirGuard(PathBuf);
impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let p = std::env::temp_dir().join(format!(
            "wrela_phase36_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn run_par_v2(
    src_path: &std::path::Path,
    deps: &[(&str, PathBuf)],
    ticks: usize,
) -> serde_json::Value {
    let mut cmd = Command::new(oracle_bin());
    cmd.arg("par-v2")
        .arg("--source")
        .arg(src_path)
        .arg("--ticks")
        .arg(ticks.to_string());
    for (k, p) in deps {
        cmd.arg("--dep").arg(format!("{k}={}", p.display()));
    }
    let out = cmd.output().expect("run wrela-oracle par-v2");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "wrela-oracle par-v2 failed (status {:?})\nstdout: {stdout}\nstderr: {stderr}",
        out.status.code()
    );
    serde_json::from_str(stdout.trim()).expect("parse par-v2 JSON")
}

#[test]
fn phase36_exit_gate_zero_detached_sidecars_and_loc_reduction() {
    let root = repo_root();

    // 1. Inspect `EndToEndArtifact` struct definition in `spec/WrelaSpec/EndToEndSound.lean`
    //    to confirm ZERO detached sidecar fields (`parWgsl?`, `polyTile?`, `simdLoops`).
    let e2e_src = std::fs::read_to_string(root.join("spec/WrelaSpec/EndToEndSound.lean")).unwrap();
    let struct_start = e2e_src
        .find("structure EndToEndArtifact where")
        .expect("EndToEndArtifact struct must exist");
    let struct_block = &e2e_src[struct_start..(struct_start + 900).min(e2e_src.len())];
    let struct_end = struct_block.find("\n\n").unwrap_or(struct_block.len());
    let struct_body = &struct_block[..struct_end];
    assert!(
        !struct_body.contains("parWgsl?"),
        "EndToEndArtifact must not have detached `parWgsl?` sidecar:\n{struct_body}"
    );
    assert!(
        !struct_body.contains("polyTile?"),
        "EndToEndArtifact must not have detached `polyTile?` sidecar:\n{struct_body}"
    );
    assert!(
        !struct_body.contains("simdLoops :"),
        "EndToEndArtifact must not have detached `simdLoops` sidecar:\n{struct_body}"
    );
    assert!(
        struct_body.contains("parProg? : Option WrelaIR.ParProg"),
        "EndToEndArtifact must carry unified `parProg? : Option WrelaIR.ParProg`"
    );

    // 2. Verify combined LOC of `ParLawVerify.lean` + `ParAD.lean` is > 40% below legacy
    //    `DeclVerify.lean` + `DeclAD.lean`.
    let legacy_verify = std::fs::read_to_string(root.join("spec/WrelaSpec/DeclVerify.lean"))
        .unwrap()
        .lines()
        .count();
    let legacy_ad = std::fs::read_to_string(root.join("spec/WrelaSpec/DeclAD.lean"))
        .unwrap()
        .lines()
        .count();
    let par_verify = std::fs::read_to_string(root.join("spec/WrelaVerify/ParLawVerify.lean"))
        .unwrap()
        .lines()
        .count();
    let par_ad = std::fs::read_to_string(root.join("spec/WrelaVerify/ParAD.lean"))
        .unwrap()
        .lines()
        .count();
    let legacy_total = legacy_verify + legacy_ad;
    let par_total = par_verify + par_ad;
    let reduction_pct = ((legacy_total as f64 - par_total as f64) / legacy_total as f64) * 100.0;
    assert!(
        reduction_pct >= 40.0,
        "ParLawVerify ({par_verify}) + ParAD ({par_ad}) = {par_total} LOC must reduce legacy DeclVerify ({legacy_verify}) + DeclAD ({legacy_ad}) = {legacy_total} LOC by >= 40% (got {reduction_pct:.1}%)"
    );
}

#[test]
fn phase36_unified_v128_wasm_and_three_way_par_ir_parity() {
    let tmp = TempDirGuard::new("parity");

    // 1. Contiguous 1D SoA `parShear` world (non-multiple-of-4 cardinality 35 -> tests v128 + scalar tail!)
    let shear_src = "\
world Phase36ShearSimd {
  index Cell = fin(35);
  clock fast = @1x;
  field a[Cell] : i32 = 5;
  dynamics bump @fast (locality: 0, rewind: landauer) {
    for c: Cell {
      shear a[c] += 7;
    }
  }
}
";
    let shear_path = tmp.0.join("shear.Wrela");
    std::fs::write(&shear_path, shear_src).unwrap();

    let par_js = run_par_v2(&shear_path, &[], 4);
    assert_eq!(par_js["ok"], true);
    assert_eq!(par_js["world"], "Phase36ShearSimd");
    assert_eq!(par_js["threeWayParityOk"], true);
    assert_eq!(par_js["wgslWorkgroup256"], true);
    assert_eq!(par_js["wgslZeroFloat"], true);
    assert!(
        par_js["wgslBytes"].as_u64().unwrap() > 650,
        "ParToWgsl must emit real non-empty compute body inside clockGate (got {} bytes)",
        par_js["wgslBytes"]
    );
    assert!(par_js["simdLoopCount"].as_u64().unwrap() >= 1);
    assert_eq!(par_js["wasmHasV128"], true);

    // 2. Verify the worker `compile_end_to_end_bytes` embeds REAL `0xFD` `v128` opcodes
    //    directly into `art.wasmBytes`, passes binary audit, and runs on Wasmtime identically!
    let compiler = WorkerCompiler::global().expect("load wrela-oracle");
    let e2e = compiler
        .compile_end_to_end_bytes(shear_src.as_bytes(), false, true, true)
        .expect("compile_end_to_end_bytes");
    assert_eq!(e2e.meta["passesBinaryAudit"], true);
    assert_eq!(e2e.meta["wgslZeroFloatAudit"], true);
    assert_eq!(e2e.meta["hasParWgsl"], true);
    assert!(e2e.meta["parPassCount"].as_u64().unwrap() >= 1);
    assert_eq!(e2e.meta["simdLoopCount"], 1);
    assert_eq!(
        e2e.meta["wasmHasV128"], true,
        "compiled wasmBytes itself must embed real 0xFD v128 SIMD opcodes"
    );
    assert!(
        e2e.wasm_bytes.contains(&0xFD),
        "raw wasmBytes must contain 0xFD SIMD prefix byte"
    );

    // Execute the v128-embedded `.wasm` directly on Wasmtime JIT and verify bit-exact parity!
    let lay_json: DeclLayoutJson =
        serde_json::from_value(e2e.meta["layout"].clone()).expect("parse layout");
    let layout: MemoryLayout = lay_json.to_host_layout();
    let min_mem = (layout.wasm_pages() * WASM_PAGE_BYTES).max(WASM_PAGE_BYTES);
    let host = WrelaHost::new(HostConfig {
        max_instances: 4,
        max_memory_bytes: min_mem,
        ..HostConfig::default()
    })
    .expect("create WrelaHost");
    let module = host
        .compile(&e2e.wasm_bytes)
        .expect("compile v128-embedded wasm on Wasmtime");
    let mut inst = module
        .instantiate_with_layout(layout)
        .expect("instantiate v128-embedded wasm on Wasmtime");
    let mut init_state = vec![0u8; layout.state_bytes];
    for c in 0..35usize {
        let off = 4 + c * 4;
        init_state[off..off + 4].copy_from_slice(&5i32.to_le_bytes());
    }
    let input = vec![0u8; layout.input_bytes];
    inst.state_mut().copy_from_slice(&init_state);
    inst.call_zero_args("step_world", 50_000_000)
        .expect("step_world on v128-embedded wasm");
    let wasm_hash = inst.state_hash();

    let eval_js = compiler
        .eval_decl_bytes(shear_src.as_bytes(), &init_state, &input, 1)
        .expect("eval_decl_bytes");
    let decl_hash = u64::from_str_radix(eval_js["declStateHash"].as_str().unwrap(), 16).unwrap();
    assert_eq!(
        wasm_hash, decl_hash,
        "Wasmtime execution of v128-embedded wasmBytes must match Lean DeclEval bit-for-bit"
    );

    // 3. 3D Morton `parEdgeFlux` conserving world + real Rust `dispatch_from_par_ir`
    let flux_src = "\
world Phase36MortonFlux {
  index Cell = morton3d(4);
  index Edge = neighbors(Cell, radius: 1);
  clock fast = @1x;
  field heat[Cell] : i32 = 100;
  dynamics diffuse @fast (locality: 1, rewind: landauer) {
    for (u, v): Edge {
      flux heat[u -> v] = (prev heat[u] - prev heat[v]) >> 2;
    }
  }
}
";
    let flux_path = tmp.0.join("morton_flux.Wrela");
    std::fs::write(&flux_path, flux_src).unwrap();

    let flux_js = run_par_v2(&flux_path, &[], 3);
    assert_eq!(flux_js["ok"], true);
    assert_eq!(flux_js["threeWayParityOk"], true);
    assert_eq!(flux_js["wgslWorkgroup256"], true);
    assert_eq!(flux_js["wgslZeroFloat"], true);

    let par_desc: ParIRProgDesc = serde_json::from_value(flux_js).expect("parse ParIRProgDesc");
    let disp = dispatch_from_par_ir(&par_desc, &[], CpuTarget::AppleM4);
    assert!(
        !disp.poly_tile_proposals.is_empty(),
        "real ParIR dispatch must emit >= 1 PolyTileProposal for 3D Morton edge flux"
    );
    for pt in &disp.poly_tile_proposals {
        assert!(pt.fits_16kb_sram && pt.shared_bytes <= 16_384);
        assert_eq!((pt.grid_x, pt.grid_y, pt.grid_z), (4, 4, 4));
    }
    assert_eq!(
        disp.light_cone_certs_verified, 0,
        "4x4x4 grid cannot fit two 2*r*k-separated clusters in-bounds; must honestly emit 0 certs"
    );

    // 3b. Separable 1D `fin(24)` edge-flux world MUST emit >= 1 in-bounds Light-Cone cert!
    let lc_src = "\
world Phase36LightConeFlux {
  index Cell = fin(24);
  index Edge = neighbors(Cell, radius: 1);
  clock fast = @1x;
  field heat[Cell] : i32 = 100;
  dynamics diffuse @fast (locality: 1, rewind: landauer) {
    for (u, v): Edge {
      flux heat[u -> v] = (prev heat[u] - prev heat[v]) >> 2;
    }
  }
}
";
    let lc_path = tmp.0.join("lc_flux.Wrela");
    std::fs::write(&lc_path, lc_src).unwrap();
    let lc_js = run_par_v2(&lc_path, &[], 2);
    assert_eq!(lc_js["ok"], true);
    assert_eq!(lc_js["threeWayParityOk"], true);
    let lc_desc: ParIRProgDesc = serde_json::from_value(lc_js).expect("parse lc ParIRProgDesc");
    let lc_disp = dispatch_from_par_ir(&lc_desc, &[], CpuTarget::AppleM4);
    assert!(
        lc_disp.light_cone_certs_verified >= 1,
        "24-cell domain must verify >= 1 strictly in-bounds Light-Cone separation certificate"
    );
    assert!(
        lc_disp.scanout_proposals.is_empty(),
        "non-observe flux program must emit 0 ScanoutCert proposals"
    );

    // 4. Multi-module `std/observe.Wrela` world lowers cleanly through `par-v2`
    let obs_world = "\
import \"std/observe.Wrela\" as Obs;

world Phase36ObserveWorld {
  index Cell = fin(8);
  clock fast = @1x;
  field u[Cell] : i32 = 10;
  field v[Cell] : i32 = 4;
  dynamics tick_v @fast (locality: 0, rewind: landauer) {
    for c: Cell {
      shear v[c] += Obs.wht_butterfly_sum(prev u[c], 2);
    }
  }
}
";
    let obs_path = tmp.0.join("obs_world.Wrela");
    std::fs::write(&obs_path, obs_world).unwrap();
    let obs_js = run_par_v2(
        &obs_path,
        &[(
            "std/observe.Wrela",
            repo_root().join("cartridges/std/observe.Wrela"),
        )],
        2,
    );
    assert_eq!(obs_js["ok"], true);
    assert_eq!(obs_js["threeWayParityOk"], true);
    assert_eq!(obs_js["wgslWorkgroup256"], true);
    assert_eq!(obs_js["wgslZeroFloat"], true);
}

#[test]
fn model_parity_cannot_mask_a_missing_artifact() {
    let tmp = TempDirGuard::new("blocked");
    let src = include_str!("../../../cartridges/bench_v2/phase31_rev_physics.Wrela")
        .replace("+= vel[i]", "+= to_i32(to_fix16(vel[i]) / to_fix16(2))");
    let path = tmp.0.join("nested.Wrela");
    std::fs::write(&path, &src).unwrap();
    let js = run_par_v2(&path, &[], 3);
    assert_eq!(js["threeWayParityOk"], true);
    assert_eq!(js["hardwareExecuted"], false);
    assert_eq!(js["wgslBytes"], 0, "{js}");
    assert_eq!(js["wgslWorkgroup256"], false);
    assert_eq!(js["wgslZeroFloat"], false);
    assert_eq!(js["wasmHasV128"], false);
    assert_eq!(js["exactLowering"], false);
    let d = &js["blocked"];
    let start = d["byteStart"].as_u64().unwrap() as usize;
    let end = d["byteEnd"].as_u64().unwrap() as usize;
    assert_eq!(&src[start..end], "to_fix16(vel[i]) / to_fix16(2)");
    assert!(d["message"].is_string());
    assert_eq!(d["node"], "binop");
    assert_eq!(d["operation"], "/");
    assert_eq!(d["type"], "fix16");
    assert_eq!(d["mode"], "fix16.8");
    assert_eq!(d["kernel"], "seqKernel");
    assert_eq!(d["dynamics"], "integrate");
}

#[test]
fn nested_lowering_location_uses_the_linked_bytes() {
    use std::fs;
    use wrela_tune::oracle::{Operation, OracleClient};
    let tmp = TempDirGuard::new("lowering");
    let dir = tmp.0.canonicalize().unwrap();
    let root = dir.join("Nested.Wrela");
    let dependency = dir.join("Formula.Wrela");
    let out = dir.join("reserved");
    let src = include_bytes!("fixtures/lowering/Nested.Wrela");
    let module = include_str!("fixtures/lowering/Formula.Wrela");
    fs::write(&root, src).unwrap();
    // Integer division is supported now. Two ticks produce 35 * (1 + 2 * 4).
    fs::write(&dependency, module.replace("x + 2", "x / 2")).unwrap();
    let run = Command::new(env!("CARGO_BIN_EXE_wrela"))
        .arg("run")
        .arg(&root)
        .args(["--ticks", "2", "--verify", "wasm"])
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let result: serde_json::Value = serde_json::from_slice(&run.stdout).unwrap();
    assert_eq!(result["probes"]["total"], 315);

    let bad = module.replace("x + 2", "to_i32(to_fix16(x) / to_fix16(2))");
    fs::write(&dependency, &bad).unwrap();
    fs::write(&out, "untouched").unwrap();

    let check = |d: &serde_json::Value| {
        assert_eq!(d["sourceKind"], "original", "{d}");
        assert_eq!(d["sourcePath"], dependency.to_str().unwrap());
        assert_eq!(d["code"], "E9110");
        assert_eq!(d["target"], "shared");
        assert_eq!(d["node"], "binop");
        assert_eq!(d["operation"], "/");
        assert_eq!(d["kernel"], "seqKernel");
        assert_eq!(d["dynamics"], "twist");
        assert_eq!(d["type"], "fix16");
        assert_eq!(d["mode"], "fix16.8");
        let lo = d["byteStart"].as_u64().unwrap() as usize;
        let hi = d["byteEnd"].as_u64().unwrap() as usize;
        assert_eq!(&bad[lo..hi], "to_fix16(x) / to_fix16(2)");
    };
    for stage in ["wasm", "wasm-scalar", "wgsl", "sram", "par"] {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_wrela"));
        cmd.arg("inspect").arg(&root).args(["--stage", stage]);
        if stage != "par" {
            cmd.arg("--out").arg(&out);
        }
        let run = cmd.output().unwrap();
        let err = String::from_utf8_lossy(&run.stderr);
        assert_eq!(
            run.status.code(),
            Some(if stage == "par" { 0 } else { 1 }),
            "{err}"
        );
        let r: serde_json::Value = serde_json::from_slice(&run.stdout).unwrap();
        assert_eq!(r["ok"], stage == "par");
        assert_eq!(r["checked"], true);
        for field in [
            "exactLowering",
            "hardwareExecuted",
            "wasmEligible",
            "wgslEligible",
            "wasmModelProof",
            "wgslExecutionProof",
        ] {
            assert_eq!(r[field], false, "{field} {r}");
        }
        check(&r["blocked"]);
        if stage != "par" {
            assert_eq!(r["artifact"], false);
            assert!(
                err.contains("Formula.Wrela:3:39") && err.contains("to_fix16(x) / to_fix16(2)"),
                "{err}"
            );
            assert!(!err.contains("<generated>"), "{err}");
        }
        assert_eq!(fs::read(&out).unwrap(), b"untouched");
    }

    let mut worker = OracleClient::discover(Some(&oracle_bin()))
        .unwrap()
        .spawn_worker()
        .unwrap();
    let (linked, snapshot) = worker.link_snapshot(&root, src, |_, _| {}).unwrap();
    assert!(linked.accepted);
    fs::write(&dependency, module).unwrap();
    let rejected = worker
        .request(Operation::Inspect, &linked.artifact, "wgsl")
        .unwrap();
    assert!(rejected.accepted && rejected.artifact.is_empty());
    let mut d = rejected.metadata["blocked"].clone();
    snapshot.locate(&mut worker, &mut d).unwrap();
    check(&d);
    d["operation"] = "+".into();
    snapshot.locate(&mut worker, &mut d).unwrap();
    assert!(d["sourcePath"].is_null());
    assert_eq!(d["sourceKind"], "generated");

    let restored = worker.link_file(&root, src).unwrap();
    assert!(restored.accepted);
    assert_ne!(restored.artifact, linked.artifact);
    for stage in ["wasm", "wasm-scalar", "wgsl", "sram"] {
        let fresh = worker
            .request(Operation::Inspect, &restored.artifact, stage)
            .unwrap();
        assert!(
            fresh.accepted && !fresh.artifact.is_empty(),
            "{}",
            fresh.metadata
        );
        assert!(fresh.metadata["blocked"].is_null());
        assert_eq!(fresh.metadata["ok"], true);
        assert_eq!(fresh.metadata["artifact"], true);
    }
}
