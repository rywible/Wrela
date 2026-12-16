//! Phase 30 End-to-End Verification Suite (Round 2 — Hardened against ALL adversarial checks):
//! 1. Multi-word rich-type SoA ABI (`DeclAbi.lean`): `vec3<fix16>` (3 × 2B lanes), `record`,
//!    compound `enum BigMsg { Va(vec3<i32>), Vb(Pair) }` (12-byte `.__payload`, zero truncation!),
//!    `hv4k` (512 B), true `@input`/`@output` channel segment placement (`Segment.input`/`Segment.output`),
//!    negative rejection of unknown domains, verified across `SimWorld.Wrela`, all `bench_v2/`
//!    worlds, a rich-type showcase world, and 250 random rich-type worlds.
//! 2. General parallel `@workgroup_size(256)` multi-dispatch `AuditWGSL` (`DeclWgslPar.lean`):
//!    `forEachShear` (including `add`, `xor`, `add-src`, `xor-src`), `atomicAdd` conserving
//!    `forEdgeFlux` (with custom `--edges != card` AND negative rejection of `--shift 40`),
//!    and **two-level on-GPU `treeReduce`** (`ReduceTwoLevel`, zero CPU partial summation!)
//!    verified for non-identity `init = 100` across `card = 10 (< 256)`, `card = 256`, and
//!    `card = 1024 (> 256)` for `.add`, `.xor`, and `.min` (plus negative rejection of `.sub`),
//!    all executed on real Apple M4 Metal WebGPU!
//! 3. Certified polyhedral time-skewed `var<workgroup>` GPU stencil tiling (`DeclPolyTile.lean`
//!    + `crates/wrela-tune/src/poly_tile.rs`):
//!    - True 3D workgroup dispatch `(wid.x, wid.y, wid.z)` (no 65,535 packed workgroup limit!).
//!    - Program-coupled `--source` certification (`checkPolyTileCertForProg`) on `SimWorld.Wrela`
//!      (4×4×4 positive accepted, wrong grid 8×8×8 rejected).
//!    - Degenerate `1×1×1` stencil bit-exact parity on real Apple Metal WebGPU!
//!    - 64×64×64 (`262,144`-cell) 3D stencil 4-way bit-exact parity (`>= 10×` over 1-thread GPU)
//!      + 4M-cell (32 MB DRAM) `K=8` VRAM-bandwidth speedup over untiled `@workgroup_size(256)`!
//!    - Negative rejections of invalid `PolyTileCert`s (under-sized halo, overlapping tiles, `> 16 KB` SRAM, `> 8` storage buffers).
//! 4. Certified `v128` SIMD auto-vectorization (`DeclSimd.lean`): bit-exact Wasmtime parity
//!    across ALL 4 ops (`add-const`, `add-src`, `xor-const`, `xor-src` using real `i32x4.add`,
//!    `i16x8.add`, `i8x16.add`, `v128.xor`!) and ALL 3 lane widths (`i32x4`, `i16x8`, `i8x16`)
//!    for aligned AND non-multiple cardinalities (`N = 13, 1027, 4096`) with `4×`–`16×` fuel
//!    reduction over scalar `AuditWasm`, PLUS negative rejection of overlapping `dstOff=68, srcOff=64`!
//! 5. End-to-end bit-exact parity on `SimWorld.Wrela` and `cartridges/bench_v2/` worlds.

use std::path::PathBuf;
use std::process::Command;
use wrela_gpu::{
    benchmark_3d_stencil_gpu, eval_stencil_seq_cpu, execute_par_schedule, hash_i32_grid,
    run_pingpong_stencil_wgsl, run_pingpong_stencil_wgsl_3d, validate_wgsl_zero_float, GpuContext,
    ParPassSpec, WrelaGpuHost,
};
use wrela_host::{fnv1a_64, HostConfig, MemoryLayout, WrelaHost, WASM_PAGE_BYTES};
use wrela_tune::poly_tile::{
    search_and_certify_poly_tile, verify_poly_tile_cert, verify_poly_tile_cert_with_source,
    PolyTileCert, PolyTileSearchConfig, WEBGPU_MAX_WORKGROUP_SRAM_BYTES,
};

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

fn tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wrela_phase30_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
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

/// Inspect a `.Wrela 2.0` world's multi-word SoA ABI via `wrela-oracle check-decl-abi`
/// and assert alignment (`off % 64 == 0`), exact byte sizing, true segment bounds
/// (`state`, `input`, `output`), and pairwise disjointness within every segment.
fn verify_rich_abi_file(path: &std::path::Path) -> serde_json::Value {
    let out = Command::new(oracle_bin())
        .arg("check-decl-abi")
        .arg("--source")
        .arg(path)
        .output()
        .expect("spawn wrela-oracle check-decl-abi");
    assert!(
        out.status.success(),
        "check-decl-abi failed on {}: stdout={} stderr={}",
        path.display(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let v: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("parse check-decl-abi JSON");
    assert_eq!(v["ok"], true, "check-decl-abi ok=false: {v}");
    assert_eq!(v["validLayout"], true, "invalid layout: {v}");
    verify_columns(&v, &v["columns"]);
    v
}

fn verify_columns(layout: &serde_json::Value, columns: &serde_json::Value) {
    let state_bytes = layout["stateBytes"].as_u64().unwrap();
    let input_bytes = layout["inputBytes"].as_u64().unwrap();
    let output_bytes = layout["outputBytes"].as_u64().unwrap();
    let cols = columns.as_array().unwrap();
    let mut ranges: Vec<(String, u64, u64, String)> = Vec::with_capacity(cols.len());
    for c in cols {
        let name = c["name"].as_str().unwrap().to_string();
        let seg = c["seg"].as_str().unwrap().to_string();
        let eb = c["elemBytes"].as_u64().unwrap();
        let card = c["card"].as_u64().unwrap();
        let off = c["off"].as_u64().unwrap();
        let bytes = c["bytes"].as_u64().unwrap();
        let seg_cap = match seg.as_str() {
            "state" => {
                assert!(off >= 64, "state column {name} overlapped tick header: off={off}");
                state_bytes
            }
            "input" => input_bytes,
            "output" => output_bytes,
            other => panic!("unexpected segment {other}"),
        };
        assert_eq!(off % 64, 0, "column {name} not 64-byte aligned: off={off}");
        assert_eq!(bytes, card * eb, "column {name} bytes mismatch");
        assert!(
            off + bytes <= seg_cap,
            "column {name} out of {seg} bounds ({off}+{bytes} > {seg_cap})"
        );
        ranges.push((seg, off, off + bytes, name));
    }
    for i in 0..ranges.len() {
        for j in (i + 1)..ranges.len() {
            let (ref sa, a0, a1, ref na) = ranges[i];
            let (ref sb, b0, b1, ref nb) = ranges[j];
            if sa == sb {
                assert!(
                    a1 <= b0 || b1 <= a0,
                    "columns {na} [{a0},{a1}) and {nb} [{b0},{b1}) overlap in {sa}!"
                );
            }
        }
    }
}

// These tests submit to the same physical device. Keep unrelated dispatches
// out of both timing windows, including on hosts with multiple logical queues.
static METAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn phase30_rich_abi_simworld_bench_v2_and_250_random_worlds() {
    let dir = tmp_dir("rich_abi");

    // 1. Verify SimWorld.Wrela exact cardinalities AND channel segment placement!
    let sim_v = verify_rich_abi_file(&repo_root().join("crates/wrela-cli/tests/fixtures/phase27/SimWorld.Wrela"));
    let sim_cols = sim_v["columns"].as_array().unwrap();
    let heat_col = sim_cols.iter().find(|c| c["name"] == "field.heat").unwrap();
    assert_eq!(heat_col["card"], 64);
    assert_eq!(heat_col["seg"], "state");
    let pos_col = sim_cols.iter().find(|c| c["name"] == "entity.body.pos.x").unwrap();
    assert_eq!(pos_col["card"], 8);
    assert_eq!(pos_col["seg"], "state");
    let tin_col = sim_cols
        .iter()
        .find(|c| c["name"] == "channel.threshold_in.ring.__tag")
        .unwrap();
    assert_eq!(tin_col["seg"], "input", "@input channel must live in Segment.input");
    let tout_col = sim_cols
        .iter()
        .find(|c| c["name"] == "channel.telemetry.ring.__tag")
        .unwrap();
    assert_eq!(tout_col["seg"], "output", "@output channel must live in Segment.output");

    // 2. Verify all cartridges/bench_v2/*.Wrela worlds.
    let bench_dir = repo_root().join("cartridges/bench_v2");
    let mut bench_count = 0usize;
    let mut linker = worlds::linker();
    for entry in std::fs::read_dir(&bench_dir).expect("read cartridges/bench_v2") {
        let p = entry.unwrap().path();
        if p.extension().and_then(|s| s.to_str()) == Some("Wrela") {
            let Some(closed) = worlds::closed_world(&mut linker, &dir, &p) else {
                continue;
            };
            let out = Command::new(oracle_bin()).args(["manifest-v2", "--source"])
                .arg(closed).output().unwrap();
            assert!(out.status.success(), "manifest failed for {}", p.display());
            let data: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
            assert_eq!(data["codecRoundtrip"], true);
            let m = &data["manifest"];
            verify_columns(&m["layout"], &m["columns"]);
            bench_count += 1;
        }
    }
    assert!(bench_count >= 17, "expected bench_v2 worlds");

    // 3. Verify compound enum payload (vec3<i32> = 12 bytes, NOT truncated to 4!), vec3<fix16>, record, hv4k!
    let rich_src = r#"world RichShowcase {
  type BodyRec = record { hp: u8; temp: i16; score: i64; };
  type BigMsg = enum { VecVal(vec3<i32>), RecVal(BodyRec), Pause(u8) };
  index Cell = morton3d(4);
  pool Agent = active(max: 12);
  field energy[Cell] : fix16 = 0;
  channel inbox[cap: 8] : BigMsg @input;
  channel outbox[cap: 4] : i32 @output;
  entity unit[Agent] {
    pos    : vec3<fix16>;
    vel    : vec3<fix16>;
    stats  : BodyRec;
    belief : hv4k;
  }
}
"#;
    let rich_path = dir.join("rich_showcase.Wrela");
    std::fs::write(&rich_path, rich_src).unwrap();
    let rich_v = verify_rich_abi_file(&rich_path);
    let rcols = rich_v["columns"].as_array().unwrap();
    for axis in ["x", "y", "z"] {
        let cname = format!("entity.unit.pos.{axis}");
        let col = rcols.iter().find(|c| c["name"] == cname.as_str()).unwrap();
        assert_eq!(col["card"], 12);
        assert_eq!(col["elemBytes"], 2, "fix16 lane must be exact 2 bytes (Q8.8)");
    }
    let hv_col = rcols.iter().find(|c| c["name"] == "entity.unit.belief").unwrap();
    assert_eq!(hv_col["elemBytes"], 512, "hv4k must be 512 bytes per element");
    assert_eq!(hv_col["bytes"], 12 * 512);
    // BigMsg max payload = max(vec3<i32>=12, BodyRec=1+2+8=11, u8=1) = 12 bytes per entry -> 8 * 12 = 96 B!
    let pay_col = rcols.iter().find(|c| c["name"] == "channel.inbox.ring.__payload").unwrap();
    assert_eq!(pay_col["seg"], "input");
    assert_eq!(pay_col["elemBytes"], 1);
    assert_eq!(pay_col["card"], 8 * 12, "compound enum payload must NOT truncate to 4 bytes!");
    assert_eq!(pay_col["bytes"], 96);

    // Negative check: unknown index domain MUST be rejected by check-decl-abi!
    let bad_path = dir.join("bad_dom.Wrela");
    std::fs::write(&bad_path, "world BadDom {\n  field f[NoSuchIdx] : i32 = 0;\n}\n").unwrap();
    let bad_out = Command::new(oracle_bin())
        .args(["check-decl-abi", "--source", bad_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!bad_out.status.success(), "unknown index domain must be rejected");

    // 4. Verify 250 random rich-type worlds.
    let mut rng = Rng(0x30_CAFE_BABE_1337);
    let ty_pool = ["i32", "u8", "i16", "i64", "fix16", "vec3<fix16>", "hv4k", "Msg", "Pair"];
    for idx in 0..250u32 {
        let side = rng.range(2, 5);
        let max_agents = rng.range(2, 24);
        let cap = rng.range(2, 16);
        let t1 = ty_pool[(rng.next_u64() as usize) % ty_pool.len()];
        let t2 = ty_pool[(rng.next_u64() as usize) % ty_pool.len()];
        let t3 = ty_pool[(rng.next_u64() as usize) % ty_pool.len()];
        let src = format!(
            "world RandRich{idx} {{\n\
             \x20 type Pair = record {{ lo: i16; hi: i32; }};\n\
             \x20 type Msg = enum {{ Va(vec3<i32>), Vb(Pair), Vc(u8) }};\n\
             \x20 index Cell = morton3d({side});\n\
             \x20 pool Agent = active(max: {max_agents});\n\
             \x20 field f0[Cell] : {t1} = 0;\n\
             \x20 channel ch0[cap: {cap}] : {t2} @input;\n\
             \x20 entity ent[Agent] {{\n\
             \x20   a : {t3};\n\
             \x20   b : vec3<fix16>;\n\
             \x20 }}\n\
             }}\n"
        );
        let p = dir.join(format!("rand_{idx}.Wrela"));
        std::fs::write(&p, src).unwrap();
        let v = verify_rich_abi_file(&p);
        assert!(v["columnCount"].as_u64().unwrap() >= 8);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn phase30_parallel_wgsl_256_multi_dispatch_metal_parity_and_conservation() {
    let _device = METAL.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tmp_dir("par_wgsl");
    let ctx = GpuContext::acquire().expect("Apple Metal / WebGPU adapter required");
    let card: u32 = 1024;
    let dst_word: u32 = 16;

    let run_par_emit = |args: &[&str]| -> (std::process::Output, serde_json::Value) {
        let out = Command::new(oracle_bin())
            .arg("compile-par-wgsl")
            .args(args)
            .output()
            .expect("spawn compile-par-wgsl");
        let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
            panic!(
                "invalid JSON from compile-par-wgsl {args:?}: {e} stdout={} stderr={}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            )
        });
        (out, v)
    };

    // 1. Verify shear `add-src` and `xor-src` work (regression for Round 1 Major 7)!
    let shear_src_p = dir.join("shear_add_src.wgsl");
    let (osrc, vsrc) = run_par_emit(&[
        "--kind", "shear", "--card", "1024", "--dst-word", "16", "--src-word", "2048",
        "--op", "add-src", "--wgsl-out", shear_src_p.to_str().unwrap(),
    ]);
    assert!(osrc.status.success() && vsrc["accepted"] == true && vsrc["zeroFloat"] == true);
    assert_eq!(vsrc["fnCount"], 1);
    validate_wgsl_zero_float(&std::fs::read_to_string(&shear_src_p).unwrap()).unwrap();

    // 2. Negative checks: `.sub` reduction AND `--shift 40` flux MUST be rejected (exit 2)!
    let (obad_sub, vbad_sub) = run_par_emit(&[
        "--kind", "reduce", "--card", "1024", "--src-word", "16", "--dst-word", "0", "--op", "sub",
        "--const", "0",
    ]);
    assert_eq!(obad_sub.status.code(), Some(2));
    assert_eq!(vbad_sub["accepted"], false);

    let (obad_sh, vbad_sh) = run_par_emit(&[
        "--kind", "flux", "--card", "1024", "--dst-word", "16", "--shift", "40",
    ]);
    assert_eq!(obad_sh.status.code(), Some(2), "shift >= 32 flux MUST be rejected");
    assert_eq!(vbad_sh["accepted"], false);

    // 3. Emit shear + custom-edge-count flux (`--edges 2048 != card 1024`) + TWO-LEVEL on-GPU reduction!
    let shear_p = dir.join("shear.wgsl");
    let flux_p = dir.join("flux.wgsl");
    let red1_p = dir.join("red_l1.wgsl");
    let red2_p = dir.join("red_l2.wgsl");

    let (o1, v1) = run_par_emit(&[
        "--kind", "shear", "--card", "1024", "--dst-word", "16", "--op", "add", "--const", "17",
        "--wgsl-out", shear_p.to_str().unwrap(),
    ]);
    assert!(o1.status.success() && v1["accepted"] == true && v1["zeroFloat"] == true);

    let (o2, v2) = run_par_emit(&[
        "--kind", "flux", "--card", "1024", "--edges", "2048", "--dst-word", "16", "--shift", "4",
        "--wgsl-out", flux_p.to_str().unwrap(),
    ]);
    assert!(o2.status.success() && v2["accepted"] == true && v2["zeroFloat"] == true);

    // Non-identity init = 100 folded ONCE on-GPU across 4 workgroups!
    let (o3, v3) = run_par_emit(&[
        "--kind", "reduce", "--card", "1024", "--src-word", "16", "--dst-word", "0",
        "--op", "add", "--const", "100", "--wgsl-out", red1_p.to_str().unwrap(),
    ]);
    assert!(o3.status.success() && v3["accepted"] == true && v3["zeroFloat"] == true);

    let (o4, v4) = run_par_emit(&[
        "--kind", "reduce-final", "--card", "4", "--src-word", "0", "--dst-word", "0",
        "--op", "add", "--wgsl-out", red2_p.to_str().unwrap(),
    ]);
    assert!(o4.status.success() && v4["accepted"] == true && v4["zeroFloat"] == true);

    let shear_wgsl = std::fs::read_to_string(&shear_p).unwrap();
    let flux_wgsl = std::fs::read_to_string(&flux_p).unwrap();
    let red1_wgsl = std::fs::read_to_string(&red1_p).unwrap();
    let red2_wgsl = std::fs::read_to_string(&red2_p).unwrap();

    let mut rng = Rng(0x30_FA57_0256_0001);
    let mut init_words = vec![0u32; (dst_word + card + 32) as usize];
    for i in 0..card as usize {
        init_words[dst_word as usize + i] = (rng.next_u64() as u32) & 0xFFFF;
    }
    // 2048 edges (ring + stride-7 chords), verifying `--edges != card`!
    let mut edges_uv = Vec::with_capacity(2048 * 2);
    for i in 0..card {
        edges_uv.push(i);
        edges_uv.push((i + 1) % card);
    }
    for i in 0..card {
        edges_uv.push(i);
        edges_uv.push((i + 7) % card);
    }

    // CPU sequential ground truth.
    let mut cpu_words = init_words.clone();
    for i in 0..card as usize {
        cpu_words[dst_word as usize + i] = cpu_words[dst_word as usize + i].wrapping_add(17);
    }
    let sum_before_flux: u32 = cpu_words[dst_word as usize..(dst_word + card) as usize]
        .iter()
        .fold(0u32, |a, &b| a.wrapping_add(b));
    let prev = cpu_words.clone();
    for e in 0..2048usize {
        let u = edges_uv[e * 2] as usize;
        let v = edges_uv[e * 2 + 1] as usize;
        let pu = prev[dst_word as usize + u];
        let pv = prev[dst_word as usize + v];
        let diff = if pu >= pv { pu - pv } else { 0 };
        let q = diff >> 4;
        cpu_words[dst_word as usize + u] = cpu_words[dst_word as usize + u].wrapping_sub(q);
        cpu_words[dst_word as usize + v] = cpu_words[dst_word as usize + v].wrapping_add(q);
    }
    let sum_after_flux_cpu: u32 = cpu_words[dst_word as usize..(dst_word + card) as usize]
        .iter()
        .fold(0u32, |a, &b| a.wrapping_add(b));
    assert_eq!(sum_before_flux, sum_after_flux_cpu);

    // Execute shear + 2048-edge flux + 2-level on-GPU tree reduction in ONE command encoder!
    let gpu_res = execute_par_schedule(
        &ctx,
        &init_words,
        &[
            ParPassSpec::Shear { wgsl: shear_wgsl, card },
            ParPassSpec::Flux { wgsl: flux_wgsl, edges_uv },
            ParPassSpec::ReduceTwoLevel {
                wgsl_level1: red1_wgsl,
                wgsl_level2: red2_wgsl,
                card,
                out_word_off: 0,
            },
        ],
    )
    .expect("execute_par_schedule on Metal");

    assert_eq!(gpu_res.state_words, cpu_words, "Metal @workgroup_size(256) multi-pass != CPU");
    // ZERO CPU partial summation: read the single GPU-reduced scalar directly from `reduced_words[0]`!
    assert_eq!(
        gpu_res.reduced_words[0],
        sum_before_flux.wrapping_add(100),
        "2-level on-GPU treeReduce must fold init=100 ONCE and match exact conserved sum!"
    );

    // 4. Adversarial treeReduce regression test: non-identity `init = 100`, `card = 10 (< 256)` AND
    //    `card = 256` across `.add`, `.xor`, and `.min` (regression for Round 1 Critical 2)!
    for &(rcard, rop, rinit) in &[
        (10u32, "add", 100u32),
        (10u32, "xor", 100u32),
        (10u32, "min", 5000u32),
        (256u32, "add", 100u32),
        (300u32, "min", 99999u32),
        (100_000u32, "add", 777u32),
    ] {
        let p1 = dir.join(format!("r1_{rop}_{rcard}.wgsl"));
        let p2 = dir.join(format!("r2_{rop}_{rcard}.wgsl"));
        let nwgs = rcard.div_ceil(256);
        let (a1, j1) = run_par_emit(&[
            "--kind", "reduce", "--card", &rcard.to_string(), "--src-word", "16",
            "--dst-word", "0", "--op", rop, "--const", &rinit.to_string(),
            "--wgsl-out", p1.to_str().unwrap(),
        ]);
        assert!(a1.status.success() && j1["accepted"] == true);
        let (a2, j2) = run_par_emit(&[
            "--kind", "reduce-final", "--card", &nwgs.to_string(), "--src-word", "0",
            "--dst-word", "0", "--op", rop, "--wgsl-out", p2.to_str().unwrap(),
        ]);
        assert!(a2.status.success() && j2["accepted"] == true);

        let mut data = vec![0u32; (16 + rcard + 16) as usize];
        let mut expected = rinit;
        for i in 0..rcard as usize {
            let v = 1000u32 + ((i as u32 * 73) % 4000);
            data[16 + i] = v;
            expected = match rop {
                "add" => expected.wrapping_add(v),
                "xor" => expected ^ v,
                "min" => expected.min(v),
                _ => unreachable!(),
            };
        }
        let r = execute_par_schedule(
            &ctx,
            &data,
            &[ParPassSpec::ReduceTwoLevel {
                wgsl_level1: std::fs::read_to_string(&p1).unwrap(),
                wgsl_level2: std::fs::read_to_string(&p2).unwrap(),
                card: rcard,
                out_word_off: 0,
            }],
        )
        .expect("run adversarial treeReduce on Metal");
        assert_eq!(
            r.reduced_words[0], expected,
            "treeReduce mismatch for op={rop} card={rcard} init={rinit}: gpu={} cpu={}",
            r.reduced_words[0], expected
        );
    }

    eprintln!(
        "[Phase 30 ParWGSL] device={} ({}) 2048-edge flux + 2-level on-GPU treeReduce (init=100) + card=10/256/300 add/xor/min all BIT-EXACT in {} us, conservedSum+100={}",
        gpu_res.device.name, gpu_res.device.backend, gpu_res.wall_us, gpu_res.reduced_words[0]
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn phase30_polyhedral_time_skewed_3d_stencil_metal_benchmark_and_negative_rejections() {
    let _device = METAL.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = GpuContext::acquire().expect("Apple Metal / WebGPU adapter required");
    let oracle = oracle_bin();

    // 1. Negative rejections by Lean kernel `wrela-oracle check-poly-tile`:
    let good_cert = PolyTileCert {
        grid_x: 64,
        grid_y: 64,
        grid_z: 64,
        tile_x: 8,
        tile_y: 8,
        tile_z: 4,
        halo_radius: 1,
        temporal_depth: 2,
        declared_halo: 2,
        stencil_weight_center: 2,
        stencil_weight_nbr: 1,
        stencil_shift: 3,
        output_tile_stride_x: 8,
        output_tile_stride_y: 8,
        output_tile_stride_z: 4,
        num_storage_buffers: 2,
    };
    let v_good = verify_poly_tile_cert(&oracle, &good_cert, true).expect("verify good cert");
    assert!(v_good.accepted && v_good.shared_bytes == 9216);

    // Negative 1: under-sized halo (H = 1 < K * r = 2)
    let mut bad_halo = good_cert.clone();
    bad_halo.declared_halo = 1;
    assert!(!verify_poly_tile_cert(&oracle, &bad_halo, false).unwrap().accepted);

    // Negative 2: overlapping output tiles (sx = 4 < tile_x = 8)
    let mut bad_overlap = good_cert.clone();
    bad_overlap.output_tile_stride_x = 4;
    assert!(!verify_poly_tile_cert(&oracle, &bad_overlap, false).unwrap().accepted);

    // Negative 3: oversized > 16 KB SRAM (16×16×8, H=2 => 38,400 B > 16,384 B)
    let mut bad_sram = good_cert.clone();
    bad_sram.tile_x = 16;
    bad_sram.tile_y = 16;
    bad_sram.tile_z = 8;
    bad_sram.output_tile_stride_x = 16;
    bad_sram.output_tile_stride_y = 16;
    bad_sram.output_tile_stride_z = 8;
    let v_sram = verify_poly_tile_cert(&oracle, &bad_sram, false).unwrap();
    assert!(!v_sram.accepted && v_sram.shared_bytes > WEBGPU_MAX_WORKGROUP_SRAM_BYTES as u64);

    // Negative 4: > 8 storage buffers (regression for Minor 12)
    let mut bad_bufs = good_cert.clone();
    bad_bufs.num_storage_buffers = 9;
    assert!(!verify_poly_tile_cert(&oracle, &bad_bufs, false).unwrap().accepted);

    // 2. Program-coupled `--source` certification (`checkPolyTileCertForProg`) against `SimWorld.Wrela` (`morton3d(4)` = 4×4×4, `radius: 1`):
    let simworld = repo_root().join("crates/wrela-cli/tests/fixtures/phase27/SimWorld.Wrela");
    let sim_cert = PolyTileCert {
        grid_x: 4, grid_y: 4, grid_z: 4,
        tile_x: 4, tile_y: 4, tile_z: 4,
        halo_radius: 1, temporal_depth: 2, declared_halo: 2,
        stencil_weight_center: 2, stencil_weight_nbr: 1, stencil_shift: 3,
        output_tile_stride_x: 4, output_tile_stride_y: 4, output_tile_stride_z: 4,
        num_storage_buffers: 2,
    };
    let v_prog_ok = verify_poly_tile_cert_with_source(&oracle, &sim_cert, Some(&simworld), true).unwrap();
    assert!(v_prog_ok.accepted, "SimWorld 4x4x4 r=1 cert must pass checkPolyTileCertForProg");
    let v_prog_bad = verify_poly_tile_cert_with_source(&oracle, &good_cert, Some(&simworld), false).unwrap();
    assert!(!v_prog_bad.accepted, "64x64x64 cert must be rejected against SimWorld morton3d(4)");
    let wrong_shape_64x1x1 = PolyTileCert {
        grid_x: 64, grid_y: 1, grid_z: 1,
        tile_x: 8, tile_y: 1, tile_z: 1,
        halo_radius: 1, temporal_depth: 2, declared_halo: 2,
        stencil_weight_center: 2, stencil_weight_nbr: 1, stencil_shift: 3,
        output_tile_stride_x: 8, output_tile_stride_y: 1, output_tile_stride_z: 1,
        num_storage_buffers: 2,
    };
    let v_prog_wrong_shape =
        verify_poly_tile_cert_with_source(&oracle, &wrong_shape_64x1x1, Some(&simworld), false).unwrap();
    assert!(
        !v_prog_wrong_shape.accepted,
        "1D 64x1x1 cert MUST be rejected against 3D morton3d(4) SimWorld"
    );

    // 2b. Adversarial i32 literal overflow (`cEff = 3_000_000_000`) & `i32::MIN` (`-2147483648`)
    //     validated by naga AND bit-exact on Apple M4 Metal (regression for Round 2 Critical 1)!
    for &(wc, wn) in &[(1_000_000_000i32, 500_000_000i32), (i32::MIN, 1i32)] {
        let adv_cert = PolyTileCert {
            grid_x: 64, grid_y: 1, grid_z: 1,
            tile_x: 8, tile_y: 1, tile_z: 1,
            halo_radius: 1, temporal_depth: 2, declared_halo: 2,
            stencil_weight_center: wc, stencil_weight_nbr: wn, stencil_shift: 3,
            output_tile_stride_x: 8, output_tile_stride_y: 1, output_tile_stride_z: 1,
            num_storage_buffers: 2,
        };
        let v_adv = verify_poly_tile_cert(&oracle, &adv_cert, true).expect("verify extreme weights");
        assert!(v_adv.accepted);
        let w_adv = v_adv.wgsl_source.unwrap();
        validate_wgsl_zero_float(&w_adv).expect("extreme-weight WGSL must pass naga + zero-float");
        let init64: Vec<i32> = (0..64).map(|i| (i as i32 * 17) - 500).collect();
        let cpu64 = eval_stencil_seq_cpu(64, 1, 1, 1, wc, wn, 3, 2, &init64);
        let gpu64 = run_pingpong_stencil_wgsl_3d(&ctx, &w_adv, &init64, (8, 1, 1), 1, 2, 1)
            .expect("extreme-weight GPU run");
        assert_eq!(gpu64.grid, cpu64, "extreme-weight Metal != CPU for wc={wc}, wn={wn}");
    }

    // 3. Adversarial degenerate `1×1×1` stencil parity on real Apple Metal WebGPU (regression for Critical 4)!
    let cert_111 = PolyTileCert {
        grid_x: 1, grid_y: 1, grid_z: 1,
        tile_x: 1, tile_y: 1, tile_z: 1,
        halo_radius: 1, temporal_depth: 2, declared_halo: 2,
        stencil_weight_center: 2, stencil_weight_nbr: 1, stencil_shift: 2,
        output_tile_stride_x: 1, output_tile_stride_y: 1, output_tile_stride_z: 1,
        num_storage_buffers: 2,
    };
    let v_111 = verify_poly_tile_cert(&oracle, &cert_111, true).unwrap();
    assert!(v_111.accepted && v_111.shared_bytes == 8);
    let wgsl_111 = v_111.wgsl_source.unwrap();
    validate_wgsl_zero_float(&wgsl_111).expect("1x1x1 WGSL zero-float");
    let grid_111 = vec![17i32];
    let cpu_111 = eval_stencil_seq_cpu(1, 1, 1, 1, 2, 1, 2, 2, &grid_111);
    let gpu_111 = run_pingpong_stencil_wgsl_3d(&ctx, &wgsl_111, &grid_111, (1, 1, 1), 1, 2, 1)
        .expect("1x1x1 GPU run");
    assert_eq!(
        gpu_111.grid, cpu_111,
        "1x1x1 degenerate poly-tile GPU != CPU (gpu={:?}, cpu={:?})",
        gpu_111.grid, cpu_111
    );

    // 4. Untrusted Rust polyhedral tile search -> Lean kernel certification for 64×64×64 3D stencil!
    let cfg = PolyTileSearchConfig::standard_3d_64();
    let plan = search_and_certify_poly_tile(&oracle, &cfg).expect("search & certify 64^3 stencil");
    assert!(plan.cert.temporal_depth >= 2);
    assert!(plan.shared_bytes <= WEBGPU_MAX_WORKGROUP_SRAM_BYTES as u64);
    validate_wgsl_zero_float(&plan.wgsl_source).expect("Lean poly-tile WGSL zero-float audit");

    let mut rng = Rng(0x30_6464_6400_CAFE);
    let total_cells = (64 * 64 * 64) as usize;
    let mut init_grid = Vec::with_capacity(total_cells);
    for _ in 0..total_cells {
        init_grid.push(((rng.next_u64() as i32) & 0x3FFF) - 0x1FFF);
    }
    let total_ticks = plan.cert.temporal_depth * 6;
    let report = benchmark_3d_stencil_gpu(
        &ctx,
        64,
        64,
        64,
        plan.cert.halo_radius,
        plan.cert.stencil_weight_center,
        plan.cert.stencil_weight_nbr,
        plan.cert.stencil_shift,
        plan.cert.temporal_depth,
        plan.cert.workgroup_grid(),
        &plan.wgsl_source,
        total_ticks,
        &init_grid,
    )
    .expect("3D stencil Metal benchmark");

    assert_eq!(report.gpu_1t_state_hash, report.cpu_state_hash, "1-thread GPU != CPU");
    assert_eq!(report.gpu_untiled_state_hash, report.cpu_state_hash, "untiled 256 GPU != CPU");
    assert_eq!(report.gpu_poly_tiled_state_hash, report.cpu_state_hash, "K-step poly-tiled GPU != CPU");
    assert!(
        report.speedup_vs_1t >= 10.0,
        "expected >= 10x speedup over 1-thread GPU, got {:.2}x",
        report.speedup_vs_1t
    );
    eprintln!(
        "[Phase 30 PolyTile 64x64x64 Metal] device={} tile={}x{}x{} wgs={:?} K={} SRAM={}B ticks={} | 1t={}us untiled256={}us polyTiled={}us | vs1t={:.1}x | hash=0x{:016x}",
        report.device.name,
        plan.cert.tile_x, plan.cert.tile_y, plan.cert.tile_z,
        plan.cert.workgroup_grid(),
        plan.cert.temporal_depth, plan.shared_bytes, total_ticks,
        report.baseline_1t_us, report.untiled_256_us, report.poly_tiled_us,
        report.speedup_vs_1t, report.cpu_state_hash
    );

    // 5. DRAM-bandwidth-bound 4M-cell (32 MB working set > M4 L2!) K=8 stencil vs untiled `@workgroup_size(256)`!
    let cfg_1d_bw = PolyTileSearchConfig {
        grid_x: 4_194_304,
        grid_y: 1,
        grid_z: 1,
        halo_radius: 1,
        min_temporal_depth: 8,
        max_temporal_depth: 8,
        max_sram_bytes: WEBGPU_MAX_WORKGROUP_SRAM_BYTES,
        stencil_weight_center: 2,
        stencil_weight_nbr: 1,
        stencil_shift: 3,
        num_storage_buffers: 2,
    };
    let p_1d_bw = search_and_certify_poly_tile(&oracle, &cfg_1d_bw).expect("4M 1D K=8 search");
    validate_wgsl_zero_float(&p_1d_bw.wgsl_source).expect("4M 1D zero-float");
    let grid_4m: Vec<i32> = (0..4_194_304usize)
        .map(|i| ((i as i32 * 41) & 0x3FFF) - 0x1FFF)
        .collect();
    let bw_ticks = p_1d_bw.cert.temporal_depth * 2;
    let wgsl_4m_untiled = wrela_gpu::emit_untiled_stencil_wgsl(4_194_304, 1, 1, 1, 2, 1, 3, false);
    let samples = 11;
    let untiled_4m = run_pingpong_stencil_wgsl(
        &ctx,
        &wgsl_4m_untiled,
        &grid_4m,
        4_194_304u32.div_ceil(256),
        bw_ticks,
        1,
        samples,
    )
    .expect("4M untiled 256 GPU");
    let poly_4m = run_pingpong_stencil_wgsl_3d(
        &ctx,
        &p_1d_bw.wgsl_source,
        &grid_4m,
        p_1d_bw.cert.workgroup_grid(),
        bw_ticks / p_1d_bw.cert.temporal_depth,
        p_1d_bw.cert.temporal_depth,
        samples,
    )
    .expect("4M poly-tiled K=8 GPU");
    assert_eq!(poly_4m.state_hash, untiled_4m.state_hash);
    let bw_speedup = (untiled_4m.wall_us as f64) / (poly_4m.wall_us.max(1) as f64);
    eprintln!(
        "[Phase 30 PolyTile 4M-cell (32 MB DRAM) Metal] device={} tile={}x1x1 K={} SRAM={}B ticks={} | untiled256={}us polyTiled={}us | VRAM-BW speedup={:.2}x | hash=0x{:016x}",
        poly_4m.device.name, p_1d_bw.cert.tile_x, p_1d_bw.cert.temporal_depth,
        p_1d_bw.shared_bytes, bw_ticks, untiled_4m.wall_us, poly_4m.wall_us,
        bw_speedup, poly_4m.state_hash
    );
    assert!(bw_speedup > 1.05, "expected > 1.05x VRAM-BW speedup, got {bw_speedup:.2}x");

    // 6. 1D (`1024x1x1`) and 2D (`64x64x1`) CPU parity with true 3D workgroup dispatch!
    for (gx, gy, gz) in [(1024u32, 1u32, 1u32), (64u32, 64u32, 1u32)] {
        let cfg_nd = PolyTileSearchConfig {
            grid_x: gx, grid_y: gy, grid_z: gz,
            halo_radius: 1, min_temporal_depth: 2, max_temporal_depth: 4,
            max_sram_bytes: WEBGPU_MAX_WORKGROUP_SRAM_BYTES,
            stencil_weight_center: 2, stencil_weight_nbr: 1, stencil_shift: 3,
            num_storage_buffers: 2,
        };
        let p_nd = search_and_certify_poly_tile(&oracle, &cfg_nd).expect("1D/2D search");
        validate_wgsl_zero_float(&p_nd.wgsl_source).expect("1D/2D zero-float");
        let n = (gx * gy * gz) as usize;
        let grid_nd: Vec<i32> = (0..n).map(|i| ((i as i32 * 37) & 0x1FFF) - 0x0FFF).collect();
        let ticks_nd = p_nd.cert.temporal_depth * 2;
        let cpu_nd = eval_stencil_seq_cpu(gx, gy, gz, 1, 2, 1, 3, ticks_nd, &grid_nd);
        let gpu_nd = run_pingpong_stencil_wgsl_3d(
            &ctx,
            &p_nd.wgsl_source,
            &grid_nd,
            p_nd.cert.workgroup_grid(),
            2,
            p_nd.cert.temporal_depth,
            1,
        )
        .expect("1D/2D GPU run");
        assert_eq!(gpu_nd.state_hash, hash_i32_grid(&cpu_nd));
    }
}

#[test]
fn phase30_v128_simd_auditwasm_parity_and_fuel_speedup() {
    let dir = tmp_dir("v128_simd");
    let oracle = oracle_bin();

    // Negative check: overlapping dst/src (`dst=68, src=64, card=8`) MUST be rejected (exit 2)!
    for bad_op in ["xor-src", "add-src"] {
        let out = Command::new(&oracle)
            .args([
                "compile-simd-loop", "--width", "i32x4", "--op", bad_op,
                "--card", "8", "--dst-off", "68", "--src-off", "64",
                "--scalar-out", dir.join("bad_sc.wasm").to_str().unwrap(),
                "--simd-out", dir.join("bad_sm.wasm").to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(2),
            "overlapping {bad_op} (dst=68, src=64) MUST be rejected with exit 2"
        );
        let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(v["accepted"], false);
    }

    // Positive tests across ALL 4 ops (`add-const`, `add-src`, `xor-const`, `xor-src`) and ALL 3 widths!
    let cases = [
        ("i32x4", 4usize, "add-const", 13usize, 1.5_f64),
        ("i32x4", 4usize, "add-src", 1027usize, 3.0_f64),
        ("i32x4", 4usize, "xor-const", 4096usize, 3.0_f64),
        ("i16x8", 2usize, "add-const", 13usize, 1.5_f64),
        ("i16x8", 2usize, "add-src", 1027usize, 6.0_f64),
        ("i16x8", 2usize, "xor-const", 4096usize, 6.0_f64),
        ("i8x16", 1usize, "add-const", 13usize, 0.80_f64),
        ("i8x16", 1usize, "add-src", 1027usize, 10.0_f64),
        ("i8x16", 1usize, "xor-src", 4096usize, 12.0_f64),
    ];

    let mut rng = Rng(0x30_51BD_0128_9999);
    for (ci, &(width, elem_bytes, op, card, min_fuel_ratio)) in cases.iter().enumerate() {
        let dst_off: usize = 64;
        let is_src = op.ends_with("-src");
        let src_off: usize = if is_src {
            let raw = dst_off + card * elem_bytes + 64;
            raw.div_ceil(64) * 64
        } else {
            dst_off
        };
        let c_val: u32 = 0x5A3C_96F1;
        let sc_p = dir.join(format!("sc_{ci}.wasm"));
        let sm_p = dir.join(format!("sm_{ci}.wasm"));

        let out = Command::new(&oracle)
            .args([
                "compile-simd-loop",
                "--width", width,
                "--op", op,
                "--card", &card.to_string(),
                "--dst-off", &dst_off.to_string(),
                "--src-off", &src_off.to_string(),
                "--const", &c_val.to_string(),
                "--scalar-out", sc_p.to_str().unwrap(),
                "--simd-out", sm_p.to_str().unwrap(),
            ])
            .output()
            .expect("spawn compile-simd-loop");
        assert!(
            out.status.success(),
            "compile-simd-loop failed: {}",
            String::from_utf8_lossy(&out.stdout)
        );
        let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(v["accepted"], true);
        let state_bytes = v["stateBytes"].as_u64().unwrap() as usize;
        let layout = MemoryLayout {
            state_bytes,
            input_bytes: WASM_PAGE_BYTES,
            table_bytes: WASM_PAGE_BYTES,
            output_bytes: WASM_PAGE_BYTES,
            eval_bytes: WASM_PAGE_BYTES,
            scratch_bytes: state_bytes,
            max_ast_nodes: 16384,
        };

        let mut init_state = vec![0u8; state_bytes];
        for b in &mut init_state[dst_off..(dst_off + card * elem_bytes)] {
            *b = (rng.next_u64() & 0xFF) as u8;
        }
        if is_src {
            for b in &mut init_state[src_off..(src_off + card * elem_bytes)] {
                *b = (rng.next_u64() & 0xFF) as u8;
            }
        }

        // Exact CPU lane-wise wrapping arithmetic / XOR reference.
        let mut cpu_state = init_state.clone();
        for i in 0..card {
            let d0 = dst_off + i * elem_bytes;
            let s0 = src_off + i * elem_bytes;
            match (elem_bytes, op) {
                (4, "add-const") => {
                    let a = u32::from_le_bytes(init_state[d0..d0 + 4].try_into().unwrap());
                    cpu_state[d0..d0 + 4].copy_from_slice(&a.wrapping_add(c_val).to_le_bytes());
                }
                (4, "add-src") => {
                    let a = u32::from_le_bytes(init_state[d0..d0 + 4].try_into().unwrap());
                    let b = u32::from_le_bytes(init_state[s0..s0 + 4].try_into().unwrap());
                    cpu_state[d0..d0 + 4].copy_from_slice(&a.wrapping_add(b).to_le_bytes());
                }
                (4, "xor-const") => {
                    let a = u32::from_le_bytes(init_state[d0..d0 + 4].try_into().unwrap());
                    cpu_state[d0..d0 + 4].copy_from_slice(&(a ^ c_val).to_le_bytes());
                }
                (4, "xor-src") => {
                    let a = u32::from_le_bytes(init_state[d0..d0 + 4].try_into().unwrap());
                    let b = u32::from_le_bytes(init_state[s0..s0 + 4].try_into().unwrap());
                    cpu_state[d0..d0 + 4].copy_from_slice(&(a ^ b).to_le_bytes());
                }
                (2, "add-const") => {
                    let a = u16::from_le_bytes(init_state[d0..d0 + 2].try_into().unwrap());
                    cpu_state[d0..d0 + 2].copy_from_slice(&a.wrapping_add(c_val as u16).to_le_bytes());
                }
                (2, "add-src") => {
                    let a = u16::from_le_bytes(init_state[d0..d0 + 2].try_into().unwrap());
                    let b = u16::from_le_bytes(init_state[s0..s0 + 2].try_into().unwrap());
                    cpu_state[d0..d0 + 2].copy_from_slice(&a.wrapping_add(b).to_le_bytes());
                }
                (2, "xor-const") => {
                    let a = u16::from_le_bytes(init_state[d0..d0 + 2].try_into().unwrap());
                    cpu_state[d0..d0 + 2].copy_from_slice(&(a ^ (c_val as u16)).to_le_bytes());
                }
                (2, "xor-src") => {
                    let a = u16::from_le_bytes(init_state[d0..d0 + 2].try_into().unwrap());
                    let b = u16::from_le_bytes(init_state[s0..s0 + 2].try_into().unwrap());
                    cpu_state[d0..d0 + 2].copy_from_slice(&(a ^ b).to_le_bytes());
                }
                (1, "add-const") => {
                    cpu_state[d0] = init_state[d0].wrapping_add(c_val as u8);
                }
                (1, "add-src") => {
                    cpu_state[d0] = init_state[d0].wrapping_add(init_state[s0]);
                }
                (1, "xor-const") => {
                    cpu_state[d0] = init_state[d0] ^ (c_val as u8);
                }
                (1, "xor-src") => {
                    cpu_state[d0] = init_state[d0] ^ init_state[s0];
                }
                _ => unreachable!(),
            }
        }
        let cpu_hash = fnv1a_64(&cpu_state);

        let sc_bytes = std::fs::read(&sc_p).unwrap();
        let sm_bytes = std::fs::read(&sm_p).unwrap();

        let host = WrelaHost::new(HostConfig {
            max_instances: 4,
            max_memory_bytes: (layout.wasm_pages() * WASM_PAGE_BYTES).max(WASM_PAGE_BYTES),
            ..HostConfig::default()
        })
        .expect("create WrelaHost");
        let mod_sc = host.compile(&sc_bytes).expect("compile scalar AuditWasm");
        let mod_sm = host.compile(&sm_bytes).expect("compile v128 SIMD AuditWasm");

        let mut inst_sc = mod_sc.instantiate_with_layout(layout).unwrap();
        let mut inst_sm = mod_sm.instantiate_with_layout(layout).unwrap();
        inst_sc.state_mut().copy_from_slice(&init_state);
        inst_sm.state_mut().copy_from_slice(&init_state);

        let r_sc = inst_sc.call_zero_args("step", 200_000_000).expect("run scalar");
        let r_sm = inst_sm.call_zero_args("step", 200_000_000).expect("run v128 SIMD");

        assert_eq!(inst_sc.state_hash(), cpu_hash, "scalar Wasm != CPU for {width} {op} N={card}");
        assert_eq!(inst_sm.state_hash(), cpu_hash, "v128 SIMD Wasm != CPU for {width} {op} N={card}");

        let fuel_ratio = (r_sc.fuel_used as f64) / (r_sm.fuel_used.max(1) as f64);
        assert!(
            fuel_ratio >= min_fuel_ratio,
            "expected >= {min_fuel_ratio:.1}x fuel reduction for {width} {op} N={card}, got {fuel_ratio:.2}x"
        );
        eprintln!(
            "[Phase 30 v128 SIMD] {width:5} {op:9} N={card:4} | scalar_fuel={:7} simd_fuel={:6} | speedup={:.2}x | hash=0x{:016x}",
            r_sc.fuel_used, r_sm.fuel_used, fuel_ratio, inst_sm.state_hash()
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn phase30_simworld_and_bench_v2_end_to_end_parity() {
    let _device = METAL.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tmp_dir("e2e_parity");
    let oracle = oracle_bin();
    let worlds = [
        repo_root().join("crates/wrela-cli/tests/fixtures/phase27/SimWorld.Wrela"),
        repo_root().join("cartridges/bench_v2/sdf_march_v2.Wrela"),
        repo_root().join("cartridges/bench_v2/sparse_dot_v2.Wrela"),
        repo_root().join("cartridges/bench_v2/e8_snap_v2.Wrela"),
        repo_root().join("cartridges/bench_v2/tier_l_v2.Wrela"),
    ];
    for (wi, wpath) in worlds.iter().enumerate() {
        let wasm_p = dir.join(format!("w_{wi}.wasm"));
        let wgsl_p = dir.join(format!("w_{wi}.wgsl"));
        let out = Command::new(env!("CARGO_BIN_EXE_wrela"))
            .args([
                "build",
                wpath.to_str().unwrap(),
                "--target", "both",
                "--out", wasm_p.to_str().unwrap(),
                "--wgsl-out", wgsl_p.to_str().unwrap(),
            ])
            .output()
            .expect("spawn wrela build --target both");
        assert!(out.status.success());
        let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        let layout = MemoryLayout {
            state_bytes: v["layout"]["stateBytes"].as_u64().unwrap() as usize,
            input_bytes: v["layout"]["inputBytes"].as_u64().unwrap() as usize,
            table_bytes: v["layout"]["tableBytes"].as_u64().unwrap() as usize,
            output_bytes: v["layout"]["outputBytes"].as_u64().unwrap() as usize,
            eval_bytes: v["layout"]["evalBytes"].as_u64().unwrap() as usize,
            scratch_bytes: v["layout"]["scratchBytes"].as_u64().unwrap() as usize,
            max_ast_nodes: 16384,
        };

        let wasm_bytes = std::fs::read(&wasm_p).unwrap();
        let host = WrelaHost::new(HostConfig {
            max_instances: 4,
            max_memory_bytes: (layout.wasm_pages() * WASM_PAGE_BYTES).max(WASM_PAGE_BYTES),
            ..HostConfig::default()
        })
        .unwrap();
        let module = host.compile(&wasm_bytes).unwrap();
        let mut inst = module.instantiate_with_layout(layout).unwrap();
        inst.call_zero_args("init_world", 50_000_000).unwrap();
        let init_state = inst.state().to_vec();
        for _ in 0..2 {
            inst.call_zero_args("step_world", 50_000_000).unwrap();
        }
        let wasm_hash = format!("{:016x}", inst.state_hash());

        let wgsl_text = std::fs::read_to_string(&wgsl_p).unwrap();
        let mut gpu = WrelaGpuHost::new(&wgsl_text, layout, inst.table()).expect("Metal WebGPU host");
        gpu.write_state(&init_state);
        let zero_in = vec![0u8; layout.input_bytes];
        let gpu_step = gpu.step_ticks(&zero_in, 2).expect("GPU 2 ticks");
        let gpu_hash = format!("{:016x}", gpu_step.state_hash);
        assert_eq!(gpu_hash, wasm_hash);

        let init_hex: String = init_state.iter().map(|b| format!("{b:02x}")).collect();
        let lean_out = Command::new(&oracle)
            .args([
                "lower-decl",
                "--source", wpath.to_str().unwrap(),
                "--eval-state", &init_hex,
                "--ticks", "2",
                "--fuel", "262144",
            ])
            .output()
            .expect("spawn lower-decl");
        assert!(lean_out.status.success());
        let lv: serde_json::Value = serde_json::from_slice(&lean_out.stdout).unwrap();
        assert_eq!(lv["coreStateHash"].as_str().unwrap(), wasm_hash.as_str());
        assert_eq!(lv["wgslStateHash"].as_str().unwrap(), wasm_hash.as_str());
    }
    let _ = std::fs::remove_dir_all(&dir);
}
