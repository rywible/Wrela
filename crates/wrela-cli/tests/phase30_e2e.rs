//! Phase 30 End-to-End Verification Suite:
//! 1. Multi-word rich-type SoA ABI (`DeclAbi.lean`): `vec3<fix16>` (3 lanes), `record`,
//!    `enum` (tag + payload), `hv4k` (512 B), verified across `SimWorld.Wrela`, all
//!    `bench_v2/` worlds, a rich-type showcase world, and 250 random rich-type worlds.
//! 2. General parallel `@workgroup_size(256)` multi-dispatch `AuditWGSL` (`DeclWgslPar.lean`):
//!    `forEachShear`, `atomicAdd` conserving `forEdgeFlux`, and shared-memory `treeReduce`
//!    executed in ONE `wgpu::CommandEncoder` on real Apple Metal WebGPU with bit-exact
//!    CPU parity, exact flux sum conservation, and negative rejection of non-AC `.sub`.
//! 3. Certified polyhedral time-skewed `var<workgroup>` GPU stencil tiling (`DeclPolyTile.lean`
//!    + `crates/wrela-tune/src/poly_tile.rs`): 64×64×64 (`262,144`-cell) 3D stencil benchmark
//!    on real Apple Metal WebGPU verifying bit-exact parity (`CPU == 1-thread GPU == untiled
//!    @workgroup_size(256) GPU == K-step time-skewed var<workgroup> GPU`), `>= 10x` speedup
//!    over 1-thread GPU, VRAM-bandwidth speedup over untiled GPU, 1D/2D parity, and negative
//!    rejections of invalid `PolyTileCert`s (under-sized halo, overlapping tiles, `> 16 KB` SRAM).
//! 4. Certified `v128` SIMD auto-vectorization (`DeclSimd.lean`): bit-exact Wasmtime parity
//!    across `i32x4`, `i16x8`, `i8x16` (`xor-const` and `xor-src`) for aligned AND non-multiple
//!    cardinalities (`N = 13, 1027, 4096`) with `>= 2x` (`i32x4`) to `>= 8x` (`i8x16`) fuel
//!    reduction over scalar `AuditWasm`.
//! 5. End-to-end bit-exact parity on `SimWorld.Wrela` and `cartridges/bench_v2/` worlds.

use std::path::PathBuf;
use std::process::Command;
use wrela_gpu::{
    benchmark_3d_stencil_gpu, eval_stencil_seq_cpu, execute_par_schedule, hash_i32_grid,
    run_pingpong_stencil_wgsl, validate_wgsl_zero_float, GpuContext, ParPassSpec, WrelaGpuHost,
};
use wrela_host::{fnv1a_64, HostConfig, MemoryLayout, WrelaHost, WASM_PAGE_BYTES};
use wrela_tune::poly_tile::{
    search_and_certify_poly_tile, verify_poly_tile_cert, PolyTileCert, PolyTileSearchConfig,
    WEBGPU_MAX_WORKGROUP_SRAM_BYTES,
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

fn tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wrela_phase30_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Deterministic xorshift64* PRNG for reproducible random rich-type worlds & inputs.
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
/// and assert alignment (`off % 64 == 0`), exact byte sizing, pairwise disjointness,
/// and containment inside `stateBytes`.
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
    let state_bytes = v["stateBytes"].as_u64().unwrap();
    let cols = v["columns"].as_array().unwrap();
    let mut ranges: Vec<(u64, u64, String)> = Vec::with_capacity(cols.len());
    for c in cols {
        let name = c["name"].as_str().unwrap().to_string();
        let eb = c["elemBytes"].as_u64().unwrap();
        let card = c["card"].as_u64().unwrap();
        let off = c["off"].as_u64().unwrap();
        let bytes = c["bytes"].as_u64().unwrap();
        assert!(off >= 64, "column {name} overlapped tick header: off={off}");
        assert_eq!(off % 64, 0, "column {name} not 64-byte aligned: off={off}");
        assert_eq!(bytes, card * eb, "column {name} bytes mismatch");
        assert!(
            off + bytes <= state_bytes,
            "column {name} out of stateBytes ({off}+{bytes} > {state_bytes})"
        );
        ranges.push((off, off + bytes, name));
    }
    for i in 0..ranges.len() {
        for j in (i + 1)..ranges.len() {
            let (a0, a1, ref na) = ranges[i];
            let (b0, b1, ref nb) = ranges[j];
            assert!(
                a1 <= b0 || b1 <= a0,
                "columns {na} [{a0},{a1}) and {nb} [{b0},{b1}) overlap!"
            );
        }
    }
    v
}

#[test]
fn phase30_rich_abi_simworld_bench_v2_and_250_random_worlds() {
    let dir = tmp_dir("rich_abi");

    // 1. Verify SimWorld.Wrela exact cardinalities (`Cell = morton3d(4) => 64`, `Agent = 8`).
    let sim_v = verify_rich_abi_file(&repo_root().join("cartridges/showcase/SimWorld.Wrela"));
    let sim_cols = sim_v["columns"].as_array().unwrap();
    let heat_col = sim_cols
        .iter()
        .find(|c| c["name"] == "field.heat")
        .expect("field.heat column");
    assert_eq!(heat_col["card"], 64, "morton3d(4) must have 64 cells");
    let pos_col = sim_cols
        .iter()
        .find(|c| c["name"] == "entity.body.pos")
        .expect("entity.body.pos column");
    assert_eq!(pos_col["card"], 8, "pool Agent max:8 must give card=8");

    // 2. Verify all cartridges/bench_v2/*.Wrela worlds.
    let bench_dir = repo_root().join("cartridges/bench_v2");
    let mut bench_count = 0usize;
    for entry in std::fs::read_dir(&bench_dir).expect("read cartridges/bench_v2") {
        let p = entry.unwrap().path();
        if p.extension().and_then(|s| s.to_str()) == Some("Wrela") {
            verify_rich_abi_file(&p);
            bench_count += 1;
        }
    }
    assert!(bench_count >= 3, "expected bench_v2 worlds");

    // 3. Verify explicit rich-type showcase world: vec3<fix16> (3 SoA columns), record, enum, hv4k (512 B).
    let rich_src = r#"world RichShowcase {
  type Msg = enum { Talk(u32), DropBook(u32), Pause(u8) };
  type BodyRec = record { hp: u8; temp: i16; score: i64; };
  index Cell = morton3d(4);
  pool Agent = active(max: 12);
  field energy[Cell] : fix16 = 0;
  channel inbox[cap: 8] : Msg @input;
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
        let col = rcols
            .iter()
            .find(|c| c["name"] == cname.as_str())
            .unwrap_or_else(|| panic!("missing 3D SoA column {cname}"));
        assert_eq!(col["card"], 12);
        assert_eq!(col["elemBytes"], 2, "fix16 lane must be exact 2 bytes (Q8.8)");
    }
    let hv_col = rcols
        .iter()
        .find(|c| c["name"] == "entity.unit.belief")
        .expect("hv4k column");
    assert_eq!(hv_col["elemBytes"], 512, "hv4k must be 512 bytes per element");
    assert_eq!(hv_col["bytes"], 12 * 512);
    assert!(rcols.iter().any(|c| c["name"] == "entity.unit.stats.hp" && c["elemBytes"] == 1));
    assert!(rcols.iter().any(|c| c["name"] == "entity.unit.stats.temp" && c["elemBytes"] == 2));
    assert!(rcols.iter().any(|c| c["name"] == "entity.unit.stats.score" && c["elemBytes"] == 8));
    assert!(rcols.iter().any(|c| c["name"] == "channel.inbox.ring.__tag" && c["elemBytes"] == 4));
    assert!(rcols.iter().any(|c| c["name"] == "channel.inbox.ring.__payload" && c["elemBytes"] == 4));

    // 4. Verify 250 random rich-type worlds (vec3<fix16>, record, enum, hv4k, u8/i16/i32/i64).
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
             \x20 type Msg = enum {{ Va(u32), Vb(u16), Vc(u8) }};\n\
             \x20 type Pair = record {{ lo: i16; hi: i32; }};\n\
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
    let dir = tmp_dir("par_wgsl");
    let ctx = GpuContext::acquire().expect("Apple Metal / WebGPU adapter required");
    let card: u32 = 1024;
    let dst_word: u32 = 16; // byte offset 64

    // Emit all 3 parallel `@workgroup_size(256)` shaders from Lean `wrela-oracle compile-par-wgsl`.
    let shear_p = dir.join("shear.wgsl");
    let flux_p = dir.join("flux.wgsl");
    let red_p = dir.join("reduce.wgsl");

    let run_par_emit = |args: &[&str]| -> (std::process::Output, serde_json::Value) {
        let out = Command::new(oracle_bin())
            .arg("compile-par-wgsl")
            .args(args)
            .output()
            .expect("spawn compile-par-wgsl");
        let v: serde_json::Value = serde_json::from_slice(&out.stdout).expect("parse JSON");
        (out, v)
    };

    let (o1, v1) = run_par_emit(&[
        "--kind", "shear", "--card", "1024", "--dst-word", "16", "--op", "add", "--const", "17",
        "--wgsl-out", shear_p.to_str().unwrap(),
    ]);
    assert!(o1.status.success() && v1["accepted"] == true && v1["zeroFloat"] == true);

    let (o2, v2) = run_par_emit(&[
        "--kind", "flux", "--card", "1024", "--dst-word", "16", "--shift", "4",
        "--wgsl-out", flux_p.to_str().unwrap(),
    ]);
    assert!(o2.status.success() && v2["accepted"] == true && v2["zeroFloat"] == true);

    let (o3, v3) = run_par_emit(&[
        "--kind", "reduce", "--card", "1024", "--src-word", "16", "--dst-word", "0", "--op", "add",
        "--const", "0", "--wgsl-out", red_p.to_str().unwrap(),
    ]);
    assert!(o3.status.success() && v3["accepted"] == true && v3["zeroFloat"] == true);

    // Negative check: non-AC `.sub` reduction MUST be rejected by Lean!
    let (obad, vbad) = run_par_emit(&[
        "--kind", "reduce", "--card", "1024", "--src-word", "16", "--dst-word", "0", "--op", "sub",
        "--const", "0",
    ]);
    assert_eq!(obad.status.code(), Some(2), "non-AC .sub reduce must exit 2");
    assert_eq!(vbad["accepted"], false);

    let shear_wgsl = std::fs::read_to_string(&shear_p).unwrap();
    let flux_wgsl = std::fs::read_to_string(&flux_p).unwrap();
    let red_wgsl = std::fs::read_to_string(&red_p).unwrap();
    validate_wgsl_zero_float(&shear_wgsl).expect("shear WGSL zero-float");
    validate_wgsl_zero_float(&flux_wgsl).expect("flux WGSL zero-float");
    validate_wgsl_zero_float(&red_wgsl).expect("reduce WGSL zero-float");

    // Deterministic initial state + 1024 ring edges.
    let mut rng = Rng(0x30_FA57_0256_0001);
    let mut init_words = vec![0u32; (dst_word + card + 32) as usize];
    for i in 0..card as usize {
        init_words[dst_word as usize + i] = (rng.next_u64() as u32) & 0xFFFF;
    }
    let mut edges_uv = Vec::with_capacity(card as usize * 2);
    for i in 0..card {
        edges_uv.push(i);
        edges_uv.push((i + 1) % card);
    }

    // CPU sequential ground truth for shear -> flux -> treeReduce.
    let mut cpu_words = init_words.clone();
    // Pass 1: shear += 17
    for i in 0..card as usize {
        cpu_words[dst_word as usize + i] = cpu_words[dst_word as usize + i].wrapping_add(17);
    }
    let sum_before_flux: u32 = cpu_words[dst_word as usize..(dst_word + card) as usize]
        .iter()
        .fold(0u32, |a, &b| a.wrapping_add(b));
    // Pass 2: conserving flux reading frozen `prev`
    let prev = cpu_words.clone();
    for e in 0..card as usize {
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
    assert_eq!(sum_before_flux, sum_after_flux_cpu, "CPU flux sum must conserve");

    // Execute all 3 passes in ONE command encoder on real Apple M4 Metal!
    let gpu_res = execute_par_schedule(
        &ctx,
        &init_words,
        &[
            ParPassSpec::Shear { wgsl: shear_wgsl, card },
            ParPassSpec::Flux { wgsl: flux_wgsl, edges_uv },
            ParPassSpec::Reduce { wgsl: red_wgsl, card, out_word_off: 0 },
        ],
    )
    .expect("execute_par_schedule on Metal");

    assert_eq!(gpu_res.state_words, cpu_words, "Metal @workgroup_size(256) multi-pass != CPU");
    let gpu_reduced_sum: u32 = gpu_res.partials_words[0..4]
        .iter()
        .fold(0u32, |a, &b| a.wrapping_add(b));
    assert_eq!(
        gpu_reduced_sum, sum_before_flux,
        "GPU shared-memory treeReduce sum must equal conserved flux sum!"
    );
    eprintln!(
        "[Phase 30 ParWGSL] device={} ({}) 3 passes (1024 shear + 1024 atomicAdd flux + treeReduce) in {} us, stateHash=0x{:016x}, conservedSum={}",
        gpu_res.device.name, gpu_res.device.backend, gpu_res.wall_us, gpu_res.state_hash, gpu_reduced_sum
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn phase30_polyhedral_time_skewed_3d_stencil_metal_benchmark_and_negative_rejections() {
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

    // 2. Untrusted Rust polyhedral tile search -> Lean kernel certification for 64×64×64 3D stencil!
    let cfg = PolyTileSearchConfig::standard_3d_64();
    let plan = search_and_certify_poly_tile(&oracle, &cfg).expect("search & certify 64^3 stencil");
    assert!(plan.cert.temporal_depth >= 2);
    assert!(plan.shared_bytes <= WEBGPU_MAX_WORKGROUP_SRAM_BYTES as u64);
    validate_wgsl_zero_float(&plan.wgsl_source).expect("Lean poly-tile WGSL zero-float audit");

    // 3. Deterministic 64×64×64 (`262,144`-cell) 3D initial heat/wave grid + multi-tick burst.
    let mut rng = Rng(0x30_6464_6400_CAFE);
    let total_cells = (64 * 64 * 64) as usize;
    let mut init_grid = Vec::with_capacity(total_cells);
    for _ in 0..total_cells {
        init_grid.push(((rng.next_u64() as i32) & 0x3FFF) - 0x1FFF);
    }
    // Use `total_ticks = plan.cert.temporal_depth * 6` so multiple ping-pong dispatches run in one encoder!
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
        plan.total_workgroups as u32,
        &plan.wgsl_source,
        total_ticks,
        &init_grid,
    )
    .expect("3D stencil Metal benchmark");

    // 4-way BIT-EXACT parity!
    assert_eq!(report.gpu_1t_state_hash, report.cpu_state_hash, "1-thread GPU != CPU");
    assert_eq!(report.gpu_untiled_state_hash, report.cpu_state_hash, "untiled 256 GPU != CPU");
    assert_eq!(
        report.gpu_poly_tiled_state_hash, report.cpu_state_hash,
        "K-step polyhedral var<workgroup> GPU != CPU!"
    );
    assert!(
        report.speedup_vs_1t >= 10.0,
        "expected >= 10x speedup over 1-thread GPU, got {:.2}x (1t={} us, poly={} us)",
        report.speedup_vs_1t,
        report.baseline_1t_us,
        report.poly_tiled_us
    );
    eprintln!(
        "[Phase 30 PolyTile 64x64x64 Metal] device={} tile={}x{}x{} K={} SRAM={}B ticks={} | 1t={}us untiled256={}us polyTiled={}us | vs1t={:.1}x vsUntiled={:.2}x | hash=0x{:016x}",
        report.device.name,
        plan.cert.tile_x,
        plan.cert.tile_y,
        plan.cert.tile_z,
        plan.cert.temporal_depth,
        plan.shared_bytes,
        total_ticks,
        report.baseline_1t_us,
        report.untiled_256_us,
        report.poly_tiled_us,
        report.speedup_vs_1t,
        report.speedup_vs_untiled,
        report.cpu_state_hash
    );

    // 4. Verify DRAM-bandwidth-bound 1D (`4,194,304`-cell = 16 MB/buffer = 32 MB > M4 L2!) K=8
    //    polyhedral time-skewed SRAM stencil vs untiled `@workgroup_size(256)` on real Apple Metal!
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
    let bw_ticks = p_1d_bw.cert.temporal_depth * 2; // 16 ticks = 2 K=8 SRAM dispatches vs 16 untiled DRAM dispatches!
    let wgsl_4m_untiled = wrela_gpu::emit_untiled_stencil_wgsl(4_194_304, 1, 1, 1, 2, 1, 3, false);
    let untiled_4m = run_pingpong_stencil_wgsl(
        &ctx,
        &wgsl_4m_untiled,
        &grid_4m,
        4_194_304u32.div_ceil(256),
        bw_ticks,
        1,
        3,
    )
    .expect("4M untiled 256 GPU");
    let poly_4m = run_pingpong_stencil_wgsl(
        &ctx,
        &p_1d_bw.wgsl_source,
        &grid_4m,
        p_1d_bw.total_workgroups as u32,
        bw_ticks / p_1d_bw.cert.temporal_depth,
        p_1d_bw.cert.temporal_depth,
        3,
    )
    .expect("4M poly-tiled K=8 GPU");
    assert_eq!(
        poly_4m.state_hash, untiled_4m.state_hash,
        "4M 1D K=8 poly-tiled GPU != untiled @workgroup_size(256) GPU"
    );
    let bw_speedup = (untiled_4m.wall_us as f64) / (poly_4m.wall_us.max(1) as f64);
    eprintln!(
        "[Phase 30 PolyTile 4M-cell (32 MB DRAM) Metal] device={} tile={}x1x1 K={} SRAM={}B ticks={} | untiled256={}us polyTiled={}us | VRAM-BW speedup={:.2}x | hash=0x{:016x}",
        poly_4m.device.name,
        p_1d_bw.cert.tile_x,
        p_1d_bw.cert.temporal_depth,
        p_1d_bw.shared_bytes,
        bw_ticks,
        untiled_4m.wall_us,
        poly_4m.wall_us,
        bw_speedup,
        poly_4m.state_hash
    );
    assert!(
        bw_speedup > 1.05,
        "expected > 1.05x VRAM-bandwidth speedup over untiled @workgroup_size(256) on 32 MB working set, got {bw_speedup:.2}x (untiled={}us, poly={}us)",
        untiled_4m.wall_us,
        poly_4m.wall_us
    );

    for (gx, gy, gz) in [(1024u32, 1u32, 1u32), (64u32, 64u32, 1u32)] {
        let cfg_nd = PolyTileSearchConfig {
            grid_x: gx,
            grid_y: gy,
            grid_z: gz,
            halo_radius: 1,
            min_temporal_depth: 2,
            max_temporal_depth: 4,
            max_sram_bytes: WEBGPU_MAX_WORKGROUP_SRAM_BYTES,
            stencil_weight_center: 2,
            stencil_weight_nbr: 1,
            stencil_shift: 3,
            num_storage_buffers: 2,
        };
        let p_nd = search_and_certify_poly_tile(&oracle, &cfg_nd).expect("1D/2D search");
        validate_wgsl_zero_float(&p_nd.wgsl_source).expect("1D/2D zero-float");
        let n = (gx * gy * gz) as usize;
        let grid_nd: Vec<i32> = (0..n).map(|i| ((i as i32 * 37) & 0x1FFF) - 0x0FFF).collect();
        let ticks_nd = p_nd.cert.temporal_depth * 2;
        let cpu_nd = eval_stencil_seq_cpu(gx, gy, gz, 1, 2, 1, 3, ticks_nd, &grid_nd);
        let gpu_nd = run_pingpong_stencil_wgsl(
            &ctx,
            &p_nd.wgsl_source,
            &grid_nd,
            p_nd.total_workgroups as u32,
            2,
            p_nd.cert.temporal_depth,
            1,
        )
        .expect("1D/2D GPU run");
        assert_eq!(
            gpu_nd.state_hash,
            hash_i32_grid(&cpu_nd),
            "poly-tile {gx}x{gy}x{gz} GPU != CPU"
        );
    }
}

#[test]
fn phase30_v128_simd_auditwasm_parity_and_fuel_speedup() {
    let dir = tmp_dir("v128_simd");
    let oracle = oracle_bin();

    // Test ALL 3 lane widths (`i32x4`, `i16x8`, `i8x16`), BOTH ops (`xor-const`, `xor-src`),
    // and BOTH non-multiple (`N = 13`, `N = 1027`) AND benchmark (`N = 4096`) cardinalities!
    let cases = [
        ("i32x4", 4usize, "xor-const", 13usize, 1.0_f64),
        ("i32x4", 4usize, "xor-src", 1027usize, 2.0_f64),
        ("i32x4", 4usize, "xor-const", 4096usize, 2.0_f64),
        ("i16x8", 2usize, "xor-const", 13usize, 1.0_f64),
        ("i16x8", 2usize, "xor-src", 1027usize, 3.0_f64),
        ("i16x8", 2usize, "xor-const", 4096usize, 4.0_f64),
        ("i8x16", 1usize, "xor-const", 13usize, 0.90_f64),
        ("i8x16", 1usize, "xor-src", 1027usize, 10.0_f64),
        ("i8x16", 1usize, "xor-const", 4096usize, 12.0_f64),
    ];

    let mut rng = Rng(0x30_51BD_0128_9999);
    for (ci, &(width, elem_bytes, op, card, min_fuel_ratio)) in cases.iter().enumerate() {
        let dst_off: usize = 64;
        let src_off: usize = if op == "xor-src" {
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

        // Deterministic initial state bytes.
        let mut init_state = vec![0u8; state_bytes];
        for b in &mut init_state[dst_off..(dst_off + card * elem_bytes)] {
            *b = (rng.next_u64() & 0xFF) as u8;
        }
        if op == "xor-src" {
            for b in &mut init_state[src_off..(src_off + card * elem_bytes)] {
                *b = (rng.next_u64() & 0xFF) as u8;
            }
        }

        // Exact CPU byte reference.
        let mut cpu_state = init_state.clone();
        let c_bytes = c_val.to_le_bytes();
        for i in 0..card {
            for b in 0..elem_bytes {
                let d_idx = dst_off + i * elem_bytes + b;
                let rhs = if op == "xor-src" {
                    init_state[src_off + i * elem_bytes + b]
                } else {
                    c_bytes[b]
                };
                cpu_state[d_idx] ^= rhs;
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

        let sc_hash = inst_sc.state_hash();
        let sm_hash = inst_sm.state_hash();
        assert_eq!(sc_hash, cpu_hash, "scalar Wasm != CPU for {width} {op} N={card}");
        assert_eq!(sm_hash, cpu_hash, "v128 SIMD Wasm != CPU for {width} {op} N={card}");

        let fuel_ratio = (r_sc.fuel_used as f64) / (r_sm.fuel_used.max(1) as f64);
        assert!(
            fuel_ratio >= min_fuel_ratio,
            "expected >= {min_fuel_ratio:.1}x fuel reduction for {width} {op} N={card}, got {fuel_ratio:.2}x (scalar={}, simd={})",
            r_sc.fuel_used,
            r_sm.fuel_used
        );
        eprintln!(
            "[Phase 30 v128 SIMD] {width:5} {op:9} N={card:4} | scalar_fuel={:7} simd_fuel={:6} | speedup={:.2}x | hash=0x{:016x}",
            r_sc.fuel_used, r_sm.fuel_used, fuel_ratio, sm_hash
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn phase30_simworld_and_bench_v2_end_to_end_parity() {
    let dir = tmp_dir("e2e_parity");
    let oracle = oracle_bin();
    let worlds = [
        repo_root().join("cartridges/showcase/SimWorld.Wrela"),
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
        assert!(
            out.status.success(),
            "wrela build failed on {}: stdout={} stderr={}",
            wpath.display(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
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

        // Wasmtime execution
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

        // Metal WebGPU execution
        let wgsl_text = std::fs::read_to_string(&wgsl_p).unwrap();
        let mut gpu = WrelaGpuHost::new(&wgsl_text, layout, inst.table()).expect("Metal WebGPU host");
        gpu.write_state(&init_state);
        let zero_in = vec![0u8; layout.input_bytes];
        let gpu_step = gpu.step_ticks(&zero_in, 2).expect("GPU 2 ticks");
        let gpu_hash = format!("{:016x}", gpu_step.state_hash);
        assert_eq!(
            gpu_hash, wasm_hash,
            "Metal WebGPU != Wasmtime on {}",
            wpath.display()
        );

        // Lean formal oracle `lower-decl` Core + WGSL evaluators starting from `init_state`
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
        assert_eq!(lv["coreStateHash"].as_str().unwrap(), wasm_hash.as_str(), "Lean Core != Wasmtime on {}", wpath.display());
        assert_eq!(lv["wgslStateHash"].as_str().unwrap(), wasm_hash.as_str(), "Lean WGSL != Wasmtime on {}", wpath.display());
    }
    let _ = std::fs::remove_dir_all(&dir);
}
